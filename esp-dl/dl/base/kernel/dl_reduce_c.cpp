#include "dl_reduce_c.hpp"
#include "dl_tool.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace dl {
namespace base {

template <typename T>
using WidenedSumT = std::
    conditional_t<std::is_same_v<T, int8_t>, int32_t, std::conditional_t<std::is_same_v<T, int16_t>, int64_t, float>>;

template <typename T, bool Wide = false>
using ReduceAccT = std::conditional_t<Wide && std::is_same_v<T, int8_t>, int64_t, WidenedSumT<T>>;

template <typename A>
static inline float acc_to_float(A acc)
{
    if constexpr (std::is_same_v<A, int64_t>) {
        if (acc >= INT32_MIN && acc <= INT32_MAX) {
            return static_cast<float>(static_cast<int32_t>(acc));
        }
    }
    return static_cast<float>(acc);
}

/* ==========================================================================
 * Shared Low-Level Accumulators for Sum / L1 / SumSquare (100% Pure C)
 * ========================================================================== */

template <ReduceShiftPrim Prim, typename T, typename AccT = WidenedSumT<T>>
static inline void accum_shift_elem(AccT &acc, T val)
{
    if constexpr (Prim == ReduceShiftPrim::Sum) {
        acc += static_cast<AccT>(val);
    } else if constexpr (Prim == ReduceShiftPrim::L1) {
        if constexpr (std::is_same_v<T, float>) {
            acc += fabsf(val);
        } else {
            const int32_t v = static_cast<int32_t>(val);
            acc += static_cast<AccT>(v < 0 ? -v : v);
        }
    } else {
        if constexpr (std::is_same_v<T, float>) {
            acc += val * val;
        } else {
            const int32_t v = static_cast<int32_t>(val);
            acc += static_cast<AccT>(static_cast<uint32_t>(v * v));
        }
    }
}

template <ReduceShiftPrim Prim, typename T, typename AccT = WidenedSumT<T>>
static __attribute__((noinline)) AccT accum_ir_shift(const T *in, const ReduceArgs *args)
{
    const int len = args->inner_len;
    const int D = args->red_dims;
    AccT acc = 0;
    const uint8_t *ptr = reinterpret_cast<const uint8_t *>(in);

    if constexpr (std::is_same_v<T, int8_t> && std::is_same_v<AccT, int64_t>) {
        // Chunked 32-bit inner loop -> exact 64-bit accumulator (65536 * 16384 = 2^30 <= INT32_MAX).
        constexpr int kChunk = 65536;
        auto accum_row = [&](const int8_t *row) {
            int i = 0;
            while (i < len) {
                const int end = std::min(i + kChunk, len);
                int32_t sub = 0;
                for (; i < end; ++i) {
                    accum_shift_elem<Prim, int8_t, int32_t>(sub, row[i]);
                }
                acc += static_cast<int64_t>(sub);
            }
        };
        if (D == 0) {
            accum_row(in);
            return acc;
        }
        int coord[kMaxReduceDims] = {};
        for (;;) {
            accum_row(reinterpret_cast<const int8_t *>(ptr));
            int d = 0;
            for (; d < D; ++d) {
                if (++coord[d] < args->red_shape[d]) {
                    ptr += args->red_stride[d];
                    break;
                }
                coord[d] = 0;
                ptr -= args->red_rewind[d];
            }
            if (d == D) {
                break;
            }
        }
        return acc;
    }

    if (D == 0) {
        for (int i = 0; i < len; ++i) {
            accum_shift_elem<Prim, T, AccT>(acc, in[i]);
        }
        return acc;
    }

    int coord[kMaxReduceDims] = {};
    for (;;) {
        const T *row = reinterpret_cast<const T *>(ptr);
        for (int i = 0; i < len; ++i) {
            accum_shift_elem<Prim, T, AccT>(acc, row[i]);
        }
        int d = 0;
        for (; d < D; ++d) {
            if (++coord[d] < args->red_shape[d]) {
                ptr += args->red_stride[d];
                break;
            }
            coord[d] = 0;
            ptr -= args->red_rewind[d];
        }
        if (d == D) {
            break;
        }
    }
    return acc;
}

template <ReduceShiftPrim Prim, typename T, typename AccT, typename OutAccT = WidenedSumT<T>>
static inline void accum_ik_shift_4(OutAccT *__restrict__ acc_out,
                                    const T *__restrict__ col_base,
                                    const ReduceArgs *args)
{
    AccT a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    const int rows = args->rows;
    const int row_stride = args->row_stride;
    const int D = args->red_dims;
    const uint8_t *seg_ptr = reinterpret_cast<const uint8_t *>(col_base);

    int coord[kMaxReduceDims] = {};
    for (;;) {
        const uint8_t *ptr = seg_ptr;
        if constexpr (std::is_same_v<T, int8_t> && std::is_same_v<AccT, int64_t>) {
            constexpr int kChunk = 65536;
            int r = 0;
            while (r < rows) {
                const int end = std::min(r + kChunk, rows);
                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (; r < end; ++r) {
                    const T *row = reinterpret_cast<const T *>(ptr);
                    accum_shift_elem<Prim, T, int32_t>(s0, row[0]);
                    accum_shift_elem<Prim, T, int32_t>(s1, row[1]);
                    accum_shift_elem<Prim, T, int32_t>(s2, row[2]);
                    accum_shift_elem<Prim, T, int32_t>(s3, row[3]);
                    ptr += row_stride;
                }
                a0 += static_cast<int64_t>(s0);
                a1 += static_cast<int64_t>(s1);
                a2 += static_cast<int64_t>(s2);
                a3 += static_cast<int64_t>(s3);
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                const T *row = reinterpret_cast<const T *>(ptr);
                accum_shift_elem<Prim, T, AccT>(a0, row[0]);
                accum_shift_elem<Prim, T, AccT>(a1, row[1]);
                accum_shift_elem<Prim, T, AccT>(a2, row[2]);
                accum_shift_elem<Prim, T, AccT>(a3, row[3]);
                ptr += row_stride;
            }
        }
        if (D == 0) {
            break;
        }
        int d = 0;
        for (; d < D; ++d) {
            if (++coord[d] < args->red_shape[d]) {
                seg_ptr += args->red_stride[d];
                break;
            }
            coord[d] = 0;
            seg_ptr -= args->red_rewind[d];
        }
        if (d == D) {
            break;
        }
    }
    acc_out[0] = static_cast<OutAccT>(a0);
    acc_out[1] = static_cast<OutAccT>(a1);
    acc_out[2] = static_cast<OutAccT>(a2);
    acc_out[3] = static_cast<OutAccT>(a3);
}

template <ReduceShiftPrim Prim, typename T, typename AccT, typename OutAccT = WidenedSumT<T>>
static inline void accum_ik_shift_rem(OutAccT *__restrict__ acc_out,
                                      const T *__restrict__ col_base,
                                      int rem,
                                      const ReduceArgs *args)
{
    AccT a0 = 0, a1 = 0, a2 = 0;
    const int rows = args->rows;
    const int row_stride = args->row_stride;
    const int D = args->red_dims;
    const uint8_t *seg_ptr = reinterpret_cast<const uint8_t *>(col_base);

    int coord[kMaxReduceDims] = {};
    for (;;) {
        const uint8_t *ptr = seg_ptr;
        if constexpr (std::is_same_v<T, int8_t> && std::is_same_v<AccT, int64_t>) {
            constexpr int kChunk = 65536;
            int r = 0;
            while (r < rows) {
                const int end = std::min(r + kChunk, rows);
                int32_t s0 = 0, s1 = 0, s2 = 0;
                if (rem == 1) {
                    for (; r < end; ++r) {
                        const T *row = reinterpret_cast<const T *>(ptr);
                        accum_shift_elem<Prim, T, int32_t>(s0, row[0]);
                        ptr += row_stride;
                    }
                } else if (rem == 2) {
                    for (; r < end; ++r) {
                        const T *row = reinterpret_cast<const T *>(ptr);
                        accum_shift_elem<Prim, T, int32_t>(s0, row[0]);
                        accum_shift_elem<Prim, T, int32_t>(s1, row[1]);
                        ptr += row_stride;
                    }
                } else {
                    for (; r < end; ++r) {
                        const T *row = reinterpret_cast<const T *>(ptr);
                        accum_shift_elem<Prim, T, int32_t>(s0, row[0]);
                        accum_shift_elem<Prim, T, int32_t>(s1, row[1]);
                        accum_shift_elem<Prim, T, int32_t>(s2, row[2]);
                        ptr += row_stride;
                    }
                }
                a0 += static_cast<int64_t>(s0);
                a1 += static_cast<int64_t>(s1);
                a2 += static_cast<int64_t>(s2);
            }
        } else if (rem == 1) {
            for (int r = 0; r < rows; ++r) {
                const T *row = reinterpret_cast<const T *>(ptr);
                accum_shift_elem<Prim, T, AccT>(a0, row[0]);
                ptr += row_stride;
            }
        } else if (rem == 2) {
            for (int r = 0; r < rows; ++r) {
                const T *row = reinterpret_cast<const T *>(ptr);
                accum_shift_elem<Prim, T, AccT>(a0, row[0]);
                accum_shift_elem<Prim, T, AccT>(a1, row[1]);
                ptr += row_stride;
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                const T *row = reinterpret_cast<const T *>(ptr);
                accum_shift_elem<Prim, T, AccT>(a0, row[0]);
                accum_shift_elem<Prim, T, AccT>(a1, row[1]);
                accum_shift_elem<Prim, T, AccT>(a2, row[2]);
                ptr += row_stride;
            }
        }
        if (D == 0) {
            break;
        }
        int d = 0;
        for (; d < D; ++d) {
            if (++coord[d] < args->red_shape[d]) {
                seg_ptr += args->red_stride[d];
                break;
            }
            coord[d] = 0;
            seg_ptr -= args->red_rewind[d];
        }
        if (d == D) {
            break;
        }
    }
    acc_out[0] = static_cast<OutAccT>(a0);
    if (rem >= 2) {
        acc_out[1] = static_cast<OutAccT>(a1);
    }
    if (rem >= 3) {
        acc_out[2] = static_cast<OutAccT>(a2);
    }
}

template <ReduceShiftPrim Prim, typename T, int kTileC, typename OutAccT = WidenedSumT<T>>
static __attribute__((noinline)) void accum_ik_shift_tile(OutAccT *__restrict__ acc,
                                                          const T *__restrict__ col_base,
                                                          int n,
                                                          const ReduceArgs *args)
{
    if constexpr (std::is_same_v<T, int16_t> && Prim != ReduceShiftPrim::SumSquare) {
        // 65535 * 32768 = 2,147,450,880 <= INT32_MAX: exact 32-bit accumulation avoids 64-bit carry overhead.
        int64_t total_rows = args->rows;
        for (int d = 0; d < args->red_dims && total_rows <= 65535; ++d) {
            total_rows *= args->red_shape[d];
        }
        if (total_rows <= 65535) {
            int k = 0;
            for (; k + 4 <= n; k += 4) {
                accum_ik_shift_4<Prim, T, int32_t, OutAccT>(acc + k, col_base + k, args);
            }
            if (k < n) {
                accum_ik_shift_rem<Prim, T, int32_t, OutAccT>(acc + k, col_base + k, n - k, args);
            }
            return;
        }
    }

    int k = 0;
    for (; k + 4 <= n; k += 4) {
        accum_ik_shift_4<Prim, T, OutAccT, OutAccT>(acc + k, col_base + k, args);
    }
    if (k < n) {
        accum_ik_shift_rem<Prim, T, OutAccT, OutAccT>(acc + k, col_base + k, n - k, args);
    }
}

/* ==========================================================================
 * 0. Outer Keep Odometer Runner (Shared across all C Reduce kernels)
 * ========================================================================== */

static __attribute__((noinline)) bool reduce_c_keep_odo_advance(const ReduceArgs *args,
                                                                int *coord,
                                                                const uint8_t *&in_ptr)
{
    const int D = args->keep_dims;
    for (int d = 0; d < D; ++d) {
        if (++coord[d] < args->keep_shape[d]) {
            in_ptr += args->keep_stride[d];
            return true;
        }
        coord[d] = 0;
        in_ptr -= args->keep_rewind[d];
    }
    return false;
}

static __attribute__((noinline)) bool reduce_c_red_odo_advance(const ReduceArgs *args, int *coord, const uint8_t *&ptr)
{
    const int D = args->red_dims;
    for (int d = 0; d < D; ++d) {
        if (++coord[d] < args->red_shape[d]) {
            ptr += args->red_stride[d];
            return true;
        }
        coord[d] = 0;
        ptr -= args->red_rewind[d];
    }
    return false;
}

// Fast IEEE-754 zero test (+/-0.0).
// Uses native FPU compare where hardware FP is available for F, and register-only
// union bit-masking where F is software-emulated (all targets for double; no-FPU
// targets such as ESP32-C5 for float) so libgcc soft-float comparisons
// (__eqdf2/__nedf2/__eqsf2/__nesf2) and libc memcpy calls are never emitted.
template <typename F>
static inline bool is_fp_zero(F v)
{
    if constexpr (std::is_same_v<F, double>) {
#if defined(__riscv_flen) && __riscv_flen >= 64
        return v == 0.0;
#else
        union {
            double d;
            uint64_t u;
        } bits;
        bits.d = v;
        return (bits.u & 0x7fffffffffffffffULL) == 0;
#endif
    } else {
#if (defined(__riscv_flen) && __riscv_flen >= 32) || (defined(__XTENSA__) && !defined(__XTENSA_SOFT_FLOAT__)) || \
    (!defined(__riscv) && !defined(__XTENSA__))
        return v == 0.0f;
#else
        union {
            float f;
            uint32_t u;
        } bits;
        bits.f = v;
        return (bits.u & 0x7fffffffU) == 0;
#endif
    }
}

template <typename T, typename SliceFn>
static inline void reduce_c_run(const ReduceArgs *args, SliceFn slice_fn)
{
    uint8_t *out_ptr = static_cast<uint8_t *>(args->output_element);
    const uint8_t *in_ptr = static_cast<const uint8_t *>(args->input_element);
    const int out_step = args->out_step_bytes;
    const int D = args->keep_dims;

    if (D == 0) {
        slice_fn(reinterpret_cast<T *>(out_ptr), reinterpret_cast<const T *>(in_ptr));
        return;
    }
    if (D == 1) {
        const int n = args->keep_shape[0];
        const int s = args->keep_stride[0];
        for (int i = 0; i < n; ++i) {
            slice_fn(reinterpret_cast<T *>(out_ptr), reinterpret_cast<const T *>(in_ptr));
            out_ptr += out_step;
            in_ptr += s;
        }
        return;
    }

    int coord[kMaxReduceDims] = {};
    do {
        slice_fn(reinterpret_cast<T *>(out_ptr), reinterpret_cast<const T *>(in_ptr));
        out_ptr += out_step;
    } while (reduce_c_keep_odo_advance(args, coord, in_ptr));
}

/* ==========================================================================
 * 1. reduce_c_minmax: Independent Max / Min C Kernel
 * ========================================================================== */

template <bool IsMax, typename T, ReduceMode Mode>
void reduce_c_minmax(void *args_ptr)
{
    const ReduceArgs *args = static_cast<const ReduceArgs *>(args_ptr);
    constexpr T kIdent = []() constexpr -> T {
        if constexpr (std::is_floating_point_v<T>) {
            return IsMax ? -std::numeric_limits<T>::infinity() : std::numeric_limits<T>::infinity();
        } else {
            return IsMax ? std::numeric_limits<T>::lowest() : std::numeric_limits<T>::max();
        }
    }();
    // Hold integer running extrema in 32-bit registers so Xtensa/RISC-V compilers
    // do not emit per-iteration sext + extui pairs around narrow int8_t/int16_t regs.
    using AccT = std::conditional_t<std::is_integral_v<T>, int32_t, T>;
    constexpr AccT kAccIdent = static_cast<AccT>(kIdent);

    reduce_c_run<T>(args, [args](T *out, const T *in) {
        auto pick = [](AccT a, AccT b) -> AccT {
            if constexpr (IsMax) {
                return (b > a) ? b : a;
            } else {
                return (b < a) ? b : a;
            }
        };

        if constexpr (Mode == ReduceMode::InnerReduce) {
            const int len = args->inner_len;
            const int D = args->red_dims;
            AccT best = kAccIdent;
            const uint8_t *ptr = reinterpret_cast<const uint8_t *>(in);
            int coord[kMaxReduceDims] = {};
            do {
                const T *row = reinterpret_cast<const T *>(ptr);
                for (int i = 0; i < len; ++i) {
                    best = pick(best, static_cast<AccT>(row[i]));
                }
            } while (D > 0 && reduce_c_red_odo_advance(args, coord, ptr));
            *out = static_cast<T>(best);
        } else {
            const int inner_len = args->inner_len;
            const int rows = args->rows;
            const int row_stride = args->row_stride;
            const int D = args->red_dims;

            // Register-tiled 4-column pass keeps running extrema in 32-bit CPU registers and writes out[] once.
            int c = 0;
            for (; c + 4 <= inner_len; c += 4) {
                AccT b0 = kAccIdent, b1 = kAccIdent, b2 = kAccIdent, b3 = kAccIdent;
                const uint8_t *seg_ptr = reinterpret_cast<const uint8_t *>(in + c);
                int coord[kMaxReduceDims] = {};
                do {
                    const uint8_t *ptr = seg_ptr;
                    for (int r = 0; r < rows; ++r) {
                        const T *row = reinterpret_cast<const T *>(ptr);
                        b0 = pick(b0, static_cast<AccT>(row[0]));
                        b1 = pick(b1, static_cast<AccT>(row[1]));
                        b2 = pick(b2, static_cast<AccT>(row[2]));
                        b3 = pick(b3, static_cast<AccT>(row[3]));
                        ptr += row_stride;
                    }
                } while (D > 0 && reduce_c_red_odo_advance(args, coord, seg_ptr));
                out[c] = static_cast<T>(b0);
                out[c + 1] = static_cast<T>(b1);
                out[c + 2] = static_cast<T>(b2);
                out[c + 3] = static_cast<T>(b3);
            }
            if (c < inner_len) {
                const int rem = inner_len - c;
                AccT b0 = kAccIdent, b1 = kAccIdent, b2 = kAccIdent;
                const uint8_t *seg_ptr = reinterpret_cast<const uint8_t *>(in + c);
                int coord[kMaxReduceDims] = {};
                do {
                    const uint8_t *ptr = seg_ptr;
                    if (rem == 1) {
                        for (int r = 0; r < rows; ++r) {
                            const T *row = reinterpret_cast<const T *>(ptr);
                            b0 = pick(b0, static_cast<AccT>(row[0]));
                            ptr += row_stride;
                        }
                    } else if (rem == 2) {
                        for (int r = 0; r < rows; ++r) {
                            const T *row = reinterpret_cast<const T *>(ptr);
                            b0 = pick(b0, static_cast<AccT>(row[0]));
                            b1 = pick(b1, static_cast<AccT>(row[1]));
                            ptr += row_stride;
                        }
                    } else {
                        for (int r = 0; r < rows; ++r) {
                            const T *row = reinterpret_cast<const T *>(ptr);
                            b0 = pick(b0, static_cast<AccT>(row[0]));
                            b1 = pick(b1, static_cast<AccT>(row[1]));
                            b2 = pick(b2, static_cast<AccT>(row[2]));
                            ptr += row_stride;
                        }
                    }
                } while (D > 0 && reduce_c_red_odo_advance(args, coord, seg_ptr));
                out[c] = static_cast<T>(b0);
                if (rem >= 2)
                    out[c + 1] = static_cast<T>(b1);
                if (rem >= 3)
                    out[c + 2] = static_cast<T>(b2);
            }
        }
    });
}

/* ==========================================================================
 * 2. reduce_c_shift: Independent Sum / L1 / SumSquare C Kernel
 * ========================================================================== */

template <typename T, typename AccT = WidenedSumT<T>>
static inline T finish_shift(AccT acc, int shift)
{
    if constexpr (std::is_same_v<T, float>) {
        return acc;
    } else {
        constexpr int kAccBits = static_cast<int>(sizeof(AccT) * 8);
        constexpr int kMaxLeft = std::is_same_v<T, int8_t> ? 8 : 15;
        if (__builtin_expect(shift >= kAccBits, 0)) {
            return 0;
        }
        if (shift <= 0) {
            if (shift < -kMaxLeft) {
                shift = -kMaxLeft;
            }
            T clamped = 0;
            tool::truncate(clamped, acc);
            acc = static_cast<AccT>(clamped);
        }
        T ret = 0;
        tool::truncate(ret, tool::shift_and_round(acc, shift));
        return ret;
    }
}

template <ReduceShiftPrim Prim, typename T, ReduceMode Mode, bool Wide>
void reduce_c_shift(void *args_ptr)
{
    using AccT = ReduceAccT<T, Wide>;
    const ReduceArgs *args = static_cast<const ReduceArgs *>(args_ptr);
    reduce_c_run<T>(args, [args](T *out, const T *in) {
        if constexpr (Mode == ReduceMode::InnerReduce) {
            *out = finish_shift<T, AccT>(accum_ir_shift<Prim, T, AccT>(in, args), args->shift);
        } else {
            constexpr int kTileC = (sizeof(T) == 1) ? 16 : 8;
            const int inner_len = args->inner_len;
            if constexpr (std::is_same_v<T, float>) {
                accum_ik_shift_tile<Prim, float, kTileC, float>(out, in, inner_len, args);
            } else {
                for (int c = 0; c < inner_len; c += kTileC) {
                    const int n = std::min(kTileC, inner_len - c);
                    alignas(16) AccT acc[kTileC];
                    accum_ik_shift_tile<Prim, T, kTileC, AccT>(acc, in + c, n, args);
                    for (int k = 0; k < n; ++k) {
                        out[c + k] = finish_shift<T, AccT>(acc[k], args->shift);
                    }
                }
            }
        }
    });
}

/* ==========================================================================
 * 3. Independent Floating-Point Epilogue Kernels: Mean, L2, LogSum
 * ========================================================================== */

template <typename T, typename AccT = WidenedSumT<T>>
static inline T finish_mean(AccT acc, const ReduceArgs *args)
{
    if constexpr (std::is_same_v<T, float>) {
        // Float Mean intentionally allows -ffast-math reciprocal multiplication
        // (1/red_count hoisted per tile; <= 1 ULP, well within 5e-4 float tolerance).
        return acc / static_cast<float>(args->red_count);
    } else {
        const float denom = dl::fp_order_barrier(static_cast<float>(static_cast<size_t>(args->red_count)));
        const float mean = dl::fp_order_barrier(acc_to_float(acc) * args->input_scale) / denom;
        return tool::round_and_saturate<T>(dl::fp_order_barrier(mean) * args->output_rescale);
    }
}

template <typename T, ReduceMode Mode, bool Wide>
void reduce_c_mean(void *args_ptr)
{
    using AccT = ReduceAccT<T, Wide>;
    const ReduceArgs *args = static_cast<const ReduceArgs *>(args_ptr);
    reduce_c_run<T>(args, [args](T *out, const T *in) {
        if constexpr (Mode == ReduceMode::InnerReduce) {
            *out = finish_mean<T, AccT>(accum_ir_shift<ReduceShiftPrim::Sum, T, AccT>(in, args), args);
        } else {
            constexpr int kTileC = (sizeof(T) == 1) ? 16 : 8;
            const int inner_len = args->inner_len;
            for (int c = 0; c < inner_len; c += kTileC) {
                const int n = std::min(kTileC, inner_len - c);
                alignas(16) AccT acc[kTileC];
                accum_ik_shift_tile<ReduceShiftPrim::Sum, T, kTileC, AccT>(acc, in + c, n, args);
                for (int k = 0; k < n; ++k) {
                    out[c + k] = finish_mean<T, AccT>(acc[k], args);
                }
            }
        }
    });
}

template <typename T, typename AccT = WidenedSumT<T>>
static inline T finish_l2(AccT acc, const ReduceArgs *args)
{
    if constexpr (std::is_same_v<T, float>) {
        return sqrtf(acc);
    } else {
        float output_tmp = sqrtf(acc_to_float(acc) * args->input_scale);
        return tool::round_and_saturate<T>(output_tmp * args->output_rescale);
    }
}

template <typename T, ReduceMode Mode, bool Wide>
void reduce_c_l2(void *args_ptr)
{
    using AccT = ReduceAccT<T, Wide>;
    const ReduceArgs *args = static_cast<const ReduceArgs *>(args_ptr);
    reduce_c_run<T>(args, [args](T *out, const T *in) {
        if constexpr (Mode == ReduceMode::InnerReduce) {
            *out = finish_l2<T, AccT>(accum_ir_shift<ReduceShiftPrim::SumSquare, T, AccT>(in, args), args);
        } else {
            constexpr int kTileC = (sizeof(T) == 1) ? 16 : 8;
            const int inner_len = args->inner_len;
            for (int c = 0; c < inner_len; c += kTileC) {
                const int n = std::min(kTileC, inner_len - c);
                alignas(16) AccT acc[kTileC];
                accum_ik_shift_tile<ReduceShiftPrim::SumSquare, T, kTileC, AccT>(acc, in + c, n, args);
                for (int k = 0; k < n; ++k) {
                    out[c + k] = finish_l2<T, AccT>(acc[k], args);
                }
            }
        }
    });
}

template <typename T, typename AccT = WidenedSumT<T>>
static inline T finish_log_sum(AccT acc, const ReduceArgs *args)
{
    if constexpr (std::is_same_v<T, float>) {
        return std::log(acc);
    } else {
        float output_tmp = std::log(acc_to_float(acc) * args->input_scale);
        return tool::round_and_saturate<T>(output_tmp * args->output_rescale);
    }
}

template <typename T, ReduceMode Mode, bool Wide>
void reduce_c_log_sum(void *args_ptr)
{
    using AccT = ReduceAccT<T, Wide>;
    const ReduceArgs *args = static_cast<const ReduceArgs *>(args_ptr);
    reduce_c_run<T>(args, [args](T *out, const T *in) {
        if constexpr (Mode == ReduceMode::InnerReduce) {
            *out = finish_log_sum<T, AccT>(accum_ir_shift<ReduceShiftPrim::Sum, T, AccT>(in, args), args);
        } else {
            constexpr int kTileC = (sizeof(T) == 1) ? 16 : 8;
            const int inner_len = args->inner_len;
            for (int c = 0; c < inner_len; c += kTileC) {
                const int n = std::min(kTileC, inner_len - c);
                alignas(16) AccT acc[kTileC];
                accum_ik_shift_tile<ReduceShiftPrim::Sum, T, kTileC, AccT>(acc, in + c, n, args);
                for (int k = 0; k < n; ++k) {
                    out[c + k] = finish_log_sum<T, AccT>(acc[k], args);
                }
            }
        }
    });
}

/* ==========================================================================
 * 4. Independent Special Reduction Kernels: Prod & LogSumExp
 * ========================================================================== */

// Precompute out_rescale * (double)in_scale^red_count for exact int16_t integer-pair
// batching. For red_count <= 40 and in_scale in [1e-7, 1e7]:
//   - |prod(v_i)| <= (2^15)^40 = 2^600 << DBL_MAX (~2^1024): never overflows double.
//   - in_scale^40 in [1e-280, 1e280]: never overflows or underflows to subnormal.
//   - Each pair (int32_t)v0 * v1 is <= 2^30 (exact in int32_t and in 53-bit double
//     mantissa), cutting soft-double calls by ~2x on every MCU target.
static inline bool reduce_c_prod_s16_batch_scale(const ReduceArgs *args,
                                                 float in_scale,
                                                 double out_rescale,
                                                 double &total_scale)
{
    const int64_t n = args->red_count;
    if (n <= 0 || n > 40 || !(in_scale >= 1e-7f && in_scale <= 1e7f)) {
        return false;
    }
    double p = 1.0;
    double base = static_cast<double>(in_scale);
    uint32_t exp = static_cast<uint32_t>(n);
    while (exp > 0) {
        if (exp & 1u) {
            p *= base;
        }
        exp >>= 1;
        if (exp > 0) {
            base *= base;
        }
    }
    total_scale = out_rescale * p;
    // Check IEEE-754 exponent bits directly because -ffast-math (-ffinite-math-only) folds std::isfinite() to true.
    uint64_t ts_bits = 0;
    std::memcpy(&ts_bits, &total_scale, sizeof(ts_bits));
    const bool is_finite = ((ts_bits >> 52) & UINT64_C(0x7ff)) != UINT64_C(0x7ff);
    return is_finite && !is_fp_zero(total_scale);
}

static __attribute__((noinline)) void reduce_c_prod_ik_s16_slice(int16_t *__restrict__ out,
                                                                 const int16_t *__restrict__ in,
                                                                 const ReduceArgs *args,
                                                                 float in_scale,
                                                                 double out_rescale,
                                                                 double total_scale,
                                                                 bool use_batch)
{
    const int inner_len = args->inner_len;
    const int rows = args->rows;
    const int row_stride = args->row_stride;
    const int D = args->red_dims;

    if (use_batch && D == 0) {
        const int row_stride2 = row_stride * 2;
        for (int c = 0; c < inner_len; ++c) {
            const uint8_t *ptr = reinterpret_cast<const uint8_t *>(in + c);
            double a0 = 1.0;
            bool is_zero = false;
            int r = 0;
            if (rows >= 2) {
                const int32_t v0 = *reinterpret_cast<const int16_t *>(ptr);
                const int32_t v1 = *reinterpret_cast<const int16_t *>(ptr + row_stride);
                const int32_t p0 = v0 * v1;
                if (p0 == 0) {
                    out[c] = 0;
                    continue;
                }
                a0 = static_cast<double>(p0);
                ptr += row_stride2;
                r = 2;
                for (; r + 2 <= rows; r += 2) {
                    const int32_t va = *reinterpret_cast<const int16_t *>(ptr);
                    const int32_t vb = *reinterpret_cast<const int16_t *>(ptr + row_stride);
                    const int32_t prod = va * vb;
                    if (prod == 0) {
                        is_zero = true;
                        break;
                    }
                    a0 *= static_cast<double>(prod);
                    ptr += row_stride2;
                }
            }
            if (!is_zero && r < rows) {
                const int32_t v = *reinterpret_cast<const int16_t *>(ptr);
                if (v == 0) {
                    is_zero = true;
                } else {
                    a0 = (r == 0) ? static_cast<double>(v) : (a0 * static_cast<double>(v));
                }
            }
            out[c] = is_zero ? static_cast<int16_t>(0)
                             : tool::round_and_saturate<int16_t>(static_cast<float>(a0 * total_scale));
        }
        return;
    }

    for (int c = 0; c < inner_len; ++c) {
        double a0 = 1.0;
        const uint8_t *seg_ptr = reinterpret_cast<const uint8_t *>(in + c);
        bool is_zero = false;
        if (use_batch) {
            int coord[kMaxReduceDims] = {};
            const int row_stride2 = row_stride * 2;
            bool has_acc = false;
            do {
                const uint8_t *ptr = seg_ptr;
                int r = 0;
                for (; r + 2 <= rows; r += 2) {
                    const int32_t va = *reinterpret_cast<const int16_t *>(ptr);
                    const int32_t vb = *reinterpret_cast<const int16_t *>(ptr + row_stride);
                    const int32_t prod = va * vb;
                    if (prod == 0) {
                        is_zero = true;
                        break;
                    }
                    a0 = has_acc ? (a0 * static_cast<double>(prod)) : static_cast<double>(prod);
                    has_acc = true;
                    ptr += row_stride2;
                }
                if (!is_zero && r < rows) {
                    const int32_t v = *reinterpret_cast<const int16_t *>(ptr);
                    if (v == 0) {
                        is_zero = true;
                    } else {
                        a0 = has_acc ? (a0 * static_cast<double>(v)) : static_cast<double>(v);
                        has_acc = true;
                    }
                }
            } while (!is_zero && D > 0 && reduce_c_red_odo_advance(args, coord, seg_ptr));
            out[c] = is_zero ? static_cast<int16_t>(0)
                             : tool::round_and_saturate<int16_t>(static_cast<float>(a0 * total_scale));
        } else if (D == 0) {
            const uint8_t *ptr = seg_ptr;
            for (int r = 0; r < rows; ++r) {
                const int16_t v = *reinterpret_cast<const int16_t *>(ptr);
                if (v == 0) {
                    is_zero = true;
                    break;
                }
                a0 *= static_cast<float>(v * in_scale);
                if (is_fp_zero(a0)) {
                    is_zero = true;
                    break;
                }
                ptr += row_stride;
            }
            out[c] = is_zero ? static_cast<int16_t>(0)
                             : tool::round_and_saturate<int16_t>(static_cast<float>(a0 * out_rescale));
        } else {
            int coord[kMaxReduceDims] = {};
            do {
                const uint8_t *ptr = seg_ptr;
                for (int r = 0; r < rows; ++r) {
                    const int16_t v = *reinterpret_cast<const int16_t *>(ptr);
                    if (v == 0) {
                        is_zero = true;
                        break;
                    }
                    a0 *= static_cast<float>(v * in_scale);
                    if (is_fp_zero(a0)) {
                        is_zero = true;
                        break;
                    }
                    ptr += row_stride;
                }
            } while (!is_zero && reduce_c_red_odo_advance(args, coord, seg_ptr));
            out[c] = is_zero ? static_cast<int16_t>(0)
                             : tool::round_and_saturate<int16_t>(static_cast<float>(a0 * out_rescale));
        }
    }
}

static __attribute__((noinline)) int16_t reduce_c_prod_ir_s16_slice(
    const int16_t *in, const ReduceArgs *args, float in_scale, double out_rescale, double total_scale, bool use_batch)
{
    const int len = args->inner_len;
    const int D = args->red_dims;
    double acc = 1.0;

    if (use_batch && D == 0) {
        int i = 0;
        if (len >= 2) {
            const int32_t p0 = static_cast<int32_t>(in[0]) * static_cast<int32_t>(in[1]);
            if (p0 == 0) {
                return 0;
            }
            acc = static_cast<double>(p0);
            i = 2;
            for (; i + 2 <= len; i += 2) {
                const int32_t prod = static_cast<int32_t>(in[i]) * static_cast<int32_t>(in[i + 1]);
                if (prod == 0) {
                    return 0;
                }
                acc *= static_cast<double>(prod);
            }
        }
        if (i < len) {
            const int32_t v = in[i];
            if (v == 0) {
                return 0;
            }
            acc = (i == 0) ? static_cast<double>(v) : (acc * static_cast<double>(v));
        }
        return tool::round_and_saturate<int16_t>(static_cast<float>(acc * total_scale));
    }

    const uint8_t *ptr = reinterpret_cast<const uint8_t *>(in);
    if (use_batch) {
        int coord[kMaxReduceDims] = {};
        bool has_acc = false;
        do {
            const int16_t *__restrict__ row = reinterpret_cast<const int16_t *>(ptr);
            int i = 0;
            for (; i + 2 <= len; i += 2) {
                const int32_t prod = static_cast<int32_t>(row[i]) * static_cast<int32_t>(row[i + 1]);
                if (prod == 0) {
                    return 0;
                }
                acc = has_acc ? (acc * static_cast<double>(prod)) : static_cast<double>(prod);
                has_acc = true;
            }
            if (i < len) {
                const int32_t v = row[i];
                if (v == 0) {
                    return 0;
                }
                acc = has_acc ? (acc * static_cast<double>(v)) : static_cast<double>(v);
                has_acc = true;
            }
        } while (D > 0 && reduce_c_red_odo_advance(args, coord, ptr));
        return tool::round_and_saturate<int16_t>(static_cast<float>(acc * total_scale));
    }

    int coord[kMaxReduceDims] = {};
    do {
        const int16_t *__restrict__ row = reinterpret_cast<const int16_t *>(ptr);
        for (int i = 0; i < len; ++i) {
            const int16_t v = row[i];
            if (v == 0) {
                return 0;
            }
            acc *= static_cast<float>(v * in_scale);
            if (is_fp_zero(acc)) {
                return 0;
            }
        }
    } while (D > 0 && reduce_c_red_odo_advance(args, coord, ptr));
    return tool::round_and_saturate<int16_t>(static_cast<float>(acc * out_rescale));
}

template <typename T, ReduceMode Mode>
void reduce_c_prod(void *args_ptr)
{
    const ReduceArgs *args = static_cast<const ReduceArgs *>(args_ptr);
    using ProdAccT = std::conditional_t<std::is_same_v<T, int16_t>, double, float>;
    const float in_scale = args->input_scale;
    const ProdAccT out_rescale = static_cast<ProdAccT>(args->output_rescale);

    if constexpr (std::is_same_v<T, int16_t>) {
        double total_scale = 0.0;
        const bool use_batch = reduce_c_prod_s16_batch_scale(args, in_scale, out_rescale, total_scale);
        reduce_c_run<int16_t>(
            args, [args, in_scale, out_rescale, total_scale, use_batch](int16_t *out, const int16_t *in) {
                if constexpr (Mode == ReduceMode::InnerReduce) {
                    *out = reduce_c_prod_ir_s16_slice(in, args, in_scale, out_rescale, total_scale, use_batch);
                } else {
                    reduce_c_prod_ik_s16_slice(out, in, args, in_scale, out_rescale, total_scale, use_batch);
                }
            });
        return;
    }

    reduce_c_run<T>(args, [args, in_scale, out_rescale](T *out, const T *in) {
        if constexpr (Mode == ReduceMode::InnerReduce) {
            const int len = args->inner_len;
            const int D = args->red_dims;
            float acc = 1.0f;
            const uint8_t *ptr = reinterpret_cast<const uint8_t *>(in);
            int coord[kMaxReduceDims] = {};
            bool early_zero = false;
            do {
                const T *__restrict__ row = reinterpret_cast<const T *>(ptr);
                for (int i = 0; i < len; ++i) {
                    if constexpr (std::is_same_v<T, float>) {
                        acc *= row[i];
                    } else {
                        const T v = row[i];
                        if (v == 0) {
                            early_zero = true;
                            break;
                        }
                        acc *= static_cast<float>(v * in_scale);
                        if (is_fp_zero(acc)) {
                            early_zero = true;
                            break;
                        }
                    }
                }
            } while (!early_zero && D > 0 && reduce_c_red_odo_advance(args, coord, ptr));
            if constexpr (std::is_same_v<T, float>) {
                *out = acc;
            } else {
                *out = early_zero ? static_cast<T>(0) : tool::round_and_saturate<T>(acc * out_rescale);
            }
        } else {
            const int inner_len = args->inner_len;
            const int rows = args->rows;
            const int row_stride = args->row_stride;
            const int D = args->red_dims;

            int c = 0;
            // Register-resident 4-column tile for int8_t / float.
            for (; c + 4 <= inner_len; c += 4) {
                float a0 = 1.0f, a1 = 1.0f, a2 = 1.0f, a3 = 1.0f;
                const uint8_t *seg_ptr = reinterpret_cast<const uint8_t *>(in + c);
                int coord[kMaxReduceDims] = {};
                if constexpr (std::is_same_v<T, float>) {
                    do {
                        const uint8_t *ptr = seg_ptr;
                        for (int r = 0; r < rows; ++r) {
                            const float *__restrict__ row = reinterpret_cast<const float *>(ptr);
                            a0 *= row[0];
                            a1 *= row[1];
                            a2 *= row[2];
                            a3 *= row[3];
                            ptr += row_stride;
                        }
                    } while (D > 0 && reduce_c_red_odo_advance(args, coord, seg_ptr));
                    out[c + 0] = a0;
                    out[c + 1] = a1;
                    out[c + 2] = a2;
                    out[c + 3] = a3;
                } else {
#if (defined(__riscv_flen) && __riscv_flen >= 32) || (defined(__XTENSA__) && !defined(__XTENSA_SOFT_FLOAT__)) || \
    (!defined(__riscv) && !defined(__XTENSA__))
                    // Hardware FP32: single-cycle compare & mul; keep inner loop minimal-branch.
                    bool all_zero = false;
                    do {
                        const uint8_t *ptr = seg_ptr;
                        for (int r = 0; r < rows; ++r) {
                            const T *__restrict__ row = reinterpret_cast<const T *>(ptr);
                            if (!is_fp_zero(a0)) {
                                a0 *= static_cast<float>(row[0] * in_scale);
                            }
                            if (!is_fp_zero(a1)) {
                                a1 *= static_cast<float>(row[1] * in_scale);
                            }
                            if (!is_fp_zero(a2)) {
                                a2 *= static_cast<float>(row[2] * in_scale);
                            }
                            if (!is_fp_zero(a3)) {
                                a3 *= static_cast<float>(row[3] * in_scale);
                            }
                            if (is_fp_zero(a0) && is_fp_zero(a1) && is_fp_zero(a2) && is_fp_zero(a3)) {
                                all_zero = true;
                                break;
                            }
                            ptr += row_stride;
                        }
                    } while (!all_zero && D > 0 && reduce_c_red_odo_advance(args, coord, seg_ptr));
                    out[c + 0] = is_fp_zero(a0) ? static_cast<T>(0) : tool::round_and_saturate<T>(a0 * out_rescale);
                    out[c + 1] = is_fp_zero(a1) ? static_cast<T>(0) : tool::round_and_saturate<T>(a1 * out_rescale);
                    out[c + 2] = is_fp_zero(a2) ? static_cast<T>(0) : tool::round_and_saturate<T>(a2 * out_rescale);
                    out[c + 3] = is_fp_zero(a3) ? static_cast<T>(0) : tool::round_and_saturate<T>(a3 * out_rescale);
#else
                    // Soft FP32 (e.g. ESP32-C5): bitmask + integer zero pre-check skips soft-float calls.
                    uint32_t alive = 0xFu;
                    auto step_lane = [in_scale, &alive](float &acc, uint32_t bit, T v) {
                        if (alive & bit) {
                            if (v == 0) {
                                alive &= ~bit;
                            } else {
                                acc *= static_cast<float>(v * in_scale);
                                if (is_fp_zero(acc)) {
                                    alive &= ~bit;
                                }
                            }
                        }
                    };
                    do {
                        const uint8_t *ptr = seg_ptr;
                        for (int r = 0; r < rows; ++r) {
                            const T *__restrict__ row = reinterpret_cast<const T *>(ptr);
                            step_lane(a0, 1u, row[0]);
                            step_lane(a1, 2u, row[1]);
                            step_lane(a2, 4u, row[2]);
                            step_lane(a3, 8u, row[3]);
                            if (alive == 0) {
                                break;
                            }
                            ptr += row_stride;
                        }
                    } while (alive != 0 && D > 0 && reduce_c_red_odo_advance(args, coord, seg_ptr));
                    out[c + 0] = (alive & 1u) ? tool::round_and_saturate<T>(a0 * out_rescale) : static_cast<T>(0);
                    out[c + 1] = (alive & 2u) ? tool::round_and_saturate<T>(a1 * out_rescale) : static_cast<T>(0);
                    out[c + 2] = (alive & 4u) ? tool::round_and_saturate<T>(a2 * out_rescale) : static_cast<T>(0);
                    out[c + 3] = (alive & 8u) ? tool::round_and_saturate<T>(a3 * out_rescale) : static_cast<T>(0);
#endif
                }
            }

            // Tail columns for int8_t / float.
            for (; c < inner_len; ++c) {
                float a0 = 1.0f;
                const uint8_t *seg_ptr = reinterpret_cast<const uint8_t *>(in + c);
                int coord[kMaxReduceDims] = {};
                bool is_zero = false;
                do {
                    const uint8_t *ptr = seg_ptr;
                    for (int r = 0; r < rows; ++r) {
                        const T v = *reinterpret_cast<const T *>(ptr);
                        if constexpr (std::is_same_v<T, float>) {
                            a0 *= v;
                        } else {
                            if (v == 0) {
                                is_zero = true;
                                break;
                            }
                            a0 *= static_cast<float>(v * in_scale);
                            if (is_fp_zero(a0)) {
                                is_zero = true;
                                break;
                            }
                        }
                        ptr += row_stride;
                    }
                } while (!is_zero && D > 0 && reduce_c_red_odo_advance(args, coord, seg_ptr));
                if constexpr (std::is_same_v<T, float>) {
                    out[c] = a0;
                } else {
                    out[c] = is_zero ? static_cast<T>(0) : tool::round_and_saturate<T>(a0 * out_rescale);
                }
            }
        }
    });
}

template <typename T, ReduceMode Mode>
void reduce_c_log_sum_exp(void *args_ptr)
{
    const ReduceArgs *args = static_cast<const ReduceArgs *>(args_ptr);

    auto exp_val = [&](T val) -> float {
        if constexpr (std::is_same_v<T, float>) {
            return expf(val);
        } else if constexpr (std::is_same_v<T, int8_t>) {
            return args->exp_table ? args->exp_table[val + 128] : expf(val * args->input_scale);
        } else {
            return expf(val * args->input_scale);
        }
    };

    reduce_c_run<T>(args, [&](T *out, const T *in) {
        if constexpr (Mode == ReduceMode::InnerReduce) {
            const int len = args->inner_len;
            const int D = args->red_dims;
            float acc = 0.0f;
            const uint8_t *ptr = reinterpret_cast<const uint8_t *>(in);
            int coord[kMaxReduceDims] = {};
            for (;;) {
                const T *row = reinterpret_cast<const T *>(ptr);
                for (int i = 0; i < len; ++i) {
                    acc += exp_val(row[i]);
                }
                if (D == 0)
                    break;
                int d = 0;
                for (; d < D; ++d) {
                    if (++coord[d] < args->red_shape[d]) {
                        ptr += args->red_stride[d];
                        break;
                    }
                    coord[d] = 0;
                    ptr -= args->red_rewind[d];
                }
                if (d == D)
                    break;
            }
            if constexpr (std::is_same_v<T, float>) {
                *out = std::log(acc);
            } else {
                *out = tool::round_and_saturate<T>(std::log(acc) * args->output_rescale);
            }
        } else {
            constexpr int kTileC = 8;
            const int inner_len = args->inner_len;
            const int rows = args->rows;
            const int row_stride = args->row_stride;
            const int D = args->red_dims;
            for (int c = 0; c < inner_len; c += kTileC) {
                const int n = std::min(kTileC, inner_len - c);
                float acc[kTileC] = {};
                const uint8_t *seg_ptr = reinterpret_cast<const uint8_t *>(in + c);
                int coord[kMaxReduceDims] = {};
                for (;;) {
                    const uint8_t *ptr = seg_ptr;
                    for (int r = 0; r < rows; ++r) {
                        const T *row = reinterpret_cast<const T *>(ptr);
                        for (int k = 0; k < n; ++k) {
                            acc[k] += exp_val(row[k]);
                        }
                        ptr += row_stride;
                    }
                    if (D == 0)
                        break;
                    int d = 0;
                    for (; d < D; ++d) {
                        if (++coord[d] < args->red_shape[d]) {
                            seg_ptr += args->red_stride[d];
                            break;
                        }
                        coord[d] = 0;
                        seg_ptr -= args->red_rewind[d];
                    }
                    if (d == D)
                        break;
                }
                for (int k = 0; k < n; ++k) {
                    if constexpr (std::is_same_v<T, float>) {
                        out[c + k] = std::log(acc[k]);
                    } else {
                        out[c + k] = tool::round_and_saturate<T>(std::log(acc[k]) * args->output_rescale);
                    }
                }
            }
        }
    });
}

#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
extern "C" int32_t dl_reduce_logsum_epilogue_s8(uint32_t acc_lo, int32_t acc_hi, const ReduceArgs *args)
{
    const int64_t acc = (static_cast<int64_t>(acc_hi) << 32) | static_cast<int64_t>(acc_lo);
    float output_tmp = std::log(acc_to_float(acc) * args->input_scale);
    return static_cast<int32_t>(tool::round_and_saturate<int8_t>(output_tmp * args->output_rescale));
}

extern "C" int32_t dl_reduce_logsum_epilogue_s16(uint32_t acc_lo, int32_t acc_hi, const ReduceArgs *args)
{
    const int64_t acc = (static_cast<int64_t>(acc_hi) << 32) | static_cast<int64_t>(acc_lo);
    float output_tmp = std::log(acc_to_float(acc) * args->input_scale);
    return static_cast<int32_t>(tool::round_and_saturate<int16_t>(output_tmp * args->output_rescale));
}
#endif

#define INSTANTIATE_REDUCE_C_ONLY(T)                                        \
    template void reduce_c_prod<T, ReduceMode::InnerReduce>(void *);        \
    template void reduce_c_prod<T, ReduceMode::InnerKeep>(void *);          \
    template void reduce_c_log_sum_exp<T, ReduceMode::InnerReduce>(void *); \
    template void reduce_c_log_sum_exp<T, ReduceMode::InnerKeep>(void *);

#define INSTANTIATE_REDUCE_PIE_COVERED(T)                                                                \
    template void reduce_c_minmax<true, T, ReduceMode::InnerReduce>(void *);                             \
    template void reduce_c_minmax<true, T, ReduceMode::InnerKeep>(void *);                               \
    template void reduce_c_minmax<false, T, ReduceMode::InnerReduce>(void *);                            \
    template void reduce_c_minmax<false, T, ReduceMode::InnerKeep>(void *);                              \
    template void reduce_c_shift<ReduceShiftPrim::Sum, T, ReduceMode::InnerReduce, false>(void *);       \
    template void reduce_c_shift<ReduceShiftPrim::Sum, T, ReduceMode::InnerKeep, false>(void *);         \
    template void reduce_c_shift<ReduceShiftPrim::L1, T, ReduceMode::InnerReduce, false>(void *);        \
    template void reduce_c_shift<ReduceShiftPrim::L1, T, ReduceMode::InnerKeep, false>(void *);          \
    template void reduce_c_shift<ReduceShiftPrim::SumSquare, T, ReduceMode::InnerReduce, false>(void *); \
    template void reduce_c_shift<ReduceShiftPrim::SumSquare, T, ReduceMode::InnerKeep, false>(void *);   \
    template void reduce_c_mean<T, ReduceMode::InnerReduce, false>(void *);                              \
    template void reduce_c_mean<T, ReduceMode::InnerKeep, false>(void *);                                \
    template void reduce_c_l2<T, ReduceMode::InnerReduce, false>(void *);                                \
    template void reduce_c_l2<T, ReduceMode::InnerKeep, false>(void *);                                  \
    template void reduce_c_log_sum<T, ReduceMode::InnerReduce, false>(void *);                           \
    template void reduce_c_log_sum<T, ReduceMode::InnerKeep, false>(void *);

#define INSTANTIATE_REDUCE_S8_WIDE()                                                                         \
    template void reduce_c_shift<ReduceShiftPrim::Sum, int8_t, ReduceMode::InnerReduce, true>(void *);       \
    template void reduce_c_shift<ReduceShiftPrim::Sum, int8_t, ReduceMode::InnerKeep, true>(void *);         \
    template void reduce_c_shift<ReduceShiftPrim::L1, int8_t, ReduceMode::InnerReduce, true>(void *);        \
    template void reduce_c_shift<ReduceShiftPrim::L1, int8_t, ReduceMode::InnerKeep, true>(void *);          \
    template void reduce_c_shift<ReduceShiftPrim::SumSquare, int8_t, ReduceMode::InnerReduce, true>(void *); \
    template void reduce_c_shift<ReduceShiftPrim::SumSquare, int8_t, ReduceMode::InnerKeep, true>(void *);   \
    template void reduce_c_mean<int8_t, ReduceMode::InnerReduce, true>(void *);                              \
    template void reduce_c_mean<int8_t, ReduceMode::InnerKeep, true>(void *);                                \
    template void reduce_c_l2<int8_t, ReduceMode::InnerReduce, true>(void *);                                \
    template void reduce_c_l2<int8_t, ReduceMode::InnerKeep, true>(void *);                                  \
    template void reduce_c_log_sum<int8_t, ReduceMode::InnerReduce, true>(void *);                           \
    template void reduce_c_log_sum<int8_t, ReduceMode::InnerKeep, true>(void *);

INSTANTIATE_REDUCE_C_ONLY(int8_t)
INSTANTIATE_REDUCE_C_ONLY(int16_t)
INSTANTIATE_REDUCE_C_ONLY(float)
INSTANTIATE_REDUCE_PIE_COVERED(float)

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
INSTANTIATE_REDUCE_PIE_COVERED(int8_t)
INSTANTIATE_REDUCE_S8_WIDE()
INSTANTIATE_REDUCE_PIE_COVERED(int16_t)
#endif

#undef INSTANTIATE_REDUCE_C_ONLY
#undef INSTANTIATE_REDUCE_PIE_COVERED
#undef INSTANTIATE_REDUCE_S8_WIDE

} // namespace base
} // namespace dl
