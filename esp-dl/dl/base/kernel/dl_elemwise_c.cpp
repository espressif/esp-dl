#include "dl_elemwise_c.hpp"
#include "dl_tool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

// Integer path for power-of-two Mul on RISC-V targets without hardware FPU.
#if defined(__riscv) && !defined(__riscv_flen) && !CONFIG_ROUND_HALF_EVEN_ENABLED
#define DL_MUL_SOFT_FLOAT_INT_PATH 1
#else
#define DL_MUL_SOFT_FLOAT_INT_PATH 0
#endif

namespace dl {
namespace base {

#if DL_MUL_SOFT_FLOAT_INT_PATH
static inline int32_t mul_rne24(int32_t v)
{
    uint32_t a = v < 0 ? -(uint32_t)v : (uint32_t)v;
    if (a < (1u << 24)) {
        return v;
    }
    const uint32_t h = a >> 24;
    const int d =
        h >= 16 ? (h >= 64 ? (h >= 128 ? 8 : 7) : (h >= 32 ? 6 : 5)) : (h >= 4 ? (h >= 8 ? 4 : 3) : (h >= 2 ? 2 : 1));
    const uint32_t half = 1u << (d - 1);
    uint32_t q = a >> d;
    const uint32_t rem = a & ((half << 1) - 1);
    q += rem > half || (rem == half && (q & 1));
    a = q << d;
    return v < 0 ? -(int32_t)a : (int32_t)a;
}

static inline int32_t mul_requant_pow2(int32_t t, int shift)
{
    if (shift > 0) {
        return mul_rne24(mul_rne24(t) + (1 << (shift - 1))) >> shift;
    }
    const int64_t v = (int64_t)t << -shift;
    return (int32_t)DL_CLIP(v, INT32_MIN, INT32_MAX);
}
#endif

/* ==========================================================================
 * Shared 2D Row Loop + N-D Odometer Runner
 * ========================================================================== */

using elemwise_c_row_fn_t = void (*)(void *out, const void *in0, const void *in1, const ElemwiseArgs *a);

static __attribute__((noinline)) void elemwise_c_run_nd(const ElemwiseArgs *a, elemwise_c_row_fn_t row_fn)
{
    uint8_t *out_b = static_cast<uint8_t *>(a->output_element);
    const uint8_t *in0_b = static_cast<const uint8_t *>(a->input0_element);
    const uint8_t *in1_b = static_cast<const uint8_t *>(a->input1_element);
    const int32_t rows = a->rows;
    const int32_t out_s = a->out_stride;
    const int32_t in0_s = a->in0_stride;
    const int32_t in1_s = a->in1_stride;
    const int D = a->outer_dims;
    int coord[kMaxElemwiseOuterDims] = {};

    for (;;) {
        int32_t r = rows;
        for (;;) {
            row_fn(out_b, in0_b, in1_b, a);
            if (--r == 0) {
                break;
            }
            out_b += out_s;
            in0_b += in0_s;
            in1_b += in1_s;
        }
        int d = 0;
        for (; d < D; ++d) {
            if (++coord[d] < a->out_shape[d]) {
                out_b += out_s;
                in0_b += a->odo_in0_stride[d];
                in1_b += a->odo_in1_stride[d];
                break;
            }
            coord[d] = 0;
            in0_b -= a->odo_in0_rewind[d];
            in1_b -= a->odo_in1_rewind[d];
        }
        if (d == D) {
            break;
        }
    }
}

template <typename OutT, typename InT, typename RowFn>
static inline void elemwise_c_run(const ElemwiseArgs *a, RowFn row_fn)
{
    if (__builtin_expect(a->outer_dims != 0, 0)) {
        elemwise_c_run_nd(
            a, +[](void *out_v, const void *in0_v, const void *in1_v, const ElemwiseArgs *args) {
                RowFn{}(
                    static_cast<OutT *>(out_v), static_cast<const InT *>(in0_v), static_cast<const InT *>(in1_v), args);
            });
        return;
    }

    uint8_t *out_b = static_cast<uint8_t *>(a->output_element);
    const uint8_t *in0_b = static_cast<const uint8_t *>(a->input0_element);
    const uint8_t *in1_b = static_cast<const uint8_t *>(a->input1_element);
    const int32_t out_s = a->out_stride;
    const int32_t in0_s = a->in0_stride;
    const int32_t in1_s = a->in1_stride;
    int32_t r = a->rows;
    for (;;) {
        row_fn(reinterpret_cast<OutT *>(out_b),
               reinterpret_cast<const InT *>(in0_b),
               reinterpret_cast<const InT *>(in1_b),
               a);
        if (--r == 0) {
            break;
        }
        out_b += out_s;
        in0_b += in0_s;
        in1_b += in1_s;
    }
}

/* ==========================================================================
 * 1. Direct Unscaled Operators (Add, Sub, Min, Max, And, Or, Xor, Comparisons)
 * ========================================================================== */

template <ElemwiseDirectOp Op, typename OutT, typename InT>
static inline OutT elemwise_direct_apply(InT x, InT y)
{
    if constexpr (Op == ElemwiseDirectOp::Add) {
        if constexpr (std::is_same_v<InT, float>) {
            return x + y;
        } else {
            OutT r;
            tool::truncate<int32_t>(r, static_cast<int32_t>(x) + static_cast<int32_t>(y));
            return r;
        }
    } else if constexpr (Op == ElemwiseDirectOp::Sub) {
        if constexpr (std::is_same_v<InT, float>) {
            return x - y;
        } else {
            OutT r;
            tool::truncate<int32_t>(r, static_cast<int32_t>(x) - static_cast<int32_t>(y));
            return r;
        }
    } else if constexpr (Op == ElemwiseDirectOp::Min) {
        return std::min(x, y);
    } else if constexpr (Op == ElemwiseDirectOp::Max) {
        return std::max(x, y);
    } else if constexpr (Op == ElemwiseDirectOp::And) {
        return static_cast<OutT>(static_cast<uint8_t>(x) & static_cast<uint8_t>(y));
    } else if constexpr (Op == ElemwiseDirectOp::Or) {
        return static_cast<OutT>(static_cast<uint8_t>(x) | static_cast<uint8_t>(y));
    } else if constexpr (Op == ElemwiseDirectOp::Xor) {
        return static_cast<OutT>(static_cast<uint8_t>(x) ^ static_cast<uint8_t>(y));
    } else if constexpr (Op == ElemwiseDirectOp::Equal) {
        return x == y;
    } else if constexpr (Op == ElemwiseDirectOp::Greater) {
        return x > y;
    } else if constexpr (Op == ElemwiseDirectOp::GreaterOrEqual) {
        return x >= y;
    }
}

// Keep the innermost row loop out-of-line with the shared `elemwise_c_row_fn_t`
// signature (`const ElemwiseArgs *ea` instead of scalar `n`):
// 1. Outer 2D/N-D stride state does not compete for registers, and loading
//    `ea->output_d0` into a fresh register lets Xtensa GCC emit the zero-overhead
//    hardware `loop` instruction on ESP32.
// 2. Comparing `out != out_end` eliminates the extra loop-counter increment on
//    RISC-V (8 vs 9 insns/iter for float32 on ESP32-P4) while keeping pointer
//    increments and Xtensa `loop` on ESP32.
// 3. `elemwise_c_run_nd` can take `&elemwise_c_direct_row<...>` directly without
//    an extra wrapper lambda per instantiation.
template <ElemwiseDirectOp Op, typename OutT, typename InT, ElemwiseBcast Mode>
static __attribute__((noinline)) void elemwise_c_direct_row(void *out_v,
                                                            const void *in0_v,
                                                            const void *in1_v,
                                                            const ElemwiseArgs *ea)
{
    OutT *out = static_cast<OutT *>(out_v);
    const InT *in0 = static_cast<const InT *>(in0_v);
    const InT *in1 = static_cast<const InT *>(in1_v);
    const int32_t n = ea->output_d0;
    if (n <= 0) {
        return;
    }
    OutT *const out_end = out + n;
    if constexpr (Mode == ElemwiseBcast::_N1) {
        const InT b = in1[0];
        do {
            *out++ = elemwise_direct_apply<Op, OutT>(*in0++, b);
        } while (out != out_end);
    } else if constexpr (Mode == ElemwiseBcast::_1N) {
        const InT a0 = in0[0];
        do {
            *out++ = elemwise_direct_apply<Op, OutT>(a0, *in1++);
        } while (out != out_end);
    } else {
        do {
            *out++ = elemwise_direct_apply<Op, OutT>(*in0++, *in1++);
        } while (out != out_end);
    }
}

template <ElemwiseDirectOp Op, typename OutT, typename InT, ElemwiseBcast Mode>
void elemwise_c_direct(void *args)
{
    const ElemwiseArgs *a = static_cast<const ElemwiseArgs *>(args);
    if (__builtin_expect(a->outer_dims != 0, 0)) {
        elemwise_c_run_nd(a, &elemwise_c_direct_row<Op, OutT, InT, Mode>);
        return;
    }
    if (__builtin_expect(a->rows == 1, 1)) {
        elemwise_c_direct_row<Op, OutT, InT, Mode>(a->output_element, a->input0_element, a->input1_element, a);
        return;
    }
    uint8_t *out_b = static_cast<uint8_t *>(a->output_element);
    const uint8_t *in0_b = static_cast<const uint8_t *>(a->input0_element);
    const uint8_t *in1_b = static_cast<const uint8_t *>(a->input1_element);
    const int32_t out_s = a->out_stride;
    const int32_t in0_s = a->in0_stride;
    const int32_t in1_s = a->in1_stride;
    int32_t r = a->rows;
    for (;;) {
        elemwise_c_direct_row<Op, OutT, InT, Mode>(out_b, in0_b, in1_b, a);
        if (--r == 0) {
            break;
        }
        out_b += out_s;
        in0_b += in0_s;
        in1_b += in1_s;
    }
}

/* ==========================================================================
 * 2. Mul Operator (f32, s8, s16)
 * ========================================================================== */

template <typename T, ElemwiseBcast Mode>
void elemwise_c_mul(void *args)
{
    ElemwiseArgs *a = static_cast<ElemwiseArgs *>(args);
    if constexpr (std::is_same_v<T, float>) {
        elemwise_c_run<T, T>(a, [](T *out, const T *in0, const T *in1, const ElemwiseArgs *ea) {
            const int32_t n = ea->output_d0;
            if constexpr (Mode == ElemwiseBcast::_N1) {
                const float b = in1[0];
                for (int32_t i = 0; i < n; ++i) {
                    out[i] = in0[i] * b;
                }
            } else {
                for (int32_t i = 0; i < n; ++i) {
                    out[i] = in0[i] * in1[i];
                }
            }
        });
    } else {
        const int shift = a->mul_shift;
#if DL_MUL_SOFT_FLOAT_INT_PATH
        // mul_requant_pow2 uses 32-bit right-shift / 64-bit left-shift arithmetic, safe for [-30, 30].
        if (shift >= -30 && shift <= 30) {
            elemwise_c_run<T, T>(a, [](T *out, const T *in0, const T *in1, const ElemwiseArgs *ea) {
                const int32_t n = ea->output_d0;
                const int sh = ea->mul_shift;
                if constexpr (Mode == ElemwiseBcast::_N1) {
                    const int32_t b = in1[0];
                    for (int32_t i = 0; i < n; ++i) {
                        tool::truncate<int32_t>(out[i], mul_requant_pow2(in0[i] * b, sh));
                    }
                } else {
                    for (int32_t i = 0; i < n; ++i) {
                        tool::truncate<int32_t>(out[i], mul_requant_pow2(in0[i] * in1[i], sh));
                    }
                }
            });
            return;
        }
#endif
        a->output_rescale = dl::inv_pow2_f32(shift);
        elemwise_c_run<T, T>(a, [](T *out, const T *in0, const T *in1, const ElemwiseArgs *ea) {
            const int32_t n = ea->output_d0;
            const float scale = ea->output_rescale;
            if constexpr (Mode == ElemwiseBcast::_N1) {
                const float sb = in1[0] * scale;
                const uint32_t sb_abs = tool::float_bits(sb) & UINT32_C(0x7fffffff);
                // Safe bound: |in0[i] * sb| <= 2^30 < INT32_MAX (guaranteed finite, no int32 UB).
                constexpr uint32_t kSafeSbBits = sizeof(T) == 1 ? UINT32_C(0x4b000000) : UINT32_C(0x47000000);
                if (__builtin_expect(sb_abs < kSafeSbBits, 1)) {
                    for (int32_t i = 0; i < n; ++i) {
                        tool::truncate<int32_t>(out[i], tool::round(in0[i] * sb));
                    }
                } else {
                    for (int32_t i = 0; i < n; ++i) {
                        out[i] = tool::round_and_saturate<T>(in0[i] * sb);
                    }
                }
            } else {
                const uint32_t s_abs = tool::float_bits(scale) & UINT32_C(0x7fffffff);
                // Safe bound: |in0[i] * in1[i] * scale| < 1.5 * 2^30 < INT32_MAX.
                constexpr uint32_t kSafeScaleBits = sizeof(T) == 1 ? UINT32_C(0x47800000) : UINT32_C(0x3fc00000);
                if (__builtin_expect(s_abs <= kSafeScaleBits, 1)) {
                    for (int32_t i = 0; i < n; ++i) {
                        const int32_t prod = in0[i] * in1[i];
                        tool::truncate<int32_t>(out[i], tool::round(prod * scale));
                    }
                } else {
                    for (int32_t i = 0; i < n; ++i) {
                        const int32_t prod = in0[i] * in1[i];
                        out[i] = tool::round_and_saturate<T>(prod * scale);
                    }
                }
            }
        });
    }
}

/* ==========================================================================
 * 3. Div Operator (f32, s8 with optional LUT, s16)
 * ========================================================================== */

// esp-dl compiles with -ffast-math (-ffinite-math-only -freciprocal-math):
// inspect IEEE-754 bits instead of std::isnormal, and keep the cold exact-division
// fallback out of -ffast-math so GCC cannot hoist 1.0f / b back out of the loop.
static inline bool float_is_normal(float v)
{
    const uint32_t exp = tool::float_bits(v) & UINT32_C(0x7f800000);
    return exp != 0 && exp != UINT32_C(0x7f800000);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-fast-math")))
#endif
static void
div_f32_n1_exact(float *out, const float *in0, float b, int32_t n)
{
    for (int32_t i = 0; i < n; ++i) {
        out[i] = in0[i] / b;
    }
}

template <typename T, ElemwiseBcast Mode>
void elemwise_c_div(void *args)
{
    const ElemwiseArgs *a = static_cast<const ElemwiseArgs *>(args);
    if constexpr (std::is_same_v<T, float>) {
        elemwise_c_run<T, T>(a, [](T *out, const T *in0, const T *in1, const ElemwiseArgs *ea) {
            const int32_t n = ea->output_d0;
            if constexpr (Mode == ElemwiseBcast::_N1) {
                const float b = in1[0];
                if (__builtin_expect(float_is_normal(b), 1)) {
                    const float inv_b = 1.0f / b;
                    if (__builtin_expect(float_is_normal(inv_b), 1)) {
                        for (int32_t i = 0; i < n; ++i) {
                            out[i] = in0[i] * inv_b;
                        }
                        return;
                    }
                }
                div_f32_n1_exact(out, in0, b, n);
            } else if constexpr (Mode == ElemwiseBcast::_1N) {
                const float a0 = in0[0];
                for (int32_t i = 0; i < n; ++i) {
                    out[i] = a0 / in1[i];
                }
            } else {
                for (int32_t i = 0; i < n; ++i) {
                    out[i] = in0[i] / in1[i];
                }
            }
        });
    } else {
        if constexpr (std::is_same_v<T, int8_t> && (Mode == ElemwiseBcast::_N1 || Mode == ElemwiseBcast::_1N)) {
            if (a->table) {
                elemwise_c_run<T, T>(a, [](T *out, const T *in0, const T *in1, const ElemwiseArgs *ea) {
                    const int32_t n = ea->output_d0;
                    const int8_t *table = ea->table;
                    const T *src = (Mode == ElemwiseBcast::_N1) ? in0 : in1;
                    for (int32_t i = 0; i < n; ++i) {
                        out[i] = table[src[i] + 128];
                    }
                });
                return;
            }
        }

        elemwise_c_run<T, T>(a, [](T *out, const T *in0, const T *in1, const ElemwiseArgs *ea) {
            const int32_t n = ea->output_d0;
            const float rescale = ea->output_rescale;
            // Safe bound: max(|in|) * scale <= 2^30 < INT32_MAX (guaranteed finite, no int32 UB).
            constexpr uint32_t kSafeScaleBits = sizeof(T) == 1 ? UINT32_C(0x4b000000) : UINT32_C(0x47000000);
            if constexpr (Mode == ElemwiseBcast::_N1) {
                const T b = in1[0];
                if (__builtin_expect(b != 0, 1)) {
                    const float r_div_b = rescale / b;
                    if (__builtin_expect((tool::float_bits(r_div_b) & UINT32_C(0x7fffffff)) < kSafeScaleBits, 1)) {
                        for (int32_t i = 0; i < n; ++i) {
                            tool::truncate<int32_t>(out[i], tool::round(in0[i] * r_div_b));
                        }
                    } else {
                        for (int32_t i = 0; i < n; ++i) {
                            out[i] = tool::round_and_saturate<T>(in0[i] * r_div_b);
                        }
                    }
                } else {
                    for (int32_t i = 0; i < n; ++i) {
                        const T x = in0[i];
                        out[i] =
                            (x == 0) ? 0 : ((x > 0) ? std::numeric_limits<T>::max() : std::numeric_limits<T>::min());
                    }
                }
            } else if constexpr (Mode == ElemwiseBcast::_1N) {
                const T a0 = in0[0];
                if (__builtin_expect(a0 == 0, 0)) {
                    std::memset(out, 0, static_cast<size_t>(n) * sizeof(T));
                } else {
                    const float a_mul_r = a0 * rescale;
                    const T inf_val = (a0 > 0) ? std::numeric_limits<T>::max() : std::numeric_limits<T>::min();
                    // |b| >= 1 -> |a_mul_r / b| <= |a_mul_r| < 2^30 < INT32_MAX.
                    if (__builtin_expect((tool::float_bits(a_mul_r) & UINT32_C(0x7fffffff)) < UINT32_C(0x4e800000),
                                         1)) {
                        for (int32_t i = 0; i < n; ++i) {
                            const T b = in1[i];
                            if (__builtin_expect(b == 0, 0)) {
                                out[i] = inf_val;
                            } else {
                                tool::truncate<int32_t>(out[i], tool::round(a_mul_r / b));
                            }
                        }
                    } else {
                        for (int32_t i = 0; i < n; ++i) {
                            const T b = in1[i];
                            if (__builtin_expect(b == 0, 0)) {
                                out[i] = inf_val;
                            } else {
                                out[i] = tool::round_and_saturate<T>(a_mul_r / b);
                            }
                        }
                    }
                }
            } else {
                // |y| >= 1 -> |x * rescale / y| <= |x| * |rescale| <= 2^30 < INT32_MAX.
                if (__builtin_expect((tool::float_bits(rescale) & UINT32_C(0x7fffffff)) < kSafeScaleBits, 1)) {
                    for (int32_t i = 0; i < n; ++i) {
                        const T x = in0[i];
                        const T y = in1[i];
                        if (__builtin_expect(x == 0, 0)) {
                            out[i] = 0;
                        } else if (__builtin_expect(y == 0, 0)) {
                            out[i] = (x > 0) ? std::numeric_limits<T>::max() : std::numeric_limits<T>::min();
                        } else {
                            tool::truncate<int32_t>(out[i], tool::round(x * rescale / y));
                        }
                    }
                } else {
                    for (int32_t i = 0; i < n; ++i) {
                        const T x = in0[i];
                        const T y = in1[i];
                        if (__builtin_expect(x == 0, 0)) {
                            out[i] = 0;
                        } else if (__builtin_expect(y == 0, 0)) {
                            out[i] = (x > 0) ? std::numeric_limits<T>::max() : std::numeric_limits<T>::min();
                        } else {
                            out[i] = tool::round_and_saturate<T>(x * rescale / y);
                        }
                    }
                }
            }
        });
    }
}

/* ==========================================================================
 * 4. Pow & Mod Operators (f32, s8, s16)
 * ========================================================================== */

template <bool IsPow, typename T, ElemwiseBcast Mode>
static inline void elemwise_c_pow_mod_impl(ElemwiseArgs *a)
{
    if constexpr (std::is_same_v<T, float>) {
        elemwise_c_run<T, T>(a, [](T *out, const T *in0, const T *in1, const ElemwiseArgs *ea) {
            auto eval_f = [](float x, float y) -> float {
                if constexpr (IsPow) {
                    return powf(x, y);
                } else {
                    // C99 / IEEE-754 / ONNX Mod(fmod=1): fmodf(x, ±0.0f) returns NaN.
                    return fmodf(x, y);
                }
            };
            const int32_t n = ea->output_d0;
            if constexpr (Mode == ElemwiseBcast::_N1) {
                const float b = in1[0];
                for (int32_t i = 0; i < n; ++i) {
                    out[i] = eval_f(in0[i], b);
                }
            } else if constexpr (Mode == ElemwiseBcast::_1N) {
                const float a0 = in0[0];
                for (int32_t i = 0; i < n; ++i) {
                    out[i] = eval_f(a0, in1[i]);
                }
            } else {
                for (int32_t i = 0; i < n; ++i) {
                    out[i] = eval_f(in0[i], in1[i]);
                }
            }
        });
    } else {
        a->input0_scale = dl::pow2_f32(a->input0_exp);
        a->input1_scale = dl::pow2_f32(a->input1_exp);
        a->output_rescale = dl::inv_pow2_f32(a->output_exp);
        elemwise_c_run<T, T>(a, [](T *out, const T *in0, const T *in1, const ElemwiseArgs *ea) {
            auto eval_f = [](float x, float y) -> float {
                if constexpr (IsPow) {
                    return powf(x, y);
                } else {
                    return fmodf(x, y);
                }
            };
            const int32_t n = ea->output_d0;
            const float s0 = ea->input0_scale;
            const float s1 = ea->input1_scale;
            const float rescale = ea->output_rescale;
            // For Mod: |fmodf(a, b) * rescale| < |b * rescale|. When scales are well below FLT_MAX
            // (|s0|, |s1| < 2^111 -> in*scale finite) and max(|b * rescale|) < 2^30 < INT32_MAX,
            // result * rescale is guaranteed finite and safe for direct tool::round + tool::truncate.
            constexpr uint32_t kSafeInputScaleBits = UINT32_C(0x77000000);
            constexpr uint32_t kSafeModScaleBits = sizeof(T) == 1 ? UINT32_C(0x4b000000) : UINT32_C(0x47000000);
            const bool inputs_finite = !IsPow && (tool::float_bits(s0) & UINT32_C(0x7fffffff)) < kSafeInputScaleBits &&
                (tool::float_bits(s1) & UINT32_C(0x7fffffff)) < kSafeInputScaleBits;
            if constexpr (Mode == ElemwiseBcast::_N1) {
                if constexpr (!IsPow) {
                    if (__builtin_expect(in1[0] == 0, 0)) {
                        std::memset(out, 0, static_cast<size_t>(n) * sizeof(T));
                        return;
                    }
                }
                const float b = in1[0] * s1;
                if constexpr (!IsPow) {
                    if (__builtin_expect(inputs_finite &&
                                             (tool::float_bits(b * rescale) & UINT32_C(0x7fffffff)) <
                                                 UINT32_C(0x4e800000),
                                         1)) {
                        for (int32_t i = 0; i < n; ++i) {
                            const float res = fmodf(in0[i] * s0, b);
                            tool::truncate<int32_t>(out[i], tool::round(res * rescale));
                        }
                        return;
                    }
                }
                for (int32_t i = 0; i < n; ++i) {
                    const float res = eval_f(in0[i] * s0, b);
                    out[i] = tool::round_and_saturate<T>(res * rescale);
                }
            } else if constexpr (Mode == ElemwiseBcast::_1N) {
                const float a0 = in0[0] * s0;
                if constexpr (!IsPow) {
                    if (__builtin_expect(inputs_finite &&
                                             (tool::float_bits(s1 * rescale) & UINT32_C(0x7fffffff)) <
                                                 kSafeModScaleBits,
                                         1)) {
                        for (int32_t i = 0; i < n; ++i) {
                            const T raw_b = in1[i];
                            if (__builtin_expect(raw_b == 0, 0)) {
                                out[i] = 0;
                                continue;
                            }
                            const float res = fmodf(a0, raw_b * s1);
                            tool::truncate<int32_t>(out[i], tool::round(res * rescale));
                        }
                        return;
                    }
                }
                for (int32_t i = 0; i < n; ++i) {
                    const T raw_b = in1[i];
                    if constexpr (!IsPow) {
                        if (__builtin_expect(raw_b == 0, 0)) {
                            out[i] = 0;
                            continue;
                        }
                    }
                    const float res = eval_f(a0, raw_b * s1);
                    out[i] = tool::round_and_saturate<T>(res * rescale);
                }
            } else {
                if constexpr (!IsPow) {
                    if (__builtin_expect(inputs_finite &&
                                             (tool::float_bits(s1 * rescale) & UINT32_C(0x7fffffff)) <
                                                 kSafeModScaleBits,
                                         1)) {
                        for (int32_t i = 0; i < n; ++i) {
                            const T raw_a = in0[i];
                            const T raw_b = in1[i];
                            if (__builtin_expect(raw_b == 0, 0)) {
                                out[i] = 0;
                                continue;
                            }
                            const float res = fmodf(raw_a * s0, raw_b * s1);
                            tool::truncate<int32_t>(out[i], tool::round(res * rescale));
                        }
                        return;
                    }
                }
                for (int32_t i = 0; i < n; ++i) {
                    const T raw_a = in0[i];
                    const T raw_b = in1[i];
                    if constexpr (!IsPow) {
                        if (__builtin_expect(raw_b == 0, 0)) {
                            out[i] = 0;
                            continue;
                        }
                    }
                    const float res = eval_f(raw_a * s0, raw_b * s1);
                    out[i] = tool::round_and_saturate<T>(res * rescale);
                }
            }
        });
    }
}

template <typename T, ElemwiseBcast Mode>
void elemwise_c_pow(void *args)
{
    elemwise_c_pow_mod_impl<true, T, Mode>(static_cast<ElemwiseArgs *>(args));
}

template <typename T, ElemwiseBcast Mode>
void elemwise_c_mod(void *args)
{
    elemwise_c_pow_mod_impl<false, T, Mode>(static_cast<ElemwiseArgs *>(args));
}

/* ==========================================================================
 * Explicit Instantiations
 * ========================================================================== */

#define DL_INST_DIRECT_2(Op, OutT, InT)                                                           \
    template void elemwise_c_direct<ElemwiseDirectOp::Op, OutT, InT, ElemwiseBcast::_NN>(void *); \
    template void elemwise_c_direct<ElemwiseDirectOp::Op, OutT, InT, ElemwiseBcast::_N1>(void *);

#define DL_INST_DIRECT_3(Op, OutT, InT) \
    DL_INST_DIRECT_2(Op, OutT, InT)     \
    template void elemwise_c_direct<ElemwiseDirectOp::Op, OutT, InT, ElemwiseBcast::_1N>(void *);

#define DL_INST_MUL_2(T)                                         \
    template void elemwise_c_mul<T, ElemwiseBcast::_NN>(void *); \
    template void elemwise_c_mul<T, ElemwiseBcast::_N1>(void *);

#define DL_INST_OP_3(Fn, T)                          \
    template void Fn<T, ElemwiseBcast::_NN>(void *); \
    template void Fn<T, ElemwiseBcast::_N1>(void *); \
    template void Fn<T, ElemwiseBcast::_1N>(void *);

// Float32 paths for Add, Sub, Mul, Equal, Greater, GreaterOrEqual, Min, Max (used on all targets)
DL_INST_DIRECT_2(Add, float, float)
DL_INST_DIRECT_3(Sub, float, float)
DL_INST_MUL_2(float)
DL_INST_DIRECT_2(Equal, bool, float)
DL_INST_DIRECT_3(Greater, bool, float)
DL_INST_DIRECT_3(GreaterOrEqual, bool, float)
DL_INST_DIRECT_2(Min, float, float)
DL_INST_DIRECT_2(Max, float, float)

// Div, Pow, Mod (used on all targets for s8, s16, f32)
DL_INST_OP_3(elemwise_c_div, int8_t)
DL_INST_OP_3(elemwise_c_div, int16_t)
DL_INST_OP_3(elemwise_c_div, float)

DL_INST_OP_3(elemwise_c_pow, int8_t)
DL_INST_OP_3(elemwise_c_pow, int16_t)
DL_INST_OP_3(elemwise_c_pow, float)

DL_INST_OP_3(elemwise_c_mod, int8_t)
DL_INST_OP_3(elemwise_c_mod, int16_t)
DL_INST_OP_3(elemwise_c_mod, float)

// Add, Sub, Mul, Equal, Greater, GreaterOrEqual, And, Or, Xor, Min, Max s8/s16 (covered by PIE on P4 and S3)
#if !(CONFIG_PIE_V2_BOOST || CONFIG_PIE_V1_BOOST)
DL_INST_DIRECT_2(Add, int8_t, int8_t)
DL_INST_DIRECT_2(Add, int16_t, int16_t)
DL_INST_DIRECT_3(Sub, int8_t, int8_t)
DL_INST_DIRECT_3(Sub, int16_t, int16_t)
DL_INST_MUL_2(int8_t)
DL_INST_MUL_2(int16_t)
DL_INST_DIRECT_2(Equal, bool, int8_t)
DL_INST_DIRECT_2(Equal, bool, int16_t)
DL_INST_DIRECT_3(Greater, bool, int8_t)
DL_INST_DIRECT_3(Greater, bool, int16_t)
DL_INST_DIRECT_3(GreaterOrEqual, bool, int8_t)
DL_INST_DIRECT_3(GreaterOrEqual, bool, int16_t)
DL_INST_DIRECT_2(And, uint8_t, uint8_t)
DL_INST_DIRECT_2(Or, uint8_t, uint8_t)
DL_INST_DIRECT_2(Xor, uint8_t, uint8_t)
DL_INST_DIRECT_2(Min, int8_t, int8_t)
DL_INST_DIRECT_2(Min, int16_t, int16_t)
DL_INST_DIRECT_2(Max, int8_t, int8_t)
DL_INST_DIRECT_2(Max, int16_t, int16_t)
#endif

#undef DL_INST_DIRECT_2
#undef DL_INST_DIRECT_3
#undef DL_INST_MUL_2
#undef DL_INST_OP_3

} // namespace base
} // namespace dl
