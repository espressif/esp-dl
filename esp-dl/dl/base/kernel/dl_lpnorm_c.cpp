#include "dl_lpnorm_c.hpp"
#include "dl_tool.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace dl {
namespace base {

template <int P>
void lpnorm_c_ir_f32(void *args_ptr)
{
    const LpNormArgs &args = *static_cast<const LpNormArgs *>(args_ptr);
    const int outer_num = args.outer_num;
    const int n = args.reduce_len;
    const uint8_t *in_base = static_cast<const uint8_t *>(args.input_element);
    uint8_t *out_base = static_cast<uint8_t *>(args.output_element);
    const int outer_step = args.outer_stride_bytes;

    for (int o = 0; o < outer_num; ++o) {
        const float *__restrict__ x_row = reinterpret_cast<const float *>(in_base + o * outer_step);
        float *__restrict__ y_row = reinterpret_cast<float *>(out_base + o * outer_step);

        float acc = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float v = x_row[j];
            if constexpr (P == 1) {
                acc += fabsf(v);
            } else {
                acc += v * v;
            }
        }

        if (acc > 0.0f) {
            const float inv_norm = (P == 1) ? (1.0f / acc) : (1.0f / sqrtf(acc));
            for (int j = 0; j < n; ++j) {
                y_row[j] = x_row[j] * inv_norm;
            }
        } else {
            memset(y_row, 0, static_cast<size_t>(n) * sizeof(float));
        }
    }
}

template <int P>
void lpnorm_c_ik_f32(void *args_ptr)
{
    const LpNormArgs &args = *static_cast<const LpNormArgs *>(args_ptr);
    const int outer_num = args.outer_num;
    const int reduce_len = args.reduce_len;
    const int inner_stride = args.inner_stride;
    const int row_step = args.row_stride_bytes;
    const int outer_step = args.outer_stride_bytes;
    const uint8_t *in_base = static_cast<const uint8_t *>(args.input_element);
    uint8_t *out_base = static_cast<uint8_t *>(args.output_element);

    auto finish_inv = [](float v) -> float {
        if (v > 0.0f) {
            return (P == 1) ? (1.0f / v) : (1.0f / sqrtf(v));
        }
        return 0.0f;
    };

    constexpr int kTile = 8;
    float acc[kTile];

    for (int o = 0; o < outer_num; ++o) {
        const uint8_t *in_outer = in_base + o * outer_step;
        uint8_t *out_outer = out_base + o * outer_step;

        for (int c0 = 0; c0 < inner_stride; c0 += kTile) {
            const int tw = std::min(kTile, inner_stride - c0);
            const uint8_t *in_tile = in_outer + static_cast<size_t>(c0) * sizeof(float);
            uint8_t *out_tile = out_outer + static_cast<size_t>(c0) * sizeof(float);

            if (tw == 8) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                const uint8_t *in_p = in_tile;
                for (int r = 0; r < reduce_len; ++r) {
                    const float *__restrict__ x = reinterpret_cast<const float *>(in_p);
                    if constexpr (P == 1) {
                        a0 += fabsf(x[0]);
                        a1 += fabsf(x[1]);
                        a2 += fabsf(x[2]);
                        a3 += fabsf(x[3]);
                        a4 += fabsf(x[4]);
                        a5 += fabsf(x[5]);
                        a6 += fabsf(x[6]);
                        a7 += fabsf(x[7]);
                    } else {
                        a0 += x[0] * x[0];
                        a1 += x[1] * x[1];
                        a2 += x[2] * x[2];
                        a3 += x[3] * x[3];
                        a4 += x[4] * x[4];
                        a5 += x[5] * x[5];
                        a6 += x[6] * x[6];
                        a7 += x[7] * x[7];
                    }
                    in_p += row_step;
                }
                a0 = finish_inv(a0);
                a1 = finish_inv(a1);
                a2 = finish_inv(a2);
                a3 = finish_inv(a3);
                a4 = finish_inv(a4);
                a5 = finish_inv(a5);
                a6 = finish_inv(a6);
                a7 = finish_inv(a7);
                in_p = in_tile;
                uint8_t *out_p = out_tile;
                for (int r = 0; r < reduce_len; ++r) {
                    const float *__restrict__ x = reinterpret_cast<const float *>(in_p);
                    float *__restrict__ y = reinterpret_cast<float *>(out_p);
                    y[0] = x[0] * a0;
                    y[1] = x[1] * a1;
                    y[2] = x[2] * a2;
                    y[3] = x[3] * a3;
                    y[4] = x[4] * a4;
                    y[5] = x[5] * a5;
                    y[6] = x[6] * a6;
                    y[7] = x[7] * a7;
                    in_p += row_step;
                    out_p += row_step;
                }
            } else if (tw == 4) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                const uint8_t *in_p = in_tile;
                for (int r = 0; r < reduce_len; ++r) {
                    const float *__restrict__ x = reinterpret_cast<const float *>(in_p);
                    if constexpr (P == 1) {
                        a0 += fabsf(x[0]);
                        a1 += fabsf(x[1]);
                        a2 += fabsf(x[2]);
                        a3 += fabsf(x[3]);
                    } else {
                        a0 += x[0] * x[0];
                        a1 += x[1] * x[1];
                        a2 += x[2] * x[2];
                        a3 += x[3] * x[3];
                    }
                    in_p += row_step;
                }
                a0 = finish_inv(a0);
                a1 = finish_inv(a1);
                a2 = finish_inv(a2);
                a3 = finish_inv(a3);
                in_p = in_tile;
                uint8_t *out_p = out_tile;
                for (int r = 0; r < reduce_len; ++r) {
                    const float *__restrict__ x = reinterpret_cast<const float *>(in_p);
                    float *__restrict__ y = reinterpret_cast<float *>(out_p);
                    y[0] = x[0] * a0;
                    y[1] = x[1] * a1;
                    y[2] = x[2] * a2;
                    y[3] = x[3] * a3;
                    in_p += row_step;
                    out_p += row_step;
                }
            } else {
                for (int c = 0; c < tw; ++c) {
                    acc[c] = 0.0f;
                }

                const uint8_t *in_p = in_tile;
                for (int r = 0; r < reduce_len; ++r) {
                    const float *__restrict__ x_row = reinterpret_cast<const float *>(in_p);
                    for (int c = 0; c < tw; ++c) {
                        const float v = x_row[c];
                        if constexpr (P == 1) {
                            acc[c] += fabsf(v);
                        } else {
                            acc[c] += v * v;
                        }
                    }
                    in_p += row_step;
                }

                for (int c = 0; c < tw; ++c) {
                    acc[c] = finish_inv(acc[c]);
                }

                in_p = in_tile;
                uint8_t *out_p = out_tile;
                for (int r = 0; r < reduce_len; ++r) {
                    const float *__restrict__ x_row = reinterpret_cast<const float *>(in_p);
                    float *__restrict__ y_row = reinterpret_cast<float *>(out_p);
                    for (int c = 0; c < tw; ++c) {
                        y_row[c] = x_row[c] * acc[c];
                    }
                    in_p += row_step;
                    out_p += row_step;
                }
            }
        }
    }
}

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
static inline void decompose_lpnorm_scale(float g, int16_t &m_out, int &shift_out)
{
    const uint32_t bits = tool::float_bits(g);
    const uint32_t abs_bits = bits & UINT32_C(0x7fffffff);
    if ((bits & UINT32_C(0x80000000)) != 0 || abs_bits == 0 || abs_bits > UINT32_C(0x7f800000)) {
        m_out = 0;
        shift_out = 0;
        return;
    }
    if (abs_bits == UINT32_C(0x7f800000)) {
        m_out = 32767;
        shift_out = 0;
        return;
    }
    int exp_ieee = static_cast<int>((bits >> 23) & 0xFF);
    int32_t m_row = static_cast<int32_t>((((bits >> 8) & 0x7FFF) | 0x8000) + 1) >> 1;
    if (m_row == 32768) {
        m_row = 16384;
        ++exp_ieee;
    }
    int shift = 141 - exp_ieee; // 15 - (exp_ieee - 126)
    if (shift < 0) {
        m_row = 32767;
        shift = 0;
    } else if (shift > 31) {
        shift = 31;
    }
    m_out = static_cast<int16_t>(m_row);
    shift_out = shift;
}

template <typename T, int P>
void lpnorm_c_ir_quant(void *args_ptr)
{
    const LpNormArgs &args = *static_cast<const LpNormArgs *>(args_ptr);
    const int outer_num = args.outer_num;
    const int n = args.reduce_len;
    const float out_scale = args.out_scale;
    const uint8_t *in_base = static_cast<const uint8_t *>(args.input_element);
    uint8_t *out_base = static_cast<uint8_t *>(args.output_element);
    const int outer_step = args.outer_stride_bytes;

    // Max exact uint32_t accumulation length before overflow:
    // - int8_t  P==1: 128 * 33,554,431 <= UINT32_MAX (use 16,777,215)
    // - int8_t  P==2: 16384 * 262,143  <= UINT32_MAX (use 131,072)
    // - int16_t P==1: 32768 * 131,071  <= UINT32_MAX (use 65,535)
    constexpr int kMaxU32Len = (sizeof(T) == 1) ? ((P == 1) ? 16777215 : 131072) : ((P == 1) ? 65535 : 0);
    const bool use_u32 = (kMaxU32Len > 0) && (n <= kMaxU32Len);

    for (int o = 0; o < outer_num; ++o) {
        const T *__restrict__ x_row = reinterpret_cast<const T *>(in_base + o * outer_step);
        T *__restrict__ y_row = reinterpret_cast<T *>(out_base + o * outer_step);

        float acc_f = 0.0f;
        bool is_zero = false;
        if (use_u32) {
            uint32_t acc32 = 0;
            for (int j = 0; j < n; ++j) {
                const int32_t v = x_row[j];
                if constexpr (P == 1) {
                    acc32 += static_cast<uint32_t>((v < 0) ? -v : v);
                } else {
                    acc32 += static_cast<uint32_t>(v * v);
                }
            }
            is_zero = (acc32 == 0);
            acc_f = static_cast<float>(acc32);
        } else {
            uint64_t acc64 = 0;
            for (int j = 0; j < n; ++j) {
                const int32_t v = x_row[j];
                if constexpr (P == 1) {
                    acc64 += static_cast<uint32_t>((v < 0) ? -v : v);
                } else {
                    acc64 += static_cast<uint32_t>(v * v);
                }
            }
            is_zero = (acc64 == 0);
            acc_f = tool::u64_to_f32(acc64);
        }

        if (is_zero) {
            memset(y_row, 0, static_cast<size_t>(n) * sizeof(T));
            continue;
        }

        const float norm = (P == 1) ? acc_f : sqrtf(acc_f);
        int16_t m_row = 0;
        int shift = 0;
        decompose_lpnorm_scale(out_scale / norm, m_row, shift);
        const int32_t m32 = static_cast<int32_t>(m_row);

        if (shift == 0) {
            for (int j = 0; j < n; ++j) {
                T out_val = 0;
                tool::truncate(out_val, static_cast<int32_t>(x_row[j]) * m32);
                y_row[j] = out_val;
            }
        } else {
            // |x * m| <= 32768 * 32767 and half <= 2^30 -> x*m + half <= INT32_MAX (never overflows).
            const tool::RightShiftRounder<int32_t, true> rounder(shift);
            for (int j = 0; j < n; ++j) {
                T out_val = 0;
                tool::truncate(out_val, rounder(static_cast<int32_t>(x_row[j]) * m32));
                y_row[j] = out_val;
            }
        }
    }
}

template <typename T, int P>
void lpnorm_c_ik_quant(void *args_ptr)
{
    const LpNormArgs &args = *static_cast<const LpNormArgs *>(args_ptr);
    const int outer_num = args.outer_num;
    const int reduce_len = args.reduce_len;
    const int inner_stride = args.inner_stride;
    const int row_step = args.row_stride_bytes;
    const int outer_step = args.outer_stride_bytes;
    const float out_scale = args.out_scale;
    const uint8_t *in_base = static_cast<const uint8_t *>(args.input_element);
    uint8_t *out_base = static_cast<uint8_t *>(args.output_element);

    // Tile size matches 128-bit SIMD lane width (s8: 16, s16: 8) and dual-core inner_stride splitting.
    // Each channel keeps its own full 15-bit multiplier and per-channel right shift (matching ESP32-P4
    // ESP.SRCMB.*.Q.QACC, with zero tile-shift truncation). Rounding honors CONFIG_ROUND_HALF_EVEN_ENABLED.
    // Inner hot loops use 4-channel register blocking (2-channel for u64) with unroll disabled
    // so GCC -O3 does not fully unroll kTile=16 into register spills and 7KB Flash cache thrashing.
    constexpr int kTile = static_cast<int>(16 / sizeof(T));
    constexpr int kMaxU32Len = (sizeof(T) == 1) ? ((P == 1) ? 16777215 : 131072) : ((P == 1) ? 65535 : 0);
    const bool use_u32 = (kMaxU32Len > 0) && (reduce_len <= kMaxU32Len);

    auto elem_term = [](T raw) -> uint32_t {
        const int32_t v = raw;
        if constexpr (P == 1) {
            return static_cast<uint32_t>((v < 0) ? -v : v);
        } else {
            return static_cast<uint32_t>(v * v);
        }
    };

    union {
        uint32_t u32[kTile];
        uint64_t u64[kTile];
    } acc;
    int16_t m_tile[kTile];
    int s_arr[kTile];

    for (int o = 0; o < outer_num; ++o) {
        const uint8_t *in_outer = in_base + o * outer_step;
        uint8_t *out_outer = out_base + o * outer_step;

        for (int c0 = 0; c0 < inner_stride; c0 += kTile) {
            const int tw = std::min(kTile, inner_stride - c0);
            const uint8_t *in_tile = in_outer + static_cast<size_t>(c0) * sizeof(T);
            uint8_t *out_tile = out_outer + static_cast<size_t>(c0) * sizeof(T);

            if (use_u32) {
                int c = 0;
                DL_NO_UNROLL
                for (; c + 4 <= tw; c += 4) {
                    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    const uint8_t *in_p = in_tile + static_cast<size_t>(c) * sizeof(T);
                    DL_NO_UNROLL
                    for (int r = 0; r < reduce_len; ++r) {
                        const T *__restrict__ x = reinterpret_cast<const T *>(in_p);
                        a0 += elem_term(x[0]);
                        a1 += elem_term(x[1]);
                        a2 += elem_term(x[2]);
                        a3 += elem_term(x[3]);
                        in_p += row_step;
                    }
                    acc.u32[c] = a0;
                    acc.u32[c + 1] = a1;
                    acc.u32[c + 2] = a2;
                    acc.u32[c + 3] = a3;
                }
                DL_NO_UNROLL
                for (; c < tw; ++c) {
                    uint32_t a0 = 0;
                    const uint8_t *in_p = in_tile + static_cast<size_t>(c) * sizeof(T);
                    DL_NO_UNROLL
                    for (int r = 0; r < reduce_len; ++r) {
                        a0 += elem_term(*reinterpret_cast<const T *>(in_p));
                        in_p += row_step;
                    }
                    acc.u32[c] = a0;
                }
                DL_NO_UNROLL
                for (int ci = 0; ci < tw; ++ci) {
                    if (acc.u32[ci] > 0) {
                        const float norm =
                            (P == 1) ? static_cast<float>(acc.u32[ci]) : sqrtf(static_cast<float>(acc.u32[ci]));
                        decompose_lpnorm_scale(out_scale / norm, m_tile[ci], s_arr[ci]);
                    } else {
                        m_tile[ci] = 0;
                        s_arr[ci] = 31;
                    }
                }
            } else {
                int c = 0;
                DL_NO_UNROLL
                for (; c + 2 <= tw; c += 2) {
                    uint64_t a0 = 0, a1 = 0;
                    const uint8_t *in_p = in_tile + static_cast<size_t>(c) * sizeof(T);
                    DL_NO_UNROLL
                    for (int r = 0; r < reduce_len; ++r) {
                        const T *__restrict__ x = reinterpret_cast<const T *>(in_p);
                        a0 += elem_term(x[0]);
                        a1 += elem_term(x[1]);
                        in_p += row_step;
                    }
                    acc.u64[c] = a0;
                    acc.u64[c + 1] = a1;
                }
                DL_NO_UNROLL
                for (; c < tw; ++c) {
                    uint64_t a0 = 0;
                    const uint8_t *in_p = in_tile + static_cast<size_t>(c) * sizeof(T);
                    DL_NO_UNROLL
                    for (int r = 0; r < reduce_len; ++r) {
                        a0 += elem_term(*reinterpret_cast<const T *>(in_p));
                        in_p += row_step;
                    }
                    acc.u64[c] = a0;
                }
                DL_NO_UNROLL
                for (int ci = 0; ci < tw; ++ci) {
                    if (acc.u64[ci] > 0) {
                        const float acc_f = tool::u64_to_f32(acc.u64[ci]);
                        const float norm = (P == 1) ? acc_f : sqrtf(acc_f);
                        decompose_lpnorm_scale(out_scale / norm, m_tile[ci], s_arr[ci]);
                    } else {
                        m_tile[ci] = 0;
                        s_arr[ci] = 31;
                    }
                }
            }

            auto write_one_ch = [&](int c) {
                const int32_t m0 = m_tile[c];
                const int s0 = s_arr[c];
                const size_t byte_off = static_cast<size_t>(c) * sizeof(T);
                const uint8_t *in_p = in_tile + byte_off;
                uint8_t *out_p = out_tile + byte_off;
                if (s0 == 0) {
                    DL_NO_UNROLL
                    for (int r = 0; r < reduce_len; ++r) {
                        T o0 = 0;
                        tool::truncate(o0, static_cast<int32_t>(*reinterpret_cast<const T *>(in_p)) * m0);
                        *reinterpret_cast<T *>(out_p) = o0;
                        in_p += row_step;
                        out_p += row_step;
                    }
                } else {
                    const tool::RightShiftRounder<int32_t, true> rounder(s0);
                    DL_NO_UNROLL
                    for (int r = 0; r < reduce_len; ++r) {
                        T o0 = 0;
                        tool::truncate(o0, rounder(static_cast<int32_t>(*reinterpret_cast<const T *>(in_p)) * m0));
                        *reinterpret_cast<T *>(out_p) = o0;
                        in_p += row_step;
                        out_p += row_step;
                    }
                }
            };

            int c = 0;
            DL_NO_UNROLL
            for (; c + 4 <= tw; c += 4) {
                const int s0 = s_arr[c];
                if (s0 > 0 && s_arr[c + 1] == s0 && s_arr[c + 2] == s0 && s_arr[c + 3] == s0) {
                    const int32_t m0 = m_tile[c];
                    const int32_t m1 = m_tile[c + 1];
                    const int32_t m2 = m_tile[c + 2];
                    const int32_t m3 = m_tile[c + 3];
                    const tool::RightShiftRounder<int32_t, true> rounder(s0);
                    const size_t byte_off = static_cast<size_t>(c) * sizeof(T);
                    const uint8_t *in_p = in_tile + byte_off;
                    uint8_t *out_p = out_tile + byte_off;
                    DL_NO_UNROLL
                    for (int r = 0; r < reduce_len; ++r) {
                        const T *__restrict__ x = reinterpret_cast<const T *>(in_p);
                        T *__restrict__ y = reinterpret_cast<T *>(out_p);
                        T o0 = 0, o1 = 0, o2 = 0, o3 = 0;
                        tool::truncate(o0, rounder(static_cast<int32_t>(x[0]) * m0));
                        tool::truncate(o1, rounder(static_cast<int32_t>(x[1]) * m1));
                        tool::truncate(o2, rounder(static_cast<int32_t>(x[2]) * m2));
                        tool::truncate(o3, rounder(static_cast<int32_t>(x[3]) * m3));
                        y[0] = o0;
                        y[1] = o1;
                        y[2] = o2;
                        y[3] = o3;
                        in_p += row_step;
                        out_p += row_step;
                    }
                } else {
                    for (int k = 0; k < 4; ++k) {
                        write_one_ch(c + k);
                    }
                }
            }
            DL_NO_UNROLL
            for (; c < tw; ++c) {
                write_one_ch(c);
            }
        }
    }
}
#endif

template void lpnorm_c_ir_f32<1>(void *);
template void lpnorm_c_ir_f32<2>(void *);
template void lpnorm_c_ik_f32<1>(void *);
template void lpnorm_c_ik_f32<2>(void *);

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
template void lpnorm_c_ir_quant<int8_t, 1>(void *);
template void lpnorm_c_ir_quant<int8_t, 2>(void *);
template void lpnorm_c_ik_quant<int8_t, 1>(void *);
template void lpnorm_c_ik_quant<int8_t, 2>(void *);
template void lpnorm_c_ir_quant<int16_t, 1>(void *);
template void lpnorm_c_ir_quant<int16_t, 2>(void *);
template void lpnorm_c_ik_quant<int16_t, 1>(void *);
template void lpnorm_c_ik_quant<int16_t, 2>(void *);
#endif

} // namespace base
} // namespace dl
