#include "dl_layernorm_c.hpp"
#include "dl_tool.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace dl {
namespace base {

void layernorm_c_row_f32(
    float *y_row, const float *x_row, const float *w_ptr, const float *b_ptr, const LayerNormArgs &args)
{
    const int n = args.inner_dim;
    const float inv_n = args.inv_n;

    float mean_val = 0.0f;
    for (int j = 0; j < n; ++j) {
        mean_val += x_row[j];
    }
    mean_val *= inv_n;

    float variance = 0.0f;
    for (int j = 0; j < n; ++j) {
        const float diff = x_row[j] - mean_val;
        variance += diff * diff;
    }
    variance *= inv_n;
    const float inv_std = 1.0f / sqrtf(variance + args.epsilon);

    for (int j = 0; j < n; ++j) {
        const float normalized = (x_row[j] - mean_val) * inv_std;
        const float scaled = w_ptr ? (normalized * w_ptr[j]) : normalized;
        y_row[j] = b_ptr ? (scaled + b_ptr[j]) : scaled;
    }
}

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
namespace {

template <typename T, bool TrackMinMax>
inline void layernorm_sum_sumsq_quant(
    const T *x_row, int n, int64_t &sum_out, int64_t &sumsq_out, int32_t &min_out, int32_t &max_out)
{
    int64_t sum_val = 0;
    uint64_t sumsq_val = 0;
    int32_t min_val = std::numeric_limits<T>::max();
    int32_t max_val = std::numeric_limits<T>::lowest();
    if constexpr (std::is_same_v<T, int8_t>) {
        // 262143 * 128^2 < UINT32_MAX and 262143 * 128 << INT32_MAX.
        int offset = 0;
        while (offset < n) {
            const int chunk_end = std::min(n, offset + 262143);
            int32_t csum = 0;
            uint32_t csq = 0;
            int j = offset;
            for (; j + 3 < chunk_end; j += 4) {
                const int32_t v0 = x_row[j];
                const int32_t v1 = x_row[j + 1];
                const int32_t v2 = x_row[j + 2];
                const int32_t v3 = x_row[j + 3];
                csum += v0 + v1 + v2 + v3;
                csq += static_cast<uint32_t>(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
                if constexpr (TrackMinMax) {
                    const int32_t lo01 = std::min(v0, v1);
                    const int32_t hi01 = std::max(v0, v1);
                    const int32_t lo23 = std::min(v2, v3);
                    const int32_t hi23 = std::max(v2, v3);
                    min_val = std::min(min_val, std::min(lo01, lo23));
                    max_val = std::max(max_val, std::max(hi01, hi23));
                }
            }
            for (; j < chunk_end; ++j) {
                const int32_t v = x_row[j];
                csum += v;
                csq += static_cast<uint32_t>(v * v);
                if constexpr (TrackMinMax) {
                    min_val = std::min(min_val, v);
                    max_val = std::max(max_val, v);
                }
            }
            sum_val += csum;
            sumsq_val += csq;
            offset = chunk_end;
        }
    } else {
        // 65535 * 32768 = 2,147,450,880 <= INT32_MAX; 3 * 32768^2 = 3*2^30 < UINT32_MAX.
        int offset = 0;
        while (offset < n) {
            const int chunk_end = std::min(n, offset + 65535);
            int32_t csum = 0;
            int j = offset;
            for (; j + 2 < chunk_end; j += 3) {
                const int32_t v0 = x_row[j];
                const int32_t v1 = x_row[j + 1];
                const int32_t v2 = x_row[j + 2];
                csum += v0 + v1 + v2;
                const uint32_t blk =
                    static_cast<uint32_t>(v0 * v0) + static_cast<uint32_t>(v1 * v1) + static_cast<uint32_t>(v2 * v2);
                sumsq_val += blk;
                if constexpr (TrackMinMax) {
                    min_val = std::min(min_val, std::min(v0, std::min(v1, v2)));
                    max_val = std::max(max_val, std::max(v0, std::max(v1, v2)));
                }
            }
            for (; j < chunk_end; ++j) {
                const int32_t v = x_row[j];
                csum += v;
                sumsq_val += static_cast<uint32_t>(v * v);
                if constexpr (TrackMinMax) {
                    min_val = std::min(min_val, v);
                    max_val = std::max(max_val, v);
                }
            }
            sum_val += csum;
            offset = chunk_end;
        }
    }
    sum_out = sum_val;
    sumsq_out = static_cast<int64_t>(sumsq_val);
    if constexpr (TrackMinMax) {
        min_out = min_val;
        max_out = max_val;
    }
}

template <typename T, typename R1, typename R2>
inline void layernorm_pass2_fast32(T *y_row,
                                   const T *x_row,
                                   const T *w_ptr,
                                   const T *b_ptr,
                                   int n,
                                   int32_t m_row,
                                   int32_t c_mean,
                                   int32_t b_mul,
                                   const R1 &r1,
                                   const R2 &r2)
{
    if (w_ptr && b_ptr) {
        for (int j = 0; j < n; ++j) {
            const int32_t p = static_cast<int32_t>(x_row[j]) * m_row + c_mean;
            int16_t u = 0;
            tool::truncate(u, r1(p));
            const int32_t acc =
                static_cast<int32_t>(u) * static_cast<int32_t>(w_ptr[j]) + static_cast<int32_t>(b_ptr[j]) * b_mul;
            T out_val = 0;
            tool::truncate(out_val, r2(acc));
            y_row[j] = out_val;
        }
    } else if (w_ptr) {
        for (int j = 0; j < n; ++j) {
            const int32_t p = static_cast<int32_t>(x_row[j]) * m_row + c_mean;
            int16_t u = 0;
            tool::truncate(u, r1(p));
            const int32_t acc = static_cast<int32_t>(u) * static_cast<int32_t>(w_ptr[j]);
            T out_val = 0;
            tool::truncate(out_val, r2(acc));
            y_row[j] = out_val;
        }
    } else if (b_ptr) {
        for (int j = 0; j < n; ++j) {
            const int32_t p = static_cast<int32_t>(x_row[j]) * m_row + c_mean;
            int16_t u = 0;
            tool::truncate(u, r1(p));
            const int32_t acc = static_cast<int32_t>(u) + static_cast<int32_t>(b_ptr[j]) * b_mul;
            T out_val = 0;
            tool::truncate(out_val, r2(acc));
            y_row[j] = out_val;
        }
    } else {
        for (int j = 0; j < n; ++j) {
            const int32_t p = static_cast<int32_t>(x_row[j]) * m_row + c_mean;
            int16_t u = 0;
            tool::truncate(u, r1(p));
            T out_val = 0;
            tool::truncate(out_val, r2(static_cast<int32_t>(u)));
            y_row[j] = out_val;
        }
    }
}

} // namespace

template <typename T>
DL_NO_FP_CONTRACT void layernorm_c_row_quant(
    T *y_row, const T *x_row, const T *w_ptr, const T *b_ptr, const LayerNormArgs &args)
{
    const int n = args.inner_dim;
    constexpr int kBitsPlus1 = std::is_same_v<T, int8_t> ? 9 : 17;

    int64_t sum_val = 0;
    int64_t sumsq_val = 0;
    int32_t min_x = 0;
    int32_t max_x = 0;
    if (n <= 256) {
        layernorm_sum_sumsq_quant<T, false>(x_row, n, sum_val, sumsq_val, min_x, max_x);
    } else {
        layernorm_sum_sumsq_quant<T, true>(x_row, n, sum_val, sumsq_val, min_x, max_x);
    }

    const float mean_q = static_cast<float>(sum_val) * args.inv_n;
    int64_t var_num = static_cast<int64_t>(n) * sumsq_val - sum_val * sum_val;
    if (var_num < 0) {
        var_num = 0;
    }
    const uint64_t vn_u = static_cast<uint64_t>(var_num);
    const float var_num_f = tool::u64_to_f32(vn_u);
    const float var_eps = var_num_f * args.inv_n2_is2 + args.epsilon;
    const float g_std = args.scale_x / sqrtf(var_eps);

    const uint32_t bits = tool::float_bits(g_std);
    int e_std = static_cast<int>((bits >> 23) & 0xFF) - 126;
    int32_t m_row = static_cast<int32_t>((((bits >> 8) & 0x7FFF) | 0x8000) + 1) >> 1;
    if (m_row == 32768) {
        m_row = 16384;
        ++e_std;
    }

    // Scheme B Stage-1 Q4.11 intermediate u (s1_min = 4 - e_std) preserves 11 fractional bits on the
    // fast int16 path for normal rows. Extreme sparse outliers where Stage-1 u falls outside int16
    // (only possible for n > 256 or s1 < s1_min) are detected via exact monotone endpoint bounds and
    // routed to the lossless int32/int64 cold path (bit-exact with P4/S3 PIE and esp-ppq).
    // When 0 <= s_total < s1_min (e.g. scale-free INT16 with e_y = -13), relax the final s1 lower bound
    // to 0 so s1 = s_total, s2 = 0 preserves exact scaling without premature saturation.
    // When s_total < 0 (ultra-low-variance sparse row with fine e_y), set s1 = 0, s2 = max(s_total, -31)
    // and perform exact saturating left shift on the int64 cold path.
    const int s1_min = std::max(0, std::min(4 - e_std, kBitsPlus1));
    const int s_total = static_cast<int>(args.s_total_base) - e_std;
    int s1;
    int s2;
    if (__builtin_expect(s_total >= 0, 1)) {
        s1 = std::max<int>(s1_min, s_total - static_cast<int>(args.s2_max));
        s1 = std::clamp(s1, 0, 31);
        s2 = std::clamp(s_total - s1, 0, 31);
        s1 = std::clamp(s_total - s2, 0, 31);
    } else {
        s1 = 0;
        s2 = std::max(s_total, -31);
    }

    const int32_t c_mean = tool::round(-mean_q * static_cast<float>(m_row));
    // Exact two-tier Stage-1 int16 range check (identical thresholds for HALF_UP and HALF_EVEN):
    //   n <= 256: |z| <= sqrt(255) < 15.97 guarantees |u| <= 32706 whenever s1 >= s1_min.
    //   n >  256: s1 >= 16 guarantees |u| <= 32767 (since |p| < 2^31); for s1 in [0, 15], check
    //             monotone endpoints p(min_x), p(max_x) against [(-32768<<s1)-half, (32767<<s1)+half-1].
    bool stage1_overflow = false;
    if (n <= 256) {
        stage1_overflow = (s1 < s1_min);
    } else if (s1 < 16) {
        const int32_t half = (s1 > 0) ? (1 << (s1 - 1)) : 0;
        const int32_t hi_thresh = (32767 << s1) + (s1 > 0 ? (half - 1) : 0);
        const int32_t lo_thresh = static_cast<int32_t>(static_cast<uint32_t>(-32768) << s1) - half;
        const int32_t p_min = min_x * m_row + c_mean;
        const int32_t p_max = max_x * m_row + c_mean;
        stage1_overflow = (p_max > hi_thresh) || (p_min < lo_thresh);
    }

    // When s2 < 0, acc is left-shifted to the final output scale before adding bias, so bias shift is e_b_minus_y.
    const int delta_b = (s2 >= 0 ? s2 : 0) + static_cast<int>(args.e_b_minus_y);
    constexpr int kBits = std::is_same_v<T, int8_t> ? 8 : 16;
    if (b_ptr && delta_b <= -kBits) {
        // For |b| <= 2^(kBits-1), shift_and_round(b, -delta_b) is identically 0 in both HALF_UP and HALF_EVEN.
        b_ptr = nullptr;
    }
    const int16_t b_mul = (delta_b >= 0 && delta_b <= 14) ? static_cast<int16_t>(1 << delta_b) : 0;

    // Exact 32-bit bounds for fast path (!stage1_overflow && s2 >= 0 && (!b_ptr || b_mul > 0)):
    //   |p|   = |x * m_row + c_mean| <= 65535 * 32767 = 2,147,418,113 <= INT32_MAX
    //           (<= 255 * 32767 < 2^23 for int8_t -> NoOverflow safe up to s1=31;
    //            for int16_t, NoOverflow safe up to s1=16 where half=32768).
    //   |acc| = |u * w + b * b_mul|  <= 2^30 + 2^29 = 1.5 * 2^30 -> NoOverflow safe up to s2=29.
    if (__builtin_expect(!stage1_overflow && s2 >= 0 && (!b_ptr || b_mul > 0), 1)) {
        constexpr int kMaxS1NoOv = std::is_same_v<T, int8_t> ? 31 : 16;
        if (__builtin_expect(s1 >= 1 && s1 <= kMaxS1NoOv && s2 >= 1 && s2 <= 29, 1)) {
            const tool::RightShiftRounder<int32_t, true> r1(s1);
            const tool::RightShiftRounder<int32_t, true> r2(s2);
            layernorm_pass2_fast32(y_row, x_row, w_ptr, b_ptr, n, m_row, c_mean, b_mul, r1, r2);
        } else {
            const tool::RightShiftRounder<int32_t, false> r1(s1 > 0 ? s1 : 1);
            const tool::RightShiftRounder<int32_t, false> r2(s2 > 0 ? s2 : 1);
            for (int j = 0; j < n; ++j) {
                const int32_t p = static_cast<int32_t>(x_row[j]) * m_row + c_mean;
                int16_t u = 0;
                tool::truncate(u, s1 > 0 ? r1(p) : p);
                const int32_t w = w_ptr ? static_cast<int32_t>(w_ptr[j]) : 1;
                int32_t acc = static_cast<int32_t>(u) * w;
                if (b_ptr) {
                    acc += static_cast<int32_t>(b_ptr[j]) * static_cast<int32_t>(b_mul);
                }
                T out_val = 0;
                tool::truncate(out_val, s2 > 0 ? r2(acc) : acc);
                y_row[j] = out_val;
            }
        }
        return;
    }

    // Cold path: Stage-1 int16 overflow (unclamped int32 u), s2 < 0 (saturating left shift),
    // or extreme bias (b_ptr != nullptr && (delta_b < 0 || delta_b > 14)).
    const tool::RightShiftRounder<int32_t, false> r1(s1 > 0 ? s1 : 1);
    const int lshift = (s2 < 0) ? -s2 : 0; // in [0, 31]
    const int64_t hi_lim = (lshift > 0) ? ((INT64_C(1) << (61 - lshift)) - 1) : 0;
    const int64_t lo_lim = (lshift > 0) ? -(INT64_C(1) << (61 - lshift)) : 0;
    for (int j = 0; j < n; ++j) {
        const int32_t p = static_cast<int32_t>(x_row[j]) * m_row + c_mean;
        const int32_t u = (s1 > 0) ? r1(p) : p;
        const int64_t w = w_ptr ? static_cast<int64_t>(w_ptr[j]) : 1;
        int64_t acc = static_cast<int64_t>(u) * w;
        if (lshift > 0) {
            if (acc > hi_lim) {
                acc = INT64_C(1) << 61;
            } else if (acc < lo_lim) {
                acc = -(INT64_C(1) << 61);
            } else {
                acc = static_cast<int64_t>(static_cast<uint64_t>(acc) << lshift);
            }
        }
        if (b_ptr) {
            if (delta_b >= 0) {
                // Clamp left shift to 47: |b_term| <= 2^62 keeps acc + b_term overflow-free
                // (max |acc| <= 2^61 -> |acc + b_term| <= 3 * 2^61 < INT64_MAX) while
                // guaranteeing full output saturation for any non-zero b[j] and s2 <= 31.
                const int k = std::min(delta_b, 47);
                acc += static_cast<int64_t>(static_cast<uint64_t>(static_cast<int64_t>(b_ptr[j])) << k);
            } else {
                acc += tool::shift_and_round<int64_t>(static_cast<int64_t>(b_ptr[j]), -delta_b);
            }
        }
        T out_val = 0;
        tool::truncate(out_val, s2 > 0 ? tool::shift_and_round<int64_t>(acc, s2) : acc);
        y_row[j] = out_val;
    }
}
#endif

template <typename T, layernorm_row_fn_t<T> RowKernel>
void layernorm_c_loop(void *args_ptr)
{
    const LayerNormArgs &args = *static_cast<const LayerNormArgs *>(args_ptr);
    T *y_row = static_cast<T *>(args.output_element);
    const T *x_row = static_cast<const T *>(args.input_element);
    const T *w_ptr = static_cast<const T *>(args.scale_element);
    const T *b_ptr = (args.e_b_minus_y > -512) ? static_cast<const T *>(args.bias_element) : nullptr;
    const int n = args.inner_dim;
    const int rows = args.outer_num;

    for (int r = 0; r < rows; ++r) {
        RowKernel(y_row, x_row, w_ptr, b_ptr, args);
        x_row += n;
        y_row += n;
    }
}

template void layernorm_c_loop<float, &layernorm_c_row_f32>(void *);

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
template void layernorm_c_row_quant<int8_t>(
    int8_t *, const int8_t *, const int8_t *, const int8_t *, const LayerNormArgs &);
template void layernorm_c_row_quant<int16_t>(
    int16_t *, const int16_t *, const int16_t *, const int16_t *, const LayerNormArgs &);
template void layernorm_c_loop<int8_t, &layernorm_c_row_quant<int8_t>>(void *);
template void layernorm_c_loop<int16_t, &layernorm_c_row_quant<int16_t>>(void *);
#endif

} // namespace base
} // namespace dl
