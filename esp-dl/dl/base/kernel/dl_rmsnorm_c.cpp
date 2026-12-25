#include "dl_rmsnorm_c.hpp"
#include "dl_tool.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace dl {
namespace base {

void rmsnorm_c_row_f32(float *y_row, const float *x_row, const float *w_ptr, const RMSNormArgs &args)
{
    const int n = args.inner_dim;
    float sum_sq = 0.0f;
    for (int j = 0; j < n; ++j) {
        const float v = x_row[j];
        sum_sq += v * v;
    }
    const float inv_rms = 1.0f / sqrtf(sum_sq * args.inv_n_is2 + args.epsilon);

    for (int j = 0; j < n; ++j) {
        y_row[j] = (x_row[j] * inv_rms) * w_ptr[j];
    }
}

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
namespace {

template <typename T, bool TrackMinMax>
inline uint64_t rmsnorm_sumsq_quant(const T *x_row, int n, int32_t &min_out, int32_t &max_out)
{
    uint64_t sumsq_val = 0;
    int32_t min_val = std::numeric_limits<T>::max();
    int32_t max_val = std::numeric_limits<T>::lowest();
    if constexpr (std::is_same_v<T, int8_t>) {
        // 262143 * 128^2 = 4,294,950,912 < UINT32_MAX: accumulate in 32-bit chunks without overflow.
        int offset = 0;
        while (offset < n) {
            const int chunk_end = std::min(n, offset + 262143);
            uint32_t csq = 0;
            int j = offset;
            for (; j + 3 < chunk_end; j += 4) {
                const int32_t v0 = x_row[j];
                const int32_t v1 = x_row[j + 1];
                const int32_t v2 = x_row[j + 2];
                const int32_t v3 = x_row[j + 3];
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
                csq += static_cast<uint32_t>(v * v);
                if constexpr (TrackMinMax) {
                    min_val = std::min(min_val, v);
                    max_val = std::max(max_val, v);
                }
            }
            sumsq_val += csq;
            offset = chunk_end;
        }
    } else {
        // For int16_t, v*v <= 2^30 (fits in signed int32_t); sum of 3 squares <= 3*2^30 < UINT32_MAX.
        int j = 0;
        for (; j + 2 < n; j += 3) {
            const int32_t v0 = x_row[j];
            const int32_t v1 = x_row[j + 1];
            const int32_t v2 = x_row[j + 2];
            const uint32_t blk =
                static_cast<uint32_t>(v0 * v0) + static_cast<uint32_t>(v1 * v1) + static_cast<uint32_t>(v2 * v2);
            sumsq_val += blk;
            if constexpr (TrackMinMax) {
                min_val = std::min(min_val, std::min(v0, std::min(v1, v2)));
                max_val = std::max(max_val, std::max(v0, std::max(v1, v2)));
            }
        }
        for (; j < n; ++j) {
            const int32_t v = x_row[j];
            sumsq_val += static_cast<uint32_t>(v * v);
            if constexpr (TrackMinMax) {
                min_val = std::min(min_val, v);
                max_val = std::max(max_val, v);
            }
        }
    }
    if constexpr (TrackMinMax) {
        min_out = min_val;
        max_out = max_val;
    }
    return sumsq_val;
}

} // namespace

template <typename T>
DL_NO_FP_CONTRACT void rmsnorm_c_row_quant(T *y_row, const T *x_row, const T *w_ptr, const RMSNormArgs &args)
{
    const int n = args.inner_dim;
    constexpr int kBitsPlus1 = std::is_same_v<T, int8_t> ? 9 : 17;

    int32_t min_x = 0;
    int32_t max_x = 0;
    const uint64_t sumsq_val = (n <= 255) ? rmsnorm_sumsq_quant<T, false>(x_row, n, min_x, max_x)
                                          : rmsnorm_sumsq_quant<T, true>(x_row, n, min_x, max_x);

    const float sumsq_f = tool::u64_to_f32(sumsq_val);
    const float ms_eps = sumsq_f * args.inv_n_is2 + args.epsilon;
    const float g_rms = args.scale_x / sqrtf(ms_eps);

    const uint32_t bits = tool::float_bits(g_rms);
    int e_rms = static_cast<int>((bits >> 23) & 0xFF) - 126;
    int32_t m_row = static_cast<int32_t>((((bits >> 8) & 0x7FFF) | 0x8000) + 1) >> 1;
    if (m_row == 32768) {
        m_row = 16384;
        ++e_rms;
    }

    // Scheme B Stage-1 Q4.11 intermediate u (s1_min = 4 - e_rms) preserves 11 fractional bits on the
    // fast int16 path for normal rows. Extreme sparse outliers where Stage-1 u falls outside int16
    // (only possible for n > 255 or s1 < s1_min) are detected via exact monotone endpoint bounds and
    // routed to the lossless int32/int64 cold path (bit-exact with P4/S3 PIE and esp-ppq).
    // When 0 <= s_total < s1_min, relax the final s1 lower bound to 0 (s1 = s_total, s2 = 0).
    // When s_total < 0, set s1 = 0, s2 = max(s_total, -31) and left-shift on the int64 cold path.
    const int s1_min = std::max(0, std::min(4 - e_rms, kBitsPlus1));
    const int s_total = static_cast<int>(args.s_total_base) - e_rms;
    int s1;
    int s2;
    if (__builtin_expect(s_total >= 0, 1)) {
        s1 = std::max<int>(s1_min, s_total - 14);
        s1 = std::clamp(s1, 0, 31);
        s2 = std::clamp(s_total - s1, 0, 31);
        s1 = std::clamp(s_total - s2, 0, 31);
    } else {
        s1 = 0;
        s2 = std::max(s_total, -31);
    }

    // Exact two-tier Stage-1 int16 range check (identical thresholds for HALF_UP and HALF_EVEN):
    //   n <= 255: |x|/RMS <= sqrt(255) < 15.97 guarantees |u| <= 32706 whenever s1 >= s1_min.
    //   n >  255: s1 >= 16 guarantees |u| <= 32767 (since |p| < 2^30); for s1 in [0, 15], check
    //             monotone endpoints min_x * m_row, max_x * m_row.
    bool stage1_overflow = false;
    if (n <= 255) {
        stage1_overflow = (s1 < s1_min);
    } else if (s1 < 16) {
        const int32_t half = (s1 > 0) ? (1 << (s1 - 1)) : 0;
        const int32_t hi_thresh = (32767 << s1) + (s1 > 0 ? (half - 1) : 0);
        const int32_t lo_thresh = static_cast<int32_t>(static_cast<uint32_t>(-32768) << s1) - half;
        const int32_t p_min = min_x * m_row;
        const int32_t p_max = max_x * m_row;
        stage1_overflow = (p_max > hi_thresh) || (p_min < lo_thresh);
    }

    // Exact 32-bit bounds for fast path (!stage1_overflow && s2 >= 0):
    //   |x * m_row| <= 32768 * 32767 < 2^30 -> p + 2^(s1-1) <= INT32_MAX for all s1 in [1, 31].
    //   |u * w|     <= 32768 * 32768 = 2^30 -> acc + 2^(s2-1) <= INT32_MAX for all s2 in [1, 30]
    //                                          (and s2 == 31 for int8_t where |acc| <= 2^22).
    constexpr int kMaxS2NoOv = std::is_same_v<T, int8_t> ? 31 : 30;
    if (__builtin_expect(!stage1_overflow && s1 >= 1 && s2 >= 1 && s2 <= kMaxS2NoOv, 1)) {
        const tool::RightShiftRounder<int32_t, true> r1(s1);
        const tool::RightShiftRounder<int32_t, true> r2(s2);
        for (int j = 0; j < n; ++j) {
            const int32_t p = static_cast<int32_t>(x_row[j]) * m_row;
            int16_t u = 0;
            tool::truncate(u, r1(p));
            const int32_t acc = static_cast<int32_t>(u) * static_cast<int32_t>(w_ptr[j]);
            T out_val = 0;
            tool::truncate(out_val, r2(acc));
            y_row[j] = out_val;
        }
    } else if (!stage1_overflow && s2 >= 0) {
        const tool::RightShiftRounder<int32_t, false> r1(s1 > 0 ? s1 : 1);
        const tool::RightShiftRounder<int32_t, false> r2(s2 > 0 ? s2 : 1);
        for (int j = 0; j < n; ++j) {
            const int32_t p = static_cast<int32_t>(x_row[j]) * m_row;
            int16_t u = 0;
            tool::truncate(u, s1 > 0 ? r1(p) : p);
            const int32_t acc = static_cast<int32_t>(u) * static_cast<int32_t>(w_ptr[j]);
            T out_val = 0;
            tool::truncate(out_val, s2 > 0 ? r2(acc) : acc);
            y_row[j] = out_val;
        }
    } else {
        // Cold path: Stage-1 int16 overflow (unclamped int32 u) or s2 < 0 (saturating 64-bit left shift).
        const tool::RightShiftRounder<int32_t, false> r1(s1 > 0 ? s1 : 1);
        const int lshift = (s2 < 0) ? -s2 : 0;
        const int64_t hi_lim = (lshift > 0) ? ((INT64_C(1) << (61 - lshift)) - 1) : 0;
        const int64_t lo_lim = (lshift > 0) ? -(INT64_C(1) << (61 - lshift)) : 0;
        for (int j = 0; j < n; ++j) {
            const int32_t p = static_cast<int32_t>(x_row[j]) * m_row;
            const int32_t u = (s1 > 0) ? r1(p) : p;
            int64_t acc = static_cast<int64_t>(u) * static_cast<int64_t>(w_ptr[j]);
            if (lshift > 0) {
                if (acc > hi_lim) {
                    acc = INT64_C(1) << 61;
                } else if (acc < lo_lim) {
                    acc = -(INT64_C(1) << 61);
                } else {
                    acc = static_cast<int64_t>(static_cast<uint64_t>(acc) << lshift);
                }
            }
            T out_val = 0;
            tool::truncate(out_val, s2 > 0 ? tool::shift_and_round<int64_t>(acc, s2) : acc);
            y_row[j] = out_val;
        }
    }
}

template <typename T>
DL_NO_FP_CONTRACT void rmsnorm_c_row_quant_f32w(T *y_row, const T *x_row, const float *w_ptr, const RMSNormArgs &args)
{
    const int n = args.inner_dim;
    int32_t dummy_min = 0;
    int32_t dummy_max = 0;
    const uint64_t sumsq_val = rmsnorm_sumsq_quant<T, false>(x_row, n, dummy_min, dummy_max);

    const float sumsq_f = tool::u64_to_f32(sumsq_val);
    const float rms_gain = args.scale_x / sqrtf(sumsq_f * args.inv_n_is2 + args.epsilon);

    for (int j = 0; j < n; ++j) {
        const float scaled = dl::fp_order_barrier(static_cast<float>(x_row[j]) * rms_gain);
        y_row[j] = tool::round_and_saturate<T>(scaled * w_ptr[j]);
    }
}
#endif

template <typename T, typename W, rmsnorm_row_fn_t<T, W> RowKernel>
void rmsnorm_c_loop(void *args_ptr)
{
    const RMSNormArgs &args = *static_cast<const RMSNormArgs *>(args_ptr);
    T *y_row = static_cast<T *>(args.output_element);
    const T *x_row = static_cast<const T *>(args.input_element);
    const W *w_ptr = static_cast<const W *>(args.scale_element);
    const int n = args.inner_dim;
    const int rows = args.outer_num;

    for (int r = 0; r < rows; ++r) {
        RowKernel(y_row, x_row, w_ptr, args);
        x_row += n;
        y_row += n;
    }
}

template void rmsnorm_c_loop<float, float, &rmsnorm_c_row_f32>(void *);

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
template void rmsnorm_c_row_quant<int8_t>(int8_t *, const int8_t *, const int8_t *, const RMSNormArgs &);
template void rmsnorm_c_row_quant<int16_t>(int16_t *, const int16_t *, const int16_t *, const RMSNormArgs &);
template void rmsnorm_c_row_quant_f32w<int8_t>(int8_t *, const int8_t *, const float *, const RMSNormArgs &);
template void rmsnorm_c_row_quant_f32w<int16_t>(int16_t *, const int16_t *, const float *, const RMSNormArgs &);
template void rmsnorm_c_loop<int8_t, int8_t, &rmsnorm_c_row_quant<int8_t>>(void *);
template void rmsnorm_c_loop<int16_t, int16_t, &rmsnorm_c_row_quant<int16_t>>(void *);
template void rmsnorm_c_loop<int8_t, float, &rmsnorm_c_row_quant_f32w<int8_t>>(void *);
template void rmsnorm_c_loop<int16_t, float, &rmsnorm_c_row_quant_f32w<int16_t>>(void *);
#endif

} // namespace base
} // namespace dl
