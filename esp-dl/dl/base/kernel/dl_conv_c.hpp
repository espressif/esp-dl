#pragma once

#include "dl_conv_loop.hpp"
#include "dl_tool.hpp"
#include <climits>
#include <cstdint>
#include <type_traits>

namespace dl {
namespace base {

inline int64_t conv_c_sum_from_sh(int32_t s, int32_t h)
{
    return static_cast<int64_t>(h) * 65536 +
        static_cast<int64_t>(static_cast<uint32_t>(s) - (static_cast<uint32_t>(h) << 16));
}

template <typename feature_t>
inline feature_t conv_c_clip_i32(int32_t v, bool relu)
{
    if (relu && v < 0) {
        v = 0;
    }
    feature_t out = 0;
    tool::truncate(out, v);
    return out;
}

namespace detail {

template <typename feature_t, typename buffer_t>
__attribute__((noinline, cold)) inline feature_t conv_c_requant_slow(
    buffer_t v, const int16_t *shift_ptr, int mac_shift, int oc, bool relu)
{
    const int sh = (mac_shift == INT_MIN) ? static_cast<int>(shift_ptr[oc]) : mac_shift;
    if constexpr (std::is_same_v<buffer_t, int64_t>) {
        if (sh >= 1 && sh <= 30) {
            const int32_t lo = static_cast<int32_t>(v);
            if (v == lo && static_cast<uint32_t>(lo) + (1u << 30) < (1u << 31)) {
                return conv_c_clip_i32<feature_t>(tool::RightShiftRounder<int32_t, true>(sh)(lo), relu);
            }
        }
    }
    v = tool::shift_and_round<buffer_t>(v, sh);
    if (relu && v < 0) {
        v = 0;
    }
    feature_t out = 0;
    tool::truncate(out, v);
    return out;
}

__attribute__((noinline, cold)) inline int16_t conv_c_requant_sh_slow(
    int32_t s, int32_t h, const void *bias, const int16_t *shift_ptr, int mac_shift, int oc, bool relu)
{
    int64_t v = conv_c_sum_from_sh(s, h);
    if (bias) {
        v += static_cast<const int64_t *>(bias)[oc];
    }
    return conv_c_requant_slow<int16_t, int64_t>(v, shift_ptr, mac_shift, oc, relu);
}

} // namespace detail

template <typename feature_t, typename buffer_t>
struct ConvCRequant {
    static constexpr bool kIs64 = std::is_same_v<buffer_t, int64_t>;
    const void *bias;
    const int16_t *shift_ptr;
    int mac_shift;
    bool relu;
    bool per_tensor_fast;
    tool::RightShiftRounder<int32_t, kIs64> rounder32;

    inline explicit ConvCRequant(const ConvArgs &args) :
        bias(args.bias_element),
        shift_ptr(static_cast<const int16_t *>(args.mac_shift_ptr)),
        mac_shift(args.mac_shift),
        relu(args.activation_type == ReLU),
        per_tensor_fast(args.mac_shift != INT_MIN &&
                        (kIs64 ? (args.mac_shift >= 1 && args.mac_shift <= 30)
                               : tool::RightShiftRounder<int32_t, false>::is_valid(args.mac_shift))),
        rounder32(per_tensor_fast ? args.mac_shift : 1)
    {
    }

    // Fast path when caller already proved per_tensor_fast and (for kIs64) v + 2^(shift - 1) fits in int32_t.
    inline feature_t fast_i32(int32_t v) const { return conv_c_clip_i32<feature_t>(rounder32(v), relu); }

    inline feature_t slow_biased(buffer_t v, int oc) const __attribute__((always_inline))
    {
        return detail::conv_c_requant_slow<feature_t, buffer_t>(v, shift_ptr, mac_shift, oc, relu);
    }

    inline int16_t slow_sh(int32_t s, int32_t h, int oc) const __attribute__((always_inline))
    {
        return detail::conv_c_requant_sh_slow(s, h, bias, shift_ptr, mac_shift, oc, relu);
    }

    inline feature_t apply_with_bias(buffer_t acc, buffer_t b, int oc) const
    {
        const buffer_t v = acc + b;
        if (per_tensor_fast) {
            if constexpr (kIs64) {
                const int32_t lo = static_cast<int32_t>(v);
                if (v == lo && static_cast<uint32_t>(lo) + (1u << 30) < (1u << 31)) {
                    return conv_c_clip_i32<feature_t>(rounder32(lo), relu);
                }
            } else {
                return conv_c_clip_i32<feature_t>(rounder32(v), relu);
            }
        }
        return detail::conv_c_requant_slow<feature_t, buffer_t>(v, shift_ptr, mac_shift, oc, relu);
    }

    inline feature_t apply(buffer_t acc, int oc) const
    {
        const buffer_t b = bias ? static_cast<const buffer_t *>(bias)[oc] : static_cast<buffer_t>(0);
        return apply_with_bias(acc, b, oc);
    }
};

template <typename feature_t, typename buffer_t, typename filter_t = feature_t>
void conv2d_33cn(feature_t *output, feature_t *input, const ConvArgs &args);

template <typename feature_t, typename buffer_t, typename filter_t = feature_t>
void conv2d_hwcn(feature_t *output, feature_t *input, const ConvArgs &args);

void dl_c_w8a16_conv2d_mac_3x4(
    const int8_t *f0, const int8_t *f1, const int8_t *f2, const int16_t *xp, const int16_t *xe, int32_t *acc);

void dl_c_s16_conv2d_mac_2x4(const int16_t *f0, const int16_t *f1, const int16_t *xp, const int16_t *xe, int32_t *sh);

void dl_c_s8_conv2d_mac_4x1(const int8_t *f0,
                            const int8_t *f1,
                            const int8_t *f2,
                            const int8_t *f3,
                            const int8_t *xp,
                            const int8_t *xe,
                            int32_t *acc);
void dl_c_w8a16_conv2d_mac_4x1(const int8_t *f0,
                               const int8_t *f1,
                               const int8_t *f2,
                               const int8_t *f3,
                               const int16_t *xp,
                               const int16_t *xe,
                               int32_t *acc);
void dl_c_s16_conv2d_mac_4x1(const int16_t *f0,
                             const int16_t *f1,
                             const int16_t *f2,
                             const int16_t *f3,
                             const int16_t *xp,
                             const int16_t *xe,
                             int32_t *sh);

template <auto MacPx4Fn>
void conv2d_1x1_px4_s8(const ConvArgs &args, int begin, int n_px, int16_t *xin);
template <auto MacPx4Fn>
void conv2d_1x1_px4_w8a16(const ConvArgs &args, int begin, int n_px, int16_t *xin);
template <auto MacPx4Fn>
void conv2d_1x1_px4_s16(const ConvArgs &args, int begin, int n_px, int16_t *xin);

template <auto MacPx1Fn>
void conv2d_1x1_px1_s8(const ConvArgs &args, int pixel);
template <auto MacPx1Fn>
void conv2d_1x1_px1_w8a16(const ConvArgs &args, int pixel);
template <auto MacPx1Fn>
void conv2d_1x1_px1_s16(const ConvArgs &args, int pixel);

template <typename feature_t, typename buffer_t>
void depthwise_conv2d_33c1(feature_t *output, feature_t *input, const ConvArgs &args);

template <typename feature_t, typename buffer_t>
void depthwise_conv2d_hwc1(feature_t *output, feature_t *input, const ConvArgs &args);

void depthwise_conv2d_4ch_s8(const ConvArgs &args);

void depthwise_conv2d_4ch_s16(const ConvArgs &args);

} // namespace base
} // namespace dl

inline constexpr auto dl_c_s8_conv2d_1x1_px4 = &dl::base::conv2d_1x1_px4_s8<&dl::base::dl_c_w8a16_conv2d_mac_3x4>;
inline constexpr auto dl_c_s8_conv2d_1x1_px1 = &dl::base::conv2d_1x1_px1_s8<&dl::base::dl_c_s8_conv2d_mac_4x1>;
inline constexpr auto dl_c_s16_conv2d_1x1_px4 = &dl::base::conv2d_1x1_px4_s16<&dl::base::dl_c_s16_conv2d_mac_2x4>;
inline constexpr auto dl_c_s16_conv2d_1x1_px1 = &dl::base::conv2d_1x1_px1_s16<&dl::base::dl_c_s16_conv2d_mac_4x1>;
inline constexpr auto dl_c_w8a16_conv2d_1x1_px4 = &dl::base::conv2d_1x1_px4_w8a16<&dl::base::dl_c_w8a16_conv2d_mac_3x4>;
inline constexpr auto dl_c_w8a16_conv2d_1x1_px1 = &dl::base::conv2d_1x1_px1_w8a16<&dl::base::dl_c_w8a16_conv2d_mac_4x1>;

#if defined(__riscv) && !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
extern "C" {
void dl_riscv_w8a16_conv2d_mac_3x4(
    const int8_t *f0, const int8_t *f1, const int8_t *f2, const int16_t *xp, const int16_t *xe, int32_t *acc);
void dl_riscv_s16_conv2d_mac_2x4(
    const int16_t *f0, const int16_t *f1, const int16_t *xp, const int16_t *xe, int32_t *sh);
void dl_riscv_s8_conv2d_mac_4x1(const int8_t *f0,
                                const int8_t *f1,
                                const int8_t *f2,
                                const int8_t *f3,
                                const int8_t *xp,
                                const int8_t *xe,
                                int32_t *acc);
void dl_riscv_w8a16_conv2d_mac_4x1(const int8_t *f0,
                                   const int8_t *f1,
                                   const int8_t *f2,
                                   const int8_t *f3,
                                   const int16_t *xp,
                                   const int16_t *xe,
                                   int32_t *acc);
void dl_riscv_s16_conv2d_mac_4x1(const int16_t *f0,
                                 const int16_t *f1,
                                 const int16_t *f2,
                                 const int16_t *f3,
                                 const int16_t *xp,
                                 const int16_t *xe,
                                 int32_t *sh);
}

inline constexpr auto dl_riscv_s8_conv2d_1x1_px4 = &dl::base::conv2d_1x1_px4_s8<&dl_riscv_w8a16_conv2d_mac_3x4>;
inline constexpr auto dl_riscv_s8_conv2d_1x1_px1 = &dl::base::conv2d_1x1_px1_s8<&dl_riscv_s8_conv2d_mac_4x1>;
inline constexpr auto dl_riscv_s16_conv2d_1x1_px4 = &dl::base::conv2d_1x1_px4_s16<&dl_riscv_s16_conv2d_mac_2x4>;
inline constexpr auto dl_riscv_s16_conv2d_1x1_px1 = &dl::base::conv2d_1x1_px1_s16<&dl_riscv_s16_conv2d_mac_4x1>;
inline constexpr auto dl_riscv_w8a16_conv2d_1x1_px4 = &dl::base::conv2d_1x1_px4_w8a16<&dl_riscv_w8a16_conv2d_mac_3x4>;
inline constexpr auto dl_riscv_w8a16_conv2d_1x1_px1 = &dl::base::conv2d_1x1_px1_w8a16<&dl_riscv_w8a16_conv2d_mac_4x1>;
#endif

#if defined(__XTENSA__) && !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
extern "C" {
void dl_xtensa_w8a16_conv2d_mac_2x4(
    const int8_t *f0, const int8_t *f1, const int16_t *xp, const int16_t *xe, int32_t *acc);
void dl_xtensa_s8_conv2d_mac_4x1(const int8_t *f0,
                                 const int8_t *f1,
                                 const int8_t *f2,
                                 const int8_t *f3,
                                 const int8_t *xp,
                                 const int8_t *xe,
                                 int32_t *acc);
void dl_xtensa_w8a16_conv2d_mac_4x1(const int8_t *f0,
                                    const int8_t *f1,
                                    const int8_t *f2,
                                    const int8_t *f3,
                                    const int16_t *xp,
                                    const int16_t *xe,
                                    int32_t *acc);
}

inline constexpr auto dl_xtensa_s8_conv2d_1x1_px4 = &dl::base::conv2d_1x1_px4_s8<&dl_xtensa_w8a16_conv2d_mac_2x4>;
inline constexpr auto dl_xtensa_s8_conv2d_1x1_px1 = &dl::base::conv2d_1x1_px1_s8<&dl_xtensa_s8_conv2d_mac_4x1>;
inline constexpr auto dl_xtensa_w8a16_conv2d_1x1_px4 = &dl::base::conv2d_1x1_px4_w8a16<&dl_xtensa_w8a16_conv2d_mac_2x4>;
inline constexpr auto dl_xtensa_w8a16_conv2d_1x1_px1 = &dl::base::conv2d_1x1_px1_w8a16<&dl_xtensa_w8a16_conv2d_mac_4x1>;
#endif

inline constexpr auto dl_c_s16_conv2d_33cn = &dl::base::conv2d_33cn<int16_t, DL_S16_BUFFER_TYPE, int16_t>;
inline constexpr auto dl_c_s16_conv2d_hwcn = &dl::base::conv2d_hwcn<int16_t, DL_S16_BUFFER_TYPE, int16_t>;

inline constexpr auto dl_c_s8_conv2d_33cn = &dl::base::conv2d_33cn<int8_t, int32_t, int8_t>;
inline constexpr auto dl_c_s8_conv2d_hwcn = &dl::base::conv2d_hwcn<int8_t, int32_t, int8_t>;

inline constexpr auto dl_c_w8a16_conv2d_33cn = &dl::base::conv2d_33cn<int16_t, DL_S16_BUFFER_TYPE, int8_t>;
inline constexpr auto dl_c_w8a16_conv2d_hwcn = &dl::base::conv2d_hwcn<int16_t, DL_S16_BUFFER_TYPE, int8_t>;

inline constexpr auto dl_c_s16_depthwise_conv2d_33c1 = &dl::base::depthwise_conv2d_33c1<int16_t, DL_S16_BUFFER_TYPE>;
inline constexpr auto dl_c_s16_depthwise_conv2d_hwc1 = &dl::base::depthwise_conv2d_hwc1<int16_t, DL_S16_BUFFER_TYPE>;

inline constexpr auto dl_c_s8_depthwise_conv2d_33c1 = &dl::base::depthwise_conv2d_33c1<int8_t, int32_t>;
inline constexpr auto dl_c_s8_depthwise_conv2d_hwc1 = &dl::base::depthwise_conv2d_hwc1<int8_t, int32_t>;
