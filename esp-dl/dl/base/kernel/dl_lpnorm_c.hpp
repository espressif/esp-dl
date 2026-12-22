#pragma once

#include "dl_lpnorm_kernel.hpp"

namespace dl {
namespace base {

template <int P>
void lpnorm_c_ir_f32(void *args);

template <int P>
void lpnorm_c_ik_f32(void *args);

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
template <typename T, int P>
void lpnorm_c_ir_quant(void *args);

template <typename T, int P>
void lpnorm_c_ik_quant(void *args);
#endif

} // namespace base
} // namespace dl

inline constexpr auto dl_c_f32_lpnorm_ir_l1 = &dl::base::lpnorm_c_ir_f32<1>;
inline constexpr auto dl_c_f32_lpnorm_ir_l2 = &dl::base::lpnorm_c_ir_f32<2>;
inline constexpr auto dl_c_f32_lpnorm_ik_l1 = &dl::base::lpnorm_c_ik_f32<1>;
inline constexpr auto dl_c_f32_lpnorm_ik_l2 = &dl::base::lpnorm_c_ik_f32<2>;

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
inline constexpr auto dl_c_s8_lpnorm_ir_l1 = &dl::base::lpnorm_c_ir_quant<int8_t, 1>;
inline constexpr auto dl_c_s8_lpnorm_ir_l2 = &dl::base::lpnorm_c_ir_quant<int8_t, 2>;
inline constexpr auto dl_c_s8_lpnorm_ik_l1 = &dl::base::lpnorm_c_ik_quant<int8_t, 1>;
inline constexpr auto dl_c_s8_lpnorm_ik_l2 = &dl::base::lpnorm_c_ik_quant<int8_t, 2>;
inline constexpr auto dl_c_s16_lpnorm_ir_l1 = &dl::base::lpnorm_c_ir_quant<int16_t, 1>;
inline constexpr auto dl_c_s16_lpnorm_ir_l2 = &dl::base::lpnorm_c_ir_quant<int16_t, 2>;
inline constexpr auto dl_c_s16_lpnorm_ik_l1 = &dl::base::lpnorm_c_ik_quant<int16_t, 1>;
inline constexpr auto dl_c_s16_lpnorm_ik_l2 = &dl::base::lpnorm_c_ik_quant<int16_t, 2>;
#endif
