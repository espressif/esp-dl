#pragma once

#include "dl_rmsnorm_kernel.hpp"

namespace dl {
namespace base {

template <typename T, typename W = T>
using rmsnorm_row_fn_t = void (*)(T *y_row, const T *x_row, const W *w_ptr, const RMSNormArgs &args);

void rmsnorm_c_row_f32(float *y_row, const float *x_row, const float *w_ptr, const RMSNormArgs &args);

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
template <typename T>
DL_NO_FP_CONTRACT void rmsnorm_c_row_quant(T *y_row, const T *x_row, const T *w_ptr, const RMSNormArgs &args);

template <typename T>
DL_NO_FP_CONTRACT void rmsnorm_c_row_quant_f32w(T *y_row, const T *x_row, const float *w_ptr, const RMSNormArgs &args);
#endif

template <typename T, typename W, rmsnorm_row_fn_t<T, W> RowKernel>
void rmsnorm_c_loop(void *args);

} // namespace base
} // namespace dl

inline constexpr auto dl_c_f32_rmsnorm = &dl::base::rmsnorm_c_loop<float, float, &dl::base::rmsnorm_c_row_f32>;
#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
inline constexpr auto dl_c_s8_rmsnorm =
    &dl::base::rmsnorm_c_loop<int8_t, int8_t, &dl::base::rmsnorm_c_row_quant<int8_t>>;
inline constexpr auto dl_c_s16_rmsnorm =
    &dl::base::rmsnorm_c_loop<int16_t, int16_t, &dl::base::rmsnorm_c_row_quant<int16_t>>;
inline constexpr auto dl_c_s8_rmsnorm_f32w =
    &dl::base::rmsnorm_c_loop<int8_t, float, &dl::base::rmsnorm_c_row_quant_f32w<int8_t>>;
inline constexpr auto dl_c_s16_rmsnorm_f32w =
    &dl::base::rmsnorm_c_loop<int16_t, float, &dl::base::rmsnorm_c_row_quant_f32w<int16_t>>;
#endif
