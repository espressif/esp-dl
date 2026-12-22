#pragma once

#include "dl_layernorm_kernel.hpp"

namespace dl {
namespace base {

template <typename T>
using layernorm_row_fn_t =
    void (*)(T *y_row, const T *x_row, const T *w_ptr, const T *b_ptr, const LayerNormArgs &args);

void layernorm_c_row_f32(
    float *y_row, const float *x_row, const float *w_ptr, const float *b_ptr, const LayerNormArgs &args);

template <typename T>
DL_NO_FP_CONTRACT void layernorm_c_row_quant(
    T *y_row, const T *x_row, const T *w_ptr, const T *b_ptr, const LayerNormArgs &args);

template <typename T, layernorm_row_fn_t<T> RowKernel>
void layernorm_c_loop(void *args_ptr);

} // namespace base
} // namespace dl

inline constexpr auto dl_c_f32_layernorm = &dl::base::layernorm_c_loop<float, &dl::base::layernorm_c_row_f32>;
inline constexpr auto dl_c_s8_layernorm = &dl::base::layernorm_c_loop<int8_t, &dl::base::layernorm_c_row_quant<int8_t>>;
inline constexpr auto dl_c_s16_layernorm =
    &dl::base::layernorm_c_loop<int16_t, &dl::base::layernorm_c_row_quant<int16_t>>;
