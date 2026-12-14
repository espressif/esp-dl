#include "dl_conv_kernel.hpp"
#include "dl_conv_loop.hpp"
#include "esp_log.h"
#include <algorithm>
#include <climits>
#include <stdint.h>

#if CONFIG_PIE_V1_BOOST

extern "C" {
void dl_tie728_s16_conv2d_11cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_conv2d_11cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_conv2d_11cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_conv2d_11cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_conv2d_33cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_conv2d_33cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_conv2d_33cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_conv2d_33cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_conv2d_hwcn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_conv2d_hwcn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_conv2d_hwcn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_conv2d_hwcn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_conv2d_11cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_conv2d_11cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_conv2d_11cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_conv2d_11cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_conv2d_33cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_conv2d_33cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_conv2d_33cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_conv2d_33cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_conv2d_hwcn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_conv2d_hwcn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_conv2d_hwcn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_conv2d_hwcn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_conv2d_11cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_conv2d_11cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_conv2d_11cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_conv2d_11cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_conv2d_33cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_conv2d_33cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_conv2d_33cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_conv2d_33cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_conv2d_hwcn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_conv2d_hwcn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_conv2d_hwcn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_conv2d_hwcn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_unaligned_conv2d_11cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_unaligned_conv2d_11cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_unaligned_conv2d_11cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_unaligned_conv2d_11cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_unaligned_conv2d_33cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_unaligned_conv2d_33cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_unaligned_conv2d_33cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_unaligned_conv2d_33cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_unaligned_conv2d_hwcn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_unaligned_conv2d_hwcn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_unaligned_conv2d_hwcn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_w8a16_unaligned_conv2d_hwcn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s8_conv2d_11cn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_conv2d_11cn_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_conv2d_33cn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_conv2d_33cn_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_conv2d_hwcn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_conv2d_hwcn_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_conv2d_11cn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_conv2d_11cn_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_conv2d_33cn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_conv2d_33cn_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_conv2d_hwcn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_conv2d_hwcn_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s16_depthwise_conv2d_33c1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_depthwise_conv2d_33c1_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_depthwise_conv2d_33c1_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_depthwise_conv2d_33c1_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_depthwise_conv2d_hwc1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_depthwise_conv2d_hwc1_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_depthwise_conv2d_hwc1_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_depthwise_conv2d_hwc1_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_depthwise_conv2d_33c1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_depthwise_conv2d_33c1_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_depthwise_conv2d_33c1_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_depthwise_conv2d_33c1_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_depthwise_conv2d_hwc1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_tie728_s8_depthwise_conv2d_33c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_depthwise_conv2d_33c1_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_depthwise_conv2d_hwc1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_depthwise_conv2d_hwc1_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_depthwise_conv2d_33c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_depthwise_conv2d_33c1_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_depthwise_conv2d_hwc1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_tie728_s8_unaligned_depthwise_conv2d_hwc1_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
}

using dl::base::conv_pie_fn_t;

inline constexpr auto dl_tie728_s16_conv_1x1 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_11cn));
};
inline constexpr auto dl_tie728_s16_conv_1x1_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_11cn_relu));
};
inline constexpr auto dl_tie728_s16_conv_1x1_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_11cn_bias));
};
inline constexpr auto dl_tie728_s16_conv_1x1_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_11cn_bias_relu));
};
inline constexpr auto dl_tie728_s16_conv_3x3 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_33cn));
};
inline constexpr auto dl_tie728_s16_conv_3x3_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_33cn_relu));
};
inline constexpr auto dl_tie728_s16_conv_3x3_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_33cn_bias));
};
inline constexpr auto dl_tie728_s16_conv_3x3_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_33cn_bias_relu));
};
inline constexpr auto dl_tie728_s16_conv_3x3_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn));
};
inline constexpr auto dl_tie728_s16_conv_3x3_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_s16_conv_3x3_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_33cn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn_bias));
};
inline constexpr auto dl_tie728_s16_conv_3x3_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_33cn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_tie728_s16_conv_hw = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn));
};
inline constexpr auto dl_tie728_s16_conv_hw_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_s16_conv_hw_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn_bias));
};
inline constexpr auto dl_tie728_s16_conv_hw_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_tie728_s16_conv_hw_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn));
};
inline constexpr auto dl_tie728_s16_conv_hw_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_s16_conv_hw_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn_bias));
};
inline constexpr auto dl_tie728_s16_conv_hw_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_tie728_s16_conv_1x1_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_11cn));
};
inline constexpr auto dl_tie728_s16_conv_1x1_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_11cn_relu));
};
inline constexpr auto dl_tie728_s16_conv_1x1_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_11cn_bias));
};
inline constexpr auto dl_tie728_s16_conv_1x1_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_11cn_bias_relu));
};
inline constexpr auto dl_tie728_s16_conv_3x3_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_33cn));
};
inline constexpr auto dl_tie728_s16_conv_3x3_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_33cn_relu));
};
inline constexpr auto dl_tie728_s16_conv_3x3_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_33cn_bias));
};
inline constexpr auto dl_tie728_s16_conv_3x3_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_33cn_bias_relu));
};
inline constexpr auto dl_tie728_s16_conv_3x3_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_tie728_s16_conv_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_s16_conv_3x3_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_33cn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_tie728_s16_conv_3x3_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_33cn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_tie728_s16_conv_hw_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_tie728_s16_conv_hw_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_s16_conv_hw_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_tie728_s16_conv_hw_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_tie728_s16_conv_hw_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_tie728_s16_conv_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_s16_conv_hw_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_tie728_s16_conv_hw_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_1x1 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_11cn));
};
inline constexpr auto dl_tie728_w8a16_conv_1x1_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_11cn_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_1x1_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_11cn_bias));
};
inline constexpr auto dl_tie728_w8a16_conv_1x1_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_11cn_bias_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_33cn));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_33cn_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_33cn_bias));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_33cn_bias_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_33cn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn_bias));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_33cn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_hw = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn_bias));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn_bias));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_1x1_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_11cn));
};
inline constexpr auto dl_tie728_w8a16_conv_1x1_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_11cn_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_1x1_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_11cn_bias));
};
inline constexpr auto dl_tie728_w8a16_conv_1x1_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_11cn_bias_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_33cn));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_33cn_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_33cn_bias));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_33cn_bias_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_33cn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_tie728_w8a16_conv_3x3_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_33cn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_tie728_w8a16_conv_hw_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_w8a16_unaligned_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_tie728_s8_conv_1x1 =
    +[](void *args) { dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_11cn)); };
inline constexpr auto dl_tie728_s8_conv_1x1_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_11cn_relu));
};
inline constexpr auto dl_tie728_s8_conv_3x3 =
    +[](void *args) { dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_33cn)); };
inline constexpr auto dl_tie728_s8_conv_3x3_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_33cn_relu));
};
inline constexpr auto dl_tie728_s8_conv_3x3_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_hwcn));
};
inline constexpr auto dl_tie728_s8_conv_3x3_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_s8_conv_hw =
    +[](void *args) { dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_hwcn)); };
inline constexpr auto dl_tie728_s8_conv_hw_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_s8_conv_hw_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_hwcn));
};
inline constexpr auto dl_tie728_s8_conv_hw_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_s8_conv_1x1_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_11cn));
};
inline constexpr auto dl_tie728_s8_conv_1x1_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_11cn_relu));
};
inline constexpr auto dl_tie728_s8_conv_3x3_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_33cn));
};
inline constexpr auto dl_tie728_s8_conv_3x3_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_33cn_relu));
};
inline constexpr auto dl_tie728_s8_conv_3x3_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_tie728_s8_conv_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_s8_conv_hw_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_tie728_s8_conv_hw_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_s8_conv_hw_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_tie728_s8_conv_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3 = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_33c1));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_33c1_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_33c1_bias));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_33c1_bias_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_pad = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_33c1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_pad_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_33c1_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_pad_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_33c1_bias),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_pad_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_33c1_bias_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_hw = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_pad = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_pad_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_pad_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1_bias),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_pad_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1_bias_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_33c1));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_33c1_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_33c1_bias));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_33c1_bias_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_pad_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_33c1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_33c1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_pad_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_33c1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_tie728_s16_dwconv_3x3_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_33c1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_pad_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_pad_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_tie728_s16_dwconv_hw_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s16_unaligned_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_tie728_s8_dwconv_3x3 = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_depthwise_conv2d_33c1));
};
inline constexpr auto dl_tie728_s8_dwconv_3x3_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_depthwise_conv2d_33c1_relu));
};
inline constexpr auto dl_tie728_s8_dwconv_3x3_pad = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_depthwise_conv2d_33c1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_tie728_s8_dwconv_3x3_pad_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_depthwise_conv2d_33c1_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_tie728_s8_dwconv_hw = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_tie728_s8_dwconv_hw_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_tie728_s8_dwconv_hw_pad = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_depthwise_conv2d_hwc1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_tie728_s8_dwconv_hw_pad_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_depthwise_conv2d_hwc1_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_tie728_s8_dwconv_3x3_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_depthwise_conv2d_33c1));
};
inline constexpr auto dl_tie728_s8_dwconv_3x3_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_depthwise_conv2d_33c1_relu));
};
inline constexpr auto dl_tie728_s8_dwconv_3x3_pad_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_depthwise_conv2d_33c1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_tie728_s8_dwconv_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_depthwise_conv2d_33c1_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_tie728_s8_dwconv_hw_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_tie728_s8_dwconv_hw_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_tie728_s8_dwconv_hw_pad_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_depthwise_conv2d_hwc1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_tie728_s8_dwconv_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_depthwise_conv2d_hwc1_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_tie728_s8_unaligned_depthwise_conv2d_hwc1_relu));
};

#elif CONFIG_PIE_V2_BOOST

extern "C" {
void dl_esp32p4_s16_conv2d_11cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_11cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_11cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_11cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_33cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_33cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_33cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_33cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_hwcn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_hwcn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_hwcn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_hwcn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_per_channel_11cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_per_channel_11cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_per_channel_11cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_per_channel_11cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_per_channel_33cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_per_channel_33cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_per_channel_33cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_per_channel_33cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_per_channel_hwcn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_per_channel_hwcn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_per_channel_hwcn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_conv2d_per_channel_hwcn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_11cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_11cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_11cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_11cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_33cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_33cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_33cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_33cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_hwcn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_hwcn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_hwcn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_hwcn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_per_channel_11cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_per_channel_11cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_per_channel_11cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_per_channel_11cn_bias_relu(int16_t *output_ptr,
                                                                int16_t *input_ptr,
                                                                void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_per_channel_33cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_per_channel_33cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_per_channel_33cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_per_channel_33cn_bias_relu(int16_t *output_ptr,
                                                                int16_t *input_ptr,
                                                                void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_bias_relu(int16_t *output_ptr,
                                                                int16_t *input_ptr,
                                                                void *args_ptr);
void dl_esp32p4_w8a16_conv2d_11cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_11cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_11cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_11cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_33cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_33cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_33cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_33cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_hwcn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_hwcn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_hwcn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_hwcn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_per_channel_11cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_per_channel_11cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_per_channel_11cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_per_channel_11cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_per_channel_33cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_per_channel_33cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_per_channel_33cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_per_channel_33cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_per_channel_hwcn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_per_channel_hwcn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_per_channel_hwcn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_conv2d_per_channel_hwcn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_11cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_11cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_11cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_11cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_33cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_33cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_33cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_33cn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_hwcn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_hwcn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_hwcn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_hwcn_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_per_channel_11cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_per_channel_11cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_per_channel_11cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_per_channel_11cn_bias_relu(int16_t *output_ptr,
                                                                  int16_t *input_ptr,
                                                                  void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_per_channel_33cn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_per_channel_33cn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_per_channel_33cn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_per_channel_33cn_bias_relu(int16_t *output_ptr,
                                                                  int16_t *input_ptr,
                                                                  void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_bias_relu(int16_t *output_ptr,
                                                                  int16_t *input_ptr,
                                                                  void *args_ptr);
void dl_esp32p4_s8_conv2d_11cn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_11cn_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_11cn_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_11cn_bias_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_33cn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_33cn_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_33cn_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_33cn_bias_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_hwcn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_hwcn_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_hwcn_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_hwcn_bias_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_per_channel_11cn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_per_channel_11cn_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_per_channel_11cn_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_per_channel_11cn_bias_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_per_channel_33cn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_per_channel_33cn_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_per_channel_33cn_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_per_channel_33cn_bias_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_per_channel_hwcn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_per_channel_hwcn_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_per_channel_hwcn_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_conv2d_per_channel_hwcn_bias_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_11cn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_11cn_leakyrelu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_11cn_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_11cn_bias_leakyrelu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_33cn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_33cn_leakyrelu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_33cn_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_33cn_bias_leakyrelu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_hwcn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_hwcn_leakyrelu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_hwcn_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_hwcn_bias_leakyrelu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_per_channel_11cn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_per_channel_11cn_leakyrelu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_per_channel_11cn_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_per_channel_11cn_bias_leakyrelu(int8_t *output_ptr,
                                                                    int8_t *input_ptr,
                                                                    void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_per_channel_33cn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_per_channel_33cn_leakyrelu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_per_channel_33cn_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_per_channel_33cn_bias_leakyrelu(int8_t *output_ptr,
                                                                    int8_t *input_ptr,
                                                                    void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_leakyrelu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_bias_leakyrelu(int8_t *output_ptr,
                                                                    int8_t *input_ptr,
                                                                    void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_33c1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_33c1_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_33c1_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_33c1_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_hwc1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_hwc1_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_hwc1_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_hwc1_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_per_channel_33c1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_per_channel_33c1_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_per_channel_33c1_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_per_channel_33c1_bias_relu(int16_t *output_ptr,
                                                                int16_t *input_ptr,
                                                                void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_bias_relu(int16_t *output_ptr,
                                                                int16_t *input_ptr,
                                                                void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_33c1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_33c1_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_33c1_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_33c1_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_bias(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_bias_relu(int16_t *output_ptr, int16_t *input_ptr, void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_33c1(int16_t *output_ptr,
                                                                int16_t *input_ptr,
                                                                void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_33c1_relu(int16_t *output_ptr,
                                                                     int16_t *input_ptr,
                                                                     void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_33c1_bias(int16_t *output_ptr,
                                                                     int16_t *input_ptr,
                                                                     void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_33c1_bias_relu(int16_t *output_ptr,
                                                                          int16_t *input_ptr,
                                                                          void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1(int16_t *output_ptr,
                                                                int16_t *input_ptr,
                                                                void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_relu(int16_t *output_ptr,
                                                                     int16_t *input_ptr,
                                                                     void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_bias(int16_t *output_ptr,
                                                                     int16_t *input_ptr,
                                                                     void *args_ptr);
void dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_bias_relu(int16_t *output_ptr,
                                                                          int16_t *input_ptr,
                                                                          void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_33c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_33c1_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_33c1_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_33c1_bias_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_hwc1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_hwc1_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_hwc1_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_hwc1_bias_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_per_channel_33c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_per_channel_33c1_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_per_channel_33c1_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_per_channel_33c1_bias_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_bias_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_33c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_33c1_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_33c1_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_33c1_bias_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_bias(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_bias_relu(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_33c1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_33c1_relu(int8_t *output_ptr,
                                                                    int8_t *input_ptr,
                                                                    void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_33c1_bias(int8_t *output_ptr,
                                                                    int8_t *input_ptr,
                                                                    void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_33c1_bias_relu(int8_t *output_ptr,
                                                                         int8_t *input_ptr,
                                                                         void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1(int8_t *output_ptr, int8_t *input_ptr, void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_relu(int8_t *output_ptr,
                                                                    int8_t *input_ptr,
                                                                    void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_bias(int8_t *output_ptr,
                                                                    int8_t *input_ptr,
                                                                    void *args_ptr);
void dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_bias_relu(int8_t *output_ptr,
                                                                         int8_t *input_ptr,
                                                                         void *args_ptr);
}

using dl::base::conv_pie_fn_t;

inline constexpr auto dl_esp32p4_s16_conv_1x1 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_11cn));
};
inline constexpr auto dl_esp32p4_s16_conv_1x1_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_11cn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_1x1_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_11cn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_1x1_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_11cn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_33cn));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_33cn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_33cn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_33cn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_33cn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_33cn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_hw = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_1x1 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_11cn));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_1x1_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_11cn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_1x1_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_11cn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_1x1_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_11cn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_33cn));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_33cn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_33cn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_33cn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_33cn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_33cn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_1x1_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_11cn));
};
inline constexpr auto dl_esp32p4_s16_conv_1x1_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_11cn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_1x1_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_11cn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_1x1_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_11cn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_33cn));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_33cn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_33cn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_33cn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_33cn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_3x3_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_33cn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_hw_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_1x1_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_11cn));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_1x1_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_11cn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_1x1_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_11cn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_1x1_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_11cn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_33cn));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_33cn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_33cn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_33cn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_33cn_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_33cn_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_3x3_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_33cn_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s16_conv_per_channel_hw_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_1x1 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_11cn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_1x1_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_11cn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_1x1_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_11cn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_1x1_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_11cn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_33cn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_33cn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_33cn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_33cn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_33cn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_33cn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_1x1 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_11cn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_1x1_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_11cn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_1x1_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_11cn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_1x1_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_11cn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_33cn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_33cn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_33cn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_33cn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_33cn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_33cn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_1x1_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_11cn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_1x1_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_11cn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_1x1_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_11cn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_1x1_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_11cn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_33cn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_33cn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_33cn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_33cn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_33cn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_3x3_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_33cn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_hw_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_1x1_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_11cn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_1x1_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_11cn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_1x1_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_11cn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_1x1_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_11cn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_33cn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_33cn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_33cn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_33cn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_33cn_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_33cn_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_3x3_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_33cn_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_w8a16_conv_per_channel_hw_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_w8a16_unaligned_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_1x1 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_11cn));
};
inline constexpr auto dl_esp32p4_s8_conv_1x1_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_11cn_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_1x1_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_11cn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_1x1_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_11cn_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_33cn));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_33cn_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_33cn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_33cn_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_33cn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_33cn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_hw = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_1x1 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_11cn));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_1x1_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_11cn_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_1x1_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_11cn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_1x1_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_11cn_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3 = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_33cn));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_33cn_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_33cn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_33cn_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_33cn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_33cn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_33cn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_bias = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_pad = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_pad_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_pad_bias = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_pad_bias_relu = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn_bias_relu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_conv2d_per_channel_hwcn_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_conv_1x1_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_11cn));
};
inline constexpr auto dl_esp32p4_s8_conv_1x1_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_11cn_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_1x1_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_11cn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_1x1_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_11cn_bias_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_33cn));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_33cn_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_33cn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_33cn_bias_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_33cn_leakyrelu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_33cn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_3x3_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_33cn_bias_leakyrelu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn_bias_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn_bias_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn_leakyrelu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn_bias),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_hw_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn_bias_leakyrelu),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_hwcn_bias_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_1x1_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_11cn));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_1x1_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_11cn_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_1x1_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_11cn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_1x1_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_11cn_bias_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_33cn));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_33cn_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_33cn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_33cn_bias_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_33cn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_33cn_leakyrelu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_33cn_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_3x3_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_33cn_bias_leakyrelu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_bias_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_bias_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_pad_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(args,
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn),
                                 reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_leakyrelu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_leakyrelu));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_pad_bias_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_bias));
};
inline constexpr auto dl_esp32p4_s8_conv_per_channel_hw_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::conv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_bias_leakyrelu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_conv2d_per_channel_hwcn_bias_leakyrelu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3 = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_33c1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_33c1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_33c1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_33c1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_pad = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_33c1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_pad_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_33c1_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_pad_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_33c1_bias),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_pad_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_33c1_bias_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_pad = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_pad_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_pad_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1_bias),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_pad_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1_bias_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3 = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_33c1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_33c1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_33c1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_33c1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_pad = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_33c1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_pad_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_33c1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_pad_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_33c1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_pad_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_33c1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_pad = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_pad_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_pad_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_pad_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_depthwise_conv2d_per_channel_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_33c1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_33c1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_33c1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_33c1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_pad_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_33c1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_33c1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_pad_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_33c1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_3x3_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_33c1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_pad_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_pad_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_hw_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_33c1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_33c1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_33c1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_33c1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_pad_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_33c1),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_33c1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_pad_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_33c1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_3x3_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_33c1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_pad_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_pad_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s16_dwconv_per_channel_hw_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s16_unaligned_depthwise_conv2d_per_channel_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3 = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_33c1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_33c1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_33c1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_33c1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_pad = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_33c1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_pad_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_33c1_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_pad_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_33c1_bias),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_pad_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_33c1_bias_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_pad = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_pad_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_pad_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1_bias),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_pad_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1_bias_relu),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3 = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_33c1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_33c1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_33c1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_33c1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_pad = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_33c1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_pad_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_33c1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_pad_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_33c1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_pad_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_33c1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_pad = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_pad_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_pad_bias = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_pad_bias_relu = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_depthwise_conv2d_per_channel_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_33c1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_33c1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_33c1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_33c1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_pad_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_33c1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_33c1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_pad_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_33c1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_3x3_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_33c1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_pad_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(args,
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1),
                                   reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_pad_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_hw_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_33c1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_33c1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_33c1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_33c1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_pad_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_33c1),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_pad_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_33c1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_pad_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_33c1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_3x3_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_33c1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_rect(
        args, reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_bias_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_pad_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_pad_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_relu));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_pad_bias_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_bias),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_bias));
};
inline constexpr auto dl_esp32p4_s8_dwconv_per_channel_hw_pad_bias_relu_unaligned = +[](void *args) {
    dl::base::dwconv_loop_pie_grid(
        args,
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_bias_relu),
        reinterpret_cast<conv_pie_fn_t>(&dl_esp32p4_s8_unaligned_depthwise_conv2d_per_channel_hwc1_bias_relu));
};

#else

#include "dl_conv_c.hpp"

using dl::base::conv_c_mac_fn_t;

inline constexpr auto dl_c_s8_conv_1x1 =
    +[](void *args) { dl::base::conv_loop_c_1x1(args, dl_c_s8_conv2d_1x1_px4, dl_c_s8_conv2d_1x1_px1); };
inline constexpr auto dl_c_s16_conv_1x1 =
    +[](void *args) { dl::base::conv_loop_c_1x1(args, dl_c_s16_conv2d_1x1_px4, dl_c_s16_conv2d_1x1_px1); };
inline constexpr auto dl_c_w8a16_conv_1x1 =
    +[](void *args) { dl::base::conv_loop_c_1x1(args, dl_c_w8a16_conv2d_1x1_px4, dl_c_w8a16_conv2d_1x1_px1); };

inline constexpr auto dl_c_s8_conv_3x3 =
    +[](void *args) { dl::base::conv_loop_c_rect(args, reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_conv2d_33cn)); };
inline constexpr auto dl_c_s8_conv_3x3_pad = +[](void *args) {
    dl::base::conv_loop_c_grid(args,
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_conv2d_33cn),
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_conv2d_hwcn));
};
inline constexpr auto dl_c_s8_conv_hw =
    +[](void *args) { dl::base::conv_loop_c_rect(args, reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_conv2d_hwcn)); };
inline constexpr auto dl_c_s8_conv_hw_pad = +[](void *args) {
    dl::base::conv_loop_c_grid(args,
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_conv2d_hwcn),
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_conv2d_hwcn));
};
inline constexpr auto dl_c_s16_conv_3x3 =
    +[](void *args) { dl::base::conv_loop_c_rect(args, reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_conv2d_33cn)); };
inline constexpr auto dl_c_s16_conv_3x3_pad = +[](void *args) {
    dl::base::conv_loop_c_grid(args,
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_conv2d_33cn),
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_conv2d_hwcn));
};
inline constexpr auto dl_c_s16_conv_hw =
    +[](void *args) { dl::base::conv_loop_c_rect(args, reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_conv2d_hwcn)); };
inline constexpr auto dl_c_s16_conv_hw_pad = +[](void *args) {
    dl::base::conv_loop_c_grid(args,
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_conv2d_hwcn),
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_conv2d_hwcn));
};
inline constexpr auto dl_c_w8a16_conv_3x3 =
    +[](void *args) { dl::base::conv_loop_c_rect(args, reinterpret_cast<conv_c_mac_fn_t>(dl_c_w8a16_conv2d_33cn)); };
inline constexpr auto dl_c_w8a16_conv_3x3_pad = +[](void *args) {
    dl::base::conv_loop_c_grid(args,
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_w8a16_conv2d_33cn),
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_w8a16_conv2d_hwcn));
};
inline constexpr auto dl_c_w8a16_conv_hw =
    +[](void *args) { dl::base::conv_loop_c_rect(args, reinterpret_cast<conv_c_mac_fn_t>(dl_c_w8a16_conv2d_hwcn)); };
inline constexpr auto dl_c_w8a16_conv_hw_pad = +[](void *args) {
    dl::base::conv_loop_c_grid(args,
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_w8a16_conv2d_hwcn),
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_w8a16_conv2d_hwcn));
};

inline constexpr auto dl_c_s8_dwconv_4ch = &dl::base::dwconv_loop_c_4ch_s8;
inline constexpr auto dl_c_s16_dwconv_4ch = &dl::base::dwconv_loop_c_4ch_s16;

inline constexpr auto dl_c_s8_dwconv_3x3_pad = +[](void *args) {
    dl::base::conv_loop_c_grid(args,
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_depthwise_conv2d_33c1),
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_c_s8_dwconv_hw_pad = +[](void *args) {
    dl::base::conv_loop_c_grid(args,
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_depthwise_conv2d_hwc1),
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_c_s16_dwconv_3x3_pad = +[](void *args) {
    dl::base::conv_loop_c_grid(args,
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_depthwise_conv2d_33c1),
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_depthwise_conv2d_hwc1));
};
inline constexpr auto dl_c_s16_dwconv_hw_pad = +[](void *args) {
    dl::base::conv_loop_c_grid(args,
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_depthwise_conv2d_hwc1),
                               reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_depthwise_conv2d_hwc1));
};

#if defined(__riscv)
inline constexpr auto dl_riscv_s8_conv_1x1 =
    +[](void *args) { dl::base::conv_loop_c_1x1(args, dl_riscv_s8_conv2d_1x1_px4, dl_riscv_s8_conv2d_1x1_px1); };
inline constexpr auto dl_riscv_s16_conv_1x1 =
    +[](void *args) { dl::base::conv_loop_c_1x1(args, dl_riscv_s16_conv2d_1x1_px4, dl_riscv_s16_conv2d_1x1_px1); };
inline constexpr auto dl_riscv_w8a16_conv_1x1 =
    +[](void *args) { dl::base::conv_loop_c_1x1(args, dl_riscv_w8a16_conv2d_1x1_px4, dl_riscv_w8a16_conv2d_1x1_px1); };
#elif defined(__XTENSA__)
inline constexpr auto dl_xtensa_s8_conv_1x1 =
    +[](void *args) { dl::base::conv_loop_c_1x1(args, dl_xtensa_s8_conv2d_1x1_px4, dl_xtensa_s8_conv2d_1x1_px1); };
inline constexpr auto dl_xtensa_w8a16_conv_1x1 = +[](void *args) {
    dl::base::conv_loop_c_1x1(args, dl_xtensa_w8a16_conv2d_1x1_px4, dl_xtensa_w8a16_conv2d_1x1_px1);
};

#if __XCHAL_HAVE_MAC16
extern "C" {
void dl_xtensa_s8_conv2d_1x1_mac16(const void *w,
                                   const int16_t *const *xs,
                                   int n_px,
                                   const dl::base::XtensaConvParams *prm,
                                   void *const *out,
                                   int out_off);
void dl_xtensa_s16_conv2d_1x1_mac16(const void *w,
                                    const int16_t *const *xs,
                                    int n_px,
                                    const dl::base::XtensaConvParams *prm,
                                    void *const *out,
                                    int out_off);
void dl_xtensa_w8a16_conv2d_1x1_mac16(const void *w,
                                      const int16_t *const *xs,
                                      int n_px,
                                      const dl::base::XtensaConvParams *prm,
                                      void *const *out,
                                      int out_off);
void dl_xtensa_s16_depthwise_conv2d_mac16(const int16_t *x,
                                          const uint32_t *wt,
                                          int pairs,
                                          const dl::base::XtensaDwParams *prm,
                                          int16_t *out,
                                          const int32_t *init);
}

inline constexpr auto dl_xtensa_mac16_s8_conv_1x1 = +[](void *args) {
    dl::base::conv_loop_mac16_1x1(
        args, &dl_xtensa_s8_conv2d_1x1_mac16, dl_xtensa_s8_conv2d_1x1_px4, dl_xtensa_s8_conv2d_1x1_px1);
};
inline constexpr auto dl_xtensa_mac16_w8a16_conv_1x1 = +[](void *args) {
    dl::base::conv_loop_mac16_1x1(
        args, &dl_xtensa_w8a16_conv2d_1x1_mac16, dl_xtensa_w8a16_conv2d_1x1_px4, dl_xtensa_w8a16_conv2d_1x1_px1);
};
inline constexpr auto dl_xtensa_mac16_s16_conv_1x1 = +[](void *args) {
    dl::base::conv_loop_mac16_1x1(
        args, &dl_xtensa_s16_conv2d_1x1_mac16, dl_c_s16_conv2d_1x1_px4, dl_c_s16_conv2d_1x1_px1);
};
inline constexpr auto dl_xtensa_mac16_s16_dwconv =
    +[](void *args) { dl::base::dwconv_loop_mac16_s16(args, &dl_xtensa_s16_depthwise_conv2d_mac16); };
#endif
#endif
#endif

namespace dl {
namespace base {

struct dl_conv_sel_row {
    uint16_t key;
    void (*fn)();
};

static const dl_conv_sel_row dl_conv_sel[] = {
#include "select/dl_conv_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_conv_sel_len = sizeof(dl_conv_sel) / sizeof(dl_conv_sel[0]) - 1;

// Bitfield layout must stay synchronized with pack_conv_key() in esp-dl/spec/rules/conv.py.
static inline constexpr uint16_t conv_pack_key(
    int dtype, int group_dw, int kshape, int pad, int bias, int act, int per_ch, int c_align)
{
    const int ks = kshape & 3;
    const int p = (ks == 0) ? 0 : (pad & 1);
    return static_cast<uint16_t>((dtype & 3) | ((group_dw & 1) << 2) | (ks << 3) | (p << 5) | ((bias & 1) << 6) |
                                 ((act & 1) << 7) | ((per_ch & 1) << 8) | ((c_align & 1) << 9));
}

static inline uint16_t conv_key_from_args(const ConvArgs &args)
{
    const quant_type_t quant = args.quant_type;
    const int group_dw = args.is_depthwise ? 1 : 0;
    int dtype = 0; // s8
    if (quant == QUANT_TYPE_SYMM_W8A16) {
        dtype = 2;
    } else if (quant == QUANT_TYPE_SYMM_16BIT) {
        dtype = 1;
    }
    int kshape = 2; // hw
    if (!group_dw && args.filter_height == 1 && args.filter_width == 1) {
        kshape = 0;
    } else if (args.filter_height == 3 && args.filter_width == 3) {
        kshape = 1;
    }
    const int pad = (args.filter_height == 1 && args.filter_width == 1) ? 0 : (conv_has_padding(args) ? 1 : 0);
    int bias = 0;
    int act = 0;
    int per_ch = 0;
    int c_align = 0;
#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
#if CONFIG_PIE_V2_BOOST
    bias = args.bias_element ? 1 : 0;
    per_ch = (args.mac_shift == INT_MIN) ? 1 : 0;
#else
    bias = (args.bias_element && dtype != 0) ? 1 : 0;
#endif
    act = (args.activation_type == ReLU) ? 1 : 0;
    const int lanes = (dtype == 0) ? 16 : 8;
    c_align = ((args.input_channel % lanes == 0) && (args.output_channel % lanes == 0)) ? 1 : 0;
#endif
    return conv_pack_key(dtype, group_dw, kshape, pad, bias, act, per_ch, c_align);
}

dual_core_task_t conv_select_kernel(const ConvArgs &args)
{
    const uint16_t key = conv_key_from_args(args);
    if (dl_conv_sel_len == 0) {
        ESP_LOGE("Conv", "no Conv kernel for packed key 0x%04x", key);
        return nullptr;
    }
    const dl_conv_sel_row *first = dl_conv_sel;
    const dl_conv_sel_row *last = dl_conv_sel + dl_conv_sel_len;
    const dl_conv_sel_row *it =
        std::lower_bound(first, last, key, [](const dl_conv_sel_row &e, uint16_t k) { return e.key < k; });
    if (it == last || it->key != key || !it->fn) {
        ESP_LOGE("Conv", "no Conv kernel for packed key 0x%04x", key);
        return nullptr;
    }
    return reinterpret_cast<dual_core_task_t>(it->fn);
}

} // namespace base
} // namespace dl
