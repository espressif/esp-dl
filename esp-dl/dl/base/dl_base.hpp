#pragma once

#include "dl_define.hpp"
#include "dl_tensor_base.hpp"
#include <assert.h>
#include <functional>
#include <stdint.h>
#include <vector>

namespace dl {
namespace base {
using dual_core_task_t = void (*)(void *args);
void forward_dual_core(dual_core_task_t task_fn1, void *args1, dual_core_task_t task_fn2, void *args2);
void forward_dual_core(dual_core_task_t task_fn, void *args1, void *args2);

template <typename feature_t>
struct ArgsType {
    feature_t *input_element = nullptr;   /*!<  0 */
    int input_channel;                    /*!<  1 */
    int input_stride_y_offset;            /*!<  2 input_width_with_padding * input_channel_with_padding * stride_y */
    int input_stride_x_offset;            /*!<  3 input_channel_with_padding * stride_x */
    int input_dilation_y_offset;          /*!<  4 input_width_with_padding * input_channel_with_padding * dilation_y */
    int input_dilation_x_offset;          /*!<  5 input_channel_with_padding * dilation_x */
                                          //
    feature_t *output_element = nullptr;  /*!<  6 */
    int output_height;                    /*!<  7 */
    int output_width;                     /*!<  8 */
    int output_channel;                   /*!<  9 */
    int output_y_offset;                  /*!< 10 output_width_with_padding * output_channel_with_padding */
    int output_x_offset;                  /*!< 11 output_channel_with_padding */
                                          //
    const void *filter_element = nullptr; /*!< 12 */
    int filter_height;                    /*!< 13 */
    int filter_width;                     /*!< 14 */
    int filter_y_offset;                  /*!< 15 filter_width * input_channel */
    int mac_shift;                        /*!< 16 mac_shift = output.exponent - filter.exponent - input.exponent */
                                          //
    const void *bias_element = nullptr;   /*!< 17 */
                                          //
    activation_type_t activation_type;    /*!< 18 */
    int activation_alpha;                 /*!< 19 */
    const void *activation_alpha_ptr = nullptr; /*!< 20 */
    int activation_shift;                       /*!< 21 */
                                                //
    int c_rs1_1;                                /*!< 22 (input_channel >> 1) - 1 */
    int c_rs2_1;                                /*!< 23 (input_channel >> 2) - 1 */
    int n_div_x;                                /*!< 24 output_channel / (vector_width / element_width) */
    int c_div_x_1;                              /*!< 25 input_channel / (vector_width / element_width) - 1 */
#if CONFIG_PIE_V2_BOOST
    feature_t *tie_filter_channel_factor = nullptr; /*!< 26 */
#else
    int16_t *tie_filter_channel_factor = nullptr; /*!< 26 */
#endif
    //
    int xtensa_dilation_x_offset;     /*!< 27 (dilation_x * input_channel_with_padding - input_channel) *
                                         sizeof(feature_t)*/
    int xtensa_dilation_y_offset;     /*!< 28 */
                                      //
    int tie_conv2d_dilation_x_offset; /*!< 29 TODO: not used, to be deleted. | dilation_x * input_channel_with_padding *
                                         sizeof(feature_t) - (c_div_x_1 + 1) * 16 */
    int tie_conv2d_dilation_y_offset; /*!< 30 TODO: not used, to be deleted. | */
                                      //
    int tie_depth2d_dilation_x_offset; /*!< 31 */
    int tie_depth2d_dilation_y_offset; /*!< 32 */
    int tie_depth2d_next_hwx1;         /*!< 33 */
                                       //
    int c_remainder;                   /*!< 34 input_channel % (vector_width / element_width) * sizeof(feature_t) */
    int n_remainder;                   /*!< 35 */
    int filter_n_offset;               /*!< 36 filter_height * filter_width * input_channel */
    int filter_w_rs1_1;                /*!< 37 (filter_width >> 1) - 1 */
    int16_t *filter_channel_factor = nullptr; /*!< 38 */
    int input_channel_with_padding;           /*!< 39 */

    int filter_y_offset_unaligned;                  /*!< 40 */
    int filter_n_offset_unaligned;                  /*!< 41 */
    const void *filter_element_unaligned = nullptr; /*!< 42 */

    int output_shift; /*!< 43 */
    int output_scale; /*!< 44 */

    int padding_h_head;                       /*!< 45 */
    int padding_h_tail;                       /*!< 46 */
    int padding_w_head;                       /*!< 47 */
    int padding_w_tail;                       /*!< 48 */
    int dilation_h;                           /*!< 49 */
    int dilation_w;                           /*!< 50 */
    int stride_x;                             /*!< 51 */
    int stride_y;                             /*!< 52 */
    int input_y_offset;                       /*!< 53 */
    int filter_c;                             /*!< 54 */
    int xtensa_dilation_y_offset_stable;      /*!< 55 */
    int tie_depth2d_dilation_y_offset_stable; /*!< 56 */
    int input_width;                          /*!< 57 */

    int filter_y_offset_c; /*!< 58 */
    int filter_n_offset_c; /*!< 59 */

    int element_num;             /*!< 60 */
    int input_height;            /*!< 61 */
    void *debug_value = nullptr; /*!< 62 It will malloc 16 bytes memory if malloc_debug_memory = true */
    bool auto_split;
};

/**
 * @brief Handle to a kernel implementation.
 *
 * A wrapper rather than a bare function pointer alias so that default construction is null: load_*() leaves it unset
 * when no kernel matches the shape, and callers test `if (!i_impl_func)`.
 */
template <typename out_feature_t, typename in_feature_t, typename... feature_t>
struct ImplFunc_t {
    using func_t = void (*)(out_feature_t *, in_feature_t *, feature_t *..., void *);

    func_t func = nullptr;

    ImplFunc_t() = default;
    ImplFunc_t(func_t f) : func(f) {}

    ImplFunc_t &operator=(func_t f)
    {
        func = f;
        return *this;
    }

    explicit operator bool() const { return func != nullptr; }

    void operator()(out_feature_t *output, in_feature_t *input, feature_t *...inputs, void *args) const
    {
        func(output, input, inputs..., args);
    }
};

typedef void (*c_impl_acti_s16_t)(int16_t *, int16_t *, const ArgsType<int16_t> &);
typedef void (*c_impl_acti_s8_t)(int8_t *, int8_t *, const ArgsType<int8_t> &);

/**
 * @brief Get the activation args object
 *
 * @tparam feature_t
 * @param output
 * @param input
 * @param activate
 * @param activation_alpha
 * @param runtime_mode
 * @return std::vector<ArgsType<feature_t>>
 */
template <typename feature_t>
std::vector<ArgsType<feature_t>> get_activation_args(TensorBase *output,
                                                     TensorBase *input,
                                                     const activation_type_t activate = Linear,
                                                     TensorBase *activation_alpha = nullptr,
                                                     const runtime_mode_t runtime_mode = RUNTIME_MODE_AUTO)
{
    ArgsType<feature_t> args;
    int input_channel = input->shape.back();
    int output_channel = output->shape.back();
    args.input_element = (feature_t *)input->get_element_ptr();
    args.input_channel = input_channel;
    args.input_stride_x_offset = input_channel;

    args.output_element = (feature_t *)output->get_element_ptr();
    args.output_height = 1;
    args.output_width = output->get_size() / output_channel;
    args.output_channel = output_channel;
    args.output_x_offset = output_channel;

    args.output_scale = 1;
    if (output->exponent == input->exponent)
        args.output_shift = 0;
    else
        args.output_shift = output->exponent - input->exponent;

    if (args.output_shift < 0) { // ( * output_scale ) >> output_shift
        args.output_scale = 1 << (-args.output_shift);
        args.output_shift = 0;
    }

    switch (activate) {
    case ReLU:
        args.activation_alpha = 0;
        args.activation_shift = 0;
        args.activation_alpha_ptr = NULL;
        break;
    case LeakyReLU:
        args.activation_alpha = *((int *)activation_alpha->get_element_ptr());
        args.activation_shift = -activation_alpha->exponent;
        args.activation_alpha_ptr = NULL;
        break;
    case PReLU:
        args.activation_alpha_ptr = activation_alpha->get_element_ptr();
        args.activation_shift = output->exponent - input->exponent - activation_alpha->exponent;
        break;
    default:
        args.activation_alpha_ptr = NULL;
        args.activation_shift = -1;
        break;
    }
    // for ISA
    int u = 16 / sizeof(feature_t);
    args.c_div_x_1 = input_channel / u - 1;
    args.c_remainder = (args.input_channel % u) * sizeof(feature_t);

    int c_div_x = input_channel / u;
    args.n_div_x = c_div_x;
    args.c_rs1_1 = DL_MAX(c_div_x / 2 - 1, 0);     // actually c / 2u - 1
    args.c_rs2_1 = c_div_x - 2 * args.c_rs1_1 - 1; // actually c left - 1

    // TODO: slice
    std::vector<ArgsType<feature_t>> m_args(1, args);
    if (runtime_mode == RUNTIME_MODE_MULTI_CORE) {
        // TODO:
    }

    return m_args;
}

template <typename feature_t>
void activation_shell(const ArgsType<feature_t> &args,
                      ImplFunc_t<feature_t, feature_t> i_impl_func,
                      void (*c_impl_func)(feature_t *, feature_t *, const ArgsType<feature_t> &))
{
    feature_t *input_ptr = (feature_t *)args.input_element;
    feature_t *output_ptr = (feature_t *)args.output_element;
    size_t loop_size = args.output_height * args.output_width;

    if (i_impl_func) {
        for (size_t i = 0; i < loop_size; i++) {
            i_impl_func(output_ptr, input_ptr, (void *const)&args);
            input_ptr += args.input_stride_x_offset;
            output_ptr += args.output_x_offset;
        }
    } else // run c_impl_func
    {
        for (size_t i = 0; i < loop_size; i++) {
            c_impl_func(output_ptr, input_ptr, args);
            input_ptr += args.input_stride_x_offset;
            output_ptr += args.output_x_offset;
        }
    }
    return;
}

template <typename feature_t>
struct resizeArgsType {
    feature_t *input_element; /*!<  0 */
    int input_height;         /*!<  1 */
    int input_width;          /*!<  2 */
    int input_channel;        /*!<  3 */

    feature_t *output_element; /*!<  4 */
    int output_x_offset;       /*!<  5 */
    int output_y_offset;       /*!<  6 */

    resize_mode_t resize_mode; /*!<  7 */

    float scale_h; /*!<  8 */
    float scale_w; /*!<  9 */

    int c_div_x;     /*!< 10 */
    int c_remainder; /*!< 11 */

    int output_shift;    /*!< 12 */
    int output_scale;    /*!< 13 */
    int dims;            /*!< 14 */
    int output_height;   /*!< 15 */
    int output_width;    /*!< 16 */
    int align_corners;   /*!< 17 */
    float scale_h_inv;   /*!< 18 */
    float scale_w_inv;   /*!< 19 */
    float *cache;        /*!< 20 */
    int input_exponent;  /*!< 21 */
    int output_exponent; /*!< 22 */
};

struct requantizeArgsType {
    void *input_element;  /*!< 0 */
    void *output_element; /*!< 1 */

    int size_div_x;         /*!< 2 */
    int in_size_remainder;  /*!< 3 */
    int out_size_remainder; /*!< 4 */
    int output_shift;       /*!< 5 */
    int output_scale;       /*!< 6 */
};

} // namespace base
} // namespace dl
