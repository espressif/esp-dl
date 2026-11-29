#pragma once

#include "dl_define.hpp"
#include "dl_define_private.hpp"
#include <cstddef>
#include <cstdint>

namespace dl {
namespace base {

using dual_core_task_t = void (*)(void *args);

inline int conv_feature_bytes(quant_type_t q)
{
    return (q == QUANT_TYPE_SYMM_8BIT) ? 1 : 2;
}

inline int conv_filter_bytes(quant_type_t q)
{
    return (q == QUANT_TYPE_SYMM_16BIT) ? 2 : 1;
}

inline const void *conv_ptr_add(const void *p, int n_elems, int elem_bytes)
{
    return (const char *)p + (size_t)n_elems * (size_t)elem_bytes;
}

inline void *conv_ptr_add(void *p, int n_elems, int elem_bytes)
{
    return const_cast<void *>(conv_ptr_add(static_cast<const void *>(p), n_elems, elem_bytes));
}

/**
 * @brief Unified task & kernel argument struct for Conv / Gemm / MatMul(as_conv).
 *
 * The leading 76 bytes (offsets 0..75) are locked via static_assert so PIE assembly (.S)
 * and C kernels can read inner kernel fields at fixed offsets while outer loop fields
 * evolve freely. On PIE targets, feature, filter, and bias pointers are assumed 16-byte aligned.
 */
struct ConvArgs {
    const void *filter_element = nullptr; /*!<  0: offset  0 (4B) */
    int32_t filter_height;                /*!<  1: offset  4 (4B) */
    int32_t filter_width;                 /*!<  2: offset  8 (4B) */
    int32_t filter_y_offset;              /*!<  3: offset 12 (4B) */
    int32_t filter_n_offset;              /*!<  4: offset 16 (4B) */
    int32_t mac_shift;                    /*!<  5: offset 20 (4B): output.exp - filter.exp - input.exp */
    const void *bias_element = nullptr;   /*!<  6: offset 24 (4B) */
    void *mac_shift_ptr = nullptr;        /*!<  7: offset 28 (4B): per-channel mac_shift table */
    int32_t input_channel;                /*!<  8: offset 32 (4B) */
    int32_t output_channel;               /*!<  9: offset 36 (4B) */
    int32_t c_div_x_1;                    /*!< 10: offset 40 (4B): input_channel / VLEN - 1 */
    int32_t c_remainder;                  /*!< 11: offset 44 (4B): (input_channel % VLEN) * feat_bytes */

    union {
        struct {
            int32_t n_div_x;           /*!< 12: offset 48 (4B): output_channel / VLEN */
            int32_t n_remainder;       /*!< 13: offset 52 (4B): output_channel % VLEN */
            int32_t dilation_x_offset; /*!< 14: offset 56 (4B): (dilation_w * C - C) * feat_bytes */
            int32_t dilation_y_offset; /*!< 15: offset 60 (4B) */
        } conv;
        struct {
            int32_t dilation_x_offset; /*!< 12: offset 48 (4B): dilation_w * C * feat_bytes */
            int32_t dilation_y_offset; /*!< 13: offset 52 (4B) */
            int32_t next_hwx1;         /*!< 14: offset 56 (4B) */
            int32_t filter_w_rs1_1;    /*!< 15: offset 60 (4B): (filter_width >> 1) - 1 */
        } dw;
        struct {
            int32_t input_dilation_y_offset; /*!< 12: offset 48 (4B): input_width * C * dilation_h */
            int32_t input_dilation_x_offset; /*!< 13: offset 52 (4B): C * dilation_w */
            int32_t filter_y_offset_c;       /*!< 14: offset 56 (4B): filter_width * filter_c */
            int32_t filter_n_offset_c;       /*!< 15: offset 60 (4B): filter_height * filter_y_offset_c */
        } c;
    };

    int32_t filter_y_offset_unaligned;              /*!< 16: offset 64 (4B) */
    int32_t filter_n_offset_unaligned;              /*!< 17: offset 68 (4B) */
    const void *filter_element_unaligned = nullptr; /*!< 18: offset 72 (4B) */

    void *input_element = nullptr;
    void *output_element = nullptr;
    int input_height;
    int input_width;
    int output_height;
    int output_width;
    int input_stride_y_offset;
    int input_stride_x_offset;
    int input_y_offset;
    int output_y_offset;
    int output_x_offset;
    int padding_h_head;
    int padding_h_tail;
    int padding_w_head;
    int padding_w_tail;
    int dilation_h;
    int dilation_w;
    int stride_x;
    int stride_y;
    int filter_c;
#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
    int dilation_y_offset_stable;
#endif
    activation_type_t activation_type;
    bool is_depthwise = false;
    quant_type_t quant_type = QUANT_TYPE_NONE;
};

#if __SIZEOF_POINTER__ == 4
static_assert(offsetof(ConvArgs, filter_element) == 0, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, filter_height) == 4, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, filter_width) == 8, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, filter_y_offset) == 12, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, filter_n_offset) == 16, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, mac_shift) == 20, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, bias_element) == 24, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, mac_shift_ptr) == 28, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, input_channel) == 32, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, output_channel) == 36, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, c_div_x_1) == 40, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, c_remainder) == 44, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, conv.n_div_x) == 48, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, conv.n_remainder) == 52, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, conv.dilation_x_offset) == 56, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, conv.dilation_y_offset) == 60, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, dw.dilation_x_offset) == 48, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, dw.dilation_y_offset) == 52, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, dw.next_hwx1) == 56, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, dw.filter_w_rs1_1) == 60, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, c.input_dilation_y_offset) == 48, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, c.input_dilation_x_offset) == 52, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, c.filter_y_offset_c) == 56, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, c.filter_n_offset_c) == 60, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, filter_y_offset_unaligned) == 64, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, filter_n_offset_unaligned) == 68, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, filter_element_unaligned) == 72, "ConvArgs ABI mismatch");
static_assert(offsetof(ConvArgs, input_element) == 76, "ConvArgs ABI mismatch");
#endif

inline bool conv_has_padding(const ConvArgs &args)
{
    return args.padding_h_head || args.padding_w_head || args.padding_h_tail || args.padding_w_tail;
}

dual_core_task_t conv_select_kernel(const ConvArgs &args);

} // namespace base
} // namespace dl
