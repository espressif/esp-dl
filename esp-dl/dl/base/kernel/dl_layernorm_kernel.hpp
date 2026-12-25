#pragma once

#include "dl_define.hpp"
#include <cstddef>
#include <cstdint>

namespace dl {
namespace base {

using layernorm_fn_t = void (*)(void *args);

/**
 * @brief Unified task & kernel argument struct for LayerNormalization.
 *
 * The leading 52 bytes (offsets 0..51) are locked via static_assert so PIE assembly (.S)
 * and C kernels can read pointers and precomputed constants directly from `void *args`.
 */
struct LayerNormArgs {
    void *output_element;      /*!< 0:  offset  0 (4B): output row pointer */
    const void *input_element; /*!< 1:  offset  4 (4B): input row pointer */
    const void *scale_element; /*!< 2:  offset  8 (4B): scale pointer (nullptr if no scale) */
    const void *bias_element;  /*!< 3:  offset 12 (4B): bias pointer (nullptr if no bias) */
    int32_t inner_dim;         /*!< 4:  offset 16 (4B): normalized dimension length n */
    int32_t outer_num;         /*!< 5:  offset 20 (4B): number of rows assigned to this task */
    float inv_n;               /*!< 6:  offset 24 (4B): 1.0f / inner_dim */
    float inv_n2_is2;          /*!< 7:  offset 28 (4B): (1.0f / inner_dim)^2 * 2^(2 * e_x) */
    float epsilon;             /*!< 8:  offset 32 (4B): epsilon (e.g. 1e-5f) */
    float scale_x;             /*!< 9:  offset 36 (4B): 2^e_x */
    int32_t s_total_base;      /*!< 10: offset 40 (4B): 15 - (e_w - e_y) */
    int32_t e_b_minus_y;       /*!< 11: offset 44 (4B): has_bias ? (e_b - e_y) : -1024 */
    int32_t s2_max;            /*!< 12: offset 48 (4B): has_bias ? clamp(14 + (e_y - e_b), 8, 20) : 14 */

    dtype_t dtype;
};

#if __SIZEOF_POINTER__ == 4
static_assert(offsetof(LayerNormArgs, output_element) == 0, "LayerNormArgs ABI mismatch");
static_assert(offsetof(LayerNormArgs, input_element) == 4, "LayerNormArgs ABI mismatch");
static_assert(offsetof(LayerNormArgs, scale_element) == 8, "LayerNormArgs ABI mismatch");
static_assert(offsetof(LayerNormArgs, bias_element) == 12, "LayerNormArgs ABI mismatch");
static_assert(offsetof(LayerNormArgs, inner_dim) == 16, "LayerNormArgs ABI mismatch");
static_assert(offsetof(LayerNormArgs, outer_num) == 20, "LayerNormArgs ABI mismatch");
static_assert(offsetof(LayerNormArgs, inv_n) == 24, "LayerNormArgs ABI mismatch");
static_assert(offsetof(LayerNormArgs, inv_n2_is2) == 28, "LayerNormArgs ABI mismatch");
static_assert(offsetof(LayerNormArgs, epsilon) == 32, "LayerNormArgs ABI mismatch");
static_assert(offsetof(LayerNormArgs, scale_x) == 36, "LayerNormArgs ABI mismatch");
static_assert(offsetof(LayerNormArgs, s_total_base) == 40, "LayerNormArgs ABI mismatch");
static_assert(offsetof(LayerNormArgs, e_b_minus_y) == 44, "LayerNormArgs ABI mismatch");
static_assert(offsetof(LayerNormArgs, s2_max) == 48, "LayerNormArgs ABI mismatch");
#endif

layernorm_fn_t layernorm_select_kernel(const LayerNormArgs &args);

} // namespace base
} // namespace dl
