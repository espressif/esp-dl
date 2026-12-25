#pragma once

#include "dl_define.hpp"
#include <cstddef>
#include <cstdint>

namespace dl {
namespace base {

using rmsnorm_fn_t = void (*)(void *args);

/**
 * @brief Unified task & kernel argument struct for RMSNormalization.
 *
 * The leading 36 bytes (offsets 0..35) are locked via static_assert so PIE assembly (.S)
 * and C kernels can read pointers and precomputed constants directly from `void *args`.
 */
struct RMSNormArgs {
    void *output_element;      /*!< 0: offset  0 (4B): output row pointer */
    const void *input_element; /*!< 1: offset  4 (4B): input row pointer */
    const void *scale_element; /*!< 2: offset  8 (4B): scale pointer */
    int32_t inner_dim;         /*!< 3: offset 12 (4B): normalized dimension length n */
    int32_t outer_num;         /*!< 4: offset 16 (4B): number of rows assigned to this task */
    float inv_n_is2;           /*!< 5: offset 20 (4B): (1.0f / n) * 2^(2 * e_x) (or 1.0f / n for f32) */
    float epsilon;             /*!< 6: offset 24 (4B): epsilon (e.g. 1e-5f) */
    float scale_x;             /*!< 7: offset 28 (4B): 2^e_x (int scale) or 2^(e_x - e_y) (f32 scale) */
    int32_t s_total_base;      /*!< 8: offset 32 (4B): 15 - (e_w - e_y) (0 for f32 / f32-scale) */

    dtype_t dtype;
    dtype_t scale_dtype;
};

#if __SIZEOF_POINTER__ == 4
static_assert(offsetof(RMSNormArgs, output_element) == 0, "RMSNormArgs ABI mismatch");
static_assert(offsetof(RMSNormArgs, input_element) == 4, "RMSNormArgs ABI mismatch");
static_assert(offsetof(RMSNormArgs, scale_element) == 8, "RMSNormArgs ABI mismatch");
static_assert(offsetof(RMSNormArgs, inner_dim) == 12, "RMSNormArgs ABI mismatch");
static_assert(offsetof(RMSNormArgs, outer_num) == 16, "RMSNormArgs ABI mismatch");
static_assert(offsetof(RMSNormArgs, inv_n_is2) == 20, "RMSNormArgs ABI mismatch");
static_assert(offsetof(RMSNormArgs, epsilon) == 24, "RMSNormArgs ABI mismatch");
static_assert(offsetof(RMSNormArgs, scale_x) == 28, "RMSNormArgs ABI mismatch");
static_assert(offsetof(RMSNormArgs, s_total_base) == 32, "RMSNormArgs ABI mismatch");
#endif

rmsnorm_fn_t rmsnorm_select_kernel(const RMSNormArgs &args);

} // namespace base
} // namespace dl
