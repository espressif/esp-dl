#pragma once

#include "dl_define.hpp"
#include <cstddef>
#include <cstdint>

namespace dl {
namespace base {

using lpnorm_fn_t = void (*)(void *args);

/**
 * @brief Unified task & kernel argument struct for LpNormalization.
 *
 * The leading 36 bytes (offsets 0..35) are locked via static_assert so PIE assembly (.S)
 * and C kernels can read pointers and strides directly from `void *args`.
 */
struct LpNormArgs {
    void *output_element;       /*!< 0: offset  0 (4B): output pointer */
    const void *input_element;  /*!< 1: offset  4 (4B): input pointer */
    int32_t outer_num;          /*!< 2: offset  8 (4B): outer slices assigned to this task */
    int32_t reduce_len;         /*!< 3: offset 12 (4B): length along normalized axis */
    int32_t inner_stride;       /*!< 4: offset 16 (4B): inner channels assigned to this task (1 for IR) */
    int32_t row_stride_bytes;   /*!< 5: offset 20 (4B): full row stride in bytes */
    int32_t outer_stride_bytes; /*!< 6: offset 24 (4B): full outer slice stride in bytes */
    float out_scale;            /*!< 7: offset 28 (4B): dl::inv_pow2_f32(output->exponent) = 2^(-e_y) */
    int32_t p;                  /*!< 8: offset 32 (4B): norm order (1 or 2) */

    dtype_t dtype;
};

#if __SIZEOF_POINTER__ == 4
static_assert(offsetof(LpNormArgs, output_element) == 0, "LpNormArgs ABI mismatch");
static_assert(offsetof(LpNormArgs, input_element) == 4, "LpNormArgs ABI mismatch");
static_assert(offsetof(LpNormArgs, outer_num) == 8, "LpNormArgs ABI mismatch");
static_assert(offsetof(LpNormArgs, reduce_len) == 12, "LpNormArgs ABI mismatch");
static_assert(offsetof(LpNormArgs, inner_stride) == 16, "LpNormArgs ABI mismatch");
static_assert(offsetof(LpNormArgs, row_stride_bytes) == 20, "LpNormArgs ABI mismatch");
static_assert(offsetof(LpNormArgs, outer_stride_bytes) == 24, "LpNormArgs ABI mismatch");
static_assert(offsetof(LpNormArgs, out_scale) == 28, "LpNormArgs ABI mismatch");
static_assert(offsetof(LpNormArgs, p) == 32, "LpNormArgs ABI mismatch");
#endif

lpnorm_fn_t lpnorm_select_kernel(const LpNormArgs &args);

} // namespace base
} // namespace dl
