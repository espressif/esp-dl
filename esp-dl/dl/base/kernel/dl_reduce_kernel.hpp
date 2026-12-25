#pragma once

#include "dl_define.hpp"
#include <cstddef>
#include <cstdint>

namespace dl {
namespace base {

inline constexpr int kMaxReduceDims = 8;

enum class ReduceMode : uint8_t {
    NoOp = 0,        /*!< No axis reduced (identity copy when input != output) */
    InnerReduce = 1, /*!< Innermost merged segment is Reduce (contiguous row reduction) */
    InnerKeep = 2,   /*!< Innermost merged segment is Keep (vertical channel-tile reduction across rows) */
};

using reduce_kernel_fn_t = void (*)(void *args);

/**
 * @brief Unified task & kernel argument struct for all Reduce operators.
 *
 * Leading fields (offsets 0..239) are locked via static_assert so self-contained PIE
 * assembly (.S) and C kernels can read inner reduction parameters, pointers, and
 * outer Keep odometer tables directly from `void *args`.
 */
struct ReduceArgs {
    int32_t c_div_x;                    /*!< offset   0 (4B): inner_len / VLEN */
    int32_t c_remainder;                /*!< offset   4 (4B): (inner_len % VLEN) * sizeof(T) (0..15 bytes) */
    int32_t shift;                      /*!< offset   8 (4B): exponent shift (out_exp - in_exp or out_exp - 2*in_exp) */
    int32_t rows;                       /*!< offset  12 (4B): InnerKeep innermost vertical row count (>= 1) */
    int32_t row_stride;                 /*!< offset  16 (4B): InnerKeep innermost vertical row byte stride */
    int32_t red_dims;                   /*!< offset  20 (4B): outer reduction odometer dims (0 for R/KR/RK/KRK) */
    int32_t red_shape[kMaxReduceDims];  /*!< offset  24 (32B): outer reduction dim lengths (innermost first) */
    int32_t red_stride[kMaxReduceDims]; /*!< offset  56 (32B): outer reduction byte strides (innermost first) */
    int32_t red_rewind[kMaxReduceDims]; /*!< offset  88 (32B): precomputed red_stride[d] * (red_shape[d] - 1) */
    float div_scale;                    /*!< offset 120 (4B): red_count * 2^(out_exp - in_exp) for Mean FPU div */
    int32_t red_count;                  /*!< offset 124 (4B): total reduced elements per output element */

    void *output_element;                /*!< offset 128 (4B): output tensor buffer pointer */
    const void *input_element;           /*!< offset 132 (4B): input tensor buffer pointer */
    int32_t out_step_bytes;              /*!< offset 136 (4B): output byte advance per Keep slice */
    int32_t keep_dims;                   /*!< offset 140 (4B): outer Keep odometer dims (0 for R/RK, 1 for KR/KRK) */
    int32_t keep_shape[kMaxReduceDims];  /*!< offset 144 (32B): outer Keep dim lengths (innermost first) */
    int32_t keep_stride[kMaxReduceDims]; /*!< offset 176 (32B): outer Keep input byte strides (innermost first) */
    int32_t keep_rewind[kMaxReduceDims]; /*!< offset 208 (32B): precomputed keep_stride[d] * (keep_shape[d] - 1) */

    int inner_len;       /*!< Length of innermost merged segment (R0 for InnerReduce, K0 for InnerKeep) */
    int inner_bytes;     /*!< inner_len * elem_bytes */
    int outer_red_count; /*!< Product of outer reduction dims: prod(red_shape[0..red_dims-1]) */
    int out_size;        /*!< Total output elements for this task */

    int input_exp;
    int output_exp;

    float input_scale;      /*!< dl::pow2_f32(input_exp), or dl::pow2_f32(2*input_exp) for L2 */
    float output_rescale;   /*!< dl::inv_pow2_f32(output_exp) */
    const float *exp_table; /*!< Optional 256-entry LUT for s8 ReduceLogSumExp */

    ReduceMode reduce_mode;
    dtype_t dtype;
};

#if __SIZEOF_POINTER__ == 4
static_assert(offsetof(ReduceArgs, c_div_x) == 0, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, c_remainder) == 4, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, shift) == 8, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, rows) == 12, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, row_stride) == 16, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, red_dims) == 20, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, red_shape) == 24, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, red_stride) == 56, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, red_rewind) == 88, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, div_scale) == 120, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, red_count) == 124, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, output_element) == 128, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, input_element) == 132, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, out_step_bytes) == 136, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, keep_dims) == 140, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, keep_shape) == 144, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, keep_stride) == 176, "ReduceArgs ABI mismatch");
static_assert(offsetof(ReduceArgs, keep_rewind) == 208, "ReduceArgs ABI mismatch");
#endif

using reduce_select_fn_t = reduce_kernel_fn_t (*)(const ReduceArgs &args);

// Per-operator kernel selectors (10 physical tables).
// Each selector lives in its own function/data section (-ffunction-sections -fdata-sections)
// so --gc-sections reclaims unused operators and all of their kernels automatically.
reduce_kernel_fn_t reduce_sum_select_kernel(const ReduceArgs &args);
reduce_kernel_fn_t reduce_mean_select_kernel(const ReduceArgs &args);
reduce_kernel_fn_t reduce_max_select_kernel(const ReduceArgs &args);
reduce_kernel_fn_t reduce_min_select_kernel(const ReduceArgs &args);
reduce_kernel_fn_t reduce_l1_select_kernel(const ReduceArgs &args);
reduce_kernel_fn_t reduce_l2_select_kernel(const ReduceArgs &args);
reduce_kernel_fn_t reduce_sum_square_select_kernel(const ReduceArgs &args);
reduce_kernel_fn_t reduce_prod_select_kernel(const ReduceArgs &args);
reduce_kernel_fn_t reduce_log_sum_select_kernel(const ReduceArgs &args);
reduce_kernel_fn_t reduce_log_sum_exp_select_kernel(const ReduceArgs &args);

} // namespace base
} // namespace dl
