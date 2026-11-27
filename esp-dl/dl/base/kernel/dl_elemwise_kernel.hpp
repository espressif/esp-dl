#pragma once

#include "dl_define.hpp"
#include <cstddef>
#include <cstdint>

namespace dl {
namespace base {

inline constexpr int kMaxElemwiseOuterDims = 8;

enum class ElemwiseBcast : uint8_t {
    _NN = 0,
    _N1 = 1,
    _1N = 2,
};

using elemwise_kernel_fn_t = void (*)(void *args);

/**
 * @brief Unified task & kernel argument struct for all element-wise binary operators.
 *
 * Leading fields (offsets 0..207) are locked via static_assert so self-contained PIE
 * assembly (.S) and C kernels can read pointers, 2D row parameters, and N-D Odometer
 * tables directly from `void *args`.
 */
struct ElemwiseArgs {
    void *output_element;       /*!< 0:  offset   0 (4B): output tensor base pointer */
    const void *input0_element; /*!< 1:  offset   4 (4B): input0 tensor base pointer */
    const void *input1_element; /*!< 2:  offset   8 (4B): input1 tensor base pointer */
    int32_t output_d0;          /*!< 3:  offset  12 (4B): innermost dimension length d0 */
    int32_t c_div_x;            /*!< 4:  offset  16 (4B): output_d0 / VLEN */
    int32_t c_remainder;        /*!< 5:  offset  20 (4B): (output_d0 % VLEN) * sizeof(in_t) */
    int32_t mul_shift;          /*!< 6:  offset  24 (4B): output->exponent - input0->exponent - input1->exponent */
    int32_t rows;               /*!< 7:  offset  28 (4B): 1st outer loop row count (>= 1; 1 when D==0) */
    int32_t out_stride;         /*!< 8:  offset  32 (4B): output row byte stride (output_d0 * sizeof(out_t)) */
    int32_t in0_stride;         /*!< 9:  offset  36 (4B): input0 row byte stride (0 if broadcast) */
    int32_t in1_stride;         /*!< 10: offset  40 (4B): input1 row byte stride (0 if broadcast) */
    int32_t outer_dims;         /*!< 11: offset  44 (4B): Odometer dims above rows (0 when D<=1) */
    int32_t out_shape[kMaxElemwiseOuterDims];      /*!< 12: offset  48 (32B): Odometer dim lengths (innermost first) */
    int32_t odo_in0_stride[kMaxElemwiseOuterDims]; /*!< 13: offset  80 (32B): Odometer in0 advance (adjusted by
                                                      -(rows-1)*in0_stride) */
    int32_t odo_in1_stride[kMaxElemwiseOuterDims]; /*!< 14: offset 112 (32B): Odometer in1 advance (adjusted by
                                                      -(rows-1)*in1_stride) */
    int32_t odo_in0_rewind[kMaxElemwiseOuterDims]; /*!< 15: offset 144 (32B): Odometer in0 rewind = raw_stride * (shape
                                                      - 1) */
    int32_t odo_in1_rewind[kMaxElemwiseOuterDims]; /*!< 16: offset 176 (32B): Odometer in1 rewind = raw_stride * (shape
                                                      - 1) */

    int input0_d0;
    int input1_d0;

    int input0_exp;
    int input1_exp;
    int output_exp;

    // Derived float scales (populated on demand by Mul/Div/Pow/Mod; 0.0f otherwise).
    float input0_scale;
    float input1_scale;
    float output_rescale;
    const int8_t *table;

    ElemwiseBcast bcast;
    dtype_t in_dtype;
    dtype_t out_dtype;
};

#if __SIZEOF_POINTER__ == 4
static_assert(offsetof(ElemwiseArgs, output_element) == 0, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, input0_element) == 4, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, input1_element) == 8, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, output_d0) == 12, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, c_div_x) == 16, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, c_remainder) == 20, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, mul_shift) == 24, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, rows) == 28, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, out_stride) == 32, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, in0_stride) == 36, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, in1_stride) == 40, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, outer_dims) == 44, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, out_shape) == 48, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, odo_in0_stride) == 80, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, odo_in1_stride) == 112, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, odo_in0_rewind) == 144, "ElemwiseArgs ABI mismatch");
static_assert(offsetof(ElemwiseArgs, odo_in1_rewind) == 176, "ElemwiseArgs ABI mismatch");
#endif

using elemwise_select_fn_t = elemwise_kernel_fn_t (*)(const ElemwiseArgs &args);

// Per-operator kernel selectors (14 physical tables; Less/LessOrEqual reuse Greater/GreaterOrEqual).
// Each selector lives in its own function/data section (-ffunction-sections -fdata-sections)
// so --gc-sections reclaims unused operators and all of their kernels automatically.
elemwise_kernel_fn_t add_select_kernel(const ElemwiseArgs &args);
elemwise_kernel_fn_t sub_select_kernel(const ElemwiseArgs &args);
elemwise_kernel_fn_t mul_select_kernel(const ElemwiseArgs &args);
elemwise_kernel_fn_t div_select_kernel(const ElemwiseArgs &args);
elemwise_kernel_fn_t pow_select_kernel(const ElemwiseArgs &args);
elemwise_kernel_fn_t mod_select_kernel(const ElemwiseArgs &args);
elemwise_kernel_fn_t equal_select_kernel(const ElemwiseArgs &args);
elemwise_kernel_fn_t greater_select_kernel(const ElemwiseArgs &args);
elemwise_kernel_fn_t greater_or_equal_select_kernel(const ElemwiseArgs &args);
elemwise_kernel_fn_t and_select_kernel(const ElemwiseArgs &args);
elemwise_kernel_fn_t or_select_kernel(const ElemwiseArgs &args);
elemwise_kernel_fn_t xor_select_kernel(const ElemwiseArgs &args);
elemwise_kernel_fn_t min_select_kernel(const ElemwiseArgs &args);
elemwise_kernel_fn_t max_select_kernel(const ElemwiseArgs &args);

} // namespace base
} // namespace dl
