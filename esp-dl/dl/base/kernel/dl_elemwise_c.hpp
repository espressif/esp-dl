#pragma once

// Compile-time names for the C element-wise kernels. select/dl_<op>_select.inc
// casts these names to void (*)(); they are pointers to the template/function
// instantiations, not wrapper functions.

#include "dl_elemwise_kernel.hpp"

namespace dl {
namespace base {

// Internal compile-time tag for elemwise_c_direct<> template instantiation only.
enum class ElemwiseDirectOp : uint8_t {
    Add,
    Sub,
    Equal,
    Greater,
    GreaterOrEqual,
    And,
    Or,
    Xor,
    Min,
    Max,
};

template <ElemwiseDirectOp Op, typename OutT, typename InT, ElemwiseBcast Mode>
void elemwise_c_direct(void *args);

template <typename T, ElemwiseBcast Mode>
void elemwise_c_mul(void *args);

template <typename T, ElemwiseBcast Mode>
void elemwise_c_div(void *args);

template <typename T, ElemwiseBcast Mode>
void elemwise_c_pow(void *args);

template <typename T, ElemwiseBcast Mode>
void elemwise_c_mod(void *args);

} // namespace base
} // namespace dl

// Add
inline constexpr auto dl_c_s8_add_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Add, int8_t, int8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s8_add_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Add, int8_t, int8_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s16_add_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Add, int16_t, int16_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s16_add_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Add, int16_t, int16_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_f32_add_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Add, float, float, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_f32_add_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Add, float, float, dl::base::ElemwiseBcast::_N1>;

// Sub
inline constexpr auto dl_c_s8_sub_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Sub, int8_t, int8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s8_sub_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Sub, int8_t, int8_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s8_sub_1_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Sub, int8_t, int8_t, dl::base::ElemwiseBcast::_1N>;
inline constexpr auto dl_c_s16_sub_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Sub, int16_t, int16_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s16_sub_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Sub, int16_t, int16_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s16_sub_1_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Sub, int16_t, int16_t, dl::base::ElemwiseBcast::_1N>;
inline constexpr auto dl_c_f32_sub_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Sub, float, float, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_f32_sub_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Sub, float, float, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_f32_sub_1_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Sub, float, float, dl::base::ElemwiseBcast::_1N>;

// Mul
inline constexpr auto dl_c_s8_mul_n_n = &dl::base::elemwise_c_mul<int8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s8_mul_n_1 = &dl::base::elemwise_c_mul<int8_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s16_mul_n_n = &dl::base::elemwise_c_mul<int16_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s16_mul_n_1 = &dl::base::elemwise_c_mul<int16_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_f32_mul_n_n = &dl::base::elemwise_c_mul<float, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_f32_mul_n_1 = &dl::base::elemwise_c_mul<float, dl::base::ElemwiseBcast::_N1>;

// Div
inline constexpr auto dl_c_s8_div_n_n = &dl::base::elemwise_c_div<int8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s8_div_n_1 = &dl::base::elemwise_c_div<int8_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s8_div_1_n = &dl::base::elemwise_c_div<int8_t, dl::base::ElemwiseBcast::_1N>;
inline constexpr auto dl_c_s16_div_n_n = &dl::base::elemwise_c_div<int16_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s16_div_n_1 = &dl::base::elemwise_c_div<int16_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s16_div_1_n = &dl::base::elemwise_c_div<int16_t, dl::base::ElemwiseBcast::_1N>;
inline constexpr auto dl_c_f32_div_n_n = &dl::base::elemwise_c_div<float, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_f32_div_n_1 = &dl::base::elemwise_c_div<float, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_f32_div_1_n = &dl::base::elemwise_c_div<float, dl::base::ElemwiseBcast::_1N>;

// Pow
inline constexpr auto dl_c_s8_pow_n_n = &dl::base::elemwise_c_pow<int8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s8_pow_n_1 = &dl::base::elemwise_c_pow<int8_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s8_pow_1_n = &dl::base::elemwise_c_pow<int8_t, dl::base::ElemwiseBcast::_1N>;
inline constexpr auto dl_c_s16_pow_n_n = &dl::base::elemwise_c_pow<int16_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s16_pow_n_1 = &dl::base::elemwise_c_pow<int16_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s16_pow_1_n = &dl::base::elemwise_c_pow<int16_t, dl::base::ElemwiseBcast::_1N>;
inline constexpr auto dl_c_f32_pow_n_n = &dl::base::elemwise_c_pow<float, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_f32_pow_n_1 = &dl::base::elemwise_c_pow<float, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_f32_pow_1_n = &dl::base::elemwise_c_pow<float, dl::base::ElemwiseBcast::_1N>;

// Mod
inline constexpr auto dl_c_s8_mod_n_n = &dl::base::elemwise_c_mod<int8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s8_mod_n_1 = &dl::base::elemwise_c_mod<int8_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s8_mod_1_n = &dl::base::elemwise_c_mod<int8_t, dl::base::ElemwiseBcast::_1N>;
inline constexpr auto dl_c_s16_mod_n_n = &dl::base::elemwise_c_mod<int16_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s16_mod_n_1 = &dl::base::elemwise_c_mod<int16_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s16_mod_1_n = &dl::base::elemwise_c_mod<int16_t, dl::base::ElemwiseBcast::_1N>;
inline constexpr auto dl_c_f32_mod_n_n = &dl::base::elemwise_c_mod<float, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_f32_mod_n_1 = &dl::base::elemwise_c_mod<float, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_f32_mod_1_n = &dl::base::elemwise_c_mod<float, dl::base::ElemwiseBcast::_1N>;

// Equal
inline constexpr auto dl_c_s8_equal_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Equal, bool, int8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s8_equal_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Equal, bool, int8_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s16_equal_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Equal, bool, int16_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s16_equal_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Equal, bool, int16_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_f32_equal_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Equal, bool, float, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_f32_equal_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Equal, bool, float, dl::base::ElemwiseBcast::_N1>;

// Greater (also handles Less by swapping inputs)
inline constexpr auto dl_c_s8_greater_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Greater, bool, int8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s8_greater_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Greater, bool, int8_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s8_greater_1_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Greater, bool, int8_t, dl::base::ElemwiseBcast::_1N>;
inline constexpr auto dl_c_s16_greater_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Greater, bool, int16_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s16_greater_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Greater, bool, int16_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s16_greater_1_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Greater, bool, int16_t, dl::base::ElemwiseBcast::_1N>;
inline constexpr auto dl_c_f32_greater_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Greater, bool, float, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_f32_greater_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Greater, bool, float, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_f32_greater_1_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Greater, bool, float, dl::base::ElemwiseBcast::_1N>;

// GreaterOrEqual (also handles LessOrEqual by swapping inputs)
inline constexpr auto dl_c_s8_greaterorequal_n_n =
    &dl::base::
        elemwise_c_direct<dl::base::ElemwiseDirectOp::GreaterOrEqual, bool, int8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s8_greaterorequal_n_1 =
    &dl::base::
        elemwise_c_direct<dl::base::ElemwiseDirectOp::GreaterOrEqual, bool, int8_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s8_greaterorequal_1_n =
    &dl::base::
        elemwise_c_direct<dl::base::ElemwiseDirectOp::GreaterOrEqual, bool, int8_t, dl::base::ElemwiseBcast::_1N>;
inline constexpr auto dl_c_s16_greaterorequal_n_n =
    &dl::base::
        elemwise_c_direct<dl::base::ElemwiseDirectOp::GreaterOrEqual, bool, int16_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s16_greaterorequal_n_1 =
    &dl::base::
        elemwise_c_direct<dl::base::ElemwiseDirectOp::GreaterOrEqual, bool, int16_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s16_greaterorequal_1_n =
    &dl::base::
        elemwise_c_direct<dl::base::ElemwiseDirectOp::GreaterOrEqual, bool, int16_t, dl::base::ElemwiseBcast::_1N>;
inline constexpr auto dl_c_f32_greaterorequal_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::GreaterOrEqual, bool, float, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_f32_greaterorequal_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::GreaterOrEqual, bool, float, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_f32_greaterorequal_1_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::GreaterOrEqual, bool, float, dl::base::ElemwiseBcast::_1N>;

// And (1-byte DATA_TYPE_BOOL)
inline constexpr auto dl_c_bool_and_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::And, uint8_t, uint8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_bool_and_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::And, uint8_t, uint8_t, dl::base::ElemwiseBcast::_N1>;

// Or (1-byte DATA_TYPE_BOOL)
inline constexpr auto dl_c_bool_or_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Or, uint8_t, uint8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_bool_or_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Or, uint8_t, uint8_t, dl::base::ElemwiseBcast::_N1>;

// Xor (1-byte DATA_TYPE_BOOL)
inline constexpr auto dl_c_bool_xor_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Xor, uint8_t, uint8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_bool_xor_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Xor, uint8_t, uint8_t, dl::base::ElemwiseBcast::_N1>;

// Min
inline constexpr auto dl_c_s8_min_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Min, int8_t, int8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s8_min_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Min, int8_t, int8_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s16_min_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Min, int16_t, int16_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s16_min_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Min, int16_t, int16_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_f32_min_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Min, float, float, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_f32_min_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Min, float, float, dl::base::ElemwiseBcast::_N1>;

// Max
inline constexpr auto dl_c_s8_max_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Max, int8_t, int8_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s8_max_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Max, int8_t, int8_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_s16_max_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Max, int16_t, int16_t, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_s16_max_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Max, int16_t, int16_t, dl::base::ElemwiseBcast::_N1>;
inline constexpr auto dl_c_f32_max_n_n =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Max, float, float, dl::base::ElemwiseBcast::_NN>;
inline constexpr auto dl_c_f32_max_n_1 =
    &dl::base::elemwise_c_direct<dl::base::ElemwiseDirectOp::Max, float, float, dl::base::ElemwiseBcast::_N1>;
