#pragma once

#include "dl_reduce_kernel.hpp"

namespace dl {
namespace base {

enum class ReduceShiftPrim : uint8_t {
    Sum = 0,
    L1 = 1,
    SumSquare = 2,
};

/** 1. Min / Max independent C kernel (no widening, no scaling). */
template <bool IsMax, typename T, ReduceMode Mode>
void reduce_c_minmax(void *args_ptr);

/** 2. Sum / L1 / SumSquare shift-and-round C kernel. */
template <ReduceShiftPrim Prim, typename T, ReduceMode Mode, bool Wide = false>
void reduce_c_shift(void *args_ptr);

/** 3. Independent floating-point epilogue C kernels. */
template <typename T, ReduceMode Mode, bool Wide = false>
void reduce_c_mean(void *args_ptr);

template <typename T, ReduceMode Mode, bool Wide = false>
void reduce_c_l2(void *args_ptr);

template <typename T, ReduceMode Mode, bool Wide = false>
void reduce_c_log_sum(void *args_ptr);

/** 4. Independent special reduction C kernels (Prod and LogSumExp). */
template <typename T, ReduceMode Mode>
void reduce_c_prod(void *args_ptr);

template <typename T, ReduceMode Mode>
void reduce_c_log_sum_exp(void *args_ptr);

} // namespace base
} // namespace dl

#define DL_DEF_C_REDUCE_TYPE(TAG, T)                                                                                  \
    inline constexpr auto dl_c_##TAG##_reduce_ir_sum =                                                                \
        &dl::base::reduce_c_shift<dl::base::ReduceShiftPrim::Sum, T, dl::base::ReduceMode::InnerReduce>;              \
    inline constexpr auto dl_c_##TAG##_reduce_ik_sum =                                                                \
        &dl::base::reduce_c_shift<dl::base::ReduceShiftPrim::Sum, T, dl::base::ReduceMode::InnerKeep>;                \
    inline constexpr auto dl_c_##TAG##_reduce_ir_mean =                                                               \
        &dl::base::reduce_c_mean<T, dl::base::ReduceMode::InnerReduce>;                                               \
    inline constexpr auto dl_c_##TAG##_reduce_ik_mean = &dl::base::reduce_c_mean<T, dl::base::ReduceMode::InnerKeep>; \
    inline constexpr auto dl_c_##TAG##_reduce_ir_max =                                                                \
        &dl::base::reduce_c_minmax<true, T, dl::base::ReduceMode::InnerReduce>;                                       \
    inline constexpr auto dl_c_##TAG##_reduce_ik_max =                                                                \
        &dl::base::reduce_c_minmax<true, T, dl::base::ReduceMode::InnerKeep>;                                         \
    inline constexpr auto dl_c_##TAG##_reduce_ir_min =                                                                \
        &dl::base::reduce_c_minmax<false, T, dl::base::ReduceMode::InnerReduce>;                                      \
    inline constexpr auto dl_c_##TAG##_reduce_ik_min =                                                                \
        &dl::base::reduce_c_minmax<false, T, dl::base::ReduceMode::InnerKeep>;                                        \
    inline constexpr auto dl_c_##TAG##_reduce_ir_l1 =                                                                 \
        &dl::base::reduce_c_shift<dl::base::ReduceShiftPrim::L1, T, dl::base::ReduceMode::InnerReduce>;               \
    inline constexpr auto dl_c_##TAG##_reduce_ik_l1 =                                                                 \
        &dl::base::reduce_c_shift<dl::base::ReduceShiftPrim::L1, T, dl::base::ReduceMode::InnerKeep>;                 \
    inline constexpr auto dl_c_##TAG##_reduce_ir_l2 = &dl::base::reduce_c_l2<T, dl::base::ReduceMode::InnerReduce>;   \
    inline constexpr auto dl_c_##TAG##_reduce_ik_l2 = &dl::base::reduce_c_l2<T, dl::base::ReduceMode::InnerKeep>;     \
    inline constexpr auto dl_c_##TAG##_reduce_ir_sum_sq =                                                             \
        &dl::base::reduce_c_shift<dl::base::ReduceShiftPrim::SumSquare, T, dl::base::ReduceMode::InnerReduce>;        \
    inline constexpr auto dl_c_##TAG##_reduce_ik_sum_sq =                                                             \
        &dl::base::reduce_c_shift<dl::base::ReduceShiftPrim::SumSquare, T, dl::base::ReduceMode::InnerKeep>;          \
    inline constexpr auto dl_c_##TAG##_reduce_ir_prod =                                                               \
        &dl::base::reduce_c_prod<T, dl::base::ReduceMode::InnerReduce>;                                               \
    inline constexpr auto dl_c_##TAG##_reduce_ik_prod = &dl::base::reduce_c_prod<T, dl::base::ReduceMode::InnerKeep>; \
    inline constexpr auto dl_c_##TAG##_reduce_ir_log_sum =                                                            \
        &dl::base::reduce_c_log_sum<T, dl::base::ReduceMode::InnerReduce>;                                            \
    inline constexpr auto dl_c_##TAG##_reduce_ik_log_sum =                                                            \
        &dl::base::reduce_c_log_sum<T, dl::base::ReduceMode::InnerKeep>;                                              \
    inline constexpr auto dl_c_##TAG##_reduce_ir_log_sum_exp =                                                        \
        &dl::base::reduce_c_log_sum_exp<T, dl::base::ReduceMode::InnerReduce>;                                        \
    inline constexpr auto dl_c_##TAG##_reduce_ik_log_sum_exp =                                                        \
        &dl::base::reduce_c_log_sum_exp<T, dl::base::ReduceMode::InnerKeep>;

DL_DEF_C_REDUCE_TYPE(s8, int8_t)
DL_DEF_C_REDUCE_TYPE(s16, int16_t)
DL_DEF_C_REDUCE_TYPE(f32, float)

/* Dedicated 64-bit cold C kernels for int8_t reductions exceeding int32_t accumulator limits. */
inline constexpr auto dl_c_s8_reduce_ir_sum_s64 =
    &dl::base::reduce_c_shift<dl::base::ReduceShiftPrim::Sum, int8_t, dl::base::ReduceMode::InnerReduce, true>;
inline constexpr auto dl_c_s8_reduce_ik_sum_s64 =
    &dl::base::reduce_c_shift<dl::base::ReduceShiftPrim::Sum, int8_t, dl::base::ReduceMode::InnerKeep, true>;
inline constexpr auto dl_c_s8_reduce_ir_mean_s64 =
    &dl::base::reduce_c_mean<int8_t, dl::base::ReduceMode::InnerReduce, true>;
inline constexpr auto dl_c_s8_reduce_ik_mean_s64 =
    &dl::base::reduce_c_mean<int8_t, dl::base::ReduceMode::InnerKeep, true>;
inline constexpr auto dl_c_s8_reduce_ir_l1_s64 =
    &dl::base::reduce_c_shift<dl::base::ReduceShiftPrim::L1, int8_t, dl::base::ReduceMode::InnerReduce, true>;
inline constexpr auto dl_c_s8_reduce_ik_l1_s64 =
    &dl::base::reduce_c_shift<dl::base::ReduceShiftPrim::L1, int8_t, dl::base::ReduceMode::InnerKeep, true>;
inline constexpr auto dl_c_s8_reduce_ir_l2_s64 =
    &dl::base::reduce_c_l2<int8_t, dl::base::ReduceMode::InnerReduce, true>;
inline constexpr auto dl_c_s8_reduce_ik_l2_s64 = &dl::base::reduce_c_l2<int8_t, dl::base::ReduceMode::InnerKeep, true>;
inline constexpr auto dl_c_s8_reduce_ir_sum_sq_s64 =
    &dl::base::reduce_c_shift<dl::base::ReduceShiftPrim::SumSquare, int8_t, dl::base::ReduceMode::InnerReduce, true>;
inline constexpr auto dl_c_s8_reduce_ik_sum_sq_s64 =
    &dl::base::reduce_c_shift<dl::base::ReduceShiftPrim::SumSquare, int8_t, dl::base::ReduceMode::InnerKeep, true>;
inline constexpr auto dl_c_s8_reduce_ir_log_sum_s64 =
    &dl::base::reduce_c_log_sum<int8_t, dl::base::ReduceMode::InnerReduce, true>;
inline constexpr auto dl_c_s8_reduce_ik_log_sum_s64 =
    &dl::base::reduce_c_log_sum<int8_t, dl::base::ReduceMode::InnerKeep, true>;

#undef DL_DEF_C_REDUCE_TYPE
