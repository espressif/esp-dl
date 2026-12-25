#include "dl_reduce_kernel.hpp"
#include "dl_reduce_c.hpp"
#include "esp_log.h"
#include <algorithm>

#if CONFIG_PIE_V1_BOOST
extern "C" {
void dl_tie728_s8_reduce_ir_sum_aligned(void *args);
void dl_tie728_s8_reduce_ir_sum_unaligned(void *args);
void dl_tie728_s16_reduce_ir_sum_aligned(void *args);
void dl_tie728_s16_reduce_ir_sum_unaligned(void *args);
void dl_tie728_s8_reduce_ir_mean_aligned(void *args);
void dl_tie728_s8_reduce_ir_mean_unaligned(void *args);
void dl_tie728_s16_reduce_ir_mean_aligned(void *args);
void dl_tie728_s16_reduce_ir_mean_unaligned(void *args);
void dl_tie728_s8_reduce_ir_l1_aligned(void *args);
void dl_tie728_s8_reduce_ir_l1_unaligned(void *args);
void dl_tie728_s16_reduce_ir_l1_aligned(void *args);
void dl_tie728_s16_reduce_ir_l1_unaligned(void *args);
void dl_tie728_s8_reduce_ir_l2_aligned(void *args);
void dl_tie728_s8_reduce_ir_l2_unaligned(void *args);
void dl_tie728_s16_reduce_ir_l2_aligned(void *args);
void dl_tie728_s16_reduce_ir_l2_unaligned(void *args);
void dl_tie728_s8_reduce_ir_sum_sq_aligned(void *args);
void dl_tie728_s8_reduce_ir_sum_sq_unaligned(void *args);
void dl_tie728_s16_reduce_ir_sum_sq_aligned(void *args);
void dl_tie728_s16_reduce_ir_sum_sq_unaligned(void *args);
void dl_tie728_s8_reduce_ir_log_sum_aligned(void *args);
void dl_tie728_s8_reduce_ir_log_sum_unaligned(void *args);
void dl_tie728_s16_reduce_ir_log_sum_aligned(void *args);
void dl_tie728_s16_reduce_ir_log_sum_unaligned(void *args);
void dl_tie728_s8_reduce_ir_max_aligned(void *args);
void dl_tie728_s8_reduce_ir_max_unaligned(void *args);
void dl_tie728_s16_reduce_ir_max_aligned(void *args);
void dl_tie728_s16_reduce_ir_max_unaligned(void *args);
void dl_tie728_s8_reduce_ir_min_aligned(void *args);
void dl_tie728_s8_reduce_ir_min_unaligned(void *args);
void dl_tie728_s16_reduce_ir_min_aligned(void *args);
void dl_tie728_s16_reduce_ir_min_unaligned(void *args);

void dl_tie728_s8_reduce_ik_sum_aligned(void *args);
void dl_tie728_s8_reduce_ik_sum_unaligned(void *args);
void dl_tie728_s16_reduce_ik_sum_aligned(void *args);
void dl_tie728_s16_reduce_ik_sum_unaligned(void *args);
void dl_tie728_s8_reduce_ik_mean_aligned(void *args);
void dl_tie728_s8_reduce_ik_mean_unaligned(void *args);
void dl_tie728_s16_reduce_ik_mean_aligned(void *args);
void dl_tie728_s16_reduce_ik_mean_unaligned(void *args);
void dl_tie728_s8_reduce_ik_l1_aligned(void *args);
void dl_tie728_s8_reduce_ik_l1_unaligned(void *args);
void dl_tie728_s16_reduce_ik_l1_aligned(void *args);
void dl_tie728_s16_reduce_ik_l1_unaligned(void *args);
void dl_tie728_s8_reduce_ik_l2_aligned(void *args);
void dl_tie728_s8_reduce_ik_l2_unaligned(void *args);
void dl_tie728_s16_reduce_ik_l2_aligned(void *args);
void dl_tie728_s16_reduce_ik_l2_unaligned(void *args);
void dl_tie728_s8_reduce_ik_sum_sq_aligned(void *args);
void dl_tie728_s8_reduce_ik_sum_sq_unaligned(void *args);
void dl_tie728_s16_reduce_ik_sum_sq_aligned(void *args);
void dl_tie728_s16_reduce_ik_sum_sq_unaligned(void *args);
void dl_tie728_s8_reduce_ik_log_sum_aligned(void *args);
void dl_tie728_s8_reduce_ik_log_sum_unaligned(void *args);
void dl_tie728_s16_reduce_ik_log_sum_aligned(void *args);
void dl_tie728_s16_reduce_ik_log_sum_unaligned(void *args);
void dl_tie728_s8_reduce_ik_max_aligned(void *args);
void dl_tie728_s8_reduce_ik_max_unaligned(void *args);
void dl_tie728_s16_reduce_ik_max_aligned(void *args);
void dl_tie728_s16_reduce_ik_max_unaligned(void *args);
void dl_tie728_s8_reduce_ik_min_aligned(void *args);
void dl_tie728_s8_reduce_ik_min_unaligned(void *args);
void dl_tie728_s16_reduce_ik_min_aligned(void *args);
void dl_tie728_s16_reduce_ik_min_unaligned(void *args);

void dl_tie728_s8_reduce_ir_l2_aligned_s64(void *args);
void dl_tie728_s8_reduce_ir_l2_unaligned_s64(void *args);
void dl_tie728_s8_reduce_ir_sum_sq_aligned_s64(void *args);
void dl_tie728_s8_reduce_ir_sum_sq_unaligned_s64(void *args);
void dl_tie728_s8_reduce_ik_sum_aligned_s64(void *args);
void dl_tie728_s8_reduce_ik_sum_unaligned_s64(void *args);
void dl_tie728_s8_reduce_ik_mean_aligned_s64(void *args);
void dl_tie728_s8_reduce_ik_mean_unaligned_s64(void *args);
void dl_tie728_s8_reduce_ik_l1_aligned_s64(void *args);
void dl_tie728_s8_reduce_ik_l1_unaligned_s64(void *args);
void dl_tie728_s8_reduce_ik_l2_aligned_s64(void *args);
void dl_tie728_s8_reduce_ik_l2_unaligned_s64(void *args);
void dl_tie728_s8_reduce_ik_sum_sq_aligned_s64(void *args);
void dl_tie728_s8_reduce_ik_sum_sq_unaligned_s64(void *args);
void dl_tie728_s8_reduce_ik_log_sum_aligned_s64(void *args);
void dl_tie728_s8_reduce_ik_log_sum_unaligned_s64(void *args);
}
#elif CONFIG_PIE_V2_BOOST
extern "C" {
void dl_esp32p4_s8_reduce_ir_sum_aligned(void *args);
void dl_esp32p4_s8_reduce_ir_sum_unaligned(void *args);
void dl_esp32p4_s16_reduce_ir_sum_aligned(void *args);
void dl_esp32p4_s16_reduce_ir_sum_unaligned(void *args);
void dl_esp32p4_s8_reduce_ir_mean_aligned(void *args);
void dl_esp32p4_s8_reduce_ir_mean_unaligned(void *args);
void dl_esp32p4_s16_reduce_ir_mean_aligned(void *args);
void dl_esp32p4_s16_reduce_ir_mean_unaligned(void *args);
void dl_esp32p4_s8_reduce_ir_l1_aligned(void *args);
void dl_esp32p4_s8_reduce_ir_l1_unaligned(void *args);
void dl_esp32p4_s16_reduce_ir_l1_aligned(void *args);
void dl_esp32p4_s16_reduce_ir_l1_unaligned(void *args);
void dl_esp32p4_s8_reduce_ir_l2_aligned(void *args);
void dl_esp32p4_s8_reduce_ir_l2_unaligned(void *args);
void dl_esp32p4_s16_reduce_ir_l2_aligned(void *args);
void dl_esp32p4_s16_reduce_ir_l2_unaligned(void *args);
void dl_esp32p4_s8_reduce_ir_sum_sq_aligned(void *args);
void dl_esp32p4_s8_reduce_ir_sum_sq_unaligned(void *args);
void dl_esp32p4_s16_reduce_ir_sum_sq_aligned(void *args);
void dl_esp32p4_s16_reduce_ir_sum_sq_unaligned(void *args);
void dl_esp32p4_s8_reduce_ir_log_sum_aligned(void *args);
void dl_esp32p4_s8_reduce_ir_log_sum_unaligned(void *args);
void dl_esp32p4_s16_reduce_ir_log_sum_aligned(void *args);
void dl_esp32p4_s16_reduce_ir_log_sum_unaligned(void *args);
void dl_esp32p4_s8_reduce_ir_max_aligned(void *args);
void dl_esp32p4_s8_reduce_ir_max_unaligned(void *args);
void dl_esp32p4_s16_reduce_ir_max_aligned(void *args);
void dl_esp32p4_s16_reduce_ir_max_unaligned(void *args);
void dl_esp32p4_s8_reduce_ir_min_aligned(void *args);
void dl_esp32p4_s8_reduce_ir_min_unaligned(void *args);
void dl_esp32p4_s16_reduce_ir_min_aligned(void *args);
void dl_esp32p4_s16_reduce_ir_min_unaligned(void *args);

void dl_esp32p4_s8_reduce_ik_sum_aligned(void *args);
void dl_esp32p4_s8_reduce_ik_sum_unaligned(void *args);
void dl_esp32p4_s16_reduce_ik_sum_aligned(void *args);
void dl_esp32p4_s16_reduce_ik_sum_unaligned(void *args);
void dl_esp32p4_s8_reduce_ik_mean_aligned(void *args);
void dl_esp32p4_s8_reduce_ik_mean_unaligned(void *args);
void dl_esp32p4_s16_reduce_ik_mean_aligned(void *args);
void dl_esp32p4_s16_reduce_ik_mean_unaligned(void *args);
void dl_esp32p4_s8_reduce_ik_l1_aligned(void *args);
void dl_esp32p4_s8_reduce_ik_l1_unaligned(void *args);
void dl_esp32p4_s16_reduce_ik_l1_aligned(void *args);
void dl_esp32p4_s16_reduce_ik_l1_unaligned(void *args);
void dl_esp32p4_s8_reduce_ik_l2_aligned(void *args);
void dl_esp32p4_s8_reduce_ik_l2_unaligned(void *args);
void dl_esp32p4_s16_reduce_ik_l2_aligned(void *args);
void dl_esp32p4_s16_reduce_ik_l2_unaligned(void *args);
void dl_esp32p4_s8_reduce_ik_sum_sq_aligned(void *args);
void dl_esp32p4_s8_reduce_ik_sum_sq_unaligned(void *args);
void dl_esp32p4_s16_reduce_ik_sum_sq_aligned(void *args);
void dl_esp32p4_s16_reduce_ik_sum_sq_unaligned(void *args);
void dl_esp32p4_s8_reduce_ik_log_sum_aligned(void *args);
void dl_esp32p4_s8_reduce_ik_log_sum_unaligned(void *args);
void dl_esp32p4_s16_reduce_ik_log_sum_aligned(void *args);
void dl_esp32p4_s16_reduce_ik_log_sum_unaligned(void *args);
void dl_esp32p4_s8_reduce_ik_max_aligned(void *args);
void dl_esp32p4_s8_reduce_ik_max_unaligned(void *args);
void dl_esp32p4_s16_reduce_ik_max_aligned(void *args);
void dl_esp32p4_s16_reduce_ik_max_unaligned(void *args);
void dl_esp32p4_s8_reduce_ik_min_aligned(void *args);
void dl_esp32p4_s8_reduce_ik_min_unaligned(void *args);
void dl_esp32p4_s16_reduce_ik_min_aligned(void *args);
void dl_esp32p4_s16_reduce_ik_min_unaligned(void *args);

void dl_esp32p4_s8_reduce_ir_l2_aligned_s64(void *args);
void dl_esp32p4_s8_reduce_ir_l2_unaligned_s64(void *args);
void dl_esp32p4_s8_reduce_ir_sum_sq_aligned_s64(void *args);
void dl_esp32p4_s8_reduce_ir_sum_sq_unaligned_s64(void *args);
void dl_esp32p4_s8_reduce_ik_sum_aligned_s64(void *args);
void dl_esp32p4_s8_reduce_ik_sum_unaligned_s64(void *args);
void dl_esp32p4_s8_reduce_ik_mean_aligned_s64(void *args);
void dl_esp32p4_s8_reduce_ik_mean_unaligned_s64(void *args);
void dl_esp32p4_s8_reduce_ik_l1_aligned_s64(void *args);
void dl_esp32p4_s8_reduce_ik_l1_unaligned_s64(void *args);
void dl_esp32p4_s8_reduce_ik_l2_aligned_s64(void *args);
void dl_esp32p4_s8_reduce_ik_l2_unaligned_s64(void *args);
void dl_esp32p4_s8_reduce_ik_sum_sq_aligned_s64(void *args);
void dl_esp32p4_s8_reduce_ik_sum_sq_unaligned_s64(void *args);
void dl_esp32p4_s8_reduce_ik_log_sum_aligned_s64(void *args);
void dl_esp32p4_s8_reduce_ik_log_sum_unaligned_s64(void *args);
}
#endif

namespace dl {
namespace base {

struct dl_reduce_sel_row {
    uint8_t key;
    void (*fn)();
};

#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
static constexpr bool kReduceTargetHasPie = true;
static constexpr int32_t kS8LinearIrLimit = INT32_MAX;
static constexpr int32_t kS8LinearIkLimit = (1 << 24) - 1;
static constexpr int32_t kS8QuadIrLimit = (1 << 25) - 1;
static constexpr int32_t kS8QuadIkLimit = (1 << 17) - 1;
#else
static constexpr bool kReduceTargetHasPie = false;
static constexpr int32_t kS8LinearIrLimit = (1 << 24) - 1;
static constexpr int32_t kS8LinearIkLimit = (1 << 24) - 1;
static constexpr int32_t kS8QuadIrLimit = (1 << 17) - 1;
static constexpr int32_t kS8QuadIkLimit = (1 << 17) - 1;
#endif

static inline constexpr uint8_t reduce_pack_key(int dtype, int mode, int c_align, int wide = 0)
{
    return static_cast<uint8_t>((dtype & 0x3) | ((mode & 0x1) << 2) | ((c_align & 0x1) << 3) | ((wide & 0x1) << 4));
}

static inline bool reduce_ptrs_aligned(const ReduceArgs &args)
{
    if ((reinterpret_cast<uintptr_t>(args.input_element) & 15u) != 0) {
        return false;
    }
    if (args.reduce_mode == ReduceMode::InnerKeep && (reinterpret_cast<uintptr_t>(args.output_element) & 15u) != 0) {
        return false;
    }
    return true;
}

static inline int reduce_key_from_args(const ReduceArgs &args,
                                       bool op_has_pie,
                                       int32_t s8_ir_limit = INT32_MAX,
                                       int32_t s8_ik_limit = INT32_MAX)
{
    if (args.reduce_mode == ReduceMode::NoOp) {
        return -1;
    }

    int dtype = 0; // s8
    if (args.dtype == DATA_TYPE_INT16) {
        dtype = 1;
    } else if (args.dtype == DATA_TYPE_FLOAT) {
        dtype = 2;
    } else if (args.dtype != DATA_TYPE_INT8) {
        return -1;
    }

    const int mode = (args.reduce_mode == ReduceMode::InnerKeep) ? 1 : 0;
    const bool has_pie = op_has_pie && (dtype != 2);
    const int c_align =
        (has_pie && (args.c_remainder == 0) && ((args.row_stride & 15) == 0) && reduce_ptrs_aligned(args)) ? 1 : 0;
    const int32_t wide_limit = mode ? s8_ik_limit : s8_ir_limit;
    const int wide = (dtype == 0 && args.red_count > wide_limit) ? 1 : 0;
    return reduce_pack_key(dtype, mode, c_align, wide);
}

static __attribute__((noinline)) reduce_kernel_fn_t reduce_select_from_table(const dl_reduce_sel_row *table,
                                                                             size_t len,
                                                                             bool op_has_pie,
                                                                             int32_t s8_ir_limit,
                                                                             int32_t s8_ik_limit,
                                                                             const char *op_name,
                                                                             const ReduceArgs &args)
{
    const int key = reduce_key_from_args(args, op_has_pie, s8_ir_limit, s8_ik_limit);
    if (key < 0) {
        return nullptr;
    }
    if (len == 0) {
        ESP_LOGE(op_name, "no %s kernel for packed key 0x%02x", op_name, key);
        return nullptr;
    }
    const dl_reduce_sel_row *first = table;
    const dl_reduce_sel_row *last = table + len;
    const dl_reduce_sel_row *it = std::lower_bound(
        first, last, static_cast<uint8_t>(key), [](const dl_reduce_sel_row &e, uint8_t k) { return e.key < k; });
    if (it == last || it->key != static_cast<uint8_t>(key) || !it->fn) {
        ESP_LOGE(op_name, "no %s kernel for packed key 0x%02x", op_name, key);
        return nullptr;
    }
    return reinterpret_cast<reduce_kernel_fn_t>(it->fn);
}

static const dl_reduce_sel_row dl_reduce_sum_sel[] = {
#include "select/dl_reduce_sum_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_reduce_sum_sel_len = sizeof(dl_reduce_sum_sel) / sizeof(dl_reduce_sum_sel[0]) - 1;

reduce_kernel_fn_t reduce_sum_select_kernel(const ReduceArgs &args)
{
    return reduce_select_from_table(dl_reduce_sum_sel,
                                    dl_reduce_sum_sel_len,
                                    kReduceTargetHasPie,
                                    kS8LinearIrLimit,
                                    kS8LinearIkLimit,
                                    "ReduceSum",
                                    args);
}

static const dl_reduce_sel_row dl_reduce_mean_sel[] = {
#include "select/dl_reduce_mean_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_reduce_mean_sel_len = sizeof(dl_reduce_mean_sel) / sizeof(dl_reduce_mean_sel[0]) - 1;

reduce_kernel_fn_t reduce_mean_select_kernel(const ReduceArgs &args)
{
    return reduce_select_from_table(dl_reduce_mean_sel,
                                    dl_reduce_mean_sel_len,
                                    kReduceTargetHasPie,
                                    kS8LinearIrLimit,
                                    kS8LinearIkLimit,
                                    "ReduceMean",
                                    args);
}

static const dl_reduce_sel_row dl_reduce_max_sel[] = {
#include "select/dl_reduce_max_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_reduce_max_sel_len = sizeof(dl_reduce_max_sel) / sizeof(dl_reduce_max_sel[0]) - 1;

reduce_kernel_fn_t reduce_max_select_kernel(const ReduceArgs &args)
{
    return reduce_select_from_table(
        dl_reduce_max_sel, dl_reduce_max_sel_len, kReduceTargetHasPie, INT32_MAX, INT32_MAX, "ReduceMax", args);
}

static const dl_reduce_sel_row dl_reduce_min_sel[] = {
#include "select/dl_reduce_min_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_reduce_min_sel_len = sizeof(dl_reduce_min_sel) / sizeof(dl_reduce_min_sel[0]) - 1;

reduce_kernel_fn_t reduce_min_select_kernel(const ReduceArgs &args)
{
    return reduce_select_from_table(
        dl_reduce_min_sel, dl_reduce_min_sel_len, kReduceTargetHasPie, INT32_MAX, INT32_MAX, "ReduceMin", args);
}

static const dl_reduce_sel_row dl_reduce_l1_sel[] = {
#include "select/dl_reduce_l1_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_reduce_l1_sel_len = sizeof(dl_reduce_l1_sel) / sizeof(dl_reduce_l1_sel[0]) - 1;

reduce_kernel_fn_t reduce_l1_select_kernel(const ReduceArgs &args)
{
    return reduce_select_from_table(dl_reduce_l1_sel,
                                    dl_reduce_l1_sel_len,
                                    kReduceTargetHasPie,
                                    kS8LinearIrLimit,
                                    kS8LinearIkLimit,
                                    "ReduceL1",
                                    args);
}

static const dl_reduce_sel_row dl_reduce_l2_sel[] = {
#include "select/dl_reduce_l2_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_reduce_l2_sel_len = sizeof(dl_reduce_l2_sel) / sizeof(dl_reduce_l2_sel[0]) - 1;

reduce_kernel_fn_t reduce_l2_select_kernel(const ReduceArgs &args)
{
    return reduce_select_from_table(
        dl_reduce_l2_sel, dl_reduce_l2_sel_len, kReduceTargetHasPie, kS8QuadIrLimit, kS8QuadIkLimit, "ReduceL2", args);
}

static const dl_reduce_sel_row dl_reduce_sum_square_sel[] = {
#include "select/dl_reduce_sum_square_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_reduce_sum_square_sel_len =
    sizeof(dl_reduce_sum_square_sel) / sizeof(dl_reduce_sum_square_sel[0]) - 1;

reduce_kernel_fn_t reduce_sum_square_select_kernel(const ReduceArgs &args)
{
    return reduce_select_from_table(dl_reduce_sum_square_sel,
                                    dl_reduce_sum_square_sel_len,
                                    kReduceTargetHasPie,
                                    kS8QuadIrLimit,
                                    kS8QuadIkLimit,
                                    "ReduceSumSquare",
                                    args);
}

static const dl_reduce_sel_row dl_reduce_prod_sel[] = {
#include "select/dl_reduce_prod_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_reduce_prod_sel_len = sizeof(dl_reduce_prod_sel) / sizeof(dl_reduce_prod_sel[0]) - 1;

reduce_kernel_fn_t reduce_prod_select_kernel(const ReduceArgs &args)
{
    return reduce_select_from_table(
        dl_reduce_prod_sel, dl_reduce_prod_sel_len, false, INT32_MAX, INT32_MAX, "ReduceProd", args);
}

static const dl_reduce_sel_row dl_reduce_log_sum_sel[] = {
#include "select/dl_reduce_log_sum_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_reduce_log_sum_sel_len =
    sizeof(dl_reduce_log_sum_sel) / sizeof(dl_reduce_log_sum_sel[0]) - 1;

reduce_kernel_fn_t reduce_log_sum_select_kernel(const ReduceArgs &args)
{
    return reduce_select_from_table(dl_reduce_log_sum_sel,
                                    dl_reduce_log_sum_sel_len,
                                    kReduceTargetHasPie,
                                    kS8LinearIrLimit,
                                    kS8LinearIkLimit,
                                    "ReduceLogSum",
                                    args);
}

static const dl_reduce_sel_row dl_reduce_log_sum_exp_sel[] = {
#include "select/dl_reduce_log_sum_exp_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_reduce_log_sum_exp_sel_len =
    sizeof(dl_reduce_log_sum_exp_sel) / sizeof(dl_reduce_log_sum_exp_sel[0]) - 1;

reduce_kernel_fn_t reduce_log_sum_exp_select_kernel(const ReduceArgs &args)
{
    return reduce_select_from_table(
        dl_reduce_log_sum_exp_sel, dl_reduce_log_sum_exp_sel_len, false, INT32_MAX, INT32_MAX, "ReduceLogSumExp", args);
}

} // namespace base
} // namespace dl
