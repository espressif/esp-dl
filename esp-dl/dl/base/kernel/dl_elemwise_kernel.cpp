#include "dl_elemwise_kernel.hpp"
#include "dl_elemwise_c.hpp"
#include "esp_log.h"
#include <algorithm>

#if CONFIG_PIE_V1_BOOST
extern "C" {
void dl_tie728_s16_add_n_n(void *args_ptr);
void dl_tie728_s16_add_n_1(void *args_ptr);
void dl_tie728_s16_add_n_n_unaligned(void *args_ptr);
void dl_tie728_s16_add_n_1_unaligned(void *args_ptr);
void dl_tie728_s16_sub_n_n(void *args_ptr);
void dl_tie728_s16_sub_n_1(void *args_ptr);
void dl_tie728_s16_sub_1_n(void *args_ptr);
void dl_tie728_s16_sub_n_n_unaligned(void *args_ptr);
void dl_tie728_s16_sub_n_1_unaligned(void *args_ptr);
void dl_tie728_s16_sub_1_n_unaligned(void *args_ptr);
void dl_tie728_s16_mul_n_n(void *args_ptr);
void dl_tie728_s16_mul_n_1(void *args_ptr);
void dl_tie728_s16_mul_n_n_unaligned(void *args_ptr);
void dl_tie728_s16_mul_n_1_unaligned(void *args_ptr);
void dl_tie728_s8_add_n_n(void *args_ptr);
void dl_tie728_s8_add_n_1(void *args_ptr);
void dl_tie728_s8_add_n_n_unaligned(void *args_ptr);
void dl_tie728_s8_add_n_1_unaligned(void *args_ptr);
void dl_tie728_s8_sub_n_n(void *args_ptr);
void dl_tie728_s8_sub_n_1(void *args_ptr);
void dl_tie728_s8_sub_1_n(void *args_ptr);
void dl_tie728_s8_sub_n_n_unaligned(void *args_ptr);
void dl_tie728_s8_sub_n_1_unaligned(void *args_ptr);
void dl_tie728_s8_sub_1_n_unaligned(void *args_ptr);
void dl_tie728_s8_mul_n_n(void *args_ptr);
void dl_tie728_s8_mul_n_1(void *args_ptr);
void dl_tie728_s8_mul_n_n_unaligned(void *args_ptr);
void dl_tie728_s8_mul_n_1_unaligned(void *args_ptr);
void dl_tie728_s8_equal_n_n(void *args_ptr);
void dl_tie728_s8_equal_n_1(void *args_ptr);
void dl_tie728_s8_equal_n_n_unaligned(void *args_ptr);
void dl_tie728_s8_equal_n_1_unaligned(void *args_ptr);
void dl_tie728_s16_equal_n_n(void *args_ptr);
void dl_tie728_s16_equal_n_1(void *args_ptr);
void dl_tie728_s16_equal_n_n_unaligned(void *args_ptr);
void dl_tie728_s16_equal_n_1_unaligned(void *args_ptr);
void dl_tie728_s8_greater_n_n(void *args_ptr);
void dl_tie728_s8_greater_n_1(void *args_ptr);
void dl_tie728_s8_greater_1_n(void *args_ptr);
void dl_tie728_s8_greater_n_n_unaligned(void *args_ptr);
void dl_tie728_s8_greater_n_1_unaligned(void *args_ptr);
void dl_tie728_s8_greater_1_n_unaligned(void *args_ptr);
void dl_tie728_s16_greater_n_n(void *args_ptr);
void dl_tie728_s16_greater_n_1(void *args_ptr);
void dl_tie728_s16_greater_1_n(void *args_ptr);
void dl_tie728_s16_greater_n_n_unaligned(void *args_ptr);
void dl_tie728_s16_greater_n_1_unaligned(void *args_ptr);
void dl_tie728_s16_greater_1_n_unaligned(void *args_ptr);
void dl_tie728_s8_greaterorequal_n_n(void *args_ptr);
void dl_tie728_s8_greaterorequal_n_1(void *args_ptr);
void dl_tie728_s8_greaterorequal_1_n(void *args_ptr);
void dl_tie728_s8_greaterorequal_n_n_unaligned(void *args_ptr);
void dl_tie728_s8_greaterorequal_n_1_unaligned(void *args_ptr);
void dl_tie728_s8_greaterorequal_1_n_unaligned(void *args_ptr);
void dl_tie728_s16_greaterorequal_n_n(void *args_ptr);
void dl_tie728_s16_greaterorequal_n_1(void *args_ptr);
void dl_tie728_s16_greaterorequal_1_n(void *args_ptr);
void dl_tie728_s16_greaterorequal_n_n_unaligned(void *args_ptr);
void dl_tie728_s16_greaterorequal_n_1_unaligned(void *args_ptr);
void dl_tie728_s16_greaterorequal_1_n_unaligned(void *args_ptr);
void dl_tie728_bool_and_n_n(void *args_ptr);
void dl_tie728_bool_and_n_1(void *args_ptr);
void dl_tie728_bool_and_n_n_unaligned(void *args_ptr);
void dl_tie728_bool_and_n_1_unaligned(void *args_ptr);
void dl_tie728_bool_xor_n_n(void *args_ptr);
void dl_tie728_bool_xor_n_1(void *args_ptr);
void dl_tie728_bool_xor_n_n_unaligned(void *args_ptr);
void dl_tie728_bool_xor_n_1_unaligned(void *args_ptr);
void dl_tie728_bool_or_n_n(void *args_ptr);
void dl_tie728_bool_or_n_1(void *args_ptr);
void dl_tie728_bool_or_n_n_unaligned(void *args_ptr);
void dl_tie728_bool_or_n_1_unaligned(void *args_ptr);
void dl_tie728_s8_max_n_n(void *args_ptr);
void dl_tie728_s8_max_n_1(void *args_ptr);
void dl_tie728_s16_max_n_n(void *args_ptr);
void dl_tie728_s16_max_n_1(void *args_ptr);
void dl_tie728_s8_max_n_n_unaligned(void *args_ptr);
void dl_tie728_s8_max_n_1_unaligned(void *args_ptr);
void dl_tie728_s16_max_n_n_unaligned(void *args_ptr);
void dl_tie728_s16_max_n_1_unaligned(void *args_ptr);
void dl_tie728_s8_min_n_n(void *args_ptr);
void dl_tie728_s8_min_n_1(void *args_ptr);
void dl_tie728_s16_min_n_n(void *args_ptr);
void dl_tie728_s16_min_n_1(void *args_ptr);
void dl_tie728_s8_min_n_n_unaligned(void *args_ptr);
void dl_tie728_s8_min_n_1_unaligned(void *args_ptr);
void dl_tie728_s16_min_n_n_unaligned(void *args_ptr);
void dl_tie728_s16_min_n_1_unaligned(void *args_ptr);
}
#elif CONFIG_PIE_V2_BOOST
extern "C" {
void dl_esp32p4_s8_add_n_n(void *args_ptr);
void dl_esp32p4_s8_add_n_1(void *args_ptr);
void dl_esp32p4_s8_add_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s8_add_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s16_add_n_n(void *args_ptr);
void dl_esp32p4_s16_add_n_1(void *args_ptr);
void dl_esp32p4_s16_add_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s16_add_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s8_sub_n_n(void *args_ptr);
void dl_esp32p4_s8_sub_n_1(void *args_ptr);
void dl_esp32p4_s8_sub_1_n(void *args_ptr);
void dl_esp32p4_s8_sub_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s8_sub_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s8_sub_1_n_unaligned(void *args_ptr);
void dl_esp32p4_s16_sub_n_n(void *args_ptr);
void dl_esp32p4_s16_sub_n_1(void *args_ptr);
void dl_esp32p4_s16_sub_1_n(void *args_ptr);
void dl_esp32p4_s16_sub_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s16_sub_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s16_sub_1_n_unaligned(void *args_ptr);
void dl_esp32p4_s8_mul_n_n(void *args_ptr);
void dl_esp32p4_s8_mul_n_1(void *args_ptr);
void dl_esp32p4_s8_mul_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s8_mul_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s16_mul_n_n(void *args_ptr);
void dl_esp32p4_s16_mul_n_1(void *args_ptr);
void dl_esp32p4_s16_mul_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s16_mul_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s8_equal_n_n(void *args_ptr);
void dl_esp32p4_s8_equal_n_1(void *args_ptr);
void dl_esp32p4_s8_equal_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s8_equal_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s16_equal_n_n(void *args_ptr);
void dl_esp32p4_s16_equal_n_1(void *args_ptr);
void dl_esp32p4_s16_equal_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s16_equal_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s8_greater_n_n(void *args_ptr);
void dl_esp32p4_s8_greater_n_1(void *args_ptr);
void dl_esp32p4_s8_greater_1_n(void *args_ptr);
void dl_esp32p4_s8_greater_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s8_greater_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s8_greater_1_n_unaligned(void *args_ptr);
void dl_esp32p4_s16_greater_n_n(void *args_ptr);
void dl_esp32p4_s16_greater_n_1(void *args_ptr);
void dl_esp32p4_s16_greater_1_n(void *args_ptr);
void dl_esp32p4_s16_greater_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s16_greater_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s16_greater_1_n_unaligned(void *args_ptr);
void dl_esp32p4_s8_greaterorequal_n_n(void *args_ptr);
void dl_esp32p4_s8_greaterorequal_n_1(void *args_ptr);
void dl_esp32p4_s8_greaterorequal_1_n(void *args_ptr);
void dl_esp32p4_s8_greaterorequal_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s8_greaterorequal_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s8_greaterorequal_1_n_unaligned(void *args_ptr);
void dl_esp32p4_s16_greaterorequal_n_n(void *args_ptr);
void dl_esp32p4_s16_greaterorequal_n_1(void *args_ptr);
void dl_esp32p4_s16_greaterorequal_1_n(void *args_ptr);
void dl_esp32p4_s16_greaterorequal_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s16_greaterorequal_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s16_greaterorequal_1_n_unaligned(void *args_ptr);
void dl_esp32p4_bool_and_n_n(void *args_ptr);
void dl_esp32p4_bool_and_n_1(void *args_ptr);
void dl_esp32p4_bool_and_n_n_unaligned(void *args_ptr);
void dl_esp32p4_bool_and_n_1_unaligned(void *args_ptr);
void dl_esp32p4_bool_xor_n_n(void *args_ptr);
void dl_esp32p4_bool_xor_n_1(void *args_ptr);
void dl_esp32p4_bool_xor_n_n_unaligned(void *args_ptr);
void dl_esp32p4_bool_xor_n_1_unaligned(void *args_ptr);
void dl_esp32p4_bool_or_n_n(void *args_ptr);
void dl_esp32p4_bool_or_n_1(void *args_ptr);
void dl_esp32p4_bool_or_n_n_unaligned(void *args_ptr);
void dl_esp32p4_bool_or_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s8_min_n_n(void *args_ptr);
void dl_esp32p4_s8_min_n_1(void *args_ptr);
void dl_esp32p4_s16_min_n_n(void *args_ptr);
void dl_esp32p4_s16_min_n_1(void *args_ptr);
void dl_esp32p4_s8_min_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s8_min_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s16_min_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s16_min_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s8_max_n_n(void *args_ptr);
void dl_esp32p4_s8_max_n_1(void *args_ptr);
void dl_esp32p4_s16_max_n_n(void *args_ptr);
void dl_esp32p4_s16_max_n_1(void *args_ptr);
void dl_esp32p4_s8_max_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s8_max_n_1_unaligned(void *args_ptr);
void dl_esp32p4_s16_max_n_n_unaligned(void *args_ptr);
void dl_esp32p4_s16_max_n_1_unaligned(void *args_ptr);
}
#endif

namespace dl {
namespace base {

struct dl_elemwise_sel_row {
    uint8_t key;
    void (*fn)();
};

#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
inline constexpr bool kElemwiseTargetHasPie = true;
#else
inline constexpr bool kElemwiseTargetHasPie = false;
#endif

static inline bool elemwise_ptrs_aligned(const ElemwiseArgs &args)
{
    const uintptr_t out_mask = (args.in_dtype == DATA_TYPE_INT16 && args.out_dtype == DATA_TYPE_BOOL) ? 7u : 15u;
    if ((reinterpret_cast<uintptr_t>(args.output_element) & out_mask) != 0) {
        return false;
    }
    if (args.bcast != ElemwiseBcast::_1N && (reinterpret_cast<uintptr_t>(args.input0_element) & 15u) != 0) {
        return false;
    }
    if (args.bcast != ElemwiseBcast::_N1 && (reinterpret_cast<uintptr_t>(args.input1_element) & 15u) != 0) {
        return false;
    }
    return true;
}

// Bitfield layout must stay synchronized with pack_elemwise_key() in esp-dl/spec/rules/elemwise.py.
static inline int elemwise_key_from_args(const ElemwiseArgs &args, bool table_has_pie)
{
    int dtype = -1;
    switch (args.in_dtype) {
    case DATA_TYPE_INT8:
        dtype = 0;
        break;
    case DATA_TYPE_INT16:
        dtype = 1;
        break;
    case DATA_TYPE_FLOAT:
        dtype = 2;
        break;
    case DATA_TYPE_BOOL:
        dtype = 3;
        break;
    default:
        return -1;
    }

    const bool has_pie = table_has_pie && (args.in_dtype != DATA_TYPE_FLOAT);
    const int c_align = (has_pie && (args.c_remainder == 0) && elemwise_ptrs_aligned(args)) ? 1 : 0;
    return (dtype & 0x3) | ((static_cast<int>(args.bcast) & 0x3) << 2) | ((c_align & 0x1) << 4);
}

static elemwise_kernel_fn_t elemwise_select_from_table(
    const dl_elemwise_sel_row *rows, size_t count, bool table_has_pie, const char *name, const ElemwiseArgs &args)
{
    (void)name;
    const int packed = elemwise_key_from_args(args, table_has_pie);
    if (packed < 0) {
        return nullptr;
    }
    const uint8_t key = static_cast<uint8_t>(packed);

    if (count == 0) {
        ESP_LOGE(name, "no %s kernel for packed key 0x%02x", name, key);
        return nullptr;
    }

    const dl_elemwise_sel_row *first = rows;
    const dl_elemwise_sel_row *last = rows + count;
    const dl_elemwise_sel_row *it =
        std::lower_bound(first, last, key, [](const dl_elemwise_sel_row &e, uint8_t k) { return e.key < k; });
    if (it == last || it->key != key || !it->fn) {
        ESP_LOGE(name, "no %s kernel for packed key 0x%02x", name, key);
        return nullptr;
    }
    return reinterpret_cast<elemwise_kernel_fn_t>(it->fn);
}

static const dl_elemwise_sel_row dl_add_sel[] = {
#include "select/dl_add_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_add_sel_len = sizeof(dl_add_sel) / sizeof(dl_add_sel[0]) - 1;

elemwise_kernel_fn_t add_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(dl_add_sel, dl_add_sel_len, kElemwiseTargetHasPie, "Add", args);
}

static const dl_elemwise_sel_row dl_sub_sel[] = {
#include "select/dl_sub_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_sub_sel_len = sizeof(dl_sub_sel) / sizeof(dl_sub_sel[0]) - 1;

elemwise_kernel_fn_t sub_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(dl_sub_sel, dl_sub_sel_len, kElemwiseTargetHasPie, "Sub", args);
}

static const dl_elemwise_sel_row dl_mul_sel[] = {
#include "select/dl_mul_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_mul_sel_len = sizeof(dl_mul_sel) / sizeof(dl_mul_sel[0]) - 1;

elemwise_kernel_fn_t mul_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(dl_mul_sel, dl_mul_sel_len, kElemwiseTargetHasPie, "Mul", args);
}

static const dl_elemwise_sel_row dl_div_sel[] = {
#include "select/dl_div_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_div_sel_len = sizeof(dl_div_sel) / sizeof(dl_div_sel[0]) - 1;

elemwise_kernel_fn_t div_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(dl_div_sel, dl_div_sel_len, false, "Div", args);
}

static const dl_elemwise_sel_row dl_pow_sel[] = {
#include "select/dl_pow_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_pow_sel_len = sizeof(dl_pow_sel) / sizeof(dl_pow_sel[0]) - 1;

elemwise_kernel_fn_t pow_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(dl_pow_sel, dl_pow_sel_len, false, "Pow", args);
}

static const dl_elemwise_sel_row dl_mod_sel[] = {
#include "select/dl_mod_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_mod_sel_len = sizeof(dl_mod_sel) / sizeof(dl_mod_sel[0]) - 1;

elemwise_kernel_fn_t mod_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(dl_mod_sel, dl_mod_sel_len, false, "Mod", args);
}

static const dl_elemwise_sel_row dl_equal_sel[] = {
#include "select/dl_equal_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_equal_sel_len = sizeof(dl_equal_sel) / sizeof(dl_equal_sel[0]) - 1;

elemwise_kernel_fn_t equal_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(dl_equal_sel, dl_equal_sel_len, kElemwiseTargetHasPie, "Equal", args);
}

static const dl_elemwise_sel_row dl_greater_sel[] = {
#include "select/dl_greater_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_greater_sel_len = sizeof(dl_greater_sel) / sizeof(dl_greater_sel[0]) - 1;

elemwise_kernel_fn_t greater_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(dl_greater_sel, dl_greater_sel_len, kElemwiseTargetHasPie, "Greater", args);
}

static const dl_elemwise_sel_row dl_greater_or_equal_sel[] = {
#include "select/dl_greater_or_equal_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_greater_or_equal_sel_len =
    sizeof(dl_greater_or_equal_sel) / sizeof(dl_greater_or_equal_sel[0]) - 1;

elemwise_kernel_fn_t greater_or_equal_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(
        dl_greater_or_equal_sel, dl_greater_or_equal_sel_len, kElemwiseTargetHasPie, "GreaterOrEqual", args);
}

static const dl_elemwise_sel_row dl_and_sel[] = {
#include "select/dl_and_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_and_sel_len = sizeof(dl_and_sel) / sizeof(dl_and_sel[0]) - 1;

elemwise_kernel_fn_t and_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(dl_and_sel, dl_and_sel_len, kElemwiseTargetHasPie, "And", args);
}

static const dl_elemwise_sel_row dl_or_sel[] = {
#include "select/dl_or_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_or_sel_len = sizeof(dl_or_sel) / sizeof(dl_or_sel[0]) - 1;

elemwise_kernel_fn_t or_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(dl_or_sel, dl_or_sel_len, kElemwiseTargetHasPie, "Or", args);
}

static const dl_elemwise_sel_row dl_xor_sel[] = {
#include "select/dl_xor_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_xor_sel_len = sizeof(dl_xor_sel) / sizeof(dl_xor_sel[0]) - 1;

elemwise_kernel_fn_t xor_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(dl_xor_sel, dl_xor_sel_len, kElemwiseTargetHasPie, "Xor", args);
}

static const dl_elemwise_sel_row dl_min_sel[] = {
#include "select/dl_min_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_min_sel_len = sizeof(dl_min_sel) / sizeof(dl_min_sel[0]) - 1;

elemwise_kernel_fn_t min_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(dl_min_sel, dl_min_sel_len, kElemwiseTargetHasPie, "Min", args);
}

static const dl_elemwise_sel_row dl_max_sel[] = {
#include "select/dl_max_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_max_sel_len = sizeof(dl_max_sel) / sizeof(dl_max_sel[0]) - 1;

elemwise_kernel_fn_t max_select_kernel(const ElemwiseArgs &args)
{
    return elemwise_select_from_table(dl_max_sel, dl_max_sel_len, kElemwiseTargetHasPie, "Max", args);
}

} // namespace base
} // namespace dl
