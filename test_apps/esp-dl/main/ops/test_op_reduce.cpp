#include "dl_module_reduce.hpp"
#include "dl_reduce_kernel.hpp"
#include "dl_tool.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "unity.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

static const char *TAG = "TEST OP REDUCE";

using namespace dl;

namespace {

template <typename T>
static T clamp_to_dtype(int64_t v)
{
    constexpr int64_t kMin = std::numeric_limits<T>::min();
    constexpr int64_t kMax = std::numeric_limits<T>::max();
    return static_cast<T>(std::clamp<int64_t>(v, kMin, kMax));
}

template <typename ReduceOpT, typename T>
static T ref_reduce_1d(const T *ptr, int len, int stride, int in_exp, int out_exp)
{
    if constexpr (std::is_same_v<ReduceOpT, base::ReduceMax>) {
        T m = ptr[0];
        for (int i = 1; i < len; ++i) {
            m = std::max(m, ptr[i * stride]);
        }
        return m;
    } else if constexpr (std::is_same_v<ReduceOpT, base::ReduceMin>) {
        T m = ptr[0];
        for (int i = 1; i < len; ++i) {
            m = std::min(m, ptr[i * stride]);
        }
        return m;
    } else {
        int64_t acc = 0;
        for (int i = 0; i < len; ++i) {
            const int64_t v = ptr[i * stride];
            if constexpr (std::is_same_v<ReduceOpT, base::ReduceSum> || std::is_same_v<ReduceOpT, base::ReduceMean>) {
                acc += v;
            } else if constexpr (std::is_same_v<ReduceOpT, base::ReduceL1>) {
                acc += (v < 0) ? -v : v;
            } else if constexpr (std::is_same_v<ReduceOpT, base::ReduceSumSquare> ||
                                 std::is_same_v<ReduceOpT, base::ReduceL2>) {
                acc += v * v;
            }
        }
        if constexpr (std::is_same_v<ReduceOpT, base::ReduceMean>) {
            const double scale = std::ldexp(1.0, in_exp - out_exp);
            const double q = (static_cast<double>(acc) / static_cast<double>(len)) * scale;
            return clamp_to_dtype<T>(static_cast<int64_t>(std::llround(q)));
        } else if constexpr (std::is_same_v<ReduceOpT, base::ReduceL2>) {
            const double scale = std::ldexp(1.0, in_exp - out_exp);
            const double q = std::sqrt(static_cast<double>(acc)) * scale;
            return clamp_to_dtype<T>(static_cast<int64_t>(std::llround(q)));
        } else {
            const int shift =
                std::is_same_v<ReduceOpT, base::ReduceSumSquare> ? (out_exp - 2 * in_exp) : (out_exp - in_exp);
            if (shift >= 0) {
                return clamp_to_dtype<T>(tool::shift_and_round<int64_t>(acc, shift));
            }
            const int lsh = std::min(-shift, 40);
            return clamp_to_dtype<T>(acc << lsh);
        }
    }
}

template <typename T>
static void fill_deterministic(T *buf, int n, uint32_t seed)
{
    uint32_t s = seed;
    for (int i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        if constexpr (sizeof(T) == 1) {
            buf[i] = static_cast<int8_t>(s >> 24);
        } else {
            buf[i] = static_cast<int16_t>(s >> 16);
        }
    }
}

template <typename ReduceOpT, typename T>
static int check_reduce_2d_slice(dtype_t dt,
                                 int rows,
                                 int cols,
                                 int axis,
                                 int align_offset_elems,
                                 int in_exp,
                                 int out_exp,
                                 int out_align_offset_elems = 0)
{
    const int total = rows * cols;
    // Allocate extra prefix for controlled misalignment + 32B trailing guard filled with poison bytes.
    const int prefix_elems = align_offset_elems;
    const int guard_elems = 32 / static_cast<int>(sizeof(T));
    std::vector<T> raw(static_cast<size_t>(prefix_elems + total + guard_elems));
    std::memset(raw.data(), 0xA5, raw.size() * sizeof(T));

    T *in_ptr = raw.data() + prefix_elems;
    fill_deterministic<T>(in_ptr, total, 0x9e3779b9u ^ static_cast<uint32_t>(rows * 131 + cols * 17 + axis));

    const std::vector<int> out_shape = (axis == 1) ? std::vector<int>{rows, 1} : std::vector<int>{1, cols};
    const int out_n = (axis == 1) ? rows : cols;

    TensorBase in({rows, cols}, in_ptr, in_exp, dt, false);
    std::vector<T> out_sc_raw(static_cast<size_t>(out_align_offset_elems + out_n + guard_elems));
    std::vector<T> out_mc_raw(static_cast<size_t>(out_align_offset_elems + out_n + guard_elems));
    std::memset(out_sc_raw.data(), 0x5A, out_sc_raw.size() * sizeof(T));
    std::memset(out_mc_raw.data(), 0x5A, out_mc_raw.size() * sizeof(T));
    T *out_sc_ptr = out_sc_raw.data() + out_align_offset_elems;
    T *out_mc_ptr = out_mc_raw.data() + out_align_offset_elems;
    TensorBase out_sc(out_shape, out_sc_ptr, out_exp, dt, false);
    TensorBase out_mc(out_shape, out_mc_ptr, out_exp, dt, false);

    ReduceOpT reducer(1, 0, {axis});
    reducer(&in, &out_sc, RUNTIME_MODE_SINGLE_CORE);
    reducer(&in, &out_mc, RUNTIME_MODE_MULTI_CORE);

    const T *sc_p = static_cast<const T *>(out_sc.get_element_ptr());
    const T *mc_p = static_cast<const T *>(out_mc.get_element_ptr());
    const int max_lsb =
        (std::is_same_v<ReduceOpT, base::ReduceMean> || std::is_same_v<ReduceOpT, base::ReduceL2>) ? 1 : 0;

    int non_sat = 0;
    for (int i = 0; i < out_n; ++i) {
        const T ref = (axis == 1) ? ref_reduce_1d<ReduceOpT, T>(in_ptr + i * cols, cols, 1, in_exp, out_exp)
                                  : ref_reduce_1d<ReduceOpT, T>(in_ptr + i, rows, cols, in_exp, out_exp);
        if (ref > std::numeric_limits<T>::min() && ref < std::numeric_limits<T>::max()) {
            ++non_sat;
        }
        if (sc_p[i] != mc_p[i]) {
            ESP_LOGE(TAG,
                     "sc!=mc op=%s dt=%d rows=%d cols=%d axis=%d off=%d out_off=%d i=%d sc=%d mc=%d ref=%d",
                     ReduceOpT::op_name(),
                     static_cast<int>(dt),
                     rows,
                     cols,
                     axis,
                     align_offset_elems,
                     out_align_offset_elems,
                     i,
                     static_cast<int>(sc_p[i]),
                     static_cast<int>(mc_p[i]),
                     static_cast<int>(ref));
        }
        TEST_ASSERT_EQUAL_INT(sc_p[i], mc_p[i]);
        const int diff = std::abs(static_cast<int>(sc_p[i]) - static_cast<int>(ref));
        if (diff > max_lsb) {
            ESP_LOGE(TAG,
                     "mismatch op=%s dt=%d rows=%d cols=%d axis=%d off=%d out_off=%d i=%d sc=%d ref=%d diff=%d",
                     ReduceOpT::op_name(),
                     static_cast<int>(dt),
                     rows,
                     cols,
                     axis,
                     align_offset_elems,
                     out_align_offset_elems,
                     i,
                     static_cast<int>(sc_p[i]),
                     static_cast<int>(ref),
                     diff);
        }
        TEST_ASSERT_LESS_OR_EQUAL_INT(max_lsb, diff);
    }

    // Verify prefix & trailing output guard bytes were not clobbered on single-core or dual-core.
    const uint8_t *sc_bytes = reinterpret_cast<const uint8_t *>(out_sc_raw.data());
    const uint8_t *mc_bytes = reinterpret_cast<const uint8_t *>(out_mc_raw.data());
    const size_t sc_prefix_bytes = static_cast<size_t>(out_align_offset_elems) * sizeof(T);
    const size_t sc_out_bytes = static_cast<size_t>(out_n) * sizeof(T);
    for (size_t b = 0; b < sc_prefix_bytes; ++b) {
        TEST_ASSERT_EQUAL_UINT8(0x5A, sc_bytes[b]);
        TEST_ASSERT_EQUAL_UINT8(0x5A, mc_bytes[b]);
    }
    for (size_t b = sc_prefix_bytes + sc_out_bytes; b < out_sc_raw.size() * sizeof(T); ++b) {
        TEST_ASSERT_EQUAL_UINT8(0x5A, sc_bytes[b]);
        TEST_ASSERT_EQUAL_UINT8(0x5A, mc_bytes[b]);
    }
    return non_sat;
}

template <typename ReduceOpT>
static void run_pie_unaligned_matrix()
{
    const int s8_lens[] = {1, 2, 7, 15, 16, 17, 19, 33};
    const int s8_offsets[] = {0, 1, 7, 14, 15};
    const int s16_lens[] = {1, 2, 3, 7, 8, 9, 17};
    const int s16_offsets[] = {0, 1, 3, 6, 7};

    // Choose non-saturating output exponents for SumSquare (shift=10 for s8, 17 for s16).
    const int s8_out_exp = std::is_same_v<ReduceOpT, base::ReduceSumSquare> ? 2 : -2;
    const int s16_out_exp = std::is_same_v<ReduceOpT, base::ReduceSumSquare> ? 1 : -6;

    int total_non_sat = 0;
    for (int len : s8_lens) {
        for (int off : s8_offsets) {
            total_non_sat += check_reduce_2d_slice<ReduceOpT, int8_t>(DATA_TYPE_INT8, 5, len, 1, off, -4, s8_out_exp);
            total_non_sat += check_reduce_2d_slice<ReduceOpT, int8_t>(DATA_TYPE_INT8, 5, len, 0, off, -4, s8_out_exp);
        }
    }
    for (int len : s16_lens) {
        for (int off : s16_offsets) {
            total_non_sat +=
                check_reduce_2d_slice<ReduceOpT, int16_t>(DATA_TYPE_INT16, 5, len, 1, off, -8, s16_out_exp);
            total_non_sat +=
                check_reduce_2d_slice<ReduceOpT, int16_t>(DATA_TYPE_INT16, 5, len, 0, off, -8, s16_out_exp);
        }
    }
    TEST_ASSERT_GREATER_THAN_INT(0, total_non_sat);

    // Unaligned output buffers (InnerKeep aligned-width, tail-width, and Strategy B dual-core zero-RMW).
    check_reduce_2d_slice<ReduceOpT, int8_t>(DATA_TYPE_INT8, 5, 16, 0, 0, -4, s8_out_exp, 1);
    check_reduce_2d_slice<ReduceOpT, int8_t>(DATA_TYPE_INT8, 5, 19, 0, 3, -4, s8_out_exp, 5);
    check_reduce_2d_slice<ReduceOpT, int8_t>(DATA_TYPE_INT8, 5, 33, 0, 0, -4, s8_out_exp, 1);
    check_reduce_2d_slice<ReduceOpT, int8_t>(DATA_TYPE_INT8, 5, 33, 0, 5, -4, s8_out_exp, 8);
    check_reduce_2d_slice<ReduceOpT, int8_t>(DATA_TYPE_INT8, 5, 33, 0, 7, -4, s8_out_exp, 15);
    check_reduce_2d_slice<ReduceOpT, int16_t>(DATA_TYPE_INT16, 5, 8, 0, 0, -8, s16_out_exp, 1);
    check_reduce_2d_slice<ReduceOpT, int16_t>(DATA_TYPE_INT16, 5, 11, 0, 3, -8, s16_out_exp, 3);
    check_reduce_2d_slice<ReduceOpT, int16_t>(DATA_TYPE_INT16, 5, 17, 0, 0, -8, s16_out_exp, 1);
    check_reduce_2d_slice<ReduceOpT, int16_t>(DATA_TYPE_INT16, 5, 17, 0, 3, -8, s16_out_exp, 4);
    check_reduce_2d_slice<ReduceOpT, int16_t>(DATA_TYPE_INT16, 5, 17, 0, 5, -8, s16_out_exp, 7);
}

} // namespace

TEST_CASE("Test dl module API: ReduceMean int16 >65536 40-bit accumulator (B-01)", "[op][reduce]")
{
    ESP_LOGI(TAG, "Test dl module API: ReduceMean int16 >65536 40-bit accumulator (B-01)");

    // Warm up dual-core worker task before heap accounting.
    {
        TensorBase wx({4, 16}, nullptr, -8, DATA_TYPE_INT16);
        TensorBase wy({1, 16}, nullptr, -8, DATA_TYPE_INT16);
        module::ReduceMean wop(1, 0, {0}, "rm_warmup", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        wop.run({&wx}, {&wy}, RUNTIME_MODE_MULTI_CORE);
    }

    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // 1. InnerReduce path: [70000] all-reduce. Sum = 70000 * 32767 = 2,293,690,000 > INT32_MAX.
    {
        constexpr int kLen = 70000;
        TensorBase *x = new TensorBase({kLen}, nullptr, -10, DATA_TYPE_INT16);
        TensorBase *y = new TensorBase({1}, nullptr, -10, DATA_TYPE_INT16);
        int16_t *xp = static_cast<int16_t *>(x->get_element_ptr());
        int16_t *yp = static_cast<int16_t *>(y->get_element_ptr());

        module::ReduceMean op(1, 0, {0}, "rm_ir_b01", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);

        // Positive > INT32_MAX
        std::fill_n(xp, kLen, static_cast<int16_t>(32767));
        op.run({x}, {y}, RUNTIME_MODE_SINGLE_CORE);
        TEST_ASSERT_EQUAL_INT16(32767, yp[0]);

        // Negative < INT32_MIN
        std::fill_n(xp, kLen, static_cast<int16_t>(-32768));
        op.run({x}, {y}, RUNTIME_MODE_SINGLE_CORE);
        TEST_ASSERT_EQUAL_INT16(-32768, yp[0]);

        // Non-saturated > INT32_MAX sum: 70000 * 32000 = 2.24e9 > INT32_MAX, with out_exp = in_exp + 1 -> mean = 16000
        TensorBase *y_half = new TensorBase({1}, nullptr, -9, DATA_TYPE_INT16);
        std::fill_n(xp, kLen, static_cast<int16_t>(32000));
        op.run({x}, {y_half}, RUNTIME_MODE_SINGLE_CORE);
        const int diff_half = std::abs(static_cast<int>(static_cast<int16_t *>(y_half->get_element_ptr())[0]) - 16000);
        TEST_ASSERT_LESS_OR_EQUAL_INT(1, diff_half);

        delete y_half;
        delete x;
        delete y;
    }

    // 2. InnerKeep path: [70000, 9] reduce axis 0 -> covers 1 full 8-lane QACC tile + 1 tail lane.
    //    Falls back to [66000, 2] on targets without PSRAM.
    {
        const size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_8BIT);
        const int rows = (largest >= 1400u * 1024u) ? 70000 : 66000;
        const int cols = (largest >= 1400u * 1024u) ? 9 : 2;
        static constexpr int16_t kColVals[9] = {32767, -32768, 32000, -32000, 31000, -31000, 32767, 16384, 32767};

        TensorBase *x = new TensorBase({rows, cols}, nullptr, -10, DATA_TYPE_INT16);
        TensorBase *y_sc = new TensorBase({1, cols}, nullptr, -10, DATA_TYPE_INT16);
        TensorBase *y_mc = new TensorBase({1, cols}, nullptr, -10, DATA_TYPE_INT16);
        int16_t *xp = static_cast<int16_t *>(x->get_element_ptr());
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                xp[r * cols + c] = kColVals[c];
            }
        }

        module::ReduceMean op(1, 0, {0}, "rm_ik_b01", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        op.run({x}, {y_sc}, RUNTIME_MODE_SINGLE_CORE);
        op.run({x}, {y_mc}, RUNTIME_MODE_MULTI_CORE);

        const int16_t *sc_p = static_cast<const int16_t *>(y_sc->get_element_ptr());
        const int16_t *mc_p = static_cast<const int16_t *>(y_mc->get_element_ptr());
        for (int c = 0; c < cols; ++c) {
            TEST_ASSERT_EQUAL_INT16(sc_p[c], mc_p[c]);
            const int diff = std::abs(static_cast<int>(sc_p[c]) - static_cast<int>(kColVals[c]));
            TEST_ASSERT_LESS_OR_EQUAL_INT(1, diff);
        }

        delete x;
        delete y_sc;
        delete y_mc;
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

TEST_CASE("Test dl module API: Reduce unaligned tail & InnerKeep boundary (CB-04)", "[op][reduce]")
{
    ESP_LOGI(TAG, "Test dl module API: Reduce unaligned tail & InnerKeep boundary (CB-04)");

    // Warm up dual-core worker task before heap accounting.
    {
        TensorBase wx({4, 17}, nullptr, -4, DATA_TYPE_INT8);
        TensorBase wy({4, 1}, nullptr, -4, DATA_TYPE_INT8);
        module::ReduceSum wop(1, 0, {1}, "rs_warmup", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        wop.run({&wx}, {&wy}, RUNTIME_MODE_MULTI_CORE);
    }

    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    run_pie_unaligned_matrix<base::ReduceSum>();
    run_pie_unaligned_matrix<base::ReduceMean>();
    run_pie_unaligned_matrix<base::ReduceMax>();
    run_pie_unaligned_matrix<base::ReduceMin>();
    run_pie_unaligned_matrix<base::ReduceL1>();
    run_pie_unaligned_matrix<base::ReduceL2>();
    run_pie_unaligned_matrix<base::ReduceSumSquare>();

    // SumSquare watermark tail paths (InnerReduce >63 s16 blocks and InnerKeep watermark rows) with non-sat exponents.
    TEST_ASSERT_GREATER_THAN_INT(
        0, (check_reduce_2d_slice<base::ReduceSumSquare, int16_t>(DATA_TYPE_INT16, 3, 523, 1, 7, -10, 3)));
    TEST_ASSERT_GREATER_THAN_INT(
        0, (check_reduce_2d_slice<base::ReduceSumSquare, int16_t>(DATA_TYPE_INT16, 70, 11, 0, 7, -10, 2)));
    TEST_ASSERT_GREATER_THAN_INT(
        0, (check_reduce_2d_slice<base::ReduceSumSquare, int8_t>(DATA_TYPE_INT8, 3, 131, 1, 15, -4, 5)));
    TEST_ASSERT_GREATER_THAN_INT(
        0, (check_reduce_2d_slice<base::ReduceSumSquare, int8_t>(DATA_TYPE_INT8, 70, 19, 0, 15, -4, 5)));

    // B-06: NoOp (empty axes, noop_with_empty_axes=1) must requantize via assign when e_in != e_out.
    {
        int8_t in8[4] = {1, -2, 40, -60};
        int8_t out8[4] = {0};
        TensorBase tx8({4}, in8, -4, DATA_TYPE_INT8, false);
        TensorBase ty8({4}, out8, -6, DATA_TYPE_INT8, false);
        base::ReduceSum(1, 1, {})(&tx8, &ty8, RUNTIME_MODE_SINGLE_CORE);
        const int8_t exp8[4] = {4, -8, 127, -128};
        TEST_ASSERT_EQUAL_INT8_ARRAY(exp8, out8, 4);

        int16_t in16[4] = {8, -16, 100, -32768};
        int16_t out16[4] = {0};
        TensorBase tx16({4}, in16, -4, DATA_TYPE_INT16, false);
        TensorBase ty16({4}, out16, -2, DATA_TYPE_INT16, false);
        base::ReduceSum(1, 1, {})(&tx16, &ty16, RUNTIME_MODE_SINGLE_CORE);
        const int16_t exp16[4] = {2, -4, 25, -8192};
        TEST_ASSERT_EQUAL_INT16_ARRAY(exp16, out16, 4);

        float inf[4] = {1.5f, -2.25f, 3.0f, 0.0f};
        float outf[4] = {0.0f};
        TensorBase txf({4}, inf, 0, DATA_TYPE_FLOAT, false);
        TensorBase tyf({4}, outf, -3, DATA_TYPE_FLOAT, false);
        base::ReduceSum(1, 1, {})(&txf, &tyf, RUNTIME_MODE_SINGLE_CORE);
        TEST_ASSERT_EQUAL_FLOAT_ARRAY(inf, outf, 4);
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

TEST_CASE("Test dl module API: ReduceSumSquare watermark INT32_MAX round overflow (CB-05)", "[op][reduce]")
{
    ESP_LOGI(TAG, "Test dl module API: ReduceSumSquare watermark INT32_MAX round overflow (CB-05)");

    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // 32767^2 + 32767^2 + 362^2 + 5^2 = 2147483647 == INT32_MAX.
    // With input_exp = -10 and output_exp = -19 -> shift = -19 - 2*(-10) = 1.
    // Before CB-05 fix, TIE728 (INT32_MAX + 1) >> 1 wrapped negative and clamped to -32768.
    constexpr int kWmLen = 520; // > 511 forces TIE728 s16 SumSquare watermark path

    // 1. InnerReduce: [1, 520] reduce axis 1
    {
        TensorBase x({1, kWmLen}, nullptr, -10, DATA_TYPE_INT16);
        TensorBase y({1, 1}, nullptr, -19, DATA_TYPE_INT16);
        int16_t *xp = static_cast<int16_t *>(x.get_element_ptr());
        std::fill_n(xp, kWmLen, static_cast<int16_t>(0));
        xp[0] = 32767;
        xp[1] = 32767;
        xp[2] = 362;
        xp[3] = 5;

        module::ReduceSumSquare op(1, 0, {1}, "rss_ir_cb05", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        op.run({&x}, {&y}, RUNTIME_MODE_SINGLE_CORE);
        TEST_ASSERT_EQUAL_INT16(32767, static_cast<int16_t *>(y.get_element_ptr())[0]);
    }

    // 2. InnerKeep: [520, 9] reduce axis 0 (1 full 8-lane tile + 1 tail lane)
    {
        constexpr int kCols = 9;
        TensorBase x({kWmLen, kCols}, nullptr, -10, DATA_TYPE_INT16);
        TensorBase y({1, kCols}, nullptr, -19, DATA_TYPE_INT16);
        int16_t *xp = static_cast<int16_t *>(x.get_element_ptr());
        std::fill_n(xp, kWmLen * kCols, static_cast<int16_t>(0));
        for (int c = 0; c < kCols; ++c) {
            xp[0 * kCols + c] = 32767;
            xp[1 * kCols + c] = 32767;
            xp[2 * kCols + c] = 362;
            xp[3 * kCols + c] = 5;
        }

        module::ReduceSumSquare op(1, 0, {0}, "rss_ik_cb05", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        op.run({&x}, {&y}, RUNTIME_MODE_SINGLE_CORE);
        const int16_t *yp = static_cast<const int16_t *>(y.get_element_ptr());
        for (int c = 0; c < kCols; ++c) {
            TEST_ASSERT_EQUAL_INT16(32767, yp[c]);
        }
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

#if CONFIG_PIE_V1_BOOST
extern "C" {
void dl_tie728_s8_reduce_ir_mean_aligned(void *args);
void dl_tie728_s8_reduce_ir_log_sum_aligned(void *args);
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
void dl_esp32p4_s8_reduce_ir_mean_aligned(void *args);
void dl_esp32p4_s8_reduce_ir_log_sum_aligned(void *args);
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

namespace {

static __attribute__((noinline)) void check_x03_end2end_quad(const std::vector<int> &shape,
                                                             const std::vector<int> &axes,
                                                             const std::vector<int> &out_shape,
                                                             bool test_mc)
{
    TensorBase *x_ss = new TensorBase(shape, nullptr, -12, DATA_TYPE_INT8);
    TensorBase *y_sc = new TensorBase(out_shape, nullptr, 1, DATA_TYPE_INT8);
    TensorBase *y_mc = new TensorBase(out_shape, nullptr, 1, DATA_TYPE_INT8);
    int8_t *xp = static_cast<int8_t *>(x_ss->get_element_ptr());
    const int total = x_ss->get_size();
    const int cols = out_shape.back();
    for (int i = 0; i < total; ++i) {
        xp[i] = ((cols > 1) && ((i % cols) & 1)) ? static_cast<int8_t>(96) : static_cast<int8_t>(-128);
    }
    // col even: 135000 * 128^2 = 2,211,840,000 -> SumSq(/2^25)=66, L2(sqrt*2^-10)=46
    // col odd:  135000 * 96^2  = 1,244,160,000 -> SumSq(/2^25)=37, L2(sqrt*2^-10)=34
    {
        module::ReduceSumSquare op_ss(1, 0, axes, "rss_x03", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        op_ss.run({x_ss}, {y_sc}, RUNTIME_MODE_SINGLE_CORE);
        const int8_t *sc_p = static_cast<const int8_t *>(y_sc->get_element_ptr());
        const int out_n = y_sc->get_size();
        for (int i = 0; i < out_n; ++i) {
            const int8_t expect = ((cols > 1) && ((i % cols) & 1)) ? 37 : 66;
            TEST_ASSERT_EQUAL_INT8(expect, sc_p[i]);
        }
        if (test_mc) {
            op_ss.run({x_ss}, {y_mc}, RUNTIME_MODE_MULTI_CORE);
            const int8_t *mc_p = static_cast<const int8_t *>(y_mc->get_element_ptr());
            for (int i = 0; i < out_n; ++i) {
                TEST_ASSERT_EQUAL_INT8(sc_p[i], mc_p[i]);
            }
        }
    }

    {
        TensorBase x_l2(shape, xp, -10, DATA_TYPE_INT8, false);
        TensorBase y_l2_sc(out_shape, y_sc->get_element_ptr(), 0, DATA_TYPE_INT8, false);
        TensorBase y_l2_mc(out_shape, y_mc->get_element_ptr(), 0, DATA_TYPE_INT8, false);
        module::ReduceL2 op_l2(1, 0, axes, "rl2_x03", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        op_l2.run({&x_l2}, {&y_l2_sc}, RUNTIME_MODE_SINGLE_CORE);
        const int8_t *sc_p = static_cast<const int8_t *>(y_sc->get_element_ptr());
        const int out_n = y_sc->get_size();
        for (int i = 0; i < out_n; ++i) {
            const int8_t expect = ((cols > 1) && ((i % cols) & 1)) ? 34 : 46;
            TEST_ASSERT_LESS_OR_EQUAL_INT(1, std::abs(static_cast<int>(sc_p[i]) - static_cast<int>(expect)));
        }
        if (test_mc) {
            op_l2.run({&x_l2}, {&y_l2_mc}, RUNTIME_MODE_MULTI_CORE);
            const int8_t *mc_p = static_cast<const int8_t *>(y_mc->get_element_ptr());
            for (int i = 0; i < out_n; ++i) {
                TEST_ASSERT_EQUAL_INT8(sc_p[i], mc_p[i]);
            }
        }
    }

    delete y_mc;
    delete y_sc;
    delete x_ss;
}

#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
static __attribute__((noinline)) void check_x03_pie_ir_s64()
{
#if CONFIG_PIE_V1_BOOST
    const auto fn_ir_mean_al = &dl_tie728_s8_reduce_ir_mean_aligned;
    const auto fn_ir_logsum_al = &dl_tie728_s8_reduce_ir_log_sum_aligned;
    const auto fn_ir_ss_al = &dl_tie728_s8_reduce_ir_sum_sq_aligned_s64;
    const auto fn_ir_ss_un = &dl_tie728_s8_reduce_ir_sum_sq_unaligned_s64;
    const auto fn_ir_l2_al = &dl_tie728_s8_reduce_ir_l2_aligned_s64;
    const auto fn_ir_l2_un = &dl_tie728_s8_reduce_ir_l2_unaligned_s64;
#else
    const auto fn_ir_mean_al = &dl_esp32p4_s8_reduce_ir_mean_aligned;
    const auto fn_ir_logsum_al = &dl_esp32p4_s8_reduce_ir_log_sum_aligned;
    const auto fn_ir_ss_al = &dl_esp32p4_s8_reduce_ir_sum_sq_aligned_s64;
    const auto fn_ir_ss_un = &dl_esp32p4_s8_reduce_ir_sum_sq_unaligned_s64;
    const auto fn_ir_l2_al = &dl_esp32p4_s8_reduce_ir_l2_aligned_s64;
    const auto fn_ir_l2_un = &dl_esp32p4_s8_reduce_ir_l2_unaligned_s64;
#endif

    alignas(16) int8_t out_buf[16] = {};
    base::ReduceArgs a = {};

    // 2a. 40-bit hot IR Mean & LogSum with sum > INT32_MAX (17,203,200 elements)
    {
        constexpr int kInner = 16384;
        constexpr int kOuter = 1050;
        constexpr int kTotal = kInner * kOuter;
        int8_t *buf = static_cast<int8_t *>(tool::malloc_aligned(kInner, MALLOC_CAP_8BIT));
        TEST_ASSERT_NOT_NULL(buf);

        std::memset(buf, static_cast<uint8_t>(static_cast<int8_t>(-128)), kInner);
        a = {};
        a.c_div_x = kInner / 16;
        a.rows = 1;
        a.red_dims = 1;
        a.red_shape[0] = kOuter;
        a.div_scale = static_cast<float>(kTotal) * dl::pow2_f32(1);
        a.red_count = kTotal;
        a.output_element = out_buf;
        a.input_element = buf;
        a.out_step_bytes = 1;
        a.inner_len = kInner;
        a.inner_bytes = kInner;
        a.outer_red_count = kOuter;
        a.out_size = 1;
        a.input_exp = -4;
        a.output_exp = -3;
        a.reduce_mode = base::ReduceMode::InnerReduce;
        a.dtype = DATA_TYPE_INT8;
        fn_ir_mean_al(&a);
        TEST_ASSERT_LESS_OR_EQUAL_INT(1, std::abs(static_cast<int>(out_buf[0]) - (-64)));

        std::memset(buf, 127, kInner);
        a.input_exp = -10;
        a.output_exp = -3;
        a.input_scale = dl::pow2_f32(-10);
        a.output_rescale = dl::inv_pow2_f32(-3);
        fn_ir_logsum_al(&a);
        const int8_t expect_ls = clamp_to_dtype<int8_t>(static_cast<int64_t>(
            std::llround(std::log(static_cast<double>(int64_t(127) * kTotal) * std::ldexp(1.0, -10)) * 8.0)));
        TEST_ASSERT_LESS_OR_EQUAL_INT(1, std::abs(static_cast<int>(out_buf[0]) - static_cast<int>(expect_ls)));
        heap_caps_free(buf);
    }

    // 2b. 4 IR cold PIE _s64 kernels (SumSquare & L2, aligned & unaligned) exceeding 40-bit XACC/ACCX (>2^39-1)
    {
        constexpr int kInnerAl = 32768;
        constexpr int kInnerUn = 32773;
        constexpr int kOuter = 1050;
        int8_t *buf = static_cast<int8_t *>(tool::malloc_aligned(kInnerUn + 32, MALLOC_CAP_8BIT));
        TEST_ASSERT_NOT_NULL(buf);
        std::memset(buf, static_cast<uint8_t>(static_cast<int8_t>(-128)), kInnerUn + 32);

        for (int unaligned = 0; unaligned < 2; ++unaligned) {
            const int ilen = unaligned ? kInnerUn : kInnerAl;
            const int64_t total = int64_t(ilen) * kOuter;
            const int64_t acc = total * 16384LL;

            a = {};
            a.c_div_x = ilen / 16;
            a.c_remainder = ilen % 16;
            a.rows = 1;
            a.red_dims = 1;
            a.red_shape[0] = kOuter;
            a.red_count = static_cast<int32_t>(total);
            a.output_element = out_buf;
            a.input_element = buf + (unaligned ? 3 : 0);
            a.out_step_bytes = 1;
            a.inner_len = ilen;
            a.inner_bytes = ilen;
            a.outer_red_count = kOuter;
            a.out_size = 1;
            a.reduce_mode = base::ReduceMode::InnerReduce;
            a.dtype = DATA_TYPE_INT8;

            a.input_exp = -16;
            a.output_exp = 1;
            a.shift = 33;
            (unaligned ? fn_ir_ss_un : fn_ir_ss_al)(&a);
            const int8_t expect_ss = clamp_to_dtype<int8_t>(tool::shift_and_round<int64_t>(acc, 33));
            TEST_ASSERT_EQUAL_INT8(expect_ss, out_buf[0]);

            a.input_exp = -14;
            a.output_exp = 0;
            a.input_scale = dl::pow2_f32(-28);
            a.output_rescale = 1.0f;
            a.div_scale = dl::pow2_f32(-14);
            (unaligned ? fn_ir_l2_un : fn_ir_l2_al)(&a);
            const int8_t expect_l2 = clamp_to_dtype<int8_t>(
                static_cast<int64_t>(std::llround(std::sqrt(static_cast<double>(acc)) * std::ldexp(1.0, -14))));
            TEST_ASSERT_LESS_OR_EQUAL_INT(1, std::abs(static_cast<int>(out_buf[0]) - static_cast<int>(expect_l2)));
        }
        heap_caps_free(buf);
    }

    // 2c. Inner 1<<20 vector chunk flush check on P4 (32 MB PSRAM): inner_len = 16,777,232 (c_div_x = 1,048,577)
    if (heap_caps_get_largest_free_block(MALLOC_CAP_8BIT) >= 18u * 1024u * 1024u) {
        constexpr int kBigInner = (1 << 20) * 16 + 16;
        int8_t *buf = static_cast<int8_t *>(tool::malloc_aligned(kBigInner, MALLOC_CAP_8BIT));
        TEST_ASSERT_NOT_NULL(buf);
        std::memset(buf, static_cast<uint8_t>(static_cast<int8_t>(-128)), kBigInner);

        a = {};
        a.c_div_x = kBigInner / 16;
        a.rows = 1;
        a.red_count = kBigInner;
        a.output_element = out_buf;
        a.input_element = buf;
        a.out_step_bytes = 1;
        a.inner_len = kBigInner;
        a.inner_bytes = kBigInner;
        a.outer_red_count = 1;
        a.out_size = 1;
        a.input_exp = -16;
        a.output_exp = 0;
        a.shift = 32;
        a.reduce_mode = base::ReduceMode::InnerReduce;
        a.dtype = DATA_TYPE_INT8;
        fn_ir_ss_al(&a);
        const int64_t acc = int64_t(kBigInner) * 16384LL;
        const int8_t expect_ss = clamp_to_dtype<int8_t>(tool::shift_and_round<int64_t>(acc, 32));
        TEST_ASSERT_EQUAL_INT8(expect_ss, out_buf[0]);
        heap_caps_free(buf);
    }
}

static __attribute__((noinline)) void check_x03_pie_ik_s64()
{
#if CONFIG_PIE_V1_BOOST
    const auto fn_ik_sum_al = &dl_tie728_s8_reduce_ik_sum_aligned_s64;
    const auto fn_ik_sum_un = &dl_tie728_s8_reduce_ik_sum_unaligned_s64;
    const auto fn_ik_mean_al = &dl_tie728_s8_reduce_ik_mean_aligned_s64;
    const auto fn_ik_mean_un = &dl_tie728_s8_reduce_ik_mean_unaligned_s64;
    const auto fn_ik_l1_al = &dl_tie728_s8_reduce_ik_l1_aligned_s64;
    const auto fn_ik_l1_un = &dl_tie728_s8_reduce_ik_l1_unaligned_s64;
    const auto fn_ik_l2_al = &dl_tie728_s8_reduce_ik_l2_aligned_s64;
    const auto fn_ik_l2_un = &dl_tie728_s8_reduce_ik_l2_unaligned_s64;
    const auto fn_ik_ss_al = &dl_tie728_s8_reduce_ik_sum_sq_aligned_s64;
    const auto fn_ik_ss_un = &dl_tie728_s8_reduce_ik_sum_sq_unaligned_s64;
    const auto fn_ik_logsum_al = &dl_tie728_s8_reduce_ik_log_sum_aligned_s64;
    const auto fn_ik_logsum_un = &dl_tie728_s8_reduce_ik_log_sum_unaligned_s64;
#else
    const auto fn_ik_sum_al = &dl_esp32p4_s8_reduce_ik_sum_aligned_s64;
    const auto fn_ik_sum_un = &dl_esp32p4_s8_reduce_ik_sum_unaligned_s64;
    const auto fn_ik_mean_al = &dl_esp32p4_s8_reduce_ik_mean_aligned_s64;
    const auto fn_ik_mean_un = &dl_esp32p4_s8_reduce_ik_mean_unaligned_s64;
    const auto fn_ik_l1_al = &dl_esp32p4_s8_reduce_ik_l1_aligned_s64;
    const auto fn_ik_l1_un = &dl_esp32p4_s8_reduce_ik_l1_unaligned_s64;
    const auto fn_ik_l2_al = &dl_esp32p4_s8_reduce_ik_l2_aligned_s64;
    const auto fn_ik_l2_un = &dl_esp32p4_s8_reduce_ik_l2_unaligned_s64;
    const auto fn_ik_ss_al = &dl_esp32p4_s8_reduce_ik_sum_sq_aligned_s64;
    const auto fn_ik_ss_un = &dl_esp32p4_s8_reduce_ik_sum_sq_unaligned_s64;
    const auto fn_ik_logsum_al = &dl_esp32p4_s8_reduce_ik_log_sum_aligned_s64;
    const auto fn_ik_logsum_un = &dl_esp32p4_s8_reduce_ik_log_sum_unaligned_s64;
#endif

    static constexpr int8_t kSignedCol[19] = {
        -128, 127, -120, 120, -100, 100, -64, 64, -32, 32, -16, 16, -128, 127, -96, 96, -128, 127, -80};
    static constexpr int8_t kPosCol[19] = {
        127, 120, 110, 100, 90, 80, 70, 60, 50, 40, 30, 20, 127, 100, 80, 60, 127, 90, 50};

    constexpr int kLinRows = 4200;
    constexpr int kLinOuter = 4050;
    constexpr int64_t kLinTotal = int64_t(kLinRows) * kLinOuter;
    constexpr int kQuadRows = 64;
    constexpr int kQuadOuter = 2500;
    constexpr int64_t kQuadTotal = int64_t(kQuadRows) * kQuadOuter;

    int8_t *buf = static_cast<int8_t *>(tool::malloc_aligned(kLinRows * 19 + 32, MALLOC_CAP_8BIT));
    TEST_ASSERT_NOT_NULL(buf);
    alignas(16) int8_t out_raw[64] = {};
    base::ReduceArgs a = {};

    for (int unaligned = 0; unaligned < 2; ++unaligned) {
        const int cols = unaligned ? 19 : 16;
        const int ptr_off = unaligned ? 3 : 0;
        int8_t *in_p = buf + ptr_off;
        int8_t *out_p = out_raw + ptr_off;

        auto setup_ik = [&](int rows, int outer, const int8_t *vals) {
            for (int r = 0; r < rows; ++r) {
                std::memcpy(in_p + r * cols, vals, cols);
            }
            a = {};
            a.c_div_x = cols / 16;
            a.c_remainder = cols % 16;
            a.rows = rows;
            a.row_stride = cols;
            a.red_dims = 1;
            a.red_shape[0] = outer;
            a.red_count = rows * outer;
            a.output_element = out_p;
            a.input_element = in_p;
            a.out_step_bytes = cols;
            a.inner_len = cols;
            a.inner_bytes = cols;
            a.outer_red_count = outer;
            a.out_size = cols;
            a.reduce_mode = base::ReduceMode::InnerKeep;
            a.dtype = DATA_TYPE_INT8;
        };

        // Signed linear: Sum, L1, Mean
        setup_ik(kLinRows, kLinOuter, kSignedCol);
        a.input_exp = -20;
        a.output_exp = 5;
        a.shift = 25;
        (unaligned ? fn_ik_sum_un : fn_ik_sum_al)(&a);
        for (int c = 0; c < cols; ++c) {
            const int8_t expect =
                clamp_to_dtype<int8_t>(tool::shift_and_round<int64_t>(int64_t(kSignedCol[c]) * kLinTotal, 25));
            TEST_ASSERT_EQUAL_INT8(expect, out_p[c]);
        }

        (unaligned ? fn_ik_l1_un : fn_ik_l1_al)(&a);
        for (int c = 0; c < cols; ++c) {
            const int8_t expect = clamp_to_dtype<int8_t>(
                tool::shift_and_round<int64_t>(std::llabs(int64_t(kSignedCol[c])) * kLinTotal, 25));
            TEST_ASSERT_EQUAL_INT8(expect, out_p[c]);
        }

        a.input_exp = -4;
        a.output_exp = -3;
        a.div_scale = static_cast<float>(kLinTotal) * dl::pow2_f32(1);
        (unaligned ? fn_ik_mean_un : fn_ik_mean_al)(&a);
        for (int c = 0; c < cols; ++c) {
            const int8_t expect =
                clamp_to_dtype<int8_t>(static_cast<int64_t>(std::llround(static_cast<double>(kSignedCol[c]) * 0.5)));
            TEST_ASSERT_LESS_OR_EQUAL_INT(1, std::abs(static_cast<int>(out_p[c]) - static_cast<int>(expect)));
        }

        // Positive linear: LogSum
        setup_ik(kLinRows, kLinOuter, kPosCol);
        a.input_exp = -10;
        a.output_exp = -3;
        a.input_scale = dl::pow2_f32(-10);
        a.output_rescale = dl::inv_pow2_f32(-3);
        (unaligned ? fn_ik_logsum_un : fn_ik_logsum_al)(&a);
        for (int c = 0; c < cols; ++c) {
            const int64_t acc = int64_t(kPosCol[c]) * kLinTotal;
            const int8_t expect = clamp_to_dtype<int8_t>(
                static_cast<int64_t>(std::llround(std::log(static_cast<double>(acc) * std::ldexp(1.0, -10)) * 8.0)));
            TEST_ASSERT_LESS_OR_EQUAL_INT(1, std::abs(static_cast<int>(out_p[c]) - static_cast<int>(expect)));
        }

        // Quadratic: SumSquare & L2
        setup_ik(kQuadRows, kQuadOuter, kSignedCol);
        a.input_exp = -12;
        a.output_exp = 1;
        a.shift = 25;
        (unaligned ? fn_ik_ss_un : fn_ik_ss_al)(&a);
        for (int c = 0; c < cols; ++c) {
            const int64_t acc = int64_t(kSignedCol[c]) * int64_t(kSignedCol[c]) * kQuadTotal;
            const int8_t expect = clamp_to_dtype<int8_t>(tool::shift_and_round<int64_t>(acc, 25));
            TEST_ASSERT_EQUAL_INT8(expect, out_p[c]);
        }

        a.input_exp = -10;
        a.output_exp = 0;
        a.input_scale = dl::pow2_f32(-20);
        a.output_rescale = 1.0f;
        a.div_scale = dl::pow2_f32(-10);
        (unaligned ? fn_ik_l2_un : fn_ik_l2_al)(&a);
        for (int c = 0; c < cols; ++c) {
            const int64_t acc = int64_t(kSignedCol[c]) * int64_t(kSignedCol[c]) * kQuadTotal;
            const int8_t expect = clamp_to_dtype<int8_t>(
                static_cast<int64_t>(std::llround(std::sqrt(static_cast<double>(acc)) * std::ldexp(1.0, -10))));
            TEST_ASSERT_LESS_OR_EQUAL_INT(1, std::abs(static_cast<int>(out_p[c]) - static_cast<int>(expect)));
        }
    }

    heap_caps_free(buf);
}
#endif

} // namespace

TEST_CASE("Test dl module API: Reduce s8 wide >int32/int40 cold s64 kernels (X-03)", "[op][reduce]")
{
    ESP_LOGI(TAG, "Test dl module API: Reduce s8 wide >int32/int40 cold s64 kernels (X-03)");

    // Warm up dual-core worker task before heap accounting.
    {
        TensorBase wx({4, 16}, nullptr, -4, DATA_TYPE_INT8);
        TensorBase wy({4, 1}, nullptr, -4, DATA_TYPE_INT8);
        module::ReduceSumSquare wop(1, 0, {1}, "rss_x03_warmup", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        wop.run({&wx}, {&wy}, RUNTIME_MODE_MULTI_CORE);
    }

    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // 1. End-to-end Module tests with red_count = 135,000 > 131,071 (2^17 - 1)
    {
        constexpr int kRows = 135000;
        // 1a. InnerReduce [135000] (135 KB -> cold C on ESP32, 40-bit PIE on P4/S3)
        check_x03_end2end_quad({kRows}, {0}, {1}, false);

        const size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_8BIT);
        // 1b. Strategy A dual-core IK [2, 135000, 5] (1.35 MB -> fits on ESP32/S3/P4)
        if (largest >= 1600u * 1024u) {
            check_x03_end2end_quad({2, kRows, 5}, {1}, {2, 1, 5}, true);
        }
        // 1c. Aligned IK [135000, 16] (2.16 MB -> hits PIE ik_*_aligned_s64)
        if (largest >= 2400u * 1024u) {
            check_x03_end2end_quad({kRows, 16}, {0}, {1, 16}, false);
        }
        // 1d. Unaligned/tail IK + outer odometer [4, 33750, 19] (2.56 MB -> hits PIE ik_*_unaligned_s64)
        if (largest >= 2900u * 1024u) {
            check_x03_end2end_quad({4, kRows / 4, 19}, {0, 1}, {1, 1, 19}, false);
        }
        // 1e. Strategy B dual-core IK [135000, 32] (4.32 MB -> S3 & P4)
        if (largest >= 4800u * 1024u) {
            check_x03_end2end_quad({kRows, 32}, {0}, {1, 32}, true);
        }
    }

#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
    // 2. Direct verification of all 16 PIE cold _s64 kernels + upgraded 40-bit hot IR Mean/LogSum epilogues
    check_x03_pie_ir_s64();
    check_x03_pie_ik_s64();
#endif

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

TEST_CASE("Test dl module API: Reduce >4095 vector/row HWLP boundary", "[op][reduce]")
{
    ESP_LOGI(TAG, "Test dl module API: Reduce >4095 vector/row HWLP boundary");

    // Verify ESP32-P4 rev < 3.0 12-bit hardware-loop counter boundary (4095 / 4096 / 4097 / 2x-unrolled 8194).
    const size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_8BIT);
    if (largest < 320u * 1024u) {
        ESP_LOGW(TAG,
                 "Skipping Reduce >4095 HWLP boundary test: insufficient free memory (%u B)",
                 static_cast<unsigned>(largest));
        return;
    }

    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // 1. InnerReduce S16 Sum & Max across 2 odometer rows:
    //    - 8194*8: even vec_cnt -> 2x-unrolled loop with a5 = (8194 - 2) / 2 = 4096 (wraps to 0 on 12-bit HWLP)
    //    - 4097*8: odd vec_cnt  -> 1x loop with a4 = 4097 (wraps to 1 on 12-bit HWLP)
    //    - 4097*8+3: unaligned  -> inner loop count = 4096 (wraps to 0 on 12-bit HWLP)
    const int ir_lens[] = {8194 * 8, 4097 * 8, 4097 * 8 + 3};
    for (int len : ir_lens) {
        constexpr int rows = 2;
        const size_t elems = static_cast<size_t>(rows) * static_cast<size_t>(len);
        auto *x_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, elems * sizeof(int16_t), MALLOC_CAP_8BIT));
        auto *y_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, rows * sizeof(int16_t), MALLOC_CAP_8BIT));
        TEST_ASSERT_NOT_NULL(x_buf);
        TEST_ASSERT_NOT_NULL(y_buf);

        std::memset(x_buf, 0, elems * sizeof(int16_t));
        // Place non-zero values at start, 4095th vec, 4096th vec, and final element so any HWLP truncation fails.
        for (int r = 0; r < rows; ++r) {
            int16_t *row = x_buf + static_cast<size_t>(r) * static_cast<size_t>(len);
            const int16_t base = static_cast<int16_t>(100 + r * 37);
            row[0] = base;
            row[4095 * 8] = static_cast<int16_t>(base + 200);
            row[4096 * 8] = static_cast<int16_t>(base + 500);
            row[len - 1] = static_cast<int16_t>(base + 1000);
        }

        TensorBase tx({rows, len}, x_buf, -4, DATA_TYPE_INT16, false);
        TensorBase ty({rows, 1}, y_buf, -4, DATA_TYPE_INT16, false);

        std::memset(y_buf, 0x5A, rows * sizeof(int16_t));
        module::ReduceSum rsum(1, 0, {1}, "hwlp_ir_sum_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        rsum.run({&tx}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
        for (int r = 0; r < rows; ++r) {
            const int16_t base = static_cast<int16_t>(100 + r * 37);
            const int16_t expect = static_cast<int16_t>(4 * base + 1700);
            TEST_ASSERT_EQUAL_INT16(expect, y_buf[r]);
        }

        std::memset(y_buf, 0x5A, rows * sizeof(int16_t));
        module::ReduceMax rmax(1, 0, {1}, "hwlp_ir_max_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        rmax.run({&tx}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
        for (int r = 0; r < rows; ++r) {
            const int16_t base = static_cast<int16_t>(100 + r * 37);
            TEST_ASSERT_EQUAL_INT16(static_cast<int16_t>(base + 1000), y_buf[r]);
        }

        heap_caps_free(x_buf);
        heap_caps_free(y_buf);
    }

    // 2. InnerKeep S16 Sum & Max:
    //    - {8194, 8}: aligned 2x-unrolled QACC (s8 = (8194 - 2) / 2 = 4096) & aligned Max (a4 = 8194)
    //    - {4096, 11}: unaligned full + tail tile (a4 = 4096)
    struct IkShape {
        int rows;
        int cols;
    };
    const IkShape ik_shapes[] = {{8194, 8}, {4096, 11}};
    for (const auto &sh : ik_shapes) {
        const size_t elems = static_cast<size_t>(sh.rows) * static_cast<size_t>(sh.cols);
        auto *x_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, elems * sizeof(int16_t), MALLOC_CAP_8BIT));
        auto *y_buf = static_cast<int16_t *>(
            heap_caps_aligned_alloc(16, static_cast<size_t>(sh.cols) * sizeof(int16_t), MALLOC_CAP_8BIT));
        TEST_ASSERT_NOT_NULL(x_buf);
        TEST_ASSERT_NOT_NULL(y_buf);

        std::memset(x_buf, 0, elems * sizeof(int16_t));
        const int mid_row = std::min(4095, sh.rows - 2);
        for (int c = 0; c < sh.cols; ++c) {
            const int16_t v0 = static_cast<int16_t>(10 + c * 3);
            const int16_t v1 = static_cast<int16_t>(50 + c * 5);
            const int16_t v2 = static_cast<int16_t>(300 + c * 7);
            x_buf[0 * sh.cols + c] = v0;
            x_buf[mid_row * sh.cols + c] = v1;
            x_buf[(sh.rows - 1) * sh.cols + c] = v2;
        }

        TensorBase tx({sh.rows, sh.cols}, x_buf, -4, DATA_TYPE_INT16, false);
        TensorBase ty({1, sh.cols}, y_buf, -4, DATA_TYPE_INT16, false);

        std::memset(y_buf, 0x5A, static_cast<size_t>(sh.cols) * sizeof(int16_t));
        module::ReduceSum rsum(1, 0, {0}, "hwlp_ik_sum_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        rsum.run({&tx}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
        for (int c = 0; c < sh.cols; ++c) {
            const int16_t expect = static_cast<int16_t>((10 + c * 3) + (50 + c * 5) + (300 + c * 7));
            TEST_ASSERT_EQUAL_INT16(expect, y_buf[c]);
        }

        std::memset(y_buf, 0x5A, static_cast<size_t>(sh.cols) * sizeof(int16_t));
        module::ReduceMax rmax(1, 0, {0}, "hwlp_ik_max_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        rmax.run({&tx}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
        for (int c = 0; c < sh.cols; ++c) {
            TEST_ASSERT_EQUAL_INT16(static_cast<int16_t>(300 + c * 7), y_buf[c]);
        }

        heap_caps_free(x_buf);
        heap_caps_free(y_buf);
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}
