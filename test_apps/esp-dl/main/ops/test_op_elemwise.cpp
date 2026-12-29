#include "dl_elemwise_kernel.hpp"
#include "dl_module_clip.hpp"
#include "dl_module_elemwise.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "unity.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

static const char *TAG = "TEST OP ELEMWISE";

using namespace dl;

namespace {

template <typename T>
T elemwise_sat_add(T a, T b)
{
    int32_t s = static_cast<int32_t>(a) + static_cast<int32_t>(b);
    if (s > std::numeric_limits<T>::max()) {
        return std::numeric_limits<T>::max();
    }
    if (s < std::numeric_limits<T>::min()) {
        return std::numeric_limits<T>::min();
    }
    return static_cast<T>(s);
}

template <typename T>
T elemwise_sat_sub(T a, T b)
{
    int32_t s = static_cast<int32_t>(a) - static_cast<int32_t>(b);
    if (s > std::numeric_limits<T>::max()) {
        return std::numeric_limits<T>::max();
    }
    if (s < std::numeric_limits<T>::min()) {
        return std::numeric_limits<T>::min();
    }
    return static_cast<T>(s);
}

template <typename T>
T elemwise_ref_mul(T a, T b, int mul_shift)
{
    int64_t prod = static_cast<int64_t>(a) * static_cast<int64_t>(b);
    int64_t shifted = tool::shift_and_round<int64_t>(prod, mul_shift);
    if (shifted > std::numeric_limits<T>::max()) {
        return std::numeric_limits<T>::max();
    }
    if (shifted < std::numeric_limits<T>::min()) {
        return std::numeric_limits<T>::min();
    }
    return static_cast<T>(shifted);
}

template <typename T>
T elemwise_ref_minmax(bool is_max, T a, T b)
{
    return is_max ? (a > b ? a : b) : (a < b ? a : b);
}

template <typename T>
T elemwise_make_val(int k)
{
    if constexpr (std::is_same_v<T, float>) {
        return static_cast<float>((k * 17) % 37 - 18) * 0.25f;
    } else if constexpr (std::is_same_v<T, int8_t>) {
        return static_cast<int8_t>((k * 23) % 200 - 100);
    } else {
        return static_cast<int16_t>((k * 257) % 40000 - 20000);
    }
}

template <typename T, typename OpModule>
__attribute__((noinline)) void verify_variadic_shapes_and_1in(bool is_max, dtype_t dt, quant_type_t qt)
{
    OpModule op(is_max ? "max" : "min", MODULE_INPLACE_CHANGED_BUFFER, qt);

    std::vector<std::vector<int>> s1 = {{2, 3, 4}};
    TEST_ASSERT_TRUE((op.get_output_shape(s1)[0] == std::vector<int>{2, 3, 4}));
    std::vector<std::vector<int>> s3 = {{8, 1}, {1, 16}, {4, 1, 1}};
    TEST_ASSERT_TRUE((op.get_output_shape(s3)[0] == std::vector<int>{4, 8, 16}));
    std::vector<std::vector<int>> s_trail = {{4, 1, 1, 1}, {1, 8, 1, 1}, {1, 1, 1, 1}};
    TEST_ASSERT_TRUE((op.get_output_shape(s_trail)[0] == std::vector<int>{4, 8, 1, 1}));

    TensorBase in0({2, 17}, nullptr, -4, dt);
    TensorBase out({2, 17}, nullptr, -4, dt);
    for (int i = 0; i < in0.get_size(); ++i) {
        in0.get_element_ptr<T>()[i] = elemwise_make_val<T>(i + 1);
        out.get_element_ptr<T>()[i] = static_cast<T>(0);
    }
    op.run({&in0}, {&out}, RUNTIME_MODE_SINGLE_CORE);
    for (int i = 0; i < in0.get_size(); ++i) {
        TEST_ASSERT_TRUE(out.get_element_ptr<T>()[i] == in0.get_element_ptr<T>()[i]);
    }

    TensorBase alias_out({2, 17}, in0.get_element_ptr(), -4, dt, false);
    op.run({&in0}, {&alias_out}, RUNTIME_MODE_SINGLE_CORE);
    for (int i = 0; i < in0.get_size(); ++i) {
        TEST_ASSERT_TRUE(in0.get_element_ptr<T>()[i] == elemwise_make_val<T>(i + 1));
    }
}

template <typename T, typename OpModule>
__attribute__((noinline)) void verify_variadic_trap_a_alias_last(bool is_max, dtype_t dt, quant_type_t qt)
{
    OpModule op(is_max ? "max" : "min", MODULE_INPLACE_CHANGED_BUFFER, qt);
    TensorBase a({8, 1}, nullptr, -4, dt);
    TensorBase b({1, 16}, nullptr, -4, dt);
    TensorBase c({8, 16}, nullptr, -4, dt);
    std::vector<T> c_orig(8 * 16);
    for (int r = 0; r < 8; ++r) {
        a.get_element_ptr<T>()[r] = elemwise_make_val<T>(r * 5 + 3);
    }
    for (int col = 0; col < 16; ++col) {
        b.get_element_ptr<T>()[col] = elemwise_make_val<T>(col * 7 + 11);
    }
    for (int idx = 0; idx < 8 * 16; ++idx) {
        c_orig[idx] = elemwise_make_val<T>(idx * 3 + 19);
        c.get_element_ptr<T>()[idx] = c_orig[idx];
    }
    TensorBase out_alias({8, 16}, c.get_element_ptr(), -4, dt, false);
    op.run({&a, &b, &c}, {&out_alias}, RUNTIME_MODE_SINGLE_CORE);
    for (int r = 0; r < 8; ++r) {
        for (int col = 0; col < 16; ++col) {
            T expected = elemwise_ref_minmax<T>(
                is_max,
                elemwise_ref_minmax<T>(is_max, a.get_element_ptr<T>()[r], b.get_element_ptr<T>()[col]),
                c_orig[r * 16 + col]);
            TEST_ASSERT_TRUE(out_alias.get_element_ptr<T>()[r * 16 + col] == expected);
        }
    }
}

template <typename T, typename OpModule>
__attribute__((noinline)) void verify_variadic_trap_b_and_3d(bool is_max, dtype_t dt, quant_type_t qt)
{
    OpModule op(is_max ? "max" : "min", MODULE_INPLACE_CHANGED_BUFFER, qt);
    // A=[4,1], B=[4,1], C=[4,8] (avoid _11 out-of-bounds read)
    {
        TensorBase a({4, 1}, nullptr, -4, dt);
        TensorBase b({4, 1}, nullptr, -4, dt);
        TensorBase c({4, 8}, nullptr, -4, dt);
        TensorBase out({4, 8}, nullptr, -4, dt);
        for (int r = 0; r < 4; ++r) {
            a.get_element_ptr<T>()[r] = elemwise_make_val<T>(r * 11 + 2);
            b.get_element_ptr<T>()[r] = elemwise_make_val<T>(r * 13 + 7);
        }
        for (int idx = 0; idx < 4 * 8; ++idx) {
            c.get_element_ptr<T>()[idx] = elemwise_make_val<T>(idx * 5 + 1);
        }
        op.run({&a, &b, &c}, {&out}, RUNTIME_MODE_SINGLE_CORE);
        for (int r = 0; r < 4; ++r) {
            for (int col = 0; col < 8; ++col) {
                T expected = elemwise_ref_minmax<T>(
                    is_max,
                    elemwise_ref_minmax<T>(is_max, a.get_element_ptr<T>()[r], b.get_element_ptr<T>()[r]),
                    c.get_element_ptr<T>()[r * 8 + col]);
                TEST_ASSERT_TRUE(out.get_element_ptr<T>()[r * 8 + col] == expected);
            }
        }
    }
    // 3D cross-broadcast: A=[8,1], B=[1,16], C=[4,1,1] -> [4,8,16] (single & multi-core)
    {
        TensorBase a({8, 1}, nullptr, -4, dt);
        TensorBase b({1, 16}, nullptr, -4, dt);
        TensorBase c({4, 1, 1}, nullptr, -4, dt);
        TensorBase out_sc({4, 8, 16}, nullptr, -4, dt);
        TensorBase out_mc({4, 8, 16}, nullptr, -4, dt);
        for (int r = 0; r < 8; ++r) {
            a.get_element_ptr<T>()[r] = elemwise_make_val<T>(r * 9 + 4);
        }
        for (int col = 0; col < 16; ++col) {
            b.get_element_ptr<T>()[col] = elemwise_make_val<T>(col * 3 + 29);
        }
        for (int d = 0; d < 4; ++d) {
            c.get_element_ptr<T>()[d] = elemwise_make_val<T>(d * 19 + 6);
        }
        op.run({&a, &b, &c}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
        op.run({&a, &b, &c}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int d = 0; d < 4; ++d) {
            for (int r = 0; r < 8; ++r) {
                for (int col = 0; col < 16; ++col) {
                    const int idx = (d * 8 + r) * 16 + col;
                    T expected = elemwise_ref_minmax<T>(
                        is_max,
                        elemwise_ref_minmax<T>(is_max, a.get_element_ptr<T>()[r], b.get_element_ptr<T>()[col]),
                        c.get_element_ptr<T>()[d]);
                    TEST_ASSERT_TRUE(out_sc.get_element_ptr<T>()[idx] == expected);
                    TEST_ASSERT_TRUE(out_mc.get_element_ptr<T>()[idx] == expected);
                }
            }
        }
    }
}

template <typename T, typename OpModule>
__attribute__((noinline)) void verify_variadic_trailing_dup_and_4in(bool is_max, dtype_t dt, quant_type_t qt)
{
    OpModule op(is_max ? "max" : "min", MODULE_INPLACE_CHANGED_BUFFER, qt);
    // Trailing 1-dims: [4,1,1,1], [1,8,1,1], [1,1,1,1] -> [4,8,1,1]
    {
        TensorBase a({4, 1, 1, 1}, nullptr, -4, dt);
        TensorBase b({1, 8, 1, 1}, nullptr, -4, dt);
        TensorBase c({1, 1, 1, 1}, nullptr, -4, dt);
        TensorBase out({4, 8, 1, 1}, nullptr, -4, dt);
        for (int i = 0; i < 4; ++i) {
            a.get_element_ptr<T>()[i] = elemwise_make_val<T>(i * 17 + 1);
        }
        for (int j = 0; j < 8; ++j) {
            b.get_element_ptr<T>()[j] = elemwise_make_val<T>(j * 13 + 5);
        }
        c.get_element_ptr<T>()[0] = elemwise_make_val<T>(42);
        op.run({&a, &b, &c}, {&out}, RUNTIME_MODE_SINGLE_CORE);
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 8; ++j) {
                T expected = elemwise_ref_minmax<T>(
                    is_max,
                    elemwise_ref_minmax<T>(is_max, a.get_element_ptr<T>()[i], b.get_element_ptr<T>()[j]),
                    c.get_element_ptr<T>()[0]);
                TEST_ASSERT_TRUE(out.get_element_ptr<T>()[i * 8 + j] == expected);
            }
        }
    }
    // Duplicate aliased tensor: op(X, Y, X) with output aliased to X
    {
        TensorBase x({4, 17}, nullptr, -4, dt);
        TensorBase y({4, 1}, nullptr, -4, dt);
        std::vector<T> x_orig(4 * 17);
        for (int i = 0; i < 4 * 17; ++i) {
            x_orig[i] = elemwise_make_val<T>(i * 7 + 3);
            x.get_element_ptr<T>()[i] = x_orig[i];
        }
        for (int r = 0; r < 4; ++r) {
            y.get_element_ptr<T>()[r] = elemwise_make_val<T>(r * 29 + 13);
        }
        TensorBase out_alias({4, 17}, x.get_element_ptr(), -4, dt, false);
        op.run({&x, &y, &x}, {&out_alias}, RUNTIME_MODE_SINGLE_CORE);
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 17; ++c) {
                T expected = elemwise_ref_minmax<T>(is_max, x_orig[r * 17 + c], y.get_element_ptr<T>()[r]);
                TEST_ASSERT_TRUE(out_alias.get_element_ptr<T>()[r * 17 + c] == expected);
            }
        }
    }
    // N == 4 unaligned mixed broadcast (single vs multi-core; 33 rows guarantees Strategy B split for S8/S16/F32)
    {
        constexpr int rows = 33;
        constexpr int cols = 17;
        TensorBase a({rows, 1}, nullptr, -4, dt);
        TensorBase b({rows, 1}, nullptr, -4, dt);
        TensorBase c({rows, cols}, nullptr, -4, dt);
        TensorBase d({1, cols}, nullptr, -4, dt);
        TensorBase out_sc({rows, cols}, nullptr, -4, dt);
        TensorBase out_mc({rows, cols}, nullptr, -4, dt);
        for (int r = 0; r < rows; ++r) {
            a.get_element_ptr<T>()[r] = elemwise_make_val<T>(r * 3 + 1);
            b.get_element_ptr<T>()[r] = elemwise_make_val<T>(r * 7 + 20);
        }
        for (int idx = 0; idx < rows * cols; ++idx) {
            c.get_element_ptr<T>()[idx] = elemwise_make_val<T>(idx * 5 + 9);
        }
        for (int col = 0; col < cols; ++col) {
            d.get_element_ptr<T>()[col] = elemwise_make_val<T>(col * 11 + 2);
        }
        op.run({&a, &b, &c, &d}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
        op.run({&a, &b, &c, &d}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int r = 0; r < rows; ++r) {
            for (int col = 0; col < cols; ++col) {
                T e0 = elemwise_ref_minmax<T>(is_max, a.get_element_ptr<T>()[r], b.get_element_ptr<T>()[r]);
                T e1 =
                    elemwise_ref_minmax<T>(is_max, c.get_element_ptr<T>()[r * cols + col], d.get_element_ptr<T>()[col]);
                T expected = elemwise_ref_minmax<T>(is_max, e0, e1);
                TEST_ASSERT_TRUE(out_sc.get_element_ptr<T>()[r * cols + col] == expected);
                TEST_ASSERT_TRUE(out_mc.get_element_ptr<T>()[r * cols + col] == expected);
            }
        }
    }
}

template <typename T, typename OpModule>
__attribute__((noinline)) void verify_variadic_minmax_typed(bool is_max, dtype_t dt, quant_type_t qt)
{
    verify_variadic_shapes_and_1in<T, OpModule>(is_max, dt, qt);
    verify_variadic_trap_a_alias_last<T, OpModule>(is_max, dt, qt);
    verify_variadic_trap_b_and_3d<T, OpModule>(is_max, dt, qt);
    verify_variadic_trailing_dup_and_4in<T, OpModule>(is_max, dt, qt);
}

__attribute__((noinline)) void verify_elemwise_add_sub()
{
    // Add: [33, 31] INT8 coalesces to 1D (1023 elems) -> Strategy A split (496 + 527).
    // Sub: [33, 1] - [33, 31] INT8 stays 2D (out_stride=31, step0=16) -> Strategy B split (16 + 17 rows).
    constexpr int rows = 33;
    constexpr int cols = 31;
    TensorBase a({rows, cols}, nullptr, -4, DATA_TYPE_INT8);
    TensorBase b({rows, cols}, nullptr, -4, DATA_TYPE_INT8);
    TensorBase c({rows, 1}, nullptr, -4, DATA_TYPE_INT8);
    TensorBase out_sc({rows, cols}, nullptr, -4, DATA_TYPE_INT8);
    TensorBase out_mc({rows, cols}, nullptr, -4, DATA_TYPE_INT8);
    for (int i = 0; i < rows * cols; ++i) {
        a.get_element_ptr<int8_t>()[i] = static_cast<int8_t>((i * 19) % 240 - 120);
        b.get_element_ptr<int8_t>()[i] = static_cast<int8_t>((i * 31) % 240 - 120);
    }
    for (int r = 0; r < rows; ++r) {
        c.get_element_ptr<int8_t>()[r] = static_cast<int8_t>((r * 37) % 200 - 100);
    }

    module::Add add_op("add", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
    add_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
    add_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
    for (int i = 0; i < rows * cols; ++i) {
        int8_t exp = elemwise_sat_add<int8_t>(a.get_element_ptr<int8_t>()[i], b.get_element_ptr<int8_t>()[i]);
        TEST_ASSERT_EQUAL_INT8(exp, out_sc.get_element_ptr<int8_t>()[i]);
        TEST_ASSERT_EQUAL_INT8(exp, out_mc.get_element_ptr<int8_t>()[i]);
    }

    module::Sub sub_op("sub", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
    sub_op.run({&c, &a}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
    sub_op.run({&c, &a}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
    for (int r = 0; r < rows; ++r) {
        for (int col = 0; col < cols; ++col) {
            int8_t exp =
                elemwise_sat_sub<int8_t>(c.get_element_ptr<int8_t>()[r], a.get_element_ptr<int8_t>()[r * cols + col]);
            TEST_ASSERT_EQUAL_INT8(exp, out_sc.get_element_ptr<int8_t>()[r * cols + col]);
            TEST_ASSERT_EQUAL_INT8(exp, out_mc.get_element_ptr<int8_t>()[r * cols + col]);
        }
    }
}

__attribute__((noinline)) void verify_elemwise_mul_int(int mul_shift)
{
    const int in_exp = -2;
    const int out_exp = mul_shift + 2 * in_exp;
    // INT8 1D (45 elems): Strategy A split (16 + 29, with SIMD remainder).
    {
        constexpr int n = 45;
        TensorBase a({1, n}, nullptr, in_exp, DATA_TYPE_INT8);
        TensorBase b({1, n}, nullptr, in_exp, DATA_TYPE_INT8);
        TensorBase out_sc({1, n}, nullptr, out_exp, DATA_TYPE_INT8);
        TensorBase out_mc({1, n}, nullptr, out_exp, DATA_TYPE_INT8);
        for (int i = 0; i < n; ++i) {
            a.get_element_ptr<int8_t>()[i] = static_cast<int8_t>((i * 13) % 120 - 60);
            b.get_element_ptr<int8_t>()[i] = static_cast<int8_t>((i * 7) % 120 - 60);
        }
        module::Mul mul_op("mul", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        mul_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
        mul_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int i = 0; i < n; ++i) {
            int8_t exp =
                elemwise_ref_mul<int8_t>(a.get_element_ptr<int8_t>()[i], b.get_element_ptr<int8_t>()[i], mul_shift);
            TEST_ASSERT_EQUAL_INT8(exp, out_sc.get_element_ptr<int8_t>()[i]);
            TEST_ASSERT_EQUAL_INT8(out_sc.get_element_ptr<int8_t>()[i], out_mc.get_element_ptr<int8_t>()[i]);
        }
    }
    // INT16 2D broadcast ([9, 10] * [9, 1]): out_stride=20, step0=4 -> Strategy B split (4 + 5 rows).
    {
        constexpr int rows = 9;
        constexpr int cols = 10;
        TensorBase a({rows, cols}, nullptr, in_exp, DATA_TYPE_INT16);
        TensorBase b({rows, 1}, nullptr, in_exp, DATA_TYPE_INT16);
        TensorBase out_sc({rows, cols}, nullptr, out_exp, DATA_TYPE_INT16);
        TensorBase out_mc({rows, cols}, nullptr, out_exp, DATA_TYPE_INT16);
        for (int i = 0; i < rows * cols; ++i) {
            a.get_element_ptr<int16_t>()[i] = static_cast<int16_t>((i * 313) % 4000 - 2000);
        }
        for (int r = 0; r < rows; ++r) {
            b.get_element_ptr<int16_t>()[r] = static_cast<int16_t>((r * 211) % 1400 - 700);
        }
        module::Mul mul_op("mul16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        mul_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
        mul_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int r = 0; r < rows; ++r) {
            for (int col = 0; col < cols; ++col) {
                int16_t exp = elemwise_ref_mul<int16_t>(
                    a.get_element_ptr<int16_t>()[r * cols + col], b.get_element_ptr<int16_t>()[r], mul_shift);
                TEST_ASSERT_EQUAL_INT16(exp, out_sc.get_element_ptr<int16_t>()[r * cols + col]);
                TEST_ASSERT_EQUAL_INT16(out_sc.get_element_ptr<int16_t>()[r * cols + col],
                                        out_mc.get_element_ptr<int16_t>()[r * cols + col]);
            }
        }
    }
}

__attribute__((noinline)) void verify_elemwise_mul_tie_exact()
{
    struct TieCase {
        int8_t a;
        int8_t b;
        int8_t exp_even; // Round half to even (CONFIG_ROUND_HALF_EVEN_ENABLED: ESP32-P4 / S31)
        int8_t exp_up;   // Round half up towards +inf (ESP32-S3 PIE V1 & ESP32 C floorf(x+0.5))
    };

    // Exact hand-computed tables (independent of tool::shift_and_round).
    // mul_shift = 1 (divide by 2): covers ±0.5, ±1.5, ±2.5, ±3.5, ±4.5, ±7.5, ±10.5, +12.5, -17.5, 0, ±1.0.
    static constexpr TieCase kShift1[19] = {
        {1, 1, 0, 1},      // +0.5
        {3, 1, 2, 2},      // +1.5
        {5, 1, 2, 3},      // +2.5
        {7, 1, 4, 4},      // +3.5
        {3, 3, 4, 5},      // +4.5
        {-1, 1, 0, 0},     // -0.5
        {-3, 1, -2, -1},   // -1.5
        {-5, 1, -2, -2},   // -2.5
        {-7, 1, -4, -3},   // -3.5
        {-3, 3, -4, -4},   // -4.5
        {0, 5, 0, 0},      //  0.0
        {2, 1, 1, 1},      // +1.0
        {-2, 1, -1, -1},   // -1.0
        {5, 3, 8, 8},      // +7.5
        {-5, 3, -8, -7},   // -7.5
        {3, 7, 10, 11},    // +10.5
        {-3, 7, -10, -10}, // -10.5
        {5, 5, 12, 13},    // +12.5
        {-7, 5, -18, -17}, // -17.5
    };

    // mul_shift = 2 (divide by 4): covers ±0.5..±7.5 ties and ±0.25/±0.75 non-ties.
    static constexpr TieCase kShift2[19] = {
        {1, 2, 0, 1},     // +0.5
        {3, 2, 2, 2},     // +1.5
        {5, 2, 2, 3},     // +2.5
        {7, 2, 4, 4},     // +3.5
        {9, 2, 4, 5},     // +4.5
        {-1, 2, 0, 0},    // -0.5
        {-3, 2, -2, -1},  // -1.5
        {-5, 2, -2, -2},  // -2.5
        {-7, 2, -4, -3},  // -3.5
        {-9, 2, -4, -4},  // -4.5
        {1, 1, 0, 0},     // +0.25
        {3, 1, 1, 1},     // +0.75
        {-1, 1, 0, 0},    // -0.25
        {-3, 1, -1, -1},  // -0.75
        {11, 2, 6, 6},    // +5.5
        {-11, 2, -6, -5}, // -5.5
        {13, 2, 6, 7},    // +6.5
        {-13, 2, -6, -6}, // -6.5
        {15, 2, 8, 8},    // +7.5
    };

    auto run_typed = [&](auto type_tag, dtype_t dt, quant_type_t qt, int mul_shift, const TieCase(&tbl)[19]) {
        using T = decltype(type_tag);
        // n = 35 exercises full SIMD vectors + 3-element unaligned tail in single-core,
        // and Strategy A dual-core split (16 + 19, where core 1 also hits SIMD + 3-elem tail).
        constexpr int n = 35;
        const int in_exp = -2;
        const int out_exp = mul_shift + 2 * in_exp;
        module::Mul mul_op("mul_tie", MODULE_NON_INPLACE, qt);

        // n_n path
        {
            TensorBase a({1, n}, nullptr, in_exp, dt);
            TensorBase b({1, n}, nullptr, in_exp, dt);
            TensorBase out_sc({1, n}, nullptr, out_exp, dt);
            TensorBase out_mc({1, n}, nullptr, out_exp, dt);
            for (int i = 0; i < n; ++i) {
                const TieCase &tc = tbl[i % 19];
                a.get_element_ptr<T>()[i] = static_cast<T>(tc.a);
                b.get_element_ptr<T>()[i] = static_cast<T>(tc.b);
            }
            mul_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
            mul_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
            for (int i = 0; i < n; ++i) {
                const TieCase &tc = tbl[i % 19];
#if CONFIG_ROUND_HALF_EVEN_ENABLED
                const T exp = static_cast<T>(tc.exp_even);
#else
                const T exp = static_cast<T>(tc.exp_up);
#endif
                if constexpr (std::is_same_v<T, int8_t>) {
                    TEST_ASSERT_EQUAL_INT8(exp, out_sc.get_element_ptr<int8_t>()[i]);
                    TEST_ASSERT_EQUAL_INT8(exp, out_mc.get_element_ptr<int8_t>()[i]);
                } else {
                    TEST_ASSERT_EQUAL_INT16(exp, out_sc.get_element_ptr<int16_t>()[i]);
                    TEST_ASSERT_EQUAL_INT16(exp, out_mc.get_element_ptr<int16_t>()[i]);
                }
            }
        }

        // n_1 scalar broadcast path (b = 1, a = tc.a * tc.b; all products fit in [-35, 30])
        {
            TensorBase a({1, n}, nullptr, in_exp, dt);
            TensorBase b({1, 1}, nullptr, in_exp, dt);
            TensorBase out_sc({1, n}, nullptr, out_exp, dt);
            TensorBase out_mc({1, n}, nullptr, out_exp, dt);
            b.get_element_ptr<T>()[0] = static_cast<T>(1);
            for (int i = 0; i < n; ++i) {
                const TieCase &tc = tbl[i % 19];
                a.get_element_ptr<T>()[i] = static_cast<T>(static_cast<int>(tc.a) * static_cast<int>(tc.b));
            }
            mul_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
            mul_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
            for (int i = 0; i < n; ++i) {
                const TieCase &tc = tbl[i % 19];
#if CONFIG_ROUND_HALF_EVEN_ENABLED
                const T exp = static_cast<T>(tc.exp_even);
#else
                const T exp = static_cast<T>(tc.exp_up);
#endif
                if constexpr (std::is_same_v<T, int8_t>) {
                    TEST_ASSERT_EQUAL_INT8(exp, out_sc.get_element_ptr<int8_t>()[i]);
                    TEST_ASSERT_EQUAL_INT8(exp, out_mc.get_element_ptr<int8_t>()[i]);
                } else {
                    TEST_ASSERT_EQUAL_INT16(exp, out_sc.get_element_ptr<int16_t>()[i]);
                    TEST_ASSERT_EQUAL_INT16(exp, out_mc.get_element_ptr<int16_t>()[i]);
                }
            }
        }
    };

    run_typed(int8_t{}, DATA_TYPE_INT8, QUANT_TYPE_SYMM_8BIT, 1, kShift1);
    run_typed(int8_t{}, DATA_TYPE_INT8, QUANT_TYPE_SYMM_8BIT, 2, kShift2);
    run_typed(int16_t{}, DATA_TYPE_INT16, QUANT_TYPE_SYMM_16BIT, 1, kShift1);
    run_typed(int16_t{}, DATA_TYPE_INT16, QUANT_TYPE_SYMM_16BIT, 2, kShift2);
}

__attribute__((noinline)) void verify_elemwise_mul_literal_boundaries()
{
    // Independent hand-calculated literal expectations at the zero-fill and left-shift saturation
    // thresholds (no dependency on production tool::shift_and_round).
    {
        // INT8: shift=14 exact non-zero; shift=15 (+16384/32768=0.5 tie); shift=16 must be all-zero;
        // shift=-6 (*64) and shift=-7/-40 (saturated to +/-127/-128, keeping 0 exact).
        static constexpr int8_t kA8[8] = {-128, -128, 127, -1, 1, -2, 2, 0};
        static constexpr int8_t kB8[8] = {-128, 127, 127, 1, 1, 1, 1, -128};
        struct LitCase8 {
            int mul_shift;
            int8_t expect[8];
        };
        static constexpr int8_t kTie8 =
#if CONFIG_ROUND_HALF_EVEN_ENABLED
            0;
#else
            1;
#endif
        static constexpr LitCase8 kCases8[] = {
            {14, {1, -1, 1, 0, 0, 0, 0, 0}},
            {15, {kTie8, 0, 0, 0, 0, 0, 0, 0}},
            {16, {0, 0, 0, 0, 0, 0, 0, 0}},
            {-6, {127, -128, 127, -64, 64, -128, 127, 0}},
            {-7, {127, -128, 127, -128, 127, -128, 127, 0}},
            {-40, {127, -128, 127, -128, 127, -128, 127, 0}},
        };
        module::Mul mul_lit8("mul_lit8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        for (const auto &c : kCases8) {
            const int in_exp = (c.mul_shift >= 0) ? -(c.mul_shift / 2) : (-c.mul_shift / 2);
            const int out_exp = c.mul_shift + 2 * in_exp;
            TensorBase a({8}, const_cast<int8_t *>(kA8), in_exp, DATA_TYPE_INT8, false);
            TensorBase b({8}, const_cast<int8_t *>(kB8), in_exp, DATA_TYPE_INT8, false);
            TensorBase out({8}, nullptr, out_exp, DATA_TYPE_INT8);
            std::memset(out.get_element_ptr(), 0x5A, 8);
            mul_lit8.run({&a, &b}, {&out}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < 8; ++i) {
                TEST_ASSERT_EQUAL_INT8(c.expect[i], out.get_element_ptr<int8_t>()[i]);
            }
        }
    }
    {
        // INT16: shift=30 exact non-zero; shift=31 (2^30/2^31=0.5 tie); shift=32 must be all-zero;
        // shift=-14 (*16384) and shift=-15/-40 (saturated to +/-32767/-32768, keeping 0 exact).
        static constexpr int16_t kA16[8] = {-32768, -32768, 32767, -1, 1, -2, 2, 0};
        static constexpr int16_t kB16[8] = {-32768, 32767, 32767, 1, 1, 1, 1, -32768};
        struct LitCase16 {
            int mul_shift;
            int16_t expect[8];
        };
        static constexpr int16_t kTie16 =
#if CONFIG_ROUND_HALF_EVEN_ENABLED
            0;
#else
            1;
#endif
        static constexpr LitCase16 kCases16[] = {
            {30, {1, -1, 1, 0, 0, 0, 0, 0}},
            {31, {kTie16, 0, 0, 0, 0, 0, 0, 0}},
            {32, {0, 0, 0, 0, 0, 0, 0, 0}},
            {-14, {32767, -32768, 32767, -16384, 16384, -32768, 32767, 0}},
            {-15, {32767, -32768, 32767, -32768, 32767, -32768, 32767, 0}},
            {-40, {32767, -32768, 32767, -32768, 32767, -32768, 32767, 0}},
        };
        module::Mul mul_lit16("mul_lit16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        for (const auto &c : kCases16) {
            const int in_exp = (c.mul_shift >= 0) ? -(c.mul_shift / 2) : (-c.mul_shift / 2);
            const int out_exp = c.mul_shift + 2 * in_exp;
            TensorBase a({8}, const_cast<int16_t *>(kA16), in_exp, DATA_TYPE_INT16, false);
            TensorBase b({8}, const_cast<int16_t *>(kB16), in_exp, DATA_TYPE_INT16, false);
            TensorBase out({8}, nullptr, out_exp, DATA_TYPE_INT16);
            std::memset(out.get_element_ptr(), 0x5A, 8 * sizeof(int16_t));
            mul_lit16.run({&a, &b}, {&out}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < 8; ++i) {
                TEST_ASSERT_EQUAL_INT16(c.expect[i], out.get_element_ptr<int16_t>()[i]);
            }
        }
    }
}

__attribute__((noinline)) void verify_elemwise_mul_extreme_shifts()
{
    auto run_module_typed = [](auto type_tag, dtype_t dt, quant_type_t qt) {
        using T = decltype(type_tag);
        constexpr T kMin = std::numeric_limits<T>::min();
        constexpr T kMax = std::numeric_limits<T>::max();
        static constexpr T kValsA[8] = {kMin, static_cast<T>(kMin + 1), -2, -1, 0, 1, 2, kMax};
        static constexpr T kValsB[8] = {kMin, kMax, -1, 1, 0, -2, 2, kMin};
        static constexpr int kShifts[] = {15, 16, 31, 32, 33, 64, 65, 100, -6, -7, -14, -15, -40, -100};

        module::Mul mul_op("mul_ext", MODULE_NON_INPLACE, qt);
        module::Mul mul_ip("mul_ext_ip", MODULE_INPLACE_CHANGED_BUFFER, qt);

        for (int mul_shift : kShifts) {
            // Split shift across exponents so in_exp and out_exp stay realistic while covering extreme shifts.
            const int in_exp = (mul_shift >= 0) ? -(mul_shift / 2) : (-mul_shift / 2);
            const int out_exp = mul_shift + 2 * in_exp;

            // 1. 1D unaligned n_n (37 elems -> exercises Strategy A multi-core + unaligned tail + zero fast path)
            {
                constexpr int n = 37;
                TensorBase a({n}, nullptr, in_exp, dt);
                TensorBase b({n}, nullptr, in_exp, dt);
                TensorBase out_sc({n}, nullptr, out_exp, dt);
                TensorBase out_mc({n}, nullptr, out_exp, dt);
                TensorBase ip_a({n}, nullptr, in_exp, dt);
                TensorBase ip_out({n}, ip_a.get_element_ptr(), out_exp, dt, false);
                for (int i = 0; i < n; ++i) {
                    const T va = kValsA[i % 8];
                    const T vb = kValsB[(i + (i / 8)) % 8];
                    a.get_element_ptr<T>()[i] = va;
                    b.get_element_ptr<T>()[i] = vb;
                    ip_a.get_element_ptr<T>()[i] = va;
                }
                std::memset(out_sc.get_element_ptr(), 0x5A, n * sizeof(T));
                std::memset(out_mc.get_element_ptr(), 0x5A, n * sizeof(T));

                mul_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
                mul_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
                mul_ip.run({&ip_a, &b}, {&ip_out}, RUNTIME_MODE_SINGLE_CORE);
                for (int i = 0; i < n; ++i) {
                    const T exp = elemwise_ref_mul<T>(a.get_element_ptr<T>()[i], b.get_element_ptr<T>()[i], mul_shift);
                    TEST_ASSERT_EQUAL_INT(exp, out_sc.get_element_ptr<T>()[i]);
                    TEST_ASSERT_EQUAL_INT(exp, out_mc.get_element_ptr<T>()[i]);
                    TEST_ASSERT_EQUAL_INT(exp, ip_out.get_element_ptr<T>()[i]);
                }
            }

            // 2. 2D aligned n_1 ([4, 16] * [4, 1])
            {
                constexpr int rows = 4;
                constexpr int cols = 16;
                TensorBase a({rows, cols}, nullptr, in_exp, dt);
                TensorBase b({rows, 1}, nullptr, in_exp, dt);
                TensorBase out_sc({rows, cols}, nullptr, out_exp, dt);
                for (int r = 0; r < rows; ++r) {
                    b.get_element_ptr<T>()[r] = kValsB[r % 8];
                    for (int c = 0; c < cols; ++c) {
                        a.get_element_ptr<T>()[r * cols + c] = kValsA[c % 8];
                    }
                }
                std::memset(out_sc.get_element_ptr(), 0x5A, rows * cols * sizeof(T));
                mul_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
                for (int r = 0; r < rows; ++r) {
                    for (int c = 0; c < cols; ++c) {
                        const T exp = elemwise_ref_mul<T>(
                            a.get_element_ptr<T>()[r * cols + c], b.get_element_ptr<T>()[r], mul_shift);
                        TEST_ASSERT_EQUAL_INT(exp, out_sc.get_element_ptr<T>()[r * cols + c]);
                    }
                }
            }
        }
    };

    run_module_typed(int8_t{}, DATA_TYPE_INT8, QUANT_TYPE_SYMM_8BIT);
    run_module_typed(int16_t{}, DATA_TYPE_INT16, QUANT_TYPE_SYMM_16BIT);
    verify_elemwise_mul_literal_boundaries();

#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
    // Direct PIE kernel self-protection check (bypassing Mul::operator() zero fast-path & shift clamp).
    auto run_direct_pie = [](auto type_tag, dtype_t dt) {
        using T = decltype(type_tag);
        constexpr T kMin = std::numeric_limits<T>::min();
        constexpr T kMax = std::numeric_limits<T>::max();
        constexpr int kVlen = 16 / static_cast<int>(sizeof(T));
        constexpr int kUShift = (sizeof(T) == 1) ? 4 : 3;
        static constexpr T kValsA[8] = {kMin, static_cast<T>(kMin + 1), -2, -1, 0, 1, 2, kMax};
        static constexpr T kValsB[8] = {kMin, kMax, -1, 1, 0, -2, 2, kMin};
        static constexpr int32_t kShifts[] = {15, 16, 31, 32, 33, 64, 65, INT32_MAX, -6, -7, -14, -15, -40, INT32_MIN};

        alignas(16) T in0_buf[2 * kVlen + 4];
        alignas(16) T in1_buf[2 * kVlen + 4];
        alignas(16) T out_buf[2 * kVlen + 4];
        for (int i = 0; i < 2 * kVlen + 4; ++i) {
            in0_buf[i] = kValsA[i % 8];
            in1_buf[i] = kValsB[(i + (i / 8)) % 8];
        }

        struct Variant {
            int n;
            int offset;
            base::ElemwiseBcast bcast;
        };
        const Variant variants[] = {
            {2 * kVlen, 0, base::ElemwiseBcast::_NN}, // aligned n_n
            {2 * kVlen, 0, base::ElemwiseBcast::_N1}, // aligned n_1
            {kVlen + 3, 1, base::ElemwiseBcast::_NN}, // unaligned n_n
            {kVlen + 3, 1, base::ElemwiseBcast::_N1}, // unaligned n_1
        };

        for (const auto &v : variants) {
            for (int32_t shift : kShifts) {
                std::memset(out_buf, 0x5A, sizeof(out_buf));
                base::ElemwiseArgs args = {};
                args.output_element = out_buf + v.offset;
                args.input0_element = in0_buf + v.offset;
                args.input1_element = in1_buf + v.offset;
                args.output_d0 = v.n;
                args.input0_d0 = v.n;
                args.input1_d0 = (v.bcast == base::ElemwiseBcast::_N1) ? 1 : v.n;
                args.c_div_x = v.n >> kUShift;
                args.c_remainder = (v.n & (kVlen - 1)) * static_cast<int>(sizeof(T));
                args.mul_shift = shift;
                args.rows = 1;
                args.out_stride = v.n * static_cast<int>(sizeof(T));
                args.bcast = v.bcast;
                args.in_dtype = dt;
                args.out_dtype = dt;

                base::elemwise_kernel_fn_t fn = base::mul_select_kernel(args);
                TEST_ASSERT_NOT_NULL(fn);
                fn(&args);

                for (int i = 0; i < v.n; ++i) {
                    const T a = in0_buf[v.offset + i];
                    const T b = (v.bcast == base::ElemwiseBcast::_N1) ? in1_buf[v.offset] : in1_buf[v.offset + i];
                    const T exp = elemwise_ref_mul<T>(a, b, shift);
                    TEST_ASSERT_EQUAL_INT(exp, out_buf[v.offset + i]);
                }
            }
        }
    };

    run_direct_pie(int8_t{}, DATA_TYPE_INT8);
    run_direct_pie(int16_t{}, DATA_TYPE_INT16);
#endif
}

__attribute__((noinline)) void verify_elemwise_mul()
{
    verify_elemwise_mul_tie_exact();
    verify_elemwise_mul_extreme_shifts();
    for (int mul_shift : {4, 0, -2, -5}) {
        verify_elemwise_mul_int(mul_shift);
    }
    // FLOAT 2D broadcast ([9, 7] * [1, 7]): out_stride=28, step0=4 -> Strategy B split (4 + 5 rows).
    {
        constexpr int rows = 9;
        constexpr int cols = 7;
        TensorBase a({rows, cols}, nullptr, 0, DATA_TYPE_FLOAT);
        TensorBase b({1, cols}, nullptr, 0, DATA_TYPE_FLOAT);
        TensorBase out_sc({rows, cols}, nullptr, 0, DATA_TYPE_FLOAT);
        TensorBase out_mc({rows, cols}, nullptr, 0, DATA_TYPE_FLOAT);
        for (int i = 0; i < rows * cols; ++i) {
            a.get_element_ptr<float>()[i] = static_cast<float>((i % 19) - 9) * 0.25f;
        }
        for (int col = 0; col < cols; ++col) {
            b.get_element_ptr<float>()[col] = static_cast<float>(col - 3) * 0.5f;
        }
        module::Mul mul_op("mul_f32", MODULE_NON_INPLACE, QUANT_TYPE_FLOAT32);
        mul_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
        mul_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int r = 0; r < rows; ++r) {
            for (int col = 0; col < cols; ++col) {
                float exp = a.get_element_ptr<float>()[r * cols + col] * b.get_element_ptr<float>()[col];
                TEST_ASSERT_FLOAT_WITHIN(1e-5f, exp, out_sc.get_element_ptr<float>()[r * cols + col]);
                TEST_ASSERT_EQUAL_FLOAT(out_sc.get_element_ptr<float>()[r * cols + col],
                                        out_mc.get_element_ptr<float>()[r * cols + col]);
            }
        }
    }
}

__attribute__((noinline)) void verify_elemwise_div()
{
    // INT8 1D scalar LUT path ([1, 45] / [1, 1]): Strategy A split (16 + 29) sharing read-only 256B LUT.
    {
        constexpr int n = 45;
        module::Div div_op("div", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        TensorBase a({1, n}, nullptr, -2, DATA_TYPE_INT8);
        TensorBase b({1, 1}, nullptr, -2, DATA_TYPE_INT8);
        TensorBase out_sc({1, n}, nullptr, -2, DATA_TYPE_INT8);
        TensorBase out_mc({1, n}, nullptr, -2, DATA_TYPE_INT8);
        for (int i = 0; i < n; ++i) {
            a.get_element_ptr<int8_t>()[i] = static_cast<int8_t>((i * 5) % 120 - 60);
        }
        b.get_element_ptr<int8_t>()[0] = 4; // 4 * 2^-2 == 1.0 -> exact identity
        div_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
        div_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int i = 0; i < n; ++i) {
            TEST_ASSERT_EQUAL_INT8(a.get_element_ptr<int8_t>()[i], out_sc.get_element_ptr<int8_t>()[i]);
            TEST_ASSERT_EQUAL_INT8(a.get_element_ptr<int8_t>()[i], out_mc.get_element_ptr<int8_t>()[i]);
        }

        b.get_element_ptr<int8_t>()[0] = 0; // divide-by-zero LUT invalidation & saturation
        div_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
        div_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int i = 0; i < n; ++i) {
            int8_t x = a.get_element_ptr<int8_t>()[i];
            int8_t exp = (x == 0) ? 0 : ((x > 0) ? 127 : -128);
            TEST_ASSERT_EQUAL_INT8(exp, out_sc.get_element_ptr<int8_t>()[i]);
            TEST_ASSERT_EQUAL_INT8(exp, out_mc.get_element_ptr<int8_t>()[i]);
        }
    }
    // INT8 2D non-LUT path ([33, 19] / [33, 1]): out_stride=19, step0=16 -> Strategy B split (16 + 17 rows).
    {
        constexpr int rows = 33;
        constexpr int cols = 19;
        module::Div div_op("div2d", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        TensorBase a({rows, cols}, nullptr, -2, DATA_TYPE_INT8);
        TensorBase b({rows, 1}, nullptr, -2, DATA_TYPE_INT8);
        TensorBase out_sc({rows, cols}, nullptr, -2, DATA_TYPE_INT8);
        TensorBase out_mc({rows, cols}, nullptr, -2, DATA_TYPE_INT8);
        for (int i = 0; i < rows * cols; ++i) {
            a.get_element_ptr<int8_t>()[i] = static_cast<int8_t>((i * 7) % 120 - 60);
        }
        for (int r = 0; r < rows; ++r) {
            b.get_element_ptr<int8_t>()[r] = (r % 2 == 0) ? 4 : -4; // ±1.0 in Q-2
        }
        div_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
        div_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int r = 0; r < rows; ++r) {
            const int sign = (r % 2 == 0) ? 1 : -1;
            for (int col = 0; col < cols; ++col) {
                int8_t exp = static_cast<int8_t>(a.get_element_ptr<int8_t>()[r * cols + col] * sign);
                TEST_ASSERT_EQUAL_INT8(exp, out_sc.get_element_ptr<int8_t>()[r * cols + col]);
                TEST_ASSERT_EQUAL_INT8(exp, out_mc.get_element_ptr<int8_t>()[r * cols + col]);
            }
        }
    }
    // Float32 Div hand-calculated literals with non-unit divisors (_NN, _N1, _1N).
    {
        static constexpr float kA[6] = {6.0f, -9.0f, 7.5f, -3.5f, 0.0f, 1.0f};
        static constexpr float kB[6] = {2.0f, 3.0f, -2.5f, -0.5f, 4.0f, 0.25f};
        static constexpr float kExpectNN[6] = {3.0f, -3.0f, -3.0f, 7.0f, 0.0f, 4.0f};
        static constexpr float kScalarB[1] = {2.0f};
        static constexpr float kExpectN1[6] = {3.0f, -4.5f, 3.75f, -1.75f, 0.0f, 0.5f};
        static constexpr float kScalarA[1] = {6.0f};
        static constexpr float kExpect1N[6] = {3.0f, 2.0f, -2.4f, -12.0f, 1.5f, 24.0f};

        module::Div div_f32("div_f32_lit", MODULE_NON_INPLACE, QUANT_TYPE_FLOAT32);
        TensorBase a({6}, const_cast<float *>(kA), 0, DATA_TYPE_FLOAT, false);
        TensorBase b({6}, const_cast<float *>(kB), 0, DATA_TYPE_FLOAT, false);
        TensorBase sb({1}, const_cast<float *>(kScalarB), 0, DATA_TYPE_FLOAT, false);
        TensorBase sa({1}, const_cast<float *>(kScalarA), 0, DATA_TYPE_FLOAT, false);
        TensorBase out({6}, nullptr, 0, DATA_TYPE_FLOAT);

        div_f32.run({&a, &b}, {&out}, RUNTIME_MODE_SINGLE_CORE);
        for (int i = 0; i < 6; ++i) {
            TEST_ASSERT_FLOAT_WITHIN(1e-5f, kExpectNN[i], out.get_element_ptr<float>()[i]);
        }
        div_f32.run({&a, &sb}, {&out}, RUNTIME_MODE_SINGLE_CORE);
        for (int i = 0; i < 6; ++i) {
            TEST_ASSERT_FLOAT_WITHIN(1e-5f, kExpectN1[i], out.get_element_ptr<float>()[i]);
        }
        div_f32.run({&sa, &b}, {&out}, RUNTIME_MODE_SINGLE_CORE);
        for (int i = 0; i < 6; ++i) {
            TEST_ASSERT_FLOAT_WITHIN(1e-5f, kExpect1N[i], out.get_element_ptr<float>()[i]);
        }
    }
}

__attribute__((noinline)) void verify_elemwise_pow_mod()
{
    // 1D ([1, 37]): Strategy A split (16 + 21).
    {
        constexpr int n = 37;
        TensorBase a({1, n}, nullptr, 0, DATA_TYPE_FLOAT);
        TensorBase b({1, n}, nullptr, 0, DATA_TYPE_FLOAT);
        TensorBase out_sc({1, n}, nullptr, 0, DATA_TYPE_FLOAT);
        TensorBase out_mc({1, n}, nullptr, 0, DATA_TYPE_FLOAT);
        for (int i = 0; i < n; ++i) {
            a.get_element_ptr<float>()[i] = 1.0f + static_cast<float>(i % 9) * 0.75f;
            b.get_element_ptr<float>()[i] = 0.5f + static_cast<float>((i * 3) % 5) * 0.5f;
        }

        module::Pow pow_op("pow", MODULE_NON_INPLACE, QUANT_TYPE_FLOAT32);
        pow_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
        pow_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int i = 0; i < n; ++i) {
            float exp = std::pow(a.get_element_ptr<float>()[i], b.get_element_ptr<float>()[i]);
            TEST_ASSERT_FLOAT_WITHIN(1e-4f, exp, out_sc.get_element_ptr<float>()[i]);
            TEST_ASSERT_EQUAL_FLOAT(out_sc.get_element_ptr<float>()[i], out_mc.get_element_ptr<float>()[i]);
        }

        module::Mod mod_op("mod", MODULE_NON_INPLACE, QUANT_TYPE_FLOAT32);
        mod_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
        mod_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int i = 0; i < n; ++i) {
            float exp = std::fmod(a.get_element_ptr<float>()[i], b.get_element_ptr<float>()[i]);
            TEST_ASSERT_FLOAT_WITHIN(1e-4f, exp, out_sc.get_element_ptr<float>()[i]);
            TEST_ASSERT_EQUAL_FLOAT(out_sc.get_element_ptr<float>()[i], out_mc.get_element_ptr<float>()[i]);
        }
    }
    // 2D broadcast ([9, 7] op [9, 1]): out_stride=28, step0=4 -> Strategy B split (4 + 5 rows).
    {
        constexpr int rows = 9;
        constexpr int cols = 7;
        TensorBase a({rows, cols}, nullptr, 0, DATA_TYPE_FLOAT);
        TensorBase b({rows, 1}, nullptr, 0, DATA_TYPE_FLOAT);
        TensorBase out_sc({rows, cols}, nullptr, 0, DATA_TYPE_FLOAT);
        TensorBase out_mc({rows, cols}, nullptr, 0, DATA_TYPE_FLOAT);
        for (int i = 0; i < rows * cols; ++i) {
            a.get_element_ptr<float>()[i] = 1.5f + static_cast<float>(i % 11) * 0.5f;
        }
        for (int r = 0; r < rows; ++r) {
            b.get_element_ptr<float>()[r] = 1.0f + static_cast<float>(r % 4) * 0.5f;
        }

        module::Pow pow_op("pow2d", MODULE_NON_INPLACE, QUANT_TYPE_FLOAT32);
        pow_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
        pow_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int r = 0; r < rows; ++r) {
            for (int col = 0; col < cols; ++col) {
                float exp = std::pow(a.get_element_ptr<float>()[r * cols + col], b.get_element_ptr<float>()[r]);
                TEST_ASSERT_FLOAT_WITHIN(1e-4f, exp, out_sc.get_element_ptr<float>()[r * cols + col]);
                TEST_ASSERT_EQUAL_FLOAT(out_sc.get_element_ptr<float>()[r * cols + col],
                                        out_mc.get_element_ptr<float>()[r * cols + col]);
            }
        }

        module::Mod mod_op("mod2d", MODULE_NON_INPLACE, QUANT_TYPE_FLOAT32);
        mod_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
        mod_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int r = 0; r < rows; ++r) {
            for (int col = 0; col < cols; ++col) {
                float exp = std::fmod(a.get_element_ptr<float>()[r * cols + col], b.get_element_ptr<float>()[r]);
                TEST_ASSERT_FLOAT_WITHIN(1e-4f, exp, out_sc.get_element_ptr<float>()[r * cols + col]);
                TEST_ASSERT_EQUAL_FLOAT(out_sc.get_element_ptr<float>()[r * cols + col],
                                        out_mc.get_element_ptr<float>()[r * cols + col]);
            }
        }
    }
    // Hand-calculated quantized Pow/Mod literal expectations (INT8 & INT16, MODULE_NON_INPLACE).
    {
        static constexpr int8_t kTie05_s8 =
#if CONFIG_ROUND_HALF_EVEN_ENABLED
            0;
#else
            1;
#endif
        static constexpr int8_t kNegTie15_s8 =
#if CONFIG_ROUND_HALF_EVEN_ENABLED
            -2;
#else
            -1;
#endif
        // INT8 Pow: in0_exp=-2 (*0.25), in1_exp=-1 (*0.5), out_exp=-3 (*8)
        {
            static constexpr int8_t kA[8] = {8, 16, 8, 8, 16, -8, -16, 2};
            static constexpr int8_t kB[8] = {4, 1, -2, 6, 6, 6, 6, 8};
            static constexpr int8_t kExp[8] = {32, 16, 4, 64, 127, -64, -128, kTie05_s8};
            TensorBase a({8}, const_cast<int8_t *>(kA), -2, DATA_TYPE_INT8, false);
            TensorBase b({8}, const_cast<int8_t *>(kB), -1, DATA_TYPE_INT8, false);
            TensorBase out({8}, nullptr, -3, DATA_TYPE_INT8);
            module::Pow op("pow_lit_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
            op.run({&a, &b}, {&out}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < 8; ++i) {
                TEST_ASSERT_EQUAL_INT8(kExp[i], out.get_element_ptr<int8_t>()[i]);
            }
        }
        // INT16 Pow: in0_exp=-4 (*1/16), in1_exp=-2 (*1/4), out_exp=-6 (*64)
        {
            static constexpr int16_t kA[6] = {32, 64, 32, 256, -256, 8};
            static constexpr int16_t kB[6] = {12, 2, -8, 12, 12, 28};
            static constexpr int16_t kExp[6] = {512, 128, 16, 32767, -32768, static_cast<int16_t>(kTie05_s8)};
            TensorBase a({6}, const_cast<int16_t *>(kA), -4, DATA_TYPE_INT16, false);
            TensorBase b({6}, const_cast<int16_t *>(kB), -2, DATA_TYPE_INT16, false);
            TensorBase out({6}, nullptr, -6, DATA_TYPE_INT16);
            module::Pow op("pow_lit_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
            op.run({&a, &b}, {&out}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < 6; ++i) {
                TEST_ASSERT_EQUAL_INT16(kExp[i], out.get_element_ptr<int16_t>()[i]);
            }
        }
        // INT8 Mod: signs/ties (in0_exp=-4, in1_exp=-2, out_exp=-3) & saturation (in0_exp=-1, in1_exp=0, out_exp=-3)
        {
            static constexpr int8_t kA[6] = {15, 5, -11, 14, -14, 12};
            static constexpr int8_t kB[6] = {3, 1, 2, -3, -3, 3};
            static constexpr int8_t kExp[6] = {2, kTie05_s8, kNegTie15_s8, 1, -1, 0};
            TensorBase a({6}, const_cast<int8_t *>(kA), -4, DATA_TYPE_INT8, false);
            TensorBase b({6}, const_cast<int8_t *>(kB), -2, DATA_TYPE_INT8, false);
            TensorBase out({6}, nullptr, -3, DATA_TYPE_INT8);
            module::Mod op("mod_lit_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
            op.run({&a, &b}, {&out}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < 6; ++i) {
                TEST_ASSERT_EQUAL_INT8(kExp[i], out.get_element_ptr<int8_t>()[i]);
            }

            static constexpr int8_t kASat[2] = {100, -100};
            static constexpr int8_t kBSat[2] = {60, 60};
            static constexpr int8_t kExpSat[2] = {127, -128};
            TensorBase a_sat({2}, const_cast<int8_t *>(kASat), -1, DATA_TYPE_INT8, false);
            TensorBase b_sat({2}, const_cast<int8_t *>(kBSat), 0, DATA_TYPE_INT8, false);
            TensorBase out_sat({2}, nullptr, -3, DATA_TYPE_INT8);
            op.run({&a_sat, &b_sat}, {&out_sat}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < 2; ++i) {
                TEST_ASSERT_EQUAL_INT8(kExpSat[i], out_sat.get_element_ptr<int8_t>()[i]);
            }
        }
        // INT16 Mod: signs/ties (in0_exp=-4, in1_exp=-2, out_exp=-3) & saturation (out_exp=-5)
        {
            static constexpr int16_t kA[6] = {15, 5, -11, 14, -14, 30000};
            static constexpr int16_t kB[6] = {3, 1, 2, -3, -3, 8000};
            static constexpr int16_t kExp[6] = {
                2, static_cast<int16_t>(kTie05_s8), static_cast<int16_t>(kNegTie15_s8), 1, -1, 15000};
            TensorBase a({6}, const_cast<int16_t *>(kA), -4, DATA_TYPE_INT16, false);
            TensorBase b({6}, const_cast<int16_t *>(kB), -2, DATA_TYPE_INT16, false);
            TensorBase out({6}, nullptr, -3, DATA_TYPE_INT16);
            module::Mod op("mod_lit_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
            op.run({&a, &b}, {&out}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < 6; ++i) {
                TEST_ASSERT_EQUAL_INT16(kExp[i], out.get_element_ptr<int16_t>()[i]);
            }

            static constexpr int16_t kASat[2] = {30000, -30000};
            static constexpr int16_t kBSat[2] = {16000, 16000};
            static constexpr int16_t kExpSat[2] = {32767, -32768};
            TensorBase a_sat({2}, const_cast<int16_t *>(kASat), -4, DATA_TYPE_INT16, false);
            TensorBase b_sat({2}, const_cast<int16_t *>(kBSat), -2, DATA_TYPE_INT16, false);
            TensorBase out_sat({2}, nullptr, -5, DATA_TYPE_INT16);
            op.run({&a_sat, &b_sat}, {&out_sat}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < 2; ++i) {
                TEST_ASSERT_EQUAL_INT16(kExpSat[i], out_sat.get_element_ptr<int16_t>()[i]);
            }
        }
    }
}

template <typename T>
__attribute__((noinline)) void verify_elemwise_compare_2d(dtype_t dt, quant_type_t qt)
{
    // [33, 19] vs [33, 1] -> BOOL [33, 19]: out_bytes=1, out_stride=19, step0=16 -> Strategy B split (16 + 17 rows).
    // Also exercises in_bytes != out_bytes (INT16: 2->1, FLOAT: 4->1).
    constexpr int rows = 33;
    constexpr int cols = 19;
    TensorBase a({rows, cols}, nullptr, -4, dt);
    TensorBase b({rows, 1}, nullptr, -4, dt);
    TensorBase out_sc({rows, cols}, nullptr, 0, DATA_TYPE_BOOL);
    TensorBase out_mc({rows, cols}, nullptr, 0, DATA_TYPE_BOOL);
    for (int i = 0; i < rows * cols; ++i) {
        a.get_element_ptr<T>()[i] = elemwise_make_val<T>(i * 7 + 3);
    }
    for (int r = 0; r < rows; ++r) {
        b.get_element_ptr<T>()[r] = a.get_element_ptr<T>()[r * cols + (r % cols)];
    }

    module::Equal eq_op("eq", MODULE_NON_INPLACE, qt);
    module::Greater gt_op("gt", MODULE_NON_INPLACE, qt);
    module::GreaterOrEqual ge_op("ge", MODULE_NON_INPLACE, qt);
    module::Less lt_op("lt", MODULE_NON_INPLACE, qt);
    module::LessOrEqual le_op("le", MODULE_NON_INPLACE, qt);

    auto check = [&](module::Module &op, auto pred) {
        op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
        op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                uint8_t exp = pred(a.get_element_ptr<T>()[r * cols + c], b.get_element_ptr<T>()[r]) ? 1 : 0;
                TEST_ASSERT_EQUAL_UINT8(exp, out_sc.get_element_ptr<uint8_t>()[r * cols + c]);
                TEST_ASSERT_EQUAL_UINT8(exp, out_mc.get_element_ptr<uint8_t>()[r * cols + c]);
            }
        }
    };

    check(eq_op, [](T x, T y) { return x == y; });
    check(gt_op, [](T x, T y) { return x > y; });
    check(ge_op, [](T x, T y) { return x >= y; });
    check(lt_op, [](T x, T y) { return x < y; });
    check(le_op, [](T x, T y) { return x <= y; });
}

template <typename T>
__attribute__((noinline)) void verify_elemwise_compare_1d(dtype_t dt, quant_type_t qt)
{
    // [1, 37] vs [1, 37] -> BOOL [1, 37]: Strategy A split (16 + 21) verifying d0_0*in_bytes vs d0_0*out_bytes.
    constexpr int n = 37;
    TensorBase a({1, n}, nullptr, -4, dt);
    TensorBase b({1, n}, nullptr, -4, dt);
    TensorBase out_sc({1, n}, nullptr, 0, DATA_TYPE_BOOL);
    TensorBase out_mc({1, n}, nullptr, 0, DATA_TYPE_BOOL);
    for (int i = 0; i < n; ++i) {
        a.get_element_ptr<T>()[i] = elemwise_make_val<T>(i * 11 + 5);
        b.get_element_ptr<T>()[i] = (i % 5 == 0) ? a.get_element_ptr<T>()[i] : elemwise_make_val<T>(i * 13 + 2);
    }

    module::Equal eq_op("eq1d", MODULE_NON_INPLACE, qt);
    module::Less lt_op("lt1d", MODULE_NON_INPLACE, qt);
    eq_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
    eq_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
    for (int i = 0; i < n; ++i) {
        uint8_t exp = (a.get_element_ptr<T>()[i] == b.get_element_ptr<T>()[i]) ? 1 : 0;
        TEST_ASSERT_EQUAL_UINT8(exp, out_sc.get_element_ptr<uint8_t>()[i]);
        TEST_ASSERT_EQUAL_UINT8(exp, out_mc.get_element_ptr<uint8_t>()[i]);
    }
    lt_op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
    lt_op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
    for (int i = 0; i < n; ++i) {
        uint8_t exp = (a.get_element_ptr<T>()[i] < b.get_element_ptr<T>()[i]) ? 1 : 0;
        TEST_ASSERT_EQUAL_UINT8(exp, out_sc.get_element_ptr<uint8_t>()[i]);
        TEST_ASSERT_EQUAL_UINT8(exp, out_mc.get_element_ptr<uint8_t>()[i]);
    }
}

__attribute__((noinline)) void verify_elemwise_logical()
{
    module::And and_op("and", MODULE_NON_INPLACE, QUANT_TYPE_NONE);
    module::Or or_op("or", MODULE_NON_INPLACE, QUANT_TYPE_NONE);
    module::Xor xor_op("xor", MODULE_NON_INPLACE, QUANT_TYPE_NONE);

    // 1D ([1, 45]): Strategy A split (16 + 29).
    {
        constexpr int n = 45;
        TensorBase a({1, n}, nullptr, 0, DATA_TYPE_BOOL);
        TensorBase b({1, n}, nullptr, 0, DATA_TYPE_BOOL);
        TensorBase out_sc({1, n}, nullptr, 0, DATA_TYPE_BOOL);
        TensorBase out_mc({1, n}, nullptr, 0, DATA_TYPE_BOOL);
        for (int i = 0; i < n; ++i) {
            a.get_element_ptr<uint8_t>()[i] = static_cast<uint8_t>(i & 1);
            b.get_element_ptr<uint8_t>()[i] = static_cast<uint8_t>((i >> 1) & 1);
        }
        auto check1d = [&](module::Module &op, auto fn) {
            op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
            op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
            for (int i = 0; i < n; ++i) {
                uint8_t exp = fn(a.get_element_ptr<uint8_t>()[i], b.get_element_ptr<uint8_t>()[i]);
                TEST_ASSERT_EQUAL_UINT8(exp, out_sc.get_element_ptr<uint8_t>()[i]);
                TEST_ASSERT_EQUAL_UINT8(exp, out_mc.get_element_ptr<uint8_t>()[i]);
            }
        };
        check1d(and_op, [](uint8_t x, uint8_t y) -> uint8_t { return x & y; });
        check1d(or_op, [](uint8_t x, uint8_t y) -> uint8_t { return x | y; });
        check1d(xor_op, [](uint8_t x, uint8_t y) -> uint8_t { return x ^ y; });
    }
    // 2D broadcast ([33, 19] op [33, 1]): out_stride=19, step0=16 -> Strategy B split (16 + 17 rows).
    {
        constexpr int rows = 33;
        constexpr int cols = 19;
        TensorBase a({rows, cols}, nullptr, 0, DATA_TYPE_BOOL);
        TensorBase b({rows, 1}, nullptr, 0, DATA_TYPE_BOOL);
        TensorBase out_sc({rows, cols}, nullptr, 0, DATA_TYPE_BOOL);
        TensorBase out_mc({rows, cols}, nullptr, 0, DATA_TYPE_BOOL);
        for (int i = 0; i < rows * cols; ++i) {
            a.get_element_ptr<uint8_t>()[i] = static_cast<uint8_t>((i + (i / cols)) & 1);
        }
        for (int r = 0; r < rows; ++r) {
            b.get_element_ptr<uint8_t>()[r] = static_cast<uint8_t>(r & 1);
        }
        auto check2d = [&](module::Module &op, auto fn) {
            op.run({&a, &b}, {&out_sc}, RUNTIME_MODE_SINGLE_CORE);
            op.run({&a, &b}, {&out_mc}, RUNTIME_MODE_MULTI_CORE);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    uint8_t exp = fn(a.get_element_ptr<uint8_t>()[r * cols + c], b.get_element_ptr<uint8_t>()[r]);
                    TEST_ASSERT_EQUAL_UINT8(exp, out_sc.get_element_ptr<uint8_t>()[r * cols + c]);
                    TEST_ASSERT_EQUAL_UINT8(exp, out_mc.get_element_ptr<uint8_t>()[r * cols + c]);
                }
            }
        };
        check2d(and_op, [](uint8_t x, uint8_t y) -> uint8_t { return x & y; });
        check2d(or_op, [](uint8_t x, uint8_t y) -> uint8_t { return x | y; });
        check2d(xor_op, [](uint8_t x, uint8_t y) -> uint8_t { return x ^ y; });
    }
}

__attribute__((noinline)) void verify_elemwise_compare_logical()
{
    verify_elemwise_compare_2d<int8_t>(DATA_TYPE_INT8, QUANT_TYPE_SYMM_8BIT);
    verify_elemwise_compare_2d<int16_t>(DATA_TYPE_INT16, QUANT_TYPE_SYMM_16BIT);
    verify_elemwise_compare_2d<float>(DATA_TYPE_FLOAT, QUANT_TYPE_FLOAT32);
    verify_elemwise_compare_1d<int16_t>(DATA_TYPE_INT16, QUANT_TYPE_SYMM_16BIT);
    verify_elemwise_compare_1d<float>(DATA_TYPE_FLOAT, QUANT_TYPE_FLOAT32);
    verify_elemwise_logical();
}

__attribute__((noinline)) void verify_elemwise_negative_dtype_guards()
{
    // Null FbsModel must be rejected by Elementwise::deserialize (E-01).
    TEST_ASSERT_NULL(module::Add::deserialize(nullptr, "add"));
    TEST_ASSERT_NULL(module::Equal::deserialize(nullptr, "equal"));
    TEST_ASSERT_NULL(module::And::deserialize(nullptr, "and"));
    TEST_ASSERT_NULL(module::Min::deserialize(nullptr, "min"));
    TEST_ASSERT_NULL(module::Max::deserialize(nullptr, "max"));

    // Runtime dtype guard: Logical ops reject non-BOOL inputs; Compare ops reject non-BOOL output.
    constexpr int n = 8;
    TensorBase a_s8({1, n}, nullptr, -4, DATA_TYPE_INT8);
    TensorBase b_s8({1, n}, nullptr, -4, DATA_TYPE_INT8);
    TensorBase out_s8({1, n}, nullptr, -4, DATA_TYPE_INT8);
    std::memset(a_s8.get_element_ptr<int8_t>(), 1, n);
    std::memset(b_s8.get_element_ptr<int8_t>(), 1, n);
    std::memset(out_s8.get_element_ptr<int8_t>(), 0x5A, n);

    {
        module::And and_op("and_bad", MODULE_NON_INPLACE, QUANT_TYPE_NONE);
        and_op.run({&a_s8, &b_s8}, {&out_s8}, RUNTIME_MODE_SINGLE_CORE);
    }
    for (int i = 0; i < n; ++i) {
        TEST_ASSERT_EQUAL_INT8(0x5A, out_s8.get_element_ptr<int8_t>()[i]);
    }

    {
        module::Equal eq_op("eq_bad", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        eq_op.run({&a_s8, &b_s8}, {&out_s8}, RUNTIME_MODE_SINGLE_CORE);
    }
    for (int i = 0; i < n; ++i) {
        TEST_ASSERT_EQUAL_INT8(0x5A, out_s8.get_element_ptr<int8_t>()[i]);
    }
}

// Quantized Min/Max exponent guard (E-08): mismatched input/output exponents must not write output.
template <typename OpModule>
__attribute__((noinline)) void verify_minmax_exp_guard_typed(const char *name, dtype_t dt, quant_type_t qt)
{
    constexpr int n = 8;
    TensorBase a({1, n}, nullptr, -4, dt);
    TensorBase b({1, n}, nullptr, -5, dt);
    TensorBase c({1, n}, nullptr, -5, dt);
    TensorBase out({1, n}, nullptr, -4, dt);
    const size_t bytes = out.get_bytes();
    std::memset(a.get_element_ptr(), 1, bytes);
    std::memset(b.get_element_ptr(), 2, bytes);
    std::memset(c.get_element_ptr(), 3, bytes);
    std::memset(out.get_element_ptr(), 0x5A, bytes);

    OpModule op(name, MODULE_NON_INPLACE, qt);
    // 2-input: in0(-4) != in1(-5)
    op.run({&a, &b}, {&out}, RUNTIME_MODE_SINGLE_CORE);
    // 2-input: in0(-4) == in1(-4) != out(-6)
    b.exponent = -4;
    out.exponent = -6;
    op.run({&a, &b}, {&out}, RUNTIME_MODE_SINGLE_CORE);
    // 1-input: in0(-4) != out(-6)
    op.run({&a}, {&out}, RUNTIME_MODE_SINGLE_CORE);
    // 3-input: 3rd input(-5) mismatches -> atomic rejection before touching out(-4)
    out.exponent = -4;
    op.run({&a, &b, &c}, {&out}, RUNTIME_MODE_SINGLE_CORE);

    for (size_t i = 0; i < bytes; ++i) {
        TEST_ASSERT_EQUAL_UINT8(0x5A, static_cast<const uint8_t *>(out.get_element_ptr())[i]);
    }
}

__attribute__((noinline)) void verify_elemwise_negative_guards()
{
    verify_elemwise_negative_dtype_guards();
    verify_minmax_exp_guard_typed<module::Min>("min_exp", DATA_TYPE_INT8, QUANT_TYPE_SYMM_8BIT);
    verify_minmax_exp_guard_typed<module::Max>("max_exp", DATA_TYPE_INT8, QUANT_TYPE_SYMM_8BIT);
    verify_minmax_exp_guard_typed<module::Min>("min_exp", DATA_TYPE_INT16, QUANT_TYPE_SYMM_16BIT);
    verify_minmax_exp_guard_typed<module::Max>("max_exp", DATA_TYPE_INT16, QUANT_TYPE_SYMM_16BIT);
}

// Verify TensorBase::transpose supports DATA_TYPE_BOOL (required by mixed-layout And/Or/Xor).
__attribute__((noinline)) void verify_bool_transpose_and_logical()
{
    constexpr int C = 2, H = 3, W = 4;
    TensorBase in({1, C, H, W}, nullptr, 0, DATA_TYPE_BOOL);
    TensorBase transposed({1, H, W, C}, nullptr, 0, DATA_TYPE_BOOL);
    TensorBase mask({1, H, W, C}, nullptr, 0, DATA_TYPE_BOOL);
    TensorBase out({1, H, W, C}, nullptr, 0, DATA_TYPE_BOOL);

    auto *in_p = static_cast<uint8_t *>(in.get_element_ptr());
    auto *tr_p = static_cast<uint8_t *>(transposed.get_element_ptr());
    auto *mk_p = static_cast<uint8_t *>(mask.get_element_ptr());
    auto *out_p = static_cast<uint8_t *>(out.get_element_ptr());

    for (int c = 0; c < C; ++c) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                in_p[(c * H + h) * W + w] = static_cast<uint8_t>(((c * 7 + h * 3 + w) & 1) != 0);
            }
        }
    }
    std::memset(tr_p, 0x5A, transposed.get_bytes());

    transposed.transpose(&in, {0, 2, 3, 1});
    TEST_ASSERT_EQUAL_INT(4, transposed.shape.size());
    TEST_ASSERT_EQUAL_INT(1, transposed.shape[0]);
    TEST_ASSERT_EQUAL_INT(H, transposed.shape[1]);
    TEST_ASSERT_EQUAL_INT(W, transposed.shape[2]);
    TEST_ASSERT_EQUAL_INT(C, transposed.shape[3]);

    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            for (int c = 0; c < C; ++c) {
                const uint8_t expected = in_p[(c * H + h) * W + w];
                const int nhwc_idx = (h * W + w) * C + c;
                TEST_ASSERT_EQUAL_UINT8(expected, tr_p[nhwc_idx]);
                mk_p[nhwc_idx] = static_cast<uint8_t>(((h + w + c) % 3) == 0);
            }
        }
    }

    module::Or op_or("or_after_bool_transpose", MODULE_NON_INPLACE, QUANT_TYPE_FLOAT32);
    op_or.run({&transposed, &mask}, {&out}, RUNTIME_MODE_SINGLE_CORE);
    for (int i = 0; i < C * H * W; ++i) {
        TEST_ASSERT_EQUAL_UINT8((tr_p[i] || mk_p[i]) ? 1 : 0, out_p[i]);
    }
}

template <typename OpModule, typename InT, typename OutT = InT>
__attribute__((noinline)) void verify_binary_inplace_pair(const char *name,
                                                          dtype_t in_dt,
                                                          dtype_t out_dt,
                                                          quant_type_t qt,
                                                          int in_exp,
                                                          int out_exp,
                                                          const std::vector<int> &shape_a,
                                                          const std::vector<int> &shape_b,
                                                          const std::vector<int> &shape_out,
                                                          bool alias_in1,
                                                          InT (*fill_a)(int),
                                                          InT (*fill_b)(int))
{
    TensorBase a(shape_a, nullptr, in_exp, in_dt);
    TensorBase b(shape_b, nullptr, in_exp, in_dt);
    TensorBase ref_out(shape_out, nullptr, out_exp, out_dt);

    const int n_a = a.get_size();
    const int n_b = b.get_size();
    std::vector<InT> a_orig(static_cast<size_t>(n_a));
    std::vector<InT> b_orig(static_cast<size_t>(n_b));
    for (int i = 0; i < n_a; ++i) {
        a_orig[static_cast<size_t>(i)] = fill_a(i);
        a.get_element_ptr<InT>()[i] = a_orig[static_cast<size_t>(i)];
    }
    for (int i = 0; i < n_b; ++i) {
        b_orig[static_cast<size_t>(i)] = fill_b(i);
        b.get_element_ptr<InT>()[i] = b_orig[static_cast<size_t>(i)];
    }

    OpModule op(name, MODULE_INPLACE_CHANGED_BUFFER, qt);
    op.run({&a, &b}, {&ref_out}, RUNTIME_MODE_SINGLE_CORE);

    TensorBase &aliased = alias_in1 ? b : a;
    const std::vector<InT> &orig = alias_in1 ? b_orig : a_orig;
    TensorBase out_alias(shape_out, aliased.get_element_ptr(), out_exp, out_dt, false);

    // Single-core in-place
    std::memcpy(aliased.get_element_ptr(), orig.data(), orig.size() * sizeof(InT));
    op.run({&a, &b}, {&out_alias}, RUNTIME_MODE_SINGLE_CORE);
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(ref_out.get_element_ptr(), out_alias.get_element_ptr(), ref_out.get_bytes(), name);

    // Multi-core in-place
    std::memcpy(aliased.get_element_ptr(), orig.data(), orig.size() * sizeof(InT));
    op.run({&a, &b}, {&out_alias}, RUNTIME_MODE_MULTI_CORE);
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(ref_out.get_element_ptr(), out_alias.get_element_ptr(), ref_out.get_bytes(), name);
}

__attribute__((noinline)) void verify_elemwise_binary_inplace()
{
    auto fill_s8_a = [](int i) -> int8_t { return static_cast<int8_t>((i * 19) % 120 - 60); };
    auto fill_s8_b = [](int i) -> int8_t { return static_cast<int8_t>((i * 29) % 120 - 60); };
    auto fill_s8_nz = [](int i) -> int8_t {
        static constexpr int8_t kVals[6] = {4, -4, 8, -8, 12, -12};
        return kVals[i % 6];
    };
    auto fill_s8_pos_base = [](int i) -> int8_t { return static_cast<int8_t>(4 + (i % 6) * 4); };
    auto fill_s8_pos_exp = [](int i) -> int8_t { return static_cast<int8_t>(2 + (i % 4) * 2); };

    auto fill_s16_a = [](int i) -> int16_t { return static_cast<int16_t>((i * 257) % 4000 - 2000); };
    auto fill_s16_b = [](int i) -> int16_t { return static_cast<int16_t>((i * 193) % 1400 - 700); };

    auto fill_f32_a = [](int i) -> float { return static_cast<float>((i * 13) % 29 - 14) * 0.25f; };
    auto fill_f32_b = [](int i) -> float { return static_cast<float>((i * 7) % 17 - 8) * 0.25f; };
    auto fill_f32_nz = [](int i) -> float {
        static constexpr float kVals[6] = {0.75f, -1.25f, 1.5f, -2.0f, 2.5f, -0.5f};
        return kVals[i % 6];
    };
    auto fill_f32_pos_base = [](int i) -> float { return 1.0f + static_cast<float>(i % 7) * 0.5f; };
    auto fill_f32_pos_exp = [](int i) -> float { return 0.5f + static_cast<float>(i % 4) * 0.5f; };

    auto fill_bool_a = [](int i) -> uint8_t { return static_cast<uint8_t>((i * 3 + 1) & 1); };
    auto fill_bool_b = [](int i) -> uint8_t { return static_cast<uint8_t>((i >> 1) & 1); };

    // 1D {45} (Strategy A dual-core split) & 2D {rows, 19} broadcast (Strategy B dual-core split).
    const std::vector<int> s1d = {45};
    const std::vector<int> s2d_s8 = {33, 19};
    const std::vector<int> s2d_s8_col = {33, 1};
    const std::vector<int> s2d_wide = {9, 19};
    const std::vector<int> s2d_wide_col = {9, 1};

    // Add: out == in0 (1D & 2D, s8 / s16 / f32)
    verify_binary_inplace_pair<module::Add, int8_t>("add_ip_s8_1d",
                                                    DATA_TYPE_INT8,
                                                    DATA_TYPE_INT8,
                                                    QUANT_TYPE_SYMM_8BIT,
                                                    -4,
                                                    -4,
                                                    s1d,
                                                    s1d,
                                                    s1d,
                                                    false,
                                                    fill_s8_a,
                                                    fill_s8_b);
    verify_binary_inplace_pair<module::Add, int8_t>("add_ip_s8_2d",
                                                    DATA_TYPE_INT8,
                                                    DATA_TYPE_INT8,
                                                    QUANT_TYPE_SYMM_8BIT,
                                                    -4,
                                                    -4,
                                                    s2d_s8,
                                                    s2d_s8_col,
                                                    s2d_s8,
                                                    false,
                                                    fill_s8_a,
                                                    fill_s8_b);
    verify_binary_inplace_pair<module::Add, int16_t>("add_ip_s16_2d",
                                                     DATA_TYPE_INT16,
                                                     DATA_TYPE_INT16,
                                                     QUANT_TYPE_SYMM_16BIT,
                                                     -4,
                                                     -4,
                                                     s2d_wide,
                                                     s2d_wide_col,
                                                     s2d_wide,
                                                     false,
                                                     fill_s16_a,
                                                     fill_s16_b);
    verify_binary_inplace_pair<module::Add, float>("add_ip_f32_1d",
                                                   DATA_TYPE_FLOAT,
                                                   DATA_TYPE_FLOAT,
                                                   QUANT_TYPE_FLOAT32,
                                                   0,
                                                   0,
                                                   s1d,
                                                   s1d,
                                                   s1d,
                                                   false,
                                                   fill_f32_a,
                                                   fill_f32_b);

    // Sub (non-commutative): out == in0 and out == in1 (1D & 2D, s8 / s16 / f32)
    verify_binary_inplace_pair<module::Sub, int8_t>("sub_ip0_s8_1d",
                                                    DATA_TYPE_INT8,
                                                    DATA_TYPE_INT8,
                                                    QUANT_TYPE_SYMM_8BIT,
                                                    -4,
                                                    -4,
                                                    s1d,
                                                    s1d,
                                                    s1d,
                                                    false,
                                                    fill_s8_a,
                                                    fill_s8_b);
    verify_binary_inplace_pair<module::Sub, int8_t>("sub_ip1_s8_1d",
                                                    DATA_TYPE_INT8,
                                                    DATA_TYPE_INT8,
                                                    QUANT_TYPE_SYMM_8BIT,
                                                    -4,
                                                    -4,
                                                    s1d,
                                                    s1d,
                                                    s1d,
                                                    true,
                                                    fill_s8_a,
                                                    fill_s8_b);
    verify_binary_inplace_pair<module::Sub, int8_t>("sub_ip1_s8_2d",
                                                    DATA_TYPE_INT8,
                                                    DATA_TYPE_INT8,
                                                    QUANT_TYPE_SYMM_8BIT,
                                                    -4,
                                                    -4,
                                                    s2d_s8_col,
                                                    s2d_s8,
                                                    s2d_s8,
                                                    true,
                                                    fill_s8_a,
                                                    fill_s8_b);
    verify_binary_inplace_pair<module::Sub, int16_t>("sub_ip1_s16_2d",
                                                     DATA_TYPE_INT16,
                                                     DATA_TYPE_INT16,
                                                     QUANT_TYPE_SYMM_16BIT,
                                                     -4,
                                                     -4,
                                                     s2d_wide_col,
                                                     s2d_wide,
                                                     s2d_wide,
                                                     true,
                                                     fill_s16_a,
                                                     fill_s16_b);
    verify_binary_inplace_pair<module::Sub, float>("sub_ip1_f32_2d",
                                                   DATA_TYPE_FLOAT,
                                                   DATA_TYPE_FLOAT,
                                                   QUANT_TYPE_FLOAT32,
                                                   0,
                                                   0,
                                                   s2d_wide_col,
                                                   s2d_wide,
                                                   s2d_wide,
                                                   true,
                                                   fill_f32_a,
                                                   fill_f32_b);

    // Mul: out == in0 (1D & 2D, s8 / s16 / f32)
    verify_binary_inplace_pair<module::Mul, int8_t>("mul_ip_s8_1d",
                                                    DATA_TYPE_INT8,
                                                    DATA_TYPE_INT8,
                                                    QUANT_TYPE_SYMM_8BIT,
                                                    -2,
                                                    -2,
                                                    s1d,
                                                    s1d,
                                                    s1d,
                                                    false,
                                                    fill_s8_a,
                                                    fill_s8_b);
    verify_binary_inplace_pair<module::Mul, int16_t>("mul_ip_s16_2d",
                                                     DATA_TYPE_INT16,
                                                     DATA_TYPE_INT16,
                                                     QUANT_TYPE_SYMM_16BIT,
                                                     -2,
                                                     0,
                                                     s2d_wide,
                                                     s2d_wide_col,
                                                     s2d_wide,
                                                     false,
                                                     fill_s16_a,
                                                     fill_s16_b);
    verify_binary_inplace_pair<module::Mul, float>("mul_ip_f32_2d",
                                                   DATA_TYPE_FLOAT,
                                                   DATA_TYPE_FLOAT,
                                                   QUANT_TYPE_FLOAT32,
                                                   0,
                                                   0,
                                                   s2d_wide,
                                                   s2d_wide_col,
                                                   s2d_wide,
                                                   false,
                                                   fill_f32_a,
                                                   fill_f32_b);

    // Div (non-commutative): out == in0 (including INT8 scalar LUT path) & out == in1 (1D & 2D)
    verify_binary_inplace_pair<module::Div, int8_t>("div_ip0_s8_lut",
                                                    DATA_TYPE_INT8,
                                                    DATA_TYPE_INT8,
                                                    QUANT_TYPE_SYMM_8BIT,
                                                    -2,
                                                    -2,
                                                    {1, 45},
                                                    {1, 1},
                                                    {1, 45},
                                                    false,
                                                    fill_s8_a,
                                                    fill_s8_nz);
    verify_binary_inplace_pair<module::Div, int8_t>("div_ip1_s8_1d",
                                                    DATA_TYPE_INT8,
                                                    DATA_TYPE_INT8,
                                                    QUANT_TYPE_SYMM_8BIT,
                                                    -2,
                                                    -2,
                                                    s1d,
                                                    s1d,
                                                    s1d,
                                                    true,
                                                    fill_s8_a,
                                                    fill_s8_nz);
    verify_binary_inplace_pair<module::Div, int8_t>("div_ip1_s8_2d",
                                                    DATA_TYPE_INT8,
                                                    DATA_TYPE_INT8,
                                                    QUANT_TYPE_SYMM_8BIT,
                                                    -2,
                                                    -2,
                                                    s2d_s8_col,
                                                    s2d_s8,
                                                    s2d_s8,
                                                    true,
                                                    fill_s8_a,
                                                    fill_s8_nz);
    verify_binary_inplace_pair<module::Div, float>("div_ip0_f32_2d",
                                                   DATA_TYPE_FLOAT,
                                                   DATA_TYPE_FLOAT,
                                                   QUANT_TYPE_FLOAT32,
                                                   0,
                                                   0,
                                                   s2d_wide,
                                                   s2d_wide_col,
                                                   s2d_wide,
                                                   false,
                                                   fill_f32_a,
                                                   fill_f32_nz);
    verify_binary_inplace_pair<module::Div, float>("div_ip1_f32_2d",
                                                   DATA_TYPE_FLOAT,
                                                   DATA_TYPE_FLOAT,
                                                   QUANT_TYPE_FLOAT32,
                                                   0,
                                                   0,
                                                   s2d_wide_col,
                                                   s2d_wide,
                                                   s2d_wide,
                                                   true,
                                                   fill_f32_a,
                                                   fill_f32_nz);

    // Pow (non-commutative): out == in0 & out == in1 (1D & 2D, s8 / f32)
    verify_binary_inplace_pair<module::Pow, int8_t>("pow_ip0_s8_1d",
                                                    DATA_TYPE_INT8,
                                                    DATA_TYPE_INT8,
                                                    QUANT_TYPE_SYMM_8BIT,
                                                    -2,
                                                    -2,
                                                    s1d,
                                                    s1d,
                                                    s1d,
                                                    false,
                                                    fill_s8_pos_base,
                                                    fill_s8_pos_exp);
    verify_binary_inplace_pair<module::Pow, int8_t>("pow_ip1_s8_2d",
                                                    DATA_TYPE_INT8,
                                                    DATA_TYPE_INT8,
                                                    QUANT_TYPE_SYMM_8BIT,
                                                    -2,
                                                    -2,
                                                    s2d_s8_col,
                                                    s2d_s8,
                                                    s2d_s8,
                                                    true,
                                                    fill_s8_pos_base,
                                                    fill_s8_pos_exp);
    verify_binary_inplace_pair<module::Pow, float>("pow_ip0_f32_2d",
                                                   DATA_TYPE_FLOAT,
                                                   DATA_TYPE_FLOAT,
                                                   QUANT_TYPE_FLOAT32,
                                                   0,
                                                   0,
                                                   s2d_wide,
                                                   s2d_wide_col,
                                                   s2d_wide,
                                                   false,
                                                   fill_f32_pos_base,
                                                   fill_f32_pos_exp);
    verify_binary_inplace_pair<module::Pow, float>("pow_ip1_f32_1d",
                                                   DATA_TYPE_FLOAT,
                                                   DATA_TYPE_FLOAT,
                                                   QUANT_TYPE_FLOAT32,
                                                   0,
                                                   0,
                                                   s1d,
                                                   s1d,
                                                   s1d,
                                                   true,
                                                   fill_f32_pos_base,
                                                   fill_f32_pos_exp);

    // Mod (non-commutative): out == in0 & out == in1 (1D & 2D, s8 / f32)
    verify_binary_inplace_pair<module::Mod, int8_t>("mod_ip0_s8_1d",
                                                    DATA_TYPE_INT8,
                                                    DATA_TYPE_INT8,
                                                    QUANT_TYPE_SYMM_8BIT,
                                                    -2,
                                                    -2,
                                                    s1d,
                                                    s1d,
                                                    s1d,
                                                    false,
                                                    fill_s8_a,
                                                    fill_s8_nz);
    verify_binary_inplace_pair<module::Mod, int8_t>("mod_ip1_s8_2d",
                                                    DATA_TYPE_INT8,
                                                    DATA_TYPE_INT8,
                                                    QUANT_TYPE_SYMM_8BIT,
                                                    -2,
                                                    -2,
                                                    s2d_s8_col,
                                                    s2d_s8,
                                                    s2d_s8,
                                                    true,
                                                    fill_s8_a,
                                                    fill_s8_nz);
    verify_binary_inplace_pair<module::Mod, float>("mod_ip0_f32_2d",
                                                   DATA_TYPE_FLOAT,
                                                   DATA_TYPE_FLOAT,
                                                   QUANT_TYPE_FLOAT32,
                                                   0,
                                                   0,
                                                   s2d_wide,
                                                   s2d_wide_col,
                                                   s2d_wide,
                                                   false,
                                                   fill_f32_a,
                                                   fill_f32_nz);
    verify_binary_inplace_pair<module::Mod, float>("mod_ip1_f32_1d",
                                                   DATA_TYPE_FLOAT,
                                                   DATA_TYPE_FLOAT,
                                                   QUANT_TYPE_FLOAT32,
                                                   0,
                                                   0,
                                                   s1d,
                                                   s1d,
                                                   s1d,
                                                   true,
                                                   fill_f32_a,
                                                   fill_f32_nz);

    // Compare (INT8 -> BOOL, 1-byte in-place allowed by deserialize) & Logical (BOOL -> BOOL)
    verify_binary_inplace_pair<module::Less, int8_t, uint8_t>("lt_ip0_s8_1d",
                                                              DATA_TYPE_INT8,
                                                              DATA_TYPE_BOOL,
                                                              QUANT_TYPE_SYMM_8BIT,
                                                              -4,
                                                              0,
                                                              s1d,
                                                              s1d,
                                                              s1d,
                                                              false,
                                                              fill_s8_a,
                                                              fill_s8_b);
    verify_binary_inplace_pair<module::Less, int8_t, uint8_t>("lt_ip1_s8_2d",
                                                              DATA_TYPE_INT8,
                                                              DATA_TYPE_BOOL,
                                                              QUANT_TYPE_SYMM_8BIT,
                                                              -4,
                                                              0,
                                                              s2d_s8_col,
                                                              s2d_s8,
                                                              s2d_s8,
                                                              true,
                                                              fill_s8_a,
                                                              fill_s8_b);
    verify_binary_inplace_pair<module::Xor, uint8_t>("xor_ip0_bool_2d",
                                                     DATA_TYPE_BOOL,
                                                     DATA_TYPE_BOOL,
                                                     QUANT_TYPE_NONE,
                                                     0,
                                                     0,
                                                     s2d_s8,
                                                     s2d_s8_col,
                                                     s2d_s8,
                                                     false,
                                                     fill_bool_a,
                                                     fill_bool_b);
}

static uint8_t oob_canary_byte(size_t idx)
{
    return static_cast<uint8_t>(0xA5u ^ ((idx * 37u + 13u) & 0xFFu));
}

static void fill_canary_buf(std::vector<uint8_t> &buf)
{
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = oob_canary_byte(i);
    }
}

static void assert_canary_intact(const std::vector<uint8_t> &buf, size_t start, size_t len, const char *ctx)
{
    for (size_t i = 0; i < start; ++i) {
        if (buf[i] != oob_canary_byte(i)) {
            ESP_LOGE(TAG,
                     "%s: leading canary corrupted at byte %u (got 0x%02x, exp 0x%02x)",
                     ctx,
                     static_cast<unsigned>(i),
                     buf[i],
                     oob_canary_byte(i));
            TEST_FAIL_MESSAGE(ctx);
        }
    }
    for (size_t i = start + len; i < buf.size(); ++i) {
        if (buf[i] != oob_canary_byte(i)) {
            ESP_LOGE(TAG,
                     "%s: trailing canary corrupted at byte %u (got 0x%02x, exp 0x%02x)",
                     ctx,
                     static_cast<unsigned>(i),
                     buf[i],
                     oob_canary_byte(i));
            TEST_FAIL_MESSAGE(ctx);
        }
    }
}

static size_t align16_base_offset(const std::vector<uint8_t> &buf, size_t min_lead)
{
    uintptr_t addr = reinterpret_cast<uintptr_t>(buf.data() + min_lead);
    uintptr_t aligned = (addr + 15u) & ~static_cast<uintptr_t>(15u);
    return static_cast<size_t>(aligned - reinterpret_cast<uintptr_t>(buf.data()));
}

__attribute__((noinline)) void verify_elemwise_oob_s8_bool()
{
    constexpr size_t kGuard = 32;

    // 1. S8 & BOOL: sweep all 16 output alignments (0..15) x lengths 1..33 (covers short <16B,
    //    exact 16B/32B P1-a + P0-b boundary, and cross-block 17..33B) with canary guards.
    std::vector<uint8_t> in0_raw(256);
    std::vector<uint8_t> in1_raw(256);
    std::vector<uint8_t> out_raw(256);
    const size_t in0_base = align16_base_offset(in0_raw, kGuard);
    const size_t in1_base = align16_base_offset(in1_raw, kGuard);
    const size_t out_base = align16_base_offset(out_raw, kGuard);

    for (size_t i = 0; i < in0_raw.size(); ++i) {
        in0_raw[i] = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int>(i) * 19) % 100 - 50));
        in1_raw[i] = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int>(i) * 29) % 100 - 50));
    }

    module::Add add_s8("oob_add_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
    module::Sub sub_s8("oob_sub_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
    module::Mul mul_s8("oob_mul_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
    module::And and_b("oob_and_b", MODULE_NON_INPLACE, QUANT_TYPE_NONE);

    for (int d0 = 1; d0 <= 33; ++d0) {
        for (int out_off = 0; out_off < 16; ++out_off) {
            // Vary input alignment across 0, 1, 15 and exact (in_off + rem == 15/16/17) boundaries.
            const int in0_off = (out_off == 0) ? 0 : ((d0 + out_off) & 15);
            const int in1_off = (out_off == 1) ? 0 : ((d0 * 3 + out_off) & 15);

            int8_t *p0 = reinterpret_cast<int8_t *>(in0_raw.data() + in0_base + in0_off);
            int8_t *p1 = reinterpret_cast<int8_t *>(in1_raw.data() + in1_base + in1_off);

            TensorBase t_in0({1, d0}, p0, -4, DATA_TYPE_INT8, false);
            TensorBase t_in1({1, d0}, p1, -4, DATA_TYPE_INT8, false);
            TensorBase t_s1({1, 1}, p1, -4, DATA_TYPE_INT8, false);

            const size_t o_start = out_base + static_cast<size_t>(out_off);
            const size_t o_bytes = static_cast<size_t>(d0);

            // Add n_n
            fill_canary_buf(out_raw);
            TensorBase t_out({1, d0}, out_raw.data() + o_start, -4, DATA_TYPE_INT8, false);
            add_s8.run({&t_in0, &t_in1}, {&t_out}, RUNTIME_MODE_SINGLE_CORE);
            assert_canary_intact(out_raw, o_start, o_bytes, "s8_add_nn");
            for (int i = 0; i < d0; ++i) {
                int exp = std::max(-128, std::min(127, static_cast<int>(p0[i]) + static_cast<int>(p1[i])));
                TEST_ASSERT_EQUAL_INT8(static_cast<int8_t>(exp), t_out.get_element_ptr<int8_t>()[i]);
            }

            // Sub 1_n (non-commutative)
            fill_canary_buf(out_raw);
            sub_s8.run({&t_s1, &t_in0}, {&t_out}, RUNTIME_MODE_SINGLE_CORE);
            assert_canary_intact(out_raw, o_start, o_bytes, "s8_sub_1n");
            for (int i = 0; i < d0; ++i) {
                int exp = std::max(-128, std::min(127, static_cast<int>(p1[0]) - static_cast<int>(p0[i])));
                TEST_ASSERT_EQUAL_INT8(static_cast<int8_t>(exp), t_out.get_element_ptr<int8_t>()[i]);
            }

            // Mul n_n with positive and negative mul_shift
            for (int out_exp : {-6, -10}) {
                fill_canary_buf(out_raw);
                TensorBase t_mout({1, d0}, out_raw.data() + o_start, out_exp, DATA_TYPE_INT8, false);
                mul_s8.run({&t_in0, &t_in1}, {&t_mout}, RUNTIME_MODE_SINGLE_CORE);
                assert_canary_intact(out_raw, o_start, o_bytes, "s8_mul_nn");
                const int shift = out_exp - (-4) - (-4);
                for (int i = 0; i < d0; ++i) {
                    int8_t exp = elemwise_ref_mul<int8_t>(p0[i], p1[i], shift);
                    TEST_ASSERT_EQUAL_INT8(exp, t_mout.get_element_ptr<int8_t>()[i]);
                }
            }
        }
    }

    // Bool logical (And n_n) with canary sweep on key lengths including 1, 15, 16, 17, 32, 33
    std::vector<uint8_t> b0_raw(192);
    std::vector<uint8_t> b1_raw(192);
    for (size_t i = 0; i < b0_raw.size(); ++i) {
        b0_raw[i] = static_cast<uint8_t>((i * 3 + 1) & 1);
        b1_raw[i] = static_cast<uint8_t>((i >> 1) & 1);
    }
    const size_t b0_base = align16_base_offset(b0_raw, kGuard);
    const size_t b1_base = align16_base_offset(b1_raw, kGuard);
    for (int d0 : {1, 2, 7, 15, 16, 17, 31, 32, 33}) {
        for (int out_off = 0; out_off < 16; ++out_off) {
            const size_t o_start = out_base + static_cast<size_t>(out_off);
            fill_canary_buf(out_raw);
            TensorBase tb0({1, d0}, b0_raw.data() + b0_base + (out_off & 7), 0, DATA_TYPE_BOOL, false);
            TensorBase tb1({1, d0}, b1_raw.data() + b1_base + ((out_off + 3) & 7), 0, DATA_TYPE_BOOL, false);
            TensorBase tbo({1, d0}, out_raw.data() + o_start, 0, DATA_TYPE_BOOL, false);
            and_b.run({&tb0, &tb1}, {&tbo}, RUNTIME_MODE_SINGLE_CORE);
            assert_canary_intact(out_raw, o_start, static_cast<size_t>(d0), "bool_and_nn");
            for (int i = 0; i < d0; ++i) {
                uint8_t exp = (tb0.get_element_ptr<uint8_t>()[i] && tb1.get_element_ptr<uint8_t>()[i]) ? 1 : 0;
                TEST_ASSERT_EQUAL_UINT8(exp, tbo.get_element_ptr<uint8_t>()[i]);
            }
        }
    }
}

__attribute__((noinline)) void verify_elemwise_oob_s16_and_cmp()
{
    constexpr size_t kGuard = 32;

    // 2. S16 (16B output) & S16_CMP (8B bool output): all natural alignments x lengths 1..18.
    std::vector<uint8_t> in0_raw(256);
    std::vector<uint8_t> in1_raw(256);
    std::vector<uint8_t> out_raw(256);
    const size_t in0_base = align16_base_offset(in0_raw, kGuard);
    const size_t in1_base = align16_base_offset(in1_raw, kGuard);
    const size_t out_base = align16_base_offset(out_raw, kGuard);

    for (size_t i = 0; i < in0_raw.size() / 2; ++i) {
        int16_t v0 = static_cast<int16_t>((static_cast<int>(i) * 257) % 3000 - 1500);
        int16_t v1 = static_cast<int16_t>((static_cast<int>(i) * 193) % 1200 - 600);
        std::memcpy(in0_raw.data() + i * 2, &v0, 2);
        std::memcpy(in1_raw.data() + i * 2, &v1, 2);
    }

    module::Add add_s16("oob_add_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
    module::Mul mul_s16("oob_mul_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
    module::Greater gt_s16("oob_gt_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);

    for (int d0 = 1; d0 <= 18; ++d0) {
        // S16 arithmetic: even byte offsets 0, 2, 4, ..., 14
        for (int out_off = 0; out_off < 16; out_off += 2) {
            // Explicitly include in0_off==0 when d0==8/16 (P0-b: rem==0 aligned input + unaligned output).
            const int in0_off = (out_off == 2) ? 0 : (((d0 * 2 + out_off) & 14));
            const int in1_off = (out_off == 4) ? 0 : (((d0 * 4 + out_off) & 14));
            int16_t *p0 = reinterpret_cast<int16_t *>(in0_raw.data() + in0_base + in0_off);
            int16_t *p1 = reinterpret_cast<int16_t *>(in1_raw.data() + in1_base + in1_off);

            TensorBase t_in0({1, d0}, p0, -4, DATA_TYPE_INT16, false);
            TensorBase t_in1({1, d0}, p1, -4, DATA_TYPE_INT16, false);

            const size_t o_start = out_base + static_cast<size_t>(out_off);
            const size_t o_bytes = static_cast<size_t>(d0) * 2u;

            fill_canary_buf(out_raw);
            TensorBase t_out({1, d0}, out_raw.data() + o_start, -4, DATA_TYPE_INT16, false);
            add_s16.run({&t_in0, &t_in1}, {&t_out}, RUNTIME_MODE_SINGLE_CORE);
            assert_canary_intact(out_raw, o_start, o_bytes, "s16_add_nn");
            for (int i = 0; i < d0; ++i) {
                int exp = std::max(-32768, std::min(32767, static_cast<int>(p0[i]) + static_cast<int>(p1[i])));
                TEST_ASSERT_EQUAL_INT16(static_cast<int16_t>(exp), t_out.get_element_ptr<int16_t>()[i]);
            }

            // Mul with positive & negative shift
            for (int out_exp : {-6, -12}) {
                fill_canary_buf(out_raw);
                TensorBase t_mout({1, d0}, out_raw.data() + o_start, out_exp, DATA_TYPE_INT16, false);
                mul_s16.run({&t_in0, &t_in1}, {&t_mout}, RUNTIME_MODE_SINGLE_CORE);
                assert_canary_intact(out_raw, o_start, o_bytes, "s16_mul_nn");
                const int shift = out_exp - (-4) - (-4);
                for (int i = 0; i < d0; ++i) {
                    int16_t exp = elemwise_ref_mul<int16_t>(p0[i], p1[i], shift);
                    TEST_ASSERT_EQUAL_INT16(exp, t_mout.get_element_ptr<int16_t>()[i]);
                }
            }
        }

        // S16_CMP (8B output): sweep all byte offsets 0..8 (0 & 8 are 8B-aligned, 1..7 unaligned)
        for (int out_off = 0; out_off <= 8; ++out_off) {
            const int in0_off = (out_off == 1) ? 0 : ((out_off * 2) & 14);
            const int in1_off = (out_off == 2) ? 0 : (((out_off * 2) + 4) & 14);
            int16_t *p0 = reinterpret_cast<int16_t *>(in0_raw.data() + in0_base + in0_off);
            int16_t *p1 = reinterpret_cast<int16_t *>(in1_raw.data() + in1_base + in1_off);

            TensorBase t_in0({1, d0}, p0, -4, DATA_TYPE_INT16, false);
            TensorBase t_in1({1, d0}, p1, -4, DATA_TYPE_INT16, false);
            TensorBase t_s1({1, 1}, p1, -4, DATA_TYPE_INT16, false);

            const size_t o_start = out_base + static_cast<size_t>(out_off);
            const size_t o_bytes = static_cast<size_t>(d0);

            fill_canary_buf(out_raw);
            TensorBase t_out({1, d0}, out_raw.data() + o_start, 0, DATA_TYPE_BOOL, false);
            gt_s16.run({&t_in0, &t_in1}, {&t_out}, RUNTIME_MODE_SINGLE_CORE);
            assert_canary_intact(out_raw, o_start, o_bytes, "s16_gt_nn");
            for (int i = 0; i < d0; ++i) {
                uint8_t exp = (p0[i] > p1[i]) ? 1 : 0;
                TEST_ASSERT_EQUAL_UINT8(exp, t_out.get_element_ptr<uint8_t>()[i]);
            }

            // 1_n broadcast
            fill_canary_buf(out_raw);
            gt_s16.run({&t_s1, &t_in0}, {&t_out}, RUNTIME_MODE_SINGLE_CORE);
            assert_canary_intact(out_raw, o_start, o_bytes, "s16_gt_1n");
            for (int i = 0; i < d0; ++i) {
                uint8_t exp = (p1[0] > p0[i]) ? 1 : 0;
                TEST_ASSERT_EQUAL_UINT8(exp, t_out.get_element_ptr<uint8_t>()[i]);
            }
        }
    }
}

__attribute__((noinline)) void verify_elemwise_oob_multicore()
{
    constexpr size_t kGuard = 32;

    // 3. Unaligned output base + dual-core concurrent execution (1D Strategy A, 2D Strategy B, 3D Strategy C)
    //    verifies zero data race at the 16B split boundary without RMW.
    constexpr int kN1d = 197;
    std::vector<uint8_t> in0_raw(1024);
    std::vector<uint8_t> in1_raw(1024);
    std::vector<uint8_t> out_sc_raw(1024);
    std::vector<uint8_t> out_mc_raw(1024);
    const size_t in0_base = align16_base_offset(in0_raw, kGuard);
    const size_t in1_base = align16_base_offset(in1_raw, kGuard);
    const size_t out_base = align16_base_offset(out_sc_raw, kGuard);
    const size_t out_mc_base = align16_base_offset(out_mc_raw, kGuard);

    for (size_t i = 0; i < in0_raw.size(); ++i) {
        in0_raw[i] = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int>(i) * 17) % 100 - 50));
        in1_raw[i] = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int>(i) * 23) % 100 - 50));
    }

    module::Add add_s8("oob_mc_add_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
    module::Greater gt_s16("oob_mc_gt_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);

    // 1D {197} (unaligned) & {192} (c_remainder==0 with unaligned output -> P1-a + P0-b + dual-core)
    for (int n : {kN1d, 192}) {
        for (int out_off : {1, 3, 7, 13}) {
            TensorBase a({1, n}, in0_raw.data() + in0_base, -4, DATA_TYPE_INT8, false);
            TensorBase b({1, n}, in1_raw.data() + in1_base + (out_off & 7), -4, DATA_TYPE_INT8, false);
            const size_t o_sc = out_base + static_cast<size_t>(out_off);
            const size_t o_mc = out_mc_base + static_cast<size_t>(out_off);
            fill_canary_buf(out_sc_raw);
            fill_canary_buf(out_mc_raw);
            TensorBase osc({1, n}, out_sc_raw.data() + o_sc, -4, DATA_TYPE_INT8, false);
            TensorBase omc({1, n}, out_mc_raw.data() + o_mc, -4, DATA_TYPE_INT8, false);
            add_s8.run({&a, &b}, {&osc}, RUNTIME_MODE_SINGLE_CORE);
            for (int rep = 0; rep < 4; ++rep) {
                fill_canary_buf(out_mc_raw);
                add_s8.run({&a, &b}, {&omc}, RUNTIME_MODE_MULTI_CORE);
                assert_canary_intact(out_mc_raw, o_mc, static_cast<size_t>(n), "mc_s8_1d");
                TEST_ASSERT_EQUAL_MEMORY(osc.get_element_ptr(), omc.get_element_ptr(), static_cast<size_t>(n));
            }
        }
    }

    // S16_CMP 1D {197} with unaligned bool output base under dual-core
    for (int out_off : {1, 3, 5, 7}) {
        TensorBase a({1, kN1d}, in0_raw.data() + in0_base, -4, DATA_TYPE_INT16, false);
        TensorBase b({1, kN1d}, in1_raw.data() + in1_base + 2, -4, DATA_TYPE_INT16, false);
        const size_t o_sc = out_base + static_cast<size_t>(out_off);
        const size_t o_mc = out_mc_base + static_cast<size_t>(out_off);
        fill_canary_buf(out_sc_raw);
        fill_canary_buf(out_mc_raw);
        TensorBase osc({1, kN1d}, out_sc_raw.data() + o_sc, 0, DATA_TYPE_BOOL, false);
        TensorBase omc({1, kN1d}, out_mc_raw.data() + o_mc, 0, DATA_TYPE_BOOL, false);
        gt_s16.run({&a, &b}, {&osc}, RUNTIME_MODE_SINGLE_CORE);
        gt_s16.run({&a, &b}, {&omc}, RUNTIME_MODE_MULTI_CORE);
        assert_canary_intact(out_sc_raw, o_sc, static_cast<size_t>(kN1d), "sc_s16_cmp_1d");
        assert_canary_intact(out_mc_raw, o_mc, static_cast<size_t>(kN1d), "mc_s16_cmp_1d");
        TEST_ASSERT_EQUAL_MEMORY(osc.get_element_ptr(), omc.get_element_ptr(), static_cast<size_t>(kN1d));
    }
}

__attribute__((noinline)) void verify_elemwise_oob_multicore_nd()
{
    constexpr size_t kGuard = 32;
    std::vector<uint8_t> in0_raw(1024);
    std::vector<uint8_t> in1_raw(1024);
    std::vector<uint8_t> out_sc_raw(1024);
    std::vector<uint8_t> out_mc_raw(1024);
    const size_t in0_base = align16_base_offset(in0_raw, kGuard);
    const size_t in1_base = align16_base_offset(in1_raw, kGuard);
    const size_t out_base = align16_base_offset(out_sc_raw, kGuard);
    const size_t out_mc_base = align16_base_offset(out_mc_raw, kGuard);

    for (size_t i = 0; i < in0_raw.size(); ++i) {
        in0_raw[i] = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int>(i) * 17) % 100 - 50));
        in1_raw[i] = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int>(i) * 23) % 100 - 50));
    }

    module::Add add_s8("oob_mc_nd_add_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);

    // 2D {17, 19} & 3D {3, 5, 19} with odd split boundaries (Strategy B: 8+9 rows, Strategy C: 1+2 slices),
    // covering both _N1 and _NN broadcast plus unaligned output base.
    struct NdCase {
        int a_ndim;
        int a_dims[3];
        int b_dims[3];
    };
    static constexpr NdCase kNdCases[] = {
        {2, {17, 19, 0}, {17, 1, 0}},
        {2, {17, 19, 0}, {1, 19, 0}},
        {3, {3, 5, 19}, {3, 5, 1}},
        {3, {3, 5, 19}, {3, 1, 19}},
    };
    for (const auto &tc : kNdCases) {
        std::vector<int> a_shape(tc.a_dims, tc.a_dims + tc.a_ndim);
        std::vector<int> b_shape(tc.b_dims, tc.b_dims + tc.a_ndim);
        size_t total = 1;
        for (int d : a_shape) {
            total *= static_cast<size_t>(d);
        }
        for (int out_off : {0, 1, 5, 11}) {
            TensorBase a(a_shape, in0_raw.data() + in0_base + 2, -4, DATA_TYPE_INT8, false);
            TensorBase b(b_shape, in1_raw.data() + in1_base + 1, -4, DATA_TYPE_INT8, false);
            const size_t o_sc = out_base + static_cast<size_t>(out_off);
            const size_t o_mc = out_mc_base + static_cast<size_t>(out_off);
            fill_canary_buf(out_sc_raw);
            fill_canary_buf(out_mc_raw);
            TensorBase osc(a_shape, out_sc_raw.data() + o_sc, -4, DATA_TYPE_INT8, false);
            TensorBase omc(a_shape, out_mc_raw.data() + o_mc, -4, DATA_TYPE_INT8, false);
            add_s8.run({&a, &b}, {&osc}, RUNTIME_MODE_SINGLE_CORE);
            for (int rep = 0; rep < 4; ++rep) {
                fill_canary_buf(out_mc_raw);
                add_s8.run({&a, &b}, {&omc}, RUNTIME_MODE_MULTI_CORE);
                assert_canary_intact(out_mc_raw, o_mc, total, "mc_s8_nd");
                TEST_ASSERT_EQUAL_MEMORY(osc.get_element_ptr(), omc.get_element_ptr(), total);
            }
            assert_canary_intact(out_sc_raw, o_sc, total, "sc_s8_nd");
        }
    }
}

__attribute__((noinline)) void verify_elemwise_oob_multicore_edge_splits()
{
    constexpr size_t kGuard = 32;
    std::vector<uint8_t> in0_raw(1024);
    std::vector<uint8_t> in1_raw(1024);
    std::vector<uint8_t> out_sc_raw(1024);
    std::vector<uint8_t> out_mc_raw(1024);
    const size_t in0_base = align16_base_offset(in0_raw, kGuard);
    const size_t in1_base = align16_base_offset(in1_raw, kGuard);
    const size_t out_base = align16_base_offset(out_sc_raw, kGuard);
    const size_t out_mc_base = align16_base_offset(out_mc_raw, kGuard);

    for (size_t i = 0; i < in0_raw.size(); ++i) {
        in0_raw[i] = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int>(i) * 17) % 100 - 50));
        in1_raw[i] = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int>(i) * 23) % 100 - 50));
    }

    // In-place 2D {17, 19} _NN broadcast under dual-core (odd 152B split boundary, output aliases input0)
    {
        module::Add add_s8("oob_mc_ip_add_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        const size_t total = 17 * 19;
        const size_t o_sc = out_base + 3;
        const size_t o_mc = out_mc_base + 3;
        fill_canary_buf(out_sc_raw);
        fill_canary_buf(out_mc_raw);
        std::memcpy(out_sc_raw.data() + o_sc, in0_raw.data() + in0_base, total);
        TensorBase b({1, 19}, in1_raw.data() + in1_base + 1, -4, DATA_TYPE_INT8, false);
        TensorBase osc({17, 19}, out_sc_raw.data() + o_sc, -4, DATA_TYPE_INT8, false);
        add_s8.run({&osc, &b}, {&osc}, RUNTIME_MODE_SINGLE_CORE);
        for (int rep = 0; rep < 4; ++rep) {
            fill_canary_buf(out_mc_raw);
            std::memcpy(out_mc_raw.data() + o_mc, in0_raw.data() + in0_base, total);
            TensorBase omc({17, 19}, out_mc_raw.data() + o_mc, -4, DATA_TYPE_INT8, false);
            add_s8.run({&omc, &b}, {&omc}, RUNTIME_MODE_MULTI_CORE);
            assert_canary_intact(out_mc_raw, o_mc, total, "mc_s8_2d_inplace");
            TEST_ASSERT_EQUAL_MEMORY(osc.get_element_ptr(), omc.get_element_ptr(), total);
        }
    }

    // S16_CMP 2D aligned {3, 8} under dual-core: Strategy B splits 1+2 rows -> t1.output_element at +8B (8B aligned)
    {
        module::Greater gt_s16("oob_mc_s16_gt", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        const size_t total = 3 * 8;
        TensorBase a({3, 8}, in0_raw.data() + in0_base, -4, DATA_TYPE_INT16, false);
        TensorBase b({1, 8}, in1_raw.data() + in1_base, -4, DATA_TYPE_INT16, false);
        fill_canary_buf(out_sc_raw);
        fill_canary_buf(out_mc_raw);
        TensorBase osc({3, 8}, out_sc_raw.data() + out_base, 0, DATA_TYPE_BOOL, false);
        TensorBase omc({3, 8}, out_mc_raw.data() + out_mc_base, 0, DATA_TYPE_BOOL, false);
        gt_s16.run({&a, &b}, {&osc}, RUNTIME_MODE_SINGLE_CORE);
        for (int rep = 0; rep < 4; ++rep) {
            fill_canary_buf(out_mc_raw);
            gt_s16.run({&a, &b}, {&omc}, RUNTIME_MODE_MULTI_CORE);
            assert_canary_intact(out_mc_raw, out_mc_base, total, "mc_s16_cmp_2d_aligned");
            TEST_ASSERT_EQUAL_MEMORY(osc.get_element_ptr(), omc.get_element_ptr(), total);
        }
    }
}

__attribute__((noinline)) void verify_elemwise_oob_rodata()
{
    constexpr size_t kGuard = 32;

    // 4. Flash .rodata const inputs across tail lengths 1, 5, 15, 16, 17 (P0 read-safety smoke)
    alignas(16) static const int8_t kRodataA[17] = {
        -12, -5, 0, 7, 19, -31, 42, -64, 15, 28, -9, 3, 51, -17, 8, 22, -40};
    alignas(16) static const int8_t kRodataB[17] = {4, -11, 9, -20, 6, 33, -14, 18, -7, 25, 10, -2, -19, 30, -1, 5, 12};
    std::vector<uint8_t> out_raw(128);
    const size_t out_base = align16_base_offset(out_raw, kGuard);
    module::Add add_ro("oob_rodata_add", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);

    for (int d0 : {1, 5, 15, 16, 17}) {
        for (int out_off : {0, 3}) {
            const size_t o_start = out_base + static_cast<size_t>(out_off);
            fill_canary_buf(out_raw);
            TensorBase ta({1, d0}, const_cast<int8_t *>(kRodataA), -4, DATA_TYPE_INT8, false);
            TensorBase tb({1, d0}, const_cast<int8_t *>(kRodataB), -4, DATA_TYPE_INT8, false);
            TensorBase to({1, d0}, out_raw.data() + o_start, -4, DATA_TYPE_INT8, false);
            add_ro.run({&ta, &tb}, {&to}, RUNTIME_MODE_SINGLE_CORE);
            assert_canary_intact(out_raw, o_start, static_cast<size_t>(d0), "rodata_s8_add");
            for (int i = 0; i < d0; ++i) {
                int exp = std::max(-128, std::min(127, static_cast<int>(kRodataA[i]) + static_cast<int>(kRodataB[i])));
                TEST_ASSERT_EQUAL_INT8(static_cast<int8_t>(exp), to.get_element_ptr<int8_t>()[i]);
            }
        }
    }
}

__attribute__((noinline)) void verify_elemwise_oob_and_unaligned_safety()
{
    verify_elemwise_oob_s8_bool();
    verify_elemwise_oob_s16_and_cmp();
    verify_elemwise_oob_multicore();
    verify_elemwise_oob_multicore_nd();
    verify_elemwise_oob_multicore_edge_splits();
    verify_elemwise_oob_rodata();
}

} // namespace

TEST_CASE("Test dl module API: Min/Max variadic 1..N inputs", "[op][elemwise]")
{
    ESP_LOGI(TAG, "Test dl module API: Min/Max variadic 1..N inputs");
    verify_variadic_minmax_typed<int8_t, module::Min>(false, DATA_TYPE_INT8, QUANT_TYPE_SYMM_8BIT);
    verify_variadic_minmax_typed<int16_t, module::Min>(false, DATA_TYPE_INT16, QUANT_TYPE_SYMM_16BIT);
    verify_variadic_minmax_typed<float, module::Min>(false, DATA_TYPE_FLOAT, QUANT_TYPE_FLOAT32);

    verify_variadic_minmax_typed<int8_t, module::Max>(true, DATA_TYPE_INT8, QUANT_TYPE_SYMM_8BIT);
    verify_variadic_minmax_typed<int16_t, module::Max>(true, DATA_TYPE_INT16, QUANT_TYPE_SYMM_16BIT);
    verify_variadic_minmax_typed<float, module::Max>(true, DATA_TYPE_FLOAT, QUANT_TYPE_FLOAT32);
}

TEST_CASE("Test dl module API: Elemwise all 16 ops", "[op][elemwise]")
{
    ESP_LOGI(TAG, "Test dl module API: Elemwise all 16 ops");
    verify_elemwise_add_sub();
    verify_elemwise_mul();
    verify_elemwise_div();
    verify_elemwise_pow_mod();
    verify_elemwise_compare_logical();
    verify_elemwise_binary_inplace();
    verify_elemwise_negative_guards();
    verify_bool_transpose_and_logical();
}

TEST_CASE("Test dl module API: Elemwise unaligned OOB guard & zero-RMW", "[op][elemwise]")
{
    ESP_LOGI(TAG, "Test dl module API: Elemwise unaligned OOB guard & zero-RMW");
    verify_elemwise_oob_and_unaligned_safety();
}

TEST_CASE("Test dl module API: Elemwise & Clip >4095 vector HWLP boundary", "[op][elemwise]")
{
    ESP_LOGI(TAG, "Test dl module API: Elemwise & Clip >4095 vector HWLP boundary");

    // Verify ESP32-P4 rev < 3.0 12-bit hardware-loop counter boundary (4095 / 4096 / 4097 / 2x-unrolled 8193).
    if (heap_caps_get_largest_free_block(MALLOC_CAP_8BIT) < 160u * 1024u ||
        heap_caps_get_free_size(MALLOC_CAP_8BIT) < 512u * 1024u) {
        ESP_LOGW(TAG, "Skipping Elemwise & Clip >4095 HWLP boundary test: insufficient free memory");
        return;
    }

    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // 1. S16 Mul (n_n aligned, n_n unaligned, n_1 aligned) across 4095/4096/4097 vectors + 2-row broadcast
    {
        constexpr int kMaxElems = 4097 * 8 + 5;
        const size_t alloc_bytes = static_cast<size_t>(kMaxElems + 8) * sizeof(int16_t);
        auto *a_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, alloc_bytes, MALLOC_CAP_8BIT));
        auto *b_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, alloc_bytes, MALLOC_CAP_8BIT));
        auto *y_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, alloc_bytes, MALLOC_CAP_8BIT));
        TEST_ASSERT_NOT_NULL(a_buf);
        TEST_ASSERT_NOT_NULL(b_buf);
        TEST_ASSERT_NOT_NULL(y_buf);

        for (int i = 0; i < kMaxElems + 8; ++i) {
            a_buf[i] = static_cast<int16_t>(((i * 31) % 4096) - 2048);
            b_buf[i] = static_cast<int16_t>(((i * 19) % 2048) - 1024);
        }

        module::Mul mul_s16("hwlp_mul_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        constexpr int kInExp = -8;
        constexpr int kOutExp = -10;
        constexpr int kMulShift = kOutExp - 2 * kInExp; // 6

        for (int vecs : {4095, 4096, 4097}) {
            const int n = vecs * 8;
            // 1a. Aligned n_n
            std::memset(y_buf, 0x5A, static_cast<size_t>(n) * sizeof(int16_t));
            TensorBase ta({1, n}, a_buf, kInExp, DATA_TYPE_INT16, false);
            TensorBase tb({1, n}, b_buf, kInExp, DATA_TYPE_INT16, false);
            TensorBase ty({1, n}, y_buf, kOutExp, DATA_TYPE_INT16, false);
            mul_s16.run({&ta, &tb}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < n; ++i) {
                TEST_ASSERT_EQUAL_INT16(elemwise_ref_mul<int16_t>(a_buf[i], b_buf[i], kMulShift), y_buf[i]);
            }

            // 1b. Aligned n_1
            std::memset(y_buf, 0x5A, static_cast<size_t>(n) * sizeof(int16_t));
            TensorBase tb1({1, 1}, b_buf, kInExp, DATA_TYPE_INT16, false);
            mul_s16.run({&ta, &tb1}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < n; ++i) {
                TEST_ASSERT_EQUAL_INT16(elemwise_ref_mul<int16_t>(a_buf[i], b_buf[0], kMulShift), y_buf[i]);
            }
        }

        // 1c. Unaligned n_n (4097 * 8 + 3 elements -> loop count = 4096, +1-element offset)
        {
            constexpr int n_un = 4097 * 8 + 3;
            std::memset(y_buf + 1, 0x5A, static_cast<size_t>(n_un) * sizeof(int16_t));
            TensorBase ta({1, n_un}, a_buf + 1, kInExp, DATA_TYPE_INT16, false);
            TensorBase tb({1, n_un}, b_buf + 1, kInExp, DATA_TYPE_INT16, false);
            TensorBase ty({1, n_un}, y_buf + 1, kOutExp, DATA_TYPE_INT16, false);
            mul_s16.run({&ta, &tb}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < n_un; ++i) {
                TEST_ASSERT_EQUAL_INT16(elemwise_ref_mul<int16_t>(a_buf[1 + i], b_buf[1 + i], kMulShift), y_buf[1 + i]);
            }
        }

        // 1d. 2-row broadcast {2, 4097 * 8} with {1, 4097 * 8} -> s16 Mul n_n per-row loop count = 4096
        {
            constexpr int cols = 4097 * 8;
            const size_t row2_bytes = static_cast<size_t>(2 * cols) * sizeof(int16_t);
            auto *a2_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, row2_bytes, MALLOC_CAP_8BIT));
            auto *y2_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, row2_bytes, MALLOC_CAP_8BIT));
            TEST_ASSERT_NOT_NULL(a2_buf);
            TEST_ASSERT_NOT_NULL(y2_buf);
            for (int i = 0; i < 2 * cols; ++i) {
                a2_buf[i] = static_cast<int16_t>(((i * 29) % 4096) - 2048);
            }
            std::memset(y2_buf, 0x5A, row2_bytes);
            TensorBase ta2({2, cols}, a2_buf, kInExp, DATA_TYPE_INT16, false);
            TensorBase tb1r({1, cols}, b_buf, kInExp, DATA_TYPE_INT16, false);
            TensorBase ty2({2, cols}, y2_buf, kOutExp, DATA_TYPE_INT16, false);
            mul_s16.run({&ta2, &tb1r}, {&ty2}, RUNTIME_MODE_SINGLE_CORE);
            for (int r = 0; r < 2; ++r) {
                for (int c = 0; c < cols; ++c) {
                    const int idx = r * cols + c;
                    TEST_ASSERT_EQUAL_INT16(elemwise_ref_mul<int16_t>(a2_buf[idx], b_buf[c], kMulShift), y2_buf[idx]);
                }
            }
            heap_caps_free(a2_buf);
            heap_caps_free(y2_buf);
        }

        // 1e. S16 Equal (s16_cmp_aligned 1-row & 2-row broadcast, and unaligned) at loop count = 4096 -> exercises
        // esp32p4_hwlp_begin_ro on a4
        {
            constexpr int n = 4096 * 8;
            auto *cmp_out = reinterpret_cast<uint8_t *>(y_buf);
            module::Equal eq_s16("hwlp_eq_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);

            std::memset(cmp_out, 0x5A, static_cast<size_t>(n));
            TensorBase ta({1, n}, a_buf, kInExp, DATA_TYPE_INT16, false);
            TensorBase tb({1, n}, b_buf, kInExp, DATA_TYPE_INT16, false);
            TensorBase ty({1, n}, cmp_out, 0, DATA_TYPE_BOOL, false);
            eq_s16.run({&ta, &tb}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < n; ++i) {
                TEST_ASSERT_EQUAL_UINT8(a_buf[i] == b_buf[i] ? 1 : 0, cmp_out[i]);
            }

            // 2-row broadcast {2, 4096 * 8} with {1, 4096 * 8} -> verifies multi-row a4 preservation in
            // esp32p4_hwlp_begin_ro
            {
                const size_t row2_in_bytes = static_cast<size_t>(2 * n) * sizeof(int16_t);
                auto *a2_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, row2_in_bytes, MALLOC_CAP_8BIT));
                TEST_ASSERT_NOT_NULL(a2_buf);
                for (int i = 0; i < 2 * n; ++i) {
                    a2_buf[i] = (i % 7 == 0) ? b_buf[i % n] : static_cast<int16_t>(((i * 37) % 4096) - 2048);
                }
                std::memset(cmp_out, 0x5A, static_cast<size_t>(2 * n));
                TensorBase ta2({2, n}, a2_buf, kInExp, DATA_TYPE_INT16, false);
                TensorBase tb1r({1, n}, b_buf, kInExp, DATA_TYPE_INT16, false);
                TensorBase ty2({2, n}, cmp_out, 0, DATA_TYPE_BOOL, false);
                eq_s16.run({&ta2, &tb1r}, {&ty2}, RUNTIME_MODE_SINGLE_CORE);
                for (int r = 0; r < 2; ++r) {
                    for (int c = 0; c < n; ++c) {
                        const int idx = r * n + c;
                        TEST_ASSERT_EQUAL_UINT8(a2_buf[idx] == b_buf[c] ? 1 : 0, cmp_out[idx]);
                    }
                }
                heap_caps_free(a2_buf);
            }

            constexpr int n_un = 4097 * 8 + 3; // loop count = 4096
            std::memset(cmp_out + 1, 0x5A, static_cast<size_t>(n_un));
            TensorBase ta_u({1, n_un}, a_buf + 1, kInExp, DATA_TYPE_INT16, false);
            TensorBase tb_u({1, n_un}, b_buf + 1, kInExp, DATA_TYPE_INT16, false);
            TensorBase ty_u({1, n_un}, cmp_out + 1, 0, DATA_TYPE_BOOL, false);
            eq_s16.run({&ta_u, &tb_u}, {&ty_u}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < n_un; ++i) {
                TEST_ASSERT_EQUAL_UINT8(a_buf[1 + i] == b_buf[1 + i] ? 1 : 0, cmp_out[1 + i]);
            }
        }

        // 1f. S16 Clip at 4096 vectors (dl_pie_s16_clip)
        {
            constexpr int n = 4096 * 8;
            int16_t min_v = -300;
            int16_t max_v = 400;
            std::memset(y_buf, 0x5A, static_cast<size_t>(n) * sizeof(int16_t));
            TensorBase tx({1, n}, a_buf, kInExp, DATA_TYPE_INT16, false);
            TensorBase tmin({1}, &min_v, kInExp, DATA_TYPE_INT16, false);
            TensorBase tmax({1}, &max_v, kInExp, DATA_TYPE_INT16, false);
            TensorBase ty({1, n}, y_buf, kInExp, DATA_TYPE_INT16, false);
            module::Clip clip_s16("hwlp_clip_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
            clip_s16.run({&tx, &tmin, &tmax}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < n; ++i) {
                int16_t exp = std::max(min_v, std::min(max_v, a_buf[i]));
                TEST_ASSERT_EQUAL_INT16(exp, y_buf[i]);
            }
        }

        heap_caps_free(a_buf);
        heap_caps_free(b_buf);
        heap_caps_free(y_buf);
    }

    // 2. S8 Add (2x-unrolled n_n at 8193 vectors -> a5 = 4096, n_1 at 4097 vectors, unaligned) & S8 Clip
    {
        constexpr int n_2x = 8193 * 16; // 131,088 B; (a4 - 1) >> 1 = 4096
        auto *a_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, n_2x + 16, MALLOC_CAP_8BIT));
        auto *b_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, n_2x + 16, MALLOC_CAP_8BIT));
        auto *y_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, n_2x + 16, MALLOC_CAP_8BIT));
        TEST_ASSERT_NOT_NULL(a_buf);
        TEST_ASSERT_NOT_NULL(b_buf);
        TEST_ASSERT_NOT_NULL(y_buf);

        for (int i = 0; i < n_2x + 16; ++i) {
            a_buf[i] = static_cast<int8_t>(((i * 17) % 100) - 50);
            b_buf[i] = static_cast<int8_t>(((i * 23) % 100) - 50);
        }

        module::Add add_s8("hwlp_add_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);

        // 2a. Aligned 2x-unrolled n_n (8193 vectors -> a5 = 4096)
        std::memset(y_buf, 0x5A, n_2x);
        {
            TensorBase ta({1, n_2x}, a_buf, -4, DATA_TYPE_INT8, false);
            TensorBase tb({1, n_2x}, b_buf, -4, DATA_TYPE_INT8, false);
            TensorBase ty({1, n_2x}, y_buf, -4, DATA_TYPE_INT8, false);
            add_s8.run({&ta, &tb}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < n_2x; ++i) {
                TEST_ASSERT_EQUAL_INT8(elemwise_sat_add<int8_t>(a_buf[i], b_buf[i]), y_buf[i]);
            }
        }

        // 2b. Aligned n_1 (4097 vectors -> a5 = 4096) & unaligned n_n (4097*16 + 5 -> loop count = 4096)
        {
            constexpr int n_n1 = 4097 * 16;
            std::memset(y_buf, 0x5A, n_n1);
            TensorBase ta({1, n_n1}, a_buf, -4, DATA_TYPE_INT8, false);
            TensorBase tb1({1, 1}, b_buf, -4, DATA_TYPE_INT8, false);
            TensorBase ty({1, n_n1}, y_buf, -4, DATA_TYPE_INT8, false);
            add_s8.run({&ta, &tb1}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < n_n1; ++i) {
                TEST_ASSERT_EQUAL_INT8(elemwise_sat_add<int8_t>(a_buf[i], b_buf[0]), y_buf[i]);
            }

            constexpr int n_un = 4097 * 16 + 5;
            std::memset(y_buf + 3, 0x5A, n_un);
            TensorBase ta_u({1, n_un}, a_buf + 1, -4, DATA_TYPE_INT8, false);
            TensorBase tb_u({1, n_un}, b_buf + 2, -4, DATA_TYPE_INT8, false);
            TensorBase ty_u({1, n_un}, y_buf + 3, -4, DATA_TYPE_INT8, false);
            add_s8.run({&ta_u, &tb_u}, {&ty_u}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < n_un; ++i) {
                TEST_ASSERT_EQUAL_INT8(elemwise_sat_add<int8_t>(a_buf[1 + i], b_buf[2 + i]), y_buf[3 + i]);
            }
        }

        // 2c. S8 Clip at 4096 vectors (dl_pie_s8_clip)
        {
            constexpr int n_clip = 4096 * 16;
            int8_t min_v = -20;
            int8_t max_v = 25;
            std::memset(y_buf, 0x5A, n_clip);
            TensorBase tx({1, n_clip}, a_buf, -4, DATA_TYPE_INT8, false);
            TensorBase tmin({1}, &min_v, -4, DATA_TYPE_INT8, false);
            TensorBase tmax({1}, &max_v, -4, DATA_TYPE_INT8, false);
            TensorBase ty({1, n_clip}, y_buf, -4, DATA_TYPE_INT8, false);
            module::Clip clip_s8("hwlp_clip_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
            clip_s8.run({&tx, &tmin, &tmax}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
            for (int i = 0; i < n_clip; ++i) {
                int8_t exp = std::max(min_v, std::min(max_v, a_buf[i]));
                TEST_ASSERT_EQUAL_INT8(exp, y_buf[i]);
            }
        }

        heap_caps_free(a_buf);
        heap_caps_free(b_buf);
        heap_caps_free(y_buf);
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}
