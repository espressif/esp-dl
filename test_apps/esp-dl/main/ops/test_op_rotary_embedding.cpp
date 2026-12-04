#include "dl_module_rotary_embedding.hpp"
#include "unity.h"
#include <climits>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace dl;

static __attribute__((noinline)) void test_rope_s8_int_min_and_contract()
{
    // Pure INT8 SIMD (D=32, half=16) with x2 == INT8_MIN (-128), cos == 0, sin == 127:
    // exact -(-128) * 127 = +16256; shifted right by 7 with HALF_EVEN gives +127.
    alignas(16) int8_t x_s8[32] = {0};
    alignas(16) int8_t cos_s8[16] = {0};
    alignas(16) int8_t sin_s8[16] = {0};
    alignas(16) int8_t y_s8[32] = {0};
    for (int k = 0; k < 16; ++k) {
        x_s8[16 + k] = -128;
        sin_s8[k] = 127;
    }
    TensorBase x_tensor({1, 1, 1, 32}, x_s8, -7, DATA_TYPE_INT8, false);
    TensorBase cos_tensor({1, 1, 16}, cos_s8, -7, DATA_TYPE_INT8, false);
    TensorBase sin_tensor({1, 1, 16}, sin_s8, -7, DATA_TYPE_INT8, false);
    TensorBase y_tensor({1, 1, 1, 32}, y_s8, -7, DATA_TYPE_INT8, false);
    module::RotaryEmbedding rope_s8("rope_s8", 0, 0, 0, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
    rope_s8.run({&x_tensor, &cos_tensor, &sin_tensor}, {&y_tensor});
    for (int k = 0; k < 16; ++k) {
        TEST_ASSERT_EQUAL_INT8(127, y_s8[k]);
        TEST_ASSERT_EQUAL_INT8(0, y_s8[16 + k]);
    }

    // Output Y aliasing cos_cache must be rejected without zeroing cos_cache.
    cos_s8[0] = 42;
    TensorBase aliased_y({1, 1, 1, 32}, cos_s8, -7, DATA_TYPE_INT8, false);
    rope_s8.run({&x_tensor, &cos_tensor, &sin_tensor}, {&aliased_y});
    TEST_ASSERT_EQUAL_INT8(42, cos_s8[0]);
}

static __attribute__((noinline)) void test_rope_quant_type_mismatch()
{
    // quant_type mismatch (S8 module fed FLOAT tensors) must zero Y.
    float xf[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float cf[2] = {1.0f, 1.0f};
    float sf[2] = {0.0f, 0.0f};
    float yf[4] = {9.0f, 9.0f, 9.0f, 9.0f};
    TensorBase xf_t({1, 1, 1, 4}, xf, 0, DATA_TYPE_FLOAT, false);
    TensorBase cf_t({1, 1, 2}, cf, 0, DATA_TYPE_FLOAT, false);
    TensorBase sf_t({1, 1, 2}, sf, 0, DATA_TYPE_FLOAT, false);
    TensorBase yf_t({1, 1, 1, 4}, yf, 0, DATA_TYPE_FLOAT, false);
    module::RotaryEmbedding rope_s8("rope_s8", 0, 0, 0, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
    rope_s8.run({&xf_t, &cf_t, &sf_t}, {&yf_t});
    for (float v : yf) {
        TEST_ASSERT_EQUAL_FLOAT(0.0f, v);
    }
}

static __attribute__((noinline)) void test_rope_s16_int_min()
{
    // Pure INT16 SIMD (D=16, half=8) with x2 == INT16_MIN (-32768), cos == 0, sin == 32767:
    // exact -(-32768) * 32767 >> 15 == +32767.
    alignas(16) int16_t x_s16[16] = {0};
    alignas(16) int16_t cos_s16[8] = {0};
    alignas(16) int16_t sin_s16[8] = {0};
    alignas(16) int16_t y_s16[16] = {0};
    for (int k = 0; k < 8; ++k) {
        x_s16[8 + k] = -32768;
        sin_s16[k] = 32767;
    }
    TensorBase x_tensor({1, 1, 1, 16}, x_s16, -15, DATA_TYPE_INT16, false);
    TensorBase cos_tensor({1, 1, 8}, cos_s16, -15, DATA_TYPE_INT16, false);
    TensorBase sin_tensor({1, 1, 8}, sin_s16, -15, DATA_TYPE_INT16, false);
    TensorBase y_tensor({1, 1, 1, 16}, y_s16, -15, DATA_TYPE_INT16, false);
    module::RotaryEmbedding rope_s16("rope_s16", 0, 0, 0, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
    rope_s16.run({&x_tensor, &cos_tensor, &sin_tensor}, {&y_tensor});
    for (int k = 0; k < 8; ++k) {
        TEST_ASSERT_EQUAL_INT16(32767, y_s16[k]);
        TEST_ASSERT_EQUAL_INT16(0, y_s16[8 + k]);
    }
}

TEST_CASE("Test RotaryEmbedding runtime contract and INT_MIN SIMD", "[op][rotary_embedding]")
{
    test_rope_s8_int_min_and_contract();
    test_rope_quant_type_mismatch();
    test_rope_s16_int_min();
}
