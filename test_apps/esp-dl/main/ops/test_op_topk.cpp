#include "dl_module_top_k.hpp"
#include "unity.h"
#include <cmath>
#include <cstdint>
#include <vector>

using namespace dl;

static __attribute__((noinline)) void test_topk_int8_paths()
{
    const int8_t input_data[] = {1, 8, 2, 7, 3, 6, 4, 5};
    TensorBase input({1, 8}, input_data, 0, DATA_TYPE_INT8, false);

    TensorBase sorted_values({1, 4}, nullptr, 0, DATA_TYPE_INT8);
    TensorBase sorted_indices({1, 4}, nullptr, 0, DATA_TYPE_INT64);
    module::TopK sorted_topk(4, -1, 1, 1);
    sorted_topk.run({&input}, {&sorted_values, &sorted_indices});
    const int8_t expected_sorted_values[] = {8, 7, 6, 5};
    const int64_t expected_sorted_indices[] = {1, 3, 5, 7};
    for (int i = 0; i < 4; i++) {
        TEST_ASSERT_EQUAL_INT8(expected_sorted_values[i], sorted_values.get_element_ptr<int8_t>()[i]);
        TEST_ASSERT_EQUAL_INT(static_cast<int>(expected_sorted_indices[i]),
                              static_cast<int>(sorted_indices.get_element_ptr<int64_t>()[i]));
    }

    TensorBase int32_values({1, 3}, nullptr, 0, DATA_TYPE_INT8);
    TensorBase int32_indices({1, 3}, nullptr, 0, DATA_TYPE_INT32);
    const int64_t k_data[] = {3};
    TensorBase k_tensor({1}, k_data, 0, DATA_TYPE_INT64, false);
    module::TopK int32_topk(3, -1, 1, 1, nullptr, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
    int32_topk.run({&input, &k_tensor}, {&int32_values, &int32_indices});
    for (int i = 0; i < 3; i++) {
        TEST_ASSERT_EQUAL_INT8(expected_sorted_values[i], int32_values.get_element_ptr<int8_t>()[i]);
        TEST_ASSERT_EQUAL_INT(static_cast<int>(expected_sorted_indices[i]),
                              int32_indices.get_element_ptr<int32_t>()[i]);
    }

    TensorBase heap_values({1, 4}, nullptr, 0, DATA_TYPE_INT8);
    TensorBase heap_indices({1, 4}, nullptr, 0, DATA_TYPE_INT64);
    module::TopK heap_topk(4, -1, 1, 0);
    heap_topk.run({&input}, {&heap_values, &heap_indices});
    TEST_ASSERT_EQUAL_INT8(5, heap_values.get_element_ptr<int8_t>()[0]);
    TEST_ASSERT_EQUAL_INT(7, static_cast<int>(heap_indices.get_element_ptr<int64_t>()[0]));

    TensorBase counting_values({1, 5}, nullptr, 0, DATA_TYPE_INT8);
    TensorBase counting_indices({1, 5}, nullptr, 0, DATA_TYPE_INT64);
    module::TopK counting_topk(5, -1, 1, 0);
    counting_topk.run({&input}, {&counting_values, &counting_indices});
    const int8_t expected_counting_values[] = {8, 7, 6, 4, 5};
    const int64_t expected_counting_indices[] = {1, 3, 5, 6, 7};
    for (int i = 0; i < 5; i++) {
        TEST_ASSERT_EQUAL_INT8(expected_counting_values[i], counting_values.get_element_ptr<int8_t>()[i]);
        TEST_ASSERT_EQUAL_INT(static_cast<int>(expected_counting_indices[i]),
                              static_cast<int>(counting_indices.get_element_ptr<int64_t>()[i]));
    }
}

static __attribute__((noinline)) void test_topk_int16_unsorted()
{
    int16_t input16_data[32];
    for (int i = 0; i < 32; i++) {
        input16_data[i] = i;
    }
    TensorBase input16({1, 32}, input16_data, 0, DATA_TYPE_INT16, false);
    TensorBase nth_values({1, 20}, nullptr, 0, DATA_TYPE_INT16);
    TensorBase nth_indices({1, 20}, nullptr, 0, DATA_TYPE_INT64);
    module::TopK nth_topk(20, -1, 1, 0);
    nth_topk.run({&input16}, {&nth_values, &nth_indices});
    bool nth_seen[32] = {};
    for (int i = 0; i < 20; i++) {
        const int index = static_cast<int>(nth_indices.get_element_ptr<int64_t>()[i]);
        TEST_ASSERT_TRUE(index >= 12 && index < 32);
        TEST_ASSERT_FALSE(nth_seen[index]);
        TEST_ASSERT_EQUAL_INT(index, nth_values.get_element_ptr<int16_t>()[i]);
        nth_seen[index] = true;
    }

    TensorBase full_values({1, 25}, nullptr, 0, DATA_TYPE_INT16);
    TensorBase full_indices({1, 25}, nullptr, 0, DATA_TYPE_INT64);
    module::TopK full_topk(25, -1, 1, 0);
    full_topk.run({&input16}, {&full_values, &full_indices});
    bool full_seen[32] = {};
    for (int i = 0; i < 25; i++) {
        const int index = static_cast<int>(full_indices.get_element_ptr<int64_t>()[i]);
        TEST_ASSERT_TRUE(index >= 7 && index < 32);
        TEST_ASSERT_FALSE(full_seen[index]);
        TEST_ASSERT_EQUAL_INT(index, full_values.get_element_ptr<int16_t>()[i]);
        full_seen[index] = true;
    }
}

static __attribute__((noinline)) void test_topk_int16_ties()
{
    int16_t tie16_data[32];
    for (int i = 0; i < 32; i++) {
        tie16_data[i] = static_cast<int16_t>((i % 4) * 10);
    }
    TensorBase tie16_input({1, 32}, tie16_data, 0, DATA_TYPE_INT16, false);
    TensorBase full_sorted_values({1, 25}, nullptr, 0, DATA_TYPE_INT16);
    TensorBase full_sorted_indices({1, 25}, nullptr, 0, DATA_TYPE_INT64);
    module::TopK full_sorted_topk(25, -1, 1, 1);
    full_sorted_topk.run({&tie16_input}, {&full_sorted_values, &full_sorted_indices});
    int pos = 0;
    for (int bucket = 3; bucket >= 0 && pos < 25; bucket--) {
        for (int idx = bucket; idx < 32 && pos < 25; idx += 4) {
            TEST_ASSERT_EQUAL_INT16(bucket * 10, full_sorted_values.get_element_ptr<int16_t>()[pos]);
            TEST_ASSERT_EQUAL_INT(idx, static_cast<int>(full_sorted_indices.get_element_ptr<int64_t>()[pos]));
            pos++;
        }
    }
}

static __attribute__((noinline)) void test_topk_argbest()
{
    // k == 1 with inner > 1 (axis = 1 on [1, 4, 3]): exercises in-place argbest accumulation and tie-breaking.
    const int8_t argbest_data[] = {
        3,
        9,
        1,
        7,
        9,
        4,
        7,
        2,
        8,
        5,
        9,
        8,
    };
    TensorBase argbest_input({1, 4, 3}, argbest_data, 0, DATA_TYPE_INT8, false);
    TensorBase argbest_values({1, 1, 3}, nullptr, 0, DATA_TYPE_INT8);
    TensorBase argbest_indices({1, 1, 3}, nullptr, 0, DATA_TYPE_INT64);
    module::TopK argbest_topk(1, 1, 1, 1);
    argbest_topk.run({&argbest_input}, {&argbest_values, &argbest_indices});
    const int8_t expected_argbest_values[] = {7, 9, 8};
    const int expected_argbest_indices[] = {1, 0, 2};
    for (int i = 0; i < 3; i++) {
        TEST_ASSERT_EQUAL_INT8(expected_argbest_values[i], argbest_values.get_element_ptr<int8_t>()[i]);
        TEST_ASSERT_EQUAL_INT(expected_argbest_indices[i],
                              static_cast<int>(argbest_indices.get_element_ptr<int64_t>()[i]));
    }
}

static __attribute__((noinline)) void test_topk_contracts()
{
    module::TopK invalid_k_topk(10, -1, 1, 1);
    std::vector<std::vector<int>> shapes = {{1, 4}};
    TEST_ASSERT_TRUE(invalid_k_topk.get_output_shape(shapes).empty());

    const int8_t in_data[] = {1, 2, 3, 4};
    int8_t val_data[] = {9, 9};
    int64_t idx_data[] = {7, 7};
    TensorBase in_tensor({1, 4}, in_data, 0, DATA_TYPE_INT8, false);
    TensorBase val_tensor({1, 2}, val_data, 0, DATA_TYPE_INT8, false);
    TensorBase idx_tensor({1, 2}, idx_data, 0, DATA_TYPE_INT64, false);
    invalid_k_topk.run({&in_tensor}, {&val_tensor, &idx_tensor});
    for (int i = 0; i < 2; i++) {
        TEST_ASSERT_EQUAL_INT8(0, val_data[i]);
        TEST_ASSERT_EQUAL_INT(0, static_cast<int>(idx_data[i]));
    }

    // Aliasing input X and output Values must be rejected without corrupting X.
    module::TopK valid_topk(2, -1, 1, 1);
    int8_t aliased_in[] = {4, 3, 2, 1};
    int64_t aliased_idx[] = {9, 9};
    TensorBase aliased_in_tensor({1, 4}, aliased_in, 0, DATA_TYPE_INT8, false);
    TensorBase aliased_val_tensor({1, 2}, aliased_in, 0, DATA_TYPE_INT8, false);
    TensorBase aliased_idx_tensor({1, 2}, aliased_idx, 0, DATA_TYPE_INT64, false);
    valid_topk.run({&aliased_in_tensor}, {&aliased_val_tensor, &aliased_idx_tensor});
    TEST_ASSERT_EQUAL_INT8(4, aliased_in[0]);
    TEST_ASSERT_EQUAL_INT8(3, aliased_in[1]);
    TEST_ASSERT_EQUAL_INT(0, static_cast<int>(aliased_idx[0]));
    TEST_ASSERT_EQUAL_INT(0, static_cast<int>(aliased_idx[1]));

    // Values and Indices sharing one buffer must also be rejected, and the
    // whole shared span must be zeroed: the int32 Indices view is wider than
    // the int8 Values view, so zeroing only one view would leave stale bytes.
    int32_t shared_output_buffer[] = {0x11111111, 0x22222222};
    TensorBase shared_val_tensor({1, 2}, shared_output_buffer, 0, DATA_TYPE_INT8, false);
    TensorBase shared_idx_tensor({1, 2}, shared_output_buffer, 0, DATA_TYPE_INT32, false);
    valid_topk.run({&aliased_in_tensor}, {&shared_val_tensor, &shared_idx_tensor});
    TEST_ASSERT_EQUAL_INT(0, shared_output_buffer[0]);
    TEST_ASSERT_EQUAL_INT(0, shared_output_buffer[1]);
}

TEST_CASE("Test TopK sorted attribute", "[op][topk]")
{
    test_topk_int8_paths();
    test_topk_int16_unsorted();
    test_topk_int16_ties();
    test_topk_argbest();
    test_topk_contracts();
}
