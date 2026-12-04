#include "dl_module_inverse_sigmoid.hpp"
#include "unity.h"
#include <cmath>
#include <vector>

using namespace dl;

TEST_CASE("Test InverseSigmoid runtime contract", "[op][inverse_sigmoid]")
{
    const float input_data[] = {-0.5f, 0.5f, 1.5f};
    float output_data[] = {123.0f, 123.0f, 123.0f};
    TensorBase input({3}, input_data, 0, DATA_TYPE_FLOAT, false);
    TensorBase output({3}, output_data, 0, DATA_TYPE_FLOAT, false);

    module::InverseSigmoid valid("inverse_sigmoid", 0.1f, MODULE_NON_INPLACE, QUANT_TYPE_FLOAT32);
    valid.run(&input, &output);
    const float expected_bound = logf(10.0f);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, -expected_bound, output_data[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, output_data[1]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, expected_bound, output_data[2]);

    for (float &value : output_data) {
        value = 123.0f;
    }
    module::InverseSigmoid default_quant("default_quant", 0.1f);
    default_quant.run(&input, &output);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, -expected_bound, output_data[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, output_data[1]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, expected_bound, output_data[2]);

    float inplace_data[] = {-0.5f, 0.5f, 1.5f};
    TensorBase inplace_tensor({3}, inplace_data, 0, DATA_TYPE_FLOAT, false);
    module::InverseSigmoid inplace_op("inplace_op", 0.1f, MODULE_INPLACE_CHANGED_BUFFER, QUANT_TYPE_FLOAT32);
    inplace_op.run(&inplace_tensor, &inplace_tensor);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, -expected_bound, inplace_data[0]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, 0.0f, inplace_data[1]);
    TEST_ASSERT_FLOAT_WITHIN(1e-6f, expected_bound, inplace_data[2]);

    for (float &value : output_data) {
        value = 123.0f;
    }
    module::InverseSigmoid invalid_eps("invalid_eps", 0.0f, MODULE_NON_INPLACE, QUANT_TYPE_FLOAT32);
    std::vector<std::vector<int>> shapes = {{3}};
    TEST_ASSERT_TRUE(invalid_eps.get_output_shape(shapes).empty());
    invalid_eps.run(&input, &output);
    for (float value : output_data) {
        TEST_ASSERT_EQUAL_FLOAT(0.0f, value);
    }

    for (float &value : output_data) {
        value = 123.0f;
    }
    module::InverseSigmoid wrong_quant_type("wrong_quant_type", 0.1f, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
    wrong_quant_type.run(&input, &output);
    for (float value : output_data) {
        TEST_ASSERT_EQUAL_FLOAT(0.0f, value);
    }

    for (float &value : output_data) {
        value = 123.0f;
    }
    valid.run({&input, &input}, {&output});
    for (float value : output_data) {
        TEST_ASSERT_EQUAL_FLOAT(0.0f, value);
    }

    float mismatched_shape_data[] = {123.0f, 123.0f, 123.0f};
    TensorBase mismatched_shape_output({1, 3}, mismatched_shape_data, 0, DATA_TYPE_FLOAT, false);
    valid.run(&input, &mismatched_shape_output);
    for (float value : mismatched_shape_data) {
        TEST_ASSERT_EQUAL_FLOAT(0.0f, value);
    }

    std::vector<std::vector<int>> non_positive_shapes = {{0, 3}};
    TEST_ASSERT_TRUE(valid.get_output_shape(non_positive_shapes).empty());
}
