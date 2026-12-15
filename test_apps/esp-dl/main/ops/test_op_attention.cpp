#include "dl_module_attention.hpp"
#include "dl_module_lut.hpp"
#include "dl_module_streaming_cache.hpp"
#include "esp_log.h"
#include "unity.h"
#include <cstdint>
#include <cstring>
#include <vector>

static const char *TAG = "TEST OP ATTENTION";

using namespace dl;

TEST_CASE("Test dl module API: StreamingCache reset()", "[op][streaming_cache]")
{
    ESP_LOGI(TAG, "Test dl module API: StreamingCache reset()");
    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    TensorBase *input = new TensorBase({1, 2, 4, 4}, nullptr, 0, DATA_TYPE_INT8);
    TensorBase *output = new TensorBase({1, 3, 4, 4}, nullptr, 0, DATA_TYPE_INT8);

    module::Module *streaming_cache_op =
        new module::StreamingCache("streaming_cache", 2, 1, MODULE_NON_INPLACE, QUANT_TYPE_NONE);

    // First run
    memset(input->get_element_ptr(), 5, input->get_bytes());
    streaming_cache_op->run(input, output);

    int8_t *output_data_first = new int8_t[output->get_size()];
    memcpy(output_data_first, output->get_element_ptr(), output->get_bytes());

    // Second run without reset - cache should be updated
    memset(input->get_element_ptr(), 10, input->get_bytes());
    streaming_cache_op->run(input, output);

    int8_t *output_data_second = new int8_t[output->get_size()];
    memcpy(output_data_second, output->get_element_ptr(), output->get_bytes());

    // Verify that outputs are different (cache was updated)
    TEST_ASSERT_EQUAL(true, memcmp(output_data_first, output_data_second, output->get_bytes()) != 0);

    // Reset cache
    streaming_cache_op->reset();

    // Third run after reset - output should match first run pattern (cache cleared)
    memset(input->get_element_ptr(), 5, input->get_bytes());
    streaming_cache_op->run(input, output);

    int8_t *output_data_after_reset = new int8_t[output->get_size()];
    memcpy(output_data_after_reset, output->get_element_ptr(), output->get_bytes());

    TEST_ASSERT_EQUAL(true, memcmp(output_data_first, output_data_after_reset, output->get_bytes()) == 0);

    // Verify that first frame has zeros (from reset cache)
    // for (int i = 0; i < 16; i++) {
    //     TEST_ASSERT_EQUAL(0, output_data_after_reset[i]);
    // }

    delete input;
    delete output;
    delete streaming_cache_op;
    delete[] output_data_first;
    delete[] output_data_second;
    delete[] output_data_after_reset;

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

TEST_CASE("Test dl module API: StreamingCache multi-frame slices", "[op][streaming_cache]")
{
    TensorBase input({1, 2, 2, 2}, nullptr, 0, DATA_TYPE_INT16);
    TensorBase output({1, 2, 4, 2}, nullptr, 0, DATA_TYPE_INT16);
    module::StreamingCache cache("streaming_cache_axis2", 3, 2, MODULE_NON_INPLACE, QUANT_TYPE_NONE);
    int16_t *input_values = input.get_element_ptr<int16_t>();
    for (int index = 0; index < input.get_size(); ++index) {
        input_values[index] = index + 1;
    }
    cache.run(&input, &output);
    const int16_t expected_first[] = {0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 0, 5, 6, 7, 8};
    TEST_ASSERT_EQUAL_INT16_ARRAY(expected_first, output.get_element_ptr<int16_t>(), 16);
    for (int index = 0; index < input.get_size(); ++index) {
        input_values[index] = index + 11;
    }
    cache.run(&input, &output);
    const int16_t expected_second[] = {1, 2, 3, 4, 11, 12, 13, 14, 5, 6, 7, 8, 15, 16, 17, 18};
    TEST_ASSERT_EQUAL_INT16_ARRAY(expected_second, output.get_element_ptr<int16_t>(), 16);
}

TEST_CASE("Test dl module API: StreamingCache single slice multi-frame", "[op][streaming_cache]")
{
    TensorBase input({2, 2}, nullptr, 0, DATA_TYPE_INT16);
    TensorBase output({4, 2}, nullptr, 0, DATA_TYPE_INT16);
    module::StreamingCache cache("streaming_cache_axis0", 3, 0, MODULE_NON_INPLACE, QUANT_TYPE_NONE);
    const int16_t first_input[] = {1, 2, 3, 4};
    memcpy(input.get_element_ptr<int16_t>(), first_input, sizeof(first_input));
    cache.run(&input, &output);
    const int16_t expected_first[] = {0, 0, 0, 0, 1, 2, 3, 4};
    TEST_ASSERT_EQUAL_INT16_ARRAY(expected_first, output.get_element_ptr<int16_t>(), 8);
    const int16_t second_input[] = {5, 6, 7, 8};
    memcpy(input.get_element_ptr<int16_t>(), second_input, sizeof(second_input));
    cache.run(&input, &output);
    const int16_t expected_second[] = {1, 2, 3, 4, 5, 6, 7, 8};
    TEST_ASSERT_EQUAL_INT16_ARRAY(expected_second, output.get_element_ptr<int16_t>(), 8);
}

TEST_CASE("Test dl module API: LUT runtime modes", "[op][lut]")
{
    struct LutCase {
        const char *name;
        quant_type_t quant;
        dtype_t dtype;
        int table_size;
    };
    const LutCase cases[] = {
        {"int8", QUANT_TYPE_SYMM_8BIT, DATA_TYPE_INT8, 256},
        {"int16_step16", QUANT_TYPE_SYMM_16BIT, DATA_TYPE_INT16, 4097},
        {"int16_step1", QUANT_TYPE_SYMM_16BIT, DATA_TYPE_INT16, 65537},
    };
    // Sizes cover:
    //   - tiny inputs that cannot be split at all (1..15)
    //   - the first size at which INT16 / INT8 splits succeed (16 / 32)
    //   - odd sizes whose dual-core tail is not a multiple of the SIMD chunk
    //     (17, 33, 65, 129, 4097, 8193)
    //   - INT16 step=1 AUTO threshold crossing (< 2048 vs >= 2048)
    //   - INT8 / INT16 step>=2 AUTO threshold crossing (< 8192 vs >= 8192)
    const int sizes[] = {1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 1011, 1024, 2048, 4097, 8192, 8193};

    for (const LutCase &cfg : cases) {
        TensorBase *table = new TensorBase({cfg.table_size}, nullptr, 0, cfg.dtype);
        if (cfg.dtype == DATA_TYPE_INT8) {
            int8_t *ptr = static_cast<int8_t *>(table->get_element_ptr());
            for (int i = 0; i < cfg.table_size; i++) {
                ptr[i] = static_cast<int8_t>(i * 109 + 37);
            }
        } else {
            int16_t *ptr = static_cast<int16_t *>(table->get_element_ptr());
            for (int i = 0; i < cfg.table_size; i++) {
                ptr[i] = static_cast<int16_t>(i * 109 + 37);
            }
        }
        const int step_val = cfg.dtype == DATA_TYPE_INT16 ? 65536 / (cfg.table_size - 1) : 0;

        for (int size : sizes) {
            TensorBase *input = new TensorBase({size}, nullptr, 0, cfg.dtype);
            TensorBase *single = new TensorBase({size}, nullptr, 0, cfg.dtype);
            TensorBase *multi = new TensorBase({size}, nullptr, 0, cfg.dtype);
            TensorBase *automatic = new TensorBase({size}, nullptr, 0, cfg.dtype);
            TensorBase *reference = new TensorBase({size}, nullptr, 0, cfg.dtype);

            if (cfg.dtype == DATA_TYPE_INT8) {
                int8_t *ptr = static_cast<int8_t *>(input->get_element_ptr());
                for (int i = 0; i < size; i++) {
                    ptr[i] = static_cast<int8_t>(i * 73 + 19);
                }
                // Independent reference: call the base kernel directly on the
                // raw buffers. If the module were to mis-wire size/step/table,
                // this reference would still be correct.
                dl::base::lut_s8(static_cast<int8_t *>(reference->get_element_ptr()),
                                 ptr,
                                 size,
                                 static_cast<int8_t *>(table->get_element_ptr()));
            } else {
                int16_t *ptr = static_cast<int16_t *>(input->get_element_ptr());
                for (int i = 0; i < size; i++) {
                    ptr[i] = static_cast<int16_t>(i * 1009 + 313);
                }
                dl::base::lut_s16_nearest_neighbor(static_cast<int16_t *>(reference->get_element_ptr()),
                                                   ptr,
                                                   size,
                                                   static_cast<int16_t *>(table->get_element_ptr()),
                                                   step_val);
            }

            module::LUT lut("lut", MODULE_NON_INPLACE, cfg.quant);
            lut.run({input, table}, {single}, RUNTIME_MODE_SINGLE_CORE);
            lut.run({input, table}, {multi}, RUNTIME_MODE_MULTI_CORE);
            lut.run({input, table}, {automatic}, RUNTIME_MODE_AUTO);

            const int bytes = single->get_bytes();
            TEST_ASSERT_EQUAL_MEMORY(reference->get_element_ptr(), single->get_element_ptr(), bytes);
            TEST_ASSERT_EQUAL_MEMORY(reference->get_element_ptr(), multi->get_element_ptr(), bytes);
            TEST_ASSERT_EQUAL_MEMORY(reference->get_element_ptr(), automatic->get_element_ptr(), bytes);

            delete input;
            delete single;
            delete multi;
            delete automatic;
            delete reference;
        }
        delete table;
    }
}

TEST_CASE("Test dl module API: Attention runtime modes", "[op][attention]")
{
    constexpr int H = 4;
    constexpr int Lq = 17;
    constexpr int Lk = 19;
    constexpr int D = 16;
    const std::vector<int> q_shape = {1, H, Lq, D};
    const std::vector<int> kv_shape = {1, H, Lk, D};
    std::vector<int8_t> q_data(static_cast<size_t>(H * Lq * D));
    std::vector<int8_t> k_data(static_cast<size_t>(H * Lk * D));
    std::vector<int8_t> v_data(static_cast<size_t>(H * Lk * D));
    for (size_t i = 0; i < q_data.size(); ++i) {
        q_data[i] = static_cast<int8_t>(static_cast<int>((i * 13 + 7) % 31) - 15);
    }
    for (size_t i = 0; i < k_data.size(); ++i) {
        k_data[i] = static_cast<int8_t>(static_cast<int>((i * 17 + 3) % 29) - 14);
        v_data[i] = static_cast<int8_t>(static_cast<int>((i * 19 + 11) % 63) - 31);
    }

    const auto run = [&](runtime_mode_t mode) {
        TensorBase q(q_shape, q_data.data(), -6, DATA_TYPE_INT8);
        TensorBase k(kv_shape, k_data.data(), -6, DATA_TYPE_INT8);
        TensorBase v(kv_shape, v_data.data(), -5, DATA_TYPE_INT8);
        TensorBase output(q_shape, nullptr, -5, DATA_TYPE_INT8);
        TEST_ASSERT_NOT_NULL(output.data);
        module::Attention attention(
            "attention", false, 0.f, false, AttentionLayout::BHND, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        attention.run({&q, &k, &v}, {&output}, mode);
        const int8_t *data = static_cast<const int8_t *>(output.data);
        return std::vector<int8_t>(data, data + output.get_size());
    };

    const std::vector<int8_t> single = run(RUNTIME_MODE_SINGLE_CORE);
    const std::vector<int8_t> multi = run(RUNTIME_MODE_MULTI_CORE);
    const std::vector<int8_t> automatic = run(RUNTIME_MODE_AUTO);
    TEST_ASSERT_EQUAL_INT8_ARRAY(single.data(), multi.data(), static_cast<int>(single.size()));
    TEST_ASSERT_EQUAL_INT8_ARRAY(single.data(), automatic.data(), static_cast<int>(single.size()));

    TEST_ASSERT_NULL(module::Attention::deserialize(nullptr, "attention"));

    TensorBase q(q_shape, q_data.data(), -6, DATA_TYPE_INT8);
    TensorBase k(kv_shape, k_data.data(), -6, DATA_TYPE_INT8);
    TensorBase v(kv_shape, v_data.data(), -5, DATA_TYPE_INT8);
    TensorBase output(q_shape, nullptr, -5, DATA_TYPE_INT8);
    module::Attention attention(
        "attention", false, 0.f, false, AttentionLayout::BHND, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);

    std::memset(output.data, 0x5a, output.get_bytes());
    attention.run({&q, &k}, {&output}, RUNTIME_MODE_SINGLE_CORE);
    for (int i = 0; i < output.get_size(); ++i) {
        TEST_ASSERT_EQUAL_INT8(0, output.get_element_ptr<int8_t>()[i]);
    }

    std::memset(output.data, 0x5a, output.get_bytes());
    attention.run({&q, &k, &v, &q, &k}, {&output}, RUNTIME_MODE_SINGLE_CORE);
    for (int i = 0; i < output.get_size(); ++i) {
        TEST_ASSERT_EQUAL_INT8(0, output.get_element_ptr<int8_t>()[i]);
    }
}
