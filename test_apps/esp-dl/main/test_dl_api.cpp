#include "dl_model_base.hpp"
#include "dl_model_context.hpp"
#include "dl_module_concat.hpp"
#include "dl_module_creator.hpp"
#include "dl_module_elemwise.hpp"
#include "dl_module_relu.hpp"
#include "esp_log.h"
#include "esp_timer.h"
#include "fbs_loader.hpp"
#include "unity.h"
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

static const char *TAG = "TEST DL MODEL";

using namespace dl;

uint8_t key[16] = {0x8a, 0x7f, 0xc9, 0x61, 0xe4, 0xe6, 0xff, 0x0a, 0xd2, 0x64, 0x36, 0x95, 0x28, 0x75, 0xae, 0x4a};

TEST_CASE("Test dl model API: load()", "[api]")
{
    ESP_LOGI(TAG, "Test dl model API: load()");
    int internal_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL);
    int psram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT | MALLOC_CAP_SPIRAM);
    Model *model = new Model("model", 0, fbs::MODEL_LOCATION_IN_FLASH_PARTITION, 0, MEMORY_MANAGER_GREEDY, key);
    delete model;
    module::ModuleCreator::get_instance()->clear();

    int internal_ram_size_second = heap_caps_get_free_size(MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL);
    fbs::FbsLoader *fbs_loader = new fbs::FbsLoader("model", fbs::MODEL_LOCATION_IN_FLASH_PARTITION);
    fbs::FbsModel *fbs_model = fbs_loader->load(0, key);
    Model *model2 = new Model(fbs_model);
    delete model2;
    delete fbs_loader;
    delete fbs_model;
    module::ModuleCreator::get_instance()->clear();

    int internal_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT | MALLOC_CAP_INTERNAL);
    int psram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT | MALLOC_CAP_SPIRAM);

    ESP_LOGI(TAG,
             "internal ram size before: %d, second: %d, end:%d",
             internal_ram_size_before,
             internal_ram_size_second,
             internal_ram_size_end);
    ESP_LOGI(TAG, "psram size before: %d, end:%d", psram_size_before, psram_size_end);
    TEST_ASSERT_EQUAL(true, internal_ram_size_before - internal_ram_size_second < 1000);
    TEST_ASSERT_EQUAL(true, internal_ram_size_second == internal_ram_size_end);
    TEST_ASSERT_EQUAL(true, psram_size_before == psram_size_end);
}

TEST_CASE("Test dl model API: profile()", "[api]")
{
    ESP_LOGI(TAG, "Test dl model API: run()");
    Model *model = new Model("model", fbs::MODEL_LOCATION_IN_FLASH_PARTITION);
    delete model;

    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    model = new Model("model", fbs::MODEL_LOCATION_IN_FLASH_PARTITION);

    model->profile();
    model->minimize();
    model->profile_memory();
    delete model;

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before <= total_ram_size_end);
}

TEST_CASE("Test dl model API: run()", "[api]")
{
    ESP_LOGI(TAG, "Test dl model API: run()");
    Model *model = new Model("model", fbs::MODEL_LOCATION_IN_FLASH_PARTITION);
    delete model;

    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    dl::tool::Latency latency;
    for (int i = 0; i < 15; i++) {
        model = new Model("model", 0, fbs::MODEL_LOCATION_IN_FLASH_PARTITION, (i % 2) * 100000);

        latency.start();
        model->run();
        latency.end();
        printf("run:%ld ms\n", latency.get_period() / 1000);

        latency.start();
        model->run(3, 0);
        model->run(3, 1);
        model->run(3, 2);
        latency.end();
        printf("run stage by stage:%ld ms\n", latency.get_period() / 1000);
        delete model;
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

// Helper: fill model inputs with data from saved buffers, then run
static void fill_inputs_and_run(Model *model, const std::map<std::string, std::pair<uint8_t *, size_t>> &saved_inputs)
{
    std::map<std::string, TensorBase *> &model_inputs = model->get_inputs();
    for (auto &pair : model_inputs) {
        const std::string &name = pair.first;
        TensorBase *tensor = pair.second;
        auto it = saved_inputs.find(name);
        if (it != saved_inputs.end()) {
            memcpy(tensor->get_element_ptr(), it->second.first, it->second.second);
        }
    }
    model->run();
}

TEST_CASE("Test dl model API: reset()", "[api]")
{
    ESP_LOGI(TAG, "Test dl model API: reset()");

    Model *model = new Model("model", fbs::MODEL_LOCATION_IN_FLASH_PARTITION);
    std::map<std::string, std::pair<uint8_t *, size_t>> saved_input_data;
    std::map<std::string, TensorBase *> &model_inputs = model->get_inputs();
    for (auto &pair : model_inputs) {
        const std::string &input_name = pair.first;
        TensorBase *input_tensor = pair.second;
        input_tensor->rand();
        size_t bytes = input_tensor->get_bytes();
        uint8_t *buf = new uint8_t[bytes];
        memcpy(buf, input_tensor->get_element_ptr(), bytes);
        saved_input_data.emplace(input_name, std::make_pair(buf, bytes));
    }

    // First run with random inputs
    fill_inputs_and_run(model, saved_input_data);
    std::map<std::string, TensorBase *> &outputs = model->get_outputs();
    std::vector<uint8_t *> output_data_first_list;
    std::vector<size_t> output_bytes_list;
    int idx = 0;
    for (auto &pair : outputs) {
        TensorBase *tensor = pair.second;
        size_t bytes = tensor->get_bytes();
        uint8_t *first = new uint8_t[bytes];
        memcpy(first, tensor->get_element_ptr(), bytes);
        output_data_first_list.push_back(first);
        output_bytes_list.push_back(bytes);
        idx++;
    }

    // Second run without reset
    fill_inputs_and_run(model, saved_input_data);

    model->reset();

    // Third run after reset with same inputs - output should match first run
    fill_inputs_and_run(model, saved_input_data);

    idx = 0;
    for (auto &pair : outputs) {
        TensorBase *tensor = pair.second;
        size_t bytes = output_bytes_list[idx];
        const void *expected = output_data_first_list[idx];
        const void *actual = tensor->get_element_ptr();
        TEST_ASSERT_EQUAL_MESSAGE(0,
                                  memcmp(expected, actual, bytes),
                                  "Third run output does not match first run - reset() may not have cleared state");
        idx++;
    }

    for (auto p : output_data_first_list) {
        delete[] p;
    }
    output_data_first_list.clear();
    output_bytes_list.clear();

    for (auto &p : saved_input_data) {
        delete[] p.second.first;
    }
    saved_input_data.clear();
    delete model;
}

TEST_CASE("Test dl model context: root allocation rollback and arena reset", "[api]")
{
    ModelContext context;
    constexpr size_t root_bytes = 256;
#if CONFIG_SPIRAM
    TEST_ASSERT_TRUE(context.root_alloc(0, root_bytes));
    void *const old_root = context.get_psram_root();
    const size_t largest_free = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM);
    TEST_ASSERT_FALSE(context.root_alloc(0, largest_free + 16));
    TEST_ASSERT_EQUAL_PTR(old_root, context.get_psram_root());
#else
    TEST_ASSERT_TRUE(context.root_alloc(root_bytes, 0));
    void *const old_root = context.get_internal_root();
    const size_t largest_free = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL);
    TEST_ASSERT_FALSE(context.root_alloc(largest_free + 16, 0));
    TEST_ASSERT_EQUAL_PTR(old_root, context.get_internal_root());
#endif

    context.m_variables.push_back(new TensorBase({1}, old_root, 0, DATA_TYPE_INT8, false));
    const WorkspaceBindingId binding_id = context.create_workspace_binding("reset-check");
    context.bind_workspace(binding_id, old_root, root_bytes);
    context.reset_variable_arena();
    TEST_ASSERT_NULL(context.m_variables[0]);
    TEST_ASSERT_EQUAL_INT(0, context.get_workspace_binding_count());
    TEST_ASSERT_NULL(context.get_psram_root());
    TEST_ASSERT_NULL(context.get_internal_root());
}

TEST_CASE("Test dl module API: run()", "[api]")
{
    ESP_LOGI(TAG, "Test dl module API: run()");
    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    TensorBase *input1 = new TensorBase({1, 3, 64, 64}, nullptr, 0, DATA_TYPE_INT8);
    TensorBase *input2 = new TensorBase({1, 1, 1, 64}, nullptr, 0, DATA_TYPE_INT8);
    TensorBase *output = new TensorBase({1, 3, 64, 64}, nullptr, 0, DATA_TYPE_INT8);

    // input2 stays zero so the Add check below cannot saturate int8.
    input1->rand();

    // single input and single output
    module::Module *relu_op = new module::Relu("relu", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
    relu_op->run(input1, output);
    for (int i = 0; i < output->get_size(); i++) {
        int8_t in = input1->get_element<int8_t>(i);
        int8_t out = output->get_element<int8_t>(i);
        if (in > 0) {
            TEST_ASSERT_EQUAL(true, in == out);
        } else {
            TEST_ASSERT_EQUAL(true, out == 0);
        }
    }

    // multiple inputs and multiple outputs
    module::Module *add_op = new module::Add("add", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
    add_op->run({input1, input2}, {output});

    for (int i = 0; i < output->get_size(); i++) {
        int8_t in1 = input1->get_element<int8_t>(i);
        int8_t in2 = input2->get_element<int8_t>(i % 64);
        int8_t out = output->get_element<int8_t>(i);
        TEST_ASSERT_EQUAL(true, in1 + in2 == out);
    }

    delete input1;
    delete input2;
    delete output;
    delete relu_op;
    delete add_op;

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

template <typename T>
static void verify_concat_case(const std::vector<std::vector<int>> &shapes,
                               int axis,
                               dtype_t dtype,
                               quant_type_t quant_type)
{
    const size_t n_inputs = shapes.size();
    const int n_dims = static_cast<int>(shapes[0].size());
    const int norm_axis = axis < 0 ? axis + n_dims : axis;

    std::vector<std::unique_ptr<TensorBase>> owned_inputs;
    std::vector<TensorBase *> input_ptrs;
    owned_inputs.reserve(n_inputs);
    input_ptrs.reserve(n_inputs);

    for (size_t i = 0; i < n_inputs; ++i) {
        owned_inputs.emplace_back(new TensorBase(shapes[i], nullptr, 0, dtype));
        TensorBase *t = owned_inputs.back().get();
        T *ptr = t->get_element_ptr<T>();
        for (int idx = 0; idx < t->get_size(); ++idx) {
            const int v = static_cast<int>((i * 37 + static_cast<size_t>(idx) * 13 + 5) % 199) - 99;
            if constexpr (std::is_same<T, float>::value) {
                ptr[idx] = static_cast<float>(v) * 0.25f;
            } else {
                ptr[idx] = static_cast<T>(v);
            }
        }
        input_ptrs.push_back(t);
    }

    std::vector<std::vector<int>> input_shapes = shapes;
    module::Concat op("concat_test", axis, quant_type);
    std::vector<std::vector<int>> out_shapes = op.get_output_shape(input_shapes);
    TEST_ASSERT_EQUAL_INT(1, static_cast<int>(out_shapes.size()));

    TensorBase output(out_shapes[0], nullptr, 0, dtype);
    memset(output.get_element_ptr(), 0x5A, output.get_bytes());
    op.run(input_ptrs, {&output}, RUNTIME_MODE_SINGLE_CORE);

    int outer = 1;
    for (int d = 0; d < norm_axis; ++d) {
        outer *= shapes[0][d];
    }
    int inner = 1;
    for (int d = norm_axis + 1; d < n_dims; ++d) {
        inner *= shapes[0][d];
    }

    std::vector<T> expected;
    expected.reserve(output.get_size());
    for (int o = 0; o < outer; ++o) {
        for (size_t i = 0; i < n_inputs; ++i) {
            const int slice = shapes[i][norm_axis] * inner;
            const T *src = owned_inputs[i]->get_element_ptr<T>() + o * slice;
            expected.insert(expected.end(), src, src + slice);
        }
    }

    TEST_ASSERT_EQUAL_INT(static_cast<int>(expected.size()), output.get_size());
    TEST_ASSERT_EQUAL_INT(0, memcmp(expected.data(), output.get_element_ptr(), output.get_bytes()));
}

template <typename T>
static void verify_concat_suite(dtype_t dtype, quant_type_t quant_type)
{
    // Small copy_num = 1, 2, 3, 16 along last axis (positive and negative axis).
    verify_concat_case<T>({{1, 33, 1}, {1, 33, 1}}, 2, dtype, quant_type);
    verify_concat_case<T>({{1, 33, 2}, {1, 33, 2}}, -1, dtype, quant_type);
    verify_concat_case<T>({{1, 33, 3}, {1, 33, 3}}, 2, dtype, quant_type);
    verify_concat_case<T>({{1, 33, 16}, {1, 33, 16}}, 2, dtype, quant_type);

    // Mixed copy_num = 1, 2, 3, 16 in one Concat call (3 and 4 inputs).
    verify_concat_case<T>({{1, 17, 1}, {1, 17, 2}, {1, 17, 3}}, 2, dtype, quant_type);
    verify_concat_case<T>({{2, 9, 1}, {2, 9, 2}, {2, 9, 3}, {2, 9, 16}}, -1, dtype, quant_type);

    // Single outer iteration (loop_times == 1) and middle axis with copy_num == 1/2.
    verify_concat_case<T>({{1, 1, 1}, {1, 2, 1}, {1, 3, 1}}, 1, dtype, quant_type);
    verify_concat_case<T>({{4, 1, 2}, {4, 1, 2}}, 1, dtype, quant_type);

    // Many inputs (16 inputs) with small copy_num == 1.
    std::vector<std::vector<int>> many_shapes(16, {1, 8, 1});
    verify_concat_case<T>(many_shapes, 2, dtype, quant_type);
}

TEST_CASE("Test dl module API: Concat small copy and multi-input", "[api]")
{
    verify_concat_suite<int8_t>(DATA_TYPE_INT8, QUANT_TYPE_SYMM_8BIT);
    verify_concat_suite<int16_t>(DATA_TYPE_INT16, QUANT_TYPE_SYMM_16BIT);
    verify_concat_suite<float>(DATA_TYPE_FLOAT, QUANT_TYPE_FLOAT32);
}

TEST_CASE("Test dl tensor API: partial tile transpose", "[api]")
{
    struct TransposeShape {
        int batch;
        int rows;
        int columns;
    };
    const TransposeShape shapes[] = {
        {1, 256, 9}, {1, 9, 129}, {1, 16, 129}, {1, 17, 128}, {2, 17, 129}, {1, 7, 129}, {1, 8, 16}};
    for (const auto &shape : shapes) {
        TensorBase input({shape.batch, shape.rows, shape.columns}, nullptr, 0, DATA_TYPE_INT16);
        TensorBase output({shape.batch, shape.columns, shape.rows}, nullptr, 0, DATA_TYPE_INT16);
        int16_t *input_values = input.get_element_ptr<int16_t>();
        for (int index = 0; index < input.get_size(); ++index) {
            input_values[index] = static_cast<int16_t>(index % 101 - 50);
        }
        output.transpose(&input, {0, 2, 1});
        const int16_t *actual = output.get_element_ptr<int16_t>();
        for (int batch = 0; batch < shape.batch; ++batch) {
            for (int row = 0; row < shape.rows; ++row) {
                for (int column = 0; column < shape.columns; ++column) {
                    const int input_index = batch * shape.rows * shape.columns + row * shape.columns + column;
                    const int output_index = batch * shape.rows * shape.columns + column * shape.rows + row;
                    TEST_ASSERT_EQUAL_INT16(input_values[input_index], actual[output_index]);
                }
            }
        }
    }
}

TEST_CASE("Test PDL3 package: verify integrity", "[api]")
{
    ESP_LOGI(TAG, "Test PDL3 package: verify integrity");

    // The "model" partition is packed in the PDL3 format by default, verify it directly.
    fbs::FbsLoader loader("model", fbs::MODEL_LOCATION_IN_FLASH_PARTITION);

    int model_num = loader.get_model_num();
    ESP_LOGI(TAG, "model_num: %d", model_num);
    TEST_ASSERT_GREATER_THAN(0, model_num);

    if (loader.get_model_format() != fbs::FBS_FILE_FORMAT_PDL3) {
        ESP_LOGI(TAG, "model format is not PDL3");
        return;
    }

    uint32_t package_size = loader.get_package_size();
    ESP_LOGI(TAG, "package_size: %lu", (unsigned long)package_size);
    TEST_ASSERT_GREATER_THAN(0, package_size);

    char ver[16] = {0};
    TEST_ASSERT_EQUAL(ESP_OK, loader.get_package_version(ver, sizeof(ver)));
    ESP_LOGI(TAG, "package_version: %s", ver);
    // package_version is set by the build (see main/CMakeLists.txt).
    TEST_ASSERT_EQUAL_STRING("v1.0.0", ver);

    // The digest stored in the header must match the one recomputed from the package bytes.
    uint8_t stored[32];
    uint8_t calc[32];
    TEST_ASSERT_EQUAL(ESP_OK, loader.get_package_sha256(stored));
    TEST_ASSERT_EQUAL(ESP_OK, loader.calc_package_sha256(calc));
    TEST_ASSERT_EQUAL(0, memcmp(stored, calc, 32));

    TEST_ASSERT_EQUAL(true, loader.verify_package_sha256());
}

TEST_CASE("Test PDL3 package: non-PDL3 returns unsupported", "[api]")
{
    ESP_LOGI(TAG, "Test PDL3 package: non-PDL3 returns unsupported");

    // A non-PDL3 (EDL2) buffer should make all PDL3-specific interfaces report unsupported/default.
    std::vector<uint8_t> buf(64, 0);
    memcpy(buf.data(), "PDL2", 4);

    fbs::FbsLoader loader((const char *)buf.data(), fbs::MODEL_LOCATION_IN_FLASH_RODATA);

    TEST_ASSERT_EQUAL_UINT32(0, loader.get_package_size());

    char ver[16] = {0};
    TEST_ASSERT_EQUAL(ESP_ERR_NOT_SUPPORTED, loader.get_package_version(ver, sizeof(ver)));

    uint8_t sha[32];
    TEST_ASSERT_EQUAL(ESP_ERR_NOT_SUPPORTED, loader.get_package_sha256(sha));
    TEST_ASSERT_EQUAL(ESP_ERR_NOT_SUPPORTED, loader.calc_package_sha256(sha));
    TEST_ASSERT_EQUAL(false, loader.verify_package_sha256());
}
