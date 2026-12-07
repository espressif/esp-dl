#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdint.h>
#include <type_traits>

#include "dl_memory_manager_greedy.hpp"
#include "dl_model_base.hpp"
#include "dl_module_creator.hpp"
#include "fbs_model.hpp"

static const char *TAG = "dl::Model";

// A zero-element initializer is an optional input the exporter still emitted.
// PyTorch writes the ONNX Resize `roi` input as shape [0]. TensorBase requires
// every dimension to be positive, so get_parameter() cannot build that tensor.
// A weight that failed for any other reason still has a positive shape.
static bool initializer_has_no_elements(fbs::FbsModel *fbs_model, const std::string &name)
{
    const std::vector<int> shape = fbs_model->get_tensor_shape(name);
    for (int dim : shape) {
        if (dim == 0) {
            return true;
        }
    }
    return false;
}

namespace {

template <typename T>
bool topk_is_nan(T value)
{
    if constexpr (std::is_same_v<T, float>) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & UINT32_C(0x7fffffff)) > UINT32_C(0x7f800000);
    } else if constexpr (std::is_same_v<T, double>) {
        uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits & UINT64_C(0x7fffffffffffffff)) > UINT64_C(0x7ff0000000000000);
    } else {
        return false;
    }
}

template <typename T>
bool topk_value_equal(
    dl::TensorBase *output, dl::TensorBase *output_gt, int output_index, int output_gt_index, float epsilon)
{
    const T *output_data = static_cast<const T *>(output->get_element_ptr());
    const T *output_gt_data = static_cast<const T *>(output_gt->get_element_ptr());
    if constexpr (std::is_floating_point_v<T>) {
        const bool output_nan = topk_is_nan(output_data[output_index]);
        const bool output_gt_nan = topk_is_nan(output_gt_data[output_gt_index]);
        if (output_nan || output_gt_nan) {
            return output_nan && output_gt_nan;
        }
    }
    return std::fabs(static_cast<double>(output_data[output_index]) - output_gt_data[output_gt_index]) <= epsilon;
}

bool topk_value_equal(
    dl::TensorBase *output, dl::TensorBase *output_gt, int output_index, int output_gt_index, float epsilon)
{
    switch (output->get_dtype()) {
    case dl::DATA_TYPE_INT8:
        return topk_value_equal<int8_t>(output, output_gt, output_index, output_gt_index, epsilon);
    case dl::DATA_TYPE_INT16:
        return topk_value_equal<int16_t>(output, output_gt, output_index, output_gt_index, epsilon);
    case dl::DATA_TYPE_FLOAT:
        return topk_value_equal<float>(output, output_gt, output_index, output_gt_index, epsilon);
    case dl::DATA_TYPE_DOUBLE:
        return topk_value_equal<double>(output, output_gt, output_index, output_gt_index, epsilon);
    default:
        ESP_LOGE(TAG, "Unsupported TopK value dtype %d", static_cast<int>(output->get_dtype()));
        return false;
    }
}

template <typename T>
bool topk_value_less(dl::TensorBase *tensor, int lhs_index, int rhs_index)
{
    const T *data = static_cast<const T *>(tensor->get_element_ptr());
    if constexpr (std::is_floating_point_v<T>) {
        const bool lhs_nan = topk_is_nan(data[lhs_index]);
        const bool rhs_nan = topk_is_nan(data[rhs_index]);
        if (lhs_nan || rhs_nan) {
            return !lhs_nan && rhs_nan;
        }
    }
    return data[lhs_index] < data[rhs_index];
}

bool topk_value_less(dl::TensorBase *tensor, int lhs_index, int rhs_index)
{
    switch (tensor->get_dtype()) {
    case dl::DATA_TYPE_INT8:
        return topk_value_less<int8_t>(tensor, lhs_index, rhs_index);
    case dl::DATA_TYPE_INT16:
        return topk_value_less<int16_t>(tensor, lhs_index, rhs_index);
    case dl::DATA_TYPE_FLOAT:
        return topk_value_less<float>(tensor, lhs_index, rhs_index);
    case dl::DATA_TYPE_DOUBLE:
        return topk_value_less<double>(tensor, lhs_index, rhs_index);
    default:
        return false;
    }
}

bool topk_index_at(dl::TensorBase *tensor, int offset, int64_t *index)
{
    switch (tensor->get_dtype()) {
    case dl::DATA_TYPE_INT8:
        *index = static_cast<const int8_t *>(tensor->get_element_ptr())[offset];
        return true;
    case dl::DATA_TYPE_INT16:
        *index = static_cast<const int16_t *>(tensor->get_element_ptr())[offset];
        return true;
    case dl::DATA_TYPE_INT32:
        *index = static_cast<const int32_t *>(tensor->get_element_ptr())[offset];
        return true;
    case dl::DATA_TYPE_INT64:
        *index = static_cast<const int64_t *>(tensor->get_element_ptr())[offset];
        return true;
    default:
        ESP_LOGE(TAG, "Unsupported TopK index dtype %d", static_cast<int>(tensor->get_dtype()));
        return false;
    }
}

// Multiset comparison for the two TopK outputs when sorted=0 makes their order
// unspecified. Both output pairs are normally provided, in which case an
// (index, value) pair must match. When only one pair is provided — the other
// TopK output is not a graph test output — that component alone is matched as
// a per-slice multiset.
bool topk_unordered_outputs_equal(dl::TensorBase *values,
                                  dl::TensorBase *values_gt,
                                  dl::TensorBase *indices,
                                  dl::TensorBase *indices_gt,
                                  int axis,
                                  float epsilon)
{
    if ((values == nullptr) != (values_gt == nullptr) || (indices == nullptr) != (indices_gt == nullptr)) {
        ESP_LOGE(TAG, "TopK unordered outputs must be passed in output/ground-truth pairs");
        return false;
    }
    const bool compare_values = values != nullptr;
    const bool compare_indices = indices != nullptr;
    if (!compare_values && !compare_indices) {
        ESP_LOGE(TAG, "TopK unordered outputs have no test output to compare");
        return false;
    }
    if ((compare_values && (!values->get_element_ptr() || !values_gt->get_element_ptr())) ||
        (compare_indices && (!indices->get_element_ptr() || !indices_gt->get_element_ptr()))) {
        ESP_LOGE(TAG, "TopK unordered output tensor or buffer is null");
        return false;
    }
    if ((compare_values &&
         (values->get_dtype() != values_gt->get_dtype() || values->exponent != values_gt->exponent ||
          !values->is_same_shape(values_gt))) ||
        (compare_indices && (indices->get_dtype() != indices_gt->get_dtype() || !indices->is_same_shape(indices_gt)))) {
        ESP_LOGE(TAG, "TopK unordered output metadata does not match");
        return false;
    }
    if (compare_values && compare_indices && !values->is_same_shape(indices)) {
        ESP_LOGE(TAG, "TopK unordered output metadata does not match");
        return false;
    }

    const std::vector<int> &shape = (compare_values ? values : indices)->get_shape();
    const int rank = static_cast<int>(shape.size());
    axis = axis < 0 ? axis + rank : axis;
    if (axis < 0 || axis >= rank || shape[axis] <= 0) {
        ESP_LOGE(TAG, "TopK unordered output has invalid axis %d", axis);
        return false;
    }

    int outer = 1;
    int inner = 1;
    for (int i = 0; i < axis; i++) {
        outer *= shape[i];
    }
    for (int i = axis + 1; i < rank; i++) {
        inner *= shape[i];
    }
    const int k = shape[axis];
    if (!compare_indices) {
        switch (values->get_dtype()) {
        case dl::DATA_TYPE_INT8:
        case dl::DATA_TYPE_INT16:
        case dl::DATA_TYPE_FLOAT:
        case dl::DATA_TYPE_DOUBLE:
            break;
        default:
            ESP_LOGE(TAG, "Unsupported TopK value dtype %d", static_cast<int>(values->get_dtype()));
            return false;
        }
        std::vector<int> output_offsets(k);
        std::vector<int> output_gt_offsets(k);
        for (int o = 0; o < outer; o++) {
            for (int i = 0; i < inner; i++) {
                for (int t = 0; t < k; t++) {
                    const int offset = (o * k + t) * inner + i;
                    output_offsets[t] = offset;
                    output_gt_offsets[t] = offset;
                }
                std::sort(output_offsets.begin(), output_offsets.end(), [values](int lhs, int rhs) {
                    return topk_value_less(values, lhs, rhs);
                });
                std::sort(output_gt_offsets.begin(), output_gt_offsets.end(), [values_gt](int lhs, int rhs) {
                    return topk_value_less(values_gt, lhs, rhs);
                });
                for (int t = 0; t < k; t++) {
                    if (!topk_value_equal(values, values_gt, output_offsets[t], output_gt_offsets[t], epsilon)) {
                        ESP_LOGE(TAG, "TopK unordered output element does not match at slice %d, position %d", o, t);
                        return false;
                    }
                }
            }
        }
        return true;
    }

    std::vector<bool> matched(k, false);
    for (int o = 0; o < outer; o++) {
        for (int i = 0; i < inner; i++) {
            std::fill(matched.begin(), matched.end(), false);
            for (int t = 0; t < k; t++) {
                const int output_offset = (o * k + t) * inner + i;

                bool found = false;
                for (int gt_t = 0; gt_t < k; gt_t++) {
                    if (matched[gt_t]) {
                        continue;
                    }
                    const int output_gt_offset = (o * k + gt_t) * inner + i;

                    if (compare_indices) {
                        int64_t output_index = 0;
                        int64_t output_gt_index = 0;
                        if (!topk_index_at(indices, output_offset, &output_index) ||
                            !topk_index_at(indices_gt, output_gt_offset, &output_gt_index)) {
                            return false;
                        }
                        if (output_index != output_gt_index) {
                            continue;
                        }
                    }
                    if (compare_values &&
                        !topk_value_equal(values, values_gt, output_offset, output_gt_offset, epsilon)) {
                        continue;
                    }
                    matched[gt_t] = true;
                    found = true;
                    break;
                }
                if (!found) {
                    ESP_LOGE(TAG, "TopK unordered output element does not match at slice %d, position %d", o, t);
                    return false;
                }
            }
        }
    }
    return true;
}

} // namespace

namespace dl {

Model::Model(const char *rodata_address_or_partition_label_or_path,
             fbs::model_location_type_t location,
             int max_internal_size,
             memory_manager_t mm_type,
             const uint8_t *key,
             bool param_copy,
             const std::map<std::string, std::vector<int>> &input_shapes)
{
    dl::module::ModuleCreator::get_instance()->register_dl_modules();
    m_internal_size = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    m_psram_size = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    m_model_context = new ModelContext();
    if (this->load(rodata_address_or_partition_label_or_path, location, key, param_copy) == ESP_OK) {
        this->build(max_internal_size, mm_type, false, input_shapes);
    }
    m_internal_size -= heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    m_psram_size -= heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
}

Model::Model(const char *rodata_address_or_partition_label_or_path,
             int model_index,
             fbs::model_location_type_t location,
             int max_internal_size,
             memory_manager_t mm_type,
             const uint8_t *key,
             bool param_copy,
             const std::map<std::string, std::vector<int>> &input_shapes)
{
    dl::module::ModuleCreator::get_instance()->register_dl_modules();
    m_internal_size = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    m_psram_size = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    m_model_context = new ModelContext();
    if (this->load(rodata_address_or_partition_label_or_path, location, model_index, key, param_copy) == ESP_OK) {
        this->build(max_internal_size, mm_type, false, input_shapes);
    }
    m_internal_size -= heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    m_psram_size -= heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
}

Model::Model(const char *rodata_address_or_partition_label_or_path,
             const char *model_name,
             fbs::model_location_type_t location,
             int max_internal_size,
             memory_manager_t mm_type,
             const uint8_t *key,
             bool param_copy,
             const std::map<std::string, std::vector<int>> &input_shapes)
{
    dl::module::ModuleCreator::get_instance()->register_dl_modules();
    m_internal_size = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    m_psram_size = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    m_model_context = new ModelContext();
    if (this->load(rodata_address_or_partition_label_or_path, location, model_name, key, param_copy) == ESP_OK) {
        this->build(max_internal_size, mm_type, false, input_shapes);
    }
    m_internal_size -= heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    m_psram_size -= heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
}

Model::Model(fbs::FbsModel *fbs_model,
             int max_internal_size,
             memory_manager_t mm_type,
             const std::map<std::string, std::vector<int>> &input_shapes)
{
    dl::module::ModuleCreator::get_instance()->register_dl_modules();
    m_internal_size = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    m_psram_size = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    m_model_context = new ModelContext();
    if (this->load(fbs_model) == ESP_OK) {
        this->build(max_internal_size, mm_type, false, input_shapes);
    }
    m_internal_size -= heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    m_psram_size -= heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
}

Model::~Model()
{
    // If fbs_loader is NULL, this means fbs_model is created outside this class. So don't delete it.
    if (m_fbs_loader) {
        delete m_fbs_loader;

        if (m_fbs_model) {
            delete m_fbs_model;
        }
    }

    if (m_model_context) {
        delete m_model_context;
    }
    if (!m_execution_plan.empty()) {
        for (int i = 0; i < m_execution_plan.size(); i++) {
            delete m_execution_plan[i];
        }
    }
}

esp_err_t Model::load(const char *name, fbs::model_location_type_t location, const uint8_t *key, bool param_copy)
{
    m_fbs_loader = new fbs::FbsLoader(name, location);
    return this->load(m_fbs_loader->load(key, param_copy));
}

esp_err_t Model::load(
    const char *name, fbs::model_location_type_t location, int model_index, const uint8_t *key, bool param_copy)
{
    m_fbs_loader = new fbs::FbsLoader(name, location);
    return this->load(m_fbs_loader->load(model_index, key, param_copy));
}

esp_err_t Model::load(
    const char *name, fbs::model_location_type_t location, const char *model_name, const uint8_t *key, bool param_copy)
{
    m_fbs_loader = new fbs::FbsLoader(name, location);
    return this->load(m_fbs_loader->load(model_name, key, param_copy));
}

esp_err_t Model::load(fbs::FbsModel *fbs_model)
{
    esp_err_t ret = ESP_OK;
    if (!fbs_model) {
        ESP_LOGE(TAG, "Fail to load model");
        ret = ESP_FAIL;
        return ret;
    }
    m_built = false;
    m_inputs.clear();
    m_outputs.clear();
    m_fbs_model = fbs_model; // fbs_model is created by fbs_loader, so we don't need to delete it.
    m_fbs_model->load_map();
    m_name = m_fbs_model->get_model_name();
    m_version = m_fbs_model->get_model_version();
    m_doc_string = m_fbs_model->get_model_doc_string();

    // Construct a replacement execution plan. Modules may own persistent
    // caches/fallback buffers, so clearing the vector alone would leak them.
    for (dl::module::Module *module : m_execution_plan) {
        delete module;
    }
    m_execution_plan.clear();
    dl::module::ModuleCreator *module_creator = dl::module::ModuleCreator::get_instance();
    m_model_context->clear();
    std::vector<std::string> op_inputs;
    std::vector<std::string> op_outputs;

    std::vector<std::string> sorted_nodes = m_fbs_model->topological_sort();
    for (int i = 0; i < sorted_nodes.size(); i++) {
        std::string node_name = sorted_nodes[i];

        // Create and add module
        std::string op_type = m_fbs_model->get_operation_type(node_name);
        if (op_type.empty()) {
            ESP_LOGE(TAG, "Can not find the operation %s", node_name.c_str());
            ret = ESP_FAIL;
            break;
        }
        dl::module::Module *module = module_creator->create(m_fbs_model, op_type, node_name);
        if (!module) {
            ESP_LOGE(TAG, "Do not support %s, please implement and register it first.", op_type.c_str());
            ret = ESP_FAIL;
            break;
        }
        m_execution_plan.push_back(module);

        // Add inputs and outputs
        m_fbs_model->get_operation_inputs_and_outputs(node_name, op_inputs, op_outputs);
        int index = 0;
        for (int j = 0; j < op_inputs.size(); j++) {
            bool is_parameter = m_fbs_model->is_parameter(op_inputs[j]);
            if (is_parameter || op_inputs[j].empty()) {
                // Parameters may legitimately be shared across ops (e.g. RotaryEmbedding cos/sin caches
                // that are identical across every decoder layer). When the exporter emits a single
                // named initializer referenced by N nodes, ``add_tensor`` would otherwise be called
                // N times with newly-materialized TensorBase copies — every one after the first
                // leaks because ``add_tensor`` merely swaps the pointer in-place. Short-circuit:
                // if the parameter name is already registered, reuse its index directly.
                int existing = op_inputs[j].empty() ? -1 : m_model_context->find_tensor_index(op_inputs[j]);
                if (existing >= 0) {
                    index = existing;
                } else {
                    TensorBase *parameter = nullptr;
                    // An empty input name is an omitted optional input. A named initializer with no
                    // elements is the same case. Anything else that fails to load is a weight the
                    // operator will dereference, so it is still a hard error.
                    if (is_parameter && initializer_has_no_elements(m_fbs_model, op_inputs[j])) {
                        ESP_LOGW(TAG,
                                 "Parameter %s (input %d) of node %s has no elements, treating it as omitted",
                                 op_inputs[j].c_str(),
                                 j,
                                 node_name.c_str());
                    } else {
                        parameter = m_fbs_model->get_operation_parameter(node_name, j);
                        if (is_parameter && (!parameter || !parameter->exponent.is_valid())) {
                            ESP_LOGE(TAG,
                                     "Fail to load the parameter %s of node %s",
                                     op_inputs[j].c_str(),
                                     node_name.c_str());
                            delete parameter;
                            ret = ESP_FAIL;
                            break;
                        }
                    }
                    index = m_model_context->add_tensor(op_inputs[j], true, parameter);
                }
            } else {
                index = m_model_context->add_tensor(op_inputs[j], false, nullptr);
            }
            module->m_inputs_index.push_back(index); // assign input index of module
        }

        if (ret != ESP_OK) {
            break;
        }

        // Add LUT inputs if the module is a LUT module
        if (module->is_lut_module()) {
            std::string lut_name;
            if (m_fbs_model->get_operation_lut_name(node_name, lut_name) != ESP_OK) {
                ESP_LOGE(TAG, "Can not find LUT initializer for operation %s", node_name.c_str());
                ret = ESP_FAIL;
                break;
            }

            int lut_index;
            if (m_model_context->has_tensor(lut_name)) {
                lut_index = m_model_context->get_tensor_index(lut_name);
            } else {
                TensorBase *table = m_fbs_model->get_parameter(lut_name);
                if (!table) {
                    ESP_LOGE(TAG, "Can not load LUT initializer %s", lut_name.c_str());
                    ret = ESP_FAIL;
                    break;
                }
                lut_index = m_model_context->add_tensor(lut_name, true, table);
            }
            module->m_inputs_index.push_back(lut_index);
        }

        for (int j = 0; j < op_outputs.size(); j++) {
            index = m_model_context->add_tensor(op_outputs[j], false, nullptr);
            module->m_outputs_index.push_back(index); // assign output index of
        }
    }

    return ret;
}

void Model::build(size_t max_internal_size,
                  memory_manager_t mm_type,
                  bool preload,
                  const std::map<std::string, std::vector<int>> &input_shapes)
{
    m_built = false;
    m_inputs.clear();
    m_outputs.clear();
    if (m_fbs_model == nullptr || m_model_context == nullptr) {
        ESP_LOGE(TAG, "Cannot build an unloaded model.");
        return;
    }

    m_fbs_model->load_map();
    MemoryManagerBase *memory_manager = nullptr;

    if (mm_type == MEMORY_MANAGER_GREEDY) {
        memory_manager = new MemoryManagerGreedy(max_internal_size);
    } else {
        ESP_LOGW(TAG, "Memory manager(%d) is not supported yet. Use MemoryManagerGreedy instead.", mm_type);
        memory_manager = new MemoryManagerGreedy(max_internal_size);
    }
    const bool allocated = memory_manager->alloc(m_fbs_model, m_execution_plan, m_model_context, input_shapes);
    if (!allocated) {
        ESP_LOGE(TAG, "Failed to allocate model variable arenas; the model is not runnable.");
        m_fbs_model->clear_map();
        delete memory_manager;
        return;
    }

    // get the TensorBase* of inputs and outputs
    std::vector<std::string> inputs_tmp = m_fbs_model->get_graph_inputs();
    std::vector<std::string> outputs_tmp = m_fbs_model->get_graph_outputs();
    m_inputs.clear();
    m_outputs.clear();
    for (int i = 0; i < inputs_tmp.size(); i++) {
        TensorBase *input_tensor = this->get_intermediate(inputs_tmp[i]);
        m_inputs.emplace(inputs_tmp[i], input_tensor);
    }
    for (int i = 0; i < outputs_tmp.size(); i++) {
        TensorBase *output_tensor = this->get_intermediate(outputs_tmp[i]);
        m_outputs.emplace(outputs_tmp[i], output_tensor);
    }

    m_built = true;
    m_fbs_model->clear_map();
    delete memory_manager;
}

void Model::run(runtime_mode_t mode)
{
    if (!m_built) {
        ESP_LOGE(TAG, "Model is not built; inference is unavailable.");
        return;
    }
    // execute each module.
    for (int i = 0; i < m_execution_plan.size(); i++) {
        dl::module::Module *module = m_execution_plan[i];
        if (module) {
            module->forward(m_model_context, mode);
        } else {
            break;
        }
    }
}

void Model::run(int stage_num, int stage_index, runtime_mode_t mode)
{
    if (!m_built) {
        ESP_LOGE(TAG, "Model is not built; inference is unavailable.");
        return;
    }
    int plan_size = m_execution_plan.size();
    if (stage_num < 1) {
        stage_num = 1;
    }
    if (stage_index < 0 || stage_index >= stage_num) {
        ESP_LOGE(TAG, "Invalid stage_index(%d), it should be in range [0, %d).", stage_index, stage_num);
        return;
    }

    // Split the execution plan into stage_num near-equal segments and run the requested one.
    int start = stage_index * plan_size / stage_num;
    int end = (stage_index + 1) * plan_size / stage_num;

    // execute each module of the current stage.
    for (int i = start; i < end; i++) {
        dl::module::Module *module = m_execution_plan[i];
        module->forward(m_model_context, mode);
    }
}

void Model::run(TensorBase *input, runtime_mode_t mode)
{
    if (!m_built) {
        ESP_LOGE(TAG, "Model is not built; inference is unavailable.");
        return;
    }
    if (m_inputs.size() != 1) {
        ESP_LOGW(TAG, "The inputs of model is not just one! This API will assign data to first input");
    }

    TensorBase *model_input = m_inputs.begin()->second;
    if (input != model_input) {
        if (!model_input->assign(input)) {
            ESP_LOGE(TAG, "Assign input failed");
            return;
        }
    }

    // execute each module.
    this->run(mode);
}

void Model::run(std::map<std::string, TensorBase *> &user_inputs,
                runtime_mode_t mode,
                std::map<std::string, TensorBase *> user_outputs)
{
    if (!m_built) {
        ESP_LOGE(TAG, "Model is not built; inference is unavailable.");
        return;
    }
    if (user_inputs.size() != m_inputs.size()) {
        ESP_LOGE(TAG,
                 "The size of user_inputs(%d) don't equal with the size of model inputs(%d).",
                 user_inputs.size(),
                 m_inputs.size());
        return;
    }

    for (auto user_inputs_iter = user_inputs.begin(); user_inputs_iter != user_inputs.end(); user_inputs_iter++) {
        std::string user_input_name = user_inputs_iter->first;
        TensorBase *user_input_tensor = user_inputs_iter->second;
        auto graph_input_iter = m_inputs.find(user_input_name);
        if (graph_input_iter == m_inputs.end()) {
            ESP_LOGE(TAG, "The input name(%s) isn't graph input.", user_input_name.c_str());
            return;
        }
        TensorBase *graph_input_tensor = graph_input_iter->second;
        if (!graph_input_tensor->assign(user_input_tensor)) {
            ESP_LOGE(TAG, "Assign input failed");
            return;
        }
    }

    // execute each module.
    for (int i = 0; i < m_execution_plan.size(); i++) {
        dl::module::Module *module = m_execution_plan[i];
        if (module) {
            module->forward(m_model_context, mode);
            // get the intermediate tensor for debug.
            if (!user_outputs.empty()) {
                for (auto user_outputs_iter = user_outputs.begin(); user_outputs_iter != user_outputs.end();
                     user_outputs_iter++) {
                    int user_tensor_index =
                        m_model_context->get_tensor_index(const_cast<std::string &>(user_outputs_iter->first));
                    if (user_tensor_index >= 0) {
                        std::vector<int> outputs_index = module->get_outputs_index();
                        for (int i = 0; i < outputs_index.size(); i++) {
                            if (user_tensor_index == outputs_index[i]) {
                                user_outputs_iter->second->assign(m_model_context->m_variables[user_tensor_index]);
                                break;
                            }
                        }
                    }
                }
            }
        } else {
            break;
        }
    }
    return;
}

std::map<std::string, TensorBase *> &Model::get_inputs()
{
    return m_inputs;
}

TensorBase *Model::get_input()
{
    if (m_inputs.empty()) {
        ESP_LOGE(TAG, "There's no input in model.");
        return nullptr;
    }
    if (m_inputs.size() > 1) {
        ESP_LOGW(TAG, "The inputs of model is not just one! This API will return the first input");
    }
    return m_inputs.begin()->second;
}

TensorBase *Model::get_input(const std::string &name)
{
    if (name.empty()) {
        return get_input();
    }
    auto it = m_inputs.find(name);
    if (it == m_inputs.end()) {
        ESP_LOGE(TAG, "%s not found in inputs.", name.c_str());
        return nullptr;
    }
    return it->second;
}

TensorBase *Model::get_intermediate(const std::string &name)
{
    if (name.empty()) {
        ESP_LOGE(TAG, "Invalid name.");
        return nullptr;
    }
    return m_model_context->get_tensor(name);
}

std::map<std::string, TensorBase *> &Model::get_outputs()
{
    return m_outputs;
}

TensorBase *Model::get_output()
{
    if (m_outputs.empty()) {
        ESP_LOGE(TAG, "There's no output in model.");
        return nullptr;
    }

    if (m_outputs.size() > 1) {
        ESP_LOGW(TAG, "The outputs of model is not just one! This API will return the first output");
    }
    return m_outputs.begin()->second;
}

TensorBase *Model::get_output(const std::string &name)
{
    if (name.empty()) {
        return get_output();
    }
    auto it = m_outputs.find(name);
    if (it == m_outputs.end()) {
        ESP_LOGE(TAG, "%s not found in outputs.", name.c_str());
        return nullptr;
    }
    return it->second;
}

std::string Model::get_metadata_prop(const std::string &key)
{
    if (!m_fbs_model) {
        return "";
    }
    return m_fbs_model->get_model_metadata_prop(key);
}

void Model::print()
{
    if (!m_execution_plan.empty()) {
        for (int i = 0; i < m_execution_plan.size(); i++) {
            if (m_execution_plan[i]) {
                ESP_LOGI(TAG, "------------------------------- %d -------------------------------", i);
                if (m_execution_plan[i]) {
                    m_execution_plan[i]->print();
                } else {
                    break;
                }
            }
        }
        ESP_LOGI(TAG, "-------------------------------------------------------------\n");
    }
}

void Model::minimize()
{
    ESP_LOGW(TAG, "minimize() will delete unused inference variables, breaking model testing/debugging.");

    m_internal_size += heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    m_model_context->minimize();
    m_fbs_model->clear_map();
    m_internal_size -= heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    dl::module::ModuleCreator::get_instance()->clear();
}

esp_err_t Model::test()
{
    if (!m_built) {
        ESP_LOGE(TAG, "Model is not built; test is unavailable.");
        return ESP_FAIL;
    }
    printf("\n");
    float max_error = 5e-4f;
    std::string max_error_str = get_metadata_prop("test_max_error");
    if (!max_error_str.empty()) {
        max_error = strtof(max_error_str.c_str(), nullptr);
        ESP_LOGI(TAG, "Test max_error = %g (from model metadata)", max_error);
    } else {
        ESP_LOGI(TAG, "Test max_error = %g (default)", max_error);
    }

    std::vector<TensorBase *> test_tensors_cache;
    m_fbs_model->load_map();
    std::map<std::string, TensorBase *> &graph_inputs = get_inputs();
    for (auto graph_inputs_iter = graph_inputs.begin(); graph_inputs_iter != graph_inputs.end(); graph_inputs_iter++) {
        std::string input_name = graph_inputs_iter->first;
        TensorBase *test_input = m_fbs_model->get_test_input_tensor(input_name);
        if (!test_input) {
            ESP_LOGE(TAG,
                     "Model input %s doesn't have a corresponding test input. Please enable export_test_values option "
                     "in esp-ppq when export espdl model.",
                     input_name.c_str());
            return ESP_FAIL;
        }
        if (!graph_inputs_iter->second->assign(test_input)) {
            ESP_LOGE(TAG, "Assign input failed");
            delete test_input;
            m_fbs_model->clear_map();
            return ESP_FAIL;
        }
        test_tensors_cache.emplace_back(test_input);
    }

    std::vector<std::string> test_outputs_name = m_fbs_model->get_test_outputs_name();
    std::vector<int> test_outputs_index;
    assert(test_outputs_name.size() > 0);
    for (const auto &name : test_outputs_name) {
        int index = m_model_context->get_tensor_index(name);
        if (index == -1) {
            ESP_LOGE(TAG, "There's no intermediate result or output named %s in model.", name.c_str());
            return ESP_FAIL;
        }
        test_outputs_index.emplace_back(index);
    }
    std::vector<std::string> sorted_nodes = m_fbs_model->topological_sort();
    assert(sorted_nodes.size() == m_execution_plan.size());
    for (int i = 0; i < m_execution_plan.size(); i++) {
        dl::module::Module *module = m_execution_plan[i];
        module->forward(m_model_context, RUNTIME_MODE_SINGLE_CORE);
        std::vector<int> module_outputs_index = module->get_outputs_index();

        int topk_axis = -1;
        int topk_sorted = 1;
        const std::string &node_name = sorted_nodes[i];
        const bool unordered_topk = m_fbs_model->get_operation_type(node_name) == "TopK" &&
            m_fbs_model->get_operation_attribute(node_name, "sorted", topk_sorted) == ESP_OK && topk_sorted == 0;
        if (unordered_topk) {
            m_fbs_model->get_operation_attribute(node_name, "axis", topk_axis);
        }
        if (unordered_topk && module_outputs_index.size() == 2) {
            auto values_iter = std::find(test_outputs_index.begin(), test_outputs_index.end(), module_outputs_index[0]);
            auto indices_iter =
                std::find(test_outputs_index.begin(), test_outputs_index.end(), module_outputs_index[1]);
            if (values_iter != test_outputs_index.end() && indices_iter != test_outputs_index.end()) {
                const size_t values_iter_index = std::distance(test_outputs_index.begin(), values_iter);
                const size_t indices_iter_index = std::distance(test_outputs_index.begin(), indices_iter);
                const std::string &values_name = test_outputs_name[values_iter_index];
                const std::string &indices_name = test_outputs_name[indices_iter_index];
                ESP_LOGI(TAG, "Testing unordered TopK outputs %s and %s.", values_name.c_str(), indices_name.c_str());
                dl::TensorBase *values = m_model_context->m_variables[module_outputs_index[0]];
                dl::TensorBase *indices = m_model_context->m_variables[module_outputs_index[1]];
                dl::TensorBase *values_gt = m_fbs_model->get_test_output_tensor(values_name);
                dl::TensorBase *indices_gt = m_fbs_model->get_test_output_tensor(indices_name);
                if (!values || !indices || !values_gt || !indices_gt) {
                    ESP_LOGE(TAG, "Missing unordered TopK output or ground-truth tensor");
                    delete values_gt;
                    delete indices_gt;
                    for (auto &test_tensor : test_tensors_cache) {
                        delete test_tensor;
                    }
                    m_fbs_model->clear_map();
                    return ESP_FAIL;
                }
                float epsilon = max_error;
                if (values->get_dtype() == DATA_TYPE_INT16 || values->get_dtype() == DATA_TYPE_UINT16) {
                    epsilon = std::max(1.0f + 1e-5f, max_error);
                }
                if (!topk_unordered_outputs_equal(values, values_gt, indices, indices_gt, topk_axis, epsilon)) {
                    ESP_LOGE(TAG, "Unordered TopK outputs do not match\n");
                    delete values_gt;
                    delete indices_gt;
                    for (auto &test_tensor : test_tensors_cache) {
                        delete test_tensor;
                    }
                    m_fbs_model->clear_map();
                    return ESP_FAIL;
                }
                test_tensors_cache.emplace_back(values_gt);
                test_tensors_cache.emplace_back(indices_gt);
                continue;
            }
            // sorted=0 makes the per-slice order unspecified, so a lone TopK test
            // output must also be compared as a multiset, not element-wise in order.
            if (values_iter != test_outputs_index.end() || indices_iter != test_outputs_index.end()) {
                const bool compare_values = values_iter != test_outputs_index.end();
                auto output_iter = compare_values ? values_iter : indices_iter;
                const size_t output_iter_index = std::distance(test_outputs_index.begin(), output_iter);
                const std::string &output_name = test_outputs_name[output_iter_index];
                ESP_LOGI(TAG, "Testing unordered TopK output %s.", output_name.c_str());
                dl::TensorBase *output =
                    m_model_context->m_variables[compare_values ? module_outputs_index[0] : module_outputs_index[1]];
                dl::TensorBase *output_gt = m_fbs_model->get_test_output_tensor(output_name);
                if (!output || !output_gt) {
                    ESP_LOGE(TAG, "Missing unordered TopK output or ground-truth tensor");
                    delete output_gt;
                    for (auto &test_tensor : test_tensors_cache) {
                        delete test_tensor;
                    }
                    m_fbs_model->clear_map();
                    return ESP_FAIL;
                }
                float epsilon = max_error;
                if (output->get_dtype() == DATA_TYPE_INT16 || output->get_dtype() == DATA_TYPE_UINT16) {
                    epsilon = std::max(1.0f + 1e-5f, max_error);
                }
                dl::TensorBase *values_arg = compare_values ? output : nullptr;
                dl::TensorBase *values_gt_arg = compare_values ? output_gt : nullptr;
                dl::TensorBase *indices_arg = compare_values ? nullptr : output;
                dl::TensorBase *indices_gt_arg = compare_values ? nullptr : output_gt;
                if (!topk_unordered_outputs_equal(
                        values_arg, values_gt_arg, indices_arg, indices_gt_arg, topk_axis, epsilon)) {
                    ESP_LOGE(TAG, "Unordered TopK output %s does not match\n", output_name.c_str());
                    delete output_gt;
                    for (auto &test_tensor : test_tensors_cache) {
                        delete test_tensor;
                    }
                    m_fbs_model->clear_map();
                    return ESP_FAIL;
                }
                test_tensors_cache.emplace_back(output_gt);
                continue;
            }
        }
        for (int index : module_outputs_index) {
            auto iter = std::find(test_outputs_index.begin(), test_outputs_index.end(), index);
            if (iter != test_outputs_index.end()) {
                size_t iter_index = std::distance(test_outputs_index.begin(), iter);
                std::string output_name = test_outputs_name[iter_index];
                ESP_LOGI(TAG, "Testing output %s.", output_name.c_str());
                dl::TensorBase *output = m_model_context->m_variables[index];
                dl::TensorBase *output_gt = m_fbs_model->get_test_output_tensor(output_name);
                assert(output);
                assert(output_gt);
                float epsilon = max_error;
                if (output->get_dtype() == DATA_TYPE_INT16 || output->get_dtype() == DATA_TYPE_UINT16) {
                    // The int16 quantization cannot be fully aligned, and there may be rounding errors of +-1.
                    epsilon = std::max(1.0f + 1e-5f, max_error);
                }
                if (!output->equal(output_gt, epsilon, true)) {
                    ESP_LOGE(TAG, "Test output %s does not match\n", output_name.c_str());
                    delete output_gt;
                    m_fbs_model->clear_map();
                    return ESP_FAIL;
                }
                test_tensors_cache.emplace_back(output_gt);
            }
        }
    }

    for (auto &test_tensor : test_tensors_cache) {
        delete test_tensor;
    }
    m_fbs_model->clear_map();
    ESP_LOGI(TAG, "Test Pass!");
    return ESP_OK;
}

std::map<std::string, mem_info_t> Model::get_memory_info()
{
    std::map<std::string, mem_info_t> info;

    size_t psram_rodata_size;

    m_fbs_model->get_model_size(
        &info["fbs_model"].internal, &info["fbs_model"].psram, &psram_rodata_size, &info["fbs_model"].flash);
    info["fbs_model"].psram += psram_rodata_size;

    m_model_context->get_variable_memory_size(info["variable"]);
    m_model_context->get_parameter_memory_size(info["parameter"], false);
    m_model_context->get_parameter_memory_size(info["parameter_copy"], true);

    info["total"].psram = m_psram_size + psram_rodata_size;
    info["total"].internal = m_internal_size;
    info["total"].flash = info["fbs_model"].flash;

    if (!m_fbs_model->m_param_copy && std::max(info["parameter_copy"].psram, info["parameter_copy"].internal)) {
        info["total"] += info["parameter_copy"];
    }

    info["others"] = info["total"] - info["fbs_model"] - info["parameter_copy"] - info["variable"];

    if (info["fbs_model"].flash > 0 && info["parameter"].flash == 0) {
        info["parameter"].flash = std::max(info["parameter"].internal, info["parameter"].psram) +
            std::max(info["parameter_copy"].internal, info["parameter_copy"].psram);
    }

    return info;
}

std::map<std::string, module_info> Model::get_module_info()
{
    std::map<std::string, module_info> module_info;
    if (!m_built) {
        ESP_LOGE(TAG, "Model is not built; module profiling is unavailable.");
        return module_info;
    }
    std::vector<std::string> sorted_nodes = m_fbs_model->topological_sort();
    assert(sorted_nodes.size() == m_execution_plan.size());
    DL_LOG_LATENCY_INIT();
    uint32_t total_latency = 0;
    m_fbs_model->load_map();
    for (int i = 0; i < sorted_nodes.size(); i++) {
        std::string module_name = sorted_nodes[i];
        std::string module_type = m_fbs_model->get_operation_type(module_name);
        DL_LOG_LATENCY_START();
        m_execution_plan[i]->forward(m_model_context, RUNTIME_MODE_SINGLE_CORE);
        DL_LOG_LATENCY_END();
        uint32_t module_latency = DL_LOG_LATENCY_GET();
        total_latency += module_latency;
        module_info[module_name] = {module_type, module_latency};
    }
    m_fbs_model->clear_map();
    module_info["total"] = {"", total_latency};
    return module_info;
}

static std::string gen_sep_str(std::initializer_list<size_t> width_list)
{
    std::string sep = "+-";
    int i = 0;
    for (auto width : width_list) {
        sep.append(width, '-');
        if (i != width_list.size() - 1) {
            sep += "-+-";
        } else {
            sep += "-+";
        }
        i++;
    }
    return sep;
};

static void print_table_name(const std::string &table_name, const std::string &sep)
{
    int n_space = (sep.size() - 2 - table_name.size());
    int n_front_space = n_space / 2;
    int n_back_space = n_space - n_space / 2;
    ESP_LOGI(TAG, "%s", sep.c_str());
    ESP_LOGI(TAG,
             "|%s%s%s|",
             std::string(n_front_space, ' ').c_str(),
             table_name.c_str(),
             std::string(n_back_space, ' ').c_str());
    ESP_LOGI(TAG, "%s", sep.c_str());
}

static void print_memory_info(const std::map<std::string, mem_info_t> &info)
{
    std::string table_name = "memory summary";
    std::vector<std::string> row_headers = {"fbs_model", "parameter", "parameter_copy", "variable", "others", "total"};
    std::vector<std::string> col_headers = {"", "internal RAM", "PSRAM", "FLASH"};

    // get_col_width
    size_t col0_width = strlen("parameter_copy");
    std::string sub_prefix = " -- ";
    auto get_fmt_size = [&sub_prefix](size_t size, bool sub_header) -> std::string {
        char buf[32];
        snprintf(buf, sizeof(buf), "%.2fKB", size / 1024.f);
        std::string fmt_size(buf);
        if (sub_header) {
            fmt_size = (fmt_size == "0.00KB") ? "" : sub_prefix + fmt_size;
        } else if (fmt_size == "0.00KB") {
            fmt_size = "";
        }
        return fmt_size;
    };
    size_t col1_width = std::max(std::max(get_fmt_size(info.at("total").internal, false).size(),
                                          get_fmt_size(info.at("parameter").internal, true).size()),
                                 col_headers[1].size());
    size_t col2_width = std::max(std::max(get_fmt_size(info.at("total").psram, false).size(),
                                          get_fmt_size(info.at("parameter").psram, true).size()),
                                 col_headers[2].size());
    size_t col3_width = std::max(std::max(get_fmt_size(info.at("total").flash, false).size(),
                                          get_fmt_size(info.at("parameter").flash, true).size()),
                                 col_headers[3].size());

    std::string sep = gen_sep_str({col0_width, col1_width, col2_width, col3_width});

    // table name
    print_table_name(table_name, sep);
    // col_headers
    ESP_LOGI(TAG,
             "| %-*s | %-*s | %-*s | %-*s |",
             col0_width,
             col_headers[0].c_str(),
             col1_width,
             col_headers[1].c_str(),
             col2_width,
             col_headers[2].c_str(),
             col3_width,
             col_headers[3].c_str());
    ESP_LOGI(TAG, "%s", sep.c_str());
    // body
    for (int i = 0; i < row_headers.size(); i++) {
        std::string row_header = row_headers[i];
        bool sub_header = (row_header == "parameter");
        std::string name = sub_header ? (sub_prefix + row_header) : row_header;
        std::string internal = get_fmt_size(info.at(row_header).internal, sub_header);
        std::string psram = get_fmt_size(info.at(row_header).psram, sub_header);
        std::string flash = get_fmt_size(info.at(row_header).flash, sub_header);
        ESP_LOGI(TAG,
                 "| %-*s | %-*s | %-*s | %-*s |",
                 col0_width,
                 name.c_str(),
                 col1_width,
                 internal.c_str(),
                 col2_width,
                 psram.c_str(),
                 col3_width,
                 flash.c_str());
        if (i == row_headers.size() - 1 || row_headers[i + 1] != "parameter") {
            ESP_LOGI(TAG, "%s", sep.c_str());
        }
    }
}

void Model::print_module_info(const std::map<std::string, module_info> &info, bool sort_module_by_latency)
{
    auto total_iter = info.find("total");
    if (info.empty() || total_iter == info.end()) {
        return;
    }
    std::string table_name = "module summary";
    std::vector<std::string> col_headers = {"name", "type", "latency"};
    size_t col0_width = col_headers[0].size();
    size_t col1_width = col_headers[1].size();
    for (const auto &module_info : info) {
        col0_width = std::max(col0_width, module_info.first.size());
        col1_width = std::max(col1_width, module_info.second.type.size());
    }
    char latency_str[16];
#if DL_LOG_LATENCY_UNIT
    snprintf(latency_str, sizeof(latency_str), "%ldcycle", total_iter->second.latency);
#else
    snprintf(latency_str, sizeof(latency_str), "%ldus", total_iter->second.latency);
#endif
    size_t col2_width = std::max(col_headers[2].size(), strlen(latency_str));
    std::string sep = gen_sep_str({col0_width, col1_width, col2_width});

    // table name
    print_table_name(table_name, sep);
    // col_headers
    ESP_LOGI(TAG,
             "| %-*s | %-*s | %-*s |",
             col0_width,
             col_headers[0].c_str(),
             col1_width,
             col_headers[1].c_str(),
             col2_width,
             col_headers[2].c_str());
    ESP_LOGI(TAG, "%s", sep.c_str());
    // body
    if (sort_module_by_latency) {
        std::vector<std::pair<std::string, module_info>> info_vec(info.begin(), info.end());
        std::sort(info_vec.begin(), info_vec.end(), [](const auto &a, const auto &b) {
            module_info info_a = std::get<1>(a);
            module_info info_b = std::get<1>(b);
            return info_a.latency > info_b.latency;
        });
        for (const auto &info_pair : info_vec) {
            std::string name = std::get<0>(info_pair);
            std::string type = std::get<1>(info_pair).type;
            uint32_t latency = std::get<1>(info_pair).latency;
#if DL_LOG_LATENCY_UNIT
            snprintf(latency_str, sizeof(latency_str), "%ldcycle", latency);
#else
            snprintf(latency_str, sizeof(latency_str), "%ldus", latency);
#endif
            ESP_LOGI(TAG,
                     "| %-*s | %-*s | %-*s |",
                     col0_width,
                     name.c_str(),
                     col1_width,
                     type.c_str(),
                     col2_width,
                     latency_str);
            ESP_LOGI(TAG, "%s", sep.c_str());
        }
    } else {
        if (!m_fbs_model) {
            return;
        }
        std::vector<std::string> sorted_nodes = m_fbs_model->topological_sort();
        sorted_nodes.emplace_back("total");
        for (const auto &key : sorted_nodes) {
            auto key_iter = info.find(key);
            if (key_iter == info.end()) {
                continue;
            }
#if DL_LOG_LATENCY_UNIT
            snprintf(latency_str, sizeof(latency_str), "%ldcycle", key_iter->second.latency);
#else
            snprintf(latency_str, sizeof(latency_str), "%ldus", key_iter->second.latency);
#endif
            ESP_LOGI(TAG,
                     "| %-*s | %-*s | %-*s |",
                     col0_width,
                     key.c_str(),
                     col1_width,
                     key_iter->second.type.c_str(),
                     col2_width,
                     latency_str);
            ESP_LOGI(TAG, "%s", sep.c_str());
        }
    }
}

// Workspace bytes are already inside "variable"; this breaks them out per node.
static void print_workspace_binding_info(const std::vector<ModelContext::WorkspaceBinding> &workspace_bindings)
{
    std::map<std::string, size_t> node_bytes;
    for (const ModelContext::WorkspaceBinding &ws : workspace_bindings) {
        if (ws.data != nullptr) {
            node_bytes[ws.name.substr(0, ws.name.rfind(":workspace"))] += ws.size;
        }
    }
    if (node_bytes.empty()) {
        return;
    }
    ESP_LOGI(TAG, "workspace (included in variable, each live only while its node runs):");
    for (const ModelContext::WorkspaceBinding &ws : workspace_bindings) {
        if (ws.data != nullptr) {
            const bool internal = tool::memory_addr_type(ws.data) == MEMORY_ADDR_INTERNAL;
            ESP_LOGI(TAG, "  %s: %.2fKB, %s", ws.name.c_str(), ws.size / 1024.f, internal ? "internal RAM" : "PSRAM");
        }
    }
    auto largest = std::max_element(
        node_bytes.begin(), node_bytes.end(), [](const auto &a, const auto &b) { return a.second < b.second; });
    ESP_LOGI(TAG, "  largest node: %s, %.2fKB", largest->first.c_str(), largest->second / 1024.f);
}

void Model::profile_memory()
{
    printf("\n");
    if (m_doc_string.empty()) {
        ESP_LOGI(TAG, "model:%s, version:%lld", m_name.c_str(), m_version);
    } else {
        ESP_LOGI(TAG, "model:%s, version:%lld, description:%s", m_name.c_str(), m_version, m_doc_string.c_str());
    }
    auto info = get_memory_info();

    if (m_fbs_loader) {
        ESP_LOGI(TAG, "%s", m_fbs_loader->get_model_location_string());
    }
    print_memory_info(info);
    print_workspace_binding_info(m_model_context->get_workspace_bindings());
    printf("\n");
}

void Model::profile_module(bool sort_module_by_latency)
{
    printf("\n");
    if (m_doc_string.empty()) {
        ESP_LOGI(TAG, "model:%s, version:%lld", m_name.c_str(), m_version);
    } else {
        ESP_LOGI(TAG, "model:%s, version:%lld, description:%s", m_name.c_str(), m_version, m_doc_string.c_str());
    }
    if (!m_built) {
        ESP_LOGE(TAG, "Model is not built; module profiling is unavailable.");
        printf("\n");
        return;
    }
    auto info = get_module_info();
    print_module_info(info, sort_module_by_latency);
    printf("\n");
}

void Model::profile(bool sort_module_by_latency)
{
    printf("\n");
    if (m_doc_string.empty()) {
        ESP_LOGI(TAG, "model:%s, version:%lld", m_name.c_str(), m_version);
    } else {
        ESP_LOGI(TAG, "model:%s, version:%lld, description:%s", m_name.c_str(), m_version, m_doc_string.c_str());
    }
    if (m_fbs_loader) {
        ESP_LOGI(TAG, "%s", m_fbs_loader->get_model_location_string());
    }
    auto mem_info = get_memory_info();
    print_memory_info(mem_info);
    print_workspace_binding_info(m_model_context->get_workspace_bindings());
    printf("\n");
    if (!m_built) {
        ESP_LOGE(TAG, "Model is not built; module profiling is unavailable.");
        printf("\n");
        return;
    }
    auto module_info = get_module_info();
    print_module_info(module_info, sort_module_by_latency);
    printf("\n");
}

void Model::zero_variable_arena()
{
    if (m_model_context) {
        m_model_context->root_reset();
    }
}

void Model::reset()
{
    // Reset all modules, but not reload model or rebuild execution plan, which is useful for
    // streaming model.

    for (int i = 0; i < m_execution_plan.size(); i++) {
        dl::module::Module *module = m_execution_plan[i];
        if (module) {
            module->reset();
        }
    }
}

} // namespace dl
