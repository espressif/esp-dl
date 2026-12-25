#include "dl_module_layer_normalization.hpp"
#include "esp_log.h"
#include <cassert>

namespace dl {
namespace module {

LayerNormalization::LayerNormalization(
    int axis, float epsilon, const char *name, module_inplace_t inplace, quant_type_t quant_type) :
    Module(name, inplace, quant_type), m_layernorm(axis, epsilon)
{
}

LayerNormalization::~LayerNormalization() = default;

std::vector<std::vector<int>> LayerNormalization::get_output_shape(std::vector<std::vector<int>> &input_shapes)
{
    assert(input_shapes.size() >= 1);
    return {input_shapes[0]};
}

void LayerNormalization::forward(ModelContext *context, runtime_mode_t mode)
{
    TensorBase *x = context->get_tensor(m_inputs_index[0]);
    TensorBase *scale = (m_inputs_index.size() > 1) ? context->get_tensor(m_inputs_index[1]) : nullptr;
    TensorBase *bias = (m_inputs_index.size() > 2) ? context->get_tensor(m_inputs_index[2]) : nullptr;
    TensorBase *y = context->get_tensor(m_outputs_index[0]);

    m_layernorm(x, scale, bias, y, mode);
}

Module *LayerNormalization::deserialize(fbs::FbsModel *fbs_model, std::string node_name)
{
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    if (fbs_model->get_operation_inputs_and_outputs(node_name, inputs, outputs) != ESP_OK || inputs.size() < 1 ||
        inputs.size() > 3 || outputs.size() != 1 || outputs[0].empty()) {
        ESP_LOGE("LayerNormalization",
                 "%s: unsupported input/output count (%d/%d); only single output Y is supported",
                 node_name.c_str(),
                 static_cast<int>(inputs.size()),
                 static_cast<int>(outputs.size()));
        return nullptr;
    }

    int axis = -1;
    float epsilon = 1e-5f;
    quant_type_t quant_type = QUANT_TYPE_NONE;

    fbs_model->get_operation_attribute(node_name, "axis", axis);
    fbs_model->get_operation_attribute(node_name, "epsilon", epsilon);
    fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);

    return new LayerNormalization(axis, epsilon, node_name.c_str(), MODULE_INPLACE_CHANGED_BUFFER, quant_type);
}

void LayerNormalization::print()
{
    ESP_LOGI("LayerNormalization",
             "axis: %d, epsilon: %f, quant_type: %s.",
             m_layernorm.axis(),
             m_layernorm.epsilon(),
             quant_type_to_string(quant_type));
}

} // namespace module
} // namespace dl
