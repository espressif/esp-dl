#include "dl_module_rms_normalization.hpp"
#include "esp_log.h"
#include <cassert>

namespace dl {
namespace module {

RMSNormalization::RMSNormalization(
    int axis, float epsilon, const char *name, module_inplace_t inplace, quant_type_t quant_type) :
    Module(name, inplace, quant_type), m_rmsnorm(axis, epsilon)
{
}

RMSNormalization::~RMSNormalization() = default;

std::vector<std::vector<int>> RMSNormalization::get_output_shape(std::vector<std::vector<int>> &input_shapes)
{
    assert(input_shapes.size() >= 2);
    return {input_shapes[0]};
}

void RMSNormalization::forward(ModelContext *context, runtime_mode_t mode)
{
    TensorBase *x = context->get_tensor(m_inputs_index[0]);
    TensorBase *scale = context->get_tensor(m_inputs_index[1]);
    TensorBase *y = context->get_tensor(m_outputs_index[0]);

    m_rmsnorm(x, scale, y, mode);
}

Module *RMSNormalization::deserialize(fbs::FbsModel *fbs_model, std::string node_name)
{
    int axis = -1;
    float epsilon = 1e-5f;
    quant_type_t quant_type = QUANT_TYPE_NONE;

    fbs_model->get_operation_attribute(node_name, "axis", axis);
    fbs_model->get_operation_attribute(node_name, "epsilon", epsilon);
    fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);

    return new RMSNormalization(axis, epsilon, node_name.c_str(), MODULE_INPLACE_CHANGED_BUFFER, quant_type);
}

void RMSNormalization::print()
{
    ESP_LOGI("RMSNormalization",
             "axis: %d, epsilon: %f, quant_type: %s.",
             m_rmsnorm.axis(),
             m_rmsnorm.epsilon(),
             quant_type_to_string(quant_type));
}

} // namespace module
} // namespace dl
