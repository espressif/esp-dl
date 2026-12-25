#include "dl_module_lp_normalization.hpp"
#include "esp_log.h"
#include <cassert>

namespace dl {
namespace module {

LpNormalization::LpNormalization(int axis, int p, const char *name, module_inplace_t inplace, quant_type_t quant_type) :
    Module(name, inplace, quant_type), m_lpnorm(axis, p)
{
}

LpNormalization::~LpNormalization() = default;

std::vector<std::vector<int>> LpNormalization::get_output_shape(std::vector<std::vector<int>> &input_shapes)
{
    assert(input_shapes.size() >= 1);
    return {input_shapes[0]};
}

void LpNormalization::forward(ModelContext *context, runtime_mode_t mode)
{
    TensorBase *input = context->get_tensor(m_inputs_index[0]);
    TensorBase *output = context->get_tensor(m_outputs_index[0]);

    m_lpnorm(input, output, mode);
}

Module *LpNormalization::deserialize(fbs::FbsModel *fbs_model, std::string node_name)
{
    int axis = -1;
    int p = 2;
    quant_type_t quant_type = QUANT_TYPE_NONE;

    fbs_model->get_operation_attribute(node_name, "axis", axis);
    fbs_model->get_operation_attribute(node_name, "p", p);
    fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);

    if (p != 1 && p != 2) {
        ESP_LOGE("LpNormalization", "%s: unsupported p=%d; only p=1 or p=2 is supported", node_name.c_str(), p);
        return nullptr;
    }

    return new LpNormalization(axis, p, node_name.c_str(), MODULE_INPLACE_CHANGED_BUFFER, quant_type);
}

void LpNormalization::print()
{
    ESP_LOGI("LpNormalization",
             "axis: %d, p: %d, quant_type: %s.",
             m_lpnorm.axis(),
             m_lpnorm.p(),
             quant_type_to_string(quant_type));
}

} // namespace module
} // namespace dl
