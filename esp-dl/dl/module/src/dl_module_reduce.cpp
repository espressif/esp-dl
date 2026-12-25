#include "dl_module_reduce.hpp"
#include "esp_log.h"
#include <utility>

namespace dl {
namespace module {

namespace {

struct ReduceAttrs {
    quant_type_t quant_type = QUANT_TYPE_NONE;
    int keepdims = 1;
    int noop_with_empty_axes = 0;
    std::vector<int> axes;
};

ReduceAttrs parse_reduce_attrs(fbs::FbsModel *fbs_model, const std::string &node_name)
{
    ReduceAttrs attrs;

    TensorBase *axes_tensor = fbs_model->get_operation_parameter(node_name, 1);
    fbs_model->get_operation_attribute(node_name, "quant_type", attrs.quant_type);
    fbs_model->get_operation_attribute(node_name, "keepdims", attrs.keepdims);
    fbs_model->get_operation_attribute(node_name, "noop_with_empty_axes", attrs.noop_with_empty_axes);

    if (axes_tensor && axes_tensor->get_size() > 0) {
        attrs.axes.reserve(axes_tensor->get_size());
        for (int i = 0; i < axes_tensor->get_size(); ++i) {
            attrs.axes.push_back(static_cast<int>(axes_tensor->get_element<int64_t>(i)));
        }
    }
    delete axes_tensor;

    return attrs;
}

} // namespace

template <typename BaseOp>
Reduce<BaseOp>::Reduce(int keepdims,
                       int noop_with_empty_axes,
                       std::vector<int> axes,
                       const char *name,
                       module_inplace_t inplace,
                       quant_type_t quant_type) :
    Module(name, inplace, quant_type), m_exec(keepdims, noop_with_empty_axes, std::move(axes))
{
}

template <typename BaseOp>
Reduce<BaseOp>::~Reduce() = default;

template <typename BaseOp>
std::vector<std::vector<int>> Reduce<BaseOp>::get_output_shape(std::vector<std::vector<int>> &input_shapes)
{
    return {m_exec.get_output_shape(input_shapes[0])};
}

template <typename BaseOp>
void Reduce<BaseOp>::forward(ModelContext *context, runtime_mode_t mode)
{
    TensorBase *input = context->get_tensor(m_inputs_index[0]);
    TensorBase *output = context->get_tensor(m_outputs_index[0]);
    m_exec(input, output, mode);
}

template <typename BaseOp>
void Reduce<BaseOp>::print()
{
    ESP_LOGI(BaseOp::op_name(),
             "quant_type: %s, keepdims: %d, noop_with_empty_axes: %d, axes: %s.",
             quant_type_to_string(quant_type),
             m_exec.keepdims(),
             m_exec.noop_with_empty_axes(),
             vector_to_string(m_exec.axes()).c_str());
}

template <typename BaseOp>
Module *Reduce<BaseOp>::deserialize(fbs::FbsModel *fbs_model, std::string node_name)
{
    ReduceAttrs attrs = parse_reduce_attrs(fbs_model, node_name);

    // Keep MODULE_NON_INPLACE: greedy memory planner aliases output->data == input->data under
    // MODULE_INPLACE_CHANGED_BUFFER, which forces try_dispatch_dual_core() back to single-core
    // via its output_element == input_element alias guard. Trade one output buffer for dual-core eligibility.
    return new Reduce<BaseOp>(attrs.keepdims,
                              attrs.noop_with_empty_axes,
                              std::move(attrs.axes),
                              node_name.c_str(),
                              MODULE_NON_INPLACE,
                              attrs.quant_type);
}

template class Reduce<base::ReduceSum>;
template class Reduce<base::ReduceMean>;
template class Reduce<base::ReduceMax>;
template class Reduce<base::ReduceMin>;
template class Reduce<base::ReduceL1>;
template class Reduce<base::ReduceL2>;
template class Reduce<base::ReduceSumSquare>;
template class Reduce<base::ReduceProd>;
template class Reduce<base::ReduceLogSum>;
template class Reduce<base::ReduceLogSumExp>;

} // namespace module
} // namespace dl
