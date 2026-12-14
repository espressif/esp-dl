#include "dl_module_elemwise.hpp"
#include "dl_base_shape.hpp"
#include "esp_log.h"
#include <cassert>
#include <type_traits>

namespace dl {
namespace module {

namespace {

class ElemwiseHelper {
public:
    template <typename BaseOp>
    static bool validate_node(fbs::FbsModel *fbs_model, const std::string &node_name, quant_type_t *qt_out)
    {
        std::vector<std::string> inputs;
        std::vector<std::string> outputs;
        if (!validate_common(fbs_model,
                             node_name,
                             BaseOp::op_name(),
                             BaseOp::kOpKind,
                             BaseOp::kIsVariadic,
                             qt_out,
                             &inputs,
                             &outputs)) {
            return false;
        }
        if constexpr (std::is_same_v<BaseOp, base::Mod>) {
            if (!check_mod_fmod(fbs_model, node_name)) {
                return false;
            }
        }
        if constexpr (BaseOp::kIsVariadic) {
            if (!check_variadic_quant_exponents(fbs_model, node_name, BaseOp::op_name(), *qt_out, inputs, outputs[0])) {
                return false;
            }
        }
        return true;
    }

    // Pick the anchor input for N >= 3 variadic Min/Max:
    //  1. Prefer an input aliased with output (in-place buffer reuse) so it is consumed in Step 1 before output is
    //     written. Since size(in[p]) >= size(output) and in[p] broadcasts to output, in[p] automatically has full
    //     effective shape.
    //  2. Otherwise pick the first input with dim > 1 along output's innermost non-1 axis so Step 1 never hits a _11
    //     inner dim.
    static size_t select_variadic_anchor(const std::vector<TensorBase *> &inputs, TensorBase *output)
    {
        const void *out_ptr = output->get_element_ptr();
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (inputs[i]->get_element_ptr() == out_ptr) {
                return i;
            }
        }

        const std::vector<int> &out_shape = output->get_shape();
        int k_last = static_cast<int>(out_shape.size()) - 1;
        while (k_last >= 0 && out_shape[k_last] <= 1) {
            --k_last;
        }
        if (k_last < 0) {
            return 0;
        }

        const int out_ndim = static_cast<int>(out_shape.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            const std::vector<int> &in_shape = inputs[i]->get_shape();
            const int in_idx = k_last - (out_ndim - static_cast<int>(in_shape.size()));
            if (in_idx >= 0 && in_shape[in_idx] > 1) {
                return i;
            }
        }
        return 0;
    }

private:
    static dtype_t get_fbs_tensor_dtype(fbs::FbsModel *fbs_model, const std::string &name)
    {
        if (name.empty()) {
            return DATA_TYPE_UNDEFINED;
        }
        return fbs_model->is_parameter(name) ? fbs_model->get_tensor_dtype(name)
                                             : fbs_model->get_value_info_dtype(name);
    }

    static bool try_get_fbs_per_tensor_exponent(fbs::FbsModel *fbs_model, const std::string &name, int *exponent_out)
    {
        if (name.empty()) {
            return false;
        }
        if (fbs_model->is_parameter(name)) {
            const std::vector<int> exponents = fbs_model->get_tensor_exponents(name);
            if (exponents.size() != 1) {
                return false;
            }
            *exponent_out = exponents[0];
            return true;
        }
        *exponent_out = fbs_model->get_value_info_exponent(name);
        return true;
    }

    static bool parse_and_check_quant_type(fbs::FbsModel *fbs_model,
                                           const std::string &node_name,
                                           const char *op_name,
                                           base::ElemwiseOpKind kind,
                                           quant_type_t *qt_out)
    {
        quant_type_t quant_type = QUANT_TYPE_NONE;
        fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);
        if (!base::ElemwiseContract::expected_dtypes(kind, quant_type, nullptr, nullptr)) {
            ESP_LOGE(op_name, "Unsupported quant_type %s", quant_type_to_string(quant_type));
            return false;
        }
        *qt_out = quant_type;
        return true;
    }

    static bool check_mod_fmod(fbs::FbsModel *fbs_model, const std::string &node_name)
    {
        int fmod = 0;
        fbs_model->get_operation_attribute(node_name, "fmod", fmod);
        if (fmod != 1) {
            ESP_LOGE("Mod", "Unsupported fmod=%d; only fmod=1 (C-style fmod) is supported", fmod);
            return false;
        }
        return true;
    }

    static bool fetch_and_check_io_ports(fbs::FbsModel *fbs_model,
                                         const std::string &node_name,
                                         const char *op_name,
                                         bool is_variadic,
                                         std::vector<std::string> *inputs_out,
                                         std::vector<std::string> *outputs_out)
    {
        if (fbs_model->get_operation_inputs_and_outputs(node_name, *inputs_out, *outputs_out) != ESP_OK ||
            outputs_out->size() != 1 || (is_variadic ? inputs_out->empty() : inputs_out->size() != 2)) {
            ESP_LOGE(op_name,
                     "%s: invalid input/output count (%d/%d)",
                     node_name.c_str(),
                     static_cast<int>(inputs_out->size()),
                     static_cast<int>(outputs_out->size()));
            return false;
        }
        return true;
    }

    static bool check_io_dtypes(fbs::FbsModel *fbs_model,
                                const std::string &node_name,
                                const char *op_name,
                                base::ElemwiseOpKind kind,
                                quant_type_t qt,
                                const std::vector<std::string> &inputs,
                                const std::string &output)
    {
        dtype_t exp_in_dtype = DATA_TYPE_UNDEFINED;
        dtype_t exp_out_dtype = DATA_TYPE_UNDEFINED;
        if (!base::ElemwiseContract::expected_dtypes(kind, qt, &exp_in_dtype, &exp_out_dtype)) {
            return false;
        }
        for (size_t i = 0; i < inputs.size(); ++i) {
            const dtype_t dt = get_fbs_tensor_dtype(fbs_model, inputs[i]);
            if (dt != exp_in_dtype) {
                ESP_LOGE(op_name,
                         "%s: input[%d] dtype %s does not match expected %s",
                         node_name.c_str(),
                         static_cast<int>(i),
                         dtype_to_string(dt),
                         dtype_to_string(exp_in_dtype));
                return false;
            }
        }
        const dtype_t out_dtype = get_fbs_tensor_dtype(fbs_model, output);
        if (out_dtype != exp_out_dtype) {
            ESP_LOGE(op_name,
                     "%s: output dtype %s does not match expected %s",
                     node_name.c_str(),
                     dtype_to_string(out_dtype),
                     dtype_to_string(exp_out_dtype));
            return false;
        }
        return true;
    }

    static bool check_variadic_quant_exponents(fbs::FbsModel *fbs_model,
                                               const std::string &node_name,
                                               const char *op_name,
                                               quant_type_t qt,
                                               const std::vector<std::string> &inputs,
                                               const std::string &output)
    {
        if (qt != QUANT_TYPE_SYMM_8BIT && qt != QUANT_TYPE_SYMM_16BIT) {
            return true;
        }
        int out_exp = 0;
        if (!try_get_fbs_per_tensor_exponent(fbs_model, output, &out_exp)) {
            ESP_LOGE(op_name, "%s: quantized %s requires a per-tensor output exponent", node_name.c_str(), op_name);
            return false;
        }
        for (size_t i = 0; i < inputs.size(); ++i) {
            int in_exp = 0;
            if (!try_get_fbs_per_tensor_exponent(fbs_model, inputs[i], &in_exp)) {
                ESP_LOGE(op_name,
                         "%s: quantized %s input[%d] requires a per-tensor exponent",
                         node_name.c_str(),
                         op_name,
                         static_cast<int>(i));
                return false;
            }
            if (in_exp != out_exp) {
                ESP_LOGE(op_name,
                         "%s: quantized %s requires matching input/output exponents (in[%d]=%d, out=%d)",
                         node_name.c_str(),
                         op_name,
                         static_cast<int>(i),
                         in_exp,
                         out_exp);
                return false;
            }
        }
        return true;
    }

    static bool validate_common(fbs::FbsModel *fbs_model,
                                const std::string &node_name,
                                const char *op_name,
                                base::ElemwiseOpKind kind,
                                bool is_variadic,
                                quant_type_t *qt_out,
                                std::vector<std::string> *inputs_out,
                                std::vector<std::string> *outputs_out)
    {
        if (!fbs_model) {
            ESP_LOGE(op_name, "%s: null FbsModel", node_name.c_str());
            return false;
        }
        return parse_and_check_quant_type(fbs_model, node_name, op_name, kind, qt_out) &&
            fetch_and_check_io_ports(fbs_model, node_name, op_name, is_variadic, inputs_out, outputs_out) &&
            check_io_dtypes(fbs_model, node_name, op_name, kind, *qt_out, *inputs_out, (*outputs_out)[0]);
    }
};

} // namespace

template <typename BaseOp>
Elementwise<BaseOp>::Elementwise(const char *name, module_inplace_t inplace, quant_type_t quant_type) :
    Module(name, inplace, quant_type)
{
}

template <typename BaseOp>
Elementwise<BaseOp>::~Elementwise() = default;

template <typename BaseOp>
std::vector<std::vector<int>> Elementwise<BaseOp>::get_output_shape(std::vector<std::vector<int>> &input_shapes)
{
    if constexpr (BaseOp::kIsVariadic) {
        assert(!input_shapes.empty());
        std::vector<int> out = input_shapes[0];
        for (size_t i = 1; i < input_shapes.size(); ++i) {
            out = base::get_multidirectional_broadcasting_shape(out, input_shapes[i]);
        }
        return {out};
    } else {
        return {base::get_multidirectional_broadcasting_shape(input_shapes[0], input_shapes[1])};
    }
}

template <typename BaseOp>
void Elementwise<BaseOp>::forward(ModelContext *context, runtime_mode_t mode)
{
    TensorBase *output = context->get_tensor(m_outputs_index[0]);
    if constexpr (BaseOp::kIsVariadic) {
        const size_t n = m_inputs_index.size();
        if (n == 0) {
            return;
        }
        if (n == 1) {
            TensorBase *input0 = context->get_tensor(m_inputs_index[0]);
            if (!base::ElemwiseContract::check_same_quant_exponent(BaseOp::op_name(), &input0, 1, output)) {
                return;
            }
            if (output->get_element_ptr() != input0->get_element_ptr()) {
                output->assign(input0);
            }
            return;
        }
        if (n == 2) {
            TensorBase *input0 = context->get_tensor(m_inputs_index[0]);
            TensorBase *input1 = context->get_tensor(m_inputs_index[1]);
            m_exec(input0, input1, output, mode);
            return;
        }

        std::vector<TensorBase *> inputs(n);
        for (size_t i = 0; i < n; ++i) {
            inputs[i] = context->get_tensor(m_inputs_index[i]);
        }
        if (!base::ElemwiseContract::check_same_quant_exponent(BaseOp::op_name(), inputs.data(), n, output)) {
            return;
        }
        const size_t anchor = ElemwiseHelper::select_variadic_anchor(inputs, output);
        const size_t first_other = (anchor == 0) ? 1 : 0;

        m_exec(inputs[anchor], inputs[first_other], output, mode);
        for (size_t i = 0; i < n; ++i) {
            if (i != anchor && i != first_other) {
                m_exec(output, inputs[i], output, mode);
            }
        }
    } else {
        TensorBase *input0 = context->get_tensor(m_inputs_index[0]);
        TensorBase *input1 = context->get_tensor(m_inputs_index[1]);
        m_exec(input0, input1, output, mode);
    }
}

template <typename BaseOp>
void Elementwise<BaseOp>::print()
{
    ESP_LOGI(BaseOp::op_name(),
             "quant_type: %s, input feature map size: %d.",
             quant_type_to_string(quant_type),
             static_cast<int>(m_inputs_index.size()));
}

template <typename BaseOp>
Module *Elementwise<BaseOp>::deserialize(fbs::FbsModel *fbs_model, std::string node_name)
{
    quant_type_t quant_type = QUANT_TYPE_NONE;
    if (!ElemwiseHelper::validate_node<BaseOp>(fbs_model, node_name, &quant_type)) {
        return nullptr;
    }

    // Compare ops always produce 1-byte DATA_TYPE_BOOL; only allow in-place when input is also 1 byte (SYMM_8BIT).
    const module_inplace_t inplace =
        (BaseOp::kOpKind == base::ElemwiseOpKind::Compare && quant_type != QUANT_TYPE_SYMM_8BIT)
        ? MODULE_NON_INPLACE
        : MODULE_INPLACE_CHANGED_BUFFER;
    return new Elementwise<BaseOp>(node_name.c_str(), inplace, quant_type);
}

template class Elementwise<base::Add>;
template class Elementwise<base::Sub>;
template class Elementwise<base::Mul>;
template class Elementwise<base::Div>;
template class Elementwise<base::Pow>;
template class Elementwise<base::Mod>;
template class Elementwise<base::Equal>;
template class Elementwise<base::Greater>;
template class Elementwise<base::GreaterOrEqual>;
template class Elementwise<base::Less>;
template class Elementwise<base::LessOrEqual>;
template class Elementwise<base::And>;
template class Elementwise<base::Or>;
template class Elementwise<base::Xor>;
template class Elementwise<base::Min>;
template class Elementwise<base::Max>;

} // namespace module
} // namespace dl
