#pragma once

#include "dl_base_conv.hpp"
#include "dl_module_base.hpp"
#include "esp_log.h"
#include <string>
#include <utility>

namespace dl {
namespace module {

/**
 * @brief Activation(Conv(input, filter) + bias).
 *
 */
class Conv : public Module {
private:
    base::Conv m_conv;
    bool is_bias_reseted;

    void reset_bias(ModelContext *context)
    {
        if (is_bias_reseted == false) {
            if (m_inputs_index.size() == 3) {
                TensorBase *bias = context->get_tensor(m_inputs_index[2]);
                if (bias) {
                    bias->reset_bias_layout(quant_type, m_conv.group() != 1);
                }
            }
            is_bias_reseted = true;
        }
    }

public:
    /**
     * @brief Construct a new Conv object.
     *
     * @param activation      activation of Conv, if you don't specify anything, no activation is applied
     * @param pads            the shape must be 2 or 4, the value of each position is: [pads top, pads bottom, pads
     * left, pads right]
     * @param dilations       dilation value along each spatial axis of the filter
     * @param strides         stride along each spatial axis
     * @param group           group of Conv
     * @param name            name of module
     */
    Conv(activation_type_t activation = Linear,
         std::vector<int> pads = {},
         std::vector<int> dilations = {},
         std::vector<int> strides = {},
         const char *name = NULL,
         const int group = 1,
         quant_type_t quant_type = QUANT_TYPE_NONE) :
        Module(name, MODULE_NON_INPLACE, quant_type),
        m_conv(activation, std::move(pads), std::move(dilations), std::move(strides), group, quant_type),
        is_bias_reseted(false)
    {
    }

    /**
     * @brief Destroy the Conv object.
     *
     */
    ~Conv() {}

    /**
     * @brief Calculate the output shape
     *
     * @param input_shape The shape of inputs
     *
     * @return output shape
     */
    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes)
    {
        if (input_shapes.size() < 2) {
            ESP_LOGE("Conv", "Expected at least 2 input shapes, got %zu", input_shapes.size());
            return {};
        }
        std::vector<int> input_shape = input_shapes[0];
        std::vector<int> filter_shape = input_shapes[1];
        std::vector<int> output_shape = input_shape;

        const std::vector<int> &pads = m_conv.pads();
        const std::vector<int> &dilations = m_conv.dilations();
        const std::vector<int> &strides = m_conv.strides();
        const int group = m_conv.group();

        // refer to https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
        if (input_shape.size() == 3) {
            if (filter_shape.size() < 3 || pads.size() < 2 || dilations.size() < 1 || strides.size() < 1 ||
                strides[0] <= 0) {
                ESP_LOGE("Conv",
                         "Invalid 1-D Conv params (filter_rank=%zu, pads=%zu, dilations=%zu, strides=%zu)",
                         filter_shape.size(),
                         pads.size(),
                         dilations.size(),
                         strides.size());
                return {};
            }
            output_shape[1] =
                (input_shape[1] + pads[0] + pads[1] - dilations[0] * (filter_shape[0] - 1) - 1) / strides[0] + 1;
            output_shape[2] = group == 1 ? filter_shape[2] : input_shape[2];
        } else if (input_shape.size() == 4) {
            if (filter_shape.size() < 4 || pads.size() < 4 || dilations.size() < 2 || strides.size() < 2 ||
                strides[0] <= 0 || strides[1] <= 0) {
                ESP_LOGE("Conv",
                         "Invalid 2-D Conv params (filter_rank=%zu, pads=%zu, dilations=%zu, strides=%zu)",
                         filter_shape.size(),
                         pads.size(),
                         dilations.size(),
                         strides.size());
                return {};
            }
            output_shape[1] =
                (input_shape[1] + pads[0] + pads[1] - dilations[0] * (filter_shape[0] - 1) - 1) / strides[0] + 1;
            output_shape[2] =
                (input_shape[2] + pads[2] + pads[3] - dilations[1] * (filter_shape[1] - 1) - 1) / strides[1] + 1;
            output_shape[3] = group == 1 ? filter_shape[3] : input_shape[3];
        } else {
            ESP_LOGE("Conv", "Unsupported input rank: %zu", input_shape.size());
            return {};
        }

        return {output_shape};
    }

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO)
    {
        reset_bias(context);

        TensorBase *input = context->get_tensor(m_inputs_index[0]);
        TensorBase *filter = context->get_tensor(m_inputs_index[1]);
        TensorBase *bias = nullptr;
        if (m_inputs_index.size() == 3) {
            bias = context->get_tensor(m_inputs_index[2]);
        }
        TensorBase *output = context->get_tensor(m_outputs_index[0]);

        m_conv(input, filter, bias, output, mode);
    }

    /**
     * @brief deserialize Conv module instance by node serialization information
     */
    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name)
    {
        Module *conv_op = nullptr;

        std::vector<int> pads;
        std::vector<int> strides;
        std::vector<int> dilations;
        int group = 1;
        activation_type_t activation_type;
        quant_type_t quant_type = QUANT_TYPE_NONE;
        std::string quant_type_str;
        fbs_model->get_operation_attribute(node_name, "pads", pads);
        fbs_model->get_operation_attribute(node_name, "strides", strides);
        fbs_model->get_operation_attribute(node_name, "dilations", dilations);
        fbs_model->get_operation_attribute(node_name, "group", group);
        fbs_model->get_operation_attribute(node_name, "activation", activation_type);
        // Prebuilt fbs_model only maps S8/S16/F32. Read the raw string first so
        // W8A16 is not lost if the library treats it as unknown.
        if (fbs_model->get_operation_attribute(node_name, "quant_type", quant_type_str) == ESP_OK &&
            quant_type_str == "W8A16") {
            quant_type = QUANT_TYPE_SYMM_W8A16;
        } else {
            fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);
        }

        // Create module
        if (quant_type == QUANT_TYPE_SYMM_8BIT || quant_type == QUANT_TYPE_SYMM_16BIT ||
            quant_type == QUANT_TYPE_SYMM_W8A16) {
            if (pads.size() == 4) {
                pads = {pads[0], pads[2], pads[1], pads[3]};
            } else if (pads.size() == 0) {
                pads = {0, 0, 0, 0};
            }
            conv_op = new Conv(activation_type, pads, dilations, strides, node_name.c_str(), group, quant_type);
        }

        return conv_op;
    }

    void print()
    {
        ESP_LOGI("Conv",
                 "pads: %s, strides: %s, dilations: %s, group: %d, activation: %s, "
                 "quant_type: %s.",
                 vector_to_string(m_conv.pads()).c_str(),
                 vector_to_string(m_conv.strides()).c_str(),
                 vector_to_string(m_conv.dilations()).c_str(),
                 m_conv.group(),
                 activation_type_to_string(m_conv.activation()),
                 quant_type_to_string(quant_type));
    }
};
} // namespace module
} // namespace dl
