#pragma once

#include "dl_module_softmax.hpp"

#include <cmath>

namespace dl {
namespace module {

class ChannelAggregation : public Module {
private:
    Softmax m_exp;

public:
    ChannelAggregation(const char *name = NULL,
                       module_inplace_t inplace = MODULE_NON_INPLACE,
                       quant_type_t quant_type = QUANT_TYPE_FLOAT32) :
        Module(name, inplace, quant_type), m_exp("channel_aggregation_exp", -1, inplace, QUANT_TYPE_FLOAT32)
    {
    }

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override
    {
        const auto &input = input_shapes[0];
        if (input.size() != 4) {
            return {};
        }
        return {{input[0], input[2] * 2, input[3]}};
    }

    void forward(ModelContext *context, runtime_mode_t mode) override
    {
        TensorBase *input = context->get_tensor(m_inputs_index[0]);
        TensorBase *output = context->get_tensor(m_outputs_index[0]);
        const auto &shape = input->get_shape();
        if (shape.size() != 4 || input->get_dtype() != DATA_TYPE_FLOAT || output->get_dtype() != DATA_TYPE_FLOAT) {
            return;
        }
        const int channels = shape[1];
        const int features = shape[2];
        const int frames = shape[3];
        const int channel_stride = input->axis_offset[1];
        const int feature_stride = input->axis_offset[2];
        const int frame_stride = input->axis_offset[3];
        const int output_feature_stride = output->axis_offset[1];
        const int output_frame_stride = output->axis_offset[2];
        const float *input_values = input->get_element_ptr<float>();
        float *output_values = output->get_element_ptr<float>();
        if (channels > 16 || channels < 2) {
            return;
        }
        for (int feature = 0; feature < features; ++feature) {
            for (int frame = 0; frame < frames; ++frame) {
                const int offset = feature * feature_stride + frame * frame_stride;
                float maximum = input_values[offset];
                for (int channel = 1; channel < channels; ++channel) {
                    maximum = DL_MAX(maximum, input_values[channel * channel_stride + offset]);
                }
                float exp_sum = 0.0f;
                float exp_values[16];
                float weighted_values[16];
                for (int channel = 0; channel < channels; ++channel) {
                    exp_values[channel] =
                        m_exp.exp_float_lut(input_values[channel * channel_stride + offset] - maximum);
                    exp_sum += exp_values[channel];
                }
                float weighted_sum = 0.0f;
                for (int channel = 0; channel < channels; ++channel) {
                    const float value = input_values[channel * channel_stride + offset];
                    const float weight = exp_values[channel] / exp_sum;
                    weighted_values[channel] = value * weight;
                    weighted_sum += weighted_values[channel];
                }
                const float mean = weighted_sum / channels;
                float variance = 0.0f;
                for (int channel = 0; channel < channels; ++channel) {
                    const float difference = weighted_values[channel] - mean;
                    variance += difference * difference;
                }
                variance = DL_MAX(variance / (channels - 1), 0.0f);
                output_values[feature * output_feature_stride + frame * output_frame_stride] = weighted_sum;
                output_values[(features + feature) * output_feature_stride + frame * output_frame_stride] =
                    std::sqrt(variance);
            }
        }
    }

    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name)
    {
        return new ChannelAggregation(node_name.c_str(), MODULE_NON_INPLACE, QUANT_TYPE_FLOAT32);
    }
};

} // namespace module
} // namespace dl
