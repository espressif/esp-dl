#pragma once

#include "dl_base_conv.hpp"
#include "dl_module_base.hpp"
#include <string>
#include <vector>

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

    void reset_bias(ModelContext *context);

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
         quant_type_t quant_type = QUANT_TYPE_NONE);

    /**
     * @brief Destroy the Conv object.
     *
     */
    ~Conv() override;

    /**
     * @brief Calculate the output shape
     *
     * @param input_shapes The shape of inputs
     *
     * @return output shape
     */
    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override;

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO) override;

    /**
     * @brief deserialize Conv module instance by node serialization information
     */
    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name);

    void print() override;
};

} // namespace module
} // namespace dl
