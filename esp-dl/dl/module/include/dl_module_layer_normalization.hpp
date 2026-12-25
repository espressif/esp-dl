#pragma once

#include "dl_base_layernorm.hpp"
#include "dl_module_base.hpp"
#include <string>
#include <vector>

namespace dl {
namespace module {

/**
 * @brief Normalize X over shape[axis:] and apply Scale and optional Bias.
 *
 * Delegates execution to base::LayerNormalization, which selects the fused
 * PIE SIMD kernel (or C reference kernel) and handles dual-core row splitting.
 * Only the single output Y is supported; optional ONNX training outputs
 * (Mean, InvStdDev) are rejected during deserialization.
 *
 * Reference: https://onnx.ai/onnx/operators/onnx__LayerNormalization.html
 */
class LayerNormalization : public Module {
private:
    base::LayerNormalization m_layernorm; /*!< Base layer LayerNormalization executor */

public:
    LayerNormalization(int axis = -1,
                       float epsilon = 1e-5f,
                       const char *name = NULL,
                       module_inplace_t inplace = MODULE_NON_INPLACE,
                       quant_type_t quant_type = QUANT_TYPE_NONE);

    ~LayerNormalization() override;

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override;

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO) override;

    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name);

    void print() override;
};

} // namespace module
} // namespace dl
