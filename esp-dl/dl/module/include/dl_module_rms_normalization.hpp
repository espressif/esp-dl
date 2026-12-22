#pragma once

#include "dl_base_rmsnorm.hpp"
#include "dl_module_base.hpp"
#include <string>
#include <vector>

namespace dl {
namespace module {

/**
 * @brief RMSNormalization (Root Mean Square Normalization):
 *        rms = sqrt(mean(X^2) + epsilon), Y = (X / rms) * Scale.
 *
 * Delegates execution to base::RMSNormalization, which selects the fused
 * PIE SIMD kernel (or C reference kernel) and handles dual-core row splitting.
 *
 * Reference: https://onnx.ai/onnx/operators/onnx__RMSNormalization.html
 */
class RMSNormalization : public Module {
private:
    base::RMSNormalization m_rmsnorm; /*!< Base layer RMSNormalization executor */

public:
    RMSNormalization(int axis = -1,
                     float epsilon = 1e-5f,
                     const char *name = NULL,
                     module_inplace_t inplace = MODULE_NON_INPLACE,
                     quant_type_t quant_type = QUANT_TYPE_NONE);

    ~RMSNormalization() override;

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override;

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO) override;

    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name);

    void print() override;
};

} // namespace module
} // namespace dl
