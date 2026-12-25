#pragma once

#include "dl_base_lpnorm.hpp"
#include "dl_module_base.hpp"
#include <string>
#include <vector>

namespace dl {
namespace module {

/**
 * @brief LpNormalization operator as defined in ONNX.
 *
 * Given a tensor, apply Lp-normalization along the provided axis:
 * output = input / Lp_norm(input, axis).
 * When the Lp norm is zero, the output is defined to be zero.
 *
 * Delegates execution to base::LpNormalization, which selects the fused
 * PIE SIMD kernel (or C reference kernel) and handles dual-core splitting.
 *
 * Reference: https://onnx.ai/onnx/operators/onnx__LpNormalization.html
 */
class LpNormalization : public Module {
private:
    base::LpNormalization m_lpnorm; /*!< Base layer LpNormalization executor */

public:
    LpNormalization(int axis = -1,
                    int p = 2,
                    const char *name = NULL,
                    module_inplace_t inplace = MODULE_NON_INPLACE,
                    quant_type_t quant_type = QUANT_TYPE_NONE);

    ~LpNormalization() override;

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override;

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO) override;

    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name);

    void print() override;
};

} // namespace module
} // namespace dl
