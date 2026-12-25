#pragma once

#include "dl_base.hpp"
#include "dl_tensor_base.hpp"

namespace dl {
namespace base {

/**
 * @brief Base layer LayerNormalization operator responsible for argument filling,
 *        kernel selection, dual-core row splitting, and direct execution.
 *
 * @note Quantized (INT8 / INT16) execution enforces inner_dim <= 65535 so PIE
 *       Pass-1 int32 row-sum (int16) and sum-of-squares (int8) accumulators
 *       never saturate. FLOAT has no upper inner_dim cap.
 */
class LayerNormalization {
public:
    LayerNormalization(int axis = -1, float epsilon = 1e-5f) : m_axis(axis), m_epsilon(epsilon) {}

    ~LayerNormalization() = default;

    void operator()(TensorBase *input,
                    TensorBase *scale,
                    TensorBase *bias,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;

    int axis() const { return m_axis; }
    float epsilon() const { return m_epsilon; }

protected:
    // Defined privately in dl_base_layernorm.cpp; keeps LayerNormArgs and internal helpers out of this header.
    struct Impl;

private:
    int m_axis;
    float m_epsilon;
};

} // namespace base
} // namespace dl
