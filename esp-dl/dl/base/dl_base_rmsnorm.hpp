#pragma once

#include "dl_base.hpp"
#include "dl_tensor_base.hpp"

namespace dl {
namespace base {

/**
 * @brief Base layer RMSNormalization operator responsible for argument filling,
 *        kernel selection, dual-core row splitting, and direct execution.
 */
class RMSNormalization {
public:
    RMSNormalization(int axis = -1, float epsilon = 1e-5f) : m_axis(axis), m_epsilon(epsilon) {}

    ~RMSNormalization() = default;

    void operator()(TensorBase *input,
                    TensorBase *scale,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;

    int axis() const { return m_axis; }
    float epsilon() const { return m_epsilon; }

protected:
    // Defined privately in dl_base_rmsnorm.cpp; keeps RMSNormArgs and internal helpers out of this header.
    struct Impl;

private:
    int m_axis;
    float m_epsilon;
};

} // namespace base
} // namespace dl
