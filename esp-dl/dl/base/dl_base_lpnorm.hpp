#pragma once

#include "dl_base.hpp"
#include "dl_tensor_base.hpp"

namespace dl {
namespace base {

/**
 * @brief Base layer LpNormalization operator responsible for argument filling,
 *        kernel selection, dual-core splitting, and direct execution.
 */
class LpNormalization {
public:
    LpNormalization(int axis = -1, int p = 2) : m_axis(axis), m_p(p) {}

    ~LpNormalization() = default;

    void operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode = RUNTIME_MODE_AUTO) const;

    int axis() const { return m_axis; }
    int p() const { return m_p; }

protected:
    // Defined privately in dl_base_lpnorm.cpp; keeps LpNormArgs and internal helpers out of this header.
    struct Impl;

private:
    int m_axis;
    int m_p;
};

} // namespace base
} // namespace dl
