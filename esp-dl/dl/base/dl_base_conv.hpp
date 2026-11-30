#pragma once

#include "dl_base.hpp"
#include "dl_define.hpp"
#include "dl_tensor_base.hpp"
#include <utility>
#include <vector>

namespace dl {
namespace base {

struct ConvArgs;

/**
 * @brief Base layer Conv operator responsible for argument preparation,
 *        dual-core dispatch, and self-contained kernel execution (both standard and depthwise Conv).
 */
class Conv {
public:
    Conv(activation_type_t activation = Linear,
         std::vector<int> pads = {0, 0, 0, 0},
         std::vector<int> dilations = {1, 1},
         std::vector<int> strides = {1, 1},
         int group = 1,
         quant_type_t quant_type = QUANT_TYPE_NONE) :
        m_pads(std::move(pads)),
        m_dilations(std::move(dilations)),
        m_strides(std::move(strides)),
        m_group(group),
        m_activation(activation),
        m_quant_type(quant_type)
    {
    }

    ~Conv() = default;

    void operator()(TensorBase *input,
                    TensorBase *filter,
                    TensorBase *bias,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;

    const std::vector<int> &pads() const { return m_pads; }
    const std::vector<int> &dilations() const { return m_dilations; }
    const std::vector<int> &strides() const { return m_strides; }
    int group() const { return m_group; }
    activation_type_t activation() const { return m_activation; }
    quant_type_t quant_type() const { return m_quant_type; }

private:
    struct MacShiftOwner;

    bool fill_args(ConvArgs &args,
                   MacShiftOwner &mac_shift_owner,
                   TensorBase *input,
                   TensorBase *filter,
                   TensorBase *bias,
                   TensorBase *output) const;

#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
    static int split_args(ConvArgs args[2], runtime_mode_t mode);
#endif

    std::vector<int> m_pads;
    std::vector<int> m_dilations;
    std::vector<int> m_strides;
    int m_group;
    activation_type_t m_activation;
    quant_type_t m_quant_type;
};

} // namespace base
} // namespace dl
