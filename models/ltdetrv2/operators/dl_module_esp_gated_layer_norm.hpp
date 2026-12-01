#pragma once

// ---------------------------------------------------------------------------
// EspGatedLayerNorm — fused D-FINE decoder Gate + LayerNormalization.
//
// A single node replaces the 6-op ONNX sub-graph
//
//     gate_logits ─ Sigmoid ─ Split ─┬─ Mul(x1) ─┐
//                                    └─ Mul(x2) ─┴─ Add ─ LayerNormalization ─ Y
//
// (D-FINE / RTDETRv2 ``Gate`` block, see
//  lightly-train/src/lightly_train/_task_models/object_detection_components/
//  dfine_decoder.py::Gate.forward).
//
// Semantics (fp32 reference):
//     g   = sigmoid(gate_logits)            [B, L, 2C]
//     g1  = g[..., :C]                      [B, L,  C]
//     g2  = g[...,  C:]                     [B, L,  C]
//     mix = g1 * x1 + g2 * x2               [B, L,  C]
//     Y   = layer_norm(mix, gamma, beta, eps) along last dim
//
// Why fuse?
//
// * Numerical stability. The gate values are ``sigmoid`` outputs in [0, 1];
//   per-tensor int8 quantization collapses low-magnitude gate ×
//   residual products near zero and loses the fine mixing coefficient
//   distinction that the decoder relies on. Fusing keeps the entire
//   Gate + LayerNorm computation in fp32 internally, so only the three
//   activation inputs (gate_logits, x1, x2) and one output are re-quantized.
//
// * Fewer quantization boundaries + kernel dispatches. The unfused path
//   materializes gate ``[B, L, 2C]``, two Mul outputs ``[B, L, C]``, one
//   Add output, and the LayerNorm intermediate — five intermediate
//   activation tensors, each with its own int8/int16 scale. The fused
//   kernel walks each row once and writes Y once.
//
// Contract (must stay in sync with):
//   lightly-train/espdl_deploy/custom_ops/esp_gated_layer_norm_fusion.py
//
//   inputs (per-tensor symmetric quantization):
//     0. gate_logits [..., 2C]           required (activation)
//     1. x1          [..., C]            required (activation)
//     2. x2          [..., C]            required (activation)
//     3. scale       [C]                 required (parameter)
//     4. bias        [C]                 optional (parameter)
//
//   attributes:
//     - epsilon : FLOAT, optional (default 1e-5). LayerNorm eps.
//
//   output:
//     0. Y           [..., C]  (same rank as x1; last dim = C)
//
// Layout: sequence-major (non-spatial), treated as OTHER_OP.
// ---------------------------------------------------------------------------

#include "dl_module_base.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace dl {
namespace module {

class EspGatedLayerNorm : public Module {
public:
    EspGatedLayerNorm(const char *name,
                      float epsilon,
                      module_inplace_t inplace = MODULE_NON_INPLACE,
                      quant_type_t quant_type = QUANT_TYPE_NONE);

    ~EspGatedLayerNorm() override;

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override;

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO) override;

    void forward_args(void *args) override;

    void print() override;

    // Registered as "GatedLayerNorm" by ltdetrv2::register_private_ops().
    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name);

    // Row range + all loop-invariant scalars. Public so the free-standing
    // kernels in the .cpp can take it by const reference.
    struct GLNTask {
        const void *gate = nullptr;
        const void *x1 = nullptr;
        const void *x2 = nullptr;
        void *y = nullptr;
        // gamma/beta already dequantized to fp32, indexed by channel.
        const float *scale_f = nullptr;
        const float *bias_f = nullptr;
        // sigmoid(|gate_q| << shift * gate_scale) tabulated; see sig_from_lut.
        const float *sig_lut = nullptr;
        int sig_lut_max = 0;
        int sig_lut_shift = 0;
        float sig_lut_istep = 1.f;
        float x1_scale = 1.f;
        float x2_scale = 1.f;
        float y_rescale = 1.f;
        int gate_stride = 0;
        int C = 0;
        // Per-task scratch of length C. Owned by forward() for the whole
        // dual-core call. The worker stack is 2048 bytes, so this cannot be a
        // local array inside forward_args.
        float *mixed = nullptr;
        int64_t row_begin = 0;
        int64_t row_end = 0;
        float epsilon = 1e-5f;
        // Set when gate/x1/x2/Y all share the module's quant_type, which lets
        // forward_args take the templated single-dtype kernel.
        bool uniform_dtype = false;
        // Only consulted on the generic path.
        int gate_dtype = 0;
        int x1_dtype = 0;
        int x2_dtype = 0;
        int y_dtype = 0;
    };

private:
    // Cached sigmoid table over the gate's quantized domain. Rebuilt only when
    // the gate exponent changes, which in practice means once per model load.
    void rebuild_sigmoid_lut(int gate_exponent, int abs_q_max);

    float epsilon_ = 1e-5f;
    float *sigmoid_lut_ = nullptr;
    int sigmoid_lut_max_ = 0;
    int sigmoid_lut_shift_ = 0;
    int sigmoid_lut_exp_ = INT32_MIN;
    int sigmoid_lut_qmax_ = -1;
};

} // namespace module
} // namespace dl
