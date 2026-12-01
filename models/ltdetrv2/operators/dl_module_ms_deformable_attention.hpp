#pragma once

// ---------------------------------------------------------------------------
// MSDeformableAttention — ESP-DL Module implementation for the custom
// Multi-Scale Deformable Cross-Attention op emitted by the LTDETRv2-S
// deployment pipeline (see esp-ppq/esp_ppq/samples/LTDETRv2/).
//
// The Python (esp-ppq / torch) and C++ (esp-dl) sides share a single
// contract:
//
//   inputs (as they appear in the ONNX / .espdl graph):
//     0. value              float  [bs, N_v, num_heads, head_dim]
//     1. sampling_locations float  [bs, N_q, num_heads, total_points, 2]  (in [0, 1])
//     2. attention_weights  float  [bs, N_q, num_heads, total_points]     (softmaxed)
//
//   attributes (INTS on the ONNX node):
//     - spatial_shapes   = [H0, W0, H1, W1, ...]   (flattened)
//     - num_points_list  = [p0, p1, ...]           (one per level)
//
//   output:
//     - out              float  [bs, N_q, num_heads * head_dim]
//
// Sampling semantics match ``F.grid_sample(mode="bilinear",
// padding_mode="zeros", align_corners=False)`` applied per-level to the
// value tensor sliced at that level's H*W. Coordinates arrive in ``[0, 1]``
// (top-left origin) as computed by D-FINE's reference-point arithmetic; the
// kernel internally converts to pixel-space via ``x_pixel = loc_x * W - 0.5``.
//
// See esp-ppq/esp_ppq/samples/LTDETRv2/custom_ops/ms_deformable_attention.py
// for the matching Python-side definition (autograd.Function + ONNX
// symbolic + esp-ppq operation handler).
// ---------------------------------------------------------------------------

#include "dl_module_base.hpp"

#include <string>
#include <vector>

namespace dl {
namespace module {

class MSDeformableAttention : public Module {
public:
    MSDeformableAttention(const char *name,
                          std::vector<int> spatial_shapes,
                          std::vector<int> num_points_list,
                          module_inplace_t inplace = MODULE_NON_INPLACE,
                          quant_type_t quant_type = QUANT_TYPE_NONE);

    ~MSDeformableAttention() override = default;

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override;

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO) override;

    void forward_args(void *args) override;

    void print() override;

    // Registered as "MSDeformableAttention" by ltdetrv2::register_private_ops().
    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name);

private:
    // Attribute state - captured at deserialize time, treated as compile-time
    // constants for the life of the model (the ONNX exporter emits them as
    // INTS attributes on the node, not as tensor inputs, so they are known
    // before we ever touch a runtime tensor).
    //
    // spatial_shapes_ is the flat [H0, W0, H1, W1, ...] layout to keep the
    // attribute name identical to the Python side. num_points_list_ has one
    // entry per level; ``std::size(spatial_shapes_) == 2 * num_points_list_.size()``.
    std::vector<int> spatial_shapes_;
    std::vector<int> num_points_list_;

    // Cached derived state - populated once in the constructor so the hot
    // loop in forward() does not recompute them per call.
    std::vector<int> level_value_offsets_; // prefix sum of H_l*W_l, size num_levels+1
    std::vector<int> level_point_offsets_; // prefix sum of num_points_list_,   size num_levels+1
    int num_levels_ = 0;
    int total_points_ = 0;
};

} // namespace module
} // namespace dl
