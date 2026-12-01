#pragma once

// ---------------------------------------------------------------------------
// EspDFineBoxDecode — fused D-FINE ``distance2bbox`` decoder.
//
// A single node replaces the ~15-op ONNX sub-graph that lowers
// ``lightly_train.espdl_deploy.custom_ops.distance2bbox_rewrite
// .distance2bbox_vectorized`` after ``install_distance2bbox_rewrite_patch``:
//
//     points   ─┬─ Slice([...,0:2])                                ─ xy   ─┬─
//               └─ Slice([...,2:4]) ─ Div(reg_scale) ── wh_scale ─┐        ├─
//     distance ─┬─ Slice([...,0:2]) ─ Add(0.5*rs) ─ Mul(wh_scale) ─ lt ──┐ │
//               └─ Slice([...,2:4]) ─ Add(0.5*rs) ─ Mul(wh_scale) ─ rb ┐ │ │
//                                                                    Sub  │
//                                                              xy1 ──────┘│
//                                                                    Add   │
//                                                              xy2 ────────┘
//     Concat([ Mul(Add(xy1,xy2), 0.5), Sub(xy2, xy1) ], axis=-1) ─ boxes
//
// (D-FINE / LTDETRv2 / RTDETRv2 decoder bbox refinement — see
// ``lightly_train._task_models.object_detection_components.dfine_utils
// .distance2bbox`` and the vectorized ONNX-friendly rewrite in
// ``espdl_deploy/custom_ops/distance2bbox_rewrite.py``.)
//
// Semantics (fp32 reference):
//
//     rs        = |reg_scale|                        (scalar)
//     wh_scale  = points[..., 2:4] / rs              [..., 2]
//     lt        = (0.5*rs + distance[..., 0:2]) * wh_scale
//     rb        = (0.5*rs + distance[..., 2:4]) * wh_scale
//     xy1       = points[..., 0:2] - lt
//     xy2       = points[..., 0:2] + rb
//     boxes[..., 0:2] = (xy1 + xy2) * 0.5            (new cx, cy)
//     boxes[..., 2:4] = xy2 - xy1                    (new w, h)
//
// Why fuse?
//
// * Every intermediate — the four Slices, the two Adds with the scalar
//   ``0.5*rs``, the ``Div``, the two ``Mul`` with ``wh_scale``, the two
//   Sub/Add producing ``xy1``/``xy2``, the final ``Sub``/``Add``/``Mul``
//   before ``Concat`` — carries its own per-tensor int8/int16 scale.
//   The requantize-linear steps materialize as ``scale=2``, ``scale=0.5``
//   pairs (visible in the exported ``.espdl``). Coordinate error
//   compounds across every rescale and, because each decoder layer refines
//   these boxes, the error stacks across all six D-FINE layers.
//
// * Fewer kernel dispatches. The unfused chain issues ~15 dispatches per
//   decoder layer per box. The fused kernel walks ``points`` and
//   ``distance`` once each and writes ``boxes`` once — a two-pass loop
//   over ``rows * 4`` elements.
//
// Contract (must stay in sync with):
//   lightly-train/espdl_deploy/custom_ops/esp_dfine_box_decode_fusion.py
//
//   inputs:
//     0. points     [..., 4]                     required  (activation)
//     1. distance   [..., 4]                     required  (activation)
//     2. reg_scale  scalar (rank-0 or 1-element) required  (parameter)
//
//   output:
//     0. boxes      [..., 4]  (same rank as points)
//
// Element-wise per box; treated as OTHER_OP (no layout reinterpretation).
// ---------------------------------------------------------------------------

#include "dl_module_base.hpp"

#include <string>
#include <vector>

namespace dl {
namespace module {

class EspDFineBoxDecode : public Module {
public:
    EspDFineBoxDecode(const char *name,
                      module_inplace_t inplace = MODULE_NON_INPLACE,
                      quant_type_t quant_type = QUANT_TYPE_NONE);

    ~EspDFineBoxDecode() override = default;

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override;

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO) override;

    void forward_args(void * /*args*/) override {}

    void print() override;

    // Registered as "DFineBoxDecode" by ltdetrv2::register_private_ops().
    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name);
};

} // namespace module
} // namespace dl
