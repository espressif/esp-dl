#pragma once

// ---------------------------------------------------------------------------
// ProposalTopKSelect — ESP-DL Module for the D-FINE encoder proposal
// selection op emitted by the LTDETRv2-S deployment pipeline.
//
// Contract (shared with the Python / esp-ppq side):
//
//   inputs:
//     0. logits   float  [bs, L, num_classes]
//     1. memory   float  [bs, L, C]
//     2. anchors  float  [bs, L, 4]
//
//   attributes:
//     - topk  INT   number of proposals to keep (300 for LTDETRv2-S)
//
//   outputs:
//     0. topk_memory  float  [bs, topk, C]
//     1. topk_logits  float  [bs, topk, num_classes]
//     2. topk_anchors float  [bs, topk, 4]
//
// Semantics match DFINETransformer._select_topk with
// query_select_method="default":
//   scores = max(logits, axis=-1)
//   indices = topk(scores, k=topk)
//   gather memory / logits / anchors along the sequence axis.
// ---------------------------------------------------------------------------

#include "dl_module_base.hpp"

namespace dl {
namespace module {

class ProposalTopKSelect : public Module {
public:
    ProposalTopKSelect(const char *name,
                       int topk,
                       module_inplace_t inplace = MODULE_NON_INPLACE,
                       quant_type_t quant_type = QUANT_TYPE_NONE);

    ~ProposalTopKSelect() override = default;

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override;

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO) override;

    void forward_args(void * /*args*/) override {}

    void print() override;

    // Registered as "ProposalTopKSelect" by ltdetrv2::register_private_ops().
    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name);

private:
    int topk_ = 0;
};

} // namespace module
} // namespace dl
