#include "register.hpp"

#include "dl_module_creator.hpp"
#include "dl_module_esp_dfine_box_decode.hpp"
#include "dl_module_esp_gated_layer_norm.hpp"
#include "dl_module_ms_deformable_attention.hpp"
#include "dl_module_proposal_topk_select.hpp"

namespace ltdetrv2 {

void register_private_ops()
{
    auto *creator = dl::module::ModuleCreator::get_instance();
    // Core table first. Safe to call repeatedly: gated by m_core_registered.
    creator->register_dl_modules();
    creator->register_module("GatedLayerNorm", dl::module::EspGatedLayerNorm::deserialize);
    creator->register_module("DFineBoxDecode", dl::module::EspDFineBoxDecode::deserialize);
    creator->register_module("MSDeformableAttention", dl::module::MSDeformableAttention::deserialize);
    creator->register_module("ProposalTopKSelect", dl::module::ProposalTopKSelect::deserialize);
}

} // namespace ltdetrv2
