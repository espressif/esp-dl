#pragma once

// LTDETRv2-private Module types. Not registered in esp-dl's core
// ``dl_module_creator.hpp``. The model component must call
// ``register_private_ops()`` before ``dl::Model`` deserializes the graph.

namespace ltdetrv2 {

void register_private_ops();

} // namespace ltdetrv2
