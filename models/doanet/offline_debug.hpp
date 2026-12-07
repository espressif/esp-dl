#pragma once

#include "dl_model_base.hpp"
#include <cstddef>
#include <cstdint>

namespace doanet {

void run_offline_debug(dl::Model *model, const int16_t *pcm, size_t frames);

} // namespace doanet
