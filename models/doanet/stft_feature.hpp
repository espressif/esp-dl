#pragma once

#include "dl_fft.h"
#include "dl_tensor_base.hpp"

#include <cstdint>

namespace doanet {

class StftFeature {
public:
    StftFeature();
    ~StftFeature();

    StftFeature(const StftFeature &) = delete;
    StftFeature &operator=(const StftFeature &) = delete;

    bool run(const int16_t *channel_planar, dl::TensorBase *output);

private:
    dl_fft_s16_t *fft_;
    int16_t *work_;
    int16_t window_[512];
    int32_t pooled_[4 * 514];
};

} // namespace doanet
