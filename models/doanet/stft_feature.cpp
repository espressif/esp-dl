#include "stft_feature.hpp"

#include "array_geometry.hpp"
#include "dl_rfft.h"
#include "esp_heap_caps.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace doanet {
namespace {
constexpr int kFftSize = 512;
constexpr int kFftBins = 257;

int32_t rescale(int16_t value, int shift)
{
    if (shift >= 0) {
        return static_cast<int32_t>(static_cast<int64_t>(value) * (1LL << shift));
    }
    const int right = -shift;
    if (right >= 31) {
        return 0;
    }
    const int32_t magnitude = (value < 0 ? -static_cast<int32_t>(value) : value) + (1 << (right - 1));
    const int32_t result = magnitude >> right;
    return value < 0 ? -result : result;
}

int32_t rounded_divide(int32_t value, int32_t divisor)
{
    return (value >= 0 ? value + divisor / 2 : value - divisor / 2) / divisor;
}
} // namespace

StftFeature::StftFeature() : fft_(nullptr), work_(nullptr)
{
    work_ = static_cast<int16_t *>(heap_caps_aligned_alloc(16, kFftSize * sizeof(*work_), MALLOC_CAP_8BIT));
    fft_ = dl_rfft_s16_init(kFftSize, MALLOC_CAP_8BIT);
    for (int index = 0; index < kFftSize; ++index) {
        const float window = 0.5f - 0.5f * std::cos(2.0f * static_cast<float>(M_PI) * index / kFftSize);
        window_[index] = static_cast<int16_t>(std::min(32767L, std::lround(window * 32768.0f)));
    }
}

StftFeature::~StftFeature()
{
    heap_caps_free(work_);
    dl_rfft_s16_deinit(fft_);
}

bool StftFeature::run(const int16_t *channel_planar, dl::TensorBase *output)
{
    if (!fft_ || !work_ || output->get_shape().size() != 4 || output->get_shape()[3] != kModelFrames ||
        (kFeaturePool > 1 && kModelFrames != 1)) {
        return false;
    }
    std::memset(pooled_, 0, sizeof(pooled_));
    int8_t *destination8 = output->get_element_ptr<int8_t>();
    int16_t *destination16 = output->get_element_ptr<int16_t>();
    const bool output_int8 = output->get_dtype() == dl::DATA_TYPE_INT8;
    const auto store = [&](int offset, int32_t value) {
        if (output_int8) {
            destination8[offset] = static_cast<int8_t>(std::clamp<int32_t>(value, -128, 127));
        } else {
            destination16[offset] = static_cast<int16_t>(std::clamp<int32_t>(value, -32768, 32767));
        }
    };
    const auto accumulate = [&](int offset, int pooled_index, int32_t value) {
        if constexpr (kFeaturePool == 1) {
            store(offset, value);
        } else {
            pooled_[pooled_index] += value;
        }
    };
    const auto &stride = output->axis_offset;
    for (int frame = 0; frame < kStftFrames; ++frame) {
        for (int channel = 0; channel < kMicCount; ++channel) {
            const int16_t *samples = channel_planar + channel * kModelSamples + frame * kStftHop;
            for (int index = 0; index < kFftSize; ++index) {
                int32_t weighted = static_cast<int32_t>(samples[index]) * window_[index];
                weighted += weighted >= 0 ? 16384 : -16384;
                work_[index] = static_cast<int16_t>(weighted / 32768);
            }
            int exponent = 0;
            if (dl_rfft_s16_hp_run(fft_, work_, -15, &exponent) != ESP_OK) {
                return false;
            }
            const int output_shift = exponent - output->exponent;
            const int output_frame = frame / kFeaturePool;
            for (int bin = 0; bin < kFftBins; ++bin) {
                const int real_index = bin == 0 ? 0 : bin == kFftBins - 1 ? 1 : bin * 2;
                const int real_offset = channel * stride[1] + bin * stride[2] + output_frame * stride[3];
                accumulate(real_offset, channel * 514 + bin, rescale(work_[real_index], output_shift));
                int32_t imag = 0;
                if (bin > 0 && bin < kFftBins - 1) {
                    imag = rescale(work_[bin * 2 + 1], output_shift);
                }
                const int imag_offset = channel * stride[1] + (kFftBins + bin) * stride[2] + output_frame * stride[3];
                accumulate(imag_offset, channel * 514 + kFftBins + bin, imag);
            }
        }
    }
    if constexpr (kFeaturePool > 1) {
        for (int channel = 0; channel < kMicCount; ++channel) {
            for (int feature = 0; feature < 514; ++feature) {
                const int pooled_index = channel * 514 + feature;
                const int offset = channel * stride[1] + feature * stride[2];
                store(offset, rounded_divide(pooled_[pooled_index], kFeaturePool));
            }
        }
    }
    return true;
}

} // namespace doanet
