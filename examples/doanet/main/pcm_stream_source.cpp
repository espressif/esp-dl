#include "pcm_stream_source.hpp"

#include <algorithm>
#include <cstring>

namespace doanet {

PcmStreamSource::PcmStreamSource(const int16_t *samples, size_t frame_count, int channels) :
    samples_(samples), frame_count_(frame_count), position_(0), channels_(channels)
{
}

size_t PcmStreamSource::read_channel_planar(int16_t *destination, size_t frames)
{
    const size_t count = std::min(frames, frame_count_ - position_);
#ifndef DOANET_INPUT_INTERLEAVED
#define DOANET_INPUT_INTERLEAVED 0
#endif
#if DOANET_INPUT_INTERLEAVED
    std::memcpy(destination, samples_ + position_ * channels_, count * channels_ * sizeof(int16_t));
#else
    const size_t output_stride = std::min(count, static_cast<size_t>(DOANET_COMPUTE_SAMPLES));
    for (size_t frame = 0; frame < output_stride; ++frame) {
        for (int channel = 0; channel < channels_; ++channel) {
            destination[channel * output_stride + frame] = samples_[(position_ + frame) * channels_ + channel];
        }
    }
#endif
    position_ += count;
    return count;
}

void PcmStreamSource::reset()
{
    position_ = 0;
}

} // namespace doanet
