#pragma once

#include <cstddef>
#include <cstdint>

namespace doanet {

class PcmStreamSource {
public:
    PcmStreamSource(const int16_t *samples, size_t frame_count, int channels);

    size_t read_channel_planar(int16_t *destination, size_t frames);
    void reset();

private:
    const int16_t *samples_;
    size_t frame_count_;
    size_t position_;
    int channels_;
};

} // namespace doanet
