#pragma once

#include "array_geometry.hpp"
#include "dl_model_base.hpp"
#include "stft_feature.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace doanet {

#ifndef DOANET_FEATURE_INPUT
#define DOANET_FEATURE_INPUT 1
#endif

struct DoaResult {
    int model_bin;
    float azimuth_deg;
    float peak;
    int64_t latency_us;
    int time_major_bin;
    int64_t frontend_latency_us;
};

class GiDoaStream {
public:
    explicit GiDoaStream(dl::Model *model);

    DoaResult run_chunk(const int16_t *channel_planar);
    void reset();
    void print_profile() const;
    void print_latency_report() const;
    int64_t total_latency_us() const;

private:
    dl::Model *model_;
    dl::TensorBase *audio_input_;
    dl::TensorBase *mpe_input_;
    dl::TensorBase *output_;
    std::map<std::string, dl::TensorBase *> inputs_;
    std::vector<int64_t> latencies_;
    std::vector<int64_t> frontend_latencies_;
#if DOANET_FEATURE_INPUT
    StftFeature stft_;
#endif
};

} // namespace doanet
