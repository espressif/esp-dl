#pragma once

#include "array_geometry.hpp"
#include "dl_model_base.hpp"
#include "doanet.hpp"
#include "stft_feature.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <string>

namespace doanet {

#ifndef DOANET_FEATURE_INPUT
#define DOANET_FEATURE_INPUT 1
#endif

class GiDoaStream {
public:
    explicit GiDoaStream(dl::Model *model);

    std::optional<DoaResult> run_chunk(const int16_t *channel_planar);
    void reset();
    void print_profile() const;
    void print_latency_report() const;
    int64_t total_latency_us() const;

private:
    static constexpr size_t kMaxLatencySamples = 1024;

    void record_latency(int64_t frontend_latency, int64_t latency);

    dl::Model *model_;
    dl::TensorBase *audio_input_;
    dl::TensorBase *mpe_input_;
    dl::TensorBase *output_;
    std::map<std::string, dl::TensorBase *> inputs_;
    std::deque<int64_t> latencies_;
    std::deque<int64_t> frontend_latencies_;
    int64_t latency_sum_ = 0;
    int64_t frontend_sum_ = 0;
#if DOANET_FEATURE_INPUT
    StftFeature stft_;
#endif
};

} // namespace doanet
