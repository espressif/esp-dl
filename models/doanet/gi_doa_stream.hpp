#pragma once

#include "array_geometry.hpp"
#include "dl_model_base.hpp"
#include "doanet.hpp"
#include "stft_feature.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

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
