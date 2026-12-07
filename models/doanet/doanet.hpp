#pragma once

#include "array_geometry.hpp"
#include "esp_err.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace dl {
class Model;
}

namespace doanet {

class GiDoaStream;

struct DoaResult {
    int model_bin;
    float azimuth_deg;
    float peak;
    int64_t latency_us;
    int time_major_bin;
    int64_t frontend_latency_us;
};

class DoaNet {
public:
    DoaNet();
    ~DoaNet();

    DoaNet(const DoaNet &) = delete;
    DoaNet &operator=(const DoaNet &) = delete;

    bool is_ready() const;
    std::optional<DoaResult> run(const int16_t *channel_planar);
    void reset();
    void print_profile() const;
    void print_latency_report() const;
    int64_t total_latency_us() const;

private:
    dl::Model *model_;
    GiDoaStream *stream_;
};

esp_err_t test_offline_model();
void run_offline_debug(const int16_t *channel_planar, size_t frames);

} // namespace doanet
