#include "gi_doa_stream.hpp"

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "mpe_ideal.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#ifndef DOANET_OUTPUT_TIME_MAJOR
#define DOANET_OUTPUT_TIME_MAJOR 0
#endif

namespace doanet {
namespace {
constexpr const char *kTag = "doanet_stream";

void fill_mpe(dl::TensorBase *input)
{
    if (input->get_dtype() == dl::DATA_TYPE_INT8) {
        auto *values = input->get_element_ptr<int8_t>();
        for (int index = 0; index < kMicCount * 128; ++index) {
            values[index] = dl::quantize<int8_t>(kIdealMpe[index], DL_RESCALE(input->exponent));
        }
    } else {
        auto *values = input->get_element_ptr<int16_t>();
        for (int index = 0; index < kMicCount * 128; ++index) {
            values[index] = dl::quantize<int16_t>(kIdealMpe[index], DL_RESCALE(input->exponent));
        }
    }
}

template <typename T>
DoaResult read_doa(dl::TensorBase *output, int64_t latency, int64_t frontend_latency)
{
    const auto *spectrum = output->get_element_ptr<T>();
    const int output_frames = output->get_size() / kSpectrumBins;
    const int frame_index = output_frames - 1;
    int peak_bin = 0;
    int time_major_bin = 0;
    T peak_value = spectrum[frame_index];
#if DOANET_OUTPUT_TIME_MAJOR
    T time_peak_value = spectrum[frame_index * kSpectrumBins];
#endif
    for (int bin = 1; bin < kSpectrumBins; ++bin) {
        const int index = bin * output_frames + frame_index;
        if (spectrum[index] > peak_value) {
            peak_value = spectrum[index];
            peak_bin = bin;
        }
        if (spectrum[frame_index * kSpectrumBins + bin] > spectrum[frame_index * kSpectrumBins + time_major_bin]) {
#if DOANET_OUTPUT_TIME_MAJOR
            time_peak_value = spectrum[frame_index * kSpectrumBins + bin];
#endif
            time_major_bin = bin;
        }
    }
#if DOANET_OUTPUT_TIME_MAJOR
    peak_bin = time_major_bin;
    peak_value = time_peak_value;
#endif
    const float azimuth = std::fmod(static_cast<float>(peak_bin) - kDoaOffsetDeg + 360.0f, 360.0f);
    return {peak_bin,
            azimuth,
            dl::dequantize(peak_value, DL_SCALE(output->exponent)),
            latency,
            time_major_bin,
            frontend_latency};
}
} // namespace

GiDoaStream::GiDoaStream(dl::Model *model) : model_(model)
{
    for (auto &item : model_->get_inputs()) {
        ESP_LOGI(kTag,
                 "Input name=%s size=%d exponent=%d",
                 item.first.c_str(),
                 item.second->get_size(),
                 item.second->get_exponent());
        if (item.second->get_size() == kMicCount * 128) {
            mpe_input_ = item.second;
        } else {
            audio_input_ = item.second;
        }
        inputs_[item.first] = item.second;
    }
    output_ = model_->get_outputs().begin()->second;
    ESP_LOGI(kTag,
             "Output size=%d exponent=%d expected_audio_size=%d shape=%s axis_offset=%s",
             output_->get_size(),
             output_->get_exponent(),
             kMicCount * kModelSamples,
             dl::vector_to_string(output_->get_shape()).c_str(),
             dl::vector_to_string(output_->axis_offset).c_str());

    fill_mpe(mpe_input_);
}

std::optional<DoaResult> GiDoaStream::run_chunk(const int16_t *channel_planar)
{
#ifndef DOANET_REBUILD_PER_CHUNK
#define DOANET_REBUILD_PER_CHUNK 0
#endif
#if DOANET_REBUILD_PER_CHUNK
    model_->reset();
    model_->build(0);
    inputs_.clear();
    for (auto &item : model_->get_inputs()) {
        if (item.second->get_size() == kMicCount * 128) {
            mpe_input_ = item.second;
        } else {
            audio_input_ = item.second;
        }
        inputs_[item.first] = item.second;
    }
    output_ = model_->get_outputs().begin()->second;
#endif
    const int64_t frontend_start = esp_timer_get_time();
    fill_mpe(mpe_input_);
#if DOANET_FEATURE_INPUT
    if (!stft_.run(channel_planar, audio_input_)) {
        ESP_LOGE(kTag, "STFT feature generation failed");
        return std::nullopt;
    }
#else
    if (audio_input_->get_dtype() == dl::DATA_TYPE_INT8) {
        auto *audio = audio_input_->get_element_ptr<int8_t>();
        for (int i = 0; i < kMicCount * kModelSamples; ++i) {
            const float sample = static_cast<float>(channel_planar[i]) / 32768.0f;
            audio[i] = dl::quantize<int8_t>(sample, DL_RESCALE(audio_input_->exponent));
        }
    } else {
        auto *audio = audio_input_->get_element_ptr<int16_t>();
        for (int i = 0; i < kMicCount * kModelSamples; ++i) {
            const float sample = static_cast<float>(channel_planar[i]) / 32768.0f;
            audio[i] = dl::quantize<int16_t>(sample, DL_RESCALE(audio_input_->exponent));
        }
    }
#endif
    const int64_t frontend_latency = esp_timer_get_time() - frontend_start;

#ifndef DOANET_RUNTIME_MODE
#define DOANET_RUNTIME_MODE dl::RUNTIME_MODE_AUTO
#endif
    const int64_t start = esp_timer_get_time();
    model_->run(DOANET_RUNTIME_MODE);
    const int64_t latency = esp_timer_get_time() - start;
    record_latency(frontend_latency, latency);

    if (output_->get_dtype() == dl::DATA_TYPE_INT8) {
        return read_doa<int8_t>(output_, latency, frontend_latency);
    }
    return read_doa<int16_t>(output_, latency, frontend_latency);
}

void GiDoaStream::reset()
{
    model_->reset();
    latencies_.clear();
    frontend_latencies_.clear();
    latency_sum_ = 0;
    frontend_sum_ = 0;
}

void GiDoaStream::record_latency(int64_t frontend_latency, int64_t latency)
{
    frontend_latencies_.push_back(frontend_latency);
    latencies_.push_back(latency);
    frontend_sum_ += frontend_latency;
    latency_sum_ += latency;
    if (latencies_.size() > kMaxLatencySamples) {
        frontend_latencies_.pop_front();
        latencies_.pop_front();
    }
}

void GiDoaStream::print_profile() const
{
    model_->profile_memory();
#if !DOANET_QUIET
    model_->profile_module(true);
#endif
    ESP_LOGI(kTag,
             "Internal free heap: %u; minimum: %u",
             heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
             heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    ESP_LOGI(kTag,
             "PSRAM free heap: %u; minimum: %u",
             heap_caps_get_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT),
             heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
}

#ifndef DOANET_INFER_INTERVAL
#define DOANET_INFER_INTERVAL 6
#endif

void GiDoaStream::print_latency_report() const
{
    if (latencies_.empty()) {
        return;
    }
    std::vector<int64_t> sorted(latencies_.begin(), latencies_.end());
    int64_t model_total = 0;
    int64_t frontend_total = 0;
    for (size_t index = 0; index < sorted.size(); ++index) {
        model_total += latencies_[index];
        frontend_total += frontend_latencies_[index];
        sorted[index] += frontend_latencies_[index];
    }
    std::sort(sorted.begin(), sorted.end());
    int64_t total = 0;
    int deadline_misses = 0;
    for (int64_t value : sorted) {
        total += value;
        deadline_misses += value > kChunkDurationUs * DOANET_INFER_INTERVAL;
    }
    const size_t count = sorted.size();
    ESP_LOGI(kTag,
             "Chunks=%u mean=%lld us model_mean=%lld us frontend_mean=%lld us p95=%lld us p99=%lld us max=%lld us "
             "deadline_miss=%d",
             static_cast<unsigned>(count),
             total / count,
             model_total / count,
             frontend_total / count,
             sorted[(count - 1) * 95 / 100],
             sorted[(count - 1) * 99 / 100],
             sorted.back(),
             deadline_misses);
}

int64_t GiDoaStream::total_latency_us() const
{
    return latency_sum_ + frontend_sum_;
}

} // namespace doanet
