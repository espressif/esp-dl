#include "gi_doa_stream.hpp"

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "mpe_ideal.hpp"

#include <algorithm>
#include <cmath>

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
    latencies_.reserve(1024);
    frontend_latencies_.reserve(1024);
}

DoaResult GiDoaStream::run_chunk(const int16_t *channel_planar)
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
    model_->zero_variable_arena();
    fill_mpe(mpe_input_);
#if DOANET_FEATURE_INPUT
    if (!stft_.run(channel_planar, audio_input_)) {
        ESP_LOGE(kTag, "STFT feature generation failed");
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
    frontend_latencies_.push_back(frontend_latency);

#ifndef DOANET_DEBUG_INPUT
#define DOANET_DEBUG_INPUT 0
#endif
#if DOANET_DEBUG_INPUT
    static bool input_inspected = false;
    if (!input_inspected) {
        input_inspected = true;
        model_->get_fbs_model()->load_map();
        for (auto &item : model_->get_inputs()) {
            dl::TensorBase *reference = model_->get_fbs_model()->get_test_input_tensor(item.first);
            if (!reference) {
                continue;
            }
            const int16_t *expected = reference->get_element_ptr<int16_t>();
            const int16_t *actual = item.second->get_element_ptr<int16_t>();
            int mismatches = 0;
            int max_error = 0;
            for (int i = 0; i < item.second->get_size() && i < reference->get_size(); ++i) {
                const int error = std::abs(static_cast<int>(actual[i]) - static_cast<int>(expected[i]));
                mismatches += error != 0;
                max_error = std::max(max_error, error);
            }
            ESP_LOGI(kTag,
                     "Input %s exponent=%d/%d mismatches=%d max_error=%d",
                     item.first.c_str(),
                     item.second->get_exponent(),
                     reference->get_exponent(),
                     mismatches,
                     max_error);
            int printed = 0;
            for (int i = 0; i < item.second->get_size() && i < reference->get_size() && printed < 8; ++i) {
                if (actual[i] != expected[i]) {
                    ESP_LOGI(kTag, "%s[%d] actual=%d expected=%d", item.first.c_str(), i, actual[i], expected[i]);
                    ++printed;
                }
            }
            delete reference;
        }
    }
#endif

#ifndef DOANET_RUNTIME_MODE
#define DOANET_RUNTIME_MODE dl::RUNTIME_MODE_AUTO
#endif
    const int64_t start = esp_timer_get_time();
    model_->run(DOANET_RUNTIME_MODE);
    const int64_t latency = esp_timer_get_time() - start;
    latencies_.push_back(latency);

#if DOANET_DEBUG_INPUT
    static bool output_inspected = false;
    if (!output_inspected) {
        output_inspected = true;
        const std::string final_name = model_->get_outputs().begin()->first;
        const std::string names[] = {
            "/STFT/Gather_output_0",
            "/CIFE/ResidualConvBlocks.3/Add_output_0",
            "/dualpath_block_list.0/Add_2_output_0",
            "/dualpath_block_list.3/Add_2_output_0",
            "/SSMBs/ResidualConvBlocks.2/Add_output_0",
            final_name,
        };
        for (const auto &name : names) {
            dl::TensorBase *actual_tensor = model_->get_intermediate(name);
            dl::TensorBase *reference = model_->get_fbs_model()->get_test_output_tensor(name);
            if (!actual_tensor || !reference) {
                ESP_LOGI(kTag, "Output %s unavailable actual=%p reference=%p", name.c_str(), actual_tensor, reference);
                continue;
            }
            const int16_t *actual = actual_tensor->get_element_ptr<int16_t>();
            const int16_t *expected = reference->get_element_ptr<int16_t>();
            int mismatches = 0;
            int max_error = 0;
            int first_mismatch = -1;
            for (int i = 0; i < actual_tensor->get_size() && i < reference->get_size(); ++i) {
                const int error = std::abs(static_cast<int>(actual[i]) - static_cast<int>(expected[i]));
                if (error && first_mismatch < 0) {
                    first_mismatch = i;
                }
                mismatches += error != 0;
                max_error = std::max(max_error, error);
            }
            ESP_LOGI(kTag,
                     "Output %s mismatches=%d max_error=%d first=%d",
                     name.c_str(),
                     mismatches,
                     max_error,
                     first_mismatch);
            if (first_mismatch >= 0) {
                ESP_LOGI(kTag, "actual=%d expected=%d", actual[first_mismatch], expected[first_mismatch]);
            }
            delete reference;
        }
    }
    const std::string state_names[] = {
        "PPQ_Variable_116",
        "PPQ_Variable_536",
        "/CIFE/init_ConvBlock/Conv_output_0",
        "/CIFE/ResidualConvBlocks.3/Add_output_0",
        "/dualpath_block_list.0/rnn/GRU_output_0",
        "/dualpath_block_list.0/rnn/GRU_output_1",
        "/dualpath_block_list.0/rnn/GRU_1_output_0",
        "/dualpath_block_list.0/rnn/GRU_1_output_1",
        "/dualpath_block_list.3/rnn/GRU_1_output_0",
        "/SSMBs/ResidualConvBlocks.2/Add_output_0",
    };
    for (const auto &name : state_names) {
        dl::TensorBase *tensor = model_->get_intermediate(name);
        if (!tensor) {
            ESP_LOGI(
                kTag, "State chunk=%u name=%s unavailable", static_cast<unsigned>(latencies_.size() - 1), name.c_str());
            continue;
        }
        const uint8_t *bytes = tensor->get_element_ptr<uint8_t>();
        uint32_t hash = 2166136261;
        for (int index = 0; index < tensor->get_bytes(); ++index) {
            hash = (hash ^ bytes[index]) * 16777619;
        }
        ESP_LOGI(kTag,
                 "State chunk=%u name=%s dtype=%s hash=%08x",
                 static_cast<unsigned>(latencies_.size() - 1),
                 name.c_str(),
                 tensor->get_dtype_string(),
                 hash);
    }
#endif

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
    std::vector<int64_t> sorted = latencies_;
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
    int64_t total = 0;
    for (const int64_t value : latencies_) {
        total += value;
    }
    for (const int64_t value : frontend_latencies_) {
        total += value;
    }
    return total;
}

} // namespace doanet
