#include "offline_debug.hpp"
#include "array_geometry.hpp"
#include "esp_log.h"
#include "esp_timer.h"
#include "mpe_ideal.hpp"

#include <cstring>
#include <map>
#include <string>

namespace doanet {
namespace {
constexpr const char *kTag = "doanet_offline";
}

void run_offline_debug(dl::Model *model, const int16_t *pcm, size_t frames)
{
    auto inputs = model->get_inputs();
    dl::TensorBase *audio_input = nullptr;
    dl::TensorBase *mpe_input = nullptr;
    std::map<std::string, dl::TensorBase *> user_inputs;
    for (auto &item : inputs) {
        ESP_LOGI(kTag,
                 "Input name=%s size=%d exponent=%d",
                 item.first.c_str(),
                 item.second->get_size(),
                 item.second->get_exponent());
        item.second->print();
        user_inputs[item.first] = item.second;
        if (item.second->get_size() == kMicCount * 64000) {
            audio_input = item.second;
        } else if (item.second->get_size() == kMicCount * 128) {
            mpe_input = item.second;
        }
    }
    if (!audio_input) {
        ESP_LOGE(kTag, "Could not identify audio input");
        return;
    }
    const size_t count = frames < 64000 ? frames : 64000;
    if (audio_input->get_size() != kMicCount * 64000) {
        ESP_LOGE(kTag, "Unexpected audio input size: %d", audio_input->get_size());
        return;
    }
    auto *audio_data = audio_input->get_element_ptr<int16_t>();
    std::memset(audio_data, 0, audio_input->get_bytes());
    for (size_t frame = 0; frame < count; ++frame) {
        for (int channel = 0; channel < kMicCount; ++channel) {
            const int16_t sample = pcm[frame * kMicCount + channel];
            audio_data[channel * 64000 + frame] =
                dl::quantize<int16_t>(static_cast<float>(sample) / 32768.0f, DL_RESCALE(audio_input->exponent));
        }
    }
    ESP_LOGI(kTag, "Audio frames=%u exponent=%d", static_cast<unsigned>(count), audio_input->get_exponent());
    for (int channel = 0; channel < kMicCount; ++channel) {
        ESP_LOGI(kTag,
                 "ch=%d pcm=%d,%d,%d,%d quantized=%d,%d,%d,%d",
                 channel,
                 pcm[channel],
                 pcm[kMicCount + channel],
                 pcm[2 * kMicCount + channel],
                 pcm[3 * kMicCount + channel],
                 audio_data[channel * 64000],
                 audio_data[channel * 64000 + 1],
                 audio_data[channel * 64000 + 2],
                 audio_data[channel * 64000 + 3]);
    }
    if (mpe_input) {
        auto *mpe_data = mpe_input->get_element_ptr<int16_t>();
        for (int i = 0; i < kMicCount * 128; ++i) {
            mpe_data[i] = dl::quantize<int16_t>(kIdealMpe[i], DL_RESCALE(mpe_input->exponent));
        }
    }
    ESP_LOGI(kTag, "Starting offline inference");
    const int64_t inference_start = esp_timer_get_time();
    model->run(user_inputs);
    const int64_t inference_latency = esp_timer_get_time() - inference_start;
    ESP_LOGI(kTag,
             "Offline inference latency=%lld us duty=%.2f%%",
             inference_latency,
             100.0 * inference_latency / 4000000.0);
    auto *output = model->get_outputs().begin()->second;
    const auto *spectrum = output->get_element_ptr<int16_t>();
    output->print();
    const auto &shape = output->get_shape();
    if (shape.size() != 3 || shape[1] != kSpectrumBins) {
        const int channel_stride = output->get_size() / kMicCount;
        for (int channel = 0; channel < kMicCount; ++channel) {
            ESP_LOGI(kTag,
                     "output ch=%d first=%d,%d,%d,%d exponent=%d",
                     channel,
                     spectrum[channel * channel_stride],
                     spectrum[channel * channel_stride + 1],
                     spectrum[channel * channel_stride + 2],
                     spectrum[channel * channel_stride + 3],
                     output->get_exponent());
        }
        auto *conv = model->get_intermediate("/STFT/Conv_output_0");
        if (conv) {
            conv->print();
            const auto *values = conv->get_element_ptr<int16_t>();
            const int batch_stride = conv->get_size() / kMicCount;
            for (int batch = 0; batch < kMicCount; ++batch) {
                ESP_LOGI(kTag,
                         "conv batch=%d first=%d,%d,%d,%d",
                         batch,
                         values[batch * batch_stride],
                         values[batch * batch_stride + 1],
                         values[batch * batch_stride + 2],
                         values[batch * batch_stride + 3]);
            }
        }
        model->print();
        model->profile_module(true);
        return;
    }
    const int output_frames = output->get_size() / kSpectrumBins;
    ESP_LOGI(kTag, "frames=%d exponent=%d", output_frames, output->get_exponent());
    for (int frame = 0; frame < output_frames; ++frame) {
        if (frame >= 4 && frame < output_frames - 4) {
            continue;
        }
        int time_peak = 0, bin_peak = 0;
        for (int bin = 1; bin < kSpectrumBins; ++bin) {
            time_peak =
                spectrum[frame * kSpectrumBins + bin] > spectrum[frame * kSpectrumBins + time_peak] ? bin : time_peak;
            bin_peak =
                spectrum[bin * output_frames + frame] > spectrum[bin_peak * output_frames + frame] ? bin : bin_peak;
        }
        ESP_LOGI(kTag, "frame=%d time_peak=%d bin_peak=%d", frame, time_peak, bin_peak);
    }
}

} // namespace doanet
