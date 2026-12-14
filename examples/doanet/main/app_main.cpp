#include "doanet.hpp"
#include "esp_log.h"
#include "esp_timer.h"
#include "pcm_stream_source.hpp"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include <cstdint>

#ifndef DOANET_QUIET
#define DOANET_QUIET 1
#endif
#ifndef DOANET_PCM_SYMBOL
#define DOANET_PCM_SYMBOL doanet_test_4ch_s16le
#endif
#ifndef DOANET_PRINT_ALL_CHUNKS
#define DOANET_PRINT_ALL_CHUNKS 0
#endif
#define DOANET_CAT_(a, b) a##b
#define DOANET_CAT(a, b) DOANET_CAT_(a, b)

extern const int16_t DOANET_PCM_SYMBOL[];
extern const uint32_t DOANET_CAT(DOANET_PCM_SYMBOL, _length);
#define test_pcm DOANET_PCM_SYMBOL

namespace {
constexpr const char *kTag = "doanet_example";
}

extern "C" void app_main(void)
{
    const size_t frame_bytes = doanet::kMicCount * sizeof(int16_t);
    const uint32_t pcm_bytes = DOANET_CAT(DOANET_PCM_SYMBOL, _length);
    if (pcm_bytes == 0 || pcm_bytes % frame_bytes != 0) {
        ESP_LOGE(kTag, "Invalid PCM byte length: %u", static_cast<unsigned>(pcm_bytes));
        return;
    }
    const size_t pcm_frames = pcm_bytes / frame_bytes;
#if DOANET_OFFLINE_EVAL
    vTaskDelay(pdMS_TO_TICKS(2000));
#endif
#if DOANET_RUN_OFFLINE_TEST
    ESP_LOGI(kTag, "Offline model test: %s", esp_err_to_name(doanet::test_offline_model()));
#endif
#if DOANET_OFFLINE_EVAL
    doanet::run_offline_debug(test_pcm, pcm_frames);
    return;
#endif

    doanet::DoaNet model;
    if (!model.is_ready()) {
        ESP_LOGE(kTag, "DOAnet is unavailable");
        return;
    }

    doanet::PcmStreamSource source(test_pcm, pcm_frames, doanet::kMicCount);
    ESP_LOGI(kTag,
             "PCM frames=%u chunk_samples=%u",
             static_cast<unsigned>(pcm_frames),
             static_cast<unsigned>(doanet::kChunkSamples));
    static int16_t chunk[doanet::kMicCount * doanet::kChunkSamples];

    const int64_t wall_start = esp_timer_get_time();
    size_t chunk_index = 0;
    size_t inference_count = 0;
#ifndef DOANET_INFER_INTERVAL
#define DOANET_INFER_INTERVAL 6
#endif
#ifndef DOANET_RECREATE_PER_CHUNK
#define DOANET_RECREATE_PER_CHUNK 0
#endif
    ESP_LOGI(kTag, "DOA inference interval=%d chunks", DOANET_INFER_INTERVAL);
    while (source.read_channel_planar(chunk, doanet::kChunkSamples) == doanet::kChunkSamples) {
        if (chunk_index % DOANET_INFER_INTERVAL != DOANET_INFER_INTERVAL - 1) {
            ++chunk_index;
            continue;
        }
#if DOANET_RECREATE_PER_CHUNK
        doanet::DoaNet fresh_model;
        auto result = fresh_model.run(chunk);
#else
        auto result = model.run(chunk);
#endif
        if (!result) {
            ESP_LOGE(kTag, "DOA inference failed at chunk %u", static_cast<unsigned>(chunk_index));
            break;
        }
        if (inference_count == 0) {
            ESP_LOGI(kTag, "First output wall latency: %lld us", esp_timer_get_time() - wall_start);
        }
#if !DOANET_QUIET || DOANET_PRINT_ALL_CHUNKS
        if (DOANET_PRINT_ALL_CHUNKS || chunk_index < 8 || chunk_index % 125 == 0) {
            ESP_LOGI(
                kTag,
                "chunk=%u t=%.3f s model_bin=%d doa=%.2f deg peak=%.5f latency=%lld us time_bin=%d frontend=%lld us",
                static_cast<unsigned>(chunk_index),
                static_cast<double>(chunk_index * doanet::kChunkSamples) / doanet::kSampleRate,
                result->model_bin,
                result->azimuth_deg,
                result->peak,
                result->latency_us,
                result->time_major_bin,
                result->frontend_latency_us);
        }
#endif
        ++inference_count;
        ++chunk_index;
    }
    const int64_t wall_elapsed = esp_timer_get_time() - wall_start;
    ESP_LOGI(kTag, "Processed %u chunks in %lld us", static_cast<unsigned>(inference_count), wall_elapsed);
    const int64_t audio_elapsed = static_cast<int64_t>(chunk_index) * doanet::kChunkDurationUs;
    ESP_LOGI(kTag,
             "Model duty=%.2f%% of real-time audio; wall duty=%.2f%%; end-to-end audio duty=%.2f%%",
             audio_elapsed > 0 ? 100.0 * model.total_latency_us() / audio_elapsed : 0.0,
             wall_elapsed > 0 ? 100.0 * model.total_latency_us() / wall_elapsed : 0.0,
             audio_elapsed > 0 ? 100.0 * wall_elapsed / audio_elapsed : 0.0);
#if defined(CONFIG_FREERTOS_CHECK_STACKOVERFLOW_CANARY)
    ESP_LOGI(kTag, "app_main stack high-water mark: %u bytes", uxTaskGetStackHighWaterMark(nullptr));
#endif
    model.print_latency_report();
    model.print_profile();
}
