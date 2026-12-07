#include "array_geometry.hpp"
#include "dl_model_base.hpp"
#include "esp_log.h"
#include "esp_timer.h"
#include "gi_doa_stream.hpp"
#include "offline_debug.hpp"
#include "pcm_stream_source.hpp"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include <cstdint>

#ifndef DOANET_STREAM_MODEL_NAME
#define DOANET_STREAM_MODEL_NAME "doanet_int16_no_stft_streaming_mf1536.espdl"
#endif
#ifndef DOANET_OFFLINE_MODEL_NAME
#define DOANET_OFFLINE_MODEL_NAME DOANET_STREAM_MODEL_NAME
#endif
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
#define DOANET_STR_(x) #x
#define DOANET_STR(x) DOANET_STR_(x)

extern const uint8_t model_espdl[] asm("_binary_model_espdl_start");
extern const int16_t DOANET_PCM_SYMBOL[];
extern const int16_t DOANET_CAT(DOANET_PCM_SYMBOL, _length);
#define test_pcm DOANET_PCM_SYMBOL
#define test_pcm_end (DOANET_PCM_SYMBOL + DOANET_CAT(DOANET_PCM_SYMBOL, _length))

namespace {
constexpr const char *kTag = "doanet_example";
}

extern "C" void app_main(void)
{
#if DOANET_OFFLINE_EVAL
    vTaskDelay(pdMS_TO_TICKS(2000));
#endif
#if DOANET_RUN_OFFLINE_TEST
    dl::Model *offline = new dl::Model(
        reinterpret_cast<const char *>(model_espdl), DOANET_OFFLINE_MODEL_NAME, fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    const esp_err_t test_result = offline->test();
    ESP_LOGI(kTag, "Offline model test: %s", esp_err_to_name(test_result));
    delete offline;
#endif

#if DOANET_OFFLINE_EVAL
    ESP_LOGI(kTag, "Offline debug: constructing model");
    dl::Model *offline_debug_model = new dl::Model(
        reinterpret_cast<const char *>(model_espdl), DOANET_OFFLINE_MODEL_NAME, fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    ESP_LOGI(kTag, "Offline debug: running model");
    doanet::run_offline_debug(offline_debug_model, test_pcm, DOANET_PCM_FRAMES);
    delete offline_debug_model;
    return;
#endif

#if !DOANET_QUIET
    const int64_t load_start = esp_timer_get_time();
#endif
    dl::Model *model = new dl::Model(
        reinterpret_cast<const char *>(model_espdl), DOANET_STREAM_MODEL_NAME, fbs::MODEL_LOCATION_IN_FLASH_RODATA);
#if !DOANET_QUIET
    ESP_LOGI(kTag, "Model load time: %lld us", esp_timer_get_time() - load_start);
#endif
    if (!model->is_built()) {
        ESP_LOGE(kTag, "Streaming model is unavailable: %s", DOANET_STREAM_MODEL_NAME);
        delete model;
        return;
    }
    bool audio_size_matched = false;
#if DOANET_FEATURE_INPUT
    const int expected_input_size = doanet::kMicCount * 514 * doanet::kModelFrames;
#else
    const int expected_input_size = doanet::kMicCount * doanet::kModelSamples;
#endif
    for (auto &item : model->get_inputs()) {
        audio_size_matched |= item.second->get_size() == expected_input_size;
    }
    if (!audio_size_matched) {
        ESP_LOGE(kTag, "Model input size does not match %d elements", expected_input_size);
        delete model;
        return;
    }
    doanet::GiDoaStream stream(model);
    const size_t pcm_frames = DOANET_PCM_FRAMES;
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
        doanet::DoaResult result;
#if DOANET_RECREATE_PER_CHUNK
        dl::Model *fresh_model = new dl::Model(
            reinterpret_cast<const char *>(model_espdl), DOANET_STREAM_MODEL_NAME, fbs::MODEL_LOCATION_IN_FLASH_RODATA);
        doanet::GiDoaStream fresh_stream(fresh_model);
        result = fresh_stream.run_chunk(chunk);
        delete fresh_model;
#else
        result = stream.run_chunk(chunk);
#endif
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
                result.model_bin,
                result.azimuth_deg,
                result.peak,
                result.latency_us,
                result.time_major_bin,
                result.frontend_latency_us);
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
             audio_elapsed > 0 ? 100.0 * stream.total_latency_us() / audio_elapsed : 0.0,
             wall_elapsed > 0 ? 100.0 * stream.total_latency_us() / wall_elapsed : 0.0,
             audio_elapsed > 0 ? 100.0 * wall_elapsed / audio_elapsed : 0.0);
#if defined(CONFIG_FREERTOS_CHECK_STACKOVERFLOW_CANARY)
    ESP_LOGI(kTag, "app_main stack high-water mark: %u bytes", uxTaskGetStackHighWaterMark(nullptr));
#endif
    stream.print_latency_report();
    stream.print_profile();
    delete model;
}
