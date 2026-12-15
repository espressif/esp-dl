#include "doanet.hpp"

#include "dl_model_base.hpp"
#include "esp_log.h"
#include "gi_doa_stream.hpp"
#include "offline_debug.hpp"
#include "operators/register.hpp"

#ifndef DOANET_STREAM_MODEL_NAME
#define DOANET_STREAM_MODEL_NAME "doanet_int16_no_stft_streaming_mf1536.espdl"
#endif
#ifndef DOANET_OFFLINE_MODEL_NAME
#define DOANET_OFFLINE_MODEL_NAME DOANET_STREAM_MODEL_NAME
#endif

extern const uint8_t model_espdl[] asm("_binary_model_espdl_start");

namespace doanet {
namespace {
constexpr const char *kTag = "doanet_model";
}

DoaNet::DoaNet() : model_(nullptr), stream_(nullptr)
{
    register_private_ops();
    model_ = new dl::Model(
        reinterpret_cast<const char *>(model_espdl), DOANET_STREAM_MODEL_NAME, fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    if (!model_->is_built()) {
        ESP_LOGE(kTag, "Unable to build %s", DOANET_STREAM_MODEL_NAME);
        delete model_;
        model_ = nullptr;
        return;
    }

    bool audio_valid = false;
    bool mpe_valid = false;
#if DOANET_FEATURE_INPUT
    const int expected_audio_size = kMicCount * 514 * kModelFrames;
#else
    const int expected_audio_size = kMicCount * kModelSamples;
#endif
    for (auto &item : model_->get_inputs()) {
        dl::TensorBase *tensor = item.second;
        if (tensor == nullptr || tensor->data == nullptr) {
            continue;
        }
        if (tensor->get_size() == kMicCount * 128) {
            mpe_valid = true;
        }
        if (tensor->get_size() == expected_audio_size) {
            audio_valid = true;
        }
    }
    if (!audio_valid || !mpe_valid) {
        ESP_LOGE(kTag, "Model input layout does not match the DOAnet API");
        delete model_;
        model_ = nullptr;
        return;
    }
    stream_ = new GiDoaStream(model_);
}

DoaNet::~DoaNet()
{
    delete stream_;
    delete model_;
}

bool DoaNet::is_ready() const
{
    return stream_ != nullptr;
}

std::optional<DoaResult> DoaNet::run(const int16_t *channel_planar)
{
    if (stream_ == nullptr) {
        return std::nullopt;
    }
    return stream_->run_chunk(channel_planar);
}

void DoaNet::reset()
{
    if (stream_ != nullptr) {
        stream_->reset();
    }
}

void DoaNet::print_profile() const
{
    if (stream_ != nullptr) {
        stream_->print_profile();
    }
}

void DoaNet::print_latency_report() const
{
    if (stream_ != nullptr) {
        stream_->print_latency_report();
    }
}

int64_t DoaNet::total_latency_us() const
{
    return stream_ == nullptr ? 0 : stream_->total_latency_us();
}

esp_err_t test_offline_model()
{
    register_private_ops();
    dl::Model *model = new dl::Model(
        reinterpret_cast<const char *>(model_espdl), DOANET_OFFLINE_MODEL_NAME, fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    esp_err_t result = model->is_built() ? model->test() : ESP_FAIL;
    delete model;
    return result;
}

void run_offline_debug(const int16_t *channel_planar, size_t frames)
{
    register_private_ops();
    dl::Model *model = new dl::Model(
        reinterpret_cast<const char *>(model_espdl), DOANET_OFFLINE_MODEL_NAME, fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    if (model->is_built()) {
        doanet::run_offline_debug(model, channel_planar, frames);
    }
    delete model;
}

} // namespace doanet
