#pragma once

#include <cstdint>

namespace doanet {

constexpr int kSampleRate = 16000;
constexpr int kMicCount = 4;
#ifndef DOANET_CHUNK_SAMPLES
#define DOANET_CHUNK_SAMPLES 1536
#endif
#ifndef DOANET_COMPUTE_SAMPLES
#define DOANET_COMPUTE_SAMPLES DOANET_CHUNK_SAMPLES
#endif
constexpr int kChunkSamples = DOANET_CHUNK_SAMPLES;
constexpr int kModelSamples = DOANET_COMPUTE_SAMPLES;
#ifndef DOANET_STFT_HOP
#define DOANET_STFT_HOP 128
#endif
constexpr int kStftHop = DOANET_STFT_HOP;
constexpr int kStftFrames = (kModelSamples - 512) / kStftHop + 1;
#ifndef DOANET_FEATURE_POOL
#define DOANET_FEATURE_POOL 1
#endif
constexpr int kFeaturePool = DOANET_FEATURE_POOL;
constexpr int kModelFrames = kStftFrames / kFeaturePool;
constexpr int64_t kChunkDurationUs = static_cast<int64_t>(kChunkSamples) * 1000000 / kSampleRate;
constexpr int kSpectrumBins = 360;
constexpr float kArrayRadiusM = 0.05f;
constexpr float kMicXY[kMicCount][2] = {
    {0.05f, 0.0f},
    {0.0f, 0.05f},
    {-0.05f, 0.0f},
    {0.0f, -0.05f},
};
#ifndef DOANET_DOA_OFFSET_DEG
#define DOANET_DOA_OFFSET_DEG 0.0f
#endif
constexpr float kDoaOffsetDeg = DOANET_DOA_OFFSET_DEG;

} // namespace doanet
