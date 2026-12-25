// SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

#include "esp_memory_utils.h"

namespace dl {
namespace base {
namespace roofline {

/*
 * Chip-level hardware constants calibrated on ESP32-P4 (400 MHz), ESP32-S3 (240 MHz),
 * and ESP32 (240 MHz) across SRAM and cold-cache PSRAM:
 *
 *  - kGateSramCyc / kGatePsramCyc:
 *      Minimum single-core cycles saved by the lighter core before dual-core dispatch
 *      (1.33x-1.52x measured forward_dual_core IPC overhead for safety margin).
 *  - kAiRidgePsramQ2 (cycles/byte * 4):
 *      PSRAM Roofline arithmetic-intensity ridge (~1.5x f_cpu / BW_cold_psram).
 *      Below this ridge, 1 core already saturates external PSRAM bandwidth.
 *  - kAiMinSramQ4 (cycles/byte * 16):
 *      SRAM bus-saturation floor for ultra-fast PIE kernels when working_bytes >= 64 KB.
 *
 * Operator-private cycle tables (c_elem_q4 / c_slice), axis selection, and
 * operator-specific cache quirks MUST stay inside each operator's own dl_base_*.cpp.
 */
#if CONFIG_PIE_V2_BOOST
constexpr uint32_t kGateSramCyc = 10400;
constexpr uint32_t kGatePsramCyc = 16000;
constexpr uint32_t kAiRidgePsramQ2 = 13; // 3.25 cyc/B
constexpr uint32_t kAiMinSramQ4 = 5;     // 0.3125 cyc/B
#elif CONFIG_PIE_V1_BOOST
constexpr uint32_t kGateSramCyc = 13200;
constexpr uint32_t kGatePsramCyc = 20000;
constexpr uint32_t kAiRidgePsramQ2 = 17; // 4.25 cyc/B
constexpr uint32_t kAiMinSramQ4 = 6;     // 0.375 cyc/B
#else
constexpr uint32_t kGateSramCyc = 18000;
constexpr uint32_t kGatePsramCyc = 42000;
constexpr uint32_t kAiRidgePsramQ2 = 32; // 8.00 cyc/B
constexpr uint32_t kAiMinSramQ4 = 0;     // Non-PIE scalar kernels are compute-bound in SRAM
#endif

constexpr uint64_t kSramBusGuardMinBytes = 65536;

struct RooflineWork {
    uint64_t est_cycles;    // Estimated single-core cycles: (N * c_elem_q4 >> 4) + slices * c_slice
    uint64_t traffic_bytes; // Effective memory traffic bytes (Reduce=1x, Norm/LUT/PReLU=2x, Elemwise=2x-3x)
    uint64_t working_bytes; // Primary tensor footprint bytes (for >= 64 KB SRAM bus-saturation check)
    uint32_t saved_num;     // Lighter-core share min(w0, w1); saved fraction = saved_num / total_den
    uint32_t total_den;     // Total split share w0 + w1
    bool is_psram;          // Caller-supplied streaming PSRAM flag (lets ops exclude scalar/tiny-LUT ptrs)
};

static inline bool is_external_ram(const void *ptr)
{
    if (ptr == nullptr) {
        return false;
    }
#ifdef ESP_PLATFORM
    // Zero-call inline check: all on-chip SRAM/DRAM/SPM/RTC pointers satisfy esp_ptr_internal().
    // Non-internal tensor pointers (PSRAM or Flash XIP DROM) traverse external SPI/MSPI cache.
    // Calling out-of-line esp_ptr_external_ram() -> esp_psram_check_ptr_addr() incurs 12-42 us
    // of cold I-Cache / unified-cache miss penalty on single-core AUTO fast paths.
    return !esp_ptr_internal(ptr);
#else
    return esp_ptr_external_ram(ptr);
#endif
}

static inline bool any_external_ram(const void *p0, const void *p1)
{
    return is_external_ram(p0) || is_external_ram(p1);
}

static inline uint64_t estimate_cycles(uint32_t total_elems, uint32_t c_elem_q4, uint32_t num_slices, uint32_t c_slice)
{
    return ((static_cast<uint64_t>(total_elems) * c_elem_q4) >> 4) + static_cast<uint64_t>(num_slices) * c_slice;
}

static inline bool should_dispatch_dual_core(const RooflineWork &w)
{
    if (w.total_den == 0 || w.saved_num == 0) {
        return false;
    }

    if (w.is_psram) {
        // Layer 2a: PSRAM Roofline arithmetic-intensity ridge.
        if (w.est_cycles * 4 < static_cast<uint64_t>(kAiRidgePsramQ2) * w.traffic_bytes) {
            return false;
        }
    } else if (kAiMinSramQ4 > 0 && w.working_bytes >= kSramBusGuardMinBytes) {
        // Layer 2b: SRAM bus-saturation floor for ultra-fast PIE kernels.
        if (w.est_cycles * 16 < static_cast<uint64_t>(kAiMinSramQ4) * w.traffic_bytes) {
            return false;
        }
    }

    // Layer 3: IPC + load-balance net-gain gate.
    const uint64_t gate = w.is_psram ? static_cast<uint64_t>(kGatePsramCyc) : static_cast<uint64_t>(kGateSramCyc);
    return w.est_cycles * static_cast<uint64_t>(w.saved_num) >= gate * static_cast<uint64_t>(w.total_den);
}

} // namespace roofline
} // namespace base
} // namespace dl
