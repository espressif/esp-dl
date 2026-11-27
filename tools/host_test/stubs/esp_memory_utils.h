#pragma once

#include <cstdint>

// Host-test stub: synthetic address window [0x48000000, 0x50000000) emulates external PSRAM
// (mirrors ESP32-P4 PSRAM mapping and never collides with Linux heap or synthetic SRAM test addresses).
static inline bool esp_ptr_external_ram(const void *p)
{
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    return addr >= uintptr_t(0x48000000u) && addr < uintptr_t(0x50000000u);
}
