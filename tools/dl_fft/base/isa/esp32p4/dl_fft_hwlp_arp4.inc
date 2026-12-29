// Copyright 2026 Espressif Systems (Shanghai) PTE LTD
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef DL_FFT_HWLP_ARP4_INC
#define DL_FFT_HWLP_ARP4_INC

#include "sdkconfig.h"
#include "esp_idf_version.h"

/*
 * ESP32-P4 rev < 3.0 HWLP compatibility guard (scoped strictly to ESP32-P4
 * so ESP32-S31 and ESP32-P4 rev >= 3.0 retain zero-overhead esp.lp.setup).
 * On ESP32-P4 rev < 3.0, CSR_LOOPx_COUNT is 12-bit (max 4095), so FFT sizes
 * with N/2 >= 4096 (FFT2R N >= 8192) or N/4 >= 4096 (FFT4R N >= 16384)
 * silently truncate the loop counter.
 */
#if defined(CONFIG_IDF_TARGET_ESP32P4) && \
    ((ESP_IDF_VERSION < ESP_IDF_VERSION_VAL(5, 5, 2)) || defined(CONFIG_ESP32P4_SELECTS_REV_LESS_V3))
#define DL_FFT_ESP32P4_HWLP_REV_LT3_WORKAROUND 1
#else
#define DL_FFT_ESP32P4_HWLP_REV_LT3_WORKAROUND 0
#endif

/*
 * Callers must guarantee cnt_reg >= 1 (both esp.lp.setup and the rev < 3.0
 * software loop execute the loop body at least once). rem_reg is clobbered
 * on rev < 3.0 and untouched on rev >= 3.0 / ESP32-S31.
 */
.macro dl_fft_hwlp_begin_ro lp_id, cnt_reg, rem_reg, loop_lbl, end_lbl
#if DL_FFT_ESP32P4_HWLP_REV_LT3_WORKAROUND
    mv   \rem_reg, \cnt_reg
\loop_lbl:
#else
    esp.lp.setup \lp_id, \cnt_reg, \end_lbl
#endif
.endm

.macro dl_fft_hwlp_end rem_reg, loop_lbl
#if DL_FFT_ESP32P4_HWLP_REV_LT3_WORKAROUND
    addi \rem_reg, \rem_reg, -1
    bnez \rem_reg, \loop_lbl
#endif
.endm

#endif /* DL_FFT_HWLP_ARP4_INC */
