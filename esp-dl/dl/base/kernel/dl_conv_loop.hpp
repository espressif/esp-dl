#pragma once

#include "dl_conv_kernel.hpp"
#include <cstdint>

namespace dl {
namespace base {

using conv_pie_fn_t = void (*)(void *output, void *input, void *args);
using conv_c_mac_fn_t = void (*)(void *output, void *input, const ConvArgs &args);
using conv_mac_3x4_fn_t =
    void (*)(const int8_t *f0, const int8_t *f1, const int8_t *f2, const int16_t *xp, const int16_t *xe, int32_t *acc);
using conv_px4_fn_t = void (*)(const ConvArgs &args, int begin, int n_px, int16_t *xin);
using conv_px1_fn_t = void (*)(const ConvArgs &args, int pixel);

// ============================================================================
// Spatial Loop Entry Points (bound into self-contained kernels in dl_conv_kernel.cpp)
//
// 1. PIE Targets (ESP32-P4 / ESP32-S31 / ESP32-S3):
//    - conv_loop_pie_rect   : Standard Conv (group == 1)
//                             Covers 1x1 (unpadded & padded) and 3x3 / hw (unpadded).
//                             Auto-dispatches filter-tiled or plain rectangular loop.
//    - conv_loop_pie_grid   : Standard Conv (group == 1)
//                             Covers 3x3 / hw (padded).
//                             Auto-dispatches filter-tiled or plain 9-patch grid loop.
//    - dwconv_loop_pie_rect : Depthwise Conv (group > 1)
//                             Covers 1x1 (unpadded & padded) and 3x3 / hw (unpadded).
//                             Plain rectangular loop (never pulls in filter-tiling code).
//    - dwconv_loop_pie_grid : Depthwise Conv (group > 1)
//                             Covers 3x3 / hw (padded).
//                             Plain 9-patch grid loop (also reused by untiled conv_loop_pie_grid).
//
// 2. Non-PIE Targets (C / RISC-V / Xtensa):
//    - conv_loop_c_1x1 / conv_loop_mac16_1x1              : Standard Conv 1x1 fast path (unpadded & padded).
//    - dwconv_loop_c_4ch_s8/s16 / dwconv_loop_mac16_s16   : Depthwise Conv fast path (1x1 unpadded & padded, 3x3 / hw
//                                                           unpadded).
//    - conv_loop_c_rect                                   : Standard Conv 3x3 / hw (unpadded) rectangular loop.
//    - conv_loop_c_grid                                   : Shared 9-patch grid loop for padded Standard Conv and
//                                                           Depthwise Conv (3x3 / hw).
// ============================================================================

#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
void conv_loop_pie_rect(void *args_ptr, conv_pie_fn_t body);
void conv_loop_pie_grid(void *args_ptr, conv_pie_fn_t body, conv_pie_fn_t border);
void dwconv_loop_pie_rect(void *args_ptr, conv_pie_fn_t body);
void dwconv_loop_pie_grid(void *args_ptr, conv_pie_fn_t body, conv_pie_fn_t border);
#else
void conv_loop_c_1x1(void *args_ptr, conv_px4_fn_t Px4Fn, conv_px1_fn_t Px1Fn);
void conv_loop_c_rect(void *args_ptr, conv_c_mac_fn_t mac_body);
void conv_loop_c_grid(void *args_ptr, conv_c_mac_fn_t mac_body, conv_c_mac_fn_t mac_border);
void dwconv_loop_c_4ch_s8(void *args_ptr);
void dwconv_loop_c_4ch_s16(void *args_ptr);

#if defined(__XTENSA__) && __XCHAL_HAVE_MAC16
struct XtensaConvParams;
struct XtensaDwParams;

using conv_mac16_1x1_fn_t = void (*)(
    const void *w, const int16_t *const *xs, int n_px, const XtensaConvParams *prm, void *const *out, int out_off);

using dwconv_mac16_fn_t = void (*)(
    const int16_t *x, const uint32_t *wt, int pairs, const XtensaDwParams *prm, int16_t *out, const int32_t *init);

void conv_loop_mac16_1x1(void *args_ptr, conv_mac16_1x1_fn_t mac16_fn, conv_px4_fn_t Px4Fn, conv_px1_fn_t Px1Fn);
void dwconv_loop_mac16_s16(void *args_ptr, dwconv_mac16_fn_t mac16_fn);
#endif
#endif

} // namespace base
} // namespace dl
