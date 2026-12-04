#include "dl_base_conv.hpp"
#include "esp_log.h"
#include "unity.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static const char *TAG = "TEST OP CONV";

using namespace dl;

namespace {

struct ConvDualCase {
    const char *name;
    quant_type_t quant;
    bool is_3d;
    bool is_dw;
    bool per_channel;
    activation_type_t activation;
    int ih, iw, c, n;
    int kh, kw;
    int pt, pb, pl, pr;
    int sh, sw;
    int dh, dw;
};

static void verify_conv_dual_core_case(const ConvDualCase &s)
{
    TEST_ASSERT_GREATER_OR_EQUAL_INT_MESSAGE(1, s.sh, s.name);
    TEST_ASSERT_GREATER_OR_EQUAL_INT_MESSAGE(1, s.sw, s.name);
    TEST_ASSERT_GREATER_OR_EQUAL_INT_MESSAGE(1, s.dh, s.name);
    TEST_ASSERT_GREATER_OR_EQUAL_INT_MESSAGE(1, s.dw, s.name);
#if CONFIG_PIE_V1_BOOST
    if (s.per_channel) {
        return; // PIE v1 (ESP32-S3) does not support per-channel filter exponent.
    }
#endif
    const dtype_t act_dtype = (s.quant == QUANT_TYPE_SYMM_8BIT) ? DATA_TYPE_INT8 : DATA_TYPE_INT16;
    const dtype_t filt_dtype = (s.quant == QUANT_TYPE_SYMM_16BIT) ? DATA_TYPE_INT16 : DATA_TYPE_INT8;
    const dtype_t bias_dtype = (s.quant == QUANT_TYPE_SYMM_8BIT) ? DATA_TYPE_INT32 : DATA_TYPE_INT64;
    const int act_bytes = (s.quant == QUANT_TYPE_SYMM_8BIT) ? 1 : 2;
    const int filt_bytes = (s.quant == QUANT_TYPE_SYMM_16BIT) ? 2 : 1;
    const int bias_bytes = (s.quant == QUANT_TYPE_SYMM_8BIT) ? 4 : 8;

    const int oc = s.is_dw ? s.c : s.n;
    const int eff_kh = s.dh * (s.kh - 1) + 1;
    const int eff_kw = s.dw * (s.kw - 1) + 1;
    const int oh = s.is_3d ? 1 : ((s.ih + s.pt + s.pb - eff_kh) / s.sh + 1);
    const int ow = (s.iw + s.pl + s.pr - eff_kw) / s.sw + 1;
    const int lanes = 16 / act_bytes;
    const int oc_pad = ((oc + lanes - 1) / lanes) * lanes;

    const size_t in_bytes = static_cast<size_t>(s.ih) * s.iw * s.c * act_bytes;
    const size_t out_bytes = static_cast<size_t>(oh) * ow * oc * act_bytes;
    const size_t filt_elems =
        s.is_dw ? (static_cast<size_t>(s.kh) * s.kw * oc_pad) : (static_cast<size_t>(s.kh) * s.kw * s.c * oc_pad);
    const size_t filt_bytes_total = filt_elems * filt_bytes;
    const size_t bias_bytes_total = static_cast<size_t>(oc_pad) * bias_bytes;

    auto alloc16 = [](size_t sz) -> void * {
        const size_t asz = ((sz < 16 ? 16 : sz) + 15) & ~size_t(15);
        void *p = heap_caps_aligned_alloc(16, asz, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#if CONFIG_SPIRAM
        if (!p) {
            p = heap_caps_aligned_alloc(16, asz, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        }
#endif
        return p;
    };

    void *in_buf = alloc16(in_bytes);
    void *filt_buf = alloc16(filt_bytes_total);
    void *bias_buf = alloc16(bias_bytes_total);
    void *out_1c = alloc16(out_bytes);
    void *out_auto = alloc16(out_bytes);
    void *out_mc = alloc16(out_bytes);
    TEST_ASSERT_NOT_NULL_MESSAGE(in_buf, s.name);
    TEST_ASSERT_NOT_NULL_MESSAGE(filt_buf, s.name);
    TEST_ASSERT_NOT_NULL_MESSAGE(bias_buf, s.name);
    TEST_ASSERT_NOT_NULL_MESSAGE(out_1c, s.name);
    TEST_ASSERT_NOT_NULL_MESSAGE(out_auto, s.name);
    TEST_ASSERT_NOT_NULL_MESSAGE(out_mc, s.name);

    uint32_t rng = 0x13579bdfu ^ static_cast<uint32_t>(s.ih * 31 + s.iw * 17 + oc * 13);
    auto fill_signed = [&](void *p, size_t elems, int elem_bytes) {
        if (elem_bytes == 1) {
            int8_t *b = static_cast<int8_t *>(p);
            for (size_t i = 0; i < elems; ++i) {
                rng = rng * 1664525u + 1013904223u;
                // Zero-mean signed values in [-32, 31] to prevent same-sign accumulation saturation.
                b[i] = static_cast<int8_t>(static_cast<int>((rng >> 24) & 0x3fu) - 32);
            }
        } else {
            int16_t *b = static_cast<int16_t *>(p);
            for (size_t i = 0; i < elems; ++i) {
                rng = rng * 1664525u + 1013904223u;
                // Zero-mean signed values in [-1024, 1023] for rich non-saturated 16-bit outputs.
                b[i] = static_cast<int16_t>(static_cast<int>((rng >> 20) & 0x7ffu) - 1024);
            }
        }
    };
    const size_t in_elems = static_cast<size_t>(s.ih) * s.iw * s.c;
    const size_t out_elems = static_cast<size_t>(oh) * ow * oc;
    fill_signed(in_buf, in_elems, act_bytes);
    fill_signed(filt_buf, filt_elems, filt_bytes);
    std::memset(bias_buf, 0, bias_bytes_total);
    if (s.quant == QUANT_TYPE_SYMM_8BIT) {
        int32_t *bp = static_cast<int32_t *>(bias_buf);
        for (int i = 0; i < oc; ++i) {
            bp[i] = (i % 7) - 3;
        }
    } else {
        int64_t *bp = static_cast<int64_t *>(bias_buf);
        for (int i = 0; i < oc; ++i) {
            bp[i] = (i % 7) - 3;
        }
    }

    const std::vector<int> in_shape = s.is_3d ? std::vector<int>{1, s.iw, s.c} : std::vector<int>{1, s.ih, s.iw, s.c};
    const std::vector<int> out_shape = s.is_3d ? std::vector<int>{1, ow, oc} : std::vector<int>{1, oh, ow, oc};
    const std::vector<int> filt_shape = s.is_3d
        ? (s.is_dw ? std::vector<int>{s.kw, s.c, 1} : std::vector<int>{s.kw, s.c, oc})
        : (s.is_dw ? std::vector<int>{s.kh, s.kw, s.c, 1} : std::vector<int>{s.kh, s.kw, s.c, oc});

    // Scale shift with sqrt(mac_len) so outputs span non-saturated values across all shapes.
    const int mac_len = (s.is_dw ? 1 : s.c) * s.kh * s.kw;
    int log2_mac = 0;
    for (int v = mac_len; v > 1; v >>= 1) {
        ++log2_mac;
    }
    const int base_shift = (s.quant == QUANT_TYPE_SYMM_8BIT) ? 4 : ((s.quant == QUANT_TYPE_SYMM_W8A16) ? 2 : 7);
    const int shift = base_shift + (log2_mac / 2);
    std::vector<int> filt_exps;
    if (s.per_channel) {
        filt_exps.resize(static_cast<size_t>(oc));
        for (int i = 0; i < oc; ++i) {
            filt_exps[static_cast<size_t>(i)] = -(i % 3);
        }
    }

    TensorBase t_in(in_shape, in_buf, 0, act_dtype, false);
    TensorBase t_filt = s.per_channel ? TensorBase(filt_shape, filt_buf, filt_exps, filt_dtype, false)
                                      : TensorBase(filt_shape, filt_buf, 0, filt_dtype, false);
    TensorBase t_bias({oc}, bias_buf, 0, bias_dtype, false);
    TensorBase t_out_1c(out_shape, out_1c, shift, act_dtype, false);
    TensorBase t_out_auto(out_shape, out_auto, shift, act_dtype, false);
    TensorBase t_out_mc(out_shape, out_mc, shift, act_dtype, false);

    const std::vector<int> pads = s.is_3d ? std::vector<int>{s.pl, s.pr} : std::vector<int>{s.pt, s.pb, s.pl, s.pr};
    const std::vector<int> dils = s.is_3d ? std::vector<int>{s.dw} : std::vector<int>{s.dh, s.dw};
    const std::vector<int> strs = s.is_3d ? std::vector<int>{s.sw} : std::vector<int>{s.sh, s.sw};

    base::Conv conv(s.activation, pads, dils, strs, s.is_dw ? s.c : 1, s.quant);

    // Pre-fill distinct non-zero sentinels so a silent kernel lookup failure cannot pass.
    std::memset(out_1c, 0x5a, out_bytes);
    std::memset(out_auto, 0xa5, out_bytes);
    std::memset(out_mc, 0x3c, out_bytes);

    conv(&t_in, &t_filt, &t_bias, &t_out_1c, RUNTIME_MODE_SINGLE_CORE);
    conv(&t_in, &t_filt, &t_bias, &t_out_auto, RUNTIME_MODE_AUTO);
    conv(&t_in, &t_filt, &t_bias, &t_out_mc, RUNTIME_MODE_MULTI_CORE);

    bool untouched = true;
    const uint8_t *p1 = static_cast<const uint8_t *>(out_1c);
    for (size_t i = 0; i < out_bytes; ++i) {
        if (p1[i] != 0x5a) {
            untouched = false;
            break;
        }
    }
    TEST_ASSERT_FALSE_MESSAGE(untouched, s.name);
    if (out_elems > 1) {
        bool has_variation = false;
        if (act_bytes == 1) {
            const int8_t *o = static_cast<const int8_t *>(out_1c);
            for (size_t i = 1; i < out_elems; ++i) {
                if (o[i] != o[0]) {
                    has_variation = true;
                    break;
                }
            }
        } else {
            const int16_t *o = static_cast<const int16_t *>(out_1c);
            for (size_t i = 1; i < out_elems; ++i) {
                if (o[i] != o[0]) {
                    has_variation = true;
                    break;
                }
            }
        }
        TEST_ASSERT_TRUE_MESSAGE(has_variation, s.name);
    }
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(out_1c, out_auto, out_bytes, s.name);
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(out_1c, out_mc, out_bytes, s.name);

    heap_caps_free(in_buf);
    heap_caps_free(filt_buf);
    heap_caps_free(bias_buf);
    heap_caps_free(out_1c);
    heap_caps_free(out_auto);
    heap_caps_free(out_mc);
}

} // namespace

TEST_CASE("Test dl base Conv: dual-core height split", "[op][conv]")
{
    ESP_LOGI(TAG, "Test dl base Conv: dual-core height split");
    // Sizes exceed the highest target threshold (ESP32-S3 S8: 512K conv / 48K dw)
    // while keeping peak memory <= 80 KB so non-PSRAM targets (e.g. esp32c5) pass too.
    static const ConvDualCase kCases[] = {
        {"h_s8_sym_pad", QUANT_TYPE_SYMM_8BIT, false, false, false, ReLU, 8, 8, 64, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
        {"h_s8_top_pad", QUANT_TYPE_SYMM_8BIT, false, false, false, Linear, 8, 8, 64, 32, 3, 3, 1, 0, 0, 0, 1, 1, 1, 1},
        {"h_s8_bot_pad", QUANT_TYPE_SYMM_8BIT, false, false, false, ReLU, 8, 8, 64, 32, 3, 3, 0, 1, 0, 0, 1, 1, 1, 1},
        {"h_s8_no_pad", QUANT_TYPE_SYMM_8BIT, false, false, false, ReLU, 10, 10, 64, 32, 3, 3, 0, 0, 0, 0, 1, 1, 1, 1},
        {"h_s8_perch", QUANT_TYPE_SYMM_8BIT, false, false, true, ReLU, 8, 8, 64, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
        {"h_s8_stride2", QUANT_TYPE_SYMM_8BIT, false, false, false, ReLU, 16, 16, 48, 32, 3, 3, 1, 1, 1, 1, 2, 2, 1, 1},
        {"h_s8_tall_w1",
         QUANT_TYPE_SYMM_8BIT,
         false,
         false,
         false,
         Linear,
         64,
         1,
         64,
         64,
         1,
         1,
         0,
         0,
         0,
         0,
         1,
         1,
         1,
         1},
        {"h_w8a16_dil2",
         QUANT_TYPE_SYMM_W8A16,
         false,
         false,
         false,
         ReLU,
         10,
         10,
         32,
         32,
         3,
         3,
         2,
         2,
         2,
         2,
         1,
         1,
         2,
         2},
        {"h_w8a16_top_pad",
         QUANT_TYPE_SYMM_W8A16,
         false,
         false,
         true,
         Linear,
         8,
         8,
         32,
         32,
         3,
         3,
         1,
         0,
         0,
         0,
         1,
         1,
         1,
         1},
        {"h_s16_sym_pad", QUANT_TYPE_SYMM_16BIT, false, false, false, ReLU, 8, 8, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
        {"h_s16_bot_pad",
         QUANT_TYPE_SYMM_16BIT,
         false,
         false,
         true,
         Linear,
         8,
         8,
         32,
         32,
         3,
         3,
         0,
         1,
         0,
         0,
         1,
         1,
         1,
         1},
        {"h_dw_s8_sym", QUANT_TYPE_SYMM_8BIT, false, true, false, ReLU, 16, 16, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
        {"h_dw_s8_top_pad",
         QUANT_TYPE_SYMM_8BIT,
         false,
         true,
         false,
         Linear,
         16,
         16,
         64,
         64,
         3,
         3,
         1,
         0,
         0,
         0,
         1,
         1,
         1,
         1},
        {"h_dw_s8_s2_d1", QUANT_TYPE_SYMM_8BIT, false, true, false, ReLU, 24, 24, 64, 64, 3, 3, 1, 1, 1, 1, 2, 2, 1, 1},
        {"h_dw_s8_s1_d2", QUANT_TYPE_SYMM_8BIT, false, true, false, ReLU, 16, 16, 64, 64, 3, 3, 2, 2, 2, 2, 1, 1, 2, 2},
        {"h_dw_s8_unalign",
         QUANT_TYPE_SYMM_8BIT,
         false,
         true,
         false,
         ReLU,
         16,
         16,
         25,
         25,
         3,
         3,
         1,
         1,
         1,
         1,
         1,
         1,
         1,
         1},
        {"h_dw_s16_sym", QUANT_TYPE_SYMM_16BIT, false, true, false, ReLU, 12, 12, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
        {"h_dw_s16_unalign",
         QUANT_TYPE_SYMM_16BIT,
         false,
         true,
         false,
         Linear,
         12,
         12,
         13,
         13,
         3,
         3,
         1,
         1,
         1,
         1,
         1,
         1,
         1,
         1},
    };
    for (const auto &c : kCases) {
        verify_conv_dual_core_case(c);
    }
}

TEST_CASE("Test dl base Conv: dual-core width split and edges", "[op][conv]")
{
    ESP_LOGI(TAG, "Test dl base Conv: dual-core width split and edges");
    static const ConvDualCase kCases[] = {
        // 1D / Gemm / MatMul (H=1) width split across S8 / W8A16 / S16
        {"w_1d_gemm_s8", QUANT_TYPE_SYMM_8BIT, false, false, false, ReLU, 1, 128, 64, 64, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1},
        {"w_1d_gemm_w8a16",
         QUANT_TYPE_SYMM_W8A16,
         false,
         false,
         true,
         Linear,
         1,
         32,
         64,
         64,
         1,
         1,
         0,
         0,
         0,
         0,
         1,
         1,
         1,
         1},
        {"w_1d_gemm_s16",
         QUANT_TYPE_SYMM_16BIT,
         false,
         false,
         false,
         ReLU,
         1,
         64,
         64,
         64,
         1,
         1,
         0,
         0,
         0,
         0,
         1,
         1,
         1,
         1},
        {"w_conv1d_lpad_s8",
         QUANT_TYPE_SYMM_8BIT,
         true,
         false,
         false,
         ReLU,
         1,
         64,
         48,
         48,
         1,
         5,
         0,
         0,
         2,
         0,
         1,
         1,
         1,
         1},
        {"w_conv1d_rpad_s2",
         QUANT_TYPE_SYMM_8BIT,
         true,
         false,
         false,
         Linear,
         1,
         129,
         48,
         48,
         1,
         5,
         0,
         0,
         0,
         3,
         1,
         2,
         1,
         1},

        // Odd small H with wide W: load-balance prefers width split over height split
        {"w_odd_h3_s8", QUANT_TYPE_SYMM_8BIT, false, false, false, ReLU, 3, 64, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
        {"w_odd_h3_lpad_s8",
         QUANT_TYPE_SYMM_8BIT,
         false,
         false,
         false,
         Linear,
         3,
         64,
         32,
         32,
         3,
         3,
         0,
         0,
         1,
         0,
         1,
         1,
         1,
         1},
        {"w_odd_h3_rpad_s8",
         QUANT_TYPE_SYMM_8BIT,
         false,
         false,
         false,
         ReLU,
         3,
         64,
         32,
         32,
         3,
         3,
         0,
         0,
         0,
         1,
         1,
         1,
         1,
         1},
        {"w_odd_h5_nopad",
         QUANT_TYPE_SYMM_8BIT,
         false,
         false,
         false,
         ReLU,
         5,
         66,
         32,
         32,
         3,
         3,
         0,
         0,
         0,
         0,
         1,
         1,
         1,
         1},
        {"w_odd_h3_w8a16",
         QUANT_TYPE_SYMM_W8A16,
         false,
         false,
         false,
         ReLU,
         3,
         32,
         32,
         32,
         3,
         3,
         1,
         1,
         1,
         1,
         1,
         1,
         1,
         1},
        {"w_odd_h3_s16", QUANT_TYPE_SYMM_16BIT, false, false, false, ReLU, 3, 32, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
        {"w_odd_h3_unalign",
         QUANT_TYPE_SYMM_8BIT,
         false,
         false,
         false,
         ReLU,
         3,
         45,
         25,
         27,
         3,
         3,
         1,
         1,
         1,
         1,
         1,
         1,
         1,
         1},

        // Depthwise width split (1D & 2D odd small H; exercises dw.next_hwx1 with full row stride)
        {"w_dw1d_s8_k7", QUANT_TYPE_SYMM_8BIT, true, true, false, ReLU, 1, 192, 64, 64, 1, 7, 0, 0, 3, 0, 1, 1, 1, 1},
        {"w_dw1d_s16_dil2",
         QUANT_TYPE_SYMM_16BIT,
         true,
         true,
         false,
         Linear,
         1,
         128,
         48,
         48,
         1,
         5,
         0,
         0,
         4,
         4,
         1,
         1,
         1,
         2},
        {"w_dw2d_h3_s8", QUANT_TYPE_SYMM_8BIT, false, true, false, ReLU, 3, 64, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
        {"w_dw2d_h3_asym",
         QUANT_TYPE_SYMM_8BIT,
         false,
         true,
         false,
         Linear,
         5,
         33,
         48,
         48,
         3,
         3,
         1,
         2,
         2,
         1,
         1,
         1,
         1,
         1},
        {"w_dw2d_h3_s2", QUANT_TYPE_SYMM_8BIT, false, true, false, ReLU, 7, 65, 64, 64, 3, 3, 1, 1, 1, 1, 2, 2, 1, 1},
        {"w_dw2d_h3_dil2", QUANT_TYPE_SYMM_8BIT, false, true, false, ReLU, 5, 41, 64, 64, 3, 3, 2, 2, 2, 2, 1, 1, 2, 2},
        {"w_dw2d_h3_nopad",
         QUANT_TYPE_SYMM_8BIT,
         false,
         true,
         false,
         ReLU,
         5,
         66,
         64,
         64,
         3,
         3,
         0,
         0,
         0,
         0,
         1,
         1,
         1,
         1},
        {"w_dw2d_h3_unalign",
         QUANT_TYPE_SYMM_8BIT,
         false,
         true,
         false,
         ReLU,
         3,
         45,
         25,
         25,
         3,
         3,
         1,
         1,
         1,
         1,
         1,
         1,
         1,
         1},
        {"w_dw2d_h3_s16", QUANT_TYPE_SYMM_16BIT, false, true, false, ReLU, 3, 48, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1},
        {"w_dw2d_h3_s16_ua",
         QUANT_TYPE_SYMM_16BIT,
         false,
         true,
         false,
         Linear,
         3,
         45,
         13,
         13,
         3,
         3,
         1,
         1,
         1,
         1,
         1,
         1,
         1,
         1},

        // Padded 1x1 standard & depthwise Conv under dual-core split
        {"w_pad1x1_cv_s8",
         QUANT_TYPE_SYMM_8BIT,
         false,
         false,
         false,
         ReLU,
         3,
         64,
         48,
         48,
         1,
         1,
         1,
         1,
         2,
         2,
         1,
         1,
         1,
         1},
        {"w_pad1x1_dw_s8", QUANT_TYPE_SYMM_8BIT, false, true, false, ReLU, 5, 64, 64, 64, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1},
        {"w_pad1x1_dw_s16",
         QUANT_TYPE_SYMM_16BIT,
         false,
         true,
         false,
         Linear,
         5,
         48,
         32,
         32,
         1,
         1,
         1,
         1,
         1,
         2,
         1,
         1,
         1,
         1},

        // Small layers (below threshold) & large-stride oh=1 edge
        {"edge_small_1d_s8",
         QUANT_TYPE_SYMM_8BIT,
         true,
         false,
         false,
         ReLU,
         1,
         16,
         32,
         32,
         1,
         1,
         0,
         0,
         0,
         0,
         1,
         1,
         1,
         1},
        {"edge_small_2d_s8",
         QUANT_TYPE_SYMM_8BIT,
         false,
         false,
         false,
         ReLU,
         4,
         4,
         16,
         16,
         3,
         3,
         1,
         1,
         1,
         1,
         1,
         1,
         1,
         1},
        {"edge_small_dw_s8",
         QUANT_TYPE_SYMM_8BIT,
         true,
         true,
         false,
         ReLU,
         1,
         64,
         32,
         32,
         1,
         5,
         0,
         0,
         2,
         2,
         1,
         1,
         1,
         1},
        {"edge_big_stride",
         QUANT_TYPE_SYMM_8BIT,
         false,
         false,
         false,
         ReLU,
         15,
         64,
         48,
         48,
         3,
         3,
         1,
         1,
         1,
         1,
         20,
         1,
         1,
         1},
    };
    for (const auto &c : kCases) {
        verify_conv_dual_core_case(c);
    }
}

namespace {

int64_t ref_shift_and_round(int64_t v, int sh)
{
    if (sh <= 0) {
        return v << (-sh);
    }
#if CONFIG_ROUND_HALF_EVEN_ENABLED
    const int64_t half = int64_t(1) << (sh - 1);
    const int64_t mask = (int64_t(1) << sh) - 1;
    const int64_t q = v >> sh;
    const int64_t rem = v & mask;
    if (rem > half || (rem == half && (q & 1))) {
        return q + 1;
    }
    return q;
#else
    return (v + (int64_t(1) << (sh - 1))) >> sh;
#endif
}

void verify_conv_oversized_pad_case(const ConvDualCase &s)
{
#if CONFIG_PIE_V1_BOOST
    if (s.per_channel) {
        return; // PIE v1 (ESP32-S3) does not support per-channel filter exponent.
    }
#endif
    const dtype_t act_dtype = (s.quant == QUANT_TYPE_SYMM_8BIT) ? DATA_TYPE_INT8 : DATA_TYPE_INT16;
    const dtype_t filt_dtype = (s.quant == QUANT_TYPE_SYMM_16BIT) ? DATA_TYPE_INT16 : DATA_TYPE_INT8;
    const dtype_t bias_dtype = (s.quant == QUANT_TYPE_SYMM_8BIT) ? DATA_TYPE_INT32 : DATA_TYPE_INT64;
    const int act_bytes = (s.quant == QUANT_TYPE_SYMM_8BIT) ? 1 : 2;
    const int filt_bytes = (s.quant == QUANT_TYPE_SYMM_16BIT) ? 2 : 1;
    const int bias_bytes = (s.quant == QUANT_TYPE_SYMM_8BIT) ? 4 : 8;

    const int oc = s.is_dw ? s.c : s.n;
    const int eff_kh = s.dh * (s.kh - 1) + 1;
    const int eff_kw = s.dw * (s.kw - 1) + 1;
    const int oh = (s.ih + s.pt + s.pb - eff_kh) / s.sh + 1;
    const int ow = (s.iw + s.pl + s.pr - eff_kw) / s.sw + 1;
    const int lanes = 16 / act_bytes;
    const int oc_pad = ((oc + lanes - 1) / lanes) * lanes;

    const size_t in_elems = static_cast<size_t>(s.ih) * s.iw * s.c;
    const size_t out_elems = static_cast<size_t>(oh) * ow * oc;
    const size_t in_bytes = in_elems * act_bytes;
    const size_t out_bytes = out_elems * act_bytes;
    const size_t filt_elems =
        s.is_dw ? (static_cast<size_t>(s.kh) * s.kw * oc_pad) : (static_cast<size_t>(s.kh) * s.kw * s.c * oc_pad);
    const size_t filt_bytes_total = filt_elems * filt_bytes;
    const size_t bias_bytes_total = static_cast<size_t>(oc_pad) * bias_bytes;

    auto alloc16 = [](size_t sz) -> void * {
        const size_t asz = ((sz < 16 ? 16 : sz) + 15) & ~size_t(15);
        void *p = heap_caps_aligned_alloc(16, asz, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#if CONFIG_SPIRAM
        if (!p) {
            p = heap_caps_aligned_alloc(16, asz, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        }
#endif
        return p;
    };

    void *in_buf = alloc16(in_bytes);
    void *filt_buf = alloc16(filt_bytes_total);
    void *bias_buf = alloc16(bias_bytes_total);
    void *out_1c = alloc16(out_bytes);
    void *out_mc = alloc16(out_bytes);
    void *out_ref = alloc16(out_bytes);
    TEST_ASSERT_NOT_NULL_MESSAGE(in_buf, s.name);
    TEST_ASSERT_NOT_NULL_MESSAGE(filt_buf, s.name);
    TEST_ASSERT_NOT_NULL_MESSAGE(bias_buf, s.name);
    TEST_ASSERT_NOT_NULL_MESSAGE(out_1c, s.name);
    TEST_ASSERT_NOT_NULL_MESSAGE(out_mc, s.name);
    TEST_ASSERT_NOT_NULL_MESSAGE(out_ref, s.name);

    // Distinct spatial/channel input values and a layout-invariant uniform weight (= 2)
    // so the scalar reference matches every target's packed filter layout bit-for-bit.
    constexpr int kWeightVal = 2;
    if (act_bytes == 1) {
        int8_t *ip = static_cast<int8_t *>(in_buf);
        for (int y = 0; y < s.ih; ++y) {
            for (int x = 0; x < s.iw; ++x) {
                for (int c = 0; c < s.c; ++c) {
                    ip[(y * s.iw + x) * s.c + c] = static_cast<int8_t>(((y * 7 + x * 5 + c * 3) % 11) - 5);
                }
            }
        }
    } else {
        int16_t *ip = static_cast<int16_t *>(in_buf);
        for (int y = 0; y < s.ih; ++y) {
            for (int x = 0; x < s.iw; ++x) {
                for (int c = 0; c < s.c; ++c) {
                    ip[(y * s.iw + x) * s.c + c] = static_cast<int16_t>(((y * 7 + x * 5 + c * 3) % 19) - 9);
                }
            }
        }
    }

    if (filt_bytes == 1) {
        std::memset(filt_buf, kWeightVal, filt_bytes_total);
    } else {
        int16_t *fp = static_cast<int16_t *>(filt_buf);
        for (size_t i = 0; i < filt_elems; ++i) {
            fp[i] = kWeightVal;
        }
    }

    const int base_shift = (s.quant == QUANT_TYPE_SYMM_16BIT) ? 6 : 4;
    std::vector<int> filt_exps;
    if (s.per_channel) {
        filt_exps.resize(static_cast<size_t>(oc));
        for (int i = 0; i < oc; ++i) {
            filt_exps[static_cast<size_t>(i)] = -(i % 3);
        }
    }

    // Distinct non-zero positive & negative biases scaled by 2^shift so empty windows produce
    // non-trivial channel-varying outputs (catching silent zeroing or ReLU/Linear mismatches).
    std::memset(bias_buf, 0, bias_bytes_total);
    for (int i = 0; i < oc; ++i) {
        const int sh = base_shift - (s.per_channel ? filt_exps[static_cast<size_t>(i)] : 0);
        const int64_t bval = static_cast<int64_t>((i % 7) - 3) * (int64_t(1) << sh);
        if (s.quant == QUANT_TYPE_SYMM_8BIT) {
            static_cast<int32_t *>(bias_buf)[i] = static_cast<int32_t>(bval);
        } else {
            static_cast<int64_t *>(bias_buf)[i] = bval;
        }
    }

    // Scalar ground-truth reference
    int empty_pixels = 0;
    int nonempty_pixels = 0;
    for (int oy = 0; oy < oh; ++oy) {
        for (int ox = 0; ox < ow; ++ox) {
            bool any_tap = false;
            for (int o = 0; o < oc; ++o) {
                int64_t acc = (s.quant == QUANT_TYPE_SYMM_8BIT) ? static_cast<int32_t *>(bias_buf)[o]
                                                                : static_cast<int64_t *>(bias_buf)[o];
                for (int fy = 0; fy < s.kh; ++fy) {
                    const int iy = oy * s.sh - s.pt + fy * s.dh;
                    if (iy < 0 || iy >= s.ih) {
                        continue;
                    }
                    for (int fx = 0; fx < s.kw; ++fx) {
                        const int ix = ox * s.sw - s.pl + fx * s.dw;
                        if (ix < 0 || ix >= s.iw) {
                            continue;
                        }
                        any_tap = true;
                        if (s.is_dw) {
                            const int64_t xval = (act_bytes == 1)
                                ? static_cast<int8_t *>(in_buf)[(iy * s.iw + ix) * s.c + o]
                                : static_cast<int16_t *>(in_buf)[(iy * s.iw + ix) * s.c + o];
                            acc += xval * kWeightVal;
                        } else {
                            for (int ic = 0; ic < s.c; ++ic) {
                                const int64_t xval = (act_bytes == 1)
                                    ? static_cast<int8_t *>(in_buf)[(iy * s.iw + ix) * s.c + ic]
                                    : static_cast<int16_t *>(in_buf)[(iy * s.iw + ix) * s.c + ic];
                                acc += xval * kWeightVal;
                            }
                        }
                    }
                }
                const int sh = base_shift - (s.per_channel ? filt_exps[static_cast<size_t>(o)] : 0);
                int64_t v = ref_shift_and_round(acc, sh);
                if (s.activation == ReLU && v < 0) {
                    v = 0;
                }
                const size_t idx = (static_cast<size_t>(oy) * ow + ox) * oc + o;
                if (act_bytes == 1) {
                    int8_t clamped = 0;
                    tool::truncate(clamped, v);
                    static_cast<int8_t *>(out_ref)[idx] = clamped;
                } else {
                    int16_t clamped = 0;
                    tool::truncate(clamped, v);
                    static_cast<int16_t *>(out_ref)[idx] = clamped;
                }
            }
            if (any_tap) {
                ++nonempty_pixels;
            } else {
                ++empty_pixels;
            }
        }
    }
    TEST_ASSERT_GREATER_THAN_INT_MESSAGE(0, empty_pixels, s.name);
    TEST_ASSERT_GREATER_THAN_INT_MESSAGE(0, nonempty_pixels, s.name);

    const std::vector<int> in_shape = {1, s.ih, s.iw, s.c};
    const std::vector<int> out_shape = {1, oh, ow, oc};
    const std::vector<int> filt_shape =
        s.is_dw ? std::vector<int>{s.kh, s.kw, s.c, 1} : std::vector<int>{s.kh, s.kw, s.c, oc};

    TensorBase t_in(in_shape, in_buf, 0, act_dtype, false);
    TensorBase t_filt = s.per_channel ? TensorBase(filt_shape, filt_buf, filt_exps, filt_dtype, false)
                                      : TensorBase(filt_shape, filt_buf, 0, filt_dtype, false);
    TensorBase t_bias({oc}, bias_buf, 0, bias_dtype, true);
    t_bias.reset_bias_layout(s.quant, s.is_dw);
    TensorBase t_out_1c(out_shape, out_1c, base_shift, act_dtype, false);
    TensorBase t_out_mc(out_shape, out_mc, base_shift, act_dtype, false);

    base::Conv conv(s.activation, {s.pt, s.pb, s.pl, s.pr}, {s.dh, s.dw}, {s.sh, s.sw}, s.is_dw ? s.c : 1, s.quant);

    std::memset(out_1c, 0x5a, out_bytes);
    std::memset(out_mc, 0x3c, out_bytes);

    conv(&t_in, &t_filt, &t_bias, &t_out_1c, RUNTIME_MODE_SINGLE_CORE);
    conv(&t_in, &t_filt, &t_bias, &t_out_mc, RUNTIME_MODE_MULTI_CORE);

    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(out_ref, out_1c, out_bytes, s.name);
    TEST_ASSERT_EQUAL_MEMORY_MESSAGE(out_ref, out_mc, out_bytes, s.name);

    heap_caps_free(in_buf);
    heap_caps_free(filt_buf);
    heap_caps_free(bias_buf);
    heap_caps_free(out_1c);
    heap_caps_free(out_mc);
    heap_caps_free(out_ref);
}

} // namespace

TEST_CASE("Test dl base Conv: oversized padding empty windows", "[op][conv]")
{
    ESP_LOGI(TAG, "Test dl base Conv: oversized padding empty windows");
    static const ConvDualCase kCases[] = {
        // Depthwise Conv: pad == k (filter_h/w == 0) & pad > k (filter_h/w < 0), aligned & unaligned
        {"x09_dw_s8_pad3_align",
         QUANT_TYPE_SYMM_8BIT,
         false,
         true,
         false,
         Linear,
         4,
         4,
         16,
         16,
         3,
         3,
         3,
         3,
         3,
         3,
         1,
         1,
         1,
         1},
        {"x09_dw_s8_pad4_unalign",
         QUANT_TYPE_SYMM_8BIT,
         false,
         true,
         false,
         ReLU,
         3,
         3,
         11,
         11,
         3,
         3,
         4,
         4,
         4,
         4,
         1,
         1,
         1,
         1},
        {"x09_dw_s8_pad3_perch",
         QUANT_TYPE_SYMM_8BIT,
         false,
         true,
         true,
         Linear,
         4,
         4,
         16,
         16,
         3,
         3,
         3,
         3,
         3,
         3,
         1,
         1,
         1,
         1},
        {"x09_dw_s8_asym_tail",
         QUANT_TYPE_SYMM_8BIT,
         false,
         true,
         false,
         ReLU,
         4,
         4,
         13,
         13,
         3,
         3,
         0,
         4,
         0,
         3,
         1,
         1,
         1,
         1},
        {"x09_dw_s8_dil2_noncontig",
         QUANT_TYPE_SYMM_8BIT,
         false,
         true,
         false,
         Linear,
         1,
         1,
         16,
         16,
         3,
         3,
         4,
         4,
         4,
         4,
         1,
         1,
         2,
         2},
        {"x09_dw_s8_pad3_dualcore",
         QUANT_TYPE_SYMM_8BIT,
         false,
         true,
         false,
         Linear,
         8,
         8,
         64,
         64,
         3,
         3,
         3,
         3,
         3,
         3,
         1,
         1,
         1,
         1},
        {"x09_dw_s16_pad3_align",
         QUANT_TYPE_SYMM_16BIT,
         false,
         true,
         false,
         Linear,
         4,
         4,
         8,
         8,
         3,
         3,
         3,
         3,
         3,
         3,
         1,
         1,
         1,
         1},
        {"x09_dw_s16_pad4_unalign",
         QUANT_TYPE_SYMM_16BIT,
         false,
         true,
         false,
         ReLU,
         3,
         3,
         5,
         5,
         3,
         3,
         4,
         4,
         4,
         4,
         1,
         1,
         1,
         1},
        // Standard Conv (untiled small N forces dwconv_loop_pie_grid) across s8 / w8a16 / s16
        {"x09_cv_s8_pad3_untiled",
         QUANT_TYPE_SYMM_8BIT,
         false,
         false,
         false,
         Linear,
         4,
         4,
         16,
         16,
         3,
         3,
         3,
         3,
         3,
         3,
         1,
         1,
         1,
         1},
        {"x09_cv_s8_pad4_unalign",
         QUANT_TYPE_SYMM_8BIT,
         false,
         false,
         false,
         ReLU,
         3,
         3,
         7,
         9,
         3,
         3,
         4,
         4,
         4,
         4,
         1,
         1,
         1,
         1},
        {"x09_cv_w8a16_pad3",
         QUANT_TYPE_SYMM_W8A16,
         false,
         false,
         false,
         Linear,
         4,
         4,
         8,
         8,
         3,
         3,
         3,
         3,
         3,
         3,
         1,
         1,
         1,
         1},
        {"x09_cv_s16_pad3", QUANT_TYPE_SYMM_16BIT, false, false, false, ReLU, 4, 4, 8, 8, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1},
    };
    for (const auto &c : kCases) {
        verify_conv_oversized_pad_case(c);
    }
}
