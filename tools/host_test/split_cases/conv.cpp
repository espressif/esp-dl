// SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
// SPDX-License-Identifier: MIT

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "dl_base_conv.hpp"
#include "dl_conv_kernel.hpp"

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
#include "dl_conv_c.cpp"
#include "dl_conv_loop_c.cpp"
#endif

static dl::base::ConvArgs g_captured_pair[2];
static int g_dual_core_calls = 0;

namespace dl {
namespace base {
dual_core_task_t conv_select_kernel(const ConvArgs &)
{
    return nullptr;
}
void forward_dual_core(dual_core_task_t, void *a0, void *a1)
{
    g_captured_pair[0] = *static_cast<const ConvArgs *>(a0);
    g_captured_pair[1] = *static_cast<const ConvArgs *>(a1);
    ++g_dual_core_calls;
}
} // namespace base
} // namespace dl

#include "dl_base_conv.cpp"

using namespace dl;
using namespace dl::base;

// Standard C++ derived accessor to reach protected Conv::Impl without macro UB.
struct ConvTestAccessor : dl::base::Conv {
    using dl::base::Conv::Impl;
};
using ConvImpl = ConvTestAccessor::Impl;

static void dummy_task(void *)
{
}

static int capture_split(const ConvArgs &orig, ConvArgs pair[2], runtime_mode_t mode)
{
    g_dual_core_calls = 0;
    ConvArgs copy = orig;
    const bool dispatched = ConvImpl::try_dispatch_dual_core(&dummy_task, copy, mode);
    if (!dispatched) {
        assert(g_dual_core_calls == 0);
        assert(std::memcmp(&copy, &orig, sizeof(orig)) == 0);
        pair[0] = orig;
        return 1;
    }
    assert(g_dual_core_calls == 1);
    pair[0] = g_captured_pair[0];
    pair[1] = g_captured_pair[1];
    return 2;
}

static ConvArgs make_args(quant_type_t q,
                          bool dw,
                          int ih,
                          int iw,
                          int c,
                          int n,
                          int kh,
                          int kw,
                          int pt,
                          int pb,
                          int pl,
                          int pr,
                          int sh,
                          int sw,
                          int dh,
                          int dw_dil)
{
    ConvArgs a = {};
    const int eff_kh = dh * (kh - 1) + 1;
    const int eff_kw = dw_dil * (kw - 1) + 1;
    a.quant_type = q;
    a.is_depthwise = dw;
    a.input_height = ih;
    a.input_width = iw;
    a.input_channel = c;
    a.output_channel = dw ? c : n;
    a.filter_height = kh;
    a.filter_width = kw;
    a.padding_h_head = pt;
    a.padding_h_tail = pb;
    a.padding_w_head = pl;
    a.padding_w_tail = pr;
    a.stride_y = sh;
    a.stride_x = sw;
    a.dilation_h = dh;
    a.dilation_w = dw_dil;
    a.output_height = (ih + pt + pb - eff_kh) / sh + 1;
    a.output_width = (iw + pl + pr - eff_kw) / sw + 1;
    a.input_y_offset = iw * c;
    a.input_stride_y_offset = iw * c * sh;
    a.input_stride_x_offset = c * sw;
    a.output_y_offset = a.output_width * a.output_channel;
    a.output_x_offset = a.output_channel;
    a.input_element = reinterpret_cast<void *>(uintptr_t(0x10000000u));
    a.output_element = reinterpret_cast<void *>(uintptr_t(0x20000000u));
    return a;
}

static void check_invariants(const ConvArgs &orig, runtime_mode_t mode, int expect_tasks, int expect_axis)
{
    // expect_axis: 0 = don't care / single core, 1 = H-split, 2 = W-split
    ConvArgs pair[2] = {};
    const int n = capture_split(orig, pair, mode);
    if (n != expect_tasks) {
        std::fprintf(stderr,
                     "FAIL split count: got=%d expect=%d mode=%d dw=%d q=%d oh=%d ow=%d c=%d oc=%d k=%dx%d\n",
                     n,
                     expect_tasks,
                     int(mode),
                     int(orig.is_depthwise),
                     int(orig.quant_type),
                     orig.output_height,
                     orig.output_width,
                     orig.input_channel,
                     orig.output_channel,
                     orig.filter_height,
                     orig.filter_width);
        std::abort();
    }
    if (n == 1) {
        return;
    }

    const int b = conv_feature_bytes(orig.quant_type);
    const ConvArgs &t0 = pair[0];
    const ConvArgs &t1 = pair[1];
    const bool is_h = (t0.output_height + t1.output_height == orig.output_height &&
                       t0.output_width == orig.output_width && t1.output_width == orig.output_width);
    const bool is_w = (t0.output_width + t1.output_width == orig.output_width &&
                       t0.output_height == orig.output_height && t1.output_height == orig.output_height);
    assert(is_h != is_w);
    if (expect_axis == 1 && !is_h) {
        std::fprintf(
            stderr, "FAIL expected H-split, got W-split (oh=%d ow=%d)\n", orig.output_height, orig.output_width);
        std::abort();
    }
    if (expect_axis == 2 && !is_w) {
        std::fprintf(
            stderr, "FAIL expected W-split, got H-split (oh=%d ow=%d)\n", orig.output_height, orig.output_width);
        std::abort();
    }

    // Precomputed full-width row strides must stay unchanged.
    assert(t0.input_y_offset == orig.input_y_offset && t1.input_y_offset == orig.input_y_offset);
    assert(t0.output_y_offset == orig.output_y_offset && t1.output_y_offset == orig.output_y_offset);
    assert(t0.input_stride_y_offset == orig.input_stride_y_offset &&
           t1.input_stride_y_offset == orig.input_stride_y_offset);
    assert(t0.input_height >= 0 && t1.input_height >= 0);
    assert(t0.input_width >= 0 && t1.input_width >= 0);
    assert(t0.padding_h_head >= 0 && t0.padding_h_tail >= 0 && t1.padding_h_head >= 0 && t1.padding_h_tail >= 0);
    assert(t0.padding_w_head >= 0 && t0.padding_w_tail >= 0 && t1.padding_w_head >= 0 && t1.padding_w_tail >= 0);

    // Input pointers must never underflow before the original buffer base.
    assert(reinterpret_cast<uintptr_t>(t0.input_element) >= reinterpret_cast<uintptr_t>(orig.input_element));
    assert(reinterpret_cast<uintptr_t>(t1.input_element) >= reinterpret_cast<uintptr_t>(orig.input_element));

    // Unpadded Conv must remain strictly unpadded in both halves (matching pre-selected rect kernel).
    if (orig.padding_h_head == 0 && orig.padding_h_tail == 0 && orig.padding_w_head == 0 && orig.padding_w_tail == 0) {
        assert(t0.padding_h_head == 0 && t0.padding_h_tail == 0 && t0.padding_w_head == 0 && t0.padding_w_tail == 0);
        assert(t1.padding_h_head == 0 && t1.padding_h_tail == 0 && t1.padding_w_head == 0 && t1.padding_w_tail == 0);
    }

    const int eff_kh = orig.dilation_h * (orig.filter_height - 1) + 1;
    const int eff_kw = orig.dilation_w * (orig.filter_width - 1) + 1;
    if (is_h) {
        assert(t0.output_height >= 1 && t1.output_height >= 1);
        assert(t0.output_element == orig.output_element);
        assert(t1.output_element == conv_ptr_add(orig.output_element, t0.output_height * orig.output_y_offset, b));
        // Every output row y in each slice must map to the exact same source row in orig
        // (or both must fall completely outside [0, orig.input_height) for an empty slice).
        auto verify_slice_h = [&](const ConvArgs &s, int y_off) {
            const ptrdiff_t in_row_shift =
                (reinterpret_cast<const char *>(s.input_element) - reinterpret_cast<const char *>(orig.input_element)) /
                (ptrdiff_t(orig.input_y_offset) * b);
            assert(in_row_shift >= 0 && in_row_shift + s.input_height <= orig.input_height);
            assert(s.input_height + s.padding_h_head + s.padding_h_tail == (s.output_height - 1) * s.stride_y + eff_kh);
            if (s.input_height == 0) {
                assert(s.padding_h_head == 0);
                assert(s.padding_h_tail == (s.output_height - 1) * s.stride_y + eff_kh);
                for (int y = 0; y < s.output_height; ++y) {
                    const int orig_first = (y_off + y) * orig.stride_y - orig.padding_h_head;
                    assert(orig_first >= orig.input_height || orig_first + eff_kh <= 0);
                }
            } else {
                for (int y = 0; y < s.output_height; ++y) {
                    const int orig_first = (y_off + y) * orig.stride_y - orig.padding_h_head;
                    const int slice_first = int(in_row_shift) + y * s.stride_y - s.padding_h_head;
                    assert(orig_first == slice_first);
                }
            }
        };
        verify_slice_h(t0, 0);
        verify_slice_h(t1, t0.output_height);
    } else {
        assert(t0.output_width >= 2 && t1.output_width >= 2);
        assert(t0.output_element == orig.output_element);
        assert(t1.output_element == conv_ptr_add(orig.output_element, t0.output_width * orig.output_x_offset, b));
        auto verify_slice_w = [&](const ConvArgs &s, int x_off) {
            const ptrdiff_t in_col_shift =
                (reinterpret_cast<const char *>(s.input_element) - reinterpret_cast<const char *>(orig.input_element)) /
                (ptrdiff_t(orig.input_channel) * b);
            assert(in_col_shift >= 0 && in_col_shift + s.input_width <= orig.input_width);
            assert(s.input_width + s.padding_w_head + s.padding_w_tail == (s.output_width - 1) * s.stride_x + eff_kw);
            if (s.input_width == 0) {
                assert(s.padding_w_head == 0);
                assert(s.padding_w_tail == (s.output_width - 1) * s.stride_x + eff_kw);
                for (int x = 0; x < s.output_width; ++x) {
                    const int orig_first = (x_off + x) * orig.stride_x - orig.padding_w_head;
                    assert(orig_first >= orig.input_width || orig_first + eff_kw <= 0);
                }
            } else {
                for (int x = 0; x < s.output_width; ++x) {
                    const int orig_first = (x_off + x) * orig.stride_x - orig.padding_w_head;
                    const int slice_first = int(in_col_shift) + x * s.stride_x - s.padding_w_head;
                    assert(orig_first == slice_first);
                }
            }
        };
        verify_slice_w(t0, 0);
        verify_slice_w(t1, t0.output_width);
    }
}

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
static void run_c_conv(ConvArgs &a)
{
    const bool is_1x1 = (a.filter_height == 1 && a.filter_width == 1);
    const bool is_3x3 = (a.filter_height == 3 && a.filter_width == 3);
    const bool has_pad = conv_has_padding(a);
    if (!a.is_depthwise) {
        if (is_1x1) {
            if (a.quant_type == QUANT_TYPE_SYMM_8BIT) {
                conv_loop_c_1x1(&a, dl_c_s8_conv2d_1x1_px4, dl_c_s8_conv2d_1x1_px1);
            } else if (a.quant_type == QUANT_TYPE_SYMM_W8A16) {
                conv_loop_c_1x1(&a, dl_c_w8a16_conv2d_1x1_px4, dl_c_w8a16_conv2d_1x1_px1);
            } else {
                conv_loop_c_1x1(&a, dl_c_s16_conv2d_1x1_px4, dl_c_s16_conv2d_1x1_px1);
            }
        } else {
            conv_c_mac_fn_t body = nullptr;
            conv_c_mac_fn_t border = nullptr;
            if (a.quant_type == QUANT_TYPE_SYMM_8BIT) {
                body = reinterpret_cast<conv_c_mac_fn_t>(is_3x3 ? dl_c_s8_conv2d_33cn : dl_c_s8_conv2d_hwcn);
                border = reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_conv2d_hwcn);
            } else if (a.quant_type == QUANT_TYPE_SYMM_W8A16) {
                body = reinterpret_cast<conv_c_mac_fn_t>(is_3x3 ? dl_c_w8a16_conv2d_33cn : dl_c_w8a16_conv2d_hwcn);
                border = reinterpret_cast<conv_c_mac_fn_t>(dl_c_w8a16_conv2d_hwcn);
            } else {
                body = reinterpret_cast<conv_c_mac_fn_t>(is_3x3 ? dl_c_s16_conv2d_33cn : dl_c_s16_conv2d_hwcn);
                border = reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_conv2d_hwcn);
            }
            if (has_pad) {
                conv_loop_c_grid(&a, body, border);
            } else {
                conv_loop_c_rect(&a, body);
            }
        }
    } else {
        if (is_1x1 || !has_pad) {
            if (a.quant_type == QUANT_TYPE_SYMM_8BIT) {
                dwconv_loop_c_4ch_s8(&a);
            } else {
                dwconv_loop_c_4ch_s16(&a);
            }
        } else {
            conv_c_mac_fn_t body = nullptr;
            conv_c_mac_fn_t border = nullptr;
            if (a.quant_type == QUANT_TYPE_SYMM_8BIT) {
                body = reinterpret_cast<conv_c_mac_fn_t>(is_3x3 ? dl_c_s8_depthwise_conv2d_33c1
                                                                : dl_c_s8_depthwise_conv2d_hwc1);
                border = reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_depthwise_conv2d_hwc1);
            } else {
                body = reinterpret_cast<conv_c_mac_fn_t>(is_3x3 ? dl_c_s16_depthwise_conv2d_33c1
                                                                : dl_c_s16_depthwise_conv2d_hwc1);
                border = reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_depthwise_conv2d_hwc1);
            }
            conv_loop_c_grid(&a, body, border);
        }
    }
}

struct SplitNumericCase {
    quant_type_t q;
    bool dw;
    int ih, iw, c, n;
    int kh, kw;
    int pt, pb, pl, pr;
    int sh, sw, dh, dw_dil;
    bool with_bias;
    bool relu;
    bool per_channel;
};

static void check_numeric_parity(const SplitNumericCase &tc)
{
    const int act_bytes = conv_feature_bytes(tc.q);
    const int filt_bytes = conv_filter_bytes(tc.q);
    const int oc = tc.dw ? tc.c : tc.n;
    const int filter_in_c = tc.dw ? tc.c : tc.c;

    ConvArgs base = make_args(tc.q,
                              tc.dw,
                              tc.ih,
                              tc.iw,
                              tc.c,
                              tc.n,
                              tc.kh,
                              tc.kw,
                              tc.pt,
                              tc.pb,
                              tc.pl,
                              tc.pr,
                              tc.sh,
                              tc.sw,
                              tc.dh,
                              tc.dw_dil);
    assert(base.output_height > 0 && base.output_width > 0);
    assert(conv_macs(base) >= conv_dual_core_minimum_macs(base));

    base.c.input_dilation_y_offset = base.input_width * base.input_channel * base.dilation_h;
    base.c.input_dilation_x_offset = base.input_channel * base.dilation_w;
    base.c.filter_y_offset_c = base.filter_width * filter_in_c;
    base.c.filter_n_offset_c = base.c.filter_y_offset_c * base.filter_height;
    base.filter_c = filter_in_c;
    base.activation_type = tc.relu ? ReLU : Linear;

    const size_t in_elems = size_t(tc.ih) * tc.iw * tc.c;
    const size_t out_elems = size_t(base.output_height) * base.output_width * oc;
    const size_t filt_elems = tc.dw ? (size_t(tc.kh) * tc.kw * tc.c) : (size_t(oc) * tc.kh * tc.kw * tc.c);

    std::vector<uint8_t> in_buf(in_elems * act_bytes);
    std::vector<uint8_t> filt_buf(filt_elems * filt_bytes);
    std::vector<int32_t> bias32(oc);
    std::vector<int64_t> bias64(oc);
    std::vector<int16_t> pc_shift(oc);
    std::vector<uint8_t> out_ref(out_elems * act_bytes, 0xA5);
    std::vector<uint8_t> out_split(out_elems * act_bytes, 0x5A);

    uint32_t seed = 0x12345678u ^ uint32_t(tc.ih * 31 + tc.iw * 17 + tc.pt * 7 + tc.pb * 13 + tc.pl * 3 + tc.pr * 5);
    auto next_u32 = [&]() -> uint32_t {
        seed = seed * 1664525u + 1013904223u;
        return seed;
    };
    if (act_bytes == 1) {
        auto *p = reinterpret_cast<int8_t *>(in_buf.data());
        for (size_t i = 0; i < in_elems; ++i) {
            p[i] = static_cast<int8_t>(int(next_u32() % 61u) - 30);
        }
    } else {
        auto *p = reinterpret_cast<int16_t *>(in_buf.data());
        for (size_t i = 0; i < in_elems; ++i) {
            p[i] = static_cast<int16_t>(int(next_u32() % 401u) - 200);
        }
    }
    if (filt_bytes == 1) {
        auto *p = reinterpret_cast<int8_t *>(filt_buf.data());
        for (size_t i = 0; i < filt_elems; ++i) {
            p[i] = static_cast<int8_t>(int(next_u32() % 29u) - 14);
        }
    } else {
        auto *p = reinterpret_cast<int16_t *>(filt_buf.data());
        for (size_t i = 0; i < filt_elems; ++i) {
            p[i] = static_cast<int16_t>(int(next_u32() % 201u) - 100);
        }
    }
    for (int i = 0; i < oc; ++i) {
        bias32[i] = static_cast<int32_t>(int(next_u32() % 801u) - 400);
        bias64[i] = static_cast<int64_t>(int(next_u32() % 8001u) - 4000);
        pc_shift[i] = static_cast<int16_t>(4 + int(i % 4));
    }

    base.input_element = in_buf.data();
    base.filter_element = filt_buf.data();
    if (tc.with_bias) {
        base.bias_element =
            (act_bytes == 1) ? static_cast<const void *>(bias32.data()) : static_cast<const void *>(bias64.data());
    }
    if (tc.per_channel) {
        base.mac_shift = INT_MIN;
        base.mac_shift_ptr = pc_shift.data();
    } else {
        base.mac_shift = 5;
        base.mac_shift_ptr = nullptr;
    }

    // 1. Single-core reference
    ConvArgs single = base;
    single.output_element = out_ref.data();
    run_c_conv(single);

    // 2. Dual-core split execution (exact same pre-selected kernel family)
    ConvArgs split_src = base;
    split_src.output_element = out_split.data();
    ConvArgs pair[2] = {};
    const int n_tasks = capture_split(split_src, pair, RUNTIME_MODE_AUTO);
    assert(n_tasks == 2);
    // Verify both halves run cleanly under ASan/UBSan and match single-core output byte-for-byte.
    // Note: keep original has_pad decision (matching Conv::operator() pre-selecting fn before try_dispatch_dual_core).
    const bool orig_has_pad = conv_has_padding(base);
    auto run_preselected = [&](ConvArgs &slice) {
        const bool is_1x1 = (slice.filter_height == 1 && slice.filter_width == 1);
        const bool is_3x3 = (slice.filter_height == 3 && slice.filter_width == 3);
        if (!slice.is_depthwise) {
            if (is_1x1) {
                run_c_conv(slice);
            } else {
                conv_c_mac_fn_t body = nullptr;
                conv_c_mac_fn_t border = nullptr;
                if (slice.quant_type == QUANT_TYPE_SYMM_8BIT) {
                    body = reinterpret_cast<conv_c_mac_fn_t>(is_3x3 ? dl_c_s8_conv2d_33cn : dl_c_s8_conv2d_hwcn);
                    border = reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_conv2d_hwcn);
                } else if (slice.quant_type == QUANT_TYPE_SYMM_W8A16) {
                    body = reinterpret_cast<conv_c_mac_fn_t>(is_3x3 ? dl_c_w8a16_conv2d_33cn : dl_c_w8a16_conv2d_hwcn);
                    border = reinterpret_cast<conv_c_mac_fn_t>(dl_c_w8a16_conv2d_hwcn);
                } else {
                    body = reinterpret_cast<conv_c_mac_fn_t>(is_3x3 ? dl_c_s16_conv2d_33cn : dl_c_s16_conv2d_hwcn);
                    border = reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_conv2d_hwcn);
                }
                if (orig_has_pad) {
                    conv_loop_c_grid(&slice, body, border);
                } else {
                    conv_loop_c_rect(&slice, body);
                }
            }
        } else {
            if (is_1x1 || !orig_has_pad) {
                if (slice.quant_type == QUANT_TYPE_SYMM_8BIT) {
                    dwconv_loop_c_4ch_s8(&slice);
                } else {
                    dwconv_loop_c_4ch_s16(&slice);
                }
            } else {
                conv_c_mac_fn_t body = nullptr;
                conv_c_mac_fn_t border = nullptr;
                if (slice.quant_type == QUANT_TYPE_SYMM_8BIT) {
                    body = reinterpret_cast<conv_c_mac_fn_t>(is_3x3 ? dl_c_s8_depthwise_conv2d_33c1
                                                                    : dl_c_s8_depthwise_conv2d_hwc1);
                    border = reinterpret_cast<conv_c_mac_fn_t>(dl_c_s8_depthwise_conv2d_hwc1);
                } else {
                    body = reinterpret_cast<conv_c_mac_fn_t>(is_3x3 ? dl_c_s16_depthwise_conv2d_33c1
                                                                    : dl_c_s16_depthwise_conv2d_hwc1);
                    border = reinterpret_cast<conv_c_mac_fn_t>(dl_c_s16_depthwise_conv2d_hwc1);
                }
                conv_loop_c_grid(&slice, body, border);
            }
        }
    };
    run_preselected(pair[0]);
    run_preselected(pair[1]);

    if (std::memcmp(out_ref.data(), out_split.data(), out_ref.size()) != 0) {
        std::fprintf(stderr,
                     "FAIL numeric parity: q=%d dw=%d in=%dx%dx%d oc=%d k=%dx%d pad=[%d,%d,%d,%d] s=%dx%d d=%dx%d\n",
                     int(tc.q),
                     int(tc.dw),
                     tc.ih,
                     tc.iw,
                     tc.c,
                     oc,
                     tc.kh,
                     tc.kw,
                     tc.pt,
                     tc.pb,
                     tc.pl,
                     tc.pr,
                     tc.sh,
                     tc.sw,
                     tc.dh,
                     tc.dw_dil);
        std::abort();
    }
}
#endif

static void test_check_and_fill_args()
{
    alignas(16) int8_t in8[1 * 4 * 4 * 16] = {};
    alignas(16) int8_t out8[1 * 4 * 4 * 8] = {};
    alignas(16) int8_t filt8[3 * 3 * 16 * 8] = {};
    alignas(16) int32_t bias32[8] = {};
    alignas(16) int16_t in16[1 * 4 * 4 * 16] = {};
    alignas(16) int16_t out16[1 * 4 * 4 * 8] = {};
    alignas(16) int16_t filt16[3 * 3 * 16 * 8] = {};
    alignas(16) int64_t bias64[8] = {};

    TensorBase in_2d_s8{{1, 4, 4, 16}, {false, true, -6}, DATA_TYPE_INT8, in8};
    TensorBase filt_2d_s8{{3, 3, 16, 8}, {false, true, -7}, DATA_TYPE_INT8, filt8};
    TensorBase bias_s32{{8}, {false, true, -13}, DATA_TYPE_INT32, bias32};
    TensorBase out_2d_s8{{1, 4, 4, 8}, {false, true, -5}, DATA_TYPE_INT8, out8};

    Conv conv2d(ReLU, {1, 1, 1, 1}, {1, 1}, {1, 1}, 1);
    quant_type_t qt = QUANT_TYPE_NONE;

    // 1) check_args rejection paths
    assert(!ConvImpl::check_args(conv2d, nullptr, &filt_2d_s8, &bias_s32, &out_2d_s8, &qt));
    assert(!ConvImpl::check_args(conv2d, &in_2d_s8, nullptr, &bias_s32, &out_2d_s8, &qt));
    assert(!ConvImpl::check_args(conv2d, &in_2d_s8, &filt_2d_s8, &bias_s32, nullptr, &qt));

    Conv bad_act(PReLU, {1, 1, 1, 1}, {1, 1}, {1, 1}, 1);
    assert(!ConvImpl::check_args(bad_act, &in_2d_s8, &filt_2d_s8, &bias_s32, &out_2d_s8, &qt));

    TensorBase bad_dt = out_2d_s8;
    bad_dt.dtype = DATA_TYPE_FLOAT;
    assert(!ConvImpl::check_args(conv2d, &in_2d_s8, &filt_2d_s8, &bias_s32, &bad_dt, &qt));

    TensorBase bad_bias = bias_s32;
    bad_bias.dtype = DATA_TYPE_INT64;
    assert(!ConvImpl::check_args(conv2d, &in_2d_s8, &filt_2d_s8, &bad_bias, &out_2d_s8, &qt));

    Conv bad_2d_params(Linear, {1, 1}, {1, 1}, {1, 1}, 1);
    assert(!ConvImpl::check_args(bad_2d_params, &in_2d_s8, &filt_2d_s8, nullptr, &out_2d_s8, &qt));

    TensorBase bad_rank = in_2d_s8;
    bad_rank.shape = {1, 16};
    assert(!ConvImpl::check_args(conv2d, &bad_rank, &filt_2d_s8, nullptr, &out_2d_s8, &qt));

    Conv bad_group(Linear, {1, 1, 1, 1}, {1, 1}, {1, 1}, 4);
    assert(!ConvImpl::check_args(bad_group, &in_2d_s8, &filt_2d_s8, nullptr, &out_2d_s8, &qt));

    TensorBase in_1d_s8{{1, 4, 16}, {false, true, -6}, DATA_TYPE_INT8, in8};
    TensorBase filt_1d_s8{{3, 16, 8}, {false, true, -7}, DATA_TYPE_INT8, filt8};
    TensorBase out_1d_s8{{1, 4, 8}, {false, true, -5}, DATA_TYPE_INT8, out8};
    Conv bad_1d_params(Linear, {1}, {1}, {1}, 1);
    assert(!ConvImpl::check_args(bad_1d_params, &in_1d_s8, &filt_1d_s8, nullptr, &out_1d_s8, &qt));

#if CONFIG_PIE_V1_BOOST
    TensorBase pc_filt = filt_2d_s8;
    pc_filt.exponent.per_ch = true;
    assert(!ConvImpl::check_args(conv2d, &in_2d_s8, &pc_filt, nullptr, &out_2d_s8, &qt));

    TensorBase neg_shift_out = out_2d_s8;
    neg_shift_out.exponent.val = -20; // -20 - (-7) - (-6) = -7 < 0
    assert(!ConvImpl::check_args(conv2d, &in_2d_s8, &filt_2d_s8, nullptr, &neg_shift_out, &qt));
#endif

    // 2) 0xFF stack-poisoned fill_args across 2D std, 2D dw, 1D std (W8A16), and 1D dw (s16)
    auto verify_poisoned = [](const Conv &op,
                              TensorBase *in,
                              TensorBase *filt,
                              TensorBase *bias,
                              TensorBase *out,
                              quant_type_t expect_qt,
                              bool expect_dw,
                              bool expect_pc) {
        quant_type_t got_qt = QUANT_TYPE_NONE;
        assert(ConvImpl::check_args(op, in, filt, bias, out, &got_qt));
        assert(got_qt == expect_qt);

        ConvImpl::MacShiftOwner owner;
        ConvArgs args;
        std::memset(&args, 0xFF, sizeof(args));
        assert(ConvImpl::fill_args(op, args, owner, got_qt, in, filt, bias, out));

        assert(args.input_element == in->get_element_ptr());
        assert(args.output_element == out->get_element_ptr());
        assert(args.filter_element == filt->get_element_ptr());
        assert(args.bias_element == (bias ? bias->get_element_ptr() : nullptr));
        assert(args.is_depthwise == expect_dw);
        assert(args.quant_type == expect_qt);
        assert(args.activation_type == op.activation());
        assert(args.filter_n_offset == 0);
        assert(args.filter_y_offset_unaligned == 0);
        assert(args.filter_n_offset_unaligned == 0);
        if (expect_pc) {
            assert(args.mac_shift == INT_MIN);
            assert(args.mac_shift_ptr != nullptr && args.mac_shift_ptr == owner.ptr);
        } else {
            assert(args.mac_shift_ptr == nullptr);
            assert(args.mac_shift == out->exponent - filt->exponent - in->exponent);
        }
#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
        run_c_conv(args);
#endif
    };

    // 2D standard s8 (with bias, per-tensor)
    verify_poisoned(conv2d, &in_2d_s8, &filt_2d_s8, &bias_s32, &out_2d_s8, QUANT_TYPE_SYMM_8BIT, false, false);

    // 2D depthwise s8 (no bias, HWC1 filter layout)
    TensorBase dw_in_s8{{1, 4, 4, 8}, {false, true, -6}, DATA_TYPE_INT8, in8};
    TensorBase dw_filt_s8{{3, 3, 8, 1}, {false, true, -7}, DATA_TYPE_INT8, filt8};
    TensorBase dw_out_s8{{1, 4, 4, 8}, {false, true, -5}, DATA_TYPE_INT8, out8};
    Conv dw2d(Linear, {1, 1, 1, 1}, {1, 1}, {1, 1}, 8);
    verify_poisoned(dw2d, &dw_in_s8, &dw_filt_s8, nullptr, &dw_out_s8, QUANT_TYPE_SYMM_8BIT, true, false);

    // 1D standard W8A16 (with INT64 bias)
    TensorBase in_1d_s16{{1, 4, 16}, {false, true, -8}, DATA_TYPE_INT16, in16};
    TensorBase out_1d_s16{{1, 4, 8}, {false, true, -7}, DATA_TYPE_INT16, out16};
    TensorBase bias_s64{{8}, {false, true, -15}, DATA_TYPE_INT64, bias64};
    Conv conv1d(ReLU, {1, 1}, {1}, {1}, 1);
    verify_poisoned(conv1d, &in_1d_s16, &filt_1d_s8, &bias_s64, &out_1d_s16, QUANT_TYPE_SYMM_W8A16, false, false);

    // 1D depthwise s16 (no bias, WC1 filter layout)
    TensorBase dw_in_1d_s16{{1, 4, 8}, {false, true, -8}, DATA_TYPE_INT16, in16};
    TensorBase dw_filt_1d_s16{{3, 8, 1}, {false, true, -8}, DATA_TYPE_INT16, filt16};
    TensorBase dw_out_1d_s16{{1, 4, 8}, {false, true, -8}, DATA_TYPE_INT16, out16};
    Conv dw1d(Linear, {1, 1}, {1}, {1}, 8);
    verify_poisoned(dw1d, &dw_in_1d_s16, &dw_filt_1d_s16, nullptr, &dw_out_1d_s16, QUANT_TYPE_SYMM_16BIT, true, false);

#if !CONFIG_PIE_V1_BOOST
    // 2D standard s16 per-channel exponent
    TensorBase in_2d_s16{{1, 4, 4, 16}, {false, true, -8}, DATA_TYPE_INT16, in16};
    TensorBase filt_2d_s16_pc{{3, 3, 16, 8}, {true, true, -8}, DATA_TYPE_INT16, filt16};
    TensorBase out_2d_s16{{1, 4, 4, 8}, {false, true, -8}, DATA_TYPE_INT16, out16};
    verify_poisoned(conv2d, &in_2d_s16, &filt_2d_s16_pc, nullptr, &out_2d_s16, QUANT_TYPE_SYMM_16BIT, false, true);
#endif
}

int main()
{
    test_check_and_fill_args();

    int checked = 0;

    // 1. Exact threshold boundary tests (thresh - 1 -> 1 task; thresh -> 2 tasks)
    auto test_threshold = [&](quant_type_t q, bool dw, int kh, int kw, int64_t thresh) {
        // Use H=1, W=w, C=c, N=n so macs = w * c * (dw ? 1 : n) * kh * kw
        const int64_t unit = int64_t(kh) * kw;
        const int w = 64;
        if (dw) {
            const int c_below = int((thresh - 1) / (w * unit));
            if (c_below >= 1) {
                ConvArgs a = make_args(q, true, kh, w + kw - 1, c_below, c_below, kh, kw, 0, 0, 0, 0, 1, 1, 1, 1);
                check_invariants(a, RUNTIME_MODE_AUTO, 1, 0);
                check_invariants(a, RUNTIME_MODE_MULTI_CORE, 2, 2);
                checked += 2;
            }
            const int c_at = int((thresh + w * unit - 1) / (w * unit));
            ConvArgs b = make_args(q, true, kh, w + kw - 1, c_at, c_at, kh, kw, 0, 0, 0, 0, 1, 1, 1, 1);
            check_invariants(b, RUNTIME_MODE_SINGLE_CORE, 1, 0);
            check_invariants(b, RUNTIME_MODE_AUTO, 2, 2);
            check_invariants(b, RUNTIME_MODE_MULTI_CORE, 2, 2);
            checked += 3;
        } else {
            const int c = 32;
            const int n_below = int((thresh - 1) / (w * c * unit));
            if (n_below >= 1) {
                ConvArgs a = make_args(q, false, kh, w + kw - 1, c, n_below, kh, kw, 0, 0, 0, 0, 1, 1, 1, 1);
                check_invariants(a, RUNTIME_MODE_AUTO, 1, 0);
                check_invariants(a, RUNTIME_MODE_MULTI_CORE, 2, 2);
                checked += 2;
            }
            const int n_at = int((thresh + w * c * unit - 1) / (w * c * unit));
            ConvArgs b = make_args(q, false, kh, w + kw - 1, c, n_at, kh, kw, 0, 0, 0, 0, 1, 1, 1, 1);
            check_invariants(b, RUNTIME_MODE_SINGLE_CORE, 1, 0);
            check_invariants(b, RUNTIME_MODE_AUTO, 2, 2);
            check_invariants(b, RUNTIME_MODE_MULTI_CORE, 2, 2);
            checked += 3;
        }
    };

#if CONFIG_PIE_V2_BOOST
    test_threshold(QUANT_TYPE_SYMM_8BIT, false, 1, 1, 256 * 1024);
    test_threshold(QUANT_TYPE_SYMM_W8A16, false, 1, 1, 64 * 1024);
    test_threshold(QUANT_TYPE_SYMM_16BIT, false, 1, 1, 96 * 1024);
    test_threshold(QUANT_TYPE_SYMM_8BIT, true, 1, 1, 40 * 1024);
    test_threshold(QUANT_TYPE_SYMM_16BIT, true, 1, 1, 24 * 1024);
#elif CONFIG_PIE_V1_BOOST
    test_threshold(QUANT_TYPE_SYMM_8BIT, false, 1, 1, 512 * 1024);
    test_threshold(QUANT_TYPE_SYMM_W8A16, false, 1, 1, 96 * 1024);
    test_threshold(QUANT_TYPE_SYMM_16BIT, false, 1, 1, 192 * 1024);
    test_threshold(QUANT_TYPE_SYMM_8BIT, true, 1, 1, 48 * 1024);
    test_threshold(QUANT_TYPE_SYMM_16BIT, true, 1, 1, 24 * 1024);
#else
    test_threshold(QUANT_TYPE_SYMM_8BIT, false, 1, 1, 32 * 1024);
    test_threshold(QUANT_TYPE_SYMM_8BIT, false, 3, 3, 8 * 1024);
    test_threshold(QUANT_TYPE_SYMM_W8A16, false, 1, 1, 32 * 1024);
    test_threshold(QUANT_TYPE_SYMM_16BIT, false, 3, 3, 8 * 1024);
    test_threshold(QUANT_TYPE_SYMM_8BIT, true, 1, 1, 4 * 1024);
    test_threshold(QUANT_TYPE_SYMM_16BIT, true, 3, 3, 4 * 1024);
#endif

    // 2. Geometry guards: W<4 with H=1 and H<4 with W=1 must stay single-core.
    check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 1, 3, 512, 512, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1),
                     RUNTIME_MODE_MULTI_CORE,
                     1,
                     0);
    check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 3, 1, 512, 512, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1),
                     RUNTIME_MODE_MULTI_CORE,
                     1,
                     0);
    check_invariants(
        make_args(QUANT_TYPE_SYMM_8BIT, false, 4, 1, 512, 512, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1), RUNTIME_MODE_AUTO, 2, 1);
    check_invariants(
        make_args(QUANT_TYPE_SYMM_8BIT, false, 1, 4, 512, 512, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1), RUNTIME_MODE_AUTO, 2, 2);
    checked += 4;

    // 3. H vs W axis preference: even H prefers H-split; odd small H (3,5,7,9) with wide even W prefers W-split.
    for (int oh : {2, 4, 6, 8, 12, 16}) {
        ConvArgs a = make_args(QUANT_TYPE_SYMM_8BIT, false, oh, 64, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1);
        check_invariants(a, RUNTIME_MODE_AUTO, 2, 1);
        checked++;
    }
    for (int oh : {3, 5, 7, 9}) {
        ConvArgs a = make_args(QUANT_TYPE_SYMM_8BIT, false, oh, 64, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1);
        check_invariants(a, RUNTIME_MODE_AUTO, 2, 2);
        checked++;
    }
    for (int oh : {11, 13, 15}) {
        // Check exact formula consistency across odd heights.
        ConvArgs a = make_args(QUANT_TYPE_SYMM_8BIT, false, oh, 64, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1);
        const int64_t hb = (oh + 1) / 2;
        const int expect_axis = (20 * hb * 64 > 21 * 32 * oh) ? 2 : 1;
        check_invariants(a, RUNTIME_MODE_AUTO, 2, expect_axis);
        checked++;
    }

    // 4. Matrix of asymmetric pads, strides, dilations, unpadded, 1x1 padded, and extreme all-pad clamp safety.
    const int pads[][4] = {
        {0, 0, 0, 0},
        {1, 0, 0, 0},
        {0, 1, 0, 0},
        {0, 0, 1, 0},
        {0, 0, 0, 1},
        {1, 2, 2, 1},
        {2, 2, 2, 2},
        {0, 0, 6, 0}, // extreme left padding
        {0, 6, 0, 0}, // extreme bottom padding
    };
    for (const auto &p : pads) {
        for (int s : {1, 2}) {
            for (int d : {1, 2}) {
                for (bool dw : {false, true}) {
                    const int c = dw ? 256 : 64;
                    const int n = dw ? 256 : 64;
                    // H-split candidate (oh even/large)
                    ConvArgs ah =
                        make_args(QUANT_TYPE_SYMM_8BIT, dw, 16, 16, c, n, 3, 3, p[0], p[1], p[2], p[3], s, s, d, d);
                    if (ah.output_height >= 2 && ah.output_width >= 2 &&
                        conv_macs(ah) >= conv_dual_core_minimum_macs(ah)) {
                        check_invariants(ah, RUNTIME_MODE_AUTO, 2, 0);
                        checked++;
                    }
                    // W-split candidate (oh=1)
                    ConvArgs aw = make_args(QUANT_TYPE_SYMM_8BIT, dw, 1, 128, c, n, 1, 3, 0, 0, p[2], p[3], 1, s, 1, d);
                    if (aw.output_width >= 4 && conv_macs(aw) >= conv_dual_core_minimum_macs(aw)) {
                        check_invariants(aw, RUNTIME_MODE_AUTO, 2, 2);
                        checked++;
                    }
                }
            }
        }
    }

    // 5. Large stride collapsing output_height to 1 must switch cleanly to W-split (never empty H slice).
    ConvArgs big_s = make_args(QUANT_TYPE_SYMM_8BIT, false, 15, 64, 64, 64, 3, 3, 1, 1, 1, 1, 20, 1, 1, 1);
    assert(big_s.output_height == 1);
    check_invariants(big_s, RUNTIME_MODE_AUTO, 2, 2);
    checked++;

    // 6. Oversized padding where one split half falls completely outside input (regression for B-06).
    {
        // H-split bottom/top oversized pad (3x3, 1x1, 5x5, stride 1/2, dilation 1/2, std & dw)
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 2, 32, 64, 64, 3, 3, 0, 8, 0, 0, 1, 1, 1, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         1);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 2, 32, 64, 64, 3, 3, 8, 0, 0, 0, 1, 1, 1, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         1);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 2, 32, 64, 64, 3, 3, 0, 14, 0, 0, 2, 1, 2, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         1);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 2, 32, 64, 64, 3, 3, 14, 0, 0, 0, 2, 1, 2, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         1);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 1, 32, 128, 128, 1, 1, 0, 3, 0, 0, 1, 1, 1, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         1);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 1, 32, 128, 128, 1, 1, 3, 0, 0, 0, 1, 1, 1, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         1);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, true, 2, 32, 256, 256, 3, 3, 0, 8, 0, 0, 1, 1, 1, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         1);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, true, 2, 32, 256, 256, 3, 3, 8, 0, 0, 0, 1, 1, 1, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         1);
        // W-split right/left oversized pad (3x3, 1x1, stride 2, dilation 2, std & dw)
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 1, 2, 256, 256, 1, 3, 0, 0, 0, 8, 1, 1, 1, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         2);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 1, 2, 256, 256, 1, 3, 0, 0, 8, 0, 1, 1, 1, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         2);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 3, 2, 128, 128, 3, 3, 1, 1, 0, 10, 1, 1, 1, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         2);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 3, 2, 128, 128, 3, 3, 1, 1, 10, 0, 1, 1, 1, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         2);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 1, 1, 512, 512, 1, 1, 0, 0, 0, 5, 1, 1, 1, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         2);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, false, 1, 1, 512, 512, 1, 1, 0, 0, 5, 0, 1, 1, 1, 1),
                         RUNTIME_MODE_AUTO,
                         2,
                         2);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, true, 1, 2, 4096, 4096, 1, 3, 0, 0, 0, 12, 1, 2, 1, 2),
                         RUNTIME_MODE_AUTO,
                         2,
                         2);
        check_invariants(make_args(QUANT_TYPE_SYMM_8BIT, true, 1, 2, 4096, 4096, 1, 3, 0, 0, 12, 0, 1, 2, 1, 2),
                         RUNTIME_MODE_AUTO,
                         2,
                         2);
        checked += 16;
    }

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
    // 7. End-to-end C kernel byte-exact parity (single-core vs dual-core split) under ASan/UBSan.
    int numeric_checked = 0;
    const SplitNumericCase numeric_cases[] = {
        // Exact B-06 reproducers (height bottom/top pad, width right/left pad, 1x1 bottom/top/right/left pad)
        {QUANT_TYPE_SYMM_8BIT, false, 2, 32, 16, 16, 3, 3, 0, 8, 0, 0, 1, 1, 1, 1, true, false, false},
        {QUANT_TYPE_SYMM_8BIT, false, 2, 32, 16, 16, 3, 3, 8, 0, 0, 0, 1, 1, 1, 1, true, true, false},
        {QUANT_TYPE_SYMM_8BIT, false, 2, 32, 16, 16, 3, 3, 0, 6, 0, 0, 1, 1, 1, 1, true, false, true},
        {QUANT_TYPE_SYMM_8BIT, false, 2, 32, 16, 16, 3, 3, 6, 0, 0, 0, 1, 1, 1, 1, false, false, false},
        {QUANT_TYPE_SYMM_8BIT, false, 2, 2, 16, 16, 3, 3, 1, 1, 0, 8, 1, 1, 1, 1, true, false, false},
        {QUANT_TYPE_SYMM_8BIT, false, 2, 2, 16, 16, 3, 3, 1, 1, 8, 0, 1, 1, 1, 1, true, true, false},
        {QUANT_TYPE_SYMM_8BIT, false, 1, 16, 32, 32, 1, 1, 0, 3, 0, 0, 1, 1, 1, 1, true, false, false},
        {QUANT_TYPE_SYMM_8BIT, false, 1, 16, 32, 32, 1, 1, 3, 0, 0, 0, 1, 1, 1, 1, true, true, false},
        {QUANT_TYPE_SYMM_8BIT, false, 1, 1, 64, 64, 1, 1, 0, 0, 0, 7, 1, 1, 1, 1, true, false, false},
        {QUANT_TYPE_SYMM_8BIT, false, 1, 1, 64, 64, 1, 1, 0, 0, 7, 0, 1, 1, 1, 1, true, true, false},
        // Oversized padding with stride > 1, dilation > 1, 5x5, s16 & w8a16 & depthwise
        {QUANT_TYPE_SYMM_16BIT, false, 2, 16, 12, 12, 3, 3, 0, 14, 1, 1, 2, 1, 2, 1, true, false, false},
        {QUANT_TYPE_SYMM_16BIT, false, 2, 16, 12, 12, 3, 3, 14, 0, 1, 1, 2, 1, 2, 1, true, true, true},
        {QUANT_TYPE_SYMM_W8A16, false, 2, 16, 12, 12, 5, 5, 0, 14, 2, 2, 1, 1, 1, 1, true, false, false},
        {QUANT_TYPE_SYMM_W8A16, false, 2, 16, 12, 12, 5, 5, 14, 0, 2, 2, 1, 1, 1, 1, true, true, false},
        {QUANT_TYPE_SYMM_8BIT, true, 2, 16, 48, 48, 3, 3, 0, 8, 1, 1, 1, 1, 1, 1, true, false, false},
        {QUANT_TYPE_SYMM_8BIT, true, 2, 16, 48, 48, 3, 3, 8, 0, 1, 1, 1, 1, 1, 1, true, true, true},
        {QUANT_TYPE_SYMM_16BIT, true, 1, 2, 160, 160, 1, 3, 0, 0, 0, 10, 1, 1, 1, 1, true, false, false},
        {QUANT_TYPE_SYMM_16BIT, true, 1, 2, 160, 160, 1, 3, 0, 0, 10, 0, 1, 1, 1, 1, true, true, false},
        {QUANT_TYPE_SYMM_8BIT, true, 1, 8, 96, 96, 1, 1, 0, 5, 0, 0, 1, 1, 1, 1, true, false, false},
        {QUANT_TYPE_SYMM_16BIT, true, 1, 8, 96, 96, 1, 1, 5, 0, 0, 0, 1, 1, 1, 1, true, true, false},
        // Standard unpadded & padded (H-split and W-split) across S8 / S16 / W8A16 / DW
        {QUANT_TYPE_SYMM_8BIT, false, 8, 16, 17, 19, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, true, true, true},
        {QUANT_TYPE_SYMM_8BIT, false, 5, 24, 15, 17, 3, 3, 0, 0, 0, 0, 1, 1, 1, 1, true, false, false},
        {QUANT_TYPE_SYMM_16BIT, false, 6, 12, 13, 15, 3, 3, 1, 2, 2, 1, 2, 2, 2, 2, true, false, false},
        {QUANT_TYPE_SYMM_W8A16, false, 6, 12, 21, 23, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, true, true, true},
        {QUANT_TYPE_SYMM_8BIT, true, 8, 12, 35, 35, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, true, false, false},
        {QUANT_TYPE_SYMM_16BIT, true, 8, 12, 35, 35, 3, 3, 0, 0, 0, 0, 1, 1, 1, 1, true, true, true},
    };
    for (const auto &tc : numeric_cases) {
        check_numeric_parity(tc);
        numeric_checked++;
    }
    std::printf("OK: %d try_dispatch_dual_core invariant + %d C-kernel byte-exact parity checks passed\n",
                checked,
                numeric_checked);
#else
    std::printf("OK: %d try_dispatch_dual_core invariant checks passed\n", checked);
#endif
    return 0;
}
