#pragma once

#include "dl_conv_loop.hpp"
#include "dl_tool.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>

namespace dl {
namespace base {

struct ConvRegions {
    int n_h_head;
    int n_h_body;
    int n_h_tail;
    int n_w_head;
    int n_w_body;
    int n_w_tail;
};

static inline int conv_full_window_end(int input_size, int padding_head, int dilation, int filter_size, int stride)
{
    const int reach = input_size + padding_head - dilation * (filter_size - 1) - 1;
    return reach < 0 ? 0 : reach / stride + 1;
}

static inline ConvRegions conv_regions(const ConvArgs &args)
{
    ConvRegions r;
    const int oh = std::max(0, args.output_height);
    const int ow = std::max(0, args.output_width);

    r.n_h_head = std::clamp((args.padding_h_head + args.stride_y - 1) / args.stride_y, 0, oh);
    r.n_w_head = std::clamp((args.padding_w_head + args.stride_x - 1) / args.stride_x, 0, ow);

    r.n_h_body =
        std::clamp(conv_full_window_end(
                       args.input_height, args.padding_h_head, args.dilation_h, args.filter_height, args.stride_y) -
                       r.n_h_head,
                   0,
                   oh - r.n_h_head);
    r.n_w_body = std::clamp(
        conv_full_window_end(args.input_width, args.padding_w_head, args.dilation_w, args.filter_width, args.stride_x) -
            r.n_w_head,
        0,
        ow - r.n_w_head);

    r.n_h_tail = oh - r.n_h_head - r.n_h_body;
    r.n_w_tail = ow - r.n_w_head - r.n_w_body;
    return r;
}

static inline void *conv_byte_add(void *p, int bytes)
{
    return static_cast<uint8_t *>(p) + bytes;
}

static inline const void *conv_byte_add(const void *p, int bytes)
{
    return static_cast<const uint8_t *>(p) + bytes;
}

struct ConvTaps {
    int input;
    int skip;
    int size;
};

// Single source of truth for 1D dilated/padded window clipping across head, body, and tail regions.
static inline ConvTaps conv_taps(int out, int stride, int pad, int dilation, int kernel, int input_size)
{
    const int start = out * stride - pad;
    if (start >= 0 && start + dilation * (kernel - 1) < input_size) {
        return {start, 0, kernel};
    }
    ConvTaps t;
    t.skip = start < 0 ? (dilation - 1 - start) / dilation : 0;
    const int end = start < input_size ? std::min(kernel, (input_size - start + dilation - 1) / dilation) : 0;
    t.size = std::max(0, end - t.skip);
    t.input = start + t.skip * dilation;
    return t;
}

struct ConvHeadCol {
    int16_t fw;
    int16_t skip_w;
};

static constexpr int kConvGridMaxCachedCols = 32;

struct ConvGridColCache {
    ConvHeadCol head[kConvGridMaxCachedCols];
    int16_t tail[kConvGridMaxCachedCols];
    bool head_cached;
    bool tail_cached;

    inline void init(const ConvArgs &args, const ConvRegions &r, int filter_w)
    {
        head_cached = (filter_w <= INT16_MAX && r.n_w_head <= kConvGridMaxCachedCols);
        if (head_cached) {
            for (int x = 0; x < r.n_w_head; ++x) {
                const ConvTaps tx =
                    conv_taps(x, args.stride_x, args.padding_w_head, args.dilation_w, filter_w, args.input_width);
                head[x] = {static_cast<int16_t>(tx.size), static_cast<int16_t>(tx.skip)};
            }
        }
        tail_cached = (filter_w <= INT16_MAX && r.n_w_tail <= kConvGridMaxCachedCols);
        if (tail_cached) {
            const int tail_start = r.n_w_head + r.n_w_body;
            for (int x = 0; x < r.n_w_tail; ++x) {
                const ConvTaps tx = conv_taps(
                    tail_start + x, args.stride_x, args.padding_w_head, args.dilation_w, filter_w, args.input_width);
                tail[x] = static_cast<int16_t>(tx.size);
            }
        }
    }
};

struct ConvGridGeom {
    ConvRegions r;
    ConvGridColCache cols;
    int filter_h;
    int filter_w;
    int out_x_bytes;
    int out_y_bytes;
    int in_y_bytes;
    int in_sy_bytes;
    int in_sx_bytes;
    int in_ch_bytes;
    int stride_x_ch_bytes;
    int dil_x_bytes;
    int body_in_x_bytes;

    inline void init(const ConvArgs &args, int feat_bytes)
    {
        r = conv_regions(args);
        filter_h = args.filter_height;
        filter_w = args.filter_width;
        cols.init(args, r, filter_w);
        out_x_bytes = args.output_x_offset * feat_bytes;
        out_y_bytes = args.output_y_offset * feat_bytes;
        in_y_bytes = args.input_y_offset * feat_bytes;
        in_sy_bytes = args.input_stride_y_offset * feat_bytes;
        in_sx_bytes = args.input_stride_x_offset * feat_bytes;
        in_ch_bytes = args.input_channel * feat_bytes;
        stride_x_ch_bytes = args.stride_x * in_ch_bytes;
        dil_x_bytes = args.dilation_w * in_ch_bytes;
        body_in_x_bytes = (args.stride_x * r.n_w_head - args.padding_w_head) * in_ch_bytes;
    }
};

template <typename Backend>
static void conv_grid_row(ConvArgs &args,
                          const Backend &be,
                          typename Backend::Empty &empty,
                          const typename Backend::RowState &row,
                          void *output_yx,
                          void *input_y_real)
{
    int x_in_bytes = -args.padding_w_head * be.in_ch_bytes;
    for (int output_x = 0; output_x < be.r.n_w_head; ++output_x, x_in_bytes += be.stride_x_ch_bytes) {
        int fw;
        int skip_w;
        if (be.cols.head_cached) {
            fw = be.cols.head[output_x].fw;
            skip_w = be.cols.head[output_x].skip_w;
        } else {
            const ConvTaps tx =
                conv_taps(output_x, args.stride_x, args.padding_w_head, args.dilation_w, be.filter_w, args.input_width);
            fw = tx.size;
            skip_w = tx.skip;
        }

        if (fw <= 0) {
            be.emit_empty(args, empty, output_yx);
            if (empty.failed) {
                return;
            }
            output_yx = conv_byte_add(output_yx, be.out_x_bytes);
            continue;
        }

        void *input_x_real = conv_byte_add(input_y_real, x_in_bytes + skip_w * be.dil_x_bytes);
        be.set_head_col(args, fw, skip_w, row);
        be.call_border(args, output_yx, input_x_real);
        output_yx = conv_byte_add(output_yx, be.out_x_bytes);
    }

    void *input_x_real = conv_byte_add(input_y_real, be.body_in_x_bytes);
    be.set_row_filter(args, row);
    if (be.r.n_w_body > 0) {
        be.set_col_offsets(args, be.filter_w, row);
        const auto center_fn = row.center_fn;
        for (int output_x = 0; output_x < be.r.n_w_body; ++output_x) {
            be.call_kernel(args, center_fn, output_yx, input_x_real);
            output_yx = conv_byte_add(output_yx, be.out_x_bytes);
            input_x_real = conv_byte_add(input_x_real, be.in_sx_bytes);
        }
    }

    if (be.r.n_w_tail > 0) {
        const int tail_start = be.r.n_w_head + be.r.n_w_body;
        for (int output_x = 0; output_x < be.r.n_w_tail; ++output_x) {
            const int fw = be.cols.tail_cached ? be.cols.tail[output_x]
                                               : conv_taps(tail_start + output_x,
                                                           args.stride_x,
                                                           args.padding_w_head,
                                                           args.dilation_w,
                                                           be.filter_w,
                                                           args.input_width)
                                                     .size;
            if (fw <= 0) {
                be.emit_empty(args, empty, output_yx);
                if (empty.failed) {
                    return;
                }
                output_yx = conv_byte_add(output_yx, be.out_x_bytes);
                input_x_real = conv_byte_add(input_x_real, be.in_sx_bytes);
                continue;
            }
            be.set_col_offsets(args, fw, row);
            be.call_border(args, output_yx, input_x_real);
            output_yx = conv_byte_add(output_yx, be.out_x_bytes);
            input_x_real = conv_byte_add(input_x_real, be.in_sx_bytes);
        }
    }
}

template <typename Backend>
static void conv_grid_run(ConvArgs &args, const Backend &be)
{
    typename Backend::Empty empty{};
    void *input_ptr = args.input_element;
    void *output_ptr = args.output_element;

    for (int output_y = 0; output_y < be.r.n_h_head; ++output_y) {
        void *output_yx = conv_byte_add(output_ptr, output_y * be.out_y_bytes);
        const ConvTaps ty =
            conv_taps(output_y, args.stride_y, args.padding_h_head, args.dilation_h, be.filter_h, args.input_height);
        if (ty.size <= 0) {
            be.fill_empty_row(args, empty, output_yx);
            if (empty.failed) {
                return;
            }
            continue;
        }
        void *input_y_real = conv_byte_add(input_ptr, ty.input * be.in_y_bytes);
        const auto row = be.set_row(args, ty.size, ty.skip, be.border_fn);
        conv_grid_row(args, be, empty, row, output_yx, input_y_real);
        if (empty.failed) {
            return;
        }
    }

    const auto full_row = be.set_row(args, be.filter_h, 0, be.body_fn);
    void *input_y_real =
        conv_byte_add(input_ptr, (args.stride_y * be.r.n_h_head - args.padding_h_head) * be.in_y_bytes);
    for (int output_y = 0; output_y < be.r.n_h_body; ++output_y) {
        void *output_yx = conv_byte_add(output_ptr, (be.r.n_h_head + output_y) * be.out_y_bytes);
        conv_grid_row(args, be, empty, full_row, output_yx, input_y_real);
        if (empty.failed) {
            return;
        }
        input_y_real = conv_byte_add(input_y_real, be.in_sy_bytes);
    }

    const int tail_y_start = be.r.n_h_head + be.r.n_h_body;
    for (int output_y = 0; output_y < be.r.n_h_tail; ++output_y) {
        void *output_yx = conv_byte_add(output_ptr, (tail_y_start + output_y) * be.out_y_bytes);
        const ConvTaps ty = conv_taps(tail_y_start + output_y,
                                      args.stride_y,
                                      args.padding_h_head,
                                      args.dilation_h,
                                      be.filter_h,
                                      args.input_height);
        if (ty.size <= 0) {
            be.fill_empty_row(args, empty, output_yx);
            if (empty.failed) {
                return;
            }
            input_y_real = conv_byte_add(input_y_real, be.in_sy_bytes);
            continue;
        }
        const auto row = be.set_row(args, ty.size, 0, be.border_fn);
        conv_grid_row(args, be, empty, row, output_yx, input_y_real);
        if (empty.failed) {
            return;
        }
        input_y_real = conv_byte_add(input_y_real, be.in_sy_bytes);
    }
}

template <typename Fn>
static inline void conv_each_1x1_pad(const ConvArgs &args, const ConvRegions &r, int feat_bytes, Fn &&fn)
{
    const int out_y_bytes = args.output_y_offset * feat_bytes;
    const int out_x_bytes = args.output_x_offset * feat_bytes;
    for (int y = 0; y < args.output_height; ++y) {
        const bool full_row = y < r.n_h_head || y >= r.n_h_head + r.n_h_body;
        void *out = conv_byte_add(args.output_element, y * out_y_bytes);
        for (int x = 0; x < args.output_width; ++x) {
            if (full_row || x < r.n_w_head || x >= r.n_w_head + r.n_w_body) {
                fn(out);
            }
            out = conv_byte_add(out, out_x_bytes);
        }
    }
}

static inline void conv_1x1_body_view(
    const ConvArgs &args, const ConvRegions &r, int feat_bytes, void **input, void **output, int *height, int *width)
{
    *height = r.n_h_body;
    *width = r.n_w_body;
    if (r.n_h_body <= 0 || r.n_w_body <= 0) {
        return;
    }
    const int in_y0 = r.n_h_head * args.stride_y - args.padding_h_head;
    const int in_x0 = r.n_w_head * args.stride_x - args.padding_w_head;
    *input = conv_ptr_add(args.input_element, in_y0 * args.input_y_offset + in_x0 * args.input_channel, feat_bytes);
    *output = conv_ptr_add(
        args.output_element, r.n_h_head * args.output_y_offset + r.n_w_head * args.output_x_offset, feat_bytes);
}

static inline bool conv_is_1x1(const ConvArgs &args)
{
    return args.filter_height == 1 && args.filter_width == 1;
}

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
static inline void *conv_c_scratch_alloc(size_t bytes)
{
    void *p = heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    return p ? p : heap_caps_malloc(bytes, MALLOC_CAP_DEFAULT);
}

bool conv_crop_1x1_pad(ConvArgs &args);
void conv_c_1x1_run(const ConvArgs &args, conv_px4_fn_t Px4Fn, conv_px1_fn_t Px1Fn);
#endif

} // namespace base
} // namespace dl
