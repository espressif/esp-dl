#include "dl_conv_loop_common.hpp"

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
#include "dl_conv_c.hpp"
#if CONFIG_IDF_TARGET_ESP32C3
#include "esp_memory_utils.h"
#endif

namespace dl {
namespace base {

static inline void conv_c_rect(
    ConvArgs &args, conv_c_mac_fn_t mac_body, int feat_bytes, void *input_ptr, void *output_ptr, int height, int width)
{
    const int in_sx_bytes = args.input_stride_x_offset * feat_bytes;
    const int in_sy_bytes = args.input_stride_y_offset * feat_bytes;
    const int out_x_bytes = args.output_x_offset * feat_bytes;
    const int out_y_bytes = args.output_y_offset * feat_bytes;
    args.filter_y_offset = 0;
    for (int output_y = 0; output_y < height; output_y++) {
        void *input_syx = input_ptr;
        void *output_yx = output_ptr;
        for (int output_x = 0; output_x < width; output_x++) {
            mac_body(output_yx, input_syx, args);
            input_syx = conv_byte_add(input_syx, in_sx_bytes);
            output_yx = conv_byte_add(output_yx, out_x_bytes);
        }
        input_ptr = conv_byte_add(input_ptr, in_sy_bytes);
        output_ptr = conv_byte_add(output_ptr, out_y_bytes);
    }
}

struct ConvCEmptyPixel {
    const ConvArgs &args;
    int feat_bytes;
    int out_x_bytes;
    void *first_out = nullptr;

    void emit(void *out)
    {
        const int N = args.output_channel;
        if (first_out) {
            memcpy(out, first_out, static_cast<size_t>(N) * static_cast<size_t>(feat_bytes));
            return;
        }
        first_out = out;
        if (feat_bytes == 1) {
            int8_t *dst = static_cast<int8_t *>(out);
            const ConvCRequant<int8_t, int32_t> rq(args);
            for (int oc = 0; oc < N; oc++) {
                dst[oc] = rq.apply(0, oc);
            }
        } else {
            int16_t *dst = static_cast<int16_t *>(out);
            const ConvCRequant<int16_t, DL_S16_BUFFER_TYPE> rq(args);
            for (int oc = 0; oc < N; oc++) {
                dst[oc] = rq.apply(0, oc);
            }
        }
    }

    void fill_row(void *output_yx)
    {
        for (int x = 0; x < args.output_width; ++x) {
            emit(output_yx);
            output_yx = conv_byte_add(output_yx, out_x_bytes);
        }
    }
};

struct ConvCGridBackend : ConvGridGeom {
    using KernelFn = conv_c_mac_fn_t;
    struct RowState {
        const void *filter;
        conv_c_mac_fn_t center_fn;
    };
    struct Empty {
        void *first_out = nullptr;
        static constexpr bool failed = false;
    };

    conv_c_mac_fn_t body_fn;
    conv_c_mac_fn_t border_fn;
    const void *filter_ptr;
    int filter_c_n_offset;
    int flt_col_bytes;
    int feat_bytes;

    inline ConvCGridBackend(const ConvArgs &a, conv_c_mac_fn_t body, conv_c_mac_fn_t border, int feat_b, int filt_b) :
        body_fn(body),
        border_fn(border),
        filter_ptr(a.filter_element),
        filter_c_n_offset(a.input_channel),
        flt_col_bytes(a.input_channel * filt_b),
        feat_bytes(feat_b)
    {
        ConvGridGeom::init(a, feat_b);
    }

    inline void emit_empty(const ConvArgs &args, Empty &empty, void *out) const
    {
        ConvCEmptyPixel e{args, feat_bytes, out_x_bytes, empty.first_out};
        e.emit(out);
        empty.first_out = e.first_out;
    }

    inline void fill_empty_row(const ConvArgs &args, Empty &empty, void *output_yx) const
    {
        ConvCEmptyPixel e{args, feat_bytes, out_x_bytes, empty.first_out};
        e.fill_row(output_yx);
        empty.first_out = e.first_out;
    }

    inline RowState set_row(ConvArgs &args, int fh, int skip_h, conv_c_mac_fn_t center_fn) const
    {
        args.filter_height = fh;
        args.filter_n_offset = (filter_w * (filter_h - fh)) * filter_c_n_offset;
        return {skip_h == 0 ? filter_ptr : conv_byte_add(filter_ptr, skip_h * filter_w * flt_col_bytes), center_fn};
    }

    inline void set_row_filter(ConvArgs &args, const RowState &row) const { args.filter_element = row.filter; }

    inline void set_col_offsets(ConvArgs &args, int fw, const RowState &) const
    {
        args.filter_width = fw;
        args.filter_y_offset = (filter_w - fw) * filter_c_n_offset;
    }

    inline void set_head_col(ConvArgs &args, int fw, int skip_w, const RowState &row) const
    {
        set_col_offsets(args, fw, row);
        args.filter_element = conv_byte_add(row.filter, skip_w * flt_col_bytes);
    }

    inline void call_border(const ConvArgs &args, void *out, void *in) const { border_fn(out, in, args); }

    inline void call_kernel(const ConvArgs &args, conv_c_mac_fn_t fn, void *out, void *in) const { fn(out, in, args); }
};

bool conv_crop_1x1_pad(ConvArgs &args)
{
    if (!conv_has_padding(args)) {
        return args.output_height > 0 && args.output_width > 0;
    }
    const int feat_bytes = conv_feature_bytes(args.quant_type);
    ConvRegions r = conv_regions(args);
    ConvCEmptyPixel empty{args, feat_bytes, args.output_x_offset * feat_bytes};
    conv_each_1x1_pad(args, r, feat_bytes, [&](void *out) { empty.emit(out); });
    conv_1x1_body_view(
        args, r, feat_bytes, &args.input_element, &args.output_element, &args.output_height, &args.output_width);
    args.padding_h_head = 0;
    args.padding_h_tail = 0;
    args.padding_w_head = 0;
    args.padding_w_tail = 0;
    return args.output_height > 0 && args.output_width > 0;
}

void conv_c_1x1_run(const ConvArgs &args, conv_px4_fn_t Px4Fn, conv_px1_fn_t Px1Fn)
{
    const int pixels = args.output_height * args.output_width;
    const int full = pixels & ~3;
    const int rem = pixels - full;
    const bool tail_px4 = (rem == 3);
    int16_t *xin = nullptr;
    if (full > 0 || tail_px4) {
        xin =
            static_cast<int16_t *>(conv_c_scratch_alloc(static_cast<size_t>(args.input_channel) * 4 * sizeof(int16_t)));
        if (!xin) {
            ESP_LOGW("conv2d", "conv 1x1 scratch allocation failed, using per-pixel path");
        }
    }
    if (xin) {
        for (int begin = 0; begin < full; begin += 4) {
            Px4Fn(args, begin, 4, xin);
        }
        if (tail_px4) {
            Px4Fn(args, full, 3, xin);
        }
    }
    for (int pixel = xin ? (tail_px4 ? pixels : full) : 0; pixel < pixels; pixel++) {
        Px1Fn(args, pixel);
    }
    if (xin) {
        heap_caps_free(xin);
    }
}

void conv_loop_c_rect(void *args_ptr, conv_c_mac_fn_t mac_body)
{
    ConvArgs &args = *static_cast<ConvArgs *>(args_ptr);
    if (!mac_body) {
        ESP_LOGE("conv2d", "unbound Conv C kernel");
        return;
    }
    const int feat_bytes = conv_feature_bytes(args.quant_type);
    conv_c_rect(
        args, mac_body, feat_bytes, args.input_element, args.output_element, args.output_height, args.output_width);
}

// Output channels per tile, or 0 when tiling cannot help. Without tiling every group of 4 pixels streams all the
// weights, so weights in flash that exceed the cache are fetched again for each group.
static inline int conv_c_1x1_tile_channels(const ConvArgs &args)
{
#if CONFIG_IDF_TARGET_ESP32C3
    constexpr int filter_bytes = 16 * 1024 / 2; // half of the cache, which also holds the code
    constexpr int lanes = 12;                   // common multiple of the 2, 3 and 4 channel steps of the kernels
    const int bytes_per_out = args.input_channel * conv_filter_bytes(args.quant_type);
    if (args.output_height * args.output_width <= 4 || bytes_per_out <= 0 ||
        args.output_channel * bytes_per_out < 2 * filter_bytes || esp_ptr_internal(args.filter_element)) {
        return 0;
    }
    return std::max(filter_bytes / bytes_per_out / lanes, 1) * lanes;
#else
    return 0;
#endif
}

void conv_loop_c_1x1(void *args_ptr, conv_px4_fn_t Px4Fn, conv_px1_fn_t Px1Fn)
{
    ConvArgs &args = *static_cast<ConvArgs *>(args_ptr);
    if (!conv_crop_1x1_pad(args)) {
        return;
    }
    const int channel_tile = conv_c_1x1_tile_channels(args);
    if (channel_tile > 0) {
        const int feat_bytes = conv_feature_bytes(args.quant_type);
        const int filt_bytes = conv_filter_bytes(args.quant_type);
        const int bias_bytes = (feat_bytes == 1) ? sizeof(int32_t) : sizeof(int64_t);
        const bool per_channel = args.mac_shift == INT_MIN && args.mac_shift_ptr;
        ConvArgs tile = args;
        for (int channel = 0; channel < args.output_channel; channel += channel_tile) {
            tile.output_channel = std::min<int>(channel_tile, args.output_channel - channel);
            tile.filter_element = conv_ptr_add(args.filter_element, channel * args.input_channel, filt_bytes);
            tile.output_element = conv_ptr_add(args.output_element, channel, feat_bytes);
            if (args.bias_element) {
                tile.bias_element = conv_ptr_add(args.bias_element, channel, bias_bytes);
            }
            if (per_channel) {
                tile.mac_shift_ptr = conv_ptr_add(args.mac_shift_ptr, channel, sizeof(int16_t)); // always int16 here
            }
            conv_c_1x1_run(tile, Px4Fn, Px1Fn);
        }
        return;
    }
    conv_c_1x1_run(args, Px4Fn, Px1Fn);
}

void conv_loop_c_grid(void *args_ptr, conv_c_mac_fn_t mac_body, conv_c_mac_fn_t mac_border)
{
    ConvArgs &args = *static_cast<ConvArgs *>(args_ptr);
    if (!mac_body || !mac_border) {
        ESP_LOGE("conv2d", "unbound Conv C grid kernel");
        return;
    }
    const int feat_bytes = conv_feature_bytes(args.quant_type);
    const int filt_bytes = conv_filter_bytes(args.quant_type);
    const ConvCGridBackend be(args, mac_body, mac_border, feat_bytes, filt_bytes);
    conv_grid_run(args, be);
}

void dwconv_loop_c_4ch_s8(void *args_ptr)
{
    ConvArgs &args = *static_cast<ConvArgs *>(args_ptr);
    if (conv_is_1x1(args) && !conv_crop_1x1_pad(args)) {
        return;
    }
    depthwise_conv2d_4ch_s8(args);
}

void dwconv_loop_c_4ch_s16(void *args_ptr)
{
    ConvArgs &args = *static_cast<ConvArgs *>(args_ptr);
    if (conv_is_1x1(args) && !conv_crop_1x1_pad(args)) {
        return;
    }
    depthwise_conv2d_4ch_s16(args);
}

} // namespace base
} // namespace dl

#endif
