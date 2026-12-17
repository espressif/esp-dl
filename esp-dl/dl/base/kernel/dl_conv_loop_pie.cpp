#include "dl_conv_loop_common.hpp"

#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST

namespace dl {
namespace base {

static inline void *conv_pie_alloc_zeros(int input_channel, int feat_bytes, const char *ctx_msg)
{
    void *zeros = tool::calloc_aligned(
        tool::get_aligned_size(static_cast<size_t>(input_channel) * static_cast<size_t>(feat_bytes)) + 16,
        1,
        MALLOC_CAP_DEFAULT);
    if (!zeros) {
        (void)ctx_msg;
        ESP_LOGE("conv2d", "%s", ctx_msg);
    }
    return zeros;
}

static inline int conv_pie_tile_channels(const ConvArgs &args, int feat_bytes, int filt_bytes)
{
#if CONFIG_IDF_TARGET_ESP32S3
    const int filter_bytes = (feat_bytes == 1 || (conv_is_1x1(args) && args.output_height * args.output_width <= 8))
        ? (CONFIG_ESP32S3_DATA_CACHE_SIZE / 2)
        : (CONFIG_ESP32S3_DATA_CACHE_SIZE / 4);
    constexpr int filter_bytes_limit = CONFIG_ESP32S3_DATA_CACHE_SIZE;
    constexpr bool round_nearest = true;
#elif CONFIG_IDF_TARGET_ESP32S31
    const int filter_bytes = (feat_bytes == 1) ? (CONFIG_CACHE_L1_DCACHE_SIZE / 2) : (CONFIG_CACHE_L1_DCACHE_SIZE / 4);
    constexpr int filter_bytes_limit = CONFIG_CACHE_L1_DCACHE_SIZE;
    constexpr bool round_nearest = true;
#else
    constexpr int filter_bytes = 32768; // 32 * 1024;
    constexpr bool round_nearest = false;
#ifdef CONFIG_CACHE_L2_CACHE_SIZE
    constexpr int filter_bytes_limit = CONFIG_CACHE_L2_CACHE_SIZE / 8 * 7;
#else
    constexpr int filter_bytes_limit = 229376; // 224 * 1024;
#endif
#endif
    const int lanes = 16 / feat_bytes;
    const int filter_per_out = args.filter_height * args.filter_width * args.filter_c;
    if (filter_per_out <= 0) {
        return 0;
    }
    auto align_tile = [&](int budget) {
        return (budget / filt_bytes / filter_per_out + (round_nearest ? lanes / 2 : 0)) / lanes * lanes;
    };
    int channel_tile = align_tile(filter_bytes);
    if (channel_tile < lanes && filter_bytes_limit > filter_bytes && align_tile(filter_bytes_limit) >= lanes) {
        channel_tile = lanes;
    }
    if (channel_tile >= lanes && args.output_channel > channel_tile && args.output_channel < 2 * channel_tile &&
        (args.conv.n_div_x & 1) == 0) {
        channel_tile = (args.output_channel / 2) / lanes * lanes;
    }
    return channel_tile;
}

static inline bool conv_can_tile_pie(const ConvArgs &args, int feat_bytes, int filt_bytes)
{
    const int pixels = args.output_height * args.output_width;
    if (pixels < 2) {
        return false;
    }
#if CONFIG_IDF_TARGET_ESP32S3
    if (args.mac_shift < 0) {
        return false;
    }
#endif
    const int lanes = 16 / feat_bytes;
    const int channel_tile = conv_pie_tile_channels(args, feat_bytes, filt_bytes);
    return channel_tile >= lanes && args.output_channel >= 2 * channel_tile;
}

static inline void conv_pie_rect(
    ConvArgs &args, conv_pie_fn_t body, int feat_bytes, void *input_ptr, void *output_ptr, int height, int width)
{
    const int in_sx_bytes = args.input_stride_x_offset * feat_bytes;
    const int in_sy_bytes = args.input_stride_y_offset * feat_bytes;
    const int out_x_bytes = args.output_x_offset * feat_bytes;
    const int out_y_bytes = args.output_y_offset * feat_bytes;
    for (int output_y = 0; output_y < height; output_y++) {
        void *input_syx = input_ptr;
        void *output_yx = output_ptr;
        for (int output_x = 0; output_x < width; output_x++) {
            body(output_yx, input_syx, &args);
            input_syx = conv_byte_add(input_syx, in_sx_bytes);
            output_yx = conv_byte_add(output_yx, out_x_bytes);
        }
        input_ptr = conv_byte_add(input_ptr, in_sy_bytes);
        output_ptr = conv_byte_add(output_ptr, out_y_bytes);
    }
}

static inline bool conv_crop_1x1_pad_pie(ConvArgs &args, conv_pie_fn_t body, int feat_bytes)
{
    if (!conv_has_padding(args)) {
        return args.output_height > 0 && args.output_width > 0;
    }
    ConvRegions r = conv_regions(args);
    void *first_out = nullptr;
    bool alloc_failed = false;
    const size_t row_bytes = static_cast<size_t>(args.output_channel) * static_cast<size_t>(feat_bytes);
    conv_each_1x1_pad(args, r, feat_bytes, [&](void *out) {
        if (alloc_failed) {
            return;
        }
        if (!first_out) {
            void *zeros = conv_pie_alloc_zeros(args.input_channel, feat_bytes, "1x1 pad zero buffer allocation failed");
            if (!zeros) {
                alloc_failed = true;
                return;
            }
            first_out = out;
            body(out, zeros, &args);
            heap_caps_free(zeros);
        } else {
            memcpy(out, first_out, row_bytes);
        }
    });
    if (alloc_failed) {
        return false;
    }
    conv_1x1_body_view(
        args, r, feat_bytes, &args.input_element, &args.output_element, &args.output_height, &args.output_width);
    args.padding_h_head = 0;
    args.padding_h_tail = 0;
    args.padding_w_head = 0;
    args.padding_w_tail = 0;
    return args.output_height > 0 && args.output_width > 0;
}

struct ConvPieTileMeta {
    int feat_bytes;
    int filt_bytes;
    int lanes;
    int width;
    int pixels;
    int filter_h;
    int filter_w;
    int filter_per_out;
    int channel_tile;
    int aligned_channels;
    int group_tap;
    int group_tap_bytes;
    int remainder_tap_bytes;
    int bias_bytes;
    bool per_channel;
    int dilation_x_step;

    inline ConvPieTileMeta(const ConvArgs &args, int feat_b, int filt_b) :
        feat_bytes(feat_b),
        filt_bytes(filt_b),
        lanes(16 / feat_b),
        width(args.output_width),
        pixels(args.output_height * args.output_width),
        filter_h(args.filter_height),
        filter_w(args.filter_width),
        filter_per_out(args.filter_height * args.filter_width * args.filter_c),
        channel_tile(conv_pie_tile_channels(args, feat_b, filt_b)),
        aligned_channels(args.conv.n_div_x * (16 / feat_b)),
        group_tap(args.filter_c * (16 / feat_b)),
        group_tap_bytes(args.filter_c * (16 / feat_b) * filt_b),
        remainder_tap_bytes(args.filter_c * filt_b),
        bias_bytes((feat_b == 1) ? static_cast<int>(sizeof(int32_t)) : static_cast<int>(sizeof(int64_t))),
        per_channel(args.mac_shift == INT_MIN && args.mac_shift_ptr),
        dilation_x_step(args.dilation_w * args.input_channel)
    {
    }

    inline const void *prepare_channel(ConvArgs &tile, const ConvArgs &args, int channel) const
    {
        const int groups = std::min(channel_tile, aligned_channels - channel) / lanes;
        const bool last = channel + groups * lanes == aligned_channels;
        tile.conv.n_div_x = groups;
        tile.conv.n_remainder = last ? args.conv.n_remainder : 0;
        tile.output_channel = groups * lanes + tile.conv.n_remainder;
        if (args.bias_element) {
            tile.bias_element = conv_ptr_add(args.bias_element, channel, bias_bytes);
        }
        if (per_channel) {
            tile.mac_shift_ptr = conv_ptr_add(args.mac_shift_ptr, channel, feat_bytes);
        }
        return conv_ptr_add(args.filter_element, channel * filter_per_out, filt_bytes);
    }

    inline void set_window(
        ConvArgs &tile, const ConvArgs &args, const void *filter, const ConvTaps &ty, const ConvTaps &tx) const
    {
        tile.filter_height = ty.size;
        tile.filter_width = tx.size;
        tile.filter_y_offset = (filter_w - tx.size) * group_tap_bytes;
        tile.filter_n_offset = filter_w * (filter_h - ty.size) * group_tap_bytes;
        tile.filter_y_offset_unaligned = (filter_w - tx.size) * remainder_tap_bytes;
        tile.filter_n_offset_unaligned = filter_w * (filter_h - ty.size) * remainder_tap_bytes;
        tile.conv.dilation_y_offset =
            (args.dilation_y_offset_stable - args.input_channel - (tx.size - 1) * dilation_x_step) * feat_bytes;
        const int skip = ty.skip * filter_w + tx.skip;
        tile.filter_element = conv_ptr_add(filter, skip * group_tap, filt_bytes);
        tile.filter_element_unaligned = conv_ptr_add(args.filter_element_unaligned, skip * args.filter_c, filt_bytes);
    }
};

static __attribute__((noinline)) void conv_pie_tile_rect(ConvArgs &args,
                                                         conv_pie_fn_t body,
                                                         int feat_bytes,
                                                         int filt_bytes)
{
    const int spatial_tile = conv_is_1x1(args) ? 32 : 128;
    const ConvPieTileMeta m(args, feat_bytes, filt_bytes);
    ConvArgs tile = args;
    const ConvTaps full_y = {0, 0, m.filter_h};
    const ConvTaps full_x = {0, 0, m.filter_w};

    for (int begin = 0; begin < m.pixels; begin += spatial_tile) {
        const int end = std::min(m.pixels, begin + spatial_tile);
        for (int channel = 0; channel < m.aligned_channels; channel += m.channel_tile) {
            const void *filter = m.prepare_channel(tile, args, channel);
            m.set_window(tile, args, filter, full_y, full_x);
            for (int pixel = begin; pixel < end; ++pixel) {
                const int y = pixel / m.width;
                const int x = pixel - y * m.width;
                void *in = conv_ptr_add(
                    args.input_element, y * args.input_stride_y_offset + x * args.input_stride_x_offset, feat_bytes);
                void *out = conv_ptr_add(
                    args.output_element, y * args.output_y_offset + x * args.output_x_offset + channel, feat_bytes);
                body(out, in, &tile);
            }
        }
    }
}

static __attribute__((noinline)) void conv_pie_tile_grid(
    ConvArgs &args, conv_pie_fn_t body, conv_pie_fn_t border, int feat_bytes, int filt_bytes)
{
    const int spatial_tile = 128;
    const ConvPieTileMeta m(args, feat_bytes, filt_bytes);
    void *zeros = nullptr;
    ConvArgs tile = args;
    const ConvTaps one_tap = {0, 0, 1};

    for (int begin = 0; begin < m.pixels; begin += spatial_tile) {
        const int end = std::min(m.pixels, begin + spatial_tile);
        for (int channel = 0; channel < m.aligned_channels; channel += m.channel_tile) {
            const void *filter = m.prepare_channel(tile, args, channel);

            int y = begin / m.width;
            int x = begin - y * m.width;
            ConvTaps row =
                conv_taps(y, args.stride_y, args.padding_h_head, args.dilation_h, m.filter_h, args.input_height);
            bool loaded = false;
            ConvTaps loaded_y = one_tap;
            ConvTaps loaded_x = one_tap;
            for (int pixel = begin; pixel < end; ++pixel) {
                ConvTaps ty = row;
                ConvTaps tx =
                    conv_taps(x, args.stride_x, args.padding_w_head, args.dilation_w, m.filter_w, args.input_width);
                void *out = conv_ptr_add(
                    args.output_element, y * args.output_y_offset + x * args.output_x_offset + channel, feat_bytes);
                void *in;
                conv_pie_fn_t fn = border;
                if (ty.size == 0 || tx.size == 0) {
                    if (!zeros) {
                        zeros = conv_pie_alloc_zeros(
                            args.input_channel, feat_bytes, "conv tile zero buffer allocation failed");
                        if (!zeros) {
                            return;
                        }
                    }
                    ty = one_tap;
                    tx = one_tap;
                    in = zeros;
                } else {
                    in = conv_ptr_add(
                        args.input_element, ty.input * args.input_y_offset + tx.input * args.input_channel, feat_bytes);
                }
                if (ty.size == m.filter_h && tx.size == m.filter_w) {
                    fn = body;
                }
                if (!loaded || ty.skip != loaded_y.skip || ty.size != loaded_y.size || tx.skip != loaded_x.skip ||
                    tx.size != loaded_x.size) {
                    m.set_window(tile, args, filter, ty, tx);
                    loaded = true;
                    loaded_y = ty;
                    loaded_x = tx;
                }
                fn(out, in, &tile);
                if (++x == m.width) {
                    x = 0;
                    ++y;
                    row = conv_taps(
                        y, args.stride_y, args.padding_h_head, args.dilation_h, m.filter_h, args.input_height);
                }
            }
        }
    }
    if (zeros) {
        heap_caps_free(zeros);
    }
}

template <bool IsDw>
struct ConvPieGridBackend : ConvGridGeom {
    using KernelFn = conv_pie_fn_t;
    struct Empty {
        void *first_out = nullptr;
        bool failed = false;
    };
    struct RowState {
        const void *aligned;
        const void *unaligned;
        conv_pie_fn_t center_fn;
        int dw_next_hwx1_base;
    };

    conv_pie_fn_t body_fn;
    conv_pie_fn_t border_fn;
    const void *filter_ptr;
    const void *filter_ptr_unaligned;
    int filter_c_n_offset;
    int unaligned_filter_c_n_offset;
    int flt_col_bytes;
    int flt_unaligned_col_bytes;
    int conv_dil_y_base;
    int dw_dil_y_base;
    int feat_bytes;

    inline ConvPieGridBackend(const ConvArgs &a, conv_pie_fn_t body, conv_pie_fn_t border, int feat_b, int filt_b) :
        body_fn(body),
        border_fn(border),
        filter_ptr(a.filter_element),
        filter_ptr_unaligned(a.filter_element_unaligned),
        filter_c_n_offset(IsDw ? ((a.c_div_x_1 >= 0) ? a.filter_c * 16 : a.c_remainder)
                               : (a.conv.n_div_x ? a.filter_c * (16 / feat_b) * filt_b : a.filter_c * filt_b)),
        unaligned_filter_c_n_offset(IsDw ? a.c_remainder : a.filter_c * filt_b),
        flt_col_bytes((filter_c_n_offset / filt_b) * filt_b),
        flt_unaligned_col_bytes((unaligned_filter_c_n_offset / filt_b) * filt_b),
        conv_dil_y_base((a.dilation_y_offset_stable - a.input_channel) * feat_b),
        dw_dil_y_base(a.dilation_y_offset_stable * feat_b),
        feat_bytes(feat_b)
    {
        ConvGridGeom::init(a, feat_b);
    }

    inline void apply_col_offsets(ConvArgs &dst, int fw, int next_hwx1_base) const
    {
        const int skipped_w = filter_w - fw;
        dst.filter_width = fw;
        dst.filter_y_offset_unaligned = skipped_w * unaligned_filter_c_n_offset;
        if constexpr (!IsDw) {
            dst.filter_y_offset = skipped_w * filter_c_n_offset;
            dst.conv.dilation_y_offset = conv_dil_y_base - (fw - 1) * dil_x_bytes;
        } else {
            dst.filter_y_offset = (skipped_w + 1) * filter_c_n_offset;
            dst.dw.filter_w_rs1_1 = (fw >> 1) - 1;
            const int fw_step = (fw - 1) * dil_x_bytes;
            dst.dw.dilation_y_offset = dw_dil_y_base - fw_step;
            dst.dw.next_hwx1 = next_hwx1_base - fw_step;
        }
    }

    __attribute__((noinline)) void emit_empty_first(const ConvArgs &args, Empty &empty, void *out) const
    {
        void *zeros = conv_pie_alloc_zeros(
            args.input_channel, feat_bytes, "conv grid empty-window zero buffer allocation failed");
        if (!zeros) {
            empty.failed = true;
            return;
        }
        ConvArgs zero_args = args;
        zero_args.filter_height = 1;
        zero_args.filter_element = filter_ptr;
        zero_args.filter_element_unaligned = filter_ptr_unaligned;
        zero_args.filter_n_offset = (filter_w * (filter_h - 1)) * filter_c_n_offset;
        zero_args.filter_n_offset_unaligned = (filter_w * (filter_h - 1)) * unaligned_filter_c_n_offset;
        apply_col_offsets(zero_args, 1, 16);
        border_fn(out, zeros, &zero_args);
        heap_caps_free(zeros);
        empty.first_out = out;
    }

    inline void emit_empty(const ConvArgs &args, Empty &empty, void *out) const
    {
        if (empty.failed) {
            return;
        }
        if (empty.first_out) {
            memcpy(out, empty.first_out, static_cast<size_t>(args.output_channel) * static_cast<size_t>(feat_bytes));
            return;
        }
        emit_empty_first(args, empty, out);
    }

    inline void fill_empty_row(const ConvArgs &args, Empty &empty, void *output_yx) const
    {
        for (int x = 0; x < args.output_width; ++x) {
            emit_empty(args, empty, output_yx);
            if (empty.failed) {
                return;
            }
            output_yx = conv_byte_add(output_yx, out_x_bytes);
        }
    }

    inline RowState set_row(ConvArgs &args, int fh, int skip_h, conv_pie_fn_t center_fn) const
    {
        args.filter_height = fh;
        args.filter_n_offset = (filter_w * (filter_h - fh)) * filter_c_n_offset;
        args.filter_n_offset_unaligned = (filter_w * (filter_h - fh)) * unaligned_filter_c_n_offset;
        const int dw_base = IsDw ? (16 - (fh - 1) * dw_dil_y_base) : 0;
        if (skip_h == 0) {
            return {filter_ptr, filter_ptr_unaligned, center_fn, dw_base};
        }
        return {conv_byte_add(filter_ptr, skip_h * filter_w * flt_col_bytes),
                conv_byte_add(filter_ptr_unaligned, skip_h * filter_w * flt_unaligned_col_bytes),
                center_fn,
                dw_base};
    }

    inline void set_row_filter(ConvArgs &args, const RowState &row) const
    {
        args.filter_element = row.aligned;
        args.filter_element_unaligned = row.unaligned;
    }

    inline void set_col_offsets(ConvArgs &args, int fw, const RowState &row) const
    {
        apply_col_offsets(args, fw, row.dw_next_hwx1_base);
    }

    inline void set_head_col(ConvArgs &args, int fw, int skip_w, const RowState &row) const
    {
        apply_col_offsets(args, fw, row.dw_next_hwx1_base);
        args.filter_element = conv_byte_add(row.aligned, skip_w * flt_col_bytes);
        args.filter_element_unaligned = conv_byte_add(row.unaligned, skip_w * flt_unaligned_col_bytes);
    }

    inline void call_border(ConvArgs &args, void *out, void *in) const { border_fn(out, in, &args); }

    inline void call_kernel(ConvArgs &args, conv_pie_fn_t fn, void *out, void *in) const { fn(out, in, &args); }
};

template <bool IsDw>
static __attribute__((noinline)) void conv_pie_grid_plain_impl(
    ConvArgs &args, conv_pie_fn_t body, conv_pie_fn_t border, int feat_bytes, int filt_bytes)
{
    const ConvPieGridBackend<IsDw> be(args, body, border, feat_bytes, filt_bytes);
    conv_grid_run(args, be);
}

static void conv_pie_grid_plain(ConvArgs &args, conv_pie_fn_t body, conv_pie_fn_t border)
{
#if CONFIG_PIE_V2_BOOST
    dl_esp32p4_cfg_round(ROUND_MODE_HALF_EVEN);
#endif
    const int feat_bytes = conv_feature_bytes(args.quant_type);
    const int filt_bytes = conv_filter_bytes(args.quant_type);
    if (args.is_depthwise) {
        conv_pie_grid_plain_impl<true>(args, body, border, feat_bytes, filt_bytes);
    } else {
        conv_pie_grid_plain_impl<false>(args, body, border, feat_bytes, filt_bytes);
    }
}

void conv_loop_pie_rect(void *args_ptr, conv_pie_fn_t body)
{
    ConvArgs &args = *static_cast<ConvArgs *>(args_ptr);
    if (!body) {
        ESP_LOGE("conv2d", "unbound Conv body kernel");
        return;
    }
#if CONFIG_PIE_V2_BOOST
    dl_esp32p4_cfg_round(ROUND_MODE_HALF_EVEN);
#endif
    const int feat_bytes = conv_feature_bytes(args.quant_type);
    const int filt_bytes = conv_filter_bytes(args.quant_type);
    if (conv_is_1x1(args) && !conv_crop_1x1_pad_pie(args, body, feat_bytes)) {
        return;
    }
    if (conv_can_tile_pie(args, feat_bytes, filt_bytes)) {
        conv_pie_tile_rect(args, body, feat_bytes, filt_bytes);
        return;
    }
    conv_pie_rect(
        args, body, feat_bytes, args.input_element, args.output_element, args.output_height, args.output_width);
}

void dwconv_loop_pie_rect(void *args_ptr, conv_pie_fn_t body)
{
    ConvArgs &args = *static_cast<ConvArgs *>(args_ptr);
    if (!body) {
        ESP_LOGE("conv2d", "unbound Depthwise Conv body kernel");
        return;
    }
#if CONFIG_PIE_V2_BOOST
    dl_esp32p4_cfg_round(ROUND_MODE_HALF_EVEN);
#endif
    const int feat_bytes = conv_feature_bytes(args.quant_type);
    if (conv_is_1x1(args) && !conv_crop_1x1_pad_pie(args, body, feat_bytes)) {
        return;
    }
    conv_pie_rect(
        args, body, feat_bytes, args.input_element, args.output_element, args.output_height, args.output_width);
}

void dwconv_loop_pie_grid(void *args_ptr, conv_pie_fn_t body, conv_pie_fn_t border)
{
    ConvArgs &args = *static_cast<ConvArgs *>(args_ptr);
    if (!body || !border) {
        ESP_LOGE("conv2d", "unbound Conv grid kernel");
        return;
    }
    conv_pie_grid_plain(args, body, border);
}

void conv_loop_pie_grid(void *args_ptr, conv_pie_fn_t body, conv_pie_fn_t border)
{
    ConvArgs &args = *static_cast<ConvArgs *>(args_ptr);
    if (!body || !border) {
        ESP_LOGE("conv2d", "unbound Conv grid kernel");
        return;
    }
    const int feat_bytes = conv_feature_bytes(args.quant_type);
    const int filt_bytes = conv_filter_bytes(args.quant_type);
    if (conv_can_tile_pie(args, feat_bytes, filt_bytes)) {
#if CONFIG_PIE_V2_BOOST
        dl_esp32p4_cfg_round(ROUND_MODE_HALF_EVEN);
#endif
        conv_pie_tile_grid(args, body, border, feat_bytes, filt_bytes);
        return;
    }
    conv_pie_grid_plain(args, body, border);
}

} // namespace base
} // namespace dl

#endif
