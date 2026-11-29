#include "dl_conv_loop_common.hpp"

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST) && defined(__XTENSA__) && __XCHAL_HAVE_MAC16
#include "dl_conv_c.hpp"

namespace dl {
namespace base {

struct XtensaConvParams {
    int32_t loops;    /*!< offset  0 */
    uint32_t init_lo; /*!< offset  4 */
    int32_t init_hi;  /*!< offset  8 */
    int32_t sar;      /*!< offset 12 */
    int32_t relu_lo;  /*!< offset 16 */
    uint32_t *wq;     /*!< offset 20 */
};

static_assert(offsetof(XtensaConvParams, loops) == 0, "XtensaConvParams::loops offset mismatch");
static_assert(offsetof(XtensaConvParams, init_lo) == 4, "XtensaConvParams::init_lo offset mismatch");
static_assert(offsetof(XtensaConvParams, init_hi) == 8, "XtensaConvParams::init_hi offset mismatch");
static_assert(offsetof(XtensaConvParams, sar) == 12, "XtensaConvParams::sar offset mismatch");
static_assert(offsetof(XtensaConvParams, relu_lo) == 16, "XtensaConvParams::relu_lo offset mismatch");
static_assert(offsetof(XtensaConvParams, wq) == 20, "XtensaConvParams::wq offset mismatch");

struct XtensaDwParams {
    int32_t taps;         /*!< offset  0 */
    const int32_t *steps; /*!< offset  4 */
    int32_t sar;          /*!< offset  8 */
    int32_t relu_lo;      /*!< offset 12 */
};

static_assert(offsetof(XtensaDwParams, taps) == 0, "XtensaDwParams::taps offset mismatch");
static_assert(offsetof(XtensaDwParams, steps) == 4, "XtensaDwParams::steps offset mismatch");
static_assert(offsetof(XtensaDwParams, sar) == 8, "XtensaDwParams::sar offset mismatch");
static_assert(offsetof(XtensaDwParams, relu_lo) == 12, "XtensaDwParams::relu_lo offset mismatch");

static inline uint32_t conv_xtensa_load_u32_le(const uint8_t *p)
{
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
        (static_cast<uint32_t>(p[3]) << 24);
}

static inline void conv_xtensa_pack_w8(const uint8_t *wb, uint32_t *wq, int C)
{
    const int full = C >> 2;
    if (full > 0) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(wb);
        const int shift = static_cast<int>(addr & 3) * 8;
        if (shift == 0) {
            const uint32_t *wp = reinterpret_cast<const uint32_t *>(addr);
            for (int g = 0; g < full; g++) {
                const uint32_t v = wp[g];
                wq[2 * g + 0] = (v << 8) & 0xff00ff00u;
                wq[2 * g + 1] = v & 0xff00ff00u;
            }
        } else {
            // Handle g = 0 and g = full - 1 with byte loads so aligned word loads wp[1..full-1]
            // stay strictly inside [wb, wb + C) with neither underread nor overread.
            const uint32_t v0 = conv_xtensa_load_u32_le(wb);
            wq[0] = (v0 << 8) & 0xff00ff00u;
            wq[1] = v0 & 0xff00ff00u;
            if (full >= 3) {
                const int rshift = 32 - shift;
                const uint32_t *wp = reinterpret_cast<const uint32_t *>(addr & ~static_cast<uintptr_t>(3)) + 1;
                uint32_t prev = *wp++;
                for (int g = 1; g < full - 1; g++) {
                    const uint32_t next = *wp++;
                    const uint32_t v = (prev >> shift) | (next << rshift);
                    prev = next;
                    wq[2 * g + 0] = (v << 8) & 0xff00ff00u;
                    wq[2 * g + 1] = v & 0xff00ff00u;
                }
            }
            if (full >= 2) {
                const int last = full - 1;
                const uint32_t vl = conv_xtensa_load_u32_le(wb + 4 * last);
                wq[2 * last + 0] = (vl << 8) & 0xff00ff00u;
                wq[2 * last + 1] = vl & 0xff00ff00u;
            }
        }
    }
    const int rem = C & 3;
    if (rem) {
        const uint8_t *t = wb + full * 4;
        const uint32_t b0 = t[0];
        const uint32_t b1 = (rem > 1) ? t[1] : 0;
        const uint32_t b2 = (rem > 2) ? t[2] : 0;
        wq[2 * full + 0] = (b2 << 24) | (b0 << 8);
        wq[2 * full + 1] = (b1 << 8);
    }
}

static inline void conv_xtensa_pack_w16(const uint16_t *wh, uint32_t *wq, int C, int K)
{
    const int full = C >> 1;
    if (full > 0) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(wh);
        if ((addr & 3) == 0) {
            const uint32_t *wp = reinterpret_cast<const uint32_t *>(addr);
            for (int j = 0; j < full; j++) {
                wq[j] = wp[j];
            }
        } else {
            // wh is 2B-aligned (addr & 3 == 2). Handle j = 0 and j = full - 1 with halfword
            // loads so aligned word loads wp[1..full-1] stay strictly inside [wh, wh + C).
            wq[0] = static_cast<uint32_t>(wh[0]) | (static_cast<uint32_t>(wh[1]) << 16);
            if (full >= 3) {
                const uint32_t *wp = reinterpret_cast<const uint32_t *>(addr & ~static_cast<uintptr_t>(3)) + 1;
                uint32_t prev = *wp++;
                for (int j = 1; j < full - 1; j++) {
                    const uint32_t next = *wp++;
                    wq[j] = (prev >> 16) | (next << 16);
                    prev = next;
                }
            }
            if (full >= 2) {
                const int last = full - 1;
                wq[last] = static_cast<uint32_t>(wh[2 * last]) | (static_cast<uint32_t>(wh[2 * last + 1]) << 16);
            }
        }
    }
    int j = full;
    if (C & 1) {
        wq[j++] = wh[2 * full];
    }
    for (; j < K; j++) {
        wq[j] = 0;
    }
}

static inline void conv_xtensa_pack_x_tile(const ConvArgs &args,
                                           int p0,
                                           int n,
                                           int width,
                                           int C,
                                           int K,
                                           int words,
                                           int feat_bytes,
                                           bool is_s8,
                                           bool fast_in_align,
                                           uint32_t *xbuf,
                                           const int16_t **xs,
                                           void **out)
{
    for (int p = 0; p < n; p++) {
        const int y = (p0 + p) / width;
        const int x = (p0 + p) % width;
        const void *in_p = conv_ptr_add(
            args.input_element, y * args.input_stride_y_offset + x * args.input_stride_x_offset, feat_bytes);
        uint32_t *xp = xbuf + static_cast<size_t>(p) * words;
        uint32_t prev = 0;
        if (!is_s8) {
            const int16_t *in16 = static_cast<const int16_t *>(in_p);
            if (fast_in_align) {
                const uint32_t *in32 = reinterpret_cast<const uint32_t *>(in16);
                for (int j = 0; j < K; j++) {
                    const uint32_t cur = in32[j];
                    xp[j] = (cur << 16) | (prev >> 16);
                    prev = cur;
                }
            } else {
                for (int j = 0; j < K; j++) {
                    const int16_t lo = (2 * j < C) ? in16[2 * j] : 0;
                    const int16_t hi = (2 * j + 1 < C) ? in16[2 * j + 1] : 0;
                    const uint32_t cur =
                        (static_cast<uint32_t>(static_cast<uint16_t>(hi)) << 16) | static_cast<uint16_t>(lo);
                    xp[j] = (cur << 16) | (prev >> 16);
                    prev = cur;
                }
            }
        } else {
            const int8_t *in8 = static_cast<const int8_t *>(in_p);
            for (int j = 0; j < K; j++) {
                const int16_t lo = (2 * j < C) ? static_cast<int16_t>(in8[2 * j]) : 0;
                const int16_t hi = (2 * j + 1 < C) ? static_cast<int16_t>(in8[2 * j + 1]) : 0;
                const uint32_t cur =
                    (static_cast<uint32_t>(static_cast<uint16_t>(hi)) << 16) | static_cast<uint16_t>(lo);
                xp[j] = (cur << 16) | (prev >> 16);
                prev = cur;
            }
        }
        xp[K] = prev >> 16;
        xs[p] = reinterpret_cast<const int16_t *>(xp);
        out[p] = conv_ptr_add(args.output_element, y * args.output_y_offset + x * args.output_x_offset, feat_bytes);
    }
}

static bool conv_xtensa_try_mac16_1x1(const ConvArgs &args, conv_mac16_1x1_fn_t mac16_fn)
{
    const int feat_bytes = conv_feature_bytes(args.quant_type);
    const int filt_bytes = conv_filter_bytes(args.quant_type);
    const bool is_s8 = (feat_bytes == 1);

    const int C = args.input_channel;
    const int N = args.output_channel;
    const int shift = args.mac_shift;
    if (!mac16_fn || C <= 0 || N <= 0 || shift < 0 || shift == INT_MIN) {
        return false;
    }
    const int sar = (filt_bytes == 1) ? (shift + 8) : shift;
    if (sar < 8 || sar > 31) {
        return false;
    }
    const int64_t prod_bits = is_s8 ? 22 : 30;
    const int64_t init_max = (static_cast<int64_t>(1) << 39) - 1 - (static_cast<int64_t>(C) << prod_bits);
    if (init_max < 0) {
        return false;
    }

    const int64_t half = shift > 0 ? (static_cast<int64_t>(1) << (shift - 1)) : 0;
    const uint64_t lim = (filt_bytes == 1) ? static_cast<uint64_t>(init_max >> 8) : static_cast<uint64_t>(init_max);
    if (args.bias_element) {
        for (int oc = 0; oc < N; oc++) {
            const int64_t b = half +
                (is_s8 ? static_cast<int64_t>(static_cast<const int32_t *>(args.bias_element)[oc])
                       : static_cast<const int64_t *>(args.bias_element)[oc]);
            if (static_cast<uint64_t>(b) + lim > 2 * lim) {
                return false;
            }
        }
    } else if (static_cast<uint64_t>(half) > lim) {
        return false;
    }

    const int width = args.output_width;
    const int pixels = args.output_height * width;
    if (pixels <= 0) {
        return true;
    }

    const int C_pad = (C + 3) & ~3;
    const int K = C_pad / 2;
    const int words = K + 1;
    const bool w_need_pack =
        (filt_bytes == 1) || (C != C_pad) || (reinterpret_cast<uintptr_t>(args.filter_element) & 3);
    const size_t w_bytes = w_need_pack ? (static_cast<size_t>(K) * sizeof(uint32_t)) : 0;
    const int tile = std::max(1, std::min({pixels, 16, 4096 / (words * 4)}));
    const size_t x_bytes = static_cast<size_t>(tile) * words * sizeof(uint32_t);
    const size_t total_bytes = x_bytes + w_bytes + static_cast<size_t>(tile) * 2 * sizeof(void *);

    char *scratch = static_cast<char *>(conv_c_scratch_alloc(total_bytes));
    if (!scratch) {
        return false;
    }

    uint32_t *xbuf = reinterpret_cast<uint32_t *>(scratch);
    uint32_t *wq = reinterpret_cast<uint32_t *>(scratch + x_bytes);
    const int16_t **xs = reinterpret_cast<const int16_t **>(scratch + x_bytes + w_bytes);
    void **out = reinterpret_cast<void **>(scratch + x_bytes + w_bytes) + tile;

    const bool fast_in_align = (!is_s8 && C == C_pad && !(reinterpret_cast<uintptr_t>(args.input_element) & 3) &&
                                !(args.input_stride_x_offset & 1) && !(args.input_stride_y_offset & 1));

    XtensaConvParams prm;
    prm.loops = C_pad / 4 - 1;
    prm.sar = sar;
    prm.relu_lo = (args.activation_type == ReLU) ? 0 : INT32_MIN;
    prm.wq = wq;

    for (int p0 = 0; p0 < pixels; p0 += tile) {
        const int n = std::min(tile, pixels - p0);
        conv_xtensa_pack_x_tile(args, p0, n, width, C, K, words, feat_bytes, is_s8, fast_in_align, xbuf, xs, out);

        for (int oc = 0; oc < N; oc++) {
            int64_t b = half;
            if (args.bias_element) {
                b += is_s8 ? static_cast<int64_t>(static_cast<const int32_t *>(args.bias_element)[oc])
                           : static_cast<const int64_t *>(args.bias_element)[oc];
            }
            const void *w = conv_ptr_add(args.filter_element, oc * C, filt_bytes);
            const void *w_arg = w;
            if (C != C_pad || (reinterpret_cast<uintptr_t>(w) & 3)) {
                if (filt_bytes == 1) {
                    conv_xtensa_pack_w8(static_cast<const uint8_t *>(w), wq, C);
                } else {
                    conv_xtensa_pack_w16(static_cast<const uint16_t *>(w), wq, C, K);
                }
                w_arg = wq;
            }

            const int64_t init = (filt_bytes == 1) ? (b * 256) : b;
            prm.init_lo = static_cast<uint32_t>(init);
            prm.init_hi = static_cast<int32_t>(init >> 32);
            mac16_fn(w_arg, xs, n, &prm, out, oc * feat_bytes);
        }
    }

    heap_caps_free(scratch);
    return true;
}

static bool dwconv_xtensa_try_mac16(const ConvArgs &args, dwconv_mac16_fn_t mac16_fn)
{
    if (!mac16_fn || args.quant_type != QUANT_TYPE_SYMM_16BIT) {
        return false;
    }
    const int C = args.input_channel;
    const int taps = args.filter_height * args.filter_width;
    const int shift = args.mac_shift;
    const int64_t init_max = (static_cast<int64_t>(1) << 39) - 1 - (static_cast<int64_t>(taps) << 30);
    if (taps <= 0 || (C & 1) || shift < 8 || shift > 31 || init_max < 0 ||
        (reinterpret_cast<uintptr_t>(args.input_element) & 3) || (args.c.input_dilation_x_offset & 1) ||
        (args.c.input_dilation_y_offset & 1) || (args.input_stride_x_offset & 1) || (args.input_stride_y_offset & 1)) {
        return false;
    }
    const int64_t half = static_cast<int64_t>(1) << (shift - 1);
    const int64_t *bias = static_cast<const int64_t *>(args.bias_element);
    for (int c = 0; bias && c < C; c++) {
        const int64_t b = bias[c] + half;
        if (b > init_max || b < -init_max) {
            return false;
        }
    }

    const int pairs = C / 2;
    const size_t total_words = static_cast<size_t>(taps) * pairs + 2 * C + taps;
    uint32_t *wt = static_cast<uint32_t *>(conv_c_scratch_alloc(total_words * sizeof(uint32_t)));
    if (!wt) {
        return false;
    }
    int32_t *init = reinterpret_cast<int32_t *>(wt + taps * pairs);
    int32_t *steps = init + 2 * C;
    for (int c = 0; c < C; c++) {
        const int64_t b = (bias ? bias[c] : 0) + half;
        init[2 * c] = static_cast<int32_t>(b);
        init[2 * c + 1] = static_cast<int32_t>(b >> 32);
    }
    for (int fy = 0, t = 0; fy < args.filter_height; fy++) {
        for (int fx = 0; fx < args.filter_width; fx++, t++) {
            steps[t] = (fy * args.c.input_dilation_y_offset + fx * args.c.input_dilation_x_offset) *
                static_cast<int>(sizeof(int16_t));
        }
    }
    for (int t = 0; t + 1 < taps; t++) {
        steps[t] = steps[t + 1] - steps[t];
    }
    steps[taps - 1] = 0;

    const uint16_t *filter = static_cast<const uint16_t *>(args.filter_element);
    for (int j = 0; j < pairs; j++) {
        for (int t = 0; t < taps; t++) {
            wt[j * taps + t] = filter[t * C + 2 * j] | (static_cast<uint32_t>(filter[t * C + 2 * j + 1]) << 16);
        }
    }
    const XtensaDwParams prm = {taps, steps, shift, args.activation_type == ReLU ? 0 : INT32_MIN};
    const int height = args.output_height;
    const int width = args.output_width;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            mac16_fn(static_cast<const int16_t *>(args.input_element) + y * args.input_stride_y_offset +
                         x * args.input_stride_x_offset,
                     wt,
                     pairs,
                     &prm,
                     static_cast<int16_t *>(args.output_element) + y * args.output_y_offset + x * args.output_x_offset,
                     init);
        }
    }
    heap_caps_free(wt);
    return true;
}

void conv_loop_mac16_1x1(void *args_ptr, conv_mac16_1x1_fn_t mac16_fn, conv_px4_fn_t Px4Fn, conv_px1_fn_t Px1Fn)
{
    ConvArgs &args = *static_cast<ConvArgs *>(args_ptr);
    if (!conv_crop_1x1_pad(args)) {
        return;
    }
    if (conv_xtensa_try_mac16_1x1(args, mac16_fn)) {
        return;
    }
    conv_c_1x1_run(args, Px4Fn, Px1Fn);
}

void dwconv_loop_mac16_s16(void *args_ptr, dwconv_mac16_fn_t mac16_fn)
{
    ConvArgs &args = *static_cast<ConvArgs *>(args_ptr);
    if (conv_is_1x1(args) && !conv_crop_1x1_pad(args)) {
        return;
    }
    if (dwconv_xtensa_try_mac16(args, mac16_fn)) {
        return;
    }
    depthwise_conv2d_4ch_s16(args);
}

} // namespace base
} // namespace dl

#endif
