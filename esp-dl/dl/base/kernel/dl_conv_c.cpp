#include "dl_conv_c.hpp"

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace dl {
namespace base {

// 3 output channels x 4 pixels MAC micro-kernel for C paths.
void dl_c_w8a16_conv2d_mac_3x4(
    const int8_t *f0, const int8_t *f1, const int8_t *f2, const int16_t *xp, const int16_t *xe, int32_t *acc)
{
    int32_t a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;
    int32_t a20 = 0, a21 = 0, a22 = 0, a23 = 0;
    for (; xp < xe; xp += 4) {
        const int32_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        int32_t w = *f0++;
        a00 += w * x0, a01 += w * x1, a02 += w * x2, a03 += w * x3;
        w = *f1++;
        a10 += w * x0, a11 += w * x1, a12 += w * x2, a13 += w * x3;
        w = *f2++;
        a20 += w * x0, a21 += w * x1, a22 += w * x2, a23 += w * x3;
    }
    acc[0] = a00, acc[1] = a01, acc[2] = a02, acc[3] = a03;
    acc[4] = a10, acc[5] = a11, acc[6] = a12, acc[7] = a13;
    acc[8] = a20, acc[9] = a21, acc[10] = a22, acc[11] = a23;
}

// 2 output channels x 4 pixels MAC micro-kernel for C s16 paths.
void dl_c_s16_conv2d_mac_2x4(const int16_t *f0, const int16_t *f1, const int16_t *xp, const int16_t *xe, int32_t *sh)
{
#if defined(__XTENSA__)
    // Xtensa has 12 usable GPRs; splitting into two sequential 1x4 passes keeps the 8 accumulators
    // in registers (unlocking hardware `loop` + 1-cycle `mul16s` and eliminating 44/48 stack spills)
    // and turns interleaved 2-channel PSRAM weight reads into contiguous single-stream loads.
    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
    for (const int16_t *p = xp; p < xe; p += 4) {
        const int32_t w = *f0++;
        int32_t pr = w * p[0];
        s0 += static_cast<uint32_t>(pr);
        h0 += pr >> 16;
        pr = w * p[1];
        s1 += static_cast<uint32_t>(pr);
        h1 += pr >> 16;
        pr = w * p[2];
        s2 += static_cast<uint32_t>(pr);
        h2 += pr >> 16;
        pr = w * p[3];
        s3 += static_cast<uint32_t>(pr);
        h3 += pr >> 16;
    }
    sh[0] = s0, sh[1] = s1, sh[2] = s2, sh[3] = s3;
    sh[8] = h0, sh[9] = h1, sh[10] = h2, sh[11] = h3;

    s0 = s1 = s2 = s3 = 0;
    h0 = h1 = h2 = h3 = 0;
    for (const int16_t *p = xp; p < xe; p += 4) {
        const int32_t w = *f1++;
        int32_t pr = w * p[0];
        s0 += static_cast<uint32_t>(pr);
        h0 += pr >> 16;
        pr = w * p[1];
        s1 += static_cast<uint32_t>(pr);
        h1 += pr >> 16;
        pr = w * p[2];
        s2 += static_cast<uint32_t>(pr);
        h2 += pr >> 16;
        pr = w * p[3];
        s3 += static_cast<uint32_t>(pr);
        h3 += pr >> 16;
    }
    sh[4] = s0, sh[5] = s1, sh[6] = s2, sh[7] = s3;
    sh[12] = h0, sh[13] = h1, sh[14] = h2, sh[15] = h3;
#else
    uint32_t s00 = 0, s01 = 0, s02 = 0, s03 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0;
    int32_t h00 = 0, h01 = 0, h02 = 0, h03 = 0, h10 = 0, h11 = 0, h12 = 0, h13 = 0;
    for (; xp < xe; xp += 4) {
        const int32_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        int32_t w = *f0++;
        int32_t p0 = w * x0, p1 = w * x1, p2 = w * x2, p3 = w * x3;
        s00 += p0, s01 += p1, s02 += p2, s03 += p3;
        h00 += p0 >> 16, h01 += p1 >> 16, h02 += p2 >> 16, h03 += p3 >> 16;
        w = *f1++;
        p0 = w * x0, p1 = w * x1, p2 = w * x2, p3 = w * x3;
        s10 += p0, s11 += p1, s12 += p2, s13 += p3;
        h10 += p0 >> 16, h11 += p1 >> 16, h12 += p2 >> 16, h13 += p3 >> 16;
    }
    sh[0] = s00, sh[1] = s01, sh[2] = s02, sh[3] = s03, sh[4] = s10, sh[5] = s11, sh[6] = s12, sh[7] = s13;
    sh[8] = h00, sh[9] = h01, sh[10] = h02, sh[11] = h03, sh[12] = h10, sh[13] = h11, sh[14] = h12, sh[15] = h13;
#endif
}

// 4 output channels x 1 pixel MAC micro-kernels for C paths.
void dl_c_s8_conv2d_mac_4x1(const int8_t *f0,
                            const int8_t *f1,
                            const int8_t *f2,
                            const int8_t *f3,
                            const int8_t *xp,
                            const int8_t *xe,
                            int32_t *acc)
{
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (; xp < xe; ++xp) {
        const int32_t v = *xp;
        a0 += v * (*f0++);
        a1 += v * (*f1++);
        a2 += v * (*f2++);
        a3 += v * (*f3++);
    }
    acc[0] = a0, acc[1] = a1, acc[2] = a2, acc[3] = a3;
}

void dl_c_w8a16_conv2d_mac_4x1(const int8_t *f0,
                               const int8_t *f1,
                               const int8_t *f2,
                               const int8_t *f3,
                               const int16_t *xp,
                               const int16_t *xe,
                               int32_t *acc)
{
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (; xp < xe; ++xp) {
        const int32_t v = *xp;
        a0 += v * (*f0++);
        a1 += v * (*f1++);
        a2 += v * (*f2++);
        a3 += v * (*f3++);
    }
    acc[0] = a0, acc[1] = a1, acc[2] = a2, acc[3] = a3;
}

void dl_c_s16_conv2d_mac_4x1(const int16_t *f0,
                             const int16_t *f1,
                             const int16_t *f2,
                             const int16_t *f3,
                             const int16_t *xp,
                             const int16_t *xe,
                             int32_t *sh)
{
    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
    for (; xp < xe; ++xp) {
        const int32_t v = *xp;
        const int32_t p0 = v * (*f0++);
        const int32_t p1 = v * (*f1++);
        const int32_t p2 = v * (*f2++);
        const int32_t p3 = v * (*f3++);
        s0 += p0, s1 += p1, s2 += p2, s3 += p3;
        h0 += p0 >> 16, h1 += p1 >> 16, h2 += p2 >> 16, h3 += p3 >> 16;
    }
    sh[0] = s0, sh[1] = s1, sh[2] = s2, sh[3] = s3;
    sh[4] = h0, sh[5] = h1, sh[6] = h2, sh[7] = h3;
}

// Pixels are processed 4 at a time so each weight load feeds 4 MACs. The inputs of pixels
// [begin, begin + n_px) are interleaved as xin[i * 4 + p], zero for p >= n_px, so that a single
// pointer with immediate offsets reaches all of them.
template <typename feature_t>
static inline void conv_c_gather_px4(const ConvArgs &args, int begin, int n_px, int16_t *xin, feature_t *out[4])
{
    const feature_t *input = static_cast<const feature_t *>(args.input_element);
    feature_t *output = static_cast<feature_t *>(args.output_element);
    const int width = args.output_width;
    const int in_sy = args.input_stride_y_offset;
    const int in_sx = args.input_stride_x_offset;
    const int out_sy = args.output_y_offset;
    const int out_sx = args.output_x_offset;
    const int C = args.input_channel;
    const feature_t *in[4] = {};
    for (int p = 0; p < n_px; p++) {
        const int y = (begin + p) / width;
        const int x = (begin + p) % width;
        in[p] = input + y * in_sy + x * in_sx;
        out[p] = output + y * out_sy + x * out_sx;
    }
    if (n_px == 4) {
        const feature_t *in0 = in[0], *in1 = in[1], *in2 = in[2], *in3 = in[3];
        for (int i = 0; i < C; i++) {
            xin[i * 4 + 0] = in0[i];
            xin[i * 4 + 1] = in1[i];
            xin[i * 4 + 2] = in2[i];
            xin[i * 4 + 3] = in3[i];
        }
    } else {
        for (int i = 0; i < C; i++) {
            for (int p = 0; p < 4; p++) {
                xin[i * 4 + p] = p < n_px ? in[p][i] : 0;
            }
        }
    }
}

template <typename feature_t, typename buffer_t, typename filter_t>
void conv2d_33cn(feature_t *output_ptr, feature_t *input_ptr, const ConvArgs &args)
{
    const int dil_x = args.c.input_dilation_x_offset;
    const int dil_y = args.c.input_dilation_y_offset;
    const int input_c_num = args.input_channel;
    const int output_c_num = args.output_channel;
    const int fy_offset_c = args.c.filter_y_offset_c;
    const int fn_offset_c = args.c.filter_n_offset_c;
    const ConvCRequant<feature_t, buffer_t> rq(args);

    // filter in sequence [N, H, W, C]
    feature_t *input_00 = input_ptr;
    feature_t *input_01 = input_00 + dil_x;
    feature_t *input_02 = input_01 + dil_x;

    feature_t *input_10 = input_00 + dil_y;
    feature_t *input_11 = input_10 + dil_x;
    feature_t *input_12 = input_11 + dil_x;

    feature_t *input_20 = input_10 + dil_y;
    feature_t *input_21 = input_20 + dil_x;
    feature_t *input_22 = input_21 + dil_x;

    const filter_t *filter_00 = static_cast<const filter_t *>(args.filter_element);
    const filter_t *filter_01 = filter_00 + input_c_num;
    const filter_t *filter_02 = filter_01 + input_c_num;

    const filter_t *filter_10 = filter_00 + fy_offset_c;
    const filter_t *filter_11 = filter_10 + input_c_num;
    const filter_t *filter_12 = filter_11 + input_c_num;

    const filter_t *filter_20 = filter_10 + fy_offset_c;
    const filter_t *filter_21 = filter_20 + input_c_num;
    const filter_t *filter_22 = filter_21 + input_c_num;

    for (int output_c = 0; output_c < output_c_num; output_c++) {
        buffer_t acc = 0;
        for (int input_c = 0; input_c < input_c_num; input_c++) {
            auto mac = [](buffer_t acc, feature_t in, filter_t w) -> buffer_t {
                return acc + static_cast<buffer_t>(static_cast<int32_t>(in) * static_cast<int32_t>(w));
            };
            acc = mac(acc, input_00[input_c], filter_00[input_c]);
            acc = mac(acc, input_01[input_c], filter_01[input_c]);
            acc = mac(acc, input_02[input_c], filter_02[input_c]);
            acc = mac(acc, input_10[input_c], filter_10[input_c]);
            acc = mac(acc, input_11[input_c], filter_11[input_c]);
            acc = mac(acc, input_12[input_c], filter_12[input_c]);
            acc = mac(acc, input_20[input_c], filter_20[input_c]);
            acc = mac(acc, input_21[input_c], filter_21[input_c]);
            acc = mac(acc, input_22[input_c], filter_22[input_c]);
        }
        filter_00 += fn_offset_c;
        filter_01 += fn_offset_c;
        filter_02 += fn_offset_c;
        filter_10 += fn_offset_c;
        filter_11 += fn_offset_c;
        filter_12 += fn_offset_c;
        filter_20 += fn_offset_c;
        filter_21 += fn_offset_c;
        filter_22 += fn_offset_c;

        output_ptr[output_c] = rq.apply(acc, output_c);
    }
}

template <typename feature_t, typename buffer_t, typename filter_t>
void conv2d_hwcn(feature_t *output_ptr, feature_t *input_ptr, const ConvArgs &args)
{
    // filter in sequence [N, H, W, C]
    const filter_t *filter_element = static_cast<const filter_t *>(args.filter_element);
    const int output_c_num = args.output_channel;
    const int fh = args.filter_height;
    const int fw = args.filter_width;
    const int input_c_num = args.input_channel;
    const int dil_x = args.c.input_dilation_x_offset;
    const int dil_y = args.c.input_dilation_y_offset;
    const int fy_offset = args.filter_y_offset;
    const int fn_offset = args.filter_n_offset;
    const ConvCRequant<feature_t, buffer_t> rq(args);

    for (int output_c = 0; output_c < output_c_num; output_c++) {
        feature_t *input_syx_dy = input_ptr;
        buffer_t acc = 0;
        for (int filter_y = 0; filter_y < fh; filter_y++) {
            feature_t *input_syx_dyx = input_syx_dy;
            for (int filter_x = 0; filter_x < fw; filter_x++) {
                for (int input_c = 0; input_c < input_c_num; input_c++) {
                    acc += static_cast<buffer_t>(static_cast<int32_t>(input_syx_dyx[input_c]) *
                                                 static_cast<int32_t>(*filter_element++));
                }
                input_syx_dyx += dil_x;
            }
            filter_element += fy_offset;
            input_syx_dy += dil_y;
        }
        filter_element += fn_offset;
        output_ptr[output_c] = rq.apply(acc, output_c);
    }
}

template void conv2d_33cn<int16_t, DL_S16_BUFFER_TYPE, int16_t>(int16_t *, int16_t *, const ConvArgs &);
template void conv2d_hwcn<int16_t, DL_S16_BUFFER_TYPE, int16_t>(int16_t *, int16_t *, const ConvArgs &);
template void conv2d_33cn<int8_t, int32_t, int8_t>(int8_t *, int8_t *, const ConvArgs &);
template void conv2d_hwcn<int8_t, int32_t, int8_t>(int8_t *, int8_t *, const ConvArgs &);
template void conv2d_33cn<int16_t, DL_S16_BUFFER_TYPE, int8_t>(int16_t *, int16_t *, const ConvArgs &);
template void conv2d_hwcn<int16_t, DL_S16_BUFFER_TYPE, int8_t>(int16_t *, int16_t *, const ConvArgs &);

static __attribute__((noinline, cold)) void conv_c_emit_row_i32_slow(
    int16_t *const out[4],
    int n_px,
    int ch,
    const int32_t *a4,
    int64_t b,
    const ConvCRequant<int16_t, DL_S16_BUFFER_TYPE> &rq)
{
    for (int p = 0; p < n_px; p++) {
        out[p][ch] = rq.apply_with_bias(static_cast<int64_t>(a4[p]), b, ch);
    }
}

static __attribute__((noinline, cold)) void conv_c_emit_row_sh_slow(int16_t *const out[4],
                                                                    int n_px,
                                                                    int ch,
                                                                    const int32_t *s4,
                                                                    const int32_t *h4,
                                                                    int64_t b,
                                                                    const ConvCRequant<int16_t, DL_S16_BUFFER_TYPE> &rq)
{
    for (int p = 0; p < n_px; p++) {
        out[p][ch] = rq.apply_with_bias(conv_c_sum_from_sh(s4[p], h4[p]), b, ch);
    }
}

template <auto MacPx4Fn>
static __attribute__((noinline)) void conv2d_1x1_px4_w8a16_chunked(const ConvArgs &args,
                                                                   int n_px,
                                                                   const int16_t *xin,
                                                                   int16_t *const out[4],
                                                                   const ConvCRequant<int16_t, DL_S16_BUFFER_TYPE> &rq)
{
    constexpr bool is_3x4 = std::is_same_v<decltype(MacPx4Fn), conv_mac_3x4_fn_t>;
    constexpr int kChStep = is_3x4 ? 3 : 2;
    const int C = args.input_channel;
    const int N = args.output_channel;
    const int8_t *f = static_cast<const int8_t *>(args.filter_element);
    const int64_t *bias = static_cast<const int64_t *>(args.bias_element);

    int oc = 0;
    for (; oc + kChStep <= N; oc += kChStep, f += kChStep * C) {
        int64_t s[kChStep * 4] = {};
        for (int base = 0; base < C; base += 256) {
            const int end = std::min(C, base + 256);
            int32_t acc[kChStep * 4];
            if constexpr (is_3x4) {
                MacPx4Fn(f + base, f + C + base, f + 2 * C + base, xin + base * 4, xin + end * 4, acc);
            } else {
                MacPx4Fn(f + base, f + C + base, xin + base * 4, xin + end * 4, acc);
            }
            for (int k = 0; k < kChStep * 4; k++) {
                s[k] += acc[k];
            }
        }
        for (int j = 0; j < kChStep; j++) {
            const int64_t b = bias ? bias[oc + j] : 0;
            for (int p = 0; p < n_px; p++) {
                out[p][oc + j] = rq.apply_with_bias(s[j * 4 + p], b, oc + j);
            }
        }
    }
    for (; oc < N; oc++, f += C) {
        int64_t s[4] = {};
        for (int base = 0; base < C; base += 256) {
            const int end = std::min(C, base + 256);
            const int16_t *xp = xin + base * 4;
            int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (int i = base; i < end; i++, xp += 4) {
                const int32_t w = f[i];
                a0 += w * xp[0], a1 += w * xp[1], a2 += w * xp[2], a3 += w * xp[3];
            }
            s[0] += a0, s[1] += a1, s[2] += a2, s[3] += a3;
        }
        const int64_t b = bias ? bias[oc] : 0;
        for (int p = 0; p < n_px; p++) {
            out[p][oc] = rq.apply_with_bias(s[p], b, oc);
        }
    }
}

template <auto MacPx4Fn>
void conv2d_1x1_px4_w8a16(const ConvArgs &args, int begin, int n_px, int16_t *xin)
{
    constexpr bool is_3x4 = std::is_same_v<decltype(MacPx4Fn), conv_mac_3x4_fn_t>;
    constexpr int kChStep = is_3x4 ? 3 : 2;
    constexpr int64_t kBiasLim = static_cast<int64_t>(1) << 29;
    int16_t *out[4] = {};
    conv_c_gather_px4<int16_t>(args, begin, n_px, xin, out);
    const int C = args.input_channel;
    const int N = args.output_channel;
    const ConvCRequant<int16_t, DL_S16_BUFFER_TYPE> rq(args);

    if (C > 256) {
        conv2d_1x1_px4_w8a16_chunked<MacPx4Fn>(args, n_px, xin, out, rq);
        return;
    }

    // |int16 * int8| <= 2^22, so C <= 256 fits in int32 with |acc| <= 2^30.
    // With |bias| <= 2^29 and shift <= 29 (or C <= 255 and shift <= 30), acc + bias + half fits in int32.
    const int8_t *f = static_cast<const int8_t *>(args.filter_element);
    const int64_t *bias = static_cast<const int64_t *>(args.bias_element);
    const bool narrow_i32 = rq.per_tensor_fast && (C <= 255 || args.mac_shift <= 29);
    const int16_t *xe = xin + C * 4;
    auto emit_row = [&](int ch, const int32_t *a4) {
        const int64_t b = bias ? bias[ch] : 0;
        if (narrow_i32 && b >= -kBiasLim && b <= kBiasLim) {
            const int32_t b32 = static_cast<int32_t>(b);
            for (int p = 0; p < n_px; p++) {
                out[p][ch] = rq.fast_i32(a4[p] + b32);
            }
        } else {
            conv_c_emit_row_i32_slow(out, n_px, ch, a4, b, rq);
        }
    };

    int oc = 0;
    for (; oc + kChStep <= N; oc += kChStep, f += kChStep * C) {
        int32_t acc[kChStep * 4];
        if constexpr (is_3x4) {
            MacPx4Fn(f, f + C, f + 2 * C, xin, xe, acc);
        } else {
            MacPx4Fn(f, f + C, xin, xe, acc);
        }
        for (int j = 0; j < kChStep; j++) {
            emit_row(oc + j, &acc[j * 4]);
        }
    }
    for (; oc < N; oc++, f += C) {
        const int16_t *xp = xin;
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int i = 0; i < C; i++, xp += 4) {
            const int32_t w = f[i];
            a0 += w * xp[0], a1 += w * xp[1], a2 += w * xp[2], a3 += w * xp[3];
        }
        const int32_t a4[4] = {a0, a1, a2, a3};
        emit_row(oc, a4);
    }
}

template <auto MacPx1Fn>
static __attribute__((noinline)) void conv2d_1x1_px1_w8a16_chunked(const ConvArgs &args,
                                                                   const int16_t *in,
                                                                   int16_t *out,
                                                                   const ConvCRequant<int16_t, DL_S16_BUFFER_TYPE> &rq)
{
    const int C = args.input_channel;
    const int N = args.output_channel;
    const int8_t *f = static_cast<const int8_t *>(args.filter_element);
    int oc = 0;
    for (; oc + 4 <= N; oc += 4, f += 4 * C) {
        int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int base = 0; base < C; base += 256) {
            const int end = std::min(C, base + 256);
            int32_t acc[4];
            MacPx1Fn(f + base, f + C + base, f + 2 * C + base, f + 3 * C + base, in + base, in + end, acc);
            s0 += acc[0], s1 += acc[1], s2 += acc[2], s3 += acc[3];
        }
        out[oc + 0] = rq.apply(s0, oc + 0);
        out[oc + 1] = rq.apply(s1, oc + 1);
        out[oc + 2] = rq.apply(s2, oc + 2);
        out[oc + 3] = rq.apply(s3, oc + 3);
    }
    for (; oc < N; oc++, f += C) {
        int64_t s = 0;
        for (int base = 0; base < C; base += 256) {
            const int end = std::min(C, base + 256);
            int32_t a = 0;
            for (int i = base; i < end; i++) {
                a += static_cast<int32_t>(in[i]) * f[i];
            }
            s += a;
        }
        out[oc] = rq.apply(s, oc);
    }
}

template <auto MacPx1Fn>
void conv2d_1x1_px1_w8a16(const ConvArgs &args, int pixel)
{
    constexpr int64_t kBiasLim = static_cast<int64_t>(1) << 29;
    const int C = args.input_channel;
    const int N = args.output_channel;
    const int width = args.output_width;
    const int y = pixel / width;
    const int x = pixel % width;
    const int16_t *in = static_cast<const int16_t *>(args.input_element) + y * args.input_stride_y_offset +
        x * args.input_stride_x_offset;
    int16_t *out = static_cast<int16_t *>(args.output_element) + y * args.output_y_offset + x * args.output_x_offset;
    const ConvCRequant<int16_t, DL_S16_BUFFER_TYPE> rq(args);

    if (C > 256) {
        conv2d_1x1_px1_w8a16_chunked<MacPx1Fn>(args, in, out, rq);
        return;
    }

    const int8_t *f = static_cast<const int8_t *>(args.filter_element);
    const int64_t *bias = static_cast<const int64_t *>(args.bias_element);
    const bool narrow_i32 = rq.per_tensor_fast && (C <= 255 || args.mac_shift <= 29);
    auto emit1 = [&](int ch, int32_t a) -> int16_t {
        const int64_t b = bias ? bias[ch] : 0;
        if (narrow_i32 && b >= -kBiasLim && b <= kBiasLim) {
            return rq.fast_i32(a + static_cast<int32_t>(b));
        }
        return rq.apply_with_bias(static_cast<int64_t>(a), b, ch);
    };
    int oc = 0;
    for (; oc + 4 <= N; oc += 4, f += 4 * C) {
        int32_t acc[4];
        MacPx1Fn(f, f + C, f + 2 * C, f + 3 * C, in, in + C, acc);
        out[oc + 0] = emit1(oc + 0, acc[0]);
        out[oc + 1] = emit1(oc + 1, acc[1]);
        out[oc + 2] = emit1(oc + 2, acc[2]);
        out[oc + 3] = emit1(oc + 3, acc[3]);
    }
    for (; oc < N; oc++, f += C) {
        int32_t a = 0;
        for (int i = 0; i < C; i++) {
            a += static_cast<int32_t>(in[i]) * f[i];
        }
        out[oc] = emit1(oc, a);
    }
}

template <auto MacPx4Fn>
static __attribute__((noinline, cold)) void conv2d_1x1_px4_s16_chunked(
    const ConvArgs &args,
    int n_px,
    const int16_t *xin,
    int16_t *const out[4],
    const ConvCRequant<int16_t, DL_S16_BUFFER_TYPE> &rq)
{
    constexpr int kChunk = 65536;
    const int C = args.input_channel;
    const int N = args.output_channel;
    const int16_t *f = static_cast<const int16_t *>(args.filter_element);
    const int64_t *bias = static_cast<const int64_t *>(args.bias_element);

    int oc = 0;
    for (; oc + 2 <= N; oc += 2, f += 2 * C) {
        int64_t r[2][4] = {};
        for (int base = 0; base < C; base += kChunk) {
            const int end = std::min(C, base + kChunk);
            int32_t sh[16];
            MacPx4Fn(f + base, f + C + base, xin + base * 4, xin + end * 4, sh);
            r[0][0] += conv_c_sum_from_sh(sh[0], sh[8]);
            r[0][1] += conv_c_sum_from_sh(sh[1], sh[9]);
            r[0][2] += conv_c_sum_from_sh(sh[2], sh[10]);
            r[0][3] += conv_c_sum_from_sh(sh[3], sh[11]);
            r[1][0] += conv_c_sum_from_sh(sh[4], sh[12]);
            r[1][1] += conv_c_sum_from_sh(sh[5], sh[13]);
            r[1][2] += conv_c_sum_from_sh(sh[6], sh[14]);
            r[1][3] += conv_c_sum_from_sh(sh[7], sh[15]);
        }
        for (int j = 0; j < 2; j++) {
            const int64_t b = bias ? bias[oc + j] : 0;
            for (int p = 0; p < n_px; p++) {
                out[p][oc + j] = rq.apply_with_bias(r[j][p], b, oc + j);
            }
        }
    }
    for (; oc < N; oc++, f += C) {
        int64_t r[4] = {};
        for (int base = 0; base < C; base += kChunk) {
            const int end = std::min(C, base + kChunk);
            const int16_t *xp = xin + base * 4;
            uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            for (int i = base; i < end; i++, xp += 4) {
                const int32_t w = f[i];
                const int32_t p0 = w * xp[0], p1 = w * xp[1], p2 = w * xp[2], p3 = w * xp[3];
                s0 += p0, s1 += p1, s2 += p2, s3 += p3;
                h0 += p0 >> 16, h1 += p1 >> 16, h2 += p2 >> 16, h3 += p3 >> 16;
            }
            r[0] += conv_c_sum_from_sh(static_cast<int32_t>(s0), h0);
            r[1] += conv_c_sum_from_sh(static_cast<int32_t>(s1), h1);
            r[2] += conv_c_sum_from_sh(static_cast<int32_t>(s2), h2);
            r[3] += conv_c_sum_from_sh(static_cast<int32_t>(s3), h3);
        }
        const int64_t b = bias ? bias[oc] : 0;
        for (int p = 0; p < n_px; p++) {
            out[p][oc] = rq.apply_with_bias(r[p], b, oc);
        }
    }
}

template <auto MacPx4Fn>
void conv2d_1x1_px4_s16(const ConvArgs &args, int begin, int n_px, int16_t *xin)
{
    constexpr int kChunk = 65536;
    constexpr int64_t kBiasLim = static_cast<int64_t>(1) << 29;
    int16_t *out[4] = {};
    conv_c_gather_px4<int16_t>(args, begin, n_px, xin, out);
    const int C = args.input_channel;
    const int N = args.output_channel;
    const ConvCRequant<int16_t, DL_S16_BUFFER_TYPE> rq(args);

    if (C > kChunk) {
        conv2d_1x1_px4_s16_chunked<MacPx4Fn>(args, n_px, xin, out, rq);
        return;
    }

    // For C <= 16384 terms, h * 2^16 <= sum < (h + C) * 2^16. When h in [-16384, 16384 - C],
    // sum is in [-2^30, 2^30 - 1] and equals (int32_t)s directly, bypassing 64-bit reconstruction.
    const int16_t *f = static_cast<const int16_t *>(args.filter_element);
    const int64_t *bias = static_cast<const int64_t *>(args.bias_element);
    const bool fast_h = rq.per_tensor_fast && C <= 16384;
    const uint32_t h_limit = (C <= 16384) ? static_cast<uint32_t>(32768 - C) : 0u;
    const int16_t *xe = xin + C * 4;
    auto emit_sh_row = [&](int ch, const int32_t *s4, const int32_t *h4) {
        const int64_t b = bias ? bias[ch] : 0;
        if (fast_h && b >= -kBiasLim && b <= kBiasLim) {
            const int32_t b32 = static_cast<int32_t>(b);
            for (int p = 0; p < n_px; p++) {
                out[p][ch] = (static_cast<uint32_t>(h4[p]) + 16384u <= h_limit) ? rq.fast_i32(s4[p] + b32)
                                                                                : rq.slow_sh(s4[p], h4[p], ch);
            }
        } else {
            conv_c_emit_row_sh_slow(out, n_px, ch, s4, h4, b, rq);
        }
    };

    int oc = 0;
    for (; oc + 2 <= N; oc += 2, f += 2 * C) {
        int32_t sh[16];
        MacPx4Fn(f, f + C, xin, xe, sh);
        emit_sh_row(oc + 0, &sh[0], &sh[8]);
        emit_sh_row(oc + 1, &sh[4], &sh[12]);
    }
    for (; oc < N; oc++, f += C) {
        const int16_t *xp = xin;
        uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
        for (int i = 0; i < C; i++, xp += 4) {
            const int32_t w = f[i];
            const int32_t p0 = w * xp[0], p1 = w * xp[1], p2 = w * xp[2], p3 = w * xp[3];
            s0 += p0, s1 += p1, s2 += p2, s3 += p3;
            h0 += p0 >> 16, h1 += p1 >> 16, h2 += p2 >> 16, h3 += p3 >> 16;
        }
        const int32_t s4[4] = {
            static_cast<int32_t>(s0), static_cast<int32_t>(s1), static_cast<int32_t>(s2), static_cast<int32_t>(s3)};
        const int32_t h4[4] = {h0, h1, h2, h3};
        emit_sh_row(oc, s4, h4);
    }
}

template <auto MacPx1Fn>
static __attribute__((noinline, cold)) void conv2d_1x1_px1_s16_chunked(
    const ConvArgs &args, const int16_t *in, int16_t *out, const ConvCRequant<int16_t, DL_S16_BUFFER_TYPE> &rq)
{
    constexpr int kChunk = 65536;
    const int C = args.input_channel;
    const int N = args.output_channel;
    const int16_t *f = static_cast<const int16_t *>(args.filter_element);
    int oc = 0;
    for (; oc + 4 <= N; oc += 4, f += 4 * C) {
        int64_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;
        for (int base = 0; base < C; base += kChunk) {
            const int end = std::min(C, base + kChunk);
            int32_t sh[8];
            MacPx1Fn(f + base, f + C + base, f + 2 * C + base, f + 3 * C + base, in + base, in + end, sh);
            r0 += conv_c_sum_from_sh(sh[0], sh[4]);
            r1 += conv_c_sum_from_sh(sh[1], sh[5]);
            r2 += conv_c_sum_from_sh(sh[2], sh[6]);
            r3 += conv_c_sum_from_sh(sh[3], sh[7]);
        }
        out[oc + 0] = rq.apply(r0, oc + 0);
        out[oc + 1] = rq.apply(r1, oc + 1);
        out[oc + 2] = rq.apply(r2, oc + 2);
        out[oc + 3] = rq.apply(r3, oc + 3);
    }
    for (; oc < N; oc++, f += C) {
        int64_t r = 0;
        for (int base = 0; base < C; base += kChunk) {
            const int end = std::min(C, base + kChunk);
            uint32_t s = 0;
            int32_t h = 0;
            for (int i = base; i < end; i++) {
                const int32_t p = static_cast<int32_t>(in[i]) * f[i];
                s += p, h += p >> 16;
            }
            r += conv_c_sum_from_sh(static_cast<int32_t>(s), h);
        }
        out[oc] = rq.apply(r, oc);
    }
}

template <auto MacPx1Fn>
void conv2d_1x1_px1_s16(const ConvArgs &args, int pixel)
{
    constexpr int kChunk = 65536;
    constexpr int64_t kBiasLim = static_cast<int64_t>(1) << 29;
    const int C = args.input_channel;
    const int N = args.output_channel;
    const int width = args.output_width;
    const int y = pixel / width;
    const int x = pixel % width;
    const int16_t *in = static_cast<const int16_t *>(args.input_element) + y * args.input_stride_y_offset +
        x * args.input_stride_x_offset;
    int16_t *out = static_cast<int16_t *>(args.output_element) + y * args.output_y_offset + x * args.output_x_offset;
    const ConvCRequant<int16_t, DL_S16_BUFFER_TYPE> rq(args);

    if (C > kChunk) {
        conv2d_1x1_px1_s16_chunked<MacPx1Fn>(args, in, out, rq);
        return;
    }

    const int16_t *f = static_cast<const int16_t *>(args.filter_element);
    const int64_t *bias = static_cast<const int64_t *>(args.bias_element);
    const bool fast_h = rq.per_tensor_fast && C <= 16384;
    const uint32_t h_limit = (C <= 16384) ? static_cast<uint32_t>(32768 - C) : 0u;
    auto emit1 = [&](int ch, int32_t s, int32_t h) -> int16_t {
        const int64_t b = bias ? bias[ch] : 0;
        if (fast_h && b >= -kBiasLim && b <= kBiasLim && static_cast<uint32_t>(h) + 16384u <= h_limit) {
            return rq.fast_i32(s + static_cast<int32_t>(b));
        }
        return rq.slow_sh(s, h, ch);
    };
    int oc = 0;
    for (; oc + 4 <= N; oc += 4, f += 4 * C) {
        int32_t sh[8];
        MacPx1Fn(f, f + C, f + 2 * C, f + 3 * C, in, in + C, sh);
        out[oc + 0] = emit1(oc + 0, sh[0], sh[4]);
        out[oc + 1] = emit1(oc + 1, sh[1], sh[5]);
        out[oc + 2] = emit1(oc + 2, sh[2], sh[6]);
        out[oc + 3] = emit1(oc + 3, sh[3], sh[7]);
    }
    for (; oc < N; oc++, f += C) {
        uint32_t s = 0;
        int32_t h = 0;
        for (int i = 0; i < C; i++) {
            const int32_t p = static_cast<int32_t>(in[i]) * f[i];
            s += p, h += p >> 16;
        }
        out[oc] = emit1(oc, static_cast<int32_t>(s), h);
    }
}

template <auto MacPx4Fn>
void conv2d_1x1_px4_s8(const ConvArgs &args, int begin, int n_px, int16_t *xin)
{
    constexpr bool is_3x4 = std::is_same_v<decltype(MacPx4Fn), conv_mac_3x4_fn_t>;
    constexpr int kChStep = is_3x4 ? 3 : 2;
    int8_t *out[4] = {};
    conv_c_gather_px4<int8_t>(args, begin, n_px, xin, out);
    const int C = args.input_channel;
    const int N = args.output_channel;
    const int8_t *f = static_cast<const int8_t *>(args.filter_element);
    const int32_t *bias = static_cast<const int32_t *>(args.bias_element);
    const int16_t *xe = xin + C * 4;
    const ConvCRequant<int8_t, int32_t> rq(args);

    auto emit_row = [&](int ch, const int32_t *a4) {
        const int32_t b = bias ? bias[ch] : 0;
        if (rq.per_tensor_fast) {
            for (int p = 0; p < n_px; p++) {
                out[p][ch] = rq.fast_i32(a4[p] + b);
            }
        } else {
            for (int p = 0; p < n_px; p++) {
                out[p][ch] = rq.slow_biased(a4[p] + b, ch);
            }
        }
    };

    int oc = 0;
    for (; oc + kChStep <= N; oc += kChStep, f += kChStep * C) {
        int32_t a[kChStep * 4];
        if constexpr (is_3x4) {
            MacPx4Fn(f, f + C, f + 2 * C, xin, xe, a);
        } else {
            MacPx4Fn(f, f + C, xin, xe, a);
        }
        for (int j = 0; j < kChStep; j++) {
            emit_row(oc + j, &a[j * 4]);
        }
    }
    for (; oc < N; oc++, f += C) {
        const int16_t *xp = xin;
        int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (int i = 0; i < C; i++, xp += 4) {
            const int32_t w = f[i];
            a0 += w * xp[0], a1 += w * xp[1], a2 += w * xp[2], a3 += w * xp[3];
        }
        const int32_t a[4] = {a0, a1, a2, a3};
        emit_row(oc, a);
    }
}

template <auto MacPx1Fn>
void conv2d_1x1_px1_s8(const ConvArgs &args, int pixel)
{
    const int C = args.input_channel;
    const int N = args.output_channel;
    const int width = args.output_width;
    const int y = pixel / width;
    const int x = pixel % width;
    const int8_t *in = static_cast<const int8_t *>(args.input_element) + y * args.input_stride_y_offset +
        x * args.input_stride_x_offset;
    int8_t *out = static_cast<int8_t *>(args.output_element) + y * args.output_y_offset + x * args.output_x_offset;
    const int8_t *f = static_cast<const int8_t *>(args.filter_element);
    const ConvCRequant<int8_t, int32_t> rq(args);

    int oc = 0;
    for (; oc + 4 <= N; oc += 4, f += 4 * C) {
        int32_t a[4];
        MacPx1Fn(f, f + C, f + 2 * C, f + 3 * C, in, in + C, a);
        out[oc + 0] = rq.apply(a[0], oc + 0);
        out[oc + 1] = rq.apply(a[1], oc + 1);
        out[oc + 2] = rq.apply(a[2], oc + 2);
        out[oc + 3] = rq.apply(a[3], oc + 3);
    }
    for (; oc < N; oc++, f += C) {
        int32_t a = 0;
        for (int i = 0; i < C; i++) {
            a += in[i] * f[i];
        }
        out[oc] = rq.apply(a, oc);
    }
}

template void conv2d_1x1_px4_s8<&dl_c_w8a16_conv2d_mac_3x4>(const ConvArgs &, int, int, int16_t *);
template void conv2d_1x1_px1_s8<&dl_c_s8_conv2d_mac_4x1>(const ConvArgs &, int);
template void conv2d_1x1_px4_w8a16<&dl_c_w8a16_conv2d_mac_3x4>(const ConvArgs &, int, int, int16_t *);
template void conv2d_1x1_px1_w8a16<&dl_c_w8a16_conv2d_mac_4x1>(const ConvArgs &, int);
template void conv2d_1x1_px4_s16<&dl_c_s16_conv2d_mac_2x4>(const ConvArgs &, int, int, int16_t *);
template void conv2d_1x1_px1_s16<&dl_c_s16_conv2d_mac_4x1>(const ConvArgs &, int);

#if defined(__riscv) && !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
template void conv2d_1x1_px4_s8<&dl_riscv_w8a16_conv2d_mac_3x4>(const ConvArgs &, int, int, int16_t *);
template void conv2d_1x1_px1_s8<&dl_riscv_s8_conv2d_mac_4x1>(const ConvArgs &, int);
template void conv2d_1x1_px4_w8a16<&dl_riscv_w8a16_conv2d_mac_3x4>(const ConvArgs &, int, int, int16_t *);
template void conv2d_1x1_px1_w8a16<&dl_riscv_w8a16_conv2d_mac_4x1>(const ConvArgs &, int);
template void conv2d_1x1_px4_s16<&dl_riscv_s16_conv2d_mac_2x4>(const ConvArgs &, int, int, int16_t *);
template void conv2d_1x1_px1_s16<&dl_riscv_s16_conv2d_mac_4x1>(const ConvArgs &, int);
#elif defined(__XTENSA__) && !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
template void conv2d_1x1_px4_s8<&dl_xtensa_w8a16_conv2d_mac_2x4>(const ConvArgs &, int, int, int16_t *);
template void conv2d_1x1_px1_s8<&dl_xtensa_s8_conv2d_mac_4x1>(const ConvArgs &, int);
template void conv2d_1x1_px4_w8a16<&dl_xtensa_w8a16_conv2d_mac_2x4>(const ConvArgs &, int, int, int16_t *);
template void conv2d_1x1_px1_w8a16<&dl_xtensa_w8a16_conv2d_mac_4x1>(const ConvArgs &, int);
#endif

template <typename feature_t, typename buffer_t>
void depthwise_conv2d_33c1(feature_t *output_ptr, feature_t *input_ptr, const ConvArgs &args)
{
    const int fy_offset_c = args.c.filter_y_offset_c;
    const int input_c_num = args.input_channel;
    const int dil_y = args.c.input_dilation_y_offset;
    const int dil_x = args.c.input_dilation_x_offset;
    const ConvCRequant<feature_t, buffer_t> rq(args);

    const feature_t *f00 = static_cast<const feature_t *>(args.filter_element);
    const feature_t *f01 = f00 + input_c_num;
    const feature_t *f02 = f01 + input_c_num;
    const feature_t *f10 = f00 + fy_offset_c;
    const feature_t *f11 = f10 + input_c_num;
    const feature_t *f12 = f11 + input_c_num;
    const feature_t *f20 = f10 + fy_offset_c;
    const feature_t *f21 = f20 + input_c_num;
    const feature_t *f22 = f21 + input_c_num;

    const feature_t *in00 = input_ptr;
    const feature_t *in01 = in00 + dil_x;
    const feature_t *in02 = in01 + dil_x;
    const feature_t *in10 = in00 + dil_y;
    const feature_t *in11 = in10 + dil_x;
    const feature_t *in12 = in11 + dil_x;
    const feature_t *in20 = in10 + dil_y;
    const feature_t *in21 = in20 + dil_x;
    const feature_t *in22 = in21 + dil_x;

    for (int input_c = 0; input_c < input_c_num; input_c++) {
        auto mac = [](buffer_t acc, feature_t in, feature_t w) -> buffer_t {
            return acc + static_cast<buffer_t>(static_cast<int32_t>(in) * static_cast<int32_t>(w));
        };
        buffer_t acc = 0;
        acc = mac(acc, in00[input_c], f00[input_c]);
        acc = mac(acc, in01[input_c], f01[input_c]);
        acc = mac(acc, in02[input_c], f02[input_c]);
        acc = mac(acc, in10[input_c], f10[input_c]);
        acc = mac(acc, in11[input_c], f11[input_c]);
        acc = mac(acc, in12[input_c], f12[input_c]);
        acc = mac(acc, in20[input_c], f20[input_c]);
        acc = mac(acc, in21[input_c], f21[input_c]);
        acc = mac(acc, in22[input_c], f22[input_c]);
        output_ptr[input_c] = rq.apply(acc, input_c);
    }
}

template <typename feature_t, typename buffer_t>
void depthwise_conv2d_hwc1(feature_t *output_ptr, feature_t *input_ptr, const ConvArgs &args)
{
    const feature_t *filter_base = static_cast<const feature_t *>(args.filter_element);
    const int fh = args.filter_height;
    const int fw = args.filter_width;
    const int input_c_num = args.input_channel;
    const int dil_x = args.c.input_dilation_x_offset;
    const int dil_y = args.c.input_dilation_y_offset;
    const int fy_offset = args.filter_y_offset;
    const ConvCRequant<feature_t, buffer_t> rq(args);

    for (int input_c = 0; input_c < input_c_num; input_c++) {
        buffer_t acc = 0;
        const feature_t *in_y = input_ptr + input_c;
        const feature_t *w_y = filter_base + input_c;
        for (int filter_y = 0; filter_y < fh; filter_y++) {
            const feature_t *in_yx = in_y;
            for (int filter_x = 0; filter_x < fw; filter_x++) {
                acc += static_cast<buffer_t>(static_cast<int32_t>(*in_yx) * static_cast<int32_t>(*w_y));
                in_yx += dil_x;
                w_y += input_c_num;
            }
            w_y += fy_offset;
            in_y += dil_y;
        }
        output_ptr[input_c] = rq.apply(acc, input_c);
    }
}

template void depthwise_conv2d_33c1<int16_t, DL_S16_BUFFER_TYPE>(int16_t *, int16_t *, const ConvArgs &);
template void depthwise_conv2d_hwc1<int16_t, DL_S16_BUFFER_TYPE>(int16_t *, int16_t *, const ConvArgs &);
template void depthwise_conv2d_33c1<int8_t, int32_t>(int8_t *, int8_t *, const ConvArgs &);
template void depthwise_conv2d_hwc1<int8_t, int32_t>(int8_t *, int8_t *, const ConvArgs &);

static __attribute__((noinline, cold)) void dwconv_4ch_s16_slow(const ConvArgs &args,
                                                                const ConvCRequant<int16_t, DL_S16_BUFFER_TYPE> &rq)
{
    const int16_t *in_base = static_cast<const int16_t *>(args.input_element);
    int16_t *out_base = static_cast<int16_t *>(args.output_element);
    const int16_t *filter = static_cast<const int16_t *>(args.filter_element);
    const int height = args.output_height;
    const int width = args.output_width;
    const int C = args.input_channel;
    const int kh = args.filter_height;
    const int kw = args.filter_width;
    const int dil_y = args.c.input_dilation_y_offset;
    const int dil_x = args.c.input_dilation_x_offset;

    for (int y = 0; y < height; y++) {
        const int16_t *in = in_base + y * args.input_stride_y_offset;
        int16_t *out = out_base + y * args.output_y_offset;
        for (int x = 0; x < width; x++, in += args.input_stride_x_offset, out += args.output_x_offset) {
            int c = 0;
            for (; c + 4 <= C; c += 4) {
                uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
                const int16_t *w = filter + c;
                const int16_t *in_y = in + c;
                for (int fy = 0; fy < kh; fy++, in_y += dil_y) {
                    const int16_t *xp = in_y;
                    for (int fx = 0; fx < kw; fx++, xp += dil_x, w += C) {
                        const int32_t p0 = static_cast<int32_t>(xp[0]) * w[0];
                        const int32_t p1 = static_cast<int32_t>(xp[1]) * w[1];
                        const int32_t p2 = static_cast<int32_t>(xp[2]) * w[2];
                        const int32_t p3 = static_cast<int32_t>(xp[3]) * w[3];
                        s0 += p0, s1 += p1, s2 += p2, s3 += p3;
                        h0 += p0 >> 16, h1 += p1 >> 16, h2 += p2 >> 16, h3 += p3 >> 16;
                    }
                }
                out[c] = rq.slow_sh(static_cast<int32_t>(s0), h0, c);
                out[c + 1] = rq.slow_sh(static_cast<int32_t>(s1), h1, c + 1);
                out[c + 2] = rq.slow_sh(static_cast<int32_t>(s2), h2, c + 2);
                out[c + 3] = rq.slow_sh(static_cast<int32_t>(s3), h3, c + 3);
            }
            for (; c < C; c++) {
                uint32_t s = 0;
                int32_t h = 0;
                const int16_t *w = filter + c;
                const int16_t *in_y = in + c;
                for (int fy = 0; fy < kh; fy++, in_y += dil_y) {
                    const int16_t *xp = in_y;
                    for (int fx = 0; fx < kw; fx++, xp += dil_x, w += C) {
                        const int32_t p = static_cast<int32_t>(xp[0]) * w[0];
                        s += p, h += p >> 16;
                    }
                }
                out[c] = rq.slow_sh(static_cast<int32_t>(s), h, c);
            }
        }
    }
}

// Whole-map 4-channel-unrolled int16 depthwise conv kernel. Requantizes in 32-bit registers
// when shift and bias satisfy the narrow bound, bit-exact with depthwise_conv2d_hwc1.
void depthwise_conv2d_4ch_s16(const ConvArgs &args)
{
    constexpr int kMaxTaps = 64;
    constexpr int64_t kBiasLim = static_cast<int64_t>(1) << 29;
    const int height = args.output_height;
    const int width = args.output_width;
    const int C = args.input_channel;
    const int kh = args.filter_height;
    const int kw = args.filter_width;
    if (kh <= 0 || kw <= 0 || height <= 0 || width <= 0 || C <= 0) {
        return;
    }

    const int taps = kh * kw;
    const ConvCRequant<int16_t, DL_S16_BUFFER_TYPE> rq(args);
    const int64_t *bias = static_cast<const int64_t *>(args.bias_element);
    bool narrow = rq.per_tensor_fast && taps <= kMaxTaps;
    if (narrow && bias) {
        for (int c = 0; c < C; c++) {
            if (bias[c] < -kBiasLim || bias[c] > kBiasLim) {
                narrow = false;
                break;
            }
        }
    }
    if (!narrow) {
        dwconv_4ch_s16_slow(args, rq);
        return;
    }

    int offsets[kMaxTaps];
    const int dil_y = args.c.input_dilation_y_offset;
    const int dil_x = args.c.input_dilation_x_offset;
    for (int fy = 0, t = 0; fy < kh; fy++) {
        for (int fx = 0; fx < kw; fx++, t++) {
            offsets[t] = (fy * dil_y + fx * dil_x) * static_cast<int>(sizeof(int16_t));
        }
    }

    const uint32_t h_limit = static_cast<uint32_t>(32768 - taps);
    const int16_t *in_base = static_cast<const int16_t *>(args.input_element);
    int16_t *out_base = static_cast<int16_t *>(args.output_element);
    const int16_t *filter = static_cast<const int16_t *>(args.filter_element);
    auto requant = [&](int32_t s, int32_t h, int c) -> int16_t {
        if (static_cast<uint32_t>(h) + 16384u <= h_limit) {
            const int32_t b32 = bias ? static_cast<int32_t>(bias[c]) : 0;
            return rq.fast_i32(s + b32);
        }
        return rq.slow_sh(s, h, c);
    };

    for (int y = 0; y < height; y++) {
        const int16_t *in = in_base + y * args.input_stride_y_offset;
        int16_t *out = out_base + y * args.output_y_offset;
        for (int x = 0; x < width; x++, in += args.input_stride_x_offset, out += args.output_x_offset) {
            int c = 0;
            for (; c + 4 <= C; c += 4) {
                uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                int32_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
                const int16_t *w = filter + c;
                const char *xc = reinterpret_cast<const char *>(in + c);
                for (int t = 0; t < taps; t++, w += C) {
                    const int16_t *xp = reinterpret_cast<const int16_t *>(xc + offsets[t]);
                    const int32_t p0 = static_cast<int32_t>(xp[0]) * w[0];
                    const int32_t p1 = static_cast<int32_t>(xp[1]) * w[1];
                    const int32_t p2 = static_cast<int32_t>(xp[2]) * w[2];
                    const int32_t p3 = static_cast<int32_t>(xp[3]) * w[3];
                    s0 += p0, s1 += p1, s2 += p2, s3 += p3;
                    h0 += p0 >> 16, h1 += p1 >> 16, h2 += p2 >> 16, h3 += p3 >> 16;
                }
                out[c] = requant(static_cast<int32_t>(s0), h0, c);
                out[c + 1] = requant(static_cast<int32_t>(s1), h1, c + 1);
                out[c + 2] = requant(static_cast<int32_t>(s2), h2, c + 2);
                out[c + 3] = requant(static_cast<int32_t>(s3), h3, c + 3);
            }
            for (; c < C; c++) {
                uint32_t s = 0;
                int32_t h = 0;
                const int16_t *w = filter + c;
                const char *xc = reinterpret_cast<const char *>(in + c);
                for (int t = 0; t < taps; t++, w += C) {
                    const int32_t p = static_cast<int32_t>(*reinterpret_cast<const int16_t *>(xc + offsets[t])) * w[0];
                    s += p, h += p >> 16;
                }
                out[c] = requant(static_cast<int32_t>(s), h, c);
            }
        }
    }
}

static __attribute__((noinline, cold)) void dwconv_4ch_s8_slow(const ConvArgs &args,
                                                               const ConvCRequant<int8_t, int32_t> &rq)
{
    const int8_t *in_base = static_cast<const int8_t *>(args.input_element);
    int8_t *out_base = static_cast<int8_t *>(args.output_element);
    const int8_t *filter = static_cast<const int8_t *>(args.filter_element);
    const int height = args.output_height;
    const int width = args.output_width;
    const int C = args.input_channel;
    const int kh = args.filter_height;
    const int kw = args.filter_width;
    const int dil_y = args.c.input_dilation_y_offset;
    const int dil_x = args.c.input_dilation_x_offset;

    for (int y = 0; y < height; y++) {
        const int8_t *in = in_base + y * args.input_stride_y_offset;
        int8_t *out = out_base + y * args.output_y_offset;
        for (int x = 0; x < width; x++, in += args.input_stride_x_offset, out += args.output_x_offset) {
            int c = 0;
            for (; c + 4 <= C; c += 4) {
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                const int8_t *w = filter + c;
                const int8_t *in_y = in + c;
                for (int fy = 0; fy < kh; fy++, in_y += dil_y) {
                    const int8_t *xp = in_y;
                    for (int fx = 0; fx < kw; fx++, xp += dil_x, w += C) {
                        a0 += xp[0] * w[0], a1 += xp[1] * w[1], a2 += xp[2] * w[2], a3 += xp[3] * w[3];
                    }
                }
                out[c] = rq.apply(a0, c);
                out[c + 1] = rq.apply(a1, c + 1);
                out[c + 2] = rq.apply(a2, c + 2);
                out[c + 3] = rq.apply(a3, c + 3);
            }
            for (; c < C; c++) {
                int32_t a = 0;
                const int8_t *w = filter + c;
                const int8_t *in_y = in + c;
                for (int fy = 0; fy < kh; fy++, in_y += dil_y) {
                    const int8_t *xp = in_y;
                    for (int fx = 0; fx < kw; fx++, xp += dil_x, w += C) {
                        a += xp[0] * w[0];
                    }
                }
                out[c] = rq.apply(a, c);
            }
        }
    }
}

// Whole-map 4-channel-unrolled int8 depthwise conv kernel with in-register requantization.
void depthwise_conv2d_4ch_s8(const ConvArgs &args)
{
    constexpr int kMaxTaps = 64;
    const int height = args.output_height;
    const int width = args.output_width;
    const int C = args.input_channel;
    const int kh = args.filter_height;
    const int kw = args.filter_width;
    if (kh <= 0 || kw <= 0 || height <= 0 || width <= 0 || C <= 0) {
        return;
    }

    const int taps = kh * kw;
    const ConvCRequant<int8_t, int32_t> rq(args);
    if (!rq.per_tensor_fast || taps > kMaxTaps) {
        dwconv_4ch_s8_slow(args, rq);
        return;
    }

    int offsets[kMaxTaps];
    const int dil_y = args.c.input_dilation_y_offset;
    const int dil_x = args.c.input_dilation_x_offset;
    for (int fy = 0, t = 0; fy < kh; fy++) {
        for (int fx = 0; fx < kw; fx++, t++) {
            offsets[t] = fy * dil_y + fx * dil_x;
        }
    }

    const int8_t *in_base = static_cast<const int8_t *>(args.input_element);
    int8_t *out_base = static_cast<int8_t *>(args.output_element);
    const int8_t *filter = static_cast<const int8_t *>(args.filter_element);
    const int32_t *bias = static_cast<const int32_t *>(args.bias_element);

    for (int y = 0; y < height; y++) {
        const int8_t *in = in_base + y * args.input_stride_y_offset;
        int8_t *out = out_base + y * args.output_y_offset;
        for (int x = 0; x < width; x++, in += args.input_stride_x_offset, out += args.output_x_offset) {
            int c = 0;
            for (; c + 4 <= C; c += 4) {
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                const int8_t *w = filter + c;
                const int8_t *xc = in + c;
                for (int t = 0; t < taps; t++, w += C) {
                    const int8_t *xp = xc + offsets[t];
                    a0 += xp[0] * w[0], a1 += xp[1] * w[1], a2 += xp[2] * w[2], a3 += xp[3] * w[3];
                }
                if (bias) {
                    a0 += bias[c];
                    a1 += bias[c + 1];
                    a2 += bias[c + 2];
                    a3 += bias[c + 3];
                }
                out[c] = rq.fast_i32(a0);
                out[c + 1] = rq.fast_i32(a1);
                out[c + 2] = rq.fast_i32(a2);
                out[c + 3] = rq.fast_i32(a3);
            }
            for (; c < C; c++) {
                int32_t a = 0;
                const int8_t *w = filter + c;
                const int8_t *xc = in + c;
                for (int t = 0; t < taps; t++, w += C) {
                    a += xc[offsets[t]] * w[0];
                }
                if (bias) {
                    a += bias[c];
                }
                out[c] = rq.fast_i32(a);
            }
        }
    }
}

} // namespace base
} // namespace dl

#endif // !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
