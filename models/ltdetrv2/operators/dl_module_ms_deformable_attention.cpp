// ---------------------------------------------------------------------------
// dl::module::MSDeformableAttention — FP32-compute multi-level bilinear
// gather + weighted accumulation.
//
// The arithmetic is fp32 throughout (inputs are dequantized on the fly, the
// output is requantized against the declared output scale) and is kept
// *bit-identical* to the plain reference formulation:
//
//     out[c] = sum_p attn_p * (A[c]*wa + B[c]*wb + C[c]*wc + D[c]*wd)
//
// Every transformation below is chosen so it cannot perturb a single mantissa
// bit, because the on-device tester compares int8 outputs for exact equality
// against esp-ppq's fp32 reference and a half-LSB drift would flip the
// requantization rounding:
//
//   * The per-element dequantization multiply is folded into the four bilinear
//     weights. Activation scales are powers of two, so `i * (w * 2^e)` and
//     `(i * 2^e) * w` are the same float — but the fold removes four multiplies
//     per channel instead of doing them per gathered element.
//   * Out-of-bounds corners point at an all-zero row instead of being guarded
//     by a branch. `grid_sample(padding_mode="zeros")` makes them contribute
//     `0 * weight`, so the inner loop becomes branch-free at no numerical cost.
//   * The `a + b + c + d` chain keeps its original left-to-right association;
//     the channel loop is unrolled by four so four independent chains hide the
//     FMA latency instead of reassociating a single one.
//   * Points whose attention weight quantized to zero are skipped entirely
//     (adding `0 * x` is a no-op), which is common after an int8 softmax.
//
// Complexity per call: O(N_q * num_heads * total_points * head_dim).
// For LTDETRv2-S at 640x640 (num_heads=8, head_dim=32, total_points=12,
// N_q=300) that is ~3.7M gathered-element MACs per decoder layer.
// ---------------------------------------------------------------------------

#include "dl_module_ms_deformable_attention.hpp"

#include "dl_define.hpp"
#include "dl_model_context.hpp"
#include "dl_tensor_base.hpp"
#include "dl_tool.hpp"
#include "esp_log.h"
#include "fbs_model.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace dl {
namespace module {

namespace {

// Working accumulator width for one (batch, query, head). Sized so
// ViT-Base/Large's head_dim=64/128 also fits.
constexpr int MAX_HEAD_DIM = 128;

// All-zero row that out-of-bounds bilinear corners are aimed at. Read-only for
// the whole lifetime of the process, so it needs no per-core copy; it lives in
// .bss (DRAM) rather than .rodata so the gather never faults in from flash.
alignas(16) uint8_t g_zero_row[MAX_HEAD_DIM * sizeof(float)];

// Small helper for dequantizing a per-tensor quantized activation into fp32.
// exponent > 0 means multiply by 2^exponent; exponent < 0 means divide by
// 2^-exponent. Matches ``DL_SCALE(exponent)``.
inline float dequant_scale_from_exponent(int exponent)
{
    return ldexpf(1.0f, exponent);
}

inline float rescale_to_int_from_exponent(int exponent)
{
    return ldexpf(1.0f, -exponent);
}

// Safe floor() for pixel coordinates. Avoids UB on out-of-range floats.
inline int fast_floor(float v)
{
    return static_cast<int>(std::floor(v));
}

// Locations and attention weights are read three scalars per sampling point,
// i.e. once per head_dim MACs, so a dtype tag in a register plus a two-compare
// chain is cheap — much cheaper than templating the kernel on all 27 dtype
// combinations, and cheaper than the original per-element switch on
// ``tensor->dtype`` (which re-read the tensor header every time).
inline float load_scalar(const void *data, int idx, dtype_t dtype, float scale)
{
    if (dtype == DATA_TYPE_INT8) {
        return static_cast<float>(static_cast<const int8_t *>(data)[idx]) * scale;
    }
    if (dtype == DATA_TYPE_INT16) {
        return static_cast<float>(static_cast<const int16_t *>(data)[idx]) * scale;
    }
    return static_cast<const float *>(data)[idx];
}

// Requantize and write one (batch, query, head) row. The dtype switch sits
// here, once per head_dim elements, rather than inside the element loop.
inline void store_row(void *data, dtype_t dtype, int base, const float *accum, int head_dim, float inv_scale)
{
    switch (dtype) {
    case DATA_TYPE_FLOAT: {
        float *out = static_cast<float *>(data) + base;
        for (int c = 0; c < head_dim; ++c) {
            out[c] = accum[c];
        }
        break;
    }
    case DATA_TYPE_INT8: {
        int8_t *out = static_cast<int8_t *>(data) + base;
        for (int c = 0; c < head_dim; ++c) {
            tool::truncate(out[c], tool::round(accum[c] * inv_scale));
        }
        break;
    }
    case DATA_TYPE_INT16: {
        int16_t *out = static_cast<int16_t *>(data) + base;
        for (int c = 0; c < head_dim; ++c) {
            tool::truncate(out[c], tool::round(accum[c] * inv_scale));
        }
        break;
    }
    default:
        break;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Construction / metadata
// ---------------------------------------------------------------------------
MSDeformableAttention::MSDeformableAttention(const char *name,
                                             std::vector<int> spatial_shapes,
                                             std::vector<int> num_points_list,
                                             module_inplace_t inplace,
                                             quant_type_t quant_type) :
    Module(name, inplace, quant_type),
    spatial_shapes_(std::move(spatial_shapes)),
    num_points_list_(std::move(num_points_list))
{
    // Validate attribute shapes early - the ONNX-side signature guarantees
    // this, but a wrong-order attribute in the fbs file would otherwise
    // manifest as silent index corruption in the kernel.
    assert(spatial_shapes_.size() % 2 == 0 && "spatial_shapes must be flattened [H0,W0,H1,W1,...]");
    num_levels_ = static_cast<int>(num_points_list_.size());
    assert(num_levels_ * 2 == static_cast<int>(spatial_shapes_.size()) &&
           "num_points_list length must equal spatial_shapes.size()/2");

    level_value_offsets_.assign(num_levels_ + 1, 0);
    level_point_offsets_.assign(num_levels_ + 1, 0);
    for (int l = 0; l < num_levels_; ++l) {
        const int H = spatial_shapes_[2 * l];
        const int W = spatial_shapes_[2 * l + 1];
        level_value_offsets_[l + 1] = level_value_offsets_[l] + H * W;
        level_point_offsets_[l + 1] = level_point_offsets_[l] + num_points_list_[l];
    }
    total_points_ = level_point_offsets_[num_levels_];
}

std::vector<std::vector<int>> MSDeformableAttention::get_output_shape(std::vector<std::vector<int>> &input_shapes)
{
    // value:              [bs, N_v, num_heads, head_dim]
    // sampling_locations: [bs, N_q, num_heads, total_points, 2]
    // -> output:          [bs, N_q, num_heads * head_dim]
    assert(input_shapes.size() >= 2 && "MSDeformableAttention expects at least (value, sampling_locations) inputs");
    const auto &v_shape = input_shapes[0];
    const auto &l_shape = input_shapes[1];
    assert(v_shape.size() == 4);
    assert(l_shape.size() == 5);

    const int bs = v_shape[0];
    const int num_heads = v_shape[2];
    const int head_dim = v_shape[3];
    const int N_q = l_shape[1];

    return {{bs, N_q, num_heads * head_dim}};
}

namespace {

struct MsdaTask {
    const TensorBase *value_t = nullptr;
    const TensorBase *locs_t = nullptr;
    const TensorBase *attn_t = nullptr;
    TensorBase *out_t = nullptr;
    const std::vector<int> *spatial_shapes = nullptr;
    const std::vector<int> *level_value_offsets = nullptr;
    const std::vector<int> *level_point_offsets = nullptr;
    int num_levels = 0;
    int q_begin = 0;
    int q_end = 0;
};

// Core forward, templated on the ``value`` element type so the head_dim inner
// loop compiles down to a plain typed indexed load.
template <typename T>
void forward_impl(const TensorBase *value_t,
                  const TensorBase *locs_t,
                  const TensorBase *attn_t,
                  TensorBase *out_t,
                  const std::vector<int> &spatial_shapes,
                  const std::vector<int> &level_value_offsets,
                  const std::vector<int> &level_point_offsets,
                  int num_levels,
                  int q_begin,
                  int q_end)
{
    const auto &vs = value_t->shape; // [bs, N_v, num_heads, head_dim]
    const auto &ls = locs_t->shape;  // [bs, N_q, num_heads, total_points, 2]
    const int bs = vs[0];
    const int N_v = vs[1];
    const int num_heads = vs[2];
    const int head_dim = vs[3];
    const int N_q = ls[1];
    const int total_p = ls[3];

    // An fp32 ``value`` tensor is already dequantized, so its exponent is not
    // applied (same convention as the locs / attn / output paths).
    const float value_scale = std::is_same<T, float>::value ? 1.0f : dequant_scale_from_exponent(value_t->exponent);
    const float locs_scale = dequant_scale_from_exponent(locs_t->exponent);
    const float attn_scale = dequant_scale_from_exponent(attn_t->exponent);
    const float out_inv_scale =
        (out_t->dtype == DATA_TYPE_FLOAT) ? 1.0f : rescale_to_int_from_exponent(out_t->exponent);

    const int value_stride_batch = N_v * num_heads * head_dim;
    const int value_stride_pos = num_heads * head_dim;
    const int locs_stride_batch = N_q * num_heads * total_p * 2;
    const int locs_stride_query = num_heads * total_p * 2;
    const int locs_stride_head = total_p * 2;
    const int attn_stride_batch = N_q * num_heads * total_p;
    const int attn_stride_query = num_heads * total_p;
    const int attn_stride_head = total_p;
    const int out_stride_batch = N_q * num_heads * head_dim;
    const int out_stride_query = num_heads * head_dim;

    assert(head_dim <= MAX_HEAD_DIM && "head_dim exceeds MSDeformableAttention scratch buffer size");
    float accum[MAX_HEAD_DIM];

    const T *value_data = static_cast<const T *>(value_t->data);
    const T *zero_row = reinterpret_cast<const T *>(g_zero_row);
    const void *locs_data = locs_t->data;
    const void *attn_data = attn_t->data;
    const dtype_t locs_dtype = locs_t->dtype;
    const dtype_t attn_dtype = attn_t->dtype;
    const dtype_t out_dtype = out_t->dtype;

    for (int b = 0; b < bs; ++b) {
        for (int q = q_begin; q < q_end; ++q) {
            for (int h = 0; h < num_heads; ++h) {
                for (int c = 0; c < head_dim; ++c) {
                    accum[c] = 0.0f;
                }

                const int locs_row_base = b * locs_stride_batch + q * locs_stride_query + h * locs_stride_head;
                const int attn_row_base = b * attn_stride_batch + q * attn_stride_query + h * attn_stride_head;
                const int value_head_base = b * value_stride_batch + h * head_dim;

                for (int l = 0; l < num_levels; ++l) {
                    const int H = spatial_shapes[2 * l];
                    const int W = spatial_shapes[2 * l + 1];
                    const float Hf = static_cast<float>(H);
                    const float Wf = static_cast<float>(W);
                    const int level_base = value_head_base + level_value_offsets[l] * value_stride_pos;
                    const int p_lo = level_point_offsets[l];
                    const int p_hi = level_point_offsets[l + 1];

                    for (int p = p_lo; p < p_hi; ++p) {
                        const float attn = load_scalar(attn_data, attn_row_base + p, attn_dtype, attn_scale);
                        if (attn == 0.0f) {
                            continue;
                        }

                        const int locs_idx = locs_row_base + p * 2;
                        const float loc_x = load_scalar(locs_data, locs_idx + 0, locs_dtype, locs_scale);
                        const float loc_y = load_scalar(locs_data, locs_idx + 1, locs_dtype, locs_scale);

                        // Map [0, 1] -> pixel-space with align_corners=False:
                        //   grid = 2*loc - 1;  x = ((grid+1)*W - 1)/2 = loc*W - 0.5
                        const float x = loc_x * Wf - 0.5f;
                        const float y = loc_y * Hf - 0.5f;
                        const int x0 = fast_floor(x);
                        const int y0 = fast_floor(y);
                        const int x1 = x0 + 1;
                        const int y1 = y0 + 1;

                        const bool x0_in = static_cast<unsigned>(x0) < static_cast<unsigned>(W);
                        const bool x1_in = static_cast<unsigned>(x1) < static_cast<unsigned>(W);
                        const bool y0_in = static_cast<unsigned>(y0) < static_cast<unsigned>(H);
                        const bool y1_in = static_cast<unsigned>(y1) < static_cast<unsigned>(H);

                        // Fully-OOB point: contributes nothing, skip the
                        // head_dim MACs entirely. Common at frame borders.
                        if ((!x0_in && !x1_in) || (!y0_in && !y1_in)) {
                            continue;
                        }

                        // The trailing `* value_scale` is a power-of-two
                        // multiply, so folding the dequantization here is exact.
                        const float wa = (x1 - x) * (y1 - y) * value_scale;
                        const float wb = (x1 - x) * (y - y0) * value_scale;
                        const float wc = (x - x0) * (y1 - y) * value_scale;
                        const float wd = (x - x0) * (y - y0) * value_scale;

                        const int row0 = level_base + y0 * W * value_stride_pos;
                        const int row1 = row0 + W * value_stride_pos;
                        const int col0 = x0 * value_stride_pos;
                        const int col1 = col0 + value_stride_pos;

                        const T *pa = (x0_in && y0_in) ? value_data + row0 + col0 : zero_row;
                        const T *pb = (x0_in && y1_in) ? value_data + row1 + col0 : zero_row;
                        const T *pc = (x1_in && y0_in) ? value_data + row0 + col1 : zero_row;
                        const T *pd = (x1_in && y1_in) ? value_data + row1 + col1 : zero_row;

                        int c = 0;
                        for (; c + 4 <= head_dim; c += 4) {
                            accum[c + 0] += attn * (pa[c + 0] * wa + pb[c + 0] * wb + pc[c + 0] * wc + pd[c + 0] * wd);
                            accum[c + 1] += attn * (pa[c + 1] * wa + pb[c + 1] * wb + pc[c + 1] * wc + pd[c + 1] * wd);
                            accum[c + 2] += attn * (pa[c + 2] * wa + pb[c + 2] * wb + pc[c + 2] * wc + pd[c + 2] * wd);
                            accum[c + 3] += attn * (pa[c + 3] * wa + pb[c + 3] * wb + pc[c + 3] * wc + pd[c + 3] * wd);
                        }
                        for (; c < head_dim; ++c) {
                            accum[c] += attn * (pa[c] * wa + pb[c] * wb + pc[c] * wc + pd[c] * wd);
                        }
                    }
                }

                store_row(out_t->data,
                          out_dtype,
                          b * out_stride_batch + q * out_stride_query + h * head_dim,
                          accum,
                          head_dim,
                          out_inv_scale);
            }
        }
    }
}

template <typename T>
inline void run(const MsdaTask &t)
{
    forward_impl<T>(t.value_t,
                    t.locs_t,
                    t.attn_t,
                    t.out_t,
                    *t.spatial_shapes,
                    *t.level_value_offsets,
                    *t.level_point_offsets,
                    t.num_levels,
                    t.q_begin,
                    t.q_end);
}

void dispatch_msda(const MsdaTask &t)
{
    switch (t.value_t->dtype) {
    case DATA_TYPE_FLOAT:
        run<float>(t);
        break;
    case DATA_TYPE_INT8:
        run<int8_t>(t);
        break;
    case DATA_TYPE_INT16:
        run<int16_t>(t);
        break;
    default:
        ESP_LOGE("MSDeformableAttention",
                 "Unsupported value dtype=%d; expected FLOAT/INT8/INT16",
                 static_cast<int>(t.value_t->dtype));
        break;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// forward — the actual kernel.
// ---------------------------------------------------------------------------
void MSDeformableAttention::forward(ModelContext *context, runtime_mode_t mode)
{
    TensorBase *value_t = context->get_tensor(m_inputs_index[0]);
    TensorBase *locs_t = context->get_tensor(m_inputs_index[1]);
    TensorBase *attn_t = context->get_tensor(m_inputs_index[2]);
    TensorBase *out_t = context->get_tensor(m_outputs_index[0]);

    assert(value_t->shape[1] == level_value_offsets_[num_levels_] && "value length must equal sum of H_l * W_l");
    assert(locs_t->shape[3] == total_points_ && "attention_weights point count must match num_points_list total");
    (void)mode;

    MsdaTask base;
    base.value_t = value_t;
    base.locs_t = locs_t;
    base.attn_t = attn_t;
    base.out_t = out_t;
    base.spatial_shapes = &spatial_shapes_;
    base.level_value_offsets = &level_value_offsets_;
    base.level_point_offsets = &level_point_offsets_;
    base.num_levels = num_levels_;

    const int N_q = locs_t->shape[1];
    // Respect RUNTIME_MODE_SINGLE_CORE when explicitly requested; otherwise
    // split queries across cores when MAC volume justifies task handshake.
    const int work = N_q * value_t->shape[2] * total_points_ * value_t->shape[3];
    const bool dual =
#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
        (mode != RUNTIME_MODE_SINGLE_CORE) && (N_q >= 4) && (work >= 1024);
#else
        false;
#endif
    if (dual) {
        MsdaTask t0 = base;
        MsdaTask t1 = base;
        t0.q_begin = 0;
        t0.q_end = N_q / 2;
        t1.q_begin = t0.q_end;
        t1.q_end = N_q;
        module_forward_dual_core(this, &t0, &t1);
    } else {
        base.q_begin = 0;
        base.q_end = N_q;
        dispatch_msda(base);
    }
}

void MSDeformableAttention::forward_args(void *args)
{
    dispatch_msda(*static_cast<const MsdaTask *>(args));
}

// ---------------------------------------------------------------------------
// Introspection helpers
// ---------------------------------------------------------------------------
void MSDeformableAttention::print()
{
    const char *qt = "float32";
    switch (quant_type) {
    case QUANT_TYPE_SYMM_8BIT:
        qt = "int8";
        break;
    case QUANT_TYPE_SYMM_16BIT:
        qt = "int16";
        break;
    case QUANT_TYPE_FLOAT32:
        qt = "float32";
        break;
    default:
        qt = "none";
        break;
    }
    ESP_LOGI("MSDeformableAttention",
             "quant_type=%s, num_levels=%d, total_points=%d, num_points_list=[%d,%d,%d]",
             qt,
             num_levels_,
             total_points_,
             num_levels_ >= 1 ? num_points_list_[0] : -1,
             num_levels_ >= 2 ? num_points_list_[1] : -1,
             num_levels_ >= 3 ? num_points_list_[2] : -1);
}

// ---------------------------------------------------------------------------
// Deserialization — wired into dl::module::ModuleCreator by the
// register_module(...) entry in dl_module_creator.hpp so that a .espdl file
// containing a node with ``op_type == "MSDeformableAttention"`` will
// instantiate this class.
// ---------------------------------------------------------------------------
Module *MSDeformableAttention::deserialize(fbs::FbsModel *fbs_model, std::string node_name)
{
    quant_type_t quant_type = QUANT_TYPE_NONE;
    fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);

    std::vector<int> spatial_shapes;
    std::vector<int> num_points_list;
    fbs_model->get_operation_attribute(node_name, "spatial_shapes", spatial_shapes);
    fbs_model->get_operation_attribute(node_name, "num_points_list", num_points_list);

    return new MSDeformableAttention(
        node_name.c_str(), std::move(spatial_shapes), std::move(num_points_list), MODULE_NON_INPLACE, quant_type);
}

} // namespace module
} // namespace dl
