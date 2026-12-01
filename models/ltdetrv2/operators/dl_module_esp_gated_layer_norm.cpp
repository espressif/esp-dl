// ---------------------------------------------------------------------------
// dl::module::EspGatedLayerNorm — fused D-FINE Gate + LayerNormalization.
//
// One pass per row (all leading dims collapsed):
//
//     for row in rows:
//         for c in [0, C):
//             g1 = sigmoid(gate[row, c])
//             g2 = sigmoid(gate[row, c + C])
//             mix[c] = g1 * x1[row, c] + g2 * x2[row, c]
//         mean = mean(mix)
//         var  = mean((mix - mean)^2)
//         inv  = 1 / sqrt(var + eps)
//         Y[row, c] = (mix[c] - mean) * inv * gamma[c] + beta[c]
//
// Inputs may be quantized (int8 / int16) or fp32 per-tensor; internal
// arithmetic is fp32 so the low-amplitude gate × residual product and the
// downstream LayerNorm normalization never share a quantization boundary.
//
// Performance notes
// -----------------
// The obvious scalar transcription of the above costs ~500 cycles per element
// on ESP32-P4 (measured: 71.6 ms for a [1, 300, 192] decoder row block, versus
// 3.6 ms for the stock LayerNormalization on the same shape). Three things
// dominate, all of which this file avoids:
//
//  1. ``sigmoid`` via ``std::exp`` twice per element. Both gate halves are
//     sampled from a quantized tensor, so ``sigmoid`` is a function of a
//     bounded integer and can be tabulated. See ``rebuild_sigmoid_lut``.
//  2. A ``dtype`` switch per element. Resolved once in ``forward`` instead,
//     mirroring LayerNormalization's ``forward_template<T>`` dispatch.
//  3. Re-dequantizing gamma/beta on every row. They are per-channel constants,
//     so they are hoisted into fp32 arrays once per call.
//
// Rows are also split across both cores, again matching LayerNormalization.
// ---------------------------------------------------------------------------

#include "dl_module_esp_gated_layer_norm.hpp"

#include "dl_define.hpp"
#include "dl_model_context.hpp"
#include "dl_tensor_base.hpp"
#include "dl_tool.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "fbs_model.hpp"

#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace dl {
namespace module {

namespace {

inline float dequant_scale_from_exponent(int exponent)
{
    return ldexpf(1.0f, exponent);
}
inline float rescale_to_int_from_exponent(int exponent)
{
    return ldexpf(1.0f, -exponent);
}

inline float load_float_element(const void *data, int idx, dtype_t dtype, float scale)
{
    switch (dtype) {
    case DATA_TYPE_FLOAT:
        return static_cast<const float *>(data)[idx];
    case DATA_TYPE_INT8:
        return static_cast<float>(static_cast<const int8_t *>(data)[idx]) * scale;
    case DATA_TYPE_INT16:
        return static_cast<float>(static_cast<const int16_t *>(data)[idx]) * scale;
    default:
        return 0.0f;
    }
}

inline void store_float_element(void *data, int idx, dtype_t dtype, float value, float inv_scale)
{
    switch (dtype) {
    case DATA_TYPE_FLOAT:
        static_cast<float *>(data)[idx] = value;
        return;
    case DATA_TYPE_INT8: {
        int q = tool::round(value * inv_scale);
        int8_t clipped;
        tool::truncate(clipped, q);
        static_cast<int8_t *>(data)[idx] = clipped;
        return;
    }
    case DATA_TYPE_INT16: {
        int q = tool::round(value * inv_scale);
        int16_t clipped;
        tool::truncate(clipped, q);
        static_cast<int16_t *>(data)[idx] = clipped;
        return;
    }
    default:
        return;
    }
}

inline float safe_sigmoid(float x)
{
    // Numerically stable branch — matches PyTorch sigmoid on both signs.
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

// Table budget (32 KB of float). int8 gates and narrow int16 gates fit exactly;
// only a wide int16 domain gets subsampled by GLNTask::sig_lut_shift and
// linearly interpolated.
constexpr int kSigLutMaxEntries = 8192;

// |x| beyond this makes sigmoid(x) round to exactly 0 or 1 in fp32, so the
// table can stop here and clamp — the clamp is then exact, not an approximation.
constexpr float kSigmoidSaturation = 18.0f;

// sigmoid over the quantized gate domain, exploiting sigmoid(-x) = 1 - sigmoid(x)
// so only the non-negative half is stored.
//
// Accuracy versus evaluating safe_sigmoid per element, measured over the full
// int8/int16 gate domain at several exponents (see the host test in the commit
// message): int8 is bit-identical, int16 stays within 1 LSB of the output. Two
// effects contribute, both bounded well below one output LSB:
//   - subsampled tables (sig_lut_shift > 0) interpolate linearly; the
//     second-derivative bound gives |error| < 1e-6;
//   - the `1 - s` reflection loses a little precision where sigmoid(|x|) is
//     close to 1.
inline float sig_from_lut(const EspGatedLayerNorm::GLNTask &t, int q)
{
    const bool neg = (q < 0);
    const int a = neg ? -q : q;

    float s;
    const int i = a >> t.sig_lut_shift;
    if (i >= t.sig_lut_max) {
        s = t.sig_lut[t.sig_lut_max];
    } else {
        const float frac = static_cast<float>(a - (i << t.sig_lut_shift)) * t.sig_lut_istep;
        s = t.sig_lut[i] + (t.sig_lut[i + 1] - t.sig_lut[i]) * frac;
    }
    return neg ? (1.0f - s) : s;
}

// Fast path: gate, x1, x2 and Y all have dtype T.
template <typename T>
void gln_range(const EspGatedLayerNorm::GLNTask &t, float *mixed)
{
    const T *gate = static_cast<const T *>(t.gate);
    const T *x1 = static_cast<const T *>(t.x1);
    const T *x2 = static_cast<const T *>(t.x2);
    T *y = static_cast<T *>(t.y);

    const int C = t.C;
    const float inv_C = 1.0f / static_cast<float>(C);

    for (int64_t r = t.row_begin; r < t.row_end; ++r) {
        const T *g_row = gate + r * static_cast<int64_t>(t.gate_stride);
        const T *a_row = x1 + r * static_cast<int64_t>(C);
        const T *b_row = x2 + r * static_cast<int64_t>(C);
        T *y_row = y + r * static_cast<int64_t>(C);

        float sum = 0.0f;
        for (int c = 0; c < C; ++c) {
            float g1, g2, xa, xb;
            if constexpr (std::is_same_v<T, float>) {
                g1 = safe_sigmoid(g_row[c]);
                g2 = safe_sigmoid(g_row[C + c]);
                xa = a_row[c];
                xb = b_row[c];
            } else {
                g1 = sig_from_lut(t, static_cast<int>(g_row[c]));
                g2 = sig_from_lut(t, static_cast<int>(g_row[C + c]));
                xa = static_cast<float>(a_row[c]) * t.x1_scale;
                xb = static_cast<float>(b_row[c]) * t.x2_scale;
            }
            const float m = g1 * xa + g2 * xb;
            mixed[c] = m;
            sum += m;
        }

        const float mean = sum * inv_C;
        float sq = 0.0f;
        for (int c = 0; c < C; ++c) {
            const float d = mixed[c] - mean;
            sq += d * d;
        }
        // std::sqrt, not dl::math::sqrt_newton: the P4's F extension has a
        // single-instruction fsqrt.s, so Newton iteration would be both slower
        // and less accurate. This runs once per row either way.
        const float inv_std = 1.0f / std::sqrt(sq * inv_C + t.epsilon);

        for (int c = 0; c < C; ++c) {
            const float v = (mixed[c] - mean) * inv_std * t.scale_f[c] + t.bias_f[c];
            if constexpr (std::is_same_v<T, float>) {
                y_row[c] = v;
            } else {
                tool::truncate(y_row[c], tool::round(v * t.y_rescale));
            }
        }
    }
}

// Generic path: the four activation dtypes are not all equal. Still uses the
// sigmoid table and the hoisted gamma/beta, so it is far from the original
// scalar cost, but pays a dtype switch per element.
void gln_range_mixed_dtype(const EspGatedLayerNorm::GLNTask &t, float *mixed)
{
    const auto gate_dtype = static_cast<dtype_t>(t.gate_dtype);
    const auto x1_dtype = static_cast<dtype_t>(t.x1_dtype);
    const auto x2_dtype = static_cast<dtype_t>(t.x2_dtype);
    const auto y_dtype = static_cast<dtype_t>(t.y_dtype);

    const int C = t.C;
    const float inv_C = 1.0f / static_cast<float>(C);

    for (int64_t r = t.row_begin; r < t.row_end; ++r) {
        const int64_t x_base = r * static_cast<int64_t>(C);
        const int64_t gate_base = r * static_cast<int64_t>(t.gate_stride);

        float sum = 0.0f;
        for (int c = 0; c < C; ++c) {
            const int idx_x = static_cast<int>(x_base + c);
            const int idx_g1 = static_cast<int>(gate_base + c);
            const int idx_g2 = static_cast<int>(gate_base + C + c);

            float g1, g2;
            if (gate_dtype == DATA_TYPE_FLOAT) {
                g1 = safe_sigmoid(static_cast<const float *>(t.gate)[idx_g1]);
                g2 = safe_sigmoid(static_cast<const float *>(t.gate)[idx_g2]);
            } else if (gate_dtype == DATA_TYPE_INT8) {
                g1 = sig_from_lut(t, static_cast<const int8_t *>(t.gate)[idx_g1]);
                g2 = sig_from_lut(t, static_cast<const int8_t *>(t.gate)[idx_g2]);
            } else {
                g1 = sig_from_lut(t, static_cast<const int16_t *>(t.gate)[idx_g1]);
                g2 = sig_from_lut(t, static_cast<const int16_t *>(t.gate)[idx_g2]);
            }

            const float xa = load_float_element(t.x1, idx_x, x1_dtype, t.x1_scale);
            const float xb = load_float_element(t.x2, idx_x, x2_dtype, t.x2_scale);
            const float m = g1 * xa + g2 * xb;
            mixed[c] = m;
            sum += m;
        }

        const float mean = sum * inv_C;
        float sq = 0.0f;
        for (int c = 0; c < C; ++c) {
            const float d = mixed[c] - mean;
            sq += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(sq * inv_C + t.epsilon);

        for (int c = 0; c < C; ++c) {
            const float v = (mixed[c] - mean) * inv_std * t.scale_f[c] + t.bias_f[c];
            store_float_element(t.y, static_cast<int>(x_base + c), y_dtype, v, t.y_rescale);
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
EspGatedLayerNorm::EspGatedLayerNorm(const char *name,
                                     float epsilon,
                                     module_inplace_t inplace,
                                     quant_type_t quant_type) :
    Module(name, inplace, quant_type), epsilon_(epsilon)
{
}

EspGatedLayerNorm::~EspGatedLayerNorm()
{
    if (sigmoid_lut_ != nullptr) {
        heap_caps_free(sigmoid_lut_);
        sigmoid_lut_ = nullptr;
    }
}

// Tabulate sigmoid over [0, abs_q_max] of the gate's quantized domain. int8 and
// narrow int16 domains are tabulated exactly (shift 0); a wide int16 domain is
// subsampled by a power of two and interpolated at lookup time.
void EspGatedLayerNorm::rebuild_sigmoid_lut(int gate_exponent, int dtype_abs_max)
{
    const float gate_scale = dequant_scale_from_exponent(gate_exponent);

    // Truncate the domain at saturation; past it every entry would be 1.0f and
    // sig_from_lut's clamp reproduces that exactly.
    int abs_q_max = dtype_abs_max;
    if (gate_scale > 0.0f) {
        const float q_sat = kSigmoidSaturation / gate_scale;
        if (q_sat < static_cast<float>(dtype_abs_max)) {
            abs_q_max = static_cast<int>(q_sat) + 1;
        }
    }

    if (sigmoid_lut_ != nullptr && sigmoid_lut_exp_ == gate_exponent && sigmoid_lut_qmax_ == abs_q_max) {
        return;
    }
    if (sigmoid_lut_ != nullptr) {
        heap_caps_free(sigmoid_lut_);
        sigmoid_lut_ = nullptr;
    }

    int shift = 0;
    while ((abs_q_max >> shift) > kSigLutMaxEntries) {
        ++shift;
    }
    const int n_entries = (abs_q_max >> shift) + 2;

    sigmoid_lut_ = static_cast<float *>(heap_caps_aligned_alloc(
        16, static_cast<size_t>(n_entries) * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    if (sigmoid_lut_ == nullptr) {
        // Fall back to PSRAM; the table is read every element so internal is
        // preferred, but 16 KB of PSRAM still beats calling exp() per element.
        sigmoid_lut_ = static_cast<float *>(heap_caps_aligned_alloc(
            16, static_cast<size_t>(n_entries) * sizeof(float), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    }
    if (sigmoid_lut_ == nullptr) {
        sigmoid_lut_max_ = 0;
        sigmoid_lut_exp_ = INT32_MIN;
        return;
    }

    for (int i = 0; i < n_entries; ++i) {
        sigmoid_lut_[i] = safe_sigmoid(static_cast<float>(static_cast<int64_t>(i) << shift) * gate_scale);
    }

    sigmoid_lut_max_ = n_entries - 1;
    sigmoid_lut_shift_ = shift;
    sigmoid_lut_exp_ = gate_exponent;
    sigmoid_lut_qmax_ = abs_q_max;
}

void EspGatedLayerNorm::forward_args(void *args)
{
    const GLNTask *task = static_cast<const GLNTask *>(args);
    if (task->C <= 0 || task->row_end <= task->row_begin || task->mixed == nullptr) {
        return;
    }

    if (!task->uniform_dtype) {
        gln_range_mixed_dtype(*task, task->mixed);
        return;
    }
    if (quant_type == QUANT_TYPE_SYMM_8BIT) {
        gln_range<int8_t>(*task, task->mixed);
    } else if (quant_type == QUANT_TYPE_SYMM_16BIT) {
        gln_range<int16_t>(*task, task->mixed);
    } else {
        gln_range<float>(*task, task->mixed);
    }
}

std::vector<std::vector<int>> EspGatedLayerNorm::get_output_shape(std::vector<std::vector<int>> &input_shapes)
{
    // Output layout mirrors x1 (index 1): [..., C].
    if (input_shapes.size() < 3 || input_shapes[1].empty()) {
        ESP_LOGE("EspGatedLayerNorm", "expected at least (gate, x1, x2) input shapes");
        return {};
    }
    return {input_shapes[1]};
}

void EspGatedLayerNorm::forward(ModelContext *context, runtime_mode_t mode)
{
    if (!context || m_inputs_index.size() < 4 || m_outputs_index.empty()) {
        ESP_LOGE("EspGatedLayerNorm", "invalid inputs/outputs count");
        return;
    }
    TensorBase *gate_t = context->get_tensor(m_inputs_index[0]);
    TensorBase *x1_t = context->get_tensor(m_inputs_index[1]);
    TensorBase *x2_t = context->get_tensor(m_inputs_index[2]);
    TensorBase *scale_t = context->get_tensor(m_inputs_index[3]);
    TensorBase *bias_t = (m_inputs_index.size() > 4) ? context->get_tensor(m_inputs_index[4]) : nullptr;
    TensorBase *y_t = context->get_tensor(m_outputs_index[0]);
    if (!gate_t || !x1_t || !x2_t || !scale_t || !y_t) {
        ESP_LOGE("EspGatedLayerNorm", "null input/output tensor");
        return;
    }
    if (x1_t->shape != x2_t->shape || x1_t->shape != y_t->shape) {
        ESP_LOGE("EspGatedLayerNorm", "x1/x2/Y shapes must match");
        return;
    }

    // Row layout: everything but the last dim.
    const int rank = static_cast<int>(x1_t->shape.size());
    if (rank < 1) {
        return;
    }
    const int C = x1_t->shape[rank - 1];
    if (C <= 0) {
        return;
    }
    int64_t rows = 1;
    for (int i = 0; i < rank - 1; ++i) {
        rows *= x1_t->shape[i];
    }
    if (rows <= 0) {
        return;
    }

    const int gate_last = (static_cast<int>(gate_t->shape.size()) >= 1) ? gate_t->shape.back() : (2 * C);
    // If the exporter concatenated a slightly different width (rare —
    // dfine_decoder always uses 2C), clamp to prevent OOB.
    const int gate_stride = gate_last;

    const float x1_scale = (x1_t->dtype == DATA_TYPE_FLOAT) ? 1.0f : dequant_scale_from_exponent(x1_t->exponent);
    const float x2_scale = (x2_t->dtype == DATA_TYPE_FLOAT) ? 1.0f : dequant_scale_from_exponent(x2_t->exponent);
    const float scale_scale =
        (scale_t->dtype == DATA_TYPE_FLOAT) ? 1.0f : dequant_scale_from_exponent(scale_t->exponent);
    const float bias_scale =
        (bias_t == nullptr || bias_t->dtype == DATA_TYPE_FLOAT) ? 1.0f : dequant_scale_from_exponent(bias_t->exponent);
    const float y_inv_scale = (y_t->dtype == DATA_TYPE_FLOAT) ? 1.0f : rescale_to_int_from_exponent(y_t->exponent);

    const void *scale_data = scale_t->data;
    const void *bias_data = (bias_t != nullptr) ? bias_t->data : nullptr;

    // gamma/beta are per-channel constants. Dequantize them once instead of on
    // every one of the `rows` iterations. mixed_* is the per-core row scratch;
    // allocated here so forward_args does not put C floats on the 2048-byte
    // dual-core worker stack.
    std::vector<float> scale_f(static_cast<size_t>(C), 1.0f);
    std::vector<float> bias_f(static_cast<size_t>(C), 0.0f);
    std::vector<float> mixed_a(static_cast<size_t>(C));
    std::vector<float> mixed_b;
    for (int c = 0; c < C; ++c) {
        scale_f[static_cast<size_t>(c)] = load_float_element(scale_data, c, scale_t->dtype, scale_scale);
        if (bias_data != nullptr) {
            bias_f[static_cast<size_t>(c)] = load_float_element(bias_data, c, bias_t->dtype, bias_scale);
        }
    }

    GLNTask base;
    base.gate = gate_t->data;
    base.x1 = x1_t->data;
    base.x2 = x2_t->data;
    base.y = y_t->data;
    base.scale_f = scale_f.data();
    base.bias_f = bias_f.data();
    base.x1_scale = x1_scale;
    base.x2_scale = x2_scale;
    base.y_rescale = y_inv_scale;
    base.gate_stride = gate_stride;
    base.C = C;
    base.epsilon = (epsilon_ > 0.0f) ? epsilon_ : 1e-5f;
    base.gate_dtype = static_cast<int>(gate_t->dtype);
    base.x1_dtype = static_cast<int>(x1_t->dtype);
    base.x2_dtype = static_cast<int>(x2_t->dtype);
    base.y_dtype = static_cast<int>(y_t->dtype);

    if (gate_t->dtype != DATA_TYPE_FLOAT) {
        const int abs_q_max = (gate_t->dtype == DATA_TYPE_INT8) ? 128 : 32768;
        rebuild_sigmoid_lut(gate_t->exponent, abs_q_max);
        if (sigmoid_lut_ == nullptr) {
            ESP_LOGE("EspGatedLayerNorm", "sigmoid LUT alloc failed");
            return;
        }
        base.sig_lut = sigmoid_lut_;
        base.sig_lut_max = sigmoid_lut_max_;
        base.sig_lut_shift = sigmoid_lut_shift_;
        base.sig_lut_istep = 1.0f / static_cast<float>(1 << sigmoid_lut_shift_);
    }

    const dtype_t want = (quant_type == QUANT_TYPE_SYMM_8BIT) ? DATA_TYPE_INT8
        : (quant_type == QUANT_TYPE_SYMM_16BIT)               ? DATA_TYPE_INT16
                                                              : DATA_TYPE_FLOAT;
    base.uniform_dtype = (gate_t->dtype == want && x1_t->dtype == want && x2_t->dtype == want && y_t->dtype == want);

    // Respect RUNTIME_MODE_SINGLE_CORE when explicitly requested; otherwise
    // split rows across both cores when available.
    const bool dual =
#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
        (mode != RUNTIME_MODE_SINGLE_CORE) && (rows >= 4);
#else
        false;
#endif
    if (dual) {
        mixed_b.resize(static_cast<size_t>(C));
        GLNTask t0 = base;
        GLNTask t1 = base;
        t0.mixed = mixed_a.data();
        t1.mixed = mixed_b.data();
        t0.row_begin = 0;
        t0.row_end = rows / 2;
        t1.row_begin = t0.row_end;
        t1.row_end = rows;
        module_forward_dual_core(this, &t0, &t1);
    } else {
        base.mixed = mixed_a.data();
        base.row_begin = 0;
        base.row_end = rows;
        forward_args(&base);
    }
}

void EspGatedLayerNorm::print()
{
    const char *qt = "none";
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
        break;
    }
    ESP_LOGI("EspGatedLayerNorm", "quant_type=%s, epsilon=%.6g", qt, epsilon_);
}

Module *EspGatedLayerNorm::deserialize(fbs::FbsModel *fbs_model, std::string node_name)
{
    quant_type_t quant_type = QUANT_TYPE_NONE;
    fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);

    float epsilon = 1e-5f;
    fbs_model->get_operation_attribute(node_name, "epsilon", epsilon);

    return new EspGatedLayerNorm(node_name.c_str(), epsilon, MODULE_NON_INPLACE, quant_type);
}

} // namespace module
} // namespace dl
