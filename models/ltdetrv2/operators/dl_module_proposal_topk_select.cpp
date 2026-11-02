// ---------------------------------------------------------------------------
// dl::module::ProposalTopKSelect — encoder proposal TopK + gather.
//
// Semantics:
//   scores = max(logits, -1)
//   indices = arg-topk(scores, k)   (ties broken by lower index first)
//   gather memory / logits / anchors along axis=1
// ---------------------------------------------------------------------------

#include "dl_module_proposal_topk_select.hpp"

#include "dl_define.hpp"
#include "dl_model_context.hpp"
#include "dl_tensor_base.hpp"
#include "dl_tool.hpp"
#include "esp_log.h"
#include "fbs_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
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

inline float load_element_as_float(const TensorBase *t, int idx, float scale)
{
    switch (t->dtype) {
    case DATA_TYPE_FLOAT:
        return static_cast<const float *>(t->data)[idx];
    case DATA_TYPE_INT8:
        return static_cast<float>(static_cast<const int8_t *>(t->data)[idx]) * scale;
    case DATA_TYPE_INT16:
        return static_cast<float>(static_cast<const int16_t *>(t->data)[idx]) * scale;
    default:
        return 0.0f;
    }
}

// DEFINE marks invalid anchors with +Inf. PTQ stores them as typed max
// (quant_max sentinel); restore Inf on dequant so gather semantics match float.
inline float load_anchor_as_float(const TensorBase *t, int idx, float scale)
{
    switch (t->dtype) {
    case DATA_TYPE_FLOAT:
        return static_cast<const float *>(t->data)[idx];
    case DATA_TYPE_INT8: {
        const int8_t q = static_cast<const int8_t *>(t->data)[idx];
        if (q == std::numeric_limits<int8_t>::max()) {
            return std::numeric_limits<float>::infinity();
        }
        return static_cast<float>(q) * scale;
    }
    case DATA_TYPE_INT16: {
        const int16_t q = static_cast<const int16_t *>(t->data)[idx];
        if (q == std::numeric_limits<int16_t>::max()) {
            return std::numeric_limits<float>::infinity();
        }
        return static_cast<float>(q) * scale;
    }
    default:
        return 0.0f;
    }
}

inline void store_element_from_float(TensorBase *t, int idx, float value, float inv_scale)
{
    switch (t->dtype) {
    case DATA_TYPE_FLOAT:
        static_cast<float *>(t->data)[idx] = value;
        break;
    case DATA_TYPE_INT8: {
        int8_t clipped;
        if (std::isinf(value)) {
            clipped = (value > 0.f) ? std::numeric_limits<int8_t>::max() : std::numeric_limits<int8_t>::min();
        } else {
            int q = tool::round(value * inv_scale);
            tool::truncate(clipped, q);
        }
        static_cast<int8_t *>(t->data)[idx] = clipped;
        break;
    }
    case DATA_TYPE_INT16: {
        int16_t clipped;
        if (std::isinf(value)) {
            clipped = (value > 0.f) ? std::numeric_limits<int16_t>::max() : std::numeric_limits<int16_t>::min();
        } else {
            int q = tool::round(value * inv_scale);
            tool::truncate(clipped, q);
        }
        static_cast<int16_t *>(t->data)[idx] = clipped;
        break;
    }
    default:
        break;
    }
}

// Compute per-token max class score and select top-k indices (ties broken by
// lower index first). For INT8/INT16 logits, row-max and ranking are performed
// directly in integer arithmetic (since scale > 0 is monotonic), avoiding
// L * num_classes per-element dtype switches and float multiplications.
template <typename T>
void select_topk_from_logits_typed(const T *logits_batch,
                                   int L,
                                   int num_classes,
                                   int k,
                                   std::vector<int> &out_indices,
                                   std::vector<std::pair<T, int>> &scratch)
{
    scratch.resize(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) {
        const T *row = logits_batch + static_cast<size_t>(l) * num_classes;
        T best = row[0];
        for (int c = 1; c < num_classes; ++c) {
            if (row[c] > best) {
                best = row[c];
            }
        }
        scratch[static_cast<size_t>(l)] = {best, l};
    }

    auto cmp_desc = [](const std::pair<T, int> &a, const std::pair<T, int> &b) {
        if (a.first != b.first) {
            return a.first > b.first;
        }
        return a.second < b.second;
    };

    if (k < L) {
        std::nth_element(scratch.begin(), scratch.begin() + (k - 1), scratch.end(), cmp_desc);
    }
    std::sort(scratch.begin(), scratch.begin() + k, cmp_desc);

    out_indices.resize(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        out_indices[static_cast<size_t>(i)] = scratch[static_cast<size_t>(i)].second;
    }
}

// Gather `k` rows (each `row_elems` items wide) from `src` into `dst`
// according to `indices`, in the element type `T`.
template <typename T>
inline void gather_rows_bytes(const T *src, T *dst, const std::vector<int> &indices, int row_elems)
{
    for (size_t t = 0; t < indices.size(); ++t) {
        std::memcpy(dst + t * row_elems, src + indices[t] * row_elems, row_elems * sizeof(T));
    }
}

inline void gather_rows_fast_path(
    const TensorBase *src, TensorBase *dst, const std::vector<int> &indices, int b, int L, int topk, int row_elems)
{
    const int src_batch_off = b * L * row_elems;
    const int dst_batch_off = b * topk * row_elems;
    switch (src->dtype) {
    case DATA_TYPE_FLOAT: {
        const auto *sp = static_cast<const float *>(src->data) + src_batch_off;
        auto *dp = static_cast<float *>(dst->data) + dst_batch_off;
        gather_rows_bytes(sp, dp, indices, row_elems);
        break;
    }
    case DATA_TYPE_INT8: {
        const auto *sp = static_cast<const int8_t *>(src->data) + src_batch_off;
        auto *dp = static_cast<int8_t *>(dst->data) + dst_batch_off;
        gather_rows_bytes(sp, dp, indices, row_elems);
        break;
    }
    case DATA_TYPE_INT16: {
        const auto *sp = static_cast<const int16_t *>(src->data) + src_batch_off;
        auto *dp = static_cast<int16_t *>(dst->data) + dst_batch_off;
        gather_rows_bytes(sp, dp, indices, row_elems);
        break;
    }
    default:
        ESP_LOGE("ProposalTopKSelect", "gather_rows_fast_path: unsupported dtype=%d", static_cast<int>(src->dtype));
        break;
    }
}

} // namespace

ProposalTopKSelect::ProposalTopKSelect(const char *name, int topk, module_inplace_t inplace, quant_type_t quant_type) :
    Module(name, inplace, quant_type), topk_(topk)
{
}

std::vector<std::vector<int>> ProposalTopKSelect::get_output_shape(std::vector<std::vector<int>> &input_shapes)
{
    if (input_shapes.size() < 3 || input_shapes[0].size() != 3 || input_shapes[1].size() != 3 ||
        input_shapes[2].size() != 3) {
        ESP_LOGE("ProposalTopKSelect", "expected 3 3-D inputs (logits, memory, anchors)");
        return {};
    }
    const auto &logits_shape = input_shapes[0];
    const auto &memory_shape = input_shapes[1];
    const int bs = logits_shape[0];
    return {
        {bs, topk_, memory_shape[2]},
        {bs, topk_, logits_shape[2]},
        {bs, topk_, 4},
    };
}

void ProposalTopKSelect::forward(ModelContext *context, runtime_mode_t /*mode*/)
{
    if (!context || m_inputs_index.size() < 3 || m_outputs_index.size() < 3) {
        ESP_LOGE("ProposalTopKSelect", "invalid inputs/outputs count");
        return;
    }

    TensorBase *logits = context->get_tensor(m_inputs_index[0]);
    TensorBase *memory = context->get_tensor(m_inputs_index[1]);
    TensorBase *anchors = context->get_tensor(m_inputs_index[2]);
    TensorBase *out_memory = context->get_tensor(m_outputs_index[0]);
    TensorBase *out_logits = context->get_tensor(m_outputs_index[1]);
    TensorBase *out_anchors = context->get_tensor(m_outputs_index[2]);
    if (!logits || !memory || !anchors || !out_memory || !out_logits || !out_anchors) {
        ESP_LOGE("ProposalTopKSelect", "null input/output tensor");
        return;
    }

    const auto &ls = logits->get_shape();
    const auto &ms = memory->get_shape();
    const auto &as = anchors->get_shape();
    if (ls.size() != 3 || ms.size() != 3 || as.size() != 3) {
        ESP_LOGE("ProposalTopKSelect", "inputs must be 3-D [B, L, C]");
        return;
    }
    const int bs = ls[0];
    const int L = ls[1];
    const int num_classes = ls[2];
    const int C = ms[2];
    const int anchors_bs = as[0];
    if (bs <= 0 || L <= 0 || num_classes <= 0 || C <= 0 || as[2] != 4 || topk_ <= 0 || topk_ > L) {
        ESP_LOGE("ProposalTopKSelect", "invalid dimensions");
        return;
    }
    if (ms[0] != bs || ms[1] != L || as[1] != L || (anchors_bs != bs && anchors_bs != 1)) {
        ESP_LOGE("ProposalTopKSelect", "mismatched [B, L] across logits/memory/anchors");
        return;
    }

    const float logits_scale = dequant_scale_from_exponent(logits->exponent);
    const float memory_scale = dequant_scale_from_exponent(memory->exponent);
    const float anchors_scale = dequant_scale_from_exponent(anchors->exponent);
    const float out_memory_inv = rescale_to_int_from_exponent(out_memory->exponent);
    const float out_logits_inv = rescale_to_int_from_exponent(out_logits->exponent);
    const float out_anchors_inv = rescale_to_int_from_exponent(out_anchors->exponent);

    // Same-dtype + same-exponent fast paths skip dequant/requant entirely and
    // just gather raw bytes.
    const bool memory_fastpath = (memory->dtype == out_memory->dtype) && (memory->exponent == out_memory->exponent);
    const bool logits_fastpath = (logits->dtype == out_logits->dtype) && (logits->exponent == out_logits->exponent);
    const bool anchors_fastpath =
        (anchors->dtype == out_anchors->dtype) && (anchors->exponent == out_anchors->exponent);

    std::vector<int> indices;
    std::vector<std::pair<int8_t, int>> scratch_i8;
    std::vector<std::pair<int16_t, int>> scratch_i16;
    std::vector<std::pair<float, int>> scratch_f32;

    for (int b = 0; b < bs; ++b) {
        const size_t logits_batch_off = static_cast<size_t>(b) * L * num_classes;
        if (logits->dtype == DATA_TYPE_INT8) {
            select_topk_from_logits_typed(static_cast<const int8_t *>(logits->data) + logits_batch_off,
                                          L,
                                          num_classes,
                                          topk_,
                                          indices,
                                          scratch_i8);
        } else if (logits->dtype == DATA_TYPE_INT16) {
            select_topk_from_logits_typed(static_cast<const int16_t *>(logits->data) + logits_batch_off,
                                          L,
                                          num_classes,
                                          topk_,
                                          indices,
                                          scratch_i16);
        } else if (logits->dtype == DATA_TYPE_FLOAT) {
            select_topk_from_logits_typed(static_cast<const float *>(logits->data) + logits_batch_off,
                                          L,
                                          num_classes,
                                          topk_,
                                          indices,
                                          scratch_f32);
        } else {
            ESP_LOGE("ProposalTopKSelect", "unsupported logits dtype=%d", static_cast<int>(logits->dtype));
            return;
        }

        const int anchor_b = (anchors_bs == 1) ? 0 : b;

        if (memory_fastpath) {
            gather_rows_fast_path(memory, out_memory, indices, b, L, topk_, C);
        }
        if (logits_fastpath) {
            gather_rows_fast_path(logits, out_logits, indices, b, L, topk_, num_classes);
        }
        if (anchors_fastpath && anchor_b == b) {
            gather_rows_fast_path(anchors, out_anchors, indices, b, L, topk_, 4);
        } else if (anchors_fastpath) {
            // Broadcast B=1 anchors into batch slot b with raw-byte gather.
            const int dst_batch_off = b * topk_ * 4;
            switch (anchors->dtype) {
            case DATA_TYPE_FLOAT:
                gather_rows_bytes(static_cast<const float *>(anchors->data),
                                  static_cast<float *>(out_anchors->data) + dst_batch_off,
                                  indices,
                                  4);
                break;
            case DATA_TYPE_INT8:
                gather_rows_bytes(static_cast<const int8_t *>(anchors->data),
                                  static_cast<int8_t *>(out_anchors->data) + dst_batch_off,
                                  indices,
                                  4);
                break;
            case DATA_TYPE_INT16:
                gather_rows_bytes(static_cast<const int16_t *>(anchors->data),
                                  static_cast<int16_t *>(out_anchors->data) + dst_batch_off,
                                  indices,
                                  4);
                break;
            default:
                break;
            }
        }

        if (memory_fastpath && logits_fastpath && anchors_fastpath) {
            continue;
        }

        for (int t = 0; t < topk_; ++t) {
            const int src = indices[static_cast<size_t>(t)];

            if (!memory_fastpath) {
                const int dst_mem = (b * topk_ + t) * C;
                const int src_mem = (b * L + src) * C;
                for (int c = 0; c < C; ++c) {
                    store_element_from_float(out_memory,
                                             dst_mem + c,
                                             load_element_as_float(memory, src_mem + c, memory_scale),
                                             out_memory_inv);
                }
            }

            if (!logits_fastpath) {
                const int dst_log = (b * topk_ + t) * num_classes;
                const int src_log = (b * L + src) * num_classes;
                for (int c = 0; c < num_classes; ++c) {
                    store_element_from_float(out_logits,
                                             dst_log + c,
                                             load_element_as_float(logits, src_log + c, logits_scale),
                                             out_logits_inv);
                }
            }

            if (!anchors_fastpath) {
                const int dst_anc = (b * topk_ + t) * 4;
                const int src_anc = (anchor_b * L + src) * 4;
                for (int c = 0; c < 4; ++c) {
                    store_element_from_float(out_anchors,
                                             dst_anc + c,
                                             load_anchor_as_float(anchors, src_anc + c, anchors_scale),
                                             out_anchors_inv);
                }
            }
        }
    }
}

void ProposalTopKSelect::print()
{
    ESP_LOGI("ProposalTopKSelect", "topk: %d, quant_type: %s.", topk_, quant_type_to_string(quant_type));
}

Module *ProposalTopKSelect::deserialize(fbs::FbsModel *fbs_model, std::string node_name)
{
    if (!fbs_model) {
        return nullptr;
    }
    quant_type_t quant_type = QUANT_TYPE_NONE;
    fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);

    int topk = 0;
    fbs_model->get_operation_attribute(node_name, "topk", topk);
    if (topk <= 0) {
        ESP_LOGE("ProposalTopKSelect", "%s: topk must be positive, got %d", node_name.c_str(), topk);
        return nullptr;
    }

    return new ProposalTopKSelect(node_name.c_str(), topk, MODULE_NON_INPLACE, quant_type);
}

} // namespace module
} // namespace dl
