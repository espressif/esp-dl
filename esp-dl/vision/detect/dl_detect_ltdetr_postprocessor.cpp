#include "dl_detect_ltdetr_postprocessor.hpp"
#include "dl_math.hpp"
#include "esp_log.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <vector>

namespace dl {
namespace detect {
namespace {

constexpr const char *TAG = "LTDETRPost";

int last_dim(const TensorBase *t)
{
    return t->shape.empty() ? 0 : t->shape.back();
}

int num_queries(const TensorBase *t)
{
    if (t->shape.size() < 2) {
        return 0;
    }
    return t->shape[t->shape.size() - 2];
}

} // namespace

LTDETRPostProcessor::LTDETRPostProcessor(Model *model,
                                         image::ImagePreprocessor *image_preprocessor,
                                         float score_thr,
                                         int top_k) :
    // Base stores an NMS threshold for YOLO-style heads. This decoder never reads it.
    DetectPostprocessor(model, image_preprocessor, score_thr, 1.f, top_k)
{
}

TensorBase *LTDETRPostProcessor::find_output(Model *model, const char *primary, const char *alias)
{
    auto &outs = model->get_outputs();
    auto it = outs.find(primary);
    if (it != outs.end()) {
        return it->second;
    }
    it = outs.find(alias);
    if (it != outs.end()) {
        return it->second;
    }
    return nullptr;
}

float LTDETRPostProcessor::load_as_float(TensorBase *t, int index)
{
    const float scale = DL_SCALE(t->exponent);
    switch (t->dtype) {
    case DATA_TYPE_FLOAT:
        return t->get_element_ptr<float>()[index];
    case DATA_TYPE_INT8:
        return dequantize(t->get_element_ptr<int8_t>()[index], scale);
    case DATA_TYPE_INT16:
        return dequantize(t->get_element_ptr<int16_t>()[index], scale);
    case DATA_TYPE_INT32:
        return static_cast<float>(t->get_element_ptr<int32_t>()[index]) * scale;
    default:
        ESP_LOGE(TAG, "unsupported logits/boxes dtype=%d", static_cast<int>(t->dtype));
        return 0.f;
    }
}

void LTDETRPostProcessor::postprocess()
{
    TensorBase *logits = find_output(m_model, "logits", "pred_logits");
    TensorBase *boxes = find_output(m_model, "boxes", "pred_boxes");

    if (!logits || !boxes) {
        auto &outs = m_model->get_outputs();
        if (outs.size() == 2) {
            TensorBase *a = outs.begin()->second;
            TensorBase *b = std::next(outs.begin())->second;
            if (last_dim(a) == 4) {
                boxes = a;
                logits = b;
            } else if (last_dim(b) == 4) {
                boxes = b;
                logits = a;
            }
        }
    }

    if (!logits || !boxes) {
        auto &outs = m_model->get_outputs();
        ESP_LOGE(TAG, "need logits+boxes; model has %d outputs:", static_cast<int>(outs.size()));
        for (auto &kv : outs) {
            ESP_LOGE(TAG,
                     "  %s shape=%s dtype=%d",
                     kv.first.c_str(),
                     vector_to_string(kv.second->shape).c_str(),
                     static_cast<int>(kv.second->dtype));
        }
        return;
    }

    const int Q = num_queries(logits);
    const int C = last_dim(logits);
    const int Qb = num_queries(boxes);
    const int box_dim = last_dim(boxes);
    if (Q <= 0 || C <= 0 || Q != Qb || box_dim != 4) {
        ESP_LOGE(TAG,
                 "unexpected shapes logits=%s boxes=%s",
                 vector_to_string(logits->shape).c_str(),
                 vector_to_string(boxes->shape).c_str());
        return;
    }

    TensorBase *input = m_image_preprocessor->get_model_input();
    // NHWC: [1, H, W, 3] or NCHW: [1, 3, H, W]
    int input_h = 0;
    int input_w = 0;
    if (input && input->shape.size() == 4) {
        if (input->shape[3] == 3 || input->shape[3] == 1) {
            input_h = input->shape[1];
            input_w = input->shape[2];
        } else {
            input_h = input->shape[2];
            input_w = input->shape[3];
        }
    }
    if (input_h <= 0 || input_w <= 0) {
        ESP_LOGE(TAG, "cannot read model input HW");
        return;
    }

    const float inv_resize_scale_x = m_image_preprocessor->get_resize_scale_x(true);
    const float inv_resize_scale_y = m_image_preprocessor->get_resize_scale_y(true);
    const int border_left = m_image_preprocessor->get_border_left();
    const int border_top = m_image_preprocessor->get_border_top();

    // Official single-image decode: flatten Q*C, take global top-k, then score
    // threshold. Do not call nms(). Pre-filtering by inverse_sigmoid(m_score_thr)
    // in logit space skips most expf() calls when m_score_thr > 0.
    const int top_k = (m_top_k > 0) ? m_top_k : Q;
    const bool use_logit_thr = (m_score_thr > 0.0f && m_score_thr < 1.0f);
    const float logit_thr = use_logit_thr ? dl::math::inverse_sigmoid(m_score_thr) : 0.0f;

    struct Cand {
        int q;
        int c;
        float score;
    };
    std::vector<Cand> heap;
    heap.reserve(static_cast<size_t>(top_k));

    auto worse = [](const Cand &a, const Cand &b) { return a.score > b.score; };

    for (int q = 0; q < Q; ++q) {
        const int logit_row = q * C;
        for (int c = 0; c < C; ++c) {
            const float raw_logit = load_as_float(logits, logit_row + c);
            if (use_logit_thr && raw_logit < logit_thr) {
                continue;
            }
            const float score = dl::math::sigmoid(raw_logit);
            if (score < m_score_thr) {
                continue;
            }
            if (static_cast<int>(heap.size()) < top_k) {
                heap.push_back({q, c, score});
                std::push_heap(heap.begin(), heap.end(), worse);
            } else if (score > heap.front().score) {
                std::pop_heap(heap.begin(), heap.end(), worse);
                heap.back() = {q, c, score};
                std::push_heap(heap.begin(), heap.end(), worse);
            }
        }
    }

    std::sort_heap(heap.begin(), heap.end(), worse);
    // sort_heap + greater-score-is-less → highest score first.

    for (const Cand &cand : heap) {
        if (cand.score < m_score_thr) {
            continue;
        }
        const int box_row = cand.q * 4;
        const float cx = load_as_float(boxes, box_row + 0);
        const float cy = load_as_float(boxes, box_row + 1);
        const float bw = load_as_float(boxes, box_row + 2);
        const float bh = load_as_float(boxes, box_row + 3);
        const float x1 = (cx - 0.5f * bw) * static_cast<float>(input_w);
        const float y1 = (cy - 0.5f * bh) * static_cast<float>(input_h);
        const float x2 = (cx + 0.5f * bw) * static_cast<float>(input_w);
        const float y2 = (cy + 0.5f * bh) * static_cast<float>(input_h);

        result_t det = {cand.c,
                        cand.score,
                        {(int)((x1 - border_left) * inv_resize_scale_x),
                         (int)((y1 - border_top) * inv_resize_scale_y),
                         (int)((x2 - border_left) * inv_resize_scale_x),
                         (int)((y2 - border_top) * inv_resize_scale_y)},
                        {}};
        m_box_list.insert(std::upper_bound(m_box_list.begin(), m_box_list.end(), det, greater_box), det);
    }
}

} // namespace detect
} // namespace dl
