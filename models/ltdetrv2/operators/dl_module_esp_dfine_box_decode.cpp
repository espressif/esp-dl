// ---------------------------------------------------------------------------
// dl::module::EspDFineBoxDecode — fused D-FINE ``distance2bbox`` decoder.
//
// Two element-wise passes over the flattened row iterator (rows == prod of
// all leading dims). Points, distance, and boxes each have last dim 4.
// Internal arithmetic is fp32 so the ``rs`` / ``wh_scale`` / lt / rb
// intermediates never traverse a per-tensor quantization boundary; only
// the two activation inputs (``points``, ``distance``) and the output are
// re-quantized.
// ---------------------------------------------------------------------------

#include "dl_module_esp_dfine_box_decode.hpp"

#include "dl_define.hpp"
#include "dl_model_context.hpp"
#include "dl_tensor_base.hpp"
#include "dl_tool.hpp"
#include "esp_log.h"
#include "fbs_model.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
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

} // namespace

// ---------------------------------------------------------------------------
EspDFineBoxDecode::EspDFineBoxDecode(const char *name, module_inplace_t inplace, quant_type_t quant_type) :
    Module(name, inplace, quant_type)
{
}

std::vector<std::vector<int>> EspDFineBoxDecode::get_output_shape(std::vector<std::vector<int>> &input_shapes)
{
    // Output layout mirrors ``points`` (index 0): [..., 4].
    if (input_shapes.size() < 2 || input_shapes[0].empty()) {
        ESP_LOGE("EspDFineBoxDecode", "expected at least (points, distance) input shapes");
        return {};
    }
    return {input_shapes[0]};
}

void EspDFineBoxDecode::forward(ModelContext *context, runtime_mode_t /*mode*/)
{
    if (!context || m_inputs_index.size() < 3 || m_outputs_index.empty()) {
        ESP_LOGE("EspDFineBoxDecode", "invalid inputs/outputs count");
        return;
    }
    TensorBase *points_t = context->get_tensor(m_inputs_index[0]);
    TensorBase *distance_t = context->get_tensor(m_inputs_index[1]);
    TensorBase *reg_scale_t = context->get_tensor(m_inputs_index[2]);
    TensorBase *boxes_t = context->get_tensor(m_outputs_index[0]);
    if (!points_t || !distance_t || !reg_scale_t || !boxes_t) {
        ESP_LOGE("EspDFineBoxDecode", "null input/output tensor");
        return;
    }
    if (points_t->shape != distance_t->shape || points_t->shape != boxes_t->shape) {
        ESP_LOGE("EspDFineBoxDecode", "points/distance/boxes shapes must match");
        return;
    }

    const int rank = static_cast<int>(points_t->shape.size());
    if (rank < 1) {
        return;
    }
    const int last = points_t->shape[rank - 1];
    if (last != 4) {
        ESP_LOGE("EspDFineBoxDecode", "points last dim must be 4, got %d", last);
        return;
    }
    int64_t rows = 1;
    for (int i = 0; i < rank - 1; ++i) {
        rows *= points_t->shape[i];
    }
    if (rows <= 0) {
        return;
    }

    const float points_scale =
        (points_t->dtype == DATA_TYPE_FLOAT) ? 1.0f : dequant_scale_from_exponent(points_t->exponent);
    const float distance_scale =
        (distance_t->dtype == DATA_TYPE_FLOAT) ? 1.0f : dequant_scale_from_exponent(distance_t->exponent);
    const float boxes_inv_scale =
        (boxes_t->dtype == DATA_TYPE_FLOAT) ? 1.0f : rescale_to_int_from_exponent(boxes_t->exponent);

    // ``reg_scale`` is a scalar / 1-element parameter. Load the first
    // element and normalize sign so the fp32 math never divides by a
    // negative number — matches ``torch.abs(reg_scale)`` in the reference.
    float rs = 0.0f;
    if (reg_scale_t->dtype == DATA_TYPE_FLOAT) {
        rs = static_cast<const float *>(reg_scale_t->data)[0];
    } else {
        const float rs_scale = dequant_scale_from_exponent(reg_scale_t->exponent);
        rs = load_float_element(reg_scale_t->data, 0, reg_scale_t->dtype, rs_scale);
    }
    rs = std::fabs(rs);
    if (rs <= 0.0f) {
        ESP_LOGE("EspDFineBoxDecode", "|reg_scale| must be > 0, got %.6g", rs);
        return;
    }
    const float half_rs = 0.5f * rs;
    const float inv_rs = 1.0f / rs;

    const void *points_data = points_t->data;
    const void *distance_data = distance_t->data;
    void *boxes_data = boxes_t->data;

    for (int64_t r = 0; r < rows; ++r) {
        const int base = static_cast<int>(r * 4);

        const float px = load_float_element(points_data, base + 0, points_t->dtype, points_scale);
        const float py = load_float_element(points_data, base + 1, points_t->dtype, points_scale);
        const float pw = load_float_element(points_data, base + 2, points_t->dtype, points_scale);
        const float ph = load_float_element(points_data, base + 3, points_t->dtype, points_scale);

        const float dl = load_float_element(distance_data, base + 0, distance_t->dtype, distance_scale);
        const float dt = load_float_element(distance_data, base + 1, distance_t->dtype, distance_scale);
        const float dr = load_float_element(distance_data, base + 2, distance_t->dtype, distance_scale);
        const float db = load_float_element(distance_data, base + 3, distance_t->dtype, distance_scale);

        const float wh_x = pw * inv_rs;
        const float wh_y = ph * inv_rs;

        const float lt_x = (half_rs + dl) * wh_x;
        const float lt_y = (half_rs + dt) * wh_y;
        const float rb_x = (half_rs + dr) * wh_x;
        const float rb_y = (half_rs + db) * wh_y;

        const float xy1_x = px - lt_x;
        const float xy1_y = py - lt_y;
        const float xy2_x = px + rb_x;
        const float xy2_y = py + rb_y;

        const float cx = (xy1_x + xy2_x) * 0.5f;
        const float cy = (xy1_y + xy2_y) * 0.5f;
        const float nw = xy2_x - xy1_x;
        const float nh = xy2_y - xy1_y;

        store_float_element(boxes_data, base + 0, boxes_t->dtype, cx, boxes_inv_scale);
        store_float_element(boxes_data, base + 1, boxes_t->dtype, cy, boxes_inv_scale);
        store_float_element(boxes_data, base + 2, boxes_t->dtype, nw, boxes_inv_scale);
        store_float_element(boxes_data, base + 3, boxes_t->dtype, nh, boxes_inv_scale);
    }
}

void EspDFineBoxDecode::print()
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
    ESP_LOGI("EspDFineBoxDecode", "quant_type=%s", qt);
}

Module *EspDFineBoxDecode::deserialize(fbs::FbsModel *fbs_model, std::string node_name)
{
    quant_type_t quant_type = QUANT_TYPE_NONE;
    fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);

    return new EspDFineBoxDecode(node_name.c_str(), MODULE_NON_INPLACE, quant_type);
}

} // namespace module
} // namespace dl
