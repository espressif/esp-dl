#pragma once

#include "dl_math.hpp"
#include "dl_module_base.hpp"
#include "dl_module_lut.hpp"

namespace dl {
namespace module {
/**
 * @brief: Calculates the natural log of the given input tensor, element-wise.
 *         Supports float, int16_t and int8_t.
 */
class Log : public Module {
public:
    /**
     * @brief Construct a new Log object.
     *
     * @param name            name of module
     * @param inplace         inplace type.
     */
    Log(const char *name = NULL,
        module_inplace_t inplace = MODULE_NON_INPLACE,
        quant_type_t quant_type = QUANT_TYPE_NONE) :
        Module(name, inplace, quant_type)
    {
    }

    /**
     * @brief Destroy the Log object.
     */
    ~Log() {}

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes)
    {
        std::vector<std::vector<int>> output_shapes(1, input_shapes[0]);
        return output_shapes;
    }

    static inline float fast_logf(float x)
    {
#if defined(__XTENSA__) && CONFIG_IDF_TARGET_ESP32S3
        uint32_t u;
        __asm__("rfr %0, %1" : "=a"(u) : "f"(x));
        // Fallback to libm for non-positive, subnormal, Inf, or NaN inputs.
        if (__builtin_expect((u - 0x00800000u) >= 0x7f000000u, 0)) {
            return logf(x);
        }
        const int32_t e = static_cast<int32_t>(u - 0x3f3504f3u) >> 23;
        const uint32_t mu = u - (static_cast<uint32_t>(e) << 23);
        float m;
        __asm__("wfr %0, %1" : "=f"(m) : "a"(mu));
        const float f = m - 1.0f;
        const float f2 = f * f;
        // Degree-9 minimax polynomial for (log1p(f) - f) / f^2 on [sqrt(0.5)-1, sqrt(2)-1]:
        // <= 1 ULP vs correctly rounded float(log((double)x)) across all positive normals
        // with ESP32-S3 FMA (madd.s); <= 2 ULP without FMA or vs newlib logf.
        float p = 9.004202485e-02f;
        p = p * f - 1.425779462e-01f;
        p = p * f + 1.480645984e-01f;
        p = p * f - 1.657504737e-01f;
        p = p * f + 1.997310519e-01f;
        p = p * f - 2.500160933e-01f;
        p = p * f + 3.333365917e-01f;
        p = p * f - 4.999999404e-01f;
        p = p * f2 + f;
        const float ef = static_cast<float>(e);
        return ef * 0.693145751953125f + (p + ef * 1.428606765330187e-06f);
#else
        return logf(x);
#endif
    }

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO)
    {
        if (quant_type == QUANT_TYPE_SYMM_8BIT) {
            forward_template<int8_t>(context, mode);
        } else if (quant_type == QUANT_TYPE_SYMM_16BIT) {
            forward_template<int16_t>(context, mode);
        } else if (quant_type == QUANT_TYPE_FLOAT32) {
            TensorBase *input = context->get_tensor(m_inputs_index[0]);
            TensorBase *output = context->get_tensor(m_outputs_index[0]);
            const float *__restrict input_ptr = (const float *)input->get_element_ptr();
            float *__restrict output_ptr = (float *)output->get_element_ptr();

            for (size_t i = 0; i < input->size; i++) {
                output_ptr[i] = fast_logf(input_ptr[i]);
            }
        }
    }

    template <typename T>
    void forward_template(ModelContext *context, runtime_mode_t mode)
    {
        TensorBase *input = context->get_tensor(m_inputs_index[0]);
        TensorBase *output = context->get_tensor(m_outputs_index[0]);
        T *input_ptr = (T *)input->get_element_ptr();
        T *output_ptr = (T *)output->get_element_ptr();

        float input_scale = DL_SCALE(input->exponent);
        float output_scale = DL_RESCALE(output->exponent);
        for (size_t i = 0; i < input->size; i++) {
            float temp = input_ptr[i] * input_scale;
            temp = logf(temp);
            tool::truncate(output_ptr[i], tool::round(temp * output_scale));
        }
    }

    void forward_args(void *args) {}

    /**
     * @brief deserialize Log module instance by node serialization information
     */
    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name)
    {
        Module *op = nullptr;
        quant_type_t quant_type;
        fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);

        // Create module
        if (quant_type == QUANT_TYPE_SYMM_8BIT || quant_type == QUANT_TYPE_SYMM_16BIT) {
            if (LUT::has_lut(fbs_model, node_name)) {
                op = new LUT(node_name.c_str(), MODULE_INPLACE_CHANGED_BUFFER, quant_type);
            } else {
                op = new Log(node_name.c_str(), MODULE_INPLACE_CHANGED_BUFFER, quant_type);
            }
        } else {
            op = new Log(node_name.c_str(), MODULE_INPLACE_CHANGED_BUFFER, quant_type);
        }
        op->print();

        return op;
    }

    void print() { ESP_LOGI("Log", "quant_type: %s.", quant_type_to_string(quant_type)); }
};
} // namespace module
} // namespace dl
