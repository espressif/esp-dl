#include "dl_base_layernorm.hpp"
#include "dl_base_roofline_gate.hpp"
#include "dl_layernorm_kernel.hpp"
#include <algorithm>
#include <vector>

namespace dl {
namespace base {

struct LayerNormalization::Impl {
    // PIE Pass-1 uses signed int32 readouts for int16 sum (max 32768 * n <= INT32_MAX at n <= 65535)
    // and int8 sumsq (max 16384 * n <= INT32_MAX at n <= 131071); cap quantized inner_dim at 65535.
    static constexpr int kMaxQuantInnerDim = 65535;

    static bool check_args(
        const LayerNormalization &self, TensorBase *input, TensorBase *scale, TensorBase *bias, TensorBase *output)
    {
        if (!input || !output) {
            ESP_LOGE("LayerNormalization", "Null input or output tensor");
            return false;
        }

        const dtype_t dtype = input->dtype;
        if (dtype != DATA_TYPE_INT8 && dtype != DATA_TYPE_INT16 && dtype != DATA_TYPE_FLOAT) {
            ESP_LOGE("LayerNormalization", "Unsupported input dtype: %d", static_cast<int>(dtype));
            return false;
        }
        if (output->dtype != dtype || (scale && scale->dtype != dtype) || (bias && bias->dtype != dtype)) {
            ESP_LOGE("LayerNormalization",
                     "Input, output, scale, and bias dtypes must match (input=%d)",
                     static_cast<int>(dtype));
            return false;
        }

        const std::vector<int> &x_shape = input->shape;
        const int valid_axis = (self.m_axis < 0) ? (static_cast<int>(x_shape.size()) + self.m_axis) : self.m_axis;
        if (valid_axis < 0 || valid_axis > static_cast<int>(x_shape.size())) {
            ESP_LOGE("LayerNormalization",
                     "Axis %d out of range for rank %d",
                     self.m_axis,
                     static_cast<int>(x_shape.size()));
            return false;
        }

        int outer_dim = 1;
        for (int i = 0; i < valid_axis; ++i) {
            outer_dim *= x_shape[i];
        }
        int inner_dim = 1;
        for (size_t i = static_cast<size_t>(valid_axis); i < x_shape.size(); ++i) {
            inner_dim *= x_shape[i];
        }
        if (outer_dim <= 0 || inner_dim <= 0) {
            ESP_LOGE("LayerNormalization", "Non-positive dimensions (outer=%d, inner=%d)", outer_dim, inner_dim);
            return false;
        }
        if (dtype != DATA_TYPE_FLOAT && inner_dim > kMaxQuantInnerDim) {
            ESP_LOGE("LayerNormalization",
                     "Quantized inner_dim (%d) exceeds maximum supported length (%d)",
                     inner_dim,
                     kMaxQuantInnerDim);
            return false;
        }
        if (scale && scale->get_size() != inner_dim) {
            ESP_LOGE("LayerNormalization", "Scale size (%d) != inner_dim (%d)", scale->get_size(), inner_dim);
            return false;
        }
        if (bias && bias->get_size() != inner_dim) {
            ESP_LOGE("LayerNormalization", "Bias size (%d) != inner_dim (%d)", bias->get_size(), inner_dim);
            return false;
        }
        return true;
    }

    static void fill_args(const LayerNormalization &self,
                          LayerNormArgs &args,
                          TensorBase *input,
                          TensorBase *scale,
                          TensorBase *bias,
                          TensorBase *output)
    {
        const dtype_t dtype = input->dtype;
        const std::vector<int> &x_shape = input->shape;
        const int valid_axis = (self.m_axis < 0) ? (static_cast<int>(x_shape.size()) + self.m_axis) : self.m_axis;

        int outer_dim = 1;
        for (int i = 0; i < valid_axis; ++i) {
            outer_dim *= x_shape[i];
        }
        int inner_dim = 1;
        for (size_t i = static_cast<size_t>(valid_axis); i < x_shape.size(); ++i) {
            inner_dim *= x_shape[i];
        }

        args.output_element = output->get_element_ptr();
        args.input_element = input->get_element_ptr();
        args.scale_element = scale ? scale->get_element_ptr() : nullptr;
        args.bias_element = bias ? bias->get_element_ptr() : nullptr;
        args.inner_dim = inner_dim;
        args.outer_num = outer_dim;
        args.inv_n = 1.0f / static_cast<float>(inner_dim);
        args.epsilon = self.m_epsilon;
        args.dtype = dtype;

        if (dtype == DATA_TYPE_FLOAT) {
            args.inv_n2_is2 = 0.0f;
            args.scale_x = 1.0f;
            args.s_total_base = 0;
            args.e_b_minus_y = bias ? 0 : -1024;
            args.s2_max = 14;
            return;
        }

        const int e_x = input->exponent;
        const int e_w = scale ? static_cast<int>(scale->exponent) : 0;
        const int e_b = bias ? static_cast<int>(bias->exponent) : 0;
        const int e_y = output->exponent;
        const bool has_bias = (bias != nullptr);

        const float scale_x = dl::pow2_f32(e_x);
        // Prevent -ffast-math reassociation into (inv_n * scale_x)^2 so e_x >= 64 matches esp-ppq bit-exact.
        const volatile float inv_n2 = args.inv_n * args.inv_n;
        const volatile float scale_x2 = scale_x * scale_x;
        args.inv_n2_is2 = inv_n2 * scale_x2;
        args.scale_x = scale_x;
        args.s_total_base = 15 - (e_w - e_y);
        int e_b_minus_y = has_bias ? (e_b - e_y) : -1024;
        args.s2_max = has_bias ? std::clamp(14 + (e_y - e_b), 8, 20) : 14;
        if (has_bias && e_b_minus_y < -8) {
            // PyTorch bias=false exports an all-zero tensor quantized to e_b = -23 (scale_threshold = 1e-7).
            // Detect all-zero bias when e_b - e_y < -8 so s8 rows avoid the scalar extreme-bias path while
            // preserving s2_max for 100% bit-exact s1/s2 parity with esp-ppq.
            const uint8_t *b_bytes = static_cast<const uint8_t *>(args.bias_element);
            const size_t nbytes = static_cast<size_t>(inner_dim) * dtype_sizeof(dtype);
            bool all_zero = (b_bytes != nullptr);
            for (size_t i = 0; i < nbytes; ++i) {
                if (b_bytes[i] != 0) {
                    all_zero = false;
                    break;
                }
            }
            if (all_zero) {
                e_b_minus_y = -1024;
            }
        }
        args.e_b_minus_y = e_b_minus_y;
    }

#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
private:
    static bool should_split_auto(const LayerNormArgs &args)
    {
        const uint64_t outer = static_cast<uint64_t>(args.outer_num);
        const uint64_t inner = static_cast<uint64_t>(args.inner_dim);
        const uint64_t elems = outer * inner;
        const uint64_t bpe = dtype_sizeof(args.dtype);
        const bool is_psram = roofline::any_external_ram(args.input_element, args.output_element);

#if CONFIG_PIE_V1_BOOST
        // ESP32-S3 has a shared 64 KB DCache: 2-pass Norm rows > 8 KB evict each other between Pass 1 & Pass 2.
        if (is_psram && inner * bpe > 8192) {
            return false;
        }
#endif

        uint32_t c_elem_q4 = 0;
        uint32_t c_slice = 0;
#if CONFIG_PIE_V2_BOOST
        if (args.dtype == DATA_TYPE_FLOAT) {
            c_elem_q4 = 29 * 16;
            c_slice = 48;
        } else if (args.dtype == DATA_TYPE_INT16) {
            c_elem_q4 = 48;
            c_slice = 212;
        } else {
            c_elem_q4 = 36;
            c_slice = 212;
        }
#elif CONFIG_PIE_V1_BOOST
        if (args.dtype == DATA_TYPE_FLOAT) {
            c_elem_q4 = 29 * 16;
            c_slice = 206;
        } else {
            c_elem_q4 = 64;
            c_slice = 330;
        }
#else
        if (args.dtype == DATA_TYPE_FLOAT) {
            c_elem_q4 = 34 * 16;
            c_slice = 273;
        } else if (args.dtype == DATA_TYPE_INT16) {
            c_elem_q4 = 47 * 16;
            c_slice = 529;
        } else {
            c_elem_q4 = 60 * 16;
            c_slice = 695;
        }
#endif

        const uint64_t working_bytes = elems * bpe;
        const roofline::RooflineWork work{
            roofline::estimate_cycles(static_cast<uint32_t>(elems), c_elem_q4, static_cast<uint32_t>(outer), c_slice),
            working_bytes * 2,
            working_bytes,
            static_cast<uint32_t>(args.outer_num / 2),
            static_cast<uint32_t>(args.outer_num),
            is_psram,
        };
        return roofline::should_dispatch_dual_core(work);
    }

    static __attribute__((noinline)) void split_and_dispatch_dual_core(layernorm_fn_t fn, LayerNormArgs &t0)
    {
        const int half_outer = t0.outer_num / 2;
        const size_t elem_bytes = dtype_sizeof(t0.dtype);
        const size_t row_offset_bytes =
            static_cast<size_t>(half_outer) * static_cast<size_t>(t0.inner_dim) * elem_bytes;

        LayerNormArgs t1 = t0;
        t1.outer_num = t0.outer_num - half_outer;
        t1.input_element = static_cast<const uint8_t *>(t0.input_element) + row_offset_bytes;
        t1.output_element = static_cast<uint8_t *>(t0.output_element) + row_offset_bytes;
        t0.outer_num = half_outer;
        forward_dual_core(fn, &t0, &t1);
    }

public:
    static bool try_dispatch_dual_core(layernorm_fn_t fn, LayerNormArgs &args, runtime_mode_t mode)
    {
        if (mode != RUNTIME_MODE_MULTI_CORE && mode != RUNTIME_MODE_AUTO) {
            return false;
        }
        if (args.outer_num < 2) {
            return false;
        }
        if (mode == RUNTIME_MODE_AUTO && !should_split_auto(args)) {
            return false;
        }
        split_and_dispatch_dual_core(fn, args);
        return true;
    }
#endif
};

void LayerNormalization::operator()(
    TensorBase *input, TensorBase *scale, TensorBase *bias, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_args(*this, input, scale, bias, output)) {
        return;
    }
    LayerNormArgs args;
    Impl::fill_args(*this, args, input, scale, bias, output);
    layernorm_fn_t fn = layernorm_select_kernel(args);
    if (!fn) {
        return;
    }
#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
    if (!Impl::try_dispatch_dual_core(fn, args, mode)) {
        fn(&args);
    }
#else
    (void)mode;
    fn(&args);
#endif
}

} // namespace base
} // namespace dl
