#include "dl_base_rmsnorm.hpp"
#include "dl_base_roofline_gate.hpp"
#include "dl_rmsnorm_kernel.hpp"
#include <vector>

namespace dl {
namespace base {

struct RMSNormalization::Impl {
    static bool check_args(const RMSNormalization &self, TensorBase *input, TensorBase *scale, TensorBase *output)
    {
        if (!input || !scale || !output) {
            return false;
        }

        const dtype_t dtype = input->dtype;
        if (dtype != DATA_TYPE_INT8 && dtype != DATA_TYPE_INT16 && dtype != DATA_TYPE_FLOAT) {
            return false;
        }
        if (output->dtype != dtype) {
            return false;
        }
        if (scale->dtype != dtype && !(dtype != DATA_TYPE_FLOAT && scale->dtype == DATA_TYPE_FLOAT)) {
            return false;
        }

        const std::vector<int> &x_shape = input->shape;
        const int valid_axis = (self.m_axis < 0) ? (static_cast<int>(x_shape.size()) + self.m_axis) : self.m_axis;
        if (valid_axis < 0 || valid_axis > static_cast<int>(x_shape.size())) {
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
            return false;
        }
        if (scale->get_size() != inner_dim) {
            ESP_LOGE("RMSNormalization", "Scale size (%d) != inner_dim (%d)", scale->get_size(), inner_dim);
            return false;
        }
        return true;
    }

    static void fill_args(
        const RMSNormalization &self, RMSNormArgs &args, TensorBase *input, TensorBase *scale, TensorBase *output)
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

        const float inv_n = 1.0f / static_cast<float>(inner_dim);
        args.output_element = output->get_element_ptr();
        args.input_element = input->get_element_ptr();
        args.scale_element = scale->get_element_ptr();
        args.inner_dim = inner_dim;
        args.outer_num = outer_dim;
        args.epsilon = self.m_epsilon;
        args.dtype = dtype;
        args.scale_dtype = scale->dtype;

        if (dtype == DATA_TYPE_FLOAT) {
            args.inv_n_is2 = inv_n;
            args.scale_x = 1.0f;
            args.s_total_base = 0;
            return;
        }

        const int e_x = input->exponent;
        const int e_y = output->exponent;

        const float scale_x = dl::pow2_f32(e_x);
        args.inv_n_is2 = inv_n * (scale_x * scale_x);

        if (scale->dtype == DATA_TYPE_FLOAT) {
            args.scale_x = dl::pow2_f32(e_x - e_y);
            args.s_total_base = 0;
            return;
        }

        const int e_w = scale->exponent;
        args.scale_x = scale_x;
        args.s_total_base = 15 - (e_w - e_y);
    }

#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
private:
    static bool should_split_auto(const RMSNormArgs &args)
    {
        const uint64_t outer = static_cast<uint64_t>(args.outer_num);
        const uint64_t inner = static_cast<uint64_t>(args.inner_dim);
        const uint64_t elems = outer * inner;
        const uint64_t bpe = dtype_sizeof(args.dtype);
        const bool is_f32w = (args.dtype != DATA_TYPE_FLOAT && args.scale_dtype == DATA_TYPE_FLOAT);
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
            c_elem_q4 = 18 * 16;
            c_slice = 52;
        } else if (is_f32w) {
            c_elem_q4 = 14 * 16;
            c_slice = 60;
        } else if (args.dtype == DATA_TYPE_INT16) {
            c_elem_q4 = 30;
            c_slice = 130;
        } else {
            c_elem_q4 = 25;
            c_slice = 128;
        }
#elif CONFIG_PIE_V1_BOOST
        if (args.dtype == DATA_TYPE_FLOAT) {
            c_elem_q4 = 17 * 16;
            c_slice = 158;
        } else if (is_f32w) {
            c_elem_q4 = 12 * 16;
            c_slice = 120;
        } else {
            c_elem_q4 = 54;
            c_slice = 224;
        }
#else
        if (args.dtype == DATA_TYPE_FLOAT) {
            c_elem_q4 = 18 * 16;
            c_slice = 164;
        } else if (is_f32w) {
            c_elem_q4 = 54 * 16;
            c_slice = 210;
        } else if (args.dtype == DATA_TYPE_INT16) {
            c_elem_q4 = 35 * 16;
            c_slice = 244;
        } else {
            c_elem_q4 = 48 * 16;
            c_slice = 283;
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

    static __attribute__((noinline)) void split_and_dispatch_dual_core(rmsnorm_fn_t fn, RMSNormArgs &t0)
    {
        const int half_outer = t0.outer_num / 2;
        const size_t elem_bytes = dtype_sizeof(t0.dtype);
        const size_t row_offset_bytes =
            static_cast<size_t>(half_outer) * static_cast<size_t>(t0.inner_dim) * elem_bytes;

        RMSNormArgs t1 = t0;
        t1.outer_num = t0.outer_num - half_outer;
        t1.input_element = static_cast<const uint8_t *>(t0.input_element) + row_offset_bytes;
        t1.output_element = static_cast<uint8_t *>(t0.output_element) + row_offset_bytes;
        t0.outer_num = half_outer;
        forward_dual_core(fn, &t0, &t1);
    }

public:
    static bool try_dispatch_dual_core(rmsnorm_fn_t fn, RMSNormArgs &args, runtime_mode_t mode)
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

void RMSNormalization::operator()(TensorBase *input, TensorBase *scale, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_args(*this, input, scale, output)) {
        return;
    }
    RMSNormArgs args;
    Impl::fill_args(*this, args, input, scale, output);
    rmsnorm_fn_t fn = rmsnorm_select_kernel(args);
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
