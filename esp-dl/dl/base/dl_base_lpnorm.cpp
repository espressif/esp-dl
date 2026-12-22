#include "dl_base_lpnorm.hpp"
#include "dl_base_roofline_gate.hpp"
#include "dl_lpnorm_kernel.hpp"
#include "esp_log.h"
#include <cstring>
#include <vector>

namespace dl {
namespace base {

struct LpNormalization::Impl {
    static bool check_args(const LpNormalization &self, TensorBase *input, TensorBase *output)
    {
        if (!input || !output) {
            return false;
        }

        if (self.m_p != 1 && self.m_p != 2) {
            ESP_LOGE("LpNormalization", "Unsupported norm order p=%d (only p=1 or p=2 is supported)", self.m_p);
            return false;
        }

        const dtype_t dtype = input->dtype;
        if (dtype != DATA_TYPE_INT8 && dtype != DATA_TYPE_INT16 && dtype != DATA_TYPE_FLOAT) {
            ESP_LOGE("LpNormalization", "Unsupported input dtype: %d", static_cast<int>(dtype));
            return false;
        }
        if (output->dtype != dtype) {
            ESP_LOGE("LpNormalization",
                     "Output dtype (%d) != input dtype (%d)",
                     static_cast<int>(output->dtype),
                     static_cast<int>(dtype));
            return false;
        }

        const std::vector<int> &shape = input->shape;
        const int dims = static_cast<int>(shape.size());
        const int pos_axis = (self.m_axis < 0) ? (dims + self.m_axis) : self.m_axis;
        if (pos_axis < 0 || pos_axis >= dims) {
            ESP_LOGE("LpNormalization", "Axis %d out of range for rank %d", self.m_axis, dims);
            return false;
        }

        int outer_num = 1;
        for (int i = 0; i < pos_axis; ++i) {
            outer_num *= shape[i];
        }
        const int reduce_len = shape[pos_axis];
        int inner_stride = 1;
        for (int i = pos_axis + 1; i < dims; ++i) {
            inner_stride *= shape[i];
        }

        if (outer_num <= 0 || reduce_len <= 0 || inner_stride <= 0) {
            return false;
        }
        return true;
    }

    static void fill_args(const LpNormalization &self, LpNormArgs &args, TensorBase *input, TensorBase *output)
    {
        const dtype_t dtype = input->dtype;
        const std::vector<int> &shape = input->shape;
        const int dims = static_cast<int>(shape.size());
        const int pos_axis = (self.m_axis < 0) ? (dims + self.m_axis) : self.m_axis;

        int outer_num = 1;
        for (int i = 0; i < pos_axis; ++i) {
            outer_num *= shape[i];
        }
        const int reduce_len = shape[pos_axis];
        int inner_stride = 1;
        for (int i = pos_axis + 1; i < dims; ++i) {
            inner_stride *= shape[i];
        }

        const int32_t elem_bytes = static_cast<int32_t>(dtype_sizeof(dtype));
        args.output_element = output->get_element_ptr();
        args.input_element = input->get_element_ptr();
        args.outer_num = outer_num;
        args.reduce_len = reduce_len;
        args.inner_stride = inner_stride;
        args.row_stride_bytes = inner_stride * elem_bytes;
        args.outer_stride_bytes = reduce_len * args.row_stride_bytes;
        args.out_scale = (dtype == DATA_TYPE_FLOAT) ? 1.0f : dl::inv_pow2_f32(output->exponent);
        args.p = (self.m_p == 1) ? 1 : 2;
        args.dtype = dtype;
    }

#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
private:
    static bool should_split_auto(const LpNormArgs &args, uint32_t saved_num, uint32_t total_den)
    {
        const bool is_ir = (args.inner_stride == 1);
        const bool is_p2 = (args.p == 2);
        const uint64_t bpe = dtype_sizeof(args.dtype);
        const bool is_psram = roofline::any_external_ram(args.input_element, args.output_element);

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
        // ESP32 has a 32 KB shared 2-way PSRAM cache: strided 2-pass InnerKeep causes severe
        // read/write-back thrashing (up to 2.4x slower on 2 cores).
        if (is_psram && !is_ir) {
            return false;
        }
#endif

        const bool is_un = (!is_ir) &&
            (((args.row_stride_bytes & 15) != 0) || ((reinterpret_cast<uintptr_t>(args.input_element) & 15u) != 0) ||
             ((reinterpret_cast<uintptr_t>(args.output_element) & 15u) != 0));
        (void)is_un;

        uint32_t c_elem_q4 = 0;
        uint32_t c_slice = 0;
#if CONFIG_PIE_V2_BOOST
        if (args.dtype == DATA_TYPE_FLOAT) {
            c_elem_q4 = (is_ir ? 15 : 12) * 16;
            c_slice = is_ir ? (is_p2 ? 46 : 28) : 0;
        } else if (args.dtype == DATA_TYPE_INT16) {
            c_elem_q4 = is_ir ? 24 : (is_un ? 140 : 26);
            c_slice = is_ir ? (is_p2 ? 100 : 73) : (is_p2 ? 81 : 67);
        } else {
            c_elem_q4 = is_ir ? 16 : (is_un ? 120 : 16);
            c_slice = is_ir ? (is_p2 ? 96 : 81) : (is_p2 ? 85 : 70);
        }
#elif CONFIG_PIE_V1_BOOST
        if (args.dtype == DATA_TYPE_FLOAT) {
            c_elem_q4 = (is_ir ? 12 : 9) * 16;
            c_slice = is_p2 ? 155 : 88;
        } else {
            c_elem_q4 = (!is_ir && is_un) ? (18 * 16) : 32;
            c_slice = is_p2 ? 160 : 125;
        }
#else
        if (args.dtype == DATA_TYPE_FLOAT) {
            c_elem_q4 = (is_ir ? 12 : 9) * 16;
            c_slice = is_p2 ? 160 : 85;
        } else if (args.dtype == DATA_TYPE_INT16) {
            c_elem_q4 = (is_p2 ? 28 : 21) * 16;
            c_slice = is_p2 ? 250 : 148;
        } else {
            c_elem_q4 = 25 * 16;
            c_slice = is_p2 ? 220 : 145;
        }
#endif

        const uint64_t num_norms = static_cast<uint64_t>(args.outer_num) * static_cast<uint64_t>(args.inner_stride);
        const uint64_t total_elems = num_norms * static_cast<uint64_t>(args.reduce_len);
        const uint64_t working_bytes = total_elems * bpe;
        const roofline::RooflineWork work{
            roofline::estimate_cycles(
                static_cast<uint32_t>(total_elems), c_elem_q4, static_cast<uint32_t>(num_norms), c_slice),
            working_bytes * 2,
            working_bytes,
            saved_num,
            total_den,
            is_psram,
        };
        return roofline::should_dispatch_dual_core(work);
    }

    // half_inner == 0 splits outer_num; half_inner > 0 splits inner_stride aligned to 16B lanes.
    static __attribute__((noinline)) void split_and_dispatch_dual_core(lpnorm_fn_t fn, LpNormArgs &t0, int half_inner)
    {
        LpNormArgs t1 = t0;
        if (half_inner == 0) {
            const int half_outer = t0.outer_num / 2;
            const size_t offset_bytes = static_cast<size_t>(half_outer) * static_cast<size_t>(t0.outer_stride_bytes);
            t1.outer_num = t0.outer_num - half_outer;
            t1.input_element = static_cast<const uint8_t *>(t0.input_element) + offset_bytes;
            t1.output_element = static_cast<uint8_t *>(t0.output_element) + offset_bytes;
            t0.outer_num = half_outer;
        } else {
            const size_t offset_bytes = static_cast<size_t>(half_inner) * dtype_sizeof(t0.dtype);
            t1.inner_stride = t0.inner_stride - half_inner;
            t1.input_element = static_cast<const uint8_t *>(t0.input_element) + offset_bytes;
            t1.output_element = static_cast<uint8_t *>(t0.output_element) + offset_bytes;
            t0.inner_stride = half_inner;
        }
        forward_dual_core(fn, &t0, &t1);
    }

public:
    static bool try_dispatch_dual_core(lpnorm_fn_t fn, LpNormArgs &args, runtime_mode_t mode)
    {
        if (mode != RUNTIME_MODE_MULTI_CORE && mode != RUNTIME_MODE_AUTO) {
            return false;
        }

        const bool outer_ok = (args.outer_num >= 2);
        const uint32_t saved_a = outer_ok ? static_cast<uint32_t>(args.outer_num / 2) : 0;
        const uint32_t den_a = outer_ok ? static_cast<uint32_t>(args.outer_num) : 0;

        const int lanes = (args.dtype == DATA_TYPE_INT8) ? 16 : ((args.dtype == DATA_TYPE_INT16) ? 8 : 4);
        const int half_i = (args.inner_stride / 2) & ~(lanes - 1);
        const bool inner_ok = (args.inner_stride > 1) && (half_i >= lanes) && ((args.inner_stride - half_i) >= lanes);
        uint32_t saved_b = 0;
        uint32_t den_b = 0;
        if (inner_ok) {
            const int lane_shift = (args.dtype == DATA_TYPE_INT8) ? 4 : ((args.dtype == DATA_TYPE_INT16) ? 3 : 2);
            const uint32_t t0 = static_cast<uint32_t>(half_i >> lane_shift);
            const uint32_t t1 = static_cast<uint32_t>((args.inner_stride - half_i + lanes - 1) >> lane_shift);
            saved_b = (t0 < t1) ? t0 : t1;
            den_b = t0 + t1;
        }

        if (!outer_ok && !inner_ok) {
            return false;
        }

        // Prefer outer split for cache-line contiguity; upgrade to inner split when inner_stride is wide
        // enough (>= 128 B to avoid cache-line false sharing) AND strictly better balanced (e.g. outer=3 vs 1:1 inner).
        int half_inner = 0;
        uint32_t saved_num = saved_a;
        uint32_t total_den = den_a;
        if (!outer_ok ||
            (inner_ok && args.row_stride_bytes >= 128 &&
             static_cast<uint64_t>(saved_b) * den_a > static_cast<uint64_t>(saved_a) * den_b)) {
            half_inner = half_i;
            saved_num = saved_b;
            total_den = den_b;
        }

        if (mode == RUNTIME_MODE_AUTO && !should_split_auto(args, saved_num, total_den)) {
            return false;
        }

        split_and_dispatch_dual_core(fn, args, half_inner);
        return true;
    }
#endif
};

void LpNormalization::operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode) const
{
    if (!input || !output) {
        return;
    }
    if (input->shape.empty()) {
        std::memset(output->get_element_ptr(), 0, output->get_bytes());
        return;
    }
    if (!Impl::check_args(*this, input, output)) {
        return;
    }

    LpNormArgs args;
    Impl::fill_args(*this, args, input, output);
    lpnorm_fn_t fn = lpnorm_select_kernel(args);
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
