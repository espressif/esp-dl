#include "dl_base_conv.hpp"
#include "dl_conv_kernel.hpp"
#include "dl_tool.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include <algorithm>
#include <climits>

namespace dl {
namespace base {

#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
// Minimum MACs required for dual-core Conv to overcome FreeRTOS dispatch overhead.
// Calibrated on real hardware across ESP32-P4 (~17 us dispatch), ESP32-S3 (~39 us),
// and ESP32 (~47 us, scalar/MAC16).
static inline int64_t conv_dual_core_minimum_macs(const ConvArgs &a)
{
#if CONFIG_PIE_V2_BOOST
    if (a.is_depthwise) {
        return (a.quant_type == QUANT_TYPE_SYMM_8BIT) ? (40 * 1024) : (24 * 1024);
    }
    if (a.quant_type == QUANT_TYPE_SYMM_8BIT) {
        return 256 * 1024;
    }
    if (a.quant_type == QUANT_TYPE_SYMM_W8A16) {
        return 64 * 1024;
    }
    return 96 * 1024;
#elif CONFIG_PIE_V1_BOOST
    if (a.is_depthwise) {
        return (a.quant_type == QUANT_TYPE_SYMM_8BIT) ? (48 * 1024) : (24 * 1024);
    }
    if (a.quant_type == QUANT_TYPE_SYMM_8BIT) {
        return 512 * 1024;
    }
    if (a.quant_type == QUANT_TYPE_SYMM_W8A16) {
        return 96 * 1024;
    }
    return 192 * 1024;
#else
    if (a.is_depthwise) {
        return 4 * 1024;
    }
    const bool is_1x1 = (a.filter_height == 1 && a.filter_width == 1);
    return is_1x1 ? (32 * 1024) : (8 * 1024);
#endif
}

static inline int64_t conv_macs(const ConvArgs &a)
{
    const int64_t per_output = a.is_depthwise
        ? static_cast<int64_t>(a.output_channel) * a.filter_height * a.filter_width
        : static_cast<int64_t>(a.input_channel) * a.output_channel * a.filter_height * a.filter_width;
    return static_cast<int64_t>(a.output_height) * a.output_width * per_output;
}

// Output rows [begin, begin + count) as a shorter Conv: input_height and the h
// padding describe only the rows this slice reads, while precomputed strides stay unchanged.
static inline void set_conv_height_interval(ConvArgs &a, int begin, int count, int feat_bytes)
{
    const int first = begin * a.stride_y - a.padding_h_head;
    const int last = (begin + count - 1) * a.stride_y - a.padding_h_head + a.dilation_h * (a.filter_height - 1) + 1;
    const int input_begin = std::clamp(first, 0, a.input_height);
    const int input_end = std::clamp(last, input_begin, a.input_height);
    a.input_element = conv_ptr_add(a.input_element, input_begin * a.input_y_offset, feat_bytes);
    if (input_begin == input_end) {
        // Slice falls completely outside [0, input_height): all windows are empty.
        // Putting the full window span in padding_h_tail yields n_h_head=0, n_h_body=0,
        // n_h_tail=count across all C/PIE/1x1 drivers with zero negative input pointer offset.
        a.padding_h_head = 0;
        a.padding_h_tail = last - first;
        a.input_height = 0;
    } else {
        a.padding_h_head = input_begin - first;
        a.padding_h_tail = last - input_end;
        a.input_height = input_end - input_begin;
    }
    a.output_element = conv_ptr_add(a.output_element, begin * a.output_y_offset, feat_bytes);
    a.output_height = count;
}

// Output columns [begin, begin + count) as a narrower Conv: input_width and the w
// padding describe only the columns this slice reads, while precomputed row strides keep the original width.
static inline void set_conv_width_interval(ConvArgs &a, int begin, int count, int feat_bytes)
{
    const int first = begin * a.stride_x - a.padding_w_head;
    const int last = (begin + count - 1) * a.stride_x - a.padding_w_head + a.dilation_w * (a.filter_width - 1) + 1;
    const int input_begin = std::clamp(first, 0, a.input_width);
    const int input_end = std::clamp(last, input_begin, a.input_width);
    a.input_element = conv_ptr_add(a.input_element, input_begin * a.input_channel, feat_bytes);
    if (input_begin == input_end) {
        // Same normalization as set_conv_height_interval() for empty width slices.
        a.padding_w_head = 0;
        a.padding_w_tail = last - first;
        a.input_width = 0;
    } else {
        a.padding_w_head = input_begin - first;
        a.padding_w_tail = last - input_end;
        a.input_width = input_end - input_begin;
    }
    a.output_element = conv_ptr_add(a.output_element, begin * a.output_x_offset, feat_bytes);
    a.output_width = count;
}
#endif

struct Conv::MacShiftOwner {
    void *ptr = nullptr;
    MacShiftOwner() = default;
    MacShiftOwner(const MacShiftOwner &) = delete;
    MacShiftOwner &operator=(const MacShiftOwner &) = delete;
    ~MacShiftOwner() { reset(); }
    void reset(void *p = nullptr)
    {
        if (ptr) {
            heap_caps_free(ptr);
        }
        ptr = p;
    }
};

void Conv::operator()(
    TensorBase *input, TensorBase *filter, TensorBase *bias, TensorBase *output, runtime_mode_t mode) const
{
    MacShiftOwner mac_shift_owner;
#if CONFIG_FREERTOS_NUMBER_OF_CORES == 1
    (void)mode;
    ConvArgs args = {};
    if (!fill_args(args, mac_shift_owner, input, filter, bias, output)) {
        return;
    }
    dual_core_task_t fn = conv_select_kernel(args);
    if (fn) {
        fn(&args);
    }
#else
    ConvArgs args[2] = {};
    if (!fill_args(args[0], mac_shift_owner, input, filter, bias, output)) {
        return;
    }
    dual_core_task_t fn = conv_select_kernel(args[0]);
    if (fn) {
        const int n = split_args(args, mode);
        if (n == 1) {
            fn(&args[0]);
        } else {
            forward_dual_core(fn, &args[0], &args[1]);
        }
    }
#endif
}

bool Conv::fill_args(ConvArgs &args,
                     MacShiftOwner &mac_shift_owner,
                     TensorBase *input,
                     TensorBase *filter,
                     TensorBase *bias,
                     TensorBase *output) const
{
    mac_shift_owner.reset();
    if (m_activation != Linear && m_activation != ReLU) {
        ESP_LOGE("Conv", "Unsupported activation type: %d", static_cast<int>(m_activation));
        return false;
    }

    const int act_bytes = conv_feature_bytes(m_quant_type);
    const int filter_bytes = conv_filter_bytes(m_quant_type);
    args = {};
    args.input_element = input->get_element_ptr();
    args.output_element = output->get_element_ptr();
    args.filter_element = filter->get_element_ptr();
    args.is_depthwise = (m_group > 1);
    args.quant_type = m_quant_type;

    if (input->shape.size() == 3) {
        if (m_pads.size() < 2 || m_strides.size() < 1 || m_dilations.size() < 1) {
            ESP_LOGE("Conv",
                     "Invalid 1-D Conv params (pads=%zu, strides=%zu, dilations=%zu)",
                     m_pads.size(),
                     m_strides.size(),
                     m_dilations.size());
            return false;
        }
        args.input_height = 1;
        args.input_width = input->shape[1];
        args.input_channel = input->shape[2];
        args.dilation_h = 1;
        args.dilation_w = m_dilations[0];
        args.stride_y = 1;
        args.stride_x = m_strides[0];

        args.output_height = 1;
        args.output_width = output->shape[1];
        args.output_channel = output->shape[2];

        args.filter_height = 1;
        args.filter_width = filter->shape[0];
        if (m_group == 1) {
            args.filter_y_offset = 0;
            args.filter_c = filter->shape[1];
        } else {
            args.filter_y_offset = 16;
            args.filter_c = filter->shape[2];
        }
        args.padding_h_head = 0;
        args.padding_h_tail = 0;
        args.padding_w_head = m_pads[0];
        args.padding_w_tail = m_pads[1];
    } else if (input->shape.size() == 4) {
        if (m_pads.size() < 4 || m_strides.size() < 2 || m_dilations.size() < 2) {
            ESP_LOGE("Conv",
                     "Invalid 2-D Conv params (pads=%zu, strides=%zu, dilations=%zu)",
                     m_pads.size(),
                     m_strides.size(),
                     m_dilations.size());
            return false;
        }
        args.input_height = input->shape[1];
        args.input_width = input->shape[2];
        args.input_channel = input->shape[3];
        args.dilation_h = m_dilations[0];
        args.dilation_w = m_dilations[1];
        args.stride_y = m_strides[0];
        args.stride_x = m_strides[1];

        args.output_height = output->shape[1];
        args.output_width = output->shape[2];
        args.output_channel = output->shape[3];

        args.filter_height = filter->shape[0];
        args.filter_width = filter->shape[1];
        if (m_group == 1) {
            args.filter_y_offset = 0;
            args.filter_c = filter->shape[2];
        } else {
#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
            args.filter_y_offset = 16;
#else
            args.filter_y_offset = 0;
#endif
            args.filter_c = filter->shape[3];
        }
        args.padding_h_head = m_pads[0];
        args.padding_h_tail = m_pads[1];
        args.padding_w_head = m_pads[2];
        args.padding_w_tail = m_pads[3];
    } else {
        ESP_LOGE("Conv", "Do not support input shape.");
        return false;
    }

    if (m_group != 1 && (m_group != args.input_channel || m_group != args.output_channel)) {
        ESP_LOGE("Conv",
                 "Unsupported group=%d (only group=1 or depthwise group=%d is supported)",
                 m_group,
                 static_cast<int>(args.input_channel));
        return false;
    }

    args.filter_n_offset = 0;
    args.input_stride_y_offset = args.input_width * args.input_channel * args.stride_y;
    args.input_stride_x_offset = args.input_channel * args.stride_x;
    args.output_y_offset = args.output_width * args.output_channel;
    args.output_x_offset = args.output_channel;
    args.input_y_offset = args.input_width * args.input_channel;

    if (filter->exponent.is_per_channel()) {
#if CONFIG_PIE_V1_BOOST
        ESP_LOGE("Conv", "Per-channel filter exponent is not supported on PIE v1.");
        return false;
#elif CONFIG_PIE_V2_BOOST
        args.mac_shift = INT_MIN;
        mac_shift_owner.reset(
            tool::calloc_aligned(dl::tool::get_aligned_size(args.output_channel * act_bytes), 1, MALLOC_CAP_DEFAULT));
        if (!mac_shift_owner.ptr) {
            ESP_LOGE("conv2d", "mac_shift_ptr allocation failed");
            return false;
        }
        args.mac_shift_ptr = mac_shift_owner.ptr;
        if (act_bytes == 1) {
            int8_t *p = static_cast<int8_t *>(args.mac_shift_ptr);
            for (int i = 0; i < args.output_channel; i++) {
                p[i] = static_cast<int8_t>(output->exponent - filter->exponent.get(i) - input->exponent);
            }
        } else {
            int16_t *p = static_cast<int16_t *>(args.mac_shift_ptr);
            for (int i = 0; i < args.output_channel; i++) {
                p[i] = static_cast<int16_t>(output->exponent - filter->exponent.get(i) - input->exponent);
            }
        }
#else
        args.mac_shift = INT_MIN;
        mac_shift_owner.reset(tool::calloc_aligned(
            dl::tool::get_aligned_size(args.output_channel * (int)sizeof(int16_t)), 1, MALLOC_CAP_DEFAULT));
        if (!mac_shift_owner.ptr) {
            ESP_LOGE("conv2d", "mac_shift_ptr allocation failed");
            return false;
        }
        args.mac_shift_ptr = mac_shift_owner.ptr;
        int16_t *p = static_cast<int16_t *>(args.mac_shift_ptr);
        for (int i = 0; i < args.output_channel; i++) {
            p[i] = static_cast<int16_t>(output->exponent - filter->exponent.get(i) - input->exponent);
        }
#endif
    } else {
        args.mac_shift = output->exponent - filter->exponent - input->exponent;
#if CONFIG_PIE_V1_BOOST
        if (args.mac_shift < 0) {
            ESP_LOGE("Conv",
                     "Negative mac_shift (%d) is not supported on PIE v1.",
                     static_cast<int>(args.mac_shift));
            return false;
        }
#endif
    }

    args.bias_element = bias ? bias->get_element_ptr() : nullptr;
    args.activation_type = m_activation;

    const int u = 16 / act_bytes;
    const int n_div_x = args.output_channel / u;
    const int n_remainder = args.output_channel % u;
    args.c_div_x_1 = args.input_channel / u - 1;
    args.c_remainder = (args.input_channel % u) * act_bytes;

    args.filter_y_offset_unaligned = 0;
    args.filter_n_offset_unaligned = 0;
    args.filter_element_unaligned = n_remainder
        ? conv_ptr_add(
              args.filter_element, n_div_x * args.filter_height * args.filter_width * args.filter_c * u, filter_bytes)
        : args.filter_element;

#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
    args.dilation_y_offset_stable = args.dilation_h * args.input_channel * args.input_width;
    if (m_group == 1) {
        args.conv.n_div_x = n_div_x;
        args.conv.n_remainder = n_remainder;
        args.conv.dilation_x_offset = (args.dilation_w * args.input_channel - args.input_channel) * act_bytes;
        args.conv.dilation_y_offset = (args.dilation_y_offset_stable - args.input_channel -
                                       (args.filter_width - 1) * args.dilation_w * args.input_channel) *
            act_bytes;
    } else {
        args.dw.dilation_x_offset = args.dilation_w * args.input_channel * act_bytes;
        args.dw.dilation_y_offset =
            (args.dilation_y_offset_stable - (args.filter_width - 1) * args.dilation_w * args.input_channel) *
            act_bytes;
        const int next_hwx1 = (args.filter_width - 1) * args.dilation_w * args.input_channel +
            (args.filter_height - 1) * args.dilation_y_offset_stable;
        args.dw.next_hwx1 = 16 - next_hwx1 * act_bytes;
        args.dw.filter_w_rs1_1 = (args.filter_width >> 1) - 1;
    }
#else
    args.c.input_dilation_y_offset = args.input_width * args.input_channel * args.dilation_h;
    args.c.input_dilation_x_offset = args.input_channel * args.dilation_w;
    const int filter_in_c = (input->shape.size() == 3) ? filter->shape[1] : filter->shape[2];
    args.c.filter_y_offset_c = args.filter_width * filter_in_c;
    args.c.filter_n_offset_c = args.c.filter_y_offset_c * args.filter_height;
#endif

    return true;
}

#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
int Conv::split_args(ConvArgs args[2], runtime_mode_t mode)
{
    if (mode != RUNTIME_MODE_MULTI_CORE && mode != RUNTIME_MODE_AUTO) {
        return 1;
    }

    ConvArgs &t0 = args[0];
    if (t0.output_height < 1 || t0.output_width < 1) {
        return 1;
    }

    const bool can_h = t0.output_height >= 2 && (t0.output_height / 2) * t0.output_width >= 2;
    const bool can_w = t0.output_width >= 4;
    if (!can_h && !can_w) {
        return 1;
    }

    if (conv_macs(t0) < conv_dual_core_minimum_macs(t0)) {
        return 1;
    }

    bool use_width = !can_h;
    if (can_h && can_w) {
        // Prefer height split for contiguous row writes unless width split yields
        // a meaningfully better worst-core load balance (>5%, e.g., odd small H with wide W).
        const int64_t h_big = (t0.output_height + 1) / 2;
        const int64_t w_big = (t0.output_width + 1) / 2;
        use_width = (20 * h_big * t0.output_width > 21 * w_big * t0.output_height);
    }

    const int act_bytes = conv_feature_bytes(t0.quant_type);
    ConvArgs &t1 = args[1];
    t1 = t0;
    if (!use_width) {
        const int top = (t0.output_height + 1) / 2;
        set_conv_height_interval(t1, top, t0.output_height - top, act_bytes);
        set_conv_height_interval(t0, 0, top, act_bytes);
    } else {
        const int left = (t0.output_width + 1) / 2;
        set_conv_width_interval(t1, left, t0.output_width - left, act_bytes);
        set_conv_width_interval(t0, 0, left, act_bytes);
    }
    return 2;
}
#endif

} // namespace base
} // namespace dl
