#include "dl_base_elemwise.hpp"
#include "dl_base.hpp"
#include "dl_elemwise_kernel.hpp"
#include "dl_tool.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_memory_utils.h"
#include <cstring>
#include <utility>

namespace dl {
namespace base {

/* ==========================================================================
 * Internal ElemwiseBase::Impl: Check, FillArgs, MinBytes & Dispatch
 * ========================================================================== */

struct ElemwiseBase::Impl {
    // --- Input static checks ---

    static constexpr int kMaxInputDims = 16;

    static inline bool is_numeric_dtype(dtype_t dt)
    {
        return dt == DATA_TYPE_INT8 || dt == DATA_TYPE_INT16 || dt == DATA_TYPE_FLOAT;
    }

    static bool check_common(const char *op_name, TensorBase *input0, TensorBase *input1, TensorBase *output)
    {
        if (!input0 || !input1 || !output) {
            ESP_LOGE(op_name, "%s: null tensor pointer (in0=%p, in1=%p, out=%p)", op_name, input0, input1, output);
            return false;
        }
        const int ndim = static_cast<int>(output->get_shape().size());
        if (ndim > kMaxInputDims) {
            ESP_LOGE(op_name, "Do not support input rank=%d (max %d)", ndim, kMaxInputDims);
            return false;
        }
        return true;
    }

    static bool check_numeric(const char *op_name, TensorBase *input0, TensorBase *input1, TensorBase *output)
    {
        if (!check_common(op_name, input0, input1, output)) {
            return false;
        }
        if (!is_numeric_dtype(input0->dtype) || input1->dtype != input0->dtype || output->dtype != input0->dtype) {
            ESP_LOGE(op_name,
                     "%s requires matching INT8/INT16/FLOAT tensors (in0=%d, in1=%d, out=%d)",
                     op_name,
                     static_cast<int>(input0->dtype),
                     static_cast<int>(input1->dtype),
                     static_cast<int>(output->dtype));
            return false;
        }
        return true;
    }

    static bool check_compare(const char *op_name, TensorBase *input0, TensorBase *input1, TensorBase *output)
    {
        if (!check_common(op_name, input0, input1, output)) {
            return false;
        }
        if (!is_numeric_dtype(input0->dtype) || input1->dtype != input0->dtype || output->dtype != DATA_TYPE_BOOL) {
            ESP_LOGE(op_name,
                     "%s requires matching INT8/INT16/FLOAT inputs and DATA_TYPE_BOOL output (in0=%d, in1=%d, out=%d)",
                     op_name,
                     static_cast<int>(input0->dtype),
                     static_cast<int>(input1->dtype),
                     static_cast<int>(output->dtype));
            return false;
        }
        return true;
    }

    static bool check_logical(const char *op_name, TensorBase *input0, TensorBase *input1, TensorBase *output)
    {
        if (!check_common(op_name, input0, input1, output)) {
            return false;
        }
        if (input0->dtype != DATA_TYPE_BOOL || input1->dtype != DATA_TYPE_BOOL || output->dtype != DATA_TYPE_BOOL) {
            ESP_LOGE(op_name,
                     "%s requires DATA_TYPE_BOOL tensors (in0=%d, in1=%d, out=%d)",
                     op_name,
                     static_cast<int>(input0->dtype),
                     static_cast<int>(input1->dtype),
                     static_cast<int>(output->dtype));
            return false;
        }
        return true;
    }

    // --- Broadcast & operator-specific argument builders ---

    static bool fill_default_args(ElemwiseArgs &args,
                                  TensorBase *input0,
                                  TensorBase *input1,
                                  TensorBase *output,
                                  bool force_swap,
                                  bool commutative)
    {
        const std::vector<int> &output_shape_ref = output->get_shape();
        const std::vector<int> &input0_shape_ref = input0->get_shape();
        const std::vector<int> &input1_shape_ref = input1->get_shape();
        const int ndim = static_cast<int>(output_shape_ref.size());

        // 1. Single-pass right-align, strip length-1 dims, and coalesce adjacent dims with identical broadcast mask:
        //    bit 0: input0 varies along dim k; bit 1: input1 varies along dim k.
        int out_dims[kMaxInputDims];
        uint8_t masks[kMaxInputDims];
        const int in0_pad = ndim - static_cast<int>(input0_shape_ref.size());
        const int in1_pad = ndim - static_cast<int>(input1_shape_ref.size());
        // Reject non-positive dims while right-aligning, stripping length-1 axes, and coalescing
        // adjacent dims with identical broadcast mask in a single pass.
        int M = 0;
        for (int k = 0; k < ndim; ++k) {
            const int o = output_shape_ref[k];
            const int a = (k < in0_pad) ? 1 : input0_shape_ref[k - in0_pad];
            const int b = (k < in1_pad) ? 1 : input1_shape_ref[k - in1_pad];
            if (__builtin_expect(o < 1 || a < 1 || b < 1, 0)) {
                ESP_LOGE("Element-wise", "Invalid non-positive dim[%d] (out=%d, in0=%d, in1=%d)", k, o, a, b);
                return false;
            }
            if (o == 1) {
                continue;
            }
            const uint8_t mask = static_cast<uint8_t>((a > 1 ? 1 : 0) | (b > 1 ? 2 : 0));
            if (M > 0 && masks[M - 1] == mask) {
                out_dims[M - 1] *= o;
            } else {
                out_dims[M] = o;
                masks[M] = mask;
                ++M;
            }
        }
        if (M == 0) {
            out_dims[0] = 1;
            masks[0] = 0;
            M = 1;
        }

        const int outer_dims = (M >= 2) ? (M - 2) : 0;
        if (outer_dims > kMaxElemwiseOuterDims) {
            ESP_LOGE("Element-wise", "Coalesced outer_dims=%d exceeds max %d", outer_dims, kMaxElemwiseOuterDims);
            return false;
        }

        const void *in0_ptr = input0->get_element_ptr();
        const void *in1_ptr = input1->get_element_ptr();
        int in0_exp = input0->exponent;
        int in1_exp = input1->exponent;

        // 2. Apply forced swap (Less/LessOrEqual) or normalize 1_n -> n_1 for commutative ops.
        const bool do_swap = force_swap || (commutative && masks[M - 1] == 2);
        if (do_swap) {
            std::swap(in0_ptr, in1_ptr);
            std::swap(in0_exp, in1_exp);
            for (int k = 0; k < M; ++k) {
                const uint8_t m = masks[k];
                masks[k] = static_cast<uint8_t>(((m & 1) << 1) | ((m >> 1) & 1));
            }
        }

        const int in_bytes = static_cast<int>(input0->get_dtype_bytes());
        const int out_bytes = static_cast<int>(output->get_dtype_bytes());
        if (in_bytes <= 0 || out_bytes <= 0) {
            ESP_LOGE("Element-wise", "Invalid tensor byte width (in=%d, out=%d)", in_bytes, out_bytes);
            return false;
        }

        args.output_element = output->get_element_ptr();
        args.input0_element = in0_ptr;
        args.input1_element = in1_ptr;

        const int d0 = out_dims[M - 1];
        const uint8_t m_last = masks[M - 1];
        args.output_d0 = d0;
        args.input0_d0 = (m_last & 1) ? d0 : 1;
        args.input1_d0 = (m_last & 2) ? d0 : 1;
        args.out_stride = d0 * out_bytes;

        if (M == 1) {
            args.rows = 1;
            args.in0_stride = 0;
            args.in1_stride = 0;
            args.outer_dims = 0;
        } else {
            int s0[kMaxElemwiseOuterDims + 2];
            int s1[kMaxElemwiseOuterDims + 2];
            int p0 = 1;
            int p1 = 1;
            for (int k = M - 1; k >= 0; --k) {
                const int o = out_dims[k];
                const uint8_t mk = masks[k];
                s0[k] = (mk & 1) ? p0 : 0;
                s1[k] = (mk & 2) ? p1 : 0;
                if (mk & 1) {
                    p0 *= o;
                }
                if (mk & 2) {
                    p1 *= o;
                }
            }

            args.rows = out_dims[M - 2];
            args.in0_stride = s0[M - 2] * in_bytes;
            args.in1_stride = s1[M - 2] * in_bytes;
            args.outer_dims = outer_dims;
            if (outer_dims > 0) {
                const int32_t rows_m1_s0 = (args.rows - 1) * args.in0_stride;
                const int32_t rows_m1_s1 = (args.rows - 1) * args.in1_stride;
                for (int d = 0; d < outer_dims; ++d) {
                    const int k = M - 3 - d; // innermost Odometer dim first
                    const int32_t shape_d = out_dims[k];
                    const int32_t raw_s0 = s0[k] * in_bytes;
                    const int32_t raw_s1 = s1[k] * in_bytes;
                    args.out_shape[d] = shape_d;
                    args.odo_in0_stride[d] = raw_s0 - rows_m1_s0;
                    args.odo_in1_stride[d] = raw_s1 - rows_m1_s1;
                    args.odo_in0_rewind[d] = raw_s0 * (shape_d - 1);
                    args.odo_in1_rewind[d] = raw_s1 * (shape_d - 1);
                }
            }
        }

        // Inner SIMD kernel parameters (in_bytes is 1, 2, or 4 -> VLEN = 16, 8, or 4)
        const int u_shift = (in_bytes == 1) ? 4 : ((in_bytes == 2) ? 3 : 2);
        args.c_div_x = d0 >> u_shift;
        args.c_remainder = (d0 & ((1 << u_shift) - 1)) * in_bytes;

        args.input0_exp = in0_exp;
        args.input1_exp = in1_exp;
        args.output_exp = output->exponent;
        const int64_t raw_mul_shift = static_cast<int64_t>(args.output_exp) - in0_exp - in1_exp;
        args.mul_shift = (raw_mul_shift > INT32_MAX)
            ? INT32_MAX
            : ((raw_mul_shift < INT32_MIN) ? INT32_MIN : static_cast<int32_t>(raw_mul_shift));
        args.input0_scale = 0.0f;
        args.input1_scale = 0.0f;
        args.output_rescale = 0.0f;
        args.table = nullptr;

        ElemwiseBcast bcast = ElemwiseBcast::_NN;
        if (args.input1_d0 == 1) {
            bcast = ElemwiseBcast::_N1;
        } else if (args.input0_d0 == 1) {
            bcast = ElemwiseBcast::_1N;
        }

        args.bcast = bcast;
        args.in_dtype = input0->dtype;
        args.out_dtype = output->dtype;
        return true;
    }

    // --- Dual-core dispatch minimum work thresholds (effective input-lane bytes) ---

    struct DualCoreThreshold {
        int min_work;
        int row_eq_bytes;
        bool allow_psram;
    };

    static inline int pie_row_eq_bytes(const ElemwiseArgs &a)
    {
#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
        if (a.in_dtype == DATA_TYPE_FLOAT || (a.outer_dims == 0 && a.rows == 1)) {
            return 0;
        }
        return (a.c_remainder != 0) ? 128 : 32;
#else
        (void)a;
        return 0;
#endif
    }

    static DualCoreThreshold default_dual_core_threshold(const ElemwiseArgs &a)
    {
#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
#if CONFIG_PIE_V2_BOOST
        // ESP32-P4 (~21 us dispatch, 200 MHz HEX PSRAM):
        //  - f32 scalar RV32F is compute-bound even in PSRAM (1.38x+ dual-core speedup).
        //  - PIE integer ops saturate PSRAM on 1 core (1D -8.6%, 2D/3D -1..-3%), so gate PSRAM off.
        //  - SRAM breakeven ~42-50 us: _NN -> 32 KB; _N1/_1N -> 64 KB.
        if (a.in_dtype == DATA_TYPE_FLOAT) {
            return {16384, 0, true};
        }
        const int min_work = (a.bcast == ElemwiseBcast::_NN) ? 32768 : 65536;
        return {min_work, pie_row_eq_bytes(a), false};
#elif CONFIG_PIE_V1_BOOST
        // ESP32-S3 (~46 us dispatch, 80 MHz Octal PSRAM):
        //  - Both PIE integer and f32 Add/Sub/Cmp/Logical saturate Octal PSRAM on 1 core -> gate PSRAM off.
        //  - SRAM PIE s8 add finishes 64 KB in ~54 us (dual-core regresses to ~72 us),
        //    so require 128 KB (_NN) / 192 KB (_N1/_1N) to clear the ~46 us IPC breakeven.
        if (a.in_dtype == DATA_TYPE_FLOAT) {
            return {16384, 0, false};
        }
        const int min_work = (a.bcast == ElemwiseBcast::_NN) ? 131072 : 196608;
        return {min_work, pie_row_eq_bytes(a), false};
#else
        // ESP32 (pure C): compute-bound in both PSRAM and SRAM.
        if (a.in_dtype == DATA_TYPE_FLOAT) {
            return {16384, 0, true};
        }
        return {2048 * static_cast<int>(dtype_sizeof(a.in_dtype)), 0, true};
#endif
#else
        (void)a;
        return {0, 0, false};
#endif
    }

    // --- Kernel selection & single/dual-core execution ---

    static __attribute__((noinline)) void dispatch(elemwise_select_fn_t select_fn,
                                                   ElemwiseArgs &args,
                                                   runtime_mode_t mode,
                                                   DualCoreThreshold threshold)
    {
        elemwise_kernel_fn_t fn = select_fn(args);
        if (!fn) {
            return;
        }
#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
        if (try_dispatch_dual_core(fn, args, mode, threshold)) {
            return;
        }
#else
        (void)mode;
        (void)threshold;
#endif
        fn(&args);
    }

#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
private:
    static __attribute__((noinline)) void split_and_dispatch_dual_core(elemwise_kernel_fn_t fn, ElemwiseArgs &t0)
    {
        ElemwiseArgs t1 = t0;

        // Preconditions guaranteed by try_dispatch_dual_core:
        //  - Strategy A (1D): outer_dims == 0 && rows == 1 && output_d0 >= 32
        //  - Strategy B (2D): outer_dims == 0 && rows >= 2
        //  - Strategy C (3D+): outer_dims >= 1 && out_shape[outer_dims - 1] >= 2
        if (t0.outer_dims == 0 && t0.rows == 1) {
            // Strategy A: 1D contiguous tensor -> split output_d0 aligned to 16 elements.
            const int d0_0 = (t0.output_d0 / 2) & ~15;
            const int d0_1 = t0.output_d0 - d0_0;
            const int in_bytes = static_cast<int>(dtype_sizeof(t0.in_dtype));
            const int out_bytes = static_cast<int>(dtype_sizeof(t0.out_dtype));
            const int u_shift = (in_bytes == 1) ? 4 : ((in_bytes == 2) ? 3 : 2);
            const int u_mask = (1 << u_shift) - 1;

            t1.output_d0 = d0_1;
            t1.c_div_x = d0_1 >> u_shift;
            t1.c_remainder = (d0_1 & u_mask) * in_bytes;
            t1.out_stride = d0_1 * out_bytes;
            t1.output_element = static_cast<uint8_t *>(t0.output_element) + d0_0 * out_bytes;
            if (t0.input0_d0 > 1) {
                t1.input0_d0 = d0_1;
                t1.input0_element = static_cast<const uint8_t *>(t0.input0_element) + d0_0 * in_bytes;
            }
            if (t0.input1_d0 > 1) {
                t1.input1_d0 = d0_1;
                t1.input1_element = static_cast<const uint8_t *>(t0.input1_element) + d0_0 * in_bytes;
            }

            t0.output_d0 = d0_0;
            t0.c_div_x = d0_0 >> u_shift;
            t0.c_remainder = 0;
            t0.out_stride = d0_0 * out_bytes;
            if (t0.input0_d0 > 1) {
                t0.input0_d0 = d0_0;
            }
            if (t0.input1_d0 > 1) {
                t0.input1_d0 = d0_0;
            }
        } else if (t0.outer_dims == 0) {
            // Strategy B: 2D tensor -> split rows evenly.
            // All unaligned PIE/C kernels are zero-RMW (exact byte stores), and aligned PIE kernels
            // already guarantee 16B (or 8B for s16->bool) row strides, so arbitrary row splits are safe.
            const int half = t0.rows / 2;
            t1.rows = t0.rows - half;
            t1.output_element = static_cast<uint8_t *>(t0.output_element) + half * t0.out_stride;
            t1.input0_element = static_cast<const uint8_t *>(t0.input0_element) + half * t0.in0_stride;
            t1.input1_element = static_cast<const uint8_t *>(t0.input1_element) + half * t0.in1_stride;
            t0.rows = half;
        } else {
            // Strategy C: 3D+ Odometer tensor -> split outermost Odometer dim (top = outer_dims - 1).
            const int top = t0.outer_dims - 1;
            const int half = t0.out_shape[top] / 2;
            int inner_out_bytes = t0.rows * t0.out_stride;
            for (int d = 0; d < top; ++d) {
                inner_out_bytes *= t0.out_shape[d];
            }
            const int32_t raw_s0_top = t0.odo_in0_stride[top] + (t0.rows - 1) * t0.in0_stride;
            const int32_t raw_s1_top = t0.odo_in1_stride[top] + (t0.rows - 1) * t0.in1_stride;

            t1.out_shape[top] = t0.out_shape[top] - half;
            t1.output_element = static_cast<uint8_t *>(t0.output_element) + half * inner_out_bytes;
            t1.input0_element = static_cast<const uint8_t *>(t0.input0_element) + half * raw_s0_top;
            t1.input1_element = static_cast<const uint8_t *>(t0.input1_element) + half * raw_s1_top;
            t0.out_shape[top] = half;
        }

        forward_dual_core(fn, &t0, &t1);
    }

    static inline bool is_streaming_psram(const ElemwiseArgs &a)
    {
        if (esp_ptr_external_ram(a.output_element)) {
            return true;
        }
        const bool is_1d = (a.outer_dims == 0 && a.rows == 1);
        if (esp_ptr_external_ram(a.input0_element) &&
            (is_1d ? (a.input0_d0 > 1) : (a.in0_stride != 0 || a.outer_dims > 0))) {
            return true;
        }
        if (esp_ptr_external_ram(a.input1_element) &&
            (is_1d ? (a.input1_d0 > 1) : (a.in1_stride != 0 || a.outer_dims > 0))) {
            return true;
        }
        return false;
    }

public:
    static bool try_dispatch_dual_core(elemwise_kernel_fn_t fn,
                                       ElemwiseArgs &args,
                                       runtime_mode_t mode,
                                       DualCoreThreshold threshold)
    {
        if (mode != RUNTIME_MODE_MULTI_CORE && mode != RUNTIME_MODE_AUTO) {
            return false;
        }

        // 1. Geometric splittability gate (zero stack frame cost before entering noinline
        // split_and_dispatch_dual_core).
        const int split_dim =
            (args.outer_dims > 0) ? args.out_shape[args.outer_dims - 1] : ((args.rows > 1) ? args.rows : 0);
        if (args.outer_dims == 0 && args.rows == 1) {
            if (args.output_d0 < 32) {
                return false;
            }
        } else if (args.rows < 1 || split_dim < 2) {
            return false;
        }

        // 2. AUTO heuristic gates (PSRAM bandwidth, 33%/67% imbalance, minimum work threshold).
        if (mode == RUNTIME_MODE_AUTO) {
            if (!threshold.allow_psram && is_streaming_psram(args)) {
                return false;
            }
            if (split_dim == 3) {
                return false;
            }
            int64_t total_rows = args.rows;
            for (int d = 0; d < args.outer_dims; ++d) {
                total_rows *= args.out_shape[d];
            }
            const int64_t total_in_bytes =
                total_rows * args.output_d0 * static_cast<int64_t>(dtype_sizeof(args.in_dtype));
            const int64_t work_bytes = total_in_bytes + total_rows * threshold.row_eq_bytes;
            if (work_bytes < threshold.min_work) {
                return false;
            }
        }

        split_and_dispatch_dual_core(fn, args);
        return true;
    }
#endif
};

/* ==========================================================================
 * Shared Elementwise Runtime Checks
 * ========================================================================== */

bool ElemwiseBase::expected_dtypes(ElemwiseOpKind kind, quant_type_t qt, dtype_t *in_dtype_out, dtype_t *out_dtype_out)
{
    dtype_t in_dt = DATA_TYPE_UNDEFINED;
    if (kind == ElemwiseOpKind::Logical) {
        in_dt = DATA_TYPE_BOOL;
    } else {
        switch (qt) {
        case QUANT_TYPE_SYMM_8BIT:
            in_dt = DATA_TYPE_INT8;
            break;
        case QUANT_TYPE_SYMM_16BIT:
            in_dt = DATA_TYPE_INT16;
            break;
        case QUANT_TYPE_FLOAT32:
            in_dt = DATA_TYPE_FLOAT;
            break;
        default:
            return false;
        }
    }
    if (in_dtype_out) {
        *in_dtype_out = in_dt;
    }
    if (out_dtype_out) {
        *out_dtype_out = (kind == ElemwiseOpKind::Numeric) ? in_dt : DATA_TYPE_BOOL;
    }
    return true;
}

bool ElemwiseBase::check_same_quant_exponent(const char *op_name,
                                             const TensorBase *const *inputs,
                                             size_t num_inputs,
                                             const TensorBase *output)
{
    if (!output || (output->dtype != DATA_TYPE_INT8 && output->dtype != DATA_TYPE_INT16)) {
        return true;
    }
    if (!output->exponent.is_valid() || output->exponent.is_per_channel()) {
        ESP_LOGE(op_name,
                 "%s requires matching per-tensor exponents for quantized tensors (out=%d)",
                 op_name,
                 static_cast<int>(output->exponent));
        return false;
    }
    const int out_exp = static_cast<int>(output->exponent);
    for (size_t i = 0; i < num_inputs; ++i) {
        const TensorBase *in = inputs[i];
        if (!in || !in->exponent.is_valid() || in->exponent.is_per_channel() ||
            static_cast<int>(in->exponent) != out_exp) {
            ESP_LOGE(op_name,
                     "%s requires matching per-tensor exponents for quantized tensors (in[%d]=%d, out=%d)",
                     op_name,
                     static_cast<int>(i),
                     in ? static_cast<int>(in->exponent) : 0,
                     out_exp);
            return false;
        }
    }
    return true;
}

/* ==========================================================================
 * Per-Operator Base Executors (16 classes)
 * ========================================================================== */

void Add::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_numeric(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!Impl::fill_default_args(args, input0, input1, output, /*force_swap=*/false, /*commutative=*/true)) {
        return;
    }
    Impl::dispatch(&add_select_kernel, args, mode, Impl::default_dual_core_threshold(args));
}

void Sub::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_numeric(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!Impl::fill_default_args(args, input0, input1, output, /*force_swap=*/false, /*commutative=*/false)) {
        return;
    }
    Impl::dispatch(&sub_select_kernel, args, mode, Impl::default_dual_core_threshold(args));
}

struct Mul::Impl {
    // Normalize quantized Mul shift (output_exp - input0_exp - input1_exp):
    //  - Returns true when output is mathematically guaranteed to be all zeros
    //    (s8: shift >= 16, s16: shift >= 32; |in0 * in1| / 2^shift <= 0.25 < 0.5 under both HALF_UP and HALF_EVEN),
    //    allowing Mul::operator() to zero-fill directly and skip kernel dispatch / dual-core IPC.
    //  - Otherwise clamps negative shifts to the exact saturation floor (-7 for s8, -15 for s16),
    //    bounding mul_shift to [-7, 15] (s8) / [-15, 31] (s16) so PIE SRCMB never wraps.
    static bool normalize_mul_shift(ElemwiseArgs &args)
    {
        if (args.in_dtype != DATA_TYPE_INT8 && args.in_dtype != DATA_TYPE_INT16) {
            return false;
        }
        const int64_t raw_shift = static_cast<int64_t>(args.output_exp) - args.input0_exp - args.input1_exp;
        const int zero_shift = (args.in_dtype == DATA_TYPE_INT8) ? 16 : 32;
        if (raw_shift >= zero_shift) {
            return true;
        }
        const int min_shift = (args.in_dtype == DATA_TYPE_INT8) ? -7 : -15;
        args.mul_shift = (raw_shift < min_shift) ? min_shift : static_cast<int32_t>(raw_shift);
        return false;
    }

    static void zero_output(const ElemwiseArgs &args)
    {
        if (!args.output_element) {
            return;
        }
        size_t total_rows = static_cast<size_t>(args.rows);
        for (int d = 0; d < args.outer_dims; ++d) {
            total_rows *= static_cast<size_t>(args.out_shape[d]);
        }
        std::memset(args.output_element, 0, total_rows * static_cast<size_t>(args.out_stride));
    }

    static ElemwiseBase::Impl::DualCoreThreshold dual_core_threshold(const ElemwiseArgs &a)
    {
#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
#if CONFIG_PIE_V2_BOOST
        // ESP32-P4: f32 Mul (1.45x) and 2D broadcast quantized Mul (e.g. channel-broadcast, 1.38x;
        // only 2 PSRAM streams + higher widening/shift arithmetic intensity) win in PSRAM,
        // while 1D contiguous quantized Mul saturates PSRAM (-8.6%) and stays single-core.
        if (a.in_dtype == DATA_TYPE_FLOAT) {
            return {16384, 0, true};
        }
        const int min_work = (a.bcast == ElemwiseBcast::_NN) ? 24576 : 32768;
        const bool is_2d_bcast = (a.outer_dims == 0 && a.rows > 1 && (a.in0_stride == 0 || a.in1_stride == 0));
        return {min_work, ElemwiseBase::Impl::pie_row_eq_bytes(a), is_2d_bcast};
#elif CONFIG_PIE_V1_BOOST
        // ESP32-S3: PSRAM Mul (both integer and f32) is Octal-PSRAM bandwidth-bound (-1%..-16.8%);
        // SRAM quantized Mul (~7.3 ns/B) wins cleanly at 48 KB (_NN) / 64 KB (_N1).
        if (a.in_dtype == DATA_TYPE_FLOAT) {
            return {16384, 0, false};
        }
        const int min_work = (a.bcast == ElemwiseBcast::_NN) ? 49152 : 65536;
        return {min_work, ElemwiseBase::Impl::pie_row_eq_bytes(a), false};
#else
        if (a.in_dtype == DATA_TYPE_FLOAT) {
            return {16384, 0, true};
        }
        return {2048 * static_cast<int>(dtype_sizeof(a.in_dtype)), 0, true};
#endif
#else
        (void)a;
        return {0, 0, false};
#endif
    }
};

void Mul::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!ElemwiseBase::Impl::check_numeric(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!ElemwiseBase::Impl::fill_default_args(
            args, input0, input1, output, /*force_swap=*/false, /*commutative=*/true)) {
        return;
    }
    if (Impl::normalize_mul_shift(args)) {
        Impl::zero_output(args);
        return;
    }
    ElemwiseBase::Impl::dispatch(&mul_select_kernel, args, mode, Impl::dual_core_threshold(args));
}

struct Div::Impl {
    static bool fill_args(
        const Div &self, ElemwiseArgs &args, TensorBase *input0, TensorBase *input1, TensorBase *output)
    {
        if (!ElemwiseBase::Impl::fill_default_args(
                args, input0, input1, output, /*force_swap=*/false, /*commutative=*/false)) {
            return false;
        }
        if (input0->dtype == DATA_TYPE_FLOAT) {
            return true;
        }

        const int div_shift = args.output_exp - args.input0_exp + args.input1_exp;
        args.output_rescale = dl::inv_pow2_f32(div_shift);

        const bool is_1d = (args.outer_dims == 0 && args.rows == 1);
        if (input0->dtype == DATA_TYPE_INT8 && is_1d && args.bcast != ElemwiseBcast::_NN) {
            const int8_t scalar_val = (args.bcast == ElemwiseBcast::_1N)
                ? static_cast<const int8_t *>(args.input0_element)[0]
                : static_cast<const int8_t *>(args.input1_element)[0];
            const int key_shift = DL_CLIP(div_shift, -128, 127);
            const uint32_t new_key = (1u << 31) | (static_cast<uint32_t>(static_cast<uint8_t>(scalar_val)) << 16) |
                (static_cast<uint32_t>(args.bcast) << 8) | static_cast<uint32_t>(static_cast<uint8_t>(key_shift));
            if (!self.m_lut_data) {
                self.m_lut_data = static_cast<int8_t *>(tool::malloc_aligned(256, MALLOC_CAP_DEFAULT));
                self.m_lut_key = 0;
            }
            if (self.m_lut_data) {
                if (self.m_lut_key != new_key) {
                    fill_lut_s8(self.m_lut_data, &args);
                    self.m_lut_key = new_key;
                }
                args.table = self.m_lut_data;
            }
        }
        return true;
    }

    static ElemwiseBase::Impl::DualCoreThreshold dual_core_threshold(const ElemwiseArgs &a)
    {
#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
#if CONFIG_PIE_V2_BOOST
        return {(a.bcast != ElemwiseBcast::_N1 && a.table == nullptr) ? 1024 : 8192, 0, true};
#elif CONFIG_PIE_V1_BOOST
        return {(a.bcast != ElemwiseBcast::_N1 && a.table == nullptr) ? 1024 : 16384, 0, true};
#else
        return {(a.bcast != ElemwiseBcast::_N1 && a.table == nullptr) ? 1024 : 4096, 0, true};
#endif
#else
        (void)a;
        return {0, 0, false};
#endif
    }

private:
    static void fill_lut_s8(int8_t table[256], const ElemwiseArgs *args)
    {
        const int8_t *input0 = static_cast<const int8_t *>(args->input0_element);
        const int8_t *input1 = static_cast<const int8_t *>(args->input1_element);
        const float rescale = args->output_rescale;

        if (args->bcast == ElemwiseBcast::_1N) {
            const int8_t a0 = input0[0];
            if (a0 == 0) {
                std::memset(table, 0, 256);
                return;
            }
            const float input0_float = a0 * rescale;
            const int8_t inf_val = (a0 > 0) ? 127 : -128;
            for (int32_t i = -128; i <= 127; i++) {
                if (i == 0) {
                    table[i + 128] = inf_val;
                } else {
                    table[i + 128] = tool::round_and_saturate<int8_t>(input0_float / i);
                }
            }
        } else {
            const int8_t b = input1[0];
            if (b == 0) {
                for (int32_t i = -128; i <= 127; i++) {
                    table[i + 128] = (i == 0) ? 0 : ((i > 0) ? 127 : -128);
                }
                return;
            }
            const float scale = rescale / b;
            for (int32_t i = -128; i <= 127; i++) {
                if (i == 0) {
                    table[i + 128] = 0;
                } else {
                    table[i + 128] = tool::round_and_saturate<int8_t>(i * scale);
                }
            }
        }
    }
};

Div::~Div()
{
    reset_cache();
}

Div::Div(Div &&other) noexcept : m_lut_data(other.m_lut_data), m_lut_key(other.m_lut_key)
{
    other.m_lut_data = nullptr;
    other.m_lut_key = 0;
}

Div &Div::operator=(Div &&other) noexcept
{
    if (this != &other) {
        reset_cache();
        m_lut_data = other.m_lut_data;
        m_lut_key = other.m_lut_key;
        other.m_lut_data = nullptr;
        other.m_lut_key = 0;
    }
    return *this;
}

void Div::reset_cache() noexcept
{
    if (m_lut_data) {
        heap_caps_free(m_lut_data);
        m_lut_data = nullptr;
    }
    m_lut_key = 0;
}

void Div::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!ElemwiseBase::Impl::check_numeric(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!Impl::fill_args(*this, args, input0, input1, output)) {
        return;
    }
    ElemwiseBase::Impl::dispatch(&div_select_kernel, args, mode, Impl::dual_core_threshold(args));
}

struct Pow::Impl {
    static ElemwiseBase::Impl::DualCoreThreshold dual_core_threshold(const ElemwiseArgs &a)
    {
#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
        return {64 * static_cast<int>(dtype_sizeof(a.in_dtype)), 0, true};
#else
        (void)a;
        return {0, 0, false};
#endif
    }
};

void Pow::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!ElemwiseBase::Impl::check_numeric(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!ElemwiseBase::Impl::fill_default_args(
            args, input0, input1, output, /*force_swap=*/false, /*commutative=*/false)) {
        return;
    }
    ElemwiseBase::Impl::dispatch(&pow_select_kernel, args, mode, Impl::dual_core_threshold(args));
}

struct Mod::Impl {
    static ElemwiseBase::Impl::DualCoreThreshold dual_core_threshold(const ElemwiseArgs &a)
    {
#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
        return {512 * static_cast<int>(dtype_sizeof(a.in_dtype)), 0, true};
#else
        (void)a;
        return {0, 0, false};
#endif
    }
};

void Mod::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!ElemwiseBase::Impl::check_numeric(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!ElemwiseBase::Impl::fill_default_args(
            args, input0, input1, output, /*force_swap=*/false, /*commutative=*/false)) {
        return;
    }
    ElemwiseBase::Impl::dispatch(&mod_select_kernel, args, mode, Impl::dual_core_threshold(args));
}

void Min::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    const TensorBase *inputs[2] = {input0, input1};
    if (!Impl::check_numeric(op_name(), input0, input1, output) ||
        !ElemwiseBase::check_same_quant_exponent(op_name(), inputs, 2, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!Impl::fill_default_args(args, input0, input1, output, /*force_swap=*/false, /*commutative=*/true)) {
        return;
    }
    Impl::dispatch(&min_select_kernel, args, mode, Impl::default_dual_core_threshold(args));
}

void Max::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    const TensorBase *inputs[2] = {input0, input1};
    if (!Impl::check_numeric(op_name(), input0, input1, output) ||
        !ElemwiseBase::check_same_quant_exponent(op_name(), inputs, 2, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!Impl::fill_default_args(args, input0, input1, output, /*force_swap=*/false, /*commutative=*/true)) {
        return;
    }
    Impl::dispatch(&max_select_kernel, args, mode, Impl::default_dual_core_threshold(args));
}

void Equal::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_compare(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!Impl::fill_default_args(args, input0, input1, output, /*force_swap=*/false, /*commutative=*/true)) {
        return;
    }
    Impl::dispatch(&equal_select_kernel, args, mode, Impl::default_dual_core_threshold(args));
}

void Greater::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_compare(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!Impl::fill_default_args(args, input0, input1, output, /*force_swap=*/false, /*commutative=*/false)) {
        return;
    }
    Impl::dispatch(&greater_select_kernel, args, mode, Impl::default_dual_core_threshold(args));
}

void GreaterOrEqual::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_compare(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!Impl::fill_default_args(args, input0, input1, output, /*force_swap=*/false, /*commutative=*/false)) {
        return;
    }
    Impl::dispatch(&greater_or_equal_select_kernel, args, mode, Impl::default_dual_core_threshold(args));
}

void Less::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_compare(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!Impl::fill_default_args(args, input0, input1, output, /*force_swap=*/true, /*commutative=*/false)) {
        return;
    }
    Impl::dispatch(&greater_select_kernel, args, mode, Impl::default_dual_core_threshold(args));
}

void LessOrEqual::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_compare(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!Impl::fill_default_args(args, input0, input1, output, /*force_swap=*/true, /*commutative=*/false)) {
        return;
    }
    Impl::dispatch(&greater_or_equal_select_kernel, args, mode, Impl::default_dual_core_threshold(args));
}

void And::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_logical(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!Impl::fill_default_args(args, input0, input1, output, /*force_swap=*/false, /*commutative=*/true)) {
        return;
    }
    Impl::dispatch(&and_select_kernel, args, mode, Impl::default_dual_core_threshold(args));
}

void Or::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_logical(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!Impl::fill_default_args(args, input0, input1, output, /*force_swap=*/false, /*commutative=*/true)) {
        return;
    }
    Impl::dispatch(&or_select_kernel, args, mode, Impl::default_dual_core_threshold(args));
}

void Xor::operator()(TensorBase *input0, TensorBase *input1, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_logical(op_name(), input0, input1, output)) {
        return;
    }
    ElemwiseArgs args;
    if (!Impl::fill_default_args(args, input0, input1, output, /*force_swap=*/false, /*commutative=*/true)) {
        return;
    }
    Impl::dispatch(&xor_select_kernel, args, mode, Impl::default_dual_core_threshold(args));
}

} // namespace base
} // namespace dl
