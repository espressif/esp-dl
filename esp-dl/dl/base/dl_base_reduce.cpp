#include "dl_base_reduce.hpp"
#include "dl_base_roofline_gate.hpp"
#include "dl_reduce_kernel.hpp"
#include "dl_tool.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include <cmath>
#include <cstdint>
#include <utility>

namespace dl {
namespace base {

/* --------------------------------------------------------------------------
 * ReduceBase Shared Implementation
 * -------------------------------------------------------------------------- */

uint32_t ReduceBase::get_reduce_mask(int ndim) const
{
    if (ndim <= 0 || ndim >= 32) {
        return 0;
    }
    uint32_t mask = 0;
    if (!m_axes.empty()) {
        for (int axis : m_axes) {
            int a = (axis < 0) ? (axis + ndim) : axis;
            if (a >= 0 && a < ndim) {
                mask |= (1u << a);
            }
        }
    } else if (!m_noop_with_empty_axes) {
        mask = (1u << ndim) - 1u;
    }
    return mask;
}

std::vector<int> ReduceBase::get_output_shape(const std::vector<int> &input_shape) const
{
    const int ndim = static_cast<int>(input_shape.size());
    const uint32_t red_mask = get_reduce_mask(ndim);
    std::vector<int> output_shape;
    output_shape.reserve(ndim);
    if (m_keepdims) {
        for (int i = 0; i < ndim; ++i) {
            output_shape.push_back(((red_mask >> i) & 1u) ? 1 : input_shape[i]);
        }
    } else {
        for (int i = 0; i < ndim; ++i) {
            if (!((red_mask >> i) & 1u)) {
                output_shape.push_back(input_shape[i]);
            }
        }
        if (output_shape.empty()) {
            output_shape.push_back(1);
        }
    }
    return output_shape;
}

/* ==========================================================================
 * Internal ReduceBase::Impl: FillArgs, Dispatch & Dual-Core Splitting
 * ========================================================================== */

struct ReduceBase::Impl {
    // --- Dual-core AUTO two-parameter cycle-cost descriptor ---

    enum class CostKind : uint8_t {
        Sum = 0,
        Mean,
        Max,
        Min,
        L1,
        L2,
        SumSquare,
        Prod,
        LogSum,
        LogSumExp,
    };

    struct DualCoreCost {
        uint16_t c_elem_q4; // Cycles per input element in Q4 (cycles * 16)
        uint16_t c_slice;   // Cycles per output slice (epilogue / sqrt / log / quantize)
    };

    static inline DualCoreCost op_cost(CostKind kind, const ReduceArgs &a)
    {
#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
        // Compact [CostKind][dtype: s8/s16/f32][mode: IK/IR] table -> single O(1) lookup, tiny I-Cache footprint.
        static constexpr DualCoreCost kCostTable[10][3][2] = {
#if CONFIG_PIE_V2_BOOST
            /* Sum       */ {{{1, 4}, {2, 32}}, {{3, 4}, {4, 28}}, {{64, 15}, {64, 15}}},
            /* Mean      */ {{{1, 26}, {2, 52}}, {{3, 34}, {4, 52}}, {{64, 15}, {64, 15}}},
            /* Max       */ {{{3, 4}, {2, 32}}, {{6, 4}, {5, 28}}, {{64, 15}, {64, 15}}},
            /* Min       */ {{{3, 4}, {2, 32}}, {{6, 4}, {5, 28}}, {{64, 15}, {64, 15}}},
            /* L1        */ {{{4, 4}, {4, 32}}, {{8, 4}, {8, 28}}, {{80, 12}, {128, 12}}},
            /* L2        */ {{{1, 42}, {2, 80}}, {{3, 42}, {4, 80}}, {{112, 0}, {112, 240}}},
            /* SumSquare */ {{{1, 4}, {2, 32}}, {{3, 4}, {4, 28}}, {{64, 12}, {96, 12}}},
            /* Prod      */ {{{96, 320}, {96, 320}}, {{2080, 180}, {2080, 180}}, {{48, 13}, {64, 13}}},
            /* LogSum    */ {{{1, 175}, {2, 220}}, {{3, 175}, {4, 220}}, {{80, 0}, {80, 140}}},
            /* LogSumExp */ {{{120, 210}, {120, 210}}, {{2800, 160}, {2800, 160}}, {{2800, 160}, {2800, 160}}},
#elif CONFIG_PIE_V1_BOOST
            /* Sum       */ {{{1, 10}, {2, 52}}, {{2, 10}, {3, 52}}, {{64, 40}, {64, 40}}},
            /* Mean      */ {{{1, 62}, {2, 90}}, {{2, 62}, {3, 90}}, {{64, 95}, {64, 95}}},
            /* Max       */ {{{3, 10}, {2, 52}}, {{6, 10}, {3, 52}}, {{64, 40}, {64, 40}}},
            /* Min       */ {{{3, 10}, {2, 52}}, {{6, 10}, {3, 52}}, {{64, 40}, {64, 40}}},
            /* L1        */ {{{3, 10}, {3, 52}}, {{7, 10}, {7, 52}}, {{64, 40}, {64, 40}}},
            /* L2        */ {{{6, 80}, {2, 125}}, {{2, 80}, {3, 125}}, {{64, 580}, {64, 580}}},
            /* SumSquare */ {{{6, 10}, {2, 52}}, {{2, 10}, {3, 52}}, {{64, 40}, {64, 40}}},
            /* Prod      */ {{{96, 500}, {96, 500}}, {{2080, 180}, {2080, 180}}, {{48, 50}, {64, 50}}},
            /* LogSum    */ {{{1, 260}, {2, 305}}, {{2, 260}, {3, 305}}, {{64, 260}, {64, 260}}},
            /* LogSumExp */ {{{198, 260}, {198, 260}}, {{3920, 260}, {3920, 260}}, {{3920, 260}, {3920, 260}}},
#else
            /* Sum       */ {{{96, 80}, {96, 80}}, {{64, 80}, {192, 80}}, {{64, 40}, {64, 40}}},
            /* Mean      */ {{{96, 165}, {96, 165}}, {{64, 165}, {192, 165}}, {{64, 95}, {64, 95}}},
            /* Max       */ {{{80, 65}, {80, 65}}, {{64, 65}, {64, 65}}, {{64, 40}, {64, 40}}},
            /* Min       */ {{{80, 65}, {80, 65}}, {{64, 65}, {64, 65}}, {{64, 40}, {64, 40}}},
            /* L1        */ {{{112, 80}, {112, 80}}, {{176, 80}, {176, 80}}, {{64, 40}, {64, 40}}},
            /* L2        */ {{{128, 550}, {128, 550}}, {{176, 750}, {176, 750}}, {{64, 580}, {64, 580}}},
            /* SumSquare */ {{{112, 80}, {112, 80}}, {{176, 80}, {176, 80}}, {{64, 40}, {64, 40}}},
            /* Prod      */ {{{128, 650}, {128, 650}}, {{2160, 180}, {2160, 180}}, {{48, 50}, {64, 50}}},
            /* LogSum    */ {{{80, 355}, {80, 355}}, {{64, 355}, {192, 355}}, {{64, 260}, {64, 260}}},
            /* LogSumExp */ {{{256, 280}, {256, 280}}, {{4640, 320}, {4640, 320}}, {{4640, 320}, {4640, 320}}},
#endif
        };

        const uint8_t dt_idx = (a.dtype == DATA_TYPE_INT8) ? 0u : ((a.dtype == DATA_TYPE_INT16) ? 1u : 2u);
        const bool is_ir = (a.reduce_mode == ReduceMode::InnerReduce);
        DualCoreCost cost = kCostTable[static_cast<uint8_t>(kind)][dt_idx][is_ir ? 1u : 0u];

#if CONFIG_PIE_V2_BOOST || CONFIG_PIE_V1_BOOST
        if (dt_idx != 2u && kind != CostKind::Prod && kind != CostKind::LogSumExp) {
            const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(a.input_element) |
                (is_ir ? 0u : reinterpret_cast<uintptr_t>(a.output_element));
            const bool is_aligned = (a.c_remainder == 0) && ((a.row_stride & 15) == 0) && ((ptr_bits & 15u) == 0);
            if (!is_aligned) {
                cost.c_elem_q4 = static_cast<uint16_t>(cost.c_elem_q4 * (is_ir ? 2u : 3u));
            }
        }
#endif
        return cost;
#else
        (void)kind;
        (void)a;
        return {0, 0};
#endif
    }

    // --- Shared static argument checks, geometry / odometer filling & quantization helpers ---

    static bool check_args(TensorBase *input, TensorBase *output)
    {
        if (!input || !output) {
            return false;
        }

        const dtype_t dtype = input->dtype;
        if (dtype != DATA_TYPE_INT8 && dtype != DATA_TYPE_INT16 && dtype != DATA_TYPE_FLOAT) {
            return false;
        }
        if (output->dtype != dtype) {
            return false;
        }

        constexpr int kMaxInputDims = 16;
        const int ndim = static_cast<int>(input->get_shape().size());
        if (ndim > kMaxInputDims) {
            ESP_LOGE("Reduce", "Do not support input rank=%d (max %d)", ndim, kMaxInputDims);
            return false;
        }
        return true;
    }

    static bool fill_default_args(const ReduceBase &self, ReduceArgs &args, TensorBase *input, TensorBase *output)
    {
        const dtype_t dtype = input->dtype;
        const std::vector<int> &input_shape = input->get_shape();
        const int ndim = static_cast<int>(input_shape.size());
        constexpr int kMaxInputDims = 16;

        const uint32_t red_mask = self.get_reduce_mask(ndim);
        const int elem_bytes = static_cast<int>(dtype_sizeof(dtype));
        args.input_element = input->get_element_ptr();
        args.output_element = output->get_element_ptr();
        args.dtype = dtype;
        args.input_exp = input->get_exponent();
        args.output_exp = output->get_exponent();
        args.exp_table = nullptr;
        args.shift = 0;
        args.div_scale = 1.0f;
        args.input_scale = 1.0f;
        args.output_rescale = 1.0f;

        if (red_mask == 0) {
            args.c_div_x = 0;
            args.c_remainder = 0;
            args.rows = 1;
            args.row_stride = 0;
            args.red_dims = 0;
            args.red_count = 1;
            args.keep_dims = 0;
            args.inner_len = 1;
            args.inner_bytes = 0;
            args.outer_red_count = 1;
            args.reduce_mode = ReduceMode::NoOp;
            args.out_size = static_cast<int>(output->get_size());
            args.out_step_bytes = static_cast<int>(output->get_bytes());
            return true;
        }

        // Step 1: Strip length-1 dimensions and coalesce adjacent dimensions with the same reduction flag.
        int m_shape[kMaxInputDims];
        int m_stride[kMaxInputDims];
        bool m_is_red[kMaxInputDims];
        int M = 0;
        int total_red_count = 1;

        for (int d = 0; d < ndim; ++d) {
            const int dim = input_shape[d];
            const bool is_red = (red_mask >> d) & 1u;
            if (is_red) {
                total_red_count *= dim;
            }
            if (dim <= 1) {
                continue;
            }
            if (M > 0 && m_is_red[M - 1] == is_red) {
                m_shape[M - 1] *= dim;
            } else {
                m_shape[M] = dim;
                m_is_red[M] = is_red;
                ++M;
            }
        }

        if (M == 0) {
            m_shape[0] = 1;
            m_is_red[0] = true;
            M = 1;
        }

        // Step 2: Compute natural byte strides for the M coalesced segments.
        int stride_bytes = elem_bytes;
        for (int i = M - 1; i >= 0; --i) {
            m_stride[i] = stride_bytes;
            stride_bytes *= m_shape[i];
        }

        // Step 3: Partition segments into outer Keep odometer (innermost-first) and Reduce fields.
        const bool inner_is_red = m_is_red[M - 1];
        const int vlen = 16 / elem_bytes;
        args.reduce_mode = inner_is_red ? ReduceMode::InnerReduce : ReduceMode::InnerKeep;
        args.inner_len = m_shape[M - 1];
        args.inner_bytes = args.inner_len * elem_bytes;
        args.c_div_x = args.inner_len / vlen;
        args.c_remainder = (args.inner_len % vlen) * elem_bytes;
        args.out_step_bytes = inner_is_red ? elem_bytes : args.inner_bytes;
        args.red_count = total_red_count;

        int keep_dims = 0;
        int outer_keep_count = 1;
        // Collect outer Keep dimensions innermost-first (from M - 2 down to 0).
        for (int i = M - 2; i >= 0; --i) {
            if (!m_is_red[i]) {
                if (keep_dims >= kMaxReduceDims) {
                    ESP_LOGE("Reduce", "Coalesced keep_dims exceeds max %d", kMaxReduceDims);
                    return false;
                }
                args.keep_shape[keep_dims] = m_shape[i];
                args.keep_stride[keep_dims] = m_stride[i];
                args.keep_rewind[keep_dims] = m_stride[i] * (m_shape[i] - 1);
                ++keep_dims;
                outer_keep_count *= m_shape[i];
            }
        }

        int red_dims = 0;
        int outer_red_count = 1;
        int red_scan_start = M - 2;
        if (!inner_is_red && M >= 2) {
            args.rows = m_shape[M - 2];
            args.row_stride = m_stride[M - 2];
            red_scan_start = M - 3;
        } else {
            args.rows = 1;
            args.row_stride = 0;
        }

        for (int i = red_scan_start; i >= 0; --i) {
            if (m_is_red[i]) {
                if (red_dims >= kMaxReduceDims) {
                    ESP_LOGE("Reduce", "Coalesced red_dims exceeds max %d", kMaxReduceDims);
                    return false;
                }
                args.red_shape[red_dims] = m_shape[i];
                args.red_stride[red_dims] = m_stride[i];
                args.red_rewind[red_dims] = m_stride[i] * (m_shape[i] - 1);
                ++red_dims;
                outer_red_count *= m_shape[i];
            }
        }

        args.keep_dims = keep_dims;
        args.red_dims = red_dims;
        args.outer_red_count = outer_red_count;
        args.out_size = inner_is_red ? outer_keep_count : (outer_keep_count * args.inner_len);
        return true;
    }

    static inline void fill_shift(ReduceArgs &args)
    {
        if (args.dtype != DATA_TYPE_FLOAT) {
            args.shift = args.output_exp - args.input_exp;
        }
    }

    static inline void fill_quant_scales(ReduceArgs &args)
    {
        if (args.dtype != DATA_TYPE_FLOAT) {
            args.input_scale = dl::pow2_f32(args.input_exp);
            args.output_rescale = dl::inv_pow2_f32(args.output_exp);
        }
    }

    // --- Kernel selection & single/dual-core execution ---

    static __attribute__((noinline)) void dispatch(reduce_select_fn_t select_fn,
                                                   TensorBase *input,
                                                   TensorBase *output,
                                                   ReduceArgs &args,
                                                   runtime_mode_t mode,
                                                   CostKind kind)
    {
        if (args.reduce_mode == ReduceMode::NoOp) {
            if (args.out_step_bytes > 0 && input->get_size() == output->get_size() &&
                (args.output_element != args.input_element ||
                 (args.dtype != DATA_TYPE_FLOAT && args.input_exp != args.output_exp))) {
                output->assign(input);
            }
            return;
        }
        reduce_kernel_fn_t fn = select_fn(args);
        if (!fn) {
            return;
        }
#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
        if (try_dispatch_dual_core(fn, args, mode, kind)) {
            return;
        }
#else
        (void)mode;
        (void)kind;
#endif
        fn(&args);
    }

#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
private:
    static inline bool eval_split_candidate(const ReduceArgs &t0,
                                            uint64_t base_est_cycles,
                                            uint64_t working_bytes,
                                            bool is_psram,
                                            uint32_t saved_num,
                                            uint32_t total_den,
                                            bool is_strategy_b)
    {
        uint64_t est_cycles = base_est_cycles;
#if CONFIG_PIE_V2_BOOST
        (void)t0;
        // On ESP32-P4, strided InnerKeep Strategy B exceeding 64 KB spills single-core L1 DCache (~1 cyc/B),
        // while 2 cores split columns into two <= 64 KB L1-resident halves (super-linear cache-fit speedup).
        if (is_strategy_b && working_bytes > 65536 && est_cycles < working_bytes) {
            est_cycles = working_bytes;
        }
#elif !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
        // ESP32 has a 32 KB shared 2-way PSRAM cache: strided InnerKeep slices > 8 KB per core thrash
        // unless compute-dominated (AI >= 15 cyc/B, e.g. ReduceLogSumExp / ReduceProd s16).
        if (is_psram && t0.reduce_mode == ReduceMode::InnerKeep) {
            const uint64_t slice_ws = is_strategy_b
                ? (working_bytes >> 1)
                : (static_cast<uint64_t>(t0.red_count) * static_cast<uint64_t>(t0.inner_bytes));
            if (slice_ws > 8192 && est_cycles < 15 * working_bytes) {
                return false;
            }
        }
#else
        (void)t0;
        (void)is_strategy_b;
#endif

        const roofline::RooflineWork work{
            est_cycles,
            working_bytes,
            working_bytes,
            saved_num,
            total_den,
            is_psram,
        };
        return roofline::should_dispatch_dual_core(work);
    }

    // inner_out_bytes_a > 0 selects Strategy A (outer Keep); 0 selects Strategy B (InnerKeep inner_len).
    static __attribute__((noinline)) void split_and_dispatch_dual_core(
        reduce_kernel_fn_t fn, ReduceArgs &t0, int elem_bytes, int split_count, int inner_out_bytes_a)
    {
        ReduceArgs t1 = t0;

        if (inner_out_bytes_a > 0) {
            // Strategy A: split outermost Keep dimension keep_shape[top].
            const int top = t0.keep_dims - 1;
            const int half = split_count;
            const int rem = t0.keep_shape[top] - half;
            const int elems_per_step0 = inner_out_bytes_a / elem_bytes;

            t1.keep_shape[top] = rem;
            t1.keep_rewind[top] = t1.keep_stride[top] * (rem - 1);
            t1.out_size = rem * elems_per_step0;
            t1.output_element = static_cast<uint8_t *>(t0.output_element) +
                static_cast<size_t>(half) * static_cast<size_t>(inner_out_bytes_a);
            t1.input_element = static_cast<const uint8_t *>(t0.input_element) +
                static_cast<size_t>(half) * static_cast<size_t>(t0.keep_stride[top]);

            t0.keep_shape[top] = half;
            t0.keep_rewind[top] = t0.keep_stride[top] * (half - 1);
            t0.out_size = half * elems_per_step0;
        } else {
            // Strategy B: InnerKeep split along inner_len aligned to 16 bytes.
            const int c0 = split_count;
            const int c1 = t0.inner_len - c0;
            const int outer_keep = t0.out_size / t0.inner_len;
            const int c0_bytes = c0 * elem_bytes;
            const int c1_bytes = c1 * elem_bytes;

            t1.inner_len = c1;
            t1.inner_bytes = c1_bytes;
            t1.c_div_x = c1_bytes >> 4;
            t1.c_remainder = c1_bytes & 15;
            t1.out_size = outer_keep * c1;
            t1.output_element = static_cast<uint8_t *>(t0.output_element) + static_cast<size_t>(c0_bytes);
            t1.input_element = static_cast<const uint8_t *>(t0.input_element) + static_cast<size_t>(c0_bytes);

            t0.inner_len = c0;
            t0.inner_bytes = c0_bytes;
            t0.c_div_x = c0_bytes >> 4;
            t0.c_remainder = 0;
            t0.out_size = outer_keep * c0;
        }

        forward_dual_core(fn, &t0, &t1);
    }

public:
    static bool try_dispatch_dual_core(reduce_kernel_fn_t fn, ReduceArgs &args, runtime_mode_t mode, CostKind kind)
    {
        if (mode != RUNTIME_MODE_MULTI_CORE && mode != RUNTIME_MODE_AUTO) {
            return false;
        }

        if (args.reduce_mode == ReduceMode::NoOp || args.out_size < 2 || args.output_element == args.input_element) {
            return false;
        }

        const int elem_bytes = (args.dtype == DATA_TYPE_INT8) ? 1 : ((args.dtype == DATA_TYPE_INT16) ? 2 : 4);

        // 1. Evaluate Strategy A candidate: split outermost Keep dimension keep_shape[top] when keep_dims >= 1.
        int half_a = 0;
        int inner_out_bytes_a = args.out_step_bytes;
        uint32_t saved_a = 0;
        uint32_t den_a = 0;
        const int top = args.keep_dims - 1;
        if (top >= 0 && args.keep_shape[top] >= 2) {
            DL_NO_UNROLL
            for (int k = 0; k < top; ++k) {
                inner_out_bytes_a *= args.keep_shape[k];
            }
            const unsigned m = static_cast<unsigned>(inner_out_bytes_a);
            const int align_mask = (m & 1u) ? 15 : ((m & 2u) ? 7 : ((m & 4u) ? 3 : ((m & 8u) ? 1 : 0)));
            half_a = (args.keep_shape[top] / 2) & ~align_mask;
            if (half_a <= 0 && args.reduce_mode == ReduceMode::InnerReduce) {
                half_a = args.keep_shape[top] / 2;
            }
            if (half_a <= 0 || half_a >= args.keep_shape[top]) {
                half_a = 0;
            } else {
                const int rem_a = args.keep_shape[top] - half_a;
                saved_a = static_cast<uint32_t>((half_a < rem_a) ? half_a : rem_a);
                den_a = static_cast<uint32_t>(args.keep_shape[top]);
            }
        }

        // 2. Evaluate Strategy B candidate: InnerKeep split along inner_len aligned to 16 bytes.
        int c0_b = 0;
        uint32_t saved_b = 0;
        uint32_t den_b = 0;
        if (args.reduce_mode == ReduceMode::InnerKeep && (args.keep_dims == 0 || args.c_remainder == 0)) {
            const int step_c = (elem_bytes == 1) ? 16 : ((elem_bytes == 2) ? 8 : 4);
            const int c0 = (args.inner_len / 2) & ~(step_c - 1);
            const int c1 = args.inner_len - c0;
            if (c0 > 0 && c1 > 0) {
                c0_b = c0;
                const uint32_t tiles_0 = static_cast<uint32_t>((c0 * elem_bytes) >> 4);
                const uint32_t tiles_1 = static_cast<uint32_t>((c1 * elem_bytes + 15) >> 4);
                saved_b = (tiles_0 < tiles_1) ? tiles_0 : tiles_1;
                den_b = tiles_0 + tiles_1;
            }
        }

        if (half_a <= 0 && c0_b <= 0) {
            return false;
        }

        // Prefer Strategy A for contiguous output memory; upgrade to Strategy B when inner_bytes >= 128 B
        // (avoids cache-line false sharing) AND Strategy B is strictly better balanced (e.g. outer=3 vs 1:1 inner).
        const bool prefer_b = (half_a <= 0) ||
            (c0_b > 0 && args.inner_bytes >= 128 &&
             static_cast<uint64_t>(saved_b) * den_a > static_cast<uint64_t>(saved_a) * den_b);

        const int split_1 = prefer_b ? c0_b : half_a;
        const int out_bytes_1 = prefer_b ? 0 : inner_out_bytes_a;
        if (mode != RUNTIME_MODE_AUTO) {
            split_and_dispatch_dual_core(fn, args, elem_bytes, split_1, out_bytes_1);
            return true;
        }

        const uint32_t n_out = static_cast<uint32_t>(args.out_size);
        const uint32_t n_in = n_out * static_cast<uint32_t>(args.red_count);
        const uint64_t working_bytes = static_cast<uint64_t>(n_in) * static_cast<uint32_t>(elem_bytes);
        const bool is_psram = roofline::any_external_ram(args.input_element, args.output_element);
        const DualCoreCost cost = op_cost(kind, args);
        const uint64_t base_est_cycles = roofline::estimate_cycles(n_in, cost.c_elem_q4, n_out, cost.c_slice);

        bool cand_b = prefer_b;
        DL_NO_UNROLL
        for (int attempt = 0; attempt < 2; ++attempt, cand_b = !cand_b) {
            const int split_cnt = cand_b ? c0_b : half_a;
            if (split_cnt <= 0) {
                continue;
            }
            const uint32_t saved_num = cand_b ? saved_b : saved_a;
            const uint32_t total_den = cand_b ? den_b : den_a;
            if (eval_split_candidate(args, base_est_cycles, working_bytes, is_psram, saved_num, total_den, cand_b)) {
                split_and_dispatch_dual_core(fn, args, elem_bytes, split_cnt, cand_b ? 0 : inner_out_bytes_a);
                return true;
            }
        }
        return false;
    }
#endif
};

/* ==========================================================================
 * Per-Operator Base Executors (10 classes)
 * ========================================================================== */

void ReduceSum::operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_args(input, output)) {
        return;
    }
    ReduceArgs args;
    if (!Impl::fill_default_args(*this, args, input, output)) {
        return;
    }
    Impl::fill_shift(args);
    Impl::dispatch(&reduce_sum_select_kernel, input, output, args, mode, Impl::CostKind::Sum);
}

struct ReduceMean::Impl {
    static bool fill_args(const ReduceMean &self, ReduceArgs &args, TensorBase *input, TensorBase *output)
    {
        if (!ReduceBase::Impl::fill_default_args(self, args, input, output)) {
            return false;
        }
        if (args.reduce_mode == ReduceMode::NoOp) {
            return true;
        }
        if (args.dtype != DATA_TYPE_FLOAT) {
            ReduceBase::Impl::fill_quant_scales(args);
            args.div_scale = static_cast<float>(args.red_count) * dl::pow2_f32(args.output_exp - args.input_exp);
        } else {
            args.div_scale = static_cast<float>(args.red_count);
        }
        return true;
    }
};

void ReduceMean::operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode) const
{
    if (!ReduceBase::Impl::check_args(input, output)) {
        return;
    }
    ReduceArgs args;
    if (!Impl::fill_args(*this, args, input, output)) {
        return;
    }
    ReduceBase::Impl::dispatch(&reduce_mean_select_kernel, input, output, args, mode, ReduceBase::Impl::CostKind::Mean);
}

void ReduceMax::operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_args(input, output)) {
        return;
    }
    ReduceArgs args;
    if (!Impl::fill_default_args(*this, args, input, output)) {
        return;
    }
    Impl::dispatch(&reduce_max_select_kernel, input, output, args, mode, Impl::CostKind::Max);
}

void ReduceMin::operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_args(input, output)) {
        return;
    }
    ReduceArgs args;
    if (!Impl::fill_default_args(*this, args, input, output)) {
        return;
    }
    Impl::dispatch(&reduce_min_select_kernel, input, output, args, mode, Impl::CostKind::Min);
}

void ReduceL1::operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode) const
{
    if (!ReduceBase::Impl::check_args(input, output)) {
        return;
    }
    ReduceArgs args;
    if (!ReduceBase::Impl::fill_default_args(*this, args, input, output)) {
        return;
    }
    ReduceBase::Impl::fill_shift(args);
    ReduceBase::Impl::dispatch(&reduce_l1_select_kernel, input, output, args, mode, ReduceBase::Impl::CostKind::L1);
}

void ReduceL2::operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_args(input, output)) {
        return;
    }
    ReduceArgs args;
    if (!Impl::fill_default_args(*this, args, input, output)) {
        return;
    }
    if (args.dtype != DATA_TYPE_FLOAT) {
        args.input_scale = dl::pow2_f32(args.input_exp * 2);
        args.output_rescale = dl::inv_pow2_f32(args.output_exp);
        args.div_scale = dl::pow2_f32(args.input_exp - args.output_exp);
    }
    Impl::dispatch(&reduce_l2_select_kernel, input, output, args, mode, Impl::CostKind::L2);
}

struct ReduceSumSquare::Impl {
    static bool fill_args(const ReduceSumSquare &self, ReduceArgs &args, TensorBase *input, TensorBase *output)
    {
        if (!ReduceBase::Impl::fill_default_args(self, args, input, output)) {
            return false;
        }
        if (args.dtype != DATA_TYPE_FLOAT && args.reduce_mode != ReduceMode::NoOp) {
            args.shift = args.output_exp - args.input_exp * 2;
        }
        return true;
    }
};

void ReduceSumSquare::operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode) const
{
    if (!ReduceBase::Impl::check_args(input, output)) {
        return;
    }
    ReduceArgs args;
    if (!Impl::fill_args(*this, args, input, output)) {
        return;
    }
    ReduceBase::Impl::dispatch(
        &reduce_sum_square_select_kernel, input, output, args, mode, ReduceBase::Impl::CostKind::SumSquare);
}

void ReduceProd::operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_args(input, output)) {
        return;
    }
    ReduceArgs args;
    if (!Impl::fill_default_args(*this, args, input, output)) {
        return;
    }
    Impl::fill_quant_scales(args);
    Impl::dispatch(&reduce_prod_select_kernel, input, output, args, mode, Impl::CostKind::Prod);
}

void ReduceLogSum::operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_args(input, output)) {
        return;
    }
    ReduceArgs args;
    if (!Impl::fill_default_args(*this, args, input, output)) {
        return;
    }
    Impl::fill_quant_scales(args);
    Impl::dispatch(&reduce_log_sum_select_kernel, input, output, args, mode, Impl::CostKind::LogSum);
}

struct ReduceLogSumExp::Impl {
    static bool fill_args(const ReduceLogSumExp &self, ReduceArgs &args, TensorBase *input, TensorBase *output)
    {
        if (!ReduceBase::Impl::fill_default_args(self, args, input, output)) {
            return false;
        }
        if (args.reduce_mode == ReduceMode::NoOp) {
            return true;
        }
        ReduceBase::Impl::fill_quant_scales(args);
        args.exp_table = ensure_exp_table(self, args);
        return true;
    }

private:
    static const float *ensure_exp_table(const ReduceLogSumExp &self, const ReduceArgs &args)
    {
        if (args.dtype != DATA_TYPE_INT8) {
            return nullptr;
        }
        const int in_exp = args.input_exp;
        if (self.m_exp_table == nullptr) {
            self.m_exp_table = static_cast<float *>(tool::malloc_aligned(256 * sizeof(float), MALLOC_CAP_DEFAULT));
            self.m_exp_exponent = INT_MIN;
        }
        if (self.m_exp_table && self.m_exp_exponent != in_exp) {
            tool::gen_lut_8bit(self.m_exp_table, in_exp, expf);
            self.m_exp_exponent = in_exp;
        }
        return self.m_exp_table;
    }
};

ReduceLogSumExp::~ReduceLogSumExp()
{
    reset_cache();
}

ReduceLogSumExp::ReduceLogSumExp(ReduceLogSumExp &&other) noexcept :
    ReduceBase(std::move(other)), m_exp_table(other.m_exp_table), m_exp_exponent(other.m_exp_exponent)
{
    other.m_exp_table = nullptr;
    other.m_exp_exponent = INT_MIN;
}

ReduceLogSumExp &ReduceLogSumExp::operator=(ReduceLogSumExp &&other) noexcept
{
    if (this != &other) {
        reset_cache();
        ReduceBase::operator=(std::move(other));
        m_exp_table = other.m_exp_table;
        m_exp_exponent = other.m_exp_exponent;
        other.m_exp_table = nullptr;
        other.m_exp_exponent = INT_MIN;
    }
    return *this;
}

void ReduceLogSumExp::reset_cache() noexcept
{
    if (m_exp_table) {
        heap_caps_free(m_exp_table);
        m_exp_table = nullptr;
    }
    m_exp_exponent = INT_MIN;
}

void ReduceLogSumExp::operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode) const
{
    if (!ReduceBase::Impl::check_args(input, output)) {
        return;
    }
    ReduceArgs args;
    if (!Impl::fill_args(*this, args, input, output)) {
        return;
    }
    ReduceBase::Impl::dispatch(
        &reduce_log_sum_exp_select_kernel, input, output, args, mode, ReduceBase::Impl::CostKind::LogSumExp);
}

} // namespace base
} // namespace dl
