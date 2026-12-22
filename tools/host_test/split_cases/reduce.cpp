// SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
// SPDX-License-Identifier: MIT

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "dl_base.hpp"
#include "dl_reduce_kernel.hpp"
#include "dl_tool.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"

#include "dl_base_reduce.hpp"

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
#include "dl_reduce_c.cpp"
#endif

static dl::base::ReduceArgs g_captured_pair[2];
static int g_dual_core_calls = 0;
static const float *g_last_lse_exp_table = nullptr;

namespace dl {
namespace base {
reduce_kernel_fn_t reduce_sum_select_kernel(const ReduceArgs &)
{
    return nullptr;
}
reduce_kernel_fn_t reduce_mean_select_kernel(const ReduceArgs &)
{
    return nullptr;
}
reduce_kernel_fn_t reduce_max_select_kernel(const ReduceArgs &)
{
    return nullptr;
}
reduce_kernel_fn_t reduce_min_select_kernel(const ReduceArgs &)
{
    return nullptr;
}
reduce_kernel_fn_t reduce_l1_select_kernel(const ReduceArgs &)
{
    return nullptr;
}
reduce_kernel_fn_t reduce_l2_select_kernel(const ReduceArgs &)
{
    return nullptr;
}
reduce_kernel_fn_t reduce_sum_square_select_kernel(const ReduceArgs &)
{
    return nullptr;
}
reduce_kernel_fn_t reduce_prod_select_kernel(const ReduceArgs &)
{
    return nullptr;
}
reduce_kernel_fn_t reduce_log_sum_select_kernel(const ReduceArgs &)
{
    return nullptr;
}
reduce_kernel_fn_t reduce_log_sum_exp_select_kernel(const ReduceArgs &args)
{
    g_last_lse_exp_table = args.exp_table;
    return nullptr;
}
void forward_dual_core(dual_core_task_t, void *a0, void *a1)
{
    g_captured_pair[0] = *static_cast<const ReduceArgs *>(a0);
    g_captured_pair[1] = *static_cast<const ReduceArgs *>(a1);
    ++g_dual_core_calls;
}
} // namespace base
} // namespace dl

#include "dl_base_reduce.cpp"

using namespace dl;
using namespace dl::base;

// Standard C++ derived accessors to reach protected Impl structs without macro UB.
struct ReduceTestAccessor : dl::base::ReduceBase {
    ReduceTestAccessor(int keepdims = 1, int noop_with_empty_axes = 0, std::vector<int> axes = {}) :
        ReduceBase(keepdims, noop_with_empty_axes, std::move(axes))
    {
    }
    using dl::base::ReduceBase::Impl;
};
struct ReduceMeanAccessor : dl::base::ReduceMean {
    using dl::base::ReduceMean::Impl;
};
struct ReduceSumSquareAccessor : dl::base::ReduceSumSquare {
    using dl::base::ReduceSumSquare::Impl;
};
struct ReduceLogSumExpAccessor : dl::base::ReduceLogSumExp {
    using dl::base::ReduceLogSumExp::Impl;
};

using ReduceImpl = ReduceTestAccessor::Impl;
using ReduceMeanImpl = ReduceMeanAccessor::Impl;
using ReduceSumSquareImpl = ReduceSumSquareAccessor::Impl;
using ReduceLogSumExpImpl = ReduceLogSumExpAccessor::Impl;

enum class TestOp : uint8_t {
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

static bool fill_op_args(TestOp op,
                         int keepdims,
                         int noop_empty,
                         const std::vector<int> &axes,
                         ReduceArgs &args,
                         TensorBase *in,
                         TensorBase *out,
                         ReduceLogSumExp &lse_holder)
{
    switch (op) {
    case TestOp::Sum: {
        ReduceSum r(keepdims, noop_empty, axes);
        if (!ReduceImpl::fill_default_args(r, args, in, out)) {
            return false;
        }
        ReduceImpl::fill_shift(args);
        return true;
    }
    case TestOp::Mean: {
        ReduceMean r(keepdims, noop_empty, axes);
        return ReduceMeanImpl::fill_args(r, args, in, out);
    }
    case TestOp::Max: {
        ReduceMax r(keepdims, noop_empty, axes);
        return ReduceImpl::fill_default_args(r, args, in, out);
    }
    case TestOp::Min: {
        ReduceMin r(keepdims, noop_empty, axes);
        return ReduceImpl::fill_default_args(r, args, in, out);
    }
    case TestOp::L1: {
        ReduceL1 r(keepdims, noop_empty, axes);
        if (!ReduceImpl::fill_default_args(r, args, in, out)) {
            return false;
        }
        ReduceImpl::fill_shift(args);
        return true;
    }
    case TestOp::L2: {
        ReduceL2 r(keepdims, noop_empty, axes);
        if (!ReduceImpl::fill_default_args(r, args, in, out)) {
            return false;
        }
        if (args.dtype != DATA_TYPE_FLOAT) {
            args.input_scale = dl::pow2_f32(args.input_exp * 2);
            args.output_rescale = dl::inv_pow2_f32(args.output_exp);
            args.div_scale = dl::pow2_f32(args.input_exp - args.output_exp);
        }
        return true;
    }
    case TestOp::SumSquare: {
        ReduceSumSquare r(keepdims, noop_empty, axes);
        return ReduceSumSquareImpl::fill_args(r, args, in, out);
    }
    case TestOp::Prod: {
        ReduceProd r(keepdims, noop_empty, axes);
        if (!ReduceImpl::fill_default_args(r, args, in, out)) {
            return false;
        }
        ReduceImpl::fill_quant_scales(args);
        return true;
    }
    case TestOp::LogSum: {
        ReduceLogSum r(keepdims, noop_empty, axes);
        if (!ReduceImpl::fill_default_args(r, args, in, out)) {
            return false;
        }
        ReduceImpl::fill_quant_scales(args);
        return true;
    }
    case TestOp::LogSumExp: {
        lse_holder = ReduceLogSumExp(keepdims, noop_empty, axes);
        return ReduceLogSumExpImpl::fill_args(lse_holder, args, in, out);
    }
    }
    return false;
}

static ReduceImpl::CostKind to_cost_kind(TestOp op)
{
    return static_cast<ReduceImpl::CostKind>(op);
}

static int g_checks = 0;

static void dummy_kernel(void *)
{
}

static TensorBase make_tensor(const std::vector<int> &shape, dtype_t dt, uintptr_t addr, int exp = -6)
{
    TensorBase t;
    t.shape = shape;
    t.dtype = dt;
    t.exponent.val = exp;
    t.ptr = reinterpret_cast<void *>(addr);
    return t;
}

static size_t num_elements(const std::vector<int> &shape)
{
    size_t n = 1;
    for (int d : shape) {
        n *= static_cast<size_t>(d);
    }
    return n;
}

static int capture_split(const ReduceArgs &orig, ReduceArgs pair[2], runtime_mode_t mode, ReduceImpl::CostKind kind)
{
    g_dual_core_calls = 0;
    ReduceArgs copy = orig;
    const bool dispatched = ReduceImpl::try_dispatch_dual_core(&dummy_kernel, copy, mode, kind);
    if (!dispatched) {
        assert(g_dual_core_calls == 0);
        assert(std::memcmp(&copy, &orig, sizeof(orig)) == 0);
        pair[0] = orig;
        return 1;
    }
    assert(g_dual_core_calls == 1);
    pair[0] = g_captured_pair[0];
    pair[1] = g_captured_pair[1];
    return 2;
}

static void verify_split_invariants(const ReduceArgs &orig,
                                    runtime_mode_t mode,
                                    int expect_tasks,
                                    ReduceImpl::CostKind kind)
{
    ReduceArgs pair[2] = {};
    const int n = capture_split(orig, pair, mode, kind);
    if (n != expect_tasks) {
        std::fprintf(stderr,
                     "FAIL reduce split count: got=%d expect=%d mode=%d rmode=%d out_size=%d keep_dims=%d "
                     "inner_len=%d dtype=%d\n",
                     n,
                     expect_tasks,
                     static_cast<int>(mode),
                     static_cast<int>(orig.reduce_mode),
                     orig.out_size,
                     orig.keep_dims,
                     orig.inner_len,
                     static_cast<int>(orig.dtype));
        std::exit(1);
    }
    ++g_checks;

    if (n == 1) {
        return;
    }

    const ReduceArgs &t0 = pair[0];
    const ReduceArgs &t1 = pair[1];
    const int elem_bytes = static_cast<int>(dtype_sizeof(orig.dtype));

    // Exact partition of output elements.
    assert(t0.out_size > 0 && t1.out_size > 0);
    assert(t0.out_size + t1.out_size == orig.out_size);
    assert(t0.red_count == orig.red_count && t1.red_count == orig.red_count);
    assert(t0.output_element == orig.output_element);
    assert(t0.input_element == orig.input_element);

    const uintptr_t orig_in = reinterpret_cast<uintptr_t>(orig.input_element);
    const uintptr_t orig_out = reinterpret_cast<uintptr_t>(orig.output_element);
    const uintptr_t t1_in = reinterpret_cast<uintptr_t>(t1.input_element);
    const uintptr_t t1_out = reinterpret_cast<uintptr_t>(t1.output_element);

    if (t0.inner_len == orig.inner_len && t1.inner_len == orig.inner_len) {
        // Strategy A: split outermost keep dim.
        const int top = orig.keep_dims - 1;
        assert(top >= 0);
        assert(t0.keep_dims == orig.keep_dims && t1.keep_dims == orig.keep_dims);
        assert(t0.keep_shape[top] > 0 && t1.keep_shape[top] > 0);
        assert(t0.keep_shape[top] + t1.keep_shape[top] == orig.keep_shape[top]);
        assert(t0.keep_rewind[top] == t0.keep_stride[top] * (t0.keep_shape[top] - 1));
        assert(t1.keep_rewind[top] == t1.keep_stride[top] * (t1.keep_shape[top] - 1));
        assert(t1_out == orig_out + static_cast<uintptr_t>(t0.out_size) * static_cast<uintptr_t>(elem_bytes));
        assert(t1_in ==
               orig_in + static_cast<uintptr_t>(t0.keep_shape[top]) * static_cast<uintptr_t>(orig.keep_stride[top]));
        // Alignment invariance for PIE kernels.
        assert(t0.c_remainder == orig.c_remainder && t1.c_remainder == orig.c_remainder);
        assert(t0.row_stride == orig.row_stride && t1.row_stride == orig.row_stride);
    } else {
        // Strategy B: InnerKeep split along inner_len aligned to 16 bytes.
        assert(orig.reduce_mode == ReduceMode::InnerKeep);
        assert(t0.inner_len > 0 && t1.inner_len > 0);
        assert(t0.inner_len + t1.inner_len == orig.inner_len);
        assert((t0.inner_bytes & 15) == 0);
        assert(t0.c_remainder == 0);
        assert(t0.c_div_x * 16 == t0.inner_bytes);
        assert(t1.c_div_x * 16 + t1.c_remainder == t1.inner_bytes);
        assert(t1_in == orig_in + static_cast<uintptr_t>(t0.inner_bytes));
        assert(t1_out == orig_out + static_cast<uintptr_t>(t0.inner_bytes));
        // If parent was 16B-aligned (c_remainder == 0), both halves stay 16B-aligned.
        if (orig.c_remainder == 0) {
            assert(t0.c_remainder == 0 && t1.c_remainder == 0);
        }
    }
    ++g_checks;
}

static void test_poison_and_validation()
{
    const TestOp ops[] = {
        TestOp::Sum,
        TestOp::Mean,
        TestOp::Max,
        TestOp::Min,
        TestOp::L1,
        TestOp::L2,
        TestOp::SumSquare,
        TestOp::Prod,
        TestOp::LogSum,
        TestOp::LogSumExp,
    };
    const dtype_t dtypes[] = {DATA_TYPE_INT8, DATA_TYPE_INT16, DATA_TYPE_FLOAT};

    // 1. 0xFF stack poison: fill_default_args and per-op fill_args must initialize all active scalar fields.
    for (TestOp op : ops) {
        for (dtype_t dt : dtypes) {
            // InnerReduce, InnerKeep, and NoOp
            const struct {
                std::vector<int> shape;
                std::vector<int> axes;
                int noop_empty;
                ReduceMode expect_mode;
            } configs[] = {
                {{4, 16}, {-1}, 0, ReduceMode::InnerReduce},
                {{2, 4, 16}, {1}, 0, ReduceMode::InnerKeep},
                {{2, 4, 16}, {}, 1, ReduceMode::NoOp},
            };
            for (const auto &cfg : configs) {
                ReduceTestAccessor r(1, cfg.noop_empty, cfg.axes);
                auto out_shape = r.get_output_shape(cfg.shape);
                TensorBase in = make_tensor(cfg.shape, dt, 0x10000000u, -6);
                TensorBase out = make_tensor(out_shape, dt, 0x20000000u, -5);
                ReduceLogSumExp lse_holder;
                ReduceArgs poisoned;
                std::memset(&poisoned, 0xFF, sizeof(poisoned));
                assert(fill_op_args(op, 1, cfg.noop_empty, cfg.axes, poisoned, &in, &out, lse_holder));
                assert(poisoned.reduce_mode == cfg.expect_mode);
                assert(poisoned.dtype == dt);
                const bool expect_lut =
                    (op == TestOp::LogSumExp && dt == DATA_TYPE_INT8 && cfg.expect_mode != ReduceMode::NoOp);
                assert((poisoned.exp_table != nullptr) == expect_lut);
                assert(poisoned.input_exp == -6 && poisoned.output_exp == -5);
                assert(poisoned.out_size == out.get_size());
                assert(poisoned.keep_dims >= 0 && poisoned.red_dims >= 0);
                assert(poisoned.rows >= 1 && poisoned.outer_red_count >= 1);
                assert(std::isfinite(poisoned.div_scale));
                assert(std::isfinite(poisoned.input_scale));
                assert(std::isfinite(poisoned.output_rescale));
                ++g_checks;
            }
        }
    }

    // 2. Invalid inputs rejected cleanly by check_args.
    {
        TensorBase in_s8 = make_tensor({4, 8}, DATA_TYPE_INT8, 0x10000000u);
        TensorBase out_s16 = make_tensor({4, 1}, DATA_TYPE_INT16, 0x20000000u);
        TensorBase in_bool = make_tensor({4, 8}, DATA_TYPE_BOOL, 0x10000000u);
        TensorBase out_bool = make_tensor({4, 1}, DATA_TYPE_BOOL, 0x20000000u);
        assert(!ReduceImpl::check_args(nullptr, &out_s16));
        assert(!ReduceImpl::check_args(&in_s8, nullptr));
        assert(!ReduceImpl::check_args(&in_s8, &out_s16));
        assert(!ReduceImpl::check_args(&in_bool, &out_bool));
        g_checks += 4;
    }

    // 3. ReduceLogSumExp private LUT cache lifecycle (NoOp skip, lazy alloc, reuse, move, reset_cache).
    {
        int8_t in_buf[4] = {1, 2, 3, 4};
        int8_t out_buf[4] = {};
        TensorBase t_in = make_tensor({4}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in_buf), -5);
        TensorBase t_out_noop = make_tensor({4}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(out_buf), -5);
        TensorBase t_out = make_tensor({1}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(out_buf), -5);

        // NoOp must not allocate the 1 KB exp LUT.
        ReduceLogSumExp r_noop(1, 1, {});
        ReduceArgs a_noop;
        assert(ReduceLogSumExpImpl::fill_args(r_noop, a_noop, &t_in, &t_out_noop));
        assert(a_noop.reduce_mode == ReduceMode::NoOp && a_noop.exp_table == nullptr);

        ReduceLogSumExp a(1, 0, {0});
        g_last_lse_exp_table = nullptr;
        a(&t_in, &t_out, RUNTIME_MODE_SINGLE_CORE); // select stub records exp_table and returns nullptr
        const float *cached_ptr = g_last_lse_exp_table;
        assert(cached_ptr != nullptr);
        assert(std::fabs(cached_ptr[129] - std::exp(std::ldexp(1.0f, -5))) < 1e-5f);

        // Reuse on same exponent.
        g_last_lse_exp_table = nullptr;
        a(&t_in, &t_out, RUNTIME_MODE_SINGLE_CORE);
        assert(g_last_lse_exp_table == cached_ptr);

        // Move construction preserves cache pointer without reallocating.
        ReduceLogSumExp b(std::move(a));
        assert(b.axes().size() == 1 && b.axes()[0] == 0);
        g_last_lse_exp_table = nullptr;
        b(&t_in, &t_out, RUNTIME_MODE_SINGLE_CORE);
        assert(g_last_lse_exp_table == cached_ptr);

        // Move assignment preserves cache pointer without reallocating.
        ReduceLogSumExp c;
        c = std::move(b);
        g_last_lse_exp_table = nullptr;
        c(&t_in, &t_out, RUNTIME_MODE_SINGLE_CORE);
        assert(g_last_lse_exp_table == cached_ptr);

        // reset_cache releases the table; subsequent call with a new exponent rebuilds cleanly.
        c.reset_cache();
        TensorBase t_in2 = make_tensor({4}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in_buf), -3);
        g_last_lse_exp_table = nullptr;
        c(&t_in2, &t_out, RUNTIME_MODE_SINGLE_CORE);
        assert(g_last_lse_exp_table != nullptr);
        assert(std::fabs(g_last_lse_exp_table[129] - std::exp(std::ldexp(1.0f, -3))) < 1e-5f);
        ++g_checks;
    }
}

static void test_split_strategies()
{
    const dtype_t dtypes[] = {DATA_TYPE_INT8, DATA_TYPE_INT16, DATA_TYPE_FLOAT};

    // 1. Non-splittable cases: SINGLE_CORE, NoOp, out_size < 2, in-place aliasing.
    {
        ReduceSum r_noop(1, 1, {});
        TensorBase in = make_tensor({16, 32}, DATA_TYPE_INT8, 0x10000000u);
        TensorBase out = make_tensor({16, 32}, DATA_TYPE_INT8, 0x20000000u);
        ReduceArgs a;
        assert(ReduceImpl::fill_default_args(r_noop, a, &in, &out));
        verify_split_invariants(a, RUNTIME_MODE_MULTI_CORE, 1, to_cost_kind(TestOp::Sum));

        ReduceSum r_all(1, 0, {});
        TensorBase out1 = make_tensor({1, 1}, DATA_TYPE_INT8, 0x20000000u);
        assert(ReduceImpl::fill_default_args(r_all, a, &in, &out1));
        verify_split_invariants(a, RUNTIME_MODE_MULTI_CORE, 1, to_cost_kind(TestOp::Sum));

        ReduceSum r_ir(1, 0, {-1});
        TensorBase out_ir = make_tensor({16, 1}, DATA_TYPE_INT8, 0x20000000u);
        assert(ReduceImpl::fill_default_args(r_ir, a, &in, &out_ir));
        verify_split_invariants(a, RUNTIME_MODE_SINGLE_CORE, 1, to_cost_kind(TestOp::Sum));

        // In-place aliasing must stay single-core.
        TensorBase out_alias = make_tensor({16, 1}, DATA_TYPE_INT8, 0x10000000u);
        assert(ReduceImpl::fill_default_args(r_ir, a, &in, &out_alias));
        verify_split_invariants(a, RUNTIME_MODE_MULTI_CORE, 1, to_cost_kind(TestOp::Sum));
    }

    // 2. Strategy A (Outer Keep split) across InnerReduce and InnerKeep, aligned & unaligned, odd & even dims.
    const struct {
        std::vector<int> shape;
        std::vector<int> axes;
        int expect_multi;
    } cases_a[] = {
        {{2, 16}, {-1}, 2},
        {{3, 19}, {-1}, 2},
        {{5, 4, 13}, {-1}, 2},
        {{4, 3, 16}, {1}, 2},
        {{5, 3, 16}, {1}, 2},
        {{7, 2, 3, 16}, {2}, 2},
        {{3, 4, 2, 11}, {1, 3}, 2},
    };
    for (dtype_t dt : dtypes) {
        for (const auto &c : cases_a) {
            ReduceMean r(1, 0, c.axes);
            TensorBase in = make_tensor(c.shape, dt, 0x10000000u);
            TensorBase out = make_tensor(r.get_output_shape(c.shape), dt, 0x20000000u);
            ReduceArgs a;
            assert(ReduceMeanImpl::fill_args(r, a, &in, &out));
            const auto kind = to_cost_kind(TestOp::Mean);
            verify_split_invariants(a, RUNTIME_MODE_SINGLE_CORE, 1, kind);
            verify_split_invariants(a, RUNTIME_MODE_MULTI_CORE, c.expect_multi, kind);
        }
    }

    // 3. Strategy B (InnerKeep split along inner_len, aligned to 16 bytes) when keep_dims == 0.
    const struct {
        std::vector<int> shape;
        std::vector<int> axes;
        dtype_t dt;
        int expect_multi;
    } cases_b[] = {
        {{8, 16}, {0}, DATA_TYPE_INT8, 1},  // half = 8 < 16B step -> no split
        {{8, 32}, {0}, DATA_TYPE_INT8, 2},  // c0 = 16, c1 = 16
        {{8, 37}, {0}, DATA_TYPE_INT8, 2},  // c0 = 16, c1 = 21
        {{8, 64}, {0}, DATA_TYPE_INT8, 2},  // c0 = 32, c1 = 32
        {{8, 8}, {0}, DATA_TYPE_INT16, 1},  // half = 4 < 8 elements -> no split
        {{8, 16}, {0}, DATA_TYPE_INT16, 2}, // c0 = 8, c1 = 8
        {{8, 21}, {0}, DATA_TYPE_INT16, 2}, // c0 = 8, c1 = 13
        {{8, 4}, {0}, DATA_TYPE_FLOAT, 1},  // half = 2 < 4 floats -> no split
        {{8, 8}, {0}, DATA_TYPE_FLOAT, 2},  // c0 = 4, c1 = 4
        {{8, 13}, {0}, DATA_TYPE_FLOAT, 2}, // c0 = 4, c1 = 9
        {{4, 3, 32}, {0, 1}, DATA_TYPE_INT8, 2},
    };
    for (const auto &c : cases_b) {
        ReduceSum r(1, 0, c.axes);
        TensorBase in = make_tensor(c.shape, c.dt, 0x10000000u);
        TensorBase out = make_tensor(r.get_output_shape(c.shape), c.dt, 0x20000000u);
        ReduceArgs a;
        assert(ReduceImpl::fill_default_args(r, a, &in, &out));
        assert(a.reduce_mode == ReduceMode::InnerKeep && a.keep_dims == 0);
        verify_split_invariants(a, RUNTIME_MODE_MULTI_CORE, c.expect_multi, to_cost_kind(TestOp::Sum));
    }

    // 4. Roofline + IPC AUTO policy: SRAM bus guard, P4 L1-spill IK_B, PSRAM bandwidth wall, Prod s16, odd outer->B.
    {
        constexpr uintptr_t kPsramIn = 0x48000000u;
        constexpr uintptr_t kPsramOut = 0x48100000u;
        ReduceSum r_ir(1, 0, {-1});

        // Tiny 2x16 s8 SRAM: stays single-core in AUTO, splits in MULTI_CORE.
        TensorBase in_small = make_tensor({2, 16}, DATA_TYPE_INT8, 0x10000000u);
        TensorBase out_small = make_tensor({2, 1}, DATA_TYPE_INT8, 0x20000000u);
        ReduceArgs a_small;
        assert(ReduceImpl::fill_default_args(r_ir, a_small, &in_small, &out_small));
        verify_split_invariants(a_small, RUNTIME_MODE_AUTO, 1, to_cost_kind(TestOp::Sum));
        verify_split_invariants(a_small, RUNTIME_MODE_MULTI_CORE, 2, to_cost_kind(TestOp::Sum));

        // 256x256 s8 SRAM ReduceSum IR: PIE saturates internal SRAM bus on P4/S3 -> stays single-core; ESP32 splits.
        TensorBase in_256 = make_tensor({256, 256}, DATA_TYPE_INT8, 0x10000000u);
        TensorBase out_256 = make_tensor({256, 1}, DATA_TYPE_INT8, 0x20000000u);
        ReduceArgs a_256;
        assert(ReduceImpl::fill_default_args(r_ir, a_256, &in_256, &out_256));
#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
        verify_split_invariants(a_256, RUNTIME_MODE_AUTO, 1, to_cost_kind(TestOp::Sum));
#else
        verify_split_invariants(a_256, RUNTIME_MODE_AUTO, 2, to_cost_kind(TestOp::Sum));
#endif

        // 512x256 s8 SRAM IK_B (128 KB): spills P4 64 KB L1 -> splits on P4 & ESP32; S3 PIE stays single-core.
        ReduceSum r_ik0(1, 0, {0});
        TensorBase in_128k = make_tensor({512, 256}, DATA_TYPE_INT8, 0x10000000u);
        TensorBase out_128k = make_tensor({1, 256}, DATA_TYPE_INT8, 0x20000000u);
        ReduceArgs a_128k;
        assert(ReduceImpl::fill_default_args(r_ik0, a_128k, &in_128k, &out_128k));
#if CONFIG_PIE_V1_BOOST
        verify_split_invariants(a_128k, RUNTIME_MODE_AUTO, 1, to_cost_kind(TestOp::Sum));
#else
        verify_split_invariants(a_128k, RUNTIME_MODE_AUTO, 2, to_cost_kind(TestOp::Sum));
#endif

        // ReduceProd s16 16x128 SRAM & PSRAM: heavy kernel (~130 cyc/elem) -> splits on all 3 targets!
        ReduceProd r_prod(1, 0, {-1});
        TensorBase in_p16 = make_tensor({16, 128}, DATA_TYPE_INT16, kPsramIn);
        TensorBase out_p16 = make_tensor({16, 1}, DATA_TYPE_INT16, kPsramOut);
        ReduceArgs a_p16;
        assert(ReduceImpl::fill_default_args(r_prod, a_p16, &in_p16, &out_p16));
        verify_split_invariants(a_p16, RUNTIME_MODE_AUTO, 2, to_cost_kind(TestOp::Prod));

        // ReduceMean f32 16x128 PSRAM: low AI (~1 cyc/B) -> blocked in AUTO on all 3 targets.
        ReduceMean r_mean(1, 0, {-1});
        TensorBase in_mf = make_tensor({16, 128}, DATA_TYPE_FLOAT, kPsramIn);
        TensorBase out_mf = make_tensor({16, 1}, DATA_TYPE_FLOAT, kPsramOut);
        ReduceArgs a_mf;
        assert(ReduceMeanImpl::fill_args(r_mean, a_mf, &in_mf, &out_mf));
        verify_split_invariants(a_mf, RUNTIME_MODE_AUTO, 1, to_cost_kind(TestOp::Mean));

        // Odd outer=3 with wide inner=128 InnerKeep upgrades Strategy A (1:2) to Strategy B (1:1).
        ReduceSum r_ik1(1, 0, {1});
        TensorBase in_3x = make_tensor({3, 64, 128}, DATA_TYPE_INT8, 0x10000000u);
        TensorBase out_3x = make_tensor({3, 1, 128}, DATA_TYPE_INT8, 0x20000000u);
        ReduceArgs a_3x, pair_3x[2];
        assert(ReduceImpl::fill_default_args(r_ik1, a_3x, &in_3x, &out_3x));
        assert(capture_split(a_3x, pair_3x, RUNTIME_MODE_MULTI_CORE, to_cost_kind(TestOp::Sum)) == 2);
        assert(pair_3x[0].inner_len == 64 && pair_3x[1].inner_len == 64);
        ++g_checks;
    }
}

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
static uint32_t g_rng = 0xCAFEBABEu;
static uint32_t next_u32()
{
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static reduce_kernel_fn_t pick_c_reduce_kernel(TestOp op, dtype_t dt, ReduceMode mode)
{
    const bool ik = (mode == ReduceMode::InnerKeep);
    auto pick = [&](auto ir_s8, auto ik_s8, auto ir_s16, auto ik_s16, auto ir_f32, auto ik_f32) -> reduce_kernel_fn_t {
        if (dt == DATA_TYPE_INT8)
            return ik ? ik_s8 : ir_s8;
        if (dt == DATA_TYPE_INT16)
            return ik ? ik_s16 : ir_s16;
        return ik ? ik_f32 : ir_f32;
    };
    switch (op) {
    case TestOp::Sum:
        return pick(dl_c_s8_reduce_ir_sum,
                    dl_c_s8_reduce_ik_sum,
                    dl_c_s16_reduce_ir_sum,
                    dl_c_s16_reduce_ik_sum,
                    dl_c_f32_reduce_ir_sum,
                    dl_c_f32_reduce_ik_sum);
    case TestOp::Mean:
        return pick(dl_c_s8_reduce_ir_mean,
                    dl_c_s8_reduce_ik_mean,
                    dl_c_s16_reduce_ir_mean,
                    dl_c_s16_reduce_ik_mean,
                    dl_c_f32_reduce_ir_mean,
                    dl_c_f32_reduce_ik_mean);
    case TestOp::Max:
        return pick(dl_c_s8_reduce_ir_max,
                    dl_c_s8_reduce_ik_max,
                    dl_c_s16_reduce_ir_max,
                    dl_c_s16_reduce_ik_max,
                    dl_c_f32_reduce_ir_max,
                    dl_c_f32_reduce_ik_max);
    case TestOp::Min:
        return pick(dl_c_s8_reduce_ir_min,
                    dl_c_s8_reduce_ik_min,
                    dl_c_s16_reduce_ir_min,
                    dl_c_s16_reduce_ik_min,
                    dl_c_f32_reduce_ir_min,
                    dl_c_f32_reduce_ik_min);
    case TestOp::L1:
        return pick(dl_c_s8_reduce_ir_l1,
                    dl_c_s8_reduce_ik_l1,
                    dl_c_s16_reduce_ir_l1,
                    dl_c_s16_reduce_ik_l1,
                    dl_c_f32_reduce_ir_l1,
                    dl_c_f32_reduce_ik_l1);
    case TestOp::L2:
        return pick(dl_c_s8_reduce_ir_l2,
                    dl_c_s8_reduce_ik_l2,
                    dl_c_s16_reduce_ir_l2,
                    dl_c_s16_reduce_ik_l2,
                    dl_c_f32_reduce_ir_l2,
                    dl_c_f32_reduce_ik_l2);
    case TestOp::SumSquare:
        return pick(dl_c_s8_reduce_ir_sum_sq,
                    dl_c_s8_reduce_ik_sum_sq,
                    dl_c_s16_reduce_ir_sum_sq,
                    dl_c_s16_reduce_ik_sum_sq,
                    dl_c_f32_reduce_ir_sum_sq,
                    dl_c_f32_reduce_ik_sum_sq);
    case TestOp::Prod:
        return pick(dl_c_s8_reduce_ir_prod,
                    dl_c_s8_reduce_ik_prod,
                    dl_c_s16_reduce_ir_prod,
                    dl_c_s16_reduce_ik_prod,
                    dl_c_f32_reduce_ir_prod,
                    dl_c_f32_reduce_ik_prod);
    case TestOp::LogSum:
        return pick(dl_c_s8_reduce_ir_log_sum,
                    dl_c_s8_reduce_ik_log_sum,
                    dl_c_s16_reduce_ir_log_sum,
                    dl_c_s16_reduce_ik_log_sum,
                    dl_c_f32_reduce_ir_log_sum,
                    dl_c_f32_reduce_ik_log_sum);
    case TestOp::LogSumExp:
        return pick(dl_c_s8_reduce_ir_log_sum_exp,
                    dl_c_s8_reduce_ik_log_sum_exp,
                    dl_c_s16_reduce_ir_log_sum_exp,
                    dl_c_s16_reduce_ik_log_sum_exp,
                    dl_c_f32_reduce_ir_log_sum_exp,
                    dl_c_f32_reduce_ik_log_sum_exp);
    }
    std::abort();
}

static void fill_reduce_input(std::vector<uint8_t> &buf, dtype_t dt, bool positive_only)
{
    if (dt == DATA_TYPE_INT8) {
        for (size_t i = 0; i < buf.size(); ++i) {
            int v =
                positive_only ? (1 + static_cast<int>(next_u32() % 40u)) : (static_cast<int>(next_u32() % 121u) - 60);
            buf[i] = static_cast<uint8_t>(static_cast<int8_t>(v));
        }
    } else if (dt == DATA_TYPE_INT16) {
        int16_t *p = reinterpret_cast<int16_t *>(buf.data());
        const size_t n = buf.size() / sizeof(int16_t);
        for (size_t i = 0; i < n; ++i) {
            int v =
                positive_only ? (1 + static_cast<int>(next_u32() % 400u)) : (static_cast<int>(next_u32() % 801u) - 400);
            p[i] = static_cast<int16_t>(v);
        }
    } else {
        float *p = reinterpret_cast<float *>(buf.data());
        const size_t n = buf.size() / sizeof(float);
        for (size_t i = 0; i < n; ++i) {
            float v = positive_only ? (0.125f + static_cast<float>(next_u32() % 32u) * 0.125f)
                                    : (static_cast<float>(static_cast<int>(next_u32() % 65u) - 32) * 0.125f);
            p[i] = v;
        }
    }
}

static void test_c_kernel_parity()
{
    const TestOp ops[] = {
        TestOp::Sum,
        TestOp::Mean,
        TestOp::Max,
        TestOp::Min,
        TestOp::L1,
        TestOp::L2,
        TestOp::SumSquare,
        TestOp::Prod,
        TestOp::LogSum,
        TestOp::LogSumExp,
    };
    const dtype_t dtypes[] = {DATA_TYPE_INT8, DATA_TYPE_INT16, DATA_TYPE_FLOAT};
    const struct {
        std::vector<int> shape;
        std::vector<int> axes;
    } shapes[] = {
        {{5, 19}, {-1}},         // Strategy A, InnerReduce, odd
        {{3, 4, 2, 13}, {1, 3}}, // Strategy A, InnerReduce, multi-dim odometer
        {{5, 3, 16}, {1}},       // Strategy A, InnerKeep
        {{6, 37}, {0}},          // Strategy B, InnerKeep (s8/s16/f32 all >= 2 lanes)
    };

    for (TestOp op : ops) {
        const bool pos_only = (op == TestOp::LogSum);
        for (dtype_t dt : dtypes) {
            for (const auto &sc : shapes) {
                ReduceTestAccessor r(1, 0, sc.axes);
                const auto out_shape = r.get_output_shape(sc.shape);
                const size_t in_bytes = num_elements(sc.shape) * dtype_sizeof(dt);
                const size_t out_bytes = num_elements(out_shape) * dtype_sizeof(dt);

                std::vector<uint8_t> in_buf(in_bytes);
                fill_reduce_input(in_buf, dt, pos_only);

                std::vector<uint8_t> ref_out(out_bytes, 0xA5);
                TensorBase t_in = make_tensor(sc.shape, dt, reinterpret_cast<uintptr_t>(in_buf.data()), -5);
                TensorBase t_ref = make_tensor(out_shape, dt, reinterpret_cast<uintptr_t>(ref_out.data()), -4);

                ReduceLogSumExp lse_holder;
                ReduceArgs ref_args;
                assert(fill_op_args(op, 1, 0, sc.axes, ref_args, &t_in, &t_ref, lse_holder));
                reduce_kernel_fn_t fn = pick_c_reduce_kernel(op, dt, ref_args.reduce_mode);
                fn(&ref_args);

                for (int order = 0; order < 2; ++order) {
                    std::vector<uint8_t> dc_out(out_bytes, 0x5A);
                    TensorBase t_dc = make_tensor(out_shape, dt, reinterpret_cast<uintptr_t>(dc_out.data()), -4);
                    ReduceArgs dc_args;
                    assert(fill_op_args(op, 1, 0, sc.axes, dc_args, &t_in, &t_dc, lse_holder));

                    ReduceArgs pair[2] = {};
                    const int n = capture_split(dc_args, pair, RUNTIME_MODE_MULTI_CORE, to_cost_kind(op));
                    assert(n == 2);
                    if (order == 0) {
                        fn(&pair[0]);
                        fn(&pair[1]);
                    } else {
                        fn(&pair[1]);
                        fn(&pair[0]);
                    }
                    if (dc_out != ref_out) {
                        std::fprintf(stderr,
                                     "FAIL reduce C parity: op=%d dt=%d order=%d\n",
                                     static_cast<int>(op),
                                     static_cast<int>(dt),
                                     order);
                        std::exit(2);
                    }
                    ++g_checks;
                }
            }
        }
    }
}

static void test_c_fast_math_and_overflow_safety()
{
    // 1. ReduceLogSum with zero / negative sums -> std::log gives -Inf / NaN; round_and_saturate must saturate cleanly.
    {
        int8_t in[4] = {-10, -20, 0, 0};
        int8_t out[2] = {};
        TensorBase t_in = make_tensor({2, 2}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in), -4);
        TensorBase t_out = make_tensor({2, 1}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(out), -4);
        ReduceLogSum r(1, 0, {-1});
        ReduceArgs a;
        assert(ReduceImpl::fill_default_args(r, a, &t_in, &t_out));
        ReduceImpl::fill_quant_scales(a);
        dl_c_s8_reduce_ir_log_sum(&a);
        assert(out[0] == 0);    // log(negative) = NaN -> 0
        assert(out[1] == -128); // log(0) = -Inf -> INT8_MIN
        ++g_checks;
    }

    // 2. ReduceProd overflowing float / int32 range must saturate without UB.
    {
        int8_t in[8] = {100, 100, 100, 100, -100, 100, 100, 100};
        int8_t out[2] = {};
        TensorBase t_in = make_tensor({2, 4}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in), 4);
        TensorBase t_out = make_tensor({2, 1}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(out), -8);
        ReduceProd r(1, 0, {-1});
        ReduceArgs a;
        assert(ReduceImpl::fill_default_args(r, a, &t_in, &t_out));
        ReduceImpl::fill_quant_scales(a);
        dl_c_s8_reduce_ir_prod(&a);
        assert(out[0] == 127);
        assert(out[1] == -128);
        ++g_checks;
    }

    // 3. ReduceLogSumExp with huge positive input (expf -> +Inf) must saturate to max without UB.
    {
        int16_t in[2] = {32000, 32000};
        int16_t out[1] = {};
        TensorBase t_in = make_tensor({1, 2}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(in), 0);
        TensorBase t_out = make_tensor({1, 1}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(out), -4);
        ReduceLogSumExp r(1, 0, {-1});
        ReduceArgs a;
        assert(ReduceLogSumExpImpl::fill_args(r, a, &t_in, &t_out));
        dl_c_s16_reduce_ir_log_sum_exp(&a);
        assert(out[0] == 32767);
        ++g_checks;
    }

    // 4. ReduceMin / ReduceMax with finite float extremes (-FLT_MAX / +FLT_MAX).
    {
        const float fmax = std::numeric_limits<float>::max();
        const float flow = std::numeric_limits<float>::lowest();
        float in[4] = {flow, -1.0f, 1.0f, fmax};
        float out_max = 0.0f;
        float out_min = 0.0f;
        TensorBase t_in = make_tensor({4}, DATA_TYPE_FLOAT, reinterpret_cast<uintptr_t>(in));
        TensorBase t_max = make_tensor({1}, DATA_TYPE_FLOAT, reinterpret_cast<uintptr_t>(&out_max));
        TensorBase t_min = make_tensor({1}, DATA_TYPE_FLOAT, reinterpret_cast<uintptr_t>(&out_min));
        ReduceMax rmax(1, 0, {0});
        ReduceMin rmin(1, 0, {0});
        ReduceArgs amax, amin;
        assert(ReduceImpl::fill_default_args(rmax, amax, &t_in, &t_max));
        assert(ReduceImpl::fill_default_args(rmin, amin, &t_in, &t_min));
        dl_c_f32_reduce_ir_max(&amax);
        dl_c_f32_reduce_ir_min(&amin);
        assert(out_max == fmax);
        assert(out_min == flow);
        ++g_checks;
    }

    // 5. O-06 regression: shift >= accumulator bit-width (32 for s8, 64 for s16) must round to 0.
    {
        // s8 SumSquare with 65536 elements of 128 -> acc = 2^30; shift = 32 -> 2^30 / 2^32 = 0.25 -> 0 (not 1).
        std::vector<int8_t> in8(65536, -128);
        int8_t out8 = 127;
        TensorBase t_in8 = make_tensor({65536}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in8.data()), -16);
        TensorBase t_out8 = make_tensor({1}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(&out8), 0);
        ReduceSumSquare rss(1, 0, {0});
        ReduceArgs a8;
        assert(ReduceSumSquareImpl::fill_args(rss, a8, &t_in8, &t_out8));
        assert(a8.shift == 32);
        dl_c_s8_reduce_ir_sum_sq(&a8);
        assert(out8 == 0);

        // s16 SumSquare with shift = 64 -> output must be 0.
        int16_t in16[4] = {-32768, -32768, -32768, -32768};
        int16_t out16 = 32767;
        TensorBase t_in16 = make_tensor({4}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(in16), -32);
        TensorBase t_out16 = make_tensor({1}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(&out16), 0);
        ReduceArgs a16;
        assert(ReduceSumSquareImpl::fill_args(rss, a16, &t_in16, &t_out16));
        assert(a16.shift == 64);
        dl_c_s16_reduce_ir_sum_sq(&a16);
        assert(out16 == 0);
        g_checks += 2;
    }

    // 6. X-03 regression: s8 wide _s64 cold C kernels exceed int32 accumulator (> 131,071 for SumSquare/L2)
    // and cross the 65,536-element chunk boundary cleanly without overflow.
    {
        constexpr int kWideN = 160000;
        // 6a. IR SumSquare & L2: 160000 * (-128)^2 = 2,621,440,000 > INT32_MAX (2,147,483,647).
        std::vector<int8_t> in_ir(kWideN, -128);
        int8_t out_ss = 0;
        int8_t out_l2 = 0;
        // SumSquare: in_exp = -12 -> 2*in_exp = -24; out_exp = 0 -> shift = 24;
        // 2,621,440,000 / 2^24 = 156.25 -> saturates to +127 (would wrap negative in int32!).
        // With out_exp = 1 -> shift = 25 -> 2,621,440,000 / 2^25 = 78.125 -> 78 (exact!).
        TensorBase t_in_ir = make_tensor({kWideN}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in_ir.data()), -12);
        TensorBase t_out_ss = make_tensor({1}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(&out_ss), 1);
        ReduceSumSquare rss(1, 0, {0});
        ReduceArgs a_ss;
        assert(ReduceSumSquareImpl::fill_args(rss, a_ss, &t_in_ir, &t_out_ss));
        assert(a_ss.red_count == kWideN);
        dl_c_s8_reduce_ir_sum_sq_s64(&a_ss);
        assert(out_ss == 78);

        // L2: sqrt(160000 * 16384) = 51200; in_exp = -10, out_exp = 0 -> 51200 * 2^-10 = 50 (exact!).
        TensorBase t_in_l2 = make_tensor({kWideN}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in_ir.data()), -10);
        TensorBase t_out_l2 = make_tensor({1}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(&out_l2), 0);
        ReduceL2 rl2(1, 0, {0});
        ReduceLogSumExp lse_dummy;
        ReduceArgs a_l2;
        assert(fill_op_args(TestOp::L2, 1, 0, {0}, a_l2, &t_in_l2, &t_out_l2, lse_dummy));
        dl_c_s8_reduce_ir_l2_s64(&a_l2);
        assert(out_l2 == 50);

        // 6b. IK SumSquare & L2 with Strategy B dual-core split (160000 x 32, axes={0}).
        std::vector<int8_t> in_ik(static_cast<size_t>(kWideN) * 32u, -128);
        for (int c = 0; c < 32; ++c) {
            // Vary channel 1 to 64 -> 160000 * 64^2 = 655,360,000 -> / 2^25 = 19.53125 -> 20; sqrt = 25600 -> * 2^-10 =
            // 25
            if (c & 1) {
                for (int r = 0; r < kWideN; ++r) {
                    in_ik[static_cast<size_t>(r) * 32u + static_cast<size_t>(c)] = 64;
                }
            }
        }
        std::vector<int8_t> out_ik_ss(32, 0);
        std::vector<int8_t> out_ik_l2(32, 0);
        TensorBase t_in_ik_ss =
            make_tensor({kWideN, 32}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in_ik.data()), -12);
        TensorBase t_out_ik_ss = make_tensor({1, 32}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(out_ik_ss.data()), 1);
        ReduceArgs a_ik_ss;
        assert(ReduceSumSquareImpl::fill_args(rss, a_ik_ss, &t_in_ik_ss, &t_out_ik_ss));
        ReduceArgs pair_ss[2] = {};
        assert(capture_split(a_ik_ss, pair_ss, RUNTIME_MODE_MULTI_CORE, to_cost_kind(TestOp::SumSquare)) == 2);
        assert(pair_ss[0].red_count == kWideN && pair_ss[1].red_count == kWideN);
        dl_c_s8_reduce_ik_sum_sq_s64(&pair_ss[0]);
        dl_c_s8_reduce_ik_sum_sq_s64(&pair_ss[1]);
        for (int c = 0; c < 32; ++c) {
            assert(out_ik_ss[c] == ((c & 1) ? 20 : 78));
        }

        TensorBase t_in_ik_l2 =
            make_tensor({kWideN, 32}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in_ik.data()), -10);
        TensorBase t_out_ik_l2 = make_tensor({1, 32}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(out_ik_l2.data()), 0);
        ReduceArgs a_ik_l2;
        assert(fill_op_args(TestOp::L2, 1, 0, {0}, a_ik_l2, &t_in_ik_l2, &t_out_ik_l2, lse_dummy));
        ReduceArgs pair_l2[2] = {};
        assert(capture_split(a_ik_l2, pair_l2, RUNTIME_MODE_MULTI_CORE, to_cost_kind(TestOp::L2)) == 2);
        dl_c_s8_reduce_ik_l2_s64(&pair_l2[0]);
        dl_c_s8_reduce_ik_l2_s64(&pair_l2[1]);
        for (int c = 0; c < 32; ++c) {
            assert(out_ik_l2[c] == ((c & 1) ? 25 : 50));
        }

        // 6c. Linear _s64 chunk-boundary parity (65536 + 37 elements) vs hot C kernels.
        constexpr int kChunkN = 65536 + 37;
        std::vector<uint8_t> in_lin(static_cast<size_t>(kChunkN) * 5u);
        fill_reduce_input(in_lin, DATA_TYPE_INT8, true);
        const struct {
            TestOp op;
            reduce_kernel_fn_t hot_ir;
            reduce_kernel_fn_t cold_ir;
            reduce_kernel_fn_t hot_ik;
            reduce_kernel_fn_t cold_ik;
        } lin_ops[] = {
            {TestOp::Sum,
             dl_c_s8_reduce_ir_sum,
             dl_c_s8_reduce_ir_sum_s64,
             dl_c_s8_reduce_ik_sum,
             dl_c_s8_reduce_ik_sum_s64},
            {TestOp::Mean,
             dl_c_s8_reduce_ir_mean,
             dl_c_s8_reduce_ir_mean_s64,
             dl_c_s8_reduce_ik_mean,
             dl_c_s8_reduce_ik_mean_s64},
            {TestOp::L1,
             dl_c_s8_reduce_ir_l1,
             dl_c_s8_reduce_ir_l1_s64,
             dl_c_s8_reduce_ik_l1,
             dl_c_s8_reduce_ik_l1_s64},
            {TestOp::LogSum,
             dl_c_s8_reduce_ir_log_sum,
             dl_c_s8_reduce_ir_log_sum_s64,
             dl_c_s8_reduce_ik_log_sum,
             dl_c_s8_reduce_ik_log_sum_s64},
        };
        for (const auto &lo : lin_ops) {
            // IR: {5, kChunkN}, axes={-1}
            std::vector<int8_t> ref_ir(5, 0), got_ir(5, 0);
            TensorBase ti = make_tensor({5, kChunkN}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in_lin.data()), -6);
            TensorBase tr = make_tensor({5, 1}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(ref_ir.data()), 10);
            TensorBase tg = make_tensor({5, 1}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(got_ir.data()), 10);
            ReduceArgs ar, ag;
            assert(fill_op_args(lo.op, 1, 0, {-1}, ar, &ti, &tr, lse_dummy));
            assert(fill_op_args(lo.op, 1, 0, {-1}, ag, &ti, &tg, lse_dummy));
            lo.hot_ir(&ar);
            lo.cold_ir(&ag);
            assert(got_ir == ref_ir);

            // IK: {kChunkN, 5}, axes={0}
            std::vector<int8_t> ref_ik(5, 0), got_ik(5, 0);
            TensorBase ti2 = make_tensor({kChunkN, 5}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in_lin.data()), -6);
            TensorBase tr2 = make_tensor({1, 5}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(ref_ik.data()), 10);
            TensorBase tg2 = make_tensor({1, 5}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(got_ik.data()), 10);
            assert(fill_op_args(lo.op, 1, 0, {0}, ar, &ti2, &tr2, lse_dummy));
            assert(fill_op_args(lo.op, 1, 0, {0}, ag, &ti2, &tg2, lse_dummy));
            lo.hot_ik(&ar);
            lo.cold_ik(&ag);
            assert(got_ik == ref_ik);
            g_checks += 2;
        }
        g_checks += 4;
    }
}
#endif

int main()
{
    test_poison_and_validation();
    test_split_strategies();
#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
    test_c_kernel_parity();
    test_c_fast_math_and_overflow_safety();
    std::printf("OK: %d reduce dual-core split + C-kernel parity/safety checks passed\n", g_checks);
#else
    std::printf("OK: %d reduce dual-core split invariant checks passed\n", g_checks);
#endif
    return 0;
}
