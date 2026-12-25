// SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
// SPDX-License-Identifier: MIT

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "dl_base.hpp"
#include "dl_base_elemwise.hpp"
#include "dl_elemwise_kernel.hpp"
#include "dl_tool.hpp"
#include "elemwise_key_under_test.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
#include "dl_elemwise_c.cpp"
#endif

static dl::base::ElemwiseArgs g_captured_pair[2];
static int g_dual_core_calls = 0;
static int g_mul_select_calls = 0;
static dl::base::ElemwiseArgs g_last_mul_args = {};

namespace dl {
namespace base {
elemwise_kernel_fn_t add_select_kernel(const ElemwiseArgs &)
{
    return nullptr;
}
elemwise_kernel_fn_t sub_select_kernel(const ElemwiseArgs &)
{
    return nullptr;
}
elemwise_kernel_fn_t mul_select_kernel(const ElemwiseArgs &args)
{
    ++g_mul_select_calls;
    g_last_mul_args = args;
    return nullptr;
}
elemwise_kernel_fn_t div_select_kernel(const ElemwiseArgs &)
{
    return nullptr;
}
elemwise_kernel_fn_t pow_select_kernel(const ElemwiseArgs &)
{
    return nullptr;
}
elemwise_kernel_fn_t mod_select_kernel(const ElemwiseArgs &)
{
    return nullptr;
}
elemwise_kernel_fn_t equal_select_kernel(const ElemwiseArgs &)
{
    return nullptr;
}
elemwise_kernel_fn_t greater_select_kernel(const ElemwiseArgs &)
{
    return nullptr;
}
elemwise_kernel_fn_t greater_or_equal_select_kernel(const ElemwiseArgs &)
{
    return nullptr;
}
elemwise_kernel_fn_t and_select_kernel(const ElemwiseArgs &)
{
    return nullptr;
}
elemwise_kernel_fn_t or_select_kernel(const ElemwiseArgs &)
{
    return nullptr;
}
elemwise_kernel_fn_t xor_select_kernel(const ElemwiseArgs &)
{
    return nullptr;
}
elemwise_kernel_fn_t min_select_kernel(const ElemwiseArgs &)
{
    return nullptr;
}
elemwise_kernel_fn_t max_select_kernel(const ElemwiseArgs &)
{
    return nullptr;
}

void forward_dual_core(dual_core_task_t, void *a0, void *a1)
{
    g_captured_pair[0] = *static_cast<const ElemwiseArgs *>(a0);
    g_captured_pair[1] = *static_cast<const ElemwiseArgs *>(a1);
    ++g_dual_core_calls;
}
} // namespace base
} // namespace dl

#include "dl_base_elemwise.cpp"

using namespace dl;
using namespace dl::base;

static_assert(sizeof(dl::base::Add) == 1, "ElemwiseBase EBO must preserve 1-byte stateless executor");

// Expose protected ElemwiseBase::Impl and op-specific Impl structs via standard C++ derived-class using (no macro UB).
struct ElemwiseTestAccessor : dl::base::ElemwiseBase {
    using dl::base::ElemwiseBase::Impl;
};
struct MulTestAccessor : dl::base::Mul {
    using dl::base::Mul::Impl;
};
struct DivTestAccessor : dl::base::Div {
    using dl::base::Div::Impl;
};
struct PowTestAccessor : dl::base::Pow {
    using dl::base::Pow::Impl;
};
struct ModTestAccessor : dl::base::Mod {
    using dl::base::Mod::Impl;
};
using ElemwiseImpl = ElemwiseTestAccessor::Impl;
using MulImpl = MulTestAccessor::Impl;
using DivImpl = DivTestAccessor::Impl;
using PowImpl = PowTestAccessor::Impl;
using ModImpl = ModTestAccessor::Impl;

static int g_checks = 0;

static void dummy_kernel(void *)
{
}

static int64_t calc_total_rows(const ElemwiseArgs &a)
{
    int64_t r = a.rows;
    for (int d = 0; d < a.outer_dims; ++d) {
        r *= a.out_shape[d];
    }
    return r;
}

static int64_t calc_total_out_bytes(const ElemwiseArgs &a)
{
    return calc_total_rows(a) * a.out_stride;
}

static std::vector<int> broadcast_shape(const std::vector<int> &a, const std::vector<int> &b)
{
    const size_t ndim = std::max(a.size(), b.size());
    std::vector<int> out(ndim, 1);
    for (size_t i = 0; i < ndim; ++i) {
        const int da = (i + a.size() >= ndim) ? a[i + a.size() - ndim] : 1;
        const int db = (i + b.size() >= ndim) ? b[i + b.size() - ndim] : 1;
        assert(da == db || da == 1 || db == 1);
        out[i] = std::max(da, db);
    }
    return out;
}

static size_t num_elements(const std::vector<int> &shape)
{
    size_t n = 1;
    for (int d : shape) {
        n *= static_cast<size_t>(d);
    }
    return n;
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

static int capture_split(const ElemwiseArgs &orig,
                         ElemwiseArgs pair[2],
                         runtime_mode_t mode,
                         ElemwiseImpl::DualCoreThreshold thr)
{
    g_dual_core_calls = 0;
    ElemwiseArgs copy = orig;
    const bool dispatched = ElemwiseImpl::try_dispatch_dual_core(&dummy_kernel, copy, mode, thr);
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

static void verify_split_invariants(const ElemwiseArgs &orig,
                                    runtime_mode_t mode,
                                    ElemwiseImpl::DualCoreThreshold thr,
                                    int expect_tasks)
{
    ElemwiseArgs pair[2] = {};
    const int n = capture_split(orig, pair, mode, thr);
    if (n != expect_tasks) {
        std::fprintf(
            stderr,
            "FAIL split count: got=%d expect=%d mode=%d outer_dims=%d rows=%d d0=%d in_dt=%d out_dt=%d bcast=%d\n",
            n,
            expect_tasks,
            static_cast<int>(mode),
            orig.outer_dims,
            orig.rows,
            orig.output_d0,
            static_cast<int>(orig.in_dtype),
            static_cast<int>(orig.out_dtype),
            static_cast<int>(orig.bcast));
        std::exit(1);
    }
    ++g_checks;

    if (n == 1) {
        return;
    }

    const ElemwiseArgs &t0 = pair[0];
    const ElemwiseArgs &t1 = pair[1];
    const uintptr_t orig_out = reinterpret_cast<uintptr_t>(orig.output_element);
    const uintptr_t t0_out = reinterpret_cast<uintptr_t>(t0.output_element);
    const uintptr_t t1_out = reinterpret_cast<uintptr_t>(t1.output_element);
    const int64_t orig_bytes = calc_total_out_bytes(orig);
    const int64_t t0_bytes = calc_total_out_bytes(t0);
    const int64_t t1_bytes = calc_total_out_bytes(t1);

    // 1. Exact byte-for-byte partition of parent output buffer (zero gap, zero overlap).
    assert(t0_bytes > 0 && t1_bytes > 0);
    assert(t0_bytes + t1_bytes == orig_bytes);
    assert(t0_out == orig_out);
    assert(t1_out == orig_out + static_cast<uintptr_t>(t0_bytes));

    const int in_bytes = static_cast<int>(dtype_sizeof(orig.in_dtype));
    const int out_bytes = static_cast<int>(dtype_sizeof(orig.out_dtype));
    const int lanes = 16 / in_bytes;

    // 2. Strategy-specific geometric & pointer invariants.
    if (orig.outer_dims == 0 && orig.rows == 1) {
        // Strategy A: 1D split aligned to 16 elements.
        assert(t0.outer_dims == 0 && t1.outer_dims == 0);
        assert(t0.rows == 1 && t1.rows == 1);
        assert(t0.output_d0 > 0 && t1.output_d0 > 0);
        assert((t0.output_d0 % 16) == 0);
        assert(t0.output_d0 + t1.output_d0 == orig.output_d0);
        assert(t0.c_remainder == 0);
        assert(t0.c_div_x * lanes == t0.output_d0);
        assert(t1.c_div_x * lanes + t1.c_remainder / in_bytes == t1.output_d0);
        assert(t0.out_stride == t0.output_d0 * out_bytes);
        assert(t1.out_stride == t1.output_d0 * out_bytes);

        const uintptr_t orig_in0 = reinterpret_cast<uintptr_t>(orig.input0_element);
        const uintptr_t orig_in1 = reinterpret_cast<uintptr_t>(orig.input1_element);
        assert(reinterpret_cast<uintptr_t>(t0.input0_element) == orig_in0);
        assert(reinterpret_cast<uintptr_t>(t0.input1_element) == orig_in1);
        if (orig.input0_d0 > 1) {
            assert(t0.input0_d0 == t0.output_d0 && t1.input0_d0 == t1.output_d0);
            assert(reinterpret_cast<uintptr_t>(t1.input0_element) ==
                   orig_in0 + static_cast<uintptr_t>(t0.output_d0 * in_bytes));
        } else {
            assert(t0.input0_d0 == 1 && t1.input0_d0 == 1);
            assert(reinterpret_cast<uintptr_t>(t1.input0_element) == orig_in0);
        }
        if (orig.input1_d0 > 1) {
            assert(t0.input1_d0 == t0.output_d0 && t1.input1_d0 == t1.output_d0);
            assert(reinterpret_cast<uintptr_t>(t1.input1_element) ==
                   orig_in1 + static_cast<uintptr_t>(t0.output_d0 * in_bytes));
        } else {
            assert(t0.input1_d0 == 1 && t1.input1_d0 == 1);
            assert(reinterpret_cast<uintptr_t>(t1.input1_element) == orig_in1);
        }
    } else if (orig.outer_dims == 0) {
        // Strategy B: 2D row split.
        assert(t0.outer_dims == 0 && t1.outer_dims == 0);
        assert(t0.rows > 0 && t1.rows > 0 && t0.rows + t1.rows == orig.rows);
        assert(t0.output_d0 == orig.output_d0 && t1.output_d0 == orig.output_d0);
        assert(t0.c_remainder == orig.c_remainder && t1.c_remainder == orig.c_remainder);
        assert(reinterpret_cast<uintptr_t>(t1.input0_element) ==
               reinterpret_cast<uintptr_t>(orig.input0_element) + static_cast<uintptr_t>(t0.rows * orig.in0_stride));
        assert(reinterpret_cast<uintptr_t>(t1.input1_element) ==
               reinterpret_cast<uintptr_t>(orig.input1_element) + static_cast<uintptr_t>(t0.rows * orig.in1_stride));
    } else {
        // Strategy C: 3D+ Odometer outermost dim split.
        const int top = orig.outer_dims - 1;
        assert(t0.outer_dims == orig.outer_dims && t1.outer_dims == orig.outer_dims);
        assert(t0.rows == orig.rows && t1.rows == orig.rows);
        assert(t0.out_shape[top] > 0 && t1.out_shape[top] > 0);
        assert(t0.out_shape[top] + t1.out_shape[top] == orig.out_shape[top]);
        for (int d = 0; d < top; ++d) {
            assert(t0.out_shape[d] == orig.out_shape[d] && t1.out_shape[d] == orig.out_shape[d]);
        }
        const int32_t raw_s0 = orig.odo_in0_stride[top] + (orig.rows - 1) * orig.in0_stride;
        const int32_t raw_s1 = orig.odo_in1_stride[top] + (orig.rows - 1) * orig.in1_stride;
        assert(reinterpret_cast<uintptr_t>(t1.input0_element) ==
               reinterpret_cast<uintptr_t>(orig.input0_element) + static_cast<uintptr_t>(t0.out_shape[top] * raw_s0));
        assert(reinterpret_cast<uintptr_t>(t1.input1_element) ==
               reinterpret_cast<uintptr_t>(orig.input1_element) + static_cast<uintptr_t>(t0.out_shape[top] * raw_s1));
    }

    // 3. Kernel-key invariance via real elemwise_key_from_args():
    //    Whenever the parent selects an aligned PIE kernel (c_align == 1), BOTH child halves
    //    MUST preserve the exact same packed key (including s16->bool 8B-aligned row/slab offsets).
    const int orig_key = elemwise_key_from_args(orig, kElemwiseTargetHasPie);
    const int t0_key = elemwise_key_from_args(t0, kElemwiseTargetHasPie);
    const int t1_key = elemwise_key_from_args(t1, kElemwiseTargetHasPie);
    assert(orig_key >= 0 && t0_key >= 0 && t1_key >= 0);
    if ((orig_key >> 4) == 1) {
        if (t0_key != orig_key || t1_key != orig_key) {
            std::fprintf(stderr,
                         "FAIL key invariance: orig=0x%02x t0=0x%02x t1=0x%02x outer_dims=%d rows=%d d0=%d in_dt=%d "
                         "out_dt=%d bcast=%d\n",
                         orig_key,
                         t0_key,
                         t1_key,
                         orig.outer_dims,
                         orig.rows,
                         orig.output_d0,
                         static_cast<int>(orig.in_dtype),
                         static_cast<int>(orig.out_dtype),
                         static_cast<int>(orig.bcast));
            std::exit(2);
        }
    }
    ++g_checks;
}

static void test_strategy_invariants()
{
    struct DtypePair {
        dtype_t in_dt;
        dtype_t out_dt;
    };
    const DtypePair dtypes[] = {
        {DATA_TYPE_INT8, DATA_TYPE_INT8},
        {DATA_TYPE_INT16, DATA_TYPE_INT16},
        {DATA_TYPE_FLOAT, DATA_TYPE_FLOAT},
        {DATA_TYPE_BOOL, DATA_TYPE_BOOL},
        {DATA_TYPE_INT8, DATA_TYPE_BOOL},
        {DATA_TYPE_INT16, DATA_TYPE_BOOL},
        {DATA_TYPE_FLOAT, DATA_TYPE_BOOL},
    };

    const uintptr_t align_offsets[] = {0u, 1u, 3u, 8u};
    const ElemwiseImpl::DualCoreThreshold zero_thr{0, 0, true};

    // --- Strategy A: 1D ---
    struct ShapePair {
        std::vector<int> s0;
        std::vector<int> s1;
        bool commutative;
        int expect_multi;
    };
    const ShapePair cases_1d[] = {
        {{1}, {1}, true, 1},
        {{15}, {15}, true, 1},
        {{16}, {16}, true, 1},
        {{31}, {31}, true, 1},
        {{32}, {32}, true, 2},
        {{33}, {33}, true, 2},
        {{47}, {1}, true, 2},
        {{48}, {48}, true, 2},
        {{1}, {64}, false, 2},
        {{1}, {63}, false, 2},
        {{1}, {64}, true, 2},
        {{257}, {257}, true, 2},
        {{4099}, {1}, false, 2},
    };

    // --- Strategy B: 2D ---
    const ShapePair cases_2d[] = {
        {{2, 8}, {1, 8}, true, 2},
        {{3, 8}, {1, 8}, true, 2}, // Critical s16->bool: t1.output_element = orig + 8B (must keep c_align=1!)
        {{5, 8}, {5, 1}, true, 2},
        {{3, 16}, {1, 16}, true, 2},
        {{3, 24}, {1, 24}, true, 2}, // s16->bool: +24B (8B aligned, not 16B aligned)
        {{2, 19}, {1, 19}, true, 2}, // Odd unaligned row stride
        {{3, 19}, {3, 1}, false, 2},
        {{3, 1}, {3, 19}, false, 2}, // _1N non-commutative
        {{17, 13}, {1, 13}, true, 2},
        {{64, 512}, {1, 512}, true, 2},
        {{3, 4099}, {3, 1}, true, 2},
    };

    // --- Strategy C: 3D & 4D Odometer ---
    const ShapePair cases_nd[] = {
        {{2, 3, 8}, {1, 3, 1}, true, 2},
        {{3, 3, 8}, {1, 3, 1}, true, 2}, // Critical s16->bool 3D: inner_out_bytes = 24B (8B aligned!)
        {{5, 2, 16}, {5, 1, 16}, true, 2},
        {{3, 5, 19}, {1, 5, 1}, true, 2}, // Odd top dim + odd inner stride
        {{8, 3, 13}, {1, 3, 1}, false, 2},
        {{8, 3, 13}, {8, 1, 13}, false, 2},
        {{3, 1, 13}, {1, 5, 13}, false, 2},
        {{2, 3, 5, 8}, {2, 1, 5, 1}, true, 2},
        {{3, 2, 3, 8}, {1, 2, 1, 8}, true, 2},   // 4D s16->bool: inner_out_bytes = 48B
        {{7, 2, 3, 13}, {7, 1, 3, 1}, false, 2}, // 4D odd top dim + odd stride
    };

    auto run_group = [&](const ShapePair *arr, size_t cnt, int expect_outer_mode) {
        for (const auto &dt : dtypes) {
            for (size_t ci = 0; ci < cnt; ++ci) {
                const auto &c = arr[ci];
                const auto out_shape = broadcast_shape(c.s0, c.s1);
                for (uintptr_t off : align_offsets) {
                    TensorBase in0 = make_tensor(c.s0, dt.in_dt, uintptr_t(0x10000000u) + off);
                    TensorBase in1 = make_tensor(c.s1, dt.in_dt, uintptr_t(0x20000000u) + off);
                    TensorBase out = make_tensor(out_shape, dt.out_dt, uintptr_t(0x30000000u) + off);
                    ElemwiseArgs args = {};
                    const bool ok = ElemwiseImpl::fill_default_args(args, &in0, &in1, &out, false, c.commutative);
                    assert(ok);
                    if (expect_outer_mode == 0) {
                        assert(args.outer_dims == 0 && args.rows == 1);
                    } else if (expect_outer_mode == 1) {
                        assert(args.outer_dims == 0 && args.rows > 1);
                    } else {
                        assert(args.outer_dims >= 1);
                    }

                    // SINGLE_CORE never dispatches dual-core.
                    verify_split_invariants(args, RUNTIME_MODE_SINGLE_CORE, zero_thr, 1);
                    // MULTI_CORE splits whenever geometrically possible.
                    verify_split_invariants(args, RUNTIME_MODE_MULTI_CORE, zero_thr, c.expect_multi);
                }
            }
        }
    };

    run_group(cases_1d, sizeof(cases_1d) / sizeof(cases_1d[0]), 0);
    run_group(cases_2d, sizeof(cases_2d) / sizeof(cases_2d[0]), 1);
    run_group(cases_nd, sizeof(cases_nd) / sizeof(cases_nd[0]), 2);

    // Explicit s16->bool aligned parent checks on PIE targets:
    // Ensure {3, 8} 2D and {3, 3, 8} 3D actually start with c_align == 1 and keep c_align == 1 on BOTH halves.
    if (kElemwiseTargetHasPie) {
        TensorBase in0 = make_tensor({3, 8}, DATA_TYPE_INT16, 0x10000000u);
        TensorBase in1 = make_tensor({1, 8}, DATA_TYPE_INT16, 0x20000000u);
        TensorBase out = make_tensor({3, 8}, DATA_TYPE_BOOL, 0x30000000u);
        ElemwiseArgs a = {};
        assert(ElemwiseImpl::fill_default_args(a, &in0, &in1, &out, false, false));
        assert((elemwise_key_from_args(a, true) >> 4) == 1);
        ElemwiseArgs pair[2] = {};
        assert(capture_split(a, pair, RUNTIME_MODE_MULTI_CORE, zero_thr) == 2);
        assert((reinterpret_cast<uintptr_t>(pair[1].output_element) & 15u) == 8u);
        assert((elemwise_key_from_args(pair[0], true) >> 4) == 1);
        assert((elemwise_key_from_args(pair[1], true) >> 4) == 1);
        ++g_checks;

        TensorBase in0_3d = make_tensor({3, 3, 8}, DATA_TYPE_INT16, 0x10000000u);
        TensorBase in1_3d = make_tensor({1, 3, 1}, DATA_TYPE_INT16, 0x20000000u);
        TensorBase out_3d = make_tensor({3, 3, 8}, DATA_TYPE_BOOL, 0x30000000u);
        ElemwiseArgs a3 = {};
        assert(ElemwiseImpl::fill_default_args(a3, &in0_3d, &in1_3d, &out_3d, false, false));
        assert((elemwise_key_from_args(a3, true) >> 4) == 1);
        assert(capture_split(a3, pair, RUNTIME_MODE_MULTI_CORE, zero_thr) == 2);
        assert((reinterpret_cast<uintptr_t>(pair[1].output_element) & 15u) == 8u);
        assert((elemwise_key_from_args(pair[0], true) >> 4) == 1);
        assert((elemwise_key_from_args(pair[1], true) >> 4) == 1);
        ++g_checks;
    }
}

static void test_auto_thresholds()
{
    auto make_1d = [](int d0, dtype_t in_dt, dtype_t out_dt, bool n1) {
        TensorBase in0 = make_tensor({d0}, in_dt, 0x10000000u);
        TensorBase in1 = make_tensor({n1 ? 1 : d0}, in_dt, 0x20000000u);
        TensorBase out = make_tensor({d0}, out_dt, 0x30000000u);
        ElemwiseArgs a = {};
        assert(ElemwiseImpl::fill_default_args(a, &in0, &in1, &out, false, true));
        return a;
    };
    auto make_2d = [](int rows, int d0, dtype_t in_dt, dtype_t out_dt) {
        TensorBase in0 = make_tensor({rows, d0}, in_dt, 0x10000000u);
        TensorBase in1 = make_tensor({1, d0}, in_dt, 0x20000000u);
        TensorBase out = make_tensor({rows, d0}, out_dt, 0x30000000u);
        ElemwiseArgs a = {};
        assert(ElemwiseImpl::fill_default_args(a, &in0, &in1, &out, false, true));
        return a;
    };

    // 1. Default threshold: 1D s8 _NN / _N1, s16 _NN, f32 _NN, s16->bool _NN
#if CONFIG_PIE_V2_BOOST
    constexpr int kAddNN = 32768;
    constexpr int kAddN1 = 65536;
    constexpr int kMulNN = 24576;
    constexpr int kMulN1 = 32768;
    constexpr int kDivN1 = 8192;
#elif CONFIG_PIE_V1_BOOST
    constexpr int kAddNN = 131072;
    constexpr int kAddN1 = 196608;
    constexpr int kMulNN = 49152;
    constexpr int kMulN1 = 65536;
    constexpr int kDivN1 = 16384;
#else
    constexpr int kAddNN = 2048;
    constexpr int kAddN1 = 2048;
    constexpr int kMulNN = 2048;
    constexpr int kMulN1 = 2048;
    constexpr int kDivN1 = 4096;
#endif

    // s8 1D Add _NN
    {
        ElemwiseArgs below = make_1d(kAddNN - 1, DATA_TYPE_INT8, DATA_TYPE_INT8, false);
        ElemwiseArgs at = make_1d(kAddNN, DATA_TYPE_INT8, DATA_TYPE_INT8, false);
        verify_split_invariants(below, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(below), 1);
        verify_split_invariants(at, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(at), 2);
    }
    // s8 1D Add _N1
    {
        ElemwiseArgs below = make_1d(kAddN1 - 1, DATA_TYPE_INT8, DATA_TYPE_INT8, true);
        ElemwiseArgs at = make_1d(kAddN1, DATA_TYPE_INT8, DATA_TYPE_INT8, true);
        verify_split_invariants(below, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(below), 1);
        verify_split_invariants(at, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(at), 2);
    }
    // s16->bool 1D Compare _NN: threshold MUST scale by in_dtype (2B), not out_dtype (1B)!
    {
#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
        const int s16_thresh_elems = kAddNN / 2;
#else
        const int s16_thresh_elems = 2048; // 2048 * sizeof(int16_t) bytes
#endif
        ElemwiseArgs below = make_1d(s16_thresh_elems - 1, DATA_TYPE_INT16, DATA_TYPE_BOOL, false);
        ElemwiseArgs at = make_1d(s16_thresh_elems, DATA_TYPE_INT16, DATA_TYPE_BOOL, false);
        verify_split_invariants(below, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(below), 1);
        verify_split_invariants(at, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(at), 2);
    }
    // f32 1D _NN: 16384B = 4096 floats on all dual-core targets
    {
        ElemwiseArgs below = make_1d(4095, DATA_TYPE_FLOAT, DATA_TYPE_FLOAT, false);
        ElemwiseArgs at = make_1d(4096, DATA_TYPE_FLOAT, DATA_TYPE_FLOAT, false);
        verify_split_invariants(below, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(below), 1);
        verify_split_invariants(at, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(at), 2);
    }

    // 2. 2D PIE row_eq_bytes thresholds (short unaligned rows vs long rows vs aligned rows)
    {
        ElemwiseArgs short_256 = make_2d(256, 19, DATA_TYPE_INT8, DATA_TYPE_INT8);
        ElemwiseArgs short_512 = make_2d(512, 19, DATA_TYPE_INT8, DATA_TYPE_INT8);
        ElemwiseArgs long_6 = make_2d(6, 4003, DATA_TYPE_INT8, DATA_TYPE_INT8);
#if CONFIG_PIE_V2_BOOST
        ElemwiseArgs align_60 = make_2d(60, 512, DATA_TYPE_INT8, DATA_TYPE_INT8);
        ElemwiseArgs align_61 = make_2d(61, 512, DATA_TYPE_INT8, DATA_TYPE_INT8);
        verify_split_invariants(short_256, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(short_256), 2);
        verify_split_invariants(short_512, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(short_512), 2);
        verify_split_invariants(long_6, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(long_6), 1);
        verify_split_invariants(align_60, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(align_60), 1);
        verify_split_invariants(align_61, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(align_61), 2);
#elif CONFIG_PIE_V1_BOOST
        ElemwiseArgs short_896 = make_2d(896, 19, DATA_TYPE_INT8, DATA_TYPE_INT8);
        ElemwiseArgs align_240 = make_2d(240, 512, DATA_TYPE_INT8, DATA_TYPE_INT8);
        ElemwiseArgs align_241 = make_2d(241, 512, DATA_TYPE_INT8, DATA_TYPE_INT8);
        verify_split_invariants(short_256, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(short_256), 1);
        verify_split_invariants(short_512, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(short_512), 1);
        verify_split_invariants(short_896, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(short_896), 2);
        verify_split_invariants(long_6, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(long_6), 1);
        verify_split_invariants(align_240, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(align_240), 1);
        verify_split_invariants(align_241, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(align_241), 2);
#else
        verify_split_invariants(short_256, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(short_256), 2);
        verify_split_invariants(short_512, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(short_512), 2);
        verify_split_invariants(long_6, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(long_6), 2);
#endif
    }

    // 3. Mul / Div / Pow / Mod thresholds
    {
        ElemwiseArgs mul_nn_lo = make_1d(kMulNN - 1, DATA_TYPE_INT8, DATA_TYPE_INT8, false);
        ElemwiseArgs mul_nn_hi = make_1d(kMulNN, DATA_TYPE_INT8, DATA_TYPE_INT8, false);
        verify_split_invariants(mul_nn_lo, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(mul_nn_lo), 1);
        verify_split_invariants(mul_nn_hi, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(mul_nn_hi), 2);

        ElemwiseArgs mul_n1_lo = make_1d(kMulN1 - 1, DATA_TYPE_INT8, DATA_TYPE_INT8, true);
        ElemwiseArgs mul_n1_hi = make_1d(kMulN1, DATA_TYPE_INT8, DATA_TYPE_INT8, true);
        verify_split_invariants(mul_n1_lo, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(mul_n1_lo), 1);
        verify_split_invariants(mul_n1_hi, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(mul_n1_hi), 2);

        ElemwiseArgs div_nn_lo = make_1d(1023, DATA_TYPE_INT8, DATA_TYPE_INT8, false);
        ElemwiseArgs div_nn_hi = make_1d(1024, DATA_TYPE_INT8, DATA_TYPE_INT8, false);
        verify_split_invariants(div_nn_lo, RUNTIME_MODE_AUTO, DivImpl::dual_core_threshold(div_nn_lo), 1);
        verify_split_invariants(div_nn_hi, RUNTIME_MODE_AUTO, DivImpl::dual_core_threshold(div_nn_hi), 2);

        ElemwiseArgs div_n1_lo = make_1d(kDivN1 - 1, DATA_TYPE_INT8, DATA_TYPE_INT8, true);
        ElemwiseArgs div_n1_hi = make_1d(kDivN1, DATA_TYPE_INT8, DATA_TYPE_INT8, true);
        verify_split_invariants(div_n1_lo, RUNTIME_MODE_AUTO, DivImpl::dual_core_threshold(div_n1_lo), 1);
        verify_split_invariants(div_n1_hi, RUNTIME_MODE_AUTO, DivImpl::dual_core_threshold(div_n1_hi), 2);

        // Div _1N with LUT present uses the higher LUT threshold (same as _N1).
        static const int8_t dummy_lut[256] = {};
        ElemwiseArgs div_lut = make_1d(kDivN1 - 1, DATA_TYPE_INT8, DATA_TYPE_INT8, false);
        div_lut.bcast = ElemwiseBcast::_1N;
        div_lut.table = dummy_lut;
        verify_split_invariants(div_lut, RUNTIME_MODE_AUTO, DivImpl::dual_core_threshold(div_lut), 1);
        div_lut = make_1d(kDivN1, DATA_TYPE_INT8, DATA_TYPE_INT8, false);
        div_lut.bcast = ElemwiseBcast::_1N;
        div_lut.table = dummy_lut;
        verify_split_invariants(div_lut, RUNTIME_MODE_AUTO, DivImpl::dual_core_threshold(div_lut), 2);

        ElemwiseArgs pow_lo = make_1d(63, DATA_TYPE_INT8, DATA_TYPE_INT8, false);
        ElemwiseArgs pow_hi = make_1d(64, DATA_TYPE_INT8, DATA_TYPE_INT8, false);
        verify_split_invariants(pow_lo, RUNTIME_MODE_AUTO, PowImpl::dual_core_threshold(pow_lo), 1);
        verify_split_invariants(pow_hi, RUNTIME_MODE_AUTO, PowImpl::dual_core_threshold(pow_hi), 2);

        ElemwiseArgs mod_lo = make_1d(511, DATA_TYPE_INT8, DATA_TYPE_INT8, false);
        ElemwiseArgs mod_hi = make_1d(512, DATA_TYPE_INT8, DATA_TYPE_INT8, false);
        verify_split_invariants(mod_lo, RUNTIME_MODE_AUTO, ModImpl::dual_core_threshold(mod_lo), 1);
        verify_split_invariants(mod_hi, RUNTIME_MODE_AUTO, ModImpl::dual_core_threshold(mod_hi), 2);
    }

    // 4. DL_SCALE / DL_RESCALE (IEEE-754 bit construction) & real production round_and_saturate checks
    for (int e = -149; e <= 127; ++e) {
        const float expected = std::ldexp(1.0f, e);
        assert(tool::float_bits(DL_SCALE(e)) == tool::float_bits(expected));
        assert(tool::float_bits(DL_RESCALE(-e)) == tool::float_bits(expected));
    }
    const float flt_max = std::numeric_limits<float>::max();
    assert(DL_SCALE(-150) == 0.0f);
    assert(DL_SCALE(INT32_MIN) == 0.0f);
    assert(DL_RESCALE(150) == 0.0f);
    assert(DL_RESCALE(INT32_MAX) == 0.0f);
    assert(tool::float_bits(DL_SCALE(128)) == tool::float_bits(flt_max));
    assert(tool::float_bits(DL_SCALE(INT32_MAX)) == tool::float_bits(flt_max));
    assert(tool::float_bits(DL_RESCALE(-128)) == tool::float_bits(flt_max));
    assert(tool::float_bits(DL_RESCALE(INT32_MIN)) == tool::float_bits(flt_max));
    {
        int eval_count = 0;
        auto get_exp = [&]() {
            ++eval_count;
            return -10;
        };
        assert(DL_SCALE(get_exp()) == std::ldexp(1.0f, -10) && eval_count == 1);
        assert(DL_RESCALE(get_exp()) == std::ldexp(1.0f, 10) && eval_count == 2);
    }

    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    assert(tool::round_and_saturate<int8_t>(nan_f) == 0);
    assert(tool::round_and_saturate<int8_t>(inf_f) == 127);
    assert(tool::round_and_saturate<int8_t>(-inf_f) == -128);
    assert(tool::round_and_saturate<int8_t>(1e20f) == 127);
    assert(tool::round_and_saturate<int8_t>(-1e20f) == -128);
    assert(tool::round_and_saturate<int16_t>(nan_f) == 0);
    assert(tool::round_and_saturate<int16_t>(inf_f) == 32767);
    assert(tool::round_and_saturate<int16_t>(-inf_f) == -32768);
    assert(tool::round_and_saturate<int16_t>(1e20f) == 32767);
    assert(tool::round_and_saturate<int16_t>(-1e20f) == -32768);
    g_checks += 20;

    // 5. Poison check (O-29): fill_default_args initializes all scale fields & table cleanly
    {
        TensorBase a = make_tensor({4, 8}, DATA_TYPE_INT8, 0x10000, -3);
        TensorBase b = make_tensor({4, 8}, DATA_TYPE_INT8, 0x20000, -3);
        TensorBase o = make_tensor({4, 8}, DATA_TYPE_INT8, 0x30000, -3);
        ElemwiseArgs poisoned;
        std::memset(&poisoned, 0xFF, sizeof(poisoned));
        assert(ElemwiseImpl::fill_default_args(poisoned, &a, &b, &o, false, true));
        assert(poisoned.input0_scale == 0.0f);
        assert(poisoned.input1_scale == 0.0f);
        assert(poisoned.output_rescale == 0.0f);
        assert(poisoned.table == nullptr);
        g_checks += 5;
    }
}

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
static uint32_t g_rng = 0x12345678u;
static uint32_t next_u32()
{
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static void fill_buffer(std::vector<uint8_t> &buf, dtype_t dt, bool non_zero_divisor = false)
{
    if (dt == DATA_TYPE_INT8) {
        static const int8_t edge[] = {-128, -127, -17, -1, 0, 1, 17, 127};
        for (size_t i = 0; i < buf.size(); ++i) {
            int8_t v = (i < sizeof(edge)) ? edge[i] : static_cast<int8_t>(next_u32() & 0xffu);
            if (non_zero_divisor && v == 0) {
                v = 1;
            }
            buf[i] = static_cast<uint8_t>(v);
        }
    } else if (dt == DATA_TYPE_INT16) {
        static const int16_t edge[] = {-32768, -32767, -257, -1, 0, 1, 257, 32767};
        int16_t *p = reinterpret_cast<int16_t *>(buf.data());
        const size_t n = buf.size() / sizeof(int16_t);
        for (size_t i = 0; i < n; ++i) {
            int16_t v = (i < 8) ? edge[i] : static_cast<int16_t>(next_u32() & 0xffffu);
            if (non_zero_divisor && v == 0) {
                v = 3;
            }
            p[i] = v;
        }
    } else if (dt == DATA_TYPE_FLOAT) {
        float *p = reinterpret_cast<float *>(buf.data());
        const size_t n = buf.size() / sizeof(float);
        for (size_t i = 0; i < n; ++i) {
            float v = (static_cast<int32_t>(next_u32() % 2001u) - 1000) * 0.125f;
            if (non_zero_divisor && std::fabs(v) < 0.25f) {
                v = 1.5f;
            }
            p[i] = v;
        }
    } else {
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = static_cast<uint8_t>(next_u32() & 1u);
        }
    }
}

static elemwise_kernel_fn_t pick_c_kernel(const char *op, dtype_t dt, ElemwiseBcast bcast)
{
    if (std::strcmp(op, "Add") == 0) {
        if (dt == DATA_TYPE_INT8)
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s8_add_n_n : dl_c_s8_add_n_1;
        if (dt == DATA_TYPE_INT16)
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s16_add_n_n : dl_c_s16_add_n_1;
        return (bcast == ElemwiseBcast::_NN) ? dl_c_f32_add_n_n : dl_c_f32_add_n_1;
    }
    if (std::strcmp(op, "Sub") == 0) {
        if (dt == DATA_TYPE_INT8) {
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s8_sub_n_n
                                                 : (bcast == ElemwiseBcast::_N1 ? dl_c_s8_sub_n_1 : dl_c_s8_sub_1_n);
        }
        if (dt == DATA_TYPE_INT16) {
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s16_sub_n_n
                                                 : (bcast == ElemwiseBcast::_N1 ? dl_c_s16_sub_n_1 : dl_c_s16_sub_1_n);
        }
        return (bcast == ElemwiseBcast::_NN) ? dl_c_f32_sub_n_n
                                             : (bcast == ElemwiseBcast::_N1 ? dl_c_f32_sub_n_1 : dl_c_f32_sub_1_n);
    }
    if (std::strcmp(op, "Mul") == 0) {
        if (dt == DATA_TYPE_INT8)
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s8_mul_n_n : dl_c_s8_mul_n_1;
        if (dt == DATA_TYPE_INT16)
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s16_mul_n_n : dl_c_s16_mul_n_1;
        return (bcast == ElemwiseBcast::_NN) ? dl_c_f32_mul_n_n : dl_c_f32_mul_n_1;
    }
    if (std::strcmp(op, "Div") == 0) {
        if (dt == DATA_TYPE_INT8) {
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s8_div_n_n
                                                 : (bcast == ElemwiseBcast::_N1 ? dl_c_s8_div_n_1 : dl_c_s8_div_1_n);
        }
        if (dt == DATA_TYPE_INT16) {
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s16_div_n_n
                                                 : (bcast == ElemwiseBcast::_N1 ? dl_c_s16_div_n_1 : dl_c_s16_div_1_n);
        }
        return (bcast == ElemwiseBcast::_NN) ? dl_c_f32_div_n_n
                                             : (bcast == ElemwiseBcast::_N1 ? dl_c_f32_div_n_1 : dl_c_f32_div_1_n);
    }
    if (std::strcmp(op, "Pow") == 0) {
        if (dt == DATA_TYPE_INT8) {
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s8_pow_n_n
                                                 : (bcast == ElemwiseBcast::_N1 ? dl_c_s8_pow_n_1 : dl_c_s8_pow_1_n);
        }
        if (dt == DATA_TYPE_INT16) {
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s16_pow_n_n
                                                 : (bcast == ElemwiseBcast::_N1 ? dl_c_s16_pow_n_1 : dl_c_s16_pow_1_n);
        }
        return (bcast == ElemwiseBcast::_NN) ? dl_c_f32_pow_n_n
                                             : (bcast == ElemwiseBcast::_N1 ? dl_c_f32_pow_n_1 : dl_c_f32_pow_1_n);
    }
    if (std::strcmp(op, "Mod") == 0) {
        if (dt == DATA_TYPE_INT8) {
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s8_mod_n_n
                                                 : (bcast == ElemwiseBcast::_N1 ? dl_c_s8_mod_n_1 : dl_c_s8_mod_1_n);
        }
        if (dt == DATA_TYPE_INT16) {
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s16_mod_n_n
                                                 : (bcast == ElemwiseBcast::_N1 ? dl_c_s16_mod_n_1 : dl_c_s16_mod_1_n);
        }
        return (bcast == ElemwiseBcast::_NN) ? dl_c_f32_mod_n_n
                                             : (bcast == ElemwiseBcast::_N1 ? dl_c_f32_mod_n_1 : dl_c_f32_mod_1_n);
    }
    if (std::strcmp(op, "Min") == 0) {
        if (dt == DATA_TYPE_INT8)
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s8_min_n_n : dl_c_s8_min_n_1;
        if (dt == DATA_TYPE_INT16)
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s16_min_n_n : dl_c_s16_min_n_1;
        return (bcast == ElemwiseBcast::_NN) ? dl_c_f32_min_n_n : dl_c_f32_min_n_1;
    }
    if (std::strcmp(op, "Max") == 0) {
        if (dt == DATA_TYPE_INT8)
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s8_max_n_n : dl_c_s8_max_n_1;
        if (dt == DATA_TYPE_INT16)
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s16_max_n_n : dl_c_s16_max_n_1;
        return (bcast == ElemwiseBcast::_NN) ? dl_c_f32_max_n_n : dl_c_f32_max_n_1;
    }
    if (std::strcmp(op, "Equal") == 0) {
        if (dt == DATA_TYPE_INT8)
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s8_equal_n_n : dl_c_s8_equal_n_1;
        if (dt == DATA_TYPE_INT16)
            return (bcast == ElemwiseBcast::_NN) ? dl_c_s16_equal_n_n : dl_c_s16_equal_n_1;
        return (bcast == ElemwiseBcast::_NN) ? dl_c_f32_equal_n_n : dl_c_f32_equal_n_1;
    }
    if (std::strcmp(op, "Greater") == 0) {
        if (dt == DATA_TYPE_INT8) {
            return (bcast == ElemwiseBcast::_NN)
                ? dl_c_s8_greater_n_n
                : (bcast == ElemwiseBcast::_N1 ? dl_c_s8_greater_n_1 : dl_c_s8_greater_1_n);
        }
        if (dt == DATA_TYPE_INT16) {
            return (bcast == ElemwiseBcast::_NN)
                ? dl_c_s16_greater_n_n
                : (bcast == ElemwiseBcast::_N1 ? dl_c_s16_greater_n_1 : dl_c_s16_greater_1_n);
        }
        return (bcast == ElemwiseBcast::_NN)
            ? dl_c_f32_greater_n_n
            : (bcast == ElemwiseBcast::_N1 ? dl_c_f32_greater_n_1 : dl_c_f32_greater_1_n);
    }
    if (std::strcmp(op, "GreaterOrEqual") == 0) {
        if (dt == DATA_TYPE_INT8) {
            return (bcast == ElemwiseBcast::_NN)
                ? dl_c_s8_greaterorequal_n_n
                : (bcast == ElemwiseBcast::_N1 ? dl_c_s8_greaterorequal_n_1 : dl_c_s8_greaterorequal_1_n);
        }
        if (dt == DATA_TYPE_INT16) {
            return (bcast == ElemwiseBcast::_NN)
                ? dl_c_s16_greaterorequal_n_n
                : (bcast == ElemwiseBcast::_N1 ? dl_c_s16_greaterorequal_n_1 : dl_c_s16_greaterorequal_1_n);
        }
        return (bcast == ElemwiseBcast::_NN)
            ? dl_c_f32_greaterorequal_n_n
            : (bcast == ElemwiseBcast::_N1 ? dl_c_f32_greaterorequal_n_1 : dl_c_f32_greaterorequal_1_n);
    }
    if (std::strcmp(op, "And") == 0) {
        return (bcast == ElemwiseBcast::_NN) ? dl_c_bool_and_n_n : dl_c_bool_and_n_1;
    }
    if (std::strcmp(op, "Or") == 0) {
        return (bcast == ElemwiseBcast::_NN) ? dl_c_bool_or_n_n : dl_c_bool_or_n_1;
    }
    if (std::strcmp(op, "Xor") == 0) {
        return (bcast == ElemwiseBcast::_NN) ? dl_c_bool_xor_n_n : dl_c_bool_xor_n_1;
    }
    assert(false && "unknown op");
    return nullptr;
}

static void run_c_parity_case(const char *op,
                              dtype_t in_dt,
                              dtype_t out_dt,
                              const std::vector<int> &s0,
                              const std::vector<int> &s1,
                              bool commutative,
                              bool inplace_in0 = false)
{
    const auto out_shape = broadcast_shape(s0, s1);
    const size_t in0_bytes = num_elements(s0) * dtype_sizeof(in_dt);
    const size_t in1_bytes = num_elements(s1) * dtype_sizeof(in_dt);
    const size_t out_bytes = num_elements(out_shape) * dtype_sizeof(out_dt);

    std::vector<uint8_t> b0_orig(in0_bytes);
    std::vector<uint8_t> b1_orig(in1_bytes);
    fill_buffer(b0_orig, in_dt, false);
    fill_buffer(b1_orig, in_dt, std::strcmp(op, "Div") == 0);

    // 1. Single-core reference
    std::vector<uint8_t> ref_in0 = b0_orig;
    std::vector<uint8_t> ref_in1 = b1_orig;
    std::vector<uint8_t> ref_out(out_bytes, 0xA5);

    TensorBase t_in0 = make_tensor(s0, in_dt, reinterpret_cast<uintptr_t>(ref_in0.data()), -5);
    TensorBase t_in1 = make_tensor(s1, in_dt, reinterpret_cast<uintptr_t>(ref_in1.data()), -4);
    TensorBase t_out =
        make_tensor(out_shape, out_dt, reinterpret_cast<uintptr_t>(inplace_in0 ? ref_in0.data() : ref_out.data()), -6);

    ElemwiseArgs orig = {};
    Div div_exec;
    if (std::strcmp(op, "Div") == 0) {
        assert(DivImpl::fill_args(div_exec, orig, &t_in0, &t_in1, &t_out));
    } else {
        assert(ElemwiseImpl::fill_default_args(orig, &t_in0, &t_in1, &t_out, false, commutative));
    }

    elemwise_kernel_fn_t fn = pick_c_kernel(op, in_dt, orig.bcast);
    fn(&orig);
    const std::vector<uint8_t> &ref_result = inplace_in0 ? ref_in0 : ref_out;

    // 2. Dual-core split: run (t0, t1) AND reverse order (t1, t0) to prove zero cross-half hazard!
    for (int order = 0; order < 2; ++order) {
        std::vector<uint8_t> dc_in0 = b0_orig;
        std::vector<uint8_t> dc_in1 = b1_orig;
        std::vector<uint8_t> dc_out(out_bytes, 0x5A);

        TensorBase d_in0 = make_tensor(s0, in_dt, reinterpret_cast<uintptr_t>(dc_in0.data()), -5);
        TensorBase d_in1 = make_tensor(s1, in_dt, reinterpret_cast<uintptr_t>(dc_in1.data()), -4);
        TensorBase d_out = make_tensor(
            out_shape, out_dt, reinterpret_cast<uintptr_t>(inplace_in0 ? dc_in0.data() : dc_out.data()), -6);

        ElemwiseArgs dc_args = {};
        if (std::strcmp(op, "Div") == 0) {
            assert(DivImpl::fill_args(div_exec, dc_args, &d_in0, &d_in1, &d_out));
        } else {
            assert(ElemwiseImpl::fill_default_args(dc_args, &d_in0, &d_in1, &d_out, false, commutative));
        }

        ElemwiseArgs pair[2] = {};
        const int n = capture_split(dc_args, pair, RUNTIME_MODE_MULTI_CORE, {0, 0, true});
        assert(n == 2);
        if (order == 0) {
            fn(&pair[0]);
            fn(&pair[1]);
        } else {
            fn(&pair[1]);
            fn(&pair[0]);
        }

        const std::vector<uint8_t> &dc_result = inplace_in0 ? dc_in0 : dc_out;
        if (dc_result != ref_result) {
            std::fprintf(stderr,
                         "FAIL C parity: op=%s in_dt=%d out_dt=%d order=%d inplace=%d\n",
                         op,
                         static_cast<int>(in_dt),
                         static_cast<int>(out_dt),
                         order,
                         inplace_in0 ? 1 : 0);
            std::exit(3);
        }
        ++g_checks;
    }
}

static void test_c_kernel_parity()
{
    // Strategy A (1D): aligned, unaligned, broadcast _NN/_N1/_1N
    const std::vector<std::pair<std::vector<int>, std::vector<int>>> shapes_1d = {
        {{32}, {32}},
        {{33}, {33}},
        {{97}, {1}},
        {{1}, {97}},
    };
    // Strategy B (2D): even/odd rows, odd stride, s16->bool {3, 8}
    const std::vector<std::pair<std::vector<int>, std::vector<int>>> shapes_2d = {
        {{3, 8}, {1, 8}},
        {{3, 19}, {1, 19}},
        {{5, 13}, {5, 1}},
        {{5, 1}, {5, 13}},
    };
    // Strategy C (3D/4D Odometer): even/odd top dim, odd stride, s16->bool {3, 3, 8}
    const std::vector<std::pair<std::vector<int>, std::vector<int>>> shapes_nd = {
        {{3, 3, 8}, {1, 3, 1}},
        {{3, 5, 19}, {1, 5, 1}},
        {{5, 3, 11}, {5, 1, 11}},
        {{3, 2, 5, 13}, {3, 1, 5, 1}},
    };

    auto run_all = [&](const std::vector<std::pair<std::vector<int>, std::vector<int>>> &shapes) {
        for (const auto &sp : shapes) {
            for (dtype_t dt : {DATA_TYPE_INT8, DATA_TYPE_INT16, DATA_TYPE_FLOAT}) {
                run_c_parity_case("Add", dt, dt, sp.first, sp.second, true);
                run_c_parity_case("Sub", dt, dt, sp.first, sp.second, false);
                run_c_parity_case("Mul", dt, dt, sp.first, sp.second, true);
                run_c_parity_case("Div", dt, dt, sp.first, sp.second, false);
                run_c_parity_case("Pow", dt, dt, sp.first, sp.second, false);
                run_c_parity_case("Mod", dt, dt, sp.first, sp.second, false);
                run_c_parity_case("Min", dt, dt, sp.first, sp.second, true);
                run_c_parity_case("Max", dt, dt, sp.first, sp.second, true);
                run_c_parity_case("Equal", dt, DATA_TYPE_BOOL, sp.first, sp.second, true);
                run_c_parity_case("Greater", dt, DATA_TYPE_BOOL, sp.first, sp.second, false);
                run_c_parity_case("GreaterOrEqual", dt, DATA_TYPE_BOOL, sp.first, sp.second, false);
            }
            run_c_parity_case("And", DATA_TYPE_BOOL, DATA_TYPE_BOOL, sp.first, sp.second, true);
            run_c_parity_case("Or", DATA_TYPE_BOOL, DATA_TYPE_BOOL, sp.first, sp.second, true);
            run_c_parity_case("Xor", DATA_TYPE_BOOL, DATA_TYPE_BOOL, sp.first, sp.second, true);
        }
    };

    run_all(shapes_1d);
    run_all(shapes_2d);
    run_all(shapes_nd);

    // In-place aliasing (output == input0) across Strategy A, B, and C.
    run_c_parity_case("Add", DATA_TYPE_INT8, DATA_TYPE_INT8, {97}, {97}, true, /*inplace_in0=*/true);
    run_c_parity_case("Sub", DATA_TYPE_INT16, DATA_TYPE_INT16, {5, 13}, {5, 1}, false, /*inplace_in0=*/true);
    run_c_parity_case("Mul", DATA_TYPE_INT8, DATA_TYPE_INT8, {3, 5, 19}, {1, 5, 1}, true, /*inplace_in0=*/true);
    run_c_parity_case("Div", DATA_TYPE_INT8, DATA_TYPE_INT8, {3, 2, 5, 13}, {3, 1, 5, 1}, false, /*inplace_in0=*/true);
}

static void test_c_extreme_exponents()
{
    // Exercise Mul with |exp| > 30 and |mul_shift| > 30 / > 127 (including FLT_MAX saturation with zero lane).
    {
        int8_t in0[5] = {-128, -2, 0, 2, 127};
        int8_t in1[5] = {1, 3, 5, -3, 1};
        int8_t out[5] = {};
        struct MulCase {
            int e0, e1, eo;
            int8_t expect[5];
        };
        const MulCase cases[] = {
            {-40, -40, -40, {0, 0, 0, 0, 0}},        // mul_shift = +40
            {20, 20, 0, {-128, -128, 0, -128, 127}}, // mul_shift = -40
            {80, 80, 0, {-128, -128, 0, -128, 127}}, // mul_shift = -160 (FLT_MAX, 0 * FLT_MAX == 0)
            {-80, -80, 0, {0, 0, 0, 0, 0}},          // mul_shift = +160 (underflows to 0.0f)
        };
        for (const auto &c : cases) {
            TensorBase t0 = make_tensor({5}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in0), c.e0);
            TensorBase t1 = make_tensor({5}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in1), c.e1);
            TensorBase to = make_tensor({5}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(out), c.eo);
            ElemwiseArgs args = {};
            assert(ElemwiseImpl::fill_default_args(args, &t0, &t1, &to, false, true));
            dl_c_s8_mul_n_n(&args);
            for (int i = 0; i < 5; ++i) {
                assert(out[i] == c.expect[i]);
            }
            ++g_checks;
        }
    }

    // Exercise Div LUT key non-collision across div_shift = -128 vs +128 (both 0x80 mod 256 if unclipped).
    {
        int8_t in0[3] = {-10, 0, 10};
        int8_t in1[1] = {2};
        int8_t out[3] = {};
        Div div_exec;

        TensorBase t0 = make_tensor({3}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in0), 0);
        TensorBase t1_neg = make_tensor({1}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in1), -128);
        TensorBase to = make_tensor({3}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(out), 0);
        ElemwiseArgs args = {};
        assert(DivImpl::fill_args(div_exec, args, &t0, &t1_neg, &to));
        dl_c_s8_div_n_1(&args);
        assert(out[0] == -128 && out[1] == 0 && out[2] == 127);

        TensorBase t1_pos = make_tensor({1}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in1), 128);
        args = {};
        assert(DivImpl::fill_args(div_exec, args, &t0, &t1_pos, &to));
        dl_c_s8_div_n_1(&args);
        assert(out[0] == 0 && out[1] == 0 && out[2] == 0);

        g_checks += 2;
    }
}

static void test_c_fixed_reference_values()
{
    // Pin C kernel numeric/comparison/logical outputs against independent hand-calculated literals
    // across all 14 physical ops, including Min/Max NaN ordering and And/Or/Xor bitwise convention.
    auto run_s8 = [](elemwise_kernel_fn_t fn,
                     const int8_t a[6],
                     const int8_t b[6],
                     int8_t out[6],
                     int e0,
                     int e1,
                     int eo,
                     bool commutative,
                     bool is_div = false) {
        TensorBase t0 = make_tensor({6}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(a), e0);
        TensorBase t1 = make_tensor({6}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(b), e1);
        TensorBase to = make_tensor({6}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(out), eo);
        ElemwiseArgs args = {};
        Div div_exec;
        if (is_div) {
            assert(DivImpl::fill_args(div_exec, args, &t0, &t1, &to));
        } else {
            assert(ElemwiseImpl::fill_default_args(args, &t0, &t1, &to, false, commutative));
        }
        fn(&args);
    };

    const int8_t a8[6] = {-128, -10, 0, 5, 100, 127};
    const int8_t b8[6] = {-10, -10, 0, -3, 50, 10};
    int8_t out8[6] = {};

    // Add (saturating int8)
    run_s8(dl_c_s8_add_n_n, a8, b8, out8, 0, 0, 0, true);
    const int8_t exp_add[6] = {-128, -20, 0, 2, 127, 127};
    for (int i = 0; i < 6; ++i) assert(out8[i] == exp_add[i]);

    // Sub (saturating int8)
    run_s8(dl_c_s8_sub_n_n, a8, b8, out8, 0, 0, 0, false);
    const int8_t exp_sub[6] = {-118, 0, 0, 8, 50, 117};
    for (int i = 0; i < 6; ++i) assert(out8[i] == exp_sub[i]);

    // Mul (shift=1: exact ties pinned for both HALF_EVEN and HALF_UP)
    const int8_t ma[6] = {-3, -1, 0, 1, 3, 127};
    const int8_t mb[6] = {1, 1, 5, 1, 1, 2};
    run_s8(dl_c_s8_mul_n_n, ma, mb, out8, 0, 0, 1, true);
#if CONFIG_ROUND_HALF_EVEN_ENABLED || DL_HOST_ROUND_HALF_EVEN
    const int8_t exp_mul[6] = {-2, 0, 0, 0, 2, 127};
#else
    const int8_t exp_mul[6] = {-1, 0, 0, 1, 2, 127};
#endif
    for (int i = 0; i < 6; ++i) assert(out8[i] == exp_mul[i]);

    // Div (including div-by-zero clamp and rounding)
    const int8_t da[6] = {-12, -10, 0, 10, 12, 7};
    const int8_t db[6] = {3, 0, 0, 0, 4, -2};
    run_s8(dl_c_s8_div_n_n, da, db, out8, 0, 0, 0, false, /*is_div=*/true);
#if CONFIG_ROUND_HALF_EVEN_ENABLED || DL_HOST_ROUND_HALF_EVEN
    const int8_t exp_div[6] = {-4, -128, 0, 127, 3, -4};
#else
    const int8_t exp_div[6] = {-4, -128, 0, 127, 3, -3};
#endif
    for (int i = 0; i < 6; ++i) assert(out8[i] == exp_div[i]);

    // Pow (int8 exact powers)
    const int8_t pa[6] = {2, 3, -2, -2, 5, 0};
    const int8_t pb[6] = {3, 2, 3, 2, 0, 3};
    run_s8(dl_c_s8_pow_n_n, pa, pb, out8, 0, 0, 0, false);
    const int8_t exp_pow[6] = {8, 9, -8, 4, 1, 0};
    for (int i = 0; i < 6; ++i) assert(out8[i] == exp_pow[i]);

    // Mod (C fmod sign convention + div-by-zero -> 0)
    const int8_t moda[6] = {7, -7, 7, -7, 5, 0};
    const int8_t modb[6] = {4, 4, -4, -4, 0, 3};
    run_s8(dl_c_s8_mod_n_n, moda, modb, out8, 0, 0, 0, false);
    const int8_t exp_mod[6] = {3, -3, 3, -3, 0, 0};
    for (int i = 0; i < 6; ++i) assert(out8[i] == exp_mod[i]);

    // Min / Max (int8)
    run_s8(dl_c_s8_min_n_n, a8, b8, out8, 0, 0, 0, true);
    const int8_t exp_min8[6] = {-128, -10, 0, -3, 50, 10};
    for (int i = 0; i < 6; ++i) assert(out8[i] == exp_min8[i]);

    run_s8(dl_c_s8_max_n_n, a8, b8, out8, 0, 0, 0, true);
    const int8_t exp_max8[6] = {-10, -10, 0, 5, 100, 127};
    for (int i = 0; i < 6; ++i) assert(out8[i] == exp_max8[i]);

    // Min / Max (f32 including std::min / std::max NaN order: first operand wins when comparison is false)
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float fa[4] = {-2.5f, 3.0f, kNan, 1.5f};
    const float fb[4] = {1.0f, -4.0f, 1.5f, kNan};
    float fout[4] = {};
    {
        TensorBase t0 = make_tensor({4}, DATA_TYPE_FLOAT, reinterpret_cast<uintptr_t>(fa), 0);
        TensorBase t1 = make_tensor({4}, DATA_TYPE_FLOAT, reinterpret_cast<uintptr_t>(fb), 0);
        TensorBase to = make_tensor({4}, DATA_TYPE_FLOAT, reinterpret_cast<uintptr_t>(fout), 0);
        ElemwiseArgs args = {};
        assert(ElemwiseImpl::fill_default_args(args, &t0, &t1, &to, false, true));
        dl_c_f32_min_n_n(&args);
        assert(fout[0] == -2.5f && fout[1] == -4.0f && std::isnan(fout[2]) && fout[3] == 1.5f);
        dl_c_f32_max_n_n(&args);
        assert(fout[0] == 1.0f && fout[1] == 3.0f && std::isnan(fout[2]) && fout[3] == 1.5f);
    }

    // Equal / Greater / GreaterOrEqual (int8)
    uint8_t cmp_out[6] = {};
    {
        TensorBase t0 = make_tensor({6}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(a8), 0);
        TensorBase t1 = make_tensor({6}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(b8), 0);
        TensorBase to = make_tensor({6}, DATA_TYPE_BOOL, reinterpret_cast<uintptr_t>(cmp_out), 0);
        ElemwiseArgs args = {};
        assert(ElemwiseImpl::fill_default_args(args, &t0, &t1, &to, false, false));

        dl_c_s8_equal_n_n(&args);
        const uint8_t exp_eq[6] = {0, 1, 1, 0, 0, 0};
        for (int i = 0; i < 6; ++i) assert(cmp_out[i] == exp_eq[i]);

        dl_c_s8_greater_n_n(&args);
        const uint8_t exp_gt[6] = {0, 0, 0, 1, 1, 1};
        for (int i = 0; i < 6; ++i) assert(cmp_out[i] == exp_gt[i]);

        dl_c_s8_greaterorequal_n_n(&args);
        const uint8_t exp_ge[6] = {0, 1, 1, 1, 1, 1};
        for (int i = 0; i < 6; ++i) assert(cmp_out[i] == exp_ge[i]);
    }

    // And / Or / Xor (standard {0,1} truth table + bitwise byte convention on non-0/1 values)
    const uint8_t la[5] = {0, 0, 1, 1, 0x03};
    const uint8_t lb[5] = {0, 1, 0, 1, 0x05};
    uint8_t lo[5] = {};
    {
        TensorBase t0 = make_tensor({5}, DATA_TYPE_BOOL, reinterpret_cast<uintptr_t>(la), 0);
        TensorBase t1 = make_tensor({5}, DATA_TYPE_BOOL, reinterpret_cast<uintptr_t>(lb), 0);
        TensorBase to = make_tensor({5}, DATA_TYPE_BOOL, reinterpret_cast<uintptr_t>(lo), 0);
        ElemwiseArgs args = {};
        assert(ElemwiseImpl::fill_default_args(args, &t0, &t1, &to, false, true));

        dl_c_bool_and_n_n(&args);
        const uint8_t exp_and[5] = {0, 0, 0, 1, 0x01};
        for (int i = 0; i < 5; ++i) assert(lo[i] == exp_and[i]);

        dl_c_bool_or_n_n(&args);
        const uint8_t exp_or[5] = {0, 1, 1, 1, 0x07};
        for (int i = 0; i < 5; ++i) assert(lo[i] == exp_or[i]);

        dl_c_bool_xor_n_n(&args);
        const uint8_t exp_xor[5] = {0, 1, 1, 0, 0x06};
        for (int i = 0; i < 5; ++i) assert(lo[i] == exp_xor[i]);
    }

    g_checks += 16;
}
#endif

static void test_mul_shift_normalization()
{
    Mul mul_op;

    // 1. INT8: [15] dispatches; [16, 33, 100, int64-overflow] zero-fills without dispatching; [-6] kept; [<= -7] -> -7.
    {
        uint8_t buf[32];
        int8_t in0[12] = {-128, -1, 0, 1, 127, 5, -5, 3, -3, 2, -2, 1};
        int8_t in1[12] = {-128, 1, 5, -1, 127, -2, 2, -3, 3, -4, 4, 1};
        constexpr uint8_t kCanary = 0xA5;

        auto run_s8 = [&](int e0,
                          int e1,
                          int eo,
                          std::vector<int> shape,
                          bool inplace,
                          bool expect_zero_fast,
                          int32_t expect_shift) {
            std::memset(buf, kCanary, sizeof(buf));
            int8_t *out_ptr = reinterpret_cast<int8_t *>(buf + 4);
            const size_t n = 12;
            std::memset(out_ptr, 0x5A, n);
            if (inplace) {
                std::memcpy(out_ptr, in0, n);
            }
            TensorBase t0 =
                make_tensor(shape, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(inplace ? out_ptr : in0), e0);
            TensorBase t1 = make_tensor(shape, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(in1), e1);
            TensorBase to = make_tensor(shape, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(out_ptr), eo);

            g_mul_select_calls = 0;
            g_last_mul_args = {};
            mul_op(&t0, &t1, &to, RUNTIME_MODE_MULTI_CORE);

            if (expect_zero_fast) {
                assert(g_mul_select_calls == 0);
                for (size_t i = 0; i < n; ++i) {
                    assert(out_ptr[i] == 0);
                }
            } else {
                assert(g_mul_select_calls == 1);
                assert(g_last_mul_args.mul_shift == expect_shift);
            }
            for (size_t i = 0; i < 4; ++i) {
                assert(buf[i] == kCanary);
            }
            for (size_t i = 4 + n; i < sizeof(buf); ++i) {
                assert(buf[i] == kCanary);
            }
            ++g_checks;
        };

        run_s8(0, 0, 15, {12}, false, false, 15);
        run_s8(0, 0, 16, {12}, false, true, 0);
        run_s8(-20, -20, -7, {3, 4}, false, true, 0);        // shift = +33
        run_s8(-20, -20, -7, {2, 2, 3}, true, true, 0);      // 3D in-place zero fast path
        run_s8(-100, -100, INT32_MAX, {12}, false, true, 0); // int64 positive overflow guard
        run_s8(3, 3, 0, {12}, false, false, -6);
        run_s8(4, 3, 0, {12}, false, false, -7);
        run_s8(40, 40, 0, {12}, false, false, -7);
        run_s8(100, 100, INT32_MIN, {12}, false, false, -7); // int64 negative overflow guard
    }

    // 2. INT16: [31] dispatches; [32, 65] zero-fills without dispatching; [-14] kept; [<= -15] -> -15.
    {
        uint8_t buf[40];
        int16_t in0[6] = {-32768, -1, 0, 1, 32767, 10};
        int16_t in1[6] = {-32768, 1, 5, -1, 32767, -10};
        constexpr uint8_t kCanary = 0x5C;

        auto run_s16 = [&](int e0, int e1, int eo, bool expect_zero_fast, int32_t expect_shift) {
            std::memset(buf, kCanary, sizeof(buf));
            int16_t *out_ptr = reinterpret_cast<int16_t *>(buf + 4);
            std::memset(out_ptr, 0x33, 6 * sizeof(int16_t));
            TensorBase t0 = make_tensor({2, 3}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(in0), e0);
            TensorBase t1 = make_tensor({2, 3}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(in1), e1);
            TensorBase to = make_tensor({2, 3}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(out_ptr), eo);

            g_mul_select_calls = 0;
            g_last_mul_args = {};
            mul_op(&t0, &t1, &to, RUNTIME_MODE_MULTI_CORE);

            if (expect_zero_fast) {
                assert(g_mul_select_calls == 0);
                for (int i = 0; i < 6; ++i) {
                    assert(out_ptr[i] == 0);
                }
            } else {
                assert(g_mul_select_calls == 1);
                assert(g_last_mul_args.mul_shift == expect_shift);
            }
            for (size_t i = 0; i < 4; ++i) {
                assert(buf[i] == kCanary);
            }
            for (size_t i = 4 + 6 * sizeof(int16_t); i < sizeof(buf); ++i) {
                assert(buf[i] == kCanary);
            }
            ++g_checks;
        };

        run_s16(0, 0, 31, false, 31);
        run_s16(0, 0, 32, true, 0);
        run_s16(-35, -35, -5, true, 0); // shift = +65
        run_s16(7, 7, 0, false, -14);
        run_s16(8, 7, 0, false, -15);
        run_s16(40, 40, 0, false, -15);
        run_s16(100, 100, INT32_MIN, false, -15);
    }

    // 3. FLOAT must never trigger quantized zero fast path regardless of exponent fields.
    {
        float in0[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float in1[4] = {2.0f, 3.0f, 4.0f, 5.0f};
        float out[4] = {9.0f, 9.0f, 9.0f, 9.0f};
        TensorBase t0 = make_tensor({4}, DATA_TYPE_FLOAT, reinterpret_cast<uintptr_t>(in0), -50);
        TensorBase t1 = make_tensor({4}, DATA_TYPE_FLOAT, reinterpret_cast<uintptr_t>(in1), -50);
        TensorBase to = make_tensor({4}, DATA_TYPE_FLOAT, reinterpret_cast<uintptr_t>(out), 0);
        g_mul_select_calls = 0;
        mul_op(&t0, &t1, &to, RUNTIME_MODE_SINGLE_CORE);
        assert(g_mul_select_calls == 1);
        assert(out[0] == 9.0f);
        ++g_checks;
    }
}

static void test_psram_and_imbalance_guards()
{
    constexpr uintptr_t kSram0 = 0x10000000u;
    constexpr uintptr_t kSram1 = 0x20000000u;
    constexpr uintptr_t kSramO = 0x30000000u;
    constexpr uintptr_t kPsram0 = 0x48000000u;
    constexpr uintptr_t kPsram1 = 0x48400000u;
    constexpr uintptr_t kPsramO = 0x48800000u;

    auto make_args = [](const std::vector<int> &s0,
                        const std::vector<int> &s1,
                        dtype_t dt,
                        uintptr_t a0,
                        uintptr_t a1,
                        uintptr_t ao) {
        TensorBase in0 = make_tensor(s0, dt, a0);
        TensorBase in1 = make_tensor(s1, dt, a1);
        TensorBase out = make_tensor(broadcast_shape(s0, s1), dt, ao);
        ElemwiseArgs a = {};
        assert(ElemwiseImpl::fill_default_args(a, &in0, &in1, &out, false, true));
        return a;
    };

    // 1. PSRAM Roofline gating across P4 / S3 / ESP32 (well above every SRAM threshold).
    ElemwiseArgs add_1d_s8_psram = make_args({262144}, {262144}, DATA_TYPE_INT8, kPsram0, kPsram1, kPsramO);
    ElemwiseArgs add_2d_s8_psram = make_args({512, 256}, {1, 256}, DATA_TYPE_INT8, kPsram0, kPsram1, kPsramO);
    ElemwiseArgs add_1d_f32_psram = make_args({16384}, {16384}, DATA_TYPE_FLOAT, kPsram0, kPsram1, kPsramO);
    ElemwiseArgs mul_1d_s16_psram = make_args({131072}, {131072}, DATA_TYPE_INT16, kPsram0, kPsram1, kPsramO);
    ElemwiseArgs mul_2d_ch_s8_psram =
        make_args({1, 28, 28, 64}, {1, 1, 1, 64}, DATA_TYPE_INT8, kPsram0, kPsram1, kPsramO);
    ElemwiseArgs mul_1d_f32_psram = make_args({16384}, {16384}, DATA_TYPE_FLOAT, kPsram0, kPsram1, kPsramO);
    ElemwiseArgs div_1d_s8_psram = make_args({16384}, {16384}, DATA_TYPE_INT8, kPsram0, kPsram1, kPsramO);
    ElemwiseArgs pow_1d_f32_psram = make_args({2048}, {2048}, DATA_TYPE_FLOAT, kPsram0, kPsram1, kPsramO);
    ElemwiseArgs mod_1d_s8_psram = make_args({16384}, {16384}, DATA_TYPE_INT8, kPsram0, kPsram1, kPsramO);

#if CONFIG_PIE_V2_BOOST
    // P4: default int & 1D Mul gated in PSRAM; f32, 2D ch-broadcast Mul, and Div/Pow/Mod allowed.
    verify_split_invariants(
        add_1d_s8_psram, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(add_1d_s8_psram), 1);
    verify_split_invariants(
        add_2d_s8_psram, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(add_2d_s8_psram), 1);
    verify_split_invariants(
        add_1d_f32_psram, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(add_1d_f32_psram), 2);
    verify_split_invariants(mul_1d_s16_psram, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(mul_1d_s16_psram), 1);
    verify_split_invariants(mul_2d_ch_s8_psram, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(mul_2d_ch_s8_psram), 2);
    verify_split_invariants(mul_1d_f32_psram, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(mul_1d_f32_psram), 2);
#elif CONFIG_PIE_V1_BOOST
    // S3: all default/Mul (both integer and f32) gated in PSRAM; only Div/Pow/Mod allowed.
    verify_split_invariants(
        add_1d_s8_psram, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(add_1d_s8_psram), 1);
    verify_split_invariants(
        add_2d_s8_psram, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(add_2d_s8_psram), 1);
    verify_split_invariants(
        add_1d_f32_psram, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(add_1d_f32_psram), 1);
    verify_split_invariants(mul_1d_s16_psram, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(mul_1d_s16_psram), 1);
    verify_split_invariants(mul_2d_ch_s8_psram, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(mul_2d_ch_s8_psram), 1);
    verify_split_invariants(mul_1d_f32_psram, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(mul_1d_f32_psram), 1);
#else
    // ESP32 (pure C): compute-bound in PSRAM -> all allowed.
    verify_split_invariants(
        add_1d_s8_psram, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(add_1d_s8_psram), 2);
    verify_split_invariants(
        add_2d_s8_psram, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(add_2d_s8_psram), 2);
    verify_split_invariants(
        add_1d_f32_psram, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(add_1d_f32_psram), 2);
    verify_split_invariants(mul_1d_s16_psram, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(mul_1d_s16_psram), 2);
    verify_split_invariants(mul_2d_ch_s8_psram, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(mul_2d_ch_s8_psram), 2);
    verify_split_invariants(mul_1d_f32_psram, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(mul_1d_f32_psram), 2);
#endif
    // Heavy ops allowed in PSRAM on all dual-core targets.
    verify_split_invariants(div_1d_s8_psram, RUNTIME_MODE_AUTO, DivImpl::dual_core_threshold(div_1d_s8_psram), 2);
    verify_split_invariants(pow_1d_f32_psram, RUNTIME_MODE_AUTO, PowImpl::dual_core_threshold(pow_1d_f32_psram), 2);
    verify_split_invariants(mod_1d_s8_psram, RUNTIME_MODE_AUTO, ModImpl::dual_core_threshold(mod_1d_s8_psram), 2);

    // Explicit RUNTIME_MODE_MULTI_CORE ALWAYS overrides the PSRAM gate.
    verify_split_invariants(
        add_1d_s8_psram, RUNTIME_MODE_MULTI_CORE, ElemwiseImpl::default_dual_core_threshold(add_1d_s8_psram), 2);
    verify_split_invariants(
        mul_1d_s16_psram, RUNTIME_MODE_MULTI_CORE, MulImpl::dual_core_threshold(mul_1d_s16_psram), 2);

    // 2. SRAM activations + tiny broadcast constant in PSRAM must NOT falsely trigger the PSRAM gate.
    ElemwiseArgs sram_act_psram_ch_const =
        make_args({1, 28, 28, 64}, {1, 1, 1, 64}, DATA_TYPE_INT8, kSram0, kPsram1, kSramO);
    verify_split_invariants(
        sram_act_psram_ch_const, RUNTIME_MODE_AUTO, MulImpl::dual_core_threshold(sram_act_psram_ch_const), 2);
    ElemwiseArgs sram_act_psram_scalar = make_args({262144}, {1}, DATA_TYPE_INT8, kSram0, kPsram1, kSramO);
    verify_split_invariants(
        sram_act_psram_scalar, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(sram_act_psram_scalar), 2);

    // 3. Odd-dimension dim == 3 load-imbalance guard (AUTO gates 33%/67%; MULTI_CORE still splits; 2/4/5 allowed).
    ElemwiseArgs sram_2d_r3 = make_args({3, 65536}, {1, 65536}, DATA_TYPE_INT8, kSram0, kSram1, kSramO);
    ElemwiseArgs sram_2d_r2 = make_args({2, 131072}, {1, 131072}, DATA_TYPE_INT8, kSram0, kSram1, kSramO);
    ElemwiseArgs sram_2d_r4 = make_args({4, 65536}, {1, 65536}, DATA_TYPE_INT8, kSram0, kSram1, kSramO);
    ElemwiseArgs sram_2d_r5 = make_args({5, 65536}, {1, 65536}, DATA_TYPE_INT8, kSram0, kSram1, kSramO);
    ElemwiseArgs sram_3d_d3 = make_args({3, 2, 65536}, {1, 2, 1}, DATA_TYPE_INT8, kSram0, kSram1, kSramO);
    ElemwiseArgs sram_3d_d2 = make_args({2, 2, 65536}, {1, 2, 1}, DATA_TYPE_INT8, kSram0, kSram1, kSramO);

    verify_split_invariants(sram_2d_r3, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(sram_2d_r3), 1);
    verify_split_invariants(
        sram_2d_r3, RUNTIME_MODE_MULTI_CORE, ElemwiseImpl::default_dual_core_threshold(sram_2d_r3), 2);
    verify_split_invariants(sram_2d_r2, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(sram_2d_r2), 2);
    verify_split_invariants(sram_2d_r4, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(sram_2d_r4), 2);
    verify_split_invariants(sram_2d_r5, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(sram_2d_r5), 2);
    verify_split_invariants(sram_3d_d3, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(sram_3d_d3), 1);
    verify_split_invariants(
        sram_3d_d3, RUNTIME_MODE_MULTI_CORE, ElemwiseImpl::default_dual_core_threshold(sram_3d_d3), 2);
    verify_split_invariants(sram_3d_d2, RUNTIME_MODE_AUTO, ElemwiseImpl::default_dual_core_threshold(sram_3d_d2), 2);
}

int main()
{
    test_strategy_invariants();
    test_auto_thresholds();
    test_psram_and_imbalance_guards();
    test_mul_shift_normalization();
#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
    test_c_kernel_parity();
    test_c_extreme_exponents();
    test_c_fixed_reference_values();
#endif
    std::printf("OK: %d Elemwise dual-core split & parity checks passed\n", g_checks);
    return 0;
}
