// SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
// SPDX-License-Identifier: MIT

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "dl_base.hpp"
#include "dl_layernorm_kernel.hpp"
#include "dl_lpnorm_kernel.hpp"
#include "dl_rmsnorm_kernel.hpp"
#include "dl_tool.hpp"
#include "esp_log.h"

#include "dl_base_layernorm.hpp"
#include "dl_base_lpnorm.hpp"
#include "dl_base_rmsnorm.hpp"

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
#include "dl_layernorm_c.cpp"
#include "dl_lpnorm_c.cpp"
#include "dl_rmsnorm_c.cpp"
#endif

enum class CapturedKind { None, LayerNorm, RMSNorm, LpNorm };
static CapturedKind g_capture_kind = CapturedKind::None;
static dl::base::LayerNormArgs g_ln_pair[2];
static dl::base::RMSNormArgs g_rms_pair[2];
static dl::base::LpNormArgs g_lp_pair[2];
static int g_dual_core_calls = 0;

namespace dl {
namespace base {
layernorm_fn_t layernorm_select_kernel(const LayerNormArgs &)
{
    return nullptr;
}
rmsnorm_fn_t rmsnorm_select_kernel(const RMSNormArgs &)
{
    return nullptr;
}
lpnorm_fn_t lpnorm_select_kernel(const LpNormArgs &)
{
    return nullptr;
}
void forward_dual_core(dual_core_task_t, void *a0, void *a1)
{
    if (g_capture_kind == CapturedKind::LayerNorm) {
        g_ln_pair[0] = *static_cast<const LayerNormArgs *>(a0);
        g_ln_pair[1] = *static_cast<const LayerNormArgs *>(a1);
    } else if (g_capture_kind == CapturedKind::RMSNorm) {
        g_rms_pair[0] = *static_cast<const RMSNormArgs *>(a0);
        g_rms_pair[1] = *static_cast<const RMSNormArgs *>(a1);
    } else if (g_capture_kind == CapturedKind::LpNorm) {
        g_lp_pair[0] = *static_cast<const LpNormArgs *>(a0);
        g_lp_pair[1] = *static_cast<const LpNormArgs *>(a1);
    } else {
        std::abort();
    }
    ++g_dual_core_calls;
}
} // namespace base
} // namespace dl

#include "dl_base_layernorm.cpp"
#include "dl_base_lpnorm.cpp"
#include "dl_base_rmsnorm.cpp"

using namespace dl;
using namespace dl::base;

// Standard C++ derived accessors to reach protected Impl structs without macro UB.
struct LayerNormAccessor : dl::base::LayerNormalization {
    using dl::base::LayerNormalization::Impl;
};
struct RMSNormAccessor : dl::base::RMSNormalization {
    using dl::base::RMSNormalization::Impl;
};
struct LpNormAccessor : dl::base::LpNormalization {
    using dl::base::LpNormalization::Impl;
};
using LayerNormImpl = LayerNormAccessor::Impl;
using RMSNormImpl = RMSNormAccessor::Impl;
using LpNormImpl = LpNormAccessor::Impl;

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

static int capture_ln(const LayerNormArgs &orig, LayerNormArgs pair[2], runtime_mode_t mode)
{
    g_capture_kind = CapturedKind::LayerNorm;
    g_dual_core_calls = 0;
    LayerNormArgs copy = orig;
    const bool dispatched = LayerNormImpl::try_dispatch_dual_core(&dummy_kernel, copy, mode);
    if (!dispatched) {
        assert(g_dual_core_calls == 0);
        assert(std::memcmp(&copy, &orig, sizeof(orig)) == 0);
        pair[0] = orig;
        return 1;
    }
    assert(g_dual_core_calls == 1);
    pair[0] = g_ln_pair[0];
    pair[1] = g_ln_pair[1];
    return 2;
}

static int capture_rms(const RMSNormArgs &orig, RMSNormArgs pair[2], runtime_mode_t mode)
{
    g_capture_kind = CapturedKind::RMSNorm;
    g_dual_core_calls = 0;
    RMSNormArgs copy = orig;
    const bool dispatched = RMSNormImpl::try_dispatch_dual_core(&dummy_kernel, copy, mode);
    if (!dispatched) {
        assert(g_dual_core_calls == 0);
        assert(std::memcmp(&copy, &orig, sizeof(orig)) == 0);
        pair[0] = orig;
        return 1;
    }
    assert(g_dual_core_calls == 1);
    pair[0] = g_rms_pair[0];
    pair[1] = g_rms_pair[1];
    return 2;
}

static int capture_lp(const LpNormArgs &orig, LpNormArgs pair[2], runtime_mode_t mode)
{
    g_capture_kind = CapturedKind::LpNorm;
    g_dual_core_calls = 0;
    LpNormArgs copy = orig;
    const bool dispatched = LpNormImpl::try_dispatch_dual_core(&dummy_kernel, copy, mode);
    if (!dispatched) {
        assert(g_dual_core_calls == 0);
        assert(std::memcmp(&copy, &orig, sizeof(orig)) == 0);
        pair[0] = orig;
        return 1;
    }
    assert(g_dual_core_calls == 1);
    pair[0] = g_lp_pair[0];
    pair[1] = g_lp_pair[1];
    return 2;
}

static void test_layernorm_fill_and_split()
{
    const dtype_t dtypes[] = {DATA_TYPE_INT8, DATA_TYPE_INT16, DATA_TYPE_FLOAT};

    // 1. 0xFF stack poison check + validation
    for (dtype_t dt : dtypes) {
        for (bool has_scale : {false, true}) {
            for (bool has_bias : {false, true}) {
                LayerNormalization ln(-1, 1e-5f);
                TensorBase in = make_tensor({4, 16}, dt, 0x10000000u, -6);
                TensorBase sc = make_tensor({16}, dt, 0x20000000u, -7);
                TensorBase bi = make_tensor({16}, dt, 0x30000000u, -5);
                TensorBase out = make_tensor({4, 16}, dt, 0x40000000u, -6);
                LayerNormArgs a;
                std::memset(&a, 0xFF, sizeof(a));
                assert(LayerNormImpl::check_args(ln, &in, has_scale ? &sc : nullptr, has_bias ? &bi : nullptr, &out));
                LayerNormImpl::fill_args(ln, a, &in, has_scale ? &sc : nullptr, has_bias ? &bi : nullptr, &out);
                assert(a.dtype == dt);
                assert(a.inner_dim == 16 && a.outer_num == 4);
                assert(std::isfinite(a.inv_n) && std::isfinite(a.inv_n2_is2) && std::isfinite(a.scale_x));
                if (!has_bias) {
                    assert(a.e_b_minus_y == -1024);
                    assert(a.s2_max == 14);
                }
                ++g_checks;
            }
        }
    }

    // All-zero bias with extreme negative exponent (e.g., PyTorch bias=false -> e_b=-23) must
    // disable bias while preserving s2_max for bit-exact s1/s2 selection; non-zero bias stays enabled.
    {
        int8_t x_buf[16] = {};
        int8_t w_buf[16] = {};
        int8_t b_zero[16] = {};
        int8_t b_nz[16] = {};
        b_nz[7] = 1;
        int8_t y_buf[16] = {};
        LayerNormalization ln(-1, 1e-5f);
        TensorBase tx = make_tensor({1, 16}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(x_buf), -5);
        TensorBase tw = make_tensor({16}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(w_buf), -6);
        TensorBase tbz = make_tensor({16}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(b_zero), -23);
        TensorBase tbn = make_tensor({16}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(b_nz), -23);
        TensorBase ty = make_tensor({1, 16}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(y_buf), -5);
        LayerNormArgs a;
        assert(LayerNormImpl::check_args(ln, &tx, &tw, &tbz, &ty));
        LayerNormImpl::fill_args(ln, a, &tx, &tw, &tbz, &ty);
        assert(a.e_b_minus_y == -1024 && a.s2_max == 20);
        assert(LayerNormImpl::check_args(ln, &tx, &tw, &tbn, &ty));
        LayerNormImpl::fill_args(ln, a, &tx, &tw, &tbn, &ty);
        assert(a.e_b_minus_y == -18 && a.s2_max == 20);
        g_checks += 2;
    }

    // Invalid dtype mismatch / out-of-range axis
    {
        LayerNormalization ln(-1, 1e-5f);
        TensorBase in_s8 = make_tensor({4, 16}, DATA_TYPE_INT8, 0x10000000u);
        TensorBase sc_s16 = make_tensor({16}, DATA_TYPE_INT16, 0x20000000u);
        TensorBase out_s8 = make_tensor({4, 16}, DATA_TYPE_INT8, 0x30000000u);
        assert(!LayerNormImpl::check_args(ln, &in_s8, &sc_s16, nullptr, &out_s8));
        assert(!LayerNormImpl::check_args(ln, nullptr, nullptr, nullptr, &out_s8));
        LayerNormalization ln_bad_axis(5, 1e-5f);
        assert(!LayerNormImpl::check_args(ln_bad_axis, &in_s8, nullptr, nullptr, &out_s8));
        // Scale / bias size mismatch must be rejected (prevents OOB weight read)
        TensorBase sc_short = make_tensor({8}, DATA_TYPE_INT8, 0x20000000u);
        TensorBase sc_ok = make_tensor({16}, DATA_TYPE_INT8, 0x20000000u);
        TensorBase bi_short = make_tensor({12}, DATA_TYPE_INT8, 0x21000000u);
        assert(!LayerNormImpl::check_args(ln, &in_s8, &sc_short, nullptr, &out_s8));
        assert(!LayerNormImpl::check_args(ln, &in_s8, &sc_ok, &bi_short, &out_s8));
        assert(!LayerNormImpl::check_args(ln, &in_s8, nullptr, &bi_short, &out_s8));
        // Quantized inner_dim cap (<= 65535 for PIE int32 Pass-1 readout safety); float uncapped.
        TensorBase in_s16_max = make_tensor({1, 65535}, DATA_TYPE_INT16, 0x10000000u);
        TensorBase out_s16_max = make_tensor({1, 65535}, DATA_TYPE_INT16, 0x30000000u);
        TensorBase in_s16_over = make_tensor({1, 65536}, DATA_TYPE_INT16, 0x10000000u);
        TensorBase out_s16_over = make_tensor({1, 65536}, DATA_TYPE_INT16, 0x30000000u);
        TensorBase in_s8_over = make_tensor({1, 65536}, DATA_TYPE_INT8, 0x10000000u);
        TensorBase out_s8_over = make_tensor({1, 65536}, DATA_TYPE_INT8, 0x30000000u);
        TensorBase in_f32_over = make_tensor({1, 65536}, DATA_TYPE_FLOAT, 0x10000000u);
        TensorBase out_f32_over = make_tensor({1, 65536}, DATA_TYPE_FLOAT, 0x30000000u);
        assert(LayerNormImpl::check_args(ln, &in_s16_max, nullptr, nullptr, &out_s16_max));
        assert(!LayerNormImpl::check_args(ln, &in_s16_over, nullptr, nullptr, &out_s16_over));
        assert(!LayerNormImpl::check_args(ln, &in_s8_over, nullptr, nullptr, &out_s8_over));
        assert(LayerNormImpl::check_args(ln, &in_f32_over, nullptr, nullptr, &out_f32_over));
        g_checks += 10;
    }

    // 2. Roofline + IPC dual-core AUTO policy (SRAM, PSRAM, short-row vs long-row, S3 8KB DCache guard)
    constexpr uintptr_t kPsramIn = 0x48000000u;
    constexpr uintptr_t kPsramOut = 0x48100000u;
    {
        LayerNormalization ln(-1, 1e-5f);
        // Tiny 8x96 s8 SRAM: stays single-core on P4/S3 (avoids 2.8x IPC regression); splits on ESP32 pure C.
        {
            TensorBase in = make_tensor({8, 96}, DATA_TYPE_INT8, 0x10000000u);
            TensorBase out = make_tensor({8, 96}, DATA_TYPE_INT8, 0x20000000u);
            LayerNormArgs a, pair[2];
            assert(LayerNormImpl::check_args(ln, &in, nullptr, nullptr, &out));
            LayerNormImpl::fill_args(ln, a, &in, nullptr, nullptr, &out);
            assert(capture_ln(a, pair, RUNTIME_MODE_SINGLE_CORE) == 1);
            assert(capture_ln(a, pair, RUNTIME_MODE_MULTI_CORE) == 2);
            assert(pair[0].outer_num == 4 && pair[1].outer_num == 4);
            const size_t off = static_cast<size_t>(4 * 96) * dtype_sizeof(DATA_TYPE_INT8);
            assert(pair[1].input_element == static_cast<const uint8_t *>(a.input_element) + off);
            assert(pair[1].output_element == static_cast<uint8_t *>(a.output_element) + off);
#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
            assert(capture_ln(a, pair, RUNTIME_MODE_AUTO) == 1);
#else
            assert(capture_ln(a, pair, RUNTIME_MODE_AUTO) == 2);
#endif
            ++g_checks;
        }
        // Short-row 256x32 s8 SRAM: high row-epilogue cost -> splits on all 3 targets.
        {
            TensorBase in = make_tensor({256, 32}, DATA_TYPE_INT8, 0x10000000u);
            TensorBase out = make_tensor({256, 32}, DATA_TYPE_INT8, 0x20000000u);
            LayerNormArgs a, pair[2];
            assert(LayerNormImpl::check_args(ln, &in, nullptr, nullptr, &out));
            LayerNormImpl::fill_args(ln, a, &in, nullptr, nullptr, &out);
            assert(capture_ln(a, pair, RUNTIME_MODE_AUTO) == 2);
            assert(pair[0].outer_num == 128 && pair[1].outer_num == 128);
            ++g_checks;
        }
        // Long-row 128x256 s8 PSRAM: PIE saturates PSRAM bandwidth on P4/S3 -> stays single-core; ESP32 C splits.
        {
            TensorBase in = make_tensor({128, 256}, DATA_TYPE_INT8, kPsramIn);
            TensorBase out = make_tensor({128, 256}, DATA_TYPE_INT8, kPsramOut);
            LayerNormArgs a, pair[2];
            assert(LayerNormImpl::check_args(ln, &in, nullptr, nullptr, &out));
            LayerNormImpl::fill_args(ln, a, &in, nullptr, nullptr, &out);
#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
            assert(capture_ln(a, pair, RUNTIME_MODE_AUTO) == 1);
#else
            assert(capture_ln(a, pair, RUNTIME_MODE_AUTO) == 2);
#endif
            ++g_checks;
        }
        // 2x4096 f32 PSRAM: S3 64 KB shared DCache guard blocks rows > 8 KB; P4 splits (AI=3.63 >= 3.25).
        {
            TensorBase in = make_tensor({2, 4096}, DATA_TYPE_FLOAT, kPsramIn);
            TensorBase out = make_tensor({2, 4096}, DATA_TYPE_FLOAT, kPsramOut);
            LayerNormArgs a, pair[2];
            assert(LayerNormImpl::check_args(ln, &in, nullptr, nullptr, &out));
            LayerNormImpl::fill_args(ln, a, &in, nullptr, nullptr, &out);
#if CONFIG_PIE_V2_BOOST
            assert(capture_ln(a, pair, RUNTIME_MODE_AUTO) == 2);
#else
            assert(capture_ln(a, pair, RUNTIME_MODE_AUTO) == 1);
#endif
            ++g_checks;
        }
        // outer_num == 1 never splits even in MULTI_CORE
        for (dtype_t dt : dtypes) {
            TensorBase in = make_tensor({1, 2048}, dt, 0x10000000u);
            TensorBase out = make_tensor({1, 2048}, dt, 0x20000000u);
            LayerNormArgs a, pair[2];
            assert(LayerNormImpl::check_args(ln, &in, nullptr, nullptr, &out));
            LayerNormImpl::fill_args(ln, a, &in, nullptr, nullptr, &out);
            assert(capture_ln(a, pair, RUNTIME_MODE_MULTI_CORE) == 1);
            ++g_checks;
        }
    }
}

static void test_rmsnorm_fill_and_split()
{
    const dtype_t dtypes[] = {DATA_TYPE_INT8, DATA_TYPE_INT16, DATA_TYPE_FLOAT};

    // 1. 0xFF poison + validation (same-dtype scale and legacy f32 scale for s8/s16)
    for (dtype_t dt : dtypes) {
        RMSNormalization rms(-1, 1e-5f);
        TensorBase in = make_tensor({5, 32}, dt, 0x10000000u, -6);
        TensorBase sc = make_tensor({32}, dt, 0x20000000u, -7);
        TensorBase out = make_tensor({5, 32}, dt, 0x30000000u, -6);
        RMSNormArgs a;
        std::memset(&a, 0xFF, sizeof(a));
        assert(RMSNormImpl::check_args(rms, &in, &sc, &out));
        RMSNormImpl::fill_args(rms, a, &in, &sc, &out);
        assert(a.dtype == dt && a.scale_dtype == dt && a.outer_num == 5 && a.inner_dim == 32);
        assert(std::isfinite(a.inv_n_is2) && std::isfinite(a.scale_x));
        ++g_checks;

        if (dt != DATA_TYPE_FLOAT) {
            TensorBase sc_f32 = make_tensor({32}, DATA_TYPE_FLOAT, 0x20000000u, 0);
            TensorBase out_e = make_tensor({5, 32}, dt, 0x30000000u, -4);
            RMSNormArgs af;
            std::memset(&af, 0xFF, sizeof(af));
            assert(RMSNormImpl::check_args(rms, &in, &sc_f32, &out_e));
            RMSNormImpl::fill_args(rms, af, &in, &sc_f32, &out_e);
            assert(af.dtype == dt && af.scale_dtype == DATA_TYPE_FLOAT);
            assert(af.s_total_base == 0);
            assert(std::fabs(af.scale_x - dl::pow2_f32(-6 - (-4))) < 1e-6f);
            ++g_checks;
        }
    }

    // Invalid dtype combinations must be rejected
    {
        RMSNormalization rms(-1, 1e-5f);
        TensorBase in_s8 = make_tensor({4, 16}, DATA_TYPE_INT8, 0x10000000u);
        TensorBase sc_s16 = make_tensor({16}, DATA_TYPE_INT16, 0x20000000u);
        TensorBase out_s8 = make_tensor({4, 16}, DATA_TYPE_INT8, 0x30000000u);
        TensorBase in_f32 = make_tensor({4, 16}, DATA_TYPE_FLOAT, 0x10000000u);
        TensorBase sc_s8 = make_tensor({16}, DATA_TYPE_INT8, 0x20000000u);
        TensorBase out_f32 = make_tensor({4, 16}, DATA_TYPE_FLOAT, 0x30000000u);
        assert(!RMSNormImpl::check_args(rms, &in_s8, &sc_s16, &out_s8));
        assert(!RMSNormImpl::check_args(rms, &in_f32, &sc_s8, &out_f32));
        assert(!RMSNormImpl::check_args(rms, &in_s8, &sc_s8, &out_f32));
        // Scale size mismatch must be rejected (X-01: prevents OOB scale read)
        TensorBase sc_short = make_tensor({8}, DATA_TYPE_INT8, 0x20000000u);
        TensorBase sc_long = make_tensor({32}, DATA_TYPE_INT8, 0x20000000u);
        assert(!RMSNormImpl::check_args(rms, &in_s8, &sc_short, &out_s8));
        assert(!RMSNormImpl::check_args(rms, &in_s8, &sc_long, &out_s8));
        g_checks += 5;
    }

    // 2. Roofline + IPC dual-core AUTO policy (SRAM, PSRAM, f32w scalar Pass-2 differentiation)
    constexpr uintptr_t kPsramIn = 0x48000000u;
    constexpr uintptr_t kPsramOut = 0x48100000u;
    {
        RMSNormalization rms(-1, 1e-5f);
        // Tiny 2x32 s8 SRAM: stays single-core in AUTO, splits in MULTI_CORE.
        {
            TensorBase in = make_tensor({2, 32}, DATA_TYPE_INT8, 0x10000000u);
            TensorBase sc = make_tensor({32}, DATA_TYPE_INT8, 0x20000000u);
            TensorBase out = make_tensor({2, 32}, DATA_TYPE_INT8, 0x30000000u);
            RMSNormArgs a, pair[2];
            assert(RMSNormImpl::check_args(rms, &in, &sc, &out));
            RMSNormImpl::fill_args(rms, a, &in, &sc, &out);
            assert(capture_rms(a, pair, RUNTIME_MODE_AUTO) == 1);
            assert(capture_rms(a, pair, RUNTIME_MODE_MULTI_CORE) == 2);
            assert(pair[0].outer_num == 1 && pair[1].outer_num == 1);
            const size_t off = static_cast<size_t>(32) * dtype_sizeof(DATA_TYPE_INT8);
            assert(pair[1].input_element == static_cast<const uint8_t *>(a.input_element) + off);
            assert(pair[1].output_element == static_cast<uint8_t *>(a.output_element) + off);
            ++g_checks;
        }
        // 32x128 s16_f32w SRAM: scalar FPU Pass-2 is compute-heavy -> splits on all 3 targets (fixes P4 miss).
        {
            TensorBase in = make_tensor({32, 128}, DATA_TYPE_INT16, 0x10000000u);
            TensorBase sc = make_tensor({128}, DATA_TYPE_FLOAT, 0x20000000u);
            TensorBase out = make_tensor({32, 128}, DATA_TYPE_INT16, 0x30000000u);
            RMSNormArgs a, pair[2];
            assert(RMSNormImpl::check_args(rms, &in, &sc, &out));
            RMSNormImpl::fill_args(rms, a, &in, &sc, &out);
            assert(capture_rms(a, pair, RUNTIME_MODE_SINGLE_CORE) == 1);
            assert(capture_rms(a, pair, RUNTIME_MODE_AUTO) == 2);
            ++g_checks;
        }
        // 128x256 s8 PSRAM: PIE saturates PSRAM on P4/S3 -> stays single-core; ESP32 pure C splits.
        {
            TensorBase in = make_tensor({128, 256}, DATA_TYPE_INT8, kPsramIn);
            TensorBase sc = make_tensor({256}, DATA_TYPE_INT8, 0x20000000u);
            TensorBase out = make_tensor({128, 256}, DATA_TYPE_INT8, kPsramOut);
            RMSNormArgs a, pair[2];
            assert(RMSNormImpl::check_args(rms, &in, &sc, &out));
            RMSNormImpl::fill_args(rms, a, &in, &sc, &out);
#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
            assert(capture_rms(a, pair, RUNTIME_MODE_AUTO) == 1);
#else
            assert(capture_rms(a, pair, RUNTIME_MODE_AUTO) == 2);
#endif
            ++g_checks;
        }
        // 256x32 s8 PSRAM: short-row epilogue raises AI -> S3/ESP32 split (1.43x on S3!).
        {
            TensorBase in = make_tensor({256, 32}, DATA_TYPE_INT8, kPsramIn);
            TensorBase sc = make_tensor({32}, DATA_TYPE_INT8, 0x20000000u);
            TensorBase out = make_tensor({256, 32}, DATA_TYPE_INT8, kPsramOut);
            RMSNormArgs a, pair[2];
            assert(RMSNormImpl::check_args(rms, &in, &sc, &out));
            RMSNormImpl::fill_args(rms, a, &in, &sc, &out);
#if CONFIG_PIE_V2_BOOST
            assert(capture_rms(a, pair, RUNTIME_MODE_AUTO) == 1);
#else
            assert(capture_rms(a, pair, RUNTIME_MODE_AUTO) == 2);
#endif
            ++g_checks;
        }
    }
}

static void test_lpnorm_fill_and_split()
{
    const dtype_t dtypes[] = {DATA_TYPE_INT8, DATA_TYPE_INT16, DATA_TYPE_FLOAT};

    // 1. 0xFF poison + validation
    for (dtype_t dt : dtypes) {
        for (int p : {1, 2}) {
            LpNormalization lp(1, p);
            TensorBase in = make_tensor({3, 8, 16}, dt, 0x10000000u, -6);
            TensorBase out = make_tensor({3, 8, 16}, dt, 0x20000000u, -7);
            LpNormArgs a;
            std::memset(&a, 0xFF, sizeof(a));
            assert(LpNormImpl::check_args(lp, &in, &out));
            LpNormImpl::fill_args(lp, a, &in, &out);
            assert(a.dtype == dt && a.p == p);
            assert(a.outer_num == 3 && a.reduce_len == 8 && a.inner_stride == 16);
            assert(a.row_stride_bytes == 16 * static_cast<int>(dtype_sizeof(dt)));
            assert(a.outer_stride_bytes == 8 * a.row_stride_bytes);
            assert(std::isfinite(a.out_scale));
            ++g_checks;
        }
    }

    // Invalid inputs rejected by check_args
    {
        LpNormalization lp(1, 2);
        TensorBase in_s8 = make_tensor({3, 8, 16}, DATA_TYPE_INT8, 0x10000000u);
        TensorBase out_s16 = make_tensor({3, 8, 16}, DATA_TYPE_INT16, 0x20000000u);
        TensorBase out_s8 = make_tensor({3, 8, 16}, DATA_TYPE_INT8, 0x20000000u);
        assert(!LpNormImpl::check_args(lp, nullptr, &out_s8));
        assert(!LpNormImpl::check_args(lp, &in_s8, nullptr));
        assert(!LpNormImpl::check_args(lp, &in_s8, &out_s16));
        LpNormalization lp_bad_axis(5, 2);
        assert(!LpNormImpl::check_args(lp_bad_axis, &in_s8, &out_s8));
        LpNormalization lp_bad_p(1, 3);
        assert(!LpNormImpl::check_args(lp_bad_p, &in_s8, &out_s8));
        g_checks += 5;
    }

    // 2. Outer split vs inner_stride split vs un-splittable
    for (dtype_t dt : dtypes) {
        const int eb = static_cast<int>(dtype_sizeof(dt));
        const int lanes = 16 / eb;

        // Outer split preferred when outer_num >= 2
        {
            LpNormalization lp(1, 2);
            TensorBase in = make_tensor({5, 8, 16}, dt, 0x10000000u);
            TensorBase out = make_tensor({5, 8, 16}, dt, 0x20000000u);
            LpNormArgs a, pair[2];
            assert(LpNormImpl::check_args(lp, &in, &out));
            LpNormImpl::fill_args(lp, a, &in, &out);
            assert(capture_lp(a, pair, RUNTIME_MODE_MULTI_CORE) == 2);
            assert(pair[0].outer_num == 2 && pair[1].outer_num == 3);
            assert(pair[0].inner_stride == 16 && pair[1].inner_stride == 16);
            assert(pair[1].input_element == static_cast<const uint8_t *>(a.input_element) + 2 * a.outer_stride_bytes);
            assert(pair[1].output_element == static_cast<uint8_t *>(a.output_element) + 2 * a.outer_stride_bytes);
            ++g_checks;
        }

        // Inner split when outer_num == 1 and inner_stride >= 2 * lanes
        {
            LpNormalization lp(0, 2);
            const int inner = 2 * lanes + 3;
            TensorBase in = make_tensor({8, inner}, dt, 0x10000000u);
            TensorBase out = make_tensor({8, inner}, dt, 0x20000000u);
            LpNormArgs a, pair[2];
            assert(LpNormImpl::check_args(lp, &in, &out));
            LpNormImpl::fill_args(lp, a, &in, &out);
            assert(capture_lp(a, pair, RUNTIME_MODE_MULTI_CORE) == 2);
            assert(pair[0].outer_num == 1 && pair[1].outer_num == 1);
            assert((pair[0].inner_stride % lanes) == 0);
            assert(pair[0].inner_stride >= lanes && pair[1].inner_stride >= lanes);
            assert(pair[0].inner_stride + pair[1].inner_stride == inner);
            assert(pair[0].row_stride_bytes == a.row_stride_bytes && pair[1].row_stride_bytes == a.row_stride_bytes);
            assert(pair[1].input_element == static_cast<const uint8_t *>(a.input_element) + pair[0].inner_stride * eb);
            assert(pair[1].output_element == static_cast<uint8_t *>(a.output_element) + pair[0].inner_stride * eb);
            ++g_checks;
        }

        // Too narrow inner_stride with outer_num == 1 cannot split
        {
            LpNormalization lp(0, 2);
            const int inner = 2 * lanes - 1;
            TensorBase in = make_tensor({8, inner}, dt, 0x10000000u);
            TensorBase out = make_tensor({8, inner}, dt, 0x20000000u);
            LpNormArgs a, pair[2];
            assert(LpNormImpl::check_args(lp, &in, &out));
            LpNormImpl::fill_args(lp, a, &in, &out);
            assert(capture_lp(a, pair, RUNTIME_MODE_MULTI_CORE) == 1);
            ++g_checks;
        }
    }

    // 3. Odd outer_num=3 with wide inner_stride=128 upgrades to 1:1 inner split (avoids 1:2 imbalance).
    {
        LpNormalization lp(1, 2);
        TensorBase in = make_tensor({3, 64, 128}, DATA_TYPE_INT8, 0x10000000u);
        TensorBase out = make_tensor({3, 64, 128}, DATA_TYPE_INT8, 0x20000000u);
        LpNormArgs a, pair[2];
        assert(LpNormImpl::check_args(lp, &in, &out));
        LpNormImpl::fill_args(lp, a, &in, &out);
        assert(capture_lp(a, pair, RUNTIME_MODE_MULTI_CORE) == 2);
        assert(pair[0].outer_num == 3 && pair[1].outer_num == 3);
        assert(pair[0].inner_stride == 64 && pair[1].inner_stride == 64);
        ++g_checks;
    }

    // 4. ESP32 PSRAM InnerKeep cache-thrash guard & S3 unaligned SRAM split.
    {
        LpNormalization lp(1, 1);
        TensorBase in_ps = make_tensor({1, 128, 256}, DATA_TYPE_INT8, 0x48000000u);
        TensorBase out_ps = make_tensor({1, 128, 256}, DATA_TYPE_INT8, 0x48100000u);
        LpNormArgs a, pair[2];
        assert(LpNormImpl::check_args(lp, &in_ps, &out_ps));
        LpNormImpl::fill_args(lp, a, &in_ps, &out_ps);
        // Blocked in AUTO on all 3 targets (P4/S3 by Roofline AI, ESP32 by 32 KB shared-cache guard).
        assert(capture_lp(a, pair, RUNTIME_MODE_AUTO) == 1);
        ++g_checks;

        // Unaligned 1x64x33 s8 SRAM InnerKeep: P4 PIE is fast (32us, stays 1-core); S3/ESP32 split (1.23x/1.35x).
        TensorBase in_un = make_tensor({1, 64, 33}, DATA_TYPE_INT8, 0x10000000u);
        TensorBase out_un = make_tensor({1, 64, 33}, DATA_TYPE_INT8, 0x20000000u);
        assert(LpNormImpl::check_args(lp, &in_un, &out_un));
        LpNormImpl::fill_args(lp, a, &in_un, &out_un);
#if CONFIG_PIE_V2_BOOST
        assert(capture_lp(a, pair, RUNTIME_MODE_AUTO) == 1);
#else
        assert(capture_lp(a, pair, RUNTIME_MODE_AUTO) == 2);
#endif
        ++g_checks;
    }
}

#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
static uint32_t g_rng = 0x87654321u;
static uint32_t next_u32()
{
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static void fill_buf(std::vector<uint8_t> &buf, dtype_t dt)
{
    if (dt == DATA_TYPE_INT8) {
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(next_u32() % 201u) - 100));
        }
    } else if (dt == DATA_TYPE_INT16) {
        auto *p = reinterpret_cast<int16_t *>(buf.data());
        for (size_t i = 0; i < buf.size() / 2; ++i) {
            p[i] = static_cast<int16_t>(static_cast<int>(next_u32() % 2001u) - 1000);
        }
    } else {
        auto *p = reinterpret_cast<float *>(buf.data());
        for (size_t i = 0; i < buf.size() / 4; ++i) {
            p[i] = static_cast<float>(static_cast<int>(next_u32() % 201u) - 100) * 0.0625f;
        }
    }
}

static void test_c_norm_parity_and_safety()
{
    const dtype_t dtypes[] = {DATA_TYPE_INT8, DATA_TYPE_INT16, DATA_TYPE_FLOAT};

    // 1. LayerNorm single-core vs dual-core (normal + reverse order + in-place)
    for (dtype_t dt : dtypes) {
        for (bool has_bias : {false, true}) {
            for (bool inplace : {false, true}) {
                const std::vector<int> shape = {5, 37};
                const size_t nbytes = num_elements(shape) * dtype_sizeof(dt);
                const size_t wbytes = 37 * dtype_sizeof(dt);
                std::vector<uint8_t> x_orig(nbytes), w_buf(wbytes), b_buf(wbytes);
                fill_buf(x_orig, dt);
                fill_buf(w_buf, dt);
                fill_buf(b_buf, dt);

                layernorm_fn_t fn = (dt == DATA_TYPE_INT8)
                    ? dl_c_s8_layernorm
                    : ((dt == DATA_TYPE_INT16) ? dl_c_s16_layernorm : dl_c_f32_layernorm);
                LayerNormalization ln(-1, 1e-5f);

                std::vector<uint8_t> ref_x = x_orig;
                std::vector<uint8_t> ref_y(nbytes, 0xA5);
                TensorBase t_x = make_tensor(shape, dt, reinterpret_cast<uintptr_t>(ref_x.data()), -5);
                TensorBase t_w = make_tensor({37}, dt, reinterpret_cast<uintptr_t>(w_buf.data()), -6);
                TensorBase t_b = make_tensor({37}, dt, reinterpret_cast<uintptr_t>(b_buf.data()), -4);
                TensorBase t_y =
                    make_tensor(shape, dt, reinterpret_cast<uintptr_t>(inplace ? ref_x.data() : ref_y.data()), -5);
                LayerNormArgs a;
                assert(LayerNormImpl::check_args(ln, &t_x, &t_w, has_bias ? &t_b : nullptr, &t_y));
                LayerNormImpl::fill_args(ln, a, &t_x, &t_w, has_bias ? &t_b : nullptr, &t_y);
                fn(&a);
                const auto &ref_res = inplace ? ref_x : ref_y;

                for (int order = 0; order < 2; ++order) {
                    std::vector<uint8_t> dc_x = x_orig;
                    std::vector<uint8_t> dc_y(nbytes, 0x5A);
                    TensorBase dx = make_tensor(shape, dt, reinterpret_cast<uintptr_t>(dc_x.data()), -5);
                    TensorBase dy =
                        make_tensor(shape, dt, reinterpret_cast<uintptr_t>(inplace ? dc_x.data() : dc_y.data()), -5);
                    LayerNormArgs da, pair[2];
                    assert(LayerNormImpl::check_args(ln, &dx, &t_w, has_bias ? &t_b : nullptr, &dy));
                    LayerNormImpl::fill_args(ln, da, &dx, &t_w, has_bias ? &t_b : nullptr, &dy);
                    assert(capture_ln(da, pair, RUNTIME_MODE_MULTI_CORE) == 2);
                    if (order == 0) {
                        fn(&pair[0]);
                        fn(&pair[1]);
                    } else {
                        fn(&pair[1]);
                        fn(&pair[0]);
                    }
                    assert((inplace ? dc_x : dc_y) == ref_res);
                    ++g_checks;
                }
            }
        }
    }

    // 2. RMSNorm single-core vs dual-core (normal + reverse + in-place)
    for (dtype_t dt : dtypes) {
        for (bool inplace : {false, true}) {
            const std::vector<int> shape = {5, 37};
            const size_t nbytes = num_elements(shape) * dtype_sizeof(dt);
            const size_t wbytes = 37 * dtype_sizeof(dt);
            std::vector<uint8_t> x_orig(nbytes), w_buf(wbytes);
            fill_buf(x_orig, dt);
            fill_buf(w_buf, dt);

            rmsnorm_fn_t fn = (dt == DATA_TYPE_INT8) ? dl_c_s8_rmsnorm
                                                     : ((dt == DATA_TYPE_INT16) ? dl_c_s16_rmsnorm : dl_c_f32_rmsnorm);
            RMSNormalization rms(-1, 1e-5f);

            std::vector<uint8_t> ref_x = x_orig;
            std::vector<uint8_t> ref_y(nbytes, 0xA5);
            TensorBase t_x = make_tensor(shape, dt, reinterpret_cast<uintptr_t>(ref_x.data()), -5);
            TensorBase t_w = make_tensor({37}, dt, reinterpret_cast<uintptr_t>(w_buf.data()), -6);
            TensorBase t_y =
                make_tensor(shape, dt, reinterpret_cast<uintptr_t>(inplace ? ref_x.data() : ref_y.data()), -5);
            RMSNormArgs a;
            assert(RMSNormImpl::check_args(rms, &t_x, &t_w, &t_y));
            RMSNormImpl::fill_args(rms, a, &t_x, &t_w, &t_y);
            fn(&a);
            const auto &ref_res = inplace ? ref_x : ref_y;

            for (int order = 0; order < 2; ++order) {
                std::vector<uint8_t> dc_x = x_orig;
                std::vector<uint8_t> dc_y(nbytes, 0x5A);
                TensorBase dx = make_tensor(shape, dt, reinterpret_cast<uintptr_t>(dc_x.data()), -5);
                TensorBase dy =
                    make_tensor(shape, dt, reinterpret_cast<uintptr_t>(inplace ? dc_x.data() : dc_y.data()), -5);
                RMSNormArgs da, pair[2];
                assert(RMSNormImpl::check_args(rms, &dx, &t_w, &dy));
                RMSNormImpl::fill_args(rms, da, &dx, &t_w, &dy);
                assert(capture_rms(da, pair, RUNTIME_MODE_MULTI_CORE) == 2);
                if (order == 0) {
                    fn(&pair[0]);
                    fn(&pair[1]);
                } else {
                    fn(&pair[1]);
                    fn(&pair[0]);
                }
                assert((inplace ? dc_x : dc_y) == ref_res);
                ++g_checks;
            }
        }
    }

    // 2b. RMSNorm legacy f32-scale single-core vs dual-core + exact math check (s8 & s16)
    for (dtype_t dt : {DATA_TYPE_INT8, DATA_TYPE_INT16}) {
        for (bool inplace : {false, true}) {
            const std::vector<int> shape = {5, 37};
            const size_t nbytes = num_elements(shape) * dtype_sizeof(dt);
            const size_t wbytes = 37 * sizeof(float);
            std::vector<uint8_t> x_orig(nbytes), w_buf(wbytes);
            fill_buf(x_orig, dt);
            fill_buf(w_buf, DATA_TYPE_FLOAT);

            rmsnorm_fn_t fn = (dt == DATA_TYPE_INT8) ? dl_c_s8_rmsnorm_f32w : dl_c_s16_rmsnorm_f32w;
            RMSNormalization rms(-1, 1e-5f);

            std::vector<uint8_t> ref_x = x_orig;
            std::vector<uint8_t> ref_y(nbytes, 0xA5);
            TensorBase t_x = make_tensor(shape, dt, reinterpret_cast<uintptr_t>(ref_x.data()), -5);
            TensorBase t_w = make_tensor({37}, DATA_TYPE_FLOAT, reinterpret_cast<uintptr_t>(w_buf.data()), 0);
            TensorBase t_y =
                make_tensor(shape, dt, reinterpret_cast<uintptr_t>(inplace ? ref_x.data() : ref_y.data()), -4);
            RMSNormArgs a;
            assert(RMSNormImpl::check_args(rms, &t_x, &t_w, &t_y));
            RMSNormImpl::fill_args(rms, a, &t_x, &t_w, &t_y);
            fn(&a);
            const auto &ref_res = inplace ? ref_x : ref_y;

            // Verify against direct legacy formula: sat(round(x_q * (2^(e_x-e_y)/rms) * w_f))
            const float *wf = reinterpret_cast<const float *>(w_buf.data());
            const float sx = dl::pow2_f32(-5);
            const float sf = dl::pow2_f32(-5 - (-4));
            for (int r = 0; r < 5; ++r) {
                double sum_sq = 0.0;
                for (int j = 0; j < 37; ++j) {
                    const double v = (dt == DATA_TYPE_INT8)
                        ? static_cast<double>(reinterpret_cast<const int8_t *>(x_orig.data())[r * 37 + j])
                        : static_cast<double>(reinterpret_cast<const int16_t *>(x_orig.data())[r * 37 + j]);
                    sum_sq += v * v;
                }
                const float rms_gain = sf / std::sqrt(static_cast<float>(sum_sq) * (sx * sx / 37.0f) + 1e-5f);
                for (int j = 0; j < 37; ++j) {
                    if (dt == DATA_TYPE_INT8) {
                        const float xq =
                            static_cast<float>(reinterpret_cast<const int8_t *>(x_orig.data())[r * 37 + j]);
                        const int8_t exp_v = tool::round_and_saturate<int8_t>((xq * rms_gain) * wf[j]);
                        assert(reinterpret_cast<const int8_t *>(ref_res.data())[r * 37 + j] == exp_v);
                    } else {
                        const float xq =
                            static_cast<float>(reinterpret_cast<const int16_t *>(x_orig.data())[r * 37 + j]);
                        const int16_t exp_v = tool::round_and_saturate<int16_t>((xq * rms_gain) * wf[j]);
                        assert(reinterpret_cast<const int16_t *>(ref_res.data())[r * 37 + j] == exp_v);
                    }
                }
            }

            for (int order = 0; order < 2; ++order) {
                std::vector<uint8_t> dc_x = x_orig;
                std::vector<uint8_t> dc_y(nbytes, 0x5A);
                TensorBase dx = make_tensor(shape, dt, reinterpret_cast<uintptr_t>(dc_x.data()), -5);
                TensorBase dy =
                    make_tensor(shape, dt, reinterpret_cast<uintptr_t>(inplace ? dc_x.data() : dc_y.data()), -4);
                RMSNormArgs da, pair[2];
                assert(RMSNormImpl::check_args(rms, &dx, &t_w, &dy));
                RMSNormImpl::fill_args(rms, da, &dx, &t_w, &dy);
                assert(capture_rms(da, pair, RUNTIME_MODE_MULTI_CORE) == 2);
                if (order == 0) {
                    fn(&pair[0]);
                    fn(&pair[1]);
                } else {
                    fn(&pair[1]);
                    fn(&pair[0]);
                }
                assert((inplace ? dc_x : dc_y) == ref_res);
                ++g_checks;
            }
        }
    }

    // 3. LpNorm single-core vs dual-core (IR outer split, IK outer split, IK inner split) x p={1,2}
    const struct {
        std::vector<int> shape;
        int axis;
    } lp_shapes[] = {
        {{5, 29}, -1},   // IR, outer split
        {{5, 7, 19}, 1}, // IK, outer split
        {{7, 37}, 0},    // IK, inner_stride split (outer_num == 1)
    };
    for (dtype_t dt : dtypes) {
        for (int p : {1, 2}) {
            for (const auto &sc : lp_shapes) {
                const size_t nbytes = num_elements(sc.shape) * dtype_sizeof(dt);
                std::vector<uint8_t> x_buf(nbytes);
                fill_buf(x_buf, dt);

                LpNormalization lp(sc.axis, p);
                std::vector<uint8_t> ref_y(nbytes, 0xA5);
                TensorBase t_x = make_tensor(sc.shape, dt, reinterpret_cast<uintptr_t>(x_buf.data()), -5);
                TensorBase t_y = make_tensor(sc.shape, dt, reinterpret_cast<uintptr_t>(ref_y.data()), -7);
                LpNormArgs a;
                assert(LpNormImpl::check_args(lp, &t_x, &t_y));
                LpNormImpl::fill_args(lp, a, &t_x, &t_y);
                // Zero out the entire first reduction slice to exercise the zero-norm path.
                const size_t elem_sz = dtype_sizeof(dt);
                for (int r = 0; r < a.reduce_len; ++r) {
                    std::memset(x_buf.data() + static_cast<size_t>(r) * a.inner_stride * elem_sz, 0, elem_sz);
                }
                const bool ik = (a.inner_stride > 1);
                lpnorm_fn_t fn = nullptr;
                if (dt == DATA_TYPE_INT8) {
                    fn = ik ? (p == 1 ? dl_c_s8_lpnorm_ik_l1 : dl_c_s8_lpnorm_ik_l2)
                            : (p == 1 ? dl_c_s8_lpnorm_ir_l1 : dl_c_s8_lpnorm_ir_l2);
                } else if (dt == DATA_TYPE_INT16) {
                    fn = ik ? (p == 1 ? dl_c_s16_lpnorm_ik_l1 : dl_c_s16_lpnorm_ik_l2)
                            : (p == 1 ? dl_c_s16_lpnorm_ir_l1 : dl_c_s16_lpnorm_ir_l2);
                } else {
                    fn = ik ? (p == 1 ? dl_c_f32_lpnorm_ik_l1 : dl_c_f32_lpnorm_ik_l2)
                            : (p == 1 ? dl_c_f32_lpnorm_ir_l1 : dl_c_f32_lpnorm_ir_l2);
                }
                fn(&a);
                for (int r = 0; r < a.reduce_len; ++r) {
                    for (size_t b = 0; b < elem_sz; ++b) {
                        assert(ref_y[static_cast<size_t>(r) * a.inner_stride * elem_sz + b] == 0);
                    }
                }

                for (int order = 0; order < 2; ++order) {
                    std::vector<uint8_t> dc_y(nbytes, 0x5A);
                    TensorBase dy = make_tensor(sc.shape, dt, reinterpret_cast<uintptr_t>(dc_y.data()), -7);
                    LpNormArgs da, pair[2];
                    assert(LpNormImpl::check_args(lp, &t_x, &dy));
                    LpNormImpl::fill_args(lp, da, &t_x, &dy);
                    assert(capture_lp(da, pair, RUNTIME_MODE_MULTI_CORE) == 2);
                    if (order == 0) {
                        fn(&pair[0]);
                        fn(&pair[1]);
                    } else {
                        fn(&pair[1]);
                        fn(&pair[0]);
                    }
                    assert(dc_y == ref_y);
                    ++g_checks;
                }
            }
        }
    }

    // 4. Extreme exponent & decompose_lpnorm_scale NaN/+Inf/-0 safety checks under UBSan.
    {
        int16_t m = -1;
        int sh = -1;
        decompose_lpnorm_scale(0.0f, m, sh);
        assert(m == 0 && sh == 0);
        decompose_lpnorm_scale(-0.0f, m, sh);
        assert(m == 0 && sh == 0);
        decompose_lpnorm_scale(-5.0f, m, sh);
        assert(m == 0 && sh == 0);
        decompose_lpnorm_scale(std::numeric_limits<float>::quiet_NaN(), m, sh);
        assert(m == 0 && sh == 0);
        decompose_lpnorm_scale(std::numeric_limits<float>::infinity(), m, sh);
        assert(m == 32767 && sh == 0);
        decompose_lpnorm_scale(1e38f, m, sh);
        assert(m == 32767 && sh == 0);
        decompose_lpnorm_scale(1e-38f, m, sh);
        assert(sh == 31);
        g_checks += 7;
    }

    // Extreme bias exponent difference in LayerNorm & extreme exponents in RMSNorm (no shift UB).
    {
        int8_t x[8] = {-128, -50, -1, 0, 1, 50, 100, 127};
        int8_t w[8] = {10, 20, 30, 40, 50, 60, 70, 80};
        int8_t b[8] = {-128, -10, 0, 10, 20, 30, 40, 127};
        int8_t y[8] = {};
        for (int eb : {-100, -10, 15, 50, 100}) {
            TensorBase tx = make_tensor({1, 8}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(x), -6);
            TensorBase tw = make_tensor({8}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(w), -6);
            TensorBase tb = make_tensor({8}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(b), eb);
            TensorBase ty = make_tensor({1, 8}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(y), 0);
            LayerNormalization ln(-1, 1e-5f);
            LayerNormArgs a;
            assert(LayerNormImpl::check_args(ln, &tx, &tw, &tb, &ty));
            LayerNormImpl::fill_args(ln, a, &tx, &tw, &tb, &ty);
            dl_c_s8_layernorm(&a);
            if (eb >= 50) {
                // Huge positive bias exponent must saturate non-zero bias lanes to min/max (not drop to 0).
                assert(y[0] == INT8_MIN && y[1] == INT8_MIN);
                assert(y[3] == INT8_MAX && y[7] == INT8_MAX);
            }
            ++g_checks;
        }
        // All-zero input RMSNorm (both int scale and f32 scale)
        int8_t z[8] = {};
        float wf[8] = {1.0f, -1.0f, 0.5f, 2.0f, 0.25f, -0.5f, 1.5f, 0.0f};
        TensorBase tz = make_tensor({1, 8}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(z), -6);
        TensorBase tw = make_tensor({8}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(w), -6);
        TensorBase twf = make_tensor({8}, DATA_TYPE_FLOAT, reinterpret_cast<uintptr_t>(wf), 0);
        TensorBase ty = make_tensor({1, 8}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(y), -6);
        RMSNormalization rms(-1, 1e-5f);
        RMSNormArgs ra;
        assert(RMSNormImpl::check_args(rms, &tz, &tw, &ty));
        RMSNormImpl::fill_args(rms, ra, &tz, &tw, &ty);
        dl_c_s8_rmsnorm(&ra);
        for (int i = 0; i < 8; ++i) {
            assert(y[i] == 0);
        }
        assert(RMSNormImpl::check_args(rms, &tz, &twf, &ty));
        RMSNormImpl::fill_args(rms, ra, &tz, &twf, &ty);
        dl_c_s8_rmsnorm_f32w(&ra);
        for (int i = 0; i < 8; ++i) {
            assert(y[i] == 0);
        }
        g_checks += 2;
    }

    // Verify Norm C kernels honor HALF_EVEN vs HALF_UP via tool::shift_and_round.
    {
        // Construct exact half-way value in RMSNorm f32w: x={1,1}, e_x=0, e_y=0, eps=0 -> rms=1, rms_gain=1.
        // w={0.5f, 1.5f, -0.5f, -1.5f} -> HALF_EVEN gives {0, 2, 0, -2}, HALF_UP gives {1, 2, 0, -1}.
        int8_t x[4] = {1, 1, 1, 1};
        float wf[4] = {0.5f, 1.5f, -0.5f, -1.5f};
        int8_t y[4] = {};
        TensorBase tx = make_tensor({1, 4}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(x), 0);
        TensorBase tw = make_tensor({4}, DATA_TYPE_FLOAT, reinterpret_cast<uintptr_t>(wf), 0);
        TensorBase ty = make_tensor({1, 4}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(y), 0);
        RMSNormalization rms(-1, 0.0f);
        RMSNormArgs ra;
        assert(RMSNormImpl::check_args(rms, &tx, &tw, &ty));
        RMSNormImpl::fill_args(rms, ra, &tx, &tw, &ty);
        dl_c_s8_rmsnorm_f32w(&ra);
#if CONFIG_ROUND_HALF_EVEN_ENABLED || DL_HOST_ROUND_HALF_EVEN
        assert(y[0] == 0 && y[1] == 2 && y[2] == 0 && y[3] == -2);
#else
        assert(y[0] == 1 && y[1] == 2 && y[2] == 0 && y[3] == -1);
#endif
        ++g_checks;
    }

    // Verify tool::u64_to_f32 and LpNorm C kernel use hi/lo uint32 split for acc >= 2^32 (matches PIE ASM and esp-ppq).
    {
        const uint64_t big_acc = UINT64_C(0x180000281); // 2^32 + 2^31 + 512 + 129: double-rounding differs by 1 ULP
        const float hi_lo = tool::u64_to_f32(big_acc);
        const float direct = static_cast<float>(big_acc);
        assert(hi_lo != direct);
        assert(hi_lo ==
               static_cast<float>(static_cast<uint32_t>(big_acc >> 32)) * 4294967296.0f +
                   static_cast<float>(static_cast<uint32_t>(big_acc)));

        // Run end-to-end int16 L2 IR with acc = 6 * 30000^2 = 5,400,000,000 > 2^32.
        int16_t x[6] = {30000, -30000, 30000, -30000, 30000, -30000};
        int16_t y[6] = {};
        TensorBase tx = make_tensor({1, 6}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(x), -10);
        TensorBase ty = make_tensor({1, 6}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(y), -14);
        LpNormalization lp(-1, 2);
        LpNormArgs la;
        assert(LpNormImpl::check_args(lp, &tx, &ty));
        LpNormImpl::fill_args(lp, la, &tx, &ty);
        dl_c_s16_lpnorm_ir_l2(&la);
        // Expected: |y[i]| ~ 16384 / sqrt(6) ≈ 6689
        assert(y[0] > 6680 && y[0] < 6700 && y[1] == -y[0]);
        ++g_checks;

        // Per-channel shift regression for InnerKeep (matches P4 ESP.SRCMB.*.Q.QACC, zero B-03 truncation):
        // Channel 0 has L1=1 (tiny shift), Channel 1 has L1=65534 (shift diff >= 16) in the SAME 8-lane tile.
        int16_t ik_x[2 * 10] = {};
        int16_t ik_y[2 * 10] = {};
        ik_x[0 * 10 + 0] = 1;
        ik_x[0 * 10 + 1] = 32767;
        ik_x[1 * 10 + 1] = 32767;
        ik_x[0 * 10 + 9] = 1000;
        ik_x[1 * 10 + 9] = -1000;
        TensorBase tik_x = make_tensor({1, 2, 10}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(ik_x), 0);
        TensorBase tik_y = make_tensor({1, 2, 10}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(ik_y), -14);
        LpNormalization lp_ik(1, 1);
        LpNormArgs ik_a;
        assert(LpNormImpl::check_args(lp_ik, &tik_x, &tik_y));
        LpNormImpl::fill_args(lp_ik, ik_a, &tik_x, &tik_y);
        dl_c_s16_lpnorm_ik_l1(&ik_a);
        // Channel 0: 1/1 * 2^14 = 16384; Channel 1: 32767/65534 * 2^14 = 8192 (NOT zeroed!); Channel 9: ±8192.
        assert(ik_y[0 * 10 + 0] == 16384);
        assert(ik_y[0 * 10 + 1] == 8192 && ik_y[1 * 10 + 1] == 8192);
        assert(ik_y[0 * 10 + 9] == 8192 && ik_y[1 * 10 + 9] == -8192);
        // Also verify s8 InnerKeep with s_c == 0 (e_y = -15 -> out_scale = 32768, ch0 L1=1 -> shift=0) & huge ds.
        int8_t ik8_x[2000 * 5] = {};
        int8_t ik8_y[2000 * 5] = {};
        ik8_x[0 * 5 + 0] = 1; // L1=1, out_scale=32768 (e_y=-15) -> g=32768 -> shift=0
        for (int r = 0; r < 2000; ++r) {
            ik8_x[r * 5 + 1] = 120; // L1=240000 -> g=32768/240000=0.13653 -> shift=18 (ds=18 >= 16!)
        }
        ik8_x[0 * 5 + 2] = 1;
        ik8_x[1 * 5 + 2] = -1; // L1=2 -> y = ±16384 -> saturates to 127 / -128
        TensorBase tik8_x = make_tensor({1, 2000, 5}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(ik8_x), 0);
        TensorBase tik8_y = make_tensor({1, 2000, 5}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(ik8_y), -15);
        LpNormArgs ik8_a;
        assert(LpNormImpl::check_args(lp_ik, &tik8_x, &tik8_y));
        LpNormImpl::fill_args(lp_ik, ik8_a, &tik8_x, &tik8_y);
        dl_c_s8_lpnorm_ik_l1(&ik8_a);
        assert(ik8_y[0 * 5 + 0] == 127);
        // Channel 1: 120 / 240000 * 32768 = 16.384 -> rounds to 16 (NOT zeroed by ch0's shift=0!).
        assert(ik8_y[0 * 5 + 1] == 16 && ik8_y[1999 * 5 + 1] == 16);
        assert(ik8_y[0 * 5 + 2] == 127 && ik8_y[1 * 5 + 2] == -128);
        ++g_checks;
    }

    // 5. B-04 regression: 0 <= s_total < s1_min (e.g. scale-free INT16 e_y = -13) and s_total < 0 (sparse rows).
    {
        auto ln_ref_val = [](const double *xf, int n, int idx, double eps, double w_val, double b_val) {
            double mean = 0.0;
            for (int i = 0; i < n; ++i) mean += xf[i];
            mean /= n;
            double var = 0.0;
            for (int i = 0; i < n; ++i) {
                double d = xf[i] - mean;
                var += d * d;
            }
            var /= n;
            return ((xf[idx] - mean) / std::sqrt(var + eps)) * w_val + b_val;
        };

        // 5a. Scale-free INT16 LayerNorm: e_x = -12, e_y = -13, n = 32 -> 0 <= s_total < s1_min (previously halved!)
        {
            constexpr int n = 32;
            int16_t x[n], y[n] = {};
            double xf[n];
            for (int i = 0; i < n; ++i) {
                x[i] = static_cast<int16_t>((i - 16) * 200);
                xf[i] = std::ldexp(static_cast<double>(x[i]), -12);
            }
            TensorBase tx = make_tensor({1, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(x), -12);
            TensorBase ty = make_tensor({1, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(y), -13);
            LayerNormalization ln(-1, 1e-5f);
            LayerNormArgs a;
            assert(LayerNormImpl::check_args(ln, &tx, nullptr, nullptr, &ty));
            LayerNormImpl::fill_args(ln, a, &tx, nullptr, nullptr, &ty);
            dl_c_s16_layernorm(&a);
            for (int i = 0; i < n; ++i) {
                const double ref_code = std::ldexp(ln_ref_val(xf, n, i, 1e-5, 1.0, 0.0), 13);
                const int clamped = static_cast<int>(std::clamp(std::llround(ref_code), -32768LL, 32767LL));
                assert(std::abs(static_cast<int>(y[i]) - clamped) <= 2);
            }
            // Verify non-trivial magnitude (~2 sigma * 8192 ≈ 14000, definitely not halved to ~7000).
            assert(y[n - 1] > 12000 && y[0] < -12000);
            ++g_checks;
        }

        // 5b. Scale-free INT8 LayerNorm: e_x = -5, e_y = -12, n = 16 -> e_std = -5, s1_min = 9, s_total = 8
        //     Truly enters 0 <= s_total < s1_min with non-saturated lanes y[2]/y[3] ≈ +-91 (old code halved to +-46).
        {
            constexpr int n = 16;
            int8_t x[n] = {}, y[n] = {};
            x[0] = 127;
            x[1] = -127;
            x[2] = 1;
            x[3] = -1;
            double xf[n];
            for (int i = 0; i < n; ++i) {
                xf[i] = std::ldexp(static_cast<double>(x[i]), -5);
            }
            TensorBase tx = make_tensor({1, n}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(x), -5);
            TensorBase ty = make_tensor({1, n}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(y), -12);
            LayerNormalization ln(-1, 1e-5f);
            LayerNormArgs a;
            assert(LayerNormImpl::check_args(ln, &tx, nullptr, nullptr, &ty));
            LayerNormImpl::fill_args(ln, a, &tx, nullptr, nullptr, &ty);
            dl_c_s8_layernorm(&a);
            for (int i = 0; i < n; ++i) {
                const double ref_code = std::ldexp(ln_ref_val(xf, n, i, 1e-5, 1.0, 0.0), 12);
                const int clamped = static_cast<int>(std::clamp(std::llround(ref_code), -128LL, 127LL));
                assert(std::abs(static_cast<int>(y[i]) - clamped) <= 2);
            }
            assert(y[2] > 80 && y[3] < -80);
            ++g_checks;
        }

        // 5c. s_total < 0 sparse low-variance row: LayerNorm (with & without bias) and RMSNorm (s16 & s8)
        {
            constexpr int n = 64;
            int16_t x[n] = {}, w[n], b[n], y_nb[n] = {}, y_b[n] = {}, y_rms[n] = {};
            x[0] = 1;
            x[1] = -1;
            for (int i = 0; i < n; ++i) {
                w[i] = 1;
                b[i] = static_cast<int16_t>((i % 5) - 2);
            }
            // e_x = -10, e_w = 0, e_y = -14 -> s_total_base = 1; sparse row has e_std >= 3 -> s_total <= -2 < 0
            TensorBase tx = make_tensor({1, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(x), -10);
            TensorBase tw = make_tensor({n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(w), 0);
            TensorBase tb = make_tensor({n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(b), -14);
            TensorBase ty_nb = make_tensor({1, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(y_nb), -14);
            TensorBase ty_b = make_tensor({1, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(y_b), -14);
            TensorBase ty_rms = make_tensor({1, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(y_rms), -14);

            LayerNormalization ln(-1, 1e-12f);
            LayerNormArgs la;
            assert(LayerNormImpl::check_args(ln, &tx, nullptr, nullptr, &ty_nb));
            LayerNormImpl::fill_args(ln, la, &tx, nullptr, nullptr, &ty_nb);
            dl_c_s16_layernorm(&la);
            assert(LayerNormImpl::check_args(ln, &tx, &tw, &tb, &ty_b));
            LayerNormImpl::fill_args(ln, la, &tx, &tw, &tb, &ty_b);
            dl_c_s16_layernorm(&la);
            // Normalized x[0] = +sqrt(32) ≈ 5.657 -> scaled by 2^14 saturates to INT16_MAX; zero lanes = 0 or b[i].
            assert(y_nb[0] == INT16_MAX && y_nb[1] == INT16_MIN && y_nb[2] == 0);
            assert(y_b[0] == INT16_MAX && y_b[1] == INT16_MIN && y_b[2] == b[2] && y_b[3] == b[3]);

            RMSNormalization rms(-1, 1e-12f);
            RMSNormArgs ra;
            assert(RMSNormImpl::check_args(rms, &tx, &tw, &ty_rms));
            RMSNormImpl::fill_args(rms, ra, &tx, &tw, &ty_rms);
            dl_c_s16_rmsnorm(&ra);
            assert(y_rms[0] == INT16_MAX && y_rms[1] == INT16_MIN && y_rms[2] == 0);
            g_checks += 3;
        }

        // 5d. O-27: Real kernel execution at max allowed LayerNorm inner_dim == 65535 (s16 & s8).
        {
            constexpr int n = 65535;
            std::vector<int16_t> x16(n), w16(n, 16384), y16(n, 0);
            std::vector<int8_t> x8(n), w8(n, 64), y8(n, 0);
            for (int i = 0; i < n; ++i) {
                x16[i] = (i & 1) ? 30000 : -30000;
                x8[i] = (i & 1) ? 120 : -120;
            }
            TensorBase tx16 = make_tensor({1, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(x16.data()), -10);
            TensorBase tw16 = make_tensor({n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(w16.data()), -14);
            TensorBase ty16 = make_tensor({1, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(y16.data()), -12);
            LayerNormalization ln(-1, 1e-5f);
            LayerNormArgs la;
            assert(LayerNormImpl::check_args(ln, &tx16, &tw16, nullptr, &ty16));
            LayerNormImpl::fill_args(ln, la, &tx16, &tw16, nullptr, &ty16);
            dl_c_s16_layernorm(&la);
            // Normalized alternating ±30000 with w=1.0 -> ±1.0 -> ±4096 at e_y=-12
            assert(std::abs(static_cast<int>(y16[0]) - (-4096)) <= 2);
            assert(std::abs(static_cast<int>(y16[1]) - 4096) <= 2);

            TensorBase tx8 = make_tensor({1, n}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(x8.data()), -6);
            TensorBase tw8 = make_tensor({n}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(w8.data()), -6);
            TensorBase ty8 = make_tensor({1, n}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(y8.data()), -5);
            assert(LayerNormImpl::check_args(ln, &tx8, &tw8, nullptr, &ty8));
            LayerNormImpl::fill_args(ln, la, &tx8, &tw8, nullptr, &ty8);
            dl_c_s8_layernorm(&la);
            // Normalized alternating ±120 with w=1.0 -> ±1.0 -> ±32 at e_y=-5
            assert(std::abs(static_cast<int>(y8[0]) - (-32)) <= 1);
            assert(std::abs(static_cast<int>(y8[1]) - 32) <= 1);
            g_checks += 2;
        }

        // 5e. O-46: Host coverage for generic C 64-bit chunking paths:
        //     - dl_c_s8_lpnorm_ik_l2 at reduce_len = 131073 (> kMaxU32Len = 131072) and 270000 (> UINT32_MAX / 128^2)
        //     - dl_c_s8_rmsnorm / dl_c_s8_rmsnorm_f32w / dl_c_s16_rmsnorm at n = 262145 (> 262143 sumsq chunk boundary)
        {
            for (const auto &cfg : std::vector<std::pair<int, int>>{{131073, 17}, {270000, 5}}) {
                const int rows = cfg.first;
                const int cols = cfg.second;
                std::vector<int8_t> x(static_cast<size_t>(rows) * static_cast<size_t>(cols), static_cast<int8_t>(-128));
                std::vector<int8_t> y(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0);
                for (int c = 0; c < cols; ++c) {
                    x[c] = 64;
                }
                TensorBase tx = make_tensor({1, rows, cols}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(x.data()), -6);
                TensorBase ty =
                    make_tensor({1, rows, cols}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(y.data()), -15);
                LpNormalization lp(1, 2);
                LpNormArgs la;
                assert(LpNormImpl::check_args(lp, &tx, &ty));
                LpNormImpl::fill_args(lp, la, &tx, &ty);
                dl_c_s8_lpnorm_ik_l2(&la);

                const double sumsq = 64.0 * 64.0 + static_cast<double>(rows - 1) * 128.0 * 128.0;
                const double norm = std::sqrt(sumsq);
                const int exp0 = static_cast<int>(std::llround(64.0 / norm * 32768.0));
                const int exp1 = static_cast<int>(std::llround(-128.0 / norm * 32768.0));
                for (int c = 0; c < cols; ++c) {
                    assert(std::abs(static_cast<int>(y[c]) - exp0) <= 1);
                    assert(std::abs(static_cast<int>(y[cols + c]) - exp1) <= 1);
                    assert(std::abs(static_cast<int>(y[static_cast<size_t>(rows - 1) * cols + c]) - exp1) <= 1);
                }
                ++g_checks;
            }

            constexpr int n = 262145; // > 262143 chunk size in rmsnorm_sumsq_quant<int8_t>
            std::vector<int8_t> x8(n, static_cast<int8_t>(-128)), w8(n, 64), y8(n, 0);
            std::vector<float> wf(n, 1.0f);
            // Keep the entire first 262143-element chunk at full-scale -128 so any chunk-size
            // regression (>= 262144) overflows uint32_t sumsq immediately.
            x8[n - 1] = 64;
            TensorBase tx8 = make_tensor({1, n}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(x8.data()), -6);
            TensorBase tw8 = make_tensor({n}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(w8.data()), -6);
            TensorBase twf = make_tensor({n}, DATA_TYPE_FLOAT, reinterpret_cast<uintptr_t>(wf.data()), 0);
            TensorBase ty8 = make_tensor({1, n}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(y8.data()), -6);
            RMSNormalization rms(-1, 1e-5f);
            RMSNormArgs ra;
            assert(RMSNormImpl::check_args(rms, &tx8, &tw8, &ty8));
            RMSNormImpl::fill_args(rms, ra, &tx8, &tw8, &ty8);
            dl_c_s8_rmsnorm(&ra);
            assert(std::abs(static_cast<int>(y8[0]) - (-64)) <= 1);
            assert(std::abs(static_cast<int>(y8[1]) - (-64)) <= 1);
            assert(std::abs(static_cast<int>(y8[n - 1]) - 32) <= 1);

            std::fill(y8.begin(), y8.end(), 0);
            assert(RMSNormImpl::check_args(rms, &tx8, &twf, &ty8));
            RMSNormImpl::fill_args(rms, ra, &tx8, &twf, &ty8);
            dl_c_s8_rmsnorm_f32w(&ra);
            assert(std::abs(static_cast<int>(y8[0]) - (-64)) <= 1);
            assert(std::abs(static_cast<int>(y8[1]) - (-64)) <= 1);
            assert(std::abs(static_cast<int>(y8[n - 1]) - 32) <= 1);

            std::vector<int16_t> x16(n, static_cast<int16_t>(-32768)), w16(n, 16384), y16(n, 0);
            x16[0] = 16384;
            TensorBase tx16 = make_tensor({1, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(x16.data()), -14);
            TensorBase tw16 = make_tensor({n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(w16.data()), -14);
            TensorBase ty16 = make_tensor({1, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(y16.data()), -14);
            assert(RMSNormImpl::check_args(rms, &tx16, &tw16, &ty16));
            RMSNormImpl::fill_args(rms, ra, &tx16, &tw16, &ty16);
            dl_c_s16_rmsnorm(&ra);
            assert(std::abs(static_cast<int>(y16[0]) - 8192) <= 2);
            assert(std::abs(static_cast<int>(y16[1]) - (-16384)) <= 2);
            assert(std::abs(static_cast<int>(y16[n - 1]) - (-16384)) <= 2);
            g_checks += 3;
        }

        // 5f. B-02 regression: Stage-1 unclamped outlier (|z| > 16) across Tier-1 / Tier-2 boundaries,
        //     tail-located outliers, mixed fast/slow rows, and saturating s2 < 0 left-shift.
        {
            auto rms_ref_val = [](const double *xf, int n, int idx, double eps, double w_val) {
                double ms = 0.0;
                for (int i = 0; i < n; ++i) ms += xf[i] * xf[i];
                ms /= n;
                return (xf[idx] / std::sqrt(ms + eps)) * w_val;
            };

            // LayerNorm & RMSNorm s8 and s16 across n = 256, 513 (tail outlier), 1024
            for (int n : {256, 513, 1024}) {
                // s16: x_scale = 1 (e_x=0), w=1.0 (1024 * 2^-10), b=0.25 (256 * 2^-10), y_scale=2^-8
                {
                    constexpr int rows = 4;
                    std::vector<int16_t> x(rows * n, 0), w(n, 1024), b(n, 256), y_ln(rows * n, 0), y_rms(rows * n, 0);
                    // Row 0 & 3: normal alternating (fast path); Row 1: +spike at 0; Row 2: -spike at n-1 (tail!)
                    for (int i = 0; i < n; ++i) {
                        x[0 * n + i] = (i & 1) ? 500 : -500;
                        x[3 * n + i] = (i & 1) ? -400 : 400;
                    }
                    x[1 * n + 0] = 16000;
                    x[2 * n + (n - 1)] = -16000;

                    TensorBase tx = make_tensor({rows, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(x.data()), 0);
                    TensorBase tw = make_tensor({n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(w.data()), -10);
                    TensorBase tb = make_tensor({n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(b.data()), -10);
                    TensorBase tyl =
                        make_tensor({rows, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(y_ln.data()), -8);
                    TensorBase tyr =
                        make_tensor({rows, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(y_rms.data()), -8);

                    LayerNormalization ln(-1, 1e-5f);
                    LayerNormArgs la;
                    assert(LayerNormImpl::check_args(ln, &tx, &tw, &tb, &tyl));
                    LayerNormImpl::fill_args(ln, la, &tx, &tw, &tb, &tyl);
                    dl_c_s16_layernorm(&la);

                    RMSNormalization rms(-1, 1e-5f);
                    RMSNormArgs ra;
                    assert(RMSNormImpl::check_args(rms, &tx, &tw, &tyr));
                    RMSNormImpl::fill_args(rms, ra, &tx, &tw, &tyr);
                    dl_c_s16_rmsnorm(&ra);

                    std::vector<double> xf(n);
                    for (int r = 0; r < rows; ++r) {
                        for (int i = 0; i < n; ++i) xf[i] = static_cast<double>(x[r * n + i]);
                        for (int idx : {0, 1, n - 1}) {
                            const double ln_d = std::ldexp(ln_ref_val(xf.data(), n, idx, 1e-5, 1.0, 0.25), 8);
                            const int ln_exp = static_cast<int>(std::clamp(std::llround(ln_d), -32768LL, 32767LL));
                            assert(std::abs(static_cast<int>(y_ln[r * n + idx]) - ln_exp) <= 2);

                            const double rms_d = std::ldexp(rms_ref_val(xf.data(), n, idx, 1e-5, 1.0), 8);
                            const int rms_exp = static_cast<int>(std::clamp(std::llround(rms_d), -32768LL, 32767LL));
                            assert(std::abs(static_cast<int>(y_rms[r * n + idx]) - rms_exp) <= 2);
                        }
                    }
                    if (n >= 513) {
                        // sqrt(512) ≈ 22.63 -> 22.63 * 256 ≈ 5793 (old +-16 clamp gave <= 4096).
                        assert(y_ln[1 * n + 0] > 5200 && y_ln[2 * n + (n - 1)] < -5200);
                        assert(y_rms[1 * n + 0] > 5200 && y_rms[2 * n + (n - 1)] < -5200);
                    }
                    g_checks += 2;
                }

                // s8: x_scale = 1 (e_x=0), w=1.0 (16 * 2^-4), b=0.25 (4 * 2^-4), y_scale=2^-1
                {
                    constexpr int rows = 4;
                    std::vector<int8_t> x(rows * n, 0), w(n, 16), b(n, 4), y_ln(rows * n, 0), y_rms(rows * n, 0);
                    for (int i = 0; i < n; ++i) {
                        x[0 * n + i] = (i & 1) ? 40 : -40;
                        x[3 * n + i] = (i & 1) ? -30 : 30;
                    }
                    x[1 * n + 0] = 64;
                    x[2 * n + (n - 1)] = -64;

                    TensorBase tx = make_tensor({rows, n}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(x.data()), 0);
                    TensorBase tw = make_tensor({n}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(w.data()), -4);
                    TensorBase tb = make_tensor({n}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(b.data()), -4);
                    TensorBase tyl =
                        make_tensor({rows, n}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(y_ln.data()), -1);
                    TensorBase tyr =
                        make_tensor({rows, n}, DATA_TYPE_INT8, reinterpret_cast<uintptr_t>(y_rms.data()), -1);

                    LayerNormalization ln(-1, 1e-5f);
                    LayerNormArgs la;
                    assert(LayerNormImpl::check_args(ln, &tx, &tw, &tb, &tyl));
                    LayerNormImpl::fill_args(ln, la, &tx, &tw, &tb, &tyl);
                    dl_c_s8_layernorm(&la);

                    RMSNormalization rms(-1, 1e-5f);
                    RMSNormArgs ra;
                    assert(RMSNormImpl::check_args(rms, &tx, &tw, &tyr));
                    RMSNormImpl::fill_args(rms, ra, &tx, &tw, &tyr);
                    dl_c_s8_rmsnorm(&ra);

                    std::vector<double> xf(n);
                    for (int r = 0; r < rows; ++r) {
                        for (int i = 0; i < n; ++i) xf[i] = static_cast<double>(x[r * n + i]);
                        for (int idx : {0, 1, n - 1}) {
                            const double ln_d = std::ldexp(ln_ref_val(xf.data(), n, idx, 1e-5, 1.0, 0.25), 1);
                            const int ln_exp = static_cast<int>(std::clamp(std::llround(ln_d), -128LL, 127LL));
                            assert(std::abs(static_cast<int>(y_ln[r * n + idx]) - ln_exp) <= 2);

                            const double rms_d = std::ldexp(rms_ref_val(xf.data(), n, idx, 1e-5, 1.0), 1);
                            const int rms_exp = static_cast<int>(std::clamp(std::llround(rms_d), -128LL, 127LL));
                            assert(std::abs(static_cast<int>(y_rms[r * n + idx]) - rms_exp) <= 2);
                        }
                    }
                    if (n >= 513) {
                        // sqrt(512) ≈ 22.63 -> 22.63 * 2 ≈ 45 (old +-16 clamp gave <= 32).
                        assert(y_ln[1 * n + 0] > 40 && y_ln[2 * n + (n - 1)] < -40);
                        assert(y_rms[1 * n + 0] > 40 && y_rms[2 * n + (n - 1)] < -40);
                    }
                    g_checks += 2;
                }
            }

            // Saturating s2 < 0 left-shift when unclamped u * w is huge (~2^45, raw << 31 would wrap int64).
            {
                constexpr int n = 1024;
                std::vector<int16_t> x(n, 0), w(n, 32000), b(n, 0), y_ln(n, 0), y_rms(n, 0);
                x[0] = 32000;
                x[n - 1] = -32000;
                TensorBase tx = make_tensor({1, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(x.data()), 0);
                TensorBase tw = make_tensor({n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(w.data()), 0);
                TensorBase tb = make_tensor({n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(b.data()), 0);
                TensorBase tyl = make_tensor({1, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(y_ln.data()), -30);
                TensorBase tyr = make_tensor({1, n}, DATA_TYPE_INT16, reinterpret_cast<uintptr_t>(y_rms.data()), -30);

                LayerNormalization ln(-1, 1e-5f);
                LayerNormArgs la;
                assert(LayerNormImpl::check_args(ln, &tx, &tw, &tb, &tyl));
                LayerNormImpl::fill_args(ln, la, &tx, &tw, &tb, &tyl);
                dl_c_s16_layernorm(&la);
                assert(y_ln[0] == INT16_MAX && y_ln[n - 1] == INT16_MIN && y_ln[1] == 0);

                RMSNormalization rms(-1, 1e-5f);
                RMSNormArgs ra;
                assert(RMSNormImpl::check_args(rms, &tx, &tw, &tyr));
                RMSNormImpl::fill_args(rms, ra, &tx, &tw, &tyr);
                dl_c_s16_rmsnorm(&ra);
                assert(y_rms[0] == INT16_MAX && y_rms[n - 1] == INT16_MIN && y_rms[1] == 0);
                g_checks += 2;
            }
        }
    }
}
#endif

int main()
{
    test_layernorm_fill_and_split();
    test_rmsnorm_fill_and_split();
    test_lpnorm_fill_and_split();
#if !(CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST)
    test_c_norm_parity_and_safety();
    std::printf("OK: %d norm dual-core split + C-kernel parity/safety checks passed\n", g_checks);
#else
    std::printf("OK: %d norm dual-core split invariant checks passed\n", g_checks);
#endif
    return 0;
}
