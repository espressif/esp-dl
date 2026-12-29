#include "dl_module_layer_normalization.hpp"
#include "dl_module_lp_normalization.hpp"
#include "dl_module_rms_normalization.hpp"
#include "dl_module_softmax.hpp"
#include "dl_tool.hpp"
#include "esp_log.h"
#include "unity.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

static const char *TAG = "TEST OP NORM";

using namespace dl;

/**
 * @brief Fill a tensor with finite, deterministic values.
 *
 * TensorBase::rand() may produce NaN or Inf bit patterns for float tensors.
 */
static void fill_test_pattern(TensorBase *tensor, uint32_t seed)
{
    uint32_t state = seed;
    auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return state;
    };

    const int n = tensor->get_size();
    if (tensor->dtype == DATA_TYPE_FLOAT) {
        float *ptr = static_cast<float *>(tensor->get_element_ptr());
        for (int i = 0; i < n; i++) {
            ptr[i] = static_cast<float>(static_cast<int32_t>(next() >> 21) - 1024) / 256.0f;
        }
    } else if (tensor->dtype == DATA_TYPE_INT16) {
        int16_t *ptr = static_cast<int16_t *>(tensor->get_element_ptr());
        for (int i = 0; i < n; i++) {
            ptr[i] = static_cast<int16_t>(next() >> 16);
        }
    } else {
        int8_t *ptr = static_cast<int8_t *>(tensor->get_element_ptr());
        for (int i = 0; i < n; i++) {
            ptr[i] = static_cast<int8_t>(next() >> 24);
        }
    }
}

/**
 * @brief True when every element of the tensor holds the same value.
 *
 * This rejects comparisons made meaningless by constant or saturated output.
 */
static bool tensor_is_uniform(TensorBase *tensor)
{
    const uint8_t *ptr = static_cast<const uint8_t *>(tensor->get_element_ptr());
    const int elem_bytes = tensor->get_bytes() / tensor->get_size();
    for (int i = 1; i < tensor->get_size(); i++) {
        if (memcmp(ptr, ptr + i * elem_bytes, elem_bytes) != 0) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Compare single-core and dual-core LayerNormalization outputs.
 *
 * Also covers even and odd row splits, unaligned rows, in-place mode, and
 * aliased input/output buffers. Model::test() itself only runs single-core.
 */
TEST_CASE("Test dl module API: LayerNormalization dual core", "[op][norm][layer_normalization]")
{
    ESP_LOGI(TAG, "Test dl module API: LayerNormalization dual core");

    struct LNShape {
        int outer; ///< rows, i.e. the dimension the split divides
        int inner; ///< normalized length
    };
    // Covers even and odd splits, an unaligned row, and an unsplittable row.
    const LNShape shapes[] = {{8, 64}, {7, 64}, {5, 193}, {1, 64}};

    struct LNDtype {
        quant_type_t quant;
        dtype_t dtype;
        int act_exponent;    ///< X and Y scale
        int affine_exponent; ///< gamma and beta scale
    };
    // Keep results inside the output range so saturation cannot hide errors.
    const LNDtype dtypes[] = {
        {QUANT_TYPE_SYMM_8BIT, DATA_TYPE_INT8, -5, -7},
        {QUANT_TYPE_SYMM_16BIT, DATA_TYPE_INT16, -13, -15},
        {QUANT_TYPE_FLOAT32, DATA_TYPE_FLOAT, 0, 0},
    };

    // Exclude persistent worker-task allocation from the heap check.
    {
        TensorBase *warmup_x = new TensorBase({4, 16}, nullptr, -5, DATA_TYPE_INT8);
        TensorBase *warmup_affine = new TensorBase({16}, nullptr, -7, DATA_TYPE_INT8);
        TensorBase *warmup_y = new TensorBase({4, 16}, nullptr, -5, DATA_TYPE_INT8);
        module::Module *warmup_ln =
            new module::LayerNormalization(-1, 1e-5f, "ln_warmup", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        warmup_ln->run({warmup_x, warmup_affine, warmup_affine}, {warmup_y}, RUNTIME_MODE_MULTI_CORE);
        delete warmup_ln;
        delete warmup_x;
        delete warmup_affine;
        delete warmup_y;
    }

    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // Test both module allocation modes and actual x/y buffer aliasing.
    const module_inplace_t inplace_modes[] = {MODULE_NON_INPLACE, MODULE_INPLACE_CHANGED_BUFFER};

    for (const LNShape &shape : shapes) {
        for (const LNDtype &dt : dtypes) {
            for (module_inplace_t inplace : inplace_modes) {
                for (bool alias_output : {false, true}) {
                    const std::vector<int> x_shape = {shape.outer, shape.inner};
                    const std::vector<int> affine_shape = {shape.inner};

                    TensorBase *x_source = new TensorBase(x_shape, nullptr, dt.act_exponent, dt.dtype);
                    TensorBase *gamma = new TensorBase(affine_shape, nullptr, dt.affine_exponent, dt.dtype);
                    TensorBase *beta = new TensorBase(affine_shape, nullptr, dt.affine_exponent, dt.dtype);
                    fill_test_pattern(x_source, 0x12345678);
                    fill_test_pattern(gamma, 0x9e3779b9);
                    fill_test_pattern(beta, 0x85ebca6b);

                    // Start both runs from identical, independent inputs.
                    TensorBase *in_serial = new TensorBase(x_shape, nullptr, dt.act_exponent, dt.dtype);
                    TensorBase *in_dual = new TensorBase(x_shape, nullptr, dt.act_exponent, dt.dtype);
                    memcpy(in_serial->get_element_ptr(), x_source->get_element_ptr(), x_source->get_bytes());
                    memcpy(in_dual->get_element_ptr(), x_source->get_element_ptr(), x_source->get_bytes());

                    TensorBase *y_serial =
                        alias_output ? in_serial : new TensorBase(x_shape, nullptr, dt.act_exponent, dt.dtype);
                    TensorBase *y_dual =
                        alias_output ? in_dual : new TensorBase(x_shape, nullptr, dt.act_exponent, dt.dtype);

                    module::Module *ln = new module::LayerNormalization(-1, 1e-5f, "ln", inplace, dt.quant);
                    ln->run({in_serial, gamma, beta}, {y_serial}, RUNTIME_MODE_SINGLE_CORE);
                    ln->run({in_dual, gamma, beta}, {y_dual}, RUNTIME_MODE_MULTI_CORE);

                    TEST_ASSERT_EQUAL(false, tensor_is_uniform(y_serial));
                    TEST_ASSERT_EQUAL_MEMORY(
                        y_serial->get_element_ptr(), y_dual->get_element_ptr(), y_serial->get_bytes());

                    delete ln;
                    delete x_source;
                    delete gamma;
                    delete beta;
                    if (!alias_output) {
                        delete y_serial;
                        delete y_dual;
                    }
                    delete in_serial;
                    delete in_dual;
                }
            }
        }
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

/**
 * @brief Verify normalization over shape[axis:].
 *
 * A positive axis on a rank-4 tensor must match an equivalent 2D fold.
 * esp-ppq only exports last-axis LayerNormalization, so this is tested through
 * the module API.
 */
TEST_CASE("Test dl module API: LayerNormalization multi-axis", "[op][norm][layer_normalization]")
{
    ESP_LOGI(TAG, "Test dl module API: LayerNormalization multi-axis");
    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // POD avoids allocations that would outlive the heap check.
    struct AxisCase {
        int shape[4]; ///< rank-4 input
        int axis;     ///< positive axis into that shape
        int outer;    ///< prod(shape[:axis]), the rows it has to fold to
        int inner;    ///< prod(shape[axis:]), the length it has to reduce
    };
    const AxisCase cases[] = {
        {{2, 3, 4, 16}, 2, 6, 64},  ///< reduce the last two axes
        {{2, 3, 4, 16}, 1, 2, 192}, ///< reduce the last three
        {{2, 3, 4, 16}, 3, 24, 16}, ///< last axis only, spelled positively
    };
    const struct {
        quant_type_t quant;
        dtype_t dtype;
        int act_exponent;
        int affine_exponent;
    } dtypes[] = {
        {QUANT_TYPE_SYMM_8BIT, DATA_TYPE_INT8, -5, -7},
        {QUANT_TYPE_SYMM_16BIT, DATA_TYPE_INT16, -13, -15},
        {QUANT_TYPE_FLOAT32, DATA_TYPE_FLOAT, 0, 0},
    };

    for (const AxisCase &ac : cases) {
        for (const auto &dt : dtypes) {
            const std::vector<int> nd_shape(ac.shape, ac.shape + 4);
            const std::vector<int> folded = {ac.outer, ac.inner};
            const std::vector<int> affine_shape = {ac.inner};

            TensorBase *x_nd = new TensorBase(nd_shape, nullptr, dt.act_exponent, dt.dtype);
            TensorBase *x_2d = new TensorBase(folded, nullptr, dt.act_exponent, dt.dtype);
            TensorBase *gamma = new TensorBase(affine_shape, nullptr, dt.affine_exponent, dt.dtype);
            TensorBase *beta = new TensorBase(affine_shape, nullptr, dt.affine_exponent, dt.dtype);
            TensorBase *y_nd = new TensorBase(nd_shape, nullptr, dt.act_exponent, dt.dtype);
            TensorBase *y_2d = new TensorBase(folded, nullptr, dt.act_exponent, dt.dtype);

            fill_test_pattern(x_nd, 0x2545f491);
            memcpy(x_2d->get_element_ptr(), x_nd->get_element_ptr(), x_nd->get_bytes());
            fill_test_pattern(gamma, 0x9e3779b9);
            fill_test_pattern(beta, 0x85ebca6b);

            module::Module *ln_nd =
                new module::LayerNormalization(ac.axis, 1e-5f, "ln_nd", MODULE_NON_INPLACE, dt.quant);
            module::Module *ln_2d = new module::LayerNormalization(-1, 1e-5f, "ln_2d", MODULE_NON_INPLACE, dt.quant);
            ln_nd->run({x_nd, gamma, beta}, {y_nd}, RUNTIME_MODE_SINGLE_CORE);
            ln_2d->run({x_2d, gamma, beta}, {y_2d}, RUNTIME_MODE_SINGLE_CORE);

            TEST_ASSERT_EQUAL(false, tensor_is_uniform(y_nd));
            TEST_ASSERT_EQUAL_MEMORY(y_2d->get_element_ptr(), y_nd->get_element_ptr(), y_nd->get_bytes());

            delete ln_nd;
            delete ln_2d;
            delete x_nd;
            delete x_2d;
            delete gamma;
            delete beta;
            delete y_nd;
            delete y_2d;
        }
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

// Run int16 softmax on one pair. output is float.
static void run_softmax_i16_pair(const int16_t input_data[2], int exponent, float output_data[2])
{
    output_data[0] = 123.f;
    output_data[1] = 123.f;
    TensorBase input({2}, input_data, exponent, DATA_TYPE_INT16, false);
    TensorBase output({2}, output_data, 0, DATA_TYPE_FLOAT, false);
    module::Softmax softmax("softmax_i16", -1, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
    softmax.run(&input, &output);
}

TEST_CASE("Test Softmax int16 exp table cutoff", "[op][norm][softmax]")
{
    // exponent -9: hi_step = 256 * 2^-9 = 0.5, hi_len = int(88 / 0.5) + 2 = 178.
    // A full 257-entry table would make hi >= hi_len unreachable (max hi is 255).
    // The wide_range ops_test case only hopes calibration lands here; this case
    // fixes the exponent and the index.
    const int16_t beyond[] = {32767, -12801}; // n = 45568, hi = 178 >= 178
    const int16_t inside[] = {32767, -12545}; // n = 45312, hi = 177, last stored index
    const int16_t span[] = {32767, -32768};   // n = 65535, hi = 255
    float output[2];

    // exp(-89) is still a subnormal, so a zero here is the table cutoff, not expf.
    TEST_ASSERT_TRUE(expf(-89.f) > 0.f);
    run_softmax_i16_pair(beyond, -9, output);
    TEST_ASSERT_TRUE(output[0] == 1.f);
    TEST_ASSERT_TRUE(output[1] == 0.f);

    // The previous high index is stored. 1 + exp(-88.5) rounds to 1, so the
    // second output is exp(-88.5) itself.
    const float kept = expf(-88.5f);
    TEST_ASSERT_TRUE(kept > 0.f);
    run_softmax_i16_pair(inside, -9, output);
    TEST_ASSERT_TRUE(output[0] == 1.f);
    TEST_ASSERT_TRUE(output[1] > 0.f);
    TEST_ASSERT_TRUE(fabsf(output[1] - kept) / kept < 1e-5f);

    // Same codes at exponent -10: hi_len stays 257, hi = 178 is in range, and
    // the second output must not be forced to zero.
    const float fine = expf(-44.5f);
    TEST_ASSERT_TRUE(fine > 0.f);
    run_softmax_i16_pair(beyond, -10, output);
    TEST_ASSERT_TRUE(output[0] == 1.f);
    TEST_ASSERT_TRUE(output[1] > 0.f);
    TEST_ASSERT_TRUE(fabsf(output[1] - fine) / fine < 1e-5f);

    // Full int16 span. exp(-128) is already 0, so this matches a reference
    // softmax; the pair above is what fails if the cutoff is not applied.
    run_softmax_i16_pair(span, -9, output);
    TEST_ASSERT_TRUE(output[0] == 1.f);
    TEST_ASSERT_TRUE(output[1] == 0.f);
}

TEST_CASE("Test Softmax float exp LUT boundaries", "[op][norm][softmax]")
{
    module::Softmax softmax("softmax_f32", -1, MODULE_NON_INPLACE, QUANT_TYPE_FLOAT32);
    const float positive_values[] = {1.0f / 256.0f, 1.0f};
    for (float value : positive_values) {
        TEST_ASSERT_EQUAL_FLOAT(expf(value), softmax.exp_float_lut(value));
    }
    TEST_ASSERT_TRUE(std::isnan(softmax.exp_float_lut(NAN)));

    const float negative_values[] = {0.0f, -1.0f / 256.0f, -1.0f, -15.5f};
    for (float value : negative_values) {
        const float expected = expf(value);
        const float actual = softmax.exp_float_lut(value);
        TEST_ASSERT_TRUE(fabsf(actual - expected) <= 5e-5f * expected);
    }
    TEST_ASSERT_EQUAL_FLOAT(0.0f, softmax.exp_float_lut(-16.0f));
    TEST_ASSERT_EQUAL_FLOAT(0.0f, softmax.exp_float_lut(-17.0f));
}

template <typename T>
static void layernorm_quant_ref_row(
    T *y_row, const T *x_row, const T *w_ptr, const T *b_ptr, int n, float epsilon, int e_x, int e_w, int e_b, int e_y)
{
    constexpr int kBitsPlus1 = (sizeof(T) == 1) ? 9 : 17;
    const float inv_n = 1.0f / static_cast<float>(n);
    const float scale_x = dl::pow2_f32(e_x);
    const float inv_n2_is2 = (inv_n * inv_n) * (scale_x * scale_x);
    const int s_total_base = 15 - (e_w - e_y);
    const bool has_bias = (b_ptr != nullptr);
    const int e_b_minus_y = has_bias ? (e_b - e_y) : -1024;
    const int s2_max = has_bias ? std::clamp(14 + (e_y - e_b), 8, 20) : 14;

    int64_t sum_val = 0;
    int64_t sumsq_val = 0;
    for (int j = 0; j < n; ++j) {
        const int64_t v = x_row[j];
        sum_val += v;
        sumsq_val += v * v;
    }

    const float mean_q = static_cast<float>(sum_val) * inv_n;
    int64_t var_num = static_cast<int64_t>(n) * sumsq_val - sum_val * sum_val;
    if (var_num < 0) {
        var_num = 0;
    }
    const uint64_t vn_u = static_cast<uint64_t>(var_num);
    const float var_num_f = static_cast<float>(static_cast<uint32_t>(vn_u >> 32)) * 4294967296.0f +
        static_cast<float>(static_cast<uint32_t>(vn_u));
    const float g_std = scale_x / sqrtf(var_num_f * inv_n2_is2 + epsilon);

    const uint32_t bits = tool::float_bits(g_std);
    int e_std = static_cast<int>((bits >> 23) & 0xFF) - 126;
    int32_t m_row = static_cast<int32_t>((((bits >> 8) & 0x7FFF) | 0x8000) + 1) >> 1;
    if (m_row == 32768) {
        m_row = 16384;
        ++e_std;
    }

    const int s1_min = std::max(0, std::min(4 - e_std, kBitsPlus1));
    const int s_total = s_total_base - e_std;
    int s1;
    int s2;
    if (s_total >= 0) {
        s1 = std::max<int>(s1_min, s_total - s2_max);
        s1 = std::clamp(s1, 0, 31);
        s2 = std::clamp(s_total - s1, 0, 31);
        s1 = std::clamp(s_total - s2, 0, 31);
    } else {
        s1 = 0;
        s2 = std::max(s_total, -31);
    }

    const int32_t c_mean = tool::round(-mean_q * static_cast<float>(m_row));
    const int delta_b = (s2 >= 0 ? s2 : 0) + e_b_minus_y;

    for (int j = 0; j < n; ++j) {
        const int64_t p = static_cast<int64_t>(x_row[j]) * m_row + c_mean;
        const int64_t u = tool::shift_and_round<int64_t>(p, s1);
        const int64_t w_val = (w_ptr != nullptr) ? static_cast<int64_t>(w_ptr[j]) : 1;
        int64_t acc = u * w_val;
        if (s2 < 0) {
            const int lshift = -s2;
            const int64_t hi_lim = (INT64_C(1) << (61 - lshift)) - 1;
            const int64_t lo_lim = -(INT64_C(1) << (61 - lshift));
            if (acc > hi_lim) {
                acc = INT64_C(1) << 61;
            } else if (acc < lo_lim) {
                acc = -(INT64_C(1) << 61);
            } else {
                acc = static_cast<int64_t>(static_cast<uint64_t>(acc) << lshift);
            }
        }
        if (has_bias) {
            if (delta_b >= 0 && delta_b <= 14) {
                acc += static_cast<int64_t>(b_ptr[j]) * static_cast<int64_t>(1 << delta_b);
            } else if (delta_b > 14) {
                const int k = std::min(delta_b, 47);
                acc += static_cast<int64_t>(static_cast<uint64_t>(static_cast<int64_t>(b_ptr[j])) << k);
            } else {
                acc += tool::shift_and_round<int64_t>(static_cast<int64_t>(b_ptr[j]), -delta_b);
            }
        }
        T out_val = 0;
        tool::truncate(out_val, s2 >= 0 ? tool::shift_and_round<int64_t>(acc, s2) : acc);
        y_row[j] = out_val;
    }
}

template <typename T>
static void rmsnorm_quant_ref_row(
    T *y_row, const T *x_row, const T *w_ptr, int n, float epsilon, int e_x, int e_w, int e_y)
{
    constexpr int kBitsPlus1 = (sizeof(T) == 1) ? 9 : 17;
    const float inv_n = 1.0f / static_cast<float>(n);
    const float scale_x = dl::pow2_f32(e_x);
    const float inv_n_is2 = inv_n * (scale_x * scale_x);
    const int s_total_base = 15 - (e_w - e_y);

    uint64_t sumsq_val = 0;
    for (int j = 0; j < n; ++j) {
        const int64_t v = x_row[j];
        sumsq_val += static_cast<uint64_t>(v * v);
    }
    const float sumsq_f = static_cast<float>(static_cast<uint32_t>(sumsq_val >> 32)) * 4294967296.0f +
        static_cast<float>(static_cast<uint32_t>(sumsq_val));
    const float g_rms = scale_x / sqrtf(sumsq_f * inv_n_is2 + epsilon);

    const uint32_t bits = tool::float_bits(g_rms);
    int e_rms = static_cast<int>((bits >> 23) & 0xFF) - 126;
    int32_t m_row = static_cast<int32_t>((((bits >> 8) & 0x7FFF) | 0x8000) + 1) >> 1;
    if (m_row == 32768) {
        m_row = 16384;
        ++e_rms;
    }

    const int s1_min = std::max(0, std::min(4 - e_rms, kBitsPlus1));
    const int s_total = s_total_base - e_rms;
    int s1;
    int s2;
    if (s_total >= 0) {
        s1 = std::max<int>(s1_min, s_total - 14);
        s1 = std::clamp(s1, 0, 31);
        s2 = std::clamp(s_total - s1, 0, 31);
        s1 = std::clamp(s_total - s2, 0, 31);
    } else {
        s1 = 0;
        s2 = std::max(s_total, -31);
    }

    for (int j = 0; j < n; ++j) {
        const int64_t p = static_cast<int64_t>(x_row[j]) * m_row;
        const int64_t u = tool::shift_and_round<int64_t>(p, s1);
        int64_t acc = u * static_cast<int64_t>(w_ptr[j]);
        if (s2 < 0) {
            const int lshift = -s2;
            const int64_t hi_lim = (INT64_C(1) << (61 - lshift)) - 1;
            const int64_t lo_lim = -(INT64_C(1) << (61 - lshift));
            if (acc > hi_lim) {
                acc = INT64_C(1) << 61;
            } else if (acc < lo_lim) {
                acc = -(INT64_C(1) << 61);
            } else {
                acc = static_cast<int64_t>(static_cast<uint64_t>(acc) << lshift);
            }
        }
        T out_val = 0;
        tool::truncate(out_val, s2 >= 0 ? tool::shift_and_round<int64_t>(acc, s2) : acc);
        y_row[j] = out_val;
    }
}

template <typename T>
static void layernorm_double_ref_row(
    T *y_row, const T *x_row, const T *w_ptr, const T *b_ptr, int n, float epsilon, int e_x, int e_w, int e_b, int e_y);
template <typename T>
static void assert_tensor_within_lsb(TensorBase *ref, TensorBase *actual, int max_lsb);

TEST_CASE("Test dl module API: LayerNormalization extreme bias", "[op][norm][layer_normalization]")
{
    ESP_LOGI(TAG, "Test dl module API: LayerNormalization extreme bias");
    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    const struct {
        int outer;
        int inner;
    } shapes[] = {{4, 32}, {3, 37}, {2, 5}};

    // Covers negative delta_b (both small and >=16), normal [0,14], >14 (<32, 32..47, >47), and no-bias.
    const int bias_exps[] = {-40, -18, -6, 12, 30, 80};

    const struct {
        quant_type_t quant;
        dtype_t dtype;
        int e_x;
        int e_w;
        int e_y;
    } dtypes[] = {
        {QUANT_TYPE_SYMM_8BIT, DATA_TYPE_INT8, -5, -6, -5},
        {QUANT_TYPE_SYMM_16BIT, DATA_TYPE_INT16, -12, -13, -12},
    };

    for (const auto &sh : shapes) {
        for (const auto &dt : dtypes) {
            const std::vector<int> x_shape = {sh.outer, sh.inner};
            const std::vector<int> a_shape = {sh.inner};

            TensorBase *x = new TensorBase(x_shape, nullptr, dt.e_x, dt.dtype);
            TensorBase *w = new TensorBase(a_shape, nullptr, dt.e_w, dt.dtype);
            TensorBase *y = new TensorBase(x_shape, nullptr, dt.e_y, dt.dtype);
            TensorBase *y_ref = new TensorBase(x_shape, nullptr, dt.e_y, dt.dtype);
            TensorBase *y_dbl = new TensorBase(x_shape, nullptr, dt.e_y, dt.dtype);
            fill_test_pattern(x, 0x31415926);
            fill_test_pattern(w, 0x27182818);

            // 1. No-bias case (e_b_minus_y = -1024 sentinel must stay on PIE fast path)
            {
                module::LayerNormalization ln(-1, 1e-5f, "ln_nb", MODULE_NON_INPLACE, dt.quant);
                ln.run({x, w}, {y}, RUNTIME_MODE_SINGLE_CORE);
                for (int r = 0; r < sh.outer; ++r) {
                    if (dt.dtype == DATA_TYPE_INT8) {
                        layernorm_quant_ref_row<int8_t>(static_cast<int8_t *>(y_ref->get_element_ptr()) + r * sh.inner,
                                                        static_cast<const int8_t *>(x->get_element_ptr()) +
                                                            r * sh.inner,
                                                        static_cast<const int8_t *>(w->get_element_ptr()),
                                                        nullptr,
                                                        sh.inner,
                                                        1e-5f,
                                                        dt.e_x,
                                                        dt.e_w,
                                                        0,
                                                        dt.e_y);
                    } else {
                        layernorm_quant_ref_row<int16_t>(
                            static_cast<int16_t *>(y_ref->get_element_ptr()) + r * sh.inner,
                            static_cast<const int16_t *>(x->get_element_ptr()) + r * sh.inner,
                            static_cast<const int16_t *>(w->get_element_ptr()),
                            nullptr,
                            sh.inner,
                            1e-5f,
                            dt.e_x,
                            dt.e_w,
                            0,
                            dt.e_y);
                    }
                }
                TEST_ASSERT_EQUAL_MEMORY(y_ref->get_element_ptr(), y->get_element_ptr(), y->get_bytes());
            }

            // 2. Extreme & normal bias exponent cases
            for (int e_b : bias_exps) {
                TensorBase *b = new TensorBase(a_shape, nullptr, e_b, dt.dtype);
                fill_test_pattern(b, 0x16180339u ^ static_cast<uint32_t>(e_b + 100));
                // Ensure a zero bias lane exists so saturation check also verifies b[j] == 0 preservation.
                if (dt.dtype == DATA_TYPE_INT8) {
                    static_cast<int8_t *>(b->get_element_ptr())[0] = 0;
                } else {
                    static_cast<int16_t *>(b->get_element_ptr())[0] = 0;
                }

                module::LayerNormalization ln(-1, 1e-5f, "ln_eb", MODULE_NON_INPLACE, dt.quant);
                ln.run({x, w, b}, {y}, RUNTIME_MODE_SINGLE_CORE);

                for (int r = 0; r < sh.outer; ++r) {
                    const int off = r * sh.inner;
                    if (dt.dtype == DATA_TYPE_INT8) {
                        auto *xr = static_cast<const int8_t *>(x->get_element_ptr()) + off;
                        auto *wp = static_cast<const int8_t *>(w->get_element_ptr());
                        auto *bp = static_cast<const int8_t *>(b->get_element_ptr());
                        layernorm_quant_ref_row<int8_t>(static_cast<int8_t *>(y_ref->get_element_ptr()) + off,
                                                        xr,
                                                        wp,
                                                        bp,
                                                        sh.inner,
                                                        1e-5f,
                                                        dt.e_x,
                                                        dt.e_w,
                                                        e_b,
                                                        dt.e_y);
                        layernorm_double_ref_row<int8_t>(static_cast<int8_t *>(y_dbl->get_element_ptr()) + off,
                                                         xr,
                                                         wp,
                                                         bp,
                                                         sh.inner,
                                                         1e-5f,
                                                         dt.e_x,
                                                         dt.e_w,
                                                         e_b,
                                                         dt.e_y);
                    } else {
                        auto *xr = static_cast<const int16_t *>(x->get_element_ptr()) + off;
                        auto *wp = static_cast<const int16_t *>(w->get_element_ptr());
                        auto *bp = static_cast<const int16_t *>(b->get_element_ptr());
                        layernorm_quant_ref_row<int16_t>(static_cast<int16_t *>(y_ref->get_element_ptr()) + off,
                                                         xr,
                                                         wp,
                                                         bp,
                                                         sh.inner,
                                                         1e-5f,
                                                         dt.e_x,
                                                         dt.e_w,
                                                         e_b,
                                                         dt.e_y);
                        layernorm_double_ref_row<int16_t>(static_cast<int16_t *>(y_dbl->get_element_ptr()) + off,
                                                          xr,
                                                          wp,
                                                          bp,
                                                          sh.inner,
                                                          1e-5f,
                                                          dt.e_x,
                                                          dt.e_w,
                                                          e_b,
                                                          dt.e_y);
                    }
                }
                TEST_ASSERT_EQUAL_MEMORY(y_ref->get_element_ptr(), y->get_element_ptr(), y->get_bytes());
                // Independent double-precision check (O-41: does not share kernel shift formulas).
                // Stage-1 u rounding (<=0.5 LSB) scales by |w| / 2^s2: at s2_max = 8 (when e_b > e_y),
                // int16 worst-case is 0.5 * 32768 / 256 = 64 LSB (+3 LSB for g_std/stage-2 rounding).
                if (dt.dtype == DATA_TYPE_INT8) {
                    assert_tensor_within_lsb<int8_t>(y_dbl, y, 2);
                } else {
                    assert_tensor_within_lsb<int16_t>(y_dbl, y, (e_b > dt.e_y) ? 68 : 3);
                }
                delete b;
            }

            delete x;
            delete w;
            delete y;
            delete y_ref;
            delete y_dbl;
        }
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

template <typename T>
static void rmsnorm_f32w_ref_row(T *y_row, const T *x_row, const float *w_ptr, int n, float epsilon, int e_x, int e_y)
{
    uint64_t sumsq_val = 0;
    for (int j = 0; j < n; ++j) {
        const int64_t v = x_row[j];
        sumsq_val += static_cast<uint64_t>(v * v);
    }
    const float sumsq_f = static_cast<float>(static_cast<uint32_t>(sumsq_val >> 32)) * 4294967296.0f +
        static_cast<float>(static_cast<uint32_t>(sumsq_val));
    const float sx = dl::pow2_f32(e_x);
    const float inv_n_is2 = (1.0f / static_cast<float>(n)) * (sx * sx);
    const float rms_gain = dl::pow2_f32(e_x - e_y) / sqrtf(sumsq_f * inv_n_is2 + epsilon);
    for (int j = 0; j < n; ++j) {
        y_row[j] = tool::round_and_saturate<T>((static_cast<float>(x_row[j]) * rms_gain) * w_ptr[j]);
    }
}

TEST_CASE("Test dl module API: RMSNormalization legacy f32 scale", "[op][norm][rms_normalization]")
{
    ESP_LOGI(TAG, "Test dl module API: RMSNormalization legacy f32 scale");

    // Warm up dual-core worker task before heap accounting.
    {
        TensorBase *wx = new TensorBase({4, 16}, nullptr, -5, DATA_TYPE_INT8);
        TensorBase *ws = new TensorBase({16}, nullptr, 0, DATA_TYPE_FLOAT);
        TensorBase *wy = new TensorBase({4, 16}, nullptr, -5, DATA_TYPE_INT8);
        module::RMSNormalization wrms(-1, 1e-5f, "rms_warmup", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        wrms.run({wx, ws}, {wy}, RUNTIME_MODE_MULTI_CORE);
        delete wx;
        delete ws;
        delete wy;
    }

    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // Covers 16B-aligned, unaligned + tail, pure tail (n<4), and >63-block s16 XACC chunking (n=523).
    const struct {
        int outer;
        int inner;
    } shapes[] = {{4, 64}, {5, 37}, {3, 3}, {2, 523}};

    const struct {
        quant_type_t quant;
        dtype_t dtype;
        int e_x;
        int e_y;
    } configs[] = {
        {QUANT_TYPE_SYMM_8BIT, DATA_TYPE_INT8, -5, -4},
        {QUANT_TYPE_SYMM_8BIT, DATA_TYPE_INT8, -4, -6},
        {QUANT_TYPE_SYMM_16BIT, DATA_TYPE_INT16, -12, -11},
        {QUANT_TYPE_SYMM_16BIT, DATA_TYPE_INT16, -11, -13},
    };

    for (const auto &sh : shapes) {
        for (const auto &cfg : configs) {
            const std::vector<int> x_shape = {sh.outer, sh.inner};
            const std::vector<int> w_shape = {sh.inner};

            TensorBase *x_src = new TensorBase(x_shape, nullptr, cfg.e_x, cfg.dtype);
            TensorBase *w_f32 = new TensorBase(w_shape, nullptr, 0, DATA_TYPE_FLOAT);
            fill_test_pattern(x_src, 0xabcdef01u);
            fill_test_pattern(w_f32, 0x13579bdfu);
            // Zero out last row to cover all-zero input (epsilon guard).
            const size_t row_bytes = static_cast<size_t>(sh.inner) * dtype_sizeof(cfg.dtype);
            memset(static_cast<uint8_t *>(x_src->get_element_ptr()) + (sh.outer - 1) * row_bytes, 0, row_bytes);

            TensorBase *y_ref = new TensorBase(x_shape, nullptr, cfg.e_y, cfg.dtype);
            for (int r = 0; r < sh.outer; ++r) {
                if (cfg.dtype == DATA_TYPE_INT8) {
                    rmsnorm_f32w_ref_row<int8_t>(static_cast<int8_t *>(y_ref->get_element_ptr()) + r * sh.inner,
                                                 static_cast<const int8_t *>(x_src->get_element_ptr()) + r * sh.inner,
                                                 static_cast<const float *>(w_f32->get_element_ptr()),
                                                 sh.inner,
                                                 1e-5f,
                                                 cfg.e_x,
                                                 cfg.e_y);
                } else {
                    rmsnorm_f32w_ref_row<int16_t>(static_cast<int16_t *>(y_ref->get_element_ptr()) + r * sh.inner,
                                                  static_cast<const int16_t *>(x_src->get_element_ptr()) + r * sh.inner,
                                                  static_cast<const float *>(w_f32->get_element_ptr()),
                                                  sh.inner,
                                                  1e-5f,
                                                  cfg.e_x,
                                                  cfg.e_y);
                }
            }

            TensorBase *y_serial = new TensorBase(x_shape, nullptr, cfg.e_y, cfg.dtype);
            TensorBase *y_dual = new TensorBase(x_shape, nullptr, cfg.e_y, cfg.dtype);
            TensorBase *x_inplace = new TensorBase(x_shape, nullptr, cfg.e_x, cfg.dtype);
            memcpy(x_inplace->get_element_ptr(), x_src->get_element_ptr(), x_src->get_bytes());

            module::RMSNormalization rms(-1, 1e-5f, "rms_f32w", MODULE_NON_INPLACE, cfg.quant);
            rms.run({x_src, w_f32}, {y_serial}, RUNTIME_MODE_SINGLE_CORE);
            rms.run({x_src, w_f32}, {y_dual}, RUNTIME_MODE_MULTI_CORE);

            // In-place aliasing check (x and y share buffer)
            TensorBase y_alias(x_shape, x_inplace->get_element_ptr(), cfg.e_y, cfg.dtype, false);
            rms.run({x_inplace, w_f32}, {&y_alias}, RUNTIME_MODE_MULTI_CORE);

            TEST_ASSERT_EQUAL(false, tensor_is_uniform(y_serial));
            TEST_ASSERT_EQUAL_MEMORY(y_ref->get_element_ptr(), y_serial->get_element_ptr(), y_ref->get_bytes());
            TEST_ASSERT_EQUAL_MEMORY(y_serial->get_element_ptr(), y_dual->get_element_ptr(), y_serial->get_bytes());
            TEST_ASSERT_EQUAL_MEMORY(y_serial->get_element_ptr(), y_alias.get_element_ptr(), y_serial->get_bytes());

            delete x_src;
            delete w_f32;
            delete y_ref;
            delete y_serial;
            delete y_dual;
            delete x_inplace;
        }
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

// Independent double-precision reference for LayerNormalization (no kernel shift-formula sharing).
template <typename T>
static void layernorm_double_ref_row(
    T *y_row, const T *x_row, const T *w_ptr, const T *b_ptr, int n, float epsilon, int e_x, int e_w, int e_b, int e_y)
{
    const double sx = std::ldexp(1.0, e_x);
    const double sw = w_ptr ? std::ldexp(1.0, e_w) : 1.0;
    const double sb = b_ptr ? std::ldexp(1.0, e_b) : 0.0;
    const double inv_sy = std::ldexp(1.0, -e_y);

    double mean = 0.0;
    for (int j = 0; j < n; ++j) {
        mean += static_cast<double>(x_row[j]) * sx;
    }
    mean /= static_cast<double>(n);

    double var = 0.0;
    for (int j = 0; j < n; ++j) {
        const double d = static_cast<double>(x_row[j]) * sx - mean;
        var += d * d;
    }
    var /= static_cast<double>(n);
    const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(epsilon));

    constexpr int64_t kMin = (sizeof(T) == 1) ? -128 : -32768;
    constexpr int64_t kMax = (sizeof(T) == 1) ? 127 : 32767;
    for (int j = 0; j < n; ++j) {
        const double x_val = static_cast<double>(x_row[j]) * sx;
        const double w_val = w_ptr ? static_cast<double>(w_ptr[j]) * sw : 1.0;
        const double b_val = b_ptr ? static_cast<double>(b_ptr[j]) * sb : 0.0;
        const double q = std::clamp(
            ((x_val - mean) * inv_std * w_val + b_val) * inv_sy, static_cast<double>(kMin), static_cast<double>(kMax));
        const int64_t r = static_cast<int64_t>(std::llround(q));
        y_row[j] = static_cast<T>(std::clamp<int64_t>(r, kMin, kMax));
    }
}

// Independent double-precision reference for RMSNormalization (no kernel shift-formula sharing).
template <typename T>
static void rmsnorm_double_ref_row(
    T *y_row, const T *x_row, const T *w_ptr, int n, float epsilon, int e_x, int e_w, int e_y)
{
    const double sx = std::ldexp(1.0, e_x);
    const double sw = std::ldexp(1.0, e_w);
    const double inv_sy = std::ldexp(1.0, -e_y);

    double mean_sq = 0.0;
    for (int j = 0; j < n; ++j) {
        const double v = static_cast<double>(x_row[j]) * sx;
        mean_sq += v * v;
    }
    mean_sq /= static_cast<double>(n);
    const double inv_rms = 1.0 / std::sqrt(mean_sq + static_cast<double>(epsilon));

    constexpr int64_t kMin = (sizeof(T) == 1) ? -128 : -32768;
    constexpr int64_t kMax = (sizeof(T) == 1) ? 127 : 32767;
    for (int j = 0; j < n; ++j) {
        const double x_val = static_cast<double>(x_row[j]) * sx;
        const double w_val = static_cast<double>(w_ptr[j]) * sw;
        const double q =
            std::clamp((x_val * inv_rms * w_val) * inv_sy, static_cast<double>(kMin), static_cast<double>(kMax));
        const int64_t r = static_cast<int64_t>(std::llround(q));
        y_row[j] = static_cast<T>(std::clamp<int64_t>(r, kMin, kMax));
    }
}

template <typename T>
static void assert_tensor_within_lsb(TensorBase *ref, TensorBase *actual, int max_lsb)
{
    const int n = ref->get_size();
    const T *r = static_cast<const T *>(ref->get_element_ptr());
    const T *a = static_cast<const T *>(actual->get_element_ptr());
    for (int i = 0; i < n; ++i) {
        const int diff = std::abs(static_cast<int>(a[i]) - static_cast<int>(r[i]));
        TEST_ASSERT_LESS_OR_EQUAL_INT(max_lsb, diff);
    }
}

TEST_CASE("Test dl module API: LayerNormalization no-scale (CB-02) & double ref", "[op][norm][layer_normalization]")
{
    ESP_LOGI(TAG, "Test dl module API: LayerNormalization no-scale (CB-02) & double ref");

    // Warm up dual-core worker task before heap accounting.
    {
        TensorBase wx({4, 16}, nullptr, -5, DATA_TYPE_INT8);
        TensorBase wy({4, 16}, nullptr, -5, DATA_TYPE_INT8);
        module::LayerNormalization wln(-1, 1e-5f, "ln_ns_warmup", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        wln.run({&wx}, {&wy}, RUNTIME_MODE_MULTI_CORE);
    }

    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    const struct {
        int outer;
        int inner;
    } shapes[] = {{4, 32}, {3, 37}, {2, 5}};

    const struct {
        quant_type_t quant;
        dtype_t dtype;
        int e_x;
        int e_b;
        int e_y;
    } dtypes[] = {
        {QUANT_TYPE_SYMM_8BIT, DATA_TYPE_INT8, -5, -5, -5},
        {QUANT_TYPE_SYMM_8BIT, DATA_TYPE_INT8, -5, -6, -6},
        {QUANT_TYPE_SYMM_16BIT, DATA_TYPE_INT16, -12, -12, -12},
        {QUANT_TYPE_SYMM_16BIT, DATA_TYPE_INT16, -12, -13, -13},
    };

    for (const auto &sh : shapes) {
        for (const auto &dt : dtypes) {
            const std::vector<int> x_shape = {sh.outer, sh.inner};
            const std::vector<int> a_shape = {sh.inner};

            TensorBase *x = new TensorBase(x_shape, nullptr, dt.e_x, dt.dtype);
            TensorBase *b = new TensorBase(a_shape, nullptr, dt.e_b, dt.dtype);
            TensorBase *y_sc = new TensorBase(x_shape, nullptr, dt.e_y, dt.dtype);
            TensorBase *y_mc = new TensorBase(x_shape, nullptr, dt.e_y, dt.dtype);
            TensorBase *y_ref = new TensorBase(x_shape, nullptr, dt.e_y, dt.dtype);
            fill_test_pattern(x, 0x2468ace1u);
            fill_test_pattern(b, 0x13579bdfu);

            // 1. No-scale, no-bias via module API (1 input)
            {
                module::LayerNormalization ln(-1, 1e-5f, "ln_noscale", MODULE_NON_INPLACE, dt.quant);
                ln.run({x}, {y_sc}, RUNTIME_MODE_SINGLE_CORE);
                ln.run({x}, {y_mc}, RUNTIME_MODE_MULTI_CORE);
                for (int r = 0; r < sh.outer; ++r) {
                    if (dt.dtype == DATA_TYPE_INT8) {
                        layernorm_double_ref_row<int8_t>(static_cast<int8_t *>(y_ref->get_element_ptr()) + r * sh.inner,
                                                         static_cast<const int8_t *>(x->get_element_ptr()) +
                                                             r * sh.inner,
                                                         nullptr,
                                                         nullptr,
                                                         sh.inner,
                                                         1e-5f,
                                                         dt.e_x,
                                                         0,
                                                         0,
                                                         dt.e_y);
                    } else {
                        layernorm_double_ref_row<int16_t>(
                            static_cast<int16_t *>(y_ref->get_element_ptr()) + r * sh.inner,
                            static_cast<const int16_t *>(x->get_element_ptr()) + r * sh.inner,
                            nullptr,
                            nullptr,
                            sh.inner,
                            1e-5f,
                            dt.e_x,
                            0,
                            0,
                            dt.e_y);
                    }
                }
                TEST_ASSERT_EQUAL(false, tensor_is_uniform(y_sc));
                TEST_ASSERT_EQUAL_MEMORY(y_sc->get_element_ptr(), y_mc->get_element_ptr(), y_sc->get_bytes());
                if (dt.dtype == DATA_TYPE_INT8) {
                    assert_tensor_within_lsb<int8_t>(y_ref, y_sc, 1);
                } else {
                    assert_tensor_within_lsb<int16_t>(y_ref, y_sc, 1);
                }
            }

            // 2. No-scale, with bias via base::LayerNormalization directly
            {
                base::LayerNormalization ln_base(-1, 1e-5f);
                ln_base(x, nullptr, b, y_sc, RUNTIME_MODE_SINGLE_CORE);
                ln_base(x, nullptr, b, y_mc, RUNTIME_MODE_MULTI_CORE);
                for (int r = 0; r < sh.outer; ++r) {
                    if (dt.dtype == DATA_TYPE_INT8) {
                        layernorm_double_ref_row<int8_t>(static_cast<int8_t *>(y_ref->get_element_ptr()) + r * sh.inner,
                                                         static_cast<const int8_t *>(x->get_element_ptr()) +
                                                             r * sh.inner,
                                                         nullptr,
                                                         static_cast<const int8_t *>(b->get_element_ptr()),
                                                         sh.inner,
                                                         1e-5f,
                                                         dt.e_x,
                                                         0,
                                                         dt.e_b,
                                                         dt.e_y);
                    } else {
                        layernorm_double_ref_row<int16_t>(
                            static_cast<int16_t *>(y_ref->get_element_ptr()) + r * sh.inner,
                            static_cast<const int16_t *>(x->get_element_ptr()) + r * sh.inner,
                            nullptr,
                            static_cast<const int16_t *>(b->get_element_ptr()),
                            sh.inner,
                            1e-5f,
                            dt.e_x,
                            0,
                            dt.e_b,
                            dt.e_y);
                    }
                }
                TEST_ASSERT_EQUAL(false, tensor_is_uniform(y_sc));
                TEST_ASSERT_EQUAL_MEMORY(y_sc->get_element_ptr(), y_mc->get_element_ptr(), y_sc->get_bytes());
                if (dt.dtype == DATA_TYPE_INT8) {
                    assert_tensor_within_lsb<int8_t>(y_ref, y_sc, 1);
                } else {
                    assert_tensor_within_lsb<int16_t>(y_ref, y_sc, 1);
                }
            }

            delete x;
            delete b;
            delete y_sc;
            delete y_mc;
            delete y_ref;
        }
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

TEST_CASE("Test dl module API: int8 LayerNorm & RMSNorm s2 < 8 (CB-03)",
          "[op][norm][layer_normalization][rms_normalization]")
{
    ESP_LOGI(TAG, "Test dl module API: int8 LayerNorm & RMSNorm s2 < 8 (CB-03)");
    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    const int inner_lens[] = {32, 37, 5};

    // 1. LayerNorm constant rows (e_std > 0 -> s_total = 7 or 0 -> s2 < 8).
    //    Correct output for a constant row is bias (non-zero), whereas buggy s2-8 shift produced all zeros.
    const struct {
        int e_x;
        int e_w;
        int e_b;
        int e_y;
        float eps;
    } const_ln_cases[] = {
        {-1, -5, -5, -5, 1e-5f},  // s_total = 7, delta_b = 7
        {-5, -5, -5, -5, 1e-12f}, // s_total = 0, delta_b = 0 (also tests delta_b == 0 shift boundary!)
        {-1, -5, -12, -5, 1e-5f}, // s_total = 7, e_b - e_y = -7 -> delta_b == 0
    };

    for (int n : inner_lens) {
        for (const auto &c : const_ln_cases) {
            TensorBase *x = new TensorBase({3, n}, nullptr, c.e_x, DATA_TYPE_INT8);
            TensorBase *w = new TensorBase({n}, nullptr, c.e_w, DATA_TYPE_INT8);
            TensorBase *b = new TensorBase({n}, nullptr, c.e_b, DATA_TYPE_INT8);
            TensorBase *y_b = new TensorBase({3, n}, nullptr, c.e_y, DATA_TYPE_INT8);
            TensorBase *y_nb = new TensorBase({3, n}, nullptr, c.e_y, DATA_TYPE_INT8);
            TensorBase *y_ref = new TensorBase({3, n}, nullptr, c.e_y, DATA_TYPE_INT8);

            // Row 0: all 42; Row 1: all -17; Row 2: all 0
            int8_t *xp = static_cast<int8_t *>(x->get_element_ptr());
            for (int j = 0; j < n; ++j) {
                xp[0 * n + j] = 42;
                xp[1 * n + j] = -17;
                xp[2 * n + j] = 0;
            }
            fill_test_pattern(w, 0x11223344u);
            fill_test_pattern(b, 0x55667788u);
            // Guarantee visibly non-zero bias values.
            static_cast<int8_t *>(b->get_element_ptr())[0] = 64;
            static_cast<int8_t *>(b->get_element_ptr())[n - 1] = -48;

            module::LayerNormalization ln(-1, c.eps, "ln_s2_const", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
            ln.run({x, w, b}, {y_b}, RUNTIME_MODE_SINGLE_CORE);
            ln.run({x, w}, {y_nb}, RUNTIME_MODE_SINGLE_CORE);

            for (int r = 0; r < 3; ++r) {
                layernorm_double_ref_row<int8_t>(static_cast<int8_t *>(y_ref->get_element_ptr()) + r * n,
                                                 xp + r * n,
                                                 static_cast<const int8_t *>(w->get_element_ptr()),
                                                 static_cast<const int8_t *>(b->get_element_ptr()),
                                                 n,
                                                 c.eps,
                                                 c.e_x,
                                                 c.e_w,
                                                 c.e_b,
                                                 c.e_y);
            }
            assert_tensor_within_lsb<int8_t>(y_ref, y_b, 1);
            // When e_b == e_y, constant row must equal bias (definitely not 0!).
            if (c.e_b == c.e_y) {
                TEST_ASSERT_EQUAL_INT8(64, static_cast<const int8_t *>(y_b->get_element_ptr())[0]);
                TEST_ASSERT_EQUAL_INT8(-48, static_cast<const int8_t *>(y_b->get_element_ptr())[n - 1]);
            }
            // No-bias constant row must be all zeros (no sentinel pointer dereference).
            for (int i = 0; i < 3 * n; ++i) {
                TEST_ASSERT_EQUAL_INT8(0, static_cast<const int8_t *>(y_nb->get_element_ptr())[i]);
            }

            delete x;
            delete w;
            delete b;
            delete y_b;
            delete y_nb;
            delete y_ref;
        }
    }

    // 2. Normal-variance rows with large e_w - e_y >= 6 (forces s2 < 8 in both LayerNorm and RMSNorm).
    const int ew_minus_ey_list[] = {6, 8};
    for (int n : inner_lens) {
        for (int diff : ew_minus_ey_list) {
            const int e_x = -5;
            const int e_y = -10;
            const int e_w = e_y + diff;

            TensorBase *x = new TensorBase({4, n}, nullptr, e_x, DATA_TYPE_INT8);
            TensorBase *w = new TensorBase({n}, nullptr, e_w, DATA_TYPE_INT8);
            TensorBase *b = new TensorBase({n}, nullptr, e_y, DATA_TYPE_INT8);
            TensorBase *y_sc = new TensorBase({4, n}, nullptr, e_y, DATA_TYPE_INT8);
            TensorBase *y_mc = new TensorBase({4, n}, nullptr, e_y, DATA_TYPE_INT8);
            TensorBase *y_ref = new TensorBase({4, n}, nullptr, e_y, DATA_TYPE_INT8);

            fill_test_pattern(x, 0xdeadbeefu);
            // Keep weights small so output stays inside int8 range and non-zero.
            int8_t *wp = static_cast<int8_t *>(w->get_element_ptr());
            for (int j = 0; j < n; ++j) {
                wp[j] = static_cast<int8_t>((j % 5) - 2);
                if (wp[j] == 0) {
                    wp[j] = 1;
                }
            }
            fill_test_pattern(b, 0xfeedfaceu);

            // LayerNorm with large e_w - e_y
            {
                module::LayerNormalization ln(-1, 1e-5f, "ln_s2_ew", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
                ln.run({x, w, b}, {y_sc}, RUNTIME_MODE_SINGLE_CORE);
                ln.run({x, w, b}, {y_mc}, RUNTIME_MODE_MULTI_CORE);
                for (int r = 0; r < 4; ++r) {
                    layernorm_double_ref_row<int8_t>(static_cast<int8_t *>(y_ref->get_element_ptr()) + r * n,
                                                     static_cast<const int8_t *>(x->get_element_ptr()) + r * n,
                                                     wp,
                                                     static_cast<const int8_t *>(b->get_element_ptr()),
                                                     n,
                                                     1e-5f,
                                                     e_x,
                                                     e_w,
                                                     e_y,
                                                     e_y);
                }
                TEST_ASSERT_EQUAL(false, tensor_is_uniform(y_sc));
                TEST_ASSERT_EQUAL_MEMORY(y_sc->get_element_ptr(), y_mc->get_element_ptr(), y_sc->get_bytes());
                assert_tensor_within_lsb<int8_t>(y_ref, y_sc, 2);
            }

            // RMSNorm with large e_w - e_y (int8 scale)
            {
                module::RMSNormalization rms(-1, 1e-5f, "rms_s2_ew", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
                rms.run({x, w}, {y_sc}, RUNTIME_MODE_SINGLE_CORE);
                rms.run({x, w}, {y_mc}, RUNTIME_MODE_MULTI_CORE);
                for (int r = 0; r < 4; ++r) {
                    rmsnorm_double_ref_row<int8_t>(static_cast<int8_t *>(y_ref->get_element_ptr()) + r * n,
                                                   static_cast<const int8_t *>(x->get_element_ptr()) + r * n,
                                                   wp,
                                                   n,
                                                   1e-5f,
                                                   e_x,
                                                   e_w,
                                                   e_y);
                }
                TEST_ASSERT_EQUAL(false, tensor_is_uniform(y_sc));
                TEST_ASSERT_EQUAL_MEMORY(y_sc->get_element_ptr(), y_mc->get_element_ptr(), y_sc->get_bytes());
                assert_tensor_within_lsb<int8_t>(y_ref, y_sc, 2);
            }

            delete x;
            delete w;
            delete b;
            delete y_sc;
            delete y_mc;
            delete y_ref;
        }
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

TEST_CASE("Test dl module API: Norm scale/bias size guard (X-01)", "[op][norm][layer_normalization][rms_normalization]")
{
    ESP_LOGI(TAG, "Test dl module API: Norm scale/bias size guard (X-01)");
    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    {
        TensorBase x({2, 16}, nullptr, -5, DATA_TYPE_INT8);
        TensorBase sc_short({8}, nullptr, -5, DATA_TYPE_INT8);
        TensorBase sc_ok({16}, nullptr, -5, DATA_TYPE_INT8);
        TensorBase bi_short({12}, nullptr, -5, DATA_TYPE_INT8);
        TensorBase y({2, 16}, nullptr, -5, DATA_TYPE_INT8);
        fill_test_pattern(&x, 0x1234u);
        fill_test_pattern(&sc_short, 0x5678u);
        fill_test_pattern(&sc_ok, 0x9abcu);
        fill_test_pattern(&bi_short, 0xdef0u);

        std::memset(y.get_element_ptr(), 0x5A, y.get_bytes());
        base::RMSNormalization rms(-1, 1e-5f);
        rms(&x, &sc_short, &y, RUNTIME_MODE_SINGLE_CORE);
        for (int i = 0; i < y.get_size(); ++i) {
            TEST_ASSERT_EQUAL_UINT8(0x5A, static_cast<const uint8_t *>(y.get_element_ptr())[i]);
        }

        base::LayerNormalization ln(-1, 1e-5f);
        ln(&x, &sc_short, nullptr, &y, RUNTIME_MODE_SINGLE_CORE);
        ln(&x, &sc_ok, &bi_short, &y, RUNTIME_MODE_SINGLE_CORE);
        ln(&x, nullptr, &bi_short, &y, RUNTIME_MODE_SINGLE_CORE);
        for (int i = 0; i < y.get_size(); ++i) {
            TEST_ASSERT_EQUAL_UINT8(0x5A, static_cast<const uint8_t *>(y.get_element_ptr())[i]);
        }
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

TEST_CASE("Test dl module API: LayerNorm & RMSNorm s_total < s1_min and s_total < 0 (B-04)",
          "[op][norm][layer_normalization][rms_normalization]")
{
    ESP_LOGI(TAG, "Test dl module API: LayerNorm & RMSNorm s_total < s1_min and s_total < 0 (B-04)");
    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // Sparse low-variance rows forcing s_total < 0 (exact left shift cold path in C / P4 / S3).
    const struct {
        int outer;
        int inner;
    } shapes[] = {{4, 32}, {3, 37}, {2, 5}};

    for (const auto &sh : shapes) {
        const std::vector<int> x_shape = {sh.outer, sh.inner};
        const std::vector<int> a_shape = {sh.inner};

        // INT16: e_x = -10, e_w = 0, e_b = -14, e_y = -14 -> s_total_base = 1; sparse row -> s_total < 0
        {
            TensorBase *x = new TensorBase(x_shape, nullptr, -10, DATA_TYPE_INT16);
            TensorBase *w = new TensorBase(a_shape, nullptr, 0, DATA_TYPE_INT16);
            TensorBase *b = new TensorBase(a_shape, nullptr, -14, DATA_TYPE_INT16);
            TensorBase *y_sc = new TensorBase(x_shape, nullptr, -14, DATA_TYPE_INT16);
            TensorBase *y_mc = new TensorBase(x_shape, nullptr, -14, DATA_TYPE_INT16);
            TensorBase *y_ref = new TensorBase(x_shape, nullptr, -14, DATA_TYPE_INT16);

            std::memset(x->get_element_ptr(), 0, x->get_bytes());
            auto *xp = static_cast<int16_t *>(x->get_element_ptr());
            auto *wp = static_cast<int16_t *>(w->get_element_ptr());
            auto *bp = static_cast<int16_t *>(b->get_element_ptr());
            for (int r = 0; r < sh.outer; ++r) {
                xp[r * sh.inner + 0] = 1;
                xp[r * sh.inner + 1] = -1;
            }
            for (int j = 0; j < sh.inner; ++j) {
                wp[j] = 1;
                bp[j] = static_cast<int16_t>((j % 7) - 3);
            }

            // LayerNorm with scale & bias
            module::LayerNormalization ln(-1, 1e-12f, "ln_neg_st", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
            ln.run({x, w, b}, {y_sc}, RUNTIME_MODE_SINGLE_CORE);
            ln.run({x, w, b}, {y_mc}, RUNTIME_MODE_MULTI_CORE);
            for (int r = 0; r < sh.outer; ++r) {
                layernorm_double_ref_row<int16_t>(static_cast<int16_t *>(y_ref->get_element_ptr()) + r * sh.inner,
                                                  xp + r * sh.inner,
                                                  wp,
                                                  bp,
                                                  sh.inner,
                                                  1e-12f,
                                                  -10,
                                                  0,
                                                  -14,
                                                  -14);
            }
            TEST_ASSERT_EQUAL_MEMORY(y_sc->get_element_ptr(), y_mc->get_element_ptr(), y_sc->get_bytes());
            assert_tensor_within_lsb<int16_t>(y_ref, y_sc, 2);

            // RMSNorm with int16 scale
            module::RMSNormalization rms(-1, 1e-12f, "rms_neg_st", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
            rms.run({x, w}, {y_sc}, RUNTIME_MODE_SINGLE_CORE);
            rms.run({x, w}, {y_mc}, RUNTIME_MODE_MULTI_CORE);
            for (int r = 0; r < sh.outer; ++r) {
                rmsnorm_double_ref_row<int16_t>(static_cast<int16_t *>(y_ref->get_element_ptr()) + r * sh.inner,
                                                xp + r * sh.inner,
                                                wp,
                                                sh.inner,
                                                1e-12f,
                                                -10,
                                                0,
                                                -14);
            }
            TEST_ASSERT_EQUAL_MEMORY(y_sc->get_element_ptr(), y_mc->get_element_ptr(), y_sc->get_bytes());
            assert_tensor_within_lsb<int16_t>(y_ref, y_sc, 2);

            delete x;
            delete w;
            delete b;
            delete y_sc;
            delete y_mc;
            delete y_ref;
        }

        // INT8: e_x = -8, e_w = 14, e_b = -8, e_y = -8 -> s_total_base = -7; with x = {127, -127, 1, -1, 0...},
        // e_std in [-6, -4] gives s1_min >= 8 and s_total in [-3, -1] < 0, so lane 2/3 separates new (127/-127)
        // from old s1 = s1_min clamping (~40..65, unsaturated).
        {
            TensorBase *x = new TensorBase(x_shape, nullptr, -8, DATA_TYPE_INT8);
            TensorBase *w = new TensorBase(a_shape, nullptr, 14, DATA_TYPE_INT8);
            TensorBase *b = new TensorBase(a_shape, nullptr, -8, DATA_TYPE_INT8);
            TensorBase *y_sc = new TensorBase(x_shape, nullptr, -8, DATA_TYPE_INT8);
            TensorBase *y_mc = new TensorBase(x_shape, nullptr, -8, DATA_TYPE_INT8);
            TensorBase *y_ref = new TensorBase(x_shape, nullptr, -8, DATA_TYPE_INT8);

            std::memset(x->get_element_ptr(), 0, x->get_bytes());
            auto *xp = static_cast<int8_t *>(x->get_element_ptr());
            auto *wp = static_cast<int8_t *>(w->get_element_ptr());
            auto *bp = static_cast<int8_t *>(b->get_element_ptr());
            for (int r = 0; r < sh.outer; ++r) {
                xp[r * sh.inner + 0] = 127;
                xp[r * sh.inner + 1] = -127;
                xp[r * sh.inner + 2] = 1;
                xp[r * sh.inner + 3] = -1;
            }
            for (int j = 0; j < sh.inner; ++j) {
                wp[j] = 1;
                bp[j] = static_cast<int8_t>((j % 7) - 3);
            }

            module::LayerNormalization ln(-1, 1e-12f, "ln_neg_st_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
            ln.run({x, w, b}, {y_sc}, RUNTIME_MODE_SINGLE_CORE);
            ln.run({x, w, b}, {y_mc}, RUNTIME_MODE_MULTI_CORE);
            for (int r = 0; r < sh.outer; ++r) {
                layernorm_double_ref_row<int8_t>(static_cast<int8_t *>(y_ref->get_element_ptr()) + r * sh.inner,
                                                 xp + r * sh.inner,
                                                 wp,
                                                 bp,
                                                 sh.inner,
                                                 1e-12f,
                                                 -8,
                                                 14,
                                                 -8,
                                                 -8);
            }
            TEST_ASSERT_EQUAL_MEMORY(y_sc->get_element_ptr(), y_mc->get_element_ptr(), y_sc->get_bytes());
            assert_tensor_within_lsb<int8_t>(y_ref, y_sc, 2);

            module::RMSNormalization rms(-1, 1e-12f, "rms_neg_st_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
            rms.run({x, w}, {y_sc}, RUNTIME_MODE_SINGLE_CORE);
            rms.run({x, w}, {y_mc}, RUNTIME_MODE_MULTI_CORE);
            for (int r = 0; r < sh.outer; ++r) {
                rmsnorm_double_ref_row<int8_t>(static_cast<int8_t *>(y_ref->get_element_ptr()) + r * sh.inner,
                                               xp + r * sh.inner,
                                               wp,
                                               sh.inner,
                                               1e-12f,
                                               -8,
                                               14,
                                               -8);
            }
            TEST_ASSERT_EQUAL_MEMORY(y_sc->get_element_ptr(), y_mc->get_element_ptr(), y_sc->get_bytes());
            assert_tensor_within_lsb<int8_t>(y_ref, y_sc, 2);

            delete x;
            delete w;
            delete b;
            delete y_sc;
            delete y_mc;
            delete y_ref;
        }
    }

    // Scale-free INT8 LayerNorm with 0 <= s_total (8) < s1_min (9) and unsaturated lanes y[2]/y[3] ≈ +-91.
    {
        constexpr int outer = 4;
        constexpr int inner = 16;
        TensorBase *x = new TensorBase({outer, inner}, nullptr, -5, DATA_TYPE_INT8);
        TensorBase *y_sc = new TensorBase({outer, inner}, nullptr, -12, DATA_TYPE_INT8);
        TensorBase *y_mc = new TensorBase({outer, inner}, nullptr, -12, DATA_TYPE_INT8);
        TensorBase *y_ref = new TensorBase({outer, inner}, nullptr, -12, DATA_TYPE_INT8);

        std::memset(x->get_element_ptr(), 0, x->get_bytes());
        auto *xp = static_cast<int8_t *>(x->get_element_ptr());
        for (int r = 0; r < outer; ++r) {
            xp[r * inner + 0] = 127;
            xp[r * inner + 1] = -127;
            xp[r * inner + 2] = 1;
            xp[r * inner + 3] = -1;
        }

        module::LayerNormalization ln(-1, 1e-5f, "ln_st_lt_s1min_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        ln.run({x}, {y_sc}, RUNTIME_MODE_SINGLE_CORE);
        ln.run({x}, {y_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int r = 0; r < outer; ++r) {
            layernorm_double_ref_row<int8_t>(static_cast<int8_t *>(y_ref->get_element_ptr()) + r * inner,
                                             xp + r * inner,
                                             nullptr,
                                             nullptr,
                                             inner,
                                             1e-5f,
                                             -5,
                                             0,
                                             0,
                                             -12);
        }
        TEST_ASSERT_EQUAL_MEMORY(y_sc->get_element_ptr(), y_mc->get_element_ptr(), y_sc->get_bytes());
        assert_tensor_within_lsb<int8_t>(y_ref, y_sc, 2);
        const auto *yp = static_cast<const int8_t *>(y_sc->get_element_ptr());
        TEST_ASSERT_GREATER_THAN_INT8(80, yp[2]);
        TEST_ASSERT_LESS_THAN_INT8(-80, yp[3]);

        delete x;
        delete y_sc;
        delete y_mc;
        delete y_ref;
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

TEST_CASE("Test dl module API: int8 RMSNorm & LpNorm >131072 accumulation (X-04/X-05)",
          "[op][norm][rms_normalization][lp_normalization]")
{
    ESP_LOGI(TAG, "Test dl module API: int8 RMSNorm & LpNorm >131072 accumulation (X-04/X-05)");

    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // 1. X-05: RMSNorm int8 (quant scale & f32 scale), n = 200,003 (> 131,072), aligned & unaligned.
    //    sumsq = 200002 * 128^2 + 64^2 = 3,276,836,864 > INT32_MAX (2,147,483,647).
    //    True output: y[0] = +32, y[1..n-1] = -64 (old 32-bit srs saturation yielded +40 / -79).
    //    Requires ~1.4 MB total / 0.8 MB contiguous (guarded separately from the larger 2b InnerKeep test).
    if (heap_caps_get_largest_free_block(MALLOC_CAP_8BIT) >= 1 * 1024 * 1024 &&
        heap_caps_get_free_size(MALLOC_CAP_8BIT) >= 2 * 1024 * 1024) {
        constexpr int n_alloc = 200019;
        constexpr int n_al = 200003;
        constexpr int n_un = 200001;
        auto *x_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, n_alloc, MALLOC_CAP_8BIT));
        auto *w_s8_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, n_alloc, MALLOC_CAP_8BIT));
        auto *w_f32_buf = static_cast<float *>(heap_caps_aligned_alloc(16, n_alloc * sizeof(float), MALLOC_CAP_8BIT));
        auto *y_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, n_alloc, MALLOC_CAP_8BIT));
        TEST_ASSERT_NOT_NULL(x_buf);
        TEST_ASSERT_NOT_NULL(w_s8_buf);
        TEST_ASSERT_NOT_NULL(w_f32_buf);
        TEST_ASSERT_NOT_NULL(y_buf);

        std::memset(x_buf, static_cast<uint8_t>(static_cast<int8_t>(-128)), n_alloc);
        std::memset(w_s8_buf, 64, n_alloc); // 64 * 2^-6 = 1.0
        for (int i = 0; i < n_alloc; ++i) {
            w_f32_buf[i] = 1.0f;
        }
        x_buf[0] = 64;
        x_buf[1] = 64; // also first element of unaligned view (x_buf + 1)

        // 1a. Aligned int8 scale & f32 scale
        {
            TensorBase tx({1, n_al}, x_buf, -6, DATA_TYPE_INT8, false);
            TensorBase tw_s8({n_al}, w_s8_buf, -6, DATA_TYPE_INT8, false);
            TensorBase tw_f32({n_al}, w_f32_buf, 0, DATA_TYPE_FLOAT, false);
            TensorBase ty({1, n_al}, y_buf, -6, DATA_TYPE_INT8, false);

            base::RMSNormalization rms(-1, 1e-5f);
            rms(&tx, &tw_s8, &ty, RUNTIME_MODE_SINGLE_CORE);
            TEST_ASSERT_INT8_WITHIN(1, 32, y_buf[0]);
            TEST_ASSERT_INT8_WITHIN(1, -64, y_buf[2]);
            TEST_ASSERT_INT8_WITHIN(1, -64, y_buf[n_al - 1]);

            std::memset(y_buf, 0, n_al);
            rms(&tx, &tw_f32, &ty, RUNTIME_MODE_SINGLE_CORE);
            TEST_ASSERT_INT8_WITHIN(1, 32, y_buf[0]);
            TEST_ASSERT_INT8_WITHIN(1, -64, y_buf[2]);
            TEST_ASSERT_INT8_WITHIN(1, -64, y_buf[n_al - 1]);
        }

        // 1b. Unaligned (offset +1) int8 scale & f32 scale
        {
            TensorBase tx({1, n_un}, x_buf + 1, -6, DATA_TYPE_INT8, false);
            TensorBase tw_s8({n_un}, w_s8_buf, -6, DATA_TYPE_INT8, false);
            TensorBase tw_f32({n_un}, w_f32_buf, 0, DATA_TYPE_FLOAT, false);
            TensorBase ty({1, n_un}, y_buf + 1, -6, DATA_TYPE_INT8, false);

            base::RMSNormalization rms(-1, 1e-5f);
            rms(&tx, &tw_s8, &ty, RUNTIME_MODE_SINGLE_CORE);
            TEST_ASSERT_INT8_WITHIN(1, 32, y_buf[1]);
            TEST_ASSERT_INT8_WITHIN(1, -64, y_buf[2]);
            TEST_ASSERT_INT8_WITHIN(1, -64, y_buf[n_un]);

            std::memset(y_buf, 0, n_alloc);
            rms(&tx, &tw_f32, &ty, RUNTIME_MODE_SINGLE_CORE);
            TEST_ASSERT_INT8_WITHIN(1, 32, y_buf[1]);
            TEST_ASSERT_INT8_WITHIN(1, -64, y_buf[2]);
            TEST_ASSERT_INT8_WITHIN(1, -64, y_buf[n_un]);
        }

        // 2a. X-04: LpNorm int8 InnerReduce L2, n = 200,003 (aligned) & n = 200,001 (unaligned).
        //     True L2 ≈ 57,243.66 -> with e_y = -15 (scale 32768), y[0] ≈ +37, y[2..n-1] ≈ -73
        //     (old 32-bit srs saturation yielded +45 / -91).
        {
            base::LpNormalization lp(-1, 2);

            TensorBase tx_al({1, n_al}, x_buf, -6, DATA_TYPE_INT8, false);
            TensorBase ty_al({1, n_al}, y_buf, -15, DATA_TYPE_INT8, false);
            std::memset(y_buf, 0, n_alloc);
            lp(&tx_al, &ty_al, RUNTIME_MODE_SINGLE_CORE);
            TEST_ASSERT_INT8_WITHIN(1, 37, y_buf[0]);
            TEST_ASSERT_INT8_WITHIN(1, -73, y_buf[2]);
            TEST_ASSERT_INT8_WITHIN(1, -73, y_buf[n_al - 1]);

            TensorBase tx_un({1, n_un}, x_buf + 1, -6, DATA_TYPE_INT8, false);
            TensorBase ty_un({1, n_un}, y_buf + 1, -15, DATA_TYPE_INT8, false);
            std::memset(y_buf, 0, n_alloc);
            lp(&tx_un, &ty_un, RUNTIME_MODE_SINGLE_CORE);
            TEST_ASSERT_INT8_WITHIN(1, 37, y_buf[1]);
            TEST_ASSERT_INT8_WITHIN(1, -73, y_buf[2]);
            TEST_ASSERT_INT8_WITHIN(1, -73, y_buf[n_un]);
        }

        heap_caps_free(x_buf);
        heap_caps_free(w_s8_buf);
        heap_caps_free(w_f32_buf);
        heap_caps_free(y_buf);
    } else {
        ESP_LOGW(TAG, "Skipping X-04/X-05 RMSNorm & LpNorm InnerReduce subtest: insufficient free memory");
    }

    // 2b. X-04: LpNorm int8 InnerKeep L2, reduce_len = 270,000 (> UINT32_MAX / 128^2 = 262,144),
    //     covering aligned 16-col tile, unaligned 17-col (16 + 1 tail) tile, and 5-col partial tile.
    //     sumsq = 64^2 + 269,999 * 128^2 = 4,423,667,712 > UINT32_MAX (4,294,967,295).
    //     True L2 ≈ 66,510.66 -> with e_y = -15, y(64) ≈ +32, y(-128) ≈ -63
    //     (old P4 32-bit QACC saturation yielded +45 / -91; old S3 32-bit wraparound yielded +127 / -128).
    for (int cols : {16, 17, 5}) {
        constexpr int rows = 270000;
        const size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        const bool use_inplace = (cols >= 16); // Keep peak RAM <= 4.6 MB so 8 MB PSRAM S3 boards run all shapes.
        const size_t need_contig = bytes + 64;
        const size_t need_total = (use_inplace ? bytes : bytes * 2) + 256 * 1024;
        if (heap_caps_get_largest_free_block(MALLOC_CAP_8BIT) < need_contig ||
            heap_caps_get_free_size(MALLOC_CAP_8BIT) < need_total) {
            ESP_LOGW(TAG, "Skipping X-04 LpNorm InnerKeep cols=%d subtest: insufficient free memory", cols);
            continue;
        }
        auto *x_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_8BIT));
        auto *y_buf = use_inplace ? x_buf : static_cast<int8_t *>(heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_8BIT));
        TEST_ASSERT_NOT_NULL(x_buf);
        TEST_ASSERT_NOT_NULL(y_buf);

        std::memset(x_buf, static_cast<uint8_t>(static_cast<int8_t>(-128)), bytes);
        for (int c = 0; c < cols; ++c) {
            x_buf[c] = 64;
        }

        TensorBase tx({1, rows, cols}, x_buf, -6, DATA_TYPE_INT8, false);
        TensorBase ty({1, rows, cols}, y_buf, -15, DATA_TYPE_INT8, false);
        base::LpNormalization lp(1, 2);
        lp(&tx, &ty, RUNTIME_MODE_SINGLE_CORE);

        for (int c = 0; c < cols; ++c) {
            TEST_ASSERT_INT8_WITHIN(1, 32, y_buf[c]);
            TEST_ASSERT_INT8_WITHIN(1, -63, y_buf[cols + c]);
            TEST_ASSERT_INT8_WITHIN(1, -63, y_buf[(rows - 1) * cols + c]);
        }

        heap_caps_free(x_buf);
        if (!use_inplace) {
            heap_caps_free(y_buf);
        }
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

template <typename T>
static __attribute__((noinline)) void verify_lpnorm_ik_exact(
    const T *x_buf, const T *y_buf, int rows, int cols, int p, int e_y)
{
    constexpr int32_t kMin = std::numeric_limits<T>::min();
    constexpr int32_t kMax = std::numeric_limits<T>::max();
    const float out_scale = std::ldexp(1.0f, -e_y);
    for (int c = 0; c < cols; ++c) {
        uint64_t acc = 0;
        for (int r = 0; r < rows; ++r) {
            const int64_t v = static_cast<int64_t>(x_buf[r * cols + c]);
            acc += (p == 1) ? static_cast<uint64_t>(v < 0 ? -v : v) : static_cast<uint64_t>(v * v);
        }
        int32_t m_c = 0;
        int s_c = 31;
        if (acc > 0) {
            const float acc_f = dl::tool::u64_to_f32(acc);
            const float norm = (p == 1) ? acc_f : std::sqrt(acc_f);
            const float g = out_scale / norm;
            uint32_t bits = 0;
            std::memcpy(&bits, &g, sizeof(bits));
            int exp_ieee = static_cast<int>((bits >> 23) & 0xffu);
            int32_t m = static_cast<int32_t>(((bits >> 8) & 0x7fffu) | 0x8000u);
            m = (m + 1) >> 1;
            if (m == 0x8000) {
                m = 0x4000;
                exp_ieee += 1;
            }
            int sh = 141 - exp_ieee;
            if (sh < 0) {
                m = 32767;
                sh = 0;
            } else if (sh > 31) {
                sh = 31;
            }
            m_c = m;
            s_c = sh;
        }
        for (int r = 0; r < rows; ++r) {
            int32_t ref = 0;
            if (m_c != 0) {
                const int64_t prod = static_cast<int64_t>(x_buf[r * cols + c]) * static_cast<int64_t>(m_c);
                const int64_t q = dl::tool::shift_and_round<int64_t>(prod, s_c);
                ref = static_cast<int32_t>(std::clamp<int64_t>(q, kMin, kMax));
            }
            TEST_ASSERT_EQUAL_INT32(ref, static_cast<int32_t>(y_buf[r * cols + c]));
        }
    }
}

static __attribute__((noinline)) void run_lpnorm_s16_bucket_matrix()
{
    // Exercise K = 0, 1, 2, 3, 4, 8 distinct shifts in 8-lane int16 tiles across
    // aligned (cols=8, off=0), unaligned (cols=8, off=1), tail (cols=9, off=0),
    // partial (cols=5, off=0), and dual-core inner split (cols=16, off=0).
    constexpr int rows = 4;
    const int16_t kMags[8] = {1, 8, 64, 512, 2048, 8192, 16384, 32767};
    const int kCounts[] = {0, 1, 2, 3, 4, 8};
    const struct {
        int cols;
        int off;
        runtime_mode_t mode;
    } kShapes[] = {
        {8, 0, RUNTIME_MODE_SINGLE_CORE},
        {8, 1, RUNTIME_MODE_SINGLE_CORE},
        {8, 2, RUNTIME_MODE_SINGLE_CORE},  // +4B unaligned ptr (exercises .Ls16_ik_p2_un8 USAR loop, B-07)
        {10, 0, RUNTIME_MODE_SINGLE_CORE}, // 20B row stride (4B-aligned non-16B, exercises .Ls16_ik_p2_un8, B-07)
        {9, 0, RUNTIME_MODE_SINGLE_CORE},
        {5, 0, RUNTIME_MODE_SINGLE_CORE},
        {16, 0, RUNTIME_MODE_MULTI_CORE},
    };
    for (int p : {1, 2}) {
        for (int K : kCounts) {
            for (const auto &sh : kShapes) {
                const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(sh.cols);
                const size_t alloc_bytes =
                    ((n * sizeof(int16_t) + 15) & ~size_t(15)) + static_cast<size_t>(sh.off) * sizeof(int16_t) + 16;
                auto *x_raw = static_cast<int16_t *>(heap_caps_aligned_alloc(16, alloc_bytes, MALLOC_CAP_8BIT));
                auto *y_raw = static_cast<int16_t *>(heap_caps_aligned_alloc(16, alloc_bytes, MALLOC_CAP_8BIT));
                TEST_ASSERT_NOT_NULL(x_raw);
                TEST_ASSERT_NOT_NULL(y_raw);
                int16_t *x_buf = x_raw + sh.off;
                int16_t *y_buf = y_raw + sh.off;
                std::memset(x_buf, 0, n * sizeof(int16_t));
                std::memset(y_buf, 0, n * sizeof(int16_t));

                if (K > 0) {
                    for (int c = 0; c < sh.cols; ++c) {
                        // Leave one all-zero channel when K < 8 to verify zero channels do not inflate K.
                        if (K < 8 && (c % 8) == 7) {
                            continue;
                        }
                        const int b = (c % 8) % K;
                        const int16_t v = kMags[b];
                        x_buf[0 * sh.cols + c] = v;
                        x_buf[1 * sh.cols + c] = static_cast<int16_t>(-v);
                        if (b == 0 && K >= 3) {
                            // Force s_c = 0 on ch 0 when e_y = -15 (g = 32768 / 1 = 32768 -> shift 0).
                            x_buf[1 * sh.cols + c] = 0;
                        } else {
                            x_buf[2 * sh.cols + c] = static_cast<int16_t>(v / 2);
                        }
                    }
                }
                const int e_y = (K == 4) ? 2 : -15; // e_y=2 drives large-norm channels toward s_c=31.
                TensorBase tx({1, rows, sh.cols}, x_buf, 0, DATA_TYPE_INT16, false);
                TensorBase ty({1, rows, sh.cols}, y_buf, e_y, DATA_TYPE_INT16, false);
                base::LpNormalization lp(1, p);
                lp(&tx, &ty, sh.mode);
                verify_lpnorm_ik_exact<int16_t>(x_buf, y_buf, rows, sh.cols, p, e_y);
                heap_caps_free(x_raw);
                heap_caps_free(y_raw);
            }
        }
    }
}

static __attribute__((noinline)) void run_lpnorm_s8_bucket_matrix()
{
    // Exercise K = 0, 1, 2, 3, 6 distinct shifts in 16-lane int8 tiles across aligned,
    // unaligned, tail, partial, and dual-core, including g >= 128 (s_c = 8 clamp equivalence)
    // and K = 2 active lanes across both low half (0..7) and high half (8..15).
    constexpr int rows = 8;
    const int8_t kMags[6] = {1, 3, 9, 25, 64, 120};
    const int kCounts[] = {0, 1, 2, 3, 6};
    const struct {
        int cols;
        int off;
        runtime_mode_t mode;
    } kShapes[] = {
        {16, 0, RUNTIME_MODE_SINGLE_CORE},
        {16, 1, RUNTIME_MODE_SINGLE_CORE},
        {16, 4, RUNTIME_MODE_SINGLE_CORE}, // +4B unaligned ptr (exercises .Ls8_ik_p2_un16 USAR loop, B-07)
        {20, 0, RUNTIME_MODE_SINGLE_CORE}, // 20B row stride (4B-aligned non-16B, exercises .Ls8_ik_p2_un16, B-07)
        {17, 0, RUNTIME_MODE_SINGLE_CORE},
        {5, 0, RUNTIME_MODE_SINGLE_CORE},
        {32, 0, RUNTIME_MODE_MULTI_CORE},
    };
    for (int p : {1, 2}) {
        for (int K : kCounts) {
            for (const auto &sh : kShapes) {
                const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(sh.cols);
                const size_t alloc_bytes = ((n + 15) & ~size_t(15)) + static_cast<size_t>(sh.off) + 16;
                auto *x_raw = static_cast<int8_t *>(heap_caps_aligned_alloc(16, alloc_bytes, MALLOC_CAP_8BIT));
                auto *y_raw = static_cast<int8_t *>(heap_caps_aligned_alloc(16, alloc_bytes, MALLOC_CAP_8BIT));
                TEST_ASSERT_NOT_NULL(x_raw);
                TEST_ASSERT_NOT_NULL(y_raw);
                int8_t *x_buf = x_raw + sh.off;
                int8_t *y_buf = y_raw + sh.off;
                std::memset(x_buf, 0, n);
                std::memset(y_buf, 0, n);

                if (K > 0) {
                    for (int c = 0; c < sh.cols; ++c) {
                        if (K < 6 && (c % 16) == 15) {
                            continue; // all-zero channel
                        }
                        const int b = (c % 16) % K;
                        const int8_t v = kMags[b];
                        x_buf[0 * sh.cols + c] = v;
                        if (b > 0) {
                            x_buf[1 * sh.cols + c] = static_cast<int8_t>(-v);
                            x_buf[2 * sh.cols + c] = v;
                            x_buf[3 * sh.cols + c] = static_cast<int8_t>(-v / 2);
                        }
                    }
                }
                // e_y = -10 (out_scale = 1024): b=0 (norm=1) has g=1024 >= 128 (exercises S3 min_s=8 == min_s=0).
                TensorBase tx({1, rows, sh.cols}, x_buf, 0, DATA_TYPE_INT8, false);
                TensorBase ty({1, rows, sh.cols}, y_buf, -10, DATA_TYPE_INT8, false);
                base::LpNormalization lp(1, p);
                lp(&tx, &ty, sh.mode);
                verify_lpnorm_ik_exact<int8_t>(x_buf, y_buf, rows, sh.cols, p, -10);
                heap_caps_free(x_raw);
                heap_caps_free(y_raw);
            }
        }
    }
}

TEST_CASE("Test dl module API: LpNorm InnerKeep per-channel shift (P4 / S3 / C)", "[api][op][norm][lpnorm]")
{
    ESP_LOGI(TAG, "Test dl module API: LpNorm InnerKeep per-channel shift");
    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // 1. int16 InnerKeep L1 & L2 across aligned (cols=8), unaligned-16B + tail (cols=9), and partial (cols=5).
    //    Channel 0 has L1=1 (tiny shift), Channel 1 has L1=65534 (ds >= 16 in same 8-lane tile),
    //    Channel 2 is all-zero, Channels 3..7 have distinct norms/shifts and mixed signs.
    for (int p : {1, 2}) {
        for (int cols : {8, 9, 5}) {
            constexpr int rows = 4;
            const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
            auto *x_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, n * sizeof(int16_t), MALLOC_CAP_8BIT));
            auto *y_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, n * sizeof(int16_t), MALLOC_CAP_8BIT));
            TEST_ASSERT_NOT_NULL(x_buf);
            TEST_ASSERT_NOT_NULL(y_buf);
            std::memset(x_buf, 0, n * sizeof(int16_t));
            std::memset(y_buf, 0, n * sizeof(int16_t));

            x_buf[0 * cols + 0] = 1; // ch 0: norm = 1 (smallest shift in tile 0)
            x_buf[0 * cols + 1] = 32767;
            x_buf[1 * cols + 1] = -32767; // ch 1: L1=65534 (ds=16 vs ch0!), L2=46339.5
            // ch 2: all zero
            x_buf[0 * cols + 3] = 100;
            x_buf[1 * cols + 3] = -300;
            x_buf[2 * cols + 3] = 500;
            x_buf[3 * cols + 3] = -100;
            x_buf[0 * cols + 4] = -4096;
            x_buf[1 * cols + 4] = 4096;
            for (int c = 5; c < cols; ++c) {
                const int16_t v = static_cast<int16_t>((c + 1) * 173);
                x_buf[0 * cols + c] = v;
                x_buf[1 * cols + c] = static_cast<int16_t>(-2 * v);
                x_buf[2 * cols + c] = v;
            }

            TensorBase tx({1, rows, cols}, x_buf, 0, DATA_TYPE_INT16, false);
            TensorBase ty({1, rows, cols}, y_buf, -14, DATA_TYPE_INT16, false);
            base::LpNormalization lp(1, p);
            lp(&tx, &ty, RUNTIME_MODE_SINGLE_CORE);

            // ch 0: +16384, 0, 0, 0
            TEST_ASSERT_EQUAL_INT16(16384, y_buf[0 * cols + 0]);
            TEST_ASSERT_EQUAL_INT16(0, y_buf[1 * cols + 0]);
            // ch 2: all zero
            for (int r = 0; r < rows; ++r) {
                TEST_ASSERT_EQUAL_INT16(0, y_buf[r * cols + 2]);
            }
            // All targets (P4 Q.QACC, S3 bucketed SIMD + scalar fallback, and C) preserve full per-channel precision:
            // L1: ±32767 / 65534 * 16384 = ±8192; L2: ±32767 / (32767*sqrt(2)) * 16384 = ±11585.
            const int16_t exp_ch1 = (p == 1) ? 8192 : 11585;
            TEST_ASSERT_INT16_WITHIN(1, exp_ch1, y_buf[0 * cols + 1]);
            TEST_ASSERT_INT16_WITHIN(1, -exp_ch1, y_buf[1 * cols + 1]);
            verify_lpnorm_ik_exact<int16_t>(x_buf, y_buf, rows, cols, p, -14);
            heap_caps_free(x_buf);
            heap_caps_free(y_buf);
        }
    }

    // 2. int8 InnerKeep L1 & L2 across aligned (cols=16), unaligned-16B + tail (cols=17), and partial (cols=5).
    //    Exercises BOTH halves of 16-lane s8 vector (ch 0..7 and ch 8..15), including s_c=0 & ds >= 16!
    for (int p : {1, 2}) {
        for (int cols : {16, 17, 5}) {
            constexpr int rows = 2000;
            const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
            auto *x_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, n, MALLOC_CAP_8BIT));
            auto *y_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, n, MALLOC_CAP_8BIT));
            TEST_ASSERT_NOT_NULL(x_buf);
            TEST_ASSERT_NOT_NULL(y_buf);
            std::memset(x_buf, 0, n);
            std::memset(y_buf, 0, n);

            // ch 0: L1=L2=1 -> with e_y=-15 (out_scale=32768), g=32768 -> shift=0!
            x_buf[0 * cols + 0] = 1;
            // ch 1: 2000 rows of +120 / -120 -> L1=240000 (shift=18, ds=18 >= 16!), L2=120*sqrt(2000)≈5366.56
            for (int r = 0; r < rows; ++r) {
                x_buf[r * cols + 1] = (r & 1) ? -120 : 120;
            }
            // ch 2: all zero
            // ch 3..cols-1: varying active row counts -> distinct per-lane shift amounts across both halves!
            for (int c = 3; c < cols; ++c) {
                const int active = (c == 9) ? rows : ((c * 17) % 180 + 1);
                const int8_t mag = static_cast<int8_t>(20 + (c * 7) % 100);
                for (int r = 0; r < active; ++r) {
                    x_buf[r * cols + c] = (r & 1) ? static_cast<int8_t>(-mag) : mag;
                }
            }

            TensorBase tx({1, rows, cols}, x_buf, 0, DATA_TYPE_INT8, false);
            TensorBase ty({1, rows, cols}, y_buf, -15, DATA_TYPE_INT8, false);
            base::LpNormalization lp(1, p);
            lp(&tx, &ty, RUNTIME_MODE_SINGLE_CORE);

            TEST_ASSERT_EQUAL_INT8(127, y_buf[0 * cols + 0]);
            TEST_ASSERT_EQUAL_INT8(0, y_buf[0 * cols + 2]);
            TEST_ASSERT_EQUAL_INT8(0, y_buf[1 * cols + 2]);
            // Verify EVERY channel (0..cols-1) preserves full per-channel precision with 0-LSB exact parity.
            verify_lpnorm_ik_exact<int8_t>(x_buf, y_buf, rows, cols, p, -15);
            heap_caps_free(x_buf);
            heap_caps_free(y_buf);
        }
    }

    // 3. Dedicated bucket-matrix verification (K = 0, 1, 2, 3, 4, 8 for s16; K = 0, 1, 2, 3, 6 for s8).
    run_lpnorm_s16_bucket_matrix();
    run_lpnorm_s8_bucket_matrix();

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

static __attribute__((noinline)) void run_b02_s16_case(int n, int unalign_elems)
{
    constexpr int rows = 4;
    // Pad past the trailing 16B block so PIE USAR unaligned preloads stay within the heap allocation (O-55).
    const size_t w_bytes = (static_cast<size_t>(n) * sizeof(int16_t) + 15) & ~size_t(15);
    const size_t y_bytes = (static_cast<size_t>(rows * n) * sizeof(int16_t) + 15) & ~size_t(15);
    const size_t x_bytes = y_bytes + static_cast<size_t>(unalign_elems) * sizeof(int16_t) + 16;
    auto *x_raw = static_cast<int16_t *>(heap_caps_aligned_alloc(16, x_bytes, MALLOC_CAP_8BIT));
    auto *w_raw = static_cast<int16_t *>(heap_caps_aligned_alloc(16, w_bytes, MALLOC_CAP_8BIT));
    auto *b_raw = static_cast<int16_t *>(heap_caps_aligned_alloc(16, w_bytes, MALLOC_CAP_8BIT));
    auto *y_sc_raw = static_cast<int16_t *>(heap_caps_aligned_alloc(16, y_bytes, MALLOC_CAP_8BIT));
    auto *y_mc_raw = static_cast<int16_t *>(heap_caps_aligned_alloc(16, y_bytes, MALLOC_CAP_8BIT));
    auto *y_ref_raw = static_cast<int16_t *>(heap_caps_aligned_alloc(16, y_bytes, MALLOC_CAP_8BIT));
    auto *y_dbl_raw = static_cast<int16_t *>(heap_caps_aligned_alloc(16, y_bytes, MALLOC_CAP_8BIT));
    TEST_ASSERT_NOT_NULL(x_raw);
    TEST_ASSERT_NOT_NULL(w_raw);
    TEST_ASSERT_NOT_NULL(b_raw);
    TEST_ASSERT_NOT_NULL(y_sc_raw);
    TEST_ASSERT_NOT_NULL(y_mc_raw);
    TEST_ASSERT_NOT_NULL(y_ref_raw);
    TEST_ASSERT_NOT_NULL(y_dbl_raw);

    int16_t *xp = x_raw + unalign_elems;
    std::memset(xp, 0, static_cast<size_t>(rows * n) * sizeof(int16_t));
    for (int j = 0; j < n; ++j) {
        xp[0 * n + j] = (j & 1) ? 500 : -500;
        xp[3 * n + j] = (j & 1) ? -400 : 400;
        w_raw[j] = 1024; // 1.0 at e_w = -10
        b_raw[j] = 256;  // 0.25 at e_b = -10
    }
    xp[1 * n + 0] = 16000;
    xp[2 * n + (n - 1)] = -16000;

    TensorBase *tx = new TensorBase({rows, n}, xp, 0, DATA_TYPE_INT16, false);
    TensorBase *tw = new TensorBase({n}, w_raw, -10, DATA_TYPE_INT16, false);
    TensorBase *tb = new TensorBase({n}, b_raw, -10, DATA_TYPE_INT16, false);
    TensorBase *ty_sc = new TensorBase({rows, n}, y_sc_raw, -8, DATA_TYPE_INT16, false);
    TensorBase *ty_mc = new TensorBase({rows, n}, y_mc_raw, -8, DATA_TYPE_INT16, false);
    TensorBase *ty_dbl = new TensorBase({rows, n}, y_dbl_raw, -8, DATA_TYPE_INT16, false);

    // 1a. LayerNorm with scale + bias
    {
        module::LayerNormalization ln(-1, 1e-5f, "ln_b02_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        ln.run({tx, tw, tb}, {ty_sc}, RUNTIME_MODE_SINGLE_CORE);
        ln.run({tx, tw, tb}, {ty_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int r = 0; r < rows; ++r) {
            layernorm_quant_ref_row<int16_t>(y_ref_raw + r * n, xp + r * n, w_raw, b_raw, n, 1e-5f, 0, -10, -10, -8);
            layernorm_double_ref_row<int16_t>(y_dbl_raw + r * n, xp + r * n, w_raw, b_raw, n, 1e-5f, 0, -10, -10, -8);
        }
        TEST_ASSERT_EQUAL_MEMORY(y_ref_raw, y_sc_raw, ty_sc->get_bytes());
        TEST_ASSERT_EQUAL_MEMORY(y_sc_raw, y_mc_raw, ty_sc->get_bytes());
        assert_tensor_within_lsb<int16_t>(ty_dbl, ty_sc, 2);
        if (n >= 512) {
            TEST_ASSERT_GREATER_THAN_INT16(5200, y_sc_raw[1 * n + 0]);
            TEST_ASSERT_LESS_THAN_INT16(-5200, y_sc_raw[2 * n + (n - 1)]);
        }
    }

    // 1b. LayerNorm no-bias (scale only)
    {
        module::LayerNormalization ln(-1, 1e-5f, "ln_b02_s16_nb", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        ln.run({tx, tw}, {ty_sc}, RUNTIME_MODE_SINGLE_CORE);
        for (int r = 0; r < rows; ++r) {
            layernorm_quant_ref_row<int16_t>(y_ref_raw + r * n, xp + r * n, w_raw, nullptr, n, 1e-5f, 0, -10, 0, -8);
        }
        TEST_ASSERT_EQUAL_MEMORY(y_ref_raw, y_sc_raw, ty_sc->get_bytes());
    }

    // 1c. LayerNorm no-scale, no-bias
    {
        module::LayerNormalization ln(-1, 1e-5f, "ln_b02_s16_ns", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        ln.run({tx}, {ty_sc}, RUNTIME_MODE_SINGLE_CORE);
        for (int r = 0; r < rows; ++r) {
            layernorm_quant_ref_row<int16_t>(y_ref_raw + r * n, xp + r * n, nullptr, nullptr, n, 1e-5f, 0, 0, 0, -8);
        }
        TEST_ASSERT_EQUAL_MEMORY(y_ref_raw, y_sc_raw, ty_sc->get_bytes());
    }

    // 1d. RMSNorm with int16 scale
    {
        module::RMSNormalization rms(-1, 1e-5f, "rms_b02_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        rms.run({tx, tw}, {ty_sc}, RUNTIME_MODE_SINGLE_CORE);
        rms.run({tx, tw}, {ty_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int r = 0; r < rows; ++r) {
            rmsnorm_quant_ref_row<int16_t>(y_ref_raw + r * n, xp + r * n, w_raw, n, 1e-5f, 0, -10, -8);
            rmsnorm_double_ref_row<int16_t>(y_dbl_raw + r * n, xp + r * n, w_raw, n, 1e-5f, 0, -10, -8);
        }
        TEST_ASSERT_EQUAL_MEMORY(y_ref_raw, y_sc_raw, ty_sc->get_bytes());
        TEST_ASSERT_EQUAL_MEMORY(y_sc_raw, y_mc_raw, ty_sc->get_bytes());
        assert_tensor_within_lsb<int16_t>(ty_dbl, ty_sc, 2);
        if (n >= 512) {
            TEST_ASSERT_GREATER_THAN_INT16(5200, y_sc_raw[1 * n + 0]);
            TEST_ASSERT_LESS_THAN_INT16(-5200, y_sc_raw[2 * n + (n - 1)]);
        }
    }

    delete tx;
    delete tw;
    delete tb;
    delete ty_sc;
    delete ty_mc;
    delete ty_dbl;
    heap_caps_free(x_raw);
    heap_caps_free(w_raw);
    heap_caps_free(b_raw);
    heap_caps_free(y_sc_raw);
    heap_caps_free(y_mc_raw);
    heap_caps_free(y_ref_raw);
    heap_caps_free(y_dbl_raw);
}

static __attribute__((noinline)) void run_b02_s8_case(int n, int unalign_elems)
{
    constexpr int rows = 4;
    // Pad past the trailing 16B block so PIE USAR unaligned preloads stay within the heap allocation (O-55).
    const size_t w_bytes = (static_cast<size_t>(n) + 15) & ~size_t(15);
    const size_t y_bytes = (static_cast<size_t>(rows * n) + 15) & ~size_t(15);
    const size_t x_bytes = y_bytes + static_cast<size_t>(unalign_elems) + 16;
    auto *x_raw = static_cast<int8_t *>(heap_caps_aligned_alloc(16, x_bytes, MALLOC_CAP_8BIT));
    auto *w_raw = static_cast<int8_t *>(heap_caps_aligned_alloc(16, w_bytes, MALLOC_CAP_8BIT));
    auto *b_raw = static_cast<int8_t *>(heap_caps_aligned_alloc(16, w_bytes, MALLOC_CAP_8BIT));
    auto *y_sc_raw = static_cast<int8_t *>(heap_caps_aligned_alloc(16, y_bytes, MALLOC_CAP_8BIT));
    auto *y_mc_raw = static_cast<int8_t *>(heap_caps_aligned_alloc(16, y_bytes, MALLOC_CAP_8BIT));
    auto *y_ref_raw = static_cast<int8_t *>(heap_caps_aligned_alloc(16, y_bytes, MALLOC_CAP_8BIT));
    auto *y_dbl_raw = static_cast<int8_t *>(heap_caps_aligned_alloc(16, y_bytes, MALLOC_CAP_8BIT));
    TEST_ASSERT_NOT_NULL(x_raw);
    TEST_ASSERT_NOT_NULL(w_raw);
    TEST_ASSERT_NOT_NULL(b_raw);
    TEST_ASSERT_NOT_NULL(y_sc_raw);
    TEST_ASSERT_NOT_NULL(y_mc_raw);
    TEST_ASSERT_NOT_NULL(y_ref_raw);
    TEST_ASSERT_NOT_NULL(y_dbl_raw);

    int8_t *xp = x_raw + unalign_elems;
    std::memset(xp, 0, static_cast<size_t>(rows * n));
    for (int j = 0; j < n; ++j) {
        xp[0 * n + j] = (j & 1) ? 40 : -40;
        xp[3 * n + j] = (j & 1) ? -30 : 30;
        w_raw[j] = 16; // 1.0 at e_w = -4
        b_raw[j] = 4;  // 0.25 at e_b = -4
    }
    xp[1 * n + 0] = 64;
    xp[2 * n + (n - 1)] = -64;

    TensorBase *tx = new TensorBase({rows, n}, xp, 0, DATA_TYPE_INT8, false);
    TensorBase *tw = new TensorBase({n}, w_raw, -4, DATA_TYPE_INT8, false);
    TensorBase *tb = new TensorBase({n}, b_raw, -4, DATA_TYPE_INT8, false);
    TensorBase *ty_sc = new TensorBase({rows, n}, y_sc_raw, -1, DATA_TYPE_INT8, false);
    TensorBase *ty_mc = new TensorBase({rows, n}, y_mc_raw, -1, DATA_TYPE_INT8, false);
    TensorBase *ty_dbl = new TensorBase({rows, n}, y_dbl_raw, -1, DATA_TYPE_INT8, false);

    // 2a. LayerNorm with scale + bias
    {
        module::LayerNormalization ln(-1, 1e-5f, "ln_b02_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        ln.run({tx, tw, tb}, {ty_sc}, RUNTIME_MODE_SINGLE_CORE);
        ln.run({tx, tw, tb}, {ty_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int r = 0; r < rows; ++r) {
            layernorm_quant_ref_row<int8_t>(y_ref_raw + r * n, xp + r * n, w_raw, b_raw, n, 1e-5f, 0, -4, -4, -1);
            layernorm_double_ref_row<int8_t>(y_dbl_raw + r * n, xp + r * n, w_raw, b_raw, n, 1e-5f, 0, -4, -4, -1);
        }
        TEST_ASSERT_EQUAL_MEMORY(y_ref_raw, y_sc_raw, ty_sc->get_bytes());
        TEST_ASSERT_EQUAL_MEMORY(y_sc_raw, y_mc_raw, ty_sc->get_bytes());
        assert_tensor_within_lsb<int8_t>(ty_dbl, ty_sc, 2);
        if (n >= 512) {
            TEST_ASSERT_GREATER_THAN_INT8(40, y_sc_raw[1 * n + 0]);
            TEST_ASSERT_LESS_THAN_INT8(-40, y_sc_raw[2 * n + (n - 1)]);
        }
    }

    // 2b. RMSNorm with int8 scale
    {
        module::RMSNormalization rms(-1, 1e-5f, "rms_b02_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        rms.run({tx, tw}, {ty_sc}, RUNTIME_MODE_SINGLE_CORE);
        rms.run({tx, tw}, {ty_mc}, RUNTIME_MODE_MULTI_CORE);
        for (int r = 0; r < rows; ++r) {
            rmsnorm_quant_ref_row<int8_t>(y_ref_raw + r * n, xp + r * n, w_raw, n, 1e-5f, 0, -4, -1);
            rmsnorm_double_ref_row<int8_t>(y_dbl_raw + r * n, xp + r * n, w_raw, n, 1e-5f, 0, -4, -1);
        }
        TEST_ASSERT_EQUAL_MEMORY(y_ref_raw, y_sc_raw, ty_sc->get_bytes());
        TEST_ASSERT_EQUAL_MEMORY(y_sc_raw, y_mc_raw, ty_sc->get_bytes());
        assert_tensor_within_lsb<int8_t>(ty_dbl, ty_sc, 2);
        if (n >= 512) {
            TEST_ASSERT_GREATER_THAN_INT8(40, y_sc_raw[1 * n + 0]);
            TEST_ASSERT_LESS_THAN_INT8(-40, y_sc_raw[2 * n + (n - 1)]);
        }
    }

    delete tx;
    delete tw;
    delete tb;
    delete ty_sc;
    delete ty_mc;
    delete ty_dbl;
    heap_caps_free(x_raw);
    heap_caps_free(w_raw);
    heap_caps_free(b_raw);
    heap_caps_free(y_sc_raw);
    heap_caps_free(y_mc_raw);
    heap_caps_free(y_ref_raw);
    heap_caps_free(y_dbl_raw);
}

static __attribute__((noinline)) void run_b02_sat61_case()
{
    constexpr int n = 512;
    TensorBase *x = new TensorBase({1, n}, nullptr, 0, DATA_TYPE_INT16);
    TensorBase *w = new TensorBase({n}, nullptr, 0, DATA_TYPE_INT16);
    TensorBase *b = new TensorBase({n}, nullptr, 0, DATA_TYPE_INT16);
    TensorBase *y = new TensorBase({1, n}, nullptr, -30, DATA_TYPE_INT16);

    std::memset(x->get_element_ptr(), 0, x->get_bytes());
    std::memset(b->get_element_ptr(), 0, b->get_bytes());
    auto *xp = static_cast<int16_t *>(x->get_element_ptr());
    auto *wp = static_cast<int16_t *>(w->get_element_ptr());
    for (int j = 0; j < n; ++j) {
        wp[j] = 32000;
    }
    xp[0] = 32000;
    xp[n - 1] = -32000;

    {
        module::LayerNormalization ln(-1, 1e-5f, "ln_b02_sat61", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        ln.run({x, w, b}, {y}, RUNTIME_MODE_SINGLE_CORE);
    }
    const auto *yp = static_cast<const int16_t *>(y->get_element_ptr());
    TEST_ASSERT_EQUAL_INT16(INT16_MAX, yp[0]);
    TEST_ASSERT_EQUAL_INT16(INT16_MIN, yp[n - 1]);
    TEST_ASSERT_EQUAL_INT16(0, yp[1]);

    {
        module::RMSNormalization rms(-1, 1e-5f, "rms_b02_sat61", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        rms.run({x, w}, {y}, RUNTIME_MODE_SINGLE_CORE);
    }
    TEST_ASSERT_EQUAL_INT16(INT16_MAX, yp[0]);
    TEST_ASSERT_EQUAL_INT16(INT16_MIN, yp[n - 1]);
    TEST_ASSERT_EQUAL_INT16(0, yp[1]);

    delete x;
    delete w;
    delete b;
    delete y;
}

TEST_CASE("Test dl module API: LayerNorm & RMSNorm Stage-1 outlier unclamped (B-02)",
          "[op][norm][layer_normalization][rms_normalization]")
{
    ESP_LOGI(TAG, "Test dl module API: LayerNorm & RMSNorm Stage-1 outlier unclamped (B-02)");
    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // Covers:
    //  - n = 256 (RMSNorm Tier-2 boundary where single spike hits u = 32769)
    //  - n = 512 (16B-aligned SIMD loop)
    //  - n = 519 (unaligned row stride + SIMD tail, with outlier placed in the tail element)
    //  - explicit +1-element unaligned input buffer view (exercises ld.128.usar + vmin/vmax)
    //  - mixed rows: [normal fast, +spike slow, -tail-spike slow, normal fast] (verifies PIE state recovery)
    const int lens[] = {256, 512, 519};
    for (int n : lens) {
        for (int unalign_elems : {0, 1}) {
            run_b02_s16_case(n, unalign_elems);
            run_b02_s8_case(n, unalign_elems);
        }
    }

    // Saturating s2 < 0 left-shift when unclamped u * w is huge (raw << 31 would wrap int64)
    run_b02_sat61_case();

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}

TEST_CASE("Test dl module API: LayerNorm/RMSNorm/LpNorm >4095 vector/row HWLP boundary",
          "[op][norm][layer_normalization][rms_normalization][lp_normalization]")
{
    ESP_LOGI(TAG, "Test dl module API: LayerNorm/RMSNorm/LpNorm >4095 vector/row HWLP boundary");

    // Verify ESP32-P4 rev < 3.0 12-bit hardware-loop counter boundary (4096 vectors / rows).
    if (heap_caps_get_largest_free_block(MALLOC_CAP_8BIT) < 128u * 1024u ||
        heap_caps_get_free_size(MALLOC_CAP_8BIT) < 384u * 1024u) {
        ESP_LOGW(TAG, "Skipping Norm >4095 HWLP boundary test: insufficient free memory");
        return;
    }

    int total_ram_size_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    // 1. LayerNorm & RMSNorm S16: n = 4096 * 8 = 32,768 (t0 = 4096 wraps to 0 on 12-bit HWLP).
    {
        constexpr int n = 4096 * 8;
        const size_t bytes = static_cast<size_t>(n) * sizeof(int16_t);
        auto *x_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, bytes + 16, MALLOC_CAP_8BIT));
        auto *w_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_8BIT));
        auto *b_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_8BIT));
        auto *y_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_8BIT));
        auto *ref_buf = static_cast<int16_t *>(heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_8BIT));
        TEST_ASSERT_NOT_NULL(x_buf);
        TEST_ASSERT_NOT_NULL(w_buf);
        TEST_ASSERT_NOT_NULL(b_buf);
        TEST_ASSERT_NOT_NULL(y_buf);
        TEST_ASSERT_NOT_NULL(ref_buf);

        for (int i = 0; i < n + 1; ++i) {
            x_buf[i] = static_cast<int16_t>(((i * 37) % 1024) - 512);
        }
        for (int i = 0; i < n; ++i) {
            w_buf[i] = static_cast<int16_t>(1024 + ((i * 13) % 256));
            b_buf[i] = static_cast<int16_t>(((i * 7) % 64) - 32);
        }

        TensorBase tw({n}, w_buf, -10, DATA_TYPE_INT16, false);
        TensorBase tb({n}, b_buf, -10, DATA_TYPE_INT16, false);
        TensorBase ty({1, n}, y_buf, -8, DATA_TYPE_INT16, false);

        for (int unalign : {0, 1}) {
            int16_t *xp = x_buf + unalign;
            TensorBase tx({1, n}, xp, -6, DATA_TYPE_INT16, false);

            std::memset(y_buf, 0x5A, bytes);
            module::LayerNormalization ln(-1, 1e-5f, "hwlp_ln_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
            ln.run({&tx, &tw, &tb}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
            layernorm_quant_ref_row<int16_t>(ref_buf, xp, w_buf, b_buf, n, 1e-5f, -6, -10, -10, -8);
            TEST_ASSERT_EQUAL_MEMORY(ref_buf, y_buf, bytes);

            std::memset(y_buf, 0x5A, bytes);
            module::RMSNormalization rms(-1, 1e-5f, "hwlp_rms_s16", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
            rms.run({&tx, &tw}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
            rmsnorm_quant_ref_row<int16_t>(ref_buf, xp, w_buf, n, 1e-5f, -6, -10, -8);
            TEST_ASSERT_EQUAL_MEMORY(ref_buf, y_buf, bytes);
        }

        // LpNorm S16 InnerReduce (L1 & L2) at n = 4096 * 8 (Pass 1 & Pass 2 t0 = 4096)
        TensorBase tx_al({1, n}, x_buf, -6, DATA_TYPE_INT16, false);
        TensorBase ty_lp({1, n}, y_buf, -14, DATA_TYPE_INT16, false);
        for (int p : {1, 2}) {
            std::memset(y_buf, 0x5A, bytes);
            base::LpNormalization lp(-1, p);
            lp(&tx_al, &ty_lp, RUNTIME_MODE_SINGLE_CORE);
            verify_lpnorm_ik_exact<int16_t>(x_buf, y_buf, n, 1, p, -14);
        }

        // LpNorm S16 InnerKeep (L1 & L2) at {4096, 8} (Pass 1 & Pass 2 s0 = 4096)
        TensorBase tx_ik({4096, 8}, x_buf, -6, DATA_TYPE_INT16, false);
        TensorBase ty_ik({4096, 8}, y_buf, -14, DATA_TYPE_INT16, false);
        for (int p : {1, 2}) {
            std::memset(y_buf, 0x5A, bytes);
            base::LpNormalization lp(0, p);
            lp(&tx_ik, &ty_ik, RUNTIME_MODE_SINGLE_CORE);
            verify_lpnorm_ik_exact<int16_t>(x_buf, y_buf, 4096, 8, p, -14);
        }

        heap_caps_free(x_buf);
        heap_caps_free(w_buf);
        heap_caps_free(b_buf);
        heap_caps_free(y_buf);
        heap_caps_free(ref_buf);
    }

    // 2. RMSNorm & LayerNorm S8: n = 4096 * 16 = 65,536 (t0 = 4096 in Pass 1 & Pass 2).
    {
        constexpr int n = 4096 * 16;
        auto *x_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, n, MALLOC_CAP_8BIT));
        auto *w_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, n, MALLOC_CAP_8BIT));
        auto *b_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, n, MALLOC_CAP_8BIT));
        auto *y_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, n, MALLOC_CAP_8BIT));
        auto *ref_buf = static_cast<int8_t *>(heap_caps_aligned_alloc(16, n, MALLOC_CAP_8BIT));
        TEST_ASSERT_NOT_NULL(x_buf);
        TEST_ASSERT_NOT_NULL(w_buf);
        TEST_ASSERT_NOT_NULL(b_buf);
        TEST_ASSERT_NOT_NULL(y_buf);
        TEST_ASSERT_NOT_NULL(ref_buf);

        for (int i = 0; i < n; ++i) {
            x_buf[i] = static_cast<int8_t>(((i * 19) % 100) - 50);
            w_buf[i] = static_cast<int8_t>(16 + ((i * 7) % 16));
            b_buf[i] = static_cast<int8_t>(((i * 5) % 10) - 5);
        }

        TensorBase tx({1, n}, x_buf, -4, DATA_TYPE_INT8, false);
        TensorBase tw({n}, w_buf, -4, DATA_TYPE_INT8, false);
        TensorBase tb({n}, b_buf, -4, DATA_TYPE_INT8, false);
        TensorBase ty({1, n}, y_buf, -3, DATA_TYPE_INT8, false);

        // RMSNorm S8 at n = 4096 * 16 = 65,536 (t0 = 4096 in Pass 1 & Pass 2)
        std::memset(y_buf, 0x5A, n);
        module::RMSNormalization rms(-1, 1e-5f, "hwlp_rms_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        rms.run({&tx, &tw}, {&ty}, RUNTIME_MODE_SINGLE_CORE);
        rmsnorm_quant_ref_row<int8_t>(ref_buf, x_buf, w_buf, n, 1e-5f, -4, -4, -3);
        TEST_ASSERT_EQUAL_MEMORY(ref_buf, y_buf, n);

        // LayerNorm S8 quantized path caps inner_dim at 65,535 (kMaxQuantInnerDim); test max valid n = 65,535
        // (4095 full vectors + 15 tail; LayerNorm S16 above already covers 4096 full vectors > 4095).
        constexpr int ln_s8_n = 65535;
        TensorBase tx_ln({1, ln_s8_n}, x_buf, -4, DATA_TYPE_INT8, false);
        TensorBase tw_ln({ln_s8_n}, w_buf, -4, DATA_TYPE_INT8, false);
        TensorBase tb_ln({ln_s8_n}, b_buf, -4, DATA_TYPE_INT8, false);
        TensorBase ty_ln({1, ln_s8_n}, y_buf, -3, DATA_TYPE_INT8, false);
        std::memset(y_buf, 0x5A, ln_s8_n);
        module::LayerNormalization ln(-1, 1e-5f, "hwlp_ln_s8", MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        ln.run({&tx_ln, &tw_ln, &tb_ln}, {&ty_ln}, RUNTIME_MODE_SINGLE_CORE);
        layernorm_quant_ref_row<int8_t>(ref_buf, x_buf, w_buf, b_buf, ln_s8_n, 1e-5f, -4, -4, -4, -3);
        TEST_ASSERT_EQUAL_MEMORY(ref_buf, y_buf, ln_s8_n);

        heap_caps_free(x_buf);
        heap_caps_free(w_buf);
        heap_caps_free(b_buf);
        heap_caps_free(y_buf);
        heap_caps_free(ref_buf);
    }

    int total_ram_size_end = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    TEST_ASSERT_EQUAL(true, total_ram_size_before == total_ram_size_end);
}
