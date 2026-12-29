#include "dl_module_gru.hpp"
#include "esp_heap_caps.h"
#include "unity.h"
#include <cstdint>
#include <cstring>
#include <vector>

using namespace dl;

namespace {

uint32_t next_lcg(uint32_t &state)
{
    state = state * 1664525u + 1013904223u;
    return state;
}

template <typename T>
void fill_pattern(TensorBase &tensor, uint32_t seed, int range)
{
    T *ptr = tensor.get_element_ptr<T>();
    uint32_t s = seed;
    for (int i = 0; i < tensor.get_size(); ++i) {
        int val = static_cast<int>((next_lcg(s) >> 16) % static_cast<uint32_t>(2 * range + 1)) - range;
        ptr[i] = static_cast<T>(val);
    }
}

void fill_float_pattern(TensorBase &tensor, uint32_t seed, float scale)
{
    float *ptr = tensor.get_element_ptr<float>();
    uint32_t s = seed;
    for (int i = 0; i < tensor.get_size(); ++i) {
        int val = static_cast<int>((next_lcg(s) >> 16) % 2001u) - 1000;
        ptr[i] = static_cast<float>(val) * 0.001f * scale;
    }
}

template <typename T>
void verify_gru_quant_batch_vs_single(int seq_length,
                                      int batch_size,
                                      int input_size,
                                      int hidden_size,
                                      int direction_num,
                                      bool with_bias,
                                      bool with_init_h,
                                      int init_h_exp_delta = 0,
                                      int bias_boost = 0)
{
    constexpr bool is_s8 = std::is_same_v<T, int8_t>;
    constexpr dtype_t dtype = is_s8 ? DATA_TYPE_INT8 : DATA_TYPE_INT16;
    constexpr quant_type_t qtype = is_s8 ? QUANT_TYPE_SYMM_8BIT : QUANT_TYPE_SYMM_16BIT;
    const int x_exp = is_s8 ? -5 : -11;
    const int w_exp = is_s8 ? -6 : -14;
    const int r_exp = is_s8 ? -6 : -15;
    const int h_exp = is_s8 ? -6 : -15;
    const int gate_exp = is_s8 ? -8 : -9;
    const int val_range = is_s8 ? 48 : 2048;

    TensorBase x({seq_length, batch_size, input_size}, nullptr, x_exp, dtype);
    TensorBase w({direction_num, 3 * hidden_size, input_size}, nullptr, w_exp, dtype);
    TensorBase r({direction_num, 3 * hidden_size, hidden_size}, nullptr, r_exp, dtype);
    TensorBase b({direction_num, 6 * hidden_size}, nullptr, gate_exp, DATA_TYPE_INT16);
    TensorBase init_h({direction_num, batch_size, hidden_size}, nullptr, h_exp + init_h_exp_delta, dtype);
    TensorBase y({seq_length, direction_num, batch_size, hidden_size}, nullptr, h_exp, dtype);
    TensorBase y_h({direction_num, batch_size, hidden_size}, nullptr, h_exp, dtype);

    const uint32_t seed_base = static_cast<uint32_t>(seq_length * 131 + batch_size * 37 + input_size * 17 +
                                                     hidden_size * 7 + direction_num * 3);
    fill_pattern<T>(x, seed_base + 1u, val_range);
    fill_pattern<T>(w, seed_base + 2u, val_range);
    fill_pattern<T>(r, seed_base + 3u, val_range);
    fill_pattern<int16_t>(b, seed_base + 4u, 256);
    if (bias_boost != 0) {
        int16_t *b_ptr = b.get_element_ptr<int16_t>();
        for (int i = 0; i < b.get_size(); ++i) {
            b_ptr[i] = (i % 2 == 0) ? static_cast<int16_t>(bias_boost) : static_cast<int16_t>(-bias_boost);
        }
    }
    fill_pattern<T>(init_h, seed_base + 5u, val_range);

    module::GRU gru_batched("gru_batched", hidden_size, direction_num, 0, gate_exp, MODULE_NON_INPLACE, qtype);
    std::vector<std::vector<int>> in_shapes = {x.get_shape(), w.get_shape(), r.get_shape()};
    auto out_shapes = gru_batched.get_output_shape(in_shapes);
    TEST_ASSERT_EQUAL_UINT32(2, out_shapes.size());
    TEST_ASSERT_TRUE(out_shapes[0] == std::vector<int>({seq_length, direction_num, batch_size, hidden_size}));
    TEST_ASSERT_TRUE(out_shapes[1] == std::vector<int>({direction_num, batch_size, hidden_size}));

    std::vector<TensorBase *> batched_inputs = {&x, &w, &r};
    if (with_bias || with_init_h) {
        batched_inputs.push_back(with_bias ? &b : nullptr);
    }
    if (with_init_h) {
        batched_inputs.push_back(nullptr); // sequence_lens
        batched_inputs.push_back(&init_h);
    }
    gru_batched.run(batched_inputs, {&y, &y_h});

    // Compare each batch stream against an independent batch_size=1 GRU run.
    TensorBase x1({seq_length, 1, input_size}, nullptr, x_exp, dtype);
    TensorBase h1_init({direction_num, 1, hidden_size}, nullptr, h_exp + init_h_exp_delta, dtype);
    TensorBase y1({seq_length, direction_num, 1, hidden_size}, nullptr, h_exp, dtype);
    TensorBase yh1({direction_num, 1, hidden_size}, nullptr, h_exp, dtype);

    const T *x_ptr = x.get_element_ptr<T>();
    const T *ih_ptr = init_h.get_element_ptr<T>();
    const T *y_ptr = y.get_element_ptr<T>();
    const T *yh_ptr = y_h.get_element_ptr<T>();

    for (int batch = 0; batch < batch_size; ++batch) {
        T *x1_ptr = x1.get_element_ptr<T>();
        for (int t = 0; t < seq_length; ++t) {
            memcpy(x1_ptr + t * input_size,
                   x_ptr + (t * batch_size + batch) * input_size,
                   static_cast<size_t>(input_size) * sizeof(T));
        }
        if (with_init_h) {
            T *h1_ptr = h1_init.get_element_ptr<T>();
            for (int di = 0; di < direction_num; ++di) {
                memcpy(h1_ptr + di * hidden_size,
                       ih_ptr + (di * batch_size + batch) * hidden_size,
                       static_cast<size_t>(hidden_size) * sizeof(T));
            }
        }

        module::GRU gru_ref("gru_ref", hidden_size, direction_num, 0, gate_exp, MODULE_NON_INPLACE, qtype);
        std::vector<TensorBase *> ref_inputs = {&x1, &w, &r};
        if (with_bias || with_init_h) {
            ref_inputs.push_back(with_bias ? &b : nullptr);
        }
        if (with_init_h) {
            ref_inputs.push_back(nullptr);
            ref_inputs.push_back(&h1_init);
        }
        gru_ref.run(ref_inputs, {&y1, &yh1});

        // Verify batch_size == 1 never allocates batch tile buffers.
        TEST_ASSERT_NULL(gru_ref.m_batch_xt);
        TEST_ASSERT_NULL(gru_ref.m_batch_ht);
        TEST_ASSERT_NULL(gru_ref.m_batch_wx);
        TEST_ASSERT_NULL(gru_ref.m_batch_rh);

        const T *y1_ptr = y1.get_element_ptr<T>();
        const T *yh1_ptr = yh1.get_element_ptr<T>();
        for (int t = 0; t < seq_length; ++t) {
            for (int di = 0; di < direction_num; ++di) {
                const T *actual_y = y_ptr + ((t * direction_num + di) * batch_size + batch) * hidden_size;
                const T *ref_y = y1_ptr + (t * direction_num + di) * hidden_size;
                for (int h = 0; h < hidden_size; ++h) {
                    TEST_ASSERT_EQUAL_INT(static_cast<int>(ref_y[h]), static_cast<int>(actual_y[h]));
                }
            }
        }
        for (int di = 0; di < direction_num; ++di) {
            const T *actual_h = yh_ptr + (di * batch_size + batch) * hidden_size;
            const T *ref_h = yh1_ptr + di * hidden_size;
            for (int h = 0; h < hidden_size; ++h) {
                TEST_ASSERT_EQUAL_INT(static_cast<int>(ref_h[h]), static_cast<int>(actual_h[h]));
            }
        }
    }
}

void verify_gru_float_batch_vs_single(int seq_length,
                                      int batch_size,
                                      int input_size,
                                      int hidden_size,
                                      int direction_num,
                                      bool with_bias,
                                      bool with_init_h)
{
    TensorBase x({seq_length, batch_size, input_size}, nullptr, 0, DATA_TYPE_FLOAT);
    TensorBase w({direction_num, 3 * hidden_size, input_size}, nullptr, 0, DATA_TYPE_FLOAT);
    TensorBase r({direction_num, 3 * hidden_size, hidden_size}, nullptr, 0, DATA_TYPE_FLOAT);
    TensorBase b({direction_num, 6 * hidden_size}, nullptr, 0, DATA_TYPE_FLOAT);
    TensorBase init_h({direction_num, batch_size, hidden_size}, nullptr, 0, DATA_TYPE_FLOAT);
    TensorBase y({seq_length, direction_num, batch_size, hidden_size}, nullptr, 0, DATA_TYPE_FLOAT);
    TensorBase y_h({direction_num, batch_size, hidden_size}, nullptr, 0, DATA_TYPE_FLOAT);

    const uint32_t seed_base = static_cast<uint32_t>(seq_length * 97 + batch_size * 29 + input_size * 11 + hidden_size);
    fill_float_pattern(x, seed_base + 1u, 1.0f);
    fill_float_pattern(w, seed_base + 2u, 0.3f);
    fill_float_pattern(r, seed_base + 3u, 0.3f);
    fill_float_pattern(b, seed_base + 4u, 0.2f);
    fill_float_pattern(init_h, seed_base + 5u, 0.5f);

    module::GRU gru_batched("gru_f32", hidden_size, direction_num, 0, -8, MODULE_NON_INPLACE, QUANT_TYPE_FLOAT32);
    std::vector<TensorBase *> batched_inputs = {&x, &w, &r};
    if (with_bias || with_init_h) {
        batched_inputs.push_back(with_bias ? &b : nullptr);
    }
    if (with_init_h) {
        batched_inputs.push_back(nullptr);
        batched_inputs.push_back(&init_h);
    }
    gru_batched.run(batched_inputs, {&y, &y_h});

    TensorBase x1({seq_length, 1, input_size}, nullptr, 0, DATA_TYPE_FLOAT);
    TensorBase h1_init({direction_num, 1, hidden_size}, nullptr, 0, DATA_TYPE_FLOAT);
    TensorBase y1({seq_length, direction_num, 1, hidden_size}, nullptr, 0, DATA_TYPE_FLOAT);
    TensorBase yh1({direction_num, 1, hidden_size}, nullptr, 0, DATA_TYPE_FLOAT);

    const float *x_ptr = x.get_element_ptr<float>();
    const float *ih_ptr = init_h.get_element_ptr<float>();
    const float *y_ptr = y.get_element_ptr<float>();
    const float *yh_ptr = y_h.get_element_ptr<float>();

    for (int batch = 0; batch < batch_size; ++batch) {
        float *x1_ptr = x1.get_element_ptr<float>();
        for (int t = 0; t < seq_length; ++t) {
            memcpy(x1_ptr + t * input_size,
                   x_ptr + (t * batch_size + batch) * input_size,
                   static_cast<size_t>(input_size) * sizeof(float));
        }
        if (with_init_h) {
            float *h1_ptr = h1_init.get_element_ptr<float>();
            for (int di = 0; di < direction_num; ++di) {
                memcpy(h1_ptr + di * hidden_size,
                       ih_ptr + (di * batch_size + batch) * hidden_size,
                       static_cast<size_t>(hidden_size) * sizeof(float));
            }
        }

        module::GRU gru_ref("gru_f32_ref", hidden_size, direction_num, 0, -8, MODULE_NON_INPLACE, QUANT_TYPE_FLOAT32);
        std::vector<TensorBase *> ref_inputs = {&x1, &w, &r};
        if (with_bias || with_init_h) {
            ref_inputs.push_back(with_bias ? &b : nullptr);
        }
        if (with_init_h) {
            ref_inputs.push_back(nullptr);
            ref_inputs.push_back(&h1_init);
        }
        gru_ref.run(ref_inputs, {&y1, &yh1});

        const float *y1_ptr = y1.get_element_ptr<float>();
        const float *yh1_ptr = yh1.get_element_ptr<float>();
        for (int t = 0; t < seq_length; ++t) {
            for (int di = 0; di < direction_num; ++di) {
                const float *actual_y = y_ptr + ((t * direction_num + di) * batch_size + batch) * hidden_size;
                const float *ref_y = y1_ptr + (t * direction_num + di) * hidden_size;
                for (int h = 0; h < hidden_size; ++h) {
                    TEST_ASSERT_EQUAL_FLOAT(ref_y[h], actual_y[h]);
                }
            }
        }
        for (int di = 0; di < direction_num; ++di) {
            const float *actual_h = yh_ptr + (di * batch_size + batch) * hidden_size;
            const float *ref_h = yh1_ptr + di * hidden_size;
            for (int h = 0; h < hidden_size; ++h) {
                TEST_ASSERT_EQUAL_FLOAT(ref_h[h], actual_h[h]);
            }
        }
    }
}

template <typename T>
void verify_gru_streaming_and_reset(int batch_size, int seq_length, int input_size, int hidden_size, bool with_init_h)
{
    constexpr bool is_f32 = std::is_same_v<T, float>;
    constexpr bool is_s8 = std::is_same_v<T, int8_t>;
    constexpr dtype_t dtype = is_f32 ? DATA_TYPE_FLOAT : (is_s8 ? DATA_TYPE_INT8 : DATA_TYPE_INT16);
    constexpr dtype_t b_dtype = is_f32 ? DATA_TYPE_FLOAT : DATA_TYPE_INT16;
    constexpr quant_type_t qtype = is_f32 ? QUANT_TYPE_FLOAT32 : (is_s8 ? QUANT_TYPE_SYMM_8BIT : QUANT_TYPE_SYMM_16BIT);
    const int x_exp = is_f32 ? 0 : (is_s8 ? -5 : -11);
    const int w_exp = is_f32 ? 0 : (is_s8 ? -6 : -14);
    const int r_exp = is_f32 ? 0 : (is_s8 ? -6 : -15);
    const int h_exp = is_f32 ? 0 : (is_s8 ? -6 : -15);
    const int gate_exp = is_f32 ? -8 : (is_s8 ? -8 : -9);

    TensorBase x_a({seq_length, batch_size, input_size}, nullptr, x_exp, dtype);
    TensorBase x_b({seq_length, batch_size, input_size}, nullptr, x_exp, dtype);
    TensorBase w({1, 3 * hidden_size, input_size}, nullptr, w_exp, dtype);
    TensorBase r({1, 3 * hidden_size, hidden_size}, nullptr, r_exp, dtype);
    TensorBase b({1, 6 * hidden_size}, nullptr, is_f32 ? 0 : gate_exp, b_dtype);
    TensorBase h0_a({1, batch_size, hidden_size}, nullptr, h_exp, dtype);
    TensorBase h0_b({1, batch_size, hidden_size}, nullptr, h_exp, dtype);

    if constexpr (is_f32) {
        fill_float_pattern(x_a, 101u, 0.8f);
        fill_float_pattern(x_b, 202u, 0.8f);
        fill_float_pattern(w, 303u, 0.3f);
        fill_float_pattern(r, 404u, 0.3f);
        fill_float_pattern(b, 505u, 0.2f);
        fill_float_pattern(h0_a, 606u, 0.5f);
        fill_float_pattern(h0_b, 707u, -0.4f);
    } else {
        const int range = is_s8 ? 48 : 2048;
        fill_pattern<T>(x_a, 101u, range);
        fill_pattern<T>(x_b, 202u, range);
        fill_pattern<T>(w, 303u, range);
        fill_pattern<T>(r, 404u, range);
        fill_pattern<int16_t>(b, 505u, 256);
        fill_pattern<T>(h0_a, 606u, range);
        fill_pattern<T>(h0_b, 707u, range);
    }

    TensorBase y1({seq_length, 1, batch_size, hidden_size}, nullptr, h_exp, dtype);
    TensorBase yh1({1, batch_size, hidden_size}, nullptr, h_exp, dtype);
    TensorBase y2({seq_length, 1, batch_size, hidden_size}, nullptr, h_exp, dtype);
    TensorBase yh2({1, batch_size, hidden_size}, nullptr, h_exp, dtype);
    TensorBase y3({seq_length, 1, batch_size, hidden_size}, nullptr, h_exp, dtype);
    TensorBase yh3({1, batch_size, hidden_size}, nullptr, h_exp, dtype);

    module::GRU gru("gru_stream", hidden_size, 1, 0, gate_exp, MODULE_NON_INPLACE, qtype);
    if (with_init_h) {
        gru.run({&x_a, &w, &r, &b, nullptr, &h0_a}, {&y1, &yh1});
        // Second call without reset() must carry m_h_prev (= yh1) and ignore h0_b.
        gru.run({&x_b, &w, &r, &b, nullptr, &h0_b}, {&y2, &yh2});
    } else {
        gru.run({&x_a, &w, &r, &b}, {&y1, &yh1});
        gru.run({&x_b, &w, &r, &b}, {&y2, &yh2});
    }

    // Verify step 2 equals a fresh GRU seeded explicitly with yh1.
    TensorBase y2_expected({seq_length, 1, batch_size, hidden_size}, nullptr, h_exp, dtype);
    TensorBase yh2_expected({1, batch_size, hidden_size}, nullptr, h_exp, dtype);
    module::GRU gru_step2_ref("gru_step2_ref", hidden_size, 1, 0, gate_exp, MODULE_NON_INPLACE, qtype);
    gru_step2_ref.run({&x_b, &w, &r, &b, nullptr, &yh1}, {&y2_expected, &yh2_expected});
    TEST_ASSERT_EQUAL(0, memcmp(y2_expected.get_element_ptr(), y2.get_element_ptr(), y2.get_bytes()));
    TEST_ASSERT_EQUAL(0, memcmp(yh2_expected.get_element_ptr(), yh2.get_element_ptr(), yh2.get_bytes()));

    // After reset(), running again with the first call's inputs must reproduce Run 1 bit-for-bit.
    gru.reset();
    if (with_init_h) {
        gru.run({&x_a, &w, &r, &b, nullptr, &h0_a}, {&y3, &yh3});
    } else {
        gru.run({&x_a, &w, &r, &b}, {&y3, &yh3});
    }
    TEST_ASSERT_EQUAL(0, memcmp(y1.get_element_ptr(), y3.get_element_ptr(), y1.get_bytes()));
    TEST_ASSERT_EQUAL(0, memcmp(yh1.get_element_ptr(), yh3.get_element_ptr(), yh1.get_bytes()));
}

} // namespace

TEST_CASE("Test GRU batched int16 parity and saturation", "[op][gru]")
{
    // Includes LBMCRN sub-band shape (seq=1, batch=33, input=16, hidden=24),
    // partial/multi-tile batches (1, 4, 5, 8, 16, 33), multi-step sequences,
    // no-bias, initial_h with exponent conversion, bidirectional, and bias saturation.
    verify_gru_quant_batch_vs_single<int16_t>(1, 1, 16, 24, 1, true, true);
    verify_gru_quant_batch_vs_single<int16_t>(1, 4, 16, 16, 1, true, false);
    verify_gru_quant_batch_vs_single<int16_t>(2, 5, 11, 13, 1, false, true);
    verify_gru_quant_batch_vs_single<int16_t>(4, 8, 16, 16, 1, true, true, -2);
    verify_gru_quant_batch_vs_single<int16_t>(2, 16, 16, 24, 1, true, true);
    verify_gru_quant_batch_vs_single<int16_t>(1, 33, 16, 24, 1, true, true);
    verify_gru_quant_batch_vs_single<int16_t>(2, 9, 16, 16, 2, true, true);
    // Extreme bias values force DL_CLIP saturation on int16 gate sums.
    verify_gru_quant_batch_vs_single<int16_t>(1, 9, 16, 16, 1, true, true, 0, 32000);
}

TEST_CASE("Test GRU batched int8 parity", "[op][gru]")
{
    verify_gru_quant_batch_vs_single<int8_t>(1, 1, 16, 16, 1, true, true);
    verify_gru_quant_batch_vs_single<int8_t>(1, 4, 16, 16, 1, true, false);
    verify_gru_quant_batch_vs_single<int8_t>(2, 5, 11, 13, 1, false, true);
    verify_gru_quant_batch_vs_single<int8_t>(4, 8, 16, 16, 1, true, true, -1);
    verify_gru_quant_batch_vs_single<int8_t>(2, 16, 16, 16, 1, true, true);
    verify_gru_quant_batch_vs_single<int8_t>(1, 33, 16, 24, 1, true, true);
    verify_gru_quant_batch_vs_single<int8_t>(2, 9, 16, 16, 2, true, true);
}

TEST_CASE("Test GRU batched float32 parity", "[op][gru]")
{
    verify_gru_float_batch_vs_single(1, 1, 8, 12, 1, true, true);
    verify_gru_float_batch_vs_single(1, 4, 8, 12, 1, true, false);
    verify_gru_float_batch_vs_single(2, 5, 7, 9, 1, false, true);
    verify_gru_float_batch_vs_single(4, 8, 16, 16, 1, true, true);
    verify_gru_float_batch_vs_single(1, 33, 16, 24, 1, true, true);
    verify_gru_float_batch_vs_single(2, 9, 8, 12, 2, true, true);
}

TEST_CASE("Test GRU batched streaming state and reset semantics", "[op][gru]")
{
    // Warm up static shared_lut map entries for gate exponents -8 and -9 before
    // checking heap balance so standalone execution of this test is deterministic.
    {
        module::GRU warm_s8("warm_s8", 8, 1, 0, -8, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_8BIT);
        module::GRU warm_s16("warm_s16", 8, 1, 0, -9, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
    }
    const size_t free_before = heap_caps_get_free_size(MALLOC_CAP_8BIT);

    {
        verify_gru_streaming_and_reset<int16_t>(9, 2, 16, 16, true);
        verify_gru_streaming_and_reset<int16_t>(33, 1, 16, 24, false);
        verify_gru_streaming_and_reset<int8_t>(9, 2, 16, 16, true);
        verify_gru_streaming_and_reset<int8_t>(16, 1, 16, 16, false);
        verify_gru_streaming_and_reset<float>(9, 2, 8, 12, true);
        verify_gru_streaming_and_reset<float>(5, 2, 7, 9, false);

        // Bidirectional GRU must re-seed from initial_h on every call without reset().
        TensorBase x({2, 4, 8}, nullptr, -11, DATA_TYPE_INT16);
        TensorBase w({2, 24, 8}, nullptr, -14, DATA_TYPE_INT16);
        TensorBase r({2, 24, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase h0_a({2, 4, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase h0_b({2, 4, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase y_a({2, 2, 4, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase yh_a({2, 4, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase y_b({2, 2, 4, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase yh_b({2, 4, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase y_b_ref({2, 2, 4, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase yh_b_ref({2, 4, 8}, nullptr, -15, DATA_TYPE_INT16);

        fill_pattern<int16_t>(x, 11u, 1024);
        fill_pattern<int16_t>(w, 12u, 1024);
        fill_pattern<int16_t>(r, 13u, 1024);
        fill_pattern<int16_t>(h0_a, 14u, 1024);
        fill_pattern<int16_t>(h0_b, 15u, 1024);

        module::GRU bi_gru("bi_gru", 8, 2, 0, -9, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        bi_gru.run({&x, &w, &r, nullptr, nullptr, &h0_a}, {&y_a, &yh_a});
        bi_gru.run({&x, &w, &r, nullptr, nullptr, &h0_b}, {&y_b, &yh_b});

        module::GRU bi_ref("bi_ref", 8, 2, 0, -9, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        bi_ref.run({&x, &w, &r, nullptr, nullptr, &h0_b}, {&y_b_ref, &yh_b_ref});
        TEST_ASSERT_EQUAL(0, memcmp(y_b_ref.get_element_ptr(), y_b.get_element_ptr(), y_b.get_bytes()));
        TEST_ASSERT_EQUAL(0, memcmp(yh_b_ref.get_element_ptr(), yh_b.get_element_ptr(), yh_b.get_bytes()));

        // Reusing a single GRU instance across batch=1 -> batch=4 -> batch=1 must
        // cleanly reallocate m_h_prev without leaking or corrupting outputs.
        TensorBase x1({1, 1, 8}, nullptr, -11, DATA_TYPE_INT16);
        TensorBase x4({1, 4, 8}, nullptr, -11, DATA_TYPE_INT16);
        TensorBase w1({1, 24, 8}, nullptr, -14, DATA_TYPE_INT16);
        TensorBase r1({1, 24, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase y1({1, 1, 1, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase yh1({1, 1, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase y4({1, 1, 4, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase yh4({1, 4, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase y1_again({1, 1, 1, 8}, nullptr, -15, DATA_TYPE_INT16);
        TensorBase yh1_again({1, 1, 8}, nullptr, -15, DATA_TYPE_INT16);
        fill_pattern<int16_t>(x1, 21u, 1024);
        fill_pattern<int16_t>(x4, 22u, 1024);
        fill_pattern<int16_t>(w1, 23u, 1024);
        fill_pattern<int16_t>(r1, 24u, 1024);

        module::GRU switch_gru("switch_gru", 8, 1, 0, -9, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
        switch_gru.run({&x1, &w1, &r1}, {&y1, &yh1});
        switch_gru.run({&x4, &w1, &r1}, {&y4, &yh4});
        switch_gru.run({&x1, &w1, &r1}, {&y1_again, &yh1_again});
        TEST_ASSERT_EQUAL(0, memcmp(y1.get_element_ptr(), y1_again.get_element_ptr(), y1.get_bytes()));
        TEST_ASSERT_EQUAL(0, memcmp(yh1.get_element_ptr(), yh1_again.get_element_ptr(), yh1.get_bytes()));
    }

    // All GRU/LUT/batch buffers must be freed once out of scope; allow a tiny
    // tolerance (<= 64 B) for std::weak_ptr control-block / allocator bookkeeping.
    const size_t free_after = heap_caps_get_free_size(MALLOC_CAP_8BIT);
    const size_t leak_bytes = (free_before > free_after) ? (free_before - free_after) : 0;
    TEST_ASSERT_LESS_OR_EQUAL_UINT32(64, static_cast<uint32_t>(leak_bytes));
}

TEST_CASE("Test GRU unsupported and invalid input error handling", "[op][gru]")
{
    TensorBase x({1, 4, 8}, nullptr, -11, DATA_TYPE_INT16);
    TensorBase w({1, 24, 8}, nullptr, -14, DATA_TYPE_INT16);
    TensorBase r({1, 24, 8}, nullptr, -15, DATA_TYPE_INT16);
    TensorBase y({1, 1, 4, 8}, nullptr, -15, DATA_TYPE_INT16);
    TensorBase y_h({1, 4, 8}, nullptr, -15, DATA_TYPE_INT16);

    auto fill_sentinel = [&]() {
        int16_t *yp = y.get_element_ptr<int16_t>();
        for (int i = 0; i < y.get_size(); ++i) {
            yp[i] = 12345;
        }
        int16_t *hp = y_h.get_element_ptr<int16_t>();
        for (int i = 0; i < y_h.get_size(); ++i) {
            hp[i] = -12345;
        }
    };
    auto assert_sentinel_untouched = [&]() {
        const int16_t *yp = y.get_element_ptr<int16_t>();
        for (int i = 0; i < y.get_size(); ++i) {
            TEST_ASSERT_EQUAL_INT16(12345, yp[i]);
        }
        const int16_t *hp = y_h.get_element_ptr<int16_t>();
        for (int i = 0; i < y_h.get_size(); ++i) {
            TEST_ASSERT_EQUAL_INT16(-12345, hp[i]);
        }
    };

    // Unsupported layout=1
    module::GRU bad_layout("bad_layout", 8, 1, 1, -9, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
    std::vector<std::vector<int>> shapes = {{1, 4, 8}, {1, 24, 8}, {1, 24, 8}};
    TEST_ASSERT_TRUE(bad_layout.get_output_shape(shapes).empty());
    fill_sentinel();
    bad_layout.run({&x, &w, &r}, {&y, &y_h});
    assert_sentinel_untouched();

    // Unsupported direction_num=3
    module::GRU bad_dir("bad_dir", 8, 3, 0, -9, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
    TEST_ASSERT_TRUE(bad_dir.get_output_shape(shapes).empty());
    fill_sentinel();
    bad_dir.run({&x, &w, &r}, {&y, &y_h});
    assert_sentinel_untouched();

    // Non-positive batch_size in get_output_shape
    module::GRU valid_gru("valid_gru", 8, 1, 0, -9, MODULE_NON_INPLACE, QUANT_TYPE_SYMM_16BIT);
    std::vector<std::vector<int>> zero_batch_shapes = {{1, 0, 8}, {1, 24, 8}, {1, 24, 8}};
    TEST_ASSERT_TRUE(valid_gru.get_output_shape(zero_batch_shapes).empty());

    // Undersized initial_h (batch=1 tensor passed to batch=4 GRU) must fail cleanly
    // and leave m_reset_state == true for a subsequent valid call.
    TensorBase small_init_h({1, 1, 8}, nullptr, -15, DATA_TYPE_INT16);
    fill_sentinel();
    valid_gru.run({&x, &w, &r, nullptr, nullptr, &small_init_h}, {&y, &y_h});
    assert_sentinel_untouched();
    TEST_ASSERT_TRUE(valid_gru.m_reset_state);

    // Mismatched tensor dtype (float passed to int16 GRU)
    TensorBase x_f32({1, 4, 8}, nullptr, 0, DATA_TYPE_FLOAT);
    fill_sentinel();
    valid_gru.run({&x_f32, &w, &r}, {&y, &y_h});
    assert_sentinel_untouched();
}
