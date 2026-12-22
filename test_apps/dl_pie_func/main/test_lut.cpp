#include "sdkconfig.h"

#include "dl_base_lut.hpp"
#include "dl_math.hpp"
#include "dl_module_log.hpp"
#include "dl_tool.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "unity.h"
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

static const char *TAG = "TEST DL LUT";

static inline uint16_t rounded_index(int16_t input, int shift)
{
    uint32_t value = (uint16_t)input ^ 0x8000u;
    if (shift == 0) {
        return static_cast<uint16_t>(value);
    }
    uint32_t index = value >> shift;
    uint32_t remainder = value & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1);

#if CONFIG_PIE_V2_BOOST
    if (remainder > half || (remainder == half && (index & 1u))) {
#else
    if (remainder >= half) {
#endif
        index++;
    }
    return (uint16_t)index;
}

static inline void run_lut_kernel(int16_t *output, int16_t *input, int size, int16_t *table, int shift)
{
    dl::base::lut_s16_nearest_neighbor(output, input, size, table, 1 << shift);
}

__attribute__((noinline)) static void lut_s16_scalar(
    int16_t *output, const int16_t *input, int size, const int16_t *table, int shift)
{
    for (int i = 0; i < size; i++) {
        output[i] = table[rounded_index(input[i], shift)];
    }
}

static int16_t *allocate_table(int shift)
{
    // Logical table has indices [0, 65536 / step]. One extra int16 pads
    // the final ESP.LDXQ.32 access.
    size_t count = (65536u >> shift) + 2u;
    int16_t *table = (int16_t *)heap_caps_aligned_alloc(16, count * sizeof(int16_t), MALLOC_CAP_DEFAULT);
    TEST_ASSERT_NOT_NULL(table);

    for (size_t i = 0; i + 1 < count; i++) {
        table[i] = (int16_t)((i * 109u + 37u) & 0xffffu);
    }
    table[count - 1] = 0;
    return table;
}

static void fill_input(int16_t *input, int size, unsigned seed)
{
    static const int16_t edge_values[] = {
        INT16_MIN,
        INT16_MIN + 1,
        -32767,
        -16385,
        -16384,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        16383,
        16384,
        32766,
        INT16_MAX,
    };
    const int edge_count = sizeof(edge_values) / sizeof(edge_values[0]);

    srand(seed);
    for (int i = 0; i < size; i++) {
        input[i] = i < edge_count ? edge_values[i] : (int16_t)(rand() & 0xffff);
    }
}

static void assert_equal_buffers(const int16_t *expected, const int16_t *actual, int size, int shift)
{
    for (int i = 0; i < size; i++) {
        if (expected[i] != actual[i]) {
            ESP_LOGE(TAG, "shift=%d index=%d expected=%d actual=%d", shift, i, (int)expected[i], (int)actual[i]);
            TEST_FAIL_MESSAGE("lut_s16_nearest_neighbor output mismatch");
        }
    }
}

#if CONFIG_PIE_V2_BOOST || CONFIG_PIE_V1_BOOST
static inline void run_lut_s8_kernel(int8_t *output, int8_t *input, int size, int8_t *table)
{
    dl::base::lut_s8(output, input, size, table);
}

__attribute__((noinline)) static void lut_s8_scalar(int8_t *output, const int8_t *input, int size, const int8_t *table)
{
    for (int i = 0; i < size; i++) {
        output[i] = table[(uint8_t)input[i] ^ 0x80u];
    }
}

static void fill_s8_input(int8_t *input, int size, unsigned seed)
{
    static const int8_t edge_values[] = {INT8_MIN, INT8_MIN + 1, -1, 0, 1, INT8_MAX - 1, INT8_MAX};
    const int edge_count = sizeof(edge_values) / sizeof(edge_values[0]);

    srand(seed);
    for (int i = 0; i < size; i++) {
        input[i] = i < edge_count ? edge_values[i] : (int8_t)(rand() & 0xff);
    }
}

static void assert_equal_s8_buffers(const int8_t *expected, const int8_t *actual, int size)
{
    for (int i = 0; i < size; i++) {
        if (expected[i] != actual[i]) {
            ESP_LOGE(TAG, "s8 index=%d expected=%d actual=%d", i, (int)expected[i], (int)actual[i]);
            TEST_FAIL_MESSAGE("lut_s8 output mismatch");
        }
    }
}

TEST_CASE("Test base s8 LUT: precision", "[pie][lut]")
{
    const int sizes[] = {1, 7, 8, 15, 16, 63, 64, 1011, 1024};
    int8_t *table = (int8_t *)heap_caps_aligned_alloc(16, 256, MALLOC_CAP_DEFAULT);
    TEST_ASSERT_NOT_NULL(table);
    for (int i = 0; i < 256; i++) {
        table[i] = (int8_t)((i * 109 + 37) & 0xff);
    }

    for (int size : sizes) {
        int8_t *input = (int8_t *)heap_caps_aligned_alloc(16, size, MALLOC_CAP_DEFAULT);
        int8_t *expected = (int8_t *)heap_caps_aligned_alloc(16, size, MALLOC_CAP_DEFAULT);
        int8_t *actual = (int8_t *)heap_caps_aligned_alloc(16, size, MALLOC_CAP_DEFAULT);
        TEST_ASSERT_NOT_NULL(input);
        TEST_ASSERT_NOT_NULL(expected);
        TEST_ASSERT_NOT_NULL(actual);

        fill_s8_input(input, size, 0x9abcu + (unsigned)size);
        lut_s8_scalar(expected, input, size, table);
        memset(actual, 0xa5, size);
#if CONFIG_PIE_V2_BOOST
        // LUT must not depend on the rounding mode left by a previous PIE kernel.
        dl_esp32p4_cfg_round(ROUND_MODE_HALF_EVEN);
#endif
        run_lut_s8_kernel(actual, input, size, table);
#if CONFIG_PIE_V2_BOOST
        TEST_ASSERT_EQUAL_UINT32(ROUND_MODE_HALF_EVEN, (dl_esp32p4_get_cfg() >> 4) & 0xf);
#endif
        assert_equal_s8_buffers(expected, actual, size);

        heap_caps_free(input);
        heap_caps_free(expected);
        heap_caps_free(actual);
    }
    heap_caps_free(table);
}

TEST_CASE("Test base s8 LUT: speed", "[pie][lut]")
{
    const int sizes[] = {64, 256, 1011, 1024, 4096};
    int8_t *table = (int8_t *)heap_caps_aligned_alloc(16, 256, MALLOC_CAP_DEFAULT);
    TEST_ASSERT_NOT_NULL(table);
    for (int i = 0; i < 256; i++) {
        table[i] = (int8_t)((i * 109 + 37) & 0xff);
    }
    volatile int32_t sink = 0;

    for (int size : sizes) {
        int iterations = 2000000 / size;
        if (iterations < 200) {
            iterations = 200;
        }

        int8_t *input = (int8_t *)heap_caps_aligned_alloc(16, size, MALLOC_CAP_DEFAULT);
        int8_t *scalar_output = (int8_t *)heap_caps_aligned_alloc(16, size, MALLOC_CAP_DEFAULT);
        int8_t *pie_output = (int8_t *)heap_caps_aligned_alloc(16, size, MALLOC_CAP_DEFAULT);
        TEST_ASSERT_NOT_NULL(input);
        TEST_ASSERT_NOT_NULL(scalar_output);
        TEST_ASSERT_NOT_NULL(pie_output);

        fill_s8_input(input, size, 0xdef0u + (unsigned)size);
        lut_s8_scalar(scalar_output, input, size, table);
        run_lut_s8_kernel(pie_output, input, size, table);
        assert_equal_s8_buffers(scalar_output, pie_output, size);

        int64_t start = esp_timer_get_time();
        for (int i = 0; i < iterations; i++) {
            run_lut_s8_kernel(pie_output, input, size, table);
        }
        int64_t pie_time = esp_timer_get_time() - start;

        start = esp_timer_get_time();
        for (int i = 0; i < iterations; i++) {
            lut_s8_scalar(scalar_output, input, size, table);
        }
        int64_t scalar_time = esp_timer_get_time() - start;

        for (int i = 0; i < size; i++) {
            sink += pie_output[i] + scalar_output[i];
        }

        float speedup = pie_time > 0 ? (float)scalar_time / (float)pie_time : 0.0f;
        ESP_LOGI(TAG,
                 "s8 n=%4d | %5d iterations | PIE=%8lld us | scalar=%8lld us | speedup=%.2fx",
                 size,
                 iterations,
                 (long long)pie_time,
                 (long long)scalar_time,
                 (double)speedup);

        heap_caps_free(input);
        heap_caps_free(scalar_output);
        heap_caps_free(pie_output);
    }

    (void)sink;
    heap_caps_free(table);
}

TEST_CASE("Test base s8 LUT: unaligned buffers", "[pie][lut]")
{
    // Force the C fallback by using a 1-byte-offset (=misaligned) input and
    // output. The SIMD kernel would corrupt data if the alignment gate ever
    // regressed.
    const int size = 128;

    int8_t *table = (int8_t *)heap_caps_aligned_alloc(16, 256, MALLOC_CAP_DEFAULT);
    uint8_t *raw_in = (uint8_t *)heap_caps_aligned_alloc(16, size + 1, MALLOC_CAP_DEFAULT);
    uint8_t *raw_out = (uint8_t *)heap_caps_aligned_alloc(16, size + 1, MALLOC_CAP_DEFAULT);
    int8_t *expected = (int8_t *)heap_caps_aligned_alloc(16, size, MALLOC_CAP_DEFAULT);
    TEST_ASSERT_NOT_NULL(table);
    TEST_ASSERT_NOT_NULL(raw_in);
    TEST_ASSERT_NOT_NULL(raw_out);
    TEST_ASSERT_NOT_NULL(expected);

    for (int i = 0; i < 256; i++) {
        table[i] = (int8_t)((i * 109 + 37) & 0xff);
    }

    int8_t *input = (int8_t *)(raw_in + 1);
    int8_t *output = (int8_t *)(raw_out + 1);
    TEST_ASSERT_TRUE(((uintptr_t)input & 0xf) != 0);
    TEST_ASSERT_TRUE(((uintptr_t)output & 0xf) != 0);

    fill_s8_input(input, size, 0xdeadu);
    lut_s8_scalar(expected, input, size, table);
    memset(output, 0xa5, size);
    dl::base::lut_s8(output, input, size, table);
    assert_equal_s8_buffers(expected, output, size);

    heap_caps_free(table);
    heap_caps_free(raw_in);
    heap_caps_free(raw_out);
    heap_caps_free(expected);
}
#endif

TEST_CASE("Test base s16 LUT nearest-neighbor: precision", "[pie][lut]")
{
    const int shifts[] = {0, 1, 2, 3, 4, 8, 15};
    // Include sizes not divisible by 8 so the SIMD chunk + C-tail split is
    // exercised (P4 SIMD processes 8 int16 per iteration).
    const int sizes[] = {7, 8, 15, 16, 17, 23, 55, 64, 1015, 1024};

    for (int shift : shifts) {
        int16_t *table = allocate_table(shift);

        for (int size : sizes) {
            int16_t *input = (int16_t *)heap_caps_aligned_alloc(16, size * sizeof(int16_t), MALLOC_CAP_DEFAULT);
            int16_t *expected = (int16_t *)heap_caps_aligned_alloc(16, size * sizeof(int16_t), MALLOC_CAP_DEFAULT);
            int16_t *actual = (int16_t *)heap_caps_aligned_alloc(16, size * sizeof(int16_t), MALLOC_CAP_DEFAULT);
            TEST_ASSERT_NOT_NULL(input);
            TEST_ASSERT_NOT_NULL(expected);
            TEST_ASSERT_NOT_NULL(actual);

            fill_input(input, size, 0x1234u + (unsigned)shift * 131u + (unsigned)size);
            lut_s16_scalar(expected, input, size, table, shift);
            memset(actual, 0xa5, size * sizeof(int16_t));
            run_lut_kernel(actual, input, size, table, shift);
            assert_equal_buffers(expected, actual, size, shift);

            heap_caps_free(input);
            heap_caps_free(expected);
            heap_caps_free(actual);
        }
        heap_caps_free(table);
    }
}

TEST_CASE("Test base s16 LUT nearest-neighbor: unaligned buffers", "[pie][lut]")
{
    // The base kernel gates the SIMD path on 16-byte alignment of input, output
    // and table. Offsetting a pointer by 2 bytes must force the C fallback and
    // still produce identical results.
    const int shift = 4;
    const int step = 1 << shift;
    const int size = 128;

    int16_t *table = allocate_table(shift);
    uint8_t *raw_in = (uint8_t *)heap_caps_aligned_alloc(16, size * sizeof(int16_t) + 2, MALLOC_CAP_DEFAULT);
    uint8_t *raw_out = (uint8_t *)heap_caps_aligned_alloc(16, size * sizeof(int16_t) + 2, MALLOC_CAP_DEFAULT);
    int16_t *expected = (int16_t *)heap_caps_aligned_alloc(16, size * sizeof(int16_t), MALLOC_CAP_DEFAULT);
    TEST_ASSERT_NOT_NULL(raw_in);
    TEST_ASSERT_NOT_NULL(raw_out);
    TEST_ASSERT_NOT_NULL(expected);

    int16_t *input = (int16_t *)(raw_in + 2);
    int16_t *output = (int16_t *)(raw_out + 2);
    TEST_ASSERT_TRUE(((uintptr_t)input & 0xf) != 0);
    TEST_ASSERT_TRUE(((uintptr_t)output & 0xf) != 0);

    fill_input(input, size, 0xcafeu);
    lut_s16_scalar(expected, input, size, table, shift);
    memset(output, 0xa5, size * sizeof(int16_t));
    dl::base::lut_s16_nearest_neighbor(output, input, size, table, step);
    assert_equal_buffers(expected, output, size, shift);

    heap_caps_free(raw_in);
    heap_caps_free(raw_out);
    heap_caps_free(expected);
    heap_caps_free(table);
}

TEST_CASE("Test base s16 LUT nearest-neighbor: speed", "[pie][lut]")
{
    const int shift = 4;
    const int sizes[] = {64, 256, 1011, 1024, 4096};
    int16_t *table = allocate_table(shift);
    volatile int32_t sink = 0;

    for (int size : sizes) {
        int iterations = 2000000 / size;
        if (iterations < 200) {
            iterations = 200;
        }

        int16_t *input = (int16_t *)heap_caps_aligned_alloc(16, size * sizeof(int16_t), MALLOC_CAP_DEFAULT);
        int16_t *scalar_output = (int16_t *)heap_caps_aligned_alloc(16, size * sizeof(int16_t), MALLOC_CAP_DEFAULT);
        int16_t *pie_output = (int16_t *)heap_caps_aligned_alloc(16, size * sizeof(int16_t), MALLOC_CAP_DEFAULT);
        TEST_ASSERT_NOT_NULL(input);
        TEST_ASSERT_NOT_NULL(scalar_output);
        TEST_ASSERT_NOT_NULL(pie_output);

        fill_input(input, size, 0x5678u + (unsigned)size);
        lut_s16_scalar(scalar_output, input, size, table, shift);
        run_lut_kernel(pie_output, input, size, table, shift);
        assert_equal_buffers(scalar_output, pie_output, size, shift);

        int64_t start = esp_timer_get_time();
        for (int i = 0; i < iterations; i++) {
            run_lut_kernel(pie_output, input, size, table, shift);
        }
        int64_t pie_time = esp_timer_get_time() - start;

        start = esp_timer_get_time();
        for (int i = 0; i < iterations; i++) {
            lut_s16_scalar(scalar_output, input, size, table, shift);
        }
        int64_t scalar_time = esp_timer_get_time() - start;

        for (int i = 0; i < size; i++) {
            sink += pie_output[i] + scalar_output[i];
        }

        float speedup = pie_time > 0 ? (float)scalar_time / (float)pie_time : 0.0f;
        ESP_LOGI(TAG,
                 "n=%4d | %5d iterations | PIE=%8lld us | scalar=%8lld us | speedup=%.2fx",
                 size,
                 iterations,
                 (long long)pie_time,
                 (long long)scalar_time,
                 (double)speedup);

        heap_caps_free(input);
        heap_caps_free(scalar_output);
        heap_caps_free(pie_output);
    }

    (void)sink;
    heap_caps_free(table);
}

TEST_CASE("Test math fast_sigmoidf: int8 saturation boundary", "[pie][math]")
{
    const float edge_inputs[] = {-INFINITY,
                                 -89.0f,
                                 -88.5f,
                                 -88.0f,
                                 -18.0f,
                                 0.0f,
                                 16.25f,
                                 16.5f,
                                 16.64f,
                                 16.75f,
                                 17.0f,
                                 17.25f,
                                 17.328f,
                                 17.33f,
                                 18.0f,
                                 INFINITY};
    for (float x : edge_inputs) {
        const float expected = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(x))));
        const float actual = dl::math::fast_sigmoidf(x);
        uint32_t expected_bits = 0;
        uint32_t actual_bits = 0;
        std::memcpy(&expected_bits, &expected, sizeof(expected_bits));
        std::memcpy(&actual_bits, &actual, sizeof(actual_bits));
        const uint32_t ulp_diff =
            expected_bits > actual_bits ? expected_bits - actual_bits : actual_bits - expected_bits;
        TEST_ASSERT_TRUE_MESSAGE(ulp_diff <= 1u, "fast_sigmoidf edge input exceeded 1 ULP");
    }
    const float nan_out = dl::math::fast_sigmoidf(NAN);
    uint32_t nan_bits = 0;
    std::memcpy(&nan_bits, &nan_out, sizeof(nan_bits));
    TEST_ASSERT_TRUE_MESSAGE((nan_bits & 0x7fffffffu) > 0x7f800000u, "fast_sigmoidf(NAN) did not propagate NaN");

    for (int in_exp = -12; in_exp <= 4; ++in_exp) {
        const float input_scale = DL_SCALE(in_exp);
        for (int out_exp = -12; out_exp <= 4; ++out_exp) {
            const float output_scale = DL_RESCALE(out_exp);
            for (int q = -128; q <= 127; ++q) {
                const float x = static_cast<float>(q) * input_scale;
                const float ref_sig = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(x))));
                const float fast_sig = dl::math::fast_sigmoidf(x);

                int8_t ref_s = 0;
                int8_t fast_s = 0;
                dl::tool::truncate(ref_s, dl::tool::round(ref_sig * output_scale));
                dl::tool::truncate(fast_s, dl::tool::round(fast_sig * output_scale));
                TEST_ASSERT_EQUAL_INT8_MESSAGE(ref_s, fast_s, "int8 Sigmoid mismatch vs double reference");

                int8_t ref_w = 0;
                int8_t fast_w = 0;
                dl::tool::truncate(ref_w, dl::tool::round(ref_sig * x * output_scale));
                dl::tool::truncate(fast_w, dl::tool::round(fast_sig * x * output_scale));
                TEST_ASSERT_EQUAL_INT8_MESSAGE(ref_w, fast_w, "int8 Swish mismatch vs double reference");
            }
        }
    }
}

TEST_CASE("Test module log fast_logf: special values and ULP", "[pie][math]")
{
    const float special_inputs[] = {-INFINITY, -1.0f, -0.0f, 0.0f, 1e-40f, 1.0f, FLT_MAX, INFINITY};
    for (float x : special_inputs) {
        const float expected = logf(x);
        const float actual = dl::module::Log::fast_logf(x);
        uint32_t expected_bits = 0;
        uint32_t actual_bits = 0;
        std::memcpy(&expected_bits, &expected, sizeof(expected_bits));
        std::memcpy(&actual_bits, &actual, sizeof(actual_bits));
        if ((expected_bits & 0x7fffffffu) > 0x7f800000u) {
            TEST_ASSERT_TRUE_MESSAGE((actual_bits & 0x7fffffffu) > 0x7f800000u,
                                     "fast_logf did not return NaN for invalid input");
        } else {
            const uint32_t ulp_diff =
                expected_bits > actual_bits ? expected_bits - actual_bits : actual_bits - expected_bits;
            TEST_ASSERT_TRUE_MESSAGE(ulp_diff <= 2u, "fast_logf special input exceeded 2 ULP");
        }
    }
    const float nan_out = dl::module::Log::fast_logf(NAN);
    uint32_t nan_bits = 0;
    std::memcpy(&nan_bits, &nan_out, sizeof(nan_bits));
    TEST_ASSERT_TRUE_MESSAGE((nan_bits & 0x7fffffffu) > 0x7f800000u, "fast_logf(NAN) did not propagate NaN");

    for (int exp = -126; exp <= 127; exp += 3) {
        for (int mant = 0; mant < 64; ++mant) {
            const uint32_t bits = (static_cast<uint32_t>(exp + 127) << 23) | (static_cast<uint32_t>(mant) << 17);
            float x = 0.0f;
            std::memcpy(&x, &bits, sizeof(x));
            const float expected = static_cast<float>(std::log(static_cast<double>(x)));
            const float actual = dl::module::Log::fast_logf(x);
            uint32_t expected_bits = 0;
            uint32_t actual_bits = 0;
            std::memcpy(&expected_bits, &expected, sizeof(expected_bits));
            std::memcpy(&actual_bits, &actual, sizeof(actual_bits));
            const uint32_t ulp_diff =
                expected_bits > actual_bits ? expected_bits - actual_bits : actual_bits - expected_bits;
            TEST_ASSERT_TRUE_MESSAGE(ulp_diff <= 2u, "fast_logf normal input exceeded 2 ULP");
        }
    }
}
