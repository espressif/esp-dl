#pragma once

#include "dl_define.hpp"
#include "dl_tool.hpp"
#include <cmath>
#include <functional>

namespace dl {

/**
 * @brief Abstract activation function interface.
 *
 * @param x Input value
 * @return Output value after applying the activation function
 */
using ActivationFunction = std::function<float(float)>;

namespace math {

/**
 * @brief x^a.
 *
 * @param x as a base
 * @param a as an exponent
 * @return x^a
 */
inline float power(float x, int a)
{
    if (a > 0) {
        return x * power(x, a - 1);
    } else if (a < 0) {
        return 1 / (x * power(x, -a - 1));
    } else {
        return 1.f;
    }
}

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstrict-aliasing"
#pragma GCC diagnostic ignored "-Wuninitialized"

/**
 * @brief sqrt(x).
 *
 * @param x as a base
 * @return sqrt(x)
 */
inline float sqrt_quick(float x)
{
    const int result = 0x1fbb4000 + (*(int *)&x >> 1);
    return *(float *)&result;
}

/**
 * @brief 1/sqrt(x).
 *
 * @param x as a base
 * @return 1/sqrt(x)
 */
inline float fast_inv_sqrt(float x)
{
#if DL_FAST_MATH
    float xhalf = 0.5f * x;
    int i = *(int *)&x;             // get bits for floating value
    i = 0x5f375a86 - (i >> 1);      // gives initial guess y0
    x = *(float *)&i;               // convert bits back to float
    x = x * (1.5f - xhalf * x * x); // Newton step, repeating increases accuracy
    return x;
#else
    return 1.0f / sqrtf(x);
#endif
}
#pragma GCC diagnostic pop

static const float EN = 0.00001f;

/**
 * @brief sqrt(x).
 *
 * @param x as a base
 * @return sqrt(x)
 */
inline float sqrt_newton(float x)
{
    /**
     * Use Newton iteration method to find the square root
     * */
    if (x == 0.f)
        return 0.f;
    float result = x;
    float last_value;
    do {
        last_value = result;
        result = (last_value + x / last_value) * 0.5;
    } while (DL_ABS(result - last_value) > EN);
    return result;
}

/**
 * @brief n-th root of x.
 *
 * @param x as a base
 * @param n root times
 * @return n-th root of x
 */
inline float root_newton(float x, int n)
{
    if (n == 2)
        return sqrt_newton(x);
    if (n == 0)
        return 1.f;
    if (n == 1)
        return x;
    if (x == 0.f)
        return 0.f;
    float result = x;
    float last_value;
    float _n = (float)((n - 1) * n);
    do {
        last_value = result;
        result = _n * last_value + x / (n * power(last_value, n - 1));
    } while (DL_ABS(result - last_value) > EN);
    return result;
}

/**
 * @brief atan(x).
 *
 * @param x as an input
 * @return atan(x) in range [-pi/2, pi/2]
 */
inline float atan(float x)
{
    return x * (0.78539816 - (DL_ABS(x) - 1) * (0.2447 + 0.0663 * DL_ABS(x)));
    // float s = x*x;
    // return ((-0.0464964749 * s + 0.15931422) * s - 0.327622764) * s * x + x;
}

// TODO:@yuanjiong
/**
 * @brief
 *
 * @param x
 * @param y
 * @return in range [-pi, pi]
 */
inline float atan2(float x, float y)
{
    float ax = DL_ABS(x);
    float ay = DL_ABS(y);
    float eps = 1e-8;
    float a = DL_MIN(ax, ay) / (DL_MAX(ax, ay) + eps);
    float r = atan(a); //[0, pi/2]
    if (ay > ax)
        r = 1.57079633 - r;
    if (x < 0)
        r = 3.14159265 - r;
    if (y < 0)
        r = -r;

    return r;
}

/**
 * @brief acos(x).
 *
 * @param x as an input
 * @return acos(x) in range [-pi/2, pi/2]
 */
inline float acos(float x)
{
    return atan2(x, sqrt_newton(1.0 - x * x));
}

/**
 * @brief asin(x).
 *
 * @param x as an input
 * @return asin(x) in range [0, pi]
 */
inline float asin(float x)
{
    return atan2(sqrt_newton(1.0 - x * x), x);
}

/**
 * @brief e^x
 *
 * @param x     exponent
 * @param steps iteration steps
 * @return e^x
 */
inline float exp_fast(float x, int steps = 8)
{
    x = 1.0 + x / (1 << steps);
    for (int i = 0; i < steps; i++) x *= x;
    return x;
}

inline float sigmoid(float x)
{
    return 1.0 / (1.0 + expf(-x));
}

// Shared deep-negative-saturation fallback for all targets. Kept out of the
// inline hot path to preserve the ESP32-S3 polynomial loop's hoisted constants
// and avoid register spills around the call.
// Use double-precision exp instead of expf: expf(-x) overflows to +inf when
// x < approximately -88.72, incorrectly collapsing representable float
// subnormal sigmoid outputs to 0.0f for x in approximately (-103.97, -88.72].
__attribute__((noinline, cold)) inline float fast_sigmoidf_negative_slow(float x)
{
    return static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(x))));
}

inline float fast_sigmoidf(float x)
{
#if defined(__XTENSA__) && CONFIG_IDF_TARGET_ESP32S3
    if (x >= 18.0f) {
        return 1.0f;
    }
    if (x <= -88.0f) {
        return fast_sigmoidf_negative_slow(x);
    }
    uint32_t x_bits;
    __asm__("rfr %0, %1" : "=a"(x_bits) : "f"(x));
    if (__builtin_expect((x_bits & 0x7fffffffu) > 0x7f800000u, 0)) {
        return x;
    }
    const float z = -x;
    int32_t n;
    __asm__("round.s %0, %1, 0" : "=a"(n) : "f"(z * 1.4426950408889634f));
    const float nf = static_cast<float>(n);
    const float r = (z - nf * 0.693145751953125f) - nf * 1.428606765330187e-6f;
    float p = 1.3888889e-3f;
    p = p * r + 8.3333338e-3f;
    p = p * r + 4.1666668e-2f;
    p = p * r + 1.6666667e-1f;
    p = p * r + 5.0e-1f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    const uint32_t pow2_bits = static_cast<uint32_t>(n + 127) << 23;
    float pow2;
    __asm__("wfr %0, %1" : "=f"(pow2) : "a"(pow2_bits));
    const float t = p * pow2;
    // For t <= 2^-13, t^2 <= 2^-26, a quarter ulp of [0.5, 1). Since
    // 1/(1+t) = 1 - t + t^2 + O(t^3), 1.0f - t stays within 1 ulp of 1/(1+t)
    // (measured max 1 ulp on ESP32-S3 sweeps; not claimed correctly rounded).
    if (t <= 0x1p-13f) {
        return 1.0f - t;
    }
    const float denom = 1.0f + t;
    float y;
    __asm__("recip0.s %0, %1" : "=f"(y) : "f"(denom));
    y = y * (2.0f - denom * y);
    y = y * (2.0f - denom * y);
    return y;
#else
    // Non-S3 targets keep the standard libm-based path, with a shared fallback
    // for deep negative inputs to preserve representable subnormal outputs.
    // Without the fallback, expf(-x) overflows for x < approximately -88.72,
    // causing sigmoid results that should be subnormal to collapse to 0.0f.
    if (x <= -88.0f) {
        return fast_sigmoidf_negative_slow(x);
    }
    return sigmoid(x);
#endif
}

inline float tanh(float x)
{
    // Avoid 2 * sigmoid(2 * x) - 1: float32 rounding and cancellation near ±1
    // cause ~1e-7 errors vs. torch.tanh, changing TanhLUT entries. After
    // rescaling, these can flip INT8 rounding and accumulate across GRU steps.
    return tanhf(x);
}

inline float inverse_sigmoid(float x)
{
    return -logf(1.0 / x - 1);
}

// Example usage of the interface for existing activation functions
inline ActivationFunction get_activation_function(const std::string &name)
{
    if (name == "sigmoid") {
        return dl::math::sigmoid;
    } else if (name == "tanh") {
        return dl::math::tanh;
    } else if (name == "relu") {
        return [](float x) { return x > 0.0f ? x : 0.0f; }; // relu is not defined as a function
    } else if (name == "leaky_relu") {
        return [](float x) { return x > 0.0f ? x : 0.01f * x; }; // leaky_relu is not defined as a function
    } else if (name == "inverse_sigmoid") {
        return dl::math::inverse_sigmoid;
    } else {
        return [](float x) { return x; }; // identity function
    }
}

inline void softmax(float *x, int num)
{
    if (num <= 0) {
        return;
    }
    float max_input = x[0];
    for (int i = 1; i < num; i++) max_input = DL_MAX(max_input, x[i]);

    float sum = 0;
    for (int i = 0; i < num; i++) {
        x[i] = expf(x[i] - max_input);
        sum += x[i];
    }

    for (int i = 0; i < num; i++) x[i] /= sum;
}

inline float dfl_integral(float *data, int reg_max = 7)
{
    softmax(data, reg_max + 1);
    float sum = 0;
    for (int i = 0; i <= reg_max; i++) {
        sum += data[i] * i;
    }
    return sum;
}

/**
 * @class ActivationLUT
 * @brief A class representing a 16-bit lookup table (LUT) for efficient computation of activation functions.
 *
 * This class precomputes the values of an activation function over a specified quantization range
 * and stores them in a lookup table for fast access during inference.
 *
 * @details
 * - The lookup table is initialized with values computed using the provided activation function.
 * - The table is indexed based on the quantized input values.
 * - Out-of-range indices are clamped to the nearest valid value in the table.
 *
 * @note The memory for the lookup table is aligned and allocated dynamically.
 *
 * @param func The activation function to be precomputed and stored in the lookup table.
 * @param in_exponent The exponent used to scale the input values.
 * @param in_quant_min The minimum quantized input value.
 * @param in_quant_max The maximum quantized input value.
 * @param out_exponent The exponent used to scale the output values.
 * @param caps Memory allocation capabilities (default is MALLOC_CAP_DEFAULT).
 */
class ActivationLUT {
private:
    float *m_table;
    int m_quant_min;
    int m_quant_max;

public:
    ActivationLUT(ActivationFunction func,
                  int in_exponent,
                  float in_quant_min,
                  float in_quant_max,
                  int caps = MALLOC_CAP_DEFAULT) :
        m_table(nullptr)
    {
        if (in_quant_min > in_quant_max) {
            ESP_LOGE("ActivationLUT_16BIT", "Invalid quantization range");
            assert(false);
        }

        float input_scale = DL_SCALE(in_exponent);
        m_quant_min = static_cast<int>(in_quant_min / input_scale) - 1;
        m_quant_max = static_cast<int>(in_quant_max / input_scale) + 1;
        m_table = (float *)tool::malloc_aligned((m_quant_max - m_quant_min + 1) * sizeof(float), caps);

        for (int i = m_quant_min; i <= m_quant_max; i++) {
            m_table[i - m_quant_min] = func(i * input_scale);
        }
    }

    ~ActivationLUT() { delete[] m_table; }

    float get(int index) const
    {
        if (index < m_quant_min) {
            return m_table[0];
        } else if (index > m_quant_max) {
            return m_table[m_quant_max - m_quant_min - 1];
        } else {
            return m_table[index - m_quant_min];
        }
    }
};

class SigmoidLUT {
private:
    float *m_table;
    int m_quant_min;
    int m_quant_max;

public:
    SigmoidLUT(int in_exponent, float in_quant_min, float in_quant_max, int caps = MALLOC_CAP_DEFAULT) :
        m_table(nullptr)
    {
        if (in_quant_min > in_quant_max) {
            ESP_LOGE("SigmoidLUT", "Invalid quantization range");
            assert(false);
        }

        float input_scale = DL_SCALE(in_exponent);
        m_quant_min = static_cast<int>(in_quant_min / input_scale) - 1;
        m_quant_max = static_cast<int>(in_quant_max / input_scale) + 1;
        if (-m_quant_min > m_quant_max) {
            m_quant_max = -m_quant_min;
        } else {
            m_quant_min = -m_quant_max;
        }
        m_table = (float *)tool::malloc_aligned((m_quant_max + 1) * sizeof(float), caps);

        for (int i = 0; i <= m_quant_max; i++) {
            m_table[i] = sigmoid(i * input_scale);
        }
    }

    ~SigmoidLUT()
    {
        if (m_table)
            free(m_table);
    }

    const float *table() const { return m_table; }
    int quant_max() const { return m_quant_max; }

    float get(int index) const
    {
        if (index >= 0) {
            if (index < m_quant_max) {
                return m_table[index];
            } else {
                return m_table[m_quant_max];
            }
        } else {
            if (index > m_quant_min) {
                return 1 - m_table[-index];
            } else {
                return 1 - m_table[m_quant_max];
            }
        }
    }
};

class TanhLUT {
private:
    float *m_table;
    int m_quant_min;
    int m_quant_max;

public:
    TanhLUT(int in_exponent, float in_quant_min, float in_quant_max, int caps = MALLOC_CAP_DEFAULT) : m_table(nullptr)
    {
        if (in_quant_min > in_quant_max) {
            ESP_LOGE("TanhLUT", "Invalid quantization range");
            assert(false);
        }

        float input_scale = DL_SCALE(in_exponent);
        m_quant_min = static_cast<int>(in_quant_min / input_scale) - 1;
        m_quant_max = static_cast<int>(in_quant_max / input_scale) + 1;
        if (-m_quant_min > m_quant_max) {
            m_quant_max = -m_quant_min;
        } else {
            m_quant_min = -m_quant_max;
        }
        m_table = (float *)tool::malloc_aligned((m_quant_max + 1) * sizeof(float), caps);

        for (int i = 0; i <= m_quant_max; i++) {
            m_table[i] = tanh(i * input_scale);
        }
    }

    ~TanhLUT()
    {
        if (m_table)
            free(m_table);
    }

    const float *table() const { return m_table; }
    int quant_max() const { return m_quant_max; }

    float get(int index) const
    {
        if (index >= 0) {
            if (index < m_quant_max) {
                return m_table[index];
            } else {
                return m_table[m_quant_max];
            }
        } else {
            if (index > m_quant_min) {
                return -m_table[-index];
            } else {
                return -m_table[m_quant_max];
            }
        }
    }
};

} // namespace math
} // namespace dl
