#pragma once

#include "dl_define_private.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string.h>
#include <type_traits>

#if DL_HOST_ROUND_HALF_EVEN || defined(HOST_TEST_FORCE_HALF_EVEN)
#define DL_HOST_ROUND_HALF_EVEN 1
#else
#define DL_HOST_ROUND_HALF_EVEN 0
#endif

namespace dl {
namespace tool {

static inline size_t get_aligned_size(size_t n)
{
    return (n + 15) & ~size_t(15);
}

static inline void *malloc_aligned(size_t n, int)
{
    return std::malloc(n);
}

static inline void *calloc_aligned(size_t n, size_t s, int)
{
    return std::calloc(n, s);
}

static inline float *gen_lut_8bit(float *table, int exponent, std::function<float(float)> func)
{
    const float scale = dl::pow2_f32(exponent);
    for (int i = -128; i <= 127; ++i) {
        table[i + 128] = func(static_cast<float>(i) * scale);
    }
    return table;
}

static inline int round_half_up(float value)
{
    return static_cast<int>(std::floor(value + 0.5f));
}

static inline int round_half_even(float value)
{
    const float rounded = (value < 0.0f) ? (value - 0.5f) : (value + 0.5f);
    int int_part = static_cast<int>(rounded);
    if (std::fabs(rounded - static_cast<float>(int_part)) < 1e-6f) {
        if ((int_part & 1) != 0) {
            int_part += (value < 0.0f) ? 1 : -1;
        }
    }
    return int_part;
}

template <typename T>
static inline int round(T value)
{
#if CONFIG_ROUND_HALF_EVEN_ENABLED || DL_HOST_ROUND_HALF_EVEN
    return round_half_even(static_cast<float>(value));
#else
    return round_half_up(static_cast<float>(value));
#endif
}

template <typename U>
static inline void truncate(int8_t &out, U in)
{
    constexpr U lo = static_cast<U>(std::numeric_limits<int8_t>::min());
    constexpr U hi = static_cast<U>(std::numeric_limits<int8_t>::max());
    out = (in < lo) ? std::numeric_limits<int8_t>::min()
                    : ((in > hi) ? std::numeric_limits<int8_t>::max() : static_cast<int8_t>(in));
}

template <typename U>
static inline void truncate(int16_t &out, U in)
{
    constexpr U lo = static_cast<U>(std::numeric_limits<int16_t>::min());
    constexpr U hi = static_cast<U>(std::numeric_limits<int16_t>::max());
    out = (in < lo) ? std::numeric_limits<int16_t>::min()
                    : ((in > hi) ? std::numeric_limits<int16_t>::max() : static_cast<int16_t>(in));
}

#if __has_include("dl_tool_float_helpers.inc")
#include "dl_tool_float_helpers.inc"
#endif

namespace detail {

template <typename T>
__attribute__((noinline, cold)) inline T shift_and_round_slow(T value, int shift)
{
    using UT = typename std::make_unsigned<T>::type;
    constexpr int kBits = static_cast<int>(sizeof(T) * 8);
    constexpr T kMax = std::numeric_limits<T>::max();
    constexpr T kMin = std::numeric_limits<T>::min();

    if (shift >= kBits) {
        return 0;
    }
    if (shift == 0 || value == 0) {
        return value;
    }
    if (shift <= -kBits) {
        return (value > 0) ? kMax : kMin;
    }
    const int s = -shift;
    if (value > 0) {
        if (static_cast<UT>(value) > (static_cast<UT>(kMax) >> s)) {
            return kMax;
        }
        return static_cast<T>(static_cast<UT>(value) << s);
    }
    const UT abs_val = static_cast<UT>(static_cast<UT>(0) - static_cast<UT>(value));
    if (abs_val > static_cast<UT>(static_cast<UT>(1) << (kBits - 1 - s))) {
        return kMin;
    }
    const UT shifted = static_cast<UT>(abs_val << s);
    return static_cast<T>(static_cast<UT>(0) - shifted);
}

} // namespace detail

template <typename T, bool NoOverflow = false>
struct RightShiftRounder {
    static_assert(std::is_integral<T>::value && std::is_signed<T>::value,
                  "RightShiftRounder requires a signed integer type");
    using UT = typename std::make_unsigned<T>::type;
    static constexpr int kBits = static_cast<int>(sizeof(T) * 8);

    int shift;
#if CONFIG_ROUND_HALF_EVEN_ENABLED || DL_HOST_ROUND_HALF_EVEN
    UT half;
    UT mask;
#else
    UT half;
    int shift_m1;
#endif

    static inline constexpr bool is_valid(int s)
    {
        return static_cast<unsigned>(s) - 1u < static_cast<unsigned>(kBits - 1);
    }

    inline explicit RightShiftRounder(int s) :
        shift(s)
#if CONFIG_ROUND_HALF_EVEN_ENABLED || DL_HOST_ROUND_HALF_EVEN
        ,
        half(static_cast<UT>(static_cast<UT>(1) << (s - 1))),
        mask(static_cast<UT>((half << 1) - 1))
#else
        ,
        half(NoOverflow ? static_cast<UT>(static_cast<UT>(1) << (s - 1)) : static_cast<UT>(0)),
        shift_m1(s - 1)
#endif
    {
    }

    inline T operator()(T value) const
    {
        const T q = static_cast<T>(value >> shift);
#if CONFIG_ROUND_HALF_EVEN_ENABLED || DL_HOST_ROUND_HALF_EVEN
        const UT rem = static_cast<UT>(static_cast<UT>(value) & mask);
        return static_cast<T>(q + static_cast<T>((rem + (static_cast<UT>(q) & 1)) > half));
#else
        if constexpr (NoOverflow) {
            return static_cast<T>((value + static_cast<T>(half)) >> shift);
        } else {
            const T round_bit = static_cast<T>((static_cast<UT>(value) >> shift_m1) & 1);
            return static_cast<T>(q + round_bit);
        }
#endif
    }
};

template <typename T>
inline T shift_and_round(T value, int shift)
{
    static_assert(std::is_integral<T>::value && std::is_signed<T>::value,
                  "shift_and_round requires a signed integer type");

    if (__builtin_expect(RightShiftRounder<T>::is_valid(shift), 1)) {
        return RightShiftRounder<T>(shift)(value);
    }
    return detail::shift_and_round_slow(value, shift);
}

} // namespace tool
} // namespace dl
