#pragma once

#include <limits>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>
#include <vector>

#include "dl_define.hpp"
#include "esp_cpu.h"
#include "esp_log.h"
#include "esp_memory_utils.h"
#include "esp_mmu_map.h"
#include "esp_system.h"
#include "esp_timer.h"
#include <functional>
#include "freertos/FreeRTOS.h"
#if CONFIG_PIE_V2_BOOST
#include "dl_esp32p4_cache_reg.hpp"
#include "esp_memory_utils.h"
#endif

extern "C" {
#if CONFIG_PIE_V1_BOOST
void dl_tie728_memset_8b(void *ptr, const int value, const int n);
void dl_tie728_memset_16b(void *ptr, const int value, const int n);
void dl_tie728_memset_32b(void *ptr, const int value, const int n);
#endif

#if CONFIG_PIE_V2_BOOST
typedef enum {
    ROUND_MODE_FLOOR = 0,
    ROUND_MODE_CEILING = 1,
    ROUND_MODE_UP = 2,
    ROUND_MODE_DOWN = 3,
    ROUND_MODE_HALF_UP = 4,
    ROUND_MODE_HALF_DOWN = 5,
    ROUND_MODE_HALF_EVEN = 6,
    ROUND_MODE_UNNECESSARY = 7,
    MODEL_LOCATION_MAX = ROUND_MODE_UNNECESSARY,
} round_mode_t;

void dl_esp32p4_cfg_round(round_mode_t round_mode);
typedef enum { FORCE_ALIGN, HW_MISALIGN } misalign_mode_t;
void dl_esp32p4_cfg_misalign(misalign_mode_t store, misalign_mode_t load);
uint32_t dl_esp32p4_get_cfg();
#endif
}

#define DL_LOG_LATENCY_INIT_WITH_SIZE(size) dl::tool::Latency latency(size)
#define DL_LOG_LATENCY_INIT() DL_LOG_LATENCY_INIT_WITH_SIZE(1)
#define DL_LOG_LATENCY_START() latency.start()
#define DL_LOG_LATENCY_END() latency.end()
#define DL_LOG_LATENCY_GET() latency.get_average_period()
#define DL_LOG_LATENCY_PRINT(prefix, key) latency.print(prefix, key)
#define DL_LOG_LATENCY_END_PRINT(prefix, key) \
    DL_LOG_LATENCY_END();                     \
    DL_LOG_LATENCY_PRINT(prefix, key);

#define DL_LOG_LATENCY_ARRAY_INIT_WITH_SIZE(n, size) \
    std::vector<dl::tool::Latency> latencies;        \
    latencies.reserve(n);                            \
    for (int i = 0; i < n; i++) {                    \
        latencies.emplace_back(size);                \
    }
#define DL_LOG_LATENCY_ARRAY_INIT(n) DL_LOG_LATENCY_ARRAY_INIT_WITH_SIZE(n, 1)
#define DL_LOG_LATENCY_ARRAY_START(i) latencies[i].start()
#define DL_LOG_LATENCY_ARRAY_END(i) latencies[i].end()
#define DL_LOG_LATENCY_ARRAY_PRINT(i, prefix, key) latencies[i].print(prefix, key)
#define DL_LOG_LATENCY_ARRAY_END_PRINT(i, prefix, key) \
    DL_LOG_LATENCY_ARRAY_END(i);                       \
    DL_LOG_LATENCY_ARRAY_PRINT(i, prefix, key);

namespace dl {
namespace tool {

/**
 * @brief Round a float half away from zero.
 *
 * Kept in the header, and lowered to the single FPU conversion instruction where there is one:
 * GCC never emits it for (int)floorf(x + 0.5f) (not even with -fno-math-errno), it calls libm
 * instead. The operators that round element by element used to pay two nested windowed calls
 * per element for this.
 *
 * @param value The float value.
 * @return int
 */
inline int round_half_up(float value)
{
#if CONFIG_IDF_TARGET_ESP32 || CONFIG_IDF_TARGET_ESP32S3
    int int_part;
    __asm__("floor.s %0, %1, 0" : "=a"(int_part) : "f"(value + 0.5f));
    return int_part;
#else
    return (int)floorf(value + 0.5f);
#endif
}

/**
 * @brief Round a float half to even.
 *
 * @param value The float value.
 * @return int
 */
inline int round_half_even(float value)
{
#if CONFIG_PIE_V2_BOOST
    int ret;
    __asm__ volatile("fcvt.w.s %0, %1, rne" : "=r"(ret) : "f"(value));
    return ret;
#else
    float rounded;
    if (value < 0) {
        rounded = value - 0.5f;
    } else {
        rounded = value + 0.5f;
    }

    int int_part = (int)rounded;
    if (fabsf(rounded - int_part) < 1e-6) {
        if ((int_part & 1) != 0) {
            if (value < 0)
                int_part++;
            else
                int_part--;
        }
    }
    return int_part;
#endif
}

int round_half_up(double value);

int round_half_even(double value);

/**
 * @brief Encapsulate the round strategies for different platforms.
 * esp32p4:rounding half to even
 * esp32s3:rounding half up
 *
 * @param value The float or double value.
 * @return int
 */
template <typename T>
inline int round(T value)
{
#if CONFIG_ROUND_HALF_EVEN_ENABLED
    return round_half_even(value);
#else
    return round_half_up(value);
#endif
}

/**
 * @brief Truncate the input into int8_t range.
 *
 * @tparam T supports all integer types
 * @param output as an output
 * @param input  as an input
 */
template <typename T>
void truncate(int8_t &output, T input)
{
    output = DL_CLIP(input, INT8_MIN, INT8_MAX);
}

/**
 * @brief Truncate the input into int16_t range.
 *
 * @tparam T supports all integer types
 * @param output as an output
 * @param input  as an input
 */
template <typename T>
void truncate(int16_t &output, T input)
{
    output = DL_CLIP(input, INT16_MIN, INT16_MAX);
}

template <typename T>
void truncate(int32_t &output, T input)
{
    output = DL_CLIP(input, INT32_MIN, INT32_MAX);
}

template <typename T>
void truncate(int64_t &output, T input)
{
    output = DL_CLIP(input, INT64_MIN, INT64_MAX);
}

// BEGIN_HOST_TEST_FLOAT_HELPERS
/**
 * @brief Bit-cast an IEEE-754 float to uint32_t safely under -ffast-math (-ffinite-math-only).
 */
inline uint32_t float_bits(float v)
{
#if defined(__has_builtin) && __has_builtin(__builtin_bit_cast)
    return __builtin_bit_cast(uint32_t, v);
#else
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
#endif
}

/**
 * @brief Round and saturate a float to int8_t or int16_t safely under -ffast-math.
 *
 * Inspects IEEE-754 bits directly before calling tool::round() so NaN -> 0,
 * +/-Inf -> max/min, and large finite floats never trigger float-to-int overflow UB.
 */
template <typename T>
inline T round_and_saturate(float v)
{
    static_assert(std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t>,
                  "round_and_saturate supports int8_t and int16_t");
    const uint32_t bits = float_bits(v);
    const uint32_t abs_bits = bits & UINT32_C(0x7fffffff);
    // Single unsigned bit compare rejects NaN, +/-Inf, and |v| >= 128 (s8) / 32768 (s16)
    // with zero float compares (crucial on soft-float targets like ESP32-C5).
    constexpr uint32_t kBoundBits = sizeof(T) == 1 ? UINT32_C(0x43000000) : UINT32_C(0x47000000);
    if (__builtin_expect(abs_bits >= kBoundBits, 0)) {
        if (abs_bits > UINT32_C(0x7f800000)) {
            return 0;
        }
        return (bits & UINT32_C(0x80000000)) ? std::numeric_limits<T>::min() : std::numeric_limits<T>::max();
    }
    // |v| < 128 (s8) / 32768 (s16) guarantees round(v) in [min(), max() + 1],
    // so only the upper endpoint (e.g. 127.6f -> 128) needs clamping.
    const int32_t r = round(v);
    constexpr int32_t kMax = std::numeric_limits<T>::max();
    return static_cast<T>(r > kMax ? kMax : r);
}

/**
 * @brief Convert a uint64_t accumulator to float via hi/lo uint32_t split.
 *
 * Uses static_cast<float>(hi) * 2^32 + static_cast<float>(lo) to stay bit-exact
 * with ESP32-P4 / ESP32-S3 PIE SIMD assembly and esp-ppq's _u64_to_fp32 for
 * values >= 2^32 (where direct static_cast<float>(uint64_t) can differ by 1 ULP).
 */
inline float u64_to_f32(uint64_t val)
{
    return static_cast<float>(static_cast<uint32_t>(val >> 32)) * 4294967296.0f +
        static_cast<float>(static_cast<uint32_t>(val));
}
// END_HOST_TEST_FLOAT_HELPERS

namespace detail {

template <typename T>
__attribute__((noinline, cold)) inline T shift_and_round_slow(T value, int shift)
{
    using UT = typename std::make_unsigned<T>::type;
    constexpr int kBits = static_cast<int>(sizeof(T) * 8);
    constexpr T kMax = std::numeric_limits<T>::max();
    constexpr T kMin = std::numeric_limits<T>::min();

    // When shift >= kBits, value / 2^shift is in [-0.5, 0.5).
    // Both HALF_EVEN (-0.5 -> 0) and HALF_UP = floor(x + 0.5) (-0.5 -> 0) round to 0.
    if (shift >= kBits) {
        return 0;
    }

    if (shift == 0 || value == 0) {
        return value;
    }

    // shift < 0: saturating left shift without signed-shift UB or intermediate overflow.
    // Guard shift <= -kBits first so -shift never overflows INT_MIN.
    if (shift <= -kBits) {
        return (value > 0) ? kMax : kMin;
    }
    const int s = -shift; // 1 <= s <= kBits - 1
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

/**
 * @brief Loop-invariant right-shift rounder for 1 <= shift < sizeof(T) * 8.
 *
 * Precomputes rounding constants once outside a hot loop. Callers must check
 * is_valid(shift) first and fall back to shift_and_round() otherwise.
 * Setting NoOverflow = true allows HALF_UP to use (value + half) >> shift
 * when the caller guarantees value + 2^(shift - 1) cannot overflow T.
 */
template <typename T, bool NoOverflow = false>
struct RightShiftRounder {
    static_assert(std::is_integral<T>::value && std::is_signed<T>::value,
                  "RightShiftRounder requires a signed integer type");
    using UT = typename std::make_unsigned<T>::type;
    static constexpr int kBits = static_cast<int>(sizeof(T) * 8);

    int shift;
#if CONFIG_ROUND_HALF_EVEN_ENABLED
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
#if CONFIG_ROUND_HALF_EVEN_ENABLED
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
#if CONFIG_ROUND_HALF_EVEN_ENABLED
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

/**
 * @brief round(shift(x)). Round strategies is same as round().
 *
 * @param value The Integer value.
 * @return T
 */
template <typename T>
inline T shift_and_round(T value, int shift)
{
    static_assert(std::is_integral<T>::value && std::is_signed<T>::value,
                  "shift_and_round requires a signed integer type");

    // Hot path: 1 <= shift <= kBits - 1 (single unsigned range check, UB-free even for INT_MIN).
    if (__builtin_expect(RightShiftRounder<T>::is_valid(shift), 1)) {
        return RightShiftRounder<T>(shift)(value);
    }
    return detail::shift_and_round_slow(value, shift);
}

/**
 * @brief Set memory zero.
 *
 * @param ptr pointer of memory
 * @param n   byte number
 */
void set_zero(void *ptr, const int n);

/**
 * @brief Set array value.
 *
 * @tparam T supports all data type, sizeof(T) equals to 1, 2 and 4 will boost by instruction
 * @param ptr   pointer of array
 * @param value value to set
 * @param len   length of array
 */
template <typename T>
void set_value(T *ptr, const T value, const int len)
{
#if CONFIG_PIE_V1_BOOST
    int *temp = (int *)&value;
    if (sizeof(T) == 1)
        dl_tie728_memset_8b(ptr, *temp, len);
    else if (sizeof(T) == 2)
        dl_tie728_memset_16b(ptr, *temp, len);
    else if (sizeof(T) == 4)
        dl_tie728_memset_32b(ptr, *temp, len);
    else
#endif
        for (size_t i = 0; i < len; i++) ptr[i] = value;
}

/**
 * @brief Copy memory.
 *
 * @param dst pointer of destination
 * @param src pointer of source
 * @param n   byte number
 */
void copy_memory(void *dst, void *src, const size_t n);

/**
 * @brief Get memory addr type.
 *
 * @param address
 * @return memory_addr_type_t
 */
memory_addr_type_t memory_addr_type(void *address);

/**
 * @brief Same as heap_caps_malloc, only skip TCM in esp32p4.
 *
 * @param size
 * @param caps
 * @return void*
 */
void *malloc_aligned(size_t size, uint32_t caps);

/**
 * @brief Same as heap_caps_aligned_calloc, only skip TCM in esp32p4.
 *
 * @param n
 * @param size
 * @param caps
 * @return void*
 */
void *calloc_aligned(size_t n, size_t size, uint32_t caps);

/**
 * @brief Get the aligned size; it is aligned to 16 bytes by default.
 *
 * @param size
 * @param alignment
 * @return size_t
 */
size_t get_aligned_size(size_t size, int alignment = 16);

template <typename T>
struct PSRAMAllocator {
    typedef T value_type;

    PSRAMAllocator() = default;

    template <class U>
    constexpr PSRAMAllocator(const PSRAMAllocator<U> &) noexcept
    {
    }

    template <typename U>
    struct rebind {
        using other = PSRAMAllocator<U>;
    };

    T *allocate(std::size_t n)
    {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            return nullptr;
        }
        if (auto p = static_cast<T *>(tool::malloc_aligned(n * sizeof(T), MALLOC_CAP_SPIRAM))) {
            return p;
        }
        return nullptr;
    }

    void deallocate(T *p, std::size_t) noexcept { heap_caps_free(p); }
};

template <class T, class U>
bool operator==(const PSRAMAllocator<T> &, const PSRAMAllocator<U> &)
{
    return true;
}

template <class T, class U>
bool operator!=(const PSRAMAllocator<T> &, const PSRAMAllocator<U> &)
{
    return false;
}

/**
 * @brief Generate 8bit lut table
 *
 * @param table:    lut table
 * @param exponent: exponent
 * @param func:     function
 *
 * @return return 8-bit lut table
 */
float *gen_lut_8bit(float *table, int exponent, std::function<float(float)> func);

#if CONFIG_PIE_V2_BOOST
inline int calculate_exponent(int n, int max_value)
{
    int exp = 0;
    if (127 == max_value) {
        exp = 6;
    } else if (32767 == max_value) {
        exp = 14;
    } else {
        ESP_LOGE(DL_LOG_TAG, "Unsupported max_value");
        return -1;
    }

    float max_value_float = (float)max_value / (1 << exp);
    while (max_value_float > 1.f / n) {
        exp += 1;
        max_value_float /= 2;
    }

    exp -= 1;
    return exp;
}
#else
/**
 * @brief Calculate the exponent of quantizing 1/n into max_value range.
 *
 * @param n          1/n: value to be quantized
 * @param max_value  the max_range
 */
inline int calculate_exponent(int n, int max_value)
{
    int exp = 0;
    int tmp = 1 / n;
    while (tmp < max_value) {
        exp += 1;
        tmp = (1 << exp) / n;
    }
    exp -= 1;

    return exp;
}
#endif

/**
 * @brief Print vector in format "[x1, x2, ...]\n".
 *
 * @param array to print
 */
inline void print_vector(std::vector<int> &array, const char *message = NULL)
{
    if (message)
        printf("%s: ", message);

    printf("[");
    for (int i = 0; i < array.size(); i++) {
        printf(", %d" + (i ? 0 : 2), array[i]);
    }
    printf("]\n");
}

/**
 * @brief Get the cycle object
 *
 * @return cycle count
 */
inline uint32_t get_cycle()
{
    uint32_t ccount;
    // __asm__ __volatile__("rsr %0, ccount"
    //                      : "=a"(ccount)
    //                      :
    //                      : "memory");
    ccount = esp_cpu_get_cycle_count();
    return ccount;
}

class Latency {
private:
    const uint32_t size; /*!< size of queue */
    uint32_t *queue;     /*!< queue for storing history period */
    uint32_t period;     /*!< current period */
    uint32_t sum;        /*!< sum of period */
    uint32_t count;      /*!< the number of added period */
    uint32_t next;       /*!< point to next element in queue */
    uint32_t timestamp;  /*!< record the start */
#if CONFIG_PIE_V2_BOOST && DL_LOG_CACHE_COUNT
    uint32_t l2dbus_hit_cnt_s;
    uint32_t l2dbus_hit_cnt_e;
    uint32_t l2dbus_miss_cnt_s;
    uint32_t l2dbus_miss_cnt_e;
    uint32_t l2dbus_conflict_cnt_s;
    uint32_t l2dbus_conflict_cnt_e;
    uint32_t l2dbus_nxtlvl_cnt_s; // 访问下一级存储(flash/psram)计数
    uint32_t l2dbus_nxtlvl_cnt_e;
    uint32_t l1dbus_hit_cnt_s;
    uint32_t l1dbus_hit_cnt_e;
    uint32_t l1dbus_miss_cnt_s;
    uint32_t l1dbus_miss_cnt_e;
    uint32_t l1dbus_conflict_cnt_s;
    uint32_t l1dbus_conflict_cnt_e;
    uint32_t l1dbus_nxtlvl_cnt_s;
    uint32_t l1dbus_nxtlvl_cnt_e;

    uint32_t l2ibus_hit_cnt_s;
    uint32_t l2ibus_hit_cnt_e;
    uint32_t l2ibus_miss_cnt_s;
    uint32_t l2ibus_miss_cnt_e;
    uint32_t l2ibus_nxtlvl_cnt_s;
    uint32_t l2ibus_nxtlvl_cnt_e;
    uint32_t l1ibus_hit_cnt_s;
    uint32_t l1ibus_hit_cnt_e;
    uint32_t l1ibus_miss_cnt_s;
    uint32_t l1ibus_miss_cnt_e;
    uint32_t l1ibus_nxtlvl_cnt_s;
    uint32_t l1ibus_nxtlvl_cnt_e;
#endif

public:
    /**
     * @brief Construct a new Latency object.
     *
     * @param size
     */
    Latency(const uint32_t size = 1) : size(size), period(0), sum(0), count(0), next(0)
    {
        this->queue = (this->size > 1) ? (uint32_t *)calloc(this->size, sizeof(uint32_t)) : NULL;
#if CONFIG_PIE_V2_BOOST && DL_LOG_CACHE_COUNT
        REG_WRITE(CACHE_L1_CACHE_ACS_CNT_CTRL_REG, ~0);
        REG_WRITE(CACHE_L2_CACHE_ACS_CNT_CTRL_REG, ~0);
#endif
    }

    /**
     * @brief Destroy the Latency object.
     *
     */
    ~Latency()
    {
        if (this->queue)
            free(this->queue);
    }

    /**
     * @brief Record the start timestamp.
     *
     */
    void start()
    {
#if DL_LOG_LATENCY_UNIT
        this->timestamp = get_cycle();
#if CONFIG_PIE_V2_BOOST && DL_LOG_CACHE_COUNT
        this->l2dbus_hit_cnt_s = REG_READ(L2_DCACHE_ACS_HIT_CNT_REG_n(xPortGetCoreID()));
        this->l2dbus_miss_cnt_s = REG_READ(L2_DCACHE_ACS_MISS_CNT_REG_n(xPortGetCoreID()));
        this->l2dbus_conflict_cnt_s = REG_READ(L2_DCACHE_ACS_CONFLICT_CNT_REG_n(xPortGetCoreID()));
        this->l2dbus_nxtlvl_cnt_s = REG_READ(L2_DCACHE_ACS_NXTLVL_CNT_REG_n(xPortGetCoreID()));

        this->l1dbus_hit_cnt_s = REG_READ(L1_DCACHE_ACS_HIT_CNT_REG_n(xPortGetCoreID()));
        this->l1dbus_miss_cnt_s = REG_READ(L1_DCACHE_ACS_MISS_CNT_REG_n(xPortGetCoreID()));
        this->l1dbus_conflict_cnt_s = REG_READ(L1_DCACHE_ACS_CONFLICT_CNT_REG_n(xPortGetCoreID()));
        this->l1dbus_nxtlvl_cnt_s = REG_READ(L1_DCACHE_ACS_NXTLVL_CNT_REG_n(xPortGetCoreID()));

        this->l2ibus_hit_cnt_s = REG_READ(L2_ICACHE_ACS_HIT_CNT_REG_n(xPortGetCoreID()));
        this->l2ibus_miss_cnt_s = REG_READ(L2_ICACHE_ACS_MISS_CNT_REG_n(xPortGetCoreID()));
        this->l2ibus_nxtlvl_cnt_s = REG_READ(L2_ICACHE_ACS_NXTLVL_CNT_REG_n(xPortGetCoreID()));

        this->l1ibus_hit_cnt_s = REG_READ(L1_ICACHE_ACS_HIT_CNT_REG_n(xPortGetCoreID()));
        this->l1ibus_miss_cnt_s = REG_READ(L1_ICACHE_ACS_MISS_CNT_REG_n(xPortGetCoreID()));
        this->l1ibus_nxtlvl_cnt_s = REG_READ(L1_ICACHE_ACS_NXTLVL_CNT_REG_n(xPortGetCoreID()));
#endif
#else
        this->timestamp = esp_timer_get_time();
#endif
    }

    /**
     * @brief Record the period.
     *
     */
    void end()
    {
#if DL_LOG_LATENCY_UNIT
        this->period = get_cycle() - this->timestamp;
#if CONFIG_PIE_V2_BOOST && DL_LOG_CACHE_COUNT
        this->l2dbus_hit_cnt_e = REG_READ(L2_DCACHE_ACS_HIT_CNT_REG_n(xPortGetCoreID()));
        this->l2dbus_miss_cnt_e = REG_READ(L2_DCACHE_ACS_MISS_CNT_REG_n(xPortGetCoreID()));
        this->l2dbus_conflict_cnt_e = REG_READ(L2_DCACHE_ACS_CONFLICT_CNT_REG_n(xPortGetCoreID()));
        this->l2dbus_nxtlvl_cnt_e = REG_READ(L2_DCACHE_ACS_NXTLVL_CNT_REG_n(xPortGetCoreID()));

        this->l1dbus_hit_cnt_e = REG_READ(L1_DCACHE_ACS_HIT_CNT_REG_n(xPortGetCoreID()));
        this->l1dbus_miss_cnt_e = REG_READ(L1_DCACHE_ACS_MISS_CNT_REG_n(xPortGetCoreID()));
        this->l1dbus_conflict_cnt_e = REG_READ(L1_DCACHE_ACS_CONFLICT_CNT_REG_n(xPortGetCoreID()));
        this->l1dbus_nxtlvl_cnt_e = REG_READ(L1_DCACHE_ACS_NXTLVL_CNT_REG_n(xPortGetCoreID()));

        this->l2ibus_hit_cnt_e = REG_READ(L2_ICACHE_ACS_HIT_CNT_REG_n(xPortGetCoreID()));
        this->l2ibus_miss_cnt_e = REG_READ(L2_ICACHE_ACS_MISS_CNT_REG_n(xPortGetCoreID()));
        this->l2ibus_nxtlvl_cnt_e = REG_READ(L2_ICACHE_ACS_NXTLVL_CNT_REG_n(xPortGetCoreID()));

        this->l1ibus_hit_cnt_e = REG_READ(L1_ICACHE_ACS_HIT_CNT_REG_n(xPortGetCoreID()));
        this->l1ibus_miss_cnt_e = REG_READ(L1_ICACHE_ACS_MISS_CNT_REG_n(xPortGetCoreID()));
        this->l1ibus_nxtlvl_cnt_e = REG_READ(L1_ICACHE_ACS_NXTLVL_CNT_REG_n(xPortGetCoreID()));
#endif
#else
        this->period = esp_timer_get_time() - this->timestamp;
#endif
        if (this->queue) {
            this->sum -= this->queue[this->next];
            this->queue[this->next] = this->period;
            this->sum += this->queue[this->next];
            this->next++;
            this->next = this->next % this->size;
            if (this->count < this->size) {
                this->count++;
            }
        }
    }

    /**
     * @brief Return the period.
     *
     * @return this->timestamp_end - this->timestamp
     */
    uint32_t get_period() { return this->period; }

    /**
     * @brief Get the average period.
     *
     * @return average latency
     */
    uint32_t get_average_period() { return this->queue ? (this->sum / this->count) : this->period; }

    /**
     * @brief Clear the period
     *
     */
    void clear_period() { this->period = 0; }

    /**
     * @brief Print in format "latency: {this->period} {unit}\n".
     */
    void print()
    {
#if DL_LOG_LATENCY_UNIT
        printf("latency: %15lu cycle\n", this->get_average_period());
#else
        printf("latency: %15lu us\n", this->get_average_period());
#endif
    }

    /**
     * @brief Print in format "{message}: {this->period} {unit}\n".
     *
     * @param message message of print
     */
    void print(const char *message)
    {
#if DL_LOG_LATENCY_UNIT
        printf("%s: %15lu cycle\n", message, this->get_average_period());
#else
        printf("%s: %15lu us\n", message, this->get_average_period());
#endif
    }

    /**
     * @brief Log latency info.
     *
     * @param prefix TAG of ESP_LOGI
     * @param key    format str of ESP_LOGI
     */
    void print(const char *prefix, const char *key)
    {
        if (!prefix)
            prefix = "";

#if DL_LOG_LATENCY_UNIT
        ESP_LOGI(prefix, "%s: %lu cycle", key, this->get_average_period());
#if CONFIG_PIE_V2_BOOST && DL_LOG_CACHE_COUNT
        ESP_LOGI(prefix, "%s: l2 dcache, hit cnt: %lu", key, this->l2dbus_hit_cnt_e - this->l2dbus_hit_cnt_s);
        ESP_LOGI(prefix, "%s: l2 dcache, miss cnt: %lu", key, this->l2dbus_miss_cnt_e - this->l2dbus_miss_cnt_s);
        ESP_LOGI(
            prefix, "%s: l2 dcache, conflict cnt: %lu", key, this->l2dbus_conflict_cnt_e - this->l2dbus_conflict_cnt_s);
        ESP_LOGI(prefix, "%s: l2 dcache, nxtlvl cnt: %lu", key, this->l2dbus_nxtlvl_cnt_e - this->l2dbus_nxtlvl_cnt_s);
        ESP_LOGI(prefix, "%s: l1 dcache, hit cnt: %lu", key, this->l1dbus_hit_cnt_e - this->l1dbus_hit_cnt_s);
        ESP_LOGI(prefix, "%s: l1 dcache, miss cnt: %lu", key, this->l1dbus_miss_cnt_e - this->l1dbus_miss_cnt_s);
        ESP_LOGI(
            prefix, "%s: l1 dcache, conflict cnt: %lu", key, this->l1dbus_conflict_cnt_e - this->l1dbus_conflict_cnt_s);
        ESP_LOGI(prefix, "%s: l1 dcache, nxtlvl cnt: %lu", key, this->l1dbus_nxtlvl_cnt_e - this->l1dbus_nxtlvl_cnt_s);
        ESP_LOGI(prefix, "%s: l2 icache, hit cnt: %lu", key, this->l2ibus_hit_cnt_e - this->l2ibus_hit_cnt_s);
        ESP_LOGI(prefix, "%s: l2 icache, miss cnt: %lu", key, this->l2ibus_miss_cnt_e - this->l2ibus_miss_cnt_s);
        ESP_LOGI(prefix, "%s: l2 icache, nxtlvl cnt: %lu", key, this->l2ibus_nxtlvl_cnt_e - this->l2ibus_nxtlvl_cnt_s);
        ESP_LOGI(prefix, "%s: l1 icache, hit cnt: %lu", key, this->l1ibus_hit_cnt_e - this->l1ibus_hit_cnt_s);
        ESP_LOGI(prefix, "%s: l1 icache, miss cnt: %lu", key, this->l1ibus_miss_cnt_e - this->l1ibus_miss_cnt_s);
        ESP_LOGI(prefix, "%s: l1 icache, nxtlvl cnt: %lu", key, this->l1ibus_nxtlvl_cnt_e - this->l1ibus_nxtlvl_cnt_s);
#endif
#else
        ESP_LOGI(prefix, "%s: %lu us", key, this->get_average_period());
#endif
    }
};
} // namespace tool
} // namespace dl
