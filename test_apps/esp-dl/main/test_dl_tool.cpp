#include "dl_tool.hpp"
#include "esp_log.h"
#include "unity.h"
#include <climits>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>

static const char *TAG = "TEST DL TOOL";

using namespace dl;

namespace {

template <typename T>
void assert_sr_eq(T expected, T actual, int line)
{
    if (expected != actual) {
        char msg[96];
        std::snprintf(msg,
                      sizeof(msg),
                      "L%d sizeof=%u exp=%lld got=%lld",
                      line,
                      static_cast<unsigned>(sizeof(T)),
                      static_cast<long long>(expected),
                      static_cast<long long>(actual));
        TEST_FAIL_MESSAGE(msg);
    }
}

#define ASSERT_SR_EQ(exp, act) assert_sr_eq<T>(static_cast<T>(exp), (act), __LINE__)

struct ShiftCase {
    int8_t v;
    int8_t exp_even;
    int8_t exp_up;
};

template <typename T>
__attribute__((noinline)) void verify_shift_and_round_type()
{
    using UT = typename std::make_unsigned<T>::type;
    constexpr int kBits = static_cast<int>(sizeof(T) * 8);
    constexpr T kMax = std::numeric_limits<T>::max();
    constexpr T kMin = std::numeric_limits<T>::min();
    const T pos_half_max = static_cast<T>(static_cast<UT>(1) << (kBits - 2));
    const T neg_half_max = static_cast<T>(-pos_half_max);

    // 1. shift == 0: identity for all values including extremes
    ASSERT_SR_EQ(0, tool::shift_and_round<T>(0, 0));
    ASSERT_SR_EQ(1, tool::shift_and_round<T>(1, 0));
    ASSERT_SR_EQ(-1, tool::shift_and_round<T>(-1, 0));
    ASSERT_SR_EQ(kMax, tool::shift_and_round<T>(kMax, 0));
    ASSERT_SR_EQ(kMin, tool::shift_and_round<T>(kMin, 0));

    // 2. value == 0: always 0 regardless of extreme shift
    const int extreme_shifts[] = {
        INT_MIN, -1000, -kBits, -(kBits - 1), -1, 0, 1, kBits - 1, kBits, kBits + 1, 1000, INT_MAX};
    for (int sh : extreme_shifts) {
        ASSERT_SR_EQ(0, tool::shift_and_round<T>(0, sh));
    }

    // 3. shift >= kBits: value / 2^shift in [-0.5, 0.5), always rounds to 0
    for (int sh : {kBits, kBits + 1, kBits + 7, 100, INT_MAX}) {
        ASSERT_SR_EQ(0, tool::shift_and_round<T>(1, sh));
        ASSERT_SR_EQ(0, tool::shift_and_round<T>(-1, sh));
        ASSERT_SR_EQ(0, tool::shift_and_round<T>(kMax, sh));
        ASSERT_SR_EQ(0, tool::shift_and_round<T>(kMin, sh));
    }

    // 4. shift == kBits - 1: kMax / 2^(W-1) = 1 - 2^-(W-1) -> 1; kMin / 2^(W-1) = -1 -> -1
    ASSERT_SR_EQ(1, tool::shift_and_round<T>(kMax, kBits - 1));
    ASSERT_SR_EQ(-1, tool::shift_and_round<T>(kMin, kBits - 1));
    // Halfway points at shift == kBits - 1: +2^(W-2) -> +0.5, -2^(W-2) -> -0.5
#if CONFIG_ROUND_HALF_EVEN_ENABLED
    ASSERT_SR_EQ(0, tool::shift_and_round<T>(pos_half_max, kBits - 1));
    ASSERT_SR_EQ(0, tool::shift_and_round<T>(neg_half_max, kBits - 1));
    ASSERT_SR_EQ(1, tool::shift_and_round<T>(static_cast<T>(pos_half_max + 1), kBits - 1));
    ASSERT_SR_EQ(-1, tool::shift_and_round<T>(static_cast<T>(neg_half_max - 1), kBits - 1));
#else
    ASSERT_SR_EQ(1, tool::shift_and_round<T>(pos_half_max, kBits - 1));
    ASSERT_SR_EQ(0, tool::shift_and_round<T>(neg_half_max, kBits - 1));
    ASSERT_SR_EQ(0, tool::shift_and_round<T>(static_cast<T>(pos_half_max - 1), kBits - 1));
    ASSERT_SR_EQ(-1, tool::shift_and_round<T>(static_cast<T>(neg_half_max - 1), kBits - 1));
#endif

    // 5. shift == 1: kMax must not overflow; halfway ties ±0.5, ±1.5
    ASSERT_SR_EQ(pos_half_max, tool::shift_and_round<T>(kMax, 1));
    ASSERT_SR_EQ(neg_half_max, tool::shift_and_round<T>(kMin, 1));
#if CONFIG_ROUND_HALF_EVEN_ENABLED
    ASSERT_SR_EQ(0, tool::shift_and_round<T>(1, 1));
    ASSERT_SR_EQ(2, tool::shift_and_round<T>(3, 1));
    ASSERT_SR_EQ(0, tool::shift_and_round<T>(-1, 1));
    ASSERT_SR_EQ(-2, tool::shift_and_round<T>(-3, 1));
#else
    ASSERT_SR_EQ(1, tool::shift_and_round<T>(1, 1));
    ASSERT_SR_EQ(2, tool::shift_and_round<T>(3, 1));
    ASSERT_SR_EQ(0, tool::shift_and_round<T>(-1, 1));
    ASSERT_SR_EQ(-1, tool::shift_and_round<T>(-3, 1));
#endif

    // 6. Intermediate multi-bit shifts (2 <= shift <= kBits - 2):
    //    exhaustive remainders rem in {0, half-1, half, half+1} for positive/negative even/odd quotients.
    static constexpr ShiftCase kShift2[] = {
        {-10, -2, -2}, {-9, -2, -2}, {-8, -2, -2}, {-7, -2, -2}, {-6, -2, -1}, {-5, -1, -1}, {-4, -1, -1},
        {-3, -1, -1},  {-2, 0, 0},   {-1, 0, 0},   {0, 0, 0},    {1, 0, 0},    {2, 0, 1},    {3, 1, 1},
        {4, 1, 1},     {5, 1, 1},    {6, 2, 2},    {7, 2, 2},    {8, 2, 2},    {9, 2, 2},    {10, 2, 3},
    };
    for (const auto &c : kShift2) {
#if CONFIG_ROUND_HALF_EVEN_ENABLED
        ASSERT_SR_EQ(c.exp_even, tool::shift_and_round<T>(static_cast<T>(c.v), 2));
#else
        ASSERT_SR_EQ(c.exp_up, tool::shift_and_round<T>(static_cast<T>(c.v), 2));
#endif
    }

    static constexpr ShiftCase kShift3[] = {
        {-21, -3, -3},
        {-20, -2, -2},
        {-19, -2, -2},
        {-13, -2, -2},
        {-12, -2, -1},
        {-11, -1, -1},
        {-5, -1, -1},
        {-4, 0, 0},
        {-3, 0, 0},
        {3, 0, 0},
        {4, 0, 1},
        {5, 1, 1},
        {11, 1, 1},
        {12, 2, 2},
        {13, 2, 2},
        {19, 2, 2},
        {20, 2, 3},
        {21, 3, 3},
    };
    for (const auto &c : kShift3) {
#if CONFIG_ROUND_HALF_EVEN_ENABLED
        ASSERT_SR_EQ(c.exp_even, tool::shift_and_round<T>(static_cast<T>(c.v), 3));
#else
        ASSERT_SR_EQ(c.exp_up, tool::shift_and_round<T>(static_cast<T>(c.v), 3));
#endif
    }

    static constexpr ShiftCase kShift4[] = {
        {-41, -3, -3},
        {-40, -2, -2},
        {-39, -2, -2},
        {-25, -2, -2},
        {-24, -2, -1},
        {-23, -1, -1},
        {-9, -1, -1},
        {-8, 0, 0},
        {-7, 0, 0},
        {7, 0, 0},
        {8, 0, 1},
        {9, 1, 1},
        {23, 1, 1},
        {24, 2, 2},
        {25, 2, 2},
        {39, 2, 2},
        {40, 2, 3},
        {41, 3, 3},
    };
    for (const auto &c : kShift4) {
#if CONFIG_ROUND_HALF_EVEN_ENABLED
        ASSERT_SR_EQ(c.exp_even, tool::shift_and_round<T>(static_cast<T>(c.v), 4));
#else
        ASSERT_SR_EQ(c.exp_up, tool::shift_and_round<T>(static_cast<T>(c.v), 4));
#endif
    }

    // 7. No-overflow boundaries at intermediate shifts (sh = 2, kBits - 2):
    //    kMax + half would overflow signed T if computed naively; kMax - half + 1 is the exact tie 2^(W-1-sh) - 0.5.
    for (int sh : {2, kBits - 2}) {
        const T half = static_cast<T>(static_cast<UT>(1) << (sh - 1));
        const T exp_top = static_cast<T>(static_cast<UT>(1) << (kBits - 1 - sh));
        const T v_tie = static_cast<T>(kMax - half + 1); // 2^(W-1) - 2^(sh-1), exact .5 tie -> exp_top (even)
        ASSERT_SR_EQ(exp_top, tool::shift_and_round<T>(kMax, sh));
        ASSERT_SR_EQ(exp_top, tool::shift_and_round<T>(v_tie, sh));
        ASSERT_SR_EQ(static_cast<T>(exp_top - 1), tool::shift_and_round<T>(static_cast<T>(v_tie - 1), sh));
        ASSERT_SR_EQ(static_cast<T>(-exp_top), tool::shift_and_round<T>(kMin, sh));
    }

    // 8. shift < 0: saturating left shift boundaries, including tight off-by-1 edges at shift = -1 and -2
    ASSERT_SR_EQ(kMin, tool::shift_and_round<T>(-1, -(kBits - 1)));
    ASSERT_SR_EQ(kMax, tool::shift_and_round<T>(1, -(kBits - 1)));
    ASSERT_SR_EQ(pos_half_max, tool::shift_and_round<T>(1, -(kBits - 2)));
    ASSERT_SR_EQ(neg_half_max, tool::shift_and_round<T>(-1, -(kBits - 2)));
    ASSERT_SR_EQ(kMin, tool::shift_and_round<T>(-2, -(kBits - 2)));
    ASSERT_SR_EQ(kMax, tool::shift_and_round<T>(2, -(kBits - 2)));
    ASSERT_SR_EQ(kMax, tool::shift_and_round<T>(kMax, -1));
    ASSERT_SR_EQ(kMin, tool::shift_and_round<T>(kMin, -1));
    ASSERT_SR_EQ(-6, tool::shift_and_round<T>(-3, -1));
    ASSERT_SR_EQ(6, tool::shift_and_round<T>(3, -1));

    // Tight shift = -1 (x2) boundaries: (2^(W-2)-1)*2 = kMax-1; 2^(W-2)*2 saturates to kMax; -2^(W-2)*2 = kMin.
    ASSERT_SR_EQ(static_cast<T>(kMax - 1), tool::shift_and_round<T>(static_cast<T>(pos_half_max - 1), -1));
    ASSERT_SR_EQ(kMax, tool::shift_and_round<T>(pos_half_max, -1));
    ASSERT_SR_EQ(kMin, tool::shift_and_round<T>(neg_half_max, -1));
    ASSERT_SR_EQ(kMin, tool::shift_and_round<T>(static_cast<T>(neg_half_max - 1), -1));

    // Tight shift = -2 (x4) boundaries: (2^(W-3)-1)*4 = kMax-3; 2^(W-3)*4 saturates to kMax; -2^(W-3)*4 = kMin.
    const T q_pos = static_cast<T>(static_cast<UT>(1) << (kBits - 3));
    const T q_neg = static_cast<T>(-q_pos);
    ASSERT_SR_EQ(static_cast<T>(kMax - 3), tool::shift_and_round<T>(static_cast<T>(q_pos - 1), -2));
    ASSERT_SR_EQ(kMax, tool::shift_and_round<T>(q_pos, -2));
    ASSERT_SR_EQ(kMin, tool::shift_and_round<T>(q_neg, -2));
    ASSERT_SR_EQ(kMin, tool::shift_and_round<T>(static_cast<T>(q_neg - 1), -2));

    for (int sh : {INT_MIN, -1000, -kBits}) {
        ASSERT_SR_EQ(kMax, tool::shift_and_round<T>(1, sh));
        ASSERT_SR_EQ(kMin, tool::shift_and_round<T>(-1, sh));
        ASSERT_SR_EQ(kMax, tool::shift_and_round<T>(kMax, sh));
        ASSERT_SR_EQ(kMin, tool::shift_and_round<T>(kMin, sh));
    }
}

template <typename T>
__attribute__((noinline)) void verify_right_shift_rounder_type()
{
    using UT = typename std::make_unsigned<T>::type;
    constexpr int kBits = static_cast<int>(sizeof(T) * 8);
    constexpr T kMax = std::numeric_limits<T>::max();
    constexpr T kMin = std::numeric_limits<T>::min();

    using SafeRounder = tool::RightShiftRounder<T, false>;
    using FastRounder = tool::RightShiftRounder<T, true>;

    // is_valid(): true iff 1 <= shift <= kBits - 1
    for (int sh : {INT_MIN, -100, -1, 0, kBits, kBits + 1, INT_MAX}) {
        TEST_ASSERT_FALSE(SafeRounder::is_valid(sh));
        TEST_ASSERT_FALSE(FastRounder::is_valid(sh));
    }
    for (int sh : {1, 2, kBits / 2, kBits - 2, kBits - 1}) {
        TEST_ASSERT_TRUE(SafeRounder::is_valid(sh));
        TEST_ASSERT_TRUE(FastRounder::is_valid(sh));
    }

    // Verify RightShiftRounder<T, false> (full range) and RightShiftRounder<T, true> (safe range v <= kMax - half)
    for (int sh : {1, 2, 3, kBits - 2, kBits - 1}) {
        const SafeRounder r_safe(sh);
        const FastRounder r_fast(sh);
        const T half = static_cast<T>(static_cast<UT>(1) << (sh - 1));
        const T safe_max = static_cast<T>(kMax - half);

        const T full_vals[] = {
            kMin,
            static_cast<T>(kMin + 1),
            static_cast<T>(-half),
            static_cast<T>(-(half - 1)),
            static_cast<T>(-half - 1),
            static_cast<T>(-1),
            static_cast<T>(0),
            static_cast<T>(1),
            static_cast<T>(half - 1),
            half,
            static_cast<T>(half + 1),
            safe_max,
            static_cast<T>(safe_max + 1),
            kMax,
        };
        for (T v : full_vals) {
            const T ref = tool::shift_and_round<T>(v, sh);
            ASSERT_SR_EQ(ref, r_safe(v));
            if (v <= safe_max) {
                ASSERT_SR_EQ(ref, r_fast(v));
            }
        }

        // Also test odd-quotient ties (±3 * half) when they fit in T
        if (sh <= kBits - 3) {
            const T three_half = static_cast<T>(static_cast<UT>(3) * static_cast<UT>(half));
            const T odd_tie_vals[] = {
                static_cast<T>(-three_half - 1),
                static_cast<T>(-three_half),
                static_cast<T>(-three_half + 1),
                static_cast<T>(three_half - 1),
                three_half,
                static_cast<T>(three_half + 1),
            };
            for (T v : odd_tie_vals) {
                const T ref = tool::shift_and_round<T>(v, sh);
                ASSERT_SR_EQ(ref, r_safe(v));
                if (v <= safe_max) {
                    ASSERT_SR_EQ(ref, r_fast(v));
                }
            }
        }
    }
}

#undef ASSERT_SR_EQ

} // namespace

TEST_CASE("Test dl tool: shift_and_round edge cases", "[api][tool]")
{
    ESP_LOGI(TAG, "Test dl tool: shift_and_round edge cases");
    verify_shift_and_round_type<int8_t>();
    verify_shift_and_round_type<int16_t>();
    verify_shift_and_round_type<int32_t>();
    verify_shift_and_round_type<int64_t>();
}

TEST_CASE("Test dl tool: RightShiftRounder", "[api][tool]")
{
    ESP_LOGI(TAG, "Test dl tool: RightShiftRounder");
    verify_right_shift_rounder_type<int8_t>();
    verify_right_shift_rounder_type<int16_t>();
    verify_right_shift_rounder_type<int32_t>();
    verify_right_shift_rounder_type<int64_t>();
}

TEST_CASE("Test dl tool: float and double round", "[api][tool]")
{
    ESP_LOGI(TAG, "Test dl tool: float and double round");
    struct FloatRoundCase {
        double v;
        int exp_even;
        int exp_up;
    };
    static constexpr FloatRoundCase kCases[] = {
        {0.0, 0, 0},       {0.25, 0, 0},         {-0.25, 0, 0},     {0.499, 0, 0},        {-0.499, 0, 0},
        {0.5, 0, 1},       {-0.5, 0, 0},         {0.501, 1, 1},     {-0.501, -1, -1},     {1.0, 1, 1},
        {-1.0, -1, -1},    {1.499, 1, 1},        {-1.499, -1, -1},  {1.5, 2, 2},          {-1.5, -2, -1},
        {1.501, 2, 2},     {-1.501, -2, -2},     {2.0, 2, 2},       {-2.0, -2, -2},       {2.5, 2, 3},
        {-2.5, -2, -2},    {3.5, 4, 4},          {-3.5, -4, -3},    {4.5, 4, 5},          {-4.5, -4, -4},
        {127.5, 128, 128}, {-127.5, -128, -127}, {128.5, 128, 129}, {-128.5, -128, -128},
    };
    for (const auto &c : kCases) {
        const float vf = static_cast<float>(c.v);
        TEST_ASSERT_EQUAL_INT(c.exp_even, tool::round_half_even(vf));
        TEST_ASSERT_EQUAL_INT(c.exp_up, tool::round_half_up(vf));
        TEST_ASSERT_EQUAL_INT(c.exp_even, tool::round_half_even(c.v));
        TEST_ASSERT_EQUAL_INT(c.exp_up, tool::round_half_up(c.v));
#if CONFIG_ROUND_HALF_EVEN_ENABLED
        TEST_ASSERT_EQUAL_INT(c.exp_even, tool::round(vf));
        TEST_ASSERT_EQUAL_INT(c.exp_even, tool::round(c.v));
#else
        TEST_ASSERT_EQUAL_INT(c.exp_up, tool::round(vf));
        TEST_ASSERT_EQUAL_INT(c.exp_up, tool::round(c.v));
#endif
    }
}
