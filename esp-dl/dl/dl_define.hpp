#pragma once

#include "dl_define_private.hpp"
#include "sdkconfig.h"
#include <cstddef>
#include <cstring>
#include <stdint.h>
#include <string>
#include "soc/soc_caps.h"

#define DL_LOG_TAG "esp-dl"

#define DL_LOG_MODULE_NAME 0   /*!< - 1: save the module name */
                               /*!< - 0: empty module name */
#define DL_LOG_LATENCY_UNIT 0  /*!< - 1: cycle */
                               /*!< - 0: us */
#define DL_LOG_INFER_LATENCY 0 /*!< - 1: print the latency of model inference, including preprocess and postprocess */
                               /*!< - 0: mute */
#define DL_LOG_CACHE_COUNT 0   /*!< - 1: print the cache hit/miss count only for esp32p4 */
                               /*!< - 0: mute */

#if CONFIG_SPIRAM_SUPPORT || CONFIG_SPIRAM
#define DL_SPIRAM_SUPPORT 1
#else
#define DL_SPIRAM_SUPPORT 0
#endif

#if CONFIG_IDF_TARGET_ESP32
#define CONFIG_DEFAULT_ASSIGN_CORE \
    {                              \
    } // TODO: 多核 task 完成时，改成默认 0,1
#elif CONFIG_IDF_TARGET_ESP32S2
#define CONFIG_DEFAULT_ASSIGN_CORE \
    {                              \
    }
#elif CONFIG_IDF_TARGET_ESP32S3
#define CONFIG_DEFAULT_ASSIGN_CORE \
    {                              \
    } // TODO: 多核 task 完成时，改成默认 0,1
#elif CONFIG_IDF_TARGET_ESP32C3
#define CONFIG_DEFAULT_ASSIGN_CORE \
    {                              \
    }
#else
#define CONFIG_DEFAULT_ASSIGN_CORE \
    {                              \
    }
#endif

#ifndef DL_EQUAL
#define DL_EQUAL(x, y) (((x) == (y)) ? (1) : (0))
#endif

#ifndef DL_MAX
#define DL_MAX(x, y) (((x) < (y)) ? (y) : (x))
#endif

#ifndef DL_MIN
#define DL_MIN(x, y) (((x) < (y)) ? (x) : (y))
#endif

#ifndef DL_CLIP
#define DL_CLIP(x, low, high) ((x) < (low)) ? (low) : (((x) > (high)) ? (high) : (x))
#endif

#ifndef DL_ABS
#define DL_ABS(x) ((x) < 0 ? (-(x)) : (x))
#endif

#ifndef DL_RIGHT_SHIFT
#define DL_RIGHT_SHIFT(x, shift) (((shift) > 0) ? ((x) >> (shift)) : ((x) << -(shift)))
#endif

#ifndef DL_LEFT_SHIFT
#define DL_LEFT_SHIFT(x, shift) (((shift) > 0) ? ((x) << (shift)) : ((x) >> -(shift)))
#endif

// Compiler optimization / codegen hints.
// Note: GCC ignores function-level optimize() if only placed on the definition;
// always apply DL_NO_FP_CONTRACT to BOTH declaration and definition.
#if defined(__GNUC__) && !defined(__clang__)
#define DL_NO_FP_CONTRACT __attribute__((optimize("fp-contract=off")))
#define DL_NO_UNROLL _Pragma("GCC unroll 1")
#elif defined(__clang__)
#define DL_NO_FP_CONTRACT
#define DL_NO_UNROLL _Pragma("clang loop unroll(disable)")
#else
#define DL_NO_FP_CONTRACT
#define DL_NO_UNROLL
#endif

namespace dl {
/**
 * @brief Zero-cost floating-point evaluation-order barrier under -ffast-math.
 *
 * Prevents GCC/Clang from reassociating floating-point ops or hoisting reciprocal
 * multiplications across the barrier without disabling function inlining.
 */
inline float fp_order_barrier(float v)
{
#if defined(__riscv_flen) || (defined(__XTENSA__) && !defined(__XTENSA_SOFT_FLOAT__))
    asm volatile("" : "+f"(v));
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("" : "+x"(v));
#elif defined(__aarch64__)
    asm volatile("" : "+w"(v));
#elif defined(__GNUC__)
    asm volatile("" : "+r"(v));
#else
    volatile float tmp = v;
    v = tmp;
#endif
    return v;
}
/**
 * @brief Compute 2^exponent as an IEEE-754 float32 without 32-bit shift UB or float division.
 *
 * Exact for all normal exponents [-126, 127] and subnormal exponents [-149, -127].
 * Underflows to 0.0f for exponent < -149, and saturates to FLT_MAX for exponent > 127
 * so results remain finite under -ffast-math (-ffinite-math-only).
 */
inline float pow2_f32(int exponent)
{
    uint32_t bits;
    if (__builtin_expect(exponent >= -126 && exponent <= 127, 1)) {
        bits = static_cast<uint32_t>(exponent + 127) << 23;
    } else if (exponent < -126) {
        bits = (exponent < -149) ? 0u : (UINT32_C(1) << (exponent + 149));
    } else {
        bits = UINT32_C(0x7f7fffff);
    }
#if defined(__has_builtin) && __has_builtin(__builtin_bit_cast)
    return __builtin_bit_cast(float, bits);
#else
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

/**
 * @brief Compute 2^(-exponent) as an IEEE-754 float32 safely for all int values (including INT32_MIN).
 */
inline float inv_pow2_f32(int exponent)
{
    return (exponent <= -128) ? pow2_f32(128) : pow2_f32(-exponent);
}
} // namespace dl

#ifndef DL_SCALE
#define DL_SCALE(exponent) (::dl::pow2_f32(static_cast<int>(exponent)))
#endif

#ifndef DL_RESCALE
#define DL_RESCALE(exponent) (::dl::inv_pow2_f32(static_cast<int>(exponent)))
#endif

#define DL_QUANT8_MAX 127
#define DL_QUANT8_MIN -128
#define DL_QUANT16_MAX 32767
#define DL_QUANT16_MIN -32768
#define DL_QUANT32_MAX 2147483647
#define DL_QUANT32_MIN -2147483648

#define QIQO 0
#define QIFO 1

namespace dl {
typedef enum {
    QUANT_TYPE_NONE,       /*Unknown quantization type*/
    QUANT_TYPE_FLOAT32,    /*!< Float*/
    QUANT_TYPE_SYMM_8BIT,  /*!< symmetry 8bit quantization (per tensor) */
    QUANT_TYPE_SYMM_16BIT, /*!< symmetry 16bit quantization (per tensor) */
    QUANT_TYPE_SYMM_32BIT, /*!< symmetry 32bit quantization (per tensor) */
    QUANT_TYPE_SYMM_W8A16, /*!< symmetry mixed quantization: signed int8 weights, signed int16 activations */
} quant_type_t;

/**
 * @brief The data type of esp-dl is same as flatbuffer's data type.
 */
typedef enum {
    DATA_TYPE_UNDEFINED = 0,
    DATA_TYPE_FLOAT = 1,
    DATA_TYPE_UINT8 = 2,
    DATA_TYPE_INT8 = 3,
    DATA_TYPE_UINT16 = 4,
    DATA_TYPE_INT16 = 5,
    DATA_TYPE_INT32 = 6,
    DATA_TYPE_INT64 = 7,
    DATA_TYPE_STRING = 8,
    DATA_TYPE_BOOL = 9,
    DATA_TYPE_FLOAT16 = 10,
    DATA_TYPE_DOUBLE = 11,
    DATA_TYPE_UINT32 = 12,
    DATA_TYPE_UINT64 = 13,
    DATA_TYPE_MIN = DATA_TYPE_UNDEFINED,
    DATA_TYPE_MAX = DATA_TYPE_UINT64
} dtype_t;

/**
 * @brief Return the byte size of a tensor data type.
 */
inline constexpr size_t dtype_sizeof(dtype_t dtype)
{
    switch (dtype) {
    case DATA_TYPE_FLOAT:
        return sizeof(float);
    case DATA_TYPE_INT8:
        return sizeof(int8_t);
    case DATA_TYPE_UINT8:
        return sizeof(uint8_t);
    case DATA_TYPE_INT16:
        return sizeof(int16_t);
    case DATA_TYPE_UINT16:
        return sizeof(uint16_t);
    case DATA_TYPE_INT32:
        return sizeof(int32_t);
    case DATA_TYPE_UINT32:
        return sizeof(uint32_t);
    case DATA_TYPE_INT64:
        return sizeof(int64_t);
    case DATA_TYPE_UINT64:
        return sizeof(uint64_t);
    case DATA_TYPE_BOOL:
        return sizeof(bool);
    case DATA_TYPE_DOUBLE:
        return sizeof(double);
    case DATA_TYPE_FLOAT16:
        return 2;
    default:
        return 1;
    }
}

typedef enum {
    Linear,    /*!< Linear */
    ReLU,      /*!< ReLU */
    LeakyReLU, /*!< LeakyReLU */
    PReLU,     /*!< PReLU */
    // TODO: ReLU6
} activation_type_t;

typedef enum {
    PADDING_NOT_SET,
    PADDING_VALID,      /*!< no padding */
    PADDING_SAME_BEGIN, /*!< SAME in MXNET style */
    PADDING_SAME_END,   /*!< SAME in TensorFlow style */
} padding_type_t;

typedef enum {
    PADDING_EMPTY,
    PADDING_CONSTANT,
    PADDING_EDGE,
    PADDING_REFLECT,
    PADDING_WRAP,
} padding_mode_t;

typedef enum {
    MEMORY_ADDR_TCM,
    MEMORY_ADDR_FLASH,
    MEMORY_ADDR_PSRAM,
    MEMORY_ADDR_INTERNAL,
    MEMORY_ADDR_UKN
} memory_addr_type_t;

typedef enum { RESIZE_NEAREST, RESIZE_LINEAR, RESIZE_CUBIC } resize_mode_t;

/**
 * @brief The mode of esp-dl runtime, single-core or multi-core
 */
typedef enum {
    RUNTIME_MODE_AUTO = 0,        // Automatically select single-core or multi-core runtime
    RUNTIME_MODE_SINGLE_CORE = 1, // Always select single-core runtime
    RUNTIME_MODE_MULTI_CORE = 2,  // Always select multi-core runtime(dual core for ESP32-S3 and ESP32-P4)
} runtime_mode_t;

/**
 * @brief memory info
 *
 */
typedef struct mem_info_s {
    size_t psram;    /*!< PSRAM usage */
    size_t internal; /*!< internal RAM usage */
    size_t flash;    /*!< FLASH usage */
    mem_info_s operator+(const mem_info_s &other) const
    {
        return {psram + other.psram, internal + other.internal, flash + other.flash};
    }
    mem_info_s operator-(const mem_info_s &other) const
    {
        return {psram - other.psram, internal - other.internal, flash - other.flash};
    }
    mem_info_s &operator+=(const mem_info_s &other)
    {
        psram += other.psram;
        internal += other.internal;
        flash += other.flash;
        return *this;
    }
    mem_info_s &operator-=(const mem_info_s &other)
    {
        psram -= other.psram;
        internal -= other.internal;
        flash -= other.flash;
        return *this;
    }
} mem_info_t;

/**
 * @brief module info
 *
 */
typedef struct {
    std::string type; /*!< module type */
    uint32_t latency; /*!< module latency */
} module_info;        /*!< module info */
} // namespace dl
