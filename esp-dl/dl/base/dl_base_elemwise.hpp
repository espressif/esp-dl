#pragma once

#include "dl_tensor_base.hpp"
#include <cstddef>
#include <cstdint>

namespace dl {
namespace base {

/* ==========================================================================
 * Shared Elementwise Contracts (single source of truth for Base & Module)
 * ========================================================================== */

enum class ElemwiseOpKind : uint8_t {
    Numeric = 0,
    Compare = 1,
    Logical = 2,
};

class ElemwiseContract {
public:
    static constexpr bool is_numeric_dtype(dtype_t dt)
    {
        return dt == DATA_TYPE_INT8 || dt == DATA_TYPE_INT16 || dt == DATA_TYPE_FLOAT;
    }

    static constexpr bool expected_dtypes(ElemwiseOpKind kind,
                                          quant_type_t qt,
                                          dtype_t *in_dtype_out,
                                          dtype_t *out_dtype_out)
    {
        dtype_t in_dt = DATA_TYPE_UNDEFINED;
        if (kind == ElemwiseOpKind::Logical) {
            in_dt = DATA_TYPE_BOOL;
        } else {
            switch (qt) {
            case QUANT_TYPE_SYMM_8BIT:
                in_dt = DATA_TYPE_INT8;
                break;
            case QUANT_TYPE_SYMM_16BIT:
                in_dt = DATA_TYPE_INT16;
                break;
            case QUANT_TYPE_FLOAT32:
                in_dt = DATA_TYPE_FLOAT;
                break;
            default:
                return false;
            }
        }
        if (in_dtype_out) {
            *in_dtype_out = in_dt;
        }
        if (out_dtype_out) {
            *out_dtype_out = (kind == ElemwiseOpKind::Numeric) ? in_dt : DATA_TYPE_BOOL;
        }
        return true;
    }

    static bool check_same_quant_exponent(const char *op_name,
                                          const TensorBase *const *inputs,
                                          size_t num_inputs,
                                          const TensorBase *output);
};

/* ==========================================================================
 * Per-Operator Base Executors (16 classes aligned 1-to-1 with dl::module::*)
 *
 * Each operator dispatches purely by TensorBase::dtype and references only its
 * own *_select_kernel so --gc-sections automatically strips unused operators
 * and kernels even without spec strip.
 * ========================================================================== */

// --- Numeric Arithmetic & Min/Max (in0 == in1 == out in {INT8, INT16, FLOAT}) ---

class Add {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Add"; }
};

class Sub {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Sub"; }
};

class Mul {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Mul"; }
};

class Div {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = false;

    Div() = default;
    ~Div();

    Div(const Div &) = delete;
    Div &operator=(const Div &) = delete;

    Div(Div &&other) noexcept;
    Div &operator=(Div &&other) noexcept;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Div"; }
    void reset_cache() noexcept;

private:
    mutable int8_t *m_lut_data = nullptr;
    mutable uint32_t m_lut_key = 0;
};

class Pow {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Pow"; }
};

class Mod {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Mod"; }
};

class Min {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = true;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Min"; }
};

class Max {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = true;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Max"; }
};

// --- Numeric Comparisons (in0 == in1 in {INT8, INT16, FLOAT}, out == DATA_TYPE_BOOL) ---

class Equal {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Compare;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Equal"; }
};

class Greater {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Compare;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Greater"; }
};

class GreaterOrEqual {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Compare;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "GreaterOrEqual"; }
};

class Less {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Compare;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Less"; }
};

class LessOrEqual {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Compare;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "LessOrEqual"; }
};

// --- Boolean Logical (in0 == in1 == out == DATA_TYPE_BOOL) ---

class And {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Logical;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "And"; }
};

class Or {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Logical;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Or"; }
};

class Xor {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Logical;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Xor"; }
};

} // namespace base
} // namespace dl
