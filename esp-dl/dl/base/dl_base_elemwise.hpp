#pragma once

#include "dl_tensor_base.hpp"
#include <cstddef>
#include <cstdint>

namespace dl {
namespace base {

/* ==========================================================================
 * Shared Elementwise Base (public contract + private .cpp Impl)
 * ========================================================================== */

enum class ElemwiseOpKind : uint8_t {
    Numeric = 0,
    Compare = 1,
    Logical = 2,
};

class ElemwiseBase {
public:
    static bool expected_dtypes(ElemwiseOpKind kind, quant_type_t qt, dtype_t *in_dtype_out, dtype_t *out_dtype_out);

    static bool check_same_quant_exponent(const char *op_name,
                                          const TensorBase *const *inputs,
                                          size_t num_inputs,
                                          const TensorBase *output);

protected:
    // Defined privately in dl_base_elemwise.cpp; keeps ElemwiseArgs and internal helpers out of this header.
    struct Impl;

    ElemwiseBase() = default;
    ~ElemwiseBase() = default;

    ElemwiseBase(const ElemwiseBase &) = default;
    ElemwiseBase &operator=(const ElemwiseBase &) = default;
    ElemwiseBase(ElemwiseBase &&) noexcept = default;
    ElemwiseBase &operator=(ElemwiseBase &&) noexcept = default;
};

/* ==========================================================================
 * Per-Operator Base Executors (16 classes aligned 1-to-1 with dl::module::*)
 *
 * Each operator dispatches purely by TensorBase::dtype and references only its
 * own *_select_kernel so --gc-sections automatically strips unused operators
 * and kernels even without spec strip.
 * ========================================================================== */

// --- Numeric Arithmetic & Min/Max (in0 == in1 == out in {INT8, INT16, FLOAT}) ---

class Add : public ElemwiseBase {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Add"; }
};

class Sub : public ElemwiseBase {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Sub"; }
};

class Mul : public ElemwiseBase {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Mul"; }

protected:
    struct Impl;
};

class Div : public ElemwiseBase {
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

protected:
    struct Impl;

private:
    mutable int8_t *m_lut_data = nullptr;
    mutable uint32_t m_lut_key = 0;
};

class Pow : public ElemwiseBase {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Pow"; }

protected:
    struct Impl;
};

class Mod : public ElemwiseBase {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Mod"; }

protected:
    struct Impl;
};

class Min : public ElemwiseBase {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Numeric;
    static constexpr bool kIsVariadic = true;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Min"; }
};

class Max : public ElemwiseBase {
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

class Equal : public ElemwiseBase {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Compare;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Equal"; }
};

class Greater : public ElemwiseBase {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Compare;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Greater"; }
};

class GreaterOrEqual : public ElemwiseBase {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Compare;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "GreaterOrEqual"; }
};

class Less : public ElemwiseBase {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Compare;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Less"; }
};

class LessOrEqual : public ElemwiseBase {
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

class And : public ElemwiseBase {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Logical;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "And"; }
};

class Or : public ElemwiseBase {
public:
    static constexpr ElemwiseOpKind kOpKind = ElemwiseOpKind::Logical;
    static constexpr bool kIsVariadic = false;

    void operator()(TensorBase *input0,
                    TensorBase *input1,
                    TensorBase *output,
                    runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "Or"; }
};

class Xor : public ElemwiseBase {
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
