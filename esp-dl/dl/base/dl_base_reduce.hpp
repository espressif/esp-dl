#pragma once

#include "dl_base.hpp"
#include "dl_tensor_base.hpp"
#include <climits>
#include <cstdint>
#include <utility>
#include <vector>

namespace dl {
namespace base {

/**
 * @brief Shared non-polymorphic base for all per-operator Reduce executors.
 *
 * Holds reduction axis attributes and shape helpers; private argument filling
 * and dual-core dispatch live in ReduceBase::Impl inside dl_base_reduce.cpp.
 */
class ReduceBase {
public:
    uint32_t get_reduce_mask(int ndim) const;
    std::vector<int> get_output_shape(const std::vector<int> &input_shape) const;

    int keepdims() const { return m_keepdims; }
    int noop_with_empty_axes() const { return m_noop_with_empty_axes; }
    const std::vector<int> &axes() const { return m_axes; }

protected:
    // Defined privately in dl_base_reduce.cpp; keeps ReduceArgs and internal helpers out of this header.
    struct Impl;

    ReduceBase(int keepdims = 1, int noop_with_empty_axes = 0, std::vector<int> axes = {}) :
        m_keepdims(keepdims), m_noop_with_empty_axes(noop_with_empty_axes), m_axes(std::move(axes))
    {
    }
    ~ReduceBase() = default;

    ReduceBase(const ReduceBase &) = default;
    ReduceBase &operator=(const ReduceBase &) = default;
    ReduceBase(ReduceBase &&) noexcept = default;
    ReduceBase &operator=(ReduceBase &&) noexcept = default;

    int m_keepdims;
    int m_noop_with_empty_axes;
    std::vector<int> m_axes;
};

/* ==========================================================================
 * Per-Operator Base Executors (10 classes aligned 1-to-1 with dl::module::*)
 *
 * Each operator references only its own reduce_<op>_select_kernel so
 * --gc-sections automatically strips unused operators and kernels even
 * without spec strip.
 * ========================================================================== */

class ReduceSum : public ReduceBase {
public:
    ReduceSum(int keepdims = 1, int noop_with_empty_axes = 0, std::vector<int> axes = {}) :
        ReduceBase(keepdims, noop_with_empty_axes, std::move(axes))
    {
    }

    void operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "ReduceSum"; }
};

class ReduceMean : public ReduceBase {
public:
    ReduceMean(int keepdims = 1, int noop_with_empty_axes = 0, std::vector<int> axes = {}) :
        ReduceBase(keepdims, noop_with_empty_axes, std::move(axes))
    {
    }

    void operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "ReduceMean"; }

protected:
    struct Impl;
};

class ReduceMax : public ReduceBase {
public:
    ReduceMax(int keepdims = 1, int noop_with_empty_axes = 0, std::vector<int> axes = {}) :
        ReduceBase(keepdims, noop_with_empty_axes, std::move(axes))
    {
    }

    void operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "ReduceMax"; }
};

class ReduceMin : public ReduceBase {
public:
    ReduceMin(int keepdims = 1, int noop_with_empty_axes = 0, std::vector<int> axes = {}) :
        ReduceBase(keepdims, noop_with_empty_axes, std::move(axes))
    {
    }

    void operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "ReduceMin"; }
};

class ReduceL1 : public ReduceBase {
public:
    ReduceL1(int keepdims = 1, int noop_with_empty_axes = 0, std::vector<int> axes = {}) :
        ReduceBase(keepdims, noop_with_empty_axes, std::move(axes))
    {
    }

    void operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "ReduceL1"; }
};

class ReduceL2 : public ReduceBase {
public:
    ReduceL2(int keepdims = 1, int noop_with_empty_axes = 0, std::vector<int> axes = {}) :
        ReduceBase(keepdims, noop_with_empty_axes, std::move(axes))
    {
    }

    void operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "ReduceL2"; }
};

class ReduceSumSquare : public ReduceBase {
public:
    ReduceSumSquare(int keepdims = 1, int noop_with_empty_axes = 0, std::vector<int> axes = {}) :
        ReduceBase(keepdims, noop_with_empty_axes, std::move(axes))
    {
    }

    void operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "ReduceSumSquare"; }

protected:
    struct Impl;
};

class ReduceProd : public ReduceBase {
public:
    ReduceProd(int keepdims = 1, int noop_with_empty_axes = 0, std::vector<int> axes = {}) :
        ReduceBase(keepdims, noop_with_empty_axes, std::move(axes))
    {
    }

    void operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "ReduceProd"; }
};

class ReduceLogSum : public ReduceBase {
public:
    ReduceLogSum(int keepdims = 1, int noop_with_empty_axes = 0, std::vector<int> axes = {}) :
        ReduceBase(keepdims, noop_with_empty_axes, std::move(axes))
    {
    }

    void operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "ReduceLogSum"; }
};

class ReduceLogSumExp : public ReduceBase {
public:
    ReduceLogSumExp(int keepdims = 1, int noop_with_empty_axes = 0, std::vector<int> axes = {}) :
        ReduceBase(keepdims, noop_with_empty_axes, std::move(axes))
    {
    }
    ~ReduceLogSumExp();

    ReduceLogSumExp(const ReduceLogSumExp &) = delete;
    ReduceLogSumExp &operator=(const ReduceLogSumExp &) = delete;

    ReduceLogSumExp(ReduceLogSumExp &&other) noexcept;
    ReduceLogSumExp &operator=(ReduceLogSumExp &&other) noexcept;

    void operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode = RUNTIME_MODE_AUTO) const;
    static constexpr const char *op_name() { return "ReduceLogSumExp"; }
    void reset_cache() noexcept;

protected:
    struct Impl;

private:
    mutable float *m_exp_table = nullptr;
    mutable int m_exp_exponent = INT_MIN;
};

} // namespace base
} // namespace dl
