#pragma once

#include "dl_define.hpp"
#include "dl_tool.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace dl {

struct ExponentStub {
    bool per_ch = false;
    bool valid = true;
    int val = 0;
    bool is_valid() const { return valid; }
    bool is_per_channel() const { return per_ch; }
    int get(int) const { return val; }
    operator int() const { return val; }
};

struct TensorBase {
    std::vector<int> shape;
    ExponentStub exponent;
    dtype_t dtype = DATA_TYPE_UNDEFINED;
    void *ptr = nullptr;
    const std::vector<int> &get_shape() const { return shape; }
    int get_exponent() const { return exponent.val; }
    size_t get_dtype_bytes() const { return dtype_sizeof(dtype); }
    void *get_element_ptr() const { return ptr; }
    int get_size() const
    {
        if (shape.empty()) {
            return 1;
        }
        int sz = 1;
        for (int d : shape) {
            sz *= d;
        }
        return sz;
    }
    size_t get_bytes() const { return static_cast<size_t>(get_size()) * get_dtype_bytes(); }

    template <typename DstT, typename SrcT>
    static void requant_scalar(void *dst_p, const void *src_p, int n, float src_scale, float inv_scale)
    {
        DstT *dst = static_cast<DstT *>(dst_p);
        const SrcT *src = static_cast<const SrcT *>(src_p);
        constexpr int kMin = std::numeric_limits<DstT>::min();
        constexpr int kMax = std::numeric_limits<DstT>::max();
        for (int i = 0; i < n; ++i) {
            const float val = static_cast<float>(src[i]) * src_scale;
            dst[i] = static_cast<DstT>(std::clamp(dl::tool::round(val * inv_scale), kMin, kMax));
        }
    }

    // Mirrors scalar per-tensor paths of dl::TensorBase::assign for host tests.
    bool assign(TensorBase *tensor)
    {
        if (tensor == nullptr || get_size() != tensor->get_size()) {
            return false;
        }
        if (exponent.is_per_channel() || tensor->exponent.is_per_channel()) {
            if (exponent.is_per_channel() != tensor->exponent.is_per_channel() ||
                exponent.val != tensor->exponent.val || dtype != tensor->dtype) {
                return false;
            }
            if (ptr != tensor->ptr && ptr && tensor->ptr) {
                std::memcpy(ptr, tensor->ptr, get_bytes());
            }
            return true;
        }
        if (dtype == tensor->dtype &&
            (exponent.val == tensor->exponent.val || dtype == DATA_TYPE_FLOAT || dtype == DATA_TYPE_DOUBLE)) {
            if (ptr != tensor->ptr && ptr && tensor->ptr) {
                std::memcpy(ptr, tensor->ptr, get_bytes());
            }
            return true;
        }
        const float src_scale = (tensor->dtype == DATA_TYPE_FLOAT) ? 1.0f : DL_SCALE(tensor->exponent.val);
        const float inv_scale = DL_RESCALE(exponent.val);
        const int n = get_size();
        if (dtype == DATA_TYPE_INT8 && tensor->dtype == DATA_TYPE_INT8) {
            requant_scalar<int8_t, int8_t>(ptr, tensor->ptr, n, src_scale, inv_scale);
        } else if (dtype == DATA_TYPE_INT16 && tensor->dtype == DATA_TYPE_INT16) {
            requant_scalar<int16_t, int16_t>(ptr, tensor->ptr, n, src_scale, inv_scale);
        } else if (dtype == DATA_TYPE_INT8 && tensor->dtype == DATA_TYPE_FLOAT) {
            requant_scalar<int8_t, float>(ptr, tensor->ptr, n, 1.0f, inv_scale);
        } else if (dtype == DATA_TYPE_INT16 && tensor->dtype == DATA_TYPE_FLOAT) {
            requant_scalar<int16_t, float>(ptr, tensor->ptr, n, 1.0f, inv_scale);
        } else {
            return false;
        }
        return true;
    }
};

} // namespace dl
