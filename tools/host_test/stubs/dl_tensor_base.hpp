#pragma once

#include "dl_define.hpp"
#include <cstddef>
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
    size_t get_dtype_bytes() const { return dtype_sizeof(dtype); }
    void *get_element_ptr() const { return ptr; }
    int get_size() const { return 0; }
};

} // namespace dl
