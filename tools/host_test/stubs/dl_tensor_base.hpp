#pragma once

#include "dl_define.hpp"
#include <cstddef>
#include <vector>

namespace dl {

struct ExponentStub {
    bool per_ch = false;
    int val = 0;
    bool is_per_channel() const { return per_ch; }
    int get(int) const { return val; }
    operator int() const { return val; }
};

struct TensorBase {
    std::vector<int> shape;
    ExponentStub exponent;
    void *ptr = nullptr;
    void *get_element_ptr() const { return ptr; }
    int get_size() const { return 0; }
};

} // namespace dl
