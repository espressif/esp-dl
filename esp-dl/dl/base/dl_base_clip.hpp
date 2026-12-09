#pragma once

#include <cstdint>

namespace dl {
namespace base {

// Integer-domain Clip for tensors with the same input and output exponent.
// Supports in-place operation; neither padding nor 16-byte alignment is required.
void clip(int8_t *output, const int8_t *input, int size, int8_t low, int8_t high);
void clip(int16_t *output, const int16_t *input, int size, int16_t low, int16_t high);

} // namespace base
} // namespace dl
