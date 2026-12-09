#include "dl_base_clip.hpp"
#include "dl_define.hpp"
#include <cstddef>

namespace dl {
namespace base {
namespace {

#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
struct ClipBlocks {
    void *output;
    const void *input;
    int32_t blocks; // Complete 16-byte vectors only.
    int32_t low;
    int32_t high;
};
static_assert(offsetof(ClipBlocks, output) == 0 && offsetof(ClipBlocks, input) == 4 &&
              offsetof(ClipBlocks, blocks) == 8 && offsetof(ClipBlocks, low) == 12 && offsetof(ClipBlocks, high) == 16);

extern "C" void dl_pie_s8_clip(const ClipBlocks *args);
extern "C" void dl_pie_s16_clip(const ClipBlocks *args);
#endif

template <typename T>
void clip_impl(T *output, const T *input, int size, T low, T high)
{
#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
    constexpr int lanes = 16 / sizeof(T);
    // Both PIE ISAs require aligned vector accesses. With a shared offset
    // (in particular, in-place), peel a few elements to reach alignment.
    if (size >= lanes && low <= high &&
        ((reinterpret_cast<uintptr_t>(input) ^ reinterpret_cast<uintptr_t>(output)) & 15) == 0) {
        while (reinterpret_cast<uintptr_t>(input) & 15) {
            *output++ = DL_CLIP(*input, low, high);
            ++input;
            --size;
        }
        const int blocks = size / lanes;
        if (blocks) {
            ClipBlocks args{output, input, blocks, low, high};
            if constexpr (sizeof(T) == 1) {
                dl_pie_s8_clip(&args);
            } else {
                dl_pie_s16_clip(&args);
            }
            input += blocks * lanes;
            output += blocks * lanes;
            size -= blocks * lanes;
        }
    }
#endif
    // Also preserves DL_CLIP's low-first comparison for reversed bounds.
    for (int i = 0; i < size; ++i) {
        output[i] = DL_CLIP(input[i], low, high);
    }
}

} // namespace

void clip(int8_t *output, const int8_t *input, int size, int8_t low, int8_t high)
{
    clip_impl(output, input, size, low, high);
}

void clip(int16_t *output, const int16_t *input, int size, int16_t low, int16_t high)
{
    clip_impl(output, input, size, low, high);
}

} // namespace base
} // namespace dl
