#pragma once

#include <cstdlib>

#define MALLOC_CAP_DEFAULT 0
#define MALLOC_CAP_INTERNAL 0
#define MALLOC_CAP_8BIT 0

static inline void *heap_caps_malloc(size_t n, int)
{
    return std::malloc(n);
}

static inline void *heap_caps_calloc(size_t n, size_t s, int)
{
    return std::calloc(n, s);
}

static inline void heap_caps_free(void *p)
{
    std::free(p);
}
