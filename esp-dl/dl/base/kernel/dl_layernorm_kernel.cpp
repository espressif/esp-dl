#include "dl_layernorm_kernel.hpp"
#include "dl_layernorm_c.hpp"
#include "esp_log.h"
#include <algorithm>

#if CONFIG_PIE_V1_BOOST
extern "C" {
void dl_tie728_s8_layernorm(void *args);
void dl_tie728_s16_layernorm(void *args);
}
#elif CONFIG_PIE_V2_BOOST
extern "C" {
void dl_esp32p4_s8_layernorm(void *args);
void dl_esp32p4_s16_layernorm(void *args);
}
#endif

namespace dl {
namespace base {

struct dl_layernorm_sel_row {
    uint16_t key;
    void (*fn)();
};

static const dl_layernorm_sel_row dl_layernorm_sel[] = {
#include "select/dl_layernorm_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_layernorm_sel_len = sizeof(dl_layernorm_sel) / sizeof(dl_layernorm_sel[0]) - 1;

layernorm_fn_t layernorm_select_kernel(const LayerNormArgs &args)
{
    int dtype = 0; // s8
    if (args.dtype == DATA_TYPE_INT16) {
        dtype = 1;
    } else if (args.dtype == DATA_TYPE_FLOAT) {
        dtype = 2;
    } else if (args.dtype != DATA_TYPE_INT8) {
        return nullptr;
    }

    const uint16_t key = static_cast<uint16_t>(dtype & 0x3);
    if (dl_layernorm_sel_len == 0) {
        ESP_LOGE("LayerNorm", "no LayerNorm kernel for packed key 0x%04x (dtype=%d)", key, dtype);
        return nullptr;
    }
    const dl_layernorm_sel_row *first = dl_layernorm_sel;
    const dl_layernorm_sel_row *last = dl_layernorm_sel + dl_layernorm_sel_len;
    const dl_layernorm_sel_row *it =
        std::lower_bound(first, last, key, [](const dl_layernorm_sel_row &e, uint16_t k) { return e.key < k; });
    if (it == last || it->key != key || !it->fn) {
        ESP_LOGE("LayerNorm", "no LayerNorm kernel for packed key 0x%04x (dtype=%d)", key, dtype);
        return nullptr;
    }
    return reinterpret_cast<layernorm_fn_t>(it->fn);
}

} // namespace base
} // namespace dl
