#include "dl_rmsnorm_kernel.hpp"
#include "dl_rmsnorm_c.hpp"
#include "esp_log.h"
#include <algorithm>

#if CONFIG_PIE_V1_BOOST
extern "C" {
void dl_tie728_s8_rmsnorm(void *args);
void dl_tie728_s16_rmsnorm(void *args);
void dl_tie728_s8_rmsnorm_f32w(void *args);
void dl_tie728_s16_rmsnorm_f32w(void *args);
}
#elif CONFIG_PIE_V2_BOOST
extern "C" {
void dl_esp32p4_s8_rmsnorm(void *args);
void dl_esp32p4_s16_rmsnorm(void *args);
void dl_esp32p4_s8_rmsnorm_f32w(void *args);
void dl_esp32p4_s16_rmsnorm_f32w(void *args);
}
#endif

namespace dl {
namespace base {

struct dl_rmsnorm_sel_row {
    uint16_t key;
    void (*fn)();
};

static const dl_rmsnorm_sel_row dl_rmsnorm_sel[] = {
#include "select/dl_rmsnorm_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_rmsnorm_sel_len = sizeof(dl_rmsnorm_sel) / sizeof(dl_rmsnorm_sel[0]) - 1;

rmsnorm_fn_t rmsnorm_select_kernel(const RMSNormArgs &args)
{
    int dtype = 0; // s8
    if (args.dtype == DATA_TYPE_INT16) {
        dtype = 1;
    } else if (args.dtype == DATA_TYPE_FLOAT) {
        dtype = 2;
    } else if (args.dtype != DATA_TYPE_INT8) {
        return nullptr;
    }

    const int scale_f32 = (dtype != 2 && args.scale_dtype == DATA_TYPE_FLOAT) ? 1 : 0;
    const uint16_t key = static_cast<uint16_t>((dtype & 0x3) | (scale_f32 << 2));
    if (dl_rmsnorm_sel_len == 0) {
        ESP_LOGE("RMSNorm", "no RMSNorm kernel for packed key 0x%04x (dtype=%d, scale_f32=%d)", key, dtype, scale_f32);
        return nullptr;
    }
    const dl_rmsnorm_sel_row *first = dl_rmsnorm_sel;
    const dl_rmsnorm_sel_row *last = dl_rmsnorm_sel + dl_rmsnorm_sel_len;
    const dl_rmsnorm_sel_row *it =
        std::lower_bound(first, last, key, [](const dl_rmsnorm_sel_row &e, uint16_t k) { return e.key < k; });
    if (it == last || it->key != key || !it->fn) {
        ESP_LOGE("RMSNorm", "no RMSNorm kernel for packed key 0x%04x (dtype=%d, scale_f32=%d)", key, dtype, scale_f32);
        return nullptr;
    }
    return reinterpret_cast<rmsnorm_fn_t>(it->fn);
}

} // namespace base
} // namespace dl
