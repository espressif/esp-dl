#include "dl_lpnorm_kernel.hpp"
#include "dl_lpnorm_c.hpp"
#include "esp_log.h"
#include <algorithm>

#if CONFIG_PIE_V1_BOOST
extern "C" {
void dl_tie728_s8_lpnorm_ir_l1(void *args);
void dl_tie728_s8_lpnorm_ir_l2(void *args);
void dl_tie728_s8_lpnorm_ik_l1(void *args);
void dl_tie728_s8_lpnorm_ik_l2(void *args);
void dl_tie728_s16_lpnorm_ir_l1(void *args);
void dl_tie728_s16_lpnorm_ir_l2(void *args);
void dl_tie728_s16_lpnorm_ik_l1(void *args);
void dl_tie728_s16_lpnorm_ik_l2(void *args);
}
#elif CONFIG_PIE_V2_BOOST
extern "C" {
void dl_esp32p4_s8_lpnorm_ir_l1(void *args);
void dl_esp32p4_s8_lpnorm_ir_l2(void *args);
void dl_esp32p4_s8_lpnorm_ik_l1(void *args);
void dl_esp32p4_s8_lpnorm_ik_l2(void *args);
void dl_esp32p4_s16_lpnorm_ir_l1(void *args);
void dl_esp32p4_s16_lpnorm_ir_l2(void *args);
void dl_esp32p4_s16_lpnorm_ik_l1(void *args);
void dl_esp32p4_s16_lpnorm_ik_l2(void *args);
}
#endif

namespace dl {
namespace base {

struct dl_lpnorm_sel_row {
    uint16_t key;
    void (*fn)();
};

static const dl_lpnorm_sel_row dl_lpnorm_sel[] = {
#include "select/dl_lpnorm_select.inc"
    {0, nullptr},
};
static constexpr size_t dl_lpnorm_sel_len = sizeof(dl_lpnorm_sel) / sizeof(dl_lpnorm_sel[0]) - 1;

lpnorm_fn_t lpnorm_select_kernel(const LpNormArgs &args)
{
    int dtype = 0; // s8
    if (args.dtype == DATA_TYPE_INT16) {
        dtype = 1;
    } else if (args.dtype == DATA_TYPE_FLOAT) {
        dtype = 2;
    } else if (args.dtype != DATA_TYPE_INT8) {
        return nullptr;
    }

    const int p_bit = (args.p == 1) ? 0 : 1;
    const int mode_bit = (args.inner_stride > 1) ? 1 : 0;
    const uint16_t key = static_cast<uint16_t>((dtype & 0x3) | (p_bit << 2) | (mode_bit << 3));

    if (dl_lpnorm_sel_len == 0) {
        ESP_LOGE("LpNorm",
                 "no LpNorm kernel for packed key 0x%04x (dtype=%d, p=%d, mode=%d)",
                 key,
                 dtype,
                 static_cast<int>(args.p),
                 mode_bit);
        return nullptr;
    }
    const dl_lpnorm_sel_row *first = dl_lpnorm_sel;
    const dl_lpnorm_sel_row *last = dl_lpnorm_sel + dl_lpnorm_sel_len;
    const dl_lpnorm_sel_row *it =
        std::lower_bound(first, last, key, [](const dl_lpnorm_sel_row &e, uint16_t k) { return e.key < k; });
    if (it == last || it->key != key || !it->fn) {
        ESP_LOGE("LpNorm",
                 "no LpNorm kernel for packed key 0x%04x (dtype=%d, p=%d, mode=%d)",
                 key,
                 dtype,
                 static_cast<int>(args.p),
                 mode_bit);
        return nullptr;
    }
    return reinterpret_cast<lpnorm_fn_t>(it->fn);
}

} // namespace base
} // namespace dl
