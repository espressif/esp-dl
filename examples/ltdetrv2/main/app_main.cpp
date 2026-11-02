#include "coco_classes.hpp"
#include "dl_image_jpeg.hpp"
#include "dl_model_base.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "ltdetrv2.hpp"

#if CONFIG_LTDETRV2_MODEL_IN_SDCARD
#include "bsp/esp-bsp.h"
#endif

extern const uint8_t bus_jpg_start[] asm("_binary_bus_jpg_start");
extern const uint8_t bus_jpg_end[] asm("_binary_bus_jpg_end");
const char *TAG = "ltdetrv2";

extern "C" void app_main(void)
{
#if CONFIG_LTDETRV2_MODEL_IN_SDCARD
    ESP_ERROR_CHECK(bsp_sdcard_mount());
#endif

    LTDETRv2Detect *detect = new LTDETRv2Detect();
    dl::Model *model = detect->get_raw_model(0);

    if (model == nullptr) {
        ESP_LOGE(TAG, "Model load failed; skipping inference.");
    } else {
        dl::image::jpeg_img_t jpeg_img = {.data = (void *)bus_jpg_start,
                                          .data_len = (size_t)(bus_jpg_end - bus_jpg_start)};
        auto img = dl::image::sw_decode_jpeg(jpeg_img, dl::image::DL_IMAGE_PIX_TYPE_RGB888);
        if (!img.data) {
            ESP_LOGE(TAG, "JPEG decode failed.");
        } else {
            ESP_LOGI(TAG, "decoded JPEG %ux%u", img.width, img.height);
            auto &detect_results = detect->run(img);
            if (detect_results.empty()) {
                ESP_LOGW(TAG, "no detections above score threshold");
            }
            for (const auto &res : detect_results) {
                const char *name = "?";
                if (res.category >= 0 && res.category < ltdetrv2_coco_num_classes) {
                    name = ltdetrv2_coco_classes[res.category];
                }
                ESP_LOGI(TAG,
                         "[category: %d (%s), score: %f, x1: %d, y1: %d, x2: %d, y2: %d]",
                         res.category,
                         name,
                         res.score,
                         res.box[0],
                         res.box[1],
                         res.box[2],
                         res.box[3]);
            }
            heap_caps_free(img.data);
        }
    }

    delete detect;

#if CONFIG_LTDETRV2_MODEL_IN_SDCARD
    ESP_ERROR_CHECK(bsp_sdcard_unmount());
#endif
}
