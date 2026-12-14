#include "ltdetrv2.hpp"
#include "dl_tensor_base.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include <filesystem>
#include "operators/register.hpp"

#if CONFIG_LTDETRV2_MODEL_IN_FLASH_RODATA
extern const uint8_t ltdetrv2_espdl[] asm("_binary_ltdetrv2_espdl_start");
static const char *path = (const char *)ltdetrv2_espdl;
#elif CONFIG_LTDETRV2_MODEL_IN_FLASH_PARTITION
static const char *path = "ltdetrv2";
#else
#if !defined(CONFIG_BSP_SD_MOUNT_POINT)
#define CONFIG_BSP_SD_MOUNT_POINT "/sdcard"
#endif
#endif

static const char *TAG = "ltdetrv2";

// Move a slice of the activation arena into internal SRAM so the PSRAM
// root_alloc is smaller.
//
// Only safe when the measurement and the allocation happen close together.
// It is NOT usable on the SD path: there the whole .espdl is fread into
// PSRAM first, which takes seconds and leaves FATFS holding internal SRAM,
// so the block measured here has shrunk by the time root_alloc runs (seen
// as "Failed to alloc 52.00KB internal RAM, largest available 31.00KB").
#if !CONFIG_LTDETRV2_MODEL_IN_SDCARD
static int choose_max_internal_size()
{
    const size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL);
    // Cushion for stacks / FATFS / JPEG after the model is up.
    constexpr size_t kKeep = 40 * 1024;
    if (largest <= kKeep + 16) {
        return 0;
    }
    return static_cast<int>(largest - kKeep);
}
#endif

namespace ltdetrv2 {
LTDETRv2::LTDETRv2(const char *model_name, float score_thr)
{
    // Graph contains EspGatedLayerNorm / MSDeformableAttention /
    // EspDFineBoxDecode / ProposalTopKSelect. Those types are not in
    // esp-dl's core creator table; register them on this component.
    register_private_ops();

#if !CONFIG_LTDETRV2_MODEL_IN_SDCARD
    const int max_internal = choose_max_internal_size();
    // Keep weights mmap'd in flash (param_copy=false) so PSRAM is reserved
    // for the activation arena.
    // param_copy=true copies weights into PSRAM (~12–15 MB) and is faster
    // on weight-heavy GEMM/Conv, but often OOMs with a ~17 MB arena on 32 MB.
    constexpr bool param_copy = false;
    m_model = new dl::Model(path,
                            model_name,
                            static_cast<fbs::model_location_type_t>(CONFIG_LTDETRV2_MODEL_LOCATION),
                            max_internal,
                            dl::MEMORY_MANAGER_GREEDY,
                            nullptr,
                            param_copy);
#else
    auto sd_path = std::filesystem::path(CONFIG_BSP_SD_MOUNT_POINT) / CONFIG_LTDETRV2_MODEL_SDCARD_DIR / model_name;
    ESP_LOGI(TAG, "load %s", sd_path.c_str());
    // Keep the activation arena entirely in PSRAM. During SD loading, the
    // largest internal block can temporarily shrink below a requested slice
    // after the PSRAM root has already been allocated, making the whole model
    // load fail. PSRAM XIP is disabled by this example to provide headroom.
    m_model = new dl::Model(sd_path.c_str(), fbs::MODEL_LOCATION_IN_SDCARD, 0);
#endif

    // root_alloc failure still leaves named entries in get_inputs(), but the
    // TensorBase::data pointers are null. Detect that before minimize /
    // ImagePreprocessor (which would otherwise Load-fault on null input).
    bool inputs_ok = false;
    if (m_model != nullptr) {
        auto &inputs = m_model->get_inputs();
        inputs_ok = !inputs.empty() && inputs.begin()->second != nullptr && inputs.begin()->second->data != nullptr;
    }
    if (m_model == nullptr || !inputs_ok) {
        const size_t largest = heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM);
        const size_t free_sz = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
        // Report internal too: a "caps=0x800" alloc failure above means the
        // arena tripped on internal SRAM, not PSRAM, which needs a different
        // fix (smaller max_internal_size) than a PSRAM shortfall.
        ESP_LOGE(TAG,
                 "LTDETRv2 load failed: PSRAM largest=%.1f KB free=%.1f KB | "
                 "internal largest=%.1f KB free=%.1f KB.",
                 largest / 1024.f,
                 free_sz / 1024.f,
                 heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL) / 1024.f,
                 heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024.f);
        delete m_model;
        m_model = nullptr;
        m_image_preprocessor = nullptr;
        m_postprocessor = nullptr;
        return;
    }

    m_model->minimize();

    // Official LTDETRv2 / LightlyTrain ObjectDetectionPreprocessor:
    // stretch-resize (no letterbox) + ImageNet normalize
    //   (x/255 - mean) / std, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225].
    // ImagePreprocessor takes mean/std in the [0, 255] domain, same as
    // ``imagenet_cls`` / ``person_reid``. ``{0,0,0}/{255,255,255}`` (pixel/255)
    // is the YOLO convention and is wrong for this checkpoint — it shifts the
    // input by ~2σ and the decoder collapses onto a single full-frame
    // ``person`` query.
    m_image_preprocessor =
        new dl::image::ImagePreprocessor(m_model, {123.675f, 116.28f, 103.53f}, {58.395f, 57.12f, 57.375f});
    m_postprocessor = new dl::detect::LTDETRPostProcessor(m_model, m_image_preprocessor, score_thr, 300);
}

std::list<dl::detect::result_t> &LTDETRv2::run(const dl::image::img_t &img)
{
    static std::list<dl::detect::result_t> empty_result;
    if (!m_image_preprocessor || !m_model || !m_postprocessor) {
        return empty_result;
    }
    DL_LOG_INFER_LATENCY_INIT();
    DL_LOG_INFER_LATENCY_START();
    m_image_preprocessor->preprocess(img);
    DL_LOG_INFER_LATENCY_END_PRINT("detect", "pre");

    DL_LOG_INFER_LATENCY_START();
    m_model->run(dl::RUNTIME_MODE_MULTI_CORE);
    DL_LOG_INFER_LATENCY_END_PRINT("detect", "model");

    DL_LOG_INFER_LATENCY_START();
    m_postprocessor->clear_result();
    m_postprocessor->postprocess();
    std::list<dl::detect::result_t> &result = m_postprocessor->get_result(img.width, img.height);
    DL_LOG_INFER_LATENCY_END_PRINT("detect", "post");
    return result;
}

dl::detect::Detect &LTDETRv2::set_nms_thr(float /*nms_thr*/, int /*idx*/)
{
    return *this;
}

} // namespace ltdetrv2

LTDETRv2Detect::LTDETRv2Detect(model_type_t model_type, bool lazy_load) : m_model_type(model_type)
{
    m_score_thr[0] = ltdetrv2::LTDETRv2::default_score_thr;
    m_nms_thr[0] = 0.f;
    if (lazy_load) {
        m_model = nullptr;
    } else {
        load_model();
    }
}

dl::detect::Detect &LTDETRv2Detect::set_nms_thr(float /*nms_thr*/, int /*idx*/)
{
    return *this;
}

void LTDETRv2Detect::load_model()
{
    switch (m_model_type) {
    case model_type_t::LTDETRV2_S_640:
#if CONFIG_FLASH_LTDETRV2_S_640 || CONFIG_LTDETRV2_MODEL_IN_SDCARD
        m_model = new ltdetrv2::LTDETRv2("ltdetrv2_s_640.espdl", m_score_thr[0]);
#else
        m_model = nullptr;
        ESP_LOGE("ltdetrv2", "ltdetrv2_s_640 is not selected in menuconfig.");
#endif
        break;
    case model_type_t::LTDETRV2_S_512:
#if CONFIG_FLASH_LTDETRV2_S_512 || CONFIG_LTDETRV2_MODEL_IN_SDCARD
        m_model = new ltdetrv2::LTDETRv2("ltdetrv2_s_512.espdl", m_score_thr[0]);
#else
        m_model = nullptr;
        ESP_LOGE("ltdetrv2", "ltdetrv2_s_512 is not selected in menuconfig.");
#endif
        break;
    }
}
