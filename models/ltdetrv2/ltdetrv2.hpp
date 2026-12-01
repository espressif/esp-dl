#pragma once
#include "dl_detect_base.hpp"
#include "dl_detect_ltdetr_postprocessor.hpp"
#include "sdkconfig.h"

namespace ltdetrv2 {
class LTDETRv2 : public dl::detect::DetectImpl {
public:
    static constexpr float default_score_thr = 0.4f;
    LTDETRv2(const char *model_name, float score_thr);
    std::list<dl::detect::result_t> &run(const dl::image::img_t &img) override;
    // Single-image decode has no NMS. The Detect interface still exposes this.
    dl::detect::Detect &set_nms_thr(float nms_thr, int idx = 0) override;
};
} // namespace ltdetrv2

class LTDETRv2Detect : public dl::detect::DetectWrapper {
public:
    typedef enum {
        LTDETRV2_S_640 = 0,
        LTDETRV2_S_512 = 1,
    } model_type_t;
    LTDETRv2Detect(model_type_t model_type = static_cast<model_type_t>(CONFIG_DEFAULT_LTDETRV2_MODEL),
                   bool lazy_load = true);
    dl::detect::Detect &set_nms_thr(float nms_thr, int idx = 0) override;

private:
    void load_model() override;

    model_type_t m_model_type;
};
