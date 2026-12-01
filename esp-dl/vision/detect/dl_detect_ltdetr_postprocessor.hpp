#pragma once
#include "dl_detect_postprocessor.hpp"

namespace dl {
namespace detect {

// Decode LTDETRv2 / D-FINE graph outputs:
//   logits [B, Q, C]  (pre-sigmoid class scores)
//   boxes  [B, Q, 4]  (normalized cxcywh)
// Matches lightly_train ObjectDetectionPostprocessor.decode() for one image:
// sigmoid, global top-k, then score threshold. That path does not run NMS.
// NMS is only used by predict_sahi when merging overlapping tiles.
class LTDETRPostProcessor : public DetectPostprocessor {
public:
    LTDETRPostProcessor(Model *model, image::ImagePreprocessor *image_preprocessor, float score_thr, int top_k = 300);
    void postprocess() override;

private:
    static TensorBase *find_output(Model *model, const char *primary, const char *alias);
    static float load_as_float(TensorBase *t, int index);
};

} // namespace detect
} // namespace dl
