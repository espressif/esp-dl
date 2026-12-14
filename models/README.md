# ESP-DL Model Zoo

| Model Name | Description | Latest Version | Supported Chips | Examples |
| :--- | :--- | :--- | :--- | :--- |
| [**LTDETRv2**](./ltdetrv2/) | LTDETRv2-S object detection (COCO 80 classes; model-private decoder ops) | [![Registry](https://components.espressif.com/components/espressif/ltdetrv2/badge.svg)](https://components.espressif.com/components/espressif/ltdetrv2)  | ESP32-P4 | [Link](../examples/ltdetrv2/) |
| [**DOAnet**](./doanet/) | Four-microphone streaming direction-of-arrival estimation | 0.1.0 | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/doanet/) |
| [**YOLO26**](./yolo26/) | Universal NMS-Free object detection (COCO 80 classes) | [![Registry](https://components.espressif.com/components/espressif/yolo26/badge.svg)](https://components.espressif.com/components/espressif/yolo26) | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/yolo26_detect/) |
| [**COCO Detect**](./coco_detect/) | YOLO11n object detection for 80 COCO categories | [![Registry](https://components.espressif.com/components/espressif/coco_detect/badge.svg)](https://components.espressif.com/components/espressif/coco_detect) | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/yolo11_detect/) |
| [**COCO Pose**](./coco_pose/) | YOLO11n-Pose estimation for human keypoints | [![Registry](https://components.espressif.com/components/espressif/coco_pose/badge.svg)](https://components.espressif.com/components/espressif/coco_pose) | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/yolo11_pose/) |
| [**COCO Seg**](./coco_seg/) | YOLO11n-Seg instance segmentation for 80 COCO categories | [![Registry](https://components.espressif.com/components/espressif/coco_seg/badge.svg)](https://components.espressif.com/components/espressif/coco_seg) | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/yolo11_seg/) |
| [**Human Face Detect**](./human_face_detect/) | High-performance face detection (MSR/MNP/ESPDet) | [![Registry](https://components.espressif.com/components/espressif/human_face_detect/badge.svg)](https://components.espressif.com/components/espressif/human_face_detect) | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/human_face_detect/) |
| [**Human Face Recognition**](./human_face_recognition/) | Face feature extraction and ID matching | [![Registry](https://components.espressif.com/components/espressif/human_face_recognition/badge.svg)](https://components.espressif.com/components/espressif/human_face_recognition) | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/human_face_recognition/) |
| [**Cat Detect**](./cat_detect/) | Lightweight cat detection (espdet-pico) | [![Registry](https://components.espressif.com/components/espressif/cat_detect/badge.svg)](https://components.espressif.com/components/espressif/cat_detect) | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/cat_detect/) |
| [**Dog Detect**](./dog_detect/) | Lightweight dog detection (espdet-pico) | [![Registry](https://components.espressif.com/components/espressif/dog_detect/badge.svg)](https://components.espressif.com/components/espressif/dog_detect) | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/dog_detect/) |
| [**Hand Detect**](./hand_detect/) | Real-time hand detection (espdet-pico) | [![Registry](https://components.espressif.com/components/espressif/hand_detect/badge.svg)](https://components.espressif.com/components/espressif/hand_detect) | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/hand_detect/) |
| [**Hand Gesture**](./hand_gesture_recognition/) | Classification of 8+ hand gestures | [![Registry](https://components.espressif.com/components/espressif/hand_gesture_recognition/badge.svg)](https://components.espressif.com/components/espressif/hand_gesture_recognition) | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/hand_gesture_recognition/) |
| [**Imagenet Cls**](./imagenet_cls/) | MobileNetV2 image classification (1000 classes) | [![Registry](https://components.espressif.com/components/espressif/imagenet_cls/badge.svg)](https://components.espressif.com/components/espressif/imagenet_cls) | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/mobilenetv2_cls/) |
| [**Pedestrian Detect**](./pedestrian_detect/) | Pedestrian detection for surveillance/robotics | [![Registry](https://components.espressif.com/components/espressif/pedestrian_detect/badge.svg)](https://components.espressif.com/components/espressif/pedestrian_detect) | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/pedestrian_detect/) |
| [**Speaker Verification**](./speaker_verification/) | Voiceprint recognition and verification | [![Registry](https://components.espressif.com/components/espressif/speaker_verification/badge.svg)](https://components.espressif.com/components/espressif/speaker_verification) | ESP32-S31, ESP32-P4 | [Link](../examples/speaker_verification/) |
| [**Motion Detect**](./motion_detect/) | Frame-to-frame motion change detection | [![Registry](https://components.espressif.com/components/espressif/motion_detect/badge.svg)](https://components.espressif.com/components/espressif/motion_detect) | All ESP32 Series | [Link](../examples/motion_detect/) |
| [**Color Detect**](./color_detect/) | Color-based object tracking (OpenCV-mobile) | [![Registry](https://components.espressif.com/components/espressif/color_detect/badge.svg)](https://components.espressif.com/components/espressif/color_detect) | All ESP32 Series | [Link](../examples/color_detect/) |
| [**ReID**](./person_reid/) | Person ReID | [![Registry](https://components.espressif.com/components/espressif/person_reid/badge.svg)](https://components.espressif.com/components/espressif/person_reid) | ESP32-S3, ESP32-S31, ESP32-P4 | [Link](../examples/person_reid/) |
| [**OCR**](./pp_ocr_v6/) | PP_OCR_V6 tiny | [![Registry](https://components.espressif.com/components/espressif/pp_ocr_v6/badge.svg)](https://components.espressif.com/components/espressif/pp_ocr_v6) |  ESP32-P4 | [Link](../examples/pp_ocr_v6/) |

## Visual Showcase

<table align="center">
  <tr>
    <td align="center"><img src="../examples/cat_detect/img/cat_224_224_int8_p4.jpg" width="200px"><br>Cat Detection</td>
    <td align="center"><img src="../examples/hand_gesture_recognition/gestures.png" width="200px"><br>Hand Gesture</td>
    <td align="center"><img src="../examples/hand_detect/img/hand_224_224_int8_p4.jpg" width="200px"><br>Hand Detection</td>
  </tr>
  <tr>
    <td align="center"><img src="../examples/dog_detect/img/dog_224_224_int8_p4.jpg" width="200px"><br>Dog Detection</td>
    <td align="center"><img src="../examples/yolo11_detect/img/bus_int8.jpg" width="200px"><br>COCO Detection</td>
    <td align="center"><img src="../examples/pp_ocr_v6/img/pp_ocr_v6_res_dual.jpg" width="200px"><br>OCR</td>
  </tr>
</table>

## How to Use Models

All models in this directory are structured as ESP-IDF components. To use them in your project:

1.  **Add as Dependency**: Add the model component to your `main/idf_component.yml` or project root.
2.  **Configuration**: Use `idf.py menuconfig` to select the model location (Flash/PSRAM/SDCard) and default sub-models.
3.  **Loading**:
    ```cpp
    #include "cat_detect.hpp"
    CatDetect *detect = new CatDetect();
    auto results = detect->run(img);
    ```

For detailed metrics and latency, please refer to the `README.md` within each model's directory.
