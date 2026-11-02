# LTDETRv2-S Models

## Model list
[supported]: https://img.shields.io/badge/-supported-green "supported"

| Chip     | LTDETRV2_S_640         | LTDETRV2_S_512         |
|----------|------------------------|------------------------|
| ESP32-P4 | ![alt text][supported]  | ![alt text][supported]  |

## Model Latency

| name              | input(h*w*c)  | L2 cache | preprocess(ms) | model(ms) | postprocess(ms) | mAP50-95 on COCO val2017 |
| ----------------- | ------------- | -------- | -------------- | --------- | --------------- | ------------------------ |
| ltdetrv2_s_640_p4 | 640 * 640 * 3 | 256 KB   | 16.7           | 8577.6    | 2.9             | 0.473                    |
| ltdetrv2_s_640_p4 | 640 * 640 * 3 | 512 KB   | 16.8           | 7929.1    | 2.9             | 0.473                    |
| ltdetrv2_s_512_p4 | 512 * 512 * 3 | 256 KB   | 14.3           | 5316.6    | 2.9             | 0.433                    |
| ltdetrv2_s_512_p4 | 512 * 512 * 3 | 512 KB   | 14.3           | 4878.8    | 2.9             | 0.433                    |

> ESP32-P4: CPU 400 MHz, PSRAM 32 MB at 200 MHz, `CONFIG_COMPILER_OPTIMIZATION_PERF`. L2 cache is the only difference between the two timed rows. mAP does not depend on L2.


## Model Usage

``LTDETRv2Detect`` accepts a ``LTDETRv2Detect::model_type_t`` parameter. It has a default value determined by [default model](#default-model) option in menuconfig.

### How to New `LTDETRv2Detect`

#### Only One Model

```cpp
LTDETRv2Detect *detect = new LTDETRv2Detect();
```

#### Multiple Models

```cpp
// use LTDETRV2_S_640 
LTDETRv2Detect *detect = new LTDETRv2Detect(LTDETRv2Detect::LTDETRV2_S_640);
// use LTDETRV2_S_512 
// LTDETRv2Detect *detect = new LTDETRv2Detect(LTDETRv2Detect::LTDETRV2_S_512);
```
> [!NOTE] 
> If multiple models is flashed or stored in sdcard, in addition to the default model, you can pass an explicit parameter to ``LTDETRv2Detect`` to use one of them.

### How to Detect

```cpp
dl::image::img_t img = {.data=DATA, .width=WIDTH, .height=HEIGHT, .pix_type=PIX_TYPE};
std::list<dl::detect::result_t> &res = detect->run(img);
```

More details, see [`dl::image::img_t`](https://github.com/espressif/esp-dl/blob/master/esp-dl/vision/image/dl_image_define.hpp) and [`dl::detect::result_t`](https://github.com/espressif/esp-dl/blob/master/esp-dl/vision/detect/dl_detect_define.hpp).

# Configurable Options in Menuconfig

See [Kconfig](Kconfig).

`CONFIG_ESP_TASK_WDT_TIMEOUT_S` is 60 in the example (`sdkconfig.defaults.esp32p4`). 

## Model to Flash

- CONFIG_FLASH_LTDETRV2_S_640
- CONFIG_FLASH_LTDETRV2_S_512

Whether to flash the model when model location is set to FLASH rodata or FLASH partition.

## Default Model

- CONFIG_LTDETRV2_S_640
- CONFIG_LTDETRV2_S_512

Default model to use if no parameter is passed to ``LTDETRv2Detect``.

## Model Location

- CONFIG_LTDETRV2_MODEL_IN_FLASH_RODATA
- CONFIG_LTDETRV2_MODEL_IN_FLASH_PARTITION
- CONFIG_LTDETRV2_MODEL_IN_SDCARD

This component supports to [load model](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_load_test_profile_model.html) from three different locations. The menuconfig default is sdcard.

> [!NOTE]
> - `partitions.csv` is for flash rodata and sdcard. `partitions2.csv` is for flash partition and contains a partition named `ltdetrv2`.

## SDCard Directory

- CONFIG_LTDETRV2_MODEL_SDCARD_DIR

When model locates in sdcard, you can change the model directory relative to the sdcard mount point.

The default value of this option is `models/p4`.
When using default value, just copy [models](models) folder to sdcard root directory.

> [!NOTE]
> Do not change the model name when copy the models to sdcard.

## Private operators

These graph nodes are **not** in esp-dl's core `ModuleCreator` table. They
live in `operators/` and are registered by `ltdetrv2::register_private_ops()`
when the model component loads:

| Op type | Role |
|---|---|
| `MSDeformableAttention` | Decoder multi-scale deformable cross-attention |
| `GatedLayerNorm` | Fused D-FINE Gate + LayerNorm |
| `DFineBoxDecode` | Fused per-layer `distance2bbox` |
| `ProposalTopKSelect` | Encoder proposal TopK + gather |

Apps that only `REQUIRES esp-dl` never compile or link these kernels.
Decoding `logits` and `boxes` is `LTDETRPostProcessor` in
`esp-dl/vision/detect/dl_detect_ltdetr_postprocessor`, next to the YOLO and
ESPDet postprocessors.

