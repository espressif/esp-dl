[supported]: https://img.shields.io/badge/-supported-green "supported"

| Chip     | ESP-IDF v5.5           |
|----------|------------------------|
| ESP32-P4 | ![alt text][supported] |

# LTDETRv2-S Detect Example

Runs a quantized LTDETRv2-S graph on ESP32-P4. Test image is `bus.jpg`, 640×640. The default  model is `LTDETRV2_S_640`, file `ltdetrv2_s_640.espdl`, 640×640. Select `LTDETRV2_S_512` and place `ltdetrv2_s_512.espdl` on the sdcard to run 512×512. With default setting(conf=0.4), the 640 detection result after quantization is shown below:

![](./img/bus_640_ltdetrv2_s.jpg)

## Quick start

Follow the [quick start](https://docs.espressif.com/projects/esp-dl/en/latest/getting_started/readme.html#quick-start) to flash the example, you will see the output in idf monitor:

```text
I (15860) ltdetrv2: [category: 5 (bus), score: 0.945071, x1: 80, y1: 134, x2: 558, y2: 430]
I (15860) ltdetrv2: [category: 0 (person), score: 0.941088, x1: 108, y1: 234, x2: 225, y2: 536]
I (15860) ltdetrv2: [category: 0 (person), score: 0.935494, x1: 476, y1: 234, x2: 560, y2: 520]
I (15860) ltdetrv2: [category: 0 (person), score: 0.934335, x1: 212, y1: 239, x2: 285, y2: 510]
I (15860) ltdetrv2: [category: 0 (person), score: 0.854460, x1: 80, y1: 328, x2: 125, y2: 519]
I (15880) main_task: Returned from app_main()
```

## Configurable Options in Menuconfig

### Component configuration
We provide the models as components, each of them has some configurable options.

### Project configuration

- CONFIG_PARTITION_TABLE_CUSTOM_FILENAME

`partitions.csv` is for `flash_rodata` and sdcard. The default sdkconfig uses this file.

If model location is set to FLASH partition, please set this option to `partitions2.csv`.
