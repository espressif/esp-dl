# DOAnet streaming DOA example

This example deploys `doanet_int16_no_stft_streaming_mf1536.espdl`, a mixed INT16/FP32 DOAnet for four-microphone direction-of-arrival estimation. The model is exported independently for ESP32-P4, ESP32-S31 and ESP32-S3.

## Model and array

The default geometry is a right-handed circular array with 5 cm radius. Microphone 1 is at +X/0°, followed by +Y/90°, -X/180° and -Y/270°, all at z=0.

| Item | Value |
|---|---|
| Feature input | `[1, 4, 514, 9]`, INT16 exponent -11, 257 real and 257 imaginary STFT bins per microphone |
| Positional encoding | `[1, 4, 128]`, INT16 exponent -17, precomputed from the array geometry |
| Output | `[1, 360, 9]`, INT16 exponent -15, 360 azimuth bins per STFT frame |
| PCM chunk | 1536 samples, 96 ms at 16 kHz |
| STFT | 512-point periodic Hann window, hop 128 |
| Network | CIFE, four STDP blocks, SSMB, mixed INT16/FP32 |
| State | Five CIFE caches, three SSMB caches and all unidirectional GRU states |

`no_stft` means the `.espdl` graph does not contain the original STFT convolution. `models/doanet/stft_feature.cpp` computes the same features with the chip FFT implementation. Do not feed raw PCM directly into this model.

The application normally reads the last output frame. `DOANET_DOA_OFFSET_DEG` converts raw model bins to device azimuth and defaults to 0; calibrate it for the physical array rather than reusing an offset from another dataset.

## Sparse and continuous inference

`DOANET_INFER_INTERVAL` selects how many PCM chunks elapse between inferences. It does not change the model file.

- 1: DOA every 96 ms, the full-rate option.
- 6: DOA every 576 ms, the P4 default.
- 10: DOA every 960 ms, the S31/S3 default and their lowest measured CPU setting.

`models/doanet/CMakeLists.txt` selects the target-specific default; an explicit CMake/cache value overrides it. The source fallback in `app_main.cpp` is 6.

Sparse inference is not equivalent to full-rate continuous input. Skipped chunks do not produce DOA or enter the network. GRU and convolution states are not reset between inference calls, but the intermediate audio is absent from the model. Only actual outputs are scored; full audio duration remains the CPU-duty denominator.

## Targets and validation status

| Target | Export/build path | Hardware validation |
|---|---|---|
| ESP32-P4 | `build_p4` | Revision v3.1, 400 MHz, 250 MHz PSRAM; 12 quiet static recordings validated |
| ESP32-S31 | `build_s31` | Revision v0.0, 320 MHz, 200 MHz Octal PSRAM; 12 quiet static recordings validated |
| ESP32-S3 | `build_s3` | Revision v0.1, 240 MHz, 80 MHz Octal PSRAM; 12 quiet static recordings validated |

P4 evidence uses 12 quiet static recordings. At interval 6 there are six outputs per recording (72 total), with 100% ±10°/±20° hits and no accuracy drop against the same-model, same-chunk baseline. End-to-end single-core audio duty is 18.139%, with zero 576 ms deadline misses. Full-rate operation is not real-time; see `RESULTS.md` for the 119.65% baseline duty.

S31 and S3 also have 72/72 hits at ±10°/±20° with zero accuracy drop at interval 6. Their default interval 10 has 26.412% and 36.865% end-to-end duty respectively, so **neither meets the 25% CPU target in the tested interval range 1–10**. See `RESULTS.md` for all interval tables, model memory and validation limitations. These stationary, quiet recordings do not establish moving-source, noisy, multi-speaker or real-microphone accuracy.

## Build and flash

The default four-second synthetic PCM asset is included at `main/assets/doanet_test_4ch_s16le`; its FP32 reference output is centered at 3° for a 2° source. Regenerate it only when changing the example audio:

```bash
python3 examples/doanet/quantize/generate_assets.py
```

Use `--wav /path/to/four_channel.wav --output /path/to/asset` for a custom recording. Regenerating the checked-in MPE header is a separate diagnostic step requiring `--write-mpe --checkpoint /path/to/GI_DOAEnet_PM.tar`; `DOANET_GI_ROOT` selects the GI-DOAEnet source tree.

Use the selected model already present under `models/doanet/models/<target>/`. Regenerate it only when changing weights or quantization; see `quantize/README.md`. The model and model API are versioned independently in [`models/doanet`](../../models/doanet), and this example uses only `doanet::DoaNet` for inference and profiling.

ESP32-P4:

```bash
source ${IDF_PATH}/export.sh
cd esp-dl/examples/doanet
idf.py -B build_p4 set-target esp32p4
idf.py -B build_p4 reconfigure -DDOANET_INFER_INTERVAL=6
idf.py -B build_p4 build flash -p /dev/ttyACM0
```

ESP32-S31:

```bash
source ${IDF_PATH}/export.sh
cd esp-dl/examples/doanet
idf.py -B build_s31 set-target esp32s31
idf.py -B build_s31 reconfigure -DDOANET_INFER_INTERVAL=10
idf.py -B build_s31 build flash -p /dev/ttyUSB0
```

ESP32-S3:

```bash
source ${IDF_PATH}/export.sh
cd esp-dl/examples/doanet
idf.py -B build_s3 set-target esp32s3
idf.py -B build_s3 reconfigure -DDOANET_INFER_INTERVAL=10
idf.py -B build_s3 build flash -p /dev/ttyUSB1
```

Identify the chip and flash size before each flash; USB mappings above are examples, not permanent assignments. The application partition is 14 MiB and configured flash size is 16 MiB. The tested S31 board has 16 MiB Octal PSRAM, and the tested S3 module has 8 MiB Octal PSRAM. For other S3 modules, adjust `CONFIG_SPIRAM_MODE` and the memory settings instead of using the S3 defaults unchanged. The first flash must include the bootloader and partition table, as in `idf.py build flash`, not only `app-flash`.

On the tested P4 toolchain, the ROM stack-fill operation fails while FreeRTOS creates the main task. `sdkconfig.defaults.esp32p4` therefore sets `CONFIG_FREERTOS_CHECK_STACKOVERFLOW_NONE=y` and disables the canary/pointer checks. This does not disable model validation or inference timing. Stack high-water logging is omitted when the canary is disabled; use the model-planner memory report instead. S31 and S3 retain their stack-check configuration.

## Evaluation

`quantize/run_cmu_batch.py` builds, flashes and parses per-chunk DOA, model/frontend latency and end-to-end duty. Set `DOANET_CMU_DIR` to the directory containing the external four-channel CMU recordings, activate ESP-IDF so `IDF_PATH` is set, and select the target/port as described above. For the validated sparse configuration:

```bash
export DOANET_CMU_DIR=/path/to/four_channel_cmu
cd esp-dl/examples/doanet/quantize
PY=python3
$PY run_cmu_batch.py --chunk-samples 1536 --infer-interval 6 \
  --compute-samples 1536 \
  --stream-model-name doanet_int16_no_stft_streaming_mf1536.espdl \
  --feature-input 1 --rebuild-per-chunk 0 --recreate-per-chunk 0 \
  --output-prefix cmu_sparse6_int16
$PY compare_sparse_baseline.py --candidate-prefix cmu_sparse6_int16 --infer-interval 6
```

For other targets, pass `--target`, `--idf-export`, `--build-dir` and `--port`; see `quantize/README.md` for the exact commands. Run `$PY inspect_model.py` to check the three model contracts. Results include per-angle CSVs, serial logs and same-model, same-chunk baseline comparisons. `summarize_interval_sweep.py` reports intervals 1–10 with accuracy, deadline misses and CPU duty.

`PcmStreamSource` replays embedded PCM and does not verify a board-specific I2S/PDM microphone interface. A live source must provide the same channel-planar PCM contract after confirming codec, pins and microphone order.

Generated build directories, logs, output CSVs and custom PCM assets are excluded from git; the default synthetic PCM and production models are tracked. `RESULTS.md` contains measured results and `OPTIMIZATION.md` documents accepted and rejected experiments.
