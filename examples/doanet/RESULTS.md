# doanet deployment results

The earlier sections preserve the optimization history and use different models, chunk sizes and evaluation windows. They are not the production acceptance result. The final three-target production results and their same-model baseline are recorded in the last section.

## Model conversion

- Source: `third_party/GI-DOAEnet/pretrained/GI_DOAEnet_PM.tar`
- Quantization: w16a16, esp-ppq 1.3.11, ESP-DL 3.3.15
- FP32 wrapper vs ONNX Runtime on a real four-channel recording: 122/122 argmax bins agree; maximum absolute spectrum error about `5.13e-6`.
- Independent 4-second clip evaluation (32 clips, first 46 frames excluded): FP32 ±20° hit rate 77.31%, INT16 77.36%; MAE about 29.67° for both. This is not the earlier 60-second VAD-filtered score.
- esp-ppq 1.3.12 was also tested, but its mandatory RNN quantization-alignment path failed for this graph. The reproducible configuration therefore remains 1.3.11, which is newer than the required 1.2.10.

## ESP32-P4

- Serial port: `/dev/ttyACM0`, chip revision v3.1, 400 MHz.
- Firmware: `build_p4/doanet.bin` builds and flashes successfully.
- Streaming input: 512 samples per chunk, 32 ms, four channels, 16 kHz.
- 125/125 chunks completed with recurrent/temporal state enabled.
- PCM test label: 2.00°. Reported DOA: 9.59°–10.59° (within ±20° for this clip, not a dataset-level streaming accuracy claim).

### CPU and memory

| Metric | Result |
|---|---:|
| Mean chunk latency | 63.623 ms |
| P95 chunk latency | 63.565 ms |
| P99 chunk latency | 63.598 ms |
| Maximum chunk latency | 76.765 ms |
| 32 ms deadlines missed | 125/125 |
| Model duty relative to real-time audio | 198.82% |
| Model duty relative to wall time | 99.42% |
| ESP-DL internal RAM | 110.88 KiB |
| ESP-DL PSRAM | 4456.16 KiB |
| ESP-DL FLASH | 4558.95 KiB |
| Main task stack high-water mark | 27,488 bytes of 32,768 |
| Internal free heap / minimum | 291,483 / 121,404 bytes |
| PSRAM free heap / minimum | 28,905,768 / 28,883,748 bytes |

The P4 result proves stateful streaming execution, not real-time compliance. The 32 ms budget is exceeded. Main hotspots are GRU, STFT/convolution, MatMul and explicit left-padding memory copies.

### PSRAM maximum-speed retest

PSRAM was increased from 200 MHz to the P4 v3.1 maximum supported setting of 250 MHz. Boot logs confirm `esp_psram: Speed: 250MHz`, 32 MiB, X16 and 18-cycle read latency. `sdkconfig.defaults.esp32p4` now uses `CONFIG_SPIRAM_SPEED_250M=y`.

| Metric | 200 MHz | 250 MHz |
|---|---:|---:|
| Mean chunk latency | 63.623 ms | 61.990 ms |
| P95 chunk latency | 63.565 ms | 61.938 ms |
| P99 chunk latency | 63.598 ms | 61.967 ms |
| Maximum chunk latency | 76.765 ms | 75.178 ms |
| Model duty | 198.82% | 193.72% |
| 32 ms deadlines missed | 125/125 | 125/125 |

The 250 MHz setting reduces mean latency by 1.633 ms (2.57%), but does not achieve real-time operation. Raw log: `serial_p4_psram250.log`.

### Multi-frame streaming optimization

The streaming shape converter now derives STFT frames and attention heads from chunk size instead of hard-coding one frame. Output is read in bin-major order, which is required for multi-frame spectra. 2048 also exposed and fixed a packaging issue where stale models could remain in the selected model directory.

| Configuration | First-output wall latency | Mean chunk latency | Model duty | ESP-DL PSRAM | Outcome |
|---|---:|---:|---:|---:|---|
| 512 samples / 32 ms | Not re-measured | 61.990 ms | 193.72% | 4456.16 KiB | Baseline |
| 1024 samples / 64 ms | 119.889 ms | 105.381 ms | 164.66% | 4502.28 KiB | Meets 160 ms |
| **1536 samples / 96 ms** | **156.803 ms** | **142.175 ms** | **148.10%** | **4554.41 KiB** | **Selected** |
| 2048 samples / 128 ms | 194.983 ms | 179.606 ms | 140.32% | 4606.66 KiB | Rejected: exceeds 160 ms |

The selected 1536 configuration completes 41/41 chunks. Model duty is reduced from 193.72% to 148.10%, but remains above 100%, so it is still not real-time. Output is 24.59°–25.59° against a 2° label; the 22.59°–23.59° error exceeds ±20°, so this is a performance/layout result, not a DOA accuracy pass. Raw logs: `serial_p4_mf1024_final.log`, `serial_p4_mf1536_final.log`, and `serial_p4_mf2048.log`.

### 320 ms multi-frame and quiet-build experiment

The audio chunk buffer is now static storage instead of task-stack storage, and `RUNTIME_MODE_AUTO` is enabled. `DOANET_QUIET` disables per-chunk logs and module profiling while retaining timing and memory summaries.

| Configuration | First-output wall latency | Mean chunk latency | Model duty | ESP-DL PSRAM | Outcome |
|---|---:|---:|---:|---:|---|
| **3072 quiet / 192 ms** | **268.815 ms** | **253.351 ms** | **131.95%** | **4711.03 KiB** | **Selected** |
| 3072 normal / 192 ms | 268.614 ms | 252.240 ms | 131.38% | 4711.03 KiB | Meets 320 ms |
| 4096 quiet / 256 ms | 344.218 ms | 328.112 ms | 128.17% | 4815.41 KiB | Rejected: exceeds 320 ms |

The selected 3072 quiet configuration produces 21 STFT frames per call and completes 20/20 chunks. CPU duty decreases from 148.10% to 131.95%, but remains above 100%, so it is still not real-time. The normal build is only 0.44 percentage points better than quiet; logging is not the main bottleneck and no significant speedup is claimed for quiet mode. DOA error remains above ±20°. Logs: `serial_p4_mf3072_quiet.log`, `serial_p4_mf3072_normal.log`, and `serial_p4_mf4096_quiet.log`.

### Half-data processing experiment

`DOANET_COMPUTE_SAMPLES` was set to 1536 while `DOANET_CHUNK_SAMPLES` remained 3072. The source is read in 192 ms windows, but only the first 96 ms is processed; the remaining 96 ms is skipped. CPU duty still uses the complete 192 ms audio duration as denominator.

| Metric | Full 3072 samples | Half 1536 samples |
|---|---:|---:|
| Mean model latency per 192 ms window | 253.351 ms | 141.642 ms |
| Model duty | 131.95% | **73.77%** |
| 192 ms deadlines missed | 20/20 | **0/20** |
| First-output wall latency | 268.815 ms | 156.664 ms |
| Wall duty | 99.30% | 98.90% |

The half-data configuration satisfies the real-time deadline, but 73.77% is higher than the ideal 66% because GRU, padding and graph scheduling have fixed overhead. DOA error remains above ±20°. Raw log: `serial_p4_half_data.log`.

### CMU angle-000 WAV streaming test

Source: external recording `cmu_arctic_us_aew_a0001_angle_000deg.wav`, SHA-256 `44148dac1a4138ca080c5fc9fa1f0cdcaa1f7698e69b776a1d6160cf5c78ec70`.

The file contains 63,378 frames (3.961125 s), derived from the linker-generated byte-length symbol. Twenty complete 192 ms windows were processed with the first 96 ms of each window. The remaining 1938 tail samples were skipped.

- First-output wall latency: **156.424 ms**
- Mean model latency: **141.702 ms**
- Model duty: **73.80%**
- 192 ms deadline misses: **0/20**

| Chunk | Start (s) | Model bin | DOA (deg) |
|---:|---:|---:|---:|
| 0 | 0.000 | 22 | 24.59 |
| 1 | 0.192 | 23 | 25.59 |
| 2 | 0.384 | 22 | 24.59 |
| 3 | 0.576 | 22 | 24.59 |
| 4 | 0.768 | 23 | 25.59 |
| 5 | 0.960 | 23 | 25.59 |
| 6 | 1.152 | 23 | 25.59 |
| 7 | 1.344 | 23 | 25.59 |
| 8 | 1.536 | 24 | 26.59 |
| 9 | 1.728 | 23 | 25.59 |
| 10 | 1.920 | 23 | 25.59 |
| 11 | 2.112 | 23 | 25.59 |
| 12 | 2.304 | 22 | 24.59 |
| 13 | 2.496 | 24 | 26.59 |
| 14 | 2.688 | 23 | 25.59 |
| 15 | 2.880 | 22 | 24.59 |
| 16 | 3.072 | 23 | 25.59 |
| 17 | 3.264 | 22 | 24.59 |
| 18 | 3.456 | 23 | 25.59 |
| 19 | 3.648 | 22 | 24.59 |

The filename's 0-degree label is not matched; measured DOA is 24.59°–26.59°, so this is not an accuracy pass. Raw log: `serial_p4_cmu_angle000.log`. Per-window results: `output/cmu_angle000_doa.csv` and `output/cmu_angle000_summary.json`.

### CMU directory batch streaming test

All 12 WAV files completed independent build/flash/reset cycles. Each file produced exactly 20 valid windows, giving **240 DOA results**. Tail samples (1926/1938) were excluded.

| Angle label | Mean DOA (deg) | Circular MAE (deg) | Model duty | Deadline misses |
|---:|---:|---:|---:|---:|
| 0 | 25.34 | 25.34 | 73.82% | 0/20 |
| 30 | 25.39 | 4.61 | 73.82% | 0/20 |
| 60 | 25.34 | 34.66 | 73.81% | 0/20 |
| 90 | 25.24 | 64.76 | 73.78% | 0/20 |
| 120 | 25.29 | 94.71 | 73.82% | 0/20 |
| 150 | 25.44 | 124.56 | 73.81% | 0/20 |
| 180 | 25.29 | 154.71 | 73.81% | 0/20 |
| 210 | 25.44 | 175.44 | 73.79% | 0/20 |
| 240 | 25.34 | 145.34 | 73.81% | 0/20 |
| 270 | 25.24 | 115.24 | 73.79% | 0/20 |
| 300 | 25.29 | 85.29 | 73.79% | 0/20 |
| 330 | 25.39 | 55.39 | 73.82% | 0/20 |

Aggregate across all 240 windows:

- Weighted mean model latency: **141.705 ms**
- Weighted model duty: **73.81%**
- Weighted circular MAE: **90.00°**
- Deadline misses: **0/240**

The angle-label mismatch remains large, so these are valid streaming/performance results, not an accuracy pass. Per-file logs are `serial_p4_cmu_angleNNN.log`; per-window CSVs are `output/cmu_angleNNN_doa.csv`; aggregate files are `output/cmu_batch_summary.json`, `output/cmu_batch_summary.csv`, and `output/cmu_batch_aggregate.json`.

## ESP32-S31

- Serial port: `/dev/ttyUSB0`, chip revision v0.0, 300 MHz.
- IDF: independent toolchain with ESP32-S31 support; WiFi submodules were completed before linking.
- Firmware: `build_s31/doanet.bin` builds and flashes successfully.
- 125/125 chunks completed. PCM test output is also 9.59°–10.59°.

| Metric | Result |
|---|---:|
| Mean chunk latency | 98.920 ms |
| P95 chunk latency | 98.953 ms |
| P99 chunk latency | 98.985 ms |
| Maximum chunk latency | 115.000 ms |
| 32 ms deadlines missed | 125/125 |
| Model duty relative to real-time audio | 309.13% |
| Model duty relative to wall time | 99.59% |
| ESP-DL internal RAM | 110.94 KiB |
| ESP-DL PSRAM | 4442.52 KiB |
| ESP-DL FLASH | 4558.95 KiB |
| Main task stack high-water mark | 27,280 bytes of 32,768 |
| Internal free heap / minimum | 281,279 / 79,288 bytes |
| PSRAM free heap / minimum | 12,143,168 / 12,121,148 bytes |

The S31 result also proves stateful streaming execution, not real-time compliance.

## Verification limits

- The default example replays four-channel PCM. It does not claim that a board-specific I2S/PDM microphone input has been verified.
- The strict embedded `model->test()` comparison failed during development; raw `model->test()` must not be cited as a passing result. Streaming behavior is evaluated separately.
- The 128-sample startup path produces zero STFT frames before the first complete window. The delivered 512-sample configuration avoids that startup failure. An 8 ms implementation requires explicit startup scheduling and has not been validated.
- No real-time microphone capture, moving-source accuracy, or multi-source accuracy has been validated.

Serial logs: `serial_p4_final.log` and `serial_s31.log`. Quantization reports: `models/doanet/models/esp32p4/doanet_int16_accuracy.json` and `models/doanet/models/esp32s31/doanet_int16_accuracy.json`.

## CMU diagnosis and corrected offline baseline

The initial CMU batch (240 windows, almost constant 25° output) was not a valid accuracy result. The subsequent diagnosis found independent deployment errors rather than a single azimuth-offset problem:

1. The STFT and CIFE wrappers placed four microphones in the convolution batch dimension. ESP-DL computes only batch 0, so MIC2–MIC4 were zero. Both wrappers now keep batch=1 and place microphones in a spatial dimension.
2. CIFE's four-dimensional BN broadcast was incompatible with the physical NHWC layout. BN is evaluated per microphone in three dimensions, and sensitive Add/channel-aggregation operations use FP32 where required by the exponent mismatch.
3. Half-window input used a 3072-sample channel stride while the model consumed 1536 samples per channel. `PcmStreamSource` now uses the actual compute stride, so MIC2–MIC4 no longer receive MIC1's later samples.
4. The short output tensor has `axis_offset=[3240,9,1]`, which is bin-major. The alternative time-major read was only a coincidental near-0° result and is not used for valid metrics.
5. The full four-second offline model is the reliable baseline. It produced final bins 358°–359° for the 0° file and 60° for the 60° file. A 12-angle offline batch is saved separately as `output/cmu_offline4s_*`.

The native 1536-sample model produced 0°–9° for all 20 windows of the 0° file, but did not pass the 60° file. Therefore no uniform angle offset, temporal outlier filter, or accuracy claim is applied to the short-window model. Its measured mean latency is about 214.8 ms per 192 ms window (111.9% duty, 20/20 deadline misses), so it is also not a real-time configuration. Short-window accuracy remains an open issue; the offline baseline and short-window results are not mixed.

The complete 12-angle offline retest passed. Across the last four frames of each file (48 results total), the circular MAE is **1.67°**, and both ±10° and ±20° hit rates are **100%**. Per-angle bins are: 358, 27, 60, 87, 116–117, 150, 180, 207, 241, 269, 299, 333. This metric covers only the final four frames, not all 497 frames or the short-window streaming path. Files: `output/cmu_offline4s_summary.csv`, `output/cmu_offline4s_summary.json`, and `output/cmu_offline4s_aggregate.json`. The reproducible runner is `quantize/run_cmu_offline_batch.py`.

### Final offline-model CPU measurement

The final validated `doanet_int16_offline_4s.espdl` model was re-flashed and timed on ESP32-P4 at 400 MHz with 250 MHz PSRAM. One complete four-second inference took **13.082558 s**, giving a CPU duty of **327.06%** (`13.082558 / 4.0 × 100%`). Raw log: `serial_p4_offline_cpu.log`. This model is suitable for offline evaluation, not real-time streaming.

### Native 1536-sample streaming repair

Independent short windows initially worked only for the first few chunks because recurrent state and variable-arena contents leaked between calls. Creating a fresh model per chunk restored the 60° result, confirming the cause. The delivered implementation instead uses `DOANET_REBUILD_PER_CHUNK=1`: reset modules, rebuild the variable arena with `Model::build(0)`, rebind input/output tensors and restore MPE before each new window.

With this implementation, all 20 windows of the 60° file produce bins **46°–62°**, within ±20° of the label. Mean latency is **191.413 ms/window**, model duty is **99.69%**, wall duty is **42.49%**, and only the first window misses the 192 ms deadline (1/20). Raw log: `serial_p4_rebuild_each_chunk.log`.

The full 12-angle batch also completed: **240 windows**, circular MAE **3.18°**, ±10° hit rate **97.50%**, and ±20° hit rate **99.17%**. Weighted mean latency is **191.393 ms/window**, with **99.68% model duty** and **12/240 deadline misses** (one first window per file). Mean first-output wall latency is about **468 ms**, so startup exceeds the 192 ms budget even though steady-state inference is just below it. Results: `output/cmu_stream_native_batch_summary.csv`, `output/cmu_stream_native_batch_summary.json`, and `output/cmu_stream_native_batch_aggregate.json`.

### Continuous causal 1536-sample streaming

`doanet_int16_streaming_mf1536.espdl` is now a continuous causal model rather than an independent-window model. Five CIFE caches (3/3/5/9/17 frames), three SSMB caches (3/5/9 frames), and all eight unidirectional GRU hidden states persist across calls. The application runs with `DOANET_REBUILD_PER_CHUNK=0` and `DOANET_RECREATE_PER_CHUNK=0`. Every 96 ms chunk is processed; no alternating half of the audio is skipped.

`StreamingCache` copies history independently for each leading dimension of its frame axis, preventing CIFE microphone histories from being mixed. MPE and STFT inputs are fully rewritten before each inference, while GRU and convolution histories remain in their modules. Continuous inference does not clear the planner arena.

All 12 CMU angles completed exactly 41 chunks each, for **492 results**. Each file has only its recorded 390/402-sample tail excluded. The primary all-chunk result, including startup, is:

| Metric | All 492 chunks | Steady state, first 5 chunks/file excluded |
|---|---:|---:|
| Results | 492 | 432 |
| Circular MAE | **3.52°** | **2.42°** |
| Within ±10° | **97.15%** | **100%** |
| Within ±20° | **98.58%** | **100%** |

The steady-state column excludes 45 STFT frames per file and is supplemental; it does not replace the all-chunk result. Against the complete four-second FP32 model at the same chunk-end frames, the continuous INT16 model has **2.83°** circular MAE and **95.12%** of 492 bins within 5°. Exact bin agreement is 20.33%, and agreement within 1° is 50.61%.

Runtime on ESP32-P4 at 400 MHz with 250 MHz PSRAM:

| Metric | Result |
|---|---:|
| Mean first-output wall latency | **204.712 ms** |
| Mean model latency per 96 ms chunk | **199.349 ms** |
| P95 / maximum model latency | **199.430 / 203.709 ms** |
| Model duty | **207.66%** |
| End-to-end audio duty, including frontend/input overhead | **209.85%** |
| 96 ms deadline misses | **492/492** |
| ESP-DL internal RAM / PSRAM / FLASH | **151.36 / 4596.20 / 4658.33 KiB** |

This verifies continuous causal execution and static-angle accuracy, **not real-time compliance**. The 99.68% duty of the earlier independent-window experiment is not directly comparable: that experiment processed only 96 ms out of each 192 ms window, while this result processes every 96 ms chunk.

Results: `output/cmu_causal_continuous_batch_summary.csv`, `output/cmu_causal_continuous_batch_aggregate.json`, `output/cmu_causal_continuous_reference_comparison.csv`, `output/cmu_causal_continuous_reference_comparison.json`, and `output/cmu_causal_continuous_runtime_summary.json`. Serial logs use `serial_cmu_causal_continuous_angleNNN.log`. The reproducible runners are `quantize/run_cmu_batch.py` and `quantize/compare_cmu_stream.py`.

## Final production validation

The production artifact is `doanet_int16_no_stft_streaming_mf1536.espdl`, independently exported for ESP32-P4, ESP32-S31 and ESP32-S3. `inspect_model.py` verifies the EDL2 containers, `[1,4,514,9]` and `[1,4,128]` INT16 inputs, `[1,360,9]` INT16 output, quantization exponents and eight `frame_axis=2` convolution caches. The three binaries have distinct hashes.

The hardware set contains the 12 quiet, stationary four-channel CMU recordings. Full-rate mode evaluates all 41 chunks per recording. At interval 6, exactly chunks 5, 11, 17, 23, 29 and 35 are evaluated: six outputs per recording, 72 in total. There is no VAD or outlier filtering. Every point is the azimuth of the last of nine output frames. The baseline prefix is `cmu_no_stft_continuous`, using the same external-FFT model and the same audio hashes at identical chunk indices; the older internal-STFT `cmu_causal_continuous` is not accepted as the final baseline.

End-to-end single-core audio duty is measured wall time divided by complete input-audio duration. It includes the model, FFT frontend, input handling and copies. Sparse intervals skip audio rather than producing continuous full-rate DOA. These stationary recordings do not validate moving sources, noise, multiple speakers or a physical microphone interface.

### ESP32-P4

Measured at 400 MHz with 250 MHz PSRAM. The final P4 configuration disables FreeRTOS stack-overflow checks because the ROM stack-fill operation failed before `app_main` on the tested toolchain; inference timing and model validation remain enabled, and no canary-based stack metric is claimed. The full-rate baseline contains 492 outputs: 97.56% within ±10° and 98.98% within ±20°. It is not real-time: model-plus-frontend duty is 119.65%, and all 492 outputs miss the 96 ms deadline. This baseline is retained for accuracy comparison, not selected as the production CPU configuration.

| Interval | Outputs | Candidate MAE | Baseline MAE, same chunks | ±10° hit rate | ±20° hit rate | Accuracy drop | End-to-end duty | 576 ms misses |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 / 576 ms | 72 | 2.431° | 2.417° | 100% | 100% | 0 points | **18.139%** | **0** |

The mean model latency is 111.141 ms, and mean first-output wall latency during fast PCM replay is 127.805 ms. Candidate and same-model baseline hit rates are both 100% at this interval. Machine-readable results are `output/release_p4_sparse6_batch_aggregate.json` and `output/release_p4_sparse6_baseline_comparison.json`.

### ESP32-S3

Measured at 240 MHz with 80 MHz Octal PSRAM on the 8 MiB module. The PSRAM mode must be Octal; the initial Quad-mode configuration failed during boot and is not a valid result.

| Interval | Outputs | Candidate MAE | Baseline MAE, same chunks | ±10° hit rate | ±20° hit rate | Accuracy drop | End-to-end duty | 576 ms misses |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 / 576 ms | 72 | 2.306° | 2.417° | 100% | 100% | 0 points | **54.697%** | **0** |

Mean model latency is 343.542 ms, and mean first-output wall latency is 386.069 ms. Interval 6 does not meet the 25% CPU target; the interval sweep determines the best measured configuration rather than assuming P4 scaling applies here.

### Model-planner memory

These are ESP-DL model-planner reports, not the total firmware image or free-memory requirements of another application.

| Target | Internal RAM | PSRAM | Flash-resident model |
|---|---:|---:|---:|
| ESP32-P4 | 150.02 KiB | 4105.96 KiB | 4133.44 KiB |
| ESP32-S31 | 149.85 KiB | 4083.89 KiB | 4133.64 KiB |
| ESP32-S3 | 139.05 KiB | 4074.59 KiB | 4091.59 KiB |

### ESP32-S31

Measured at 320 MHz with 200 MHz Octal PSRAM on the 16 MiB board. The original 240 MHz configuration was a boot-diagnostic setting, not the final performance configuration. Full bootloader, partition-table and application flashing is required; an app-only update left an incompatible startup image on this board.

| Interval | Outputs | Candidate MAE | Baseline MAE, same chunks | ±10° hit rate | ±20° hit rate | Accuracy drop | End-to-end duty | 576 ms misses |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 / 576 ms | 72 | 2.431° | 2.417° | 100% | 100% | 0 points | **38.944%** | **0** |

Mean model latency is 241.042 ms, and mean first-output wall latency is 273.723 ms. Interval 6 does not meet the 25% CPU target; its interval sweep is reported separately below.

### Build and regression verification

- Clean default firmware builds pass for all three targets on the submission base, including the offline-test defaults.
- `inspect_model.py` passes for the three independently exported production models.
- Model-selection testing confirms no redundant pack for an unchanged model, a mandatory repack after a model-name change, removal of stale selections, and a byte-identical package after restoring the production model.
- The full non-interactive `[api]` Unity run on ESP32-P4 completed **21 tests, 0 failures and 0 ignored**, including StreamingCache axis-2 history, partial-tile transpose and ChannelAggregation tests as well as the existing upstream API tests.

The board accepts firmware flashes and serial output, but a minimal `pyserial` write and both pytest menu drivers failed with a serial write timeout. The full API suite was therefore run with ESP-DL's documented non-interactive `unity_run_tests_by_tag("[api]", false)` entry. Its complete log is `test_apps/esp-dl/serial_api_noninteractive.log`. The delivered `app_main.cpp` retains `unity_run_menu()`, and no interactive test was replaced by an import-only or compile-only check.

### Sparse-interval sweeps on S31 and S3

The following are measured 0°/60° results with the production model and complete input-audio duration as the duty denominator. Candidate and same-model baseline hit rates are identical at every interval; accuracy degradation is zero. These are actual sparse-output metrics without VAD or outlier filtering, not a claim of continuous 96 ms DOA.

ESP32-S31 at 320 MHz:

| Interval | Update | Model+FFT duty | End-to-end duty | ±10° / ±20° hits | Deadline misses |
|---:|---:|---:|---:|---:|---:|
| 1 | 96 ms | 259.955% | 262.118% | 97.56% / 97.56% | 82 |
| 2 | 192 ms | 127.440% | 129.024% | 97.50% / 97.50% | 40 |
| 3 | 288 ms | 80.875% | 82.269% | 100% / 100% | 0 |
| 4 | 384 ms | 62.520% | 63.832% | 100% / 100% | 0 |
| 5 | 480 ms | 49.915% | 51.173% | 100% / 100% | 0 |
| 6 | 576 ms | 37.735% | 38.939% | 100% / 100% | 0 |
| 7 | 672 ms | 31.420% | 32.602% | 100% / 100% | 0 |
| 8 | 768 ms | 31.490% | 32.657% | 100% / 100% | 0 |
| 9 | 864 ms | 25.250% | 26.406% | 100% / 100% | 0 |
| **10** | **960 ms** | **25.255%** | **26.412%** | **100% / 100%** | **0** |

The default S31 interval is 10 because it has the lowest measured end-to-end duty. **No interval from 1 through 10 meets the 25% CPU target on S31.** At interval 10, mean inference plus frontend latency is 248.482 ms and mean first-output wall latency is 276.247 ms. Complete data is `output/final_s31_interval_sweep.json`.

ESP32-S3 at 240 MHz:

| Interval | Update | Model+FFT duty | End-to-end duty | ±10° / ±20° hits | Deadline misses |
|---:|---:|---:|---:|---:|---:|
| 1 | 96 ms | 363.265% | 364.877% | 97.56% / 97.56% | 82 |
| 2 | 192 ms | 177.700% | 178.831% | 97.50% / 97.50% | 40 |
| 3 | 288 ms | 115.750% | 116.726% | 100% / 100% | 26 |
| 4 | 384 ms | 89.170% | 90.085% | 100% / 100% | 0 |
| 5 | 480 ms | 71.445% | 72.318% | 100% / 100% | 0 |
| 6 | 576 ms | 53.860% | 54.692% | 100% / 100% | 0 |
| 7 | 672 ms | 44.985% | 45.797% | 100% / 100% | 0 |
| 8 | 768 ms | 44.945% | 45.742% | 100% / 100% | 0 |
| 9 | 864 ms | 36.160% | 36.942% | 100% / 100% | 0 |
| **10** | **960 ms** | **36.075%** | **36.865%** | **100% / 100%** | **0** |

The default S3 interval is also the lowest measured CPU setting. **No interval from 1 through 10 meets the 25% CPU target on S3.** At interval 10, mean inference plus frontend latency is 354.982 ms and mean first-output wall latency is 387.179 ms. Complete data is `output/final_s3_interval_sweep.json`.

### Final submission smoke results

These results use the final submission code, not only earlier experiment builds. Accuracy drop is relative to the same no-STFT model at full rate and identical chunk indices.

| Target | Validation | Actual outputs | ±10° / ±20° hits | Accuracy drop | End-to-end duty |
|---|---|---:|---:|---:|---:|
| ESP32-P4, interval 6 | All 12 recordings | 72 | 100% / 100% | 0 points | **18.139%** |
| ESP32-S31, interval 10 | 0°/60° smoke | 8 | 100% / 100% | 0 points | **26.265%** |
| ESP32-S3, interval 10 | 0°/60° smoke | 8 | 100% / 100% | 0 points | **36.728%** |

The corresponding result prefixes are `release_p4_sparse6`, `release_s31_sparse10` and `release_s3_sparse10`. S31 and S3 still do not meet the 25% CPU target; the P4 target is met. Small timing differences from the full interval sweeps are normal run-to-run variation.

## MR !382 final regression

### Assets, builds and failure handling

- The checked-in PCM is generated entirely by `synthetic_plane_wave(2.0, 64000)`. Its size and SHA-256 are 512000 bytes and `29d04081766cc786f7a0550ed816582af7e866ea346d9d40e4b60413fa6e7484`; regeneration reproduces those bytes exactly. The original FP32 model has a median 3° output over the last 100 frames, all within ±10° of the 2° label.
- `inspect_model.py` passed for the P4, S31 and S3 production models, including EDL2, shapes, INT16 dtypes, exponents -11/-17/-15, eight StreamingCache nodes and distinct target hashes.
- Default example and ESP-DL core-test builds passed on all three targets. A separate worktree without prior build products also built the final LUT revision. Locally packed `esp-dl` and `doanet` archives were used to extract a clean P4 example; it configured and built with the packaged default PCM and production model.
- Missing PCM, empty PCM and a one-byte PCM asset each produce the intended CMake diagnostic. Invalid frontend configuration returns `nullopt`: the failure-injection run logged `STFT feature generation failed`, `DOA inference failed at chunk 5` and `Processed 0 chunks`, with no DOA result.

### Final default-asset inference

All outputs below are from the final shared-LUT, no-arena-clearing firmware. All are within ±10° of the 2° label, with no inference failure, watchdog reset or crash. The output count is `(64000 / 1536 rounded down) / interval rounded down`.

| Target | Interval | Outputs | Model bins / azimuths (degrees) | Model duty | End-to-end audio duty |
|---|---:|---:|---|---:|---:|
| ESP32-P4 | 6 | 6 | 358, 2, 3, 3, 1, 1 | 17.61% | 18.15% |
| ESP32-S31 | 10 | 4 | 6, 4, 4, 3 | 23.13% | 24.27% |
| ESP32-S3 | 10 | 4 | 6, 4, 4, 3 | 35.76% | 36.53% |

P4, S31 and S3 completed the final core Unity suites with **13/13 `[api]` and 20/20 `[op]` tests passing**, including StreamingCache multi-frame slices, Softmax positive/NaN/boundary handling, ChannelAggregation and partial-tile transpose. The P4 and S31 generated Softmax and Transpose packages are covered separately below.

### Softmax and transpose

- P4: all 12 generated Softmax models passed. The large FP32 case took **1789 µs**, compared with **4211 µs** in the recorded master baseline, a **57.5% reduction**. All 45 generated Transpose models passed; the INT16 tail cases took **17–19 µs**.
- S31: all 12 generated Softmax models passed; the large FP32 case took **2368 µs**. All 45 generated Transpose models passed; the INT16 tail cases took **29–31 µs**.
- The Softmax boundary tests cover positive values, NaN, zero, interpolation in [-16, 0), and the -16/underflow boundary. The per-instance FP32 table allocation and initialization have been removed in favor of the shared attention LUT lookup.

### Arena-removal A/B and script checks

The P4 interval-6 batch used the same 12 audio hashes and chunk indices 5, 11, 17, 23, 29 and 35 as `release_p4_sparse6`. Both runs produced 72 outputs, **2.431° MAE, 100% within ±10°, 100% within ±20° and zero deadline misses**. Seventy primary DOA bins were identical; two differed by 1°. The baseline also predates the shared-LUT change. Holding the LUT fixed and toggling only arena clearing on those two affected angles produced **12/12 identical primary bins, auxiliary bins and peaks**, confirming that arena removal did not cause a numerical regression.

| Metric | Previous baseline | Final implementation |
|---|---:|---:|
| Mean model latency | 111.141 ms | 111.372 ms |
| Mean frontend latency | 4.344 ms | 3.927 ms |
| Mean first-output wall latency | 127.805 ms | 120.748 ms |
| Mean model duty | 17.605% | 17.576% |
| Mean end-to-end audio duty | 18.139% | 18.112% |

The corrected frame alignment was checked against the full four-second FP32 model at all 72 output frames. Stream-versus-reference MAE is **2.458°**, 97.22% of bins are within 5°, and stream-versus-label hit rates remain 100% at ±10° and ±20°. The sparse-index formula, small-sample P95/P99 indices and a serial stop marker split across two reads were also exercised successfully.

### Follow-up review fixes

- Incremental packaging now reads the source model files directly. Replacing the P4 source model produced a byte-identical package to an independent pack of the replacement; restoring it reproduced the original package byte-for-byte. P4, S31 and S3 example builds passed after this change.
- Latency history is bounded to the most recent 1024 calls, with cumulative totals preserved until reset. The S3 device test recorded 5000 samples, checked the retained boundaries and totals, and passed with **13/13 `[api]` and 21/21 `[op]` tests**.
- The final S3 default-asset replay produced azimuths 6°, 4°, 4° and 3°, all within ±10° of the 2° label. `Chunks=4` was reported correctly, with no inference failure, watchdog reset or crash.
