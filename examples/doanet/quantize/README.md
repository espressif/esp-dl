# DOAnet quantization and export

This directory exports the released GI-DOAEnet PM checkpoint into the production `doanet_int16_no_stft_streaming_mf1536.espdl` model. The deployment wrapper preserves the original network weights and returns the final 360-bin spatial spectrum. STFT features and microphone positional encoding are supplied externally.

## Environment

- ESP-PPQ 1.3.11 (tested); per-channel P4 quantization requires at least 1.2.10. Newer versions must be revalidated; 1.3.12 failed this graph's mandatory RNN alignment path.
- ESP-DL 3.3.15 or newer; at least 3.3.1 is required.
- PyTorch, ONNX Runtime, NumPy, pandas and soundfile.

Use Python 3 with the dependencies below. `DOANET_GI_ROOT` selects the GI-DOAEnet source tree, `DOANET_CALIBRATION_DATASET` selects the calibration dataset, and `DOANET_CMU_DIR` selects the optional four-channel CMU evaluation directory. CLI options `--checkpoint`, `--dataset` and `--cmu-dir` can override these locations.

Calibration and evaluation use disjoint whole recordings, stratified by scene, SNR and noise type. The first 46 CNN receptive-field frames are excluded only from the documented offline evaluation metric. Hardware DOA results must state their own chunk/window and VAD policy rather than reusing this metric.

## Production export

Run from this directory:

```bash
PY=python3
export DOANET_GI_ROOT=/path/to/GI-DOAEnet
export DOANET_CALIBRATION_DATASET=/path/to/calibration_dataset
export DOANET_CMU_DIR=/path/to/four_channel_cmu
for target in esp32p4 esp32s31 esp32s3; do
  DOANET_STOP_AFTER=no_stft $PY quantize.py \
    --target "$target" --variant ideal --samples 64000 \
    --chunk-samples 1536 --calib-steps 32 --streaming \
    --feature-input --quant-type w16a16
done
```

Each command independently exports `models/doanet/models/<target>/doanet_int16_no_stft_streaming_mf1536.espdl`. Do not copy a P4 binary to another target.

The streaming graph has:

- Feature input `[1, 4, 514, 9]` and MPE input `[1, 4, 128]`.
- Output `[1, 360, 9]` in bin-major order.
- Five CIFE caches (3/3/5/9/17 frames), three SSMB caches (3/5/9 frames), and persistent unidirectional GRU states.
- Causal padding with the zero-valued SSMB Pad nodes removed.
- Mixed INT16 computation with FP32-sensitive operations.

MPE and STFT inputs are fully written before each inference; GRU and convolution histories remain in their modules. `StreamingCache` handles history independently for every leading dimension of its frame axis.

`DOANET_DOA_OFFSET_DEG` is an application calibration setting, not a universal property of the model. Use 0 for raw model-frame azimuth until the physical array is calibrated.

## Numerical validation

The export wrapper is compared with the original PyTorch model before deployment. The verified ONNX Runtime comparison produced a maximum absolute spectrum error below `6e-6` and identical argmax bins on the checked frames. Producing an `.espdl` file alone is not sufficient evidence of valid quantization.

On-device validation must confirm:

1. Feature layout, dtype, exponent and output bin order.
2. Continuous GRU/convolution state and absence of per-chunk resets.
3. Exact output counts and same-chunk baseline errors.
4. Per-chunk latency, end-to-end single-core duty, memory and update-deadline misses.

For the P4 sparse configuration below, use interval 6. S31 and S3 default to interval 10 in both CMake and the runner; interval 6 is retained here as a common comparison configuration. Set `--infer-interval` explicitly when comparing targets at a different update period.

```bash
$PY run_cmu_batch.py --chunk-samples 1536 --infer-interval 6 \
  --compute-samples 1536 \
  --stream-model-name doanet_int16_no_stft_streaming_mf1536.espdl \
  --feature-input 1 --rebuild-per-chunk 0 --recreate-per-chunk 0 \
  --doa-offset-deg 0 --output-time-major 0 \
  --output-prefix cmu_sparse6_int16
$PY compare_sparse_baseline.py --candidate-prefix cmu_sparse6_int16 --infer-interval 6
```

Only actual sparse outputs are scored, using identical chunk indices for the baseline. Full audio duration is used for CPU duty. See `../README.md` for target-specific build commands and `../OPTIMIZATION.md` for rejected experimental configurations.

Set `DOANET_GI_ROOT` to the original GI-DOAEnet source containing `pretrained/GI_DOAEnet_PM.tar`, or pass `--checkpoint` to the export tools. Calibration and CMU evaluation datasets are external inputs selected with `DOANET_CALIBRATION_DATASET` and `DOANET_CMU_DIR`; they are not included in the example. The checked-in synthetic example asset can be regenerated without either dataset.

## Model contract check

Validate all three independently exported binaries before building firmware:

```bash
$PY inspect_model.py --output ../output/final_model_contract.json
```

This checks the EDL2 container, INT16 input/output types and shapes, quantization exponents, the eight `frame_axis=2` streaming caches, and distinct target-binary hashes. It does not replace on-device numerical validation.

## Hardware evaluation

The runner uses per-build-directory SDK configurations, so different targets can be tested concurrently without overwriting one another's chip selection. Select a row from this table; verify the actual chip and serial port before flashing.

| Target | `IDF_EXPORT` | `BUILD_DIR` | Example `PORT` |
|---|---|---|---|
| ESP32-P4 | `${IDF_PATH}/export.sh` | `build_p4` | `/dev/ttyACM0` |
| ESP32-S31 | `${IDF_PATH}/export.sh` | `build_s31` | `/dev/ttyUSB0` |
| ESP32-S3 | `${IDF_PATH}/export.sh` | `build_s3` | `/dev/ttyUSB1` |

First generate the **same-model, full-rate** baseline on P4. The older `cmu_causal_continuous` prefix uses the internal-STFT model and must not be used as the final no-STFT baseline.

```bash
TARGET=esp32p4
IDF_EXPORT=${IDF_PATH}/export.sh
BUILD_DIR=build_p4
PORT=/dev/ttyACM0
PREFIX=cmu_no_stft_continuous
$PY run_cmu_batch.py --target "$TARGET" --idf-export "$IDF_EXPORT" \
  --build-dir "$BUILD_DIR" --port "$PORT" --infer-interval 1 \
  --output-prefix "$PREFIX"
```

Then choose the target to evaluate and set `PREFIX=final_p4`, `final_s31` or `final_s3` accordingly:

```bash
$PY run_cmu_batch.py --target "$TARGET" --idf-export "$IDF_EXPORT" \
  --build-dir "$BUILD_DIR" --port "$PORT" --infer-interval 6 \
  --output-prefix "${PREFIX}_sparse6"
$PY compare_sparse_baseline.py --candidate-prefix "${PREFIX}_sparse6" --infer-interval 6

for interval in $(seq 1 10); do
  $PY run_cmu_batch.py --target "$TARGET" --idf-export "$IDF_EXPORT" \
    --build-dir "$BUILD_DIR" --port "$PORT" --angles 0,60 \
    --infer-interval "$interval" --output-prefix "${PREFIX}_interval${interval}_int16"
done
$PY summarize_interval_sweep.py --target "$TARGET" \
  --candidate-prefix "${PREFIX}_interval" --output-prefix "${PREFIX}_interval_sweep"
```

The comparison uses only actual outputs at identical chunk indices, without VAD or outlier filtering. Its accuracy reference is the same no-STFT model at full rate, not a different algorithm. End-to-end duty is measured wall time divided by complete input-audio duration, including model, FFT, arena/input handling and memory copies. A 25% duty result is specific to the tested sparse interval and is not a claim of full-rate real-time operation.
