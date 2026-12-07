# DOAnet ESP32-P4 optimization record

## Objective and acceptance

Only DOAnet and its deployment/runtime implementation are optimized. No alternative DOA estimator is evaluated or deployed. The hardware target is continuous streaming over all 12 CMU recordings, 41 complete 1536-sample chunks per recording (492 results), without dropping audio or resetting GRU/causal-convolution state per chunk.

- End-to-end single-core audio duty below 25%.
- All-chunk ±10° hit rate at least 92.1545% (baseline 97.1545% minus 5 points).
- All-chunk ±20° hit rate at least 93.5772% (baseline 98.5772% minus 5 points).
- Per-chunk DOA, serial logs, aggregate metrics and reproducible commands are retained.

The original continuous INT16 baseline has 492 results, circular MAE 3.52°, ±10°/±20° hit rates 97.15%/98.58%, model duty 207.66%, and end-to-end audio duty 209.85%.

## Implemented optimizations

1. **FFT frontend for the original DOAnet STFT.** The model uses the same 512-point periodic Hann window, 257 real and 257 imaginary bins. ESP-DL's high-precision INT16 FFT replaces the generic STFT convolution. Q15 windowing and integer exponent rescaling are used. Model names containing `no_stft` take these features as input.
2. **Causal graph cleanup.** Three zero-valued SSMB Pad operations are removed while preserving their temporal caches.
3. **Partial-tile INT16 transpose.** `dl_tensor_base.cpp` handles non-multiple-of-eight matrices such as 256×9 using complete SIMD tiles plus scalar remainder tiles. This is a general ESP-DL operator fix.
4. **INT8 quantization with existing FP32-sensitive operators.** The mixed-precision path preserves the original network and recurrent state. Full quantization is a separate option, not the accepted default.
5. **FP32 Softmax LUT.** `dl_module_softmax.hpp` uses a 16-unit, 256-step-per-unit exponential table with linear interpolation, replacing repeated `expf` calls while keeping FP32 tensors.
6. **ChannelAggregation fusion.** Five Softmax-to-Concat subgraphs are replaced with the equivalent FP32 `ChannelAggregation` module. The fused output contains weighted sum and sample standard deviation (`unbiased=True`). The implementation and graph rewrite are optional (`--fuse-aggregation`).
7. **Optional hop/pooling experiments.** hop=512 computes three non-overlapping STFT windows per chunk and covers every sample. Optional pooling is retained for reproducibility but did not pass accuracy screening.

Useful implementation paths:

- `examples/doanet/main/stft_feature.cpp`
- `examples/doanet/quantize/quantize.py`
- `esp-dl/dl/module/include/dl_module_channel_aggregation.hpp`
- `esp-dl/dl/module/include/dl_module_softmax.hpp`
- `esp-dl/dl/tensor/src/dl_tensor_base.cpp`
- `examples/doanet/quantize/run_cmu_batch.py`

## Rejected configurations

These are not valid optimization results and must not be cited as successful acceleration.

- **Full INT8 quantization (`fullq`).** It reaches 76.24% end-to-end duty on the 0°/60° smoke set but collapses both angles to approximately 23°. Accuracy is 0% within ±20°. Two exponent-invalid CIFE operations were subsequently kept in FP32, but the resulting model was still inaccurate and was rejected.
- **STFT hop512 plus three-to-one pooling.** FP32 screening over all 492 chunks gives ±10°/±20° hit rates of 72.97%/82.72%. Rejected without board deployment.
- **Pooling after CIFE.** FP32 screening gives 64.43%/76.02%. Rejected.
- **Keeping only 1, 2, or 3 STDP blocks.** The best pruned FP32 variant (three blocks) gives only 24.19%/47.76%. All pruned variants were rejected.
- **hop512 with only eight calibration clips.** It is a debug configuration, not a final model. On 0°/60° it reaches 46.96% end-to-end duty, but its ±10° hit rate (86.59% on those two angles) is below the required threshold. A 32-clip calibration is evaluated separately.

## Valid intermediate results

- FFT frontend, Pad removal and partial-tile SIMD transpose on 0°/60°: 82 chunks, MAE 3.38°, ±10°/±20° hit rates 97.56%/97.56%, model duty 125.53%.
- Mixed INT8 with FP32 Softmax LUT on 0°/60°: the same 82-chunk hit rates as the INT8 pre-LUT model, model duty reduced from 104.09% to 99.28%.
- ChannelAggregation debug model on 0°/60°: 0° MAE 0.15° with 100% within ±20°. Its eight-clip calibration makes it unsuitable as the final model; the 32-clip hop512 export is used for final evaluation.

Final twelve-angle results and the remaining CPU/accuracy trade-off are recorded below after hardware verification completes.

## Reproduction commands

Run from `esp-dl/examples/doanet/quantize` with `/home/shenxiaozheng/anaconda3/envs/esp-ppq/bin/python` as `PY`.

Accuracy-oriented mixed INT8 model:

```bash
DOANET_STOP_AFTER=no_stft $PY quantize.py --target esp32p4 \
  --samples 64000 --chunk-samples 1536 --calib-steps 32 --streaming \
  --feature-input --quant-type w8a8
$PY run_cmu_batch.py --chunk-samples 1536 --compute-samples 1536 \
  --stream-model-name doanet_int8_no_stft_streaming_mf1536.espdl \
  --feature-input 1 --rebuild-per-chunk 0 --recreate-per-chunk 0 \
  --output-prefix cmu_opt_int8
```

hop512 model with ChannelAggregation:

```bash
DOANET_STOP_AFTER=no_stft $PY quantize.py --target esp32p4 \
  --samples 64000 --chunk-samples 1536 --stft-hop 512 --calib-steps 32 \
  --streaming --feature-input --quant-type w8a8 --fuse-aggregation
$PY run_cmu_batch.py --chunk-samples 1536 --stft-hop 512 --compute-samples 1536 \
  --stream-model-name doanet_int8_aggfuse_hop512_no_stft_streaming_mf1536.espdl \
  --feature-input 1 --rebuild-per-chunk 0 --recreate-per-chunk 0 \
  --output-prefix cmu_opt_hop512
```

The P4 is driven through `/dev/ttyACM0` by `run_cmu_batch.py`. Per-angle CSVs and `serial_cmu_opt_*_angleNNN.log` files are generated automatically. `compare_cmu_stream.py` compares the original non-pooled model with the complete four-second FP32 model at identical chunk-end STFT frames. Pooling changes the input distribution, so only filename-label accuracy is used for pooled experiments.

## Twelve-angle mixed INT8 result

`cmu_opt_int8` completed all 12 recordings and 492 chunks with no dropped chunks and no per-chunk reset. Results are saved in `output/cmu_opt_int8_batch_aggregate.json` and `output/cmu_opt_int8_batch_summary.csv`.

| Metric | Result |
|---|---:|
| Circular MAE | 9.23° |
| ±10° hit rate | **89.02% (fails the 92.1545% requirement)** |
| ±20° hit rate | **94.92% (passes the 93.5772% requirement)** |
| Mean model+frontend latency per 96 ms chunk | 91.667 ms |
| Model+frontend duty | 99.85% |
| End-to-end single-core audio duty | **101.08% (fails the 25% requirement)** |
| Mean first-output wall latency | 107.234 ms |

The mixed INT8 model is therefore not accepted as the final solution, even though ±20° remains above its threshold. Its quantization loss is too large for the required ±10° accuracy, and its CPU duty is far above 25%.

## Twelve-angle hop512 result and final audit

`cmu_opt_hop512` used the formal 32-clip calibration and completed all 492 chunks with zero 96 ms deadline misses. Results are saved in `output/cmu_opt_hop512_batch_aggregate.json` and `output/cmu_opt_hop512_runtime_summary.json`.

| Metric | Mixed INT8, hop128 | INT8 + aggregation, hop512 |
|---|---:|---:|
| Circular MAE | 9.23° | 9.07° |
| ±10° hit rate | 89.02% | **81.30%** |
| ±20° hit rate | 94.92% | **95.93%** |
| Model+frontend duty | 99.85% | 46.08% |
| End-to-end single-core audio duty | **101.08%** | **47.31%** |
| Mean first-output wall latency | 107.234 ms | 55.454 ms |
| Accepted | No | No |

hop512 reduces end-to-end duty from 209.85% (INT16 baseline) to 47.31%, a 77.45% reduction. However, it does not reach 25%, and its ±10° accuracy falls far below the allowed 5-point degradation. The FP32 hop512 screening result (95.12% within ±10°) did not transfer to the quantized hardware model, demonstrating that the calibration/quantization and reduced temporal sampling must be evaluated together.

**The requested <25% CPU with at most 5-point accuracy degradation was not achieved.** No tested configuration satisfies both requirements. The goal is blocked by the accuracy/compute trade-off of the current pretrained DOAnet on a single ESP32-P4 core; it is not reported as a successful optimization. Further work would require DOAnet-specific distillation/retraining for a smaller temporal model, a lower DOA update rate, a relaxed CPU target, or a relaxed accuracy constraint. No alternative DOA algorithm was evaluated or deployed.

Machine-readable acceptance results are in `output/cmu_opt_int8_runtime_summary.json` and `output/cmu_opt_hop512_runtime_summary.json`.

## Relaxed DOA update interval: 576 ms

The user subsequently allowed a lower DOA update frequency. `DOANET_INFER_INTERVAL` selects the number of PCM chunks per inference, defaulting to 6 on P4 and 10 on S31/S3 after the final target-specific sweeps. With interval 6, inference runs at chunk indices 5, 11, 17, 23, 29 and 35. Each recording therefore produces 6 results (72 results over all 12 files), not 41 results. Only these actual outputs participate in accuracy statistics; the full audio duration remains the CPU-duty denominator.

The accuracy baseline is evaluated at exactly the same chunk indices by `compare_sparse_baseline.py`. This prevents interval selection from being used as an outlier filter. No model state is reset between inference calls. The historical `cmu_causal_continuous` reference in this section uses the internal-STFT model; final production comparisons use the same-model `cmu_no_stft_continuous` baseline instead.

The 0°/60° smoke comparison contains 12 results. Both ±10° and ±20° hit rates are 100% for the candidate and the same-chunk baseline. End-to-end audio duty is 18.28%, and mean first-output wall latency is 129.396 ms. Full twelve-angle results are evaluated separately below.

### Twelve-angle sparse result: accepted

The interval-6 configuration completed all 12 recordings and produced exactly 6 results per recording (72 total). It meets the relaxed update-rate requirement and the original accuracy/CPU limits:

| Metric | Result |
|---|---:|
| Candidate / same-chunk baseline MAE | **2.431° / 2.417°** |
| Candidate / baseline ±10° hit rate | **100% / 100%** |
| Candidate / baseline ±20° hit rate | **100% / 100%** |
| Accuracy degradation | **0 points** |
| Mean model+frontend latency per inference | 112.065 ms |
| End-to-end single-core audio duty | **18.28%** |
| Mean first-output wall latency during fast PCM replay | 129.399 ms |
| Maximum model+frontend latency | 126.989 ms |
| Misses at the 576 ms update deadline | **0** |

The 72 deadline misses in the older aggregate JSON were computed against the obsolete 96 ms deadline and are not applicable to this sparse mode. `gi_doa_stream.cpp` now scales the deadline by `DOANET_INFER_INTERVAL`. `output/cmu_sparse6_int16_runtime_summary.json` contains the corrected deadline count and acceptance result. `output/cmu_sparse6_int16_baseline_comparison.csv` provides every candidate/baseline pair at identical chunk indices.

This is explicitly a **sparse DOA inference mode**, not a claim of one DOA per 96 ms. Unprocessed chunks do not produce results, while model state is not reset between inference calls. The full recording duration is used for CPU duty, so reducing the number of scored outputs does not understate the measured compute duty.

Reproduce with:

```bash
$PY run_cmu_batch.py --chunk-samples 1536 --infer-interval 6 \
  --compute-samples 1536 \
  --stream-model-name doanet_int16_no_stft_streaming_mf1536.espdl \
  --feature-input 1 --rebuild-per-chunk 0 --recreate-per-chunk 0 \
  --output-prefix cmu_sparse6_int16
$PY compare_sparse_baseline.py --candidate-prefix cmu_sparse6_int16 --infer-interval 6
```

## Inference interval sweep on ESP32-P4

The following are measured averages over the 0° and 60° recordings using `doanet_int16_no_stft_streaming_mf1536.espdl`, not theoretical `1/N` values. End-to-end duty uses the complete recording duration and includes model, FFT frontend and other processing overhead.

| Interval | Update period | Outputs per recording | Model+frontend duty | End-to-end single-core duty |
|---:|---:|---:|---:|---:|
| 1 | 96 ms | 41 | 119.59% | 120.83% |
| 2 | 192 ms | 20 | 58.36% | 59.17% |
| 3 | 288 ms | 13 | 38.06% | 38.73% |
| 4 | 384 ms | 10 | 29.33% | 29.94% |
| 5 | 480 ms | 8 | 23.52% | **24.09%** |
| 6 | 576 ms | 6 | 17.72% | **18.25%** |
| 7 | 672 ms | 5 | 14.84% | **15.35%** |
| 8 | 768 ms | 5 | 14.83% | **15.34%** |
| 9 | 864 ms | 4 | 11.95% | **12.44%** |
| 10 | 960 ms | 4 | 11.90% | **12.39%** |

The end-to-end duty first falls below 25% at interval 5 (480 ms). Intervals 7 and 8 both execute 5 times per recording; intervals 9 and 10 both execute 4 times, so their CPU duties are similar within each pair. Raw logs are `serial_cmu_intervalN_int16_angleNNN.log`; the machine-readable table is `output/cmu_interval_sweep_summary.csv` and `.json`, generated by `summarize_interval_sweep.py`.
