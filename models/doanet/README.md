# DOAnet model component

Version: `0.1.0`.

This component owns the DOAnet model binaries, streaming model API and model-private operators. Applications should depend on this component instead of creating `dl::Model` directly.

## Models

The production model is `doanet_int16_no_stft_streaming_mf1536.espdl`, exported independently for each target:

| Target | Model directory |
|---|---|
| ESP32-P4 | `models/esp32p4` |
| ESP32-S31 | `models/esp32s31` |
| ESP32-S3 | `models/esp32s3` |

Inputs are `[1,4,514,9]` INT16 STFT features and `[1,4,128]` INT16 positional encoding for the 5 cm, four-microphone array. Output is `[1,360,9]` INT16 azimuth spectra. The component supplies the FFT frontend and preserves causal GRU/convolution state across calls. Raw PCM must not be passed to the `.espdl` graph directly. The frontend owns a 16-byte-aligned FFT working buffer, so SIMD input alignment does not depend on how `DoaNet` is allocated.

## API

```cpp
#include "doanet.hpp"

doanet::DoaNet model;
if (model.is_ready()) {
    std::optional<doanet::DoaResult> result = model.run(channel_planar_pcm);
    if (result) {
        printf("DOA: %.2f deg\n", result->azimuth_deg);
    }
    model.print_latency_report();
    model.print_profile();
}
```

`run()` accepts 1536 samples per channel per call, stored as `[mic0, mic1, mic2, mic3]` contiguous channel-planar INT16 samples. It returns `std::nullopt` when the model is unavailable or STFT generation fails. `reset()` clears the streaming state when starting a new independent recording. `print_latency_report()` reports percentiles over the most recent 1024 calls, while `total_latency_us()` accumulates every call since the last reset.

## Private operators

`operators/dl_module_channel_aggregation.hpp` implements the optional `ChannelAggregation` graph node. `operators/register.cpp` registers it with `ChannelAggregation::deserialize` after registering the core operators and before model deserialization.

Applications that require only `esp-dl` do not compile or link this model-private operator. It is not part of the core operator registry. The production graph does not require the fused operator, but it is available for compatible DOAnet exports. The supported-target ESP-DL API test build includes `test/test_channel_aggregation.cpp`; other targets do not depend on this component.

`DOANET_EMBED_MODEL` defaults to `ON`. The core test application sets it to `OFF` to avoid embedding a duplicate model package in every operator-test firmware; it builds the private operator registration and the `GiDoaStream` latency-history test sources explicitly. Normal applications keep the default full model component.

`DOANET_OFFLINE_EVAL` and `DOANET_RUN_OFFLINE_TEST` default to `OFF`. Enabling either option selects `doanet_int16_no_stft_offline.espdl` in the target model directory; generate that diagnostic model with `examples/doanet/quantize/quantize.py` first. The default firmware packages only the production streaming model.

See `examples/doanet` for a PCM replay and CPU/memory measurement example, and `examples/doanet/RESULTS.md` for measured accuracy, CPU duty and model memory. The example does not validate a board-specific microphone interface.
