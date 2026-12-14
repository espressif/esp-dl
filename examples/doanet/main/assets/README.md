# DOAnet example audio

`doanet_test_4ch_s16le` is generated entirely by `examples/doanet/quantize/generate_assets.py`; it contains no external recording.

- Source: deterministic synthetic plane wave at 2° in the model's array frame
- Duration: 4 seconds (64000 frames)
- Format: four-channel, 16 kHz, interleaved signed 16-bit little-endian PCM
- Size: 512000 bytes
- SHA-256: `29d04081766cc786f7a0550ed816582af7e866ea346d9d40e4b60413fa6e7484`
- FP32 reference: median 3° over the last 100 frames, with all frames within ±10° of the 2° label

Regenerate the same asset from the repository root:

```bash
python3 examples/doanet/quantize/generate_assets.py
```

The generator uses the same 5 cm, four-microphone geometry as the checked-in `mpe_ideal.hpp`. A custom WAV can be supplied with `--wav`; `--checkpoint` and `--write-mpe` are only needed when regenerating the positional-encoding header.
