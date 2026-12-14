import argparse
import hashlib
import json
import pathlib

import numpy as np

EXAMPLE = pathlib.Path(__file__).resolve().parents[1]
FS = 16000


def synthetic_plane_wave(angle_deg, frames, sample_rate=FS):
    time = np.arange(frames, dtype=np.float64) / sample_rate
    modulation_rate = 0.7
    phase = 2 * np.pi * 130 * time + 25 / modulation_rate * (
        1 - np.cos(2 * np.pi * modulation_rate * time)
    )
    source = np.zeros(frames, dtype=np.float64)
    for harmonic in range(1, 31):
        source += np.sin(harmonic * phase + 0.13 * harmonic) / harmonic
    rng = np.random.default_rng(20261214)
    noise = rng.standard_normal(frames)
    source += 0.15 * np.convolve(noise, np.ones(9) / 9, mode="same")
    source *= 0.65 + 0.25 * np.sin(2 * np.pi * 3.1 * time) ** 2

    angle = np.deg2rad(angle_deg)
    direction = np.array([np.cos(angle), np.sin(angle)])
    microphones = 0.05 * np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    audio = np.empty((frames, 4), dtype=np.float64)
    for channel, position in enumerate(microphones):
        delay = np.dot(position, direction) / 343.0
        audio[:, channel] = np.interp(time + delay, time, source, left=0, right=0)
    audio *= 0.75 * 32768 / np.max(np.abs(audio))
    return np.rint(audio).astype(np.int16)


def write_mpe_header(checkpoint, destination):
    import torch

    from gi_doaenet_export import load_models, microphone_positions

    original, _ = load_models(checkpoint)
    mpe = original.MPE(torch.from_numpy(microphone_positions("ideal")).unsqueeze(0))[
        0
    ].numpy()
    values = ", ".join(f"{float(x):.9e}f" for x in mpe.reshape(-1))
    header = (
        "#pragma once\n\n"
        "namespace doanet {\n"
        "constexpr float kIdealMpe[4 * 128] = {\n"
        f"{values}\n"
        "};\n"
        "} // namespace doanet\n"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(header)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", type=pathlib.Path)
    parser.add_argument("--checkpoint", type=pathlib.Path)
    parser.add_argument("--write-mpe", action="store_true")
    parser.add_argument(
        "--mpe-header",
        type=pathlib.Path,
        default=EXAMPLE.parents[1] / "models" / "doanet" / "mpe_ideal.hpp",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=EXAMPLE / "main" / "assets" / "doanet_test_4ch_s16le",
    )
    parser.add_argument("--angle", type=float, default=2.0)
    parser.add_argument("--frames", type=int, default=4 * FS)
    args = parser.parse_args()
    if args.frames < 1:
        raise ValueError("frames must be positive")

    if args.wav:
        import soundfile as sf

        audio, sample_rate = sf.read(args.wav, dtype="int16", always_2d=True)
        if sample_rate != FS or audio.shape[1] != 4:
            raise ValueError("Expected four-channel 16 kHz PCM")
        if len(audio) < args.frames:
            audio = np.pad(audio, ((0, args.frames - len(audio)), (0, 0)))
        audio = audio[: args.frames]
        source = str(args.wav)
    else:
        audio = synthetic_plane_wave(args.angle, args.frames)
        source = "synthetic_plane_wave"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    audio.tofile(args.output)
    if args.write_mpe:
        write_mpe_header(args.checkpoint, args.mpe_header)
    metadata = {
        "source": source,
        "angle_deg": args.angle,
        "sample_rate": FS,
        "channels": 4,
        "frames": len(audio),
        "layout": "interleaved s16le",
        "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "asset": str(args.output),
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
