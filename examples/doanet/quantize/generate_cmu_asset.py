import argparse
import hashlib
import json
import pathlib

import numpy as np
import soundfile as sf

EXAMPLE = pathlib.Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=pathlib.Path, required=True)
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=EXAMPLE / "main" / "assets" / "cmu_angle000_s16le",
    )
    parser.add_argument("--angle", type=float, default=0.0)
    parser.add_argument("--frames", type=int)
    args = parser.parse_args()

    audio, sample_rate = sf.read(args.source, dtype="int16", always_2d=True)
    if sample_rate != 16000 or audio.shape[1] != 4:
        raise ValueError("Expected four-channel 16 kHz PCM")
    if args.frames is not None:
        if args.frames < 1:
            raise ValueError("frames must be positive")
        if len(audio) < args.frames:
            audio = np.pad(audio, ((0, args.frames - len(audio)), (0, 0)))
        audio = audio[: args.frames]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    audio.tofile(args.output)
    metadata = {
        "source": str(args.source),
        "angle_deg": args.angle,
        "sample_rate": sample_rate,
        "channels": audio.shape[1],
        "frames": len(audio),
        "duration_s": len(audio) / sample_rate,
        "full_192ms_chunks": len(audio) // 3072,
        "tail_samples": len(audio) % 3072,
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "asset_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "asset": str(args.output),
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
