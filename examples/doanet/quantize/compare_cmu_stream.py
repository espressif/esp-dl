import argparse
import json
import os
import pathlib

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from gi_doaenet_export import FS, load_models, microphone_positions

EXAMPLE = pathlib.Path(__file__).resolve().parents[1]


def circular_error(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--angles", default=",".join(str(angle) for angle in range(0, 360, 30))
    )
    parser.add_argument("--prefix", default="cmu_causal")
    parser.add_argument("--chunk-samples", type=int, default=1536)
    parser.add_argument("--stft-hop", type=int, default=128)
    parser.add_argument("--checkpoint", type=pathlib.Path)
    parser.add_argument(
        "--source-dir",
        type=pathlib.Path,
        default=os.environ.get("DOANET_CMU_DIR"),
    )
    args = parser.parse_args()
    if not args.source_dir:
        raise ValueError("Provide --source-dir or set DOANET_CMU_DIR")
    if args.stft_hop < 1 or args.chunk_samples % args.stft_hop or 512 % args.stft_hop:
        raise ValueError(
            "chunk-samples and the 512-point FFT must be divisible by stft-hop"
        )
    frame_step = args.chunk_samples // args.stft_hop
    frames_per_chunk = frame_step - (512 // args.stft_hop - 1)
    if frames_per_chunk < 1:
        raise ValueError("chunk-samples must produce at least one STFT frame")

    original, model = load_models(args.checkpoint)
    mpe = original.MPE(torch.from_numpy(microphone_positions("ideal")).unsqueeze(0))[
        0
    ].unsqueeze(0)
    rows = []
    with torch.no_grad():
        for angle in (int(value) for value in args.angles.split(",")):
            wav = args.source_dir / f"cmu_arctic_us_aew_a0001_angle_{angle:03d}deg.wav"
            audio, sample_rate = sf.read(wav, dtype="float32", always_2d=True)
            if sample_rate != FS or audio.shape[1] != 4:
                raise ValueError(wav)
            if len(audio) < 4 * FS:
                audio = np.pad(audio, ((0, 4 * FS - len(audio)), (0, 0)))
            samples = torch.from_numpy(audio[: 4 * FS, :4].T.copy()).unsqueeze(0)
            reference = model(samples, mpe)[0].argmax(dim=0).numpy()
            stream = pd.read_csv(
                EXAMPLE / "output" / f"{args.prefix}_angle{angle:03d}_doa.csv"
            )
            for row in stream.itertuples():
                frame = int(row.chunk) * frame_step + frames_per_chunk - 1
                if frame < 0 or frame >= len(reference):
                    raise IndexError(
                        f"Reference frame {frame} is outside 0..{len(reference) - 1}"
                    )
                reference_bin = int(reference[frame])
                rows.append(
                    {
                        "angle": angle,
                        "chunk": int(row.chunk),
                        "frame": frame,
                        "stream_bin": int(row.model_bin),
                        "reference_bin": reference_bin,
                        "stream_doa_deg": float(row.doa_deg),
                        "reference_error_deg": float(
                            circular_error(reference_bin, row.model_bin)
                        ),
                        "label_error_deg": float(circular_error(row.model_bin, angle)),
                        "latency_us": int(row.latency_us),
                    }
                )

    output = EXAMPLE / "output"
    result = pd.DataFrame(rows)
    csv_path = output / f"{args.prefix}_reference_comparison.csv"
    result.to_csv(csv_path, index=False)
    summary = {
        "frames_per_chunk": frames_per_chunk,
        "frame_step": frame_step,
        "stft_hop": args.stft_hop,
        "chunks": len(result),
        "stream_vs_reference_mae_deg": float(result.reference_error_deg.mean()),
        "stream_vs_reference_exact_percent": float(
            100 * (result.reference_error_deg == 0).mean()
        ),
        "stream_vs_reference_within_1deg_percent": float(
            100 * (result.reference_error_deg <= 1).mean()
        ),
        "stream_vs_reference_within_5deg_percent": float(
            100 * (result.reference_error_deg <= 5).mean()
        ),
        "stream_vs_label_mae_deg": float(result.label_error_deg.mean()),
        "stream_vs_label_within_10deg_percent": float(
            100 * (result.label_error_deg <= 10).mean()
        ),
        "stream_vs_label_within_20deg_percent": float(
            100 * (result.label_error_deg <= 20).mean()
        ),
    }
    (output / f"{args.prefix}_reference_comparison.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
