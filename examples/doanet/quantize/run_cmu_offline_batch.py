import argparse
import csv
import hashlib
import json
import os
import pathlib
import re
import subprocess
import time

import serial

EXAMPLE = pathlib.Path(__file__).resolve().parents[1]
FRAME_PATTERN = re.compile(r"frame=(49[3-6]) time_peak=(\d+) bin_peak=(\d+)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--angles", default=",".join(str(angle) for angle in range(0, 360, 30))
    )
    parser.add_argument("--output-prefix", default="cmu_offline4s")
    parser.add_argument("--model", default="doanet_int16_no_stft_offline.espdl")
    parser.add_argument(
        "--source-dir",
        type=pathlib.Path,
        default=os.environ.get("DOANET_CMU_DIR"),
    )
    parser.add_argument(
        "--idf-export",
        default=(
            pathlib.Path(os.environ["IDF_PATH"]) / "export.sh"
            if os.environ.get("IDF_PATH")
            else None
        ),
    )
    parser.add_argument("--build-dir", default="build_p4")
    parser.add_argument("--port", default="/dev/ttyACM0")
    args = parser.parse_args()
    if not args.source_dir:
        raise ValueError("Provide --source-dir or set DOANET_CMU_DIR")
    if not args.idf_export:
        raise ValueError("Provide --idf-export or set IDF_PATH")
    import soundfile as sf

    summaries = []
    for angle in (int(value) for value in args.angles.split(",")):
        wav = args.source_dir / f"cmu_arctic_us_aew_a0001_angle_{angle:03d}deg.wav"
        audio, sample_rate = sf.read(wav, dtype="int16", always_2d=True)
        if sample_rate != 16000 or audio.shape[1] != 4:
            raise ValueError(wav)
        import numpy as np

        if len(audio) < 64000:
            audio = np.pad(audio, ((0, 64000 - len(audio)), (0, 0)))
        audio = audio[:64000]
        asset_name = f"{args.output_prefix}_angle{angle:03d}_s16le"
        asset = EXAMPLE / "main" / "assets" / asset_name
        asset.parent.mkdir(parents=True, exist_ok=True)
        audio.tofile(asset)
        config = (
            f"-DDOANET_STREAM_MODEL_NAME={args.model} "
            f"-DDOANET_OFFLINE_MODEL_NAME={args.model} "
            "-DDOANET_RUN_OFFLINE_TEST=0 -DDOANET_OFFLINE_EVAL=1 "
            "-DDOANET_CHUNK_SAMPLES=3072 -DDOANET_COMPUTE_SAMPLES=1536 "
            f"-DDOANET_PCM_ASSET={asset_name} "
            "-DDOANET_QUIET=1 -DDOANET_PRINT_ALL_CHUNKS=0 "
            "-DDOANET_OUTPUT_TIME_MAJOR=0 -DDOANET_DOA_OFFSET_DEG=0.0f "
            "-DDOANET_INPUT_INTERLEAVED=0 "
            "-DDOANET_RUNTIME_MODE=dl::RUNTIME_MODE_SINGLE_CORE"
        )
        idf = f"idf.py -B {args.build_dir}"
        command = (
            f"source {args.idf_export} >/dev/null 2>&1 && "
            f"{idf} reconfigure {config} > reconfigure_{args.output_prefix}_angle{angle:03d}.log 2>&1 && "
            f"{idf} build app-flash -p {args.port} > "
            f"flash_{args.output_prefix}_angle{angle:03d}.log 2>&1"
        )
        print(f"=== angle {angle:03d} ===", flush=True)
        subprocess.run(
            command, cwd=EXAMPLE, shell=True, check=True, executable="/bin/bash"
        )
        log_path = EXAMPLE / f"serial_{args.output_prefix}_angle{angle:03d}.log"
        with serial.Serial(args.port, 115200, timeout=1) as port:
            start = time.time()
            with log_path.open("wb") as log:
                marker = b"frame=496"
                previous_tail = b""
                while time.time() - start < 60:
                    data = port.read(port.in_waiting or 1)
                    if data:
                        log.write(data)
                        log.flush()
                        combined = previous_tail + data
                        if marker in combined:
                            break
                        previous_tail = combined[-(len(marker) - 1) :]
        text = log_path.read_bytes().replace(b"\x00", b"").decode(errors="replace")
        rows = [
            (int(match[1]), int(match[3])) for match in FRAME_PATTERN.finditer(text)
        ]
        if len(rows) != 4:
            raise RuntimeError(f"{wav.name}: expected four final frames, got {rows}")
        errors = [abs((peak - angle + 180) % 360 - 180) for _, peak in rows]
        summaries.append(
            {
                "angle": angle,
                "source": str(wav),
                "sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
                "final_frame_bins": [peak for _, peak in rows],
                "circular_mae_deg": sum(errors) / len(errors),
                "within_10deg_percent": 100
                * sum(error <= 10 for error in errors)
                / len(errors),
                "within_20deg_percent": 100
                * sum(error <= 20 for error in errors)
                / len(errors),
                "serial_log": str(log_path),
            }
        )
        print(
            f"angle={angle}: bins={summaries[-1]['final_frame_bins']} MAE={summaries[-1]['circular_mae_deg']:.2f}",
            flush=True,
        )

    output = EXAMPLE / "output"
    output.mkdir(exist_ok=True)
    (output / f"{args.output_prefix}_summary.json").write_text(
        json.dumps(summaries, indent=2)
    )
    with (output / f"{args.output_prefix}_summary.csv").open("w", newline="") as f:
        fields = [
            "angle",
            "source",
            "sha256",
            "final_frame_bins",
            "circular_mae_deg",
            "within_10deg_percent",
            "within_20deg_percent",
            "serial_log",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    errors = [
        abs((peak - item["angle"] + 180) % 360 - 180)
        for item in summaries
        for peak in item["final_frame_bins"]
    ]
    aggregate = {
        "files": len(summaries),
        "frames": len(errors),
        "circular_mae_deg": sum(errors) / len(errors),
        "within_10deg_percent": 100
        * sum(error <= 10 for error in errors)
        / len(errors),
        "within_20deg_percent": 100
        * sum(error <= 20 for error in errors)
        / len(errors),
    }
    (output / f"{args.output_prefix}_aggregate.json").write_text(
        json.dumps(aggregate, indent=2)
    )
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
