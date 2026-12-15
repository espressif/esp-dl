import argparse
import csv
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import time

import serial

EXAMPLE = pathlib.Path(__file__).resolve().parents[1]
CHUNK_PATTERN = re.compile(
    r"chunk=(\d+) t=([0-9.]+) s model_bin=(\d+) doa=([0-9.]+) deg "
    r"peak=([0-9.]+) latency=(\d+) us(?: time_bin=(\d+))?(?: frontend=(\d+) us)?"
)


def build_and_capture(wav, angle, args):
    import soundfile as sf

    asset_name = f"{args.output_prefix}_angle{angle:03d}_s16le"
    audio, sr = sf.read(wav, dtype="int16", always_2d=True)
    if sr != 16000 or audio.shape[1] != 4:
        raise ValueError(f"Unsupported format: {wav}")
    asset = EXAMPLE / "main" / "assets" / asset_name
    asset.parent.mkdir(exist_ok=True)
    audio.tofile(asset)
    metadata = {
        "source": str(wav),
        "angle": angle,
        "sample_rate": sr,
        "channels": 4,
        "frames": len(audio),
        "duration_s": len(audio) / sr,
        "chunk_samples": args.chunk_samples,
        "stft_hop": args.stft_hop,
        "feature_pool": args.feature_pool,
        "infer_interval": args.infer_interval,
        "audio_chunks": len(audio) // args.chunk_samples,
        "full_chunks": len(audio) // args.chunk_samples // args.infer_interval,
        "tail_samples": len(audio) % args.chunk_samples,
        "sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
        "stream_model": args.stream_model_name,
        "target": args.target,
        "build_dir": args.build_dir,
        "port": args.port,
        "compute_samples": args.compute_samples,
        "feature_input": args.feature_input,
        "doa_offset_deg": args.doa_offset_deg,
        "output_time_major": args.output_time_major,
        "rebuild_per_chunk": args.rebuild_per_chunk,
        "recreate_per_chunk": args.recreate_per_chunk,
    }
    asset.with_suffix(".json").write_text(json.dumps(metadata, indent=2))

    config = (
        f"-DDOANET_CHUNK_SAMPLES={args.chunk_samples} -DDOANET_COMPUTE_SAMPLES={args.compute_samples} "
        f"-DDOANET_STREAM_MODEL_NAME={args.stream_model_name} "
        f"-DDOANET_OFFLINE_MODEL_NAME={args.stream_model_name} "
        f"-DDOANET_PCM_ASSET={asset_name} "
        f"-DDOANET_QUIET={0 if args.profile else 1} -DDOANET_PRINT_ALL_CHUNKS=1 "
        f"-DDOANET_RUN_OFFLINE_TEST=0 -DDOANET_OFFLINE_EVAL=0 "
        f"-DDOANET_OUTPUT_TIME_MAJOR={args.output_time_major} "
        f"-DDOANET_DOA_OFFSET_DEG={args.doa_offset_deg}f "
        f"-DDOANET_REBUILD_PER_CHUNK={args.rebuild_per_chunk} "
        f"-DDOANET_RECREATE_PER_CHUNK={args.recreate_per_chunk} "
        f"-DDOANET_FEATURE_INPUT={args.feature_input} "
        f"-DDOANET_STFT_HOP={args.stft_hop} "
        f"-DDOANET_FEATURE_POOL={args.feature_pool} "
        f"-DDOANET_INFER_INTERVAL={args.infer_interval}"
    )
    sdkconfig = (EXAMPLE / args.build_dir / "sdkconfig").resolve()
    idf = f"idf.py -B {args.build_dir}"
    cache = EXAMPLE / args.build_dir / "CMakeCache.txt"
    cached_target = None
    if cache.exists():
        match = re.search(r"^IDF_TARGET:STRING=(\w+)$", cache.read_text(), re.MULTILINE)
        cached_target = match[1] if match else None
    target_command = ""
    if args.target and cached_target != args.target:
        target_command = (
            f"{idf} -DSDKCONFIG={sdkconfig} set-target {args.target} > "
            f"set_target_{args.output_prefix}_angle{angle:03d}.log 2>&1 && "
        )
    command = (
        f"source {args.idf_export} >/dev/null 2>&1 && {target_command}"
        f"{idf} reconfigure -DSDKCONFIG={sdkconfig} {config} > reconfigure_{args.output_prefix}_angle{angle:03d}.log 2>&1 && "
        f"{idf} build -DSDKCONFIG={sdkconfig} flash -p {args.port} -b {args.flash_baud} > "
        f"flash_{args.output_prefix}_angle{angle:03d}.log 2>&1"
    )
    subprocess.run(command, cwd=EXAMPLE, shell=True, check=True, executable="/bin/bash")

    log_path = EXAMPLE / f"serial_{args.output_prefix}_angle{angle:03d}.log"
    with serial.Serial(args.port, 115200, timeout=1) as port:
        start = time.time()
        with log_path.open("wb") as log:
            marker = b"PSRAM free heap"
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
    rows = []
    for match in CHUNK_PATTERN.finditer(text):
        rows.append(
            {
                "chunk": int(match[1]),
                "time_s": float(match[2]),
                "model_bin": int(match[3]),
                "doa_deg": float(match[4]),
                "peak": float(match[5]),
                "latency_us": int(match[6]),
                "time_major_bin": int(match[7]) if match[7] is not None else None,
                "frontend_latency_us": int(match[8]) if match[8] is not None else None,
            }
        )
    if len(rows) != metadata["full_chunks"]:
        raise RuntimeError(
            f"{wav.name}: expected {metadata['full_chunks']} chunks, got {len(rows)}"
        )
    return rows, metadata, text


def circular_error(a, b):
    return abs((a - b + 180) % 360 - 180)


def circular_mean(values):
    angle = math.atan2(
        sum(math.sin(math.radians(value)) for value in values),
        sum(math.cos(math.radians(value)) for value in values),
    )
    return math.degrees(angle) % 360


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--angles", default=",".join(str(angle) for angle in range(0, 360, 30))
    )
    parser.add_argument("--output-prefix", default="cmu_mixed")
    parser.add_argument("--chunk-samples", type=int, default=1536)
    parser.add_argument("--infer-interval", type=int, default=None)
    parser.add_argument("--stft-hop", type=int, default=128)
    parser.add_argument("--feature-pool", type=int, default=1)
    parser.add_argument("--compute-samples", type=int, default=1536)
    parser.add_argument(
        "--stream-model-name", default="doanet_int16_no_stft_streaming_mf1536.espdl"
    )
    parser.add_argument("--output-time-major", type=int, choices=[0, 1], default=0)
    parser.add_argument("--doa-offset-deg", type=float, default=0.0)
    parser.add_argument("--rebuild-per-chunk", type=int, choices=[0, 1], default=0)
    parser.add_argument("--recreate-per-chunk", type=int, choices=[0, 1], default=0)
    parser.add_argument("--feature-input", type=int, choices=[0, 1], default=1)
    parser.add_argument("--profile", type=int, choices=[0, 1], default=0)
    parser.add_argument(
        "--target", choices=["esp32p4", "esp32s31", "esp32s3"], default="esp32p4"
    )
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
    parser.add_argument("--flash-baud", type=int, default=921600)
    args = parser.parse_args()
    if not args.source_dir:
        raise ValueError("Provide --source-dir or set DOANET_CMU_DIR")
    if not args.idf_export:
        raise ValueError("Provide --idf-export or set IDF_PATH")
    if args.infer_interval is None:
        args.infer_interval = 10 if args.target in {"esp32s31", "esp32s3"} else 6
    if args.infer_interval < 1:
        raise ValueError("infer-interval must be positive")
    output = EXAMPLE / "output"
    output.mkdir(exist_ok=True)
    summaries = []

    for angle in (int(value) for value in args.angles.split(",")):
        wav = args.source_dir / f"cmu_arctic_us_aew_a0001_angle_{angle:03d}deg.wav"
        if not wav.exists():
            raise FileNotFoundError(wav)
        print(f"=== angle {angle:03d} ===", flush=True)
        rows, metadata, text = build_and_capture(wav, angle, args)
        csv_path = output / f"{args.output_prefix}_angle{angle:03d}_doa.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        latencies = [row["latency_us"] for row in rows]
        errors = [circular_error(row["doa_deg"], angle) for row in rows]
        first = re.search(r"First output wall latency: (\d+) us", text)
        duty = re.search(r"Model duty=([0-9.]+)%", text)
        misses = re.search(r"deadline_miss=(\d+)", text)
        summaries.append(
            {
                **metadata,
                "first_output_wall_latency_us": int(first[1]),
                "mean_latency_us": sum(latencies) / len(latencies),
                "p95_latency_us": sorted(latencies)[(len(latencies) - 1) * 95 // 100],
                "p99_latency_us": sorted(latencies)[(len(latencies) - 1) * 99 // 100],
                "max_latency_us": max(latencies),
                "model_duty_percent": float(duty[1]),
                "deadline_misses": int(misses[1]),
                "circular_mean_doa_deg": circular_mean(
                    [row["doa_deg"] for row in rows]
                ),
                "circular_mae_deg": sum(errors) / len(errors),
                "within_10deg_percent": 100
                * sum(error <= 10 for error in errors)
                / len(errors),
                "within_20deg_percent": 100
                * sum(error <= 20 for error in errors)
                / len(errors),
                "csv": str(csv_path),
            }
        )
        print(
            f"angle={angle}: chunks={len(rows)}, duty={summaries[-1]['model_duty_percent']:.2f}%, "
            f"MAE={summaries[-1]['circular_mae_deg']:.2f} deg, "
            f"w20={summaries[-1]['within_20deg_percent']:.2f}%",
            flush=True,
        )

    summary_json = output / f"{args.output_prefix}_batch_summary.json"
    summary_csv = output / f"{args.output_prefix}_batch_summary.csv"
    summary_json.write_text(json.dumps(summaries, indent=2))
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    total_chunks = sum(item["full_chunks"] for item in summaries)
    weighted = (
        lambda key: sum(item[key] * item["full_chunks"] for item in summaries)
        / total_chunks
    )
    aggregate = {
        "files": len(summaries),
        "chunks": total_chunks,
        "weighted_mean_latency_us": weighted("mean_latency_us"),
        "weighted_model_duty_percent": weighted("model_duty_percent"),
        "weighted_circular_mae_deg": weighted("circular_mae_deg"),
        "within_10deg_percent": weighted("within_10deg_percent"),
        "within_20deg_percent": weighted("within_20deg_percent"),
        "deadline_misses": sum(item["deadline_misses"] for item in summaries),
    }
    (output / f"{args.output_prefix}_batch_aggregate.json").write_text(
        json.dumps(aggregate, indent=2)
    )
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
