import argparse
import json
import pathlib
import re

import numpy as np
import pandas as pd

EXAMPLE = pathlib.Path(__file__).resolve().parents[1]
MODEL_NAME = "doanet_int16_no_stft_streaming_mf1536.espdl"


def circular_error(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)


def validate_summary(prefix, angle, interval, target=None):
    path = EXAMPLE / "output" / f"{prefix}_batch_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing run metadata for {prefix}: {path}")
    records = json.loads(path.read_text())
    matches = [record for record in records if record["angle"] == angle]
    if len(matches) != 1:
        raise ValueError(f"Expected one {angle}-degree metadata record for {prefix}")
    metadata = matches[0]
    expected = {
        "sample_rate": 16000,
        "channels": 4,
        "chunk_samples": 1536,
        "compute_samples": 1536,
        "stft_hop": 128,
        "feature_pool": 1,
        "stream_model": MODEL_NAME,
        "output_time_major": 0,
        "rebuild_per_chunk": 0,
        "recreate_per_chunk": 0,
        "infer_interval": interval,
    }
    mismatches = {
        key: {"expected": value, "actual": metadata.get(key)}
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Evaluation contract mismatch for {prefix}: {mismatches}")
    if "feature_input" in metadata and metadata["feature_input"] != 1:
        raise ValueError(f"Expected external STFT features for {prefix}")
    if target is not None and metadata.get("target") != target:
        raise ValueError(
            f"Expected {target}, got {metadata.get('target')} for {prefix}"
        )
    if metadata["full_chunks"] != metadata["audio_chunks"] // interval:
        raise ValueError(
            f"Output count does not match interval {interval} for {prefix}"
        )
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-prefix", required=True)
    parser.add_argument("--baseline-prefix", default="cmu_no_stft_continuous")
    parser.add_argument("--infer-interval", type=int, required=True)
    parser.add_argument(
        "--angles", default=",".join(str(angle) for angle in range(0, 360, 30))
    )
    args = parser.parse_args()
    if args.infer_interval < 1:
        raise ValueError("Inference interval must be positive")
    angles = [int(value) for value in args.angles.split(",")]
    rows = []
    audio_chunks_by_angle = {}
    for angle in angles:
        candidate_metadata = validate_summary(
            args.candidate_prefix, angle, args.infer_interval
        )
        baseline_metadata = validate_summary(args.baseline_prefix, angle, 1)
        if candidate_metadata["sha256"] != baseline_metadata["sha256"]:
            raise ValueError(
                f"Candidate and baseline recordings differ at {angle} degrees"
            )
        candidate = pd.read_csv(
            EXAMPLE / "output" / f"{args.candidate_prefix}_angle{angle:03d}_doa.csv"
        )
        baseline = pd.read_csv(
            EXAMPLE / "output" / f"{args.baseline_prefix}_angle{angle:03d}_doa.csv"
        )
        if baseline.chunk.tolist() != list(range(len(baseline))):
            raise ValueError("Baseline must contain every full-rate chunk")
        expected_chunks = list(
            range(args.infer_interval - 1, len(baseline), args.infer_interval)
        )
        if candidate.chunk.tolist() != expected_chunks:
            raise ValueError(f"Unexpected sparse chunk indices at {angle} degrees")
        audio_chunks_by_angle[angle] = len(baseline)
        baseline = baseline[baseline.chunk.isin(expected_chunks)]
        if len(candidate) != len(baseline):
            raise ValueError(
                f"Candidate and baseline lengths differ at {angle} degrees"
            )
        for candidate_row, baseline_row in zip(
            candidate.itertuples(), baseline.itertuples()
        ):
            if candidate_row.chunk != baseline_row.chunk:
                raise ValueError("Candidate and baseline chunk indices differ")
            rows.append(
                {
                    "angle": angle,
                    "chunk": int(candidate_row.chunk),
                    "candidate_doa_deg": float(candidate_row.doa_deg),
                    "baseline_doa_deg": float(baseline_row.doa_deg),
                    "candidate_error_deg": float(
                        circular_error(candidate_row.doa_deg, angle)
                    ),
                    "baseline_error_deg": float(
                        circular_error(baseline_row.doa_deg, angle)
                    ),
                    "candidate_latency_us": int(candidate_row.latency_us),
                    "baseline_latency_us": int(baseline_row.latency_us),
                }
            )
    result = pd.DataFrame(rows)
    wall_us = 0
    audio_us = 0
    first_output = []
    for angle in angles:
        text = (
            EXAMPLE / f"serial_{args.candidate_prefix}_angle{angle:03d}.log"
        ).read_text(errors="replace")
        match = re.search(r"Processed \d+ chunks in (\d+) us", text)
        if not match:
            raise ValueError(
                f"Missing wall time for {args.candidate_prefix} at {angle} degrees"
            )
        wall_us += int(match[1])
        audio_us += audio_chunks_by_angle[angle] * 1536 / 16000 * 1e6
        first_output.append(
            int(re.search(r"First output wall latency: (\d+) us", text)[1])
        )

    baseline_w10 = 100 * (result.baseline_error_deg <= 10).mean()
    baseline_w20 = 100 * (result.baseline_error_deg <= 20).mean()
    candidate_w10 = 100 * (result.candidate_error_deg <= 10).mean()
    candidate_w20 = 100 * (result.candidate_error_deg <= 20).mean()
    end_duty = 100 * wall_us / audio_us
    summary = {
        "candidate_prefix": args.candidate_prefix,
        "baseline_prefix": args.baseline_prefix,
        "infer_interval_chunks": args.infer_interval,
        "update_interval_ms": args.infer_interval * 96,
        "files": len(angles),
        "results": len(result),
        "candidate_mae_deg": float(result.candidate_error_deg.mean()),
        "baseline_same_chunks_mae_deg": float(result.baseline_error_deg.mean()),
        "candidate_within_10deg_percent": candidate_w10,
        "baseline_same_chunks_within_10deg_percent": baseline_w10,
        "candidate_within_20deg_percent": candidate_w20,
        "baseline_same_chunks_within_20deg_percent": baseline_w20,
        "within_10deg_drop_points": baseline_w10 - candidate_w10,
        "within_20deg_drop_points": baseline_w20 - candidate_w20,
        "mean_inference_latency_ms": float(result.candidate_latency_us.mean() / 1000),
        "end_to_end_audio_duty_percent": end_duty,
        "first_output_wall_mean_ms": float(np.mean(first_output) / 1000),
        "acceptance": {
            "max_accuracy_drop_points": 5.0,
            "max_end_to_end_audio_duty_percent": 25.0,
            "within_10deg_pass": bool(baseline_w10 - candidate_w10 <= 5.0),
            "within_20deg_pass": bool(baseline_w20 - candidate_w20 <= 5.0),
            "end_to_end_audio_duty_pass": bool(end_duty < 25.0),
        },
    }
    summary["acceptance"]["overall_pass"] = all(
        summary["acceptance"][key]
        for key in (
            "within_10deg_pass",
            "within_20deg_pass",
            "end_to_end_audio_duty_pass",
        )
    )
    output = EXAMPLE / "output"
    result.to_csv(
        output / f"{args.candidate_prefix}_baseline_comparison.csv", index=False
    )
    (output / f"{args.candidate_prefix}_baseline_comparison.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
