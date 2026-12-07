import argparse
import json
import pathlib
import re

import pandas as pd

from compare_sparse_baseline import validate_summary

EXAMPLE = pathlib.Path(__file__).resolve().parents[1]
MODEL_NAME = "doanet_int16_no_stft_streaming_mf1536.espdl"


def circular_error(a, b):
    return abs((a - b + 180) % 360 - 180)


def main():
    parser = argparse.ArgumentParser(
        description="Summarize measured sparse-inference accuracy and CPU duty"
    )
    parser.add_argument(
        "--target", choices=["esp32p4", "esp32s31", "esp32s3"], default="esp32p4"
    )
    parser.add_argument("--candidate-prefix", default="cmu_interval")
    parser.add_argument("--baseline-prefix", default="cmu_no_stft_continuous")
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument("--angles", default="0,60")
    parser.add_argument(
        "--intervals", default=",".join(str(value) for value in range(1, 11))
    )
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()
    angles = [int(value) for value in args.angles.split(",")]
    intervals = [int(value) for value in args.intervals.split(",")]
    if any(value < 1 for value in intervals):
        raise ValueError("Inference intervals must be positive")
    output_prefix = args.output_prefix or f"{args.target}_interval_sweep"
    rows = []
    for interval in intervals:
        model_duties = []
        first_output_us = []
        inference_ms = []
        audio_us = 0
        wall_us = 0
        deadline_misses = 0
        errors = []
        baseline_errors = []
        result_count = 0
        for angle in angles:
            prefix = f"{args.candidate_prefix}{interval}_int16"
            candidate_metadata = validate_summary(prefix, angle, interval, args.target)
            baseline_metadata = validate_summary(args.baseline_prefix, angle, 1)
            if candidate_metadata["sha256"] != baseline_metadata["sha256"]:
                raise RuntimeError(
                    f"Candidate and baseline recordings differ at {angle} degrees"
                )
            text = (EXAMPLE / f"serial_{prefix}_angle{angle:03d}.log").read_text(
                errors="replace"
            )
            duty = re.search(
                r"Model duty=([0-9.]+)% of real-time audio; wall duty=[0-9.]+%; end-to-end audio duty=([0-9.]+)%",
                text,
            )
            if not duty:
                raise RuntimeError(f"Missing duty in {prefix} angle {angle}")
            model_duties.append(float(duty[1]))
            first_output_us.append(
                int(re.search(r"First output wall latency: (\d+) us", text)[1])
            )
            timing = re.search(
                r"Chunks=\d+ mean=(\d+) us model_mean=(\d+) us frontend_mean=(\d+) us.*deadline_miss=(\d+)",
                text,
            )
            if not timing:
                raise RuntimeError(
                    f"Missing latency/deadline data in {prefix} angle {angle}"
                )
            inference_ms.append(int(timing[1]) / 1000)
            deadline_misses += int(timing[4])
            results = pd.read_csv(
                EXAMPLE / "output" / f"{prefix}_angle{angle:03d}_doa.csv"
            )
            baseline = pd.read_csv(
                EXAMPLE / "output" / f"{args.baseline_prefix}_angle{angle:03d}_doa.csv"
            )
            expected_chunks = list(range(interval - 1, len(baseline), interval))
            if results.chunk.tolist() != expected_chunks:
                raise RuntimeError(
                    f"Unexpected chunk indices in {prefix} angle {angle}"
                )
            errors.extend(circular_error(value, angle) for value in results.doa_deg)
            selected_baseline = baseline[baseline.chunk.isin(expected_chunks)]
            baseline_errors.extend(
                circular_error(value, angle) for value in selected_baseline.doa_deg
            )
            result_count += len(results)
            pcm_frames, chunk_samples = map(
                int, re.search(r"PCM frames=(\d+) chunk_samples=(\d+)", text).groups()
            )
            audio_us += (
                (pcm_frames // chunk_samples) * chunk_samples / args.sample_rate * 1e6
            )
            wall_us += int(re.search(r"Processed \d+ chunks in (\d+) us", text)[1])
        within_10 = 100 * sum(error <= 10 for error in errors) / len(errors)
        within_20 = 100 * sum(error <= 20 for error in errors) / len(errors)
        baseline_within_10 = (
            100 * sum(error <= 10 for error in baseline_errors) / len(baseline_errors)
        )
        baseline_within_20 = (
            100 * sum(error <= 20 for error in baseline_errors) / len(baseline_errors)
        )
        end_duty = 100 * wall_us / audio_us
        rows.append(
            {
                "infer_interval": interval,
                "update_interval_ms": interval
                * chunk_samples
                / args.sample_rate
                * 1000,
                "results_per_file": result_count // len(angles),
                "model_and_frontend_duty_percent": sum(model_duties)
                / len(model_duties),
                "end_to_end_single_core_audio_duty_percent": end_duty,
                "mean_inference_plus_frontend_ms": sum(inference_ms)
                / len(inference_ms),
                "first_output_wall_mean_ms": sum(first_output_us)
                / len(first_output_us)
                / 1000,
                "within_10deg_percent": within_10,
                "within_20deg_percent": within_20,
                "baseline_same_chunks_within_10deg_percent": baseline_within_10,
                "baseline_same_chunks_within_20deg_percent": baseline_within_20,
                "within_10deg_drop_points": baseline_within_10 - within_10,
                "within_20deg_drop_points": baseline_within_20 - within_20,
                "deadline_misses": deadline_misses,
                "cpu_below_25_percent": end_duty < 25.0,
                "accuracy_drop_at_most_5_points": (
                    baseline_within_10 - within_10 <= 5.0
                    and baseline_within_20 - within_20 <= 5.0
                ),
                "test_angles": ",".join(str(value) for value in angles),
            }
        )
    output = EXAMPLE / "output"
    result = pd.DataFrame(rows)
    result.to_csv(output / f"{output_prefix}.csv", index=False)
    summary = {
        "model": MODEL_NAME,
        "target": args.target,
        "candidate_prefix": args.candidate_prefix,
        "baseline_prefix": args.baseline_prefix,
        "angles": angles,
        "intervals": intervals,
        "results": rows,
    }
    (output / f"{output_prefix}.json").write_text(json.dumps(summary, indent=2))
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
