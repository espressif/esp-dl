#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Host CI gate for dual-core Conv::split_args white-box invariants.

Compiles ``conv_split_test.cpp`` (which includes the real ``Conv::split_args`` from
``esp-dl/dl/base/dl_base_conv.cpp``) for esp32p4 (PIE v2), esp32s3 (PIE v1), and esp32
(scalar/MAC16) and checks thresholds, axis selection, tiling, and clamp safety.
"""

from __future__ import annotations

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DUAL_CORE_TARGETS,
    ESP_DL_DIR,
    HOST_TEST_DIR,
    STUB_DIR,
    compile_and_run,
)

SPLIT_TEST_CPP = HOST_TEST_DIR / "conv_split_test.cpp"


def run_conv_split_invariants(tmp: pathlib.Path) -> None:
    print("=== Conv::split_args white-box invariants (P4 / S3 / ESP32) ===")
    inc_dirs = [
        STUB_DIR,
        ESP_DL_DIR / "dl",
        ESP_DL_DIR / "dl/base",
        ESP_DL_DIR / "dl/base/kernel",
    ]
    for target in DUAL_CORE_TARGETS:
        exe = tmp / f"conv_split_test_{target}"
        out = compile_and_run(
            SPLIT_TEST_CPP,
            exe,
            target,
            inc_dirs,
            "conv_split_test",
            extra_flags=["-fsanitize=address,undefined", "-fno-omit-frame-pointer"],
        )
        print(f"  [{target:8s}] {out}")
        if target == "esp32":
            # Also exercise C-kernel numeric parity under HALF_EVEN (P4/S31 rounding mode).
            exe_he = tmp / f"conv_split_test_{target}_half_even"
            out_he = compile_and_run(
                SPLIT_TEST_CPP,
                exe_he,
                target,
                inc_dirs,
                "conv_split_test (half-even)",
                extra_flags=[
                    "-fsanitize=address,undefined",
                    "-fno-omit-frame-pointer",
                    "-DHOST_TEST_FORCE_HALF_EVEN=1",
                ],
            )
            print(f"  [{target:8s}] (half-even) {out_he}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="espdl_conv_split_") as td:
        run_conv_split_invariants(pathlib.Path(td))
    print("ALL HOST CONV SPLIT INVARIANT CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
