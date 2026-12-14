#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Host CI gate for dual-core split white-box invariants across all operators.

Dynamically discovers ``tools/host_test/split_cases/<base>.cpp`` (with an optional
``tools/host_test/split_cases/<base>.py`` hook providing ``EXTRA_FLAGS``,
``EXTRA_INCLUDE_DIRS``, ``TARGETS``, ``RUN_HALF_EVEN``, ``TITLE``, or ``prepare(tmp)``),
compiles each test against the real ``dl_base_<base>.cpp`` under ASan + UBSan for
esp32p4 (PIE v2), esp32s3 (PIE v1), and esp32 (scalar + HALF_EVEN), and runs it on the host.
"""

from __future__ import annotations

import argparse
import importlib
import pathlib
import sys
import tempfile
from types import ModuleType

HOST_DIR = pathlib.Path(__file__).resolve().parent
SPLIT_CASES_DIR = HOST_DIR / "split_cases"
sys.path.insert(0, str(HOST_DIR))
from common import (  # noqa: E402
    DUAL_CORE_TARGETS,
    ESP_DL_DIR,
    STUB_DIR,
    compile_and_run,
)

DEFAULT_SAN_FLAGS: tuple[str, ...] = (
    "-fsanitize=address,undefined",
    "-fno-omit-frame-pointer",
)


def _discover_cases() -> list[str]:
    cpp_names = sorted(p.stem for p in SPLIT_CASES_DIR.glob("*.cpp"))
    if not cpp_names:
        raise RuntimeError(
            f"No dual-core split test .cpp files found in {SPLIT_CASES_DIR}"
        )
    py_names = {
        p.stem for p in SPLIT_CASES_DIR.glob("*.py") if not p.name.startswith("_")
    }
    orphans = sorted(py_names - set(cpp_names))
    if orphans:
        raise RuntimeError(
            f"Orphan hook module(s) in {SPLIT_CASES_DIR} without matching .cpp: {', '.join(orphans)}"
        )
    return cpp_names


def _write_real_dl_tool_helpers(tmp: pathlib.Path) -> None:
    """Extract the real -ffast-math float helpers from production dl_tool.hpp into tmp."""
    src = (ESP_DL_DIR / "dl/tool/include/dl_tool.hpp").read_text(encoding="utf-8")
    start_marker = "// BEGIN_HOST_TEST_FLOAT_HELPERS"
    end_marker = "// END_HOST_TEST_FLOAT_HELPERS"
    start = src.find(start_marker)
    end = src.find(end_marker, start if start >= 0 else 0)
    if start < 0 or end < 0:
        raise RuntimeError(
            "Could not locate BEGIN/END_HOST_TEST_FLOAT_HELPERS markers in dl_tool.hpp"
        )
    (tmp / "dl_tool_float_helpers.inc").write_text(
        src[start + len(start_marker) : end].strip() + "\n", encoding="utf-8"
    )


def _load_optional_hook(case_name: str) -> ModuleType | None:
    if not (SPLIT_CASES_DIR / f"{case_name}.py").is_file():
        return None
    return importlib.import_module(f"split_cases.{case_name}")


def _run_case(case_name: str, tmp: pathlib.Path) -> None:
    cpp_path = SPLIT_CASES_DIR / f"{case_name}.cpp"
    hook = _load_optional_hook(case_name)
    targets = tuple(getattr(hook, "TARGETS", DUAL_CORE_TARGETS))
    extra_flags = [*DEFAULT_SAN_FLAGS, *getattr(hook, "EXTRA_FLAGS", ())]
    run_half_even = bool(getattr(hook, "RUN_HALF_EVEN", True))
    title = getattr(
        hook,
        "TITLE",
        f"[{case_name}] dual-core split white-box invariants ({' / '.join(targets)})",
    )

    case_tmp = tmp / case_name
    case_tmp.mkdir(parents=True, exist_ok=True)
    prepare_fn = getattr(hook, "prepare", None)
    if prepare_fn is not None:
        if not callable(prepare_fn):
            raise RuntimeError(f"split_cases.{case_name}.prepare must be callable")
        prepare_fn(case_tmp)

    inc_dirs = [
        case_tmp,
        tmp,
        STUB_DIR,
        ESP_DL_DIR / "dl",
        ESP_DL_DIR / "dl/base",
        ESP_DL_DIR / "dl/base/kernel",
        *getattr(hook, "EXTRA_INCLUDE_DIRS", ()),
    ]

    print(f"=== {title} ===")
    for target in targets:
        exe = case_tmp / f"{case_name}_split_{target}"
        out = compile_and_run(
            cpp_path,
            exe,
            target,
            inc_dirs,
            f"{case_name}_split",
            extra_flags=extra_flags,
        )
        print(f"  [{target:8s}] {out}")
        if target == "esp32" and run_half_even:
            # Also exercise C-kernel numeric parity under HALF_EVEN (P4/S31 rounding mode).
            exe_he = case_tmp / f"{case_name}_split_{target}_half_even"
            out_he = compile_and_run(
                cpp_path,
                exe_he,
                target,
                inc_dirs,
                f"{case_name}_split (half-even)",
                extra_flags=[*extra_flags, "-DHOST_TEST_FORCE_HALF_EVEN=1"],
            )
            print(f"  [{target:8s}] (half-even) {out_he}")


def main() -> int:
    cases = _discover_cases()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base",
        nargs="+",
        default=["all"],
        choices=["all", *cases],
        help="Operator base to verify (default: all)",
    )
    args = ap.parse_args()
    selected = cases if "all" in args.base else args.base

    with tempfile.TemporaryDirectory(prefix="espdl_dual_core_split_") as td:
        tmp = pathlib.Path(td)
        _write_real_dl_tool_helpers(tmp)
        for case_name in selected:
            _run_case(case_name, tmp)
    print(f"ALL HOST DUAL-CORE SPLIT INVARIANT CHECKS PASSED ({', '.join(selected)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
