# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Shared helpers for esp-dl host C++/Python verification scripts."""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
from typing import Any

HOST_TEST_DIR = pathlib.Path(__file__).resolve().parent
STUB_DIR = HOST_TEST_DIR / "stubs"
REPO_ROOT = HOST_TEST_DIR.parent.parent
ESP_DL_DIR = REPO_ROOT / "esp-dl"

if str(ESP_DL_DIR) not in sys.path:
    sys.path.insert(0, str(ESP_DL_DIR))

from spec import TARGET_GROUPS  # noqa: E402

# One representative chip per physical ISA compile group in spec.TARGET_GROUPS.
STRIP_TARGETS: tuple[str, ...] = tuple(grp[0] for grp in TARGET_GROUPS)
DUAL_CORE_TARGETS: tuple[str, ...] = ("esp32p4", "esp32s3", "esp32")


def target_macros(target: str) -> list[str]:
    if target == "esp32p4":
        return [
            "-DCONFIG_FREERTOS_NUMBER_OF_CORES=2",
            "-DCONFIG_PIE_V2_BOOST=1",
            "-DCONFIG_IDF_TARGET_ESP32P4=1",
        ]
    if target == "esp32s31":
        return [
            "-DCONFIG_FREERTOS_NUMBER_OF_CORES=2",
            "-DCONFIG_PIE_V2_BOOST=1",
            "-DCONFIG_IDF_TARGET_ESP32S31=1",
        ]
    if target == "esp32s3":
        return [
            "-DCONFIG_FREERTOS_NUMBER_OF_CORES=2",
            "-DCONFIG_PIE_V1_BOOST=1",
            "-DCONFIG_IDF_TARGET_ESP32S3=1",
        ]
    if target == "esp32":
        return ["-DCONFIG_FREERTOS_NUMBER_OF_CORES=2", "-DCONFIG_IDF_TARGET_ESP32=1"]
    if target == "esp32s2":
        return ["-DCONFIG_FREERTOS_NUMBER_OF_CORES=1", "-DCONFIG_IDF_TARGET_ESP32S2=1"]
    if target in ("esp32c2", "esp32c3", "esp32c5", "esp32c6"):
        return [
            "-DCONFIG_FREERTOS_NUMBER_OF_CORES=1",
            f"-DCONFIG_IDF_TARGET_{target.upper()}=1",
        ]
    raise ValueError(f"Unsupported host test target: {target}")


def host_cc_env() -> dict[str, str]:
    env = dict(os.environ)
    # Keep host /usr/bin ahead of any cross-toolchain (xtensa/riscv) PATH entries.
    env["PATH"] = f"/usr/bin:/bin:{env.get('PATH', '')}"
    return env


def compile_and_run(
    cpp_path: pathlib.Path,
    exe_path: pathlib.Path,
    target: str,
    include_dirs: list[pathlib.Path],
    label: str,
    extra_flags: list[str] | None = None,
) -> str:
    cmd = [
        "g++",
        "-std=c++17",
        "-O2",
        "-UNDEBUG",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unused-function",
    ]
    if extra_flags:
        cmd += extra_flags
    for inc in include_dirs:
        cmd += ["-I", str(inc)]
    cmd += [*target_macros(target), str(cpp_path), "-o", str(exe_path)]
    subprocess.run(cmd, check=True, env=host_cc_env())
    res = subprocess.run([str(exe_path)], capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stdout)
        sys.stderr.write(res.stderr)
        raise RuntimeError(f"[{target}] {label} failed with rc={res.returncode}")
    return res.stdout.strip()


def run_spec_generate_strip(
    target: str,
    req_yml: pathlib.Path,
    out_dir: pathlib.Path,
) -> None:
    py_env = dict(os.environ)
    py_env["PYTHONPATH"] = str(ESP_DL_DIR)
    gen_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "spec.generate",
            "--target",
            target,
            "--strip",
            "--req",
            str(req_yml),
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        env=py_env,
    )
    if gen_res.returncode != 0:
        sys.stderr.write(gen_res.stdout)
        sys.stderr.write(gen_res.stderr)
        raise RuntimeError(
            f"[{target}] spec.generate failed with rc={gen_res.returncode}"
        )


def extract_cpp_tail(rel_path: str, marker: str) -> str:
    src = (ESP_DL_DIR / rel_path).read_text(encoding="utf-8")
    idx = src.find(marker)
    if idx < 0:
        raise RuntimeError(f"Could not locate marker {marker!r} in {rel_path}")
    return src[idx:]


def parse_inc_symbols(inc_path: pathlib.Path) -> tuple[list[str], list[str]]:
    inc_text = inc_path.read_text(encoding="utf-8")
    rows = [ln for ln in inc_text.splitlines() if ln.strip().startswith("{0x")]
    syms = sorted(set(re.findall(r"\(void \(\*\)\(\)\)\(([^)]+)\)", inc_text)))
    return rows, syms


class CaptureRowMap(dict):
    """dict subclass that records the most recent key looked up via .get()."""

    last_key: int | None = None

    def get(self, k: Any, default: Any = None) -> Any:
        self.last_key = k
        return super().get(k, default)
