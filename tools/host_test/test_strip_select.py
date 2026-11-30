#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Host CI gate for --strip kernel selection & Python/C++ key parity across all bases.

Dynamically discovers ``tools/host_test/strip_cases/<base>.py`` for every table-driven
base listed in ``esp-dl/spec/registry.py`` (``ALL_BASES``), runs ``spec/generate.py
--strip`` across every physical ISA compile group (``STRIP_TARGETS``), compiles the real C++
``<base>_select_kernel`` lookup against the generated ``dl_<base>_select.inc``, and
verifies 100% non-null hits and Python/C++ packed-key & function-pointer parity.
"""

from __future__ import annotations

import argparse
import importlib
import pathlib
import sys
import tempfile

HOST_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HOST_DIR))
from common import ESP_DL_DIR  # noqa: E402

sys.path.insert(0, str(ESP_DL_DIR))
from spec import registry  # noqa: E402


def _load_verifier(base_name: str):
    mod_name = f"strip_cases.{base_name}"
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError as exc:
        if exc.name in (mod_name, "strip_cases"):
            raise RuntimeError(
                f"Missing strip-select host verifier module tools/host_test/strip_cases/{base_name}.py "
                f"for base {base_name!r} (registered in spec.registry.ALL_BASES)"
            ) from exc
        raise
    verify_fn = getattr(mod, "verify", None)
    if not callable(verify_fn):
        raise RuntimeError(
            f"{mod_name} must define a callable verify(tmp: pathlib.Path) -> None"
        )
    return verify_fn


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base",
        nargs="+",
        default=["all"],
        choices=["all", *registry.ALL_BASES],
        help="Table-driven base(s) to verify (default: all)",
    )
    args = ap.parse_args()

    # Always verify that every base in ALL_BASES has a corresponding verifier module.
    verifiers = {
        base_name: _load_verifier(base_name) for base_name in registry.ALL_BASES
    }
    selected = list(registry.ALL_BASES) if "all" in args.base else args.base

    with tempfile.TemporaryDirectory(prefix="espdl_strip_select_") as td:
        tmp = pathlib.Path(td)
        for base_name in selected:
            verifiers[base_name](tmp)
    print(f"ALL HOST STRIP SELECT CHECKS PASSED ({', '.join(selected)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
