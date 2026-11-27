#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Host CI gate for --strip kernel selection & Python/C++ key parity across all select tables.

Dynamically discovers ``tools/host_test/strip_cases/<name>.py`` for every generated select
table family listed in ``esp-dl/spec/registry.py`` (``ALL_SELECT_TABLES``), runs
``spec/generate.py --strip`` across every physical ISA compile group (``STRIP_TARGETS``),
compiles the real C++ ``<name>_select_kernel`` lookup against the generated
``dl_<name>_select.inc``, and verifies 100% non-null hits and Python/C++ packed-key &
function-pointer parity.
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


def _load_verifier(table_name: str):
    mod_name = f"strip_cases.{table_name}"
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError as exc:
        if exc.name in (mod_name, "strip_cases"):
            raise RuntimeError(
                f"Missing strip-select host verifier module tools/host_test/strip_cases/{table_name}.py "
                f"for select table {table_name!r} (registered in spec.registry.ALL_SELECT_TABLES)"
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
        choices=["all", *registry.ALL_SELECT_TABLES],
        help="Select table family to verify (default: all)",
    )
    args = ap.parse_args()

    # Always verify that every table family in ALL_SELECT_TABLES has a corresponding verifier module.
    verifiers = {
        table_name: _load_verifier(table_name)
        for table_name in registry.ALL_SELECT_TABLES
    }
    selected = list(registry.ALL_SELECT_TABLES) if "all" in args.base else args.base

    with tempfile.TemporaryDirectory(prefix="espdl_strip_select_") as td:
        tmp = pathlib.Path(td)
        for table_name in selected:
            verifiers[table_name](tmp)
    print(f"ALL HOST STRIP SELECT CHECKS PASSED ({', '.join(selected)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
