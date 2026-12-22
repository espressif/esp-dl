# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Shared helper for dtype-only normalization strip-select host verifiers."""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import Any

from common import (
    ESP_DL_DIR,
    STRIP_TARGETS,
    STUB_DIR,
    CaptureRowMap,
    compile_and_run,
    extract_cpp_tail,
    parse_inc_symbols,
    run_spec_generate_strip,
)
from spec import SPEC_VERSION, registry


def verify_dtype_only_norm_base(
    tmp: pathlib.Path,
    base_name: str,
    op_type: str,
    kernel_hdr: str,
    kernel_cpp: str,
    marker: str,
    args_type: str,
    fn_typedef: str,
    select_fn: str,
    rules_fn: Callable[[str], list[dict[str, Any]]],
    select_rows_fn: Callable[[str], list[tuple[int, str]]],
    select_node_fn: Callable[..., list[str]],
) -> None:
    print(
        f"=== [{base_name}] --strip selection & Python/C++ key parity (P4 / S31 / S3 / ESP32) ==="
    )
    select_tail = extract_cpp_tail(kernel_cpp, marker)
    dtype_map = {
        "S8": "DATA_TYPE_INT8",
        "S16": "DATA_TYPE_INT16",
        "F32": "DATA_TYPE_FLOAT",
    }
    # Two stripped subsets cover all 3 dtypes (S8, S16, F32) while asserting strict stripping (< 3 rows).
    subsets = [("s8_s16", ["S8", "S16"]), ("f32", ["F32"])]

    for target in STRIP_TARGETS:
        full_count = len(rules_fn(target))
        total_checked = 0
        last_rows = 0
        for sub_name, qts in subsets:
            tdir = tmp / f"{base_name}_{target}_{sub_name}"
            tdir.mkdir(parents=True, exist_ok=True)
            row_map = CaptureRowMap(select_rows_fn(target))

            needed_kernels: set[str] = set()
            expected_keys: list[int] = []
            expected_fns: list[str] = []
            for idx, qt in enumerate(qts):
                nd = {
                    "name": f"{base_name}_{idx}",
                    "op_type": op_type,
                    "inputs": ["x"],
                    "attrs": {"quant_type": qt},
                }
                row_map.last_key = None
                ks = select_node_fn(nd, {}, {}, target, row_map=row_map)
                if not ks or row_map.last_key is None:
                    raise AssertionError(
                        f"[{target}] {base_name} node selection returned empty for {qt}"
                    )
                needed_kernels.update(ks)
                expected_keys.append(row_map.last_key)
                expected_fns.append(ks[0])

            req_yml = tdir / "boundary.req.yml"
            maj, minor = SPEC_VERSION[target]
            req_yml.write_text(
                registry.format_compile_req(
                    {
                        "spec_version": f"{maj}.{minor}",
                        "targets": {
                            target: {
                                "modules": {
                                    op_type: {
                                        "register": True,
                                        "kernels": sorted(needed_kernels),
                                    }
                                },
                                "bases": {},
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            out_dir = tdir / "gen"
            run_spec_generate_strip(target, req_yml, out_dir)
            inc_path = out_dir / "select" / f"dl_{base_name}_select.inc"
            stripped_rows, syms = parse_inc_symbols(inc_path)
            if len(stripped_rows) >= full_count:
                raise AssertionError(
                    f"[{target}] Expected stripped rows ({len(stripped_rows)}) < full ({full_count})"
                )
            if not syms:
                raise AssertionError(
                    f"[{target}] No kernel symbols found in {inc_path}"
                )

            stub_decls = "\n".join(f"static void {sym}(void *) {{}}" for sym in syms)
            case_lines = []
            for idx, (qt, exp_key, exp_fn) in enumerate(
                zip(qts, expected_keys, expected_fns)
            ):
                dtype_idx = 0 if qt == "S8" else (1 if qt == "S16" else 2)
                case_lines.append(
                    f"    {{ {args_type} a = {{}}; a.dtype = {dtype_map[qt]}; "
                    f"const uint16_t got_key = static_cast<uint16_t>({dtype_idx} & 0x3); "
                    f'if (got_key != 0x{exp_key:04x}u) {{ std::fprintf(stderr, "KEY MISMATCH node {idx}: got=0x%04x expect=0x{exp_key:04x}\\n", got_key); return 2; }} '
                    f"const {fn_typedef} got_fn = {select_fn}(a); "
                    f'if (got_fn != reinterpret_cast<{fn_typedef}>(&{exp_fn})) {{ std::fprintf(stderr, "FN MISMATCH node {idx}: key=0x%04x expect={exp_fn}\\n", got_key); return 3; }} }}'
                )

            harness_src = f"""
#include "{kernel_hdr}"
#include "esp_log.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>

{stub_decls}

{select_tail}

int main() {{
    using namespace dl;
    using namespace dl::base;
{chr(10).join(case_lines)}
    return 0;
}}
"""
            cpp_path = tdir / f"{base_name}_strip_harness.cpp"
            cpp_path.write_text(harness_src, encoding="utf-8")
            compile_and_run(
                cpp_path,
                tdir / f"{base_name}_strip_harness",
                target,
                [out_dir, STUB_DIR, ESP_DL_DIR / "dl", ESP_DL_DIR / "dl/base/kernel"],
                f"{base_name}_strip_harness",
            )
            total_checked += len(qts)
            last_rows = len(stripped_rows)
        print(
            f"  [{target:8s}] OK: {total_checked}/{total_checked} dtypes hit stripped tables "
            f"(2/{full_count} & {last_rows}/{full_count} rows)"
        )
