# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Host --strip selection & Python/C++ key parity verifier for base ``rmsnorm``."""

from __future__ import annotations

import pathlib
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
from spec.rules.rmsnorm import (
    pack_rmsnorm_key,
    rmsnorm_rules,
    rmsnorm_select_rows,
    select_rmsnorm_node_kernels,
)

# ONNX TensorProto.DataType constants matching spec/rules/rmsnorm.py
_DT_FLOAT = 1
_DT_INT8 = 3
_DT_INT16 = 5


def verify(tmp: pathlib.Path) -> None:
    print(
        "=== [rmsnorm] --strip selection & Python/C++ key parity "
        "(int scale + legacy f32 scale; P4 / S31 / S3 / ESP32) ==="
    )
    select_tail = extract_cpp_tail(
        "dl/base/kernel/dl_rmsnorm_kernel.cpp",
        "namespace dl {\nnamespace base {\n\nstruct dl_rmsnorm_sel_row",
    )

    # Subsets cover all 5 rules (s8, s16, f32, s8_f32w, s16_f32w) while asserting strict stripping (< 5 rows).
    # Each case tuple: (quant_type, scale_onnx_dt, cpp_dtype, cpp_scale_dtype, key_dtype, scale_f32)
    subsets: list[tuple[str, list[tuple[str, int, str, str, str, bool]]]] = [
        (
            "int_scale",
            [
                ("S8", _DT_INT8, "DATA_TYPE_INT8", "DATA_TYPE_INT8", "s8", False),
                ("S16", _DT_INT16, "DATA_TYPE_INT16", "DATA_TYPE_INT16", "s16", False),
            ],
        ),
        (
            "f32_scale",
            [
                ("S8", _DT_FLOAT, "DATA_TYPE_INT8", "DATA_TYPE_FLOAT", "s8", True),
                ("S16", _DT_FLOAT, "DATA_TYPE_INT16", "DATA_TYPE_FLOAT", "s16", True),
                ("F32", _DT_FLOAT, "DATA_TYPE_FLOAT", "DATA_TYPE_FLOAT", "f32", False),
            ],
        ),
    ]

    for target in STRIP_TARGETS:
        full_count = len(rmsnorm_rules(target))
        if full_count != 5:
            raise AssertionError(
                f"[{target}] Expected 5 rmsnorm rules, got {full_count}"
            )

        # Verify unknown scale dtype falls back conservatively to both integer and f32-scale kernels.
        for qt, dt_key in (("S8", "s8"), ("S16", "s16")):
            unk_nd: dict[str, Any] = {
                "name": f"rmsnorm_unk_{dt_key}",
                "op_type": "RMSNormalization",
                "inputs": ["x", "w_unknown"],
                "attrs": {"quant_type": qt},
            }
            unk_ks = select_rmsnorm_node_kernels(unk_nd, {}, {}, target)
            if len(unk_ks) != 2 or not any(k.endswith("_f32w") for k in unk_ks):
                raise AssertionError(
                    f"[{target}] Unknown scale dtype for {qt} should conservatively keep 2 kernels, got {unk_ks}"
                )

        total_checked = 0
        row_counts: list[int] = []
        for sub_name, cases in subsets:
            tdir = tmp / f"rmsnorm_{target}_{sub_name}"
            tdir.mkdir(parents=True, exist_ok=True)
            row_map = CaptureRowMap(rmsnorm_select_rows(target))

            needed_kernels: set[str] = set()
            expected_keys: list[int] = []
            expected_fns: list[str] = []
            for idx, (qt, w_dt, _cpp_dt, _cpp_wdt, dt_key, is_f32w) in enumerate(cases):
                w_name = f"w_{idx}"
                nd = {
                    "name": f"rmsnorm_{idx}",
                    "op_type": "RMSNormalization",
                    "inputs": ["x", w_name],
                    "attrs": {"quant_type": qt},
                }
                inits = {w_name: {"name": w_name, "dtype": w_dt, "dims": [16]}}
                row_map.last_key = None
                ks = select_rmsnorm_node_kernels(nd, inits, {}, target, row_map=row_map)
                if len(ks) != 1 or row_map.last_key is None:
                    raise AssertionError(
                        f"[{target}] rmsnorm selection expected 1 kernel for {qt}/w_dt={w_dt}, got {ks}"
                    )
                exp_k = pack_rmsnorm_key(dt_key, scale_f32=is_f32w)
                if row_map.last_key != exp_k:
                    raise AssertionError(
                        f"[{target}] rmsnorm key mismatch: got {row_map.last_key:#06x} vs {exp_k:#06x}"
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
                                    "RMSNormalization": {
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
            inc_path = out_dir / "select" / "dl_rmsnorm_select.inc"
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
            for idx, (
                (_qt, _w_dt, cpp_dt, cpp_wdt, dt_key, is_f32w),
                exp_key,
                exp_fn,
            ) in enumerate(zip(cases, expected_keys, expected_fns)):
                dtype_idx = 0 if dt_key == "s8" else (1 if dt_key == "s16" else 2)
                sf = 1 if is_f32w else 0
                case_lines.append(
                    f"    {{ RMSNormArgs a = {{}}; a.dtype = {cpp_dt}; a.scale_dtype = {cpp_wdt}; "
                    f"const uint16_t got_key = static_cast<uint16_t>(({dtype_idx} & 0x3) | ({sf} << 2)); "
                    f'if (got_key != 0x{exp_key:04x}u) {{ std::fprintf(stderr, "KEY MISMATCH node {idx}: got=0x%04x expect=0x{exp_key:04x}\\n", got_key); return 2; }} '
                    f"const rmsnorm_fn_t got_fn = rmsnorm_select_kernel(a); "
                    f'if (got_fn != reinterpret_cast<rmsnorm_fn_t>(&{exp_fn})) {{ std::fprintf(stderr, "FN MISMATCH node {idx}: key=0x%04x expect={exp_fn}\\n", got_key); return 3; }} }}'
                )

            harness_src = f"""
#include "dl_rmsnorm_kernel.hpp"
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
            cpp_path = tdir / "rmsnorm_strip_harness.cpp"
            cpp_path.write_text(harness_src, encoding="utf-8")
            compile_and_run(
                cpp_path,
                tdir / "rmsnorm_strip_harness",
                target,
                [out_dir, STUB_DIR, ESP_DL_DIR / "dl", ESP_DL_DIR / "dl/base/kernel"],
                "rmsnorm_strip_harness",
            )
            total_checked += len(cases)
            row_counts.append(len(stripped_rows))

        print(
            f"  [{target:8s}] OK: {total_checked}/{total_checked} variants + unknown-fallback hit stripped tables "
            f"({row_counts[0]}/{full_count} & {row_counts[1]}/{full_count} rows)"
        )
