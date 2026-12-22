# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Host --strip selection & Python/C++ key parity verifier for base ``lpnorm``."""

from __future__ import annotations

import pathlib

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
from spec.rules.lpnorm import (
    lpnorm_rules,
    lpnorm_select_rows,
    select_lpnorm_node_kernels,
)


def verify(tmp: pathlib.Path) -> None:
    print(
        "=== [lpnorm] --strip selection & Python/C++ key parity (P4 / S31 / S3 / ESP32) ==="
    )
    select_tail = extract_cpp_tail(
        "dl/base/kernel/dl_lpnorm_kernel.cpp",
        "namespace dl {\nnamespace base {\n\nstruct dl_lpnorm_sel_row",
    )
    # Cover s8/s16/f32 x p={1,2} x ir/ik (including negative axis), while keeping <12 unique rows
    nodes = [
        {"quant_type": "S8", "p": 1, "dims": [2, 4, 16], "axis": -1},  # ir
        {"quant_type": "S8", "p": 2, "dims": [2, 4, 16], "axis": 1},  # ik
        {"quant_type": "S16", "p": 1, "dims": [2, 4, 8], "axis": -2},  # ik
        {"quant_type": "S16", "p": 2, "dims": [2, 4, 8], "axis": 2},  # ir
        {"quant_type": "F32", "p": 1, "dims": [2, 4, 8], "axis": -1},  # ir
        {"quant_type": "F32", "p": 2, "dims": [2, 4, 8], "axis": 0},  # ik
    ]
    dtype_map = {
        "S8": "DATA_TYPE_INT8",
        "S16": "DATA_TYPE_INT16",
        "F32": "DATA_TYPE_FLOAT",
    }

    for target in STRIP_TARGETS:
        tdir = tmp / f"lpnorm_{target}"
        tdir.mkdir(parents=True, exist_ok=True)
        row_map = CaptureRowMap(lpnorm_select_rows(target))

        # Verify has_dims=False falls back conservatively (ir+ik) and explicit rank-0 scalar returns []
        unk_ks = select_lpnorm_node_kernels(
            {
                "name": "lp_unknown_dims",
                "op_type": "LpNormalization",
                "inputs": ["in_unk"],
                "attrs": {"quant_type": "S8", "p": 2, "axis": -1},
            },
            {},
            {"in_unk": {"dims": [], "has_dims": False}},
            target,
            row_map=row_map,
        )
        if len(unk_ks) != 2:
            raise AssertionError(
                f"[{target}] Expected 2 fallback kernels for has_dims=False, got {unk_ks}"
            )
        scalar_ks = select_lpnorm_node_kernels(
            {
                "name": "lp_scalar",
                "op_type": "LpNormalization",
                "inputs": ["in_scalar"],
                "attrs": {"quant_type": "S8", "p": 2, "axis": -1},
            },
            {},
            {"in_scalar": {"dims": [], "has_dims": True}},
            target,
            row_map=row_map,
        )
        if scalar_ks:
            raise AssertionError(
                f"[{target}] Expected [] for rank-0 scalar LpNorm, got {scalar_ks}"
            )

        needed_kernels: set[str] = set()
        expected_keys: list[int] = []
        expected_fns: list[str] = []
        inner_strides: list[int] = []

        for idx, node in enumerate(nodes):
            in_name = f"in_{idx}"
            dims = list(node["dims"])
            nd = {
                "name": f"lp_{idx}",
                "op_type": "LpNormalization",
                "inputs": [in_name],
                "attrs": {
                    "quant_type": node["quant_type"],
                    "p": node["p"],
                    "axis": node["axis"],
                },
            }
            row_map.last_key = None
            ks = select_lpnorm_node_kernels(
                nd, {}, {in_name: {"dims": dims}}, target, row_map=row_map
            )
            if not ks or row_map.last_key is None:
                raise AssertionError(
                    f"[{target}] select_lpnorm_node_kernels returned empty for {node}"
                )
            needed_kernels.update(ks)
            expected_keys.append(row_map.last_key)
            expected_fns.append(ks[0])

            ndim = len(dims)
            pos_axis = node["axis"] + ndim if node["axis"] < 0 else node["axis"]
            stride = 1
            for d in dims[pos_axis + 1 :]:
                stride *= d
            inner_strides.append(stride)

        req_yml = tdir / "boundary.req.yml"
        maj, minor = SPEC_VERSION[target]
        req_yml.write_text(
            registry.format_compile_req(
                {
                    "spec_version": f"{maj}.{minor}",
                    "targets": {
                        target: {
                            "modules": {
                                "LpNormalization": {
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
        inc_path = out_dir / "select" / "dl_lpnorm_select.inc"
        stripped_rows, syms = parse_inc_symbols(inc_path)
        full_count = len(lpnorm_rules(target))
        if len(stripped_rows) >= full_count:
            raise AssertionError(
                f"[{target}] Expected stripped rows ({len(stripped_rows)}) < full ({full_count})"
            )
        if not syms:
            raise AssertionError(f"[{target}] No kernel symbols found in {inc_path}")

        stub_decls = "\n".join(f"static void {sym}(void *) {{}}" for sym in syms)
        case_lines = []
        for idx, (node, stride, exp_key, exp_fn) in enumerate(
            zip(nodes, inner_strides, expected_keys, expected_fns)
        ):
            qt = node["quant_type"]
            dtype_idx = 0 if qt == "S8" else (1 if qt == "S16" else 2)
            p_bit = 0 if node["p"] == 1 else 1
            mode_bit = 1 if stride > 1 else 0
            case_lines.append(
                f"    {{ LpNormArgs a = {{}}; a.dtype = {dtype_map[qt]}; a.p = {node['p']}; a.inner_stride = {stride}; "
                f"const uint16_t got_key = static_cast<uint16_t>(({dtype_idx} & 0x3) | ({p_bit} << 2) | ({mode_bit} << 3)); "
                f'if (got_key != 0x{exp_key:04x}u) {{ std::fprintf(stderr, "KEY MISMATCH node {idx}: got=0x%04x expect=0x{exp_key:04x}\\n", got_key); return 2; }} '
                f"const lpnorm_fn_t got_fn = lpnorm_select_kernel(a); "
                f'if (got_fn != reinterpret_cast<lpnorm_fn_t>(&{exp_fn})) {{ std::fprintf(stderr, "FN MISMATCH node {idx}: key=0x%04x expect={exp_fn}\\n", got_key); return 3; }} }}'
            )

        harness_src = f"""
#include "dl_lpnorm_kernel.hpp"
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
    std::printf("OK: %zu/%zu boundary nodes hit stripped table (%zu/%d rows)\\n",
                size_t({len(nodes)}), size_t({len(nodes)}), size_t({len(stripped_rows)}), {full_count});
    return 0;
}}
"""
        cpp_path = tdir / "lpnorm_strip_harness.cpp"
        cpp_path.write_text(harness_src, encoding="utf-8")
        out = compile_and_run(
            cpp_path,
            tdir / "lpnorm_strip_harness",
            target,
            [out_dir, STUB_DIR, ESP_DL_DIR / "dl", ESP_DL_DIR / "dl/base/kernel"],
            "lpnorm_strip_harness",
        )
        print(f"  [{target:8s}] {out}")
