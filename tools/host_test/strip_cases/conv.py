# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Host --strip selection & Python/C++ key parity verifier for base ``conv``."""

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
from spec import SPEC_VERSION, check_spec_compatibility, registry
from spec.rules.conv import (
    conv_rules,
    conv_select_rows,
    select_conv_node_kernels,
)


def _conv_boundary_nodes(target: str) -> list[dict[str, Any]]:
    is_pie_v1 = target == "esp32s3"
    nodes: list[dict[str, Any]] = [
        # Single-sided pad (H and W), 3x3 & hw, standard & DW, aligned & unaligned
        {
            "op_type": "Conv",
            "quant_type": "S8",
            "group": 1,
            "kh": 3,
            "kw": 3,
            "pads": [1, 0, 0, 0],
            "has_bias": True,
            "activation": "ReLU",
            "per_ch": False,
            "in_ch": 64,
            "out_ch": 32,
        },
        {
            "op_type": "Conv",
            "quant_type": "S8",
            "group": 1,
            "kh": 3,
            "kw": 3,
            "pads": [0, 0, 0, 1],
            "has_bias": False,
            "activation": "Linear",
            "per_ch": False,
            "in_ch": 25,
            "out_ch": 27,
        },
        {
            "op_type": "Conv",
            "quant_type": "W8A16",
            "group": 1,
            "kh": 3,
            "kw": 3,
            "pads": [0, 1, 0, 0],
            "has_bias": True,
            "activation": "ReLU",
            "per_ch": False,
            "in_ch": 32,
            "out_ch": 32,
        },
        {
            "op_type": "Conv",
            "quant_type": "S16",
            "group": 1,
            "kh": 1,
            "kw": 5,
            "pads": [0, 0, 2, 0],
            "has_bias": True,
            "activation": "Linear",
            "per_ch": False,
            "in_ch": 48,
            "out_ch": 48,
        },
        # Padded 1x1 standard & depthwise (CB-01 regression guard)
        {
            "op_type": "Conv",
            "quant_type": "S8",
            "group": 1,
            "kh": 1,
            "kw": 1,
            "pads": [1, 1, 2, 2],
            "has_bias": True,
            "activation": "ReLU",
            "per_ch": False,
            "in_ch": 48,
            "out_ch": 48,
        },
        {
            "op_type": "Conv",
            "quant_type": "S8",
            "group": 64,
            "kh": 1,
            "kw": 1,
            "pads": [1, 2, 2, 1],
            "has_bias": True,
            "activation": "ReLU",
            "per_ch": False,
            "in_ch": 64,
            "out_ch": 64,
        },
        {
            "op_type": "Conv",
            "quant_type": "S16",
            "group": 32,
            "kh": 1,
            "kw": 1,
            "pads": [1, 1, 1, 2],
            "has_bias": False,
            "activation": "Linear",
            "per_ch": False,
            "in_ch": 32,
            "out_ch": 32,
        },
        # Depthwise 1D & 2D (single-sided pad, unpadded, unaligned)
        {
            "op_type": "Conv",
            "quant_type": "S8",
            "group": 64,
            "kh": 1,
            "kw": 7,
            "pads": [3, 0],
            "has_bias": True,
            "activation": "ReLU",
            "per_ch": False,
            "in_ch": 64,
            "out_ch": 64,
        },
        {
            "op_type": "Conv",
            "quant_type": "S8",
            "group": 64,
            "kh": 3,
            "kw": 3,
            "pads": [0, 0, 0, 0],
            "has_bias": False,
            "activation": "ReLU",
            "per_ch": False,
            "in_ch": 64,
            "out_ch": 64,
        },
        {
            "op_type": "Conv",
            "quant_type": "S8",
            "group": 25,
            "kh": 3,
            "kw": 3,
            "pads": [1, 1, 1, 1],
            "has_bias": True,
            "activation": "Linear",
            "per_ch": False,
            "in_ch": 25,
            "out_ch": 25,
        },
        {
            "op_type": "Conv",
            "quant_type": "S16",
            "group": 13,
            "kh": 3,
            "kw": 3,
            "pads": [1, 0, 0, 1],
            "has_bias": True,
            "activation": "ReLU",
            "per_ch": False,
            "in_ch": 13,
            "out_ch": 13,
        },
        # Gemm / MatMul mapped to 1x1 Conv
        {
            "op_type": "Gemm",
            "quant_type": "S8",
            "group": 1,
            "kh": 1,
            "kw": 1,
            "pads": [0, 0, 0, 0],
            "has_bias": True,
            "activation": "ReLU",
            "per_ch": False,
            "in_ch": 64,
            "out_ch": 64,
        },
        {
            "op_type": "MatMul",
            "quant_type": "W8A16",
            "group": 1,
            "kh": 1,
            "kw": 1,
            "pads": [0, 0, 0, 0],
            "has_bias": False,
            "activation": "Linear",
            "per_ch": False,
            "in_ch": 64,
            "out_ch": 64,
        },
    ]
    if not is_pie_v1:
        nodes.append(
            {
                "op_type": "Conv",
                "quant_type": "S8",
                "group": 1,
                "kh": 3,
                "kw": 3,
                "pads": [1, 0, 0, 1],
                "has_bias": True,
                "activation": "ReLU",
                "per_ch": True,
                "in_ch": 64,
                "out_ch": 32,
            }
        )
        nodes.append(
            {
                "op_type": "Conv",
                "quant_type": "W8A16",
                "group": 1,
                "kh": 1,
                "kw": 1,
                "pads": [0, 0, 0, 0],
                "has_bias": False,
                "activation": "Linear",
                "per_ch": True,
                "in_ch": 32,
                "out_ch": 32,
            }
        )
    return nodes


def verify(tmp: pathlib.Path) -> None:
    targets_label = " / ".join(STRIP_TARGETS)
    print(f"=== [conv] --strip selection & Python/C++ key parity ({targets_label}) ===")
    # Guard O-27: 0.x preview requires exact major.minor match.
    try:
        check_spec_compatibility("0.0", ["esp32p4"], "esp32p4", source="guard")
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Expected ValueError for preview spec_version mismatch 0.0 vs 0.1"
        )

    # Guard O-30: unsupported fused Conv activation must fail at resolve time.
    bad_nd = {
        "name": "bad_act",
        "op_type": "Conv",
        "inputs": ["x", "w"],
        "attrs": {
            "quant_type": "S8",
            "group": 1,
            "pads": [0, 0, 0, 0],
            "activation": "LeakyReLU",
        },
    }
    bad_val = {"x": {"dims": [1, 8, 8, 16], "exponents": [-6]}}
    bad_init = {"w": {"dims": [1, 1, 16, 16], "exponents": [-6]}}
    try:
        select_conv_node_kernels(bad_nd, bad_init, bad_val, "esp32p4")
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Expected ValueError for unsupported Conv activation 'LeakyReLU'"
        )

    # Guard O-39: node-metadata derivation branches in select_conv_node_kernels().
    # 1) 1-D MatMul weight -> out_c == 1 (unaligned on PIE V2 even when in_c is aligned).
    mm_1d_ks = select_conv_node_kernels(
        {
            "name": "mm_1d",
            "op_type": "MatMul",
            "inputs": ["x", "w"],
            "attrs": {"quant_type": "S8"},
        },
        {"w": {"dims": [64], "exponents": [-6]}},
        {"x": {"dims": [1, 8, 64], "exponents": [-6]}},
        "esp32p4",
    )
    if mm_1d_ks != ["dl_esp32p4_s8_conv_1x1_unaligned"]:
        raise AssertionError(f"1-D MatMul weight derivation mismatch: {mm_1d_ks}")

    # 2) Empty bias initializer (dims=[0]) -> treated as bias=False.
    empty_bias_ks = select_conv_node_kernels(
        {
            "name": "empty_bias",
            "op_type": "Conv",
            "inputs": ["x", "w", "b"],
            "attrs": {
                "quant_type": "S8",
                "group": 1,
                "pads": [0, 0, 0, 0],
                "activation": "Linear",
            },
        },
        {
            "w": {"dims": [1, 1, 16, 16], "exponents": [-6]},
            "b": {"dims": [0], "exponents": [-6]},
        },
        {"x": {"dims": [1, 4, 4, 16], "exponents": [-6]}},
        "esp32p4",
    )
    if empty_bias_ks != ["dl_esp32p4_s8_conv_1x1"]:
        raise AssertionError(f"Empty bias derivation mismatch: {empty_bias_ks}")

    # 3) MatMul with input1_layout='native_kn' (S8/S16) skips Conv kernel selection.
    for qt in ("S8", "S16"):
        native_ks = select_conv_node_kernels(
            {
                "name": f"mm_native_{qt}",
                "op_type": "MatMul",
                "inputs": ["x", "w"],
                "attrs": {"quant_type": qt, "input1_layout": "native_kn"},
            },
            {"w": {"dims": [16, 16], "exponents": [-6]}},
            {"x": {"dims": [1, 4, 16], "exponents": [-6]}},
            "esp32p4",
        )
        if native_ks:
            raise AssertionError(
                f"Expected empty kernels for native_kn {qt} MatMul, got {native_ks}"
            )

    # 4) ESP32-S3 forces per_ch=False (and S8 bias=False) even when weight has per-channel exponents.
    s3_pc_ks = select_conv_node_kernels(
        {
            "name": "s3_per_ch",
            "op_type": "Conv",
            "inputs": ["x", "w", "b"],
            "attrs": {
                "quant_type": "S8",
                "group": 1,
                "pads": [0, 0, 0, 0],
                "activation": "ReLU",
            },
        },
        {
            "w": {"dims": [1, 1, 16, 16], "exponents": [-6] * 16},
            "b": {"dims": [16], "exponents": [-6]},
        },
        {"x": {"dims": [1, 4, 4, 16], "exponents": [-6]}},
        "esp32s3",
    )
    if s3_pc_ks != ["dl_tie728_s8_conv_1x1_relu"]:
        raise AssertionError(f"ESP32-S3 per-channel clamp mismatch: {s3_pc_ks}")

    # 5) Gemm with transA/transB = -1 (absent sentinel) never transposes channels (E-12).
    gemm_neg_ks = select_conv_node_kernels(
        {
            "name": "gemm_neg_trans",
            "op_type": "Gemm",
            "inputs": ["x", "w"],
            "attrs": {"quant_type": "S8", "transA": -1, "transB": -1},
        },
        {"w": {"dims": [1, 1, 16, 32], "exponents": [-6]}},
        {"x": {"dims": [1, 7, 16], "exponents": [-6]}},
        "esp32p4",
    )
    if gemm_neg_ks != ["dl_esp32p4_s8_conv_1x1"]:
        raise AssertionError(
            f"Gemm transA/transB=-1 derivation mismatch: {gemm_neg_ks}"
        )

    # 6) Rank-3 (1-D) Conv with 4-element pads only consumes pads[0] and pads[2] (E-12).
    conv1d_pad4_zero = select_conv_node_kernels(
        {
            "name": "conv1d_pad4_zero",
            "op_type": "Conv",
            "inputs": ["x", "w"],
            "attrs": {
                "quant_type": "S8",
                "group": 1,
                "pads": [0, 1, 0, 1],
                "activation": "Linear",
            },
        },
        {"w": {"dims": [3, 16, 16], "exponents": [-6]}},
        {"x": {"dims": [1, 16, 16], "exponents": [-6]}},
        "esp32p4",
    )
    if conv1d_pad4_zero != ["dl_esp32p4_s8_conv_hw"]:
        raise AssertionError(
            f"1-D Conv 4-elem pads=[0,1,0,1] derivation mismatch: {conv1d_pad4_zero}"
        )
    conv1d_pad4_nz = select_conv_node_kernels(
        {
            "name": "conv1d_pad4_nz",
            "op_type": "Conv",
            "inputs": ["x", "w"],
            "attrs": {
                "quant_type": "S8",
                "group": 1,
                "pads": [0, 0, 1, 0],
                "activation": "Linear",
            },
        },
        {"w": {"dims": [3, 16, 16], "exponents": [-6]}},
        {"x": {"dims": [1, 16, 16], "exponents": [-6]}},
        "esp32p4",
    )
    if conv1d_pad4_nz != ["dl_esp32p4_s8_conv_hw_pad"]:
        raise AssertionError(
            f"1-D Conv 4-elem pads=[0,0,1,0] derivation mismatch: {conv1d_pad4_nz}"
        )

    select_tail = extract_cpp_tail(
        "dl/base/kernel/dl_conv_kernel.cpp",
        "namespace dl {\nnamespace base {\n\nstruct dl_conv_sel_row",
    )

    for target in STRIP_TARGETS:
        tdir = tmp / f"conv_{target}"
        tdir.mkdir(parents=True, exist_ok=True)
        nodes = _conv_boundary_nodes(target)
        row_map = CaptureRowMap(conv_select_rows(target))

        needed_kernels: set[str] = set()
        expected_keys: list[int] = []
        expected_fns: list[str] = []
        for idx, node in enumerate(nodes):
            in_name, w_name, b_name = f"in_{idx}", f"w_{idx}", f"b_{idx}"
            op = node["op_type"]
            is_dw = node["group"] > 1
            is_1d = op == "Conv" and len(node["pads"]) == 2
            if op in ("Gemm", "MatMul"):
                in_dims = [1, 64, node["in_ch"]]
                w_dims = [node["in_ch"], node["out_ch"]]
            elif is_1d:
                in_dims = [1, 128, node["in_ch"]]
                w_dims = (
                    [node["kw"], node["in_ch"], 1]
                    if is_dw
                    else [node["kw"], node["in_ch"], node["out_ch"]]
                )
            else:
                in_dims = [1, 16, 16, node["in_ch"]]
                w_dims = (
                    [node["kh"], node["kw"], node["in_ch"], 1]
                    if is_dw
                    else [node["kh"], node["kw"], node["in_ch"], node["out_ch"]]
                )
            val_infos = {in_name: {"dims": in_dims, "exponents": [-6]}}
            inits: dict[str, Any] = {
                w_name: {
                    "dims": w_dims,
                    "exponents": ([-6] * node["out_ch"]) if node["per_ch"] else [-6],
                }
            }
            inputs = [in_name, w_name]
            if node["has_bias"] and op != "MatMul":
                inits[b_name] = {"dims": [node["out_ch"]], "exponents": [-6]}
                inputs.append(b_name)
            nd = {
                "name": f"node_{idx}",
                "op_type": op,
                "inputs": inputs,
                "attrs": {
                    "quant_type": node["quant_type"],
                    "group": node["group"],
                    "pads": node["pads"],
                    "activation": node["activation"],
                },
            }
            row_map.last_key = None
            ks = select_conv_node_kernels(nd, inits, val_infos, target, row_map=row_map)
            if not ks or row_map.last_key is None:
                raise AssertionError(
                    f"[{target}] select_conv_node_kernels returned empty for {node}"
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
                                "Conv": {
                                    "register": True,
                                    "kernels": sorted(needed_kernels),
                                },
                                "Gemm": {"register": True, "kernels": []},
                                "MatMul": {"register": True, "kernels": []},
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
        inc_path = out_dir / "select" / "dl_conv_select.inc"
        stripped_rows, syms = parse_inc_symbols(inc_path)
        full_count = len(conv_rules(target))
        if len(stripped_rows) >= full_count:
            raise AssertionError(
                f"[{target}] Expected stripped rows ({len(stripped_rows)}) < full ({full_count})"
            )
        if not syms:
            raise AssertionError(f"[{target}] No kernel symbols found in {inc_path}")

        stub_decls = "\n".join(f"static void {sym}(void *) {{}}" for sym in syms)
        q_map = {
            "S8": "QUANT_TYPE_SYMM_8BIT",
            "S16": "QUANT_TYPE_SYMM_16BIT",
            "W8A16": "QUANT_TYPE_SYMM_W8A16",
        }
        act_map = {"Linear": "Linear", "ReLU": "ReLU"}
        case_lines = []
        for idx, (node, exp_key, exp_fn) in enumerate(
            zip(nodes, expected_keys, expected_fns)
        ):
            pads = node["pads"]
            pt, pb, pl, pr = (0, 0, pads[0], pads[1]) if len(pads) == 2 else pads
            is_dw = "true" if node["group"] > 1 else "false"
            has_bias = (
                "reinterpret_cast<const void *>(0x1000)"
                if node["has_bias"]
                else "nullptr"
            )
            mac_shift = "INT_MIN" if node["per_ch"] else "8"
            case_lines.append(
                f"    {{ ConvArgs a = {{}}; a.quant_type = {q_map[node['quant_type']]}; a.is_depthwise = {is_dw}; "
                f"a.filter_height = {node['kh']}; a.filter_width = {node['kw']}; "
                f"a.padding_h_head = {pt}; a.padding_h_tail = {pb}; a.padding_w_head = {pl}; a.padding_w_tail = {pr}; "
                f"a.bias_element = {has_bias}; a.activation_type = {act_map[node['activation']]}; "
                f"a.mac_shift = {mac_shift}; a.input_channel = {node['in_ch']}; a.output_channel = {node['out_ch']}; "
                f"const uint16_t got_key = conv_key_from_args(a); "
                f'if (got_key != 0x{exp_key:04x}u) {{ std::fprintf(stderr, "KEY MISMATCH node {idx}: got=0x%04x expect=0x{exp_key:04x}\\n", got_key); return 2; }} '
                f"const dual_core_task_t got_fn = conv_select_kernel(a); "
                f'if (got_fn != reinterpret_cast<dual_core_task_t>(&{exp_fn})) {{ std::fprintf(stderr, "FN MISMATCH node {idx}: key=0x%04x expect={exp_fn}\\n", got_key); return 3; }} }}'
            )

        harness_src = f"""
#include "dl_conv_kernel.hpp"
#include "esp_log.h"
#include <algorithm>
#include <climits>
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
        cpp_path = tdir / "conv_strip_harness.cpp"
        cpp_path.write_text(harness_src, encoding="utf-8")
        out = compile_and_run(
            cpp_path,
            tdir / "conv_strip_harness",
            target,
            [out_dir, STUB_DIR, ESP_DL_DIR / "dl", ESP_DL_DIR / "dl/base/kernel"],
            "conv_strip_harness",
        )
        print(f"  [{target:8s}] {out}")
