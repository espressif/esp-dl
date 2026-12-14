# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Host --strip selection & Python/C++ key parity verifier for base ``elemwise``."""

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
from spec.rules.elemwise import (
    OP_TO_BASE_NAME as ELEMWISE_OP_TO_BASE_NAME,
    OP_TYPES as ELEMWISE_OP_TYPES,
    PHYSICAL_OPS as ELEMWISE_PHYSICAL_OPS,
    _CANONICAL_CMP_OP as ELEMWISE_CANONICAL_CMP_OP,
    _COMMUTATIVE_OPS as ELEMWISE_COMMUTATIVE_OPS,
    _LOGICAL_OPS as ELEMWISE_LOGICAL_OPS,
    _PIE_OPS as ELEMWISE_PIE_OPS,
    _coalesce_elemwise_shapes,
    elemwise_rules,
    elemwise_select_tables,
    select_elemwise_node_kernels,
)


def _elemwise_boundary_nodes() -> list[dict[str, Any]]:
    # Cover all 16 ops, s8/s16/f32/bool, n_n/n_1/1_n (commutative swap & non-commutative),
    # Less/LessOrEqual canonical swap, shape coalescing, aligned/unaligned tails,
    # and logical ops with quant_type NONE / S8 / S16 + ONNX bool dtype=9.
    return [
        {
            "op_type": "Add",
            "quant_type": "S8",
            "dtype": "s8",
            "onnx_dtype": 3,
            "in0_dims": [1, 4, 16],
            "in1_dims": [1, 4, 16],
        },
        {
            "op_type": "Add",
            "quant_type": "S8",
            "dtype": "s8",
            "onnx_dtype": 3,
            "in0_dims": [1, 4, 13],
            "in1_dims": [1, 4, 13],
        },
        {
            "op_type": "Add",
            "quant_type": "S16",
            "dtype": "s16",
            "onnx_dtype": 5,
            "in0_dims": [2, 1],
            "in1_dims": [2, 8],
        },  # commutative 1_n -> n_1
        {
            "op_type": "Add",
            "quant_type": "F32",
            "dtype": "f32",
            "onnx_dtype": 1,
            "in0_dims": [2, 16],
            "in1_dims": [2, 16],
        },
        {
            "op_type": "Sub",
            "quant_type": "S8",
            "dtype": "s8",
            "onnx_dtype": 3,
            "in0_dims": [2, 1],
            "in1_dims": [2, 16],
        },  # non-commutative 1_n
        {
            "op_type": "Sub",
            "quant_type": "S16",
            "dtype": "s16",
            "onnx_dtype": 5,
            "in0_dims": [2, 11],
            "in1_dims": [2, 1],
        },  # n_1 unaligned
        {
            "op_type": "Mul",
            "quant_type": "S8",
            "dtype": "s8",
            "onnx_dtype": 3,
            "in0_dims": [1, 3, 16],
            "in1_dims": [1, 3, 1],
        },
        {
            "op_type": "Mul",
            "quant_type": "S16",
            "dtype": "s16",
            "onnx_dtype": 5,
            "in0_dims": [1, 5, 8],
            "in1_dims": [1, 5, 8],
        },
        {
            "op_type": "Div",
            "quant_type": "S8",
            "dtype": "s8",
            "onnx_dtype": 3,
            "in0_dims": [1, 16],
            "in1_dims": [1, 16],
        },  # no PIE -> c_align=0
        {
            "op_type": "Div",
            "quant_type": "S16",
            "dtype": "s16",
            "onnx_dtype": 5,
            "in0_dims": [2, 1],
            "in1_dims": [2, 8],
        },
        {
            "op_type": "Pow",
            "quant_type": "S8",
            "dtype": "s8",
            "onnx_dtype": 3,
            "in0_dims": [1, 16],
            "in1_dims": [1, 1],
        },
        {
            "op_type": "Pow",
            "quant_type": "F32",
            "dtype": "f32",
            "onnx_dtype": 1,
            "in0_dims": [2, 1],
            "in1_dims": [2, 8],
        },
        {
            "op_type": "Mod",
            "quant_type": "F32",
            "dtype": "f32",
            "onnx_dtype": 1,
            "in0_dims": [2, 8],
            "in1_dims": [2, 8],
        },
        {
            "op_type": "Equal",
            "quant_type": "S8",
            "dtype": "s8",
            "onnx_dtype": 3,
            "in0_dims": [2, 1],
            "in1_dims": [2, 16],
        },
        {
            "op_type": "Greater",
            "quant_type": "S8",
            "dtype": "s8",
            "onnx_dtype": 3,
            "in0_dims": [2, 16],
            "in1_dims": [2, 16],
        },
        {
            "op_type": "GreaterOrEqual",
            "quant_type": "S16",
            "dtype": "s16",
            "onnx_dtype": 5,
            "in0_dims": [2, 7],
            "in1_dims": [2, 1],
        },
        {
            "op_type": "Less",
            "quant_type": "S8",
            "dtype": "s8",
            "onnx_dtype": 3,
            "in0_dims": [2, 16],
            "in1_dims": [2, 1],
        },  # swap -> Greater 1_n
        {
            "op_type": "LessOrEqual",
            "quant_type": "S16",
            "dtype": "s16",
            "onnx_dtype": 5,
            "in0_dims": [2, 1],
            "in1_dims": [2, 8],
        },  # swap -> GE n_1
        {
            "op_type": "And",
            "quant_type": "NONE",
            "dtype": "bool",
            "onnx_dtype": 9,
            "in0_dims": [1, 16],
            "in1_dims": [1, 16],
        },  # bool aligned with quant_type=NONE
        {
            "op_type": "Or",
            "quant_type": "S8",
            "dtype": "bool",
            "onnx_dtype": 9,
            "in0_dims": [1, 15],
            "in1_dims": [1, 15],
        },  # bool unaligned with quant_type=S8
        {
            "op_type": "Xor",
            "quant_type": "S16",
            "dtype": "bool",
            "onnx_dtype": 9,
            "in0_dims": [1, 16],
            "in1_dims": [1, 1],
        },  # bool n_1 even when node carries quant_type=S16
        {
            "op_type": "Min",
            "quant_type": "S8",
            "dtype": "s8",
            "onnx_dtype": 3,
            "in0_dims": [2, 4, 8],
            "in1_dims": [2, 4, 8],
        },  # coalesced d0=64
        {
            "op_type": "Max",
            "quant_type": "S16",
            "dtype": "s16",
            "onnx_dtype": 5,
            "in0_dims": [2, 1],
            "in1_dims": [2, 8],
        },  # commutative 1_n -> n_1
        {
            "op_type": "Min",
            "quant_type": "F32",
            "dtype": "f32",
            "onnx_dtype": 1,
            "in0_dims": [2, 8],
            "in1_dims": [2, 8],
        },
        {
            "op_type": "Max",
            "quant_type": "F32",
            "dtype": "f32",
            "onnx_dtype": 1,
            "in0_dims": [2, 1],
            "in1_dims": [2, 8],
        },  # commutative 1_n -> n_1
        {
            "op_type": "Equal",
            "quant_type": "F32",
            "dtype": "f32",
            "onnx_dtype": 1,
            "in0_dims": [2, 1],
            "in1_dims": [2, 8],
        },
        {
            "op_type": "Greater",
            "quant_type": "F32",
            "dtype": "f32",
            "onnx_dtype": 1,
            "in0_dims": [2, 8],
            "in1_dims": [2, 8],
        },
        {
            "op_type": "GreaterOrEqual",
            "quant_type": "F32",
            "dtype": "f32",
            "onnx_dtype": 1,
            "in0_dims": [2, 8],
            "in1_dims": [2, 1],
        },
        {
            "op_type": "Less",
            "quant_type": "F32",
            "dtype": "f32",
            "onnx_dtype": 1,
            "in0_dims": [2, 8],
            "in1_dims": [2, 1],
        },  # swap -> Greater 1_n
        {
            "op_type": "LessOrEqual",
            "quant_type": "F32",
            "dtype": "f32",
            "onnx_dtype": 1,
            "in0_dims": [2, 1],
            "in1_dims": [2, 8],
        },  # swap -> GreaterOrEqual n_1
    ]


def verify(tmp: pathlib.Path) -> None:
    print(
        "=== [elemwise] --strip selection & Python/C++ key parity (P4 / S31 / S3 / ESP32) ==="
    )
    select_tail = extract_cpp_tail(
        "dl/base/kernel/dl_elemwise_kernel.cpp",
        "namespace dl {\nnamespace base {\n\nstruct dl_elemwise_sel_row",
    )
    nodes = _elemwise_boundary_nodes()
    covered_ops = {n["op_type"] for n in nodes}
    if covered_ops != set(ELEMWISE_OP_TYPES):
        raise AssertionError(
            f"elemwise boundary nodes missing ops: {set(ELEMWISE_OP_TYPES) - covered_ops}"
        )

    dtype_cpp_map = {
        "s8": "DATA_TYPE_INT8",
        "s16": "DATA_TYPE_INT16",
        "f32": "DATA_TYPE_FLOAT",
        "bool": "DATA_TYPE_BOOL",
    }
    bytes_map = {"s8": 1, "s16": 2, "f32": 4, "bool": 1}
    bcast_map = {
        "n_n": "ElemwiseBcast::_NN",
        "n_1": "ElemwiseBcast::_N1",
        "1_n": "ElemwiseBcast::_1N",
    }

    for target in STRIP_TARGETS:
        # Guard per-op ALL_BASES resolution (including Less/LessOrEqual -> Greater/GreaterOrEqual).
        if registry.base_legal_kernels("less", target) != registry.base_legal_kernels(
            "greater", target
        ):
            raise AssertionError(
                f"[{target}] Expected base_legal_kernels('less') == base_legal_kernels('greater')"
            )
        if registry.base_legal_kernels(
            "less_or_equal", target
        ) != registry.base_legal_kernels("greater_or_equal", target):
            raise AssertionError(
                f"[{target}] Expected base_legal_kernels('less_or_equal') == base_legal_kernels('greater_or_equal')"
            )

        # Guard variadic Min/Max (1-input and 3+-input) strip selection.
        for vop in ("Min", "Max"):
            v_single = select_elemwise_node_kernels(
                {
                    "name": f"{vop}_1in",
                    "op_type": vop,
                    "inputs": ["a"],
                    "attrs": {"quant_type": "S8"},
                },
                {},
                {"a": {"dims": [1, 4, 16], "dtype": 3}},
                target,
            )
            if v_single != []:
                raise AssertionError(
                    f"[{target}] Expected 1-input {vop} to need no elemwise kernel, got {v_single}"
                )
            v_3in_mix = select_elemwise_node_kernels(
                {
                    "name": f"{vop}_3in_mix",
                    "op_type": vop,
                    "inputs": ["a", "b", "c"],
                    "attrs": {"quant_type": "S8"},
                },
                {},
                {
                    "a": {"dims": [8, 16], "dtype": 3},
                    "b": {"dims": [8, 16], "dtype": 3},
                    "c": {"dims": [8, 1], "dtype": 3},
                },
                target,
            )
            if (
                len(v_3in_mix) != 2
                or not any("_n_n" in fn for fn in v_3in_mix)
                or not any("_n_1" in fn for fn in v_3in_mix)
            ):
                raise AssertionError(
                    f"[{target}] Expected 3-input mixed {vop} to select both n_n and n_1 kernels, got {v_3in_mix}"
                )
            v_3in_cross = select_elemwise_node_kernels(
                {
                    "name": f"{vop}_3in_cross",
                    "op_type": vop,
                    "inputs": ["a", "b", "c"],
                    "attrs": {"quant_type": "S8"},
                },
                {},
                {
                    "a": {"dims": [8, 1], "dtype": 3},
                    "b": {"dims": [1, 16], "dtype": 3},
                    "c": {"dims": [4, 1, 1], "dtype": 3},
                },
                target,
            )
            if len(v_3in_cross) != 1 or "_n_1" not in v_3in_cross[0]:
                raise AssertionError(
                    f"[{target}] Expected 3-input cross-broadcast {vop} to select only n_1 kernel, got {v_3in_cross}"
                )

        # Guard rank-0 scalar parameter (explicit dims=[], has_dims=True) vs unknown shape (has_dims=False).
        rank0_mul = select_elemwise_node_kernels(
            {
                "name": "Mul_rank0_scalar",
                "op_type": "Mul",
                "inputs": ["x", "s"],
                "attrs": {"quant_type": "S8"},
            },
            {"s": {"dims": [], "has_dims": True, "dtype": 3}},
            {"x": {"dims": [1, 300, 256], "has_dims": True, "dtype": 3}},
            target,
        )
        if len(rank0_mul) != 1 or "_n_1" not in rank0_mul[0]:
            raise AssertionError(
                f"[{target}] Expected rank-0 scalar Mul to select a single n_1 kernel, got {rank0_mul}"
            )
        unknown_mul = select_elemwise_node_kernels(
            {
                "name": "Mul_unknown_dims",
                "op_type": "Mul",
                "inputs": ["x", "s"],
                "attrs": {"quant_type": "S8"},
            },
            {"s": {"dims": [], "has_dims": False, "dtype": 3}},
            {"x": {"dims": [1, 300, 256], "has_dims": True, "dtype": 3}},
            target,
        )
        if len(unknown_mul) < 2:
            raise AssertionError(
                f"[{target}] Expected unknown-shape Mul (has_dims=False) to fall back to all dtype kernels, got {unknown_mul}"
            )

        tdir = tmp / f"elemwise_{target}"
        tdir.mkdir(parents=True, exist_ok=True)
        table_map = {
            phys_op: CaptureRowMap(rows)
            for phys_op, rows in elemwise_select_tables(target).items()
        }

        mod_kernels: dict[str, set[str]] = {}
        expected_keys: list[int] = []
        expected_fns: list[str] = []
        cpp_cases: list[tuple[str, str, str, int]] = []

        for idx, node in enumerate(nodes):
            in0_name, in1_name = f"in0_{idx}", f"in1_{idx}"
            op = node["op_type"]
            val_infos = {
                in0_name: {
                    "dims": list(node["in0_dims"]),
                    "dtype": node["onnx_dtype"],
                    "exponents": [-6],
                },
                in1_name: {
                    "dims": list(node["in1_dims"]),
                    "dtype": node["onnx_dtype"],
                    "exponents": [-6],
                },
            }
            nd = {
                "name": f"elem_{idx}",
                "op_type": op,
                "inputs": [in0_name, in1_name],
                "attrs": {"quant_type": node["quant_type"]},
            }
            eff_op = ELEMWISE_CANONICAL_CMP_OP.get(op, op)
            table_map[eff_op].last_key = None
            ks = select_elemwise_node_kernels(
                nd, {}, val_infos, target, table_map=table_map
            )
            if not ks or table_map[eff_op].last_key is None:
                raise AssertionError(
                    f"[{target}] select_elemwise_node_kernels returned empty for {node}"
                )
            # Logical ops must always map to *_bool_* kernels regardless of quant_type.
            if op in ELEMWISE_LOGICAL_OPS and "_bool_" not in ks[0]:
                raise AssertionError(
                    f"[{target}] logical op {op} selected non-bool kernel {ks[0]}"
                )
            mod_kernels.setdefault(op, set()).update(ks)
            expected_keys.append(table_map[eff_op].last_key)
            expected_fns.append(ks[0])

            out_d0, in0_d0, in1_d0 = _coalesce_elemwise_shapes(
                list(node["in0_dims"]), list(node["in1_dims"])
            )
            if op in ELEMWISE_CANONICAL_CMP_OP:
                in0_d0, in1_d0 = in1_d0, in0_d0
            elif in0_d0 == 1 and in1_d0 > 1 and eff_op in ELEMWISE_COMMUTATIVE_OPS:
                in0_d0, in1_d0 = in1_d0, in0_d0
            bcast = "n_1" if in1_d0 == 1 else ("1_n" if in0_d0 == 1 else "n_n")
            dt = node["dtype"]
            eb = bytes_map[dt]
            u = 16 // eb
            c_rem = (out_d0 % u) * eb
            cpp_cases.append((eff_op, dt, bcast, c_rem))

        req_yml = tdir / "boundary.req.yml"
        maj, minor = SPEC_VERSION[target]
        req_yml.write_text(
            registry.format_compile_req(
                {
                    "spec_version": f"{maj}.{minor}",
                    "targets": {
                        target: {
                            "modules": {
                                m: {"register": True, "kernels": sorted(ks)}
                                for m, ks in sorted(mod_kernels.items())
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
        select_dir = out_dir / "select"
        stripped_rows: list[str] = []
        sym_set: set[str] = set()
        for phys_op in ELEMWISE_PHYSICAL_OPS:
            suffix = ELEMWISE_OP_TO_BASE_NAME[phys_op]
            inc_path = select_dir / f"dl_{suffix}_select.inc"
            if not inc_path.is_file():
                raise AssertionError(
                    f"[{target}] Missing generated select inc {inc_path}"
                )
            rows_i, syms_i = parse_inc_symbols(inc_path)
            stripped_rows.extend(rows_i)
            sym_set.update(syms_i)
        syms = sorted(sym_set)
        full_count = len(elemwise_rules(target))
        if len(stripped_rows) >= full_count:
            raise AssertionError(
                f"[{target}] Expected stripped rows ({len(stripped_rows)}) < full ({full_count})"
            )
        if not syms:
            raise AssertionError(f"[{target}] No kernel symbols found in {select_dir}")

        stub_decls = "\n".join(f"static void {sym}(void *) {{}}" for sym in syms)
        case_lines = []
        for idx, ((eff_op, dt, bcast, c_rem), exp_key, exp_fn) in enumerate(
            zip(cpp_cases, expected_keys, expected_fns)
        ):
            select_fn = f"{ELEMWISE_OP_TO_BASE_NAME[eff_op]}_select_kernel"
            op_has_pie = (
                "kElemwiseTargetHasPie" if eff_op in ELEMWISE_PIE_OPS else "false"
            )
            case_lines.append(
                f"    {{ ElemwiseArgs a = {{}}; a.in_dtype = {dtype_cpp_map[dt]}; "
                f"a.bcast = {bcast_map[bcast]}; a.c_remainder = {c_rem}; "
                f"const int got_key = elemwise_key_from_args(a, {op_has_pie}); "
                f'if (got_key != 0x{exp_key:02x}) {{ std::fprintf(stderr, "KEY MISMATCH node {idx}: got=0x%02x expect=0x{exp_key:02x}\\n", got_key); return 2; }} '
                f"const elemwise_kernel_fn_t got_fn = {select_fn}(a); "
                f'if (got_fn != reinterpret_cast<elemwise_kernel_fn_t>(&{exp_fn})) {{ std::fprintf(stderr, "FN MISMATCH node {idx}: key=0x%02x expect={exp_fn}\\n", got_key); return 3; }} }}'
            )

        # Negative lookup checks against stripped per-op tables (must return nullptr).
        neg_checks = [
            "    { ElemwiseArgs a = {}; a.in_dtype = DATA_TYPE_INT8; a.bcast = ElemwiseBcast::_NN; if (and_select_kernel(a) != nullptr) return 10; }",
            "    { ElemwiseArgs a = {}; a.in_dtype = DATA_TYPE_BOOL; a.bcast = ElemwiseBcast::_NN; if (add_select_kernel(a) != nullptr) return 11; }",
            "    { ElemwiseArgs a = {}; a.in_dtype = DATA_TYPE_INT8; a.bcast = ElemwiseBcast::_NN; if (mod_select_kernel(a) != nullptr) return 12; }",
            "    { ElemwiseArgs a = {}; a.in_dtype = DATA_TYPE_FLOAT; a.bcast = ElemwiseBcast::_NN; if (div_select_kernel(a) != nullptr) return 13; }",
        ]
        if target in ("esp32s3", "esp32p4", "esp32s31"):
            # Pointer alignment gate: unaligned vector pointers must drop c_align to 0 (routing to _unaligned),
            # while scalar-side pointers in _N1/_1N and 8B-aligned s16_cmp outputs may keep c_align=1.
            neg_checks.extend(
                [
                    "    { ElemwiseArgs a = {}; a.in_dtype = DATA_TYPE_INT8; a.out_dtype = DATA_TYPE_INT8; a.bcast = ElemwiseBcast::_NN; a.output_element = reinterpret_cast<void *>(static_cast<uintptr_t>(1)); if ((elemwise_key_from_args(a, true) >> 4) != 0) return 20; }",
                    "    { ElemwiseArgs a = {}; a.in_dtype = DATA_TYPE_INT8; a.out_dtype = DATA_TYPE_INT8; a.bcast = ElemwiseBcast::_NN; a.input0_element = reinterpret_cast<const void *>(static_cast<uintptr_t>(1)); if ((elemwise_key_from_args(a, true) >> 4) != 0) return 21; }",
                    "    { ElemwiseArgs a = {}; a.in_dtype = DATA_TYPE_INT8; a.out_dtype = DATA_TYPE_INT8; a.bcast = ElemwiseBcast::_NN; a.input1_element = reinterpret_cast<const void *>(static_cast<uintptr_t>(1)); if ((elemwise_key_from_args(a, true) >> 4) != 0) return 22; }",
                    "    { ElemwiseArgs a = {}; a.in_dtype = DATA_TYPE_INT8; a.out_dtype = DATA_TYPE_INT8; a.bcast = ElemwiseBcast::_N1; a.input1_element = reinterpret_cast<const void *>(static_cast<uintptr_t>(1)); if ((elemwise_key_from_args(a, true) >> 4) != 1) return 23; }",
                    "    { ElemwiseArgs a = {}; a.in_dtype = DATA_TYPE_INT8; a.out_dtype = DATA_TYPE_INT8; a.bcast = ElemwiseBcast::_1N; a.input0_element = reinterpret_cast<const void *>(static_cast<uintptr_t>(1)); if ((elemwise_key_from_args(a, true) >> 4) != 1) return 24; }",
                    "    { ElemwiseArgs a = {}; a.in_dtype = DATA_TYPE_INT16; a.out_dtype = DATA_TYPE_BOOL; a.bcast = ElemwiseBcast::_NN; a.output_element = reinterpret_cast<void *>(static_cast<uintptr_t>(8)); if ((elemwise_key_from_args(a, true) >> 4) != 1) return 25; }",
                    "    { ElemwiseArgs a = {}; a.in_dtype = DATA_TYPE_INT16; a.out_dtype = DATA_TYPE_BOOL; a.bcast = ElemwiseBcast::_NN; a.output_element = reinterpret_cast<void *>(static_cast<uintptr_t>(4)); if ((elemwise_key_from_args(a, true) >> 4) != 0) return 26; }",
                ]
            )

        harness_src = f"""
#include "dl_elemwise_kernel.hpp"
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
{chr(10).join(neg_checks)}
    std::printf("OK: %zu/%zu boundary nodes hit stripped tables (%zu/%d rows)\\n",
                size_t({len(nodes)}), size_t({len(nodes)}), size_t({len(stripped_rows)}), {full_count});
    return 0;
}}
"""
        cpp_path = tdir / "elemwise_strip_harness.cpp"
        cpp_path.write_text(harness_src, encoding="utf-8")
        out = compile_and_run(
            cpp_path,
            tdir / "elemwise_strip_harness",
            target,
            [out_dir, STUB_DIR, ESP_DL_DIR / "dl", ESP_DL_DIR / "dl/base/kernel"],
            "elemwise_strip_harness",
        )
        print(f"  [{target:8s}] {out}")
