# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Host --strip selection & Python/C++ key parity verifier for base ``reduce``."""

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
from spec.rules.reduce import (
    OP_TO_BASE_NAME as REDUCE_OP_TO_BASE_NAME,
    OP_TYPES as REDUCE_OP_TYPES,
    _PIE_OPS as REDUCE_PIE_OPS,
    _S8_WIDE_LINEAR_OPS as REDUCE_S8_WIDE_LINEAR_OPS,
    _S8_WIDE_QUAD_OPS as REDUCE_S8_WIDE_QUAD_OPS,
    _coalesce_reduce_shapes,
    reduce_rules,
    reduce_select_tables,
    select_reduce_node_kernels,
)


def _reduce_normal_nodes() -> list[dict[str, Any]]:
    # Cover all 10 Reduce ops, s8/s16/f32, InnerReduce (ir) & InnerKeep (ik),
    # negative/multi/empty axes, aligned & unaligned inner_len, with normal red_count (wide=0).
    return [
        {"op_type": "ReduceSum", "quant_type": "S8", "dims": [2, 3, 16], "axes": [-1]},
        {"op_type": "ReduceSum", "quant_type": "S8", "dims": [2, 3, 13], "axes": [-1]},
        {"op_type": "ReduceSum", "quant_type": "S8", "dims": [2, 4, 16], "axes": [1]},
        {"op_type": "ReduceSum", "quant_type": "S8", "dims": [2, 4, 13], "axes": [1]},
        {
            "op_type": "ReduceSum",
            "quant_type": "S16",
            "dims": [2, 3, 11],
            "axes": [0, 1],
        },
        {"op_type": "ReduceMean", "quant_type": "S8", "dims": [1, 8, 16], "axes": [1]},
        {"op_type": "ReduceMean", "quant_type": "S16", "dims": [1, 4, 8], "axes": [-1]},
        {"op_type": "ReduceMean", "quant_type": "F32", "dims": [2, 4, 16], "axes": [1]},
        {"op_type": "ReduceMax", "quant_type": "S8", "dims": [2, 5, 13], "axes": [2]},
        {"op_type": "ReduceMax", "quant_type": "S16", "dims": [2, 5, 8], "axes": [1]},
        {
            "op_type": "ReduceMin",
            "quant_type": "S8",
            "dims": [2, 4, 16],
            "axes": [],
        },  # all axes -> ir
        {"op_type": "ReduceL1", "quant_type": "S8", "dims": [2, 3, 16], "axes": [1]},
        {"op_type": "ReduceL1", "quant_type": "S16", "dims": [2, 3, 7], "axes": [-1]},
        {
            "op_type": "ReduceL2",
            "quant_type": "S8",
            "dims": [2, 4, 16],
            "axes": [-1],
        },
        {"op_type": "ReduceL2", "quant_type": "S16", "dims": [2, 4, 7], "axes": [1]},
        {"op_type": "ReduceL2", "quant_type": "F32", "dims": [2, 4, 16], "axes": [1]},
        {
            "op_type": "ReduceSumSquare",
            "quant_type": "S8",
            "dims": [2, 4, 16],
            "axes": [0, 1],
        },
        {
            "op_type": "ReduceSumSquare",
            "quant_type": "S16",
            "dims": [2, 4, 8],
            "axes": [2],
        },
        {"op_type": "ReduceProd", "quant_type": "S8", "dims": [2, 4, 16], "axes": [1]},
        {
            "op_type": "ReduceLogSum",
            "quant_type": "S16",
            "dims": [2, 4, 8],
            "axes": [-1],
        },
        {
            "op_type": "ReduceLogSum",
            "quant_type": "S8",
            "dims": [2, 4, 13],
            "axes": [1],
        },
        {
            "op_type": "ReduceLogSumExp",
            "quant_type": "S8",
            "dims": [2, 4, 16],
            "axes": [1],
        },
        {
            "op_type": "ReduceLogSumExp",
            "quant_type": "F32",
            "dims": [2, 4, 16],
            "axes": [2],
        },
    ]


def _reduce_wide_boundary_nodes() -> list[dict[str, Any]]:
    # Exact hot/cold split threshold checks (limit -> wide=0, limit+1 -> wide=1) across PIE & C.
    return [
        # Quad IR: PIE 40-bit limit = 33,554,431 (2^25-1), C 32-bit limit = 131,071 (2^17-1)
        {
            "op_type": "ReduceSumSquare",
            "quant_type": "S8",
            "dims": [1, 131071],
            "axes": [-1],
        },
        {
            "op_type": "ReduceSumSquare",
            "quant_type": "S8",
            "dims": [1, 131072],
            "axes": [-1],
        },
        {
            "op_type": "ReduceSumSquare",
            "quant_type": "S8",
            "dims": [1, 33554431],
            "axes": [-1],
        },
        {
            "op_type": "ReduceSumSquare",
            "quant_type": "S8",
            "dims": [1, 33554432],
            "axes": [-1],
        },
        {
            "op_type": "ReduceSumSquare",
            "quant_type": "S8",
            "dims": [1, 33554433],
            "axes": [-1],
        },
        {
            "op_type": "ReduceL2",
            "quant_type": "S8",
            "dims": [1, 33554432],
            "axes": [-1],
        },
        # Quad IK: limit = 131,071 (2^17-1) on both PIE & C
        {
            "op_type": "ReduceSumSquare",
            "quant_type": "S8",
            "dims": [131071, 16],
            "axes": [0],
        },
        {
            "op_type": "ReduceSumSquare",
            "quant_type": "S8",
            "dims": [131072, 16],
            "axes": [0],
        },
        {
            "op_type": "ReduceSumSquare",
            "quant_type": "S8",
            "dims": [131072, 13],
            "axes": [0],
        },
        {"op_type": "ReduceL2", "quant_type": "S8", "dims": [131072, 16], "axes": [0]},
        {"op_type": "ReduceL2", "quant_type": "S8", "dims": [131072, 11], "axes": [0]},
        # Linear IR: PIE 40-bit never overflows (wide=0), C 32-bit limit = 16,777,215 (2^24-1)
        {
            "op_type": "ReduceSum",
            "quant_type": "S8",
            "dims": [1, 16777215],
            "axes": [-1],
        },
        {
            "op_type": "ReduceSum",
            "quant_type": "S8",
            "dims": [1, 16777216],
            "axes": [-1],
        },
        # Linear IK: limit = 16,777,215 (2^24-1) on both PIE & C
        {
            "op_type": "ReduceSum",
            "quant_type": "S8",
            "dims": [16777215, 16],
            "axes": [0],
        },
        {
            "op_type": "ReduceSum",
            "quant_type": "S8",
            "dims": [16777216, 16],
            "axes": [0],
        },
        {
            "op_type": "ReduceSum",
            "quant_type": "S8",
            "dims": [16777216, 13],
            "axes": [0],
        },
        {
            "op_type": "ReduceMean",
            "quant_type": "S8",
            "dims": [16777216, 16],
            "axes": [0],
        },
        {
            "op_type": "ReduceL1",
            "quant_type": "S8",
            "dims": [16777216, 16],
            "axes": [0],
        },
        {
            "op_type": "ReduceLogSum",
            "quant_type": "S8",
            "dims": [16777216, 13],
            "axes": [0],
        },
        # Ops / dtypes that never use wide cold kernels
        {
            "op_type": "ReduceMax",
            "quant_type": "S8",
            "dims": [16777216, 16],
            "axes": [0],
        },
        {
            "op_type": "ReduceSumSquare",
            "quant_type": "S16",
            "dims": [131072, 8],
            "axes": [0],
        },
    ]


def _reduce_boundary_nodes() -> list[dict[str, Any]]:
    return _reduce_normal_nodes() + _reduce_wide_boundary_nodes()


def verify(tmp: pathlib.Path) -> None:
    print(
        "=== [reduce] --strip selection & Python/C++ key parity (P4 / S31 / S3 / ESP32) ==="
    )
    select_tail = extract_cpp_tail(
        "dl/base/kernel/dl_reduce_kernel.cpp",
        "namespace dl {\nnamespace base {\n\nstruct dl_reduce_sel_row",
    )
    nodes = _reduce_boundary_nodes()
    covered_ops = {n["op_type"] for n in nodes}
    if covered_ops != set(REDUCE_OP_TYPES):
        raise AssertionError(
            f"reduce boundary nodes missing ops: {set(REDUCE_OP_TYPES) - covered_ops}"
        )

    dtype_map = {
        "S8": "DATA_TYPE_INT8",
        "S16": "DATA_TYPE_INT16",
        "F32": "DATA_TYPE_FLOAT",
    }
    bytes_map = {"S8": 1, "S16": 2, "F32": 4}

    for target in STRIP_TARGETS:
        # Guard per-op ALL_BASES resolution (1-to-1 with dl::base::Reduce* classes).
        for op in REDUCE_OP_TYPES:
            bname = REDUCE_OP_TO_BASE_NAME[op]
            if registry.module_base(op) != bname:
                raise AssertionError(
                    f"[{target}] Expected module_base({op!r}) == {bname!r}, got {registry.module_base(op)!r}"
                )
            if registry.base_legal_kernels(
                bname, target
            ) != registry.module_legal_kernels(op, target):
                raise AssertionError(
                    f"[{target}] base_legal_kernels({bname!r}) != module_legal_kernels({op!r})"
                )

        tdir = tmp / f"reduce_{target}"
        tdir.mkdir(parents=True, exist_ok=True)
        table_map = {
            op: CaptureRowMap(rows) for op, rows in reduce_select_tables(target).items()
        }

        # Verify noop_with_empty_axes=1 with empty axes returns []
        noop_ks = select_reduce_node_kernels(
            {
                "name": "reduce_noop",
                "op_type": "ReduceSum",
                "inputs": ["in_noop"],
                "attrs": {"quant_type": "S8", "axes": [], "noop_with_empty_axes": 1},
            },
            {},
            {"in_noop": {"dims": [2, 4, 16], "exponents": [-6]}},
            target,
            table_map=table_map,
        )
        if noop_ks:
            raise AssertionError(
                f"[{target}] Expected [] for noop_with_empty_axes=1, got {noop_ks}"
            )

        # Verify has_dims=False falls back conservatively and explicit rank-0 scalar returns []
        unk_ks = select_reduce_node_kernels(
            {
                "name": "reduce_unknown_dims",
                "op_type": "ReduceSum",
                "inputs": ["in_unk"],
                "attrs": {"quant_type": "S8", "axes": [-1]},
            },
            {},
            {"in_unk": {"dims": [], "has_dims": False}},
            target,
            table_map=table_map,
        )
        expected_unk = sorted(
            {
                str(r["fn"])
                for r in reduce_rules(target, op_filter="ReduceSum")
                if r["dtype"] == "s8"
            }
        )
        if unk_ks != expected_unk:
            raise AssertionError(
                f"[{target}] Expected conservative fallback {expected_unk} for has_dims=False, got {unk_ks}"
            )
        scalar_ks = select_reduce_node_kernels(
            {
                "name": "reduce_scalar",
                "op_type": "ReduceSum",
                "inputs": ["in_scalar"],
                "attrs": {"quant_type": "S8", "axes": []},
            },
            {},
            {"in_scalar": {"dims": [], "has_dims": True}},
            target,
            table_map=table_map,
        )
        if scalar_ks:
            raise AssertionError(
                f"[{target}] Expected [] for rank-0 scalar Reduce, got {scalar_ks}"
            )

        # Verify a normal static model strips ALL _s64 cold kernels.
        for idx, node in enumerate(_reduce_normal_nodes()):
            in_name = f"norm_in_{idx}"
            ks = select_reduce_node_kernels(
                {
                    "name": f"norm_{idx}",
                    "op_type": node["op_type"],
                    "inputs": [in_name],
                    "attrs": {
                        "quant_type": node["quant_type"],
                        "axes": list(node["axes"]),
                    },
                },
                {},
                {in_name: {"dims": list(node["dims"]), "exponents": [-6]}},
                target,
                table_map=table_map,
            )
            if any(k.endswith("_s64") for k in ks):
                raise AssertionError(
                    f"[{target}] Normal static node unexpectedly kept cold _s64 kernel: {node} -> {ks}"
                )

        mod_kernels: dict[str, set[str]] = {}
        expected_keys: list[int] = []
        expected_fns: list[str] = []
        cpp_cases: list[tuple[str, str, str, int, int, int]] = []

        for idx, node in enumerate(nodes):
            in_name = f"in_{idx}"
            op = node["op_type"]
            dims = list(node["dims"])
            axes = list(node["axes"])
            val_infos = {in_name: {"dims": dims, "exponents": [-6]}}
            nd = {
                "name": f"red_{idx}",
                "op_type": op,
                "inputs": [in_name],
                "attrs": {"quant_type": node["quant_type"], "axes": axes},
            }
            table_map[op].last_key = None
            ks = select_reduce_node_kernels(
                nd, {}, val_infos, target, table_map=table_map
            )
            if not ks or table_map[op].last_key is None:
                raise AssertionError(
                    f"[{target}] select_reduce_node_kernels returned empty for {node}"
                )
            mod_kernels.setdefault(op, set()).update(ks)
            expected_keys.append(table_map[op].last_key)
            expected_fns.append(ks[0])

            ndim = len(dims)
            rflags = [False] * ndim if axes else [True] * ndim
            for a in axes:
                ax = a + ndim if a < 0 else a
                if 0 <= ax < ndim:
                    rflags[ax] = True
            mode, inner_len = _coalesce_reduce_shapes(dims, rflags)
            red_count = 1
            for d, is_red in zip(dims, rflags):
                if is_red:
                    red_count *= d
            eb = bytes_map[node["quant_type"]]
            u = 16 // eb
            c_rem = (inner_len % u) * eb
            row_stride = (inner_len * eb) if mode == "ik" else 0
            cpp_cases.append(
                (op, node["quant_type"], mode, c_rem, row_stride, red_count)
            )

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
        for op in REDUCE_OP_TYPES:
            suffix = REDUCE_OP_TO_BASE_NAME[op]
            inc_path = select_dir / f"dl_{suffix}_select.inc"
            if not inc_path.is_file():
                raise AssertionError(
                    f"[{target}] Missing generated select inc {inc_path}"
                )
            rows_i, syms_i = parse_inc_symbols(inc_path)
            stripped_rows.extend(rows_i)
            sym_set.update(syms_i)
        syms = sorted(sym_set)
        full_count = len(reduce_rules(target))
        if len(stripped_rows) >= full_count:
            raise AssertionError(
                f"[{target}] Expected stripped rows ({len(stripped_rows)}) < full ({full_count})"
            )
        if not syms:
            raise AssertionError(f"[{target}] No kernel symbols found in {select_dir}")

        stub_decls = "\n".join(f"static void {sym}(void *) {{}}" for sym in syms)
        case_lines = []
        for idx, (
            (op, qt, mode, c_rem, row_stride, red_count),
            exp_key,
            exp_fn,
        ) in enumerate(zip(cpp_cases, expected_keys, expected_fns)):
            select_fn = f"{REDUCE_OP_TO_BASE_NAME[op]}_select_kernel"
            op_has_pie = "kReduceTargetHasPie" if op in REDUCE_PIE_OPS else "false"
            if op in REDUCE_S8_WIDE_LINEAR_OPS:
                ir_lim, ik_lim = "kS8LinearIrLimit", "kS8LinearIkLimit"
            elif op in REDUCE_S8_WIDE_QUAD_OPS:
                ir_lim, ik_lim = "kS8QuadIrLimit", "kS8QuadIkLimit"
            else:
                ir_lim, ik_lim = "INT32_MAX", "INT32_MAX"
            mode_enum = (
                "ReduceMode::InnerKeep" if mode == "ik" else "ReduceMode::InnerReduce"
            )
            case_lines.append(
                f"    {{ ReduceArgs a = {{}}; a.dtype = {dtype_map[qt]}; "
                f"a.reduce_mode = {mode_enum}; a.c_remainder = {c_rem}; a.row_stride = {row_stride}; "
                f"a.red_count = {red_count}; "
                f"const int got_key = reduce_key_from_args(a, {op_has_pie}, {ir_lim}, {ik_lim}); "
                f'if (got_key != 0x{exp_key:02x}) {{ std::fprintf(stderr, "KEY MISMATCH node {idx}: got=0x%02x expect=0x{exp_key:02x}\\n", got_key); return 2; }} '
                f"const reduce_kernel_fn_t got_fn = {select_fn}(a); "
                f'if (got_fn != reinterpret_cast<reduce_kernel_fn_t>(&{exp_fn})) {{ std::fprintf(stderr, "FN MISMATCH node {idx}: key=0x%02x expect={exp_fn}\\n", got_key); return 3; }} }}'
            )

        # Negative lookup checks against stripped per-op tables (must return nullptr).
        case_lines.extend(
            [
                "    { ReduceArgs a = {}; a.dtype = DATA_TYPE_FLOAT; a.reduce_mode = ReduceMode::InnerReduce; if (reduce_prod_select_kernel(a) != nullptr) return 10; }",
                "    { ReduceArgs a = {}; a.dtype = DATA_TYPE_INT8; a.reduce_mode = ReduceMode::NoOp; if (reduce_sum_select_kernel(a) != nullptr) return 11; }",
            ]
        )

        if target in ("esp32p4", "esp32s31", "esp32s3"):
            isa = "dl_tie728" if target == "esp32s3" else "dl_esp32p4"
            case_lines.extend(
                [
                    "    // Pointer alignment gate: unaligned input_element drops c_align to 0 for ir & ik;",
                    "    // unaligned output_element drops c_align to 0 for ik, while ir keeps c_align=1.",
                    f"    {{ ReduceArgs a = {{}}; a.dtype = DATA_TYPE_INT8; "
                    f"a.reduce_mode = ReduceMode::InnerReduce; a.c_remainder = 0; a.row_stride = 0; "
                    f"a.input_element = reinterpret_cast<const void *>(uintptr_t(0x1001)); "
                    f"a.output_element = reinterpret_cast<void *>(uintptr_t(0x2000)); "
                    f"if (reduce_sum_select_kernel(a) != reinterpret_cast<reduce_kernel_fn_t>(&{isa}_s8_reduce_ir_sum_unaligned)) return 4; "
                    f"a.input_element = reinterpret_cast<const void *>(uintptr_t(0x1000)); "
                    f"a.output_element = reinterpret_cast<void *>(uintptr_t(0x2001)); "
                    f"if (reduce_sum_select_kernel(a) != reinterpret_cast<reduce_kernel_fn_t>(&{isa}_s8_reduce_ir_sum_aligned)) return 5; }}",
                    f"    {{ ReduceArgs a = {{}}; a.dtype = DATA_TYPE_INT8; "
                    f"a.reduce_mode = ReduceMode::InnerKeep; a.c_remainder = 0; a.row_stride = 16; "
                    f"a.input_element = reinterpret_cast<const void *>(uintptr_t(0x1001)); "
                    f"a.output_element = reinterpret_cast<void *>(uintptr_t(0x2000)); "
                    f"if (reduce_sum_select_kernel(a) != reinterpret_cast<reduce_kernel_fn_t>(&{isa}_s8_reduce_ik_sum_unaligned)) return 6; "
                    f"a.input_element = reinterpret_cast<const void *>(uintptr_t(0x1000)); "
                    f"a.output_element = reinterpret_cast<void *>(uintptr_t(0x2001)); "
                    f"if (reduce_sum_select_kernel(a) != reinterpret_cast<reduce_kernel_fn_t>(&{isa}_s8_reduce_ik_sum_unaligned)) return 7; }}",
                ]
            )

        harness_src = f"""
#include "dl_reduce_kernel.hpp"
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
    std::printf("OK: %zu/%zu boundary nodes hit stripped tables (%zu/%d rows)\\n",
                size_t({len(nodes)}), size_t({len(nodes)}), size_t({len(stripped_rows)}), {full_count});
    return 0;
}}
"""
        cpp_path = tdir / "reduce_strip_harness.cpp"
        cpp_path.write_text(harness_src, encoding="utf-8")
        out = compile_and_run(
            cpp_path,
            tdir / "reduce_strip_harness",
            target,
            [out_dir, STUB_DIR, ESP_DL_DIR / "dl", ESP_DL_DIR / "dl/base/kernel"],
            "reduce_strip_harness",
        )
        print(f"  [{target:8s}] {out}")
