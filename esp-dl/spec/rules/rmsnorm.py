# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""RMSNormalization operator kernel selection rules and node feature extractor."""

from __future__ import annotations

from typing import Any

from .. import select_target

OP_TYPES: tuple[str, ...] = ("RMSNormalization",)

_DTYPE: dict[str, int] = {"s8": 0, "s16": 1, "f32": 2}
_ONNX_DTYPE_TO_KEY: dict[int, str] = {1: "f32", 3: "s8", 5: "s16"}


def _resolve_node_dtype(
    attrs: dict[str, Any],
    in0: dict[str, Any] | None,
) -> str:
    if in0 and "dtype" in in0:
        mapped = _ONNX_DTYPE_TO_KEY.get(int(in0["dtype"]))
        if mapped is not None:
            return mapped
    qt = str(attrs.get("quant_type", "S8")).upper()
    if "16" in qt:
        return "s16"
    if "FLOAT" in qt or "F32" in qt:
        return "f32"
    return "s8"


# ONNX / FlatBuffers TensorProto.DataType values relevant to scale weight dispatch.
_ONNX_DT_FLOAT = 1
_ONNX_DT_INT8 = 3
_ONNX_DT_INT16 = 5


def pack_rmsnorm_key(dtype: str, scale_f32: bool = False) -> int:
    sf = 1 if (scale_f32 and dtype != "f32") else 0
    return (_DTYPE[dtype] & 0x3) | (sf << 2)


def pack_rmsnorm_rule(rule: dict[str, Any]) -> int:
    return pack_rmsnorm_key(
        dtype=str(rule["dtype"]),
        scale_f32=bool(rule.get("scale_f32", False)),
    )


def _isa_prefix(target: str, dtype: str) -> str:
    if dtype in ("s8", "s16"):
        if target in ("esp32p4", "esp32s31"):
            return "dl_esp32p4"
        if target == "esp32s3":
            return "dl_tie728"
    return "dl_c"


def rmsnorm_rules(target: str, op_filter: str | None = None) -> list[dict[str, Any]]:
    cur_target = select_target(target)
    if op_filter is not None and op_filter not in OP_TYPES:
        return []

    rules: list[dict[str, Any]] = []
    for dtype in ("s8", "s16", "f32"):
        prefix = _isa_prefix(cur_target, dtype)
        rules.append(
            {
                "target": cur_target,
                "op": "RMSNormalization",
                "dtype": dtype,
                "scale_f32": False,
                "fn": f"{prefix}_{dtype}_rmsnorm",
            }
        )
        if dtype in ("s8", "s16"):
            rules.append(
                {
                    "target": cur_target,
                    "op": "RMSNormalization",
                    "dtype": dtype,
                    "scale_f32": True,
                    "fn": f"{prefix}_{dtype}_rmsnorm_f32w",
                }
            )
    return rules


def rmsnorm_select_rows(
    idf_target: str,
    active_kernels: set[str] | None = None,
) -> list[tuple[int, str]]:
    cur_target = select_target(idf_target)
    by_key: dict[int, str] = {}

    for r in rmsnorm_rules(cur_target):
        k = pack_rmsnorm_rule(r)
        fn = str(r["fn"])
        if k in by_key and by_key[k] != fn:
            raise ValueError(
                f"rmsnorm_rules: conflicting rules for key {k:#06x} on target {cur_target!r}"
            )
        by_key[k] = fn

    out: list[tuple[int, str]] = []
    for k in sorted(by_key):
        fn = by_key[k]
        if active_kernels is not None and fn not in active_kernels:
            continue
        out.append((k, fn))
    return out


def rmsnorm_legal_kernels(idf_target: str, op: str | None = None) -> set[str]:
    """Return legal RMSNormalization kernel names for idf_target."""
    cur_target = select_target(idf_target)
    return {str(r["fn"]) for r in rmsnorm_rules(cur_target, op_filter=op)}


def select_rmsnorm_node_kernels(
    nd: dict[str, Any],
    inits: dict[str, Any],
    val_infos: dict[str, Any],
    idf_target: str,
    row_map: dict[int, str] | None = None,
) -> list[str]:
    op = str(nd["op_type"])
    if op not in OP_TYPES:
        return []

    attrs = nd.get("attrs") or {}
    inputs = nd.get("inputs") or []
    in0 = (
        (val_infos.get(inputs[0]) or inits.get(inputs[0])) if len(inputs) >= 1 else None
    )
    dtype = _resolve_node_dtype(attrs, in0)

    if dtype == "f32":
        scale_variants: tuple[bool, ...] = (False,)
    else:
        scale_name = inputs[1] if len(inputs) >= 2 else ""
        scale_info = (
            (inits.get(scale_name) or val_infos.get(scale_name)) if scale_name else None
        )
        scale_dt = (
            int(scale_info["dtype"]) if (scale_info and "dtype" in scale_info) else 0
        )
        if scale_dt == _ONNX_DT_FLOAT:
            scale_variants = (True,)
        elif scale_dt in (_ONNX_DT_INT8, _ONNX_DT_INT16):
            scale_variants = (False,)
        else:
            # Unknown scale dtype (e.g., stripped metadata): conservatively keep both tracks.
            scale_variants = (False, True)

    cur_target = select_target(idf_target)
    if row_map is None:
        row_map = dict(rmsnorm_select_rows(cur_target))

    out: list[str] = []
    for scale_f32 in scale_variants:
        key = pack_rmsnorm_key(dtype, scale_f32=scale_f32)
        fn = row_map.get(key)
        if fn is None:
            raise ValueError(
                f"Node {nd.get('name')!r} ({op}): no RMSNorm kernel for key {key:#06x} "
                f"(target={cur_target}, dtype={dtype}, scale_f32={scale_f32})"
            )
        out.append(fn)
    return out
