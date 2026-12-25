# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""LpNormalization operator kernel selection rules and node feature extractor."""

from __future__ import annotations

from typing import Any

from .. import select_target

OP_TYPES: tuple[str, ...] = ("LpNormalization",)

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


_P_MAP: dict[int, int] = {1: 0, 2: 1}
_P_SFX: dict[int, str] = {1: "l1", 2: "l2"}
_MODE: dict[str, int] = {"ir": 0, "ik": 1}


def pack_lpnorm_key(dtype: str, p: int = 2, mode: str = "ir") -> int:
    d = _DTYPE[dtype] & 0x3
    pb = _P_MAP.get(int(p), 1) & 0x1
    mb = _MODE[mode] & 0x1
    return d | (pb << 2) | (mb << 3)


def pack_lpnorm_rule(rule: dict[str, Any]) -> int:
    return pack_lpnorm_key(
        dtype=str(rule["dtype"]),
        p=int(rule["p"]),
        mode=str(rule["mode"]),
    )


def _isa_prefix(target: str, dtype: str) -> str:
    if dtype in ("s8", "s16"):
        if target in ("esp32p4", "esp32s31"):
            return "dl_esp32p4"
        if target == "esp32s3":
            return "dl_tie728"
    return "dl_c"


def lpnorm_rules(target: str, op_filter: str | None = None) -> list[dict[str, Any]]:
    cur_target = select_target(target)
    if op_filter is not None and op_filter not in OP_TYPES:
        return []

    rules: list[dict[str, Any]] = []
    for dtype in ("s8", "s16", "f32"):
        prefix = _isa_prefix(cur_target, dtype)
        for mode in ("ir", "ik"):
            for p in (1, 2):
                p_sfx = _P_SFX[p]
                rules.append(
                    {
                        "target": cur_target,
                        "op": "LpNormalization",
                        "dtype": dtype,
                        "p": p,
                        "mode": mode,
                        "fn": f"{prefix}_{dtype}_lpnorm_{mode}_{p_sfx}",
                    }
                )
    return rules


def lpnorm_select_rows(
    idf_target: str,
    active_kernels: set[str] | None = None,
) -> list[tuple[int, str]]:
    cur_target = select_target(idf_target)
    by_key: dict[int, str] = {}

    for r in lpnorm_rules(cur_target):
        k = pack_lpnorm_rule(r)
        fn = str(r["fn"])
        if k in by_key and by_key[k] != fn:
            raise ValueError(
                f"lpnorm_rules: conflicting rules for key {k:#06x} on target {cur_target!r}"
            )
        by_key[k] = fn

    out: list[tuple[int, str]] = []
    for k in sorted(by_key):
        fn = by_key[k]
        if active_kernels is not None and fn not in active_kernels:
            continue
        out.append((k, fn))
    return out


def lpnorm_legal_kernels(idf_target: str, op: str | None = None) -> set[str]:
    """Return legal LpNormalization kernel names for idf_target."""
    cur_target = select_target(idf_target)
    return {str(r["fn"]) for r in lpnorm_rules(cur_target, op_filter=op)}


def _tensor_dims(info: dict[str, Any] | None) -> list[int] | None:
    """Return known tensor dims (including [] for explicit rank-0 scalars), or None if unknown."""
    if not info or "dims" not in info or not info.get("has_dims", True):
        return None
    dims = info["dims"]
    if dims is None:
        return None
    return [int(d) for d in dims]


def select_lpnorm_node_kernels(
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

    p_val = int(attrs.get("p", 2))
    if p_val not in (1, 2):
        p_val = 2

    cur_target = select_target(idf_target)
    if row_map is None:
        row_map = dict(lpnorm_select_rows(cur_target))

    in_dims = _tensor_dims(in0)
    if in_dims is None or any(d <= 0 for d in in_dims):
        return sorted(
            {
                str(r["fn"])
                for r in lpnorm_rules(cur_target, op_filter=op)
                if r["dtype"] == dtype and int(r["p"]) == p_val
            }
        )

    ndim = len(in_dims)
    if ndim == 0:
        return []
    raw_axis = int(attrs.get("axis", -1))
    pos_axis = raw_axis + ndim if raw_axis < 0 else raw_axis

    inner_stride = 1
    if 0 <= pos_axis < ndim:
        for d in in_dims[pos_axis + 1 :]:
            inner_stride *= d

    mode = "ik" if inner_stride > 1 else "ir"
    key = pack_lpnorm_key(dtype, p_val, mode)
    fn = row_map.get(key)
    if fn is None:
        raise ValueError(
            f"Node {nd.get('name')!r} ({op}): no LpNorm kernel for key {key:#06x} "
            f"(target={cur_target}, dtype={dtype}, p={p_val}, mode={mode})"
        )
    return [fn]
