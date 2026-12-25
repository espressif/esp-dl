# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Reduce operator kernel selection rules and node feature extractor."""

from __future__ import annotations

from typing import Any

from .. import select_target

OP_TYPES: tuple[str, ...] = (
    "ReduceSum",
    "ReduceMean",
    "ReduceMax",
    "ReduceMin",
    "ReduceL1",
    "ReduceL2",
    "ReduceSumSquare",
    "ReduceProd",
    "ReduceLogSum",
    "ReduceLogSumExp",
)

# Canonical snake_case base names aligned 1-to-1 with dl::base::Reduce* classes.
OP_TO_BASE_NAME: dict[str, str] = {
    "ReduceSum": "reduce_sum",
    "ReduceMean": "reduce_mean",
    "ReduceMax": "reduce_max",
    "ReduceMin": "reduce_min",
    "ReduceL1": "reduce_l1",
    "ReduceL2": "reduce_l2",
    "ReduceSumSquare": "reduce_sum_square",
    "ReduceProd": "reduce_prod",
    "ReduceLogSum": "reduce_log_sum",
    "ReduceLogSumExp": "reduce_log_sum_exp",
}
BASE_NAME_TO_OP: dict[str, str] = {v: k for k, v in OP_TO_BASE_NAME.items()}
BASE_NAMES: tuple[str, ...] = tuple(OP_TO_BASE_NAME[op] for op in OP_TYPES)

_OP_SUFFIX: dict[str, str] = {
    "ReduceSum": "sum",
    "ReduceMean": "mean",
    "ReduceMax": "max",
    "ReduceMin": "min",
    "ReduceL1": "l1",
    "ReduceL2": "l2",
    "ReduceSumSquare": "sum_sq",
    "ReduceProd": "prod",
    "ReduceLogSum": "log_sum",
    "ReduceLogSumExp": "log_sum_exp",
}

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


_MODE: dict[str, int] = {"ir": 0, "ik": 1}

_PIE_OPS = frozenset(
    {
        "ReduceSum",
        "ReduceMean",
        "ReduceMax",
        "ReduceMin",
        "ReduceL1",
        "ReduceL2",
        "ReduceSumSquare",
        "ReduceLogSum",
    }
)

# s8 accumulator overflow limits (max red_count safe for the hot kernel):
# - Linear ops (Sum, Mean, L1, LogSum): |x| <= 128 -> int32 safe up to 2^24 - 1 = 16,777,215;
#   40-bit PIE IR accumulator (XACC/ACCX) holds 128 * (2^31 - 1) < 2^39 - 1, so no cold kernel needed.
# - Quadratic ops (L2, SumSquare): x^2 <= 16,384 -> int32 safe up to 2^17 - 1 = 131,071;
#   40-bit PIE IR accumulator safe up to 2^25 - 1 = 33,554,431.
_S8_WIDE_LINEAR_OPS = frozenset({"ReduceSum", "ReduceMean", "ReduceL1", "ReduceLogSum"})
_S8_WIDE_QUAD_OPS = frozenset({"ReduceL2", "ReduceSumSquare"})
_S8_LINEAR_I32_LIMIT = (1 << 24) - 1
_S8_QUAD_I32_LIMIT = (1 << 17) - 1
_S8_QUAD_I40_LIMIT = (1 << 25) - 1


def pack_reduce_key(
    dtype: str,
    mode: str,
    c_align: int | bool = 0,
    wide: int | bool = 0,
) -> int:
    """Pack per-operator 5-bit reduce selection key: dtype:2 | (mode:1 << 2) | (c_align:1 << 3) | (wide:1 << 4)."""
    d = _DTYPE[dtype]
    m = _MODE[mode]
    ca = int(c_align) & 0x1
    w = int(wide) & 0x1
    return (d & 0x3) | ((m & 0x1) << 2) | (ca << 3) | (w << 4)


def pack_reduce_rule(rule: dict[str, Any]) -> int:
    return pack_reduce_key(
        dtype=str(rule["dtype"]),
        mode=str(rule["mode"]),
        c_align=int(rule.get("c_align", 0)),
        wide=int(rule.get("wide", 0)),
    )


def _pie_prefix(target: str, op: str, dtype: str) -> str | None:
    if dtype not in ("s8", "s16") or op not in _PIE_OPS:
        return None
    if target in ("esp32p4", "esp32s31"):
        return "dl_esp32p4"
    if target == "esp32s3":
        return "dl_tie728"
    return None


def _s8_wide_limit(target: str, op: str, mode: str) -> int | None:
    """Return max red_count safe for the hot s8 kernel, or None if no wide cold kernel exists."""
    has_pie = _pie_prefix(target, op, "s8") is not None
    if op in _S8_WIDE_LINEAR_OPS:
        if has_pie and mode == "ir":
            return None
        return _S8_LINEAR_I32_LIMIT
    if op in _S8_WIDE_QUAD_OPS:
        if has_pie and mode == "ir":
            return _S8_QUAD_I40_LIMIT
        return _S8_QUAD_I32_LIMIT
    return None


def reduce_rules(target: str, op_filter: str | None = None) -> list[dict[str, Any]]:
    cur_target = select_target(target)
    ops_to_iter = (op_filter,) if op_filter is not None else OP_TYPES
    rules: list[dict[str, Any]] = []

    for op in ops_to_iter:
        op_sfx = _OP_SUFFIX[op]
        for dtype in ("s8", "s16", "f32"):
            isa_prefix = _pie_prefix(cur_target, op, dtype)
            for mode in ("ir", "ik"):
                if isa_prefix is not None:
                    rules.append(
                        {
                            "target": cur_target,
                            "op": op,
                            "dtype": dtype,
                            "mode": mode,
                            "c_align": 0,
                            "wide": 0,
                            "fn": f"{isa_prefix}_{dtype}_reduce_{mode}_{op_sfx}_unaligned",
                        }
                    )
                    rules.append(
                        {
                            "target": cur_target,
                            "op": op,
                            "dtype": dtype,
                            "mode": mode,
                            "c_align": 1,
                            "wide": 0,
                            "fn": f"{isa_prefix}_{dtype}_reduce_{mode}_{op_sfx}_aligned",
                        }
                    )
                else:
                    rules.append(
                        {
                            "target": cur_target,
                            "op": op,
                            "dtype": dtype,
                            "mode": mode,
                            "c_align": 0,
                            "wide": 0,
                            "fn": f"dl_c_{dtype}_reduce_{mode}_{op_sfx}",
                        }
                    )

                if dtype == "s8" and _s8_wide_limit(cur_target, op, mode) is not None:
                    if isa_prefix is not None:
                        rules.append(
                            {
                                "target": cur_target,
                                "op": op,
                                "dtype": dtype,
                                "mode": mode,
                                "c_align": 0,
                                "wide": 1,
                                "fn": f"{isa_prefix}_s8_reduce_{mode}_{op_sfx}_unaligned_s64",
                            }
                        )
                        rules.append(
                            {
                                "target": cur_target,
                                "op": op,
                                "dtype": dtype,
                                "mode": mode,
                                "c_align": 1,
                                "wide": 1,
                                "fn": f"{isa_prefix}_s8_reduce_{mode}_{op_sfx}_aligned_s64",
                            }
                        )
                    else:
                        rules.append(
                            {
                                "target": cur_target,
                                "op": op,
                                "dtype": dtype,
                                "mode": mode,
                                "c_align": 0,
                                "wide": 1,
                                "fn": f"dl_c_s8_reduce_{mode}_{op_sfx}_s64",
                            }
                        )

    return rules


def reduce_select_tables(
    idf_target: str,
    active_kernels: set[str] | None = None,
) -> dict[str, list[tuple[int, str]]]:
    """Return 10 per-operator sorted (5-bit key, fn_name) tables for idf_target."""
    cur_target = select_target(idf_target)
    by_op: dict[str, dict[int, str]] = {op: {} for op in OP_TYPES}

    for r in reduce_rules(cur_target):
        op = str(r["op"])
        k = pack_reduce_rule(r)
        fn = str(r["fn"])
        op_map = by_op[op]
        if k in op_map and op_map[k] != fn:
            raise ValueError(
                f"reduce_rules: conflicting rules for op={op!r} key={k:#04x} on target {cur_target!r}"
            )
        op_map[k] = fn

    out: dict[str, list[tuple[int, str]]] = {}
    for op in OP_TYPES:
        op_map = by_op[op]
        rows: list[tuple[int, str]] = []
        for k in sorted(op_map):
            fn = op_map[k]
            if active_kernels is not None and fn not in active_kernels:
                continue
            rows.append((k, fn))
        out[op] = rows
    return out


def reduce_legal_kernels(idf_target: str, op: str | None = None) -> set[str]:
    """Return legal Reduce kernel names for idf_target (optionally scoped to op)."""
    cur_target = select_target(idf_target)
    return {str(r["fn"]) for r in reduce_rules(cur_target, op_filter=op)}


def _coalesce_reduce_shapes(
    in_shape: list[int],
    rflags: list[bool],
) -> tuple[str, int]:
    """Mirror C++ ReduceBase::Impl::fill_default_args dimension stripping and coalescing.

    Returns (mode, inner_len) where mode is 'ir' or 'ik'.
    """
    m_shape: list[int] = []
    m_is_red: list[bool] = []

    for dim, is_red in zip(in_shape, rflags):
        d = int(dim)
        if d <= 1:
            continue
        if m_shape and m_is_red[-1] == is_red:
            m_shape[-1] *= d
        else:
            m_shape.append(d)
            m_is_red.append(is_red)

    if not m_shape:
        m_shape = [1]
        m_is_red = [True]

    mode = "ir" if m_is_red[-1] else "ik"
    inner_len = m_shape[-1]
    return mode, inner_len


def _tensor_dims(info: dict[str, Any] | None) -> list[int] | None:
    """Return known tensor dims (including [] for explicit rank-0 scalars), or None if unknown."""
    if not info or "dims" not in info or not info.get("has_dims", True):
        return None
    dims = info["dims"]
    if dims is None:
        return None
    return [int(d) for d in dims]


def select_reduce_node_kernels(
    nd: dict[str, Any],
    inits: dict[str, Any],
    val_infos: dict[str, Any],
    idf_target: str,
    table_map: dict[str, dict[int, str]] | None = None,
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

    cur_target = select_target(idf_target)
    if table_map is None:
        table_map = {
            op_name: dict(rows)
            for op_name, rows in reduce_select_tables(cur_target).items()
        }

    axes_list: list[int] | None = None
    if len(inputs) >= 2 and inputs[1]:
        ax_t = inits.get(inputs[1])
        if ax_t is not None and "int_data" in ax_t:
            axes_list = [int(x) for x in ax_t["int_data"]]
        elif ax_t is not None and ax_t.get("dims") == [0]:
            axes_list = []
    elif "axes" in attrs:
        raw_ax = attrs["axes"]
        axes_list = (
            [int(x) for x in raw_ax]
            if isinstance(raw_ax, (list, tuple))
            else [int(raw_ax)]
        )
    else:
        axes_list = []

    in_dims = _tensor_dims(in0)
    if in_dims is None or any(d <= 0 for d in in_dims) or axes_list is None:
        return sorted(
            {
                str(r["fn"])
                for r in reduce_rules(cur_target, op_filter=op)
                if r["dtype"] == dtype
            }
        )

    ndim = len(in_dims)
    noop_with_empty_axes = int(attrs.get("noop_with_empty_axes", 0))

    rflags = [False] * ndim
    if len(axes_list) > 0:
        for a in axes_list:
            axis = a + ndim if a < 0 else a
            if 0 <= axis < ndim:
                rflags[axis] = True
    elif not noop_with_empty_axes:
        rflags = [True] * ndim

    if not any(rflags):
        return []

    mode, inner_len = _coalesce_reduce_shapes(in_dims, rflags)
    red_count = 1
    for d, is_red in zip(in_dims, rflags):
        if is_red:
            red_count *= d
    lanes = 16 if dtype == "s8" else (8 if dtype == "s16" else 4)
    has_pie = _pie_prefix(cur_target, op, dtype) is not None
    # Static c_align assumes standard 16-byte aligned model buffers at runtime:
    #   - parameters: FlatBuffers `force_align: 16` (fbs_model)
    #   - activations: MemoryManager 16B-aligned arena/slots
    # Runtime `reduce_select_kernel()` also checks 16B pointer alignment on input/output buffers.
    # If an unaligned custom buffer is passed into a stripped build, runtime selects c_align=0
    # and logs `no <Op> kernel for packed key ...`. If any alignment owner above ever relaxes
    # 16B alignment, this resolver must emit both c_align=0 and c_align=1 keys.
    c_align = 1 if (has_pie and inner_len % lanes == 0) else 0
    wide_limit = _s8_wide_limit(cur_target, op, mode) if dtype == "s8" else None
    wide = 1 if (wide_limit is not None and red_count > wide_limit) else 0

    key = pack_reduce_key(dtype, mode, c_align, wide)
    fn = table_map[op].get(key)
    if fn is None:
        raise ValueError(
            f"Node {nd.get('name')!r} ({op}): no Reduce kernel for key {key:#04x} "
            f"(target={cur_target}, op={op}, dtype={dtype}, mode={mode}, c_align={c_align}, wide={wide})"
        )
    return [fn]
