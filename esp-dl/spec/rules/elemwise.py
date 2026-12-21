# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Element-wise binary operator kernel selection rules and node feature extractor."""

from __future__ import annotations

import math
from typing import Any

from .. import select_target

OP_TYPES: tuple[str, ...] = (
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow",
    "Mod",
    "Equal",
    "Greater",
    "GreaterOrEqual",
    "Less",
    "LessOrEqual",
    "And",
    "Or",
    "Xor",
    "Min",
    "Max",
)

# Canonical snake_case base names aligned 1-to-1 with dl::base::<Op> classes.
OP_TO_BASE_NAME: dict[str, str] = {
    "Add": "add",
    "Sub": "sub",
    "Mul": "mul",
    "Div": "div",
    "Pow": "pow",
    "Mod": "mod",
    "Equal": "equal",
    "Greater": "greater",
    "GreaterOrEqual": "greater_or_equal",
    "Less": "less",
    "LessOrEqual": "less_or_equal",
    "And": "and",
    "Or": "or",
    "Xor": "xor",
    "Min": "min",
    "Max": "max",
}
BASE_NAME_TO_OP: dict[str, str] = {v: k for k, v in OP_TO_BASE_NAME.items()}
BASE_NAMES: tuple[str, ...] = tuple(OP_TO_BASE_NAME[op] for op in OP_TYPES)

# 14 physical kernel tables emitted into select/dl_<op>_select.inc
# (Less / LessOrEqual reuse Greater / GreaterOrEqual via operand swap).
PHYSICAL_OPS: tuple[str, ...] = (
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow",
    "Mod",
    "Equal",
    "Greater",
    "GreaterOrEqual",
    "And",
    "Or",
    "Xor",
    "Min",
    "Max",
)

_DTYPE: dict[str, int] = {"s8": 0, "s16": 1, "f32": 2, "bool": 3}

# ONNX / FlatBuffers TensorProto.DataType -> elemwise key dtype string
_ONNX_DTYPE_TO_KEY: dict[int, str] = {
    1: "f32",  # DATA_TYPE_FLOAT
    3: "s8",  # DATA_TYPE_INT8
    5: "s16",  # DATA_TYPE_INT16
    9: "bool",  # DATA_TYPE_BOOL
}

_BCAST: dict[str, int] = {
    "n_n": 0,
    "n_1": 1,
    "1_n": 2,
}

_COMMUTATIVE_OPS = frozenset({"Add", "Mul", "Equal", "And", "Or", "Xor", "Min", "Max"})
_VARIADIC_OPS = frozenset({"Min", "Max"})
_CANONICAL_CMP_OP: dict[str, str] = {
    "Less": "Greater",
    "LessOrEqual": "GreaterOrEqual",
}
_NON_COMMUTATIVE_OPS = frozenset(
    {"Sub", "Div", "Pow", "Mod", "Greater", "GreaterOrEqual"}
)
_LOGICAL_OPS = frozenset({"And", "Or", "Xor"})
_FLOAT_SUPPORTED_OPS = frozenset(
    {
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Pow",
        "Mod",
        "Equal",
        "Greater",
        "GreaterOrEqual",
        "Min",
        "Max",
    }
)

_PIE_OPS = frozenset(
    {
        "Add",
        "Sub",
        "Mul",
        "Equal",
        "Greater",
        "GreaterOrEqual",
        "And",
        "Or",
        "Xor",
        "Min",
        "Max",
    }
)


def pack_elemwise_key(
    dtype: str,
    bcast: str,
    c_align: int | bool = 0,
) -> int:
    """Pack per-operator 5-bit elemwise selection key: dtype:2 | (bcast:2 << 2) | (c_align:1 << 4)."""
    d = _DTYPE[dtype]
    b = _BCAST[bcast]
    ca = int(c_align) & 0x1
    return (d & 0x3) | ((b & 0x3) << 2) | (ca << 4)


def pack_elemwise_rule(rule: dict[str, Any]) -> int:
    return pack_elemwise_key(
        dtype=str(rule["dtype"]),
        bcast=str(rule["bcast"]),
        c_align=int(rule.get("c_align", 0)),
    )


def _op_rules_group(op: str) -> tuple[str, ...]:
    return (_CANONICAL_CMP_OP.get(op, op),)


def _pie_prefix(target: str, op: str, dtype: str) -> str | None:
    if dtype not in ("s8", "s16", "bool") or op not in _PIE_OPS:
        return None
    if target in ("esp32p4", "esp32s31"):
        return "dl_esp32p4"
    if target == "esp32s3":
        return "dl_tie728"
    return None


def elemwise_rules(target: str, op_filter: str | None = None) -> list[dict[str, Any]]:
    cur_target = select_target(target)
    ops_to_iter = (
        _op_rules_group(op_filter)
        if op_filter is not None
        else tuple(op for op in OP_TYPES if op not in _CANONICAL_CMP_OP)
    )
    rules: list[dict[str, Any]] = []

    for op in ops_to_iter:
        op_lower = op.lower()
        if op in _LOGICAL_OPS:
            dtypes: tuple[str, ...] = ("bool",)
        elif op in _FLOAT_SUPPORTED_OPS:
            dtypes = ("s8", "s16", "f32")
        else:
            dtypes = ("s8", "s16")
        bcasts = ("n_n", "n_1", "1_n") if op in _NON_COMMUTATIVE_OPS else ("n_n", "n_1")

        for dtype in dtypes:
            isa_prefix = _pie_prefix(cur_target, op, dtype)
            for bcast in bcasts:
                if isa_prefix is not None:
                    # PIE target: c_align=0 uses PIE _unaligned (handles d0 < VLEN via internal remainder),
                    #             c_align=1 uses PIE aligned. No C fallback kernel needed.
                    rules.append(
                        {
                            "target": cur_target,
                            "op": op,
                            "dtype": dtype,
                            "bcast": bcast,
                            "c_align": 0,
                            "fn": f"{isa_prefix}_{dtype}_{op_lower}_{bcast}_unaligned",
                        }
                    )
                    rules.append(
                        {
                            "target": cur_target,
                            "op": op,
                            "dtype": dtype,
                            "bcast": bcast,
                            "c_align": 1,
                            "fn": f"{isa_prefix}_{dtype}_{op_lower}_{bcast}",
                        }
                    )
                else:
                    # Non-PIE target or f32 / Div / Pow / Mod: C kernel
                    rules.append(
                        {
                            "target": cur_target,
                            "op": op,
                            "dtype": dtype,
                            "bcast": bcast,
                            "c_align": 0,
                            "fn": f"dl_c_{dtype}_{op_lower}_{bcast}",
                        }
                    )

    return rules


def elemwise_select_tables(
    idf_target: str,
    active_kernels: set[str] | None = None,
) -> dict[str, list[tuple[int, str]]]:
    """Return 14 per-operator sorted (5-bit key, fn_name) tables for idf_target."""
    cur_target = select_target(idf_target)
    by_op: dict[str, dict[int, str]] = {op: {} for op in PHYSICAL_OPS}

    for r in elemwise_rules(cur_target):
        op = str(r["op"])
        k = pack_elemwise_rule(r)
        fn = str(r["fn"])
        op_map = by_op[op]
        if k in op_map and op_map[k] != fn:
            raise ValueError(
                f"elemwise_rules: conflicting rules for op={op!r} key={k:#04x} on target {cur_target!r}"
            )
        op_map[k] = fn

    out: dict[str, list[tuple[int, str]]] = {}
    for op in PHYSICAL_OPS:
        op_map = by_op[op]
        rows: list[tuple[int, str]] = []
        for k in sorted(op_map):
            fn = op_map[k]
            if active_kernels is not None and fn not in active_kernels:
                continue
            rows.append((k, fn))
        out[op] = rows
    return out


def elemwise_legal_kernels(idf_target: str, op: str | None = None) -> set[str]:
    """Return legal element-wise kernel names for idf_target (optionally scoped to op)."""
    cur_target = select_target(idf_target)
    return {str(r["fn"]) for r in elemwise_rules(cur_target, op_filter=op)}


def _broadcast_shapes(shapes: list[list[int]]) -> list[int]:
    out = list(shapes[0])
    for shape in shapes[1:]:
        ndim = max(len(out), len(shape))
        p0 = ndim - len(out)
        p1 = ndim - len(shape)
        out = [
            max(
                1 if k < p0 else int(out[k - p0]),
                1 if k < p1 else int(shape[k - p1]),
            )
            for k in range(ndim)
        ]
    return out


def _coalesce_elemwise_shapes(
    in0_shape: list[int],
    in1_shape: list[int],
    out_shape: list[int] | None = None,
) -> tuple[int, int, int]:
    """Mirror C++ ElemwiseBase::Impl::fill_default_args dimension stripping and mask coalescing.

    Returns (output_d0, input0_d0, input1_d0).
    """
    if out_shape is None:
        out_shape = _broadcast_shapes([in0_shape, in1_shape])

    ndim = len(out_shape)
    in0_pad = ndim - len(in0_shape)
    in1_pad = ndim - len(in1_shape)

    c_out: list[int] = []
    c_masks: list[int] = []
    for k in range(ndim):
        o = int(out_shape[k])
        if o <= 1:
            continue
        a = 1 if k < in0_pad else int(in0_shape[k - in0_pad])
        b = 1 if k < in1_pad else int(in1_shape[k - in1_pad])
        mask = (1 if a > 1 else 0) | (2 if b > 1 else 0)
        if c_out and c_masks[-1] == mask:
            c_out[-1] *= o
        else:
            c_out.append(o)
            c_masks.append(mask)

    if not c_out:
        return 1, 1, 1

    output_d0 = c_out[-1]
    m_last = c_masks[-1]
    input0_d0 = output_d0 if (m_last & 1) else 1
    input1_d0 = output_d0 if (m_last & 2) else 1
    return output_d0, input0_d0, input1_d0


def _resolve_node_dtype(
    op: str,
    attrs: dict[str, Any],
    in_infos: list[dict[str, Any] | None],
) -> str:
    """Resolve kernel dtype key from operator family, input tensor dtype, and quant_type fallback."""
    if op in _LOGICAL_OPS:
        return "bool"

    for tensor_info in in_infos:
        if tensor_info and "dtype" in tensor_info:
            mapped = _ONNX_DTYPE_TO_KEY.get(int(tensor_info["dtype"]))
            if mapped is not None:
                return mapped

    qt = str(attrs.get("quant_type", "S8")).upper()
    if "16" in qt:
        return "s16"
    if "FLOAT" in qt or "F32" in qt:
        return "f32"
    return "s8"


def _select_pair_kernel(
    op: str,
    dtype: str,
    in0_dims: list[int],
    in1_dims: list[int],
    out_dims: list[int] | None,
    cur_target: str,
    table_map: dict[str, dict[int, str]],
    node_name: Any,
) -> str:
    output_d0, in0_d0, in1_d0 = _coalesce_elemwise_shapes(in0_dims, in1_dims, out_dims)

    eff_op = op
    if eff_op in _CANONICAL_CMP_OP:
        in0_d0, in1_d0 = in1_d0, in0_d0
        eff_op = _CANONICAL_CMP_OP[eff_op]
    elif in0_d0 == 1 and in1_d0 > 1 and eff_op in _COMMUTATIVE_OPS:
        in0_d0, in1_d0 = in1_d0, in0_d0

    if in1_d0 == 1:
        bcast = "n_1"
    elif in0_d0 == 1:
        bcast = "1_n"
    else:
        bcast = "n_n"

    lanes = 16 if dtype in ("s8", "bool") else (8 if dtype == "s16" else 4)
    has_pie = _pie_prefix(cur_target, eff_op, dtype) is not None
    # Static c_align assumes standard 16-byte aligned model buffers at runtime:
    #   - parameters: FlatBuffers `force_align: 16` (fbs_model)
    #   - activations: MemoryManager 16B-aligned arena/slots
    # Runtime `elemwise_key_from_args()` also checks `elemwise_ptrs_aligned(args)` (16B vector inputs/outputs,
    # 8B output for s16->bool). If an unaligned custom buffer is passed into a stripped build, runtime selects
    # c_align=0 and logs `no <Op> kernel for packed key ...`. If any alignment owner above ever relaxes 16B
    # alignment, this resolver must emit both c_align=0 and c_align=1 keys.
    c_align = 1 if (has_pie and output_d0 % lanes == 0) else 0

    key = pack_elemwise_key(dtype, bcast, c_align)
    fn = table_map[eff_op].get(key)
    if fn is None:
        raise ValueError(
            f"Node {node_name!r} ({op}): no Elemwise kernel for key {key:#04x} "
            f"(target={cur_target}, eff_op={eff_op}, dtype={dtype}, bcast={bcast}, c_align={c_align})"
        )
    return fn


def _default_variadic_anchor(all_dims: list[list[int]], out_shape: list[int]) -> int:
    """Mirror C++ Elementwise::select_variadic_anchor (non-aliased fallback)."""
    k_last = len(out_shape) - 1
    while k_last >= 0 and out_shape[k_last] <= 1:
        k_last -= 1
    if k_last < 0:
        return 0

    out_ndim = len(out_shape)
    for i, dims in enumerate(all_dims):
        in_idx = k_last - (out_ndim - len(dims))
        if in_idx >= 0 and dims[in_idx] > 1:
            return i
    return 0


def _tensor_dims(info: dict[str, Any] | None) -> list[int] | None:
    """Return known tensor dims (including [] for explicit rank-0 scalars), or None if unknown."""
    if not info or "dims" not in info or not info.get("has_dims", True):
        return None
    dims = info["dims"]
    if dims is None:
        return None
    return [int(d) for d in dims]


def select_elemwise_node_kernels(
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
    in_infos = [(val_infos.get(name) or inits.get(name)) for name in inputs]

    # Single-input variadic Min/Max copies via TensorBase::assign without invoking any elemwise kernel.
    if op in _VARIADIC_OPS and len(inputs) == 1:
        return []

    dtype = _resolve_node_dtype(op, attrs, in_infos)

    cur_target = select_target(idf_target)
    if table_map is None:
        table_map = {
            phys_op: dict(rows)
            for phys_op, rows in elemwise_select_tables(cur_target).items()
        }

    def _fallback_all_for_dtype() -> list[str]:
        return sorted(
            {
                str(r["fn"])
                for r in elemwise_rules(cur_target, op_filter=op)
                if r["dtype"] == dtype
            }
        )

    if op in _VARIADIC_OPS and len(inputs) >= 3:
        all_dims_opt = [_tensor_dims(info) for info in in_infos]
        if any(d is None for d in all_dims_opt):
            return _fallback_all_for_dtype()

        all_dims = [d for d in all_dims_opt if d is not None]
        out_shape = _broadcast_shapes(all_dims)
        out_elems = math.prod(out_shape) if out_shape else 1

        # Include both the non-aliased default anchor and any full-size input that
        # the memory planner may alias in-place with output at runtime.
        anchors = {_default_variadic_anchor(all_dims, out_shape)}
        for i, dims in enumerate(all_dims):
            if (math.prod(dims) if dims else 1) >= out_elems:
                anchors.add(i)

        kernels: set[str] = set()
        for anchor in anchors:
            first_other = 1 if anchor == 0 else 0
            kernels.add(
                _select_pair_kernel(
                    op,
                    dtype,
                    all_dims[anchor],
                    all_dims[first_other],
                    out_shape,
                    cur_target,
                    table_map,
                    nd.get("name"),
                )
            )
            for i in range(len(all_dims)):
                if i != anchor and i != first_other:
                    kernels.add(
                        _select_pair_kernel(
                            op,
                            dtype,
                            out_shape,
                            all_dims[i],
                            out_shape,
                            cur_target,
                            table_map,
                            nd.get("name"),
                        )
                    )
        return sorted(kernels)

    in0_dims = _tensor_dims(in_infos[0] if len(in_infos) >= 1 else None)
    in1_dims = _tensor_dims(in_infos[1] if len(in_infos) >= 2 else None)
    if in0_dims is None or in1_dims is None:
        return _fallback_all_for_dtype()

    return [
        _select_pair_kernel(
            op,
            dtype,
            in0_dims,
            in1_dims,
            None,
            cur_target,
            table_map,
            nd.get("name"),
        )
    ]
