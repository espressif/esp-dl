# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Canonical registry of esp-dl modules, table-driven bases, and .req.yml formatting."""

from __future__ import annotations

from typing import Any

from .rules.conv import OP_TYPES as CONV_OP_TYPES
from .rules.conv import conv_legal_kernels
from .rules.elemwise import (
    BASE_NAME_TO_OP as ELEMWISE_BASE_NAME_TO_OP,
    BASE_NAMES as ELEMWISE_BASE_NAMES,
    OP_TO_BASE_NAME as ELEMWISE_OP_TO_BASE_NAME,
    OP_TYPES as ELEMWISE_OP_TYPES,
    elemwise_legal_kernels,
)
from .rules.layernorm import OP_TYPES as LAYERNORM_OP_TYPES
from .rules.layernorm import layernorm_legal_kernels
from .rules.lpnorm import OP_TYPES as LPNORM_OP_TYPES
from .rules.lpnorm import lpnorm_legal_kernels
from .rules.reduce import (
    BASE_NAME_TO_OP as REDUCE_BASE_NAME_TO_OP,
    BASE_NAMES as REDUCE_BASE_NAMES,
    OP_TO_BASE_NAME as REDUCE_OP_TO_BASE_NAME,
    OP_TYPES as REDUCE_OP_TYPES,
    reduce_legal_kernels,
)
from .rules.rmsnorm import OP_TYPES as RMSNORM_OP_TYPES
from .rules.rmsnorm import rmsnorm_legal_kernels

# Generated dl_<name>_select.inc families (1-to-1 with tools/host_test/strip_cases/<name>.py).
ALL_SELECT_TABLES: tuple[str, ...] = (
    "conv",
    "elemwise",
    "reduce",
    "layernorm",
    "lpnorm",
    "rmsnorm",
)

# Table-driven Base operators aligned 1-to-1 with dl::base::<Op> classes.
ALL_BASES: tuple[str, ...] = (
    "conv",
    *ELEMWISE_BASE_NAMES,
    *REDUCE_BASE_NAMES,
    "layernorm",
    "lpnorm",
    "rmsnorm",
)

# All 80 legal dl::module::<ModuleName> operators.
ALL_MODULES: tuple[str, ...] = (
    *CONV_OP_TYPES,
    *ELEMWISE_OP_TYPES,
    "Relu",
    "LeakyRelu",
    "PRelu",
    "Sigmoid",
    "Tanh",
    "HardSigmoid",
    "HardSwish",
    "Gelu",
    "LUT",
    "Clip",
    "Elu",
    "Swish",
    "Exp",
    "Log",
    "Sqrt",
    "Resize",
    "GlobalAveragePool",
    "AveragePool",
    "MaxPool",
    "Pad",
    "Transpose",
    *REDUCE_OP_TYPES,
    *RMSNORM_OP_TYPES,
    *LAYERNORM_OP_TYPES,
    *LPNORM_OP_TYPES,
    "GRU",
    "LSTM",
    "QuantizeLinear",
    "DequantizeLinear",
    "RequantizeLinear",
    "Concat",
    "Flatten",
    "Reshape",
    "Squeeze",
    "Unsqueeze",
    "Softmax",
    "LogSoftmax",
    "Slice",
    "Neg",
    "SpaceToDepth",
    "Split",
    "Gather",
    "ReverseSequence",
    "ScatterND",
    "Identity",
    "DepthToSpace",
    "StreamingCache",
    "InsertZeros",
    "Attention",
    "RotaryEmbedding",
    "InverseSigmoid",
    "TopK",
)

MODULE_SET: frozenset[str] = frozenset(ALL_MODULES)
BASE_SET: frozenset[str] = frozenset(ALL_BASES)


def module_base(mod: str) -> str | None:
    """Return the table-driven base operator name for a module, or None if it has no .inc table."""
    if mod not in MODULE_SET:
        raise ValueError(f"Unknown module {mod!r}")
    if mod in CONV_OP_TYPES:
        return "conv"
    if mod in ELEMWISE_OP_TYPES:
        return ELEMWISE_OP_TO_BASE_NAME[mod]
    if mod in REDUCE_OP_TYPES:
        return REDUCE_OP_TO_BASE_NAME[mod]
    if mod in LAYERNORM_OP_TYPES:
        return "layernorm"
    if mod in LPNORM_OP_TYPES:
        return "lpnorm"
    if mod in RMSNORM_OP_TYPES:
        return "rmsnorm"
    return None


def module_legal_kernels(mod: str, idf_target: str) -> set[str]:
    """Return the set of legal kernel names for a module on idf_target."""
    if mod not in MODULE_SET:
        raise ValueError(f"Unknown module {mod!r}")
    if mod in CONV_OP_TYPES:
        return conv_legal_kernels(idf_target, op=mod)
    if mod in ELEMWISE_OP_TYPES:
        return elemwise_legal_kernels(idf_target, op=mod)
    if mod in REDUCE_OP_TYPES:
        return reduce_legal_kernels(idf_target, op=mod)
    if mod in LAYERNORM_OP_TYPES:
        return layernorm_legal_kernels(idf_target, op=mod)
    if mod in LPNORM_OP_TYPES:
        return lpnorm_legal_kernels(idf_target, op=mod)
    if mod in RMSNORM_OP_TYPES:
        return rmsnorm_legal_kernels(idf_target, op=mod)
    return set()


def base_legal_kernels(base_name: str, idf_target: str) -> set[str]:
    """Return the set of legal kernel names for a table-driven base on idf_target."""
    b = str(base_name).strip().lower()
    if b == "conv":
        return conv_legal_kernels(idf_target)
    if b in ELEMWISE_BASE_NAME_TO_OP:
        return elemwise_legal_kernels(idf_target, op=ELEMWISE_BASE_NAME_TO_OP[b])
    if b in REDUCE_BASE_NAME_TO_OP:
        return reduce_legal_kernels(idf_target, op=REDUCE_BASE_NAME_TO_OP[b])
    if b == "layernorm":
        return layernorm_legal_kernels(idf_target)
    if b == "lpnorm":
        return lpnorm_legal_kernels(idf_target)
    if b == "rmsnorm":
        return rmsnorm_legal_kernels(idf_target)
    raise ValueError(
        f"Unknown base {base_name!r}; expected one of {', '.join(ALL_BASES)}"
    )


def format_compile_req(req: dict[str, Any]) -> str:
    """Format a resolved/merged requirement dict into canonical .req.yml YAML."""
    lines = [
        f'spec_version: "{req["spec_version"]}"',
        "targets:",
    ]
    targets_val = req.get("targets") or {}
    for t_key, t_val in targets_val.items():
        if not t_val:
            lines.append(f"  {t_key}: {{}}")
            continue
        lines.append(f"  {t_key}:")
        mods_val = t_val.get("modules")
        if mods_val is not None:
            if not mods_val:
                lines.append("    modules: {}")
            else:
                lines.append("    modules:")
                for mod in sorted(mods_val):
                    mcfg = mods_val[mod]
                    reg = "true" if mcfg.get("register", True) else "false"
                    klist = mcfg.get("kernels") or []
                    lines.append(f"      {mod}:")
                    lines.append(f"        register: {reg}")
                    if klist:
                        lines.append("        kernels:")
                        for k in klist:
                            lines.append(f"          - {k}")
                    else:
                        lines.append("        kernels: []")
        bases_val = t_val.get("bases")
        if bases_val is not None:
            if not bases_val:
                lines.append("    bases: {}")
            else:
                lines.append("    bases:")
                for b in sorted(bases_val):
                    klist = bases_val[b] or []
                    if klist:
                        lines.append(f"      {b}:")
                        for k in klist:
                            lines.append(f"        - {k}")
                    else:
                        lines.append(f"      {b}: []")
    lines.append("")
    return "\n".join(lines)
