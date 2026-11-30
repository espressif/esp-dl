# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Canonical registry of esp-dl modules, table-driven bases, and .req.yml formatting."""

from __future__ import annotations

import re
from typing import Any

from .rules.conv import OP_TYPES as CONV_OP_TYPES
from .rules.conv import conv_legal_kernels

# Table-driven Base families corresponding 1-to-1 with dl_<base>_select.inc.
ALL_BASES: tuple[str, ...] = ("conv",)

# All 75 legal dl::module::<ModuleName> operators.
ALL_MODULES: tuple[str, ...] = (
    *CONV_OP_TYPES,
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow",
    "Mod",
    "Greater",
    "GreaterOrEqual",
    "Equal",
    "Less",
    "LessOrEqual",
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
    "ReduceL1",
    "ReduceL2",
    "ReduceMin",
    "ReduceMax",
    "ReduceSum",
    "ReduceProd",
    "ReduceMean",
    "ReduceSumSquare",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "RMSNormalization",
    "LayerNormalization",
    "LpNormalization",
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

_SPECIAL_MODULE_HEADERS: dict[str, str] = {
    "MatMul": "dl_module_matmul.hpp",
    "PRelu": "dl_module_prelu.hpp",
    "Gelu": "dl_module_lut.hpp",
    "LUT": "dl_module_lut.hpp",
    "QuantizeLinear": "dl_module_requantize_linear.hpp",
    "DequantizeLinear": "dl_module_requantize_linear.hpp",
    "RequantizeLinear": "dl_module_requantize_linear.hpp",
}


def module_header(mod: str) -> str:
    """Return the C++ header filename under dl/module/include/ for a module name."""
    if mod not in MODULE_SET:
        raise ValueError(f"Unknown module {mod!r}")
    if mod in _SPECIAL_MODULE_HEADERS:
        return _SPECIAL_MODULE_HEADERS[mod]
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", mod)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", s)
    return f"dl_module_{s.lower()}.hpp"


def module_base(mod: str) -> str | None:
    """Return the table-driven base name for a module, or None if it has no .inc table."""
    if mod not in MODULE_SET:
        raise ValueError(f"Unknown module {mod!r}")
    if mod in CONV_OP_TYPES:
        return "conv"
    return None


def module_legal_kernels(mod: str, idf_target: str) -> set[str]:
    """Return the set of legal kernel names for a module on idf_target."""
    if mod not in MODULE_SET:
        raise ValueError(f"Unknown module {mod!r}")
    if mod in CONV_OP_TYPES:
        return conv_legal_kernels(idf_target, op=mod)
    return set()


def base_legal_kernels(base_name: str, idf_target: str) -> set[str]:
    """Return the set of legal kernel names for a table-driven base on idf_target."""
    b = str(base_name).strip().lower()
    if b == "conv":
        return conv_legal_kernels(idf_target)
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
