# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Conv / Gemm / MatMul(as_conv) self-contained kernel selection rules and node feature extractor."""

from __future__ import annotations

from typing import Any

from .. import select_target

OP_TYPES = ("Conv", "Gemm", "MatMul")

_PIE_TARGETS = ("esp32p4", "esp32s31", "esp32s3")

_DTYPE = {"s8": 0, "s16": 1, "w8a16": 2}
_GROUP = {"1": 0, "dw": 1}
_KSHAPE = {"11": 0, "33": 1, "hw": 2}
_ACT = {"linear": 0, "relu": 1}

_CONV_KSHAPE_PADS: tuple[tuple[str, bool, str], ...] = (
    ("11", False, "1x1"),
    ("33", False, "3x3"),
    ("33", True, "3x3_pad"),
    ("hw", False, "hw"),
    ("hw", True, "hw_pad"),
)

_DW_KSHAPE_PADS: tuple[tuple[str, bool, str], ...] = (
    ("33", False, "3x3"),
    ("33", True, "3x3_pad"),
    ("hw", False, "hw"),
    ("hw", True, "hw_pad"),
)


# Bitfield layout must stay synchronized with conv_pack_key() in esp-dl/dl/base/kernel/dl_conv_kernel.cpp.
def pack_conv_key(
    dtype: str,
    group: str,
    kshape: str,
    pad: bool = False,
    bias: bool = False,
    act: str = "linear",
    per_ch: bool = False,
    c_align: int | bool = 0,
) -> int:
    d = _DTYPE[dtype]
    g = _GROUP[group]
    ks = _KSHAPE[kshape]
    p = 0 if ks == 0 else (1 if pad else 0)
    b = 1 if bias else 0
    a = _ACT[act]
    pc = 1 if per_ch else 0
    ca = int(c_align) & 1
    return (
        d
        | (g << 2)
        | (ks << 3)
        | (p << 5)
        | (b << 6)
        | (a << 7)
        | (pc << 8)
        | (ca << 9)
    )


def pack_conv_rule(rule: dict[str, Any]) -> int:
    return pack_conv_key(
        dtype=str(rule["dtype"]),
        group=str(rule["group"]),
        kshape=str(rule["kshape"]),
        pad=bool(rule.get("pad", False)),
        bias=bool(rule["bias"]),
        act=str(rule["act"]),
        per_ch=bool(rule["per_ch"]),
        c_align=int(rule.get("c_align", 0)),
    )


def conv_rules(target: str) -> list[dict[str, Any]]:
    cur_target = select_target(target)
    rules: list[dict[str, Any]] = []

    if cur_target in ("esp32p4", "esp32s31"):
        for c_align in (True, False):
            align_s = "" if c_align else "_unaligned"
            for group in ("1", "dw"):
                op_s = "conv" if group == "1" else "dwconv"
                dtypes = ("s16", "s8", "w8a16") if group == "1" else ("s16", "s8")
                kshape_pads = _CONV_KSHAPE_PADS if group == "1" else _DW_KSHAPE_PADS
                for dtype in dtypes:
                    for per_ch in (False, True):
                        pc_s = "_per_channel" if per_ch else ""
                        for kshape, pad, klabel in kshape_pads:
                            for bias in (False, True):
                                bias_s = "_bias" if bias else ""
                                for act in ("linear", "relu"):
                                    act_s = "" if act == "linear" else "_relu"
                                    fn = f"dl_esp32p4_{dtype}_{op_s}{pc_s}_{klabel}{bias_s}{act_s}{align_s}"
                                    rules.append(
                                        {
                                            "target": cur_target,
                                            "c_align": 1 if c_align else 0,
                                            "dtype": dtype,
                                            "group": group,
                                            "kshape": kshape,
                                            "pad": pad,
                                            "bias": bias,
                                            "act": act,
                                            "per_ch": per_ch,
                                            "fn": fn,
                                        }
                                    )
    elif cur_target == "esp32s3":
        for c_align in (True, False):
            align_s = "" if c_align else "_unaligned"
            for group in ("1", "dw"):
                op_s = "conv" if group == "1" else "dwconv"
                dtypes = ("s16", "s8", "w8a16") if group == "1" else ("s16", "s8")
                kshape_pads = _CONV_KSHAPE_PADS if group == "1" else _DW_KSHAPE_PADS
                for dtype in dtypes:
                    bias_opts = (False, True) if dtype != "s8" else (False,)
                    for kshape, pad, klabel in kshape_pads:
                        for bias in bias_opts:
                            bias_s = "_bias" if bias else ""
                            for act in ("linear", "relu"):
                                act_s = "" if act == "linear" else "_relu"
                                fn = f"dl_tie728_{dtype}_{op_s}_{klabel}{bias_s}{act_s}{align_s}"
                                rules.append(
                                    {
                                        "target": cur_target,
                                        "c_align": 1 if c_align else 0,
                                        "dtype": dtype,
                                        "group": group,
                                        "kshape": kshape,
                                        "pad": pad,
                                        "bias": bias,
                                        "act": act,
                                        "per_ch": False,
                                        "fn": fn,
                                    }
                                )
    else:
        has_mac16 = cur_target == "esp32"
        has_xtensa = cur_target == "esp32s2"
        has_riscv = cur_target in ("esp32c2", "esp32c3", "esp32c5", "esp32c6")
        for group in ("1", "dw"):
            dtypes = ("s16", "s8", "w8a16") if group == "1" else ("s16", "s8")
            kshape_pads = _CONV_KSHAPE_PADS if group == "1" else _DW_KSHAPE_PADS
            for dtype in dtypes:
                for kshape, pad, klabel in kshape_pads:
                    if group == "1":
                        if kshape == "11":
                            if has_mac16:
                                fn = f"dl_xtensa_mac16_{dtype}_conv_1x1"
                            elif has_xtensa and dtype != "s16":
                                fn = f"dl_xtensa_{dtype}_conv_1x1"
                            elif has_riscv:
                                fn = f"dl_riscv_{dtype}_conv_1x1"
                            else:
                                fn = f"dl_c_{dtype}_conv_1x1"
                        else:
                            fn = f"dl_c_{dtype}_conv_{klabel}"
                    else:
                        if not pad:
                            if has_mac16 and dtype == "s16":
                                fn = "dl_xtensa_mac16_s16_dwconv"
                            else:
                                fn = f"dl_c_{dtype}_dwconv_4ch"
                        else:
                            fn = f"dl_c_{dtype}_dwconv_{klabel}"
                    rules.append(
                        {
                            "target": cur_target,
                            "c_align": 0,
                            "dtype": dtype,
                            "group": group,
                            "kshape": kshape,
                            "pad": pad,
                            "bias": False,
                            "act": "linear",
                            "per_ch": False,
                            "fn": fn,
                        }
                    )

    return rules


def conv_select_rows(
    idf_target: str,
    active_kernels: set[str] | None = None,
) -> list[tuple[int, str]]:
    cur_target = select_target(idf_target)
    by_key: dict[int, str] = {}

    for r in conv_rules(cur_target):
        k = pack_conv_rule(r)
        fn = str(r["fn"])
        if k in by_key and by_key[k] != fn:
            raise ValueError(
                f"conv_rules: conflicting rules for key {k:#06x} on target {cur_target!r}"
            )
        by_key[k] = fn

    out: list[tuple[int, str]] = []
    for k in sorted(by_key):
        fn = by_key[k]
        if active_kernels is not None and fn not in active_kernels:
            continue
        out.append((k, fn))
    return out


def conv_legal_kernels(idf_target: str, op: str | None = None) -> set[str]:
    """Return legal Conv/Gemm/MatMul kernel names for idf_target (optionally scoped to op)."""
    cur_target = select_target(idf_target)
    if op in ("Gemm", "MatMul"):
        return {
            str(r["fn"])
            for r in conv_rules(cur_target)
            if r["group"] == "1" and r["kshape"] == "11"
        }
    return {str(r["fn"]) for r in conv_rules(cur_target)}


def select_conv_node_kernels(
    nd: dict[str, Any],
    inits: dict[str, Any],
    val_infos: dict[str, Any],
    idf_target: str,
    row_map: dict[int, str] | None = None,
) -> list[str]:
    op = nd["op_type"]
    if op not in OP_TYPES:
        return []

    attrs = nd["attrs"]
    qt = str(attrs.get("quant_type", "S8")).upper()
    if qt not in ("S8", "S16", "W8A16"):
        return []
    if (
        op == "MatMul"
        and str(attrs.get("input1_layout", "packed")) == "native_kn"
        and qt in ("S8", "S16")
    ):
        return []
    dtype = qt.lower()

    inputs = nd["inputs"]
    in0 = val_infos.get(inputs[0]) or inits.get(inputs[0])
    w = inits.get(inputs[1]) or val_infos.get(inputs[1])
    if not in0 or not w:
        raise ValueError(
            f"Node {nd['name']!r} ({op}): missing input or weight tensor metadata"
        )

    bias_name = inputs[2] if (op != "MatMul" and len(inputs) >= 3) else ""
    bias_init = inits.get(bias_name) if bias_name else None
    bias_empty = bias_init is not None and any(
        int(d) == 0 for d in bias_init.get("dims", ())
    )
    bias = bool(bias_name) and not bias_empty
    raw_act = attrs.get("activation")
    act = "linear" if not raw_act else str(raw_act).lower()
    if act not in _ACT:
        raise ValueError(
            f"Node {nd['name']!r} ({op}): unsupported activation {raw_act!r} "
            f"(supported: {', '.join(sorted(_ACT))})"
        )

    if op in ("Gemm", "MatMul"):
        group = "1"
        kshape = "11"
        is_1x1 = True
        # Runtime never transposes Gemm: dl_module_gemm.hpp asserts transA/transB are
        # -1 (absent) or 0 and reads filter [1, 1, K, N] with input reshaped to [1, 1, M, K].
        in_c = int(in0["dims"][-1])
        # A 1-D MatMul weight is a vector operand: dl_module_matmul.hpp
        # forward_as_conv() sets n = 1, so the Conv's output channel is 1, not the
        # vector length the weight's last dimension holds.
        if op == "MatMul" and len(w["dims"]) == 1:
            out_c = 1
        else:
            out_c = int(w["dims"][-1])
    else:
        grp = int(attrs.get("group", 1))
        group = "dw" if grp != 1 else "1"
        w_dims = w["dims"]
        in_dims = in0["dims"]
        if len(in_dims) == 3:
            kh, kw = 1, int(w_dims[0])
        else:
            kh, kw = int(w_dims[0]), int(w_dims[1])
        is_1x1 = kh == 1 and kw == 1
        if group == "1" and is_1x1:
            kshape = "11"
        elif kh == 3 and kw == 3:
            kshape = "33"
        else:
            kshape = "hw"
        in_c = int(in_dims[-1])
        # Depthwise output keeps the input channel count: dl_module_conv.hpp
        # get_output_shape() sets output C = input C when group != 1, while the
        # depthwise weight's last dimension is 1 per group, not the channel count.
        out_c = in_c if group == "dw" else int(w_dims[-1])

    cur_target = select_target(idf_target)
    is_pie = cur_target in _PIE_TARGETS
    pads = [int(p) for p in (attrs.get("pads") or [])] if op == "Conv" else []
    if op == "Conv" and len(in0["dims"]) == 3 and len(pads) == 4:
        # Matches dl_module_conv.hpp reorder {p0, p2, p1, p3} + dl_base_conv.cpp 1-D m_pads[0..1].
        pads = [pads[0], pads[2]]
    node_has_pad = False if is_1x1 else any(p != 0 for p in pads)

    if not is_pie:
        bias = False
        act = "linear"
        per_ch = False
        c_align = 0
    else:
        if cur_target == "esp32s3" and dtype == "s8":
            bias = False
        per_ch = (len(w["exponents"]) > 1) if cur_target != "esp32s3" else False
        lanes = 16 if dtype == "s8" else 8
        c_align = 1 if ((in_c % lanes == 0) and (out_c % lanes == 0)) else 0

    if row_map is None:
        row_map = dict(conv_select_rows(cur_target))

    key = pack_conv_key(
        dtype=dtype,
        group=group,
        kshape=kshape,
        pad=node_has_pad,
        bias=bias,
        act=act,
        per_ch=per_ch,
        c_align=c_align,
    )
    fn = row_map.get(key)
    if fn is None:
        raise ValueError(
            f"Node {nd['name']!r} ({op}): no kernel rule for key {key:#06x} "
            f"(target={cur_target}, dtype={dtype}, group={group}, kshape={kshape}, "
            f"pad={node_has_pad}, bias={bias}, act={act}, per_ch={per_ch}, c_align={c_align})"
        )
    return [fn]
