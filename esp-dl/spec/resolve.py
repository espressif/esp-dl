#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Resolve .espdl model(s) into a canonical .req.yml compile requirement file."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import sys
from pathlib import Path
from typing import Any

_SPEC_DIR = Path(__file__).resolve().parent
_ESPDL_ROOT = _SPEC_DIR.parent
if str(_ESPDL_ROOT) not in sys.path:
    sys.path.insert(0, str(_ESPDL_ROOT))

from spec import (  # noqa: E402
    ALL_TARGETS,
    MODEL_TARGET_GROUPS,
    SPEC_VERSION,
    TARGET_GROUPS,
    check_spec_compatibility,
    expand_target_map,
    flatten_seq,
    group_compile_targets,
    parse_model_targets,
    parse_spec_version,
    parse_target_keys,
    select_target,
    spec_version_str,
)
from spec.fbs import (  # noqa: E402
    parse_aes_key,
    parse_espdl_graphs,
    parse_espdl_metadata,
)
from spec.registry import (  # noqa: E402
    ALL_BASES,
    ALL_MODULES,
    MODULE_SET,
    base_legal_kernels,
    format_compile_req,
    module_base,
    module_legal_kernels,
)
from spec.rules.conv import (  # noqa: E402
    OP_TYPES as CONV_OP_TYPES,
    conv_legal_kernels,
    conv_rules,
    conv_select_rows,
    pack_conv_key,
    pack_conv_rule,
    select_conv_node_kernels,
)
from spec.rules.elemwise import (  # noqa: E402
    OP_TYPES as ELEMWISE_OP_TYPES,
    elemwise_legal_kernels,
    elemwise_rules,
    elemwise_select_tables,
    pack_elemwise_key,
    pack_elemwise_rule,
    select_elemwise_node_kernels,
)
from spec.rules.layernorm import (  # noqa: E402
    OP_TYPES as LAYERNORM_OP_TYPES,
    layernorm_legal_kernels,
    layernorm_rules,
    layernorm_select_rows,
    pack_layernorm_key,
    pack_layernorm_rule,
    select_layernorm_node_kernels,
)
from spec.rules.lpnorm import (  # noqa: E402
    OP_TYPES as LPNORM_OP_TYPES,
    lpnorm_legal_kernels,
    lpnorm_rules,
    lpnorm_select_rows,
    pack_lpnorm_key,
    pack_lpnorm_rule,
    select_lpnorm_node_kernels,
)
from spec.rules.reduce import (  # noqa: E402
    OP_TYPES as REDUCE_OP_TYPES,
    pack_reduce_key,
    pack_reduce_rule,
    reduce_legal_kernels,
    reduce_rules,
    reduce_select_tables,
    select_reduce_node_kernels,
)
from spec.rules.rmsnorm import (  # noqa: E402
    OP_TYPES as RMSNORM_OP_TYPES,
    pack_rmsnorm_key,
    pack_rmsnorm_rule,
    rmsnorm_legal_kernels,
    rmsnorm_rules,
    rmsnorm_select_rows,
    select_rmsnorm_node_kernels,
)

__all__ = [
    "ALL_BASES",
    "ALL_MODULES",
    "ALL_TARGETS",
    "CONV_OP_TYPES",
    "ELEMWISE_OP_TYPES",
    "LAYERNORM_OP_TYPES",
    "LPNORM_OP_TYPES",
    "MODEL_TARGET_GROUPS",
    "REDUCE_OP_TYPES",
    "RMSNORM_OP_TYPES",
    "SPEC_VERSION",
    "TARGET_GROUPS",
    "base_legal_kernels",
    "check_spec_compatibility",
    "conv_legal_kernels",
    "conv_rules",
    "conv_select_rows",
    "elemwise_legal_kernels",
    "elemwise_rules",
    "elemwise_select_tables",
    "expand_target_map",
    "extract_espdl_req",
    "extract_espdl_targets",
    "flatten_seq",
    "format_compile_req",
    "group_compile_targets",
    "layernorm_legal_kernels",
    "layernorm_rules",
    "layernorm_select_rows",
    "lpnorm_legal_kernels",
    "lpnorm_rules",
    "lpnorm_select_rows",
    "module_base",
    "module_legal_kernels",
    "pack_conv_key",
    "pack_conv_rule",
    "pack_elemwise_key",
    "pack_elemwise_rule",
    "pack_layernorm_key",
    "pack_layernorm_rule",
    "pack_lpnorm_key",
    "pack_lpnorm_rule",
    "pack_reduce_key",
    "pack_reduce_rule",
    "pack_rmsnorm_key",
    "pack_rmsnorm_rule",
    "parse_aes_key",
    "parse_espdl_graphs",
    "parse_espdl_metadata",
    "parse_model_targets",
    "parse_spec_version",
    "parse_target_keys",
    "reduce_legal_kernels",
    "reduce_rules",
    "reduce_select_tables",
    "resolve_to_req",
    "rmsnorm_legal_kernels",
    "rmsnorm_rules",
    "rmsnorm_select_rows",
    "select_conv_node_kernels",
    "select_elemwise_node_kernels",
    "select_layernorm_node_kernels",
    "select_lpnorm_node_kernels",
    "select_reduce_node_kernels",
    "select_rmsnorm_node_kernels",
    "select_target",
    "spec_version_str",
]


def extract_espdl_targets(
    espdl_path: Path,
    key: bytes | bytearray | str | Path | None = None,
) -> tuple[str, ...]:
    """Read supported target chips from Model.metadata_props in an .espdl file."""
    common: list[str] | None = None
    for props in parse_espdl_metadata(espdl_path, key=key):
        if "targets" in props and props["targets"].strip():
            model_targets = parse_model_targets(props["targets"], Legacy_expand=False)
        elif "target" in props and props["target"].strip():
            model_targets = parse_model_targets(props["target"], Legacy_expand=True)
        else:
            continue
        if common is None:
            common = list(model_targets)
        else:
            common = [t for t in common if t in model_targets]
            if not common:
                raise ValueError(
                    f"{espdl_path}: sub-model targets {model_targets} have no intersection "
                    f"with previous sub-model targets"
                )
    return tuple(common) if common else ()


def _extract_single_target_modules(
    parsed_graphs: list[tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]],
    espdl_path: Path,
    sel_target: str,
) -> dict[str, dict[str, Any]]:
    conv_row_map = dict(conv_select_rows(sel_target))
    elemwise_table_map = {
        op: dict(rows) for op, rows in elemwise_select_tables(sel_target).items()
    }
    reduce_table_map = {
        op: dict(rows) for op, rows in reduce_select_tables(sel_target).items()
    }
    layernorm_row_map = dict(layernorm_select_rows(sel_target))
    lpnorm_row_map = dict(lpnorm_select_rows(sel_target))
    rmsnorm_row_map = dict(rmsnorm_select_rows(sel_target))
    mod_kernels: dict[str, set[str]] = {}

    for nodes, inits, val_infos in parsed_graphs:
        for nd in nodes:
            op = nd["op_type"]
            if op not in MODULE_SET:
                raise ValueError(
                    f"Unknown module {op!r} in {espdl_path} (not in ALL_MODULES)"
                )
            kset = mod_kernels.setdefault(op, set())
            if op in CONV_OP_TYPES:
                kset.update(
                    select_conv_node_kernels(
                        nd, inits, val_infos, sel_target, conv_row_map
                    )
                )
            elif op in ELEMWISE_OP_TYPES:
                kset.update(
                    select_elemwise_node_kernels(
                        nd, inits, val_infos, sel_target, elemwise_table_map
                    )
                )
            elif op in REDUCE_OP_TYPES:
                kset.update(
                    select_reduce_node_kernels(
                        nd, inits, val_infos, sel_target, reduce_table_map
                    )
                )
            elif op in LAYERNORM_OP_TYPES:
                kset.update(
                    select_layernorm_node_kernels(
                        nd, inits, val_infos, sel_target, layernorm_row_map
                    )
                )
            elif op in LPNORM_OP_TYPES:
                kset.update(
                    select_lpnorm_node_kernels(
                        nd, inits, val_infos, sel_target, lpnorm_row_map
                    )
                )
            elif op in RMSNORM_OP_TYPES:
                kset.update(
                    select_rmsnorm_node_kernels(
                        nd, inits, val_infos, sel_target, rmsnorm_row_map
                    )
                )

    return {
        op: {
            "register": True,
            "kernels": sorted(mod_kernels[op]),
        }
        for op in sorted(mod_kernels)
    }


def extract_espdl_req(
    espdl_path: Path,
    idf_target: str | Sequence[str] | None = None,
    key: bytes | bytearray | str | Path | None = None,
) -> dict[str, Any]:
    return resolve_to_req(
        idf_target=idf_target,
        espdl_paths=[espdl_path],
        key=key,
    )


def resolve_to_req(
    idf_target: str | Sequence[str] | None = None,
    espdl_paths: Sequence[Path] | None = None,
    key: bytes | bytearray | str | Path | None = None,
) -> dict[str, Any]:
    """Resolve one or more .espdl models into a canonical requirement dict."""
    espdls = list(espdl_paths or [])

    if not espdls:
        raise ValueError("resolve_to_req: at least one .espdl file is required")

    model_targets: tuple[str, ...] = ()
    ep_targets: list[tuple[Path, tuple[str, ...]]] = []
    for ep in espdls:
        mt = extract_espdl_targets(ep, key=key)
        ep_targets.append((ep, mt))
        if mt:
            if not model_targets:
                model_targets = mt
            else:
                model_targets = tuple(t for t in model_targets if t in mt)
                if not model_targets:
                    raise ValueError(
                        f"{ep}: model targets have no intersection with previous models"
                    )

    if idf_target is None:
        if not model_targets:
            raise ValueError(
                "No --target specified and input does not contain model 'targets' metadata"
            )
        req_targets = model_targets
    elif isinstance(idf_target, str):
        req_targets = parse_target_keys(idf_target)
    else:
        req_targets = tuple(select_target(t) for t in idf_target)

    for ep, mt in ep_targets:
        if not mt:
            # Keep this notice on stderr so stdout stays valid YAML when -o is
            # omitted. Use "note:" (not "WARNING:") so CMake can forward it via
            # message(STATUS) without tripping the CI warning gate.
            print(
                f"note: {ep}: model has no 'targets'/'target' metadata; "
                f"skipping target compatibility check for [{', '.join(req_targets)}]",
                file=sys.stderr,
            )
            continue
        unsupported = [t for t in req_targets if t not in mt]
        if unsupported:
            raise ValueError(
                f"{ep}: model supports targets [{', '.join(mt)}], "
                f"which does not include requested target(s) [{', '.join(unsupported)}]"
            )

    parsed_models = [(ep, parse_espdl_graphs(ep, key=key)) for ep in espdls]
    groups = group_compile_targets(req_targets)
    targets_map: dict[str, dict[str, Any]] = {}

    for grp in groups:
        per_target: list[tuple[str, dict[str, Any]]] = []
        for t in grp:
            merged_mods: dict[str, dict[str, Any]] = {}

            for ep, pgraphs in parsed_models:
                emods = _extract_single_target_modules(pgraphs, ep, t)
                for m, mcfg in emods.items():
                    cur = merged_mods.setdefault(
                        m, {"register": False, "kernels": set()}
                    )
                    cur["register"] = cur["register"] or bool(mcfg["register"])
                    cur["kernels"].update(mcfg["kernels"])

            target_entry: dict[str, Any] = {}
            if merged_mods:
                target_entry["modules"] = {
                    m: {
                        "register": bool(merged_mods[m]["register"]),
                        "kernels": sorted(merged_mods[m]["kernels"]),
                    }
                    for m in sorted(merged_mods)
                }
            per_target.append((t, target_entry))

        # Collapse targets in the same ISA group when their resolved requirements match.
        first_entry = per_target[0][1]
        if all(e == first_entry for _, e in per_target[1:]):
            targets_map[", ".join(grp)] = first_entry
        else:
            for t, target_entry in per_target:
                targets_map[t] = target_entry

    return {
        "spec_version": spec_version_str(req_targets[0]),
        "targets": targets_map,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Resolve .espdl model(s) into a canonical .req.yml file."
    )
    ap.add_argument(
        "--espdl",
        type=Path,
        nargs="+",
        required=True,
        help="Input .espdl model file(s)",
    )
    ap.add_argument(
        "--key",
        type=str,
        nargs="+",
        required=False,
        default=None,
        help="Optional AES-128 key for decrypting an encrypted .espdl model",
    )
    ap.add_argument(
        "--target",
        required=False,
        default=None,
        help="Target chip(s); inferred from .espdl metadata_props['targets'] when omitted",
    )
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output .req.yml path (prints to stdout if omitted)",
    )
    args = ap.parse_args()
    key_arg = " ".join(args.key) if args.key else None

    try:
        req = resolve_to_req(
            idf_target=args.target,
            espdl_paths=args.espdl,
            key=key_arg,
        )
    except Exception as e:
        print(f"resolve.py: error: {e}", file=sys.stderr)
        return 1

    text = format_compile_req(req)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
