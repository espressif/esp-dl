#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Validate and merge one or more esp-dl .req.yml requirement files."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spec import (  # noqa: E402
    check_spec_compatibility,
    expand_target_map,
    flatten_seq,
    group_compile_targets,
    parse_target_keys,
    select_target,
    spec_version_str,
)
from spec.registry import (  # noqa: E402
    ALL_BASES,
    BASE_SET,
    MODULE_SET,
    base_legal_kernels,
    format_compile_req,
    module_legal_kernels,
)

_MODULE_SPEC_KEYS = frozenset({"register", "kernels"})


def load_req_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except Exception as e:
        raise ValueError(f"cannot read {path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data


def _extract_file_targets(data: dict[str, Any], source: Any) -> tuple[str, ...]:
    if "targets" in data:
        targets_map = expand_target_map(data.get("targets"), source=f"{source}:targets")
        if not targets_map:
            raise ValueError(f"{source}: empty 'targets' mapping")
        return tuple(targets_map.keys())
    raw_target = data.get("target")
    if raw_target is None:
        raise ValueError(f"{source}: missing 'targets' (or 'target') field")
    return parse_target_keys(str(raw_target))


def _extract_target_entry(
    data: dict[str, Any],
    target: str,
    source: Any,
) -> dict[str, Any]:
    if "targets" in data:
        targets_map = expand_target_map(data.get("targets"), source=f"{source}:targets")
        check_spec_compatibility(
            data.get("spec_version"),
            tuple(targets_map.keys()),
            target,
            source=source,
        )
        entry = targets_map.get(target)
        if not isinstance(entry, dict) or not entry:
            raise ValueError(f"{source}: empty requirement entry for target {target!r}")
        return entry

    check_spec_compatibility(
        data.get("spec_version"),
        data.get("target"),
        target,
        source=source,
    )

    entry: dict[str, Any] = {}
    if "modules" in data:
        entry["modules"] = data["modules"]
    elif "ops" in data:
        entry["modules"] = data["ops"]
    if "bases" in data:
        entry["bases"] = data["bases"]
    if not entry:
        raise ValueError(
            f"{source}: missing 'modules' or 'bases' (or 'targets') mapping"
        )
    return entry


def _resolve_kernel_spec(
    k_val: Any,
    legal_kernels: set[str],
    owner_label: str,
    target: str,
    source: Any,
) -> set[str]:
    if k_val is None or (isinstance(k_val, str) and k_val.strip().lower() == "all"):
        return set(legal_kernels)
    if isinstance(k_val, list):
        if not k_val:
            return set()
        req_k = set(flatten_seq(k_val))
        unknown_k = sorted(k for k in req_k if k not in legal_kernels)
        if unknown_k:
            raise ValueError(
                f"{source}: kernel(s) for {owner_label} not valid on target {target}: "
                f"{', '.join(unknown_k)}"
            )
        return req_k
    raise ValueError(
        f"{source}: kernels for {owner_label} must be 'all', a list, or null"
    )


def _parse_module_spec(
    m_spec: Any,
    default_reg: bool,
    legal: set[str],
    mod: str,
    target: str,
    source: Any,
) -> tuple[bool, set[str]]:
    if isinstance(m_spec, dict):
        unknown_keys = sorted(str(k) for k in m_spec if k not in _MODULE_SPEC_KEYS)
        if unknown_keys:
            raise ValueError(
                f"{source}: unknown key(s) for module {mod!r}: {', '.join(unknown_keys)}; "
                f"expected only 'register' and/or 'kernels'"
            )
        reg_val = m_spec.get("register", default_reg)
        if not isinstance(reg_val, bool):
            raise ValueError(
                f"{source}: 'register' for module {mod!r} must be a boolean"
            )
        k_spec = m_spec.get("kernels", "all")
        reg = reg_val
    else:
        reg = default_reg
        k_spec = m_spec
    req_k = _resolve_kernel_spec(k_spec, legal, f"module {mod!r}", target, source)
    return reg, req_k


def merge_yml_reqs(
    yml_paths: Sequence[Path],
    idf_target: str,
    _loaded: Sequence[tuple[Path, dict[str, Any]]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]], set[str], set[str]]:
    """Merge one or more .req.yml files for a single idf_target.

    Returns (merged_modules_dict, merged_bases_dict, registered_modules, active_kernels).
    """
    target = select_target(idf_target)

    loaded = (
        list(_loaded)
        if _loaded is not None
        else [(p, load_req_yaml(p)) for p in yml_paths]
    )
    if not loaded:
        raise ValueError("at least one .req.yml file is required")

    merged_mods: dict[str, dict[str, Any]] = {}
    merged_bases: dict[str, set[str]] = {}

    for path, data in loaded:
        default_reg_val = data.get("module_register", True)
        if not isinstance(default_reg_val, bool):
            raise ValueError(f"{path}: 'module_register' must be a boolean")
        default_reg = default_reg_val
        entry = _extract_target_entry(data, target, path)

        if "modules" in entry or "bases" in entry:
            raw_mods = entry.get("modules")
            if raw_mods is not None:
                if isinstance(raw_mods, list):
                    raw_mods = {str(m): "all" for m in raw_mods}
                if not isinstance(raw_mods, dict):
                    raise ValueError(f"{path}: 'modules' must be a mapping or list")
                for mod_raw, m_spec in raw_mods.items():
                    mod = str(mod_raw)
                    if mod not in MODULE_SET:
                        raise ValueError(f"{path}: unknown module {mod!r}")
                    legal = module_legal_kernels(mod, target)
                    reg, req_k = _parse_module_spec(
                        m_spec, default_reg, legal, mod, target, path
                    )
                    cur = merged_mods.setdefault(
                        mod, {"register": False, "kernels": set()}
                    )
                    cur["register"] = cur["register"] or reg
                    cur["kernels"].update(req_k)

            raw_bases = entry.get("bases")
            if raw_bases is not None:
                if isinstance(raw_bases, list):
                    raw_bases = {str(b): "all" for b in raw_bases}
                if not isinstance(raw_bases, dict):
                    raise ValueError(f"{path}: 'bases' must be a mapping or list")
                for base_raw, b_spec in raw_bases.items():
                    b = str(base_raw).strip().lower()
                    if b not in BASE_SET:
                        raise ValueError(
                            f"{path}: unknown base {base_raw!r}; expected one of {', '.join(ALL_BASES)}"
                        )
                    legal = base_legal_kernels(b, target)
                    req_k = _resolve_kernel_spec(
                        b_spec,
                        legal,
                        f"base {b!r}",
                        target,
                        path,
                    )
                    merged_bases.setdefault(b, set()).update(req_k)
        else:
            # Flat mapping of {ModuleName: kernels_list_or_spec}
            for mod_raw, m_spec in entry.items():
                mod = str(mod_raw)
                if mod not in MODULE_SET:
                    raise ValueError(f"{path}: unknown module {mod!r}")
                legal = module_legal_kernels(mod, target)
                reg, req_k = _parse_module_spec(
                    m_spec, default_reg, legal, mod, target, path
                )
                cur = merged_mods.setdefault(mod, {"register": False, "kernels": set()})
                cur["register"] = cur["register"] or reg
                cur["kernels"].update(req_k)

    if not merged_mods and not merged_bases:
        raise ValueError("no modules or bases resolved from requirement file(s)")

    out_mods: dict[str, dict[str, Any]] = {}
    registered_modules: set[str] = set()
    active_kernels: set[str] = set()

    for mod in sorted(merged_mods):
        reg = bool(merged_mods[mod]["register"])
        klist = sorted(merged_mods[mod]["kernels"])
        out_mods[mod] = {"register": reg, "kernels": klist}
        if reg:
            registered_modules.add(mod)
        active_kernels.update(klist)

    out_bases: dict[str, list[str]] = {}
    for b in sorted(merged_bases):
        klist = sorted(merged_bases[b])
        out_bases[b] = klist
        active_kernels.update(klist)

    return out_mods, out_bases, registered_modules, active_kernels


def merge_yml_files(
    yml_paths: Sequence[Path],
    idf_target: str | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Merge one or more .req.yml files into a canonical multi- or single-target req dict."""
    paths = list(yml_paths)
    if not paths:
        raise ValueError("merge_yml_files: at least one .req.yml file is required")

    loaded = [(p, load_req_yaml(p)) for p in paths]

    if idf_target is None:
        common: list[str] | None = None
        for p, data in loaded:
            ft = _extract_file_targets(data, p)
            if common is None:
                common = list(ft)
            else:
                common = [t for t in common if t in ft]
                if not common:
                    raise ValueError(
                        f"{p}: file targets [{', '.join(ft)}] have no intersection "
                        f"with previous requirement file(s)"
                    )
        req_targets = tuple(common or ())
    elif isinstance(idf_target, str):
        req_targets = parse_target_keys(idf_target)
    else:
        req_targets = tuple(select_target(t) for t in idf_target)

    if not req_targets:
        raise ValueError("no target chips resolved for merge")

    groups = group_compile_targets(req_targets)
    targets_map: dict[str, dict[str, Any]] = {}

    for grp in groups:
        per_target: list[tuple[str, dict[str, Any]]] = []
        for t in grp:
            out_mods, out_bases, _, _ = merge_yml_reqs(paths, t, _loaded=loaded)
            entry: dict[str, Any] = {}
            if out_mods:
                entry["modules"] = out_mods
            if out_bases:
                entry["bases"] = out_bases
            per_target.append((t, entry))

        # Collapse targets in the same ISA group when their merged requirements match.
        first_entry = per_target[0][1]
        if all(e == first_entry for _, e in per_target[1:]):
            targets_map[", ".join(grp)] = first_entry
        else:
            for t, entry in per_target:
                targets_map[t] = entry

    return {
        "spec_version": spec_version_str(req_targets[0]),
        "targets": targets_map,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Validate and merge one or more .req.yml files into a canonical .req.yml."
    )
    ap.add_argument(
        "req_files",
        type=Path,
        nargs="+",
        help="Input .req.yml file(s) to merge",
    )
    ap.add_argument(
        "--target",
        required=False,
        default=None,
        help="Target chip(s), comma-separated; defaults to the common targets across all input files",
    )
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output .req.yml path (prints to stdout if omitted)",
    )
    args = ap.parse_args()

    try:
        merged = merge_yml_files(args.req_files, idf_target=args.target)
    except Exception as exc:
        print(f"merge.py: error: {exc}", file=sys.stderr)
        return 1

    text = format_compile_req(merged)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
