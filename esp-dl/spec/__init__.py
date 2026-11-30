# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Top-level esp-dl specification and kernel-selection package."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

ALL_TARGETS: tuple[str, ...] = (
    "esp32p4",
    "esp32s31",
    "esp32s3",
    "esp32",
    "esp32s2",
    "esp32c2",
    "esp32c3",
    "esp32c5",
    "esp32c6",
)

# 5 physical ISA compile groups: targets within the same group share
# identical ISA capabilities, kernel sources, and kernel selection rules.
TARGET_GROUPS: tuple[tuple[str, ...], ...] = (
    ("esp32",),
    ("esp32s2",),
    ("esp32c2", "esp32c3", "esp32c5", "esp32c6"),
    ("esp32s3",),
    ("esp32p4", "esp32s31"),
)

# 3 model export groups (determined by rounding mode and weight layout in esp-ppq).
MODEL_TARGET_GROUPS: dict[str, tuple[str, ...]] = {
    "c": ("esp32", "esp32s2", "esp32c2", "esp32c3", "esp32c5", "esp32c6"),
    "s3": ("esp32s3",),
    "p4": ("esp32p4", "esp32s31"),
}

# Per-target specification version (major, minor).
# - 0.x (Preview): operator kernel extraction is still in progress; static .req.yml
#                  compatibility is best-effort (an explicit empty `kernels: []` means no
#                  table kernels are required; omit `kernels` or use `all` for all legal kernels).
# - 1.x (Stable) : full SemVer compatibility contract:
#   - No bump : internal C++ / ASM source path changes that keep the same kernels.
#   - Minor   : backward-compatible additions (new op, or new kernel for previously unsupported cases).
#   - Major   : breaking changes (rule changes for existing cases, op/kernel rename or removal).
SPEC_VERSION: dict[str, tuple[int, int]] = {target: (0, 1) for target in ALL_TARGETS}


def select_target(idf_target: str) -> str:
    """Normalize an IDF_TARGET to a canonical chip target name."""
    key = str(idf_target).strip().lower()
    if key in SPEC_VERSION:
        return key
    raise ValueError(
        f"Unsupported target {idf_target!r}; expected one of {', '.join(ALL_TARGETS)}"
    )


def parse_target_keys(key_str: str) -> tuple[str, ...]:
    """Parse a single chip name or comma-separated chip names into canonical target names."""
    parts = [p.strip() for p in str(key_str).split(",") if p.strip()]
    if not parts:
        raise ValueError(f"Empty target key {key_str!r}")
    out: list[str] = []
    for p in parts:
        t = select_target(p)
        if t not in out:
            out.append(t)
    return tuple(out)


def parse_model_targets(raw: str, Legacy_expand: bool = False) -> tuple[str, ...]:
    """Parse target metadata from .espdl (supports comma-separated chips and legacy 'c' alias)."""
    parts = [p.strip().lower() for p in str(raw).split(",") if p.strip()]
    out: list[str] = []
    for p in parts:
        if p == "c":
            expanded = MODEL_TARGET_GROUPS["c"]
        elif Legacy_expand and p in ("esp32p4", "esp32s31"):
            expanded = MODEL_TARGET_GROUPS["p4"]
        else:
            expanded = (select_target(p),)
        for t in expanded:
            if t not in out:
                out.append(t)
    return tuple(out)


def group_compile_targets(targets: Sequence[str]) -> list[tuple[str, ...]]:
    """Partition a sequence of target names into the canonical physical ISA compile groups."""
    target_set = {select_target(t) for t in targets}
    groups: list[tuple[str, ...]] = []
    for grp in TARGET_GROUPS:
        matched = tuple(t for t in grp if t in target_set)
        if matched:
            groups.append(matched)
    return groups


def expand_target_map(
    mapping: dict[Any, Any] | None,
    source: Any = "<target_map>",
) -> dict[str, Any]:
    """Expand a dict keyed by single or comma-separated target names into {canonical_target: value}."""
    if not mapping:
        return {}
    if not isinstance(mapping, dict):
        raise ValueError(
            f"{source}: expected a target mapping, got {type(mapping).__name__}"
        )
    expanded: dict[str, Any] = {}
    for raw_key, val in mapping.items():
        for t in parse_target_keys(str(raw_key)):
            if t in expanded:
                raise ValueError(f"{source}: duplicate target {t!r} in key {raw_key!r}")
            expanded[t] = val
    return expanded


def flatten_seq(items: Any) -> list[str]:
    """Flatten a YAML sequence that may contain nested sequences from anchor references."""
    if not items:
        return []
    out: list[str] = []
    for item in items:
        if isinstance(item, list):
            out.extend(flatten_seq(item))
        else:
            out.append(str(item))
    return out


def spec_version_tuple(idf_target: str) -> tuple[int, int]:
    return SPEC_VERSION[select_target(idf_target)]


def spec_version_str(idf_target: str) -> str:
    maj, min_ = spec_version_tuple(idf_target)
    return f"{maj}.{min_}"


def parse_spec_version(ver: Any) -> tuple[int, int]:
    if isinstance(ver, (tuple, list)) and len(ver) == 2:
        return int(ver[0]), int(ver[1])
    text = str(ver).strip()
    if "." in text:
        maj_s, min_s = text.split(".", 1)
        return int(maj_s), int(min_s)
    return int(text), 0


def check_spec_compatibility(
    req_version: Any,
    req_targets: Sequence[str] | str | None,
    idf_target: str,
    source: Any = "<compile_req>",
) -> None:
    cur_target = select_target(idf_target)
    if req_targets is not None:
        if isinstance(req_targets, str):
            allowed = parse_target_keys(req_targets)
        else:
            allowed = tuple(select_target(t) for t in req_targets)
        if cur_target not in allowed:
            allowed_str = ", ".join(allowed)
            raise ValueError(
                f"{source}: target mismatch (file targets=[{allowed_str}], "
                f"current build target={idf_target!r} [{cur_target}])"
            )

    if req_version is None:
        raise ValueError(f"{source}: missing required 'spec_version'")

    req_maj, req_min = parse_spec_version(req_version)
    cur_maj, cur_min = SPEC_VERSION[cur_target]
    if req_maj != cur_maj:
        raise ValueError(
            f"{source}: incompatible spec_version {req_maj}.{req_min} "
            f"(current {cur_target} spec_version is {cur_maj}.{cur_min}; "
            f"major version mismatch, please regenerate .req.yml with spec/resolve.py)"
        )
    if cur_maj == 0 and req_min != cur_min:
        raise ValueError(
            f"{source}: incompatible preview spec_version {req_maj}.{req_min} "
            f"(current {cur_target} spec_version is {cur_maj}.{cur_min}; "
            f"0.x requires exact major.minor match, please regenerate with spec/resolve.py)"
        )
    if req_min > cur_min:
        raise ValueError(
            f"{source}: spec_version {req_maj}.{req_min} is newer than "
            f"current {cur_target} spec_version {cur_maj}.{cur_min}"
        )
