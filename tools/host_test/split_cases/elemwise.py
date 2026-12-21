# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Optional dual-core split host test hook for base ``elemwise``."""

from __future__ import annotations

import pathlib

from common import ESP_DL_DIR

TITLE = (
    "ElemwiseBase::Impl::try_dispatch_dual_core white-box invariants (P4 / S3 / ESP32)"
)
EXTRA_FLAGS: list[str] = ["-std=c++20"]


def prepare(tmp: pathlib.Path) -> None:
    """Extract the real elemwise_key_from_args() from dl_elemwise_kernel.cpp without exposing it in production headers."""
    src = (ESP_DL_DIR / "dl/base/kernel/dl_elemwise_kernel.cpp").read_text(
        encoding="utf-8"
    )
    start_marker = "#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST\ninline constexpr bool kElemwiseTargetHasPie"
    end_marker = "\nstatic elemwise_kernel_fn_t elemwise_select_from_table("
    start = src.find(start_marker)
    end = src.find(end_marker, start if start >= 0 else 0)
    if start < 0 or end < 0:
        raise RuntimeError(
            "Could not locate elemwise_key_from_args() block in dl_elemwise_kernel.cpp"
        )
    header = (
        '#pragma once\n#include "dl_elemwise_kernel.hpp"\n'
        "namespace dl {\nnamespace base {\n"
        + src[start:end]
        + "\n} // namespace base\n} // namespace dl\n"
    )
    (tmp / "elemwise_key_under_test.hpp").write_text(header, encoding="utf-8")
