# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Optional dual-core split host test hook for base ``reduce``."""

from __future__ import annotations

from common import ESP_DL_DIR

TITLE = "ReduceBase::Impl::try_dispatch_dual_core & C-kernel white-box invariants (P4 / S3 / ESP32)"
EXTRA_FLAGS: list[str] = ["-std=c++20"]
EXTRA_INCLUDE_DIRS = [ESP_DL_DIR / "dl/math/include"]
