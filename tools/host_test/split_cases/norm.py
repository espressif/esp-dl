# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Optional dual-core split host test hook for normalization bases (layernorm / rmsnorm / lpnorm)."""

from __future__ import annotations

TITLE = "LayerNorm / RMSNorm / LpNorm Impl::try_dispatch_dual_core & C-kernel invariants (P4 / S3 / ESP32)"
EXTRA_FLAGS: list[str] = ["-std=c++20"]
