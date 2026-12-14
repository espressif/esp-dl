# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Per-operator kernel selection rules subpackage."""

from __future__ import annotations

from . import conv, elemwise

__all__ = ["conv", "elemwise"]
