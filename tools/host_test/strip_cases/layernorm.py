# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Host --strip selection & Python/C++ key parity verifier for base ``layernorm``."""

from __future__ import annotations

import pathlib

from spec.rules.layernorm import (
    layernorm_rules,
    layernorm_select_rows,
    select_layernorm_node_kernels,
)
from strip_cases._norm_common import verify_dtype_only_norm_base


def verify(tmp: pathlib.Path) -> None:
    verify_dtype_only_norm_base(
        tmp=tmp,
        base_name="layernorm",
        op_type="LayerNormalization",
        kernel_hdr="dl_layernorm_kernel.hpp",
        kernel_cpp="dl/base/kernel/dl_layernorm_kernel.cpp",
        marker="namespace dl {\nnamespace base {\n\nstruct dl_layernorm_sel_row",
        args_type="LayerNormArgs",
        fn_typedef="layernorm_fn_t",
        select_fn="layernorm_select_kernel",
        rules_fn=layernorm_rules,
        select_rows_fn=layernorm_select_rows,
        select_node_fn=select_layernorm_node_kernels,
    )
