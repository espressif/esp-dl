# ESP-DL Operator Implementation Templates (4-Layer Table-Driven Architecture)

This document provides annotated templates aligned with the refactored ESP-DL architecture:
- **Thin Module** delegating to a reusable **Base** executor class
- **1-arg self-contained kernels** (`void (*)(void *args)`) shared across C, PIE SIMD, and `forward_dual_core`
- **ABI-locked `Args`** (`static_assert(offsetof(...))`)
- **Table-driven kernel selection** (`select/dl_<op>_select.inc` + `std::lower_bound`) paired with
  `esp-dl/spec/rules/<base>.py` and `tools/host_test/strip_cases/<base>.py`
- **Per-symbol ASM sections** (`.section .text.<sym>, "ax", @progbits`) for `--gc-sections` stripping

## Table of Contents

1. [Table-Driven Compute Operator (Recommended)](#table-driven-operator)
   - [1.1 Module Header (`dl_module_<op>.hpp`)](#module-header)
   - [1.2 Kernel ABI & Selection Table (`dl_<base>_kernel.hpp/.cpp`)](#kernel-table)
   - [1.3 Self-Contained 1-Arg C Reference (`dl_<base>_c.hpp/.cpp`)](#c-reference)
   - [1.4 Base Executor & Dual-Core Dispatch (`dl_base_<base>.hpp/.cpp`)](#base-executor)
   - [1.5 Spec Rules & Registry (`spec/rules/<base>.py`)](#spec-rules)
   - [1.6 Host Strip-Select Verifier (`tools/host_test/strip_cases/<base>.py`)](#host-verifier)
2. [Lightweight Non-Table Operators](#lightweight-operators)
3. [Naming Conventions](#naming-conventions)
4. [1-Arg Self-Contained PIE SIMD Assembly Templates](#simd-template)

---

## 1. Table-Driven Compute Operator {#table-driven-operator}

Use this template for any new compute operator or when refactoring an existing operator family.

### 1.1 Module Header (`dl/module/include/dl_module_<op>.hpp`) {#module-header}

```cpp
#pragma once

#include "dl_base_<base>.hpp"
#include "dl_module_base.hpp"
#include "esp_log.h"
#include <cassert>
#include <string>
#include <vector>

namespace dl {
namespace module {

class MyOp : public Module {
private:
    base::MyBase m_base; /*!< Base executor owns attributes, arg prep, kernel select & dual-core */

public:
    MyOp(int axis = -1,
         float eps = 1e-5f,
         const char *name = NULL,
         module_inplace_t inplace = MODULE_NON_INPLACE,
         quant_type_t quant_type = QUANT_TYPE_NONE) :
        Module(name, inplace, quant_type), m_base(axis, eps, quant_type)
    {
    }

    ~MyOp() override {}

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>> &input_shapes) override
    {
        assert(input_shapes.size() >= 1);
        return {input_shapes[0]};
    }

    void forward(ModelContext *context, runtime_mode_t mode = RUNTIME_MODE_AUTO) override
    {
        TensorBase *input = context->get_tensor(m_inputs_index[0]);
        TensorBase *output = context->get_tensor(m_outputs_index[0]);
        m_base(input, output, mode);
    }

    static Module *deserialize(fbs::FbsModel *fbs_model, std::string node_name)
    {
        int axis = -1;
        float eps = 1e-5f;
        quant_type_t quant_type = QUANT_TYPE_NONE;

        fbs_model->get_operation_attribute(node_name, "axis", axis);
        fbs_model->get_operation_attribute(node_name, "eps", eps);
        fbs_model->get_operation_attribute(node_name, "quant_type", quant_type);

        return new MyOp(axis, eps, node_name.c_str(), MODULE_INPLACE_CHANGED_BUFFER, quant_type);
    }

    void print() override
    {
        ESP_LOGI("MyOp", "axis: %d, quant_type: %s.", m_base.axis(), quant_type_to_string(quant_type));
    }
};

} // namespace module
} // namespace dl
```

> **Multi-op family pattern**: When multiple ONNX ops share one Base (e.g., binary Elementwise or
> Reduce families), parameterize a single header with `template <base::FamilyOp Op> class FamilyModule`
> and export `using OpA = FamilyModule<base::FamilyOp::OpA>;`, then `#include` that single header
> in `esp-dl/dl/module/src/dl_module_creator.cpp`.

---

### 1.2 Kernel ABI & Selection Table (`dl/base/kernel/dl_<base>_kernel.hpp/.cpp`) {#kernel-table}

**Header** (`esp-dl/dl/base/kernel/dl_<base>_kernel.hpp`):

```cpp
#pragma once

#include "dl_define.hpp"
#include <cstddef>
#include <cstdint>

namespace dl {
namespace base {

using mybase_fn_t = void (*)(void *args);

/**
 * @brief Unified task & kernel argument struct.
 *
 * Leading fields (offsets 0..27) are locked via static_assert so PIE assembly (.S)
 * and C kernels read pointers/dimensions at fixed offsets from `void *args`.
 */
struct MyBaseArgs {
    void *output_element = nullptr;      /*!< 0: offset  0 (4B) */
    const void *input_element = nullptr; /*!< 1: offset  4 (4B) */
    int32_t inner_dim = 0;               /*!< 2: offset  8 (4B) */
    int32_t outer_num = 0;               /*!< 3: offset 12 (4B) */
    int32_t c_div_x = 0;                 /*!< 4: offset 16 (4B): inner_dim / VLEN */
    int32_t c_remainder = 0;             /*!< 5: offset 20 (4B): (inner_dim % VLEN) * elem_bytes */
    int32_t shift = 0;                   /*!< 6: offset 24 (4B) */

    // C++-only metadata (placed after the locked ASM ABI prefix)
    quant_type_t quant_type = QUANT_TYPE_NONE;
};

#if __SIZEOF_POINTER__ == 4
static_assert(offsetof(MyBaseArgs, output_element) == 0, "MyBaseArgs ABI mismatch");
static_assert(offsetof(MyBaseArgs, input_element) == 4, "MyBaseArgs ABI mismatch");
static_assert(offsetof(MyBaseArgs, inner_dim) == 8, "MyBaseArgs ABI mismatch");
static_assert(offsetof(MyBaseArgs, outer_num) == 12, "MyBaseArgs ABI mismatch");
static_assert(offsetof(MyBaseArgs, c_div_x) == 16, "MyBaseArgs ABI mismatch");
static_assert(offsetof(MyBaseArgs, c_remainder) == 20, "MyBaseArgs ABI mismatch");
static_assert(offsetof(MyBaseArgs, shift) == 24, "MyBaseArgs ABI mismatch");
#endif

// Bit layout MUST stay identical to esp-dl/spec/rules/<base>.py::pack_<base>_key
inline constexpr uint16_t mybase_pack_key(int dtype, int c_align)
{
    return static_cast<uint16_t>((dtype & 0x3) | ((c_align & 0x1) << 2));
}

mybase_fn_t mybase_select_kernel(const MyBaseArgs &args);

} // namespace base
} // namespace dl
```

**Selection implementation** (`esp-dl/dl/base/kernel/dl_<base>_kernel.cpp`):

```cpp
#include "dl_<base>_kernel.hpp"
#include "dl_<base>_c.hpp"
#include "esp_log.h"
#include <algorithm>

#if CONFIG_PIE_V1_BOOST
extern "C" {
void dl_tie728_s8_mybase(void *args);
void dl_tie728_s16_mybase(void *args);
}
#elif CONFIG_PIE_V2_BOOST
extern "C" {
void dl_esp32p4_s8_mybase(void *args);
void dl_esp32p4_s16_mybase(void *args);
}
#endif

namespace dl {
namespace base {

struct dl_<base>_sel_row {
    uint16_t key;
    void (*fn)();
};

static const dl_<base>_sel_row dl_<base>_sel[] = {
#include "select/dl_<op>_select.inc"
    {0, nullptr},
};

mybase_fn_t mybase_select_kernel(const MyBaseArgs &args)
{
    int dtype = 0; // s8
    if (args.quant_type == QUANT_TYPE_SYMM_16BIT) {
        dtype = 1;
    } else if (args.quant_type == QUANT_TYPE_FLOAT32) {
        dtype = 2;
    } else if (args.quant_type != QUANT_TYPE_SYMM_8BIT) {
        return nullptr;
    }

#if CONFIG_PIE_V1_BOOST || CONFIG_PIE_V2_BOOST
    const int c_align = (dtype != 2 && args.c_remainder == 0) ? 1 : 0;
#else
    const int c_align = 0;
#endif

    const uint16_t key = mybase_pack_key(dtype, c_align);
    const dl_<base>_sel_row *first = dl_<base>_sel;
    const dl_<base>_sel_row *last = dl_<base>_sel + (sizeof(dl_<base>_sel) / sizeof(dl_<base>_sel[0]) - 1);
    const dl_<base>_sel_row *it =
        std::lower_bound(first, last, key, [](const dl_<base>_sel_row &e, uint16_t k) { return e.key < k; });
    if (it == last || it->key != key || !it->fn) {
        ESP_LOGE("MyBase", "no MyBase kernel for packed key 0x%04x (dtype=%d, c_align=%d)", key, dtype, c_align);
        return nullptr;
    }
    return reinterpret_cast<mybase_fn_t>(it->fn);
}

} // namespace base
} // namespace dl
```

---

### 1.3 Self-Contained 1-Arg C Reference (`dl/base/kernel/dl_<base>_c.hpp/.cpp`) {#c-reference}

**Header** (`esp-dl/dl/base/kernel/dl_<base>_c.hpp`):

```cpp
#pragma once

#include "dl_<base>_kernel.hpp"

namespace dl {
namespace base {

template <typename T>
void mybase_c_quant(void *args_ptr);

void mybase_c_f32(void *args_ptr);

} // namespace base
} // namespace dl

// Symbol names must match esp-dl/spec/rules/<base>.py exactly
inline constexpr auto dl_c_s8_mybase = &dl::base::mybase_c_quant<int8_t>;
inline constexpr auto dl_c_s16_mybase = &dl::base::mybase_c_quant<int16_t>;
inline constexpr auto dl_c_f32_mybase = &dl::base::mybase_c_f32;
```

**Implementation** (`esp-dl/dl/base/kernel/dl_<base>_c.cpp`):

```cpp
#include "dl_<base>_c.hpp"
#include "dl_tool.hpp"

namespace dl {
namespace base {

template <typename T>
void mybase_c_quant(void *args_ptr)
{
    const auto &args = *static_cast<const MyBaseArgs *>(args_ptr);
    const T *in = static_cast<const T *>(args.input_element);
    T *out = static_cast<T *>(args.output_element);

    for (int32_t r = 0; r < args.outer_num; ++r) {
        const T *x_row = in + static_cast<size_t>(r) * args.inner_dim;
        T *y_row = out + static_cast<size_t>(r) * args.inner_dim;
        for (int32_t i = 0; i < args.inner_dim; ++i) {
            int32_t acc = static_cast<int32_t>(x_row[i]); // replace with op math
            acc = tool::shift_and_round(acc, args.shift);
            tool::truncate(y_row[i], acc);
        }
    }
}

void mybase_c_f32(void *args_ptr)
{
    const auto &args = *static_cast<const MyBaseArgs *>(args_ptr);
    const float *in = static_cast<const float *>(args.input_element);
    float *out = static_cast<float *>(args.output_element);
    const size_t n = static_cast<size_t>(args.outer_num) * static_cast<size_t>(args.inner_dim);
    for (size_t i = 0; i < n; ++i) {
        out[i] = in[i]; // replace with direct float32 math
    }
}

template void mybase_c_quant<int8_t>(void *);
template void mybase_c_quant<int16_t>(void *);

} // namespace base
} // namespace dl
```

---

### 1.4 Base Executor & Dual-Core Dispatch (`dl/base/dl_base_<base>.hpp/.cpp`) {#base-executor}

**Header** (`esp-dl/dl/base/dl_base_<base>.hpp`):

```cpp
#pragma once

#include "dl_base.hpp"
#include "dl_tensor_base.hpp"

namespace dl {
namespace base {

class MyBase {
public:
    MyBase(int axis = -1, float eps = 1e-5f, quant_type_t quant_type = QUANT_TYPE_NONE) :
        m_axis(axis), m_eps(eps), m_quant_type(quant_type)
    {
    }

    ~MyBase() = default;

    void operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode = RUNTIME_MODE_AUTO) const;

    int axis() const { return m_axis; }
    quant_type_t quant_type() const { return m_quant_type; }

protected:
    // Defined privately in dl_base_<base>.cpp; keeps MyBaseArgs and internal helpers out of this header.
    struct Impl;

private:
    int m_axis;
    float m_eps;
    quant_type_t m_quant_type;
};

} // namespace base
} // namespace dl
```

**Implementation** (`esp-dl/dl/base/dl_base_<base>.cpp`):

```cpp
#include "dl_base_<base>.hpp"
#include "dl_<base>_kernel.hpp"

namespace dl {
namespace base {

struct MyBase::Impl {
    static bool check_args(const MyBase &self, TensorBase *input, TensorBase *output)
    {
        // Validate input/output pointers, shapes, dtypes, and limits before allocating MyBaseArgs...
        return true;
    }

    static void fill_args(const MyBase &self, MyBaseArgs &args, TensorBase *input, TensorBase *output)
    {
        // Populate every ABI-locked MyBaseArgs field explicitly (no args = {} memset)...
    }

#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1
private:
    static constexpr size_t kAutoDualCoreMinElements = 768;

    static __attribute__((noinline)) void split_and_dispatch_dual_core(mybase_fn_t fn, MyBaseArgs &t0)
    {
        const int32_t half = t0.outer_num / 2;
        const size_t elem_bytes =
            (t0.quant_type == QUANT_TYPE_SYMM_8BIT) ? 1 : ((t0.quant_type == QUANT_TYPE_SYMM_16BIT) ? 2 : 4);
        const size_t byte_off = static_cast<size_t>(half) * static_cast<size_t>(t0.inner_dim) * elem_bytes;

        MyBaseArgs t1 = t0;
        t1.outer_num -= half;
        t1.input_element = static_cast<const uint8_t *>(t0.input_element) + byte_off;
        t1.output_element = static_cast<uint8_t *>(t0.output_element) + byte_off;
        t0.outer_num = half;
        forward_dual_core(fn, &t0, &t1);
    }

public:
    static bool try_dispatch_dual_core(mybase_fn_t fn, MyBaseArgs &args, runtime_mode_t mode)
    {
        if (mode != RUNTIME_MODE_MULTI_CORE && mode != RUNTIME_MODE_AUTO) {
            return false;
        }
        if (args.outer_num < 2) {
            return false;
        }
        if (mode == RUNTIME_MODE_AUTO &&
            static_cast<size_t>(args.outer_num) * static_cast<size_t>(args.inner_dim) < kAutoDualCoreMinElements) {
            return false;
        }
        split_and_dispatch_dual_core(fn, args);
        return true;
    }
#endif
};

void MyBase::operator()(TensorBase *input, TensorBase *output, runtime_mode_t mode) const
{
    if (!Impl::check_args(*this, input, output)) {
        return;
    }
    MyBaseArgs args;
    Impl::fill_args(*this, args, input, output);
    mybase_fn_t fn = mybase_select_kernel(args);
    if (!fn) {
        return;
    }
#if CONFIG_FREERTOS_NUMBER_OF_CORES == 1
    (void)mode;
    fn(&args);
#else
    if (!Impl::try_dispatch_dual_core(fn, args, mode)) {
        fn(&args);
    }
#endif
}

} // namespace base
} // namespace dl
```

---

### 1.5 Spec Rules & Registry (`esp-dl/spec/rules/<base>.py`) {#spec-rules}

```python
# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""MyBase operator kernel selection rules and node feature extractor."""

from __future__ import annotations

from typing import Any

from .. import select_target

OP_TYPES: tuple[str, ...] = ("MyOp",)
_DTYPE: dict[str, int] = {"s8": 0, "s16": 1, "f32": 2}


def pack_mybase_key(dtype: str, c_align: int) -> int:
    # Must stay bit-identical to C++ mybase_pack_key()
    return (_DTYPE[dtype] & 0x3) | ((c_align & 0x1) << 2)


def pack_mybase_rule(rule: dict[str, Any]) -> int:
    return pack_mybase_key(dtype=str(rule["dtype"]), c_align=int(rule["c_align"]))


def mybase_rules(target: str, op_filter: str | None = None) -> list[dict[str, Any]]:
    cur_target = select_target(target)
    if op_filter is not None and op_filter not in OP_TYPES:
        return []

    has_pie = cur_target in ("esp32p4", "esp32s31", "esp32s3")
    pie_prefix = "dl_esp32p4" if cur_target in ("esp32p4", "esp32s31") else "dl_tie728"

    rules: list[dict[str, Any]] = []
    for dtype in ("s8", "s16", "f32"):
        rules.append({"target": cur_target, "op": "MyOp", "dtype": dtype, "c_align": 0, "fn": f"dl_c_{dtype}_mybase"})
        if has_pie and dtype in ("s8", "s16"):
            rules.append({"target": cur_target, "op": "MyOp", "dtype": dtype, "c_align": 1, "fn": f"{pie_prefix}_{dtype}_mybase"})
    return rules


def mybase_select_rows(idf_target: str, active_kernels: set[str] | None = None) -> list[tuple[int, str]]:
    cur_target = select_target(idf_target)
    by_key: dict[int, str] = {}
    for r in mybase_rules(cur_target):
        k = pack_mybase_rule(r)
        fn = str(r["fn"])
        if k in by_key and by_key[k] != fn:
            raise ValueError(f"mybase_rules: conflicting rules for key {k:#06x} on target {cur_target!r}")
        by_key[k] = fn
    return [(k, fn) for k, fn in sorted(by_key.items()) if active_kernels is None or fn in active_kernels]


def mybase_legal_kernels(idf_target: str, op: str | None = None) -> set[str]:
    return {str(r["fn"]) for r in mybase_rules(select_target(idf_target), op_filter=op)}


def select_mybase_node_kernels(
    nd: dict[str, Any],
    inits: dict[str, Any],
    val_infos: dict[str, Any],
    idf_target: str,
    row_map: dict[int, str] | None = None,
) -> list[str]:
    # Extract dtype & shape features from nd / val_infos, compute key, look up fn in row_map
    ...
```

Then hook `<base>` into:
- `esp-dl/spec/registry.py` (`ALL_SELECT_TABLES`, `ALL_BASES`, `ALL_MODULES`, `module_base`, `module_legal_kernels`, `base_legal_kernels`) and `esp-dl/dl/module/src/dl_module_creator.cpp` (add `#include` if new header)
- `esp-dl/spec/generate.py` (`validate_select()` + write `select/dl_<op>_select.inc` inside `write_all_select_tables()`)
- `esp-dl/spec/resolve.py` (call `select_<base>_node_kernels` when `op_type in OP_TYPES`)

---

### 1.6 Host Strip-Select Verifier (`tools/host_test/strip_cases/<base>.py`) {#host-verifier}

```python
# SPDX-FileCopyrightText: 2026 Espressif Systems (Shanghai) CO LTD
# SPDX-License-Identifier: MIT
"""Host --strip selection & Python/C++ key parity verifier for base ``mybase``."""

from __future__ import annotations

import pathlib

from common import (
    ESP_DL_DIR,
    STRIP_TARGETS,
    STUB_DIR,
    CaptureRowMap,
    compile_and_run,
    extract_cpp_tail,
    parse_inc_symbols,
    run_spec_generate_strip,
)
from spec import SPEC_VERSION, registry
from spec.rules.mybase import mybase_rules, mybase_select_rows, select_mybase_node_kernels


def verify(tmp: pathlib.Path) -> None:
    print(f"=== [mybase] --strip selection & Python/C++ key parity ({' / '.join(STRIP_TARGETS)}) ===")
    select_tail = extract_cpp_tail(
        "dl/base/kernel/dl_mybase_kernel.cpp",
        "namespace dl {\nnamespace base {\n\nstruct dl_mybase_sel_row",
    )
    # For each target in STRIP_TARGETS ("esp32", "esp32s2", "esp32c2", "esp32s3", "esp32p4"):
    # 1. Run select_mybase_node_kernels with CaptureRowMap on boundary nodes (subset < full rules)
    # 2. Emit boundary.req.yml -> run_spec_generate_strip(target, req_yml, out_dir)
    # 3. Parse dl_mybase_select.inc, assert len(stripped_rows) < len(mybase_rules(target))
    # 4. Generate C++ harness defining stub symbols + select_tail, assert got_key == exp_key & got_fn == &exp_fn
    # 5. compile_and_run(...)
    ...
```

Run with: `python3 tools/host_test/test_strip_select.py --base mybase`

---

## 2. Lightweight Non-Table Operators {#lightweight-operators}

### 2.1 Activation with LUT

Reference: `dl_module_lut.hpp`, `dl_module_hard_swish.hpp`

Non-linear quantized activations (Sigmoid, Tanh, HardSwish, Gelu, etc.) use a precomputed LUT
exported by `esp-ppq`. For `QUANT_TYPE_FLOAT32`, compute the formula directly in C++ without LUT.

### 2.2 Shape Manipulation Operator

Reference: `dl_module_reshape.hpp`, `dl_module_transpose.hpp`

Metadata-only or simple layout ops typically use `MODULE_INPLACE_UNCHANGED_BUFFER` and need no
Base/Kernel layer. Register them in `esp-dl/spec/registry.py::ALL_MODULES` (with `module_base()`
returning `None`).

---

## 3. Naming Conventions {#naming-conventions}

| Layer | Pattern | Example |
|-------|---------|---------|
| Module header | `dl/module/include/dl_module_<op_snake>.hpp` | `dl_module_conv.hpp`, `dl_module_layer_normalization.hpp` |
| Base executor | `dl/base/dl_base_<base>.hpp/.cpp` | `dl_base_conv.hpp/.cpp` |
| Kernel ABI + table | `dl/base/kernel/dl_<base>_kernel.hpp/.cpp` | `dl_conv_kernel.hpp/.cpp` |
| C reference kernel | `dl/base/kernel/dl_<base>_c.hpp/.cpp` | `dl_c_s8_<op>`, `dl_c_s16_<op>`, `dl_c_f32_<op>` |
| PIE V1 ASM (ESP32-S3) | `dl/base/isa/tie728/dl_tie728_<base>.S` | `dl_tie728_s8_<op>`, `dl_tie728_s16_<op>` |
| PIE V2 ASM (P4 / S31) | `dl/base/isa/esp32p4/dl_esp32p4_<base>.S` | `dl_esp32p4_s8_<op>`, `dl_esp32p4_s16_<op>` |
| Generated table | `select/dl_<op>_select.inc` | `select/dl_conv_select.inc` |
| Spec rule module | `esp-dl/spec/rules/<base>.py` | `esp-dl/spec/rules/conv.py` |
| Host verifier module | `tools/host_test/strip_cases/<base>.py` | `tools/host_test/strip_cases/conv.py` |

---

## 4. 1-Arg Self-Contained PIE SIMD Assembly Templates {#simd-template}

### 4.1 ESP32-S3 TIE728 (`dl/base/isa/tie728/dl_tie728_<base>.S`)

```asm
/*
 * Self-contained 1-arg PIE V1 (TIE728) kernels for ESP32-S3.
 * ABI: void fn(void *args)  ->  a2 = args_ptr (offsets locked in dl_<base>_kernel.hpp)
 */

.macro tie728_mybase_kernel fname, is_s16
    .section .text.\fname, "ax", @progbits
    .align 4
    .global \fname
    .type   \fname, @function
\fname:
    entry sp, 32

    l32i a3, a2, 0          /* output_element */
    l32i a4, a2, 4          /* input_element */
    l32i a5, a2, 12         /* outer_num */
    l32i a6, a2, 16         /* c_div_x */
    /* ... outer loop + 128-bit SIMD inner loop + tail handling ... */

    retw.n
.endm

tie728_mybase_kernel dl_tie728_s8_mybase, 0
tie728_mybase_kernel dl_tie728_s16_mybase, 1
```

### 4.2 ESP32-P4 / ESP32-S31 RISC-V PIE V2 (`dl/base/isa/esp32p4/dl_esp32p4_<base>.S`)

```asm
/*
 * Self-contained 1-arg PIE V2 kernels for ESP32-P4 & ESP32-S31.
 * ABI: void fn(void *args)  ->  a0 = args_ptr (offsets locked in dl_<base>_kernel.hpp)
 * Note: PIE 4-bit AR register encoding supports ONLY: s0, s1, a0..a5, t3..t6, s8..s11.
 */

    .option push
    .option norvc

.macro p4_mybase_kernel fname, is_s16
    .section .text.\fname, "ax", @progbits
    .align 4
    .global \fname
    .type   \fname, @function
\fname:
    lw a1, 0(a0)            /* output_element */
    lw a2, 4(a0)            /* input_element */
    lw t0, 12(a0)           /* outer_num */
    lw t1, 16(a0)           /* c_div_x */
    /* ... outer loop + 128-bit PIE SIMD inner loop + tail handling ... */

    ret
.endm

p4_mybase_kernel dl_esp32p4_s8_mybase, 0
p4_mybase_kernel dl_esp32p4_s16_mybase, 1

    .option pop
```

### 4.3 Critical Assembly Rules

- **Per-symbol `.section .text.<sym>, "ax", @progbits` is mandatory** — otherwise `--gc-sections`
  retains the entire `.S` file whenever any single symbol is referenced.
- **Never use shared `.section .iram1`** (use `.section .text.<symbol>, "ax", @progbits`; only tight scalar hot loops may use per-symbol `.section .iram1.<symbol>, "ax", @progbits`).
- **Self-contained 1-arg for new/refactored ops**: `a2 = args` (S3) / `a0 = args` (P4/S31). Avoid splitting outer loops across a C trampoline and an inner 3-arg assembly helper (legacy Conv still wraps 3-arg inner PIE kernels in `dl_conv_kernel.cpp`).
- **Declare `extern "C"` symbols inside `dl_<base>_kernel.cpp`** (not globally in `dl_base_isa.hpp`)
  so kernel declarations remain scoped to their table-driven Base.
