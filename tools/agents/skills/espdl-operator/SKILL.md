---
name: espdl-operator
description: >
  End-to-end guide for implementing, refactoring, testing, and optimizing neural network operators
  in the ESP-DL framework. Covers the unified 4-layer architecture (thin Module, Base executor with
  dual-core splitting, ABI-locked 1-arg self-contained C & PIE SIMD kernels, table-driven kernel
  selection), compile-time operator/kernel stripping (`spec/` + per-symbol ASM sections + `--gc-sections`),
  host strip-select parity tests (`tools/host_test/`), esp-ppq quantization integration, Docker-based
  build/test, and inference alignment between esp-dl and esp-ppq.
  Use this skill whenever the user wants to add a new operator, refactor an existing operator to the
  new architecture, implement C or PIE SIMD kernels, wire up compile-time stripping rules, add
  quantization support, or test/validate operator correctness.
  Also triggers for "算子实现", "算子重构", "添加算子", "SIMD优化", "编译裁剪", "核选择表", "量化支持", "算子对齐" and similar phrases.
---

# ESP-DL Operator Development & Refactoring Skill

This skill guides you through the complete lifecycle of **adding a new operator** or **refactoring
an existing operator** in ESP-DL: from the thin C++ Module and Base/Kernel layers, through
compile-time strip rules (`spec/`) and host CI gates (`tools/host_test/`), through quantization
support in `esp-ppq`, to Docker-based hardware validation that aligns `esp-ppq` and `esp-dl`.

## Workflow Continuity — Read This First

This skill describes a multi-phase pipeline:
research → implement/refactor → spec & host gate → esp-ppq → ops_test → Docker & hardware test → optimize → document.

The most critical transitions are:
1. **Run Host CI gates (`tools/host_test/`) immediately** after C++ / `spec/` changes — they compile
   and run on the host in seconds without Docker or hardware.
2. **Proceed immediately to Docker Build & Test (Phase 7)** after all code and test-config changes
   are complete — do not pause to ask "should I run tests now?".

The only reasons to pause before testing are:
- You need information the user hasn't provided (e.g., target chip, Docker image location)
- A build/compilation error requires the user's input to resolve
- The user explicitly asked you to stop at a certain phase

When multiple files need modification, complete ALL code changes first (Phases 2–6 as applicable),
run the Host CI gates, then run the Docker/hardware pipeline once.

---

## Architecture Overview & Project Layout

Modern ESP-DL compute operators follow a **4-layer table-driven architecture** designed for
zero-overhead runtime dispatch, dual-core reuse, and link-time `--gc-sections` stripping:

```
Module (dl/module/include/dl_module_<op>.hpp)
  └─ Thin shell: deserialize(), get_output_shape(), forward() -> base::<Base>()
       └─ Base Executor (dl/base/dl_base_<base>.hpp/.cpp)
            └─ check_args(), fill_args(), select_kernel(), inline try_dispatch_dual_core() -> noinline split_and_dispatch_dual_core()
                 └─ Kernel Table (dl/base/kernel/dl_<base>_kernel.hpp/.cpp)
                      └─ ABI-locked Args + packed uint8_t/uint16_t key + std::lower_bound over select/dl_<op>_select.inc
                           ├─ C Reference (dl/base/kernel/dl_<base>_c.hpp/.cpp): 1-arg dl_c_<dtype>_<op>(void *args)
                           └─ PIE SIMD ASM (dl/base/isa/{tie728,esp32p4}/dl_<isa>_<base>.S): 1-arg + per-symbol .section
```

### Core Architectural Invariants (Read Before Coding)

1. **Self-contained 1-arg kernel ABI (standard for new & refactored ops)**: Every newly added or
   refactored C and PIE assembly kernel uses the exact signature `void (*)(void *args)` — identical
   to `dl::base::dual_core_task_t`. All loops (inner SIMD, outer rows / N-D odometer, tail handling,
   rounding/truncation) live inside the kernel so the Base layer can pass `fn` directly to
   `dl::base::forward_dual_core(fn, &args[0], &args[1])`. (Note: legacy Conv inner PIE kernels keep
   their 3-arg `(out, in, args)` signature and are wrapped into 1-arg `dual_core_task_t` table
   entries via `conv_loop_pie_*` in `dl_conv_kernel.cpp`.)
2. **ABI-locked `Args` struct**: Leading fields read by assembly MUST use fixed-width types
   (`void *`, `int32_t`, `float`) and be locked with `#if __SIZEOF_POINTER__ == 4` +
   `static_assert(offsetof(...))`. C++-only metadata (such as `quant_type`, op enum, alignment
   flags used only by `select_kernel`) goes after the locked header.
3. **Table-driven kernel selection (no scattered `#if CONFIG_PIE_*` dispatch)**: `dl_<base>_kernel.cpp`
   packs runtime features into a compact unsigned integer key (`uint8_t` or `uint16_t`, e.g., `uint16_t`
   for `conv`, `uint8_t` for `elemwise`) and runs `std::lower_bound` over one or more generated
   `#include "select/dl_<op>_select.inc"` tables. `esp-dl/spec/rules/<base>.py` uses the **exact same bit
   layout** to generate either the full table(s) or a stripped subset.
4. **Per-symbol ASM sections (mandatory for `--gc-sections`)**: Every global assembly function
   MUST be placed in its own per-symbol section `.section .text.<symbol_name>, "ax", @progbits`
   (or `.section .iram1.<symbol_name>, "ax", @progbits` only for small IRAM-critical scalar kernels
   such as Xtensa/RISC-V MAC loops). Never put multiple functions into shared `.text` or shared
   `.iram1` (that breaks linker dead-code stripping). Note that unrefactored legacy `.S` files in
   the tree are migrated incrementally as each operator family is refactored.
5. **Module registration rows are generated from `spec/registry.py`**:
   `dl_module_creator.cpp` includes all module headers directly and pulls registration rows from
   generated `dl_module_register.inc`. Adding an operator means adding its `#include` (if new header)
   to `dl_module_creator.cpp` and registering the op name in `esp-dl/spec/registry.py`.
6. **Python/C++ parity enforced by Host CI**: Every select-table family in
   `spec/registry.py::ALL_SELECT_TABLES` MUST have a matching verifier
   `tools/host_test/strip_cases/<family>.py`. `tools/host_test/test_strip_select.py`
   dynamically imports every entry in `ALL_SELECT_TABLES` and fails CI if a verifier is missing.

### Project Layout

```
esp-dl/esp-dl/                                 # esp-dl component directory inside repo root `esp-dl/`
├── dl/module/include/dl_module_<op>.hpp       # Module layer: thin deserialize / shape / forward wrapper
├── dl/module/src/dl_module_creator.cpp        # Static module includes + generated dl_module_register.inc
├── dl/base/dl_base_<base>.hpp/.cpp            # Base executor class: fill_args, try_dispatch_dual_core, operator()
├── dl/base/kernel/dl_<base>_kernel.hpp/.cpp   # ABI-locked Args, packed key, select/dl_<op>_select.inc lookup
├── dl/base/kernel/dl_<base>_c.hpp/.cpp        # Self-contained 1-arg C reference kernels (S8/S16/F32)
├── dl/base/isa/tie728/dl_tie728_<base>.S      # ESP32-S3 PIE V1 (TIE728) SIMD kernels (per-symbol sections)
├── dl/base/isa/esp32p4/dl_esp32p4_<base>.S    # ESP32-P4 & ESP32-S31 PIE V2 SIMD kernels (per-symbol sections)
├── spec/
│   ├── registry.py                            # Canonical ALL_MODULES, ALL_BASES, ALL_SELECT_TABLES, kernel lookup
│   ├── rules/<base>.py                        # Kernel rules, pack_<base>_key, node feature extractor
│   ├── resolve.py                             # .espdl -> .req.yml resolver
│   ├── merge.py                               # Multi-.req.yml validator & union merger
│   └── generate.py                            # Generates dl_module_register.inc & select/dl_<op>_select.inc
├── cmake/strip.cmake & strip_finalize.cmake   # Two-phase compile-time stripping CMake pipeline
esp-dl/tools/host_test/                        # Repo-root `tools/host_test/`
├── test_strip_select.py                       # Dynamic Host CI gate across ALL_SELECT_TABLES (5 compile-group targets)
├── strip_cases/<base>.py                      # Per-base --strip & Python/C++ key parity verifier (1:1 with spec/rules/)
├── test_dual_core_split.py                    # Dynamic Host CI gate for dual-core split invariants (P4/S3/ESP32 + half-even)
└── split_cases/<base>.cpp[/.py]               # Per-base try_dispatch_dual_core white-box tests (optional .py hook)
esp-dl/tools/ops_test/
├── config/op_cfg.toml                         # Test configurations per operator
├── torch_ops_test.py / onnx_ops_test.py       # PyTorch / ONNX test model builders
└── gen_test_cases.py                          # Generates quantized & float32 .espdl test models
esp-dl/test_apps/esp-dl/                       # On-device model test application
esp-dl/test_apps/dl_pie_func/                  # Low-level PIE kernel boundary & precision unit tests

esp-ppq/esp_ppq/
├── quantization/quantizer/EspdlQuantizer.py   # Quantization config per op type
├── parser/espdl/espdl_typedef.py              # Op set classifications (layout & export)
├── parser/espdl/export_patterns.py            # Export pattern rules (LUT, layout, fusion)
├── IR/base/opdef.py                           # OpSocket definitions for dispatch
└── executor/op/torch/espdl.py                 # LUT computation backend
```

---

## Phase 1: Research, Classify & Determine Scope

### 1.1 Read the ONNX Specification

Look up the operator at `https://onnx.ai/onnx/operators/onnx__<OpName>.html`.
Understand its inputs, outputs, attributes, broadcasting rules, axis semantics, and edge cases.

### 1.2 Classify the Operator (Table-Driven vs. Lightweight)

Decide whether the operator belongs to a **table-driven Base** (recommended for all compute-heavy
operators, multi-op families, or anything with SIMD/alignment/dtype kernel variants) or a
**lightweight non-table Module** (shape-only ops, pure LUT activations, or trivial single-loop ops):

| Category | Architecture | Current In-Repo Reference |
|----------|-------------|---------------------------|
| **Convolution / Gemm / MatMul** | Table-driven Base (`conv`) | `dl_module_conv.hpp`, `dl_base_conv.*`, `dl_conv_kernel.*`, `spec/rules/conv.py`, `strip_cases/conv.py` |
| **Elementwise binary (16 ops)** | Table-driven Base (`elemwise`) | `dl_module_elemwise.hpp`, `dl_base_elemwise.*`, `dl_elemwise_kernel.*`, `spec/rules/elemwise.py`, `strip_cases/elemwise.py` |
| **Reduce (10 ops)** | Table-driven Base (`reduce`) | `dl_module_reduce.hpp`, `dl_base_reduce.*`, `dl_reduce_kernel.*`, `spec/rules/reduce.py`, `strip_cases/reduce.py` |
| **Normalization** | Table-driven Bases (`layernorm`, `lpnorm`, `rmsnorm`) | `dl_module_{layer,lp,rms}_normalization.hpp`, `dl_base_{layernorm,lpnorm,rmsnorm}.*`, `spec/rules/*norm.py`, `strip_cases/*norm.py` |
| **Pooling / Unary Compute** | Table-driven Base (recommended when refactoring/adding SIMD) | Follow `references/esp-dl-templates.md` §1 |
| **Activation (LUT)** | Lightweight Module (no `.inc` kernel table) | `dl_module_lut.hpp`, `dl_module_hard_swish.hpp` |
| **Shape manipulation** | Lightweight Module (no Base layer) | `dl_module_reshape.hpp`, `dl_module_transpose.hpp` |

Always read `references/esp-dl-templates.md` and inspect a minimal clean reference such as
`dl_base_layernorm.*` / `dl_layernorm_kernel.*` / `spec/rules/layernorm.py` (or `elemwise` /
`reduce` / `conv` for multi-op or complex alignment/broadcast patterns) before writing code.

### 1.3 Determine Data-Type Scope (`int8`, `int16`, `float32`)

**Default rule: ALL operators MUST implement `float32` unless technically impossible.**
Float32 preserves full accuracy without quantization loss and is the fastest baseline for
debugging computation logic and layout bugs.

- **Always support `float32`**: Conv, Gemm, MatMul, Elementwise arithmetic/min/max, Reduce,
  Normalization (LayerNorm/LpNorm/RMSNorm), Pooling, Activations, RNN, Shape ops.
- **Only exceptions**: Ops whose output semantics are inherently non-float (e.g. boolean
  comparisons or index outputs like `ArgMax`, though comparisons may still accept float32 inputs
  depending on ONNX semantics).

In the table-driven architecture, `float32` is handled uniformly as a C reference row
(`dl_c_f32_<op>`) inside `select/dl_<op>_select.inc` — no SIMD needed, no special-case branches in the
Module layer.

---

## Phase 2: Implement the Module Layer (`dl/module/include/` + `spec/registry.py`)

Create `esp-dl/dl/module/include/dl_module_<op_snake>.hpp` (or add an alias/specialization inside
a family header when multiple ops share one Base executor).

### 2.1 Thin Module Responsibilities

Keep `Module` subclasses intentionally thin:

1. **Inherit from `dl::module::Module`** (`#pragma once`, namespace `dl::module`).
2. **Hold a `base::<Base>` member** initialized in the constructor with ONNX attributes and `quant_type`.
3. **Implement `get_output_shape()`** — shape inference from `input_shapes`.
4. **Implement `forward()`** — fetch `TensorBase *` pointers from `ModelContext` and delegate to
   `m_base(inputs..., output, mode)`. Do **not** duplicate `forward_template<T>()`, `forward_args()`,
   or `module_forward_dual_core()` in the Module when a Base executor class is used.
5. **Implement static `deserialize(fbs::FbsModel *, std::string)`** — read attributes from FlatBuffers
   and construct the module (choose `MODULE_INPLACE_CHANGED_BUFFER` vs `MODULE_NON_INPLACE` carefully
   when input/output element sizes or broadcast patterns differ).
6. **Implement `print()`** — concise `ESP_LOGI` summary for debugging.

### 2.2 Register the Module in `dl_module_creator.cpp` & `esp-dl/spec/registry.py`

`dl_module_register.inc` is generated by `esp-dl/spec/generate.py` from `esp-dl/spec/registry.py`:

1. Add the PascalCase ONNX op name (matching `dl::module::<OpName>`) to `ALL_MODULES` in
   `esp-dl/spec/registry.py` (or to `<BASE>_OP_TYPES` in `esp-dl/spec/rules/<base>.py` if it
   belongs to a table-driven family, which is unpacked into `ALL_MODULES`).
2. Add `#include "dl_module_<op>.hpp"` to `esp-dl/dl/module/src/dl_module_creator.cpp` (if not
   already included via a family header).
3. `esp-dl/CMakeLists.txt` automatically globs `dl/base`, `dl/base/kernel`, and the target's
   `dl/base/isa/<isa>` directories — no manual source list edits are needed unless adding a new directory.

See `references/esp-dl-templates.md` §1.1 for annotated Module templates.

---

## Phase 3: Implement Base & Kernel Layers (`dl/base/` + `dl/base/kernel/`)

For any compute operator using the table-driven architecture, split the implementation cleanly into
three pairs of files:

### 3.1 Kernel ABI & Selection Table (`dl/base/kernel/dl_<base>_kernel.hpp/.cpp`)

- Define `using <base>_fn_t = void (*)(void *args);`.
- Define `struct <Base>Args` with assembly-visible fields first (explicit `void *`, `int32_t`,
  `float`), locked via `#if __SIZEOF_POINTER__ == 4` and `static_assert(offsetof(...))`.
- In `dl_<base>_kernel.cpp`:
  - Declare target PIE symbols under `#if CONFIG_PIE_V1_BOOST` (ESP32-S3) and
    `#elif CONFIG_PIE_V2_BOOST` (ESP32-P4 / ESP32-S31) with `extern "C"`.
  - Define the selection row struct and table (single table or per-op tables for multi-op families):
    ```cpp
    struct dl_<base>_sel_row {
        uint16_t key; // or uint8_t when packed features fit in <= 8 bits
        void (*fn)();
    };

    static const dl_<base>_sel_row dl_<base>_sel[] = {
    #include "select/dl_<op>_select.inc"
        {0, nullptr},
    };
    ```
  - Implement `<base>_pack_key(...)` (bit-identical to Python `pack_<base>_key(...)`) and
    `<base>_select_kernel(const <Base>Args &args)` using `std::lower_bound`.
  - On miss, log `ESP_LOGE("<Base>", "no <Base> kernel for packed key 0x%04x ...", key, ...)` and
    return `nullptr`.

### 3.2 Self-Contained 1-Arg C Reference Kernels (`dl/base/kernel/dl_<base>_c.hpp/.cpp`)

- Implement the C reference path for `s8`, `s16`, and `f32` with the 1-arg signature
  `void dl_c_<dtype>_<op>(void *args)` (or `inline constexpr auto` aliases to a template loop
  function — see `references/esp-dl-templates.md` §1.3).
- Always keep the C reference complete and exact: it serves as the runtime kernel on non-PIE chips
  (`esp32`, `esp32s2`, `esp32c*`), the `f32` kernel on all chips, and the unaligned/non-SIMD
  fallback where applicable.
- **Quantization math safety**: Always use `dl::tool::shift_and_round` and `dl::tool::truncate`
  for quantized shifts/clamping. Never write raw signed left/right shifts that can trigger C++ UB
  on large shifts or `INT32_MIN`.
- **C loop & `-ffast-math` hygiene**:
  - Use canonical counted loops `for (int32_t i = 0; i < n; ++i)` (rather than `while (n--)`) so GCC
    can unroll and schedule cleanly across RISC-V and Xtensa, and hoist invariant range checks out
    of integer hot loops (e.g., safe-range fast path before per-element saturation/div-by-zero checks).
  - Under `-ffast-math` / `-ffinite-math-only`, check float NaN / ±Inf / saturation bounds via
    IEEE-754 integer bit masks (`abs_bits >= 0x43000000` / `0x47000000`) instead of `std::isnan` or
    float comparisons; this stays valid under fast-math and avoids soft-float calls on FPU-less chips.

### 3.3 Base Executor Class (`dl/base/dl_base_<base>.hpp/.cpp`)

- Encapsulate operator attributes in a lightweight C++ class `dl::base::<Base>` with
  `operator()(TensorBase *..., runtime_mode_t mode = RUNTIME_MODE_AUTO) const`, allowing callers
  to invoke the Base layer directly without FlatBuffers.
- Split argument preparation into `check_args(...)` + `fill_args(...)`:
  - `check_args()`: validate shapes/dtypes/limits first, **before** allocating `<Base>Args` on the stack,
    so invalid calls fail fast without touching the args frame.
  - `fill_args()`: coalesce contiguous dimensions (e.g., 2D row/inner or N-D odometer tables) and
    precompute exponents/scales/strides/alignment remainders into a single unzeroed `<Base>Args args;`
    by explicitly assigning every field (avoid redundant `args = {}` `memset`s).
  - Use shifts/masks for runtime power-of-two VLEN divisions (`16 / elem_bytes`), avoiding hardware
    or software integer `div`/`rem` on hot setup paths.
- Multi-core dispatch (gate solely on `#if CONFIG_FREERTOS_NUMBER_OF_CORES > 1`, NOT on PIE macros,
  so non-PIE dual-core chips like ESP32 benefit as well):
  - Implement a lightweight inline `try_dispatch_dual_core(<base>_fn_t fn, <Base>Args &args, runtime_mode_t mode)`
    that checks `mode`, splittable geometry, and the `mode == RUNTIME_MODE_AUTO` threshold first,
    then delegates to a `__attribute__((noinline))` helper
    `static void split_and_dispatch_dual_core(<base>_fn_t fn, <Base>Args &t0)` when a split is confirmed.
  - Reuse caller-owned `t0` in place for Core 0 and allocate only a single copy `<Base>Args t1 = t0;`
    for Core 1 inside the `noinline` helper. On the single-core fast path (`try_dispatch_dual_core`
    returns `false`), zero extra `Args` stack frame is allocated.
  - Thresholds apply **only** to `RUNTIME_MODE_AUTO`; `RUNTIME_MODE_MULTI_CORE` must bypass size/MAC
    thresholds whenever the tensor geometry is splittable (this also ensures small-tensor dual-core
    unit tests actually exercise the split path).
  - When splitting changes geometry/alignment of either half (e.g., Conv padding/spatial splits or
    Elemwise unaligned tail offsets), re-select or guarantee kernel invariance per half (and add a
    host white-box test under `tools/host_test/split_cases/<base>.cpp`, auto-discovered by
    `tools/host_test/test_dual_core_split.py`).

### 3.4 When to Skip the Kernel Table

For shape-only ops (`Reshape`, `Transpose`, `Slice`) or pure LUT activations (`LUT`, `Gelu`),
a `select/dl_<op>_select.inc` kernel table is unnecessary. Keep `module_base(mod)` returning `None` in
`spec/registry.py` so only module-level stripping applies.

---

## Phase 4: Compile-Time Strip Spec & Host Verification (`spec/` + `tools/host_test/`)

**Required for every new or refactored table-driven Base.** Skipping this breaks both full builds
(`select/dl_<op>_select.inc` won't exist) and `--strip` builds.

### 4.1 Add `esp-dl/spec/rules/<base>.py`

Implement the standard rule-module interface (see `esp-dl/spec/rules/conv.py` and
`references/esp-dl-templates.md` §1.5):

- `OP_TYPES: tuple[str, ...]` — PascalCase ONNX op names served by this base.
- `pack_<base>_key(...) -> int` & `pack_<base>_rule(rule) -> int` — **must match C++ bit layout exactly**.
- `<base>_rules(target)` (or `<base>_rules(target, op_filter=None)` for multi-op families) — all
  legal `(key, fn)` rules for the target (remember the 5 physical ISA groups in `spec.TARGET_GROUPS`:
  `esp32` → Xtensa+MAC16, `esp32s2` → Xtensa scalar, `esp32c2`/`esp32c3`/`esp32c5`/`esp32c6` →
  RISC-V scalar, `esp32s3` → PIE V1 `dl_tie728_*`, `esp32p4`/`esp32s31` → PIE V2 `dl_esp32p4_*`).
- `<base>_select_rows(idf_target, active_kernels=None) -> list[tuple[int, str]]` (for single-table
  bases like `conv`) or `<base>_select_tables(idf_target, active_kernels=None) -> dict[str, list[tuple[int, str]]]`
  (for multi-op families like `elemwise`) — sorted by key, rejecting duplicate/conflicting keys,
  optionally filtered by `active_kernels`.
- `<base>_legal_kernels(idf_target, op=None) -> set[str]`.
- `select_<base>_node_kernels(nd, inits, val_infos, idf_target, row_map=None) -> list[str]` —
  predicts the exact kernel(s) a `.espdl` graph node will select at runtime.

### 4.2 Wire into `spec/registry.py`, `spec/generate.py`, and `spec/resolve.py`

1. `esp-dl/spec/registry.py`:
   - Add `"<family>"` to `ALL_SELECT_TABLES` and the base name(s) to `ALL_BASES`.
   - Include `*<BASE>_OP_TYPES` in `ALL_MODULES`.
   - Handle `<base>` in `module_base()`, `module_legal_kernels()`, and `base_legal_kernels()`.
2. `esp-dl/spec/generate.py`:
   - Call `<base>_select_rows(target)` (or `<base>_select_tables(target)`) inside `validate_select()`.
   - Emit `select/dl_<op>_select.inc` inside `write_all_select_tables()`.
3. `esp-dl/spec/resolve.py`:
   - Dispatch nodes with `op_type in <BASE>_OP_TYPES` to `select_<base>_node_kernels(...)`.

### 4.3 Add Host Strip-Select Verifier (`tools/host_test/strip_cases/<family>.py`)

Create `tools/host_test/strip_cases/<family>.py` exposing `verify(tmp: pathlib.Path) -> None`:
- Construct boundary test nodes covering every op in `OP_TYPES`, `S8`/`S16`/`F32`, aligned &
  unaligned shapes, and all feature bits in `pack_<base>_key`.
- Across all representative targets in `STRIP_TARGETS` (derived from `spec.TARGET_GROUPS`):
  1. Call `select_<base>_node_kernels(...)` with `CaptureRowMap` to capture expected `(key, fn)`.
  2. Write a `.req.yml` and run `spec/generate.py --strip` to produce strictly stripped `select/dl_<op>_select.inc` tables.
  3. Compile the real C++ `<base>_select_kernel` tail extracted from `dl_<base>_kernel.cpp` with
     host `g++`, assert both packed-key equality and returned function-pointer equality for every node.

`tools/host_test/test_strip_select.py` discovers `strip_cases.<family>` automatically from
`spec.registry.ALL_SELECT_TABLES` — **you do NOT need to edit `test_strip_select.py`**.

Run immediately on the host (takes a few seconds, no Docker needed):
```bash
python3 tools/host_test/test_strip_select.py --base <family>   # entry in ALL_SELECT_TABLES (e.g. conv, elemwise)
python3 tools/host_test/test_strip_select.py
```

---

## Phase 5: Determine esp-ppq Modifications

Every new operator needs at least TWO checks in `esp-ppq`, because quantization and layout
transformation are independent systems (skip if refactoring an existing op whose `.espdl`
schema did not change):

1. **Quantization registration**: `EspdlQuantizer.quant_operation_types` in
   `esp-ppq/esp_ppq/quantization/quantizer/EspdlQuantizer.py`.
2. **Layout op set (ALWAYS required — for both quantized and float32 exports)**:
   `esp-ppq/esp_ppq/parser/espdl/espdl_typedef.py`. Missing an op set entry causes
   `reset_graph_layout()` to fail with `"Can not reset {op_type} layout"`.

| Op Set in `espdl_typedef.py` | Layout Pattern | When to Use |
|------------------------------|---------------|-------------|
| `CONV_LAYOUT_OP_SET` | `ResetConvLayoutPattern` | Conv, Pool, DepthToSpace — spatial layout ops |
| `PASSIVE_LAYOUT_OP_SET` | `BypassPassiveLayoutPattern` | Activations (`ACTIVATION_OP_SET`) & unary math (`MATH_OP_SET`) |
| `ADD_LIKE_OP_SET` | `BypassAddLikePattern` | Binary elementwise (Add, Sub, Mul, Div, Mod, Pow...) — broadcasting |
| `AXIS_TRANSFORM_OP_SET` | `AxisTransformPattern` | Softmax, Split, Reduce, Norm ops — transforms axis attributes |
| `OTHER_OP_SET` | `RestoreOriginLayoutPattern` | Reshape, Transpose, Gather, GRU... — restores original layout |

Also check:
- Special quantization rules in `create_espdl_quant_config()` (bias 32-bit `PASSIVE_INIT`, FP32 output, etc.)
- Custom `OpSocket` in `esp-ppq/esp_ppq/IR/base/opdef.py` (heterogeneous input platforms)
- Export patterns in `esp-ppq/esp_ppq/parser/espdl/export_patterns.py` & LUT backend in
  `esp-ppq/esp_ppq/executor/op/torch/espdl.py`

See `references/esp-ppq-checklist.md` for the full decision flowchart and code snippets.

---

## Phase 6: Configure Test Cases (`tools/ops_test/`)

### 6.1 Add Test Model Builder

- PyTorch op available → add `class MYOP_TEST(nn.Module)` in `tools/ops_test/torch_ops_test.py`.
- ONNX-only op → add `def MYOP_TEST(config) -> onnx.ModelProto` in `tools/ops_test/onnx_ops_test.py`.

### 6.2 Add Test Configuration (`tools/ops_test/config/op_cfg.toml`)

```toml
[ops_test.MyOp]
test_func = "MYOP_TEST"
quant_bits = ["int8", "int16", "float32"]
package = "torch_ops_test"           # or "onnx_ops_test"
targets = ["esp32", "esp32s3", "esp32p4"]

    [[ops_test.MyOp.cfg]]
    input_shape = [1, 16, 32, 32]
    export_name_prefix = "myop_aligned"

    [[ops_test.MyOp.cfg]]
    input_shape = [1, 3, 7, 11]
    export_name_prefix = "myop_unaligned_edge"
```

Cover at least:
- 16-byte aligned dimensions (SIMD fast path) AND unaligned / short-tail dimensions (`< 16` / `< 8`)
- Small tensors (single-core path) AND large tensors exceeding dual-core `RUNTIME_MODE_AUTO` threshold
- All attribute/axis/broadcasting/padding variants
- Quantization edge cases (negative inputs, saturation, large/small exponents)

**→ All code changes are now complete. Proceed IMMEDIATELY to Phase 7.**

---

## Phase 7: Verification, Docker Build & Hardware Test

### 7.0 Step 0: Host CI Gates (ALWAYS Run First — Seconds, No Docker)

```bash
python3 tools/host_test/test_strip_select.py
python3 tools/host_test/test_dual_core_split.py   # or --base <base> for a single operator
```

Fix any Python/C++ packed-key mismatch, missing kernel symbol, or missing `strip_cases/<base>.py`
before starting any ESP-IDF build.

### 7.1 Docker Run Template

All ESP-IDF + `esp-ppq` builds run inside `espdl/idf-ppq:latest` (auto-built once from
`assets/docker/Dockerfile` if missing):

```bash
# ========== Configuration (set these once) ==========
OP_TYPE="MyOp"                             # ONNX operator name (PascalCase)
TARGET="esp32p4"                           # esp32p4, esp32s31, esp32s3, esp32
ESP_DL_ROOT="/path/to/esp-dl"
ESP_PPQ_ROOT="/path/to/esp-ppq"            # optional, for editable esp-ppq
ESP_DL_IMAGE="espdl/idf-ppq:latest"
SKILL_DIR="/path/to/skills/espdl-operator" # directory containing SKILL.md

# ========== Auto-build Docker image if missing ==========
if ! docker image inspect "${ESP_DL_IMAGE}" > /dev/null 2>&1; then
  echo "Docker image ${ESP_DL_IMAGE} not found. Building (20-30 minutes, one-time)..."
  docker build -t "${ESP_DL_IMAGE}" "${SKILL_DIR}/assets/docker" || exit 1
fi

# ========== Docker base command builder ==========
DOCKER_BASE="docker run --rm -i -v ${ESP_DL_ROOT}:/esp-dl -w /esp-dl"
if [ -n "${ESP_PPQ_ROOT}" ] && [ -d "${ESP_PPQ_ROOT}" ]; then
  DOCKER_BASE="${DOCKER_BASE} -v ${ESP_PPQ_ROOT}:/esp-ppq"
  PPQ_INSTALL="pip install -e /esp-ppq[cpu] > /dev/null 2>&1"
else
  PPQ_INSTALL="pip install esp-ppq > /dev/null 2>&1"
fi
DOCKER_PREAMBLE=". \$IDF_PATH/export.sh && ${PPQ_INSTALL}"
```

### 7.2 Step 1–3: Generate `.espdl` Test Cases, Build App & Generate Pytest

```bash
${DOCKER_BASE} ${ESP_DL_IMAGE} bash -c "${DOCKER_PREAMBLE} && \
  python tools/ops_test/gen_test_cases.py \
    --config tools/ops_test/config/op_cfg.toml \
    --ops ${OP_TYPE} --output-path test_apps/esp-dl/models/${TARGET} \
    --target ${TARGET} --bits 8 && \
  python tools/ops_test/gen_test_cases.py \
    --config tools/ops_test/config/op_cfg.toml \
    --ops ${OP_TYPE} --output-path test_apps/esp-dl/models/${TARGET} \
    --target ${TARGET} --bits 16 && \
  python tools/ops_test/gen_test_cases.py \
    --config tools/ops_test/config/op_cfg.toml \
    --ops ${OP_TYPE} --output-path test_apps/esp-dl/models/${TARGET} \
    --target ${TARGET} --float && \
  python test_apps/build_apps.py test_apps/esp-dl \
    -op ${OP_TYPE} -t ${TARGET} -vv && \
  python test_apps/esp-dl/gen_op_test.py \
    --target ${TARGET} --env ${TARGET} \
    --op_type ${OP_TYPE} \
    --pytest_file test_apps/esp-dl/pytest_espdl_op.py"
```

Note: `--float` (not `--bits 32`) generates `*_f32.espdl` when `"float32"` is in `quant_bits`.

### 7.3 Step 4: Detect Serial Port, Flash & Run on Hardware

**Always probe serial ports programmatically before concluding no device is connected:**

```bash
ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null
SERIAL_PORT=$(ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null | head -1)

${DOCKER_BASE} --device ${SERIAL_PORT} --group-add dialout \
  ${ESP_DL_IMAGE} bash -c "${DOCKER_PREAMBLE} && \
  pytest test_apps/esp-dl/pytest_espdl_op.py \
    --target ${TARGET} --env ${TARGET} \
    --model ${OP_TYPE} -v"
```

### 7.4 Step 5: Verify Compile-Time Stripping (`CONFIG_ESPDL_COMPILE_STRIP=y`)

Also verify that `spec/resolve.py` + `spec/generate.py --strip` resolves the generated `.espdl`
models cleanly and produces a valid stripped build (check `build/esp-idf/<esp-dl>/dl_compile_req.yml`
to confirm only expected modules/kernels are included and no runtime `no <Base> kernel for packed key`
occurs).

### 7.5 Debugging Test Failures

| Type | Model suffix | Tolerance | Common failure causes |
|------|-------------|-----------|----------------------|
| float32 | `*_f32.espdl` | 2e-5 | Computation logic bug, NCHW/NHWC layout mismatch, stride/odometer bug |
| int8 | `*_s8.espdl` | Strict (2e-5) | Quantization config, `shift_and_round` vs truncation, overflow, alignment |
| int16 | `*_s16.espdl` | ±1 allowed | Accumulator width (32b vs 40b/64b), exponent offset, dual-core split offset |

Always debug `float32` first to isolate algorithm/layout issues from quantization issues.

---

## Phase 8: PIE SIMD Assembly Optimization (`dl/base/isa/`)

Add PIE SIMD kernels **after** the C reference passes all tests on hardware. For instruction
encoding, QACC/ACCX/XACC usage, and scheduling details, consult the sibling skills:
- `tools/agents/skills/esp32p4-pie-simd/SKILL.md` (ESP32-P4 & ESP32-S31 PIE V2)
- `tools/agents/skills/esp32s3-pie-simd/SKILL.md` (ESP32-S3 TIE728 PIE V1)

### 8.1 Mandatory Assembly Conventions

1. **One file per Base per ISA**:
   - `esp-dl/dl/base/isa/tie728/dl_tie728_<base>.S` (ESP32-S3, `CONFIG_PIE_V1_BOOST`)
   - `esp-dl/dl/base/isa/esp32p4/dl_esp32p4_<base>.S` (ESP32-P4 & ESP32-S31, `CONFIG_PIE_V2_BOOST`)
   Use `.macro` to share inner/outer loop templates across ops or aligned/unaligned variants.
2. **Per-symbol section (REQUIRED for `--gc-sections` stripping)**:
   ```asm
   .section .text.<symbol_name>, "ax", @progbits
   .align 4
   .global <symbol_name>
   .type   <symbol_name>, @function
   ```
   - **NEVER** use shared `.text` for multiple exported symbols.
   - **NEVER** use shared `.section .iram1` (IRAM is scarce; flash + cache is standard, and only tight scalar hot loops may use per-symbol `.section .iram1.<symbol_name>, "ax", @progbits`).
3. **1-arg calling convention (`void (*)(void *args)`)**:
   - **ESP32-S3 (TIE728 / Xtensa windowed ABI)**: `a2 = args_ptr`, prologue `entry sp, <frame>`, epilogue `retw.n`.
   - **ESP32-P4 / ESP32-S31 (RISC-V PIE V2)**: `a0 = args_ptr`, wrap with `.option push` / `.option norvc` ... `.option pop`. Note PIE's 4-bit AR register encoding restriction (`s0, s1, a0..a5, t3..t6, s8..s11`).
4. **Strict ABI & numerical parity**:
   - Every struct load offset MUST match `static_assert(offsetof(...))` in `dl_<base>_kernel.hpp`.
   - Handle aligned, unaligned, short-tail (`< 16B`), and overflow/watermark boundaries identically to the C kernel.
   - Add or extend boundary tests in `test_apps/dl_pie_func/` when introducing non-trivial SIMD kernels.

### 8.2 Wiring New SIMD Symbols into the Selection Table

1. Declare the new `extern "C"` symbols in `dl_<base>_kernel.cpp` under `CONFIG_PIE_V1_BOOST` / `CONFIG_PIE_V2_BOOST`.
2. Update `esp-dl/spec/rules/<base>.py` so the target's `_isa_prefix` / rule generator emits the new symbol name.
3. Re-run `python3 tools/host_test/test_strip_select.py --base <family>` to verify parity across all 5 compile groups.
4. Re-run Phase 7 on ESP32-S3 and ESP32-P4 hardware (and ESP32 for C fallback).

See `references/esp-dl-templates.md` §4 for complete S3 & P4 1-arg assembly templates.

---

## Phase 9: Alignment Verification & Documentation Updates (REQUIRED)

### 9.1 Alignment Verification

`Model::test()` in `dl_model_base.cpp` compares esp-dl inference outputs against embedded
`esp-ppq` reference values (`export_test_values=True`). If alignment fails, verify:
- `espdl_typedef.py` layout op-set assignment matches esp-dl's layout expectations
- Exponent / requantization math matches `esp-ppq` (and uses `tool::shift_and_round`)
- LUT generation in `executor/op/torch/espdl.py` matches `dl_module_lut.hpp`

### 9.2 Required Documentation Sync

Do **not** consider the task complete until documentation is updated:

1. **Regenerate `operator_support_state.md`** (whenever `op_cfg.toml` or supported dtypes change):
   ```bash
   cd ${ESP_DL_ROOT}
   uv run --with toml --with tabulate \
     python tools/ops_test/gen_ops_markdown.py \
       -c tools/ops_test/config/op_cfg.toml \
       -o .
   ```
2. **Update `docs/zh_CN/tutorials/how_to_strip_operators.rst`** (whenever a new table-driven Base
   is added to `ALL_BASES`): update the covered bases list, generated `select/dl_<op>_select.inc` list,
   and `bases.<base>` documentation.

---

## Quick Reference: Complete Checklist

### esp-dl Module, Base & Kernel files:
- [ ] `esp-dl/dl/module/include/dl_module_<op>.hpp` — Thin Module class (`deserialize`, `get_output_shape`, `forward` delegating to `base::<Base>`)
- [ ] `esp-dl/dl/base/kernel/dl_<base>_kernel.hpp/.cpp` — ABI-locked `Args` (`static_assert`), `pack_key`, `#include "select/dl_<op>_select.inc"`, `std::lower_bound`
- [ ] `esp-dl/dl/base/kernel/dl_<base>_c.hpp/.cpp` — Self-contained 1-arg C reference kernels (`s8`, `s16`, `f32`)
- [ ] `esp-dl/dl/base/dl_base_<base>.hpp/.cpp` — Base executor (`check_args`, `fill_args`, inline `try_dispatch_dual_core`, `noinline split_and_dispatch_dual_core`)
- [ ] `esp-dl/dl/base/isa/tie728/dl_tie728_<base>.S` — S3 PIE V1 1-arg kernels with `.section .text.<sym>, "ax", @progbits` (when optimizing)
- [ ] `esp-dl/dl/base/isa/esp32p4/dl_esp32p4_<base>.S` — P4/S31 PIE V2 1-arg kernels with `.section .text.<sym>, "ax", @progbits` (when optimizing)

### Compile-time strip spec & Host CI gate:
- [ ] `esp-dl/spec/registry.py` — Register module in `ALL_MODULES` (+ `ALL_SELECT_TABLES` / `ALL_BASES` / `module_base` / `*_legal_kernels`) and add `#include` to `dl_module_creator.cpp` if new header
- [ ] `esp-dl/spec/rules/<base>.py` — Rules, `pack_<base>_key`, `<base>_select_rows` / `<base>_select_tables`, `select_<base>_node_kernels`
- [ ] `esp-dl/spec/generate.py` & `esp-dl/spec/resolve.py` — Wire table generation and `.espdl` node kernel resolution
- [ ] `tools/host_test/strip_cases/<base>.py` — Host `--strip` & Python/C++ key parity verifier (`verify(tmp)`)
- [ ] Pass `python3 tools/host_test/test_strip_select.py` (all bases × 5 compile groups: esp32 / esp32s2 / esp32c2 / esp32s3 / esp32p4)

### esp-ppq (for new ops or schema changes):
- [ ] `esp_ppq/quantization/quantizer/EspdlQuantizer.py` — `quant_operation_types` (+ `create_espdl_quant_config()` if special)
- [ ] `esp_ppq/parser/espdl/espdl_typedef.py` — Correct layout op set (**required even for float32**)
- [ ] `esp_ppq/parser/espdl/export_patterns.py` / `IR/base/opdef.py` / `executor/op/torch/espdl.py` (if needed)

### Tests & Documentation:
- [ ] `tools/ops_test/torch_ops_test.py` or `onnx_ops_test.py` + `tools/ops_test/config/op_cfg.toml`
- [ ] Docker: generate `--bits 8`, `--bits 16`, `--float` test cases, build app, run hardware `pytest` across targets
- [ ] Verify `CONFIG_ESPDL_COMPILE_STRIP=y` stripped build
- [ ] Regenerate `operator_support_state.md` and update `docs/zh_CN/tutorials/how_to_strip_operators.rst` (if new Base added)
