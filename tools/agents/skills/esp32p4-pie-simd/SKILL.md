---
name: esp32p4-simd
description: ESP32-P4 PIE (Processor Instruction Extensions) SIMD instruction set reference and optimization guide. Use when working with ESP32-P4 custom AI/DSP SIMD instructions in assembly orintrinsic form, converting scalar code to vectorized SIMD code, or implementing neural network operators for esp-dl. Covers read/write, data exchange, arithmetic, comparison, bitwise logical, shift, and FFT-dedicated instructions with 128-bit QR vector registers.
---

# ESP32-P4 SIMD (PIE) Instruction Set

## Architecture Overview

The ESP32-P4 HP core includes a custom PIE SIMD extension supporting 128-bit vector operations on 8-bit, 16-bit, and 32-bit data elements. It integrates data transfer into arithmetic instructions and supports non-aligned 128-bit vector data access.

### Key Features
- 128-bit general-purpose vector registers (8 QR registers)
- 16 x 8-bit multipliers, 8 x 16-bit multipliers
- 256-bit accumulators (QACC_H, QACC_L) + 40-bit accumulator (XACC)
- Fused load-arithmetic and arithmetic-store instructions
- Configurable rounding and saturation modes
- Hardware misaligned access support

## Registers

### General-Purpose Registers (AR)
Only 16 of 32 RISC-V registers are available for PIE instructions:

| Registers | Description |
|-----------|-------------|
| x8-x15 (s0-s1, a0-a5) | Callee-saved and argument registers |
| x24-x31 (s8-s11, t3-t6) | Additional saved and temporary registers |
| x0-x7, x16-x23 | **NOT available** for PIE instructions |

### Vector Registers (QR)
Eight 128-bit vector registers q0-q7. Each can hold:
- 16 x 8-bit elements
- 8 x 16-bit elements
- 4 x 32-bit elements

| Register | Bits | Access | Usage |
|----------|------|--------|-------|
| q0-q7 | 128 | R/W | Vector operands and results |

### Special Registers

| Register | Bits | Access | Purpose |
|----------|------|--------|---------|
| SAR | 6 | R/W | Shift amount for multiply-shift and vector shift instructions |
| SAR_BYTE | 4 | R/W | Byte shift amount for non-aligned data handling |
| QACC_H | 256 | R/W | High 256-bit accumulator (8 x 32-bit for 8b MAC, 4 x 64-bit for 16b MAC) |
| QACC_L | 256 | R/W | Low 256-bit accumulator |
| XACC | 40 | R/W | 40-bit scalar accumulator for dot-product style accumulation |
| FFT_BIT_WIDTH | 4 | R/W | Bit width configuration for ESP.BITREV (range 3-10 bits) |
| PERF | 32 | R/W | Performance counter register |
| UA_STATE | 128 | R/W | Unaligned state register for FFT instructions |
| CFG | 32 | R/W | Configuration register (rounding mode, saturation enable, misaligned access) |

### CFG Register Fields

| Field | Bits | Description |
|-------|------|-------------|
| vxsat_en | 8 | Enable saturation status |
| vxrm | 7:4 | 4-bit rounding mode (0=FLOOR, 1=CEILING, 2=UP, 3=DOWN, 4=HALF_UP, 5=HALF_DOWN, 6=HALF_EVEN, 7=UNNECESSARY) |
| rm_exc | 3 | Exception status for UNNECESSARY mode (RO) |
| vxsat | 2 | Saturation status (RO, cleared on CFG read) |
| mis_ld | 1 | Enable hardware handle load misaligned access |
| mis_st | 0 | Enable hardware handle store misaligned access |

### SAR Usage Constraints
- **Vector shifts** (ESP.VSR.32, ESP.VSL.32): Uses lower 5 bits as shift amount
- **Multiplications** (ESP.VMUL.*, ESP.CMUL.*, ESP.FFT.AMS.*): Uses full SAR value for right-shift of intermediate results
- Set SAR via: `esp.movx.w.sar` or `esp.movx.w.cfg` with appropriate vxrm

## Instruction Categories

Instructions are organized into these categories. See `references/instructions.md` for the complete reference:

1. **Read Instructions** - Load 128-bit/64-bit/broadcast/unaligned data from memory to QR registers
2. **Write Instructions** - Store QR/accumulator data to memory
3. **Data Exchange Instructions** - Move data between AR/QR registers, zip/unzip, sign/zero extend
4. **Arithmetic Instructions** - Vector add/sub/mul, MAC operations, complex multiply, ReLU, clamping
5. **Comparison Instructions** - Vector min/max, compare equal/less-than/greater-than, saturation
6. **Bitwise Logical Instructions** - AND/OR/XOR/NOT on 128-bit QR registers
7. **Shift Instructions** - Vector shifts, spliced shifts, immediate/register-controlled shifts
8. **FFT Dedicated Instructions** - Radix-2 butterfly, complex multiply, bit-reverse, real FFT
9. **Assembly functions are declared with .balign 4 alignment**.

## Quick Instruction Reference

### Most Common Instructions (from esp-dl patterns)

| Instruction | Description |
|-------------|-------------|
| `esp.vld.128.ip qN, rs, imm` | Load 128-bit, addr += imm |
| `esp.vld.128.xp qN, rs1, rs2` | Load 128-bit, addr += rs2 |
| `esp.vldbc.16.ip qN, rs, imm` | Broadcast load 16-bit to 128-bit |
| `esp.vst.128.ip qN, rs, imm` | Store 128-bit, addr += imm |
| `esp.vadd.s16 qz, qx, qy` | Vector add 16-bit |
| `esp.vadd.s8 qz, qx, qy` | Vector add 8-bit |
| `esp.vsub.s16 qz, qx, qy` | Vector subtract 16-bit |
| `esp.vmul.s16 qz, qx, qy` | Vector multiply 16-bit (with SAR shift) |
| `esp.vmul.s8 qz, qx, qy` | Vector multiply 8-bit (with SAR shift) |
| `esp.vmulas.s16.qacc qx, qy` | Vector MAC 16-bit to QACC |
| `esp.vmulas.s8.qacc qx, qy` | Vector MAC 8-bit to QACC |
| `esp.vmulas.s16.xacc qx, qy` | Vector MAC 16-bit to XACC (dot product) |
| `esp.vsmulas.s16.qacc qx, qy, sel` | Scalar-vector MAC 16-bit to QACC |
| `esp.vmax.s16 qz, qx, qy` | Vector max 16-bit |
| `esp.vmin.s16 qz, qx, qy` | Vector min 16-bit |
| `esp.vcmp.eq.s16 qz, qx, qy` | Vector compare equal 16-bit |
| `esp.orq qz, qx, qy` | Bitwise OR 128-bit |
| `esp.andq qz, qx, qy` | Bitwise AND 128-bit |
| `esp.srcmb.s16.qacc qx, shift, 1` | Shift QACC right and move to QR (3rd op: `1` = sat, `0` = trunc) |
| `esp.zero.qacc` | Clear QACC_H and QACC_L |
| `esp.zero.xacc` | Clear XACC |
| `esp.zero.q qN` | Clear QR register |
| `esp.movx.w.sar rs` | Write SAR register |
| `esp.movx.r.sar.bytes rd` | Read SAR_BYTE |
| `esp.lp.setup id, rs, label` | Hardware zero-overhead loop (id 0/1; label = last body insn; wrap via `esp32p4_hwlp_begin`/`end`) |

## Optimization Workflow

When converting scalar functions to SIMD:

1. **Check data alignment**: Use 16-byte aligned data when possible (faster). Handle unaligned with `esp.ld.128.usar.ip` + `esp.src.q` / `esp.src.q.qup`
2. **Set SAR before multiply instructions**: `esp.movx.w.sar rs` to configure output shift
3. **Process in 128-bit chunks**: Loop count = total_elements / elements_per_128b (8 for 16-bit, 16 for 8-bit, 4 for 32-bit). Prefer `esp32p4_hwlp_begin` / `esp32p4_hwlp_end` (from `dl_esp32p4_common.inc`) for the inner count (see Hardware Zero-Overhead Loop).
4. **Use fused load-arithmetic instructions** where possible to reduce instruction count:
   - `esp.vadd.s16.ld.incp qz, qx, qy, rs, imm` - add and load next
   - `esp.vmul.s16.ld.incp qz, qx, qy, rs, imm` - multiply and load next
5. **Use QACC/XACC for accumulation chains**: Initialize with `esp.zero.qacc`, accumulate with `esp.vmulas.*.qacc`, extract with `esp.srcmb.*.qacc`
6. **Use broadcast loads** for scalar operands: `esp.vldbc.16.ip qN, rs, 0`
7. **Handle remainders**: Process full 128-bit blocks in loop, handle tail elements separately

## Data Alignment Handling

### Aligned Access (16-byte boundary)
```asm
esp.vld.128.ip q0, a1, 16   # load and advance by 16
esp.vst.128.ip q0, a0, 16   # store and advance by 16
```

### Unaligned Access Pattern
```asm
# Get SAR_BYTE for output pointer
esp.ld.128.usar.ip q5, a0, 0
esp.movx.r.sar.bytes a5    # save output sar_byte

# Load unaligned data from input
esp.ld.128.usar.ip q0, a1, 16
esp.ld.128.usar.ip q1, a1, 16

# Extract aligned data from two consecutive loads
esp.src.q q2, q0, q1       # q2 = properly aligned 128-bit data
```

## Instruction Naming Convention

```
ESP.<operation>.<datatype>[.<variant>]
```

- **operation**: vadd, vsub, vmul, vmulas, vsadds, etc.
- **datatype**: s8, s16, s32 (signed); u8, u16 (unsigned)
- **variant**: ld.incp (load + addr++), st.incp (store + addr++), ld.xp (load + addr+=reg), etc.

## Label Naming Convention (REQUIRED)

For branch/loop targets, use **local labels**: either a plain number (`0:`, `1:`, referenced as `0f`/`0b`) or a `.L`-prefixed name (`.Lloop`, `.Lremainder`). Do **not** use full descriptive labels like `loop_start:` / `end_label:`.

- Numeric local labels keep tight inner loops compact and avoid name clashes.
- `.L` labels stay local to the file (not emitted into the symbol table) and clearly mark internal jump targets.

```asm
; GOOD — numeric local label (wrapped with dl_esp32p4_common.inc HWLP macros; 0: is the LAST insn of the body)
    beqz  a6, 1f
    esp32p4_hwlp_begin 0, a6, .Lmin_lp, 0f
        esp.vmin.s16.ld.incp q0, a3, q2, q0, q1
        esp.vld.128.ip       q1, a4, 16
    0:  esp.vst.128.ip       q2, a2, 16
    esp32p4_hwlp_end a6, .Lmin_lp
1:

; GOOD — .L local label
    bgez  a9, .Lleft_shift
.Lright_shift_loop:
    ; ...
    bnez  a5, .Lright_shift_loop
.Lleft_shift:

; BAD — full descriptive global-style labels
right_shift_loop:
    ; ...
    bnez a5, right_shift_loop
```

## Hardware Zero-Overhead Loop (`esp.lp.setup`)

P4 PIE hardware loop: no per-iteration `addi`/`bnez`. Same role as Xtensa `loopgtz` on S3. Used by s8 `conv2d_11cn` and native-KN MatMul (inner K).

```
esp.lp.setup lp_id, count_reg, last_label
```

| Operand | Meaning |
|---------|---------|
| `lp_id` | Loop level: **0 or 1**. Two levels can be **nested** (unlike S3). Put the hottest loop on 0. |
| `count_reg` | Iteration count. Standard 5-bit RV32 `rs1` (`[19:15]`): **any non-zero GPR** (`x1–x31`, including `t0–t2`). `esp.lp.setup` is an `Xhwlp` (opcode `0x2b`) instruction, not constrained to the 4-bit PIE-AR subset. |
| `last_label` | Address of the **last instruction of the body** (not the first insn after). Opposite of S3 `loopgtz`. |

```asm
    # Include "dl_esp32p4_common.inc" for esp32p4_hwlp_begin/end and define VLDBC_8_STEP (see Section 1 below)
    addi    a5, a2, -1           # fused iters = K - 1
    beqz    a5, .Llast           # count 0 is not safe for lp.setup
    srli    a5, a5, 2            # (K-1)/4
    beqz    a5, .Ltail
    esp32p4_hwlp_begin 0, a5, .Lmm_k4, 0f
        esp.vmulas.s8.qacc.ld.xp q2, a0, t4, q0, q1
        esp.vldbc.8.ip           q1, a1, VLDBC_8_STEP
        esp.vmulas.s8.qacc.ld.xp q0, a0, t4, q2, q1
        esp.vldbc.8.ip           q1, a1, VLDBC_8_STEP
        esp.vmulas.s8.qacc.ld.xp q2, a0, t4, q0, q1
        esp.vldbc.8.ip           q1, a1, VLDBC_8_STEP
        esp.vmulas.s8.qacc.ld.xp q0, a0, t4, q2, q1
    0:  esp.vldbc.8.ip           q1, a1, VLDBC_8_STEP
    esp32p4_hwlp_end a5, .Lmm_k4
.Ltail:
.Llast:
```

**Restrictions (hard):**
- **Silicon rev < 3.0 HWLP hardware errata (DO NOT emit bare `esp.lp.setup`)!** On ESP32-P4 rev `< 3.0` (ECO0/ECO1/ECO2), the HWLP unit has three hardware limitations that were fixed in rev `>= 3.0`:
  1. **12-bit counter limit (`<= 4095`)**: `CSR_LOOPx_COUNT` (`0x7c8` / `0x7cb`) is only 12-bit (max `4095`); passing `count >= 4096` silently truncates to `count & 0xfff` (with `0` running `1` iteration!). On rev `>= 3.0` it is 24-bit (max `16,777,215`).
  2. **Short loop / coprocessor tail erratum**: loops with `< 6` 32-bit instructions (`< 24 B`) or ending with a coprocessor (PIE/FPU) instruction can mis-execute (verified on rev v0.1 silicon: 2-insn PIE loops deterministically execute only 2 iterations on alternating slices even with interrupts disabled).
  3. **Interrupt/preemption state bug (`SOC_CPU_HAS_HWLOOP_STATE_BUG`)**.
  - **Rule:** Include `"dl_esp32p4_common.inc"` and wrap loops with `esp32p4_hwlp_begin lp_id, rem_reg, loop_lbl, end_lbl` (or `esp32p4_hwlp_begin_ro lp_id, cnt_reg, rem_reg, loop_lbl, end_lbl` when the count register must be preserved) + `esp32p4_hwlp_end rem_reg, loop_lbl`. Under `(ESP_IDF_VERSION < 5.5.2) || defined(CONFIG_ESP32P4_SELECTS_REV_LESS_V3)`, these macros emit a 2-insn RV32I branch loop (`addi`/`bnez`) supporting full 32-bit counts and avoiding all rev `< 3.0` HWLP errata; on rev `>= 3.0` they expand to a single zero-overhead `esp.lp.setup`.
- **Skip count == 0 yourself.** `esp.lp.setup` compares `>= 0` and must not see a negative count. Conv/MatMul always `beqz count, skip` before `lp.setup`. Do not pass `as-1` if `as` can be 0 without that guard.
- **Count register is any RV32 GPR (`x1–x31`).** `esp.lp.setup` (`Xhwlp`, opcode `0x2b`) uses the full 5-bit `rs1` field `[19:15]`, so `t0–t2` are legal alongside `a*`/`s*`/`t3–t6` (verified via `objdump` and ESP32-P4 silicon). Only PIE vector memory/shift instructions are restricted to the 4-bit PIE-AR subset.
- **`.option norvc`** on the function (already required for PIE kernels). Compressed insns break the 4-byte end-address that `lp.setup` encodes.
- **`.balign 4`** on the entry.
- Last insn of the body is the labeled one; it must be a real op, not a branch.
- Two levels only (`0` and `1`). A third nest, or a body that needs a taken branch, falls back to `addi`/`bnez`.
- Sequential `lp.setup` on the same `lp_id` is OK after the previous loop finishes.

**S3 vs P4 label placement:**

| | S3 `loopgtz as, lab` | P4 `esp.lp.setup id, as, lab` |
|--|----------------------|-------------------------------|
| `lab` | first insn **after** the body | **last** insn **of** the body |
| Nesting | none | two levels (0, 1) |
| Count 0 | skipped by `loopgtz` | must `beqz` yourself |
| Count register | any AR | any RV32 GPR (`x1–x31`, 5-bit `rs1`) |

**When to fall back:** s16 `conv2d_11cn` in-tree still uses a software loop in places; MatMul s8/s16 native-KN uses `lp.setup`. If the assembler rejects the end label distance, or you need a branch in the body, use `addi`/`bnez`.

## Silicon Revision & Toolchain Compatibility

- **ESP-IDF 5.5.x (`>= 5.5.2`)**: compiles ESP32-P4 rev `< 3.0` (`CONFIG_ESP32P4_SELECTS_REV_LESS_V3=y`) with `-march=..._xesppie`, and rev `>= 3.0` with `-march=..._xesploop_xespv`.
- **ESP-IDF 6.0+**: compiles ESP32-P4 rev `< 3.0` (`CONFIG_ESP32P4_SELECTS_REV_LESS_V3=y`) with `-march=..._xesploop_xespv2p1`, and rev `>= 3.0` with `-march=..._xesploop_xespv2p2` (or `_xespv`).
- **ESP-IDF `< 5.5.2`**: only has the legacy `_xesppie` encoding and lacks `CONFIG_ESP32P4_SELECTS_REV_LESS_V3`.

Always account for these portability hazards:

### 1. `esp.vldbc.{8,16}.ip` non-zero immediate encoding (IDF `< 5.5.2` vs `>= 5.5.2`)
- On ESP-IDF `< 5.5.2` toolchains, the assembler scaled non-zero post-increment immediates incorrectly: `esp.vldbc.8.ip` expects `bytes * 4` and `esp.vldbc.16.ip` expects `bytes * 2` (passing `1` or `2` fails assembly on `< 5.5.2`, whereas passing the legacy scaled value `4` on `>= 5.5.2` silently advances by 4 bytes).
- On ESP-IDF `>= 5.5.2`, the immediate is the real byte offset on **both** `xesppie` (rev `< 3.0`) and `xespv` (rev `>= 3.0`).
- **Rule:**
  - Prefer offset `0` + `addi` whenever not in a tight inner loop (`esp.vldbc.{8,16}.ip qN, rs, 0` is 100% portable; see `dl_esp32p4_s8_resize.S`).
  - When a non-zero step is needed in a hot loop (e.g., `dl_esp32p4_s8_matmul.S`, `dl_esp32p4_s16_matmul.S`, `dl_esp32p4_color_common.S`), guard **only on IDF/toolchain version** — **do NOT** add `CONFIG_ESP32P4_SELECTS_REV_LESS_V3`:
    ```asm
    #if (ESP_IDF_VERSION < ESP_IDF_VERSION_VAL(5, 5, 2))
    #define VLDBC_8_STEP  4   /* legacy xesppie assembler: bytes * 4 */
    #define VLDBC_16_STEP 4   /* legacy xesppie assembler: bytes * 2 */
    #else
    #define VLDBC_8_STEP  1
    #define VLDBC_16_STEP 2
    #endif
    ```

### 2. Default `sat`/`trunc` and `rm` (rounding mode) across revisions & toolchains
Exhaustive binutils `riscv_opcodes` extraction (GCC `14.2.0_20260121` / IDF v5.5.5 and GCC `15.2.0_20251204` / IDF v6.1 — **all 360 `xespv2p1` and 616 `xespv2p2` PIE opcodes are 100% bit-identical across both toolchains**) plus dual-silicon testing on ESP32-P4 rev v0.1 (`xesppie`) and rev v3.1 (`xespv`) pinpoints the exact divergence surface across all 15 `Xevs*`/`Xevr*` instruction families:

- **ONLY 3 left-shift families diverge in default `sat`/`trunc` (`xesppie` wraps/truncates vs `xespv` defaults to `sat=1`):**

  | Instruction family | When it diverges | rev `< 3.0` (`xesppie`) | rev `>= 3.0` (`xespv`) default | Portable `trunc` guard for `xespv` |
  |--------------------|------------------|-------------------------|--------------------------------|------------------------------------|
  | `esp.vsl.32 qd, qs` | Any `SAR > 0` overflow | Wraparound (`trunc`) | Assembles as `esp.vsl.u32` (`sat=1`), **unsigned saturates to `0xffffffff`** | `esp.vsl.u32 qd, qs, trunc` (**NOTE:** `esp.vsl.32 ..., trunc` is rejected by `as`!) |
  | `esp.vsld.{8,16,32} qd, qs, qt` | `shift > 0` (left shift) overflow | Wraparound (`trunc`) | **Signed saturates** (`[INT_MIN, INT_MAX]`) | `esp.vsld.{8,16,32} qd, qs, qt, trunc` |
  | `esp.vsrd.{8,16,32} qd, qs, qt` | **`shift < 0` (becomes left shift!)** overflow | Wraparound (`trunc`) | **Signed saturates** (identical to `vsld.*`); `shift >= 0` never overflows | `esp.vsrd.{8,16,32} qd, qs, qt, trunc` |

  When wraparound/truncation is required, guard explicitly (verified bit-exact on rev v0.1 & v3.1; see `dl_esp32p4_color_common.S`):
  ```asm
  #if (ESP_IDF_VERSION < ESP_IDF_VERSION_VAL(5, 5, 2)) || defined(CONFIG_ESP32P4_SELECTS_REV_LESS_V3)
      esp.vsl.32  q0, q1
      esp.vsld.8  \qd, \qs, \q_tmp
      esp.vsrd.16 \qd, \qs, \q_tmp
  #else
      esp.vsl.u32 q0, q1, trunc        /* esp.vsl.32 ..., trunc fails assembly */
      esp.vsld.8  \qd, \qs, \q_tmp, trunc
      esp.vsrd.16 \qd, \qs, \q_tmp, trunc
  #endif
  ```
- **Remaining 12 families DO NOT diverge (100% bit-exact identical across rev v0.1 & rev v3.1):**
  - **Default saturating (`sat`) on both revisions:** `esp.vadd.{s,u}{8,16,32}`, `esp.vsub.{s,u}{8,16,32}`, `esp.vsadds.{s,u}{8,16}`, `esp.vssubs.{s,u}{8,16}`, `esp.vmul.{s,u}{8,16}`, `esp.cmul.{s,u}{8,16}`, `esp.vprelu.{s8,s16}`, `esp.vrelu.{s8,s16}`, `esp.vmulas.*.{qacc,xacc}` / `esp.vsmulas.*` / `esp.vcmulas.*` (QACC 32/64-bit and XACC 40-bit), `esp.srs.{s,u}.xacc`, and `esp.fft.r2bf.s16`.
  - **`esp.srcmb.{s8,s16,u8,u16}[.q].qacc`:** Always pass the explicit 3rd operand `0` (`trunc`) or `1` (`sat`). That 3-operand form is 100% portable and bit-exact across `xesppie`/`xespv2p1` (rev `< 3.0`) and `xespv`/`xespv2p2` (rev `>= 3.0`); omitting it only assembles on `xespv`/`xespv2p2` (defaulting to `sat`) and fails assembly on `xesppie`/`xespv2p1`.
- **Rounding mode (`rm` / `CFG.vxrm`) — ZERO divergence across revisions:**
  - On `xespv`, omitting `rm` encodes `rm = 0b111 (dyn)` (read `CFG.vxrm`), matching `xesppie` bit-for-bit across all 9 rounding families (`vmul.*`, widening `vmul.*`, `cmul.*`, `vprelu.*`/`vrelu.*`, `vsr.{s32,u32}`, `vsld.*` with `shift < 0`, `vsrd.*` with `shift > 0`, `srcmb.*`, `srs.{s,u}.xacc`) for all `CFG.vxrm` values `0..6`.
  - **Boot default caveat (both revisions):** Reset `CFG = 0x00000001` (`CFG.vxrm = 0` = `FLOOR`, `mis_st = 1`, `mis_ld = 0`), **not** `HALF_EVEN (6)`. Any kernel that depends on a specific rounding mode must still write `CFG.vxrm` explicitly rather than assuming caller or reset state.
- **PIE 128-bit store -> immediate scalar load hazard (verified on both rev v0.1 & v3.1):**
  - If a small assembly helper ends with `esp.vst.128.ip` or `esp.st.qacc.l.l.128.ip` immediately followed by `ret` and the C caller immediately executes scalar `lw` on the upper 64 bits (`addr+8`, `addr+12`), the scalar load can read stale memory before the PIE store finishes committing. Insert `fence rw, rw` before `ret` when a leaf helper writes via 128-bit PIE store and the caller immediately reads those words with scalar loads.

### 3. Hardware loop (`esp.lp.setup`) errata on rev `< 3.0`
- Covered in [Hardware Zero-Overhead Loop (`esp.lp.setup`)](#hardware-zero-overhead-loop-esplpsetup): always use `esp32p4_hwlp_begin` / `esp32p4_hwlp_begin_ro` + `esp32p4_hwlp_end` from `dl_esp32p4_common.inc` (2-insn RV32I loop on rev `< 3.0` / IDF `< 5.5.2`; zero-overhead `esp.lp.setup` on rev `>= 3.0`).

## References

- **Full instruction listing**: See `references/instructions.md` for all instructions organized by category with syntax and semantics
- **Code examples**: See `references/examples.md` for patterns from esp-dl (conv2d, elementwise ops, depthwise conv, etc.)
