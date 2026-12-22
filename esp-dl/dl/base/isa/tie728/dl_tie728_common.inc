/*
 * Shared TIE728 (ESP32-S3 PIE V1 + Xtensa FPU) assembly helper macros.
 *
 * Included by norm, reduce, and elemwise SIMD kernels via `#include "dl_tie728_common.inc"`.
 * Uses the `.inc` extension so CMake SRC_DIRS does not assemble an empty object file.
 */

/* ==========================================================================
 * 1. QACC 40-bit Constant Pack & Preload
 * ========================================================================== */

/* Pack a 40-bit constant (a9[7:0]:a8[31:0]) into 5 words at sp + base_off for QACC preload.
 * Clobbers: a9..a12, SAR. */
.macro tie728_pack_qacc_const base_off
    ssai 8
    src  a9,  a9,  a8                   // w4 = u[39:8]
    src  a10, a8,  a9                   // w3 = {u[7:0], u[39:16]}
    src  a11, a9,  a10                  // w2 = {u[15:0], u[39:24]}
    src  a12, a10, a11                  // w1 = {u[23:0], u[39:32]}
    s32i a8,  sp, (\base_off + 0)
    s32i a12, sp, (\base_off + 4)
    s32i a11, sp, (\base_off + 8)
    s32i a10, sp, (\base_off + 12)
    s32i a9,  sp, (\base_off + 16)
.endm

/* Preload all 8 x 40-bit lanes of QACC from the 20B packed slot at sp + base_off.
 * Clobbers: a14, QACC. */
.macro tie728_load_qacc base_off
    addi a14, sp, \base_off
    ee.ld.qacc_l.l.128.ip a14, 16
    ee.ld.qacc_l.h.32.ip  a14, -16
    ee.ld.qacc_h.l.128.ip a14, 16
    ee.ld.qacc_h.h.32.ip  a14, 0
.endm

/* ==========================================================================
 * 2. Xtensa Single-Precision Hardware FPU sqrt & div
 * ========================================================================== */

/* IEEE-754 single-precision sqrt(f1) -> f0 using Xtensa hardware FPU instructions.
 * Clobbers: f0..f7. */
.macro tie728_fpu_sqrt_f1_to_f0
    sqrt0.s   f2, f1
    const.s   f3, 0
    maddn.s   f3, f2, f2
    nexp01.s  f4, f1
    const.s   f0, 3
    addexp.s  f4, f0
    maddn.s   f0, f3, f4
    nexp01.s  f3, f1
    neg.s     f5, f3
    maddn.s   f2, f0, f2
    const.s   f0, 0
    const.s   f6, 0
    const.s   f7, 0
    maddn.s   f0, f5, f2
    maddn.s   f6, f2, f4
    const.s   f4, 3
    maddn.s   f7, f4, f2
    maddn.s   f3, f0, f0
    maddn.s   f4, f6, f2
    neg.s     f2, f7
    maddn.s   f0, f3, f2
    maddn.s   f7, f4, f7
    mksadj.s  f2, f1
    nexp01.s  f1, f1
    maddn.s   f1, f0, f0
    neg.s     f3, f7
    addexpm.s f0, f2
    addexp.s  f3, f2
    divn.s    f0, f1, f3
.endm

/* IEEE-754 single-precision f1 / f2 -> f0 using Xtensa hardware FPU instructions.
 * Default scratch \ftmp = f9; callers keeping a live constant in f9 pass f10.
 * Clobbers: f0, f3..f8, \ftmp (preserves f1, f2). */
.macro tie728_fpu_div_f1_f2_to_f0 ftmp=f9
    div0.s    f3, f2
    nexp01.s  f4, f2
    const.s   f5, 1
    maddn.s   f5, f4, f3
    mov.s     f6, f3
    mov.s     f7, f2
    nexp01.s  f8, f1
    maddn.s   f6, f5, f6
    const.s   f5, 1
    const.s   f0, 0
    neg.s     \ftmp, f8
    maddn.s   f5, f4, f6
    maddn.s   f0, \ftmp, f3
    mkdadj.s  f7, f1
    maddn.s   f6, f5, f6
    maddn.s   \ftmp, f4, f0
    const.s   f3, 1
    maddn.s   f3, f4, f6
    maddn.s   f0, \ftmp, f6
    neg.s     f8, f8
    maddn.s   f6, f3, f6
    maddn.s   f8, f4, f0
    addexpm.s f0, f7
    addexp.s  f6, f7
    divn.s    f0, f8, f6
.endm

/* ==========================================================================
 * 3. QACC Unpack & Accumulate to Stack (Watermark Flush Helpers)
 * ========================================================================== */

/* Add signed 64-bit (\hi_reg:\lo_reg) into stack slot int64_t at sp + \off.
 * Clobbers: \lo_reg, a14, a15. */
.macro tie728_add_s64_sp lo_reg, hi_reg, off
    l32i  a14, sp, (\off + 0)
    l32i  a15, sp, (\off + 4)
    add.n a14, a14, \lo_reg
    saltu \lo_reg, a14, \lo_reg
    add.n a15, a15, \hi_reg
    add.n a15, a15, \lo_reg
    s32i  a14, sp, (\off + 0)
    s32i  a15, sp, (\off + 4)
.endm

/* Unpack 4 x 40-bit QACC half lanes (s16 mode) and accumulate into 4 x int64_t at sp + \base_off.
 * Clobbers: a8..a15, SAR. */
.macro tie728_flush_qacc_s16_sp_half rur0, rur1, rur2, rur3, rur4, base_off
    \rur0 a8
    \rur1 a9
    \rur2 a10
    \rur3 a11
    \rur4 a12

    slli a13, a9, 24
    srai a13, a13, 24
    tie728_add_s64_sp a8, a13, (\base_off + 0)

    ssai 8
    src  a8, a10, a9
    slli a13, a10, 16
    srai a13, a13, 24
    tie728_add_s64_sp a8, a13, (\base_off + 8)

    ssai 16
    src  a8, a11, a10
    slli a13, a11, 8
    srai a13, a13, 24
    tie728_add_s64_sp a8, a13, (\base_off + 16)

    ssai 24
    src  a8, a12, a11
    srai a13, a12, 24
    tie728_add_s64_sp a8, a13, (\base_off + 24)
.endm

/* Unpack 8 x 20-bit QACC half lanes (s8 mode) and accumulate into 8 x int32_t at sp + \base_off.
 * Clobbers: a8..a14, SAR. */
.macro tie728_flush_qacc_s8_sp_half rur0, rur1, rur2, rur3, rur4, base_off
    \rur0 a8
    \rur1 a9
    \rur2 a10
    \rur3 a11
    \rur4 a12

    slli  a13, a8, 12
    srai  a13, a13, 12
    l32i  a14, sp, (\base_off + 0)
    add.n a13, a13, a14
    s32i  a13, sp, (\base_off + 0)

    ssai  20
    src   a13, a9, a8
    slli  a13, a13, 12
    srai  a13, a13, 12
    l32i  a14, sp, (\base_off + 4)
    add.n a13, a13, a14
    s32i  a13, sp, (\base_off + 4)

    slli  a13, a9, 4
    srai  a13, a13, 12
    l32i  a14, sp, (\base_off + 8)
    add.n a13, a13, a14
    s32i  a13, sp, (\base_off + 8)

    ssai  28
    src   a13, a10, a9
    slli  a13, a13, 12
    srai  a13, a13, 12
    l32i  a14, sp, (\base_off + 12)
    add.n a13, a13, a14
    s32i  a13, sp, (\base_off + 12)

    ssai  16
    src   a13, a11, a10
    slli  a13, a13, 12
    srai  a13, a13, 12
    l32i  a14, sp, (\base_off + 16)
    add.n a13, a13, a14
    s32i  a13, sp, (\base_off + 16)

    slli  a13, a11, 8
    srai  a13, a13, 12
    l32i  a14, sp, (\base_off + 20)
    add.n a13, a13, a14
    s32i  a13, sp, (\base_off + 20)

    ssai  24
    src   a13, a12, a11
    slli  a13, a13, 12
    srai  a13, a13, 12
    l32i  a14, sp, (\base_off + 24)
    add.n a13, a13, a14
    s32i  a13, sp, (\base_off + 24)

    srai  a13, a12, 12
    l32i  a14, sp, (\base_off + 28)
    add.n a13, a13, a14
    s32i  a13, sp, (\base_off + 28)
.endm

/* Add signed 32-bit \val_reg (sign-extended) into stack slot int64_t at sp + \off.
 * Clobbers: \val_reg, a14, a15. */
.macro tie728_add_s32_to_s64_sp val_reg, off
    l32i  a14, sp, (\off + 0)
    add.n a14, a14, \val_reg
    saltu a15, a14, \val_reg
    s32i  a14, sp, (\off + 0)
    srai  \val_reg, \val_reg, 31
    l32i  a14, sp, (\off + 4)
    add.n a14, a14, \val_reg
    add.n a14, a14, a15
    s32i  a14, sp, (\off + 4)
.endm

/* Unpack 8 x 20-bit QACC half lanes (s8 mode) and accumulate into 8 x int64_t at sp + \base_off.
 * Clobbers: a8..a15, SAR. */
.macro tie728_flush_qacc_s8_s64_sp_half rur0, rur1, rur2, rur3, rur4, base_off
    \rur0 a8
    \rur1 a9
    \rur2 a10
    \rur3 a11
    \rur4 a12

    slli  a13, a8, 12
    srai  a13, a13, 12
    tie728_add_s32_to_s64_sp a13, (\base_off + 0)

    ssai  20
    src   a13, a9, a8
    slli  a13, a13, 12
    srai  a13, a13, 12
    tie728_add_s32_to_s64_sp a13, (\base_off + 8)

    slli  a13, a9, 4
    srai  a13, a13, 12
    tie728_add_s32_to_s64_sp a13, (\base_off + 16)

    ssai  28
    src   a13, a10, a9
    slli  a13, a13, 12
    srai  a13, a13, 12
    tie728_add_s32_to_s64_sp a13, (\base_off + 24)

    ssai  16
    src   a13, a11, a10
    slli  a13, a13, 12
    srai  a13, a13, 12
    tie728_add_s32_to_s64_sp a13, (\base_off + 32)

    slli  a13, a11, 8
    srai  a13, a13, 12
    tie728_add_s32_to_s64_sp a13, (\base_off + 40)

    ssai  24
    src   a13, a12, a11
    slli  a13, a13, 12
    srai  a13, a13, 12
    tie728_add_s32_to_s64_sp a13, (\base_off + 48)

    srai  a13, a12, 12
    tie728_add_s32_to_s64_sp a13, (\base_off + 56)
.endm

/* ==========================================================================
 * 4. Safe 128-bit Unaligned Tail Load (OOB Guard)
 * ========================================================================== */

/* Safe 128-bit unaligned tail load: skips reading the next 16B block when (ptr & 15) + rem <= 16.
 * Explicitly restores SAR_BYTE = (ptr & 15) on the skip path because prior ops/stores overwrite it.
 * advance=1 (default): advances \ptr by \rem on the cross-block path via `.xp` (elemwise).
 * advance=0: preserves \ptr via `.ip 0` (reduce InnerReduce).
 * Clobbers: \tmp1, \tmp2, q1, SAR_BYTE. */
.macro tie728_safe_tail_load dst_q, prev_q, ptr, rem, tmp1, tmp2, advance=1
    extui \tmp1, \ptr, 0, 4
    add   \tmp2, \tmp1, \rem
    addi  \tmp2, \tmp2, -17
    bgez  \tmp2, .Lcross\@
    wur.sar_byte \tmp1
    ee.src.q \dst_q, \prev_q, \prev_q
    j     .Ltail_ld_done\@
.Lcross\@:
    .if \advance
    ee.ld.128.usar.xp q1, \ptr, \rem
    .else
    ee.ld.128.usar.ip q1, \ptr, 0
    .endif
    ee.src.q \dst_q, \prev_q, q1
.Ltail_ld_done\@:
.endm

/* Precomputed-limit variant: \lim = 17 - \rem. Avoids repeating add+addi across 2 inputs. */
.macro tie728_safe_tail_load_lim dst_q, prev_q, ptr, rem, lim, tmp1, advance=1
    extui \tmp1, \ptr, 0, 4
    bge   \tmp1, \lim, .Lcross\@
    wur.sar_byte \tmp1
    ee.src.q \dst_q, \prev_q, \prev_q
    j     .Ltail_ld_done\@
.Lcross\@:
    .if \advance
    ee.ld.128.usar.xp q1, \ptr, \rem
    .else
    ee.ld.128.usar.ip q1, \ptr, 0
    .endif
    ee.src.q \dst_q, \prev_q, q1
.Ltail_ld_done\@:
.endm

/* ==========================================================================
 * 5. 64-bit Cold-Path Fixed-Point Helpers (LayerNorm & RMSNorm)
 * ========================================================================== */

/* 64-bit signed HALF_UP right shift: (hi:lo) = floor((hi:lo) / 2^sh + 0.5), sh in [0, 31]; no-op if sh <= 0. */
.macro s3_round_shift64_hu lo, hi, sh, tmp1, tmp2
    blti   \sh, 1, 90f
    ssr    \sh
    src    \tmp1, \hi, \lo              // q_lo = ((hi << 32) | lo) >> sh
    sra    \hi, \hi                     // q_hi = hi >>a sh
    addi   \tmp2, \sh, -1
    ssr    \tmp2
    srl    \tmp2, \lo                   // lo >> (sh - 1)
    extui  \tmp2, \tmp2, 0, 1           // round_bit
    add.n  \lo, \tmp1, \tmp2            // q_lo += round_bit
    saltu  \tmp2, \lo, \tmp2            // carry
    add.n  \hi, \hi, \tmp2              // q_hi += carry
90:
.endm

/* Saturate signed 64-bit (hi:lo) into [min_imm, max_imm], result in lo. */
.macro s3_sat64 lo, hi, min_imm, max_imm, tmp1, tmp2
    srai   \tmp1, \lo, 31
    bne    \hi, \tmp1, 91f
    movi   \tmp1, \min_imm
    movi   \tmp2, \max_imm
    max    \lo, \lo, \tmp1
    min    \lo, \lo, \tmp2
    j      92f
91:
    movi   \lo, \max_imm
    bgez   \hi, 92f
    movi   \lo, \min_imm
92:
.endm

/* Saturating 64-bit left shift by lshift in [1, 31] into [-2^61, 2^61] (assumes |hi:lo| < 2^46).
 * Matches C++/esp-ppq: clamp(acc, -2^(61-L), 2^(61-L)-1) << L (with overflow -> +-2^61). */
.macro s3_lshift64_sat61 lo, hi, lshift, tmp1, tmp2
    slli   \tmp1, \hi, 2
    srli   \tmp2, \lo, 30
    or     \tmp1, \tmp1, \tmp2          // top = acc[61:30]
    movi   \tmp2, 31
    sub    \tmp2, \tmp2, \lshift        // 31 - L in [0, 30]
    ssr    \tmp2
    sra    \tmp1, \tmp1                 // q = acc >>a (61 - L)
    srai   \tmp2, \hi, 31               // s = sign(acc) in {0, -1}
    bne    \tmp1, \tmp2, 94f
    ssl    \lshift                      // SAR = 32 - L
    src    \hi, \hi, \lo                // new_hi = (hi << L) | (lo >>u (32 - L))
    sll    \lo, \lo                     // new_lo = lo << L
    j      95f
94:
    movi.n \lo, 0
    movi   \hi, 0x20000000              // +2^61
    beqz   \tmp2, 95f
    movi   \hi, 0xe0000000              // -2^61
95:
.endm

/* Initialize q4 = INT16_MAX (all lanes), q5 = INT16_MIN (all lanes). Clobbers: a11. */
.macro tie728_init_minmax_s16
    movi   a11, 0x7fff7fff
    ee.movi.32.q q4, a11, 0
    ee.movi.32.q q4, a11, 1
    ee.movi.32.q q4, a11, 2
    ee.movi.32.q q4, a11, 3
    movi   a11, 0x80008000
    ee.movi.32.q q5, a11, 0
    ee.movi.32.q q5, a11, 1
    ee.movi.32.q q5, a11, 2
    ee.movi.32.q q5, a11, 3
.endm

/* Horizontal min(q4) -> min_off(sp), max(q5) -> max_off(sp) for s16. Clobbers: a11, a12, q1, q2, SAR_BYTE. */
.macro tie728_reduce_minmax_s16 min_off, max_off
    movi.n a11, 8
    wur.sar_byte a11
    ee.src.q q1, q4, q4
    ee.vmin.s16 q4, q4, q1
    ee.src.q q2, q5, q5
    ee.vmax.s16 q5, q5, q2
    movi.n a11, 4
    wur.sar_byte a11
    ee.src.q q1, q4, q4
    ee.vmin.s16 q4, q4, q1
    ee.src.q q2, q5, q5
    ee.vmax.s16 q5, q5, q2
    movi.n a11, 2
    wur.sar_byte a11
    ee.src.q q1, q4, q4
    ee.vmin.s16 q4, q4, q1
    ee.src.q q2, q5, q5
    ee.vmax.s16 q5, q5, q2
    ee.movi.32.a q4, a11, 0
    sext a11, a11, 15
    s32i a11, sp, \min_off
    ee.movi.32.a q5, a12, 0
    sext a12, a12, 15
    s32i a12, sp, \max_off
.endm

/* Initialize q4 = INT8_MAX (all lanes), q5 = INT8_MIN (all lanes). Clobbers: a11. */
.macro tie728_init_minmax_s8
    movi   a11, 0x7f7f7f7f
    ee.movi.32.q q4, a11, 0
    ee.movi.32.q q4, a11, 1
    ee.movi.32.q q4, a11, 2
    ee.movi.32.q q4, a11, 3
    movi   a11, 0x80808080
    ee.movi.32.q q5, a11, 0
    ee.movi.32.q q5, a11, 1
    ee.movi.32.q q5, a11, 2
    ee.movi.32.q q5, a11, 3
.endm

/* Horizontal min(q4) -> min_off(sp), max(q5) -> max_off(sp) for s8. Clobbers: a11, a12, q1, q2, SAR_BYTE. */
.macro tie728_reduce_minmax_s8 min_off, max_off
    movi.n a11, 8
    wur.sar_byte a11
    ee.src.q q1, q4, q4
    ee.vmin.s8 q4, q4, q1
    ee.src.q q2, q5, q5
    ee.vmax.s8 q5, q5, q2
    movi.n a11, 4
    wur.sar_byte a11
    ee.src.q q1, q4, q4
    ee.vmin.s8 q4, q4, q1
    ee.src.q q2, q5, q5
    ee.vmax.s8 q5, q5, q2
    movi.n a11, 2
    wur.sar_byte a11
    ee.src.q q1, q4, q4
    ee.vmin.s8 q4, q4, q1
    ee.src.q q2, q5, q5
    ee.vmax.s8 q5, q5, q2
    movi.n a11, 1
    wur.sar_byte a11
    ee.src.q q1, q4, q4
    ee.vmin.s8 q4, q4, q1
    ee.src.q q2, q5, q5
    ee.vmax.s8 q5, q5, q2
    ee.movi.32.a q4, a11, 0
    sext a11, a11, 7
    s32i a11, sp, \min_off
    ee.movi.32.a q5, a12, 0
    sext a12, a12, 7
    s32i a12, sp, \max_off
.endm
