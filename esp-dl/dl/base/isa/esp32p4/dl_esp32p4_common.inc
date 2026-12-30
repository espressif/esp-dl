#ifndef DL_ESP32P4_COMMON_INC
#define DL_ESP32P4_COMMON_INC

#include "sdkconfig.h"
#include "esp_idf_version.h"

#if (ESP_IDF_VERSION < ESP_IDF_VERSION_VAL(5, 5, 2)) || defined(CONFIG_ESP32P4_SELECTS_REV_LESS_V3)
#define ESP32P4_HWLP_REV_LT3_WORKAROUND 1
#else
#define ESP32P4_HWLP_REV_LT3_WORKAROUND 0
#endif

############################################################################################################################################################
# esp32p4_common series
############################################################################################################################################################
.macro esp32p4_push_4_stacks_1r  value_0
    # The order of register arguments for push and pop must be consistent.
    addi  sp, sp, -4
    sw  \value_0, 0(sp)
.endm



.macro esp32p4_pop_4_stacks_1r  value_0
    # The order of register arguments for push and pop must be consistent.
    lw  \value_0, 0(sp)
    addi  sp, sp, 4
.endm



.macro esp32p4_push_8_stacks_2r  value_0, value_1
    # The order of register arguments for push and pop must be consistent.
    addi  sp, sp, -8
    sw  \value_0, 4(sp)
    sw  \value_1, 0(sp)
.endm



.macro esp32p4_pop_8_stacks_2r  value_0, value_1
    # The order of register arguments for push and pop must be consistent.
    lw  \value_0, 4(sp)
    lw  \value_1, 0(sp)
    addi  sp, sp, 8
.endm



.macro esp32p4_push_12_stacks_3r  value_0, value_1, value_2
    # The order of register arguments for push and pop must be consistent.
    addi  sp, sp, -12
    sw  \value_0, 8(sp)
    sw  \value_1, 4(sp)
    sw  \value_2, 0(sp)
.endm



.macro esp32p4_pop_12_stacks_3r  value_0, value_1, value_2
    # The order of register arguments for push and pop must be consistent.
    lw  \value_0, 8(sp)
    lw  \value_1, 4(sp)
    lw  \value_2, 0(sp)
    addi  sp, sp, 12
.endm



.macro esp32p4_push_16_stacks_4r  value_0, value_1, value_2, value_3
    # The order of register arguments for push and pop must be consistent.
    addi  sp, sp, -16
    sw  \value_0, 12(sp)
    sw  \value_1, 8(sp)
    sw  \value_2, 4(sp)
    sw  \value_3, 0(sp)
.endm



.macro esp32p4_pop_16_stacks_4r  value_0, value_1, value_2, value_3
    # The order of register arguments for push and pop must be consistent.
    lw  \value_0, 12(sp)
    lw  \value_1, 8(sp)
    lw  \value_2, 4(sp)
    lw  \value_3, 0(sp)
    addi  sp, sp, 16
.endm



.macro esp32p4_push_20_stacks_5r  value_0, value_1, value_2, value_3, value_4
    # The order of register arguments for push and pop must be consistent.
    addi  sp, sp, -20
    sw  \value_0, 16(sp)
    sw  \value_1, 12(sp)
    sw  \value_2, 8(sp)
    sw  \value_3, 4(sp)
    sw  \value_4, 0(sp)
.endm



.macro esp32p4_pop_20_stacks_5r  value_0, value_1, value_2, value_3, value_4
    # The order of register arguments for push and pop must be consistent.
    lw  \value_0, 16(sp)
    lw  \value_1, 12(sp)
    lw  \value_2, 8(sp)
    lw  \value_3, 4(sp)
    lw  \value_4, 0(sp)
    addi  sp, sp, 20
.endm



.macro esp32p4_push_24_stacks_6r  value_0, value_1, value_2, value_3, value_4, value_5
    # The order of register arguments for push and pop must be consistent.
    addi  sp, sp, -24
    sw  \value_0, 20(sp)
    sw  \value_1, 16(sp)
    sw  \value_2, 12(sp)
    sw  \value_3, 8(sp)
    sw  \value_4, 4(sp)
    sw  \value_5, 0(sp)
.endm



.macro esp32p4_pop_24_stacks_6r  value_0, value_1, value_2, value_3, value_4, value_5
    # The order of register arguments for push and pop must be consistent.
    lw  \value_0, 20(sp)
    lw  \value_1, 16(sp)
    lw  \value_2, 12(sp)
    lw  \value_3, 8(sp)
    lw  \value_4, 4(sp)
    lw  \value_5, 0(sp)
    addi  sp, sp, 24
.endm



.macro esp32p4_push_28_stacks_7r  value_0, value_1, value_2, value_3, value_4, value_5, value_6
    # The order of register arguments for push and pop must be consistent.
    addi  sp, sp, -28
    sw  \value_0, 24(sp)
    sw  \value_1, 20(sp)
    sw  \value_2, 16(sp)
    sw  \value_3, 12(sp)
    sw  \value_4, 8(sp)
    sw  \value_5, 4(sp)
    sw  \value_6, 0(sp)
.endm



.macro esp32p4_pop_28_stacks_7r  value_0, value_1, value_2, value_3, value_4, value_5, value_6
    # The order of register arguments for push and pop must be consistent.
    lw  \value_0, 24(sp)
    lw  \value_1, 20(sp)
    lw  \value_2, 16(sp)
    lw  \value_3, 12(sp)
    lw  \value_4, 8(sp)
    lw  \value_5, 4(sp)
    lw  \value_6, 0(sp)
    addi  sp, sp, 28
.endm



.macro esp32p4_push_36_stacks_9r  value_0, value_1, value_2, value_3, value_4, value_5, value_6, value_7, value_8
    # The order of register arguments for push and pop must be consistent.
    addi  sp, sp, -36
    sw  \value_0, 32(sp)
    sw  \value_1, 28(sp)
    sw  \value_2, 24(sp)
    sw  \value_3, 20(sp)
    sw  \value_4, 16(sp)
    sw  \value_5, 12(sp)
    sw  \value_6, 8(sp)
    sw  \value_7, 4(sp)
    sw  \value_8, 0(sp)
.endm



.macro esp32p4_pop_36_stacks_9r  value_0, value_1, value_2, value_3, value_4, value_5, value_6, value_7, value_8
    # The order of register arguments for push and pop must be consistent.
    lw  \value_0, 32(sp)
    lw  \value_1, 28(sp)
    lw  \value_2, 24(sp)
    lw  \value_3, 20(sp)
    lw  \value_4, 16(sp)
    lw  \value_5, 12(sp)
    lw  \value_6, 8(sp)
    lw  \value_7, 4(sp)
    lw  \value_8, 0(sp)
    addi  sp, sp, 36
.endm



.macro esp32p4_push_32_stacks_8r  value_0, value_1, value_2, value_3, value_4, value_5, value_6, value_7
    addi  sp, sp, -32
    sw  \value_0, 28(sp)
    sw  \value_1, 24(sp)
    sw  \value_2, 20(sp)
    sw  \value_3, 16(sp)
    sw  \value_4, 12(sp)
    sw  \value_5, 8(sp)
    sw  \value_6, 4(sp)
    sw  \value_7, 0(sp)
.endm



.macro esp32p4_pop_32_stacks_8r  value_0, value_1, value_2, value_3, value_4, value_5, value_6, value_7
    lw  \value_0, 28(sp)
    lw  \value_1, 24(sp)
    lw  \value_2, 20(sp)
    lw  \value_3, 16(sp)
    lw  \value_4, 12(sp)
    lw  \value_5, 8(sp)
    lw  \value_6, 4(sp)
    lw  \value_7, 0(sp)
    addi  sp, sp, 32
.endm



.macro esp32p4_push_40_stacks_10r  value_0, value_1, value_2, value_3, value_4, value_5, value_6, value_7, value_8, value_9
    addi  sp, sp, -40
    sw  \value_0, 36(sp)
    sw  \value_1, 32(sp)
    sw  \value_2, 28(sp)
    sw  \value_3, 24(sp)
    sw  \value_4, 20(sp)
    sw  \value_5, 16(sp)
    sw  \value_6, 12(sp)
    sw  \value_7, 8(sp)
    sw  \value_8, 4(sp)
    sw  \value_9, 0(sp)
.endm



.macro esp32p4_pop_40_stacks_10r  value_0, value_1, value_2, value_3, value_4, value_5, value_6, value_7, value_8, value_9
    lw  \value_0, 36(sp)
    lw  \value_1, 32(sp)
    lw  \value_2, 28(sp)
    lw  \value_3, 24(sp)
    lw  \value_4, 20(sp)
    lw  \value_5, 16(sp)
    lw  \value_6, 12(sp)
    lw  \value_7, 8(sp)
    lw  \value_8, 4(sp)
    lw  \value_9, 0(sp)
    addi  sp, sp, 40
.endm



.macro esp32p4_push_128_stacks_4r  value_0, value_1, value_2, value_3
    # The order of register arguments for push and pop must be consistent.
    addi  sp, sp, -128
    sw  \value_0, 124(sp)
    sw  \value_1, 120(sp)
    sw  \value_2, 116(sp)
    sw  \value_3, 112(sp)
.endm



.macro esp32p4_pop_128_stacks_4r  value_0, value_1, value_2, value_3
    # The order of register arguments for push and pop must be consistent.
    lw  \value_0, 124(sp)
    lw  \value_1, 120(sp)
    lw  \value_2, 116(sp)
    lw  \value_3, 112(sp)
    addi  sp, sp, 128
.endm



.macro esp32p4_clamp  input, min, max
    // check input and min
    blt  \input, \min, 0f      // if input < min

    // check input and max
    blt  \max, \input, 1f      // if max < input

    // If the input value is already within the range, there is no need for clamping; proceed directly to the end.
    j  2f

    0:
        // If the input value is less than the minimum value, assign the minimum value to the result register.
        mv  \input, \min
        j  2f

    1:
        // If the input value exceeds the maximum value, assign the maximum value to the result register.
        mv  \input, \max

    2:
.endm


.macro esp32p4_save_qacc_as_32bit  vector_ptr
    esp.st.qacc.l.l.128.ip  \vector_ptr, 16
    esp.st.qacc.l.h.128.ip  \vector_ptr, 16
    esp.st.qacc.h.l.128.ip  \vector_ptr, 16
    esp.st.qacc.h.h.128.ip  \vector_ptr, 16
.endm

.macro esp32p4_save_qacc_as_64bit  vector_ptr, qr1, qr2, qr3, qr4
    esp.st.qacc.l.l.128.ip  \vector_ptr, 16
    esp.st.qacc.l.h.128.ip  \vector_ptr, 16
    esp.st.qacc.h.l.128.ip  \vector_ptr, 16
    esp.st.qacc.h.h.128.ip  \vector_ptr, 16
    addi \vector_ptr, \vector_ptr, -64
    esp.vld.128.ip \qr1, \vector_ptr, 16
    esp.vld.128.ip \qr2, \vector_ptr, 16
    esp.vld.128.ip \qr3, \vector_ptr, 16
    esp.vld.128.ip \qr4, \vector_ptr, 16
    esp.vunzip.32 \qr1, \qr2
    esp.vunzip.32 \qr3, \qr4
    addi \vector_ptr, \vector_ptr, -64
    esp.vst.128.ip \qr1, \vector_ptr, 16
    esp.vst.128.ip \qr3, \vector_ptr, 16
.endm

/* Safe 128-bit unaligned tail load: skips reading the next 16B block when (ptr & 15) + rem <= 16.
 * Explicitly restores SAR_BYTE = (ptr & 15) on the skip path because prior ops/stores overwrite it.
 * advance=1 (default): advances \ptr by \rem on the cross-block path via `.xp` (elemwise).
 * advance=0: preserves \ptr via `.ip 0` (reduce InnerReduce).
 * Note: \tmp1 must be a PIE-encodable GPR (e.g. t3), while \tmp2 only uses RV32I ops (e.g. a7/t0).
 * Clobbers: \tmp1, \tmp2, q1, SAR_BYTE. */
.macro esp32p4_safe_tail_load dst_q, prev_q, ptr, rem, tmp1, tmp2, advance=1
    andi \tmp1, \ptr, 15
    add  \tmp2, \tmp1, \rem
    addi \tmp2, \tmp2, -17
    bgez \tmp2, .Lcross\@
    esp.movx.w.sar.bytes \tmp1
    esp.src.q \dst_q, \prev_q, \prev_q
    j    .Ltail_ld_done\@
.Lcross\@:
    .if \advance
    esp.ld.128.usar.xp q1, \ptr, \rem
    .else
    esp.ld.128.usar.ip q1, \ptr, 0
    .endif
    esp.src.q \dst_q, \prev_q, q1
.Ltail_ld_done\@:
.endm

/* Precomputed-limit variant: \lim = 17 - \rem. Avoids repeating add+addi across 2 inputs. */
.macro esp32p4_safe_tail_load_lim dst_q, prev_q, ptr, rem, lim, tmp1, advance=1
    andi \tmp1, \ptr, 15
    bge  \tmp1, \lim, .Lcross\@
    esp.movx.w.sar.bytes \tmp1
    esp.src.q \dst_q, \prev_q, \prev_q
    j    .Ltail_ld_done\@
.Lcross\@:
    .if \advance
    esp.ld.128.usar.xp q1, \ptr, \rem
    .else
    esp.ld.128.usar.ip q1, \ptr, 0
    .endif
    esp.src.q \dst_q, \prev_q, q1
.Ltail_ld_done\@:
.endm

/* ==========================================================================
 * 64-bit Cold-Path Fixed-Point Helpers (LayerNorm & RMSNorm)
 * ========================================================================== */

/* 64-bit signed HALF_EVEN right shift: (hi:lo) = round_half_even((hi:lo) / 2^sh), sh in [0, 31]; no-op if sh <= 0. */
.macro p4_round_shift64_he lo, hi, sh, tmp1, tmp2, tmp3
    blez  \sh, 90f
    li    \tmp1, 32
    sub   \tmp1, \tmp1, \sh
    srl   \tmp2, \lo, \sh
    sll   \tmp3, \hi, \tmp1
    or    \tmp2, \tmp2, \tmp3           // q_lo
    sra   \hi,   \hi, \sh               // q_hi
    addi  \tmp1, \sh, -1
    li    \tmp3, 1
    sll   \tmp3, \tmp3, \tmp1           // half = 1u << (sh - 1)
    slli  \tmp1, \tmp3, 1
    addi  \tmp1, \tmp1, -1              // mask = (half << 1) - 1
    and   \lo,   \lo, \tmp1             // rem = lo & mask
    andi  \tmp1, \tmp2, 1               // lsb = q_lo & 1
    add   \lo,   \lo, \tmp1             // rem + lsb
    sltu  \tmp1, \tmp3, \lo             // inc = (half <u (rem + lsb))
    add   \lo,   \tmp2, \tmp1
    sltu  \tmp1, \lo, \tmp1             // carry
    add   \hi,   \hi, \tmp1
90:
.endm

/* Saturate signed 64-bit (hi:lo) into [min_imm, max_imm], result in lo. */
.macro p4_sat64 lo, hi, min_imm, max_imm, tmp1
    srai  \tmp1, \lo, 31
    bne   \hi, \tmp1, 91f
    li    \tmp1, \min_imm
    bge   \lo, \tmp1, 92f
    mv    \lo, \tmp1
    j     93f
92:
    li    \tmp1, \max_imm
    ble   \lo, \tmp1, 93f
    mv    \lo, \tmp1
    j     93f
91:
    li    \lo, \max_imm
    bgez  \hi, 93f
    li    \lo, \min_imm
93:
.endm

/* Saturating 64-bit left shift by lshift in [1, 31] into [-2^61, 2^61] (assumes |hi:lo| < 2^46).
 * Matches C++/esp-ppq: clamp(acc, -2^(61-L), 2^(61-L)-1) << L (with overflow -> +-2^61). */
.macro p4_lshift64_sat61 lo, hi, lshift, tmp1, tmp2
    slli  \tmp1, \hi, 2
    srli  \tmp2, \lo, 30
    or    \tmp1, \tmp1, \tmp2           // top = acc[61:30]
    li    \tmp2, 31
    sub   \tmp2, \tmp2, \lshift         // 31 - L in [0, 30]
    sra   \tmp1, \tmp1, \tmp2           // q = acc >>a (61 - L)
    srai  \tmp2, \hi, 31                // s = sign(acc) in {0, -1}
    bne   \tmp1, \tmp2, 94f
    li    \tmp1, 32
    sub   \tmp1, \tmp1, \lshift         // 32 - L in [1, 31]
    sll   \hi,   \hi, \lshift
    srl   \tmp1, \lo, \tmp1
    or    \hi,   \hi, \tmp1
    sll   \lo,   \lo, \lshift
    j     95f
94:
    li    \lo,   0
    lui   \hi,   0x20000                // +2^61
    beqz  \tmp2, 95f
    lui   \hi,   0xe0000                // -2^61
95:
.endm

/* ==========================================================================
 * ESP32-P4 Hardware Loop (esp.lp.setup) Rev < 3.0 Compatibility Guard
 * ==========================================================================
 * On ESP32-P4 silicon rev < 3.0 (ECO0/ECO1/ECO2), the HWLP unit has hardware
 * limitations that were fixed in rev >= 3.0:
 *   1. CSR_LOOPx_COUNT is 12-bit (max 4095); counts >= 4096 silently truncate.
 *   2. Short loops (< 6 32-bit insns / < 24 B) or loops whose last instruction
 *      is a coprocessor (PIE/FPU) instruction can mis-execute (verified on
 *      rev v0.1 silicon: 2-insn PIE loops deterministically execute only 2
 *      iterations on alternating slices even with interrupts disabled).
 *   3. SOC_CPU_HAS_HWLOOP_STATE_BUG across preemption/interrupts.
 *
 * When targeting rev < 3.0 (or ESP-IDF < 5.5.2), these macros emit a 2-insn
 * RV32I branch loop (`addi` + `bnez`) — full 32-bit count, immune to all
 * rev < 3.0 HWLP errata, and smaller than chunked `esp.lp.setup`.
 * On rev >= 3.0 they expand to a single zero-overhead `esp.lp.setup`.
 *
 * Preconditions:
 *   - Count register (\rem_reg or \cnt_reg) is >= 1.
 *   - \rem_reg is untouched by the loop body and is undefined on exit
 *     (decremented to 0 on rev < 3.0, unchanged on rev >= 3.0); reload before reuse.
 *   - \cnt_reg (in _ro variant) is preserved across the loop on all revisions.
 */
.macro esp32p4_hwlp_begin lp_id, rem_reg, loop_lbl, end_lbl
#if ESP32P4_HWLP_REV_LT3_WORKAROUND
\loop_lbl:
#else
    esp.lp.setup \lp_id, \rem_reg, \end_lbl
#endif
.endm

/* Read-only count variant: preserves \cnt_reg across the loop on all revisions. */
.macro esp32p4_hwlp_begin_ro lp_id, cnt_reg, rem_reg, loop_lbl, end_lbl
#if ESP32P4_HWLP_REV_LT3_WORKAROUND
    mv   \rem_reg, \cnt_reg
\loop_lbl:
#else
    esp.lp.setup \lp_id, \cnt_reg, \end_lbl
#endif
.endm

.macro esp32p4_hwlp_end rem_reg, loop_lbl
#if ESP32P4_HWLP_REV_LT3_WORKAROUND
    addi \rem_reg, \rem_reg, -1
    bnez \rem_reg, \loop_lbl
#endif
.endm

#endif /* DL_ESP32P4_COMMON_INC */
