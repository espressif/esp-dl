/*
 * Self-contained PIE V2 SIMD Elementwise binary kernels for ESP32-P4.
 * Signature: void dl_esp32p4_<dtype>_<op>_<bcast>[_unaligned](void *args)
 */

#include "dl_esp32p4_common.inc"

############################################################################################################################################################
# 1. esp32p4_s8_elemwise templates
############################################################################################################################################################
.macro esp32p4_elemwise_aligned_loop_init is_mul=0
    mv   a3, a0
    lw   a4, 16(a3)
    beqz a4, .Lret_early\@
    lw   a0, 0(a3)
    lw   t2, 4(a3)
    lw   a6, 8(a3)
    lw   t0, 28(a3)
    lw   t5, 36(a3)
    lw   a7, 40(a3)
    .if \is_mul
    esp.movx.r.cfg t6
    andi t6, t6, -241
    ori  t6, t6, 0x60
    esp.movx.w.cfg t6
    lw   t6, 24(a3)
    .endif
    lw   t1, 44(a3)
    beqz t1, .Linit_done\@
    addi sp, sp, -32
    sw   zero, 0(sp)
    sw   zero, 4(sp)
    sw   zero, 8(sp)
    sw   zero, 12(sp)
    sw   zero, 16(sp)
    sw   zero, 20(sp)
    sw   zero, 24(sp)
    sw   zero, 28(sp)
    j    .Linit_done\@
.Lret_early\@:
    ret
.Linit_done\@:
.endm

.macro esp32p4_elemwise_aligned_loop_step row_loop_label
    addi t0, t0, -1
    beqz t0, .Lrows_done\@
    add  t2, t2, t5
    add  a6, a6, a7
    j    \row_loop_label
.Lrows_done\@:
    beqz t1, .Lall_done\@
    li   t3, 0
.Lodo_d_loop\@:
    slli t4, t3, 2
    add  a5, sp, t4
    lw   t0, 0(a5)
    add  t4, a3, t4
    lw   a2, 48(t4)
    addi t0, t0, 1
    blt  t0, a2, .Lodo_adv\@
    sw   zero, 0(a5)
    lw   t0, 144(t4)
    lw   a2, 176(t4)
    sub  t2, t2, t0
    sub  a6, a6, a2
    addi t3, t3, 1
    blt  t3, t1, .Lodo_d_loop\@
    addi sp, sp, 32
.Lall_done\@:
    ret
.Lodo_adv\@:
    sw   t0, 0(a5)
    lw   a5, 80(t4)
    lw   a2, 112(t4)
    lw   t0, 28(a3)
    add  t2, t2, a5
    add  a6, a6, a2
    j    \row_loop_label
.endm

.macro esp32p4_elemwise_loop_init is_mul=0
    mv   a3, a0
    lw   t1, 0(a3)
    lw   t2, 4(a3)
    lw   a6, 8(a3)
    lw   t0, 28(a3)
    .if \is_mul
    esp.movx.r.cfg t6
    andi t6, t6, -241
    ori  t6, t6, 0x60
    esp.movx.w.cfg t6
    lw   t6, 24(a3)
    .endif
    lw   a7, 44(a3)
    beqz a7, .Linit_done\@
    addi sp, sp, -32
    sw   zero, 0(sp)
    sw   zero, 4(sp)
    sw   zero, 8(sp)
    sw   zero, 12(sp)
    sw   zero, 16(sp)
    sw   zero, 20(sp)
    sw   zero, 24(sp)
    sw   zero, 28(sp)
.Linit_done\@:
.endm

.macro esp32p4_elemwise_loop_step row_loop_label
    addi t0, t0, -1
    beqz t0, .Lrows_done\@
    lw   a4, 32(a3)
    lw   a5, 36(a3)
    lw   a7, 40(a3)
    add  t1, t1, a4
    add  t2, t2, a5
    add  a6, a6, a7
    j    \row_loop_label
.Lrows_done\@:
    lw   a7, 44(a3)
    beqz a7, .Lall_done\@
    li   t3, 0
.Lodo_d_loop\@:
    slli t4, t3, 2
    add  a4, sp, t4
    lw   a5, 0(a4)
    add  t4, a3, t4
    lw   t0, 48(t4)
    addi a5, a5, 1
    blt  a5, t0, .Lodo_adv\@
    sw   zero, 0(a4)
    lw   a5, 144(t4)
    lw   t0, 176(t4)
    sub  t2, t2, a5
    sub  a6, a6, t0
    addi t3, t3, 1
    blt  t3, a7, .Lodo_d_loop\@
    addi sp, sp, 32
.Lall_done\@:
    ret
.Lodo_adv\@:
    sw   a5, 0(a4)
    lw   a4, 32(a3)
    lw   a5, 80(t4)
    lw   a7, 112(t4)
    lw   t0, 28(a3)
    add  t1, t1, a4
    add  t2, t2, a5
    add  a6, a6, a7
    j    \row_loop_label
.endm

/* Clamp non-negative mul_shift (t6 >= 0) to max_pos so PIE SRCMB never wraps.
 * On ESP32-P4 (vxrm=HALF_EVEN), max_pos=16 (s8) and max_pos=31 (s16) already
 * round every possible product to 0 (s16 max 2^30 / 2^31 = 0.5 -> 0) and stay
 * within 5-bit shift width [0, 31].
 * Clobbers: t3 (dead right after loop_init). */
.macro esp32p4_mul_pos_clamp max_pos
    li   t3, \max_pos
    ble  t6, t3, .Lmul_pos_ok\@
    mv   t6, t3
.Lmul_pos_ok\@:
.endm

/* Precompute negative-shift Mul factors in q4 and set t6 = 0 (PIE-legal zero shift).
 * For k = -mul_shift >= 1:
 *   q4[0] = M1 = 2^min(k, max_k)   (s8: 2..64, s16: 2..16384)
 *   q4[1] = M2 = (k > max_k) ? 2 : 1
 * Uses unsigned bleu so INT32_MIN (neg -> 0x80000000) still clamps to max_k.
 * Clobbers: t3, t4, a5, t6, q4 (all dead right after loop_init). */
.macro esp32p4_mul_neg_prepare max_k, m2_shift
    neg  t3, t6
    li   t4, \max_k
    li   a5, 1
    bleu t3, t4, .Lm_ok\@
    mv   t3, t4
    li   a5, 2
.Lm_ok\@:
    li   t4, 1
    sll  t4, t4, t3
    slli a5, a5, \m2_shift
    or   a5, a5, t4
    esp.movi.32.q q4, a5, 0
    li   t6, 0
.endm

.macro esp32p4_s8_elemwise_aligned_body bcast, op_macro, is_mul=0, op_ld_macro=none
.Lrow_loop\@:
    mv   a1, t2
    mv   a2, a6
    .ifc \op_ld_macro, none
        .ifc \bcast, n_n
        esp32p4_hwlp_begin_ro 0, a4, a5, .Lchk\@, .Llp\@
            esp.vld.128.ip q0, a1, 16
            esp.vld.128.ip q5, a2, 16
            \op_macro q0, q5
.Llp\@:     esp.vst.128.ip q2, a0, 16
        esp32p4_hwlp_end a5, .Lchk\@
        .endif
        .ifc \bcast, n_1
        esp.vldbc.8.ip q3, a2, 0
        esp32p4_hwlp_begin_ro 0, a4, a5, .Lchk\@, .Llp\@
            esp.vld.128.ip q0, a1, 16
            \op_macro q0, q3
.Llp\@:     esp.vst.128.ip q2, a0, 16
        esp32p4_hwlp_end a5, .Lchk\@
        .endif
        .ifc \bcast, 1_n
        esp.vldbc.8.ip q3, a1, 0
        esp32p4_hwlp_begin_ro 0, a4, a5, .Lchk\@, .Llp\@
            esp.vld.128.ip q0, a2, 16
            \op_macro q3, q0
.Llp\@:     esp.vst.128.ip q2, a0, 16
        esp32p4_hwlp_end a5, .Lchk\@
        .endif
    .else
        .ifc \bcast, n_n
            .if \is_mul
            esp.vld.128.ip q0, a1, 16
            addi a5, a4, -1
            beqz a5, .Lnn_last\@
            esp32p4_hwlp_begin 0, a5, .Lchk\@, .Llp\@
                esp.vld.128.ip q5, a2, 16
                \op_ld_macro q0, a1, q0, q5
.Llp\@:         esp.vst.128.ip q2, a0, 16
            esp32p4_hwlp_end a5, .Lchk\@
.Lnn_last\@:
            esp.vld.128.ip q5, a2, 16
            \op_macro q0, q5
            esp.vst.128.ip q2, a0, 16
            .else
            esp.vld.128.ip q0, a1, 16
            esp.vld.128.ip q5, a2, 16
            addi a5, a4, -1
            srli a5, a5, 1
            beqz a5, .Lnn_tail\@
            esp32p4_hwlp_begin 0, a5, .Lchk\@, .Llp\@
                \op_ld_macro q1, a1, q0, q5
                esp.vld.128.ip q6, a2, 16
                esp.vst.128.ip q2, a0, 16
                \op_ld_macro q0, a1, q1, q6
                esp.vld.128.ip q5, a2, 16
.Llp\@:         esp.vst.128.ip q2, a0, 16
            esp32p4_hwlp_end a5, .Lchk\@
.Lnn_tail\@:
            andi a5, a4, 1
            bnez a5, .Lnn_last\@
            \op_ld_macro q0, a1, q0, q5
            esp.vld.128.ip q5, a2, 16
            esp.vst.128.ip q2, a0, 16
.Lnn_last\@:
            \op_macro q0, q5
            esp.vst.128.ip q2, a0, 16
            .endif
        .endif
        .ifc \bcast, n_1
        esp.vldbc.8.ip q3, a2, 0
        esp.vld.128.ip q0, a1, 16
        addi a5, a4, -1
        beqz a5, .Ln1_last\@
        esp32p4_hwlp_begin 0, a5, .Lchk\@, .Llp\@
            \op_ld_macro q0, a1, q0, q3
.Llp\@:     esp.vst.128.ip q2, a0, 16
        esp32p4_hwlp_end a5, .Lchk\@
.Ln1_last\@:
        \op_macro q0, q3
        esp.vst.128.ip q2, a0, 16
        .endif
        .ifc \bcast, 1_n
        esp.vldbc.8.ip q3, a1, 0
        esp.vld.128.ip q0, a2, 16
        addi a5, a4, -1
        beqz a5, .L1n_last\@
        esp32p4_hwlp_begin 0, a5, .Lchk\@, .Llp\@
            \op_ld_macro q0, a2, q3, q0
.Llp\@:     esp.vst.128.ip q2, a0, 16
        esp32p4_hwlp_end a5, .Lchk\@
.L1n_last\@:
        \op_macro q3, q0
        esp.vst.128.ip q2, a0, 16
        .endif
    .endif
.Ldone\@:
    esp32p4_elemwise_aligned_loop_step .Lrow_loop\@
.endm

.macro esp32p4_s8_elemwise_aligned_template fn_name, bcast, op_macro, is_mul=0, op_ld_macro=none
    .section .text.\fn_name, "ax", @progbits
    .option norvc
    .balign 4
    .global \fn_name
    .type   \fn_name, @function
\fn_name:
    esp32p4_elemwise_aligned_loop_init \is_mul
    .if \is_mul
    bltz t6, .Lmul_neg\@
    esp32p4_mul_pos_clamp 16
    .endif
    esp32p4_s8_elemwise_aligned_body \bcast, \op_macro, \is_mul, \op_ld_macro
    .if \is_mul
.Lmul_neg\@:
    esp32p4_mul_neg_prepare 6, 8
    esp32p4_s8_elemwise_aligned_body \bcast, op_s8_mul_neg, 0, none
    .endif
.endm

############################################################################################################################################################
# Shared safe tail-load macro & zero-RMW exact byte-store helpers for unaligned kernels
############################################################################################################################################################
    .section .text.dl_esp32p4_elemwise_store, "ax", @progbits
    .option norvc
    .balign 4
dl_esp32p4_elemwise_store_aligned_tail:
    # a0: 8B/16B-aligned dst ptr, a5: count in [1..16], q7[0..count-1]: data, a7: return addr
    # Uses static lane extraction (0 SAR_BYTE / src.q shifts).
    # Clobbers: a0 (advanced by count), t3, t4
    andi t4, a5, 16
    bnez t4, .Lp4_st_al_16
    andi t4, a5, 8
    beqz t4, .Lp4_st_ex_0_7
    esp.vst.l.64.ip q7, a0, 8
    andi t4, a5, 4
    beqz t4, .Lp4_st_ex_tail_w2
    esp.movi.32.a q7, t3, 2
    sw   t3, 0(a0)
    addi a0, a0, 4
    esp.movi.32.a q7, t3, 3
    j    .Lp4_st_ex_tail_sub4
.Lp4_st_al_16:
    esp.vst.128.ip q7, a0, 16
    jr   a7

    .balign 4
dl_esp32p4_elemwise_store_exact:
    # a0: arbitrary byte-aligned dst ptr, a5: count in [1..16], q7[0..count-1]: data, a7: return addr
    # Uses ESP32-P4 hardware unaligned sw/sh and static lane extraction (0 SAR_BYTE / src.q shifts).
    # Clobbers: a0 (advanced by count), t3, t4
    andi t4, a5, 16
    bnez t4, .Lp4_st_ex_16
    andi t4, a5, 8
    beqz t4, .Lp4_st_ex_0_7
    esp.movi.32.a q7, t3, 0
    sw   t3, 0(a0)
    esp.movi.32.a q7, t3, 1
    sw   t3, 4(a0)
    addi a0, a0, 8
    andi t4, a5, 4
    beqz t4, .Lp4_st_ex_tail_w2
    esp.movi.32.a q7, t3, 2
    sw   t3, 0(a0)
    addi a0, a0, 4
    esp.movi.32.a q7, t3, 3
    j    .Lp4_st_ex_tail_sub4
.Lp4_st_ex_16:
    esp.movi.32.a q7, t3, 0
    sw   t3, 0(a0)
    esp.movi.32.a q7, t3, 1
    sw   t3, 4(a0)
    esp.movi.32.a q7, t3, 2
    sw   t3, 8(a0)
    esp.movi.32.a q7, t3, 3
    sw   t3, 12(a0)
    addi a0, a0, 16
    jr   a7
.Lp4_st_ex_tail_w2:
    esp.movi.32.a q7, t3, 2
    j    .Lp4_st_ex_tail_sub4
.Lp4_st_ex_0_7:
    andi t4, a5, 4
    beqz t4, .Lp4_st_ex_tail_w0
    esp.movi.32.a q7, t3, 0
    sw   t3, 0(a0)
    addi a0, a0, 4
    esp.movi.32.a q7, t3, 1
.Lp4_st_ex_tail_sub4:
    andi t4, a5, 2
    beqz t4, .Lp4_st_ex_b1
    sh   t3, 0(a0)
    addi a0, a0, 2
    srli t3, t3, 16
.Lp4_st_ex_b1:
    andi t4, a5, 1
    beqz t4, .Lp4_st_ex_ret
    sb   t3, 0(a0)
    addi a0, a0, 1
.Lp4_st_ex_ret:
    jr   a7
.Lp4_st_ex_tail_w0:
    esp.movi.32.a q7, t3, 0
    andi t4, a5, 2
    beqz t4, .Lp4_st_ex_b1
    sh   t3, 0(a0)
    addi a0, a0, 2
    srli t3, t3, 16
    andi t4, a5, 1
    beqz t4, .Lp4_st_ex_ret
    sb   t3, 0(a0)
    addi a0, a0, 1
    jr   a7

.macro esp32p4_unaligned_compute_vec bcast, op_macro
    .ifc \bcast, n_n
    esp.ld.128.usar.ip q1, a1, 16
    esp.src.q.qup q2, q0, q1
    esp.ld.128.usar.ip q1, a2, 16
    esp.src.q.qup q5, q3, q1
    \op_macro q2, q5
    .endif
    .ifc \bcast, n_1
    esp.ld.128.usar.ip q1, a1, 16
    esp.src.q.qup q2, q0, q1
    \op_macro q2, q5
    .endif
    .ifc \bcast, 1_n
    esp.ld.128.usar.ip q1, a2, 16
    esp.src.q.qup q2, q0, q1
    \op_macro q5, q2
    .endif
.endm

.macro esp32p4_unaligned_compute_tail bcast, op_macro
    .ifc \bcast, n_n
    li   a4, 17
    sub  a4, a4, t5
    esp32p4_safe_tail_load_lim q2, q0, a1, t5, a4, t3
    esp32p4_safe_tail_load_lim q5, q3, a2, t5, a4, t3
    \op_macro q2, q5
    .endif
    .ifc \bcast, n_1
    esp32p4_safe_tail_load q2, q0, a1, t5, t3, a7
    \op_macro q2, q5
    .endif
    .ifc \bcast, 1_n
    esp32p4_safe_tail_load q2, q0, a2, t5, t3, a7
    \op_macro q5, q2
    .endif
.endm

.macro esp32p4_s8_elemwise_unaligned_body bcast, op_macro
.Lrow_loop\@:
    mv   a0, t1
    mv   a1, t2
    mv   a2, a6
    lw   a4, 16(a3)
    lw   t5, 20(a3)
    bnez t5, .Lrem_ok\@
    beqz a4, .Ldone\@
    addi a4, a4, -1
    li   t5, 16
.Lrem_ok\@:
    .ifc \bcast, n_n
    esp.ld.128.usar.ip q0, a1, 16
    esp.ld.128.usar.ip q3, a2, 16
    .endif
    .ifc \bcast, n_1
    esp.vldbc.8.ip q5, a2, 0
    esp.ld.128.usar.ip q0, a1, 16
    .endif
    .ifc \bcast, 1_n
    esp.vldbc.8.ip q5, a1, 0
    esp.ld.128.usar.ip q0, a2, 16
    .endif
    andi a5, a0, 15
    bnez a5, .Lunal\@
    beqz a4, .Lal_tail\@
    esp32p4_hwlp_begin 0, a4, .Lal_chk\@, .Lal_lp\@
        esp32p4_unaligned_compute_vec \bcast, \op_macro
.Lal_lp\@: esp.vst.128.ip q2, a0, 16
    esp32p4_hwlp_end a4, .Lal_chk\@
.Lal_tail\@:
    esp32p4_unaligned_compute_tail \bcast, \op_macro
    esp.orq q7, q2, q2
    mv   a5, t5
    jal  a7, dl_esp32p4_elemwise_store_aligned_tail
    j    .Ldone\@
.Lunal\@:
    beqz a4, .Lunal_short\@
    li   t3, 1
    bne  a4, t3, .Lunal_multi\@
    esp32p4_unaligned_compute_vec \bcast, \op_macro
    esp.movi.32.a q2, t3, 0
    sw   t3, 0(a0)
    esp.movi.32.a q2, t3, 1
    sw   t3, 4(a0)
    esp.movi.32.a q2, t3, 2
    sw   t3, 8(a0)
    esp.movi.32.a q2, t3, 3
    sw   t3, 12(a0)
    addi a0, a0, 16
.Lunal_short\@:
    esp32p4_unaligned_compute_tail \bcast, \op_macro
    esp.orq q7, q2, q2
    mv   a5, t5
    jal  a7, dl_esp32p4_elemwise_store_exact
    j    .Ldone\@
.Lunal_multi\@:
    esp32p4_unaligned_compute_vec \bcast, \op_macro
    esp.orq q6, q2, q2
    esp.orq q7, q2, q2
    neg  a5, a5
    addi a5, a5, 16
    jal  a7, dl_esp32p4_elemwise_store_exact
    andi a5, t1, 15
    neg  t4, a5
    addi t4, t4, 16
    addi a4, a4, -1
    beqz a4, .Lunal_tail\@
    esp32p4_hwlp_begin 0, a4, .Lunal_chk\@, .Lunal_lp\@
        esp32p4_unaligned_compute_vec \bcast, \op_macro
        esp.movx.w.sar.bytes t4
        esp.src.q.qup q7, q6, q2
.Lunal_lp\@: esp.vst.128.ip q7, a0, 16
    esp32p4_hwlp_end a4, .Lunal_chk\@
.Lunal_tail\@:
    esp32p4_unaligned_compute_tail \bcast, \op_macro
    add  a5, a5, t5
    andi t3, a5, 16
    beqz t3, .Lsub16\@
    esp.movx.w.sar.bytes t4
    esp.src.q.qup q7, q6, q2
    esp.vst.128.ip q7, a0, 16
    andi a5, a5, 15
    beqz a5, .Ldone\@
    esp.movx.w.sar.bytes t4
    esp.src.q q7, q6, q6
    jal  a7, dl_esp32p4_elemwise_store_aligned_tail
    j    .Ldone\@
.Lsub16\@:
    esp.movx.w.sar.bytes t4
    esp.src.q q7, q6, q2
    jal  a7, dl_esp32p4_elemwise_store_aligned_tail
.Ldone\@:
    esp32p4_elemwise_loop_step .Lrow_loop\@
.endm

.macro esp32p4_s8_elemwise_unaligned_template fn_name, bcast, op_macro, is_mul=0
    .section .text.\fn_name, "ax", @progbits
    .option norvc
    .balign 4
    .global \fn_name
    .type   \fn_name, @function
\fn_name:
    esp32p4_elemwise_loop_init \is_mul
    .if \is_mul
    bltz t6, .Lmul_neg\@
    esp32p4_mul_pos_clamp 16
    .endif
    esp32p4_s8_elemwise_unaligned_body \bcast, \op_macro
    .if \is_mul
.Lmul_neg\@:
    esp32p4_mul_neg_prepare 6, 8
    esp32p4_s8_elemwise_unaligned_body \bcast, op_s8_mul_neg
    .endif
.endm

############################################################################################################################################################
# 2. esp32p4_s16_elemwise templates
############################################################################################################################################################
.macro esp32p4_s16_elemwise_aligned_body bcast, op_macro, is_mul=0, op_ld_macro=none
.Lrow_loop\@:
    mv   a1, t2
    mv   a2, a6
    .ifc \op_ld_macro, none
        .ifc \bcast, n_n
        esp32p4_hwlp_begin_ro 0, a4, a5, .Lchk\@, .Llp\@
            esp.vld.128.ip q0, a1, 16
            esp.vld.128.ip q5, a2, 16
            \op_macro q0, q5
.Llp\@:     esp.vst.128.ip q2, a0, 16
        esp32p4_hwlp_end a5, .Lchk\@
        .endif
        .ifc \bcast, n_1
        esp.vldbc.16.ip q3, a2, 0
        esp32p4_hwlp_begin_ro 0, a4, a5, .Lchk\@, .Llp\@
            esp.vld.128.ip q0, a1, 16
            \op_macro q0, q3
.Llp\@:     esp.vst.128.ip q2, a0, 16
        esp32p4_hwlp_end a5, .Lchk\@
        .endif
        .ifc \bcast, 1_n
        esp.vldbc.16.ip q3, a1, 0
        esp32p4_hwlp_begin_ro 0, a4, a5, .Lchk\@, .Llp\@
            esp.vld.128.ip q0, a2, 16
            \op_macro q3, q0
.Llp\@:     esp.vst.128.ip q2, a0, 16
        esp32p4_hwlp_end a5, .Lchk\@
        .endif
    .else
        .ifc \bcast, n_n
            .if \is_mul
            esp.vld.128.ip q0, a1, 16
            addi a5, a4, -1
            beqz a5, .Lnn_last\@
            esp32p4_hwlp_begin 0, a5, .Lchk\@, .Llp\@
                esp.vld.128.ip q5, a2, 16
                \op_ld_macro q0, a1, q0, q5
.Llp\@:         esp.vst.128.ip q2, a0, 16
            esp32p4_hwlp_end a5, .Lchk\@
.Lnn_last\@:
            esp.vld.128.ip q5, a2, 16
            \op_macro q0, q5
            esp.vst.128.ip q2, a0, 16
            .else
            esp.vld.128.ip q0, a1, 16
            esp.vld.128.ip q5, a2, 16
            addi a5, a4, -1
            srli a5, a5, 1
            beqz a5, .Lnn_tail\@
            esp32p4_hwlp_begin 0, a5, .Lchk\@, .Llp\@
                \op_ld_macro q1, a1, q0, q5
                esp.vld.128.ip q6, a2, 16
                esp.vst.128.ip q2, a0, 16
                \op_ld_macro q0, a1, q1, q6
                esp.vld.128.ip q5, a2, 16
.Llp\@:         esp.vst.128.ip q2, a0, 16
            esp32p4_hwlp_end a5, .Lchk\@
.Lnn_tail\@:
            andi a5, a4, 1
            bnez a5, .Lnn_last\@
            \op_ld_macro q0, a1, q0, q5
            esp.vld.128.ip q5, a2, 16
            esp.vst.128.ip q2, a0, 16
.Lnn_last\@:
            \op_macro q0, q5
            esp.vst.128.ip q2, a0, 16
            .endif
        .endif
        .ifc \bcast, n_1
        esp.vldbc.16.ip q3, a2, 0
        esp.vld.128.ip q0, a1, 16
        addi a5, a4, -1
        beqz a5, .Ln1_last\@
        esp32p4_hwlp_begin 0, a5, .Lchk\@, .Llp\@
            \op_ld_macro q0, a1, q0, q3
.Llp\@:     esp.vst.128.ip q2, a0, 16
        esp32p4_hwlp_end a5, .Lchk\@
.Ln1_last\@:
        \op_macro q0, q3
        esp.vst.128.ip q2, a0, 16
        .endif
        .ifc \bcast, 1_n
        esp.vldbc.16.ip q3, a1, 0
        esp.vld.128.ip q0, a2, 16
        addi a5, a4, -1
        beqz a5, .L1n_last\@
        esp32p4_hwlp_begin 0, a5, .Lchk\@, .Llp\@
            \op_ld_macro q0, a2, q3, q0
.Llp\@:     esp.vst.128.ip q2, a0, 16
        esp32p4_hwlp_end a5, .Lchk\@
.L1n_last\@:
        \op_macro q3, q0
        esp.vst.128.ip q2, a0, 16
        .endif
    .endif
.Ldone\@:
    esp32p4_elemwise_aligned_loop_step .Lrow_loop\@
.endm

.macro esp32p4_s16_elemwise_aligned_template fn_name, bcast, op_macro, is_mul=0, op_ld_macro=none
    .section .text.\fn_name, "ax", @progbits
    .option norvc
    .balign 4
    .global \fn_name
    .type   \fn_name, @function
\fn_name:
    esp32p4_elemwise_aligned_loop_init \is_mul
    .if \is_mul
    bltz t6, .Lmul_neg\@
    esp32p4_mul_pos_clamp 31
    .endif
    esp32p4_s16_elemwise_aligned_body \bcast, \op_macro, \is_mul, \op_ld_macro
    .if \is_mul
.Lmul_neg\@:
    esp32p4_mul_neg_prepare 14, 16
    esp32p4_s16_elemwise_aligned_body \bcast, op_s16_mul_neg, 0, none
    .endif
.endm

.macro esp32p4_s16_cmp_aligned_template fn_name, bcast, op_macro
    .section .text.\fn_name, "ax", @progbits
    .option norvc
    .balign 4
    .global \fn_name
    .type   \fn_name, @function
\fn_name:
    esp32p4_elemwise_aligned_loop_init 0
.Lrow_loop\@:
    mv   a1, t2
    mv   a2, a6
    .ifc \bcast, n_n
    esp32p4_hwlp_begin_ro 0, a4, a5, .Lchk\@, .Llp\@
        esp.vld.128.ip q0, a1, 16
        esp.vld.128.ip q5, a2, 16
        \op_macro q0, q5
        esp.vunzip.8 q2, q7
.Llp\@: esp.vst.l.64.ip q2, a0, 8
    esp32p4_hwlp_end a5, .Lchk\@
    .endif
    .ifc \bcast, n_1
    esp.vldbc.16.ip q3, a2, 0
    esp32p4_hwlp_begin_ro 0, a4, a5, .Lchk\@, .Llp\@
        esp.vld.128.ip q0, a1, 16
        \op_macro q0, q3
        esp.vunzip.8 q2, q7
.Llp\@: esp.vst.l.64.ip q2, a0, 8
    esp32p4_hwlp_end a5, .Lchk\@
    .endif
    .ifc \bcast, 1_n
    esp.vldbc.16.ip q3, a1, 0
    esp32p4_hwlp_begin_ro 0, a4, a5, .Lchk\@, .Llp\@
        esp.vld.128.ip q0, a2, 16
        \op_macro q3, q0
        esp.vunzip.8 q2, q7
.Llp\@: esp.vst.l.64.ip q2, a0, 8
    esp32p4_hwlp_end a5, .Lchk\@
    .endif
.Ldone\@:
    esp32p4_elemwise_aligned_loop_step .Lrow_loop\@
.endm

.macro esp32p4_s16_cmp_unaligned_template fn_name, bcast, op_macro
    .section .text.\fn_name, "ax", @progbits
    .option norvc
    .balign 4
    .global \fn_name
    .type   \fn_name, @function
\fn_name:
    esp32p4_elemwise_loop_init 0
.Lrow_loop\@:
    mv   a0, t1
    mv   a1, t2
    mv   a2, a6
    lw   a4, 16(a3)
    lw   t5, 20(a3)
    bnez t5, .Lrem_ok\@
    beqz a4, .Ldone\@
    addi a4, a4, -1
    li   t5, 16
.Lrem_ok\@:
    .ifc \bcast, n_n
    esp.ld.128.usar.ip q0, a1, 16
    esp.ld.128.usar.ip q3, a2, 16
    .endif
    .ifc \bcast, n_1
    esp.vldbc.16.ip q5, a2, 0
    esp.ld.128.usar.ip q0, a1, 16
    .endif
    .ifc \bcast, 1_n
    esp.vldbc.16.ip q5, a1, 0
    esp.ld.128.usar.ip q0, a2, 16
    .endif
    andi a5, a0, 7
    bnez a5, .Lunal\@
    beqz a4, .Lal_tail\@
    esp32p4_hwlp_begin 0, a4, .Lal_chk\@, .Lal_lp\@
        esp32p4_unaligned_compute_vec \bcast, \op_macro
        esp.vunzip.8 q2, q7
.Lal_lp\@: esp.vst.l.64.ip q2, a0, 8
    esp32p4_hwlp_end a4, .Lal_chk\@
.Lal_tail\@:
    esp32p4_unaligned_compute_tail \bcast, \op_macro
    esp.vunzip.8 q2, q7
    esp.orq q7, q2, q2
    srli a5, t5, 1
    jal  a7, dl_esp32p4_elemwise_store_aligned_tail
    j    .Ldone\@
.Lunal\@:
    beqz a4, .Lunal_short\@
    li   t3, 1
    bne  a4, t3, .Lunal_multi\@
    esp32p4_unaligned_compute_vec \bcast, \op_macro
    esp.vunzip.8 q2, q7
    esp.movi.32.a q2, t3, 0
    sw   t3, 0(a0)
    esp.movi.32.a q2, t3, 1
    sw   t3, 4(a0)
    addi a0, a0, 8
.Lunal_short\@:
    esp32p4_unaligned_compute_tail \bcast, \op_macro
    esp.vunzip.8 q2, q7
    esp.orq q7, q2, q2
    srli a5, t5, 1
    jal  a7, dl_esp32p4_elemwise_store_exact
    j    .Ldone\@
.Lunal_multi\@:
    esp32p4_unaligned_compute_vec \bcast, \op_macro
    # Mirror bool[0..7] into q2[8..15] so q6[16-k..15] holds carry bytes bool[8-k..7].
    esp.orq q7, q2, q2
    esp.vunzip.8 q2, q7
    esp.orq q6, q2, q2
    esp.orq q7, q2, q2
    neg  a5, a5
    addi a5, a5, 8
    jal  a7, dl_esp32p4_elemwise_store_exact
    andi a5, t1, 7
    neg  t4, a5
    addi t4, t4, 16
    addi a4, a4, -1
    beqz a4, .Lunal_tail\@
    esp32p4_hwlp_begin 0, a4, .Lunal_chk\@, .Lunal_lp\@
        esp32p4_unaligned_compute_vec \bcast, \op_macro
        esp.orq q7, q2, q2
        esp.vunzip.8 q2, q7
        esp.movx.w.sar.bytes t4
        esp.src.q.qup q7, q6, q2
.Lunal_lp\@: esp.vst.l.64.ip q7, a0, 8
    esp32p4_hwlp_end a4, .Lunal_chk\@
.Lunal_tail\@:
    esp32p4_unaligned_compute_tail \bcast, \op_macro
    esp.orq q7, q2, q2
    esp.vunzip.8 q2, q7
    srli t5, t5, 1
    add  a5, a5, t5
    andi t3, a5, 8
    beqz t3, .Lsub8\@
    esp.movx.w.sar.bytes t4
    esp.src.q.qup q7, q6, q2
    esp.vst.l.64.ip q7, a0, 8
    andi a5, a5, 7
    beqz a5, .Ldone\@
    esp.movx.w.sar.bytes t4
    esp.src.q q7, q6, q6
    jal  a7, dl_esp32p4_elemwise_store_aligned_tail
    j    .Ldone\@
.Lsub8\@:
    esp.movx.w.sar.bytes t4
    esp.src.q q7, q6, q2
    jal  a7, dl_esp32p4_elemwise_store_aligned_tail
.Ldone\@:
    esp32p4_elemwise_loop_step .Lrow_loop\@
.endm

.macro esp32p4_s16_elemwise_unaligned_body bcast, op_macro
.Lrow_loop\@:
    mv   a0, t1
    mv   a1, t2
    mv   a2, a6
    lw   a4, 16(a3)
    lw   t5, 20(a3)
    bnez t5, .Lrem_ok\@
    beqz a4, .Ldone\@
    addi a4, a4, -1
    li   t5, 16
.Lrem_ok\@:
    .ifc \bcast, n_n
    esp.ld.128.usar.ip q0, a1, 16
    esp.ld.128.usar.ip q3, a2, 16
    .endif
    .ifc \bcast, n_1
    esp.vldbc.16.ip q5, a2, 0
    esp.ld.128.usar.ip q0, a1, 16
    .endif
    .ifc \bcast, 1_n
    esp.vldbc.16.ip q5, a1, 0
    esp.ld.128.usar.ip q0, a2, 16
    .endif
    andi a5, a0, 15
    bnez a5, .Lunal\@
    beqz a4, .Lal_tail\@
    esp32p4_hwlp_begin 0, a4, .Lal_chk\@, .Lal_lp\@
        esp32p4_unaligned_compute_vec \bcast, \op_macro
.Lal_lp\@: esp.vst.128.ip q2, a0, 16
    esp32p4_hwlp_end a4, .Lal_chk\@
.Lal_tail\@:
    esp32p4_unaligned_compute_tail \bcast, \op_macro
    esp.orq q7, q2, q2
    mv   a5, t5
    jal  a7, dl_esp32p4_elemwise_store_aligned_tail
    j    .Ldone\@
.Lunal\@:
    beqz a4, .Lunal_short\@
    li   t3, 1
    bne  a4, t3, .Lunal_multi\@
    esp32p4_unaligned_compute_vec \bcast, \op_macro
    esp.movi.32.a q2, t3, 0
    sw   t3, 0(a0)
    esp.movi.32.a q2, t3, 1
    sw   t3, 4(a0)
    esp.movi.32.a q2, t3, 2
    sw   t3, 8(a0)
    esp.movi.32.a q2, t3, 3
    sw   t3, 12(a0)
    addi a0, a0, 16
.Lunal_short\@:
    esp32p4_unaligned_compute_tail \bcast, \op_macro
    esp.orq q7, q2, q2
    mv   a5, t5
    jal  a7, dl_esp32p4_elemwise_store_exact
    j    .Ldone\@
.Lunal_multi\@:
    esp32p4_unaligned_compute_vec \bcast, \op_macro
    esp.orq q6, q2, q2
    esp.orq q7, q2, q2
    neg  a5, a5
    addi a5, a5, 16
    jal  a7, dl_esp32p4_elemwise_store_exact
    andi a5, t1, 15
    neg  t4, a5
    addi t4, t4, 16
    addi a4, a4, -1
    beqz a4, .Lunal_tail\@
    esp32p4_hwlp_begin 0, a4, .Lunal_chk\@, .Lunal_lp\@
        esp32p4_unaligned_compute_vec \bcast, \op_macro
        esp.movx.w.sar.bytes t4
        esp.src.q.qup q7, q6, q2
.Lunal_lp\@: esp.vst.128.ip q7, a0, 16
    esp32p4_hwlp_end a4, .Lunal_chk\@
.Lunal_tail\@:
    esp32p4_unaligned_compute_tail \bcast, \op_macro
    add  a5, a5, t5
    andi t3, a5, 16
    beqz t3, .Lsub16\@
    esp.movx.w.sar.bytes t4
    esp.src.q.qup q7, q6, q2
    esp.vst.128.ip q7, a0, 16
    andi a5, a5, 15
    beqz a5, .Ldone\@
    esp.movx.w.sar.bytes t4
    esp.src.q q7, q6, q6
    jal  a7, dl_esp32p4_elemwise_store_aligned_tail
    j    .Ldone\@
.Lsub16\@:
    esp.movx.w.sar.bytes t4
    esp.src.q q7, q6, q2
    jal  a7, dl_esp32p4_elemwise_store_aligned_tail
.Ldone\@:
    esp32p4_elemwise_loop_step .Lrow_loop\@
.endm

.macro esp32p4_s16_elemwise_unaligned_template fn_name, bcast, op_macro, is_mul=0
    .section .text.\fn_name, "ax", @progbits
    .option norvc
    .balign 4
    .global \fn_name
    .type   \fn_name, @function
\fn_name:
    esp32p4_elemwise_loop_init \is_mul
    .if \is_mul
    bltz t6, .Lmul_neg\@
    esp32p4_mul_pos_clamp 31
    .endif
    esp32p4_s16_elemwise_unaligned_body \bcast, \op_macro
    .if \is_mul
.Lmul_neg\@:
    esp32p4_mul_neg_prepare 14, 16
    esp32p4_s16_elemwise_unaligned_body \bcast, op_s16_mul_neg
    .endif
.endm

/* Add */
.macro op_s8_add lhs, rhs
    esp.vadd.s8 q2, \lhs, \rhs
.endm
.macro op_s8_add_ld next_q, ptr, lhs, rhs
    esp.vadd.s8.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_add_n_n,           n_n, op_s8_add, 0, op_s8_add_ld
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_add_n_1,           n_1, op_s8_add, 0, op_s8_add_ld
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_add_n_n_unaligned, n_n, op_s8_add
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_add_n_1_unaligned, n_1, op_s8_add

.macro op_s16_add lhs, rhs
    esp.vadd.s16 q2, \lhs, \rhs
.endm
.macro op_s16_add_ld next_q, ptr, lhs, rhs
    esp.vadd.s16.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
esp32p4_s16_elemwise_aligned_template   dl_esp32p4_s16_add_n_n,           n_n, op_s16_add, 0, op_s16_add_ld
esp32p4_s16_elemwise_aligned_template   dl_esp32p4_s16_add_n_1,           n_1, op_s16_add, 0, op_s16_add_ld
esp32p4_s16_elemwise_unaligned_template dl_esp32p4_s16_add_n_n_unaligned, n_n, op_s16_add
esp32p4_s16_elemwise_unaligned_template dl_esp32p4_s16_add_n_1_unaligned, n_1, op_s16_add

/* Sub */
.macro op_s8_sub lhs, rhs
    esp.vsub.s8 q2, \lhs, \rhs
.endm
.macro op_s8_sub_ld next_q, ptr, lhs, rhs
    esp.vsub.s8.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_sub_n_n,           n_n, op_s8_sub, 0, op_s8_sub_ld
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_sub_n_1,           n_1, op_s8_sub, 0, op_s8_sub_ld
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_sub_1_n,           1_n, op_s8_sub, 0, op_s8_sub_ld
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_sub_n_n_unaligned, n_n, op_s8_sub
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_sub_n_1_unaligned, n_1, op_s8_sub
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_sub_1_n_unaligned, 1_n, op_s8_sub

.macro op_s16_sub lhs, rhs
    esp.vsub.s16 q2, \lhs, \rhs
.endm
.macro op_s16_sub_ld next_q, ptr, lhs, rhs
    esp.vsub.s16.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
esp32p4_s16_elemwise_aligned_template   dl_esp32p4_s16_sub_n_n,           n_n, op_s16_sub, 0, op_s16_sub_ld
esp32p4_s16_elemwise_aligned_template   dl_esp32p4_s16_sub_n_1,           n_1, op_s16_sub, 0, op_s16_sub_ld
esp32p4_s16_elemwise_aligned_template   dl_esp32p4_s16_sub_1_n,           1_n, op_s16_sub, 0, op_s16_sub_ld
esp32p4_s16_elemwise_unaligned_template dl_esp32p4_s16_sub_n_n_unaligned, n_n, op_s16_sub
esp32p4_s16_elemwise_unaligned_template dl_esp32p4_s16_sub_n_1_unaligned, n_1, op_s16_sub
esp32p4_s16_elemwise_unaligned_template dl_esp32p4_s16_sub_1_n_unaligned, 1_n, op_s16_sub

/* Mul */
.macro op_s8_mul lhs, rhs
    esp.zero.qacc
    esp.vmulas.s8.qacc \lhs, \rhs
    esp.srcmb.s8.qacc q2, t6, 1
.endm
.macro op_s8_mul_ld next_q, ptr, lhs, rhs
    esp.zero.qacc
    esp.vmulas.s8.qacc.ld.ip \next_q, \ptr, 16, \lhs, \rhs
    esp.srcmb.s8.qacc q2, t6, 1
.endm
.macro op_s8_mul_neg lhs, rhs
    esp.zero.qacc
    esp.vmulas.s8.qacc \lhs, \rhs
    esp.srcmb.s8.qacc q2, t6, 1
    esp.zero.qacc
    esp.vsmulas.s8.qacc q2, q4, 0
    esp.srcmb.s8.qacc q2, t6, 1
    esp.zero.qacc
    esp.vsmulas.s8.qacc q2, q4, 1
    esp.srcmb.s8.qacc q2, t6, 1
.endm
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_mul_n_n,           n_n, op_s8_mul, 1, op_s8_mul_ld
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_mul_n_1,           n_1, op_s8_mul, 1, op_s8_mul_ld
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_mul_n_n_unaligned, n_n, op_s8_mul, 1
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_mul_n_1_unaligned, n_1, op_s8_mul, 1

.macro op_s16_mul lhs, rhs
    esp.zero.qacc
    esp.vmulas.s16.qacc \lhs, \rhs
    esp.srcmb.s16.qacc q2, t6, 1
.endm
.macro op_s16_mul_ld next_q, ptr, lhs, rhs
    esp.zero.qacc
    esp.vmulas.s16.qacc.ld.ip \next_q, \ptr, 16, \lhs, \rhs
    esp.srcmb.s16.qacc q2, t6, 1
.endm
.macro op_s16_mul_neg lhs, rhs
    esp.zero.qacc
    esp.vmulas.s16.qacc \lhs, \rhs
    esp.srcmb.s16.qacc q2, t6, 1
    esp.zero.qacc
    esp.vsmulas.s16.qacc q2, q4, 0
    esp.srcmb.s16.qacc q2, t6, 1
    esp.zero.qacc
    esp.vsmulas.s16.qacc q2, q4, 1
    esp.srcmb.s16.qacc q2, t6, 1
.endm
esp32p4_s16_elemwise_aligned_template   dl_esp32p4_s16_mul_n_n,           n_n, op_s16_mul, 1, op_s16_mul_ld
esp32p4_s16_elemwise_aligned_template   dl_esp32p4_s16_mul_n_1,           n_1, op_s16_mul, 1, op_s16_mul_ld
esp32p4_s16_elemwise_unaligned_template dl_esp32p4_s16_mul_n_n_unaligned, n_n, op_s16_mul, 1
esp32p4_s16_elemwise_unaligned_template dl_esp32p4_s16_mul_n_1_unaligned, n_1, op_s16_mul, 1

/* Equal */
.macro op_s8_equal lhs, rhs
    esp.vcmp.eq.s8 q2, \lhs, \rhs
    esp.vabs.8 q2, q2
.endm
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_equal_n_n,           n_n, op_s8_equal
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_equal_n_1,           n_1, op_s8_equal
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_equal_n_n_unaligned, n_n, op_s8_equal
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_equal_n_1_unaligned, n_1, op_s8_equal

.macro op_s16_equal lhs, rhs
    esp.vcmp.eq.s16 q2, \lhs, \rhs
    esp.vabs.16 q2, q2
.endm
esp32p4_s16_cmp_aligned_template   dl_esp32p4_s16_equal_n_n,           n_n, op_s16_equal
esp32p4_s16_cmp_aligned_template   dl_esp32p4_s16_equal_n_1,           n_1, op_s16_equal
esp32p4_s16_cmp_unaligned_template dl_esp32p4_s16_equal_n_n_unaligned, n_n, op_s16_equal
esp32p4_s16_cmp_unaligned_template dl_esp32p4_s16_equal_n_1_unaligned, n_1, op_s16_equal

/* Greater */
.macro op_s8_greater lhs, rhs
    esp.vcmp.gt.s8 q2, \lhs, \rhs
    esp.vabs.8 q2, q2
.endm
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_greater_n_n,           n_n, op_s8_greater
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_greater_n_1,           n_1, op_s8_greater
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_greater_1_n,           1_n, op_s8_greater
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_greater_n_n_unaligned, n_n, op_s8_greater
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_greater_n_1_unaligned, n_1, op_s8_greater
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_greater_1_n_unaligned, 1_n, op_s8_greater

.macro op_s16_greater lhs, rhs
    esp.vcmp.gt.s16 q2, \lhs, \rhs
    esp.vabs.16 q2, q2
.endm
esp32p4_s16_cmp_aligned_template   dl_esp32p4_s16_greater_n_n,           n_n, op_s16_greater
esp32p4_s16_cmp_aligned_template   dl_esp32p4_s16_greater_n_1,           n_1, op_s16_greater
esp32p4_s16_cmp_aligned_template   dl_esp32p4_s16_greater_1_n,           1_n, op_s16_greater
esp32p4_s16_cmp_unaligned_template dl_esp32p4_s16_greater_n_n_unaligned, n_n, op_s16_greater
esp32p4_s16_cmp_unaligned_template dl_esp32p4_s16_greater_n_1_unaligned, n_1, op_s16_greater
esp32p4_s16_cmp_unaligned_template dl_esp32p4_s16_greater_1_n_unaligned, 1_n, op_s16_greater

/* GreaterOrEqual */
.macro op_s8_greaterorequal lhs, rhs
    esp.vcmp.lt.s8 q2, \lhs, \rhs
    esp.notq q2, q2
    esp.vabs.8 q2, q2
.endm
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_greaterorequal_n_n,           n_n, op_s8_greaterorequal
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_greaterorequal_n_1,           n_1, op_s8_greaterorequal
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_greaterorequal_1_n,           1_n, op_s8_greaterorequal
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_greaterorequal_n_n_unaligned, n_n, op_s8_greaterorequal
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_greaterorequal_n_1_unaligned, n_1, op_s8_greaterorequal
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_greaterorequal_1_n_unaligned, 1_n, op_s8_greaterorequal

.macro op_s16_greaterorequal lhs, rhs
    esp.vcmp.lt.s16 q2, \lhs, \rhs
    esp.notq q2, q2
    esp.vabs.16 q2, q2
.endm
esp32p4_s16_cmp_aligned_template   dl_esp32p4_s16_greaterorequal_n_n,           n_n, op_s16_greaterorequal
esp32p4_s16_cmp_aligned_template   dl_esp32p4_s16_greaterorequal_n_1,           n_1, op_s16_greaterorequal
esp32p4_s16_cmp_aligned_template   dl_esp32p4_s16_greaterorequal_1_n,           1_n, op_s16_greaterorequal
esp32p4_s16_cmp_unaligned_template dl_esp32p4_s16_greaterorequal_n_n_unaligned, n_n, op_s16_greaterorequal
esp32p4_s16_cmp_unaligned_template dl_esp32p4_s16_greaterorequal_n_1_unaligned, n_1, op_s16_greaterorequal
esp32p4_s16_cmp_unaligned_template dl_esp32p4_s16_greaterorequal_1_n_unaligned, 1_n, op_s16_greaterorequal

/* And (1-byte DATA_TYPE_BOOL) */
.macro op_bool_and lhs, rhs
    esp.andq q2, \lhs, \rhs
.endm
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_bool_and_n_n,           n_n, op_bool_and
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_bool_and_n_1,           n_1, op_bool_and
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_bool_and_n_n_unaligned, n_n, op_bool_and
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_bool_and_n_1_unaligned, n_1, op_bool_and

/* Or (1-byte DATA_TYPE_BOOL) */
.macro op_bool_or lhs, rhs
    esp.orq q2, \lhs, \rhs
.endm
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_bool_or_n_n,           n_n, op_bool_or
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_bool_or_n_1,           n_1, op_bool_or
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_bool_or_n_n_unaligned, n_n, op_bool_or
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_bool_or_n_1_unaligned, n_1, op_bool_or

/* Xor (1-byte DATA_TYPE_BOOL) */
.macro op_bool_xor lhs, rhs
    esp.xorq q2, \lhs, \rhs
.endm
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_bool_xor_n_n,           n_n, op_bool_xor
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_bool_xor_n_1,           n_1, op_bool_xor
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_bool_xor_n_n_unaligned, n_n, op_bool_xor
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_bool_xor_n_1_unaligned, n_1, op_bool_xor

/* Min */
.macro op_s8_min lhs, rhs
    esp.vmin.s8 q2, \lhs, \rhs
.endm
.macro op_s8_min_ld next_q, ptr, lhs, rhs
    esp.vmin.s8.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_min_n_n,           n_n, op_s8_min, 0, op_s8_min_ld
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_min_n_1,           n_1, op_s8_min, 0, op_s8_min_ld
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_min_n_n_unaligned, n_n, op_s8_min
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_min_n_1_unaligned, n_1, op_s8_min

.macro op_s16_min lhs, rhs
    esp.vmin.s16 q2, \lhs, \rhs
.endm
.macro op_s16_min_ld next_q, ptr, lhs, rhs
    esp.vmin.s16.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
esp32p4_s16_elemwise_aligned_template   dl_esp32p4_s16_min_n_n,           n_n, op_s16_min, 0, op_s16_min_ld
esp32p4_s16_elemwise_aligned_template   dl_esp32p4_s16_min_n_1,           n_1, op_s16_min, 0, op_s16_min_ld
esp32p4_s16_elemwise_unaligned_template dl_esp32p4_s16_min_n_n_unaligned, n_n, op_s16_min
esp32p4_s16_elemwise_unaligned_template dl_esp32p4_s16_min_n_1_unaligned, n_1, op_s16_min

/* Max */
.macro op_s8_max lhs, rhs
    esp.vmax.s8 q2, \lhs, \rhs
.endm
.macro op_s8_max_ld next_q, ptr, lhs, rhs
    esp.vmax.s8.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_max_n_n,           n_n, op_s8_max, 0, op_s8_max_ld
esp32p4_s8_elemwise_aligned_template   dl_esp32p4_s8_max_n_1,           n_1, op_s8_max, 0, op_s8_max_ld
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_max_n_n_unaligned, n_n, op_s8_max
esp32p4_s8_elemwise_unaligned_template dl_esp32p4_s8_max_n_1_unaligned, n_1, op_s8_max

.macro op_s16_max lhs, rhs
    esp.vmax.s16 q2, \lhs, \rhs
.endm
.macro op_s16_max_ld next_q, ptr, lhs, rhs
    esp.vmax.s16.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
esp32p4_s16_elemwise_aligned_template   dl_esp32p4_s16_max_n_n,           n_n, op_s16_max, 0, op_s16_max_ld
esp32p4_s16_elemwise_aligned_template   dl_esp32p4_s16_max_n_1,           n_1, op_s16_max, 0, op_s16_max_ld
esp32p4_s16_elemwise_unaligned_template dl_esp32p4_s16_max_n_n_unaligned, n_n, op_s16_max
esp32p4_s16_elemwise_unaligned_template dl_esp32p4_s16_max_n_1_unaligned, n_1, op_s16_max
