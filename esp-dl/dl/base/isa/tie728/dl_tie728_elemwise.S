/*
 * Self-contained PIE V1 (TIE728) SIMD Elementwise binary kernels for ESP32-S3.
 * Signature: void dl_tie728_<dtype>_<op>_<bcast>[_unaligned](void *args)
 */

.macro tie728_elemwise_s8_round_result output_v mac_shift tmp tmp_q1
    blti  \mac_shift, 1, 500f
    movi  \tmp, 257
    ee.movi.32.q  \output_v, \tmp, 0
    ee.movi.32.q  \output_v, \tmp, 1
    ee.movi.32.q  \output_v, \tmp, 2
    ee.movi.32.q  \output_v, \tmp, 3
    movi.n  \tmp, 16
    wsr.sar  \tmp
    ee.vsl.32  \tmp_q1, \output_v
    ee.orq  \tmp_q1, \tmp_q1, \output_v
    addi  \tmp, \mac_shift, -1
    ee.srcmb.s8.qacc  \output_v, \tmp, 0
    movi.n  \tmp, 1
    ee.movi.32.q  \output_v, \tmp, 0
    ee.vsmulas.s8.qacc  \tmp_q1, \output_v, 0
    ee.srcmb.s8.qacc  \output_v, \tmp, 0
    j  501f
500:
    bltz  \mac_shift, 502f
    ee.srcmb.s8.qacc  \output_v, \mac_shift, 0
    j  501f
502:
    movi.n  \tmp, 0
    ee.srcmb.s8.qacc  \output_v, \tmp, 0
    ee.zero.qacc
    ee.vsmulas.s8.qacc  \output_v, q4, 0
    ee.srcmb.s8.qacc  \output_v, \tmp, 0
    movi  \tmp, -6
    bge   \mac_shift, \tmp, 501f
    ee.vadds.s8  \output_v, \output_v, \output_v
501:
.endm

.macro tie728_elemwise_s16_round_result output_v mac_shift tmp tmp_q1
    blti  \mac_shift, 1, 500f
    movi  \tmp, 1
    ee.movi.32.q  \output_v, \tmp, 0
    ee.movi.32.q  \output_v, \tmp, 1
    ee.movi.32.q  \output_v, \tmp, 2
    ee.movi.32.q  \output_v, \tmp, 3
    movi.n  \tmp, 16
    wsr.sar  \tmp
    ee.vsl.32  \tmp_q1, \output_v
    ee.orq  \tmp_q1, \tmp_q1, \output_v
    addi  \tmp, \mac_shift, -1
    ee.srcmb.s16.qacc  \output_v, \tmp, 0
    movi.n  \tmp, 1
    ee.movi.32.q  \output_v, \tmp, 0
    ee.vsmulas.s16.qacc  \tmp_q1, \output_v, 0
    ee.srcmb.s16.qacc  \output_v, \tmp, 0
    j  501f
500:
    bltz  \mac_shift, 502f
    ee.srcmb.s16.qacc  \output_v, \mac_shift, 0
    j  501f
502:
    movi.n  \tmp, 0
    ee.srcmb.s16.qacc  \output_v, \tmp, 0
    ee.zero.qacc
    ee.vsmulas.s16.qacc  \output_v, q4, 0
    ee.srcmb.s16.qacc  \output_v, \tmp, 0
    movi  \tmp, -14
    bge   \mac_shift, \tmp, 501f
    ee.vadds.s16  \output_v, \output_v, \output_v
501:
.endm

/* Load mul_shift into a11 and clamp positive shifts to max_pos (16 for s8, 32 for s16)
 * so EE.SRCMB (tmp = mul_shift - 1 <= 15/31) never wraps. When mul_shift < 0, precompute
 * M = 2^min(-mul_shift, k_max) into q4[0] (k_max=6 for is_mul=1 [s8], k_max=14 for
 * is_mul=2 [s16]); unsigned bltu also guards INT32_MIN (neg -> 0x80000000).
 * Clobbers: a7, a12, SAR (all dead at loop_init). */
.macro tie728_mul_init is_mul
    l32i  a11, a5, 24
    .if \is_mul == 1
    movi  a7, 16
    .else
    movi  a7, 32
    .endif
    min   a11, a11, a7
    bgez  a11, .Lmul_pos\@
    neg   a12, a11
    .if \is_mul == 1
    movi  a7, 6
    .else
    movi  a7, 14
    .endif
    bltu  a12, a7, .Lmul_clamped\@
    mov.n a12, a7
.Lmul_clamped\@:
    ssl   a12
    movi.n a7, 1
    sll   a7, a7
    ee.movi.32.q q4, a7, 0
.Lmul_pos\@:
.endm

############################################################################################################################################################
# 1. tie728_s8 & s16 loop init/step macros
############################################################################################################################################################
.macro tie728_elemwise_aligned_loop_init is_cmp=0, is_mul=0
    entry sp, 64
    mov.n a5, a2
    l32i  a13, a5, 16
    beqz  a13, .Lret_early\@
    l32i  a2,  a5, 0
    l32i  a14, a5, 4
    l32i  a15, a5, 8
    l32i  a8,  a5, 28
    l32i  a9,  a5, 36
    l32i  a10, a5, 40
    .if \is_cmp
    ee.zero.q q4
    .endif
    .if \is_mul
    tie728_mul_init \is_mul
    .endif
    l32i  a6,  a5, 44
    beqz  a6,  .Linit_done\@
    movi.n a7, 0
    s32i  a7, sp, 0
    s32i  a7, sp, 4
    s32i  a7, sp, 8
    s32i  a7, sp, 12
    s32i  a7, sp, 16
    s32i  a7, sp, 20
    s32i  a7, sp, 24
    s32i  a7, sp, 28
    j     .Linit_done\@
.Lret_early\@:
    retw.n
.Linit_done\@:
.endm

.macro tie728_elemwise_aligned_loop_step row_loop_label
    addi  a8, a8, -1
    beqz  a8, .Lrows_done\@
    add.n a14, a14, a9
    add.n a15, a15, a10
    j     \row_loop_label
.Lrows_done\@:
    l32i  a6, a5, 44
    beqz  a6, .Lall_done\@
    movi.n a7, 0
.Lodo_d_loop\@:
    slli  a3, a7, 2
    add.n a4, sp, a3
    l32i  a12, a4, 0
    add.n a3, a5, a3
    l32i  a8, a3, 48
    addi  a12, a12, 1
    blt   a12, a8, .Lodo_adv\@
    movi.n a12, 0
    s32i  a12, a4, 0
    l32i  a12, a3, 144
    l32i  a8,  a3, 176
    sub   a14, a14, a12
    sub   a15, a15, a8
    addi  a7, a7, 1
    blt   a7, a6, .Lodo_d_loop\@
.Lall_done\@:
    retw.n
.Lodo_adv\@:
    s32i  a12, a4, 0
    l32i  a7, a3, 80
    l32i  a12, a3, 112
    l32i  a8, a5, 28
    add.n a14, a14, a7
    add.n a15, a15, a12
    j     \row_loop_label
.endm

.macro tie728_elemwise_loop_init is_cmp=0, is_mul=0
    entry sp, 64
    s32i  a0, sp, 32
    mov.n a5, a2
    l32i  a13, a5, 0
    l32i  a14, a5, 4
    l32i  a15, a5, 8
    l32i  a8,  a5, 28
    .if \is_cmp
    ee.zero.q q4
    .endif
    .if \is_mul
    tie728_mul_init \is_mul
    .endif
    l32i  a6,  a5, 44
    beqz  a6,  .Linit_done\@
    movi.n a7, 0
    s32i  a7, sp, 0
    s32i  a7, sp, 4
    s32i  a7, sp, 8
    s32i  a7, sp, 12
    s32i  a7, sp, 16
    s32i  a7, sp, 20
    s32i  a7, sp, 24
    s32i  a7, sp, 28
.Linit_done\@:
.endm

.macro tie728_elemwise_loop_step row_loop_label
    addi  a8, a8, -1
    beqz  a8, .Lrows_done\@
    l32i  a6, a5, 32
    l32i  a7, a5, 36
    l32i  a9, a5, 40
    add.n a13, a13, a6
    add.n a14, a14, a7
    add.n a15, a15, a9
    j     \row_loop_label
.Lrows_done\@:
    l32i  a6, a5, 44
    beqz  a6, .Lall_done\@
    movi.n a7, 0
.Lodo_d_loop\@:
    slli  a9, a7, 2
    add.n a10, sp, a9
    l32i  a12, a10, 0
    add.n a9, a5, a9
    l32i  a8, a9, 48
    addi  a12, a12, 1
    blt   a12, a8, .Lodo_adv\@
    movi.n a12, 0
    s32i  a12, a10, 0
    l32i  a12, a9, 144
    l32i  a8,  a9, 176
    sub   a14, a14, a12
    sub   a15, a15, a8
    addi  a7, a7, 1
    blt   a7, a6, .Lodo_d_loop\@
.Lall_done\@:
    l32i  a0, sp, 32
    retw.n
.Lodo_adv\@:
    s32i  a12, a10, 0
    l32i  a6, a5, 32
    l32i  a7, a9, 80
    l32i  a12, a9, 112
    l32i  a8, a5, 28
    add.n a13, a13, a6
    add.n a14, a14, a7
    add.n a15, a15, a12
    j     \row_loop_label
.endm

############################################################################################################################################################
# 2. tie728_s8_elemwise templates
############################################################################################################################################################
.macro tie728_s8_elemwise_aligned_template fn_name, bcast, op_macro, is_cmp=0, is_mul=0, op_ld_macro=none
    .section .text.\fn_name, "ax", @progbits
    .align 4
    .global \fn_name
    .type   \fn_name, @function
\fn_name:
    tie728_elemwise_aligned_loop_init \is_cmp, \is_mul
.Lrow_loop\@:
    mov.n a3, a14
    mov.n a4, a15
    mov.n a6, a13
    .ifc \op_ld_macro, none
        .ifc \bcast, n_1
        ee.vldbc.8.ip q3, a4, 0
        .endif
        .ifc \bcast, 1_n
        ee.vldbc.8.ip q3, a3, 0
        .endif
        .if \is_mul
.Llp\@:
        .else
        loopgtz a6, .Llp_end\@
        .endif
            .ifc \bcast, n_n
            ee.vld.128.ip q0, a3, 16
            ee.vld.128.ip q5, a4, 16
            \op_macro q0, q5
            .endif
            .ifc \bcast, n_1
            ee.vld.128.ip q0, a3, 16
            \op_macro q0, q3
            .endif
            .ifc \bcast, 1_n
            ee.vld.128.ip q0, a4, 16
            \op_macro q3, q0
            .endif
            ee.vst.128.ip q2, a2, 16
        .if \is_mul
        addi a6, a6, -1
        bnez a6, .Llp\@
        .endif
    .else
        .ifc \bcast, n_n
            .if \is_mul
            ee.vld.128.ip q0, a3, 16
            addi a7, a6, -1
            beqz a7, .Lnn_last\@
.Llp\@:
                ee.vld.128.ip q5, a4, 16
                \op_ld_macro q0, a3, q0, q5
                ee.vst.128.ip q2, a2, 16
                addi a7, a7, -1
                bnez a7, .Llp\@
.Lnn_last\@:
            ee.vld.128.ip q5, a4, 16
            \op_macro q0, q5
            ee.vst.128.ip q2, a2, 16
            .else
            ee.vld.128.ip q0, a3, 16
            ee.vld.128.ip q5, a4, 16
            addi a7, a6, -1
            srli a7, a7, 1
            loopgtz a7, .Lnn_tail\@
                \op_ld_macro q1, a3, q0, q5
                ee.vld.128.ip q6, a4, 16
                ee.vst.128.ip q2, a2, 16
                \op_ld_macro q0, a3, q1, q6
                ee.vld.128.ip q5, a4, 16
                ee.vst.128.ip q2, a2, 16
.Lnn_tail\@:
            bbsi a6, 0, .Lnn_last\@
            \op_ld_macro q0, a3, q0, q5
            ee.vld.128.ip q5, a4, 16
            ee.vst.128.ip q2, a2, 16
.Lnn_last\@:
            \op_macro q0, q5
            ee.vst.128.ip q2, a2, 16
            .endif
        .endif
        .ifc \bcast, n_1
            ee.vldbc.8.ip q3, a4, 0
            ee.vld.128.ip q0, a3, 16
            addi a7, a6, -1
            .if \is_mul
            beqz a7, .Ln1_last\@
.Llp\@:
                \op_ld_macro q0, a3, q0, q3
                ee.vst.128.ip q2, a2, 16
                addi a7, a7, -1
                bnez a7, .Llp\@
            .else
            loopgtz a7, .Ln1_last\@
                \op_ld_macro q0, a3, q0, q3
                ee.vst.128.ip q2, a2, 16
            .endif
.Ln1_last\@:
            \op_macro q0, q3
            ee.vst.128.ip q2, a2, 16
        .endif
        .ifc \bcast, 1_n
            ee.vldbc.8.ip q3, a3, 0
            ee.vld.128.ip q0, a4, 16
            addi a7, a6, -1
            loopgtz a7, .L1n_last\@
                \op_ld_macro q0, a4, q3, q0
                ee.vst.128.ip q2, a2, 16
.L1n_last\@:
            \op_macro q3, q0
            ee.vst.128.ip q2, a2, 16
        .endif
    .endif
.Llp_end\@:
    tie728_elemwise_aligned_loop_step .Lrow_loop\@
.endm

############################################################################################################################################################
# Shared safe tail-load macro & zero-RMW exact byte-store helpers for unaligned kernels
############################################################################################################################################################
    .section .text.dl_tie728_elemwise_store, "ax", @progbits
    .align 4
dl_tie728_elemwise_store_aligned_tail:
    # a2: 8B/16B-aligned dst ptr, a7: count in [1..16], q7[0..count-1]: data, a0: return addr
    # Uses static lane extraction (0 SAR_BYTE / ee.src.q shifts).
    # Clobbers: a2 (advanced by count), a12 (preserves a6, a7, a9, q7)
    bbsi  a7, 4, .Ls3_st_al_16
    bbci  a7, 3, .Ls3_st_ex_0_7
    ee.vst.l.64.ip q7, a2, 8
    bbci  a7, 2, .Ls3_st_ex_tail_w2
    ee.movi.32.a q7, a12, 2
    s32i  a12, a2, 0
    addi  a2, a2, 4
    ee.movi.32.a q7, a12, 3
    j     .Ls3_st_ex_tail_sub4
.Ls3_st_al_16:
    ee.vst.128.ip q7, a2, 16
    ret.n

    .align 4
dl_tie728_elemwise_store_exact:
    # a2: arbitrary byte-aligned dst ptr, a7: count in [1..16], q7[0..count-1]: data, a0: return addr
    # Uses ESP32-S3 hardware unaligned s32i/s16i (XCHAL_UNALIGNED_STORE_HW = 1) and static lane extraction.
    # Clobbers: a2 (advanced by count), a12 (preserves a6, a7, a9, q7)
    bbsi  a7, 4, .Ls3_st_ex_16
    bbci  a7, 3, .Ls3_st_ex_0_7
    ee.movi.32.a q7, a12, 0
    s32i  a12, a2, 0
    ee.movi.32.a q7, a12, 1
    s32i  a12, a2, 4
    addi  a2, a2, 8
    bbci  a7, 2, .Ls3_st_ex_tail_w2
    ee.movi.32.a q7, a12, 2
    s32i  a12, a2, 0
    addi  a2, a2, 4
    ee.movi.32.a q7, a12, 3
    j     .Ls3_st_ex_tail_sub4
.Ls3_st_ex_16:
    ee.movi.32.a q7, a12, 0
    s32i  a12, a2, 0
    ee.movi.32.a q7, a12, 1
    s32i  a12, a2, 4
    ee.movi.32.a q7, a12, 2
    s32i  a12, a2, 8
    ee.movi.32.a q7, a12, 3
    s32i  a12, a2, 12
    addi  a2, a2, 16
    ret.n
.Ls3_st_ex_tail_w2:
    ee.movi.32.a q7, a12, 2
    j     .Ls3_st_ex_tail_sub4
.Ls3_st_ex_0_7:
    bbci  a7, 2, .Ls3_st_ex_tail_w0
    ee.movi.32.a q7, a12, 0
    s32i  a12, a2, 0
    addi  a2, a2, 4
    ee.movi.32.a q7, a12, 1
.Ls3_st_ex_tail_sub4:
    bbci  a7, 1, .Ls3_st_ex_b1
    s16i  a12, a2, 0
    addi  a2, a2, 2
    extui a12, a12, 16, 8
.Ls3_st_ex_b1:
    bbci  a7, 0, .Ls3_st_ex_ret
    s8i   a12, a2, 0
    addi  a2, a2, 1
.Ls3_st_ex_ret:
    ret.n
.Ls3_st_ex_tail_w0:
    ee.movi.32.a q7, a12, 0
    bbci  a7, 1, .Ls3_st_ex_b1
    s16i  a12, a2, 0
    addi  a2, a2, 2
    extui a12, a12, 16, 8
    bbci  a7, 0, .Ls3_st_ex_ret
    s8i   a12, a2, 0
    addi  a2, a2, 1
    ret.n

/* Caller a0 is saved once in tie728_elemwise_loop_init and restored once before retw.n. */
.macro tie728_call_store helper
    call0 \helper
.endm

/* Safe 128-bit unaligned tail load: skips reading the next 16B block when (ptr & 15) + rem <= 16.
 * Explicitly restores SAR_BYTE = (ptr & 15) on the skip path.
 * Clobbers: \tmp1, \tmp2, q1, SAR_BYTE (preserves a7, a9). */
.macro tie728_safe_tail_load dst_q, prev_q, ptr, rem, tmp1, tmp2
    extui \tmp1, \ptr, 0, 4
    add   \tmp2, \tmp1, \rem
    addi  \tmp2, \tmp2, -17
    bgez  \tmp2, .Lcross\@
    wur.sar_byte \tmp1
    ee.src.q \dst_q, \prev_q, \prev_q
    j     .Ltail_ld_done\@
.Lcross\@:
    ee.ld.128.usar.xp q1, \ptr, \rem
    ee.src.q \dst_q, \prev_q, q1
.Ltail_ld_done\@:
.endm

/* Precomputed-limit variant: \lim = 17 - \rem. Avoids repeating add+addi across 2 inputs. */
.macro tie728_safe_tail_load_lim dst_q, prev_q, ptr, rem, lim, tmp1
    extui \tmp1, \ptr, 0, 4
    bge   \tmp1, \lim, .Lcross\@
    wur.sar_byte \tmp1
    ee.src.q \dst_q, \prev_q, \prev_q
    j     .Ltail_ld_done\@
.Lcross\@:
    ee.ld.128.usar.xp q1, \ptr, \rem
    ee.src.q \dst_q, \prev_q, q1
.Ltail_ld_done\@:
.endm

.macro tie728_unaligned_compute_vec bcast, op_macro
    .ifc \bcast, n_n
    ee.ld.128.usar.ip q1, a3, 16
    ee.src.q.qup q2, q0, q1
    ee.ld.128.usar.ip q1, a4, 16
    ee.src.q.qup q5, q3, q1
    \op_macro q2, q5
    .endif
    .ifc \bcast, n_1
    ee.ld.128.usar.ip q1, a3, 16
    ee.src.q.qup q2, q0, q1
    \op_macro q2, q5
    .endif
    .ifc \bcast, 1_n
    ee.ld.128.usar.ip q1, a4, 16
    ee.src.q.qup q2, q0, q1
    \op_macro q5, q2
    .endif
.endm

.macro tie728_unaligned_compute_tail bcast, op_macro
    .ifc \bcast, n_n
    movi  a6, 17
    sub   a6, a6, a10
    tie728_safe_tail_load_lim q2, q0, a3, a10, a6, a12
    tie728_safe_tail_load_lim q5, q3, a4, a10, a6, a12
    \op_macro q2, q5
    .endif
    .ifc \bcast, n_1
    tie728_safe_tail_load q2, q0, a3, a10, a12, a6
    \op_macro q2, q5
    .endif
    .ifc \bcast, 1_n
    tie728_safe_tail_load q2, q0, a4, a10, a12, a6
    \op_macro q5, q2
    .endif
.endm

.macro tie728_s8_elemwise_unaligned_template fn_name, bcast, op_macro, is_cmp=0, is_mul=0
    .section .text.\fn_name, "ax", @progbits
    .align 4
    .global \fn_name
    .type   \fn_name, @function
\fn_name:
    tie728_elemwise_loop_init \is_cmp, \is_mul
.Lrow_loop\@:
    mov.n a2, a13
    mov.n a3, a14
    mov.n a4, a15
    l32i a6, a5, 16
    l32i a10, a5, 20
    bnez a10, .Lrem_ok\@
    beqz a6, .Ldone\@
    addi a6, a6, -1
    movi a10, 16
.Lrem_ok\@:
    .ifc \bcast, n_n
    ee.ld.128.usar.ip q0, a3, 16
    ee.ld.128.usar.ip q3, a4, 16
    .endif
    .ifc \bcast, n_1
    ee.vldbc.8.ip q5, a4, 0
    ee.ld.128.usar.ip q0, a3, 16
    .endif
    .ifc \bcast, 1_n
    ee.vldbc.8.ip q5, a3, 0
    ee.ld.128.usar.ip q0, a4, 16
    .endif
    extui a7, a2, 0, 4
    bnez a7, .Lunal\@
    .if \is_mul
    beqz a6, .Lal_lp_end\@
.Lal_lp\@:
    .else
    loopgtz a6, .Lal_lp_end\@
    .endif
        tie728_unaligned_compute_vec \bcast, \op_macro
        ee.vst.128.ip q2, a2, 16
    .if \is_mul
    addi a6, a6, -1
    bnez a6, .Lal_lp\@
    .endif
.Lal_lp_end\@:
    tie728_unaligned_compute_tail \bcast, \op_macro
    mv.qr q7, q2
    mov.n a7, a10
    tie728_call_store dl_tie728_elemwise_store_aligned_tail
    j    .Ldone\@
.Lunal\@:
    beqz a6, .Lunal_short\@
    bnei a6, 1, .Lunal_multi\@
    tie728_unaligned_compute_vec \bcast, \op_macro
    ee.movi.32.a q2, a12, 0
    s32i a12, a2, 0
    ee.movi.32.a q2, a12, 1
    s32i a12, a2, 4
    ee.movi.32.a q2, a12, 2
    s32i a12, a2, 8
    ee.movi.32.a q2, a12, 3
    s32i a12, a2, 12
    addi a2, a2, 16
.Lunal_short\@:
    tie728_unaligned_compute_tail \bcast, \op_macro
    mv.qr q7, q2
    mov.n a7, a10
    tie728_call_store dl_tie728_elemwise_store_exact
    j    .Ldone\@
.Lunal_multi\@:
    tie728_unaligned_compute_vec \bcast, \op_macro
    mv.qr q6, q2
    mv.qr q7, q2
    neg  a7, a7
    addi a7, a7, 16
    tie728_call_store dl_tie728_elemwise_store_exact
    extui a7, a13, 0, 4
    neg  a9, a7
    addi a9, a9, 16
    addi a6, a6, -1
    .if \is_mul
    beqz a6, .Lunal_lp_end\@
.Lunal_lp\@:
    .else
    loopgtz a6, .Lunal_lp_end\@
    .endif
        tie728_unaligned_compute_vec \bcast, \op_macro
        wur.sar_byte a9
        ee.src.q.qup q7, q6, q2
        ee.vst.128.ip q7, a2, 16
    .if \is_mul
    addi a6, a6, -1
    bnez a6, .Lunal_lp\@
    .endif
.Lunal_lp_end\@:
    tie728_unaligned_compute_tail \bcast, \op_macro
    add  a7, a7, a10
    bbci a7, 4, .Lsub16\@
    wur.sar_byte a9
    ee.src.q.qup q7, q6, q2
    ee.vst.128.ip q7, a2, 16
    extui a7, a7, 0, 4
    beqz a7, .Ldone\@
    wur.sar_byte a9
    ee.src.q q7, q6, q6
    tie728_call_store dl_tie728_elemwise_store_aligned_tail
    j    .Ldone\@
.Lsub16\@:
    wur.sar_byte a9
    ee.src.q q7, q6, q2
    tie728_call_store dl_tie728_elemwise_store_aligned_tail
.Ldone\@:
    tie728_elemwise_loop_step .Lrow_loop\@
.endm

############################################################################################################################################################
# 3. tie728_s16_elemwise templates
############################################################################################################################################################
.macro tie728_s16_elemwise_aligned_template fn_name, bcast, op_macro, is_mul=0, op_ld_macro=none
    .section .text.\fn_name, "ax", @progbits
    .align 4
    .global \fn_name
    .type   \fn_name, @function
\fn_name:
    .if \is_mul
    tie728_elemwise_aligned_loop_init 0, 2
    .else
    tie728_elemwise_aligned_loop_init 0, 0
    .endif
.Lrow_loop\@:
    mov.n a3, a14
    mov.n a4, a15
    mov.n a6, a13
    .ifc \op_ld_macro, none
        .ifc \bcast, n_1
        ee.vldbc.16.ip q3, a4, 0
        .endif
        .ifc \bcast, 1_n
        ee.vldbc.16.ip q3, a3, 0
        .endif
        .if \is_mul
.Llp\@:
        .else
        loopgtz a6, .Llp_end\@
        .endif
            .ifc \bcast, n_n
            ee.vld.128.ip q0, a3, 16
            ee.vld.128.ip q5, a4, 16
            \op_macro q0, q5
            .endif
            .ifc \bcast, n_1
            ee.vld.128.ip q0, a3, 16
            \op_macro q0, q3
            .endif
            .ifc \bcast, 1_n
            ee.vld.128.ip q0, a4, 16
            \op_macro q3, q0
            .endif
            ee.vst.128.ip q2, a2, 16
        .if \is_mul
        addi a6, a6, -1
        bnez a6, .Llp\@
        .endif
    .else
        .ifc \bcast, n_n
            .if \is_mul
            ee.vld.128.ip q0, a3, 16
            addi a7, a6, -1
            beqz a7, .Lnn_last\@
.Llp\@:
                ee.vld.128.ip q5, a4, 16
                \op_ld_macro q0, a3, q0, q5
                ee.vst.128.ip q2, a2, 16
                addi a7, a7, -1
                bnez a7, .Llp\@
.Lnn_last\@:
            ee.vld.128.ip q5, a4, 16
            \op_macro q0, q5
            ee.vst.128.ip q2, a2, 16
            .else
            ee.vld.128.ip q0, a3, 16
            ee.vld.128.ip q5, a4, 16
            addi a7, a6, -1
            srli a7, a7, 1
            loopgtz a7, .Lnn_tail\@
                \op_ld_macro q1, a3, q0, q5
                ee.vld.128.ip q6, a4, 16
                ee.vst.128.ip q2, a2, 16
                \op_ld_macro q0, a3, q1, q6
                ee.vld.128.ip q5, a4, 16
                ee.vst.128.ip q2, a2, 16
.Lnn_tail\@:
            bbsi a6, 0, .Lnn_last\@
            \op_ld_macro q0, a3, q0, q5
            ee.vld.128.ip q5, a4, 16
            ee.vst.128.ip q2, a2, 16
.Lnn_last\@:
            \op_macro q0, q5
            ee.vst.128.ip q2, a2, 16
            .endif
        .endif
        .ifc \bcast, n_1
            ee.vldbc.16.ip q3, a4, 0
            ee.vld.128.ip q0, a3, 16
            addi a7, a6, -1
            .if \is_mul
            beqz a7, .Ln1_last\@
.Llp\@:
                \op_ld_macro q0, a3, q0, q3
                ee.vst.128.ip q2, a2, 16
                addi a7, a7, -1
                bnez a7, .Llp\@
            .else
            loopgtz a7, .Ln1_last\@
                \op_ld_macro q0, a3, q0, q3
                ee.vst.128.ip q2, a2, 16
            .endif
.Ln1_last\@:
            \op_macro q0, q3
            ee.vst.128.ip q2, a2, 16
        .endif
        .ifc \bcast, 1_n
            ee.vldbc.16.ip q3, a3, 0
            ee.vld.128.ip q0, a4, 16
            addi a7, a6, -1
            loopgtz a7, .L1n_last\@
                \op_ld_macro q0, a4, q3, q0
                ee.vst.128.ip q2, a2, 16
.L1n_last\@:
            \op_macro q3, q0
            ee.vst.128.ip q2, a2, 16
        .endif
    .endif
.Llp_end\@:
    tie728_elemwise_aligned_loop_step .Lrow_loop\@
.endm

.macro tie728_s16_elemwise_unaligned_template fn_name, bcast, op_macro, is_mul=0
    .section .text.\fn_name, "ax", @progbits
    .align 4
    .global \fn_name
    .type   \fn_name, @function
\fn_name:
    .if \is_mul
    tie728_elemwise_loop_init 0, 2
    .else
    tie728_elemwise_loop_init 0, 0
    .endif
.Lrow_loop\@:
    mov.n a2, a13
    mov.n a3, a14
    mov.n a4, a15
    l32i a6, a5, 16
    l32i a10, a5, 20
    bnez a10, .Lrem_ok\@
    beqz a6, .Ldone\@
    addi a6, a6, -1
    movi a10, 16
.Lrem_ok\@:
    .ifc \bcast, n_n
    ee.ld.128.usar.ip q0, a3, 16
    ee.ld.128.usar.ip q3, a4, 16
    .endif
    .ifc \bcast, n_1
    ee.vldbc.16.ip q5, a4, 0
    ee.ld.128.usar.ip q0, a3, 16
    .endif
    .ifc \bcast, 1_n
    ee.vldbc.16.ip q5, a3, 0
    ee.ld.128.usar.ip q0, a4, 16
    .endif
    extui a7, a2, 0, 4
    bnez a7, .Lunal\@
    .if \is_mul
    beqz a6, .Lal_lp_end\@
.Lal_lp\@:
    .else
    loopgtz a6, .Lal_lp_end\@
    .endif
        tie728_unaligned_compute_vec \bcast, \op_macro
        ee.vst.128.ip q2, a2, 16
    .if \is_mul
    addi a6, a6, -1
    bnez a6, .Lal_lp\@
    .endif
.Lal_lp_end\@:
    tie728_unaligned_compute_tail \bcast, \op_macro
    mv.qr q7, q2
    mov.n a7, a10
    tie728_call_store dl_tie728_elemwise_store_aligned_tail
    j    .Ldone\@
.Lunal\@:
    beqz a6, .Lunal_short\@
    bnei a6, 1, .Lunal_multi\@
    tie728_unaligned_compute_vec \bcast, \op_macro
    ee.movi.32.a q2, a12, 0
    s32i a12, a2, 0
    ee.movi.32.a q2, a12, 1
    s32i a12, a2, 4
    ee.movi.32.a q2, a12, 2
    s32i a12, a2, 8
    ee.movi.32.a q2, a12, 3
    s32i a12, a2, 12
    addi a2, a2, 16
.Lunal_short\@:
    tie728_unaligned_compute_tail \bcast, \op_macro
    mv.qr q7, q2
    mov.n a7, a10
    tie728_call_store dl_tie728_elemwise_store_exact
    j    .Ldone\@
.Lunal_multi\@:
    tie728_unaligned_compute_vec \bcast, \op_macro
    mv.qr q6, q2
    mv.qr q7, q2
    neg  a7, a7
    addi a7, a7, 16
    tie728_call_store dl_tie728_elemwise_store_exact
    extui a7, a13, 0, 4
    neg  a9, a7
    addi a9, a9, 16
    addi a6, a6, -1
    .if \is_mul
    beqz a6, .Lunal_lp_end\@
.Lunal_lp\@:
    .else
    loopgtz a6, .Lunal_lp_end\@
    .endif
        tie728_unaligned_compute_vec \bcast, \op_macro
        wur.sar_byte a9
        ee.src.q.qup q7, q6, q2
        ee.vst.128.ip q7, a2, 16
    .if \is_mul
    addi a6, a6, -1
    bnez a6, .Lunal_lp\@
    .endif
.Lunal_lp_end\@:
    tie728_unaligned_compute_tail \bcast, \op_macro
    add  a7, a7, a10
    bbci a7, 4, .Lsub16\@
    wur.sar_byte a9
    ee.src.q.qup q7, q6, q2
    ee.vst.128.ip q7, a2, 16
    extui a7, a7, 0, 4
    beqz a7, .Ldone\@
    wur.sar_byte a9
    ee.src.q q7, q6, q6
    tie728_call_store dl_tie728_elemwise_store_aligned_tail
    j    .Ldone\@
.Lsub16\@:
    wur.sar_byte a9
    ee.src.q q7, q6, q2
    tie728_call_store dl_tie728_elemwise_store_aligned_tail
.Ldone\@:
    tie728_elemwise_loop_step .Lrow_loop\@
.endm

.macro tie728_s16_cmp_aligned_template fn_name, bcast, op_macro
    .section .text.\fn_name, "ax", @progbits
    .align 4
    .global \fn_name
    .type   \fn_name, @function
\fn_name:
    tie728_elemwise_aligned_loop_init 1, 0
.Lrow_loop\@:
    mov.n a3, a14
    mov.n a4, a15
    mov.n a6, a13
    .ifc \bcast, n_1
    ee.vldbc.16.ip q3, a4, 0
    .endif
    .ifc \bcast, 1_n
    ee.vldbc.16.ip q3, a3, 0
    .endif
    loopgtz a6, .Llp_end\@
        .ifc \bcast, n_n
        ee.vld.128.ip q0, a3, 16
        ee.vld.128.ip q5, a4, 16
        \op_macro q0, q5
        .endif
        .ifc \bcast, n_1
        ee.vld.128.ip q0, a3, 16
        \op_macro q0, q3
        .endif
        .ifc \bcast, 1_n
        ee.vld.128.ip q0, a4, 16
        \op_macro q3, q0
        .endif
        ee.vunzip.8 q2, q7
        ee.vst.l.64.ip q2, a2, 8
.Llp_end\@:
    tie728_elemwise_aligned_loop_step .Lrow_loop\@
.endm

.macro tie728_s16_cmp_unaligned_template fn_name, bcast, op_macro
    .section .text.\fn_name, "ax", @progbits
    .align 4
    .global \fn_name
    .type   \fn_name, @function
\fn_name:
    tie728_elemwise_loop_init 1, 0
.Lrow_loop\@:
    mov.n a2, a13
    mov.n a3, a14
    mov.n a4, a15
    l32i a6, a5, 16
    l32i a10, a5, 20
    bnez a10, .Lrem_ok\@
    beqz a6, .Ldone\@
    addi a6, a6, -1
    movi a10, 16
.Lrem_ok\@:
    .ifc \bcast, n_n
    ee.ld.128.usar.ip q0, a3, 16
    ee.ld.128.usar.ip q3, a4, 16
    .endif
    .ifc \bcast, n_1
    ee.vldbc.16.ip q5, a4, 0
    ee.ld.128.usar.ip q0, a3, 16
    .endif
    .ifc \bcast, 1_n
    ee.vldbc.16.ip q5, a3, 0
    ee.ld.128.usar.ip q0, a4, 16
    .endif
    extui a7, a2, 0, 3
    bnez a7, .Lunal\@
    loopgtz a6, .Lal_lp_end\@
        tie728_unaligned_compute_vec \bcast, \op_macro
        ee.vunzip.8 q2, q7
        ee.vst.l.64.ip q2, a2, 8
.Lal_lp_end\@:
    tie728_unaligned_compute_tail \bcast, \op_macro
    ee.vunzip.8 q2, q7
    mv.qr q7, q2
    srli a7, a10, 1
    tie728_call_store dl_tie728_elemwise_store_aligned_tail
    j    .Ldone\@
.Lunal\@:
    beqz a6, .Lunal_short\@
    bnei a6, 1, .Lunal_multi\@
    tie728_unaligned_compute_vec \bcast, \op_macro
    ee.vunzip.8 q2, q7
    ee.movi.32.a q2, a12, 0
    s32i a12, a2, 0
    ee.movi.32.a q2, a12, 1
    s32i a12, a2, 4
    addi a2, a2, 8
.Lunal_short\@:
    tie728_unaligned_compute_tail \bcast, \op_macro
    ee.vunzip.8 q2, q7
    mv.qr q7, q2
    srli a7, a10, 1
    tie728_call_store dl_tie728_elemwise_store_exact
    j    .Ldone\@
.Lunal_multi\@:
    tie728_unaligned_compute_vec \bcast, \op_macro
    mv.qr q7, q2
    ee.vunzip.8 q2, q7
    mv.qr q6, q2
    mv.qr q7, q2
    neg  a7, a7
    addi a7, a7, 8
    tie728_call_store dl_tie728_elemwise_store_exact
    extui a7, a13, 0, 3
    neg  a9, a7
    addi a9, a9, 16
    addi a6, a6, -1
    loopgtz a6, .Lunal_lp_end\@
        tie728_unaligned_compute_vec \bcast, \op_macro
        mv.qr q7, q2
        ee.vunzip.8 q2, q7
        wur.sar_byte a9
        ee.src.q.qup q7, q6, q2
        ee.vst.l.64.ip q7, a2, 8
.Lunal_lp_end\@:
    tie728_unaligned_compute_tail \bcast, \op_macro
    mv.qr q7, q2
    ee.vunzip.8 q2, q7
    srli a10, a10, 1
    add  a7, a7, a10
    bbci a7, 3, .Lsub8\@
    wur.sar_byte a9
    ee.src.q.qup q7, q6, q2
    ee.vst.l.64.ip q7, a2, 8
    extui a7, a7, 0, 3
    beqz a7, .Ldone\@
    wur.sar_byte a9
    ee.src.q q7, q6, q6
    tie728_call_store dl_tie728_elemwise_store_aligned_tail
    j    .Ldone\@
.Lsub8\@:
    wur.sar_byte a9
    ee.src.q q7, q6, q2
    tie728_call_store dl_tie728_elemwise_store_aligned_tail
.Ldone\@:
    tie728_elemwise_loop_step .Lrow_loop\@
.endm

############################################################################################################################################################
# 4. INT8, INT16 & BOOL Operator Instantiations (88 Kernels)
############################################################################################################################################################

/* Add */
.macro op_s8_add lhs, rhs
    ee.vadds.s8 q2, \lhs, \rhs
.endm
.macro op_s8_add_ld next_q, ptr, lhs, rhs
    ee.vadds.s8.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
tie728_s8_elemwise_aligned_template   dl_tie728_s8_add_n_n,           n_n, op_s8_add, 0, 0, op_s8_add_ld
tie728_s8_elemwise_aligned_template   dl_tie728_s8_add_n_1,           n_1, op_s8_add, 0, 0, op_s8_add_ld
tie728_s8_elemwise_unaligned_template dl_tie728_s8_add_n_n_unaligned, n_n, op_s8_add
tie728_s8_elemwise_unaligned_template dl_tie728_s8_add_n_1_unaligned, n_1, op_s8_add

.macro op_s16_add lhs, rhs
    ee.vadds.s16 q2, \lhs, \rhs
.endm
.macro op_s16_add_ld next_q, ptr, lhs, rhs
    ee.vadds.s16.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
tie728_s16_elemwise_aligned_template   dl_tie728_s16_add_n_n,           n_n, op_s16_add, 0, op_s16_add_ld
tie728_s16_elemwise_aligned_template   dl_tie728_s16_add_n_1,           n_1, op_s16_add, 0, op_s16_add_ld
tie728_s16_elemwise_unaligned_template dl_tie728_s16_add_n_n_unaligned, n_n, op_s16_add
tie728_s16_elemwise_unaligned_template dl_tie728_s16_add_n_1_unaligned, n_1, op_s16_add

/* Sub */
.macro op_s8_sub lhs, rhs
    ee.vsubs.s8 q2, \lhs, \rhs
.endm
.macro op_s8_sub_ld next_q, ptr, lhs, rhs
    ee.vsubs.s8.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
tie728_s8_elemwise_aligned_template   dl_tie728_s8_sub_n_n,           n_n, op_s8_sub, 0, 0, op_s8_sub_ld
tie728_s8_elemwise_aligned_template   dl_tie728_s8_sub_n_1,           n_1, op_s8_sub, 0, 0, op_s8_sub_ld
tie728_s8_elemwise_aligned_template   dl_tie728_s8_sub_1_n,           1_n, op_s8_sub, 0, 0, op_s8_sub_ld
tie728_s8_elemwise_unaligned_template dl_tie728_s8_sub_n_n_unaligned, n_n, op_s8_sub
tie728_s8_elemwise_unaligned_template dl_tie728_s8_sub_n_1_unaligned, n_1, op_s8_sub
tie728_s8_elemwise_unaligned_template dl_tie728_s8_sub_1_n_unaligned, 1_n, op_s8_sub

.macro op_s16_sub lhs, rhs
    ee.vsubs.s16 q2, \lhs, \rhs
.endm
.macro op_s16_sub_ld next_q, ptr, lhs, rhs
    ee.vsubs.s16.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
tie728_s16_elemwise_aligned_template   dl_tie728_s16_sub_n_n,           n_n, op_s16_sub, 0, op_s16_sub_ld
tie728_s16_elemwise_aligned_template   dl_tie728_s16_sub_n_1,           n_1, op_s16_sub, 0, op_s16_sub_ld
tie728_s16_elemwise_aligned_template   dl_tie728_s16_sub_1_n,           1_n, op_s16_sub, 0, op_s16_sub_ld
tie728_s16_elemwise_unaligned_template dl_tie728_s16_sub_n_n_unaligned, n_n, op_s16_sub
tie728_s16_elemwise_unaligned_template dl_tie728_s16_sub_n_1_unaligned, n_1, op_s16_sub
tie728_s16_elemwise_unaligned_template dl_tie728_s16_sub_1_n_unaligned, 1_n, op_s16_sub

/* Mul */
.macro op_s8_mul lhs, rhs
    ee.zero.qacc
    ee.vmulas.s8.qacc \lhs, \rhs
    tie728_elemwise_s8_round_result q2, a11, a12, q7
.endm
.macro op_s8_mul_ld next_q, ptr, lhs, rhs
    ee.zero.qacc
    ee.vmulas.s8.qacc.ld.ip \next_q, \ptr, 16, \lhs, \rhs
    tie728_elemwise_s8_round_result q2, a11, a12, q7
.endm
tie728_s8_elemwise_aligned_template   dl_tie728_s8_mul_n_n,           n_n, op_s8_mul, 0, 1, op_s8_mul_ld
tie728_s8_elemwise_aligned_template   dl_tie728_s8_mul_n_1,           n_1, op_s8_mul, 0, 1, op_s8_mul_ld
tie728_s8_elemwise_unaligned_template dl_tie728_s8_mul_n_n_unaligned, n_n, op_s8_mul, 0, 1
tie728_s8_elemwise_unaligned_template dl_tie728_s8_mul_n_1_unaligned, n_1, op_s8_mul, 0, 1

.macro op_s16_mul lhs, rhs
    ee.zero.qacc
    ee.vmulas.s16.qacc \lhs, \rhs
    tie728_elemwise_s16_round_result q2, a11, a12, q7
.endm
.macro op_s16_mul_ld next_q, ptr, lhs, rhs
    ee.zero.qacc
    ee.vmulas.s16.qacc.ld.ip \next_q, \ptr, 16, \lhs, \rhs
    tie728_elemwise_s16_round_result q2, a11, a12, q7
.endm
tie728_s16_elemwise_aligned_template   dl_tie728_s16_mul_n_n,           n_n, op_s16_mul, 1, op_s16_mul_ld
tie728_s16_elemwise_aligned_template   dl_tie728_s16_mul_n_1,           n_1, op_s16_mul, 1, op_s16_mul_ld
tie728_s16_elemwise_unaligned_template dl_tie728_s16_mul_n_n_unaligned, n_n, op_s16_mul, 1
tie728_s16_elemwise_unaligned_template dl_tie728_s16_mul_n_1_unaligned, n_1, op_s16_mul, 1

/* Equal */
.macro op_s8_equal lhs, rhs
    ee.vcmp.eq.s8 q2, \lhs, \rhs
    ee.vsubs.s8 q2, q4, q2
.endm
tie728_s8_elemwise_aligned_template   dl_tie728_s8_equal_n_n,           n_n, op_s8_equal, 1
tie728_s8_elemwise_aligned_template   dl_tie728_s8_equal_n_1,           n_1, op_s8_equal, 1
tie728_s8_elemwise_unaligned_template dl_tie728_s8_equal_n_n_unaligned, n_n, op_s8_equal, 1
tie728_s8_elemwise_unaligned_template dl_tie728_s8_equal_n_1_unaligned, n_1, op_s8_equal, 1

.macro op_s16_equal lhs, rhs
    ee.vcmp.eq.s16 q2, \lhs, \rhs
    ee.vsubs.s16 q2, q4, q2
.endm
tie728_s16_cmp_aligned_template   dl_tie728_s16_equal_n_n,           n_n, op_s16_equal
tie728_s16_cmp_aligned_template   dl_tie728_s16_equal_n_1,           n_1, op_s16_equal
tie728_s16_cmp_unaligned_template dl_tie728_s16_equal_n_n_unaligned, n_n, op_s16_equal
tie728_s16_cmp_unaligned_template dl_tie728_s16_equal_n_1_unaligned, n_1, op_s16_equal

/* Greater */
.macro op_s8_greater lhs, rhs
    ee.vcmp.gt.s8 q2, \lhs, \rhs
    ee.vsubs.s8 q2, q4, q2
.endm
tie728_s8_elemwise_aligned_template   dl_tie728_s8_greater_n_n,           n_n, op_s8_greater, 1
tie728_s8_elemwise_aligned_template   dl_tie728_s8_greater_n_1,           n_1, op_s8_greater, 1
tie728_s8_elemwise_aligned_template   dl_tie728_s8_greater_1_n,           1_n, op_s8_greater, 1
tie728_s8_elemwise_unaligned_template dl_tie728_s8_greater_n_n_unaligned, n_n, op_s8_greater, 1
tie728_s8_elemwise_unaligned_template dl_tie728_s8_greater_n_1_unaligned, n_1, op_s8_greater, 1
tie728_s8_elemwise_unaligned_template dl_tie728_s8_greater_1_n_unaligned, 1_n, op_s8_greater, 1

.macro op_s16_greater lhs, rhs
    ee.vcmp.gt.s16 q2, \lhs, \rhs
    ee.vsubs.s16 q2, q4, q2
.endm
tie728_s16_cmp_aligned_template   dl_tie728_s16_greater_n_n,           n_n, op_s16_greater
tie728_s16_cmp_aligned_template   dl_tie728_s16_greater_n_1,           n_1, op_s16_greater
tie728_s16_cmp_aligned_template   dl_tie728_s16_greater_1_n,           1_n, op_s16_greater
tie728_s16_cmp_unaligned_template dl_tie728_s16_greater_n_n_unaligned, n_n, op_s16_greater
tie728_s16_cmp_unaligned_template dl_tie728_s16_greater_n_1_unaligned, n_1, op_s16_greater
tie728_s16_cmp_unaligned_template dl_tie728_s16_greater_1_n_unaligned, 1_n, op_s16_greater

/* GreaterOrEqual */
.macro op_s8_greaterorequal lhs, rhs
    ee.vcmp.lt.s8 q2, \lhs, \rhs
    ee.notq q2, q2
    ee.vsubs.s8 q2, q4, q2
.endm
tie728_s8_elemwise_aligned_template   dl_tie728_s8_greaterorequal_n_n,           n_n, op_s8_greaterorequal, 1
tie728_s8_elemwise_aligned_template   dl_tie728_s8_greaterorequal_n_1,           n_1, op_s8_greaterorequal, 1
tie728_s8_elemwise_aligned_template   dl_tie728_s8_greaterorequal_1_n,           1_n, op_s8_greaterorequal, 1
tie728_s8_elemwise_unaligned_template dl_tie728_s8_greaterorequal_n_n_unaligned, n_n, op_s8_greaterorequal, 1
tie728_s8_elemwise_unaligned_template dl_tie728_s8_greaterorequal_n_1_unaligned, n_1, op_s8_greaterorequal, 1
tie728_s8_elemwise_unaligned_template dl_tie728_s8_greaterorequal_1_n_unaligned, 1_n, op_s8_greaterorequal, 1

.macro op_s16_greaterorequal lhs, rhs
    ee.vcmp.lt.s16 q2, \lhs, \rhs
    ee.notq q2, q2
    ee.vsubs.s16 q2, q4, q2
.endm
tie728_s16_cmp_aligned_template   dl_tie728_s16_greaterorequal_n_n,           n_n, op_s16_greaterorequal
tie728_s16_cmp_aligned_template   dl_tie728_s16_greaterorequal_n_1,           n_1, op_s16_greaterorequal
tie728_s16_cmp_aligned_template   dl_tie728_s16_greaterorequal_1_n,           1_n, op_s16_greaterorequal
tie728_s16_cmp_unaligned_template dl_tie728_s16_greaterorequal_n_n_unaligned, n_n, op_s16_greaterorequal
tie728_s16_cmp_unaligned_template dl_tie728_s16_greaterorequal_n_1_unaligned, n_1, op_s16_greaterorequal
tie728_s16_cmp_unaligned_template dl_tie728_s16_greaterorequal_1_n_unaligned, 1_n, op_s16_greaterorequal

/* And (1-byte DATA_TYPE_BOOL) */
.macro op_bool_and lhs, rhs
    ee.andq q2, \lhs, \rhs
.endm
tie728_s8_elemwise_aligned_template   dl_tie728_bool_and_n_n,           n_n, op_bool_and
tie728_s8_elemwise_aligned_template   dl_tie728_bool_and_n_1,           n_1, op_bool_and
tie728_s8_elemwise_unaligned_template dl_tie728_bool_and_n_n_unaligned, n_n, op_bool_and
tie728_s8_elemwise_unaligned_template dl_tie728_bool_and_n_1_unaligned, n_1, op_bool_and

/* Or (1-byte DATA_TYPE_BOOL) */
.macro op_bool_or lhs, rhs
    ee.orq q2, \lhs, \rhs
.endm
tie728_s8_elemwise_aligned_template   dl_tie728_bool_or_n_n,           n_n, op_bool_or
tie728_s8_elemwise_aligned_template   dl_tie728_bool_or_n_1,           n_1, op_bool_or
tie728_s8_elemwise_unaligned_template dl_tie728_bool_or_n_n_unaligned, n_n, op_bool_or
tie728_s8_elemwise_unaligned_template dl_tie728_bool_or_n_1_unaligned, n_1, op_bool_or

/* Xor (1-byte DATA_TYPE_BOOL) */
.macro op_bool_xor lhs, rhs
    ee.xorq q2, \lhs, \rhs
.endm
tie728_s8_elemwise_aligned_template   dl_tie728_bool_xor_n_n,           n_n, op_bool_xor
tie728_s8_elemwise_aligned_template   dl_tie728_bool_xor_n_1,           n_1, op_bool_xor
tie728_s8_elemwise_unaligned_template dl_tie728_bool_xor_n_n_unaligned, n_n, op_bool_xor
tie728_s8_elemwise_unaligned_template dl_tie728_bool_xor_n_1_unaligned, n_1, op_bool_xor

/* Min */
.macro op_s8_min lhs, rhs
    ee.vmin.s8 q2, \lhs, \rhs
.endm
.macro op_s8_min_ld next_q, ptr, lhs, rhs
    ee.vmin.s8.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
tie728_s8_elemwise_aligned_template   dl_tie728_s8_min_n_n,           n_n, op_s8_min, 0, 0, op_s8_min_ld
tie728_s8_elemwise_aligned_template   dl_tie728_s8_min_n_1,           n_1, op_s8_min, 0, 0, op_s8_min_ld
tie728_s8_elemwise_unaligned_template dl_tie728_s8_min_n_n_unaligned, n_n, op_s8_min
tie728_s8_elemwise_unaligned_template dl_tie728_s8_min_n_1_unaligned, n_1, op_s8_min

.macro op_s16_min lhs, rhs
    ee.vmin.s16 q2, \lhs, \rhs
.endm
.macro op_s16_min_ld next_q, ptr, lhs, rhs
    ee.vmin.s16.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
tie728_s16_elemwise_aligned_template   dl_tie728_s16_min_n_n,           n_n, op_s16_min, 0, op_s16_min_ld
tie728_s16_elemwise_aligned_template   dl_tie728_s16_min_n_1,           n_1, op_s16_min, 0, op_s16_min_ld
tie728_s16_elemwise_unaligned_template dl_tie728_s16_min_n_n_unaligned, n_n, op_s16_min
tie728_s16_elemwise_unaligned_template dl_tie728_s16_min_n_1_unaligned, n_1, op_s16_min

/* Max */
.macro op_s8_max lhs, rhs
    ee.vmax.s8 q2, \lhs, \rhs
.endm
.macro op_s8_max_ld next_q, ptr, lhs, rhs
    ee.vmax.s8.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
tie728_s8_elemwise_aligned_template   dl_tie728_s8_max_n_n,           n_n, op_s8_max, 0, 0, op_s8_max_ld
tie728_s8_elemwise_aligned_template   dl_tie728_s8_max_n_1,           n_1, op_s8_max, 0, 0, op_s8_max_ld
tie728_s8_elemwise_unaligned_template dl_tie728_s8_max_n_n_unaligned, n_n, op_s8_max
tie728_s8_elemwise_unaligned_template dl_tie728_s8_max_n_1_unaligned, n_1, op_s8_max

.macro op_s16_max lhs, rhs
    ee.vmax.s16 q2, \lhs, \rhs
.endm
.macro op_s16_max_ld next_q, ptr, lhs, rhs
    ee.vmax.s16.ld.incp \next_q, \ptr, q2, \lhs, \rhs
.endm
tie728_s16_elemwise_aligned_template   dl_tie728_s16_max_n_n,           n_n, op_s16_max, 0, op_s16_max_ld
tie728_s16_elemwise_aligned_template   dl_tie728_s16_max_n_1,           n_1, op_s16_max, 0, op_s16_max_ld
tie728_s16_elemwise_unaligned_template dl_tie728_s16_max_n_n_unaligned, n_n, op_s16_max
tie728_s16_elemwise_unaligned_template dl_tie728_s16_max_n_1_unaligned, n_1, op_s16_max
