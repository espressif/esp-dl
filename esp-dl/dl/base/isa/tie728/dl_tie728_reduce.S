/*
 * SIMD accelerated reduction kernels for ESP32-S3 (PIE / tie728).
 *
 * Includes:
 * 1. Unified 1-arg InnerReduce kernels (aligned & unaligned with 2-insn src.q vector tail and outer red_dims loop).
 * 2. Unified 1-arg InnerKeep 16B-tile kernels (with Scheme B Kmax capacity watermark and RUR.QACC flush).
 */

#include "dl_tie728_common.inc"

/* ==========================================================================
 * Part 1: Common Outer red_dims Odometer & Epilogue Macros for TIE728
 * ========================================================================== */

.macro tie728_keep_init frame_size=240
    entry sp, \frame_size
    mov.n a4, a2
    l32i a2,  a4, 128         // output_element
    l32i a3,  a4, 132         // input_element
    s32i a2,  sp, 128
    s32i a3,  sp, 132
    ee.zero.q q4
    ee.vcmp.eq.s8 q6, q4, q4
    ee.vsubs.s8 q6, q4, q6
    l32i a11, a4, 140         // keep_dims
    beqz a11, .Lkeep_init_done\@
    l32i a12, a4, 144         // keep_shape[0]
    s32i a12, sp, 136
    beqi a11, 1, .Lkeep_init_done\@
    movi.n a12, 0
    s32i a12, sp, 144
    s32i a12, sp, 148
    s32i a12, sp, 152
    s32i a12, sp, 156
    s32i a12, sp, 160
    s32i a12, sp, 164
    s32i a12, sp, 168
    s32i a12, sp, 172
.Lkeep_init_done\@:
.endm

.macro tie728_keep_step slice_label
    l32i a11, a4, 140         // keep_dims
    beqz a11, .Lkeep_done\@
    l32i a12, sp, 128         // out_ptr
    l32i a13, a4, 136         // out_step_bytes
    add  a12, a12, a13
    s32i a12, sp, 128
    bnei a11, 1, .Lkeep_nd\@
    l32i a14, sp, 136         // keep_rem
    addi a14, a14, -1
    beqz a14, .Lkeep_done\@
    s32i a14, sp, 136
    l32i a12, sp, 132         // in_ptr
    l32i a13, a4, 176         // keep_stride[0]
    add  a12, a12, a13
    s32i a12, sp, 132
    j    \slice_label
.Lkeep_nd\@:
    movi.n a12, 0
.Lkeep_d_loop\@:
    slli a13, a12, 2
    add  a14, sp, a13
    l32i a15, a14, 144
    add  a13, a4, a13
    l32i a9,  a13, 144
    addi a15, a15, 1
    blt  a15, a9, .Lkeep_adv\@
    movi.n a15, 0
    s32i a15, a14, 144
    l32i a10, a13, 208
    l32i a9,  sp, 132
    sub  a9,  a9, a10
    s32i a9,  sp, 132
    addi a12, a12, 1
    blt  a12, a11, .Lkeep_d_loop\@
    j    .Lkeep_done\@
.Lkeep_adv\@:
    s32i a15, a14, 144
    l32i a10, a13, 176
    l32i a9,  sp, 132
    add  a9,  a9, a10
    s32i a9,  sp, 132
    j    \slice_label
.Lkeep_done\@:
    retw
.endm

.macro tie728_odo_init
    l32i a8, a4, 20           // a8 = red_dims (D)
    beqz a8, .Lodo_init_done\@
    l32i a9, a4, 24           // a9 = red_shape[0]
    l32i a10, a4, 56          // a10 = red_stride[0]
    beqi a8, 1, .Lodo_init_done\@
    movi.n a11, 0
    s32i a11, sp, 0
    s32i a11, sp, 4
    s32i a11, sp, 8
    s32i a11, sp, 12
    s32i a11, sp, 16
    s32i a11, sp, 20
    s32i a11, sp, 24
    s32i a11, sp, 28
.Lodo_init_done\@:
.endm

.macro tie728_odo_step loop_label
    beqz a8, .Lodo_done\@
    bnei a8, 1, .Lodo_nd\@
    add  a3, a3, a10
    addi a9, a9, -1
    bnez a9, \loop_label
    j    .Lodo_done\@
.Lodo_nd\@:
    movi.n a11, 0
.Lodo_d_loop\@:
    slli a12, a11, 2
    add  a13, sp, a12
    l32i a14, a13, 0
    add  a15, a4, a12
    l32i a9, a15, 24
    addi a14, a14, 1
    blt  a14, a9, .Lodo_adv\@
    movi.n a14, 0
    s32i a14, a13, 0
    l32i a10, a15, 88
    sub  a3, a3, a10
    addi a11, a11, 1
    blt  a11, a8, .Lodo_d_loop\@
    j    .Lodo_done\@
.Lodo_adv\@:
    s32i a14, a13, 0
    l32i a10, a15, 56
    add  a3, a3, a10
    j    \loop_label
.Lodo_done\@:
.endm

/* Init macros (ACCX / MinMax) */
.macro tie728_init_s8_sum_accx
    ee.zero.accx
.endm

.macro tie728_init_s16_sum_accx
    ee.vcmp.eq.s16 q6, q4, q4
    ee.vsubs.s16 q6, q4, q6
    ee.zero.accx
.endm

.macro tie728_init_sum_sq_accx
    ee.zero.accx
.endm

.macro tie728_init_s8_minmax
    ee.vldbc.8.ip q4, a3, 0
    ee.orq q3, q4, q4
.endm

.macro tie728_init_s16_minmax
    ee.vldbc.16.ip q4, a3, 0
    ee.orq q3, q4, q4
.endm

/* Step macros (ACCX / MinMax) */
.macro tie728_step_s8_sum_accx q_in
    ee.vmulas.s8.accx \q_in, q6
.endm

.macro tie728_step_s16_sum_accx q_in
    ee.vmulas.s16.accx \q_in, q6
.endm

.macro tie728_step_s8_l1_accx q_in
    ee.vcmp.lt.s8 q5, \q_in, q4
    ee.orq        q5, q5, q6
    ee.vmulas.s8.accx \q_in, q5
.endm

.macro tie728_step_s16_l1_accx q_in
    ee.vcmp.lt.s16 q5, \q_in, q4
    ee.orq         q5, q5, q6
    ee.vmulas.s16.accx \q_in, q5
.endm

.macro tie728_step_s8_sum_sq_accx q_in
    ee.vmulas.s8.accx \q_in, \q_in
.endm

.macro tie728_step_s16_sum_sq_accx q_in
    ee.vmulas.s16.accx \q_in, \q_in
.endm

.macro tie728_step_s8_max q_in
    ee.vmax.s8 q3, q3, \q_in
.endm

.macro tie728_step_s16_max q_in
    ee.vmax.s16 q3, q3, \q_in
.endm

.macro tie728_step_s8_min q_in
    ee.vmin.s8 q3, q3, \q_in
.endm

.macro tie728_step_s16_min q_in
    ee.vmin.s16 q3, q3, \q_in
.endm

/* Fused step + load (.ld.ip / .ld.incp) macros for InnerReduce (TIE728) */
.macro tie728_step_ld_ip_s8_sum_accx q_ld, ptr, q_in
    ee.vmulas.s8.accx.ld.ip \q_ld, \ptr, 16, \q_in, q6
.endm

.macro tie728_step_ld_ip_s16_sum_accx q_ld, ptr, q_in
    ee.vmulas.s16.accx.ld.ip \q_ld, \ptr, 16, \q_in, q6
.endm

.macro tie728_step_ld_ip_s8_l1_accx q_ld, ptr, q_in
    ee.vcmp.lt.s8 q5, \q_in, q4
    ee.orq        q5, q5, q6
    ee.vmulas.s8.accx.ld.ip \q_ld, \ptr, 16, \q_in, q5
.endm

.macro tie728_step_ld_ip_s16_l1_accx q_ld, ptr, q_in
    ee.vcmp.lt.s16 q5, \q_in, q4
    ee.orq         q5, q5, q6
    ee.vmulas.s16.accx.ld.ip \q_ld, \ptr, 16, \q_in, q5
.endm

.macro tie728_step_ld_ip_s8_sum_sq_accx q_ld, ptr, q_in
    ee.vmulas.s8.accx.ld.ip \q_ld, \ptr, 16, \q_in, \q_in
.endm

.macro tie728_step_ld_ip_s16_sum_sq_accx q_ld, ptr, q_in
    ee.vmulas.s16.accx.ld.ip \q_ld, \ptr, 16, \q_in, \q_in
.endm

.macro tie728_step_ld_ip_s8_max q_ld, ptr, q_in
    ee.vmax.s8.ld.incp \q_ld, \ptr, q3, q3, \q_in
.endm

.macro tie728_step_ld_ip_s16_max q_ld, ptr, q_in
    ee.vmax.s16.ld.incp \q_ld, \ptr, q3, q3, \q_in
.endm

.macro tie728_step_ld_ip_s8_min q_ld, ptr, q_in
    ee.vmin.s8.ld.incp \q_ld, \ptr, q3, q3, \q_in
.endm

.macro tie728_step_ld_ip_s16_min q_ld, ptr, q_in
    ee.vmin.s16.ld.incp \q_ld, \ptr, q3, q3, \q_in
.endm

/* Epilogue macros (InnerReduce) */
.macro tie728_epilogue_ir_accx_out_s8
    l32i a11, a4, 8
    bltz a11, 3f
    beqz a11, 1f
    movi a12, 40
    blt  a11, a12, 5f
    mov.n a11, a12
5:
    addi a12, a11, -1
    ee.srs.accx a13, a12, 0
    movi.n a12, 1
    ee.zero.q q7
    ee.movi.32.q q7, a12, 0
    ee.vmulas.s8.accx q7, q7
    ee.srs.accx a13, a12, 0
    j 2f
1:
    ee.srs.accx a13, a11, 0
    j 2f
3:
    movi.n a12, 0
    ee.srs.accx a13, a12, 0
    clamps a13, a13, 7
    neg  a11, a11
    movi.n a12, 8
    blt  a11, a12, 4f
    mov.n a11, a12
4:
    ssl  a11
    sll  a13, a13
2:
    clamps a13, a13, 7
    s8i a13, a2, 0
.endm

.macro tie728_epilogue_ir_accx_out_s16
    l32i a11, a4, 8
    bltz a11, 3f
    beqz a11, 1f
    movi a12, 40
    blt  a11, a12, 5f
    mov.n a11, a12
5:
    addi a12, a11, -1
    ee.srs.accx a13, a12, 0
    movi.n a12, 1
    ee.zero.q q7
    ee.movi.32.q q7, a12, 0
    ee.vmulas.s16.accx q7, q7
    ee.srs.accx a13, a12, 0
    j 2f
1:
    ee.srs.accx a13, a11, 0
    j 2f
3:
    movi.n a12, 0
    ee.srs.accx a13, a12, 0
    clamps a13, a13, 15
    neg  a11, a11
    movi.n a12, 15
    blt  a11, a12, 4f
    mov.n a11, a12
4:
    ssl  a11
    sll  a13, a13
2:
    clamps a13, a13, 15
    s16i a13, a2, 0
.endm

/* Same division + HALF_UP round sequence, with dividend already in f1 (f9 holds 0.5f). */
.macro tie728_mean_div_round_f dst_ar
    tie728_fpu_div_f1_f2_to_f0 f10
    add.s     f0, f0, f9
    floor.s   \dst_ar, f0, 0
.endm

.macro tie728_mean_div_round dst_ar, sum_ar
    float.s   f1, \sum_ar, 0
    tie728_mean_div_round_f \dst_ar
.endm

/* f1 = (float)(int40)ACCX without the int32 narrowing of ee.srs.accx.
 * ACCX = hi * 2^32 + lo_u = (hi + (lo_s < 0 ? 1 : 0)) * 2^32 + lo_s. */
.macro tie728_accx_to_float
    rur.accx_0 a13
    rur.accx_1 a14
    slli    a14, a14, 24
    srai    a14, a14, 24          // hi = sign-extended ACCX[39:32]
    srai    a15, a13, 31          // 0 or -1 (sign of low 32-bit word)
    sub     a14, a14, a15         // hi_adj = hi + (lo_s < 0 ? 1 : 0)
    float.s f1,  a13, 0           // (float)(int32_t)ACCX[31:0]
    beqz    a14, 9f               // value fits in int32: f1 is exact
    movi    a12, 0x4f800000       // 2^32
    wfr     f11, a12
    float.s f10, a14, 0
    maddn.s f1,  f10, f11
9:
.endm

.macro tie728_epilogue_ir_mean_s8
    tie728_accx_to_float
    lsi    f2, a4, 120
    movi   a12, 0x3f000000
    wfr    f9, a12
    tie728_mean_div_round_f a13
    clamps a13, a13, 7
    s8i    a13, a2, 0
.endm

.macro tie728_epilogue_ir_mean_s16
    tie728_accx_to_float
    lsi    f2, a4, 120
    movi   a12, 0x3f000000
    wfr    f9, a12
    tie728_mean_div_round_f a13
    clamps a13, a13, 15
    s16i   a13, a2, 0
.endm

/* L2: dst_reg = floor(sqrt(f1) * f8 + 0.5f), with fast zero bypass (f8 = 2^(in_exp - out_exp), f9 = 0.5f). */
.macro tie728_l2_sqrt_round_f dst_reg
    rfr    \dst_reg, f1
    beqz   \dst_reg, 8f
    tie728_fpu_sqrt_f1_to_f0
    mul.s  f0, f0, f8
    add.s  f0, f0, f9
    floor.s \dst_reg, f0, 0
8:
.endm

.macro tie728_epilogue_ir_l2_s8
    tie728_accx_to_float
    lsi    f8, a4, 120
    movi   a12, 0x3f000000
    wfr    f9, a12
    tie728_l2_sqrt_round_f a13
    clamps a13, a13, 7
    s8i    a13, a2, 0
.endm

.macro tie728_epilogue_ir_l2_s16
    tie728_accx_to_float
    lsi    f8, a4, 120
    movi   a12, 0x3f000000
    wfr    f9, a12
    tie728_l2_sqrt_round_f a13
    clamps a13, a13, 15
    s16i   a13, a2, 0
.endm

.macro tie728_epilogue_ir_l2_s8_s64
    l32i    a13, sp, 32
    l32i    a14, sp, 36
    srai    a15, a13, 31
    sub     a14, a14, a15
    float.s f1,  a13, 0
    beqz    a14, 9f
    movi    a12, 0x4f800000
    wfr     f11, a12
    float.s f10, a14, 0
    maddn.s f1,  f10, f11
9:
    lsi    f8, a4, 120
    movi   a12, 0x3f000000
    wfr    f9, a12
    tie728_l2_sqrt_round_f a13
    clamps a13, a13, 7
    s8i    a13, a2, 0
.endm

.macro tie728_epilogue_ir_l2_s16_wm
    l32i    a13, sp, 32
    l32i    a14, sp, 36
    srai    a15, a13, 31
    sub     a14, a14, a15
    float.s f1,  a13, 0
    beqz    a14, 9f
    movi    a12, 0x4f800000
    wfr     f11, a12
    float.s f10, a14, 0
    maddn.s f1,  f10, f11
9:
    lsi    f8, a4, 120
    movi   a12, 0x3f000000
    wfr    f9, a12
    tie728_l2_sqrt_round_f a13
    clamps a13, a13, 15
    s16i   a13, a2, 0
.endm

.macro tie728_epilogue_ir_log_sum_s8
    rur.accx_0 a10
    rur.accx_1 a11
    slli   a11, a11, 24
    srai   a11, a11, 24
    mov.n  a12, a4
    movi   a8, dl_reduce_logsum_epilogue_s8
    callx8 a8
    s8i    a10, a2, 0
    ee.zero.q q4
    ee.vcmp.eq.s8 q6, q4, q4
    ee.vsubs.s8 q6, q4, q6
.endm

.macro tie728_epilogue_ir_log_sum_s16
    rur.accx_0 a10
    rur.accx_1 a11
    slli   a11, a11, 24
    srai   a11, a11, 24
    mov.n  a12, a4
    movi   a8, dl_reduce_logsum_epilogue_s16
    callx8 a8
    s16i   a10, a2, 0
    ee.zero.q q4
    ee.vcmp.eq.s8 q6, q4, q4
    ee.vsubs.s8 q6, q4, q6
.endm

.macro tie728_epilogue_ir_minmax_s8 vop
    movi a11, 8
    wur.sar_byte a11
    ee.src.q q1, q3, q3
    \vop q3, q3, q1
    movi a11, 4
    wur.sar_byte a11
    ee.src.q q1, q3, q3
    \vop q3, q3, q1
    movi a11, 2
    wur.sar_byte a11
    ee.src.q q1, q3, q3
    \vop q3, q3, q1
    movi a11, 1
    wur.sar_byte a11
    ee.src.q q1, q3, q3
    \vop q3, q3, q1
    ee.movi.32.a q3, a13, 0
    s8i a13, a2, 0
.endm

.macro tie728_epilogue_ir_minmax_s16 vop
    movi a11, 8
    wur.sar_byte a11
    ee.src.q q1, q3, q3
    \vop q3, q3, q1
    movi a11, 4
    wur.sar_byte a11
    ee.src.q q1, q3, q3
    \vop q3, q3, q1
    movi a11, 2
    wur.sar_byte a11
    ee.src.q q1, q3, q3
    \vop q3, q3, q1
    ee.movi.32.a q3, a13, 0
    s16i a13, a2, 0
.endm

.macro tie728_epilogue_ir_max_s8
    tie728_epilogue_ir_minmax_s8 ee.vmax.s8
.endm

.macro tie728_epilogue_ir_max_s16
    tie728_epilogue_ir_minmax_s16 ee.vmax.s16
.endm

.macro tie728_epilogue_ir_min_s8
    tie728_epilogue_ir_minmax_s8 ee.vmin.s8
.endm

.macro tie728_epilogue_ir_min_s16
    tie728_epilogue_ir_minmax_s16 ee.vmin.s16
.endm


/* ==========================================================================
 * Part 3: Unified InnerReduce Templates & Kernel Instantiations (TIE728)
 * ========================================================================== */

.macro tie728_ir_aligned_template fname, init_macro, step_macro, step_ld_ip_macro, epilogue_macro
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    tie728_keep_init
.Lkeep_slice\@:
    l32i a2, sp, 128
    l32i a3, sp, 132
    \init_macro
    tie728_odo_init
    l32i a6, a4, 0            // c_div_x (>= 1)
    bbsi a6, 0, .Lrow_1x_loop\@
    addi a7, a6, -2
    srli a7, a7, 1
    beqz a7, .Lrow_1x_loop\@
.Lrow_2x_loop\@:
    mov.n a5, a3
    ee.vld.128.ip q0, a5, 16
    ee.vld.128.ip q1, a5, 16
    loopgtz a7, .Lir_last2\@
        \step_ld_ip_macro q0, a5, q0
        \step_ld_ip_macro q1, a5, q1
.Lir_last2\@:
    \step_macro q0
    \step_macro q1
    tie728_odo_step .Lrow_2x_loop\@
    j    .Lir_epi\@
.Lrow_1x_loop\@:
    mov.n a5, a3
    loopgtz a6, .Lir_end1x\@
        ee.vld.128.ip q0, a5, 16
        \step_macro q0
.Lir_end1x\@:
    tie728_odo_step .Lrow_1x_loop\@
.Lir_epi\@:
    \epilogue_macro
    tie728_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

.macro tie728_ir_unaligned_template fname, init_macro, step_macro, step_ld_ip_macro, epilogue_macro
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    tie728_keep_init
.Lkeep_slice\@:
    l32i a2, sp, 128
    l32i a3, sp, 132
    \init_macro
    tie728_odo_init
    l32i a6, a4, 0            // c_div_x
    l32i a7, a4, 4            // c_remainder (1..15)
.Lrow_loop\@:
    mov.n a5, a3
    ee.ld.128.usar.ip q0, a5, 16
    beqz a6, .Ltail\@
    ee.vld.128.ip     q1, a5, 16
    addi a11, a6, -1
    loopgtz a11, .Lun_last1\@
        ee.src.q.qup      q2, q0, q1
        \step_ld_ip_macro q1, a5, q2
.Lun_last1\@:
    ee.src.q.qup      q2, q0, q1
    \step_macro       q2
.Ltail\@:
    beqz a7, .Lrow_done\@
    tie728_safe_tail_load q2, q0, a5, a7, a11, a12, 0
    wur.sar_byte      a7
    ee.src.q          q2, q4, q2
    \step_macro q2
.Lrow_done\@:
    tie728_odo_step .Lrow_loop\@
    \epilogue_macro
    tie728_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

/* Sum (InnerReduce) */
tie728_ir_aligned_template   dl_tie728_s8_reduce_ir_sum_aligned,    tie728_init_s8_sum_accx,  tie728_step_s8_sum_accx,     tie728_step_ld_ip_s8_sum_accx,     tie728_epilogue_ir_accx_out_s8
tie728_ir_unaligned_template dl_tie728_s8_reduce_ir_sum_unaligned,  tie728_init_s8_sum_accx,  tie728_step_s8_sum_accx,     tie728_step_ld_ip_s8_sum_accx,     tie728_epilogue_ir_accx_out_s8
tie728_ir_aligned_template   dl_tie728_s16_reduce_ir_sum_aligned,   tie728_init_s16_sum_accx, tie728_step_s16_sum_accx,    tie728_step_ld_ip_s16_sum_accx,    tie728_epilogue_ir_accx_out_s16
tie728_ir_unaligned_template dl_tie728_s16_reduce_ir_sum_unaligned, tie728_init_s16_sum_accx, tie728_step_s16_sum_accx,    tie728_step_ld_ip_s16_sum_accx,    tie728_epilogue_ir_accx_out_s16

/* Mean (InnerReduce) */
tie728_ir_aligned_template   dl_tie728_s8_reduce_ir_mean_aligned,    tie728_init_s8_sum_accx,  tie728_step_s8_sum_accx,    tie728_step_ld_ip_s8_sum_accx,     tie728_epilogue_ir_mean_s8
tie728_ir_unaligned_template dl_tie728_s8_reduce_ir_mean_unaligned,  tie728_init_s8_sum_accx,  tie728_step_s8_sum_accx,    tie728_step_ld_ip_s8_sum_accx,     tie728_epilogue_ir_mean_s8
tie728_ir_aligned_template   dl_tie728_s16_reduce_ir_mean_aligned,   tie728_init_s16_sum_accx, tie728_step_s16_sum_accx,   tie728_step_ld_ip_s16_sum_accx,    tie728_epilogue_ir_mean_s16
tie728_ir_unaligned_template dl_tie728_s16_reduce_ir_mean_unaligned, tie728_init_s16_sum_accx, tie728_step_s16_sum_accx,   tie728_step_ld_ip_s16_sum_accx,    tie728_epilogue_ir_mean_s16

/* L1 (InnerReduce) */
tie728_ir_aligned_template   dl_tie728_s8_reduce_ir_l1_aligned,     tie728_init_s8_sum_accx,  tie728_step_s8_l1_accx,      tie728_step_ld_ip_s8_l1_accx,      tie728_epilogue_ir_accx_out_s8
tie728_ir_unaligned_template dl_tie728_s8_reduce_ir_l1_unaligned,   tie728_init_s8_sum_accx,  tie728_step_s8_l1_accx,      tie728_step_ld_ip_s8_l1_accx,      tie728_epilogue_ir_accx_out_s8
tie728_ir_aligned_template   dl_tie728_s16_reduce_ir_l1_aligned,    tie728_init_s16_sum_accx, tie728_step_s16_l1_accx,     tie728_step_ld_ip_s16_l1_accx,     tie728_epilogue_ir_accx_out_s16
tie728_ir_unaligned_template dl_tie728_s16_reduce_ir_l1_unaligned,  tie728_init_s16_sum_accx, tie728_step_s16_l1_accx,     tie728_step_ld_ip_s16_l1_accx,     tie728_epilogue_ir_accx_out_s16

.macro tie728_flush_accx_s64
    rur.accx_0 a11
    rur.accx_1 a12
    ee.zero.accx
    slli  a12, a12, 24
    srai  a12, a12, 24
    l32i  a13, sp, 32
    l32i  a14, sp, 36
    add.n a13, a13, a11
    saltu a11, a13, a11
    add.n a14, a14, a12
    add.n a14, a14, a11
    s32i  a13, sp, 32
    s32i  a14, sp, 36
.endm

.macro tie728_epilogue_ir_wm_s64_to_s16
    l32i   a10, sp, 32        // lo
    l32i   a13, sp, 36        // hi
    l32i   a11, a4, 8         // shift
    beqz   a11, 4f
    bltz   a11, 4f
    movi   a12, 64
    blt    a11, a12, 0f
    mov.n  a11, a12
0:
    addi   a12, a11, -1
    ssr    a12
    bbci   a12, 5, 1f
    mov.n  a10, a13
    srai   a13, a13, 31
1:
    extui  a14, a12, 0, 5
    beqz   a14, 2f
    src    a10, a13, a10
    sra    a13, a13
2:
    srai   a14, a10, 31
    beq    a13, a14, 3f
    srai   a10, a13, 31
    movi   a14, 0x10000
    xor    a10, a10, a14
3:
    /* round half up without (v + 1) int32 overflow at v == INT32_MAX */
    extui  a14, a10, 0, 1
    srai   a10, a10, 1
    add    a10, a10, a14
    j      6f
4:
    srai   a14, a10, 31
    beq    a13, a14, 5f
    srai   a10, a13, 31
    movi   a14, 0x10000
    xor    a10, a10, a14
5:
    clamps a10, a10, 15
    beqz   a11, 7f
    neg    a11, a11
    movi.n a12, 15
    blt    a11, a12, 8f
    mov.n  a11, a12
8:
    ssl    a11
    sll    a10, a10
6:
    clamps a10, a10, 15
7:
    s16i   a10, a2, 0
.endm

/* SumSquare (InnerReduce) */
/* SumSquare & L2 s16 InnerReduce Templates (63-block ACCX watermark for red_count > 511) */
.macro tie728_ir_s16_sq_aligned_template fname, fast_epi, wm_epi
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    tie728_keep_init
.Lkeep_slice_sq_al\@:
    l32i a2, sp, 128
    l32i a3, sp, 132
    tie728_init_sum_sq_accx
    tie728_odo_init
    l32i a6,  a4, 0           // c_div_x
    l32i a11, a4, 124         // red_count
    movi a12, 511
    blt  a12, a11, .Lwm_al_init\@
    bbsi a6, 0, .Lfast_al_1x_row\@
    addi a7, a6, -2
    srli a7, a7, 1
    beqz a7, .Lfast_al_1x_row\@
.Lfast_al_2x_row\@:
    mov.n a5, a3
    ee.vld.128.ip q0, a5, 16
    ee.vld.128.ip q1, a5, 16
    loopgtz a7, .Lfast_al_last2\@
        ee.vmulas.s16.accx.ld.ip q0, a5, 16, q0, q0
        ee.vmulas.s16.accx.ld.ip q1, a5, 16, q1, q1
.Lfast_al_last2\@:
    ee.vmulas.s16.accx q0, q0
    ee.vmulas.s16.accx q1, q1
    tie728_odo_step .Lfast_al_2x_row\@
    j    .Lfast_al_epi\@
.Lfast_al_1x_row\@:
    mov.n a5, a3
    loopgtz a6, .Lfast_al_end1\@
        ee.vld.128.ip      q0, a5, 16
        ee.vmulas.s16.accx q0, q0
.Lfast_al_end1\@:
    tie728_odo_step .Lfast_al_1x_row\@
.Lfast_al_epi\@:
    \fast_epi
    j    .Lsq_al_next\@
.Lwm_al_init\@:
    movi.n a11, 0
    s32i   a11, sp, 32
    s32i   a11, sp, 36
.Lwm_al_row\@:
    mov.n  a5, a3
    mov.n  a7, a6
.Lwm_al_chunk\@:
    movi.n a15, 63
    blt    a7, a15, 1f
    j      2f
1:  mov.n  a15, a7
2:
    sub    a7, a7, a15
    ee.vld.128.ip q0, a5, 16
    addi   a14, a15, -1
    loopgtz a14, .Lwm_al_lp\@
        ee.vmulas.s16.accx.ld.ip q0, a5, 16, q0, q0
.Lwm_al_lp\@:
    ee.vmulas.s16.accx q0, q0
    tie728_flush_accx_s64
    bnez   a7, .Lwm_al_chunk\@
    tie728_odo_step .Lwm_al_row\@
    \wm_epi
.Lsq_al_next\@:
    tie728_keep_step .Lkeep_slice_sq_al\@
    .size \fname, .-\fname
.endm

.macro tie728_ir_s16_sq_unaligned_template fname, fast_epi, wm_epi
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    tie728_keep_init
.Lkeep_slice_sq_un\@:
    l32i a2, sp, 128
    l32i a3, sp, 132
    tie728_init_sum_sq_accx
    tie728_odo_init
    l32i a6,  a4, 0           // c_div_x
    l32i a7,  a4, 4           // c_remainder
    l32i a11, a4, 124         // red_count
    movi a12, 511
    blt  a12, a11, .Lwm_un_init\@
.Lfast_un_row\@:
    mov.n a5, a3
    ee.ld.128.usar.ip q0, a5, 16
    beqz a6, .Lfast_un_tail\@
    ee.vld.128.ip     q1, a5, 16
    addi a11, a6, -1
    loopgtz a11, .Lfast_un_last1\@
        ee.src.q.qup             q2, q0, q1
        ee.vmulas.s16.accx.ld.ip q1, a5, 16, q2, q2
.Lfast_un_last1\@:
    ee.src.q.qup       q2, q0, q1
    ee.vmulas.s16.accx q2, q2
.Lfast_un_tail\@:
    beqz a7, .Lfast_un_done\@
    tie728_safe_tail_load q2, q0, a5, a7, a11, a12, 0
    wur.sar_byte      a7
    ee.src.q          q2, q4, q2
    ee.vmulas.s16.accx q2, q2
.Lfast_un_done\@:
    tie728_odo_step .Lfast_un_row\@
    \fast_epi
    j    .Lsq_un_next\@
.Lwm_un_init\@:
    movi.n a11, 0
    s32i   a11, sp, 32
    s32i   a11, sp, 36
.Lwm_un_row\@:
    mov.n  a5, a3
    ee.ld.128.usar.ip q0, a5, 16
    mov.n  a14, a6
    beqz   a14, .Lwm_un_tail\@
.Lwm_un_chunk\@:
    movi.n a15, 63
    blt    a14, a15, 1f
    j      2f
1:  mov.n  a15, a14
2:
    sub    a14, a14, a15
    s32i   a14, sp, 40
    ee.vld.128.ip     q1, a5, 16
    addi   a11, a15, -1
    loopgtz a11, .Lwm_un_lp\@
        ee.src.q.qup             q2, q0, q1
        ee.vmulas.s16.accx.ld.ip q1, a5, 16, q2, q2
.Lwm_un_lp\@:
    ee.src.q.qup       q2, q0, q1
    ee.vmulas.s16.accx q2, q2
    tie728_flush_accx_s64
    l32i   a14, sp, 40
    bnez   a14, .Lwm_un_chunk\@
.Lwm_un_tail\@:
    beqz   a7, .Lwm_un_done\@
    tie728_safe_tail_load q2, q0, a5, a7, a11, a12, 0
    wur.sar_byte      a7
    ee.src.q          q2, q4, q2
    ee.vmulas.s16.accx q2, q2
    tie728_flush_accx_s64
.Lwm_un_done\@:
    tie728_odo_step .Lwm_un_row\@
    \wm_epi
.Lsq_un_next\@:
    tie728_keep_step .Lkeep_slice_sq_un\@
    .size \fname, .-\fname
.endm

.macro tie728_epilogue_ir_wm_s64_to_s8
    l32i   a10, sp, 32        // lo
    l32i   a13, sp, 36        // hi
    l32i   a11, a4, 8         // shift
    beqz   a11, 4f
    bltz   a11, 4f
    movi   a12, 64
    blt    a11, a12, 0f
    mov.n  a11, a12
0:
    addi   a12, a11, -1
    ssr    a12
    bbci   a12, 5, 1f
    mov.n  a10, a13
    srai   a13, a13, 31
1:
    extui  a14, a12, 0, 5
    beqz   a14, 2f
    src    a10, a13, a10
    sra    a13, a13
2:
    srai   a14, a10, 31
    beq    a13, a14, 3f
    srai   a10, a13, 31
    movi   a14, 0x10000
    xor    a10, a10, a14
3:
    extui  a14, a10, 0, 1
    srai   a10, a10, 1
    add    a10, a10, a14
    j      6f
4:
    srai   a14, a10, 31
    beq    a13, a14, 5f
    srai   a10, a13, 31
    movi   a14, 0x10000
    xor    a10, a10, a14
5:
    clamps a10, a10, 7
    beqz   a11, 7f
    neg    a11, a11
    movi.n a12, 8
    blt    a11, a12, 8f
    mov.n  a11, a12
8:
    ssl    a11
    sll    a10, a10
6:
    clamps a10, a10, 7
7:
    s8i    a10, a2, 0
.endm

/* Cold s8 SumSquare & L2 InnerReduce 64-bit Templates (2^20-vector ACCX watermark for red_count > 33,554,431) */
.macro tie728_ir_s8_sq_s64_aligned_template fname, wm_epi
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    tie728_keep_init
.Lkeep_slice_s8sq_al\@:
    l32i a2, sp, 128
    l32i a3, sp, 132
    tie728_init_sum_sq_accx
    tie728_odo_init
    l32i a6, a4, 0
    movi.n a11, 0
    s32i   a11, sp, 32
    s32i   a11, sp, 36
.Lwm_al_row\@:
    mov.n  a5, a3
    mov.n  a7, a6
.Lwm_al_chunk\@:
    movi   a15, 0x100000      // 1,048,576 vectors (max ACCX = 2^38 < 2^39-1)
    min    a15, a7, a15
    sub    a7, a7, a15
    ee.vld.128.ip q0, a5, 16
    addi   a14, a15, -1
    loopgtz a14, .Lwm_al_lp\@
        ee.vmulas.s8.accx.ld.ip q0, a5, 16, q0, q0
.Lwm_al_lp\@:
    ee.vmulas.s8.accx q0, q0
    tie728_flush_accx_s64
    bnez   a7, .Lwm_al_chunk\@
    tie728_odo_step .Lwm_al_row\@
    \wm_epi
    tie728_keep_step .Lkeep_slice_s8sq_al\@
    .size \fname, .-\fname
.endm

.macro tie728_ir_s8_sq_s64_unaligned_template fname, wm_epi
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    tie728_keep_init
.Lkeep_slice_s8sq_un\@:
    l32i a2, sp, 128
    l32i a3, sp, 132
    tie728_init_sum_sq_accx
    tie728_odo_init
    l32i a6, a4, 0
    l32i a7, a4, 4
    movi.n a11, 0
    s32i   a11, sp, 32
    s32i   a11, sp, 36
.Lwm_un_row\@:
    mov.n  a5, a3
    ee.ld.128.usar.ip q0, a5, 16
    mov.n  a14, a6
    beqz   a14, .Lwm_un_tail\@
.Lwm_un_chunk\@:
    movi   a15, 0x100000      // 1,048,576 vectors (max ACCX = 2^38 < 2^39-1)
    min    a15, a14, a15
    sub    a14, a14, a15
    s32i   a14, sp, 40
    ee.vld.128.ip     q1, a5, 16
    addi   a11, a15, -1
    loopgtz a11, .Lwm_un_lp\@
        ee.src.q.qup            q2, q0, q1
        ee.vmulas.s8.accx.ld.ip q1, a5, 16, q2, q2
.Lwm_un_lp\@:
    ee.src.q.qup      q2, q0, q1
    ee.vmulas.s8.accx q2, q2
    tie728_flush_accx_s64
    l32i   a14, sp, 40
    bnez   a14, .Lwm_un_chunk\@
.Lwm_un_tail\@:
    beqz   a7, .Lwm_un_done\@
    tie728_safe_tail_load q2, q0, a5, a7, a11, a12, 0
    wur.sar_byte      a7
    ee.src.q          q2, q4, q2
    ee.vmulas.s8.accx q2, q2
    tie728_flush_accx_s64
.Lwm_un_done\@:
    tie728_odo_step .Lwm_un_row\@
    \wm_epi
    tie728_keep_step .Lkeep_slice_s8sq_un\@
    .size \fname, .-\fname
.endm

/* SumSquare (InnerReduce) */
tie728_ir_aligned_template        dl_tie728_s8_reduce_ir_sum_sq_aligned,    tie728_init_sum_sq_accx, tie728_step_s8_sum_sq_accx, tie728_step_ld_ip_s8_sum_sq_accx, tie728_epilogue_ir_accx_out_s8
tie728_ir_unaligned_template      dl_tie728_s8_reduce_ir_sum_sq_unaligned,  tie728_init_sum_sq_accx, tie728_step_s8_sum_sq_accx, tie728_step_ld_ip_s8_sum_sq_accx, tie728_epilogue_ir_accx_out_s8
tie728_ir_s8_sq_s64_aligned_template   dl_tie728_s8_reduce_ir_sum_sq_aligned_s64,   tie728_epilogue_ir_wm_s64_to_s8
tie728_ir_s8_sq_s64_unaligned_template dl_tie728_s8_reduce_ir_sum_sq_unaligned_s64, tie728_epilogue_ir_wm_s64_to_s8
tie728_ir_s16_sq_aligned_template dl_tie728_s16_reduce_ir_sum_sq_aligned,   tie728_epilogue_ir_accx_out_s16, tie728_epilogue_ir_wm_s64_to_s16
tie728_ir_s16_sq_unaligned_template dl_tie728_s16_reduce_ir_sum_sq_unaligned, tie728_epilogue_ir_accx_out_s16, tie728_epilogue_ir_wm_s64_to_s16

/* L2 (InnerReduce) */
tie728_ir_aligned_template        dl_tie728_s8_reduce_ir_l2_aligned,        tie728_init_sum_sq_accx, tie728_step_s8_sum_sq_accx, tie728_step_ld_ip_s8_sum_sq_accx, tie728_epilogue_ir_l2_s8
tie728_ir_unaligned_template      dl_tie728_s8_reduce_ir_l2_unaligned,      tie728_init_sum_sq_accx, tie728_step_s8_sum_sq_accx, tie728_step_ld_ip_s8_sum_sq_accx, tie728_epilogue_ir_l2_s8
tie728_ir_s8_sq_s64_aligned_template   dl_tie728_s8_reduce_ir_l2_aligned_s64,   tie728_epilogue_ir_l2_s8_s64
tie728_ir_s8_sq_s64_unaligned_template dl_tie728_s8_reduce_ir_l2_unaligned_s64, tie728_epilogue_ir_l2_s8_s64
tie728_ir_s16_sq_aligned_template dl_tie728_s16_reduce_ir_l2_aligned,       tie728_epilogue_ir_l2_s16, tie728_epilogue_ir_l2_s16_wm
tie728_ir_s16_sq_unaligned_template dl_tie728_s16_reduce_ir_l2_unaligned,   tie728_epilogue_ir_l2_s16, tie728_epilogue_ir_l2_s16_wm

/* LogSum (InnerReduce) */
tie728_ir_aligned_template   dl_tie728_s8_reduce_ir_log_sum_aligned,    tie728_init_s8_sum_accx,  tie728_step_s8_sum_accx,  tie728_step_ld_ip_s8_sum_accx,  tie728_epilogue_ir_log_sum_s8
tie728_ir_unaligned_template dl_tie728_s8_reduce_ir_log_sum_unaligned,  tie728_init_s8_sum_accx,  tie728_step_s8_sum_accx,  tie728_step_ld_ip_s8_sum_accx,  tie728_epilogue_ir_log_sum_s8
tie728_ir_aligned_template   dl_tie728_s16_reduce_ir_log_sum_aligned,   tie728_init_s16_sum_accx, tie728_step_s16_sum_accx, tie728_step_ld_ip_s16_sum_accx, tie728_epilogue_ir_log_sum_s16
tie728_ir_unaligned_template dl_tie728_s16_reduce_ir_log_sum_unaligned, tie728_init_s16_sum_accx, tie728_step_s16_sum_accx, tie728_step_ld_ip_s16_sum_accx, tie728_epilogue_ir_log_sum_s16

/* Max / Min (InnerReduce) */
tie728_ir_aligned_template   dl_tie728_s8_reduce_ir_max_aligned,    tie728_init_s8_minmax,  tie728_step_s8_max,  tie728_step_ld_ip_s8_max,  tie728_epilogue_ir_max_s8
tie728_ir_unaligned_template dl_tie728_s8_reduce_ir_max_unaligned,  tie728_init_s8_minmax,  tie728_step_s8_max,  tie728_step_ld_ip_s8_max,  tie728_epilogue_ir_max_s8
tie728_ir_aligned_template   dl_tie728_s16_reduce_ir_max_aligned,   tie728_init_s16_minmax, tie728_step_s16_max, tie728_step_ld_ip_s16_max, tie728_epilogue_ir_max_s16
tie728_ir_unaligned_template dl_tie728_s16_reduce_ir_max_unaligned, tie728_init_s16_minmax, tie728_step_s16_max, tie728_step_ld_ip_s16_max, tie728_epilogue_ir_max_s16

tie728_ir_aligned_template   dl_tie728_s8_reduce_ir_min_aligned,    tie728_init_s8_minmax,  tie728_step_s8_min,  tie728_step_ld_ip_s8_min,  tie728_epilogue_ir_min_s8
tie728_ir_unaligned_template dl_tie728_s8_reduce_ir_min_unaligned,  tie728_init_s8_minmax,  tie728_step_s8_min,  tie728_step_ld_ip_s8_min,  tie728_epilogue_ir_min_s8
tie728_ir_aligned_template   dl_tie728_s16_reduce_ir_min_aligned,   tie728_init_s16_minmax, tie728_step_s16_min, tie728_step_ld_ip_s16_min, tie728_epilogue_ir_min_s16
tie728_ir_unaligned_template dl_tie728_s16_reduce_ir_min_unaligned, tie728_init_s16_minmax, tie728_step_s16_min, tie728_step_ld_ip_s16_min, tie728_epilogue_ir_min_s16


/* ==========================================================================
 * Part 4: Unified InnerKeep 16B-Tile Templates & Kernels (Scheme B Watermark)
 * ========================================================================== */

.macro tie728_init_s8_sum_qacc
    ee.zero.qacc
.endm

.macro tie728_init_s16_sum_qacc
    ee.vcmp.eq.s16 q6, q4, q4
    ee.vsubs.s16 q6, q4, q6
    ee.zero.qacc
.endm

.macro tie728_init_sum_sq_qacc
    ee.zero.qacc
.endm

.macro tie728_init_ik_minmax
    l32i   a12, sp, 32          // >0 for full tile, -1 for tail tile
    movi.n a13, 15              // full tile: wm1 = 15
    bgez   a12, 1f
    l32i   a13, a4, 4           // c_remainder (1..15)
    addi   a13, a13, -1         // tail tile: wm1 = c_remainder - 1
1:
    neg    a12, a13
    ee.ld.128.usar.xp q0, a3, a13
    ee.vld.128.xp     q3, a3, a12
    ee.src.q          q3, q0, q3
.endm

.macro tie728_step_s8_sum_qacc q_in
    ee.vmulas.s8.qacc \q_in, q6
.endm

.macro tie728_step_s16_sum_qacc q_in
    ee.vmulas.s16.qacc \q_in, q6
.endm

.macro tie728_step_s8_l1_qacc q_in
    ee.vcmp.lt.s8 q5, \q_in, q4
    ee.orq        q5, q5, q6
    ee.vmulas.s8.qacc \q_in, q5
.endm

.macro tie728_step_s16_l1_qacc q_in
    ee.vcmp.lt.s16 q5, \q_in, q4
    ee.orq         q5, q5, q6
    ee.vmulas.s16.qacc \q_in, q5
.endm

.macro tie728_step_s8_sum_sq_qacc q_in
    ee.vmulas.s8.qacc \q_in, \q_in
.endm

.macro tie728_step_s16_sum_sq_qacc q_in
    ee.vmulas.s16.qacc \q_in, \q_in
.endm

/* Fused step + load (.ld.xp) macros for InnerKeep aligned (TIE728) */
.macro tie728_step_ld_xp_s8_sum_qacc q_ld, ptr, stride, q_in
    ee.vmulas.s8.qacc.ld.xp \q_ld, \ptr, \stride, \q_in, q6
.endm

.macro tie728_step_ld_xp_s16_sum_qacc q_ld, ptr, stride, q_in
    ee.vmulas.s16.qacc.ld.xp \q_ld, \ptr, \stride, \q_in, q6
.endm

.macro tie728_step_ld_xp_s8_l1_qacc q_ld, ptr, stride, q_in
    ee.vcmp.lt.s8 q5, \q_in, q4
    ee.orq        q5, q5, q6
    ee.vmulas.s8.qacc.ld.xp \q_ld, \ptr, \stride, \q_in, q5
.endm

.macro tie728_step_ld_xp_s16_l1_qacc q_ld, ptr, stride, q_in
    ee.vcmp.lt.s16 q5, \q_in, q4
    ee.orq         q5, q5, q6
    ee.vmulas.s16.qacc.ld.xp \q_ld, \ptr, \stride, \q_in, q5
.endm

.macro tie728_step_ld_xp_s8_sum_sq_qacc q_ld, ptr, stride, q_in
    ee.vmulas.s8.qacc.ld.xp \q_ld, \ptr, \stride, \q_in, \q_in
.endm

.macro tie728_step_ld_xp_s16_sum_sq_qacc q_ld, ptr, stride, q_in
    ee.vmulas.s16.qacc.ld.xp \q_ld, \ptr, \stride, \q_in, \q_in
.endm

/* Extract macros for InnerKeep direct output (SRCMB.QACC + round_half_up into q3) */
.macro tie728_extract_ik_qacc_s8
    l32i a11, a4, 8
    beqz a11, 1f
    bltz a11, 3f
    movi.n a12, 31
    blt  a11, a12, 5f
    mov.n a11, a12
5:
    movi a12, 257
    ee.movi.32.q q3, a12, 0
    ee.movi.32.q q3, a12, 1
    ee.movi.32.q q3, a12, 2
    ee.movi.32.q q3, a12, 3
    movi.n a12, 16
    wsr.sar a12
    ee.vsl.32 q5, q3
    ee.orq    q5, q5, q3
    addi a12, a11, -1
    ee.srcmb.s8.qacc q3, a12, 0
    movi.n a12, 1
    ee.movi.32.q q3, a12, 0
    ee.vsmulas.s8.qacc q5, q3, 0
    ee.srcmb.s8.qacc q3, a12, 0
    j 2f
3:
    movi.n a12, 0
    ee.srcmb.s8.qacc q3, a12, 0
    neg  a11, a11
    movi.n a12, 8
    blt  a11, a12, 4f
    mov.n a11, a12
4:
    ee.vadds.s8 q3, q3, q3
    addi a11, a11, -1
    bnez a11, 4b
    j 2f
1:
    ee.srcmb.s8.qacc q3, a11, 0
2:
.endm

.macro tie728_extract_ik_qacc_s16
    l32i a11, a4, 8
    beqz a11, 1f
    bltz a11, 3f
    movi a12, 40
    blt  a11, a12, 5f
    mov.n a11, a12
5:
    movi.n a12, 1
    ee.movi.32.q q3, a12, 0
    ee.movi.32.q q3, a12, 1
    ee.movi.32.q q3, a12, 2
    ee.movi.32.q q3, a12, 3
    movi.n a12, 16
    wsr.sar a12
    ee.vsl.32 q5, q3
    ee.orq    q5, q5, q3
    addi a12, a11, -1
    ee.srcmb.s16.qacc q3, a12, 0
    movi.n a12, 1
    ee.movi.32.q q3, a12, 0
    ee.vsmulas.s16.qacc q5, q3, 0
    ee.srcmb.s16.qacc q3, a12, 0
    j 2f
3:
    movi.n a12, 0
    ee.srcmb.s16.qacc q3, a12, 0
    neg  a11, a11
    movi.n a12, 16
    blt  a11, a12, 4f
    mov.n a11, a12
4:
    ee.vadds.s16 q3, q3, q3
    addi a11, a11, -1
    bnez a11, 4b
    j 2f
1:
    ee.srcmb.s16.qacc q3, a11, 0
2:
.endm

.macro tie728_extract_ik_q3_noop
.endm

/* RUR.QACC + SRC unpack & accumulate into stack int32_t[16] at sp+48..111 for s8 watermark */
.macro tie728_flush_qacc_s8_sp
    s32i a8,  sp, 112
    s32i a9,  sp, 116
    s32i a10, sp, 120
    tie728_flush_qacc_s8_sp_half rur.qacc_l_0, rur.qacc_l_1, rur.qacc_l_2, rur.qacc_l_3, rur.qacc_l_4, 48
    tie728_flush_qacc_s8_sp_half rur.qacc_h_0, rur.qacc_h_1, rur.qacc_h_2, rur.qacc_h_3, rur.qacc_h_4, 80
    l32i a8,  sp, 112
    l32i a9,  sp, 116
    l32i a10, sp, 120
.endm

.macro tie728_extract_ik_wm_qacc_s8
    l32i   a11, a4, 8         // shift
    addi   a8,  sp, 48        // read ptr: int32_t acc[16]
    mov.n  a9,  a8            // write ptr: int8_t out[16] at sp+48..63
    movi.n a15, 16
    beqz   a11, 1f
    bltz   a11, 1f
    movi   a12, 32
    blt    a11, a12, 6f
    mov.n  a11, a12
6:
    addi   a12, a11, -1
    ssr    a12
    loopgtz a15, 2f
        l32i   a13, a8, 0
        sra    a13, a13
        /* round half up without (v + 1) int32 overflow at v == INT32_MAX */
        extui  a14, a13, 0, 1
        srai   a13, a13, 1
        add    a13, a13, a14
        clamps a13, a13, 7
        s8i    a13, a9, 0
        addi   a8,  a8, 4
        addi   a9,  a9, 1
2:
    addi   a11, sp, 48
    ee.vld.128.ip q3, a11, 0
    j      5f
1:
    loopgtz a15, 3f
        l32i   a13, a8, 0
        clamps a13, a13, 7
        s8i    a13, a9, 0
        addi   a8,  a8, 4
        addi   a9,  a9, 1
3:
    addi   a12, sp, 48
    ee.vld.128.ip q3, a12, 0
    beqz   a11, 5f
    neg    a11, a11
    movi.n a12, 8
    blt    a11, a12, 4f
    mov.n  a11, a12
4:
    ee.vadds.s8 q3, q3, q3
    addi   a11, a11, -1
    bnez   a11, 4b
5:
.endm

.macro tie728_flush_qacc_s16_sp
    s32i a8,  sp, 112
    s32i a9,  sp, 116
    s32i a10, sp, 120
    tie728_flush_qacc_s16_sp_half rur.qacc_l_0, rur.qacc_l_1, rur.qacc_l_2, rur.qacc_l_3, rur.qacc_l_4, 48
    tie728_flush_qacc_s16_sp_half rur.qacc_h_0, rur.qacc_h_1, rur.qacc_h_2, rur.qacc_h_3, rur.qacc_h_4, 80
    l32i a8,  sp, 112
    l32i a9,  sp, 116
    l32i a10, sp, 120
.endm

.macro tie728_extract_ik_wm_qacc_s16
    l32i   a11, a4, 8         // shift
    addi   a8,  sp, 48        // read ptr: int64_t acc[8] at sp+48..111
    mov.n  a9,  a8            // write ptr: int16_t out[8] at sp+48..63
    movi.n a15, 8
    beqz   a11, 4f
    bltz   a11, 4f
    movi   a12, 64
    blt    a11, a12, 0f
    mov.n  a11, a12
0:
    addi   a12, a11, -1
    ssr    a12
    loopgtz a15, 3f
        l32i   a10, a8, 0
        l32i   a13, a8, 4
        bbci   a12, 5, 1f
        mov.n  a10, a13
        srai   a13, a13, 31
1:
        extui  a14, a12, 0, 5
        beqz   a14, 2f
        src    a10, a13, a10
        sra    a13, a13
2:
        srai   a14, a10, 31
        beq    a13, a14, 7f
        srai   a10, a13, 31
        movi   a14, 0x10000
        xor    a10, a10, a14
7:
        /* round half up without (v + 1) int32 overflow at v == INT32_MAX */
        extui  a14, a10, 0, 1
        srai   a10, a10, 1
        add    a10, a10, a14
        clamps a10, a10, 15
        s16i   a10, a9, 0
        addi   a8,  a8, 8
        addi   a9,  a9, 2
3:
    addi   a11, sp, 48
    ee.vld.128.ip q3, a11, 0
    j      6f
4:
    loopgtz a15, 5f
        l32i   a10, a8, 0
        l32i   a13, a8, 4
        srai   a14, a10, 31
        beq    a13, a14, 8f
        srai   a10, a13, 31
        movi   a14, 0x10000
        xor    a10, a10, a14
8:
        clamps a10, a10, 15
        s16i   a10, a9, 0
        addi   a8,  a8, 8
        addi   a9,  a9, 2
5:
    addi   a12, sp, 48
    ee.vld.128.ip q3, a12, 0
    beqz   a11, 6f
    neg    a11, a11
    movi.n a12, 16
    blt    a11, a12, 9f
    mov.n  a11, a12
9:
    ee.vadds.s16 q3, q3, q3
    addi   a11, a11, -1
    bnez   a11, 9b
6:
.endm

.macro tie728_extract_ik_wm_mean_s8
    lsi    f2,  a4, 120       // div_scale
    movi   a12, 0x3f000000
    wfr    f9,  a12           // 0.5f
    addi   a8,  sp, 48        // read ptr: int32_t acc[16]
    mov.n  a9,  a8            // write ptr: int8_t out[16] at sp+48..63
    movi.n a15, 16
    loopgtz a15, 1f
        l32i   a13, a8, 0
        tie728_mean_div_round a13, a13
        clamps a13, a13, 7
        s8i    a13, a9, 0
        addi   a8,  a8, 4
        addi   a9,  a9, 1
1:
    addi   a11, sp, 48
    ee.vld.128.ip q3, a11, 0
.endm

.macro tie728_extract_ik_mean_s8_half rur0, rur1, rur2, rur3, rur4, base_off
    \rur0 a8
    \rur1 a9
    \rur2 a10
    \rur3 a11
    \rur4 a12

    slli a13, a8, 12
    srai a13, a13, 12
    s32i a13, sp, (\base_off + 0)

    ssai 20
    src  a13, a9, a8
    slli a13, a13, 12
    srai a13, a13, 12
    s32i a13, sp, (\base_off + 4)

    slli a13, a9, 4
    srai a13, a13, 12
    s32i a13, sp, (\base_off + 8)

    ssai 28
    src  a13, a10, a9
    slli a13, a13, 12
    srai a13, a13, 12
    s32i a13, sp, (\base_off + 12)

    ssai 16
    src  a13, a11, a10
    slli a13, a13, 12
    srai a13, a13, 12
    s32i a13, sp, (\base_off + 16)

    slli a13, a11, 8
    srai a13, a13, 12
    s32i a13, sp, (\base_off + 20)

    ssai 24
    src  a13, a12, a11
    slli a13, a13, 12
    srai a13, a13, 12
    s32i a13, sp, (\base_off + 24)

    srai a13, a12, 12
    s32i a13, sp, (\base_off + 28)
.endm

.macro tie728_extract_ik_mean_s8
    tie728_extract_ik_mean_s8_half rur.qacc_l_0, rur.qacc_l_1, rur.qacc_l_2, rur.qacc_l_3, rur.qacc_l_4, 48
    tie728_extract_ik_mean_s8_half rur.qacc_h_0, rur.qacc_h_1, rur.qacc_h_2, rur.qacc_h_3, rur.qacc_h_4, 80
    tie728_extract_ik_wm_mean_s8
.endm

/* 4 x 40-bit QACC lanes -> 4 x (lo, hi) pairs at sp+base_off..+31. */
.macro tie728_extract_ik_mean_s16_half rur0, rur1, rur2, rur3, rur4, base_off
    \rur0 a8
    \rur1 a9
    \rur2 a10
    \rur3 a11
    \rur4 a12

    s32i a8, sp, (\base_off + 0)
    slli a13, a9, 24
    srai a13, a13, 24
    s32i a13, sp, (\base_off + 4)

    ssai 8
    src  a13, a10, a9
    s32i a13, sp, (\base_off + 8)
    slli a13, a10, 16
    srai a13, a13, 24
    s32i a13, sp, (\base_off + 12)

    ssai 16
    src  a13, a11, a10
    s32i a13, sp, (\base_off + 16)
    slli a13, a11, 8
    srai a13, a13, 24
    s32i a13, sp, (\base_off + 20)

    ssai 24
    src  a13, a12, a11
    s32i a13, sp, (\base_off + 24)
    srai a13, a12, 24
    s32i a13, sp, (\base_off + 28)
.endm

.macro tie728_extract_ik_mean_s16
    tie728_extract_ik_mean_s16_half rur.qacc_l_0, rur.qacc_l_1, rur.qacc_l_2, rur.qacc_l_3, rur.qacc_l_4, 48
    tie728_extract_ik_mean_s16_half rur.qacc_h_0, rur.qacc_h_1, rur.qacc_h_2, rur.qacc_h_3, rur.qacc_h_4, 80
    lsi    f2,  a4, 120
    movi   a12, 0x3f000000
    wfr    f9,  a12
    movi   a12, 0x4f800000       // 2^32
    wfr    f11, a12
    addi   a8,  sp, 48
    mov.n  a9,  a8
    movi.n a15, 8
    loopgtz a15, 1f
        l32i    a13, a8, 0
        l32i    a14, a8, 4
        srai    a15, a13, 31
        sub     a14, a14, a15
        float.s f1,  a13, 0
        float.s f10, a14, 0
        maddn.s f1,  f10, f11
        tie728_mean_div_round_f a13
        clamps  a13, a13, 15
        s16i    a13, a9, 0
        addi    a8,  a8, 8
        addi    a9,  a9, 2
1:
    addi   a11, sp, 48
    ee.vld.128.ip q3, a11, 0
.endm

.macro tie728_extract_ik_wm_l2_s8
    lsi    f8,  a4, 120          // 2^(in_exp - out_exp)
    movi   a12, 0x3f000000
    wfr    f9,  a12              // 0.5f
    addi   a8,  sp, 48           // read ptr: uint32_t acc[16]
    mov.n  a9,  a8               // write ptr: int8_t out[16] at sp+48..63
    movi.n a15, 16
    l32i   a12, sp, 32           // >0 for full tile, -1 for tail tile
    bgez   a12, 1f
    l32i   a15, a4, 4            // c_remainder (1..15)
1:
2:
    l32i     a13, a8, 0
    ufloat.s f1,  a13, 0
    tie728_l2_sqrt_round_f a13
    clamps   a13, a13, 7
    s8i      a13, a9, 0
    addi     a8,  a8, 4
    addi     a9,  a9, 1
    addi     a15, a15, -1
    bnez     a15, 2b
    addi   a11, sp, 48
    ee.vld.128.ip q3, a11, 0
.endm

.macro tie728_extract_ik_l2_s8
    tie728_extract_ik_mean_s8_half rur.qacc_l_0, rur.qacc_l_1, rur.qacc_l_2, rur.qacc_l_3, rur.qacc_l_4, 48
    tie728_extract_ik_mean_s8_half rur.qacc_h_0, rur.qacc_h_1, rur.qacc_h_2, rur.qacc_h_3, rur.qacc_h_4, 80
    tie728_extract_ik_wm_l2_s8
.endm

.macro tie728_extract_ik_wm_l2_s16
    lsi    f8,  a4, 120          // 2^(in_exp - out_exp)
    movi   a12, 0x3f000000
    wfr    f9,  a12              // 0.5f
    movi   a12, 0x4f800000       // 2^32
    wfr    f11, a12
    addi   a8,  sp, 48           // read ptr: int64_t acc[8]
    mov.n  a9,  a8               // write ptr: int16_t out[8] at sp+48..63
    movi.n a15, 8
    l32i   a12, sp, 32           // >0 for full tile, -1 for tail tile
    bgez   a12, 1f
    l32i   a15, a4, 4            // c_remainder (2..14)
    srli   a15, a15, 1
1:
2:
    l32i    a13, a8, 0
    l32i    a14, a8, 4
    srai    a10, a13, 31
    sub     a14, a14, a10
    float.s f1,  a13, 0
    float.s f10, a14, 0
    maddn.s f1,  f10, f11
    tie728_l2_sqrt_round_f a13
    clamps  a13, a13, 15
    s16i    a13, a9, 0
    addi    a8,  a8, 8
    addi    a9,  a9, 2
    addi    a15, a15, -1
    bnez    a15, 2b
    addi   a11, sp, 48
    ee.vld.128.ip q3, a11, 0
.endm

.macro tie728_extract_ik_l2_s16
    tie728_extract_ik_mean_s16_half rur.qacc_l_0, rur.qacc_l_1, rur.qacc_l_2, rur.qacc_l_3, rur.qacc_l_4, 48
    tie728_extract_ik_mean_s16_half rur.qacc_h_0, rur.qacc_h_1, rur.qacc_h_2, rur.qacc_h_3, rur.qacc_h_4, 80
    tie728_extract_ik_wm_l2_s16
.endm

.macro tie728_extract_ik_wm_log_sum_s8
    s32i   a5, sp, 180
    s32i   a6, sp, 184
    s32i   a7, sp, 188
    addi   a5, sp, 48            // read ptr: int32_t acc[16]
    mov.n  a6, a5                // write ptr: int8_t out[16] at sp+48..63
    movi.n a7, 16
    l32i   a12, sp, 32           // >0 for full tile, -1 for tail tile
    bgez   a12, 1f
    l32i   a7, a4, 4             // c_remainder (1..15)
1:
2:
    l32i   a10, a5, 0
    srai   a11, a10, 31
    mov.n  a12, a4
    movi   a8, dl_reduce_logsum_epilogue_s8
    callx8 a8
    s8i    a10, a6, 0
    addi   a5, a5, 4
    addi   a6, a6, 1
    addi   a7, a7, -1
    bnez   a7, 2b
    l32i   a5, sp, 180
    l32i   a6, sp, 184
    l32i   a7, sp, 188
    ee.zero.q q4
    ee.vcmp.eq.s8 q6, q4, q4
    ee.vsubs.s8 q6, q4, q6
    addi   a11, sp, 48
    ee.vld.128.ip q3, a11, 0
.endm

.macro tie728_extract_ik_log_sum_s8
    tie728_extract_ik_mean_s8_half rur.qacc_l_0, rur.qacc_l_1, rur.qacc_l_2, rur.qacc_l_3, rur.qacc_l_4, 48
    tie728_extract_ik_mean_s8_half rur.qacc_h_0, rur.qacc_h_1, rur.qacc_h_2, rur.qacc_h_3, rur.qacc_h_4, 80
    tie728_extract_ik_wm_log_sum_s8
.endm

.macro tie728_extract_ik_log_sum_s16
    tie728_extract_ik_mean_s16_half rur.qacc_l_0, rur.qacc_l_1, rur.qacc_l_2, rur.qacc_l_3, rur.qacc_l_4, 48
    tie728_extract_ik_mean_s16_half rur.qacc_h_0, rur.qacc_h_1, rur.qacc_h_2, rur.qacc_h_3, rur.qacc_h_4, 80
    s32i   a5, sp, 180
    s32i   a6, sp, 184
    s32i   a7, sp, 188
    addi   a5, sp, 48            // read ptr: int64_t acc[8]
    mov.n  a6, a5                // write ptr: int16_t out[8] at sp+48..63
    movi.n a7, 8
    l32i   a12, sp, 32           // >0 for full tile, -1 for tail tile
    bgez   a12, 1f
    l32i   a7, a4, 4             // c_remainder (2..14)
    srli   a7, a7, 1
1:
2:
    l32i   a10, a5, 0
    l32i   a11, a5, 4
    mov.n  a12, a4
    movi   a8, dl_reduce_logsum_epilogue_s16
    callx8 a8
    s16i   a10, a6, 0
    addi   a5, a5, 8
    addi   a6, a6, 2
    addi   a7, a7, -1
    bnez   a7, 2b
    l32i   a5, sp, 180
    l32i   a6, sp, 184
    l32i   a7, sp, 188
    ee.zero.q q4
    ee.vcmp.eq.s8 q6, q4, q4
    ee.vsubs.s8 q6, q4, q6
    addi   a11, sp, 48
    ee.vld.128.ip q3, a11, 0
.endm

.macro tie728_ik_run_rows count_reg, step_macro, step_ld_xp_macro, is_aligned, done_lbl
.if \is_aligned
    ee.vld.128.xp q0, a5, a7
    addi a11, \count_reg, -1
    beqz a11, .Likk_last1\@
    ee.vld.128.xp q1, a5, a7
    addi a11, a11, -1
    srli a12, a11, 1
    loopgtz a12, .Likk_rem\@
        \step_ld_xp_macro q0, a5, a7, q0
        \step_ld_xp_macro q1, a5, a7, q1
.Likk_rem\@:
    bbci a11, 0, .Likk_last2\@
    \step_ld_xp_macro q0, a5, a7, q0
.Likk_last2\@:
    \step_macro q0
    \step_macro q1
    j    \done_lbl
.Likk_last1\@:
    \step_macro q0
\done_lbl:
.else
    l32i   a12, sp, 32          // >0 for full tile, -1 for tail tile
    movi.n a13, 15              // full tile: wm1 = 15
    bgez   a12, 1f
    l32i   a13, a4, 4           // c_remainder (1..15)
    addi   a13, a13, -1         // tail tile: wm1 = c_remainder - 1
1:
    sub    a11, a7, a13         // step2 = row_stride - wm1
    loopgtz \count_reg, \done_lbl
        ee.ld.128.usar.xp q0, a5, a13
        ee.vld.128.xp     q2, a5, a11
        ee.src.q          q0, q0, q2
        \step_macro q0
\done_lbl:
.endif
.endm

.macro tie728_ik_wm_tile_eval init_macro, step_macro, step_ld_xp_macro, flush_macro, extract_fast_macro, extract_wm_macro, kmax, is_aligned
    l32i a3,  sp, 36
    \init_macro
    l32i a14, a4, 124         // red_count
    movi a15, \kmax
    blt  a15, a14, .Lwm_init\@
    tie728_odo_init
.Lfast_seg\@:
    mov.n a5, a3
    tie728_ik_run_rows a6, \step_macro, \step_ld_xp_macro, \is_aligned, .Lfast_rows_done\@
    tie728_odo_step .Lfast_seg\@
    \extract_fast_macro
    j    .Ltile_eval_done\@

.Lwm_init\@:
    addi a11, sp, 48
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 0
    s32i a15, sp, 44          // 44(sp) = cap = kmax
    tie728_odo_init
.Lwm_seg\@:
    mov.n a5, a3
    l32i a6,  a4, 12          // rem = rows
.Lwm_chunk\@:
    l32i a14, sp, 44          // cap
    blt  a14, a6, .Lwm_split\@
    tie728_ik_run_rows a6, \step_macro, \step_ld_xp_macro, \is_aligned, .Lwm_rem_done\@
    sub  a14, a14, a6         // cap -= rem
    beqz a14, .Lwm_flush_exact\@
    s32i a14, sp, 44
    j    .Lwm_seg_done\@
.Lwm_split\@:
    tie728_ik_run_rows a14, \step_macro, \step_ld_xp_macro, \is_aligned, .Lwm_cap_done\@
    sub  a6,  a6, a14         // rem -= cap
    \flush_macro
    ee.zero.qacc
    movi a14, \kmax
    s32i a14, sp, 44
    j    .Lwm_chunk\@
.Lwm_flush_exact\@:
    \flush_macro
    ee.zero.qacc
    movi a14, \kmax
    s32i a14, sp, 44
.Lwm_seg_done\@:
    tie728_odo_step .Lwm_seg\@
    l32i a14, sp, 44
    movi a15, \kmax
    beq  a14, a15, .Lwm_extract\@
    \flush_macro
.Lwm_extract\@:
    l32i a6,  a4, 12          // restore a6 = rows for next tile
    \extract_wm_macro
.Ltile_eval_done\@:
.endm

/* 1a. Full-Row Aligned InnerKeep Direct-Output Template for QACC ops (s16 sum/mean/l1) */
.macro tie728_ik_qacc_aligned_template fname, init_macro, step_macro, step_ld_xp_macro, extract_macro
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    tie728_keep_init
.Lkeep_slice\@:
    l32i a2,  sp, 128
    l32i a3,  sp, 132
    l32i a11, a4, 0           // c_div_x (>= 1)
    s32i a11, sp, 32          // 32(sp) = remaining full tiles
    s32i a3,  sp, 36          // 36(sp) = current tile col_base
    l32i a6,  a4, 12          // rows (>= 1)
    l32i a7,  a4, 16          // row_stride (multiple of 16)
.Ltile_loop\@:
    l32i a3,  sp, 36
    \init_macro
    tie728_odo_init
.Lseg_loop\@:
    mov.n a5, a3
    tie728_ik_run_rows a6, \step_macro, \step_ld_xp_macro, 1, .Lal_done\@
    tie728_odo_step .Lseg_loop\@
    \extract_macro
    ee.vst.128.ip q3, a2, 16
    l32i a3,  sp, 36
    l32i a11, sp, 32
    addi a3,  a3, 16
    addi a11, a11, -1
    s32i a3,  sp, 36
    s32i a11, sp, 32
    bnez a11, .Ltile_loop\@
    tie728_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

/* 1b. Full-Row Aligned InnerKeep Direct-Output Template for MinMax ops */
.macro tie728_ik_out_aligned_template fname, init_macro, step_macro, extract_macro
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    tie728_keep_init
.Lkeep_slice\@:
    l32i a2,  sp, 128
    l32i a3,  sp, 132
    l32i a11, a4, 0           // c_div_x (>= 1)
    s32i a11, sp, 32          // 32(sp) = remaining full tiles
    s32i a3,  sp, 36          // 36(sp) = current tile col_base
    l32i a6,  a4, 12          // rows (>= 1)
    l32i a7,  a4, 16          // row_stride (multiple of 16)
.Ltile_loop\@:
    l32i a3,  sp, 36
    \init_macro
    tie728_odo_init
.Lseg_loop\@:
    mov.n a5, a3
    loopgtz a6, .Lal_done\@
        ee.vld.128.xp q0, a5, a7
        \step_macro q0
.Lal_done\@:
    tie728_odo_step .Lseg_loop\@
    \extract_macro
    ee.vst.128.ip q3, a2, 16
    l32i a3,  sp, 36
    l32i a11, sp, 32
    addi a3,  a3, 16
    addi a11, a11, -1
    s32i a3,  sp, 36
    s32i a11, sp, 32
    bnez a11, .Ltile_loop\@
    tie728_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

/* 1c. Full-Row Aligned InnerKeep Dual-Path Watermark Template */
.macro tie728_ik_wm_aligned_template fname, init_macro, step_macro, step_ld_xp_macro, flush_macro, extract_fast_macro, extract_wm_macro, kmax
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    tie728_keep_init
.Lkeep_slice\@:
    l32i a2,  sp, 128
    l32i a3,  sp, 132
    l32i a11, a4, 0           // c_div_x (>= 1)
    s32i a11, sp, 32          // 32(sp) = remaining full tiles
    s32i a3,  sp, 36          // 36(sp) = current tile col_base
    l32i a6,  a4, 12          // rows (>= 1)
    l32i a7,  a4, 16          // row_stride (multiple of 16)
.Ltile_loop\@:
    tie728_ik_wm_tile_eval \init_macro, \step_macro, \step_ld_xp_macro, \flush_macro, \extract_fast_macro, \extract_wm_macro, \kmax, 1
    ee.vst.128.ip q3, a2, 16
    l32i a3,  sp, 36
    l32i a11, sp, 32
    addi a3,  a3, 16
    addi a11, a11, -1
    s32i a3,  sp, 36
    s32i a11, sp, 32
    bnez a11, .Ltile_loop\@
    tie728_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

/* Zero-RMW exact byte-store helper for unaligned InnerKeep tail tiles (1..15 bytes).
 * a2: arbitrary byte-aligned dst ptr, a11: count in [1..15], q3[0..count-1]: data, a0: return addr.
 * Uses ESP32-S3 hardware unaligned s32i/s16i (XCHAL_UNALIGNED_STORE_HW = 1), no RMW, dual-core safe.
 * Clobbers: a2 (advanced by count), a12 (preserves a4, a11, sp, q3, q4, q6).
 */
    .section .text.dl_tie728_reduce_store_exact, "ax", @progbits
    .align 4
dl_tie728_reduce_store_exact:
    bbci  a11, 3, .Ls3_red_st_0_7
    ee.movi.32.a q3, a12, 0
    s32i  a12, a2, 0
    ee.movi.32.a q3, a12, 1
    s32i  a12, a2, 4
    addi  a2, a2, 8
    bbci  a11, 2, .Ls3_red_st_w2
    ee.movi.32.a q3, a12, 2
    s32i  a12, a2, 0
    addi  a2, a2, 4
    ee.movi.32.a q3, a12, 3
    j     .Ls3_red_st_sub4
.Ls3_red_st_w2:
    ee.movi.32.a q3, a12, 2
    j     .Ls3_red_st_sub4
.Ls3_red_st_0_7:
    bbci  a11, 2, .Ls3_red_st_w0
    ee.movi.32.a q3, a12, 0
    s32i  a12, a2, 0
    addi  a2, a2, 4
    ee.movi.32.a q3, a12, 1
.Ls3_red_st_sub4:
    bbci  a11, 1, .Ls3_red_st_b1
    s16i  a12, a2, 0
    addi  a2, a2, 2
    extui a12, a12, 16, 8
.Ls3_red_st_b1:
    bbci  a11, 0, .Ls3_red_st_ret
    s8i   a12, a2, 0
    addi  a2, a2, 1
.Ls3_red_st_ret:
    ret.n
.Ls3_red_st_w0:
    ee.movi.32.a q3, a12, 0
    bbci  a11, 1, .Ls3_red_st_b1
    s16i  a12, a2, 0
    addi  a2, a2, 2
    extui a12, a12, 16, 8
    bbci  a11, 0, .Ls3_red_st_ret
    s8i   a12, a2, 0
    addi  a2, a2, 1
    ret.n
    .size dl_tie728_reduce_store_exact, .-dl_tie728_reduce_store_exact

/* 2a. Full-Row Unaligned Zero-RMW InnerKeep Direct-Output Template (s16 & minmax) */
.macro tie728_ik_out_unaligned_template fname, init_macro, step_macro, extract_macro
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    tie728_keep_init
.Lkeep_slice\@:
    l32i a2,  sp, 128
    l32i a3,  sp, 132
    l32i a11, a4, 0           // c_div_x
    bnez a11, 1f
    movi.n a11, -1            // if c_div_x == 0, start directly on tail tile
1:
    s32i a11, sp, 32          // 32(sp) = >0 for full tiles, -1 for tail tile
    s32i a3,  sp, 36          // 36(sp) = current tile col_base
    l32i a6,  a4, 12          // rows (>= 1)
    l32i a7,  a4, 16          // row_stride
    extui a12, a2, 0, 4       // a12 = out_off (0..15); 0 enables 16B vst.128.ip on full tiles
    s32i a12, sp, 40          // 40(sp) = out_off
.Ltile_loop\@:
    l32i a3,  sp, 36
    \init_macro
    tie728_odo_init
.Lseg_loop\@:
    mov.n a5, a3
    tie728_ik_run_rows a6, \step_macro, tie728_extract_ik_q3_noop, 0, .Lseg_done\@
    tie728_odo_step .Lseg_loop\@
    \extract_macro
    l32i a11, sp, 32
    bltz a11, .Ltail_extract_done\@
    l32i a12, sp, 40          // out_off
    beqz a12, .Lal_store\@
    ee.movi.32.a q3, a12, 0
    s32i a12, a2, 0
    ee.movi.32.a q3, a12, 1
    s32i a12, a2, 4
    ee.movi.32.a q3, a12, 2
    s32i a12, a2, 8
    ee.movi.32.a q3, a12, 3
    s32i a12, a2, 12
    addi a2,  a2, 16
    j    .Ltile_next\@
.Lal_store\@:
    ee.vst.128.ip q3, a2, 16
.Ltile_next\@:
    l32i a3,  sp, 36
    l32i a11, sp, 32
    addi a3,  a3, 16
    addi a11, a11, -1
    s32i a3,  sp, 36
    s32i a11, sp, 32
    bnez a11, .Ltile_loop\@
    l32i a11, a4, 4           // c_remainder (0..15)
    beqz a11, .Ldone\@
    movi.n a11, -1
    s32i a11, sp, 32
    j    .Ltile_loop\@
.Ltail_extract_done\@:
    l32i a11, a4, 4           // c_remainder (1..15)
    s32i a0,  sp, 176
    call0 dl_tie728_reduce_store_exact
    l32i a0,  sp, 176
.Ldone\@:
    tie728_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

/* 2b. Full-Row Unaligned Zero-RMW InnerKeep Dual-Path Watermark Template */
.macro tie728_ik_wm_unaligned_template fname, init_macro, step_macro, flush_macro, extract_fast_macro, extract_wm_macro, kmax
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    tie728_keep_init
.Lkeep_slice\@:
    l32i a2,  sp, 128
    l32i a3,  sp, 132
    l32i a11, a4, 0           // c_div_x
    bnez a11, 1f
    movi.n a11, -1            // if c_div_x == 0, start directly on tail tile
1:
    s32i a11, sp, 32          // 32(sp) = >0 for full tiles, -1 for tail tile
    s32i a3,  sp, 36          // 36(sp) = current tile col_base
    l32i a6,  a4, 12          // rows (>= 1)
    l32i a7,  a4, 16          // row_stride
    extui a12, a2, 0, 4       // a12 = out_off (0..15); 0 enables 16B vst.128.ip on full tiles
    s32i a12, sp, 40          // 40(sp) = out_off
.Ltile_loop\@:
    tie728_ik_wm_tile_eval \init_macro, \step_macro, tie728_extract_ik_q3_noop, \flush_macro, \extract_fast_macro, \extract_wm_macro, \kmax, 0
    l32i a11, sp, 32
    bltz a11, .Ltail_extract_done\@
    l32i a12, sp, 40          // out_off
    beqz a12, .Lal_store\@
    ee.movi.32.a q3, a12, 0
    s32i a12, a2, 0
    ee.movi.32.a q3, a12, 1
    s32i a12, a2, 4
    ee.movi.32.a q3, a12, 2
    s32i a12, a2, 8
    ee.movi.32.a q3, a12, 3
    s32i a12, a2, 12
    addi a2,  a2, 16
    j    .Ltile_next\@
.Lal_store\@:
    ee.vst.128.ip q3, a2, 16
.Ltile_next\@:
    l32i a3,  sp, 36
    l32i a11, sp, 32
    addi a3,  a3, 16
    addi a11, a11, -1
    s32i a3,  sp, 36
    s32i a11, sp, 32
    bnez a11, .Ltile_loop\@
    l32i a11, a4, 4           // c_remainder (0..15)
    beqz a11, .Ldone\@
    movi.n a11, -1
    s32i a11, sp, 32
    j    .Ltile_loop\@
.Ltail_extract_done\@:
    l32i a11, a4, 4           // c_remainder (1..15)
    s32i a0,  sp, 176
    call0 dl_tie728_reduce_store_exact
    l32i a0,  sp, 176
.Ldone\@:
    tie728_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

/* Sum (InnerKeep) */
tie728_ik_wm_aligned_template   dl_tie728_s8_reduce_ik_sum_aligned,    tie728_init_s8_sum_qacc,  tie728_step_s8_sum_qacc,     tie728_step_ld_xp_s8_sum_qacc,     tie728_flush_qacc_s8_sp,  tie728_extract_ik_qacc_s8,  tie728_extract_ik_wm_qacc_s8,  4094
tie728_ik_wm_unaligned_template dl_tie728_s8_reduce_ik_sum_unaligned,  tie728_init_s8_sum_qacc,  tie728_step_s8_sum_qacc,     tie728_flush_qacc_s8_sp,  tie728_extract_ik_qacc_s8,  tie728_extract_ik_wm_qacc_s8,  4094
tie728_ik_qacc_aligned_template dl_tie728_s16_reduce_ik_sum_aligned,   tie728_init_s16_sum_qacc, tie728_step_s16_sum_qacc,    tie728_step_ld_xp_s16_sum_qacc,    tie728_extract_ik_qacc_s16
tie728_ik_out_unaligned_template dl_tie728_s16_reduce_ik_sum_unaligned, tie728_init_s16_sum_qacc, tie728_step_s16_sum_qacc,   tie728_extract_ik_qacc_s16

/* Mean (InnerKeep) */
tie728_ik_wm_aligned_template   dl_tie728_s8_reduce_ik_mean_aligned,    tie728_init_s8_sum_qacc,  tie728_step_s8_sum_qacc,     tie728_step_ld_xp_s8_sum_qacc,     tie728_flush_qacc_s8_sp,  tie728_extract_ik_mean_s8,  tie728_extract_ik_wm_mean_s8,  4094
tie728_ik_wm_unaligned_template dl_tie728_s8_reduce_ik_mean_unaligned,  tie728_init_s8_sum_qacc,  tie728_step_s8_sum_qacc,     tie728_flush_qacc_s8_sp,  tie728_extract_ik_mean_s8,  tie728_extract_ik_wm_mean_s8,  4094
tie728_ik_qacc_aligned_template dl_tie728_s16_reduce_ik_mean_aligned,   tie728_init_s16_sum_qacc, tie728_step_s16_sum_qacc,    tie728_step_ld_xp_s16_sum_qacc,    tie728_extract_ik_mean_s16
tie728_ik_out_unaligned_template dl_tie728_s16_reduce_ik_mean_unaligned, tie728_init_s16_sum_qacc, tie728_step_s16_sum_qacc,   tie728_extract_ik_mean_s16

/* L1 (InnerKeep) */
tie728_ik_wm_aligned_template   dl_tie728_s8_reduce_ik_l1_aligned,     tie728_init_s8_sum_qacc,  tie728_step_s8_l1_qacc,      tie728_step_ld_xp_s8_l1_qacc,      tie728_flush_qacc_s8_sp,  tie728_extract_ik_qacc_s8,  tie728_extract_ik_wm_qacc_s8,  4094
tie728_ik_wm_unaligned_template dl_tie728_s8_reduce_ik_l1_unaligned,   tie728_init_s8_sum_qacc,  tie728_step_s8_l1_qacc,      tie728_flush_qacc_s8_sp,  tie728_extract_ik_qacc_s8,  tie728_extract_ik_wm_qacc_s8,  4094
tie728_ik_qacc_aligned_template dl_tie728_s16_reduce_ik_l1_aligned,    tie728_init_s16_sum_qacc, tie728_step_s16_l1_qacc,     tie728_step_ld_xp_s16_l1_qacc,     tie728_extract_ik_qacc_s16
tie728_ik_out_unaligned_template dl_tie728_s16_reduce_ik_l1_unaligned,  tie728_init_s16_sum_qacc, tie728_step_s16_l1_qacc,    tie728_extract_ik_qacc_s16

/* SumSquare (InnerKeep) */
tie728_ik_wm_aligned_template   dl_tie728_s8_reduce_ik_sum_sq_aligned,    tie728_init_sum_sq_qacc,  tie728_step_s8_sum_sq_qacc,  tie728_step_ld_xp_s8_sum_sq_qacc,  tie728_flush_qacc_s8_sp,  tie728_extract_ik_qacc_s8,  tie728_extract_ik_wm_qacc_s8,  31
tie728_ik_wm_unaligned_template dl_tie728_s8_reduce_ik_sum_sq_unaligned,  tie728_init_sum_sq_qacc,  tie728_step_s8_sum_sq_qacc,  tie728_flush_qacc_s8_sp,  tie728_extract_ik_qacc_s8,  tie728_extract_ik_wm_qacc_s8,  31
tie728_ik_wm_aligned_template   dl_tie728_s16_reduce_ik_sum_sq_aligned,   tie728_init_sum_sq_qacc,  tie728_step_s16_sum_sq_qacc, tie728_step_ld_xp_s16_sum_sq_qacc, tie728_flush_qacc_s16_sp, tie728_extract_ik_qacc_s16, tie728_extract_ik_wm_qacc_s16, 511
tie728_ik_wm_unaligned_template dl_tie728_s16_reduce_ik_sum_sq_unaligned, tie728_init_sum_sq_qacc,  tie728_step_s16_sum_sq_qacc, tie728_flush_qacc_s16_sp, tie728_extract_ik_qacc_s16, tie728_extract_ik_wm_qacc_s16, 511

/* L2 (InnerKeep) */
tie728_ik_wm_aligned_template   dl_tie728_s8_reduce_ik_l2_aligned,        tie728_init_sum_sq_qacc,  tie728_step_s8_sum_sq_qacc,  tie728_step_ld_xp_s8_sum_sq_qacc,  tie728_flush_qacc_s8_sp,  tie728_extract_ik_l2_s8,    tie728_extract_ik_wm_l2_s8,    31
tie728_ik_wm_unaligned_template dl_tie728_s8_reduce_ik_l2_unaligned,      tie728_init_sum_sq_qacc,  tie728_step_s8_sum_sq_qacc,  tie728_flush_qacc_s8_sp,  tie728_extract_ik_l2_s8,    tie728_extract_ik_wm_l2_s8,    31
tie728_ik_wm_aligned_template   dl_tie728_s16_reduce_ik_l2_aligned,       tie728_init_sum_sq_qacc,  tie728_step_s16_sum_sq_qacc, tie728_step_ld_xp_s16_sum_sq_qacc, tie728_flush_qacc_s16_sp, tie728_extract_ik_l2_s16,   tie728_extract_ik_wm_l2_s16,   511
tie728_ik_wm_unaligned_template dl_tie728_s16_reduce_ik_l2_unaligned,     tie728_init_sum_sq_qacc,  tie728_step_s16_sum_sq_qacc, tie728_flush_qacc_s16_sp, tie728_extract_ik_l2_s16,   tie728_extract_ik_wm_l2_s16,   511

/* LogSum (InnerKeep) */
tie728_ik_wm_aligned_template    dl_tie728_s8_reduce_ik_log_sum_aligned,    tie728_init_s8_sum_qacc,  tie728_step_s8_sum_qacc,     tie728_step_ld_xp_s8_sum_qacc,     tie728_flush_qacc_s8_sp,  tie728_extract_ik_log_sum_s8, tie728_extract_ik_wm_log_sum_s8, 4094
tie728_ik_wm_unaligned_template  dl_tie728_s8_reduce_ik_log_sum_unaligned,  tie728_init_s8_sum_qacc,  tie728_step_s8_sum_qacc,     tie728_flush_qacc_s8_sp,  tie728_extract_ik_log_sum_s8, tie728_extract_ik_wm_log_sum_s8, 4094
tie728_ik_qacc_aligned_template  dl_tie728_s16_reduce_ik_log_sum_aligned,   tie728_init_s16_sum_qacc, tie728_step_s16_sum_qacc,    tie728_step_ld_xp_s16_sum_qacc,    tie728_extract_ik_log_sum_s16
tie728_ik_out_unaligned_template dl_tie728_s16_reduce_ik_log_sum_unaligned, tie728_init_s16_sum_qacc, tie728_step_s16_sum_qacc,   tie728_extract_ik_log_sum_s16

/* Max / Min (InnerKeep) */
tie728_ik_out_aligned_template   dl_tie728_s8_reduce_ik_max_aligned,    tie728_init_ik_minmax, tie728_step_s8_max,  tie728_extract_ik_q3_noop
tie728_ik_out_unaligned_template dl_tie728_s8_reduce_ik_max_unaligned,  tie728_init_ik_minmax, tie728_step_s8_max,  tie728_extract_ik_q3_noop
tie728_ik_out_aligned_template   dl_tie728_s16_reduce_ik_max_aligned,   tie728_init_ik_minmax, tie728_step_s16_max, tie728_extract_ik_q3_noop
tie728_ik_out_unaligned_template dl_tie728_s16_reduce_ik_max_unaligned, tie728_init_ik_minmax, tie728_step_s16_max, tie728_extract_ik_q3_noop

tie728_ik_out_aligned_template   dl_tie728_s8_reduce_ik_min_aligned,    tie728_init_ik_minmax, tie728_step_s8_min,  tie728_extract_ik_q3_noop
tie728_ik_out_unaligned_template dl_tie728_s8_reduce_ik_min_unaligned,  tie728_init_ik_minmax, tie728_step_s8_min,  tie728_extract_ik_q3_noop
tie728_ik_out_aligned_template   dl_tie728_s16_reduce_ik_min_aligned,   tie728_init_ik_minmax, tie728_step_s16_min, tie728_extract_ik_q3_noop
tie728_ik_out_unaligned_template dl_tie728_s16_reduce_ik_min_unaligned, tie728_init_ik_minmax, tie728_step_s16_min, tie728_extract_ik_q3_noop


/* ==========================================================================
 * Part 5: Cold s8 InnerKeep 64-bit Kernels (QACC Watermark -> 16 x int64)
 * Stack layout (frame_size = 432):
 *   [0..191]:   identical to hot InnerKeep templates
 *   [256..383]: 16 x int64 wide accumulators (16B-aligned via addmi sp, 256)
 *   [384..431]: 48B Xtensa windowed ABI save area (base + call8/call12 extra)
 * ========================================================================== */

.macro tie728_flush_qacc_s8_s64_sp
    s32i a8,  sp, 112
    s32i a9,  sp, 116
    s32i a10, sp, 120
    tie728_flush_qacc_s8_s64_sp_half rur.qacc_l_0, rur.qacc_l_1, rur.qacc_l_2, rur.qacc_l_3, rur.qacc_l_4, 256
    tie728_flush_qacc_s8_s64_sp_half rur.qacc_h_0, rur.qacc_h_1, rur.qacc_h_2, rur.qacc_h_3, rur.qacc_h_4, 320
    l32i a8,  sp, 112
    l32i a9,  sp, 116
    l32i a10, sp, 120
.endm

.macro tie728_extract_ik_wm64_qacc_s8
    l32i   a11, a4, 8         // shift
    addmi  a8,  sp, 256       // read ptr: int64_t acc[16] at sp+256..383
    addi   a9,  sp, 48        // write ptr: int8_t out[16] at sp+48..63
    movi.n a15, 16
    beqz   a11, 4f
    bltz   a11, 4f
    movi   a12, 64
    blt    a11, a12, 0f
    mov.n  a11, a12
0:
    addi   a12, a11, -1
    ssr    a12
    loopgtz a15, 3f
        l32i   a10, a8, 0
        l32i   a13, a8, 4
        bbci   a12, 5, 1f
        mov.n  a10, a13
        srai   a13, a13, 31
1:
        extui  a14, a12, 0, 5
        beqz   a14, 2f
        src    a10, a13, a10
        sra    a13, a13
2:
        srai   a14, a10, 31
        beq    a13, a14, 7f
        srai   a10, a13, 31
        movi   a14, 0x10000
        xor    a10, a10, a14
7:
        extui  a14, a10, 0, 1
        srai   a10, a10, 1
        add    a10, a10, a14
        clamps a10, a10, 7
        s8i    a10, a9, 0
        addi   a8,  a8, 8
        addi   a9,  a9, 1
3:
    addi   a11, sp, 48
    ee.vld.128.ip q3, a11, 0
    j      6f
4:
    loopgtz a15, 5f
        l32i   a10, a8, 0
        l32i   a13, a8, 4
        srai   a14, a10, 31
        beq    a13, a14, 8f
        srai   a10, a13, 31
        movi   a14, 0x10000
        xor    a10, a10, a14
8:
        clamps a10, a10, 7
        s8i    a10, a9, 0
        addi   a8,  a8, 8
        addi   a9,  a9, 1
5:
    addi   a12, sp, 48
    ee.vld.128.ip q3, a12, 0
    beqz   a11, 6f
    neg    a11, a11
    movi.n a12, 8
    blt    a11, a12, 9f
    mov.n  a11, a12
9:
    ee.vadds.s8 q3, q3, q3
    addi   a11, a11, -1
    bnez   a11, 9b
6:
.endm

.macro tie728_extract_ik_wm64_mean_s8
    lsi    f2,  a4, 120
    movi   a12, 0x3f000000
    wfr    f9,  a12
    movi   a12, 0x4f800000
    wfr    f11, a12
    addmi  a8,  sp, 256
    addi   a9,  sp, 48
    movi.n a15, 16
    loopgtz a15, 1f
        l32i    a13, a8, 0
        l32i    a14, a8, 4
        srai    a10, a13, 31
        sub     a14, a14, a10
        float.s f1,  a13, 0
        float.s f10, a14, 0
        maddn.s f1,  f10, f11
        tie728_mean_div_round_f a13
        clamps  a13, a13, 7
        s8i     a13, a9, 0
        addi    a8,  a8, 8
        addi    a9,  a9, 1
1:
    addi   a11, sp, 48
    ee.vld.128.ip q3, a11, 0
.endm

.macro tie728_extract_ik_wm64_l2_s8
    lsi    f8,  a4, 120
    movi   a12, 0x3f000000
    wfr    f9,  a12
    movi   a12, 0x4f800000
    wfr    f11, a12
    addmi  a8,  sp, 256
    addi   a9,  sp, 48
    movi.n a15, 16
    l32i   a12, sp, 32
    bgez   a12, 1f
    l32i   a15, a4, 4
1:
2:
    l32i    a13, a8, 0
    l32i    a14, a8, 4
    srai    a10, a13, 31
    sub     a14, a14, a10
    float.s f1,  a13, 0
    float.s f10, a14, 0
    maddn.s f1,  f10, f11
    tie728_l2_sqrt_round_f a13
    clamps  a13, a13, 7
    s8i     a13, a9, 0
    addi    a8,  a8, 8
    addi    a9,  a9, 1
    addi    a15, a15, -1
    bnez    a15, 2b
    addi   a11, sp, 48
    ee.vld.128.ip q3, a11, 0
.endm

.macro tie728_extract_ik_wm64_log_sum_s8
    s32i   a5, sp, 180
    s32i   a6, sp, 184
    s32i   a7, sp, 188
    addmi  a5, sp, 256
    addi   a6, sp, 48
    movi.n a7, 16
    l32i   a12, sp, 32
    bgez   a12, 1f
    l32i   a7, a4, 4
1:
2:
    l32i   a10, a5, 0
    l32i   a11, a5, 4
    mov.n  a12, a4
    movi   a8, dl_reduce_logsum_epilogue_s8
    callx8 a8
    s8i    a10, a6, 0
    addi   a5, a5, 8
    addi   a6, a6, 1
    addi   a7, a7, -1
    bnez   a7, 2b
    l32i   a5, sp, 180
    l32i   a6, sp, 184
    l32i   a7, sp, 188
    ee.zero.q q4
    ee.vcmp.eq.s8 q6, q4, q4
    ee.vsubs.s8 q6, q4, q6
    addi   a11, sp, 48
    ee.vld.128.ip q3, a11, 0
.endm

.macro tie728_ik_wm_s64_tile_eval init_macro, step_macro, step_ld_xp_macro, extract_wm_macro, kmax, is_aligned
    l32i a3, sp, 36
    \init_macro
    addmi a11, sp, 256
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 0
    movi a15, \kmax
    s32i a15, sp, 44
    tie728_odo_init
.Lwm_seg\@:
    mov.n a5, a3
    l32i a6, a4, 12
.Lwm_chunk\@:
    l32i a14, sp, 44
    blt  a14, a6, .Lwm_split\@
    tie728_ik_run_rows a6, \step_macro, \step_ld_xp_macro, \is_aligned, .Lwm_rem_done\@
    sub  a14, a14, a6
    beqz a14, .Lwm_flush_exact\@
    s32i a14, sp, 44
    j    .Lwm_seg_done\@
.Lwm_split\@:
    tie728_ik_run_rows a14, \step_macro, \step_ld_xp_macro, \is_aligned, .Lwm_cap_done\@
    sub  a6, a6, a14
    tie728_flush_qacc_s8_s64_sp
    ee.zero.qacc
    movi a14, \kmax
    s32i a14, sp, 44
    j    .Lwm_chunk\@
.Lwm_flush_exact\@:
    tie728_flush_qacc_s8_s64_sp
    ee.zero.qacc
    movi a14, \kmax
    s32i a14, sp, 44
.Lwm_seg_done\@:
    tie728_odo_step .Lwm_seg\@
    l32i a14, sp, 44
    movi a15, \kmax
    beq  a14, a15, .Lwm_extract\@
    tie728_flush_qacc_s8_s64_sp
.Lwm_extract\@:
    l32i a6, a4, 12
    \extract_wm_macro
.endm

.macro tie728_ik_wm_s64_aligned_template fname, init_macro, step_macro, step_ld_xp_macro, extract_wm_macro, kmax
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    tie728_keep_init 432
.Lkeep_slice\@:
    l32i a2,  sp, 128
    l32i a3,  sp, 132
    l32i a11, a4, 0
    s32i a11, sp, 32
    s32i a3,  sp, 36
    l32i a6,  a4, 12
    l32i a7,  a4, 16
.Ltile_loop\@:
    tie728_ik_wm_s64_tile_eval \init_macro, \step_macro, \step_ld_xp_macro, \extract_wm_macro, \kmax, 1
    ee.vst.128.ip q3, a2, 16
    l32i a3,  sp, 36
    l32i a11, sp, 32
    addi a3,  a3, 16
    addi a11, a11, -1
    s32i a3,  sp, 36
    s32i a11, sp, 32
    bnez a11, .Ltile_loop\@
    tie728_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

.macro tie728_ik_wm_s64_unaligned_template fname, init_macro, step_macro, extract_wm_macro, kmax
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    tie728_keep_init 432
.Lkeep_slice\@:
    l32i a2,  sp, 128
    l32i a3,  sp, 132
    l32i a11, a4, 0
    bnez a11, 1f
    movi.n a11, -1
1:
    s32i a11, sp, 32
    s32i a3,  sp, 36
    l32i a6,  a4, 12
    l32i a7,  a4, 16
    extui a12, a2, 0, 4
    s32i a12, sp, 40
.Ltile_loop\@:
    tie728_ik_wm_s64_tile_eval \init_macro, \step_macro, tie728_extract_ik_q3_noop, \extract_wm_macro, \kmax, 0
    l32i a11, sp, 32
    bltz a11, .Ltail_extract_done\@
    l32i a12, sp, 40
    beqz a12, .Lal_store\@
    ee.movi.32.a q3, a12, 0
    s32i a12, a2, 0
    ee.movi.32.a q3, a12, 1
    s32i a12, a2, 4
    ee.movi.32.a q3, a12, 2
    s32i a12, a2, 8
    ee.movi.32.a q3, a12, 3
    s32i a12, a2, 12
    addi a2,  a2, 16
    j    .Ltile_next\@
.Lal_store\@:
    ee.vst.128.ip q3, a2, 16
.Ltile_next\@:
    l32i a3,  sp, 36
    l32i a11, sp, 32
    addi a3,  a3, 16
    addi a11, a11, -1
    s32i a3,  sp, 36
    s32i a11, sp, 32
    bnez a11, .Ltile_loop\@
    l32i a11, a4, 4
    beqz a11, .Ldone\@
    movi.n a11, -1
    s32i a11, sp, 32
    j    .Ltile_loop\@
.Ltail_extract_done\@:
    l32i a11, a4, 4
    s32i a0,  sp, 176
    call0 dl_tie728_reduce_store_exact
    l32i a0,  sp, 176
.Ldone\@:
    tie728_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

/* Cold s8 InnerKeep 64-bit Instantiations (kmax = 4094 linear; 31 square) */
tie728_ik_wm_s64_aligned_template   dl_tie728_s8_reduce_ik_sum_aligned_s64,      tie728_init_s8_sum_qacc, tie728_step_s8_sum_qacc,    tie728_step_ld_xp_s8_sum_qacc,    tie728_extract_ik_wm64_qacc_s8,    4094
tie728_ik_wm_s64_unaligned_template dl_tie728_s8_reduce_ik_sum_unaligned_s64,    tie728_init_s8_sum_qacc, tie728_step_s8_sum_qacc,                                      tie728_extract_ik_wm64_qacc_s8,    4094
tie728_ik_wm_s64_aligned_template   dl_tie728_s8_reduce_ik_mean_aligned_s64,     tie728_init_s8_sum_qacc, tie728_step_s8_sum_qacc,    tie728_step_ld_xp_s8_sum_qacc,    tie728_extract_ik_wm64_mean_s8,    4094
tie728_ik_wm_s64_unaligned_template dl_tie728_s8_reduce_ik_mean_unaligned_s64,   tie728_init_s8_sum_qacc, tie728_step_s8_sum_qacc,                                      tie728_extract_ik_wm64_mean_s8,    4094
tie728_ik_wm_s64_aligned_template   dl_tie728_s8_reduce_ik_l1_aligned_s64,       tie728_init_s8_sum_qacc, tie728_step_s8_l1_qacc,     tie728_step_ld_xp_s8_l1_qacc,     tie728_extract_ik_wm64_qacc_s8,    4094
tie728_ik_wm_s64_unaligned_template dl_tie728_s8_reduce_ik_l1_unaligned_s64,     tie728_init_s8_sum_qacc, tie728_step_s8_l1_qacc,                                       tie728_extract_ik_wm64_qacc_s8,    4094
tie728_ik_wm_s64_aligned_template   dl_tie728_s8_reduce_ik_sum_sq_aligned_s64,   tie728_init_sum_sq_qacc, tie728_step_s8_sum_sq_qacc, tie728_step_ld_xp_s8_sum_sq_qacc, tie728_extract_ik_wm64_qacc_s8,    31
tie728_ik_wm_s64_unaligned_template dl_tie728_s8_reduce_ik_sum_sq_unaligned_s64, tie728_init_sum_sq_qacc, tie728_step_s8_sum_sq_qacc,                                   tie728_extract_ik_wm64_qacc_s8,    31
tie728_ik_wm_s64_aligned_template   dl_tie728_s8_reduce_ik_l2_aligned_s64,       tie728_init_sum_sq_qacc, tie728_step_s8_sum_sq_qacc, tie728_step_ld_xp_s8_sum_sq_qacc, tie728_extract_ik_wm64_l2_s8,      31
tie728_ik_wm_s64_unaligned_template dl_tie728_s8_reduce_ik_l2_unaligned_s64,     tie728_init_sum_sq_qacc, tie728_step_s8_sum_sq_qacc,                                   tie728_extract_ik_wm64_l2_s8,      31
tie728_ik_wm_s64_aligned_template   dl_tie728_s8_reduce_ik_log_sum_aligned_s64,  tie728_init_s8_sum_qacc, tie728_step_s8_sum_qacc,    tie728_step_ld_xp_s8_sum_qacc,    tie728_extract_ik_wm64_log_sum_s8, 4094
tie728_ik_wm_s64_unaligned_template dl_tie728_s8_reduce_ik_log_sum_unaligned_s64,tie728_init_s8_sum_qacc, tie728_step_s8_sum_qacc,                                      tie728_extract_ik_wm64_log_sum_s8, 4094
