/*
 * SIMD & FPU accelerated reduction kernels for ESP32-P4 (PIE V2).
 *
 * Includes:
 * 1. Self-contained 1-arg InnerReduce kernels (Sum, Mean, L1, SumSquare, Max, Min; aligned & unaligned).
 * 2. Self-contained 1-arg InnerKeep kernels (Sum, Mean, L1, SumSquare, Max, Min; aligned & unaligned).
 */

#include "dl_esp32p4_common.inc"

    .option push
    .option norvc

/* ==========================================================================
 * Part 1: Common Outer red_dims Odometer & Epilogue Macros for ReduceTaskArgs
 * ========================================================================== */

.macro esp32p4_keep_init frame_size=160
    addi sp, sp, -\frame_size // [0..31]: red_coord, [32..95]: 64B dump, [96..127]: saved s*, [128..159]: keep_coord, [160..]: optional s64
    mv   a2, a0
    esp.movx.r.cfg a1
    li   t1, -241
    and  a1, a1, t1
    ori  a1, a1, 0x60         // ROUND_MODE_HALF_EVEN (6 << 4)
    esp.movx.w.cfg a1
    sw   s2, 112(sp)
    sw   s3, 116(sp)
    sw   s4, 120(sp)
    sw   s5, 124(sp)
    lw   s2, 128(a2)          // s2 = output_element
    lw   s3, 132(a2)          // s3 = input_element
    lw   s4, 140(a2)          // s4 = keep_dims
    lw   t6, 20(a2)           // t6 = red_dims
    esp.zero.q q4
    esp.vcmp.eq.s8 q6, q4, q4
    esp.vsub.s8 q6, q4, q6
    beqz s4, .Lkeep_init_done\@
    lw   s5, 144(a2)          // s5 = keep_shape[0]
    li   t0, 1
    beq  s4, t0, .Lkeep_init_done\@
    sw   zero, 128(sp)
    sw   zero, 132(sp)
    sw   zero, 136(sp)
    sw   zero, 140(sp)
    sw   zero, 144(sp)
    sw   zero, 148(sp)
    sw   zero, 152(sp)
    sw   zero, 156(sp)
.Lkeep_init_done\@:
.endm

.macro esp32p4_keep_step slice_label, frame_size=160
    beqz s4, .Lkeep_done\@
    lw   t0, 136(a2)          // out_step_bytes
    add  s2, s2, t0
    li   t0, 1
    bne  s4, t0, .Lkeep_nd\@
    addi s5, s5, -1
    beqz s5, .Lkeep_done\@
    lw   t1, 176(a2)          // keep_stride[0]
    add  s3, s3, t1
    j    \slice_label
.Lkeep_nd\@:
    li   t0, 0
.Lkeep_d_loop\@:
    slli t1, t0, 2
    add  t2, sp, t1
    lw   t4, 128(t2)
    add  t5, a2, t1
    lw   a6, 144(t5)
    addi t4, t4, 1
    blt  t4, a6, .Lkeep_adv\@
    sw   zero, 128(t2)
    lw   a7, 208(t5)
    sub  s3, s3, a7
    addi t0, t0, 1
    blt  t0, s4, .Lkeep_d_loop\@
    j    .Lkeep_done\@
.Lkeep_adv\@:
    sw   t4, 128(t2)
    lw   a7, 176(t5)
    add  s3, s3, a7
    j    \slice_label
.Lkeep_done\@:
    lw   s2, 112(sp)
    lw   s3, 116(sp)
    lw   s4, 120(sp)
    lw   s5, 124(sp)
    addi sp, sp, \frame_size
    ret
.endm

.macro esp32p4_odo_init
    beqz t6, .Lodo_init_done\@
    lw   a6, 24(a2)
    lw   a7, 56(a2)
    li   t0, 1
    beq  t6, t0, .Lodo_init_done\@
    sw   zero, 0(sp)
    sw   zero, 4(sp)
    sw   zero, 8(sp)
    sw   zero, 12(sp)
    sw   zero, 16(sp)
    sw   zero, 20(sp)
    sw   zero, 24(sp)
    sw   zero, 28(sp)
.Lodo_init_done\@:
.endm

.macro esp32p4_odo_step loop_label
    beqz t6, .Lodo_done\@
    li   t0, 1
    bne  t6, t0, .Lodo_nd\@
    add  a1, a1, a7
    addi a6, a6, -1
    bnez a6, \loop_label
    j    .Lodo_done\@
.Lodo_nd\@:
    li   t0, 0
.Lodo_d_loop\@:
    slli t1, t0, 2
    add  t2, sp, t1
    lw   t4, 0(t2)
    add  t5, a2, t1
    lw   a6, 24(t5)
    addi t4, t4, 1
    blt  t4, a6, .Lodo_adv\@
    sw   zero, 0(t2)
    lw   a7, 88(t5)
    sub  a1, a1, a7
    addi t0, t0, 1
    blt  t0, t6, .Lodo_d_loop\@
    j    .Lodo_done\@
.Lodo_adv\@:
    sw   t4, 0(t2)
    lw   a7, 56(t5)
    add  a1, a1, a7
    j    \loop_label
.Lodo_done\@:
.endm

/* Init macros */
.macro init_s8_sum_xacc
    esp.zero.xacc
.endm

.macro init_s16_sum_xacc
    esp.vcmp.eq.s16 q6, q4, q4
    esp.vsub.s16 q6, q4, q6
    esp.zero.xacc
.endm

.macro init_sum_sq_xacc
    esp.zero.xacc
.endm

.macro init_s8_minmax
    esp.vldbc.8.ip q4, a1, 0
    esp.orq q3, q4, q4
.endm

.macro init_s16_minmax
    esp.vldbc.16.ip q4, a1, 0
    esp.orq q3, q4, q4
.endm

/* Requires t3 = tile_width - 1 (15 for full tile, c_remainder - 1 for tail tile). */
.macro init_ik_minmax
    neg  t4, t3
    esp.ld.128.usar.xp q0, a1, t3
    esp.vld.128.xp     q3, a1, t4
    esp.src.q          q3, q0, q3
.endm

.macro init_s8_sum_qacc
    esp.zero.qacc
.endm

.macro init_s16_sum_qacc
    esp.vcmp.eq.s16 q6, q4, q4
    esp.vsub.s16 q6, q4, q6
    esp.zero.qacc
.endm

.macro init_sum_sq_qacc
    esp.zero.qacc
.endm

/* Step macros (XACC) */
.macro step_s8_sum_xacc q_in, end_lbl
\end_lbl: esp.vmulas.s8.xacc \q_in, q6
.endm

.macro step_s16_sum_xacc q_in, end_lbl
\end_lbl: esp.vmulas.s16.xacc \q_in, q6
.endm

.macro step_s8_l1_xacc q_in, end_lbl
    esp.vcmp.lt.s8 q5, \q_in, q4
    esp.orq        q5, q5, q6
\end_lbl: esp.vmulas.s8.xacc \q_in, q5
.endm

.macro step_s16_l1_xacc q_in, end_lbl
    esp.vcmp.lt.s16 q5, \q_in, q4
    esp.orq         q5, q5, q6
\end_lbl: esp.vmulas.s16.xacc \q_in, q5
.endm

.macro step_s8_sum_sq_xacc q_in, end_lbl
\end_lbl: esp.vmulas.s8.xacc \q_in, \q_in
.endm

.macro step_s16_sum_sq_xacc q_in, end_lbl
\end_lbl: esp.vmulas.s16.xacc \q_in, \q_in
.endm

.macro step_s8_max q_in, end_lbl
\end_lbl: esp.vmax.s8 q3, q3, \q_in
.endm

.macro step_s16_max q_in, end_lbl
\end_lbl: esp.vmax.s16 q3, q3, \q_in
.endm

.macro step_s8_min q_in, end_lbl
\end_lbl: esp.vmin.s8 q3, q3, \q_in
.endm

.macro step_s16_min q_in, end_lbl
\end_lbl: esp.vmin.s16 q3, q3, \q_in
.endm

/* Fused step + load (.ld.ip / .ld.incp) macros for InnerReduce */
.macro step_ld_ip_s8_sum_xacc q_ld, ptr, q_in, end_lbl
\end_lbl: esp.vmulas.s8.xacc.ld.ip \q_ld, \ptr, 16, \q_in, q6
.endm

.macro step_ld_ip_s16_sum_xacc q_ld, ptr, q_in, end_lbl
\end_lbl: esp.vmulas.s16.xacc.ld.ip \q_ld, \ptr, 16, \q_in, q6
.endm

.macro step_ld_ip_s8_l1_xacc q_ld, ptr, q_in, end_lbl
    esp.vcmp.lt.s8 q5, \q_in, q4
    esp.orq        q5, q5, q6
\end_lbl: esp.vmulas.s8.xacc.ld.ip \q_ld, \ptr, 16, \q_in, q5
.endm

.macro step_ld_ip_s16_l1_xacc q_ld, ptr, q_in, end_lbl
    esp.vcmp.lt.s16 q5, \q_in, q4
    esp.orq         q5, q5, q6
\end_lbl: esp.vmulas.s16.xacc.ld.ip \q_ld, \ptr, 16, \q_in, q5
.endm

.macro step_ld_ip_s8_sum_sq_xacc q_ld, ptr, q_in, end_lbl
\end_lbl: esp.vmulas.s8.xacc.ld.ip \q_ld, \ptr, 16, \q_in, \q_in
.endm

.macro step_ld_ip_s16_sum_sq_xacc q_ld, ptr, q_in, end_lbl
\end_lbl: esp.vmulas.s16.xacc.ld.ip \q_ld, \ptr, 16, \q_in, \q_in
.endm

.macro step_ld_ip_s8_max q_ld, ptr, q_in, end_lbl
\end_lbl: esp.vmax.s8.ld.incp \q_ld, \ptr, q3, q3, \q_in
.endm

.macro step_ld_ip_s16_max q_ld, ptr, q_in, end_lbl
\end_lbl: esp.vmax.s16.ld.incp \q_ld, \ptr, q3, q3, \q_in
.endm

.macro step_ld_ip_s8_min q_ld, ptr, q_in, end_lbl
\end_lbl: esp.vmin.s8.ld.incp \q_ld, \ptr, q3, q3, \q_in
.endm

.macro step_ld_ip_s16_min q_ld, ptr, q_in, end_lbl
\end_lbl: esp.vmin.s16.ld.incp \q_ld, \ptr, q3, q3, \q_in
.endm

/* Step macros (QACC) */
.macro step_s8_sum_qacc q_in, end_lbl
\end_lbl: esp.vmulas.s8.qacc \q_in, q6
.endm

.macro step_s16_sum_qacc q_in, end_lbl
\end_lbl: esp.vmulas.s16.qacc \q_in, q6
.endm

.macro step_s8_l1_qacc q_in, end_lbl
    esp.vcmp.lt.s8 q5, \q_in, q4
    esp.orq        q5, q5, q6
\end_lbl: esp.vmulas.s8.qacc \q_in, q5
.endm

.macro step_s16_l1_qacc q_in, end_lbl
    esp.vcmp.lt.s16 q5, \q_in, q4
    esp.orq         q5, q5, q6
\end_lbl: esp.vmulas.s16.qacc \q_in, q5
.endm

.macro step_s8_sum_sq_qacc q_in, end_lbl
\end_lbl: esp.vmulas.s8.qacc \q_in, \q_in
.endm

.macro step_s16_sum_sq_qacc q_in, end_lbl
\end_lbl: esp.vmulas.s16.qacc \q_in, \q_in
.endm

/* Fused step + load (.ld.xp) macros for InnerKeep aligned */
.macro step_ld_xp_s8_sum_qacc q_ld, ptr, stride, q_in, end_lbl
\end_lbl: esp.vmulas.s8.qacc.ld.xp \q_ld, \ptr, \stride, \q_in, q6
.endm

.macro step_ld_xp_s16_sum_qacc q_ld, ptr, stride, q_in, end_lbl
\end_lbl: esp.vmulas.s16.qacc.ld.xp \q_ld, \ptr, \stride, \q_in, q6
.endm

.macro step_ld_xp_s8_l1_qacc q_ld, ptr, stride, q_in, end_lbl
    esp.vcmp.lt.s8 q5, \q_in, q4
    esp.orq        q5, q5, q6
\end_lbl: esp.vmulas.s8.qacc.ld.xp \q_ld, \ptr, \stride, \q_in, q5
.endm

.macro step_ld_xp_s16_l1_qacc q_ld, ptr, stride, q_in, end_lbl
    esp.vcmp.lt.s16 q5, \q_in, q4
    esp.orq         q5, q5, q6
\end_lbl: esp.vmulas.s16.qacc.ld.xp \q_ld, \ptr, \stride, \q_in, q5
.endm

.macro step_ld_xp_s8_sum_sq_qacc q_ld, ptr, stride, q_in, end_lbl
\end_lbl: esp.vmulas.s8.qacc.ld.xp \q_ld, \ptr, \stride, \q_in, \q_in
.endm

.macro step_ld_xp_s16_sum_sq_qacc q_ld, ptr, stride, q_in, end_lbl
\end_lbl: esp.vmulas.s16.qacc.ld.xp \q_ld, \ptr, \stride, \q_in, \q_in
.endm

/* Epilogue macros (InnerReduce) */
.macro epilogue_ir_xacc_out_s8
    lw   t3, 8(a2)
    li   t4, -128
    li   t5, 127
    bltz t3, 1f
    li   t0, 40
    blt  t3, t0, 4f
    li   a3, 0
    j    2f
4:
    esp.srs.s.xacc a3, t3
    j    2f
1:
    li   a4, 0
    esp.srs.s.xacc a3, a4
    esp.sat a3, t4, t5
    neg  t3, t3
    li   t0, 8
    blt  t3, t0, 3f
    mv   t3, t0
3:
    sll  a3, a3, t3
2:
    esp.sat a3, t4, t5
    sb   a3, 0(a0)
.endm

.macro epilogue_ir_xacc_out_s16
    lw   t3, 8(a2)
    li   t4, -32768
    li   t5, 32767
    bltz t3, 1f
    li   t0, 40
    blt  t3, t0, 4f
    li   a3, 0
    j    2f
4:
    esp.srs.s.xacc a3, t3
    j    2f
1:
    li   a4, 0
    esp.srs.s.xacc a3, a4
    esp.sat a3, t4, t5
    neg  t3, t3
    li   t0, 15
    blt  t3, t0, 3f
    mv   t3, t0
3:
    sll  a3, a3, t3
2:
    esp.sat a3, t4, t5
    sh   a3, 0(a0)
.endm

.macro esp32p4_i64_to_f32 dst_f, lo_r, hi_r, f_2p32, f_tmp
    fcvt.s.w  \dst_f, \lo_r, rne
    srai      a5, \lo_r, 31
    beq       \hi_r, a5, 9f
    fcvt.s.w  \dst_f, \hi_r, rne
    fcvt.s.wu \f_tmp, \lo_r, rne
    fmadd.s   \dst_f, \dst_f, \f_2p32, \f_tmp, rne
9:
.endm

.macro epilogue_ir_mean_s8
    addi     a4, sp, 32
    esp.st.s.xacc.ip a4, 8
    lw       a3, 32(sp)
    lw       a4, 36(sp)
    lui      a5, 0x4f800           // 2^32 = 4294967296.0f
    fmv.w.x  ft2, a5
    flw      ft0, 120(a2)          // ft0 = div_scale = red_count * 2^(out_exp - in_exp)
    esp32p4_i64_to_f32 ft1, a3, a4, ft2, ft3
    fdiv.s   ft1, ft1, ft0, rne
    fcvt.w.s a3, ft1, rne
    li       t4, -128
    li       t5, 127
    esp.sat  a3, t4, t5
    sb       a3, 0(a0)
.endm

.macro epilogue_ir_mean_s16
    addi     a4, sp, 32
    esp.st.s.xacc.ip a4, 8
    lw       a3, 32(sp)
    lw       a4, 36(sp)
    lui      a5, 0x4f800           // 2^32 = 4294967296.0f
    fmv.w.x  ft2, a5
    flw      ft0, 120(a2)          // ft0 = div_scale = red_count * 2^(out_exp - in_exp)
    esp32p4_i64_to_f32 ft1, a3, a4, ft2, ft3
    fdiv.s   ft1, ft1, ft0, rne
    fcvt.w.s a3, ft1, rne
    li       t4, -32768
    li       t5, 32767
    esp.sat  a3, t4, t5
    sh       a3, 0(a0)
.endm

.macro epilogue_ir_max_s8
    esp.max.s8.a q3, a3
    sb   a3, 0(a0)
.endm

.macro epilogue_ir_max_s16
    esp.max.s16.a q3, a3
    sh   a3, 0(a0)
.endm

.macro epilogue_ir_min_s8
    esp.min.s8.a q3, a3
    sb   a3, 0(a0)
.endm

.macro epilogue_ir_min_s16
    esp.min.s16.a q3, a3
    sh   a3, 0(a0)
.endm

/* Extract macros (InnerKeep: produce 16B result in q3) */
.macro extract_ik_qacc_s8 is_tail=0
    lw   t3, 8(a2)
    bltz t3, 1f
    li   t0, 32
    blt  t3, t0, 4f
    esp.zero.q q3
    j    2f
4:
    esp.srcmb.s8.qacc q3, t3, 1
    j    2f
1:
    li   a3, 0
    esp.srcmb.s8.qacc q3, a3, 1
    neg  t3, t3
    li   t0, 8
    blt  t3, t0, 3f
    mv   t3, t0
3:
    esp.vadd.s8 q3, q3, q3
    addi t3, t3, -1
    bnez t3, 3b
2:
.endm

.macro extract_ik_qacc_s16 is_tail=0
    lw   t3, 8(a2)
    bltz t3, 1f
    li   t0, 64
    blt  t3, t0, 4f
    esp.zero.q q3
    j    2f
4:
    esp.srcmb.s16.qacc q3, t3, 1
    j    2f
1:
    li   a3, 0
    esp.srcmb.s16.qacc q3, a3, 1
    neg  t3, t3
    li   t0, 15
    blt  t3, t0, 3f
    mv   t3, t0
3:
    esp.vadd.s16 q3, q3, q3
    addi t3, t3, -1
    bnez t3, 3b
2:
.endm

.macro extract_ik_mean_s8 is_tail=0
    addi a3, sp, 32
    esp.st.qacc.l.l.128.ip a3, 16
    esp.st.qacc.l.h.128.ip a3, 16
    esp.st.qacc.h.l.128.ip a3, 16
    esp.st.qacc.h.h.128.ip a3, -48
    flw  ft0, 120(a2)              // ft0 = div_scale
    li   t4, -128
    li   t5, 127
    addi t0, sp, 32                // read pointer (16 x int32)
    addi t1, sp, 32                // write pointer (16 x int8)
.if \is_tail
    mv   t2, s0                    // tail tile: only c_remainder (1..15) valid s8 lanes
.else
    li   t2, 16
.endif
    esp32p4_hwlp_begin 0, t2, .Lex_ik_mean_s8_lp\@, 1f
        lw       t3, 0(t0)
        fcvt.s.w ft1, t3, rne
        fdiv.s   ft1, ft1, ft0, rne
        fcvt.w.s t3, ft1, rne
        esp.sat  t3, t4, t5
        sb       t3, 0(t1)
        addi     t0, t0, 4
1:      addi     t1, t1, 1
    esp32p4_hwlp_end t2, .Lex_ik_mean_s8_lp\@
    esp.vld.128.ip q3, a3, 0
.endm

.macro extract_ik_mean_s16 is_tail=0
    addi a3, sp, 32
    esp.st.qacc.l.l.128.ip a3, 16
    esp.st.qacc.l.h.128.ip a3, 16
    esp.st.qacc.h.l.128.ip a3, 16
    esp.st.qacc.h.h.128.ip a3, -48
    flw  ft0, 120(a2)              // ft0 = div_scale
    lui  a5, 0x4f800               // 2^32 = 4294967296.0f
    fmv.w.x ft2, a5
    li   t4, -32768
    li   t5, 32767
    addi t0, sp, 32                // read pointer (8 x int64)
    addi t1, sp, 32                // write pointer (8 x int16)
.if \is_tail
    srli t2, s0, 1                 // tail tile: only c_remainder/2 (1..7) valid s16 lanes
.else
    li   t2, 8
.endif
1:
    lw       t3, 0(t0)
    lw       a4, 4(t0)
    esp32p4_i64_to_f32 ft1, t3, a4, ft2, ft3
    fdiv.s   ft1, ft1, ft0, rne
    fcvt.w.s t3, ft1, rne
    esp.sat  t3, t4, t5
    sh       t3, 0(t1)
    addi     t0, t0, 8
    addi     t1, t1, 2
    addi     t2, t2, -1
    bnez     t2, 1b
    lw       a4, 12(a2)            // restore a4 = rows
    lw       a5, 16(a2)            // restore a5 = row_stride
    esp.vld.128.ip q3, a3, 0
.endm

.macro epilogue_ir_sum_sq_s16_wm
    addi a4, sp, 32
    esp.ld.qacc.l.l.128.ip a4, 0
    extract_ik_qacc_s16
    esp.movi.16.a q3, a3, 0
    sh   a3, 0(a0)
.endm

.macro epilogue_ir_sum_sq_s8_s64
    addi a4, sp, 32
    esp.ld.qacc.l.l.128.ip a4, 0
    extract_ik_qacc_s16
    esp.movi.16.a q3, a3, 0
    li   t4, -128
    li   t5, 127
    esp.sat a3, t4, t5
    sb   a3, 0(a0)
.endm

.macro epilogue_ir_l2_s8_s64
    lw       a3, 32(sp)
    lw       a4, 36(sp)
    lui      a5, 0x4f800           // 2^32 = 4294967296.0f
    fmv.w.x  ft2, a5
    flw      ft0, 120(a2)          // ft0 = 2^(in_exp - out_exp)
    esp32p4_i64_to_f32 ft1, a3, a4, ft2, ft3
    fsqrt.s  ft1, ft1, rne
    fmul.s   ft1, ft1, ft0, rne
    fcvt.w.s a3, ft1, rne
    li       t4, -128
    li       t5, 127
    esp.sat  a3, t4, t5
    sb       a3, 0(a0)
.endm

.macro epilogue_ir_l2_s8
    addi     a4, sp, 32
    esp.st.s.xacc.ip a4, 8
    epilogue_ir_l2_s8_s64
.endm

.macro epilogue_ir_l2_s16_wm
    lw       a3, 32(sp)
    lw       a4, 36(sp)
    lui      a5, 0x4f800           // 2^32 = 4294967296.0f
    fmv.w.x  ft2, a5
    flw      ft0, 120(a2)          // ft0 = 2^(in_exp - out_exp)
    esp32p4_i64_to_f32 ft1, a3, a4, ft2, ft3
    fsqrt.s  ft1, ft1, rne
    fmul.s   ft1, ft1, ft0, rne
    fcvt.w.s a3, ft1, rne
    li       t4, -32768
    li       t5, 32767
    esp.sat  a3, t4, t5
    sh       a3, 0(a0)
.endm

.macro epilogue_ir_l2_s16
    addi     a4, sp, 32
    esp.st.s.xacc.ip a4, 8
    epilogue_ir_l2_s16_wm
.endm

.macro epilogue_ir_log_sum_s8
    addi     a4, sp, 32
    esp.st.s.xacc.ip a4, 8
    lw       a3, 32(sp)
    lw       a4, 36(sp)
    addi     sp, sp, -16
    sw       ra, 0(sp)
    sw       a0, 4(sp)
    sw       a2, 8(sp)
    sw       t6, 12(sp)
    mv       a0, a3
    mv       a1, a4
    call     dl_reduce_logsum_epilogue_s8
    mv       a3, a0
    lw       t6, 12(sp)
    lw       a2, 8(sp)
    lw       a0, 4(sp)
    lw       ra, 0(sp)
    addi     sp, sp, 16
    sb       a3, 0(a0)
    esp.zero.q q4
    esp.vcmp.eq.s8 q6, q4, q4
    esp.vsub.s8 q6, q4, q6
.endm

.macro epilogue_ir_log_sum_s16
    addi     a4, sp, 32
    esp.st.s.xacc.ip a4, 8
    lw       a3, 32(sp)
    lw       a4, 36(sp)
    addi     sp, sp, -16
    sw       ra, 0(sp)
    sw       a0, 4(sp)
    sw       a2, 8(sp)
    sw       t6, 12(sp)
    mv       a0, a3
    mv       a1, a4
    call     dl_reduce_logsum_epilogue_s16
    mv       a3, a0
    lw       t6, 12(sp)
    lw       a2, 8(sp)
    lw       a0, 4(sp)
    lw       ra, 0(sp)
    addi     sp, sp, 16
    sh       a3, 0(a0)
    esp.zero.q q4
    esp.vcmp.eq.s8 q6, q4, q4
    esp.vsub.s8 q6, q4, q6
.endm

.macro extract_ik_l2_s8 is_tail=0
    addi a3, sp, 32
    esp.st.qacc.l.l.128.ip a3, 16
    esp.st.qacc.l.h.128.ip a3, 16
    esp.st.qacc.h.l.128.ip a3, 16
    esp.st.qacc.h.h.128.ip a3, -48
    flw  ft0, 120(a2)              // ft0 = 2^(in_exp - out_exp)
    li   t4, -128
    li   t5, 127
    addi t0, sp, 32                // read pointer (16 x uint32)
    addi t1, sp, 32                // write pointer (16 x int8)
.if \is_tail
    mv   t2, s0                    // tail tile: only c_remainder (1..15) valid s8 lanes
.else
    li   t2, 16
.endif
    esp32p4_hwlp_begin 0, t2, .Lex_ik_l2_s8_lp\@, 1f
        lw        t3, 0(t0)
        fcvt.s.wu ft1, t3, rne
        fsqrt.s   ft1, ft1, rne
        fmul.s    ft1, ft1, ft0, rne
        fcvt.w.s  t3, ft1, rne
        esp.sat   t3, t4, t5
        sb        t3, 0(t1)
        addi      t0, t0, 4
1:      addi      t1, t1, 1
    esp32p4_hwlp_end t2, .Lex_ik_l2_s8_lp\@
    esp.vld.128.ip q3, a3, 0
.endm

.macro extract_ik_l2_s16 is_tail=0
    addi a3, sp, 32
    esp.st.qacc.l.l.128.ip a3, 16
    esp.st.qacc.l.h.128.ip a3, 16
    esp.st.qacc.h.l.128.ip a3, 16
    esp.st.qacc.h.h.128.ip a3, -48
    flw  ft0, 120(a2)              // ft0 = 2^(in_exp - out_exp)
    lui  a5, 0x4f800               // 2^32 = 4294967296.0f
    fmv.w.x ft2, a5
    li   t4, -32768
    li   t5, 32767
    addi t0, sp, 32                // read pointer (8 x int64)
    addi t1, sp, 32                // write pointer (8 x int16)
.if \is_tail
    srli t2, s0, 1                 // tail tile: only c_remainder/2 (1..7) valid s16 lanes
.else
    li   t2, 8
.endif
1:
    lw       t3, 0(t0)
    lw       a4, 4(t0)
    esp32p4_i64_to_f32 ft1, t3, a4, ft2, ft3
    fsqrt.s  ft1, ft1, rne
    fmul.s   ft1, ft1, ft0, rne
    fcvt.w.s t3, ft1, rne
    esp.sat  t3, t4, t5
    sh       t3, 0(t1)
    addi     t0, t0, 8
    addi     t1, t1, 2
    addi     t2, t2, -1
    bnez     t2, 1b
    lw       a4, 12(a2)            // restore a4 = rows
    lw       a5, 16(a2)            // restore a5 = row_stride
    esp.vld.128.ip q3, a3, 0
.endm

.macro extract_ik_log_sum_s8 is_tail=0
    addi a3, sp, 32
    esp.st.qacc.l.l.128.ip a3, 16
    esp.st.qacc.l.h.128.ip a3, 16
    esp.st.qacc.h.l.128.ip a3, 16
    esp.st.qacc.h.h.128.ip a3, -48
    addi sp, sp, -32               // QACC dump is now at 64..127(sp)
    sw   ra, 0(sp)
    sw   a0, 4(sp)
    sw   a2, 8(sp)
    sw   t6, 12(sp)
    addi t0, sp, 64                // read pointer (16 x int32)
    sw   t0, 16(sp)
    sw   t0, 20(sp)                // write pointer (16 x int8)
.if \is_tail
    sw   s0, 24(sp)                // tail tile: c_remainder (1..15) valid lanes
.else
    li   t2, 16
    sw   t2, 24(sp)
.endif
1:
    lw   t0, 16(sp)
    lw   a0, 0(t0)
    addi t0, t0, 4
    sw   t0, 16(sp)
    srai a1, a0, 31                // sign-extend int32 -> int64
    lw   a2, 8(sp)                 // args
    call dl_reduce_logsum_epilogue_s8
    lw   t1, 20(sp)
    sb   a0, 0(t1)
    addi t1, t1, 1
    sw   t1, 20(sp)
    lw   t2, 24(sp)
    addi t2, t2, -1
    sw   t2, 24(sp)
    bnez t2, 1b
    lw   t6, 12(sp)
    lw   a2, 8(sp)
    lw   a0, 4(sp)
    lw   ra, 0(sp)
    addi sp, sp, 32
    lw   a4, 12(a2)                // restore a4 = rows
    lw   a5, 16(a2)                // restore a5 = row_stride
    esp.zero.q q4
    esp.vcmp.eq.s8 q6, q4, q4
    esp.vsub.s8 q6, q4, q6
    addi a3, sp, 32
    esp.vld.128.ip q3, a3, 0
.endm

.macro extract_ik_log_sum_s16 is_tail=0
    addi a3, sp, 32
    esp.st.qacc.l.l.128.ip a3, 16
    esp.st.qacc.l.h.128.ip a3, 16
    esp.st.qacc.h.l.128.ip a3, 16
    esp.st.qacc.h.h.128.ip a3, -48
    addi sp, sp, -32               // QACC dump is now at 64..127(sp)
    sw   ra, 0(sp)
    sw   a0, 4(sp)
    sw   a2, 8(sp)
    sw   t6, 12(sp)
    addi t0, sp, 64                // read pointer (8 x int64)
    sw   t0, 16(sp)
    sw   t0, 20(sp)                // write pointer (8 x int16)
.if \is_tail
    srli t2, s0, 1                 // tail tile: c_remainder/2 (1..7) valid lanes
.else
    li   t2, 8
.endif
    sw   t2, 24(sp)
1:
    lw   t0, 16(sp)
    lw   a0, 0(t0)
    lw   a1, 4(t0)
    addi t0, t0, 8
    sw   t0, 16(sp)
    lw   a2, 8(sp)                 // args
    call dl_reduce_logsum_epilogue_s16
    lw   t1, 20(sp)
    sh   a0, 0(t1)
    addi t1, t1, 2
    sw   t1, 20(sp)
    lw   t2, 24(sp)
    addi t2, t2, -1
    sw   t2, 24(sp)
    bnez t2, 1b
    lw   t6, 12(sp)
    lw   a2, 8(sp)
    lw   a0, 4(sp)
    lw   ra, 0(sp)
    addi sp, sp, 32
    lw   a4, 12(a2)                // restore a4 = rows
    lw   a5, 16(a2)                // restore a5 = row_stride
    esp.zero.q q4
    esp.vcmp.eq.s8 q6, q4, q4
    esp.vsub.s8 q6, q4, q6
    addi a3, sp, 32
    esp.vld.128.ip q3, a3, 0
.endm

.macro extract_ik_q3_noop is_tail=0
.endm


/* ==========================================================================
 * Part 3: Self-Contained InnerReduce Templates & Kernel Instantiations
 * ========================================================================== */

.macro esp32p4_ir_aligned_template fname, init_macro, step_macro, step_ld_macro, epilogue_macro
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    esp32p4_keep_init
.Lkeep_slice\@:
    mv   a0, s2
    mv   a1, s3
    \init_macro
    esp32p4_odo_init
    lw   a4, 0(a2)
    andi t0, a4, 1
    bnez t0, .Lrow_1x_loop\@
    addi a5, a4, -2
    srli a5, a5, 1
    beqz a5, .Lrow_1x_loop\@
.Lrow_2x_loop\@:
    mv   a3, a1
    esp.vld.128.ip q0, a3, 16
    esp.vld.128.ip q1, a3, 16
    esp32p4_hwlp_begin_ro 0, a5, t0, .Lchk_2x_\@, .Llp_2b_\@
        \step_ld_macro q0, a3, q0, .Llp_2a_\@
        \step_ld_macro q1, a3, q1, .Llp_2b_\@
    esp32p4_hwlp_end t0, .Lchk_2x_\@
    \step_macro q0, .Llast2_a_\@
    \step_macro q1, .Llast2_b_\@
    esp32p4_odo_step .Lrow_2x_loop\@
    j    .Lir_epilogue\@
.Lrow_1x_loop\@:
    mv   a3, a1
    esp32p4_hwlp_begin_ro 0, a4, t0, .Lchk_1x_\@, .Llp_1x_\@
        esp.vld.128.ip q0, a3, 16
        \step_macro q0, .Llp_1x_\@
    esp32p4_hwlp_end t0, .Lchk_1x_\@
    esp32p4_odo_step .Lrow_1x_loop\@
.Lir_epilogue\@:
    \epilogue_macro
    esp32p4_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

.macro esp32p4_ir_unaligned_template fname, init_macro, step_macro, step_ld_macro, epilogue_macro
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    esp32p4_keep_init
.Lkeep_slice\@:
    mv   a0, s2
    mv   a1, s3
    \init_macro
    esp32p4_odo_init
    lw   a5, 4(a2)
.Lrow_loop\@:
    mv   a3, a1
    lw   a4, 0(a2)
    esp.ld.128.usar.ip q0, a3, 16
    beqz a4, .Ltail\@
    esp.vld.128.ip     q1, a3, 16
    addi a4, a4, -1
    beqz a4, .Lun_last1\@
    esp32p4_hwlp_begin 0, a4, .Lchk\@, .Llp\@
        esp.src.q.qup      q2, q0, q1
        \step_ld_macro     q1, a3, q2, .Llp\@
    esp32p4_hwlp_end a4, .Lchk\@
.Lun_last1\@:
    esp.src.q.qup      q2, q0, q1
    \step_macro        q2, .Llp_last\@
.Ltail\@:
    beqz a5, .Lrow_done\@
    esp32p4_safe_tail_load q2, q0, a3, a5, t3, t0, 0
    esp.movx.w.sar.bytes a5
    esp.src.q            q2, q4, q2
    \step_macro q2, .Ltail_op\@
.Lrow_done\@:
    esp32p4_odo_step .Lrow_loop\@
    \epilogue_macro
    esp32p4_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

/* Sum (InnerReduce) */
esp32p4_ir_aligned_template   dl_esp32p4_s8_reduce_ir_sum_aligned,    init_s8_sum_xacc,  step_s8_sum_xacc,     step_ld_ip_s8_sum_xacc,     epilogue_ir_xacc_out_s8
esp32p4_ir_unaligned_template dl_esp32p4_s8_reduce_ir_sum_unaligned,  init_s8_sum_xacc,  step_s8_sum_xacc,     step_ld_ip_s8_sum_xacc,     epilogue_ir_xacc_out_s8
esp32p4_ir_aligned_template   dl_esp32p4_s16_reduce_ir_sum_aligned,   init_s16_sum_xacc, step_s16_sum_xacc,    step_ld_ip_s16_sum_xacc,    epilogue_ir_xacc_out_s16
esp32p4_ir_unaligned_template dl_esp32p4_s16_reduce_ir_sum_unaligned, init_s16_sum_xacc, step_s16_sum_xacc,    step_ld_ip_s16_sum_xacc,    epilogue_ir_xacc_out_s16

/* Mean (InnerReduce) */
esp32p4_ir_aligned_template   dl_esp32p4_s8_reduce_ir_mean_aligned,    init_s8_sum_xacc,  step_s8_sum_xacc,    step_ld_ip_s8_sum_xacc,    epilogue_ir_mean_s8
esp32p4_ir_unaligned_template dl_esp32p4_s8_reduce_ir_mean_unaligned,  init_s8_sum_xacc,  step_s8_sum_xacc,    step_ld_ip_s8_sum_xacc,    epilogue_ir_mean_s8
esp32p4_ir_aligned_template   dl_esp32p4_s16_reduce_ir_mean_aligned,   init_s16_sum_xacc, step_s16_sum_xacc,   step_ld_ip_s16_sum_xacc,   epilogue_ir_mean_s16
esp32p4_ir_unaligned_template dl_esp32p4_s16_reduce_ir_mean_unaligned, init_s16_sum_xacc, step_s16_sum_xacc,   step_ld_ip_s16_sum_xacc,   epilogue_ir_mean_s16

/* L1 (InnerReduce) */
esp32p4_ir_aligned_template   dl_esp32p4_s8_reduce_ir_l1_aligned,     init_s8_sum_xacc,  step_s8_l1_xacc,      step_ld_ip_s8_l1_xacc,      epilogue_ir_xacc_out_s8
esp32p4_ir_unaligned_template dl_esp32p4_s8_reduce_ir_l1_unaligned,   init_s8_sum_xacc,  step_s8_l1_xacc,      step_ld_ip_s8_l1_xacc,      epilogue_ir_xacc_out_s8
esp32p4_ir_aligned_template   dl_esp32p4_s16_reduce_ir_l1_aligned,    init_s16_sum_xacc, step_s16_l1_xacc,     step_ld_ip_s16_l1_xacc,     epilogue_ir_xacc_out_s16
esp32p4_ir_unaligned_template dl_esp32p4_s16_reduce_ir_l1_unaligned,  init_s16_sum_xacc, step_s16_l1_xacc,     step_ld_ip_s16_l1_xacc,     epilogue_ir_xacc_out_s16

.macro esp32p4_flush_xacc_s64
    addi a4, sp, 40
    esp.st.s.xacc.ip a4, 8
    lw   a4, 0(a2)
    esp.zero.xacc
    lw   t0, 40(sp)
    lw   t1, 44(sp)
    lw   t2, 32(sp)
    lw   t3, 36(sp)
    add  t2, t2, t0
    sltu t0, t2, t0
    add  t3, t3, t1
    add  t3, t3, t0
    sw   t2, 32(sp)
    sw   t3, 36(sp)
.endm

/* SumSquare & L2 s16 InnerReduce Templates (63-block XACC watermark for red_count > 511) */
.macro esp32p4_ir_s16_sq_aligned_template fname, fast_epi, wm_epi
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    esp32p4_keep_init
.Lkeep_slice_sq_al\@:
    mv   a0, s2
    mv   a1, s3
    init_sum_sq_xacc
    esp32p4_odo_init
    lw   a4, 0(a2)
    lw   t0, 124(a2)          // red_count
    li   t1, 511
    bgt  t0, t1, .Lwm_al_init\@
    andi t0, a4, 1
    bnez t0, .Lfast_al_1x_row\@
    addi a5, a4, -2
    srli a5, a5, 1
    beqz a5, .Lfast_al_1x_row\@
.Lfast_al_2x_row\@:
    mv   a3, a1
    esp.vld.128.ip q0, a3, 16
    esp.vld.128.ip q1, a3, 16
    esp32p4_hwlp_begin_ro 0, a5, t0, .Lfast_al_2x_lp\@, .Lfast_al_lp2\@
        esp.vmulas.s16.xacc.ld.ip q0, a3, 16, q0, q0
.Lfast_al_lp2\@: esp.vmulas.s16.xacc.ld.ip q1, a3, 16, q1, q1
    esp32p4_hwlp_end t0, .Lfast_al_2x_lp\@
    esp.vmulas.s16.xacc q0, q0
    esp.vmulas.s16.xacc q1, q1
    esp32p4_odo_step .Lfast_al_2x_row\@
    j    .Lfast_al_epi\@
.Lfast_al_1x_row\@:
    mv   a3, a1
    esp32p4_hwlp_begin_ro 0, a4, t0, .Lfast_al_1x_lp\@, .Lfast_al_lp1\@
        esp.vld.128.ip q0, a3, 16
.Lfast_al_lp1\@: esp.vmulas.s16.xacc q0, q0
    esp32p4_hwlp_end t0, .Lfast_al_1x_lp\@
    esp32p4_odo_step .Lfast_al_1x_row\@
.Lfast_al_epi\@:
    \fast_epi
    j    .Lsq_al_next\@
.Lwm_al_init\@:
    sw   zero, 32(sp)
    sw   zero, 36(sp)
.Lwm_al_row\@:
    mv   a3, a1
    mv   a5, a4
.Lwm_al_chunk\@:
    li   t4, 63
    blt  a5, t4, 1f
    j    2f
1:  mv   t4, a5
2:
    esp.vld.128.ip q0, a3, 16
    addi t5, t4, -1
    beqz t5, .Lwm_al_last1\@
    esp32p4_hwlp_begin 0, t5, .Lwm_al_lp_s\@, .Lwm_al_lp\@
.Lwm_al_lp\@: esp.vmulas.s16.xacc.ld.ip q0, a3, 16, q0, q0
    esp32p4_hwlp_end t5, .Lwm_al_lp_s\@
.Lwm_al_last1\@:
    esp.vmulas.s16.xacc q0, q0
    esp32p4_flush_xacc_s64
    sub  a5, a5, t4
    bnez a5, .Lwm_al_chunk\@
    esp32p4_odo_step .Lwm_al_row\@
    \wm_epi
.Lsq_al_next\@:
    esp32p4_keep_step .Lkeep_slice_sq_al\@
    .size \fname, .-\fname
.endm

.macro esp32p4_ir_s16_sq_unaligned_template fname, fast_epi, wm_epi
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    esp32p4_keep_init
.Lkeep_slice_sq_un\@:
    mv   a0, s2
    mv   a1, s3
    init_sum_sq_xacc
    esp32p4_odo_init
    lw   a5, 4(a2)
    lw   t0, 124(a2)          // red_count
    li   t1, 511
    bgt  t0, t1, .Lwm_un_init\@
.Lfast_un_row\@:
    mv   a3, a1
    lw   a4, 0(a2)
    esp.ld.128.usar.ip q0, a3, 16
    beqz a4, .Lfast_un_tail\@
    esp.vld.128.ip     q1, a3, 16
    addi a4, a4, -1
    beqz a4, .Lfast_un_last1\@
    esp32p4_hwlp_begin 0, a4, .Lfast_un_lp_s\@, .Lfast_un_lp\@
        esp.src.q.qup             q2, q0, q1
.Lfast_un_lp\@: esp.vmulas.s16.xacc.ld.ip q1, a3, 16, q2, q2
    esp32p4_hwlp_end a4, .Lfast_un_lp_s\@
.Lfast_un_last1\@:
    esp.src.q.qup       q2, q0, q1
    esp.vmulas.s16.xacc q2, q2
.Lfast_un_tail\@:
    beqz a5, .Lfast_un_done\@
    esp32p4_safe_tail_load q2, q0, a3, a5, t3, t0, 0
    esp.movx.w.sar.bytes a5
    esp.src.q            q2, q4, q2
    esp.vmulas.s16.xacc  q2, q2
.Lfast_un_done\@:
    esp32p4_odo_step .Lfast_un_row\@
    \fast_epi
    j    .Lsq_un_next\@
.Lwm_un_init\@:
    sw   zero, 32(sp)
    sw   zero, 36(sp)
.Lwm_un_row\@:
    mv   a3, a1
    lw   t5, 0(a2)
    esp.ld.128.usar.ip q0, a3, 16
    beqz t5, .Lwm_un_tail\@
.Lwm_un_chunk\@:
    li   t4, 63
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.vld.128.ip     q1, a3, 16
    addi a4, t4, -1
    beqz a4, .Lwm_un_last1\@
    esp32p4_hwlp_begin 0, a4, .Lwm_un_lp_s\@, .Lwm_un_lp\@
        esp.src.q.qup             q2, q0, q1
.Lwm_un_lp\@: esp.vmulas.s16.xacc.ld.ip q1, a3, 16, q2, q2
    esp32p4_hwlp_end a4, .Lwm_un_lp_s\@
.Lwm_un_last1\@:
    esp.src.q.qup       q2, q0, q1
    esp.vmulas.s16.xacc q2, q2
    esp32p4_flush_xacc_s64
    sub  t5, t5, t4
    bnez t5, .Lwm_un_chunk\@
.Lwm_un_tail\@:
    beqz a5, .Lwm_un_done\@
    esp32p4_safe_tail_load q2, q0, a3, a5, t3, t0, 0
    esp.movx.w.sar.bytes a5
    esp.src.q            q2, q4, q2
    esp.vmulas.s16.xacc  q2, q2
    esp32p4_flush_xacc_s64
.Lwm_un_done\@:
    esp32p4_odo_step .Lwm_un_row\@
    \wm_epi
.Lsq_un_next\@:
    esp32p4_keep_step .Lkeep_slice_sq_un\@
    .size \fname, .-\fname
.endm

/* Cold s8 SumSquare & L2 InnerReduce 64-bit Templates (2^20-vector XACC watermark for red_count > 33,554,431) */
.macro esp32p4_ir_s8_sq_s64_aligned_template fname, wm_epi
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    esp32p4_keep_init
.Lkeep_slice_s8sq_al\@:
    mv   a0, s2
    mv   a1, s3
    init_sum_sq_xacc
    esp32p4_odo_init
    lw   a4, 0(a2)
    sw   zero, 32(sp)
    sw   zero, 36(sp)
.Lwm_al_row\@:
    mv   a3, a1
    mv   a5, a4
.Lwm_al_chunk\@:
    lui  t4, 0x100            // 1,048,576 vectors (max XACC = 2^38 < 2^39-1)
    blt  a5, t4, 1f
    j    2f
1:  mv   t4, a5
2:
    esp.vld.128.ip q0, a3, 16
    addi t5, t4, -1
    beqz t5, .Lwm_al_last1\@
    esp32p4_hwlp_begin 0, t5, .Lwm_s8_al_lp_s\@, .Lwm_al_lp\@
.Lwm_al_lp\@: esp.vmulas.s8.xacc.ld.ip q0, a3, 16, q0, q0
    esp32p4_hwlp_end t5, .Lwm_s8_al_lp_s\@
.Lwm_al_last1\@:
    esp.vmulas.s8.xacc q0, q0
    esp32p4_flush_xacc_s64
    sub  a5, a5, t4
    bnez a5, .Lwm_al_chunk\@
    esp32p4_odo_step .Lwm_al_row\@
    \wm_epi
    esp32p4_keep_step .Lkeep_slice_s8sq_al\@
    .size \fname, .-\fname
.endm

.macro esp32p4_ir_s8_sq_s64_unaligned_template fname, wm_epi
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    esp32p4_keep_init
.Lkeep_slice_s8sq_un\@:
    mv   a0, s2
    mv   a1, s3
    init_sum_sq_xacc
    esp32p4_odo_init
    lw   a5, 4(a2)
    sw   zero, 32(sp)
    sw   zero, 36(sp)
.Lwm_un_row\@:
    mv   a3, a1
    lw   t5, 0(a2)
    esp.ld.128.usar.ip q0, a3, 16
    beqz t5, .Lwm_un_tail\@
.Lwm_un_chunk\@:
    lui  t4, 0x100            // 1,048,576 vectors (max XACC = 2^38 < 2^39-1)
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.vld.128.ip     q1, a3, 16
    addi a4, t4, -1
    beqz a4, .Lwm_un_last1\@
    esp32p4_hwlp_begin 0, a4, .Lwm_s8_un_lp_s\@, .Lwm_un_lp\@
        esp.src.q.qup            q2, q0, q1
.Lwm_un_lp\@: esp.vmulas.s8.xacc.ld.ip q1, a3, 16, q2, q2
    esp32p4_hwlp_end a4, .Lwm_s8_un_lp_s\@
.Lwm_un_last1\@:
    esp.src.q.qup      q2, q0, q1
    esp.vmulas.s8.xacc q2, q2
    esp32p4_flush_xacc_s64
    sub  t5, t5, t4
    bnez t5, .Lwm_un_chunk\@
.Lwm_un_tail\@:
    beqz a5, .Lwm_un_done\@
    esp32p4_safe_tail_load q2, q0, a3, a5, t3, t0, 0
    esp.movx.w.sar.bytes a5
    esp.src.q            q2, q4, q2
    esp.vmulas.s8.xacc   q2, q2
    esp32p4_flush_xacc_s64
.Lwm_un_done\@:
    esp32p4_odo_step .Lwm_un_row\@
    \wm_epi
    esp32p4_keep_step .Lkeep_slice_s8sq_un\@
    .size \fname, .-\fname
.endm

/* SumSquare (InnerReduce) */
esp32p4_ir_aligned_template        dl_esp32p4_s8_reduce_ir_sum_sq_aligned,    init_sum_sq_xacc, step_s8_sum_sq_xacc, step_ld_ip_s8_sum_sq_xacc, epilogue_ir_xacc_out_s8
esp32p4_ir_unaligned_template      dl_esp32p4_s8_reduce_ir_sum_sq_unaligned,  init_sum_sq_xacc, step_s8_sum_sq_xacc, step_ld_ip_s8_sum_sq_xacc, epilogue_ir_xacc_out_s8
esp32p4_ir_s8_sq_s64_aligned_template   dl_esp32p4_s8_reduce_ir_sum_sq_aligned_s64,   epilogue_ir_sum_sq_s8_s64
esp32p4_ir_s8_sq_s64_unaligned_template dl_esp32p4_s8_reduce_ir_sum_sq_unaligned_s64, epilogue_ir_sum_sq_s8_s64
esp32p4_ir_s16_sq_aligned_template dl_esp32p4_s16_reduce_ir_sum_sq_aligned,   epilogue_ir_xacc_out_s16, epilogue_ir_sum_sq_s16_wm
esp32p4_ir_s16_sq_unaligned_template dl_esp32p4_s16_reduce_ir_sum_sq_unaligned, epilogue_ir_xacc_out_s16, epilogue_ir_sum_sq_s16_wm

/* L2 (InnerReduce) */
esp32p4_ir_aligned_template        dl_esp32p4_s8_reduce_ir_l2_aligned,        init_sum_sq_xacc, step_s8_sum_sq_xacc, step_ld_ip_s8_sum_sq_xacc, epilogue_ir_l2_s8
esp32p4_ir_unaligned_template      dl_esp32p4_s8_reduce_ir_l2_unaligned,      init_sum_sq_xacc, step_s8_sum_sq_xacc, step_ld_ip_s8_sum_sq_xacc, epilogue_ir_l2_s8
esp32p4_ir_s8_sq_s64_aligned_template   dl_esp32p4_s8_reduce_ir_l2_aligned_s64,   epilogue_ir_l2_s8_s64
esp32p4_ir_s8_sq_s64_unaligned_template dl_esp32p4_s8_reduce_ir_l2_unaligned_s64, epilogue_ir_l2_s8_s64
esp32p4_ir_s16_sq_aligned_template dl_esp32p4_s16_reduce_ir_l2_aligned,       epilogue_ir_l2_s16, epilogue_ir_l2_s16_wm
esp32p4_ir_s16_sq_unaligned_template dl_esp32p4_s16_reduce_ir_l2_unaligned,   epilogue_ir_l2_s16, epilogue_ir_l2_s16_wm

/* LogSum (InnerReduce) */
esp32p4_ir_aligned_template   dl_esp32p4_s8_reduce_ir_log_sum_aligned,    init_s8_sum_xacc,  step_s8_sum_xacc,  step_ld_ip_s8_sum_xacc,  epilogue_ir_log_sum_s8
esp32p4_ir_unaligned_template dl_esp32p4_s8_reduce_ir_log_sum_unaligned,  init_s8_sum_xacc,  step_s8_sum_xacc,  step_ld_ip_s8_sum_xacc,  epilogue_ir_log_sum_s8
esp32p4_ir_aligned_template   dl_esp32p4_s16_reduce_ir_log_sum_aligned,   init_s16_sum_xacc, step_s16_sum_xacc, step_ld_ip_s16_sum_xacc, epilogue_ir_log_sum_s16
esp32p4_ir_unaligned_template dl_esp32p4_s16_reduce_ir_log_sum_unaligned, init_s16_sum_xacc, step_s16_sum_xacc, step_ld_ip_s16_sum_xacc, epilogue_ir_log_sum_s16

/* Max / Min (InnerReduce) */
esp32p4_ir_aligned_template   dl_esp32p4_s8_reduce_ir_max_aligned,    init_s8_minmax,  step_s8_max,  step_ld_ip_s8_max,  epilogue_ir_max_s8
esp32p4_ir_unaligned_template dl_esp32p4_s8_reduce_ir_max_unaligned,  init_s8_minmax,  step_s8_max,  step_ld_ip_s8_max,  epilogue_ir_max_s8
esp32p4_ir_aligned_template   dl_esp32p4_s16_reduce_ir_max_aligned,   init_s16_minmax, step_s16_max, step_ld_ip_s16_max, epilogue_ir_max_s16
esp32p4_ir_unaligned_template dl_esp32p4_s16_reduce_ir_max_unaligned, init_s16_minmax, step_s16_max, step_ld_ip_s16_max, epilogue_ir_max_s16

esp32p4_ir_aligned_template   dl_esp32p4_s8_reduce_ir_min_aligned,    init_s8_minmax,  step_s8_min,  step_ld_ip_s8_min,  epilogue_ir_min_s8
esp32p4_ir_unaligned_template dl_esp32p4_s8_reduce_ir_min_unaligned,  init_s8_minmax,  step_s8_min,  step_ld_ip_s8_min,  epilogue_ir_min_s8
esp32p4_ir_aligned_template   dl_esp32p4_s16_reduce_ir_min_aligned,   init_s16_minmax, step_s16_min, step_ld_ip_s16_min, epilogue_ir_min_s16
esp32p4_ir_unaligned_template dl_esp32p4_s16_reduce_ir_min_unaligned, init_s16_minmax, step_s16_min, step_ld_ip_s16_min, epilogue_ir_min_s16


/* ==========================================================================
 * Part 4: Self-Contained InnerKeep Templates & Kernel Instantiations
 * ========================================================================== */

/* 1a. Full-Row Aligned Direct-Output Template for QACC ops (uses fused vmulas.*.qacc.ld.xp) */
.macro esp32p4_ik_qacc_aligned_template fname, init_macro, step_macro, step_ld_xp_macro, extract_macro
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    esp32p4_keep_init
    sw   s0, 96(sp)
    sw   s1, 100(sp)
    sw   s8, 104(sp)
.Lkeep_slice\@:
    mv   a0, s2
    mv   a1, s3
    lw   s0, 0(a2)            // s0 = c_div_x (>= 1)
    lw   a4, 12(a2)           // a4 = rows (>= 1)
    lw   a5, 16(a2)           // a5 = row_stride (multiple of 16)
    mv   s1, a1               // s1 = current tile col_base
.Ltile_loop\@:
    mv   a1, s1
    \init_macro
    esp32p4_odo_init
.Lseg_loop\@:
    mv   a3, a1
    esp.vld.128.xp q0, a3, a5
    addi s8, a4, -1
    beqz s8, .Lal_last1\@
    esp.vld.128.xp q1, a3, a5
    addi s8, s8, -1
    andi t3, s8, 1
    srli s8, s8, 1
    beqz s8, .Lal_rem\@
    esp32p4_hwlp_begin 0, s8, .Lal_chk\@, .Lal_lp_2b_\@
        \step_ld_xp_macro q0, a3, a5, q0, .Lal_lp_2a_\@
        \step_ld_xp_macro q1, a3, a5, q1, .Lal_lp_2b_\@
    esp32p4_hwlp_end s8, .Lal_chk\@
.Lal_rem\@:
    beqz t3, .Lal_last2\@
    \step_ld_xp_macro q0, a3, a5, q0, .Lal_lp_rem\@
.Lal_last2\@:
    \step_macro q0, .Lal_end2_a\@
    \step_macro q1, .Lal_end2_b\@
    j    .Lal_seg_done\@
.Lal_last1\@:
    \step_macro q0, .Lal_end1\@
.Lal_seg_done\@:
    esp32p4_odo_step .Lseg_loop\@
    \extract_macro
    esp.vst.128.ip q3, a0, 16
    addi s1, s1, 16
    addi s0, s0, -1
    bnez s0, .Ltile_loop\@
    lw   s0, 96(sp)
    lw   s1, 100(sp)
    lw   s8, 104(sp)
    esp32p4_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

/* 1b. Full-Row Aligned Direct-Output Template for MinMax ops */
.macro esp32p4_ik_out_aligned_template fname, init_macro, step_macro, extract_macro
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    esp32p4_keep_init
    sw   s0, 96(sp)
    sw   s1, 100(sp)
.Lkeep_slice\@:
    mv   a0, s2
    mv   a1, s3
    lw   s0, 0(a2)            // s0 = c_div_x (>= 1)
    lw   a4, 12(a2)           // a4 = rows (>= 1)
    lw   a5, 16(a2)           // a5 = row_stride (multiple of 16)
    mv   s1, a1               // s1 = current tile col_base
.Ltile_loop\@:
    mv   a1, s1
    li   t3, 15
    \init_macro
    esp32p4_odo_init
.Lseg_loop\@:
    mv   a3, a1
    esp32p4_hwlp_begin_ro 0, a4, t0, .Lal_chk\@, .Lal_lp\@
        esp.vld.128.xp q0, a3, a5
        \step_macro q0, .Lal_lp\@
    esp32p4_hwlp_end t0, .Lal_chk\@
    esp32p4_odo_step .Lseg_loop\@
    \extract_macro
    esp.vst.128.ip q3, a0, 16
    addi s1, s1, 16
    addi s0, s0, -1
    bnez s0, .Ltile_loop\@
    lw   s0, 96(sp)
    lw   s1, 100(sp)
    esp32p4_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

/* Zero-RMW exact byte-store helper for unaligned InnerKeep tail tiles (1..15 bytes).
 * a0: arbitrary byte-aligned dst ptr, s0: count in [1..15], q3[0..count-1]: data, t4: return addr.
 * Uses ESP32-P4 hardware unaligned sw/sh and static lane extraction (no RMW, dual-core safe).
 * Clobbers: a0 (advanced by count), t3, t5.
 */
    .section .text.dl_esp32p4_reduce_store, "ax", @progbits
    .option norvc
    .balign 4
dl_esp32p4_reduce_store_exact:
    andi t5, s0, 8
    beqz t5, .Lp4_red_st_0_7
    esp.movi.32.a q3, t3, 0
    sw   t3, 0(a0)
    esp.movi.32.a q3, t3, 1
    sw   t3, 4(a0)
    addi a0, a0, 8
    andi t5, s0, 4
    beqz t5, .Lp4_red_st_w2
    esp.movi.32.a q3, t3, 2
    sw   t3, 0(a0)
    addi a0, a0, 4
    esp.movi.32.a q3, t3, 3
    j    .Lp4_red_st_sub4
.Lp4_red_st_w2:
    esp.movi.32.a q3, t3, 2
    j    .Lp4_red_st_sub4
.Lp4_red_st_0_7:
    andi t5, s0, 4
    beqz t5, .Lp4_red_st_w0
    esp.movi.32.a q3, t3, 0
    sw   t3, 0(a0)
    addi a0, a0, 4
    esp.movi.32.a q3, t3, 1
.Lp4_red_st_sub4:
    andi t5, s0, 2
    beqz t5, .Lp4_red_st_b1
    sh   t3, 0(a0)
    addi a0, a0, 2
    srli t3, t3, 16
.Lp4_red_st_b1:
    andi t5, s0, 1
    beqz t5, .Lp4_red_st_ret
    sb   t3, 0(a0)
    addi a0, a0, 1
.Lp4_red_st_ret:
    jr   t4
.Lp4_red_st_w0:
    esp.movi.32.a q3, t3, 0
    andi t5, s0, 2
    beqz t5, .Lp4_red_st_b1
    sh   t3, 0(a0)
    addi a0, a0, 2
    srli t3, t3, 16
    andi t5, s0, 1
    beqz t5, .Lp4_red_st_ret
    sb   t3, 0(a0)
    addi a0, a0, 1
    jr   t4
    .size dl_esp32p4_reduce_store_exact, .-dl_esp32p4_reduce_store_exact

/* 2. Full-Row Unaligned Zero-RMW Direct-Output Template (c_div_x full tiles + c_remainder exact tail) */
.macro esp32p4_ik_out_unaligned_template fname, init_macro, step_macro, extract_macro
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    esp32p4_keep_init
    sw   s0, 96(sp)
    sw   s1, 100(sp)
    sw   s8, 104(sp)
    sw   s9, 108(sp)
.Lkeep_slice\@:
    mv   a0, s2
    mv   a1, s3
    lw   s0, 0(a2)            // s0 = c_div_x
    lw   a4, 12(a2)           // a4 = rows (>= 1)
    lw   a5, 16(a2)           // a5 = row_stride
    mv   s1, a1               // s1 = current tile col_base
    andi s8, a0, 15           // s8 = out_off (0..15); 0 enables 16B vst.128.ip on full tiles
    beqz s0, .Ltail_tile\@
.Ltile_loop\@:
    mv   a1, s1
    li   t3, 15               // wm1 = 15 (safe even when off == 0 on last row)
    \init_macro
    esp32p4_odo_init
    sub  s9, a5, t3           // s9 = row_stride - 15
.Lseg_loop\@:
    mv   a3, a1
    esp32p4_hwlp_begin_ro 0, a4, t0, .Lunal_chk\@, .Lunal_lp\@
        esp.ld.128.usar.xp q0, a3, t3
        esp.vld.128.xp     q2, a3, s9
        esp.src.q          q0, q0, q2
        \step_macro q0, .Lunal_lp\@
    esp32p4_hwlp_end t0, .Lunal_chk\@
    esp32p4_odo_step .Lseg_loop\@
    \extract_macro
    beqz s8, .Lal_store\@
    esp.movi.32.a q3, t3, 0
    sw   t3, 0(a0)
    esp.movi.32.a q3, t3, 1
    sw   t3, 4(a0)
    esp.movi.32.a q3, t3, 2
    sw   t3, 8(a0)
    esp.movi.32.a q3, t3, 3
    sw   t3, 12(a0)
    addi a0, a0, 16
    j    .Ltile_next\@
.Lal_store\@:
    esp.vst.128.ip q3, a0, 16
.Ltile_next\@:
    addi s1, s1, 16
    addi s0, s0, -1
    bnez s0, .Ltile_loop\@
.Ltail_tile\@:
    lw   s0, 4(a2)            // s0 = c_remainder (0..15)
    beqz s0, .Ldone\@
    mv   a1, s1
    addi t3, s0, -1           // wm1 = c_remainder - 1 (0..14)
    \init_macro
    esp32p4_odo_init
    sub  s9, a5, t3           // s9 = row_stride - wm1
.Ltail_seg_loop\@:
    mv   a3, a1
    esp32p4_hwlp_begin_ro 0, a4, t0, .Ltail_chk\@, .Ltail_lp\@
        esp.ld.128.usar.xp q0, a3, t3
        esp.vld.128.xp     q2, a3, s9
        esp.src.q          q0, q0, q2
        \step_macro q0, .Ltail_lp\@
    esp32p4_hwlp_end t0, .Ltail_chk\@
    esp32p4_odo_step .Ltail_seg_loop\@
    \extract_macro 1
    jal  t4, dl_esp32p4_reduce_store_exact
.Ldone\@:
    lw   s0, 96(sp)
    lw   s1, 100(sp)
    lw   s8, 104(sp)
    lw   s9, 108(sp)
    esp32p4_keep_step .Lkeep_slice\@
    .size \fname, .-\fname
.endm

/* Sum (InnerKeep) */
esp32p4_ik_qacc_aligned_template  dl_esp32p4_s8_reduce_ik_sum_aligned,    init_s8_sum_qacc,  step_s8_sum_qacc,     step_ld_xp_s8_sum_qacc,     extract_ik_qacc_s8
esp32p4_ik_out_unaligned_template dl_esp32p4_s8_reduce_ik_sum_unaligned,  init_s8_sum_qacc,  step_s8_sum_qacc,     extract_ik_qacc_s8
esp32p4_ik_qacc_aligned_template  dl_esp32p4_s16_reduce_ik_sum_aligned,   init_s16_sum_qacc, step_s16_sum_qacc,    step_ld_xp_s16_sum_qacc,    extract_ik_qacc_s16
esp32p4_ik_out_unaligned_template dl_esp32p4_s16_reduce_ik_sum_unaligned, init_s16_sum_qacc, step_s16_sum_qacc,    extract_ik_qacc_s16

/* Mean (InnerKeep) */
esp32p4_ik_qacc_aligned_template  dl_esp32p4_s8_reduce_ik_mean_aligned,    init_s8_sum_qacc,  step_s8_sum_qacc,    step_ld_xp_s8_sum_qacc,     extract_ik_mean_s8
esp32p4_ik_out_unaligned_template dl_esp32p4_s8_reduce_ik_mean_unaligned,  init_s8_sum_qacc,  step_s8_sum_qacc,    extract_ik_mean_s8
esp32p4_ik_qacc_aligned_template  dl_esp32p4_s16_reduce_ik_mean_aligned,   init_s16_sum_qacc, step_s16_sum_qacc,   step_ld_xp_s16_sum_qacc,    extract_ik_mean_s16
esp32p4_ik_out_unaligned_template dl_esp32p4_s16_reduce_ik_mean_unaligned, init_s16_sum_qacc, step_s16_sum_qacc,   extract_ik_mean_s16

/* L1 (InnerKeep) */
esp32p4_ik_qacc_aligned_template  dl_esp32p4_s8_reduce_ik_l1_aligned,     init_s8_sum_qacc,  step_s8_l1_qacc,      step_ld_xp_s8_l1_qacc,      extract_ik_qacc_s8
esp32p4_ik_out_unaligned_template dl_esp32p4_s8_reduce_ik_l1_unaligned,   init_s8_sum_qacc,  step_s8_l1_qacc,      extract_ik_qacc_s8
esp32p4_ik_qacc_aligned_template  dl_esp32p4_s16_reduce_ik_l1_aligned,    init_s16_sum_qacc, step_s16_l1_qacc,     step_ld_xp_s16_l1_qacc,     extract_ik_qacc_s16
esp32p4_ik_out_unaligned_template dl_esp32p4_s16_reduce_ik_l1_unaligned,  init_s16_sum_qacc, step_s16_l1_qacc,     extract_ik_qacc_s16

/* SumSquare (InnerKeep) */
esp32p4_ik_qacc_aligned_template  dl_esp32p4_s8_reduce_ik_sum_sq_aligned,    init_sum_sq_qacc,  step_s8_sum_sq_qacc,  step_ld_xp_s8_sum_sq_qacc,  extract_ik_qacc_s8
esp32p4_ik_out_unaligned_template dl_esp32p4_s8_reduce_ik_sum_sq_unaligned,  init_sum_sq_qacc,  step_s8_sum_sq_qacc,  extract_ik_qacc_s8
esp32p4_ik_qacc_aligned_template  dl_esp32p4_s16_reduce_ik_sum_sq_aligned,   init_sum_sq_qacc,  step_s16_sum_sq_qacc, step_ld_xp_s16_sum_sq_qacc, extract_ik_qacc_s16
esp32p4_ik_out_unaligned_template dl_esp32p4_s16_reduce_ik_sum_sq_unaligned, init_sum_sq_qacc,  step_s16_sum_sq_qacc, extract_ik_qacc_s16

/* L2 (InnerKeep) */
esp32p4_ik_qacc_aligned_template  dl_esp32p4_s8_reduce_ik_l2_aligned,        init_sum_sq_qacc,  step_s8_sum_sq_qacc,  step_ld_xp_s8_sum_sq_qacc,  extract_ik_l2_s8
esp32p4_ik_out_unaligned_template dl_esp32p4_s8_reduce_ik_l2_unaligned,      init_sum_sq_qacc,  step_s8_sum_sq_qacc,  extract_ik_l2_s8
esp32p4_ik_qacc_aligned_template  dl_esp32p4_s16_reduce_ik_l2_aligned,       init_sum_sq_qacc,  step_s16_sum_sq_qacc, step_ld_xp_s16_sum_sq_qacc, extract_ik_l2_s16
esp32p4_ik_out_unaligned_template dl_esp32p4_s16_reduce_ik_l2_unaligned,     init_sum_sq_qacc,  step_s16_sum_sq_qacc, extract_ik_l2_s16

/* LogSum (InnerKeep) */
esp32p4_ik_qacc_aligned_template  dl_esp32p4_s8_reduce_ik_log_sum_aligned,    init_s8_sum_qacc,  step_s8_sum_qacc,     step_ld_xp_s8_sum_qacc,     extract_ik_log_sum_s8
esp32p4_ik_out_unaligned_template dl_esp32p4_s8_reduce_ik_log_sum_unaligned,  init_s8_sum_qacc,  step_s8_sum_qacc,     extract_ik_log_sum_s8
esp32p4_ik_qacc_aligned_template  dl_esp32p4_s16_reduce_ik_log_sum_aligned,   init_s16_sum_qacc, step_s16_sum_qacc,    step_ld_xp_s16_sum_qacc,    extract_ik_log_sum_s16
esp32p4_ik_out_unaligned_template dl_esp32p4_s16_reduce_ik_log_sum_unaligned, init_s16_sum_qacc, step_s16_sum_qacc,    extract_ik_log_sum_s16

/* Max / Min (InnerKeep) */
esp32p4_ik_out_aligned_template   dl_esp32p4_s8_reduce_ik_max_aligned,    init_ik_minmax, step_s8_max,  extract_ik_q3_noop
esp32p4_ik_out_unaligned_template dl_esp32p4_s8_reduce_ik_max_unaligned,  init_ik_minmax, step_s8_max,  extract_ik_q3_noop
esp32p4_ik_out_aligned_template   dl_esp32p4_s16_reduce_ik_max_aligned,   init_ik_minmax, step_s16_max, extract_ik_q3_noop
esp32p4_ik_out_unaligned_template dl_esp32p4_s16_reduce_ik_max_unaligned, init_ik_minmax, step_s16_max, extract_ik_q3_noop

esp32p4_ik_out_aligned_template   dl_esp32p4_s8_reduce_ik_min_aligned,    init_ik_minmax, step_s8_min,  extract_ik_q3_noop
esp32p4_ik_out_unaligned_template dl_esp32p4_s8_reduce_ik_min_unaligned,  init_ik_minmax, step_s8_min,  extract_ik_q3_noop
esp32p4_ik_out_aligned_template   dl_esp32p4_s16_reduce_ik_min_aligned,   init_ik_minmax, step_s16_min, extract_ik_q3_noop
esp32p4_ik_out_unaligned_template dl_esp32p4_s16_reduce_ik_min_unaligned, init_ik_minmax, step_s16_min, extract_ik_q3_noop

/* ==========================================================================
 * Part 5: Cold s8 InnerKeep 64-bit Kernels (QACC Watermark -> 16 x int64)
 * Stack layout (frame_size = 320):
 *   [0..31]:    red_coord[8]
 *   [32..95]:   64B QACC dump / output staging buffer
 *   [96..111]:  saved s0, s1, s8, s9
 *   [112..127]: saved s2..s5
 *   [128..159]: keep_coord[8]
 *   [160..287]: 16 x int64 wide accumulators
 *   [288..295]: saved s10 (rem), s11 (cap)
 *   [296..299]: wm1 (unaligned width - 1)
 * ========================================================================== */

/* Dump 16 x int32 QACC lanes -> sign-extend & add into 16 x int64 at 160..287(sp), zero QACC.
 * Clobbers ONLY t0..t5 (preserves a0..a7, t6, s0..s11, q4, q6). */
.macro esp32p4_flush_qacc_s8_s64
    addi t3, sp, 32
    esp.st.qacc.l.l.128.ip t3, 16
    esp.st.qacc.l.h.128.ip t3, 16
    esp.st.qacc.h.l.128.ip t3, 16
    esp.st.qacc.h.h.128.ip t3, -48
    esp.zero.qacc
    mv   t0, t3
    addi t1, sp, 160
    li   t2, 16
    esp32p4_hwlp_begin 0, t2, .Lfl_qacc_lp\@, 1f
        lw   t3, 0(t0)
        srai t4, t3, 31
        lw   t5, 0(t1)
        add  t5, t5, t3
        sltu t3, t5, t3
        sw   t5, 0(t1)
        lw   t5, 4(t1)
        add  t5, t5, t4
        add  t5, t5, t3
        sw   t5, 4(t1)
        addi t0, t0, 4
1:      addi t1, t1, 8
    esp32p4_hwlp_end t2, .Lfl_qacc_lp\@
.endm

.macro esp32p4_ik_run_rows_s64 count_reg, step_macro, step_ld_xp_macro, is_aligned, done_lbl
.if \is_aligned
    esp.vld.128.xp q0, a3, a5
    addi t0, \count_reg, -1
    beqz t0, .Liks64_last1\@
    esp.vld.128.xp q1, a3, a5
    addi t0, t0, -1
    andi t3, t0, 1
    srli t0, t0, 1
    beqz t0, .Liks64_rem\@
    esp32p4_hwlp_begin 0, t0, .Liks64_al_chk\@, .Liks64_lp_2b_\@
        \step_ld_xp_macro q0, a3, a5, q0, .Liks64_lp_2a_\@
        \step_ld_xp_macro q1, a3, a5, q1, .Liks64_lp_2b_\@
    esp32p4_hwlp_end t0, .Liks64_al_chk\@
.Liks64_rem\@:
    beqz t3, .Liks64_last2\@
    \step_ld_xp_macro q0, a3, a5, q0, .Liks64_lp_rem\@
.Liks64_last2\@:
    \step_macro q0, .Liks64_end2_a\@
    \step_macro q1, .Liks64_end2_b\@
    j    \done_lbl
.Liks64_last1\@:
    \step_macro q0, .Liks64_end1\@
\done_lbl:
.else
    lw   t3, 296(sp)
    esp32p4_hwlp_begin_ro 0, \count_reg, t0, .Liks64_un_chk\@, .Liks64_unal_lp\@
        esp.ld.128.usar.xp q0, a3, t3
        esp.vld.128.xp     q2, a3, s9
        esp.src.q          q0, q0, q2
        \step_macro q0, .Liks64_unal_lp\@
    esp32p4_hwlp_end t0, .Liks64_un_chk\@
\done_lbl:
.endif
.endm

.macro esp32p4_ik_s64_tile_eval init_macro, step_macro, step_ld_xp_macro, kmax_hi, is_aligned
    \init_macro
    addi t3, sp, 160
    esp.vst.128.ip q4, t3, 16
    esp.vst.128.ip q4, t3, 16
    esp.vst.128.ip q4, t3, 16
    esp.vst.128.ip q4, t3, 16
    esp.vst.128.ip q4, t3, 16
    esp.vst.128.ip q4, t3, 16
    esp.vst.128.ip q4, t3, 16
    esp.vst.128.ip q4, t3, 0
    lui  s11, \kmax_hi
    esp32p4_odo_init
.Ls64_seg\@:
    mv   a3, a1
    mv   s10, a4
.Ls64_chunk\@:
    blt  s11, s10, .Ls64_split\@
    esp32p4_ik_run_rows_s64 s10, \step_macro, \step_ld_xp_macro, \is_aligned, .Ls64_rem_done\@
    sub  s11, s11, s10
    bnez s11, .Ls64_seg_done\@
    esp32p4_flush_qacc_s8_s64
    lui  s11, \kmax_hi
    j    .Ls64_seg_done\@
.Ls64_split\@:
    esp32p4_ik_run_rows_s64 s11, \step_macro, \step_ld_xp_macro, \is_aligned, .Ls64_cap_done\@
    sub  s10, s10, s11
    esp32p4_flush_qacc_s8_s64
    lui  s11, \kmax_hi
    j    .Ls64_chunk\@
.Ls64_seg_done\@:
    esp32p4_odo_step .Ls64_seg\@
    lui  t0, \kmax_hi
    beq  s11, t0, .Ls64_tile_done\@
    esp32p4_flush_qacc_s8_s64
.Ls64_tile_done\@:
.endm

.macro extract_ik_s64_qacc_s8 is_tail=0
    addi a3, sp, 160
    esp.ld.qacc.l.l.128.ip a3, 16
    esp.ld.qacc.l.h.128.ip a3, 16
    esp.ld.qacc.h.l.128.ip a3, 16
    esp.ld.qacc.h.h.128.ip a3, 0
    extract_ik_qacc_s16
    addi t4, sp, 32
    esp.vst.128.ip q3, t4, 0
    addi a3, sp, 224
    esp.ld.qacc.l.l.128.ip a3, 16
    esp.ld.qacc.l.h.128.ip a3, 16
    esp.ld.qacc.h.l.128.ip a3, 16
    esp.ld.qacc.h.h.128.ip a3, 0
    extract_ik_qacc_s16
    addi t4, sp, 48
    esp.vst.128.ip q3, t4, 0
    li   t4, -128
    li   t5, 127
    addi t0, sp, 32
    addi t1, sp, 32
    li   t2, 16
    esp32p4_hwlp_begin 0, t2, .Lex_s64_qacc_lp\@, 1f
        lh      t3, 0(t0)
        esp.sat t3, t4, t5
        sb      t3, 0(t1)
        addi    t0, t0, 2
1:      addi    t1, t1, 1
    esp32p4_hwlp_end t2, .Lex_s64_qacc_lp\@
    addi a3, sp, 32
    esp.vld.128.ip q3, a3, 0
.endm

.macro extract_ik_s64_mean_s8 is_tail=0
    flw  ft0, 120(a2)
    lui  a5, 0x4f800
    fmv.w.x ft2, a5
    li   t4, -128
    li   t5, 127
    addi t0, sp, 160
    addi t1, sp, 32
.if \is_tail
    mv   t2, s0
.else
    li   t2, 16
.endif
1:
    lw       t3, 0(t0)
    lw       a4, 4(t0)
    esp32p4_i64_to_f32 ft1, t3, a4, ft2, ft3
    fdiv.s   ft1, ft1, ft0, rne
    fcvt.w.s t3, ft1, rne
    esp.sat  t3, t4, t5
    sb       t3, 0(t1)
    addi     t0, t0, 8
    addi     t1, t1, 1
    addi     t2, t2, -1
    bnez     t2, 1b
    lw       a4, 12(a2)
    lw       a5, 16(a2)
    addi     a3, sp, 32
    esp.vld.128.ip q3, a3, 0
.endm

.macro extract_ik_s64_l2_s8 is_tail=0
    flw  ft0, 120(a2)
    lui  a5, 0x4f800
    fmv.w.x ft2, a5
    li   t4, -128
    li   t5, 127
    addi t0, sp, 160
    addi t1, sp, 32
.if \is_tail
    mv   t2, s0
.else
    li   t2, 16
.endif
1:
    lw       t3, 0(t0)
    lw       a4, 4(t0)
    esp32p4_i64_to_f32 ft1, t3, a4, ft2, ft3
    fsqrt.s  ft1, ft1, rne
    fmul.s   ft1, ft1, ft0, rne
    fcvt.w.s t3, ft1, rne
    esp.sat  t3, t4, t5
    sb       t3, 0(t1)
    addi     t0, t0, 8
    addi     t1, t1, 1
    addi     t2, t2, -1
    bnez     t2, 1b
    lw       a4, 12(a2)
    lw       a5, 16(a2)
    addi     a3, sp, 32
    esp.vld.128.ip q3, a3, 0
.endm

.macro extract_ik_s64_log_sum_s8 is_tail=0
    addi sp, sp, -32               // s64 acc is at 192..319(sp), out buf at 64..79(sp)
    sw   ra, 0(sp)
    sw   a0, 4(sp)
    sw   a2, 8(sp)
    sw   t6, 12(sp)
    addi t0, sp, 192
    sw   t0, 16(sp)
    addi t1, sp, 64
    sw   t1, 20(sp)
.if \is_tail
    sw   s0, 24(sp)
.else
    li   t2, 16
    sw   t2, 24(sp)
.endif
1:
    lw   t0, 16(sp)
    lw   a0, 0(t0)
    lw   a1, 4(t0)
    addi t0, t0, 8
    sw   t0, 16(sp)
    lw   a2, 8(sp)
    call dl_reduce_logsum_epilogue_s8
    lw   t1, 20(sp)
    sb   a0, 0(t1)
    addi t1, t1, 1
    sw   t1, 20(sp)
    lw   t2, 24(sp)
    addi t2, t2, -1
    sw   t2, 24(sp)
    bnez t2, 1b
    lw   t6, 12(sp)
    lw   a2, 8(sp)
    lw   a0, 4(sp)
    lw   ra, 0(sp)
    addi sp, sp, 32
    lw   a4, 12(a2)
    lw   a5, 16(a2)
    esp.zero.q q4
    esp.vcmp.eq.s8 q6, q4, q4
    esp.vsub.s8 q6, q4, q6
    addi a3, sp, 32
    esp.vld.128.ip q3, a3, 0
.endm

.macro esp32p4_ik_s64_aligned_template fname, init_macro, step_macro, step_ld_xp_macro, extract_macro, kmax_hi
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    esp32p4_keep_init 320
    sw   s0, 96(sp)
    sw   s1, 100(sp)
    sw   s10, 288(sp)
    sw   s11, 292(sp)
.Lkeep_slice\@:
    mv   a0, s2
    mv   a1, s3
    lw   s0, 0(a2)
    lw   a4, 12(a2)
    lw   a5, 16(a2)
    mv   s1, a1
.Ltile_loop\@:
    mv   a1, s1
    esp32p4_ik_s64_tile_eval \init_macro, \step_macro, \step_ld_xp_macro, \kmax_hi, 1
    \extract_macro
    esp.vst.128.ip q3, a0, 16
    addi s1, s1, 16
    addi s0, s0, -1
    bnez s0, .Ltile_loop\@
    lw   s0, 96(sp)
    lw   s1, 100(sp)
    lw   s10, 288(sp)
    lw   s11, 292(sp)
    esp32p4_keep_step .Lkeep_slice\@, 320
    .size \fname, .-\fname
.endm

.macro esp32p4_ik_s64_unaligned_template fname, init_macro, step_macro, extract_macro, kmax_hi
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    esp32p4_keep_init 320
    sw   s0, 96(sp)
    sw   s1, 100(sp)
    sw   s8, 104(sp)
    sw   s9, 108(sp)
    sw   s10, 288(sp)
    sw   s11, 292(sp)
.Lkeep_slice\@:
    mv   a0, s2
    mv   a1, s3
    lw   s0, 0(a2)
    lw   a4, 12(a2)
    lw   a5, 16(a2)
    mv   s1, a1
    andi s8, a0, 15
    beqz s0, .Ltail_tile\@
.Ltile_loop\@:
    mv   a1, s1
    li   t3, 15
    sw   t3, 296(sp)
    sub  s9, a5, t3
    esp32p4_ik_s64_tile_eval \init_macro, \step_macro, extract_ik_q3_noop, \kmax_hi, 0
    \extract_macro
    beqz s8, .Lal_store\@
    esp.movi.32.a q3, t3, 0
    sw   t3, 0(a0)
    esp.movi.32.a q3, t3, 1
    sw   t3, 4(a0)
    esp.movi.32.a q3, t3, 2
    sw   t3, 8(a0)
    esp.movi.32.a q3, t3, 3
    sw   t3, 12(a0)
    addi a0, a0, 16
    j    .Ltile_next\@
.Lal_store\@:
    esp.vst.128.ip q3, a0, 16
.Ltile_next\@:
    addi s1, s1, 16
    addi s0, s0, -1
    bnez s0, .Ltile_loop\@
.Ltail_tile\@:
    lw   s0, 4(a2)
    beqz s0, .Ldone\@
    mv   a1, s1
    addi t3, s0, -1
    sw   t3, 296(sp)
    sub  s9, a5, t3
    esp32p4_ik_s64_tile_eval \init_macro, \step_macro, extract_ik_q3_noop, \kmax_hi, 0
    \extract_macro 1
    jal  t4, dl_esp32p4_reduce_store_exact
.Ldone\@:
    lw   s0, 96(sp)
    lw   s1, 100(sp)
    lw   s8, 104(sp)
    lw   s9, 108(sp)
    lw   s10, 288(sp)
    lw   s11, 292(sp)
    esp32p4_keep_step .Lkeep_slice\@, 320
    .size \fname, .-\fname
.endm

/* Cold s8 InnerKeep 64-bit Instantiations (kmax = 0x800<<12 = 8,388,608 linear; 0x10<<12 = 65,536 square) */
esp32p4_ik_s64_aligned_template   dl_esp32p4_s8_reduce_ik_sum_aligned_s64,     init_s8_sum_qacc, step_s8_sum_qacc,    step_ld_xp_s8_sum_qacc,    extract_ik_s64_qacc_s8,    0x800
esp32p4_ik_s64_unaligned_template dl_esp32p4_s8_reduce_ik_sum_unaligned_s64,   init_s8_sum_qacc, step_s8_sum_qacc,                               extract_ik_s64_qacc_s8,    0x800
esp32p4_ik_s64_aligned_template   dl_esp32p4_s8_reduce_ik_mean_aligned_s64,    init_s8_sum_qacc, step_s8_sum_qacc,    step_ld_xp_s8_sum_qacc,    extract_ik_s64_mean_s8,    0x800
esp32p4_ik_s64_unaligned_template dl_esp32p4_s8_reduce_ik_mean_unaligned_s64,  init_s8_sum_qacc, step_s8_sum_qacc,                               extract_ik_s64_mean_s8,    0x800
esp32p4_ik_s64_aligned_template   dl_esp32p4_s8_reduce_ik_l1_aligned_s64,      init_s8_sum_qacc, step_s8_l1_qacc,     step_ld_xp_s8_l1_qacc,     extract_ik_s64_qacc_s8,    0x800
esp32p4_ik_s64_unaligned_template dl_esp32p4_s8_reduce_ik_l1_unaligned_s64,    init_s8_sum_qacc, step_s8_l1_qacc,                                extract_ik_s64_qacc_s8,    0x800
esp32p4_ik_s64_aligned_template   dl_esp32p4_s8_reduce_ik_sum_sq_aligned_s64,  init_sum_sq_qacc, step_s8_sum_sq_qacc, step_ld_xp_s8_sum_sq_qacc, extract_ik_s64_qacc_s8,    0x10
esp32p4_ik_s64_unaligned_template dl_esp32p4_s8_reduce_ik_sum_sq_unaligned_s64,init_sum_sq_qacc, step_s8_sum_sq_qacc,                            extract_ik_s64_qacc_s8,    0x10
esp32p4_ik_s64_aligned_template   dl_esp32p4_s8_reduce_ik_l2_aligned_s64,      init_sum_sq_qacc, step_s8_sum_sq_qacc, step_ld_xp_s8_sum_sq_qacc, extract_ik_s64_l2_s8,      0x10
esp32p4_ik_s64_unaligned_template dl_esp32p4_s8_reduce_ik_l2_unaligned_s64,    init_sum_sq_qacc, step_s8_sum_sq_qacc,                            extract_ik_s64_l2_s8,      0x10
esp32p4_ik_s64_aligned_template   dl_esp32p4_s8_reduce_ik_log_sum_aligned_s64, init_s8_sum_qacc, step_s8_sum_qacc,    step_ld_xp_s8_sum_qacc,    extract_ik_s64_log_sum_s8, 0x800
esp32p4_ik_s64_unaligned_template dl_esp32p4_s8_reduce_ik_log_sum_unaligned_s64,init_s8_sum_qacc,step_s8_sum_qacc,                               extract_ik_s64_log_sum_s8, 0x800

    .option pop
