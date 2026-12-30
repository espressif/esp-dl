/*
 * All-in-Assembly PIE V2 SIMD LpNormalization kernels for ESP32-P4.
 *
 * Exports 8 self-contained 1-Arg kernels (`void (*)(void *args)`):
 *   - dl_esp32p4_s8_lpnorm_ir_l1,  dl_esp32p4_s8_lpnorm_ir_l2
 *   - dl_esp32p4_s8_lpnorm_ik_l1,  dl_esp32p4_s8_lpnorm_ik_l2
 *   - dl_esp32p4_s16_lpnorm_ir_l1, dl_esp32p4_s16_lpnorm_ir_l2
 *   - dl_esp32p4_s16_lpnorm_ik_l1, dl_esp32p4_s16_lpnorm_ik_l2
 *
 * LpNormTaskArgs ABI offsets:
 *    0: output_element (void *)
 *    4: input_element  (const void *)
 *    8: outer_num      (int32_t)
 *   12: reduce_len     (int32_t)
 *   16: inner_stride   (int32_t)
 *   20: row_stride_bytes   (int32_t)
 *   24: outer_stride_bytes (int32_t)
 *   28: out_scale      (float)
 *   32: p              (int32_t)
 *
 * Note: PIE 4-bit AR register encoding supports: s0, s1, a0..a5, t3..t6, s8..s11.
 */

    .option push
    .option norvc

#include "dl_esp32p4_common.inc"

/* Decompose positive float g = ft1 into 15-bit m_row (t4 in [16384, 32767]) and shift (t3 in [0, 31]). */
.macro p4_lpnorm_decompose_ft1
    fmv.x.w   t0, ft1
    srli      t1, t0, 23
    andi      t1, t1, 0xFF              // exp_ieee
    slli      t4, t0, 9
    srli      t4, t4, 17                // bits[22:8]
    lui       t0, 0x8                   // 0x8000 = 32768
    or        t4, t4, t0
    addi      t4, t4, 1
    srli      t4, t4, 1                 // m_row in [16384, 32768]
    bne       t4, t0, 1f
    srli      t4, t0, 1                 // 16384
    addi      t1, t1, 1
1:
    li        t3, 141                   // 15 + 126 = 141
    sub       t3, t3, t1                // shift = 141 - exp_ieee
    bgez      t3, 2f
    addi      t4, t0, -1                // m_row = 32767
    li        t3, 0                     // shift = 0
2:
    li        t0, 31
    blt       t3, t0, 3f
    li        t3, 31
3:
.endm


/* ==========================================================================
 * Part 1: InnerReduce s16 Kernels (dl_esp32p4_s16_lpnorm_ir_l1 / l2)
 * ========================================================================== */
.macro p4_s16_lpnorm_ir_impl fname, is_l1
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    mv   a4, a0                         // a4 = args
    lw   a5, 8(a4)                      // a5 = outer_num
    blez a5, .Ls16_ir_ret\@
    lw   a0, 0(a4)                      // a0 = output
    lw   a1, 4(a4)                      // a1 = input
    flw  ft8, 28(a4)                    // ft8 = out_scale
    lui  t0, 0x4f800
    fmv.w.x ft7, t0                     // ft7 = 2^32

    addi sp, sp, -64
    sw   s0,  32(sp)
    sw   s1,  36(sp)
    sw   s8,  40(sp)
    sw   s9,  44(sp)
    sw   s10, 48(sp)
    sw   s11, 52(sp)
    lw   s0, 12(a4)                     // s0 = reduce_len (n)

    esp.movx.r.cfg t6
    li   t1, 0xffffff0f
    and  t6, t6, t1
    ori  t6, t6, 0x60
    esp.movx.w.cfg t6

    esp.zero.q q4
    esp.vcmp.eq.s16 q6, q4, q4
    esp.vsub.s16 q6, q4, q6             // q6 = all 1s (int16)

.Ls16_ir_row_loop\@:
    srli t0, s0, 3                      // t0 = n / 8
    li   s8, 0                          // acc_lo
    li   s9, 0                          // acc_hi
    mv   t6, a1                         // t6 = scan ptr
    beqz t0, .Ls16_ir_p1_tail\@

    andi t1, a1, 15
    bnez t1, .Ls16_ir_p1_un\@

    .if \is_l1
    mv   t5, t0
.Ls16_ir_p1_al_l1_chunk\@:
    lui  t4, 0x100                      // 1,048,576 vectors (max XACC = 2^38 < 2^39-1)
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Ls16_ir_p1_al_l1_lp\@, .Ls16_ir_p1_al_l1\@
        esp.vld.128.ip      q0, t6, 16
        esp.vcmp.lt.s16     q5, q0, q4
        esp.orq             q5, q5, q6
.Ls16_ir_p1_al_l1\@: esp.vmulas.s16.xacc q0, q5
    esp32p4_hwlp_end t1, .Ls16_ir_p1_al_l1_lp\@
    addi s10, sp, 0
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Ls16_ir_p1_al_l1_chunk\@
    .else
    mv   t5, t0
.Ls16_ir_p1_al_chunk\@:
    li   t4, 63
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Ls16_ir_p1_al_l2_lp\@, .Ls16_ir_p1_al_l2\@
        esp.vld.128.ip      q0, t6, 16
.Ls16_ir_p1_al_l2\@: esp.vmulas.s16.xacc q0, q0
    esp32p4_hwlp_end t1, .Ls16_ir_p1_al_l2_lp\@
    addi s10, sp, 0
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Ls16_ir_p1_al_chunk\@
    .endif
    j    .Ls16_ir_p1_tail\@

.Ls16_ir_p1_un\@:
    esp.ld.128.usar.ip q1, t6, 16
    .if \is_l1
    mv   t5, t0
.Ls16_ir_p1_un_l1_chunk\@:
    lui  t4, 0x100                      // 1,048,576 vectors (max XACC = 2^38 < 2^39-1)
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Ls16_ir_p1_un_l1_lp\@, .Ls16_ir_p1_un_l1\@
        esp.ld.128.usar.ip  q2, t6, 16
        esp.src.q.qup       q0, q1, q2
        esp.vcmp.lt.s16     q5, q0, q4
        esp.orq             q5, q5, q6
.Ls16_ir_p1_un_l1\@: esp.vmulas.s16.xacc q0, q5
    esp32p4_hwlp_end t1, .Ls16_ir_p1_un_l1_lp\@
    addi s10, sp, 0
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Ls16_ir_p1_un_l1_chunk\@
    .else
    mv   t5, t0
.Ls16_ir_p1_un_chunk\@:
    li   t4, 63
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Ls16_ir_p1_un_l2_lp\@, .Ls16_ir_p1_un_l2\@
        esp.ld.128.usar.ip  q2, t6, 16
        esp.src.q.qup       q0, q1, q2
.Ls16_ir_p1_un_l2\@: esp.vmulas.s16.xacc q0, q0
    esp32p4_hwlp_end t1, .Ls16_ir_p1_un_l2_lp\@
    addi s10, sp, 0
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Ls16_ir_p1_un_chunk\@
    .endif
    addi t6, t6, -16

.Ls16_ir_p1_tail\@:
    andi t1, s0, 7
    beqz t1, .Ls16_ir_hdr\@
.Ls16_ir_p1_tail_lp\@:
    lh   t3, 0(t6)
    .if \is_l1
    bgez t3, 1f
    neg  t3, t3
1:
    add  s8, s8, t3
    sltu t4, s8, t3
    add  s9, s9, t4
    .else
    mul  t4, t3, t3
    add  s8, s8, t4
    sltu t4, s8, t4
    add  s9, s9, t4
    .endif
    addi t6, t6, 2
    addi t1, t1, -1
    bnez t1, .Ls16_ir_p1_tail_lp\@

.Ls16_ir_hdr\@:
    or   t0, s8, s9
    bnez t0, .Ls16_ir_nz\@
    li   t4, 0
    li   t3, 0
    j    .Ls16_ir_bcast\@
.Ls16_ir_nz\@:
    fcvt.s.wu ft0, s8, rne
    beqz s9, 1f
    fcvt.s.wu ft2, s9, rne
    fmadd.s   ft0, ft2, ft7, ft0, rne
1:
    .if !\is_l1
    fsqrt.s   ft0, ft0, rne
    .endif
    fdiv.s    ft1, ft8, ft0, rne
    p4_lpnorm_decompose_ft1
.Ls16_ir_bcast\@:
    esp.movi.32.q q7, t4, 0

    // Pass 2: Single-stage QACC scaling
    srli t0, s0, 3
    beqz t0, .Ls16_ir_p2_tail\@

    or   t1, a0, a1
    andi t1, t1, 15
    bnez t1, .Ls16_ir_p2_un\@

    esp32p4_hwlp_begin 0, t0, .Ls16_ir_p2_al_chk\@, .Ls16_ir_p2_al_end\@
        esp.vld.128.ip       q0, a1, 16
        esp.zero.qacc
        esp.vsmulas.s16.qacc q0, q7, 0
        esp.srcmb.s16.qacc   q3, t3, 1
.Ls16_ir_p2_al_end\@: esp.vst.128.ip q3, a0, 16
    esp32p4_hwlp_end t0, .Ls16_ir_p2_al_chk\@
    j    .Ls16_ir_p2_tail\@

.Ls16_ir_p2_un\@:
    mv   t6, a1
    esp.ld.128.usar.ip q1, t6, 16
.Ls16_ir_p2_un_lp\@:
    esp.ld.128.usar.ip   q2, t6, 16
    esp.src.q.qup        q0, q1, q2
    esp.zero.qacc
    esp.vsmulas.s16.qacc q0, q7, 0
    esp.srcmb.s16.qacc   q3, t3, 1

    esp.movi.32.a q3, t5, 0
    sh   t5, 0(a0)
    srli t5, t5, 16
    sh   t5, 2(a0)
    esp.movi.32.a q3, t5, 1
    sh   t5, 4(a0)
    srli t5, t5, 16
    sh   t5, 6(a0)
    esp.movi.32.a q3, t5, 2
    sh   t5, 8(a0)
    srli t5, t5, 16
    sh   t5, 10(a0)
    esp.movi.32.a q3, t5, 3
    sh   t5, 12(a0)
    srli t5, t5, 16
    sh   t5, 14(a0)
    addi a0, a0, 16
    addi a1, a1, 16
    addi t0, t0, -1
    bnez t0, .Ls16_ir_p2_un_lp\@

.Ls16_ir_p2_tail\@:
    andi t1, s0, 7
    beqz t1, .Ls16_ir_next\@
    addi s10, sp, 0
    mv   t0, t1
.Ls16_ir_cp_in\@:
    lh   s1, 0(a1)
    sh   s1, 0(s10)
    addi a1, a1, 2
    addi s10, s10, 2
    addi t0, t0, -1
    bnez t0, .Ls16_ir_cp_in\@

    addi s10, sp, 0
    esp.vld.128.ip       q0, s10, 0
    esp.zero.qacc
    esp.vsmulas.s16.qacc q0, q7, 0
    esp.srcmb.s16.qacc   q3, t3, 1
    esp.vst.128.ip       q3, s10, 0

    mv   t0, t1
.Ls16_ir_cp_out\@:
    lh   s1, 0(s10)
    sh   s1, 0(a0)
    addi s10, s10, 2
    addi a0, a0, 2
    addi t0, t0, -1
    bnez t0, .Ls16_ir_cp_out\@

.Ls16_ir_next\@:
    addi a5, a5, -1
    bnez a5, .Ls16_ir_row_loop\@

    lw   s0,  32(sp)
    lw   s1,  36(sp)
    lw   s8,  40(sp)
    lw   s9,  44(sp)
    lw   s10, 48(sp)
    lw   s11, 52(sp)
    addi sp, sp, 64
.Ls16_ir_ret\@:
    ret
    .size \fname, .-\fname
.endm

p4_s16_lpnorm_ir_impl dl_esp32p4_s16_lpnorm_ir_l1, 1
p4_s16_lpnorm_ir_impl dl_esp32p4_s16_lpnorm_ir_l2, 0


/* ==========================================================================
 * Part 2: InnerReduce s8 Kernels (dl_esp32p4_s8_lpnorm_ir_l1 / l2)
 * ========================================================================== */
.macro p4_s8_lpnorm_ir_impl fname, is_l1
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    mv   a4, a0                         // a4 = args
    lw   a5, 8(a4)                      // a5 = outer_num
    blez a5, .Ls8_ir_ret\@
    lw   a0, 0(a4)                      // a0 = output
    lw   a1, 4(a4)                      // a1 = input
    flw  ft8, 28(a4)                    // ft8 = out_scale
    lui  t0, 0x4f800
    fmv.w.x ft7, t0                     // ft7 = 2^32

    addi sp, sp, -64
    sw   s0,  32(sp)
    sw   s1,  36(sp)
    sw   s8,  40(sp)
    sw   s9,  44(sp)
    sw   s10, 48(sp)
    sw   s11, 52(sp)
    lw   s0, 12(a4)                     // s0 = reduce_len (n)

    esp.movx.r.cfg t6
    li   t1, 0xffffff0f
    and  t6, t6, t1
    ori  t6, t6, 0x60
    esp.movx.w.cfg t6

    esp.zero.q q4
    esp.vcmp.eq.s8 q6, q4, q4
    esp.vsub.s8 q6, q4, q6              // q6 = all 1s (int8)

.Ls8_ir_row_loop\@:
    srli t0, s0, 4                      // t0 = n / 16
    li   s8, 0                          // acc_lo
    li   s9, 0                          // acc_hi
    mv   t6, a1                         // t6 = scan ptr
    beqz t0, .Ls8_ir_p1_tail\@

    andi t1, a1, 15
    bnez t1, .Ls8_ir_p1_un\@

    mv   t5, t0
.Ls8_ir_p1_al_chunk\@:
    lui  t4, 0x100                      // 1,048,576 vectors (max XACC = 2^38 < 2^39-1)
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    .if \is_l1
    esp32p4_hwlp_begin_ro 0, t4, t1, .Ls8_ir_p1_al_l1_lp\@, .Ls8_ir_p1_al_l1\@
        esp.vld.128.ip     q0, t6, 16
        esp.vcmp.lt.s8     q5, q0, q4
        esp.orq            q5, q5, q6
.Ls8_ir_p1_al_l1\@: esp.vmulas.s8.xacc q0, q5
    esp32p4_hwlp_end t1, .Ls8_ir_p1_al_l1_lp\@
    .else
    esp32p4_hwlp_begin_ro 0, t4, t1, .Ls8_ir_p1_al_l2_lp\@, .Ls8_ir_p1_al_l2\@
        esp.vld.128.ip     q0, t6, 16
.Ls8_ir_p1_al_l2\@: esp.vmulas.s8.xacc q0, q0
    esp32p4_hwlp_end t1, .Ls8_ir_p1_al_l2_lp\@
    .endif
    mv   s10, sp
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Ls8_ir_p1_al_chunk\@
    j    .Ls8_ir_p1_tail\@

.Ls8_ir_p1_un\@:
    esp.ld.128.usar.ip q1, t6, 16
    mv   t5, t0
.Ls8_ir_p1_un_chunk\@:
    lui  t4, 0x100                      // 1,048,576 vectors (max XACC = 2^38 < 2^39-1)
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    .if \is_l1
    esp32p4_hwlp_begin_ro 0, t4, t1, .Ls8_ir_p1_un_l1_lp\@, .Ls8_ir_p1_un_l1\@
        esp.ld.128.usar.ip q2, t6, 16
        esp.src.q.qup      q0, q1, q2
        esp.vcmp.lt.s8     q5, q0, q4
        esp.orq            q5, q5, q6
.Ls8_ir_p1_un_l1\@: esp.vmulas.s8.xacc q0, q5
    esp32p4_hwlp_end t1, .Ls8_ir_p1_un_l1_lp\@
    .else
    esp32p4_hwlp_begin_ro 0, t4, t1, .Ls8_ir_p1_un_l2_lp\@, .Ls8_ir_p1_un_l2\@
        esp.ld.128.usar.ip q2, t6, 16
        esp.src.q.qup      q0, q1, q2
.Ls8_ir_p1_un_l2\@: esp.vmulas.s8.xacc q0, q0
    esp32p4_hwlp_end t1, .Ls8_ir_p1_un_l2_lp\@
    .endif
    mv   s10, sp
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Ls8_ir_p1_un_chunk\@
    addi t6, t6, -16

.Ls8_ir_p1_tail\@:
    andi t1, s0, 15
    beqz t1, .Ls8_ir_hdr\@
.Ls8_ir_p1_tail_lp\@:
    lb   t3, 0(t6)
    .if \is_l1
    bgez t3, 1f
    neg  t3, t3
1:
    add  s8, s8, t3
    sltu t3, s8, t3
    add  s9, s9, t3
    .else
    mul  t4, t3, t3
    add  s8, s8, t4
    sltu t4, s8, t4
    add  s9, s9, t4
    .endif
    addi t6, t6, 1
    addi t1, t1, -1
    bnez t1, .Ls8_ir_p1_tail_lp\@

.Ls8_ir_hdr\@:
    or   t0, s8, s9
    beqz t0, .Ls8_ir_z\@
    fcvt.s.wu ft0, s8, rne
    beqz      s9, 1f
    fcvt.s.wu ft2, s9, rne
    fmadd.s   ft0, ft2, ft7, ft0, rne
1:
    .if !\is_l1
    fsqrt.s   ft0, ft0, rne
    .endif
    fdiv.s    ft1, ft8, ft0, rne
    p4_lpnorm_decompose_ft1
    j    .Ls8_ir_bcast\@
.Ls8_ir_z\@:
    li   t4, 0
    li   t3, 0
.Ls8_ir_bcast\@:
    esp.movi.32.q q7, t4, 0

    // Pass 2: Single-stage QACC scaling
    srli t0, s0, 4
    beqz t0, .Ls8_ir_p2_tail\@

    or   t1, a0, a1
    andi t1, t1, 15
    bnez t1, .Ls8_ir_p2_un\@

    esp32p4_hwlp_begin 0, t0, .Ls8_ir_p2_al_chk\@, .Ls8_ir_p2_al_end\@
        esp.vldext.s8.ip     q0, q1, a1, 16
        esp.zero.qacc
        esp.vsmulas.s16.qacc q0, q7, 0
        esp.srcmb.s8.qacc    q0, t3, 1
        esp.zero.qacc
        esp.vsmulas.s16.qacc q1, q7, 0
        esp.srcmb.s8.qacc    q1, t3, 1
        esp.vunzip.8         q0, q1
.Ls8_ir_p2_al_end\@: esp.vst.128.ip q0, a0, 16
    esp32p4_hwlp_end t0, .Ls8_ir_p2_al_chk\@
    j    .Ls8_ir_p2_tail\@

.Ls8_ir_p2_un\@:
    mv   t6, a1
    esp.ld.128.usar.ip q2, t6, 16
.Ls8_ir_p2_un_lp\@:
    esp.ld.128.usar.ip   q3, t6, 16
    esp.src.q.qup        q0, q2, q3
    esp.vcmp.lt.s8       q1, q0, q4
    esp.vzip.8           q0, q1
    esp.zero.qacc
    esp.vsmulas.s16.qacc q0, q7, 0
    esp.srcmb.s8.qacc    q0, t3, 1
    esp.zero.qacc
    esp.vsmulas.s16.qacc q1, q7, 0
    esp.srcmb.s8.qacc    q1, t3, 1
    esp.vunzip.8         q0, q1

    esp.movi.32.a q0, t5, 0
    sb   t5, 0(a0)
    srli t5, t5, 8
    sb   t5, 1(a0)
    srli t5, t5, 8
    sb   t5, 2(a0)
    srli t5, t5, 8
    sb   t5, 3(a0)
    esp.movi.32.a q0, t5, 1
    sb   t5, 4(a0)
    srli t5, t5, 8
    sb   t5, 5(a0)
    srli t5, t5, 8
    sb   t5, 6(a0)
    srli t5, t5, 8
    sb   t5, 7(a0)
    esp.movi.32.a q0, t5, 2
    sb   t5, 8(a0)
    srli t5, t5, 8
    sb   t5, 9(a0)
    srli t5, t5, 8
    sb   t5, 10(a0)
    srli t5, t5, 8
    sb   t5, 11(a0)
    esp.movi.32.a q0, t5, 3
    sb   t5, 12(a0)
    srli t5, t5, 8
    sb   t5, 13(a0)
    srli t5, t5, 8
    sb   t5, 14(a0)
    srli t5, t5, 8
    sb   t5, 15(a0)
    addi a0, a0, 16
    addi a1, a1, 16
    addi t0, t0, -1
    bnez t0, .Ls8_ir_p2_un_lp\@

.Ls8_ir_p2_tail\@:
    andi t1, s0, 15
    beqz t1, .Ls8_ir_next\@
    addi s10, sp, 0
    mv   t0, t1
.Ls8_ir_cp_in\@:
    lb   s1, 0(a1)
    sb   s1, 0(s10)
    addi a1, a1, 1
    addi s10, s10, 1
    addi t0, t0, -1
    bnez t0, .Ls8_ir_cp_in\@

    addi s10, sp, 0
    esp.vldext.s8.ip     q0, q1, s10, 0
    esp.zero.qacc
    esp.vsmulas.s16.qacc q0, q7, 0
    esp.srcmb.s8.qacc    q0, t3, 1
    esp.zero.qacc
    esp.vsmulas.s16.qacc q1, q7, 0
    esp.srcmb.s8.qacc    q1, t3, 1
    esp.vunzip.8         q0, q1
    esp.vst.128.ip       q0, s10, 0

    mv   t0, t1
.Ls8_ir_cp_out\@:
    lb   s1, 0(s10)
    sb   s1, 0(a0)
    addi s10, s10, 1
    addi a0, a0, 1
    addi t0, t0, -1
    bnez t0, .Ls8_ir_cp_out\@

.Ls8_ir_next\@:
    addi a5, a5, -1
    bnez a5, .Ls8_ir_row_loop\@

    lw   s0,  32(sp)
    lw   s1,  36(sp)
    lw   s8,  40(sp)
    lw   s9,  44(sp)
    lw   s10, 48(sp)
    lw   s11, 52(sp)
    addi sp, sp, 64
.Ls8_ir_ret\@:
    ret
    .size \fname, .-\fname
.endm

p4_s8_lpnorm_ir_impl dl_esp32p4_s8_lpnorm_ir_l1, 1
p4_s8_lpnorm_ir_impl dl_esp32p4_s8_lpnorm_ir_l2, 0


/* ==========================================================================
 * Part 3: InnerKeep s16 & s8 Kernels (dl_esp32p4_s16/s8_lpnorm_ik_l1 / l2)
 * ========================================================================== */
.macro p4_copy_s16_exact src, dst, count, tmp1, tmp2
    srli \tmp1, \count, 1
    beqz \tmp1, .Lcp16_rem\@
.Lcp16_w\@:
    lw   \tmp2, 0(\src)
    sw   \tmp2, 0(\dst)
    addi \src, \src, 4
    addi \dst, \dst, 4
    addi \tmp1, \tmp1, -1
    bnez \tmp1, .Lcp16_w\@
.Lcp16_rem\@:
    andi \tmp1, \count, 1
    beqz \tmp1, .Lcp16_done\@
    lh   \tmp2, 0(\src)
    sh   \tmp2, 0(\dst)
.Lcp16_done\@:
.endm

.macro p4_copy_s8_exact src, dst, count, tmp1, tmp2
    srli \tmp1, \count, 2
    beqz \tmp1, .Lcp8_h\@
.Lcp8_w\@:
    lw   \tmp2, 0(\src)
    sw   \tmp2, 0(\dst)
    addi \src, \src, 4
    addi \dst, \dst, 4
    addi \tmp1, \tmp1, -1
    bnez \tmp1, .Lcp8_w\@
.Lcp8_h\@:
    andi \tmp1, \count, 2
    beqz \tmp1, .Lcp8_b\@
    lh   \tmp2, 0(\src)
    sh   \tmp2, 0(\dst)
    addi \src, \src, 2
    addi \dst, \dst, 2
.Lcp8_b\@:
    andi \tmp1, \count, 1
    beqz \tmp1, .Lcp8_done\@
    lb   \tmp2, 0(\src)
    sb   \tmp2, 0(\dst)
.Lcp8_done\@:
.endm

.macro p4_s16_lpnorm_ik_impl fname, is_l1
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    mv   a4, a0                         // a4 = args
    lw   a5, 8(a4)                      // a5 = outer_num
    blez a5, .Ls16_ik_ret\@
    lw   a0, 0(a4)                      // a0 = out_outer
    lw   a1, 4(a4)                      // a1 = in_outer
    flw  ft8, 28(a4)                    // ft8 = out_scale
    lui  t0, 0x4f800
    fmv.w.x ft7, t0                     // ft7 = 2^32

    addi sp, sp, -160
    sw   s0,  128(sp)
    sw   s1,  132(sp)
    sw   s2,  136(sp)
    sw   s3,  140(sp)
    sw   s8,  144(sp)
    sw   s9,  148(sp)
    sw   s10, 152(sp)
    sw   s11, 156(sp)

    esp.movx.r.cfg t6
    li   t1, 0xffffff0f
    and  t6, t6, t1
    ori  t6, t6, 0x60
    esp.movx.w.cfg t6

    esp.zero.q q4
    esp.vcmp.eq.s16 q6, q4, q4
    esp.vsub.s16 q6, q4, q6             // q6 = all 1s (int16)

    lw   s0, 12(a4)                     // s0 = reduce_len
    lw   a3, 20(a4)                     // a3 = row_stride_bytes

.Ls16_ik_outer_lp\@:
    lw   s1, 16(a4)                     // s1 = rem_channels = inner_stride
    mv   s8, a0                         // s8 = out_tile
    mv   s9, a1                         // s9 = in_tile

.Ls16_ik_tile_lp\@:
    li   s2, 8
    blt  s1, s2, 1f
    j    2f
1:  mv   s2, s1                         // s2 = tw = min(8, rem_channels)
2:
    mv   t6, s9                         // t6 = in_p
    esp.zero.qacc

    li   t0, 8
    bne  s2, t0, .Ls16_ik_p1_slow\@
    or   t0, s8, s9
    or   t0, t0, a3
    andi t0, t0, 15
    bnez t0, .Ls16_ik_p1_slow\@

    // Fast 16B-aligned Pass 1 across s0 rows
    .if \is_l1
    esp32p4_hwlp_begin_ro 0, s0, t0, .Ls16_ik_p1_al_l1_chk\@, .Ls16_ik_p1_al_l1\@
        esp.vld.128.xp      q0, t6, a3
        esp.vcmp.lt.s16     q5, q0, q4
        esp.orq             q5, q5, q6
.Ls16_ik_p1_al_l1\@: esp.vmulas.s16.qacc q0, q5
    esp32p4_hwlp_end t0, .Ls16_ik_p1_al_l1_chk\@
    .else
    esp32p4_hwlp_begin_ro 0, s0, t0, .Ls16_ik_p1_al_l2_chk\@, .Ls16_ik_p1_al_l2\@
        esp.vld.128.xp      q0, t6, a3
.Ls16_ik_p1_al_l2\@: esp.vmulas.s16.qacc q0, q0
    esp32p4_hwlp_end t0, .Ls16_ik_p1_al_l2_chk\@
    .endif
    j    .Ls16_ik_p1_dump\@

.Ls16_ik_p1_slow\@:
    mv   s3, s0                         // s3 = row counter
    li   t0, 8
    bne  s2, t0, .Ls16_ik_p1_slow_row\@
    li   a2, 15                         // wm1 = 15 (zero out-of-bounds read when 16B-aligned)
.Ls16_ik_p1_un8_row\@:
    mv   s10, t6
    esp.ld.128.usar.xp q1, s10, a2
    esp.vld.128.ip     q2, s10, 0
    esp.src.q          q0, q1, q2
    .if \is_l1
    esp.vcmp.lt.s16     q5, q0, q4
    esp.orq             q5, q5, q6
    esp.vmulas.s16.qacc q0, q5
    .else
    esp.vmulas.s16.qacc q0, q0
    .endif
    add  t6, t6, a3
    addi s3, s3, -1
    bnez s3, .Ls16_ik_p1_un8_row\@
    j    .Ls16_ik_p1_dump\@

.Ls16_ik_p1_slow_row\@:
    addi s10, sp, 112
    esp.vst.128.ip q4, s10, 0
    mv   t0, t6
    mv   t1, s10
    p4_copy_s16_exact t0, t1, s2, t2, t4

    esp.vld.128.ip q0, s10, 0
    .if \is_l1
    esp.vcmp.lt.s16     q5, q0, q4
    esp.orq             q5, q5, q6
    esp.vmulas.s16.qacc q0, q5
    .else
    esp.vmulas.s16.qacc q0, q0
    .endif
    add  t6, t6, a3
    addi s3, s3, -1
    bnez s3, .Ls16_ik_p1_slow_row\@

.Ls16_ik_p1_dump\@:
    mv   s10, sp
    esp.st.qacc.l.l.128.ip s10, 16
    esp.st.qacc.l.h.128.ip s10, 16
    esp.st.qacc.h.l.128.ip s10, 16
    esp.st.qacc.h.h.128.ip s10, 0

    // Tile Header: compute per-channel m_tile[0..tw-1] at 64(sp) and s_arr[0..tw-1] at 80(sp)
    // (int16_t[8] for ESP.SRCMB.S16.Q.QACC per-lane right shift — no shared s_tile truncation).
    addi s10, sp, 64
    esp.vst.128.ip q4, s10, 16          // zero unused tail lanes of m_tile[0..7]
    esp.vst.128.ip q4, s10, 0           // zero unused tail lanes of s_arr[0..7]
    mv   t2, sp                         // 0(sp): int64_t acc[8]
    addi t5, sp, 64                     // 64(sp): int16_t m_tile[8]
    addi s10, sp, 80                    // 80(sp): int16_t s_arr[8]
    mv   s3, s2                         // tw (1..8)
.Ls16_ik_hdr_lp1\@:
    lw   t0, 0(t2)
    lw   t1, 4(t2)
    or   t4, t0, t1
    beqz t4, .Ls16_ik_hdr_z\@
    fcvt.s.wu ft0, t0, rne
    beqz t1, 1f
    fcvt.s.wu ft2, t1, rne
    fmadd.s   ft0, ft2, ft7, ft0, rne
1:
    .if !\is_l1
    fsqrt.s   ft0, ft0, rne
    .endif
    fdiv.s    ft1, ft8, ft0, rne
    p4_lpnorm_decompose_ft1
    sh   t4, 0(t5)
    sh   t3, 0(s10)
    j    .Ls16_ik_hdr_nx1\@
.Ls16_ik_hdr_z\@:
    sh   zero, 0(t5)
    li   t3, 31
    sh   t3, 0(s10)
.Ls16_ik_hdr_nx1\@:
    addi t2, t2, 8
    addi t5, t5, 2
    addi s10, s10, 2
    addi s3, s3, -1
    bnez s3, .Ls16_ik_hdr_lp1\@

    addi s10, sp, 64
    esp.vld.128.ip q7, s10, 16          // q7 = m_tile[0..7] (int16_t[8])
    esp.vld.128.ip q5, s10, 0           // q5 = s_arr[0..7]  (int16_t[8])
    mv   t6, s9                         // t6 = in_tile
    mv   t5, s8                         // t5 = out_tile

    li   t0, 8
    bne  s2, t0, .Ls16_ik_p2_slow\@
    or   t0, s8, s9
    or   t0, t0, a3
    andi t0, t0, 15
    bnez t0, .Ls16_ik_p2_slow\@

    esp32p4_hwlp_begin_ro 0, s0, t0, .Ls16_ik_p2_al_chk\@, .Ls16_ik_p2_al\@
        esp.vld.128.xp       q0, t6, a3
        esp.zero.qacc
        esp.vmulas.s16.qacc  q0, q7
        esp.srcmb.s16.q.qacc q3, q5, 1
.Ls16_ik_p2_al\@: esp.vst.128.xp q3, t5, a3
    esp32p4_hwlp_end t0, .Ls16_ik_p2_al_chk\@
    j    .Ls16_ik_tile_nx\@

.Ls16_ik_p2_slow\@:
    mv   s3, s0
    li   t0, 8
    bne  s2, t0, .Ls16_ik_p2_slow_row\@
    li   a2, 15                         // wm1 = 15 (zero out-of-bounds read when 16B-aligned)
.Ls16_ik_p2_un8_row\@:
    mv   s10, t6
    esp.ld.128.usar.xp   q1, s10, a2
    esp.vld.128.ip       q2, s10, 0
    esp.src.q            q0, q1, q2
    esp.zero.qacc
    esp.vmulas.s16.qacc  q0, q7
    esp.srcmb.s16.q.qacc q3, q5, 1
    esp.movi.32.a        q3, t4, 0
    sw   t4, 0(t5)
    esp.movi.32.a        q3, t4, 1
    sw   t4, 4(t5)
    esp.movi.32.a        q3, t4, 2
    sw   t4, 8(t5)
    esp.movi.32.a        q3, t4, 3
    sw   t4, 12(t5)
    add  t6, t6, a3
    add  t5, t5, a3
    addi s3, s3, -1
    bnez s3, .Ls16_ik_p2_un8_row\@
    j    .Ls16_ik_tile_nx\@

.Ls16_ik_p2_slow_row\@:
    addi s10, sp, 112
    mv   t0, t6
    mv   t1, s10
    p4_copy_s16_exact t0, t1, s2, t2, t4

    esp.vld.128.ip       q0, s10, 0
    esp.zero.qacc
    esp.vmulas.s16.qacc  q0, q7
    esp.srcmb.s16.q.qacc q3, q5, 1
    esp.vst.128.ip       q3, s10, 0

    mv   t0, s10
    mv   t1, t5
    p4_copy_s16_exact t0, t1, s2, t2, t4

    add  t6, t6, a3
    add  t5, t5, a3
    addi s3, s3, -1
    bnez s3, .Ls16_ik_p2_slow_row\@

.Ls16_ik_tile_nx\@:
    addi s8, s8, 16
    addi s9, s9, 16
    sub  s1, s1, s2
    bnez s1, .Ls16_ik_tile_lp\@

    lw   t0, 24(a4)                     // outer_stride_bytes
    add  a0, a0, t0
    add  a1, a1, t0
    addi a5, a5, -1
    bnez a5, .Ls16_ik_outer_lp\@

    lw   s0,  128(sp)
    lw   s1,  132(sp)
    lw   s2,  136(sp)
    lw   s3,  140(sp)
    lw   s8,  144(sp)
    lw   s9,  148(sp)
    lw   s10, 152(sp)
    lw   s11, 156(sp)
    addi sp, sp, 160
.Ls16_ik_ret\@:
    ret
    .size \fname, .-\fname
.endm

p4_s16_lpnorm_ik_impl dl_esp32p4_s16_lpnorm_ik_l1, 1
p4_s16_lpnorm_ik_impl dl_esp32p4_s16_lpnorm_ik_l2, 0


.macro p4_s8_lpnorm_ik_impl fname, is_l1
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    mv   a4, a0                         // a4 = args
    lw   a5, 8(a4)                      // a5 = outer_num
    blez a5, .Ls8_ik_ret\@
    lw   a0, 0(a4)                      // a0 = out_outer
    lw   a1, 4(a4)                      // a1 = in_outer
    flw  ft8, 28(a4)                    // ft8 = out_scale

    addi sp, sp, -176
    sw   s0,  144(sp)
    sw   s1,  148(sp)
    sw   s2,  152(sp)
    sw   s3,  156(sp)
    sw   s8,  160(sp)
    sw   s9,  164(sp)
    sw   s10, 168(sp)
    sw   s11, 172(sp)

    esp.movx.r.cfg t6
    li   t1, 0xffffff0f
    and  t6, t6, t1
    ori  t6, t6, 0x60
    esp.movx.w.cfg t6

    esp.zero.q q4
    lw   s0, 12(a4)                     // s0 = reduce_len
    lw   a3, 20(a4)                     // a3 = row_stride_bytes

.Ls8_ik_outer_lp\@:
    lw   s1, 16(a4)                     // s1 = rem_channels = inner_stride
    mv   s8, a0                         // s8 = out_tile
    mv   s9, a1                         // s9 = in_tile

.Ls8_ik_tile_lp\@:
    li   s2, 16
    blt  s1, s2, 1f
    j    2f
1:  mv   s2, s1                         // s2 = tw = min(16, rem_channels)
2:
    mv   t6, s9                         // t6 = in_p
    esp.vcmp.eq.s8 q6, q4, q4
    esp.vsub.s8 q6, q4, q6              // q6 = all 1s (int8)

    .if \is_l1
    lui  t0, 0x1000                     // 16,777,216 (max s8 L1 rows in 32-bit signed QACC)
    .else
    lui  t0, 0x20                       // 131,072 (max s8 L2 rows in 32-bit signed QACC)
    .endif
    bge  s0, t0, .Ls8_ik_p1_wm\@

    esp.zero.qacc

    li   t0, 16
    bne  s2, t0, .Ls8_ik_p1_slow\@
    or   t0, s8, s9
    or   t0, t0, a3
    andi t0, t0, 15
    bnez t0, .Ls8_ik_p1_slow\@

    .if \is_l1
    esp32p4_hwlp_begin_ro 0, s0, t0, .Ls8_ik_p1_al_l1_chk\@, .Ls8_ik_p1_al_l1\@
        esp.vld.128.xp     q0, t6, a3
        esp.vcmp.lt.s8     q5, q0, q4
        esp.orq            q5, q5, q6
.Ls8_ik_p1_al_l1\@: esp.vmulas.s8.qacc q0, q5
    esp32p4_hwlp_end t0, .Ls8_ik_p1_al_l1_chk\@
    .else
    esp32p4_hwlp_begin_ro 0, s0, t0, .Ls8_ik_p1_al_l2_chk\@, .Ls8_ik_p1_al_l2\@
        esp.vld.128.xp     q0, t6, a3
.Ls8_ik_p1_al_l2\@: esp.vmulas.s8.qacc q0, q0
    esp32p4_hwlp_end t0, .Ls8_ik_p1_al_l2_chk\@
    .endif
    j    .Ls8_ik_p1_dump\@

.Ls8_ik_p1_slow\@:
    mv   s3, s0
    li   t0, 16
    bne  s2, t0, .Ls8_ik_p1_slow_row\@
    li   a2, 15                         // wm1 = 15 (zero out-of-bounds read when 16B-aligned)
.Ls8_ik_p1_un16_row\@:
    mv   s10, t6
    esp.ld.128.usar.xp q1, s10, a2
    esp.vld.128.ip     q2, s10, 0
    esp.src.q          q0, q1, q2
    .if \is_l1
    esp.vcmp.lt.s8     q5, q0, q4
    esp.orq            q5, q5, q6
    esp.vmulas.s8.qacc q0, q5
    .else
    esp.vmulas.s8.qacc q0, q0
    .endif
    add  t6, t6, a3
    addi s3, s3, -1
    bnez s3, .Ls8_ik_p1_un16_row\@
    j    .Ls8_ik_p1_dump\@

.Ls8_ik_p1_slow_row\@:
    addi s10, sp, 128
    esp.vst.128.ip q4, s10, 0
    mv   t0, t6
    mv   t1, s10
    p4_copy_s8_exact t0, t1, s2, t2, t4

    esp.vld.128.ip q0, s10, 0
    .if \is_l1
    esp.vcmp.lt.s8     q5, q0, q4
    esp.orq            q5, q5, q6
    esp.vmulas.s8.qacc q0, q5
    .else
    esp.vmulas.s8.qacc q0, q0
    .endif
    add  t6, t6, a3
    addi s3, s3, -1
    bnez s3, .Ls8_ik_p1_slow_row\@

.Ls8_ik_p1_dump\@:
    mv   s10, sp
    esp.st.qacc.l.l.128.ip s10, 16
    esp.st.qacc.l.h.128.ip s10, 16
    esp.st.qacc.h.l.128.ip s10, 16
    esp.st.qacc.h.h.128.ip s10, 0

    // Tile Header: compute per-channel m_tile[0..tw-1] at 64..95(sp) and s_arr[0..tw-1] at 96..127(sp).
    // Pass 2 multiplies 8x(s16*s16) -> 8x64-bit QACC segments whose signed 32-bit products sit in the
    // 8 EVEN 32-bit QACC segments (0,2,4,6,8,10,12,14). Storing s_arr as int16_t[16] puts s_c[0..7]
    // in the even bytes of q5 and s_c[8..15] in the even bytes of q3 for ESP.SRCMB.S8.Q.QACC.
    addi s10, sp, 64
    esp.vst.128.ip q4, s10, 16          // zero unused tail lanes of m_tile[0..7]
    esp.vst.128.ip q4, s10, 16          // zero unused tail lanes of m_tile[8..15]
    esp.vst.128.ip q4, s10, 16          // zero unused tail lanes of s_arr[0..7]
    esp.vst.128.ip q4, s10, 0           // zero unused tail lanes of s_arr[8..15]
    mv   t2, sp                         // 0(sp): int32_t acc[16]
    addi t5, sp, 64                     // 64(sp): int16_t m_tile[16]
    addi s10, sp, 96                    // 96(sp): int16_t s_arr[16]
    mv   s3, s2                         // tw (1..16)
.Ls8_ik_hdr_lp1\@:
    lw   t0, 0(t2)
    beqz t0, .Ls8_ik_hdr_z\@
    fcvt.s.wu ft0, t0, rne
    .if !\is_l1
    fsqrt.s   ft0, ft0, rne
    .endif
    fdiv.s    ft1, ft8, ft0, rne
    p4_lpnorm_decompose_ft1
    sh   t4, 0(t5)
    sh   t3, 0(s10)
    j    .Ls8_ik_hdr_nx1\@
.Ls8_ik_hdr_z\@:
    sh   zero, 0(t5)
    li   t3, 31
    sh   t3, 0(s10)
.Ls8_ik_hdr_nx1\@:
    addi t2, t2, 4
    addi t5, t5, 2
    addi s10, s10, 2
    addi s3, s3, -1
    bnez s3, .Ls8_ik_hdr_lp1\@

.Ls8_ik_p2_load\@:
    addi s10, sp, 64
    esp.vld.128.ip q6, s10, 16          // q6 = m_tile[0..7]
    esp.vld.128.ip q7, s10, 16          // q7 = m_tile[8..15]
    esp.vld.128.ip q5, s10, 16          // q5 = s_arr[0..7]  (even bytes)
    esp.vld.128.ip q3, s10, 0           // q3 = s_arr[8..15] (even bytes)
    mv   t6, s9                         // t6 = in_tile
    mv   t5, s8                         // t5 = out_tile

    li   t0, 16
    bne  s2, t0, .Ls8_ik_p2_slow\@
    or   t0, s8, s9
    or   t0, t0, a3
    andi t0, t0, 15
    bnez t0, .Ls8_ik_p2_slow\@

    esp32p4_hwlp_begin_ro 0, s0, t0, .Ls8_ik_p2_al_chk\@, .Ls8_ik_p2_al\@
        esp.vldext.s8.xp     q0, q1, t6, a3
        esp.zero.qacc
        esp.vmulas.s16.qacc  q0, q6
        esp.srcmb.s8.q.qacc  q0, q5, 1
        esp.zero.qacc
        esp.vmulas.s16.qacc  q1, q7
        esp.srcmb.s8.q.qacc  q1, q3, 1
        esp.vunzip.8         q0, q1
.Ls8_ik_p2_al\@: esp.vst.128.xp q0, t5, a3
    esp32p4_hwlp_end t0, .Ls8_ik_p2_al_chk\@
    j    .Ls8_ik_tile_nx\@

.Ls8_ik_p2_slow\@:
    mv   s3, s0
    li   t0, 16
    bne  s2, t0, .Ls8_ik_p2_slow_row\@
    li   a2, 15                         // wm1 = 15 (zero out-of-bounds read when 16B-aligned)
.Ls8_ik_p2_un16_row\@:
    mv   s10, t6
    esp.ld.128.usar.xp   q1, s10, a2    // use q1, q2 so q3 (s_arr[8..15]) stays live across rows
    esp.vld.128.ip       q2, s10, 0
    esp.src.q            q0, q1, q2
    esp.vcmp.lt.s8       q1, q0, q4
    esp.vzip.8           q0, q1
    esp.zero.qacc
    esp.vmulas.s16.qacc  q0, q6
    esp.srcmb.s8.q.qacc  q0, q5, 1
    esp.zero.qacc
    esp.vmulas.s16.qacc  q1, q7
    esp.srcmb.s8.q.qacc  q1, q3, 1
    esp.vunzip.8         q0, q1
    esp.movi.32.a        q0, t4, 0
    sw   t4, 0(t5)
    esp.movi.32.a        q0, t4, 1
    sw   t4, 4(t5)
    esp.movi.32.a        q0, t4, 2
    sw   t4, 8(t5)
    esp.movi.32.a        q0, t4, 3
    sw   t4, 12(t5)
    add  t6, t6, a3
    add  t5, t5, a3
    addi s3, s3, -1
    bnez s3, .Ls8_ik_p2_un16_row\@
    j    .Ls8_ik_tile_nx\@

.Ls8_ik_p2_slow_row\@:
    addi s10, sp, 128
    mv   t0, t6
    mv   t1, s10
    p4_copy_s8_exact t0, t1, s2, t2, t4

    esp.vldext.s8.ip     q0, q1, s10, 0
    esp.zero.qacc
    esp.vmulas.s16.qacc  q0, q6
    esp.srcmb.s8.q.qacc  q0, q5, 1
    esp.zero.qacc
    esp.vmulas.s16.qacc  q1, q7
    esp.srcmb.s8.q.qacc  q1, q3, 1
    esp.vunzip.8         q0, q1
    esp.vst.128.ip       q0, s10, 0

    mv   t0, s10
    mv   t1, t5
    p4_copy_s8_exact t0, t1, s2, t2, t4

    add  t6, t6, a3
    add  t5, t5, a3
    addi s3, s3, -1
    bnez s3, .Ls8_ik_p2_slow_row\@

.Ls8_ik_tile_nx\@:
    addi s8, s8, 16
    addi s9, s9, 16
    sub  s1, s1, s2
    bnez s1, .Ls8_ik_tile_lp\@

    lw   t0, 24(a4)                     // outer_stride_bytes
    add  a0, a0, t0
    add  a1, a1, t0
    addi a5, a5, -1
    bnez a5, .Ls8_ik_outer_lp\@

    lw   s0,  144(sp)
    lw   s1,  148(sp)
    lw   s2,  152(sp)
    lw   s3,  156(sp)
    lw   s8,  160(sp)
    lw   s9,  164(sp)
    lw   s10, 168(sp)
    lw   s11, 172(sp)
    addi sp, sp, 176
.Ls8_ik_ret\@:
    ret

    // Cold exact 64-bit Pass 1 + Tile Header for ultra-long s8 InnerKeep (reduce_len >= 131,072 L2 / 16M L1).
    // Placed out-of-line after ret to keep hot-path I-cache layout and stack frame untouched.
.Ls8_ik_p1_wm\@:
    addi sp, sp, -128                   // 0..127(sp): uint64_t acc64[16]; +128: original frame
    mv   s10, sp
    esp.vst.128.ip q4, s10, 16
    esp.vst.128.ip q4, s10, 16
    esp.vst.128.ip q4, s10, 16
    esp.vst.128.ip q4, s10, 16
    esp.vst.128.ip q4, s10, 16
    esp.vst.128.ip q4, s10, 16
    esp.vst.128.ip q4, s10, 16
    esp.vst.128.ip q4, s10, 0

    li   t0, 16
    bne  s2, t0, .Ls8_ik_wm_scalar\@
    or   t0, s8, s9
    or   t0, t0, a3
    andi t0, t0, 15
    bnez t0, .Ls8_ik_wm_scalar\@

    mv   s11, s0                        // remaining rows
.Ls8_ik_wm_al_chk\@:
    lui  t5, 0x10                       // 65,536 rows (max QACC lane = 2^30 < 2^31-1)
    blt  s11, t5, 1f
    j    2f
1:  mv   t5, s11
2:
    esp.zero.qacc
    .if \is_l1
    esp32p4_hwlp_begin_ro 0, t5, t1, .Ls8_ik_wm_al_l1_lp\@, .Ls8_ik_wm_al_l1\@
        esp.vld.128.xp     q0, t6, a3
        esp.vcmp.lt.s8     q5, q0, q4
        esp.orq            q5, q5, q6
.Ls8_ik_wm_al_l1\@: esp.vmulas.s8.qacc q0, q5
    esp32p4_hwlp_end t1, .Ls8_ik_wm_al_l1_lp\@
    .else
    esp32p4_hwlp_begin_ro 0, t5, t1, .Ls8_ik_wm_al_l2_lp\@, .Ls8_ik_wm_al_l2\@
        esp.vld.128.xp     q0, t6, a3
.Ls8_ik_wm_al_l2\@: esp.vmulas.s8.qacc q0, q0
    esp32p4_hwlp_end t1, .Ls8_ik_wm_al_l2_lp\@
    .endif
    addi s10, sp, 128                   // 128..191(sp): temp int32_t dump[16]
    esp.st.qacc.l.l.128.ip s10, 16
    esp.st.qacc.l.h.128.ip s10, 16
    esp.st.qacc.h.l.128.ip s10, 16
    esp.st.qacc.h.h.128.ip s10, 0

    mv   t0, sp                         // acc64 ptr
    addi t1, sp, 128                    // dump ptr
    li   t2, 16
.Ls8_ik_wm_flush\@:
    lw   t3, 0(t1)
    lw   t4, 0(t0)
    lw   a2, 4(t0)
    add  t4, t4, t3
    sltu t3, t4, t3
    add  a2, a2, t3
    sw   t4, 0(t0)
    sw   a2, 4(t0)
    addi t0, t0, 8
    addi t1, t1, 4
    addi t2, t2, -1
    bnez t2, .Ls8_ik_wm_flush\@

    sub  s11, s11, t5
    bnez s11, .Ls8_ik_wm_al_chk\@
    j    .Ls8_ik_wm_hdr\@

.Ls8_ik_wm_scalar\@:
    mv   s3, s0                         // remaining rows
.Ls8_ik_wm_sc_row\@:
    mv   t0, sp                         // acc64 ptr
    mv   t1, t6                         // row ptr
    mv   t2, s2                         // tw channels (1..16)
.Ls8_ik_wm_sc_ch\@:
    lb   t3, 0(t1)
    .if \is_l1
    bgez t3, 1f
    neg  t3, t3
1:
    .else
    mul  t3, t3, t3
    .endif
    lw   t4, 0(t0)
    lw   a2, 4(t0)
    add  t4, t4, t3
    sltu t3, t4, t3
    add  a2, a2, t3
    sw   t4, 0(t0)
    sw   a2, 4(t0)
    addi t0, t0, 8
    addi t1, t1, 1
    addi t2, t2, -1
    bnez t2, .Ls8_ik_wm_sc_ch\@
    add  t6, t6, a3
    addi s3, s3, -1
    bnez s3, .Ls8_ik_wm_sc_row\@

.Ls8_ik_wm_hdr\@:
    lui  t0, 0x4f800
    fmv.w.x ft7, t0                     // ft7 = 2^32
    addi s10, sp, 192                   // orig 64..127(sp): zero unused tail lanes of m_tile & s_arr
    esp.vst.128.ip q4, s10, 16
    esp.vst.128.ip q4, s10, 16
    esp.vst.128.ip q4, s10, 16
    esp.vst.128.ip q4, s10, 0
    mv   t2, sp                         // 0(sp): uint64_t acc64[16]
    addi t5, sp, 192                    // orig 64(sp): int16_t m_tile[16]
    addi s10, sp, 224                   // orig 96(sp): int16_t s_arr[16]
    mv   s3, s2                         // tw (1..16)
.Ls8_ik_wm_hdr_lp\@:
    lw   t0, 0(t2)
    lw   t1, 4(t2)
    or   t4, t0, t1
    beqz t4, .Ls8_ik_wm_hdr_z\@
    fcvt.s.wu ft0, t0, rne
    beqz t1, 1f
    fcvt.s.wu ft2, t1, rne
    fmadd.s   ft0, ft2, ft7, ft0, rne
1:
    .if !\is_l1
    fsqrt.s   ft0, ft0, rne
    .endif
    fdiv.s    ft1, ft8, ft0, rne
    p4_lpnorm_decompose_ft1
    sh   t4, 0(t5)
    sh   t3, 0(s10)
    j    .Ls8_ik_wm_hdr_nx\@
.Ls8_ik_wm_hdr_z\@:
    sh   zero, 0(t5)
    li   t3, 31
    sh   t3, 0(s10)
.Ls8_ik_wm_hdr_nx\@:
    addi t2, t2, 8
    addi t5, t5, 2
    addi s10, s10, 2
    addi s3, s3, -1
    bnez s3, .Ls8_ik_wm_hdr_lp\@
    addi sp, sp, 128
    j    .Ls8_ik_p2_load\@
    .size \fname, .-\fname
.endm

p4_s8_lpnorm_ik_impl dl_esp32p4_s8_lpnorm_ik_l1, 1
p4_s8_lpnorm_ik_impl dl_esp32p4_s8_lpnorm_ik_l2, 0

    .option pop
