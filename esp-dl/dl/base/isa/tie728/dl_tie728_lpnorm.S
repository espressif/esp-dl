/*
 * All-in-Assembly PIE V1 (TIE728) SIMD LpNormalization kernels for ESP32-S3.
 *
 * Exports 8 self-contained 1-Arg kernels (`void (*)(void *args)`):
 *   - dl_tie728_s8_lpnorm_ir_l1,  dl_tie728_s8_lpnorm_ir_l2
 *   - dl_tie728_s8_lpnorm_ik_l1,  dl_tie728_s8_lpnorm_ik_l2
 *   - dl_tie728_s16_lpnorm_ir_l1, dl_tie728_s16_lpnorm_ir_l2
 *   - dl_tie728_s16_lpnorm_ik_l1, dl_tie728_s16_lpnorm_ik_l2
 */

#include "dl_tie728_common.inc"

/* Decompose positive float g = f0 into m_row (a10 in [16384, 32767]) and shift (a11 in [min_s, 31]). */
.macro s3_lp_decompose_f0 min_s
    rfr      a8,  f0
    extui    a9,  a8, 23, 8             // exp_ieee
    extui    a10, a8, 8, 15             // bits[22:8]
    movi     a8,  0x8000
    or       a10, a10, a8
    addi.n   a10, a10, 1
    srli     a10, a10, 1                // m_row in [16384, 32768]
    bne      a10, a8, 1f
    movi     a10, 0x4000
    addi.n   a9,  a9, 1
1:
    movi     a11, 141
    sub      a11, a11, a9               // shift = 141 - exp_ieee
    bgei     a11, \min_s, 2f
    addi     a10, a8, -1                // m_row = 32767
    movi.n   a11, \min_s
2:
    movi.n   a8,  31
    min      a11, a11, a8
.endm

/* Pack QACC round-half-up bias (shift == 0 ? 0 : 1 << (shift - 1)) into sp + base_off.
 * Clobbers: a8..a13, SAR. */
.macro s3_lp_pack_qacc_bias shift_reg, base_off
    mov.n  a13, \shift_reg
    movi.n a8,  0
    movi.n a9,  0
    beqz   a13, 1f
    addi.n a13, a13, -1
    ssl    a13
    movi.n a8,  1
    sll    a8,  a8
1:
    tie728_pack_qacc_const \base_off
.endm


/* ==========================================================================
 * Part 1: InnerReduce s16 Kernels (dl_tie728_s16_lpnorm_ir_l1 / l2)
 * ========================================================================== */
.macro s3_s16_lpnorm_ir_impl fname, is_l1
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    entry sp, 160
    mov.n a6, a2                        // a6 = args
    l32i  a7, a6, 8                     // a7 = outer_num
    bgei  a7, 1, 1f
    retw
1:
    l32i  a2, a6, 0                     // a2 = output
    l32i  a3, a6, 4                     // a3 = input

    ee.zero.q q4
    ee.vcmp.eq.s16 q6, q4, q4
    ee.vsubs.s16 q6, q4, q6             // q6 = all 1s (int16)

.Ls16_ir_row_lp\@:
    l32i   a8,  a6, 12                  // a8 = reduce_len (n)
    srai   a9,  a8, 3                   // a9 = n / 8
    movi.n a14, 0                       // acc_lo
    movi.n a15, 0                       // acc_hi
    mov.n  a10, a3                      // a10 = scan ptr
    beqz   a9,  .Ls16_ir_p1_tail\@

    extui  a11, a3, 0, 4
    bnez   a11, .Ls16_ir_p1_un\@

    .if \is_l1
    mov.n  a11, a9
.Ls16_ir_p1_al_l1_chk\@:
    movi   a12, 0x100000                // 1,048,576 vectors (max ACCX = 2^38 < 2^39-1)
    min    a12, a11, a12
    ee.zero.accx
    loopgtz a12, .Ls16_ir_p1_al_l1\@
        ee.vld.128.ip      q0, a10, 16
        ee.vcmp.lt.s16     q5, q0, q4
        ee.orq             q5, q5, q6
        ee.vmulas.s16.accx q0, q5
.Ls16_ir_p1_al_l1\@:
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls16_ir_p1_al_l1_chk\@
    .else
    mov.n  a11, a9
.Ls16_ir_p1_al_chk\@:
    movi.n a12, 63
    min    a12, a11, a12
    ee.zero.accx
    loopgtz a12, .Ls16_ir_p1_al_l2\@
        ee.vld.128.ip      q0, a10, 16
        ee.vmulas.s16.accx q0, q0
.Ls16_ir_p1_al_l2\@:
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls16_ir_p1_al_chk\@
    .endif
    j      .Ls16_ir_p1_tail\@

.Ls16_ir_p1_un\@:
    ee.ld.128.usar.ip q1, a10, 16
    .if \is_l1
    mov.n  a11, a9
.Ls16_ir_p1_un_l1_chk\@:
    movi   a12, 0x100000                // 1,048,576 vectors (max ACCX = 2^38 < 2^39-1)
    min    a12, a11, a12
    ee.zero.accx
    loopgtz a12, .Ls16_ir_p1_un_l1\@
        ee.ld.128.usar.ip  q2, a10, 16
        ee.src.q.qup       q0, q1, q2
        ee.vcmp.lt.s16     q5, q0, q4
        ee.orq             q5, q5, q6
        ee.vmulas.s16.accx q0, q5
.Ls16_ir_p1_un_l1\@:
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls16_ir_p1_un_l1_chk\@
    .else
    mov.n  a11, a9
.Ls16_ir_p1_un_chk\@:
    movi.n a12, 63
    min    a12, a11, a12
    ee.zero.accx
    loopgtz a12, .Ls16_ir_p1_un_l2\@
        ee.ld.128.usar.ip  q2, a10, 16
        ee.src.q.qup       q0, q1, q2
        ee.vmulas.s16.accx q0, q0
.Ls16_ir_p1_un_l2\@:
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls16_ir_p1_un_chk\@
    .endif
    addi   a10, a10, -16

.Ls16_ir_p1_tail\@:
    l32i   a8, a6, 12
    extui  a9, a8, 0, 3
    beqz   a9, .Ls16_ir_hdr\@
.Ls16_ir_p1_tail_lp\@:
    l16si  a11, a10, 0
    .if \is_l1
    abs    a11, a11
    add.n  a14, a14, a11
    saltu  a12, a14, a11
    add.n  a15, a15, a12
    .else
    mull   a12, a11, a11
    add.n  a14, a14, a12
    saltu  a12, a14, a12
    add.n  a15, a15, a12
    .endif
    addi   a10, a10, 2
    addi   a9,  a9, -1
    bnez   a9,  .Ls16_ir_p1_tail_lp\@

.Ls16_ir_hdr\@:
    or     a8, a14, a15
    bnez   a8, .Ls16_ir_nz\@
    movi.n a10, 0
    movi.n a11, 0
    j      .Ls16_ir_pack\@
.Ls16_ir_nz\@:
    ufloat.s f1, a14, 0
    beqz     a15, 1f
    movi     a8, 0x4f800000
    wfr      f2, a8
    ufloat.s f3, a15, 0
    madd.s   f1, f3, f2
1:
    .if \is_l1
    mov.s    f2, f1
    .else
    tie728_fpu_sqrt_f1_to_f0
    mov.s    f2, f0
    .endif
    lsi      f1, a6, 28                 // out_scale
    tie728_fpu_div_f1_f2_to_f0
    s3_lp_decompose_f0 0

.Ls16_ir_pack\@:
    s32i   a10, sp, 32                  // save m_row
    s32i   a11, sp, 36                  // save shift
    movi.n a8,  0
    movi.n a9,  0
    beqz   a11, 1f
    addi.n a13, a11, -1
    ssl    a13
    movi.n a8,  1
    sll    a8,  a8
1:
    tie728_pack_qacc_const 0
    l32i   a10, sp, 32
    l32i   a8,  sp, 36                  // a8 = shift
    ee.movi.32.q q7, a10, 0

    // Pass 2: Single-stage QACC scaling
    l32i   a10, a6, 12                  // n
    srai   a11, a10, 3                  // a11 = n / 8
    beqz   a11, .Ls16_ir_p2_tail\@

    or     a15, a2, a3
    extui  a15, a15, 0, 4
    bnez   a15, .Ls16_ir_p2_un\@

    loopgtz a11, .Ls16_ir_p2_al_end\@
        ee.vld.128.ip       q0, a3, 16
        tie728_load_qacc     0
        ee.vsmulas.s16.qacc q0, q7, 0
        ee.srcmb.s16.qacc   q3, a8, 0
        ee.vst.128.ip       q3, a2, 16
.Ls16_ir_p2_al_end\@:
    j      .Ls16_ir_p2_tail\@

.Ls16_ir_p2_un\@:
    mov.n  a10, a3
    ee.ld.128.usar.ip q1, a10, 16
    loopgtz a11, .Ls16_ir_p2_un_end\@
        ee.ld.128.usar.ip   q2, a10, 16
        ee.src.q.qup        q0, q1, q2
        tie728_load_qacc     0
        ee.vsmulas.s16.qacc q0, q7, 0
        ee.srcmb.s16.qacc   q3, a8, 0

        ee.movi.32.a q3, a15, 0
        s16i a15, a2, 0
        srli a15, a15, 16
        s16i a15, a2, 2
        ee.movi.32.a q3, a15, 1
        s16i a15, a2, 4
        srli a15, a15, 16
        s16i a15, a2, 6
        ee.movi.32.a q3, a15, 2
        s16i a15, a2, 8
        srli a15, a15, 16
        s16i a15, a2, 10
        ee.movi.32.a q3, a15, 3
        s16i a15, a2, 12
        srli a15, a15, 16
        s16i a15, a2, 14
        addi a2, a2, 16
        addi a3, a3, 16
.Ls16_ir_p2_un_end\@:

.Ls16_ir_p2_tail\@:
    l32i   a10, a6, 12
    extui  a11, a10, 0, 3
    beqz   a11, .Ls16_ir_next\@
    addi   a10, sp, 64
    mov.n  a15, a11
.Ls16_ir_cp_in\@:
    l16si  a14, a3, 0
    s16i   a14, a10, 0
    addi   a3,  a3, 2
    addi   a10, a10, 2
    addi   a15, a15, -1
    bnez   a15, .Ls16_ir_cp_in\@

    addi   a10, sp, 64
    ee.vld.128.ip       q0, a10, 0
    tie728_load_qacc     0
    ee.vsmulas.s16.qacc q0, q7, 0
    ee.srcmb.s16.qacc   q3, a8, 0
    ee.vst.128.ip       q3, a10, 0

    mov.n  a15, a11
.Ls16_ir_cp_out\@:
    l16si  a14, a10, 0
    s16i   a14, a2, 0
    addi   a10, a10, 2
    addi   a2,  a2, 2
    addi   a15, a15, -1
    bnez   a15, .Ls16_ir_cp_out\@

.Ls16_ir_next\@:
    addi   a7, a7, -1
    bnez   a7, .Ls16_ir_row_lp\@
    retw
    .size \fname, .-\fname
.endm

s3_s16_lpnorm_ir_impl dl_tie728_s16_lpnorm_ir_l1, 1
s3_s16_lpnorm_ir_impl dl_tie728_s16_lpnorm_ir_l2, 0


/* ==========================================================================
 * Part 2: InnerReduce s8 Kernels (dl_tie728_s8_lpnorm_ir_l1 / l2)
 * ========================================================================== */
.macro s3_s8_lpnorm_ir_impl fname, is_l1
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    entry sp, 160
    mov.n a6, a2                        // a6 = args
    l32i  a7, a6, 8                     // a7 = outer_num
    bgei  a7, 1, 1f
    retw
1:
    l32i  a2, a6, 0                     // a2 = output
    l32i  a3, a6, 4                     // a3 = input

.Ls8_ir_row_lp\@:
    l32i   a8,  a6, 12                  // a8 = reduce_len (n)
    srai   a9,  a8, 4                   // a9 = n / 16
    movi.n a14, 0                       // acc_lo
    movi.n a15, 0                       // acc_hi
    mov.n  a10, a3                      // a10 = scan ptr
    beqz   a9,  .Ls8_ir_p1_tail\@

    ee.zero.q q4
    ee.vcmp.eq.s8 q6, q4, q4
    ee.vsubs.s8 q6, q4, q6              // q6 = all 1s (int8)

    extui  a11, a3, 0, 4
    bnez   a11, .Ls8_ir_p1_un\@

    mov.n  a11, a9
.Ls8_ir_p1_al_chk\@:
    movi   a12, 0x100000                // 1,048,576 vectors (max ACCX = 2^38 < 2^39-1)
    min    a12, a11, a12
    ee.zero.accx
    .if \is_l1
    loopgtz a12, .Ls8_ir_p1_al_l1\@
        ee.vld.128.ip     q0, a10, 16
        ee.vcmp.lt.s8     q5, q0, q4
        ee.orq            q5, q5, q6
        ee.vmulas.s8.accx q0, q5
.Ls8_ir_p1_al_l1\@:
    .else
    loopgtz a12, .Ls8_ir_p1_al_l2\@
        ee.vld.128.ip     q0, a10, 16
        ee.vmulas.s8.accx q0, q0
.Ls8_ir_p1_al_l2\@:
    .endif
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls8_ir_p1_al_chk\@
    j      .Ls8_ir_p1_tail\@

.Ls8_ir_p1_un\@:
    ee.ld.128.usar.ip q1, a10, 16
    mov.n  a11, a9
.Ls8_ir_p1_un_chk\@:
    movi   a12, 0x100000                // 1,048,576 vectors (max ACCX = 2^38 < 2^39-1)
    min    a12, a11, a12
    ee.zero.accx
    .if \is_l1
    loopgtz a12, .Ls8_ir_p1_un_l1\@
        ee.ld.128.usar.ip q2, a10, 16
        ee.src.q.qup      q0, q1, q2
        ee.vcmp.lt.s8     q5, q0, q4
        ee.orq            q5, q5, q6
        ee.vmulas.s8.accx q0, q5
.Ls8_ir_p1_un_l1\@:
    .else
    loopgtz a12, .Ls8_ir_p1_un_l2\@
        ee.ld.128.usar.ip q2, a10, 16
        ee.src.q.qup      q0, q1, q2
        ee.vmulas.s8.accx q0, q0
.Ls8_ir_p1_un_l2\@:
    .endif
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls8_ir_p1_un_chk\@
    addi   a10, a10, -16

.Ls8_ir_p1_tail\@:
    l32i   a8, a6, 12
    extui  a9, a8, 0, 4
    beqz   a9, .Ls8_ir_hdr\@
.Ls8_ir_p1_tail_lp\@:
    l8ui   a11, a10, 0
    sext   a11, a11, 7
    .if \is_l1
    abs    a11, a11
    add.n  a14, a14, a11
    saltu  a11, a14, a11
    add.n  a15, a15, a11
    .else
    mull   a12, a11, a11
    add.n  a14, a14, a12
    saltu  a12, a14, a12
    add.n  a15, a15, a12
    .endif
    addi   a10, a10, 1
    addi   a9,  a9, -1
    bnez   a9,  .Ls8_ir_p1_tail_lp\@

.Ls8_ir_hdr\@:
    or     a8, a14, a15
    beqz   a8, .Ls8_ir_z\@
    ufloat.s f1, a14, 0
    beqz     a15, 1f
    movi     a8, 0x4f800000
    wfr      f2, a8
    ufloat.s f3, a15, 0
    madd.s   f1, f3, f2
1:
    .if \is_l1
    mov.s    f2, f1
    .else
    tie728_fpu_sqrt_f1_to_f0
    mov.s    f2, f0
    .endif
    lsi      f1, a6, 28                 // out_scale
    tie728_fpu_div_f1_f2_to_f0
    s3_lp_decompose_f0 8
    j        .Ls8_ir_pack\@
.Ls8_ir_z\@:
    movi.n a10, 0
    movi.n a11, 8
.Ls8_ir_pack\@:
    s32i   a10, sp, 32                  // save m_row
    s32i   a11, sp, 36                  // save shift (>= 8)
    movi.n a8,  0
    movi.n a9,  0
    beqz   a10, 1f
    addi.n a13, a11, -1
    ssl    a13
    movi.n a8,  1
    sll    a8,  a8
1:
    tie728_pack_qacc_const 0
    l32i   a10, sp, 32
    l32i   a8,  sp, 36
    addi   a8,  a8, -8                  // a8 = shift - 8 (high-byte int8 saturation trick!)
    ee.movi.32.q q7, a10, 0
    ee.zero.q    q6

    // Pass 2: Single-stage QACC scaling
    l32i   a10, a6, 12                  // n
    srai   a11, a10, 4                  // a11 = n / 16
    beqz   a11, .Ls8_ir_p2_tail\@

    or     a15, a2, a3
    extui  a15, a15, 0, 4
    bnez   a15, .Ls8_ir_p2_un\@

    loopgtz a11, .Ls8_ir_p2_al_end\@
        ee.vld.128.ip       q0, a3, 16
        ee.vcmp.lt.s8       q1, q0, q6
        ee.vzip.8           q0, q1
        tie728_load_qacc     0
        ee.vsmulas.s16.qacc q0, q7, 0
        ee.srcmb.s16.qacc   q0, a8, 0
        tie728_load_qacc     0
        ee.vsmulas.s16.qacc q1, q7, 0
        ee.srcmb.s16.qacc   q1, a8, 0
        ee.vunzip.8         q0, q1
        ee.vst.128.ip       q1, a2, 16
.Ls8_ir_p2_al_end\@:
    j      .Ls8_ir_p2_tail\@

.Ls8_ir_p2_un\@:
    mov.n  a10, a3
    ee.ld.128.usar.ip q5, a10, 16
    loopgtz a11, .Ls8_ir_p2_un_end\@
        ee.ld.128.usar.ip   q4, a10, 16
        ee.src.q.qup        q0, q5, q4
        ee.vcmp.lt.s8       q1, q0, q6
        ee.vzip.8           q0, q1
        tie728_load_qacc     0
        ee.vsmulas.s16.qacc q0, q7, 0
        ee.srcmb.s16.qacc   q0, a8, 0
        tie728_load_qacc     0
        ee.vsmulas.s16.qacc q1, q7, 0
        ee.srcmb.s16.qacc   q1, a8, 0
        ee.vunzip.8         q0, q1

        ee.movi.32.a q1, a15, 0
        s8i  a15, a2, 0
        srli a15, a15, 8
        s8i  a15, a2, 1
        srli a15, a15, 8
        s8i  a15, a2, 2
        srli a15, a15, 8
        s8i  a15, a2, 3
        ee.movi.32.a q1, a15, 1
        s8i  a15, a2, 4
        srli a15, a15, 8
        s8i  a15, a2, 5
        srli a15, a15, 8
        s8i  a15, a2, 6
        srli a15, a15, 8
        s8i  a15, a2, 7
        ee.movi.32.a q1, a15, 2
        s8i  a15, a2, 8
        srli a15, a15, 8
        s8i  a15, a2, 9
        srli a15, a15, 8
        s8i  a15, a2, 10
        srli a15, a15, 8
        s8i  a15, a2, 11
        ee.movi.32.a q1, a15, 3
        s8i  a15, a2, 12
        srli a15, a15, 8
        s8i  a15, a2, 13
        srli a15, a15, 8
        s8i  a15, a2, 14
        srli a15, a15, 8
        s8i  a15, a2, 15
        addi a2, a2, 16
        addi a3, a3, 16
.Ls8_ir_p2_un_end\@:

.Ls8_ir_p2_tail\@:
    l32i   a10, a6, 12
    extui  a11, a10, 0, 4
    beqz   a11, .Ls8_ir_next\@
    addi   a10, sp, 64
    mov.n  a15, a11
.Ls8_ir_cp_in\@:
    l8ui   a14, a3, 0
    s8i    a14, a10, 0
    addi   a3,  a3, 1
    addi   a10, a10, 1
    addi   a15, a15, -1
    bnez   a15, .Ls8_ir_cp_in\@

    addi   a10, sp, 64
    ee.vld.128.ip       q0, a10, 0
    ee.vcmp.lt.s8       q1, q0, q6
    ee.vzip.8           q0, q1
    tie728_load_qacc     0
    ee.vsmulas.s16.qacc q0, q7, 0
    ee.srcmb.s16.qacc   q0, a8, 0
    tie728_load_qacc     0
    ee.vsmulas.s16.qacc q1, q7, 0
    ee.srcmb.s16.qacc   q1, a8, 0
    ee.vunzip.8         q0, q1
    ee.vst.128.ip       q1, a10, 0

    mov.n  a15, a11
.Ls8_ir_cp_out\@:
    l8ui   a14, a10, 0
    s8i    a14, a2, 0
    addi   a10, a10, 1
    addi   a2,  a2, 1
    addi   a15, a15, -1
    bnez   a15, .Ls8_ir_cp_out\@

.Ls8_ir_next\@:
    addi   a7, a7, -1
    bnez   a7, .Ls8_ir_row_lp\@
    retw
    .size \fname, .-\fname
.endm

s3_s8_lpnorm_ir_impl dl_tie728_s8_lpnorm_ir_l1, 1
s3_s8_lpnorm_ir_impl dl_tie728_s8_lpnorm_ir_l2, 0


/* ==========================================================================
 * Part 3: InnerKeep s16 & s8 Kernels (dl_tie728_s16/s8_lpnorm_ik_l1 / l2)
 * ========================================================================== */
.macro s3_lp_flush_qacc_s16_sp
    tie728_flush_qacc_s16_sp_half rur.qacc_l_0, rur.qacc_l_1, rur.qacc_l_2, rur.qacc_l_3, rur.qacc_l_4, 32
    tie728_flush_qacc_s16_sp_half rur.qacc_h_0, rur.qacc_h_1, rur.qacc_h_2, rur.qacc_h_3, rur.qacc_h_4, 64
.endm

.macro s3_lp_flush_qacc_s8_sp
    tie728_flush_qacc_s8_sp_half rur.qacc_l_0, rur.qacc_l_1, rur.qacc_l_2, rur.qacc_l_3, rur.qacc_l_4, 32
    tie728_flush_qacc_s8_sp_half rur.qacc_h_0, rur.qacc_h_1, rur.qacc_h_2, rur.qacc_h_3, rur.qacc_h_4, 64
.endm


.macro s3_copy_s16_al4 src, dst, count, tmp1, tmp2
    srli  \tmp1, \count, 1
    beqz  \tmp1, .Lcp16_rem\@
.Lcp16_w\@:
    l32i  \tmp2, \src, 0
    s32i  \tmp2, \dst, 0
    addi  \src, \src, 4
    addi  \dst, \dst, 4
    addi  \tmp1, \tmp1, -1
    bnez  \tmp1, .Lcp16_w\@
.Lcp16_rem\@:
    bbci  \count, 0, .Lcp16_done\@
    l16si \tmp2, \src, 0
    s16i  \tmp2, \dst, 0
.Lcp16_done\@:
.endm

.macro s3_copy_s8_al4 src, dst, count, tmp1, tmp2
    srli  \tmp1, \count, 2
    beqz  \tmp1, .Lcp8_h\@
.Lcp8_w\@:
    l32i  \tmp2, \src, 0
    s32i  \tmp2, \dst, 0
    addi  \src, \src, 4
    addi  \dst, \dst, 4
    addi  \tmp1, \tmp1, -1
    bnez  \tmp1, .Lcp8_w\@
.Lcp8_h\@:
    bbci  \count, 1, .Lcp8_b\@
    l16ui \tmp2, \src, 0
    s16i  \tmp2, \dst, 0
    addi  \src, \src, 2
    addi  \dst, \dst, 2
.Lcp8_b\@:
    bbci  \count, 0, .Lcp8_done\@
    l8ui  \tmp2, \src, 0
    s8i   \tmp2, \dst, 0
.Lcp8_done\@:
.endm


.macro s3_s16_lpnorm_ik_impl fname, is_l1
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    entry sp, 224
    mov.n a6, a2                        // a6 = args
    l32i  a7, a6, 8                     // a7 = outer_num
    bgei  a7, 1, 1f
    retw
1:
    l32i  a2, a6, 0                     // a2 = out_outer
    l32i  a3, a6, 4                     // a3 = in_outer
    ee.zero.q q4

.Ls16_ik_outer_lp\@:
    l32i  a4, a6, 16                    // a4 = rem_channels = inner_stride
    s32i  a2, sp, 160                   // save out_outer
    s32i  a3, sp, 164                   // save in_outer

.Ls16_ik_tile_lp\@:
    movi.n a5, 8
    min    a5, a4, a5                   // a5 = tw = min(8, rem_channels)
    s32i   a4, sp, 168                  // save rem_channels
    s32i   a5, sp, 172                  // save tw

    // Zero int64_t acc[8] at 32..95(sp)
    addi   a8, sp, 32
    ee.vst.128.ip q4, a8, 16
    ee.vst.128.ip q4, a8, 16
    ee.vst.128.ip q4, a8, 16
    ee.vst.128.ip q4, a8, 0

    ee.vcmp.eq.s16 q6, q4, q4
    ee.vsubs.s16   q6, q4, q6           // q6 = all 1s (int16)

    l32i   a8, a6, 12                   // a8 = rem_rows = reduce_len
    l32i   a9, a6, 20                   // a9 = row_stride_bytes
    mov.n  a10, a3                      // a10 = in_p

    bnei   a5, 8,  .Ls16_ik_p1_slow\@
    or     a11, a2, a3
    or     a11, a11, a9
    extui  a11, a11, 0, 4
    bnez   a11, .Ls16_ik_p1_slow\@

.Ls16_ik_p1_al_chk\@:
    movi   a11, 511
    min    a11, a8, a11
    sub    a8,  a8, a11
    s32i   a8,  sp, 176
    ee.zero.qacc
    .if \is_l1
    loopgtz a11, .Ls16_ik_p1_al_l1\@
        ee.vld.128.xp      q0, a10, a9
        ee.vcmp.lt.s16     q5, q0, q4
        ee.orq             q5, q5, q6
        ee.vmulas.s16.qacc q0, q5
.Ls16_ik_p1_al_l1\@:
    .else
    loopgtz a11, .Ls16_ik_p1_al_l2\@
        ee.vld.128.xp      q0, a10, a9
        ee.vmulas.s16.qacc q0, q0
.Ls16_ik_p1_al_l2\@:
    .endif
    s32i   a9,  sp, 180
    s32i   a10, sp, 184
    s3_lp_flush_qacc_s16_sp
    l32i   a8,  sp, 176
    l32i   a9,  sp, 180
    l32i   a10, sp, 184
    bnez   a8,  .Ls16_ik_p1_al_chk\@
    j      .Ls16_ik_hdr\@

.Ls16_ik_p1_slow\@:
    bnei   a5, 8, .Ls16_ik_p1_sl_entry\@
.Ls16_ik_p1_un8_chk\@:
    movi   a11, 511
    min    a11, a8, a11
    sub    a8,  a8, a11
    s32i   a8,  sp, 176
    ee.zero.qacc
    movi.n a13, 15
    loopgtz a11, .Ls16_ik_p1_un8_end\@
        mov.n  a12, a10
        ee.ld.128.usar.xp q1, a12, a13
        ee.vld.128.ip     q2, a12, 0
        ee.src.q          q0, q1, q2
        .if \is_l1
        ee.vcmp.lt.s16     q5, q0, q4
        ee.orq             q5, q5, q6
        ee.vmulas.s16.qacc q0, q5
        .else
        ee.vmulas.s16.qacc q0, q0
        .endif
        add.n  a10, a10, a9
.Ls16_ik_p1_un8_end\@:
    s32i   a9,  sp, 180
    s32i   a10, sp, 184
    s3_lp_flush_qacc_s16_sp
    l32i   a8,  sp, 176
    l32i   a9,  sp, 180
    l32i   a10, sp, 184
    bnez   a8,  .Ls16_ik_p1_un8_chk\@
    j      .Ls16_ik_hdr\@

.Ls16_ik_p1_sl_entry\@:
    or     a13, a10, a9
    extui  a13, a13, 0, 2
    bnez   a13, .Ls16_ik_p1_sl_chk\@
.Ls16_ik_p1_al4_chk\@:
    movi   a11, 511
    min    a11, a8, a11
    sub    a8,  a8, a11
    s32i   a8,  sp, 176
    ee.zero.qacc
.Ls16_ik_p1_al4_row\@:
    addi   a12, sp, 144
    ee.vst.128.ip q4, a12, 0
    mov.n  a13, a10
    s3_copy_s16_al4 a13, a12, a5, a14, a15

    addi   a12, sp, 144
    ee.vld.128.ip q0, a12, 0
    .if \is_l1
    ee.vcmp.lt.s16     q5, q0, q4
    ee.orq             q5, q5, q6
    ee.vmulas.s16.qacc q0, q5
    .else
    ee.vmulas.s16.qacc q0, q0
    .endif
    add.n  a10, a10, a9
    addi   a11, a11, -1
    bnez   a11, .Ls16_ik_p1_al4_row\@

    s32i   a9,  sp, 180
    s32i   a10, sp, 184
    s3_lp_flush_qacc_s16_sp
    l32i   a8,  sp, 176
    l32i   a9,  sp, 180
    l32i   a10, sp, 184
    bnez   a8,  .Ls16_ik_p1_al4_chk\@
    j      .Ls16_ik_hdr\@

.Ls16_ik_p1_sl_chk\@:
    movi   a11, 511
    min    a11, a8, a11
    sub    a8,  a8, a11
    s32i   a8,  sp, 176
    ee.zero.qacc
.Ls16_ik_p1_sl_row\@:
    addi   a12, sp, 144
    ee.vst.128.ip q4, a12, 0
    mov.n  a13, a10
    mov.n  a14, a5
.Ls16_ik_p1_cp\@:
    l16si  a15, a13, 0
    s16i   a15, a12, 0
    addi   a13, a13, 2
    addi   a12, a12, 2
    addi   a14, a14, -1
    bnez   a14, .Ls16_ik_p1_cp\@

    addi   a12, sp, 144
    ee.vld.128.ip q0, a12, 0
    .if \is_l1
    ee.vcmp.lt.s16     q5, q0, q4
    ee.orq             q5, q5, q6
    ee.vmulas.s16.qacc q0, q5
    .else
    ee.vmulas.s16.qacc q0, q0
    .endif
    add.n  a10, a10, a9
    addi   a11, a11, -1
    bnez   a11, .Ls16_ik_p1_sl_row\@

    s32i   a9,  sp, 180
    s32i   a10, sp, 184
    s3_lp_flush_qacc_s16_sp
    l32i   a8,  sp, 176
    l32i   a9,  sp, 180
    l32i   a10, sp, 184
    bnez   a8,  .Ls16_ik_p1_sl_chk\@

.Ls16_ik_hdr\@:
    // Tile Header: 32..95(sp) -> m_tile[0..tw-1] at 96..111(sp), s_arr[0..tw-1] at 128..135(sp)
    addi   a13, sp, 96
    ee.vst.128.ip q4, a13, 0            // zero m_tile[0..7] (safe for tail tw < 8)
    addi   a12, sp, 32                  // int64_t acc[8]
    addi   a14, sp, 128                 // uint8_t s_arr[8]
    l32i   a4,  sp, 172                 // tw (1..8)
.Ls16_ik_hdr_lp1\@:
    l32i   a8,  a12, 0
    l32i   a9,  a12, 4
    or     a10, a8,  a9
    beqz   a10, .Ls16_ik_hdr_z\@
    ufloat.s f1, a8, 0
    beqz     a9, 1f
    movi     a10, 0x4f800000
    wfr      f2, a10
    ufloat.s f3, a9, 0
    madd.s   f1, f3, f2
1:
    .if \is_l1
    mov.s    f2, f1
    .else
    tie728_fpu_sqrt_f1_to_f0
    mov.s    f2, f0
    .endif
    lsi      f1, a6, 28                 // out_scale
    tie728_fpu_div_f1_f2_to_f0
    s3_lp_decompose_f0 0
    s16i   a10, a13, 0
    s8i    a11, a14, 0
    j      .Ls16_ik_hdr_nx1\@
.Ls16_ik_hdr_z\@:
    movi.n a10, 0
    s16i   a10, a13, 0
    movi.n a11, 31
    s8i    a11, a14, 0
.Ls16_ik_hdr_nx1\@:
    addi   a12, a12, 8
    addi   a13, a13, 2
    addi   a14, a14, 1
    addi   a4,  a4,  -1
    bnez   a4,  .Ls16_ik_hdr_lp1\@

    // Per-channel exact bucket scan (zero pre-right-shift, 0-LSB exact with C/P4):
    // Count distinct non-zero shifts K in {0, 1, 2, 3, >=4} without mutating m_tile[0..7].
    addi   a13, sp, 96                  // m_tile
    addi   a14, sp, 128                 // s_arr
    l32i   a4,  sp, 172                 // tw (1..8)
    movi.n a5,  0                       // K = 0
    movi   a8,  255                     // S0
    movi   a9,  255                     // S1
    movi   a10, 255                     // S2
.Ls16_ik_scan\@:
    l16ui  a11, a13, 0
    beqz   a11, .Ls16_ik_scan_nx\@      // all-zero channels do not increment K
    l8ui   a12, a14, 0
    beq    a12, a8, .Ls16_ik_scan_nx\@
    bnez   a5,  1f
    mov.n  a8,  a12
    movi.n a5,  1
    j      .Ls16_ik_scan_nx\@
1:
    beq    a12, a9, .Ls16_ik_scan_nx\@
    bnei   a5,  1,  2f
    mov.n  a9,  a12
    movi.n a5,  2
    j      .Ls16_ik_scan_nx\@
2:
    beq    a12, a10, .Ls16_ik_scan_nx\@
    bnei   a5,  2,   3f
    mov.n  a10, a12
    movi.n a5,  3
    j      .Ls16_ik_scan_nx\@
3:
    movi.n a5,  4
    j      .Ls16_ik_scan_done\@
.Ls16_ik_scan_nx\@:
    addi   a13, a13, 2
    addi   a14, a14, 1
    addi   a4,  a4,  -1
    bnez   a4,  .Ls16_ik_scan\@

.Ls16_ik_scan_done\@:
    // K == 0 (all-zero tile): set S0 = 0 and reuse K == 1 path (m_tile is all-zero).
    bnez   a5,  1f
    movi.n a8,  0
    movi.n a5,  1
1:
    s32i   a8,  sp, 176                 // save S0
    s32i   a9,  sp, 180                 // save S1
    s32i   a10, sp, 184                 // save S2
    s32i   a5,  sp, 188                 // save K
    beqi   a5,  1, .Ls16_ik_p2_k1\@

    // K >= 4, partial tail tile (tw < 8), or non-4B-aligned output/stride (s32i): exact int32 scalar fallback.
    bgei   a5,  4, .Ls16_ik_p2_scalar\@
    l32i   a4,  sp, 172                 // tw
    bnei   a4,  8, .Ls16_ik_p2_scalar\@
    l32i   a14, a6, 20                  // row_stride_bytes
    or     a14, a14, a2
    extui  a14, a14, 0, 2
    bnez   a14, .Ls16_ik_p2_scalar\@

    // K == 2 or K == 3 full 8-lane tile: partition m_tile into m_b0 (96), m_b1 (64), m_b2 (80).
    // Note: acc[8] at 32..95(sp) is dead; 112..131(sp) holds bias_2 after reading s_arr (128..135).
    addi   a13, sp, 64                  // m_b1 at 0(a13), m_b2 at 16(a13), m_b0 at 32(a13)
    ee.vst.128.ip q4, a13, 16           // zero m_b1[0..7]
    ee.vst.128.ip q4, a13, 0            // zero m_b2[0..7]
    addi   a13, sp, 64
    addi   a14, sp, 128                 // s_arr
    movi.n a4,  8
    movi.n a15, 0
.Ls16_ik_part\@:
    l16ui  a11, a13, 32                 // m_c = m_b0[c]
    beqz   a11, .Ls16_ik_part_nx\@
    l8ui   a12, a14, 0                  // s_c
    beq    a12, a8, .Ls16_ik_part_nx\@  // belongs to bucket 0 -> keep in m_b0
    s16i   a15, a13, 32                 // clear m_b0[c]
    beq    a12, a9, 1f
    s16i   a11, a13, 16                 // belongs to bucket 2 -> m_b2[c]
    j      .Ls16_ik_part_nx\@
1:
    s16i   a11, a13, 0                  // belongs to bucket 1 -> m_b1[c]
.Ls16_ik_part_nx\@:
    addi   a13, a13, 2
    addi   a14, a14, 1
    addi   a4,  a4,  -1
    bnez   a4,  .Ls16_ik_part\@

    // Pack QACC biases: bias_0 at 0(sp), bias_1 at 32(sp), and (if K==3) bias_2 at 112(sp).
    l32i   a8,  sp, 176
    s3_lp_pack_qacc_bias a8, 0
    l32i   a8,  sp, 180
    s3_lp_pack_qacc_bias a8, 32
    l32i   a5,  sp, 188                 // K (2 or 3)
    bnei   a5,  3, 1f
    l32i   a8,  sp, 184
    s3_lp_pack_qacc_bias a8, 112
1:
    addi   a13, sp, 96
    ee.vld.128.ip q6, a13, 0            // q6 = m_b0[0..7]
    addi   a13, sp, 64
    ee.vld.128.ip q7, a13, 16           // q7 = m_b1[0..7]
    ee.vld.128.ip q5, a13, 0            // q5 = m_b2[0..7]
    l32i   a8,  sp, 176                 // a8  = S0
    l32i   a13, sp, 180                 // a13 = S1
    l32i   a4,  sp, 184                 // a4  = S2
    l32i   a9,  a6, 20                  // a9  = row_stride_bytes
    l32i   a11, a6, 12                  // a11 = reduce_len
    mov.n  a10, a3                      // a10 = in_tile
    mov.n  a12, a2                      // a12 = out_tile

    or     a14, a2, a3
    or     a14, a14, a9
    extui  a14, a14, 0, 4
    bnez   a14, .Ls16_ik_p2_kx_un\@

    beqi   a5,  3, .Ls16_ik_p2_k3_al\@
    // Aligned K == 2 maskless EE.ORQ SIMD (17 insns/row, 1x load + 1x store)
    loopgtz a11, .Ls16_ik_p2_k2_al_end\@
        ee.vld.128.xp      q0, a10, a9
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q0, q6
        ee.srcmb.s16.qacc  q1, a8, 0
        tie728_load_qacc    32
        ee.vmulas.s16.qacc q0, q7
        ee.srcmb.s16.qacc  q2, a13, 0
        ee.orq             q3, q1, q2
        ee.vst.128.xp      q3, a12, a9
.Ls16_ik_p2_k2_al_end\@:
    j      .Ls16_ik_tile_nx\@

.Ls16_ik_p2_k3_al\@:
    // Aligned K == 3 maskless EE.ORQ SIMD (25 insns/row, 0 stack reloads, 1x load + 1x store)
    loopgtz a11, .Ls16_ik_p2_k3_al_end\@
        ee.vld.128.xp      q0, a10, a9
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q0, q6
        ee.srcmb.s16.qacc  q3, a8, 0
        tie728_load_qacc    32
        ee.vmulas.s16.qacc q0, q7
        ee.srcmb.s16.qacc  q1, a13, 0
        ee.orq             q3, q3, q1
        tie728_load_qacc    112
        ee.vmulas.s16.qacc q0, q5
        ee.srcmb.s16.qacc  q2, a4, 0
        ee.orq             q3, q3, q2
        ee.vst.128.xp      q3, a12, a9
.Ls16_ik_p2_k3_al_end\@:
    j      .Ls16_ik_tile_nx\@

.Ls16_ik_p2_kx_un\@:
    beqi   a5,  3, .Ls16_ik_p2_k3_un\@
    movi.n a5,  15                      // wm1 = 15 for branchless unaligned load
    loopgtz a11, .Ls16_ik_p2_k2_un_end\@
        mov.n  a14, a10
        ee.ld.128.usar.xp  q1, a14, a5
        ee.vld.128.ip      q2, a14, 0
        ee.src.q           q0, q1, q2
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q0, q6
        ee.srcmb.s16.qacc  q1, a8, 0
        tie728_load_qacc    32
        ee.vmulas.s16.qacc q0, q7
        ee.srcmb.s16.qacc  q2, a13, 0
        ee.orq             q3, q1, q2
        ee.movi.32.a       q3, a15, 0
        s32i a15, a12, 0
        ee.movi.32.a       q3, a15, 1
        s32i a15, a12, 4
        ee.movi.32.a       q3, a15, 2
        s32i a15, a12, 8
        ee.movi.32.a       q3, a15, 3
        s32i a15, a12, 12
        add.n a10, a10, a9
        add.n a12, a12, a9
.Ls16_ik_p2_k2_un_end\@:
    j      .Ls16_ik_tile_nx\@

.Ls16_ik_p2_k3_un\@:
    movi.n a5,  15
    loopgtz a11, .Ls16_ik_p2_k3_un_end\@
        mov.n  a14, a10
        ee.ld.128.usar.xp  q1, a14, a5
        ee.vld.128.ip      q2, a14, 0
        ee.src.q           q0, q1, q2
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q0, q6
        ee.srcmb.s16.qacc  q3, a8, 0
        tie728_load_qacc    32
        ee.vmulas.s16.qacc q0, q7
        ee.srcmb.s16.qacc  q1, a13, 0
        ee.orq             q3, q3, q1
        tie728_load_qacc    112
        ee.vmulas.s16.qacc q0, q5
        ee.srcmb.s16.qacc  q2, a4, 0
        ee.orq             q3, q3, q2
        ee.movi.32.a       q3, a15, 0
        s32i a15, a12, 0
        ee.movi.32.a       q3, a15, 1
        s32i a15, a12, 4
        ee.movi.32.a       q3, a15, 2
        s32i a15, a12, 8
        ee.movi.32.a       q3, a15, 3
        s32i a15, a12, 12
        add.n a10, a10, a9
        add.n a12, a12, a9
.Ls16_ik_p2_k3_un_end\@:
    j      .Ls16_ik_tile_nx\@

.Ls16_ik_p2_scalar\@:
    // Exact int32 per-channel scalar fallback for K >= 4 or partial tail (tw < 8, K >= 2).
    // Proof: |x * m_c| <= 32768 * 32767 < 2^30 and bias <= 2^30 => max sum = 2,147,418,113 < INT32_MAX.
    addi   a13, sp, 32                  // int32_t bias_arr[8] (reuses dead acc[8])
    addi   a14, sp, 128                 // s_arr[8]
    l32i   a4,  sp, 172                 // tw (1..8)
.Ls16_ik_sc_bias\@:
    l8ui   a8,  a14, 0
    movi.n a9,  0
    beqz   a8,  1f
    addi.n a8,  a8, -1
    ssl    a8
    movi.n a9,  1
    sll    a9,  a9
1:
    s32i   a9,  a13, 0
    addi   a13, a13, 4
    addi   a14, a14, 1
    addi   a4,  a4,  -1
    bnez   a4,  .Ls16_ik_sc_bias\@

    l32i   a11, a6, 12                  // rem_rows = reduce_len
    mov.n  a10, a3                      // in_row
    mov.n  a12, a2                      // out_row
.Ls16_ik_p2_sc_row\@:
    mov.n  a13, a10                     // in_p
    mov.n  a14, a12                     // out_p
    addi   a4,  sp, 32                  // bias_arr
    addi   a5,  sp, 96                  // m_tile
    addi   a15, sp, 128                 // s_arr
    l32i   a8,  sp, 172                 // tw
    loopgtz a8, .Ls16_ik_p2_sc_ch_end\@
        l16si  a8,  a13, 0              // x
        l16ui  a9,  a5,  0              // m_c
        mull   a8,  a8,  a9             // x * m_c
        l32i   a9,  a4,  0              // bias_c
        add.n  a8,  a8,  a9             // x * m_c + bias_c (no int32 overflow for s_c in [0, 31])
        l8ui   a9,  a15, 0              // s_c
        ssr    a9
        sra    a8,  a8
        clamps a8,  a8,  15             // saturate to [-32768, 32767]
        s16i   a8,  a14, 0
        addi   a13, a13, 2
        addi   a14, a14, 2
        addi   a4,  a4,  4
        addi   a5,  a5,  2
        addi   a15, a15, 1
.Ls16_ik_p2_sc_ch_end\@:
    l32i   a9,  a6, 20                  // row_stride_bytes
    add.n  a10, a10, a9
    add.n  a12, a12, a9
    addi   a11, a11, -1
    bnez   a11, .Ls16_ik_p2_sc_row\@
    j      .Ls16_ik_tile_nx\@

.Ls16_ik_p2_k1\@:
    // K == 1 (or K == 0): pack QACC rounding bias for S0 into 0..19(sp)
    l32i   a8,  sp, 176
    s3_lp_pack_qacc_bias a8, 0

    addi   a13, sp, 96
    ee.vld.128.ip q7, a13, 0            // q7 = m_tile[0..7]
    l32i   a8,  sp, 176                 // a8 = S0
    l32i   a9,  a6, 20                  // a9 = row_stride_bytes
    l32i   a11, a6, 12                  // a11 = reduce_len
    l32i   a5,  sp, 172                 // a5 = tw
    mov.n  a10, a3                      // a10 = in_tile
    mov.n  a12, a2                      // a12 = out_tile

    bnei   a5,  8, .Ls16_ik_p2_slow\@
    or     a13, a2, a3
    or     a13, a13, a9
    extui  a13, a13, 0, 4
    bnez   a13, .Ls16_ik_p2_slow\@

    loopgtz a11, .Ls16_ik_p2_al\@
        ee.vld.128.xp      q0, a10, a9
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q0, q7
        ee.srcmb.s16.qacc  q3, a8, 0
        ee.vst.128.xp      q3, a12, a9
.Ls16_ik_p2_al\@:
    j      .Ls16_ik_tile_nx\@

.Ls16_ik_p2_slow\@:
    bnei   a5, 8, .Ls16_ik_p2_sl_entry\@
    or     a13, a2, a9
    extui  a13, a13, 0, 2
    bnez   a13, .Ls16_ik_p2_sl_row\@
    movi.n a5,  15
    loopgtz a11, .Ls16_ik_p2_un8_end\@
        mov.n  a13, a10
        ee.ld.128.usar.xp  q1, a13, a5
        ee.vld.128.ip      q2, a13, 0
        ee.src.q           q0, q1, q2
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q0, q7
        ee.srcmb.s16.qacc  q3, a8, 0
        ee.movi.32.a       q3, a15, 0
        s32i a15, a12, 0
        ee.movi.32.a       q3, a15, 1
        s32i a15, a12, 4
        ee.movi.32.a       q3, a15, 2
        s32i a15, a12, 8
        ee.movi.32.a       q3, a15, 3
        s32i a15, a12, 12
        add.n a10, a10, a9
        add.n a12, a12, a9
.Ls16_ik_p2_un8_end\@:
    j      .Ls16_ik_tile_nx\@

.Ls16_ik_p2_sl_entry\@:
    or     a13, a10, a12
    or     a13, a13, a9
    extui  a13, a13, 0, 2
    bnez   a13, .Ls16_ik_p2_sl_row\@
.Ls16_ik_p2_al4_row\@:
    addi   a13, sp, 144
    mov.n  a14, a10
    s3_copy_s16_al4 a14, a13, a5, a15, a4

    addi   a13, sp, 144
    ee.vld.128.ip      q0, a13, 0
    tie728_load_qacc    0
    ee.vmulas.s16.qacc q0, q7
    ee.srcmb.s16.qacc  q3, a8, 0
    ee.vst.128.ip      q3, a13, 0

    mov.n  a14, a12
    s3_copy_s16_al4 a13, a14, a5, a15, a4

    add.n  a10, a10, a9
    add.n  a12, a12, a9
    addi   a11, a11, -1
    bnez   a11, .Ls16_ik_p2_al4_row\@
    j      .Ls16_ik_tile_nx\@

.Ls16_ik_p2_sl_row\@:
    addi   a13, sp, 144
    mov.n  a14, a10
    mov.n  a15, a5
.Ls16_ik_p2_cp_in\@:
    l16si  a4,  a14, 0
    s16i   a4,  a13, 0
    addi   a14, a14, 2
    addi   a13, a13, 2
    addi   a15, a15, -1
    bnez   a15, .Ls16_ik_p2_cp_in\@

    addi   a13, sp, 144
    ee.vld.128.ip      q0, a13, 0
    tie728_load_qacc    0
    ee.vmulas.s16.qacc q0, q7
    ee.srcmb.s16.qacc  q3, a8, 0
    ee.vst.128.ip      q3, a13, 0

    mov.n  a14, a12
    mov.n  a15, a5
.Ls16_ik_p2_cp_out\@:
    l16si  a4,  a13, 0
    s16i   a4,  a14, 0
    addi   a13, a13, 2
    addi   a14, a14, 2
    addi   a15, a15, -1
    bnez   a15, .Ls16_ik_p2_cp_out\@

    add.n  a10, a10, a9
    add.n  a12, a12, a9
    addi   a11, a11, -1
    bnez   a11, .Ls16_ik_p2_sl_row\@

.Ls16_ik_tile_nx\@:
    l32i   a4, sp, 168                  // rem_channels
    l32i   a5, sp, 172                  // tw
    addi   a2, a2, 16
    addi   a3, a3, 16
    sub    a4, a4, a5
    bnez   a4, .Ls16_ik_tile_lp\@

    l32i   a2, sp, 160
    l32i   a3, sp, 164
    l32i   a8, a6, 24                   // outer_stride_bytes
    add.n  a2, a2, a8
    add.n  a3, a3, a8
    addi   a7, a7, -1
    bnez   a7, .Ls16_ik_outer_lp\@
    retw
    .size \fname, .-\fname
.endm

s3_s16_lpnorm_ik_impl dl_tie728_s16_lpnorm_ik_l1, 1
s3_s16_lpnorm_ik_impl dl_tie728_s16_lpnorm_ik_l2, 0


.macro s3_s8_lpnorm_ik_impl fname, is_l1
    .section .text.\fname, "ax", @progbits
    .balign 4
    .global \fname
    .type   \fname, @function
\fname:
    .if \is_l1
    entry sp, 224
    .else
    // Extra 128B (208..335) for out-of-line uint64_t acc64[16] + 192(total_rem), 196(use_acc64)
    // when L2 reduce_len >= 262,144 (uint32_t wraparound threshold: 2^32 / 128^2 = 262,144).
    entry sp, 352
    .endif
    mov.n a6, a2                        // a6 = args
    l32i  a7, a6, 8                     // a7 = outer_num
    bgei  a7, 1, 1f
    retw
1:
    l32i  a2, a6, 0                     // a2 = out_outer
    l32i  a3, a6, 4                     // a3 = in_outer
    ee.zero.q q4

.Ls8_ik_outer_lp\@:
    l32i  a4, a6, 16                    // a4 = rem_channels = inner_stride
    s32i  a2, sp, 160                   // save out_outer
    s32i  a3, sp, 164                   // save in_outer

.Ls8_ik_tile_lp\@:
    movi.n a5, 16
    min    a5, a4, a5                   // a5 = tw = min(16, rem_channels)
    s32i   a4, sp, 168                  // save rem_channels
    s32i   a5, sp, 172                  // save tw

    // Zero int32_t acc[16] at 32..95(sp)
    addi   a8, sp, 32
    ee.vst.128.ip q4, a8, 16
    ee.vst.128.ip q4, a8, 16
    ee.vst.128.ip q4, a8, 16
    ee.vst.128.ip q4, a8, 0

    ee.vcmp.eq.s8 q6, q4, q4
    ee.vsubs.s8   q6, q4, q6            // q6 = all 1s (int8)

    l32i   a8, a6, 12                   // a8 = rem_rows = reduce_len
    l32i   a9, a6, 20                   // a9 = row_stride_bytes
    mov.n  a10, a3                      // a10 = in_p

    .if !\is_l1
    movi   a11, 262144
    bge    a8,  a11, .Ls8_ik_super_init\@
    movi.n a11, 0
    s32i   a11, sp, 196                 // use_acc64 = 0
.Ls8_ik_p1_dispatch\@:
    .endif

    bnei   a5, 16, .Ls8_ik_p1_slow\@
    or     a11, a2, a3
    or     a11, a11, a9
    extui  a11, a11, 0, 4
    bnez   a11, .Ls8_ik_p1_slow\@

.Ls8_ik_p1_al_chk\@:
    movi.n a11, 31
    min    a11, a8, a11
    sub    a8,  a8, a11
    s32i   a8,  sp, 176
    ee.zero.qacc
    .if \is_l1
    loopgtz a11, .Ls8_ik_p1_al_l1\@
        ee.vld.128.xp     q0, a10, a9
        ee.vcmp.lt.s8     q5, q0, q4
        ee.orq            q5, q5, q6
        ee.vmulas.s8.qacc q0, q5
.Ls8_ik_p1_al_l1\@:
    .else
    loopgtz a11, .Ls8_ik_p1_al_l2\@
        ee.vld.128.xp     q0, a10, a9
        ee.vmulas.s8.qacc q0, q0
.Ls8_ik_p1_al_l2\@:
    .endif
    s32i   a9,  sp, 180
    s32i   a10, sp, 184
    s3_lp_flush_qacc_s8_sp
    l32i   a8,  sp, 176
    l32i   a9,  sp, 180
    l32i   a10, sp, 184
    bnez   a8,  .Ls8_ik_p1_al_chk\@
    j      .Ls8_ik_hdr\@

.Ls8_ik_p1_slow\@:
    bnei   a5, 16, .Ls8_ik_p1_sl_entry\@
.Ls8_ik_p1_un16_chk\@:
    movi.n a11, 31
    min    a11, a8, a11
    sub    a8,  a8, a11
    s32i   a8,  sp, 176
    ee.zero.qacc
    movi.n a13, 15
    loopgtz a11, .Ls8_ik_p1_un16_end\@
        mov.n  a12, a10
        ee.ld.128.usar.xp q1, a12, a13
        ee.vld.128.ip     q2, a12, 0
        ee.src.q          q0, q1, q2
        .if \is_l1
        ee.vcmp.lt.s8     q5, q0, q4
        ee.orq            q5, q5, q6
        ee.vmulas.s8.qacc q0, q5
        .else
        ee.vmulas.s8.qacc q0, q0
        .endif
        add.n  a10, a10, a9
.Ls8_ik_p1_un16_end\@:
    s32i   a9,  sp, 180
    s32i   a10, sp, 184
    s3_lp_flush_qacc_s8_sp
    l32i   a8,  sp, 176
    l32i   a9,  sp, 180
    l32i   a10, sp, 184
    bnez   a8,  .Ls8_ik_p1_un16_chk\@
    j      .Ls8_ik_hdr\@

.Ls8_ik_p1_sl_entry\@:
    or     a13, a10, a9
    extui  a13, a13, 0, 2
    bnez   a13, .Ls8_ik_p1_sl_chk\@
.Ls8_ik_p1_al4_chk\@:
    movi.n a11, 31
    min    a11, a8, a11
    sub    a8,  a8, a11
    s32i   a8,  sp, 176
    ee.zero.qacc
.Ls8_ik_p1_al4_row\@:
    addi   a12, sp, 144
    ee.vst.128.ip q4, a12, 0
    mov.n  a13, a10
    s3_copy_s8_al4 a13, a12, a5, a14, a15

    addi   a12, sp, 144
    ee.vld.128.ip q0, a12, 0
    .if \is_l1
    ee.vcmp.lt.s8     q5, q0, q4
    ee.orq            q5, q5, q6
    ee.vmulas.s8.qacc q0, q5
    .else
    ee.vmulas.s8.qacc q0, q0
    .endif
    add.n  a10, a10, a9
    addi   a11, a11, -1
    bnez   a11, .Ls8_ik_p1_al4_row\@

    s32i   a9,  sp, 180
    s32i   a10, sp, 184
    s3_lp_flush_qacc_s8_sp
    l32i   a8,  sp, 176
    l32i   a9,  sp, 180
    l32i   a10, sp, 184
    bnez   a8,  .Ls8_ik_p1_al4_chk\@
    j      .Ls8_ik_hdr\@

.Ls8_ik_p1_sl_chk\@:
    movi.n a11, 31
    min    a11, a8, a11
    sub    a8,  a8, a11
    s32i   a8,  sp, 176
    ee.zero.qacc
.Ls8_ik_p1_sl_row\@:
    addi   a12, sp, 144
    ee.vst.128.ip q4, a12, 0
    mov.n  a13, a10
    mov.n  a14, a5
.Ls8_ik_p1_cp\@:
    l8ui   a15, a13, 0
    s8i    a15, a12, 0
    addi   a13, a13, 1
    addi   a12, a12, 1
    addi   a14, a14, -1
    bnez   a14, .Ls8_ik_p1_cp\@

    addi   a12, sp, 144
    ee.vld.128.ip q0, a12, 0
    .if \is_l1
    ee.vcmp.lt.s8     q5, q0, q4
    ee.orq            q5, q5, q6
    ee.vmulas.s8.qacc q0, q5
    .else
    ee.vmulas.s8.qacc q0, q0
    .endif
    add.n  a10, a10, a9
    addi   a11, a11, -1
    bnez   a11, .Ls8_ik_p1_sl_row\@

    s32i   a9,  sp, 180
    s32i   a10, sp, 184
    s3_lp_flush_qacc_s8_sp
    l32i   a8,  sp, 176
    l32i   a9,  sp, 180
    l32i   a10, sp, 184
    bnez   a8,  .Ls8_ik_p1_sl_chk\@

.Ls8_ik_hdr\@:
    .if !\is_l1
    l32i   a11, sp, 196                 // use_acc64
    bnez   a11, .Ls8_ik_super_merge\@
    .endif
    // Tile Header: 32..95(sp) -> m_tile[0..tw-1] at 96..127(sp), s_arr[0..tw-1] at 128..143(sp)
    addi   a13, sp, 96
    ee.vst.128.ip q4, a13, 16           // zero m_tile[0..7]
    ee.vst.128.ip q4, a13, 0            // zero m_tile[8..15]
    addi   a12, sp, 32                  // int32_t acc[16]
    addi   a13, sp, 96                  // int16_t m_tile[16]
    addi   a14, sp, 128                 // uint8_t s_arr[16]
    l32i   a4,  sp, 172                 // tw (1..16)
.Ls8_ik_hdr_lp1\@:
    l32i   a8,  a12, 0
    beqz   a8,  .Ls8_ik_hdr_z\@
    ufloat.s f1, a8, 0
    .if \is_l1
    mov.s    f2, f1
    .else
    tie728_fpu_sqrt_f1_to_f0
    mov.s    f2, f0
    .endif
    lsi      f1, a6, 28                 // out_scale
    tie728_fpu_div_f1_f2_to_f0
    s3_lp_decompose_f0 8
    s16i   a10, a13, 0
    s8i    a11, a14, 0
    j      .Ls8_ik_hdr_nx1\@
.Ls8_ik_hdr_z\@:
    movi.n a10, 0
    s16i   a10, a13, 0
    movi.n a11, 31
    s8i    a11, a14, 0
.Ls8_ik_hdr_nx1\@:
    addi   a12, a12, 4
    addi   a13, a13, 2
    addi   a14, a14, 1
    addi   a4,  a4,  -1
    bnez   a4,  .Ls8_ik_hdr_lp1\@

.Ls8_ik_hdr_lp2_entry\@:
    // Per-channel exact bucket scan (zero pre-right-shift, 0-LSB exact with C/P4):
    // Note: with per-channel shifts, min_s = 8 is mathematically 0-LSB identical to min_s = 0 for all int8 x.
    addi   a13, sp, 96                  // m_tile[16]
    addi   a14, sp, 128                 // s_arr[16]
    l32i   a4,  sp, 172                 // tw (1..16)
    movi.n a5,  0                       // K = 0
    movi   a8,  255                     // S0
    movi   a9,  255                     // S1
.Ls8_ik_scan\@:
    l16ui  a11, a13, 0
    beqz   a11, .Ls8_ik_scan_nx\@
    l8ui   a12, a14, 0
    beq    a12, a8, .Ls8_ik_scan_nx\@
    bnez   a5,  1f
    mov.n  a8,  a12
    movi.n a5,  1
    j      .Ls8_ik_scan_nx\@
1:
    beq    a12, a9, .Ls8_ik_scan_nx\@
    bnei   a5,  1,  2f
    mov.n  a9,  a12
    movi.n a5,  2
    j      .Ls8_ik_scan_nx\@
2:
    movi.n a5,  3
    j      .Ls8_ik_scan_done\@
.Ls8_ik_scan_nx\@:
    addi   a13, a13, 2
    addi   a14, a14, 1
    addi   a4,  a4,  -1
    bnez   a4,  .Ls8_ik_scan\@

.Ls8_ik_scan_done\@:
    bnez   a5,  1f
    movi.n a8,  8                       // K == 0 -> S0 = 8, reuse K == 1 (m_tile is all-zero)
    movi.n a5,  1
1:
    s32i   a8,  sp, 176                 // save S0 (>= 8)
    s32i   a9,  sp, 180                 // save S1 (>= 8)
    s32i   a5,  sp, 184                 // save K
    beqi   a5,  1, .Ls8_ik_p2_k1\@

    // K >= 3, partial tail tile (tw < 16), or non-4B-aligned output/stride (s32i): exact int32 scalar fallback.
    bgei   a5,  3, .Ls8_ik_p2_scalar\@
    l32i   a4,  sp, 172                 // tw
    bnei   a4, 16, .Ls8_ik_p2_scalar\@
    l32i   a14, a6, 20                  // row_stride_bytes
    or     a14, a14, a2
    extui  a14, a14, 0, 2
    bnez   a14, .Ls8_ik_p2_scalar\@

    // K == 2 full 16-lane tile: partition m_tile into m_b0 (96..127) and m_b1 (64..95).
    addi   a13, sp, 64                  // m_b1 at 0(a13), m_b0 at 32(a13)
    ee.vst.128.ip q4, a13, 16           // zero m_b1[0..7]
    ee.vst.128.ip q4, a13, 0            // zero m_b1[8..15]
    addi   a13, sp, 64
    addi   a14, sp, 128                 // s_arr[16]
    movi.n a4,  16
    movi.n a15, 0
.Ls8_ik_part\@:
    l16ui  a11, a13, 32                 // m_c = m_b0[c]
    beqz   a11, .Ls8_ik_part_nx\@
    l8ui   a12, a14, 0                  // s_c
    beq    a12, a8, .Ls8_ik_part_nx\@   // bucket 0 -> keep in m_b0
    s16i   a15, a13, 32                 // clear m_b0[c]
    s16i   a11, a13, 0                  // bucket 1 -> m_b1[c]
.Ls8_ik_part_nx\@:
    addi   a13, a13, 2
    addi   a14, a14, 1
    addi   a4,  a4,  -1
    bnez   a4,  .Ls8_ik_part\@

    // Pack QACC biases: bias_0 at 0(sp), bias_1 at 32(sp).
    l32i   a8,  sp, 176
    s3_lp_pack_qacc_bias a8, 0
    l32i   a8,  sp, 180
    s3_lp_pack_qacc_bias a8, 32

    addi   a13, sp, 96
    ee.vld.128.ip q6, a13, 16           // q6 = m_b0[0..7]
    ee.vld.128.ip q7, a13, 0            // q7 = m_b0[8..15]
    l32i   a8,  sp, 176
    addi   a8,  a8, -8                  // a8  = S0 - 8 (high-byte int8 saturation trick)
    l32i   a13, sp, 180
    addi   a13, a13, -8                 // a13 = S1 - 8
    l32i   a9,  a6, 20                  // a9  = row_stride_bytes
    l32i   a11, a6, 12                  // a11 = reduce_len
    mov.n  a10, a3                      // a10 = in_tile
    mov.n  a12, a2                      // a12 = out_tile

    or     a14, a2, a3
    or     a14, a14, a9
    extui  a14, a14, 0, 4
    bnez   a14, .Ls8_ik_p2_k2_un\@

    // Aligned K == 2 maskless EE.ORQ SIMD:
    // Inactive lanes yield 0x0080 after srcmb(S-8), whose high byte after vunzip.8 is strictly 0x00!
    loopgtz a11, .Ls8_ik_p2_k2_al_end\@
        ee.vld.128.xp      q0, a10, a9
        ee.vcmp.lt.s8      q1, q0, q4
        ee.vzip.8          q0, q1
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q0, q6
        ee.srcmb.s16.qacc  q2, a8, 0
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q1, q7
        ee.srcmb.s16.qacc  q3, a8, 0
        ee.vunzip.8        q2, q3       // q3 = bucket 0 int8 (inactive bytes == 0x00)
        addi               a14, sp, 64
        ee.vld.128.ip      q5, a14, 0   // q5 = m_b1[0..7]
        tie728_load_qacc    32
        ee.vmulas.s16.qacc q0, q5
        ee.srcmb.s16.qacc  q2, a13, 0
        addi               a14, sp, 80
        ee.vld.128.ip      q5, a14, 0   // q5 = m_b1[8..15]
        tie728_load_qacc    32
        ee.vmulas.s16.qacc q1, q5
        ee.srcmb.s16.qacc  q5, a13, 0
        ee.vunzip.8        q2, q5       // q5 = bucket 1 int8 (inactive bytes == 0x00)
        ee.orq             q3, q3, q5
        ee.vst.128.xp      q3, a12, a9
.Ls8_ik_p2_k2_al_end\@:
    j      .Ls8_ik_tile_nx\@

.Ls8_ik_p2_k2_un\@:
    movi.n a5,  15
    loopgtz a11, .Ls8_ik_p2_k2_un_end\@
        mov.n  a14, a10
        ee.ld.128.usar.xp  q2, a14, a5
        ee.vld.128.ip      q3, a14, 0
        ee.src.q           q0, q2, q3
        ee.vcmp.lt.s8      q1, q0, q4
        ee.vzip.8          q0, q1
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q0, q6
        ee.srcmb.s16.qacc  q2, a8, 0
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q1, q7
        ee.srcmb.s16.qacc  q3, a8, 0
        ee.vunzip.8        q2, q3
        addi               a14, sp, 64
        ee.vld.128.ip      q5, a14, 0
        tie728_load_qacc    32
        ee.vmulas.s16.qacc q0, q5
        ee.srcmb.s16.qacc  q2, a13, 0
        addi               a14, sp, 80
        ee.vld.128.ip      q5, a14, 0
        tie728_load_qacc    32
        ee.vmulas.s16.qacc q1, q5
        ee.srcmb.s16.qacc  q5, a13, 0
        ee.vunzip.8        q2, q5
        ee.orq             q3, q3, q5
        ee.movi.32.a       q3, a15, 0
        s32i a15, a12, 0
        ee.movi.32.a       q3, a15, 1
        s32i a15, a12, 4
        ee.movi.32.a       q3, a15, 2
        s32i a15, a12, 8
        ee.movi.32.a       q3, a15, 3
        s32i a15, a12, 12
        add.n a10, a10, a9
        add.n a12, a12, a9
.Ls8_ik_p2_k2_un_end\@:
    j      .Ls8_ik_tile_nx\@

.Ls8_ik_p2_scalar\@:
    // Exact int32 per-channel scalar fallback for K >= 3 or partial tail (tw < 16, K >= 2).
    addi   a13, sp, 32                  // int32_t bias_arr[16] (reuses dead acc[16] 32..95)
    addi   a14, sp, 128                 // s_arr[16] (values in [8, 31])
    l32i   a4,  sp, 172                 // tw (1..16)
.Ls8_ik_sc_bias\@:
    l8ui   a8,  a14, 0
    addi.n a8,  a8, -1
    ssl    a8
    movi.n a9,  1
    sll    a9,  a9
    s32i   a9,  a13, 0
    addi   a13, a13, 4
    addi   a14, a14, 1
    addi   a4,  a4,  -1
    bnez   a4,  .Ls8_ik_sc_bias\@

    l32i   a11, a6, 12                  // rem_rows = reduce_len
    mov.n  a10, a3                      // in_row
    mov.n  a12, a2                      // out_row
.Ls8_ik_p2_sc_row\@:
    mov.n  a13, a10                     // in_p
    mov.n  a14, a12                     // out_p
    addi   a4,  sp, 32                  // bias_arr
    addi   a5,  sp, 96                  // m_tile
    addi   a15, sp, 128                 // s_arr
    l32i   a8,  sp, 172                 // tw
    loopgtz a8, .Ls8_ik_p2_sc_ch_end\@
        l8ui   a8,  a13, 0
        sext   a8,  a8,  7              // int8 x
        l16ui  a9,  a5,  0              // m_c
        mull   a8,  a8,  a9             // x * m_c
        l32i   a9,  a4,  0              // bias_c = 1 << (s_c - 1)
        add.n  a8,  a8,  a9
        l8ui   a9,  a15, 0              // s_c in [8, 31]
        ssr    a9
        sra    a8,  a8
        clamps a8,  a8,  7              // saturate to [-128, 127]
        s8i    a8,  a14, 0
        addi   a13, a13, 1
        addi   a14, a14, 1
        addi   a4,  a4,  4
        addi   a5,  a5,  2
        addi   a15, a15, 1
.Ls8_ik_p2_sc_ch_end\@:
    l32i   a9,  a6, 20                  // row_stride_bytes
    add.n  a10, a10, a9
    add.n  a12, a12, a9
    addi   a11, a11, -1
    bnez   a11, .Ls8_ik_p2_sc_row\@
    j      .Ls8_ik_tile_nx\@

.Ls8_ik_p2_k1\@:
    // K == 1 (or K == 0): pack QACC rounding bias `1ULL << (S0 - 1)` into 0..19(sp)
    l32i   a8,  sp, 176
    s3_lp_pack_qacc_bias a8, 0

    addi   a13, sp, 96
    ee.vld.128.ip q6, a13, 16           // q6 = m_tile[0..7]
    ee.vld.128.ip q7, a13, 0            // q7 = m_tile[8..15]
    l32i   a8,  sp, 176
    addi   a8,  a8, -8                  // a8 = S0 - 8 (high-byte int8 saturation trick!)
    l32i   a9,  a6, 20                  // a9 = row_stride_bytes
    l32i   a11, a6, 12                  // a11 = reduce_len
    l32i   a5,  sp, 172                 // a5 = tw
    mov.n  a10, a3                      // a10 = in_tile
    mov.n  a12, a2                      // a12 = out_tile

    bnei   a5,  16, .Ls8_ik_p2_slow\@
    or     a13, a2, a3
    or     a13, a13, a9
    extui  a13, a13, 0, 4
    bnez   a13, .Ls8_ik_p2_slow\@

    loopgtz a11, .Ls8_ik_p2_al\@
        ee.vld.128.xp      q0, a10, a9
        ee.vcmp.lt.s8      q1, q0, q4
        ee.vzip.8          q0, q1
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q0, q6
        ee.srcmb.s16.qacc  q0, a8, 0
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q1, q7
        ee.srcmb.s16.qacc  q1, a8, 0
        ee.vunzip.8        q0, q1
        ee.vst.128.xp      q1, a12, a9
.Ls8_ik_p2_al\@:
    j      .Ls8_ik_tile_nx\@

.Ls8_ik_p2_slow\@:
    bnei   a5, 16, .Ls8_ik_p2_sl_entry\@
    or     a13, a2, a9
    extui  a13, a13, 0, 2
    bnez   a13, .Ls8_ik_p2_sl_row\@
    movi.n a5,  15
    loopgtz a11, .Ls8_ik_p2_un16_end\@
        mov.n  a13, a10
        ee.ld.128.usar.xp  q2, a13, a5
        ee.vld.128.ip      q3, a13, 0
        ee.src.q           q0, q2, q3
        ee.vcmp.lt.s8      q1, q0, q4
        ee.vzip.8          q0, q1
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q0, q6
        ee.srcmb.s16.qacc  q0, a8, 0
        tie728_load_qacc    0
        ee.vmulas.s16.qacc q1, q7
        ee.srcmb.s16.qacc  q1, a8, 0
        ee.vunzip.8        q0, q1
        ee.movi.32.a       q1, a15, 0
        s32i a15, a12, 0
        ee.movi.32.a       q1, a15, 1
        s32i a15, a12, 4
        ee.movi.32.a       q1, a15, 2
        s32i a15, a12, 8
        ee.movi.32.a       q1, a15, 3
        s32i a15, a12, 12
        add.n a10, a10, a9
        add.n a12, a12, a9
.Ls8_ik_p2_un16_end\@:
    j      .Ls8_ik_tile_nx\@

.Ls8_ik_p2_sl_entry\@:
    or     a13, a10, a12
    or     a13, a13, a9
    extui  a13, a13, 0, 2
    bnez   a13, .Ls8_ik_p2_sl_row\@
.Ls8_ik_p2_al4_row\@:
    addi   a13, sp, 144
    mov.n  a14, a10
    s3_copy_s8_al4 a14, a13, a5, a15, a4

    addi   a13, sp, 144
    ee.vld.128.ip      q0, a13, 0
    ee.vcmp.lt.s8      q1, q0, q4
    ee.vzip.8          q0, q1
    tie728_load_qacc    0
    ee.vmulas.s16.qacc q0, q6
    ee.srcmb.s16.qacc  q0, a8, 0
    tie728_load_qacc    0
    ee.vmulas.s16.qacc q1, q7
    ee.srcmb.s16.qacc  q1, a8, 0
    ee.vunzip.8        q0, q1
    ee.vst.128.ip      q1, a13, 0

    mov.n  a14, a12
    s3_copy_s8_al4 a13, a14, a5, a15, a4

    add.n  a10, a10, a9
    add.n  a12, a12, a9
    addi   a11, a11, -1
    bnez   a11, .Ls8_ik_p2_al4_row\@
    j      .Ls8_ik_tile_nx\@

.Ls8_ik_p2_sl_row\@:
    addi   a13, sp, 144
    mov.n  a14, a10
    mov.n  a15, a5
.Ls8_ik_p2_cp_in\@:
    l8ui   a4,  a14, 0
    s8i    a4,  a13, 0
    addi   a14, a14, 1
    addi   a13, a13, 1
    addi   a15, a15, -1
    bnez   a15, .Ls8_ik_p2_cp_in\@

    addi   a13, sp, 144
    ee.vld.128.ip      q0, a13, 0
    ee.vcmp.lt.s8      q1, q0, q4
    ee.vzip.8          q0, q1
    tie728_load_qacc    0
    ee.vmulas.s16.qacc q0, q6
    ee.srcmb.s16.qacc  q0, a8, 0
    tie728_load_qacc    0
    ee.vmulas.s16.qacc q1, q7
    ee.srcmb.s16.qacc  q1, a8, 0
    ee.vunzip.8        q0, q1
    ee.vst.128.ip      q1, a13, 0

    mov.n  a14, a12
    mov.n  a15, a5
.Ls8_ik_p2_cp_out\@:
    l8ui   a4,  a13, 0
    s8i    a4,  a14, 0
    addi   a13, a13, 1
    addi   a14, a14, 1
    addi   a15, a15, -1
    bnez   a15, .Ls8_ik_p2_cp_out\@

    add.n  a10, a10, a9
    add.n  a12, a12, a9
    addi   a11, a11, -1
    bnez   a11, .Ls8_ik_p2_sl_row\@

.Ls8_ik_tile_nx\@:
    l32i   a4, sp, 168                  // rem_channels
    l32i   a5, sp, 172                  // tw
    addi   a2, a2, 16
    addi   a3, a3, 16
    sub    a4, a4, a5
    bnez   a4, .Ls8_ik_tile_lp\@

    l32i   a2, sp, 160
    l32i   a3, sp, 164
    l32i   a8, a6, 24                   // outer_stride_bytes
    add.n  a2, a2, a8
    add.n  a3, a3, a8
    addi   a7, a7, -1
    bnez   a7, .Ls8_ik_outer_lp\@
    retw

    .if !\is_l1
    // Out-of-line 64-bit super-chunk path for L2 reduce_len >= 262,144 (keeps hot path I-cache clean).
    // Runs existing Pass-1 paths in chunks of 262,074 rows (8454 * 31, max acc32 < UINT32_MAX),
    // merges acc32[16] into uint64_t acc64[16] at 208..335(sp), and converts acc64 to float.
.Ls8_ik_super_init\@:
    movi   a11, 208
    add.n  a11, sp, a11
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 16
    ee.vst.128.ip q4, a11, 0
    movi.n a11, 1
    s32i   a11, sp, 196                 // use_acc64 = 1
    s32i   a8,  sp, 192                 // total_rem_rows = reduce_len
.Ls8_ik_super_next\@:
    l32i   a11, sp, 192                 // total_rem_rows
    movi   a8,  262074                  // 8454 * 31 < 262144 (max acc32 = 4,293,820,416 < 2^32)
    min    a8,  a11, a8                 // a8 = chunk_rows
    sub    a11, a11, a8
    s32i   a11, sp, 192                 // save remaining rows after this chunk
    j      .Ls8_ik_p1_dispatch\@

.Ls8_ik_super_merge\@:
    s32i   a9,  sp, 180                 // preserve row_stride
    s32i   a10, sp, 184                 // preserve in_p
    addi   a11, sp, 32                  // src = uint32_t acc32[16]
    movi   a12, 208
    add.n  a12, sp, a12                 // dst = uint64_t acc64[16]
    movi.n a13, 16
.Ls8_ik_super_merge_lp\@:
    l32i   a8,  a11, 0
    l32i   a14, a12, 0
    l32i   a15, a12, 4
    add.n  a14, a14, a8
    saltu  a8,  a14, a8
    add.n  a15, a15, a8
    s32i   a14, a12, 0
    s32i   a15, a12, 4
    addi   a11, a11, 4
    addi   a12, a12, 8
    addi   a13, a13, -1
    bnez   a13, .Ls8_ik_super_merge_lp\@

    l32i   a11, sp, 192                 // total_rem_rows
    beqz   a11, .Ls8_ik_hdr_u64\@
    // Zero acc32[16] at 32..95(sp) and dispatch next super-chunk
    addi   a8,  sp, 32
    ee.vst.128.ip q4, a8, 16
    ee.vst.128.ip q4, a8, 16
    ee.vst.128.ip q4, a8, 16
    ee.vst.128.ip q4, a8, 0
    l32i   a9,  sp, 180                 // restore row_stride
    l32i   a10, sp, 184                 // restore in_p
    j      .Ls8_ik_super_next\@

.Ls8_ik_hdr_u64\@:
    addi   a13, sp, 96
    ee.vst.128.ip q4, a13, 16           // zero m_tile[0..7]
    ee.vst.128.ip q4, a13, 0            // zero m_tile[8..15]
    movi   a12, 208
    add.n  a12, sp, a12                 // uint64_t acc64[16]
    addi   a13, sp, 96                  // int16_t m_tile[16]
    addi   a14, sp, 128                 // uint8_t s_arr[16]
    l32i   a4,  sp, 172                 // tw (1..16)
.Ls8_ik_hdr64_lp1\@:
    l32i   a8,  a12, 0
    l32i   a9,  a12, 4
    or     a10, a8,  a9
    beqz   a10, .Ls8_ik_hdr64_z\@
    ufloat.s f1, a8, 0
    beqz     a9, 1f
    movi     a10, 0x4f800000
    wfr      f2, a10
    ufloat.s f3, a9, 0
    madd.s   f1, f3, f2
1:
    tie728_fpu_sqrt_f1_to_f0
    mov.s    f2, f0
    lsi      f1, a6, 28                 // out_scale
    tie728_fpu_div_f1_f2_to_f0
    s3_lp_decompose_f0 8
    s16i   a10, a13, 0
    s8i    a11, a14, 0
    j      .Ls8_ik_hdr64_nx1\@
.Ls8_ik_hdr64_z\@:
    movi.n a10, 0
    s16i   a10, a13, 0
    movi.n a11, 31
    s8i    a11, a14, 0
.Ls8_ik_hdr64_nx1\@:
    addi   a12, a12, 8
    addi   a13, a13, 2
    addi   a14, a14, 1
    addi   a4,  a4,  -1
    bnez   a4,  .Ls8_ik_hdr64_lp1\@
    j      .Ls8_ik_hdr_lp2_entry\@
    .endif
    .size \fname, .-\fname
.endm

s3_s8_lpnorm_ik_impl dl_tie728_s8_lpnorm_ik_l1, 1
s3_s8_lpnorm_ik_impl dl_tie728_s8_lpnorm_ik_l2, 0
