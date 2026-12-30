/*
 * All-in-Assembly PIE V2 SIMD RMSNormalization kernels for ESP32-P4.
 *
 * Fuses inside a single assembly call across all outer_num rows:
 *   1. Pass 1: SIMD XACC reduction for row sum-of-squares (with 64-bit watermark & tail).
 *   2. Row Header: FPU + bit-manipulation dynamic fixed-point decomposition (m_row, s1, s2).
 *   3. Pass 2: Two-stage QACC SIMD scaling (with aligned, unaligned, and tail handling).
 *
 * RMSNormTaskArgs ABI offsets:
 *    0: output_element (void *)
 *    4: input_element  (const void *)
 *    8: scale_element  (const void *)
 *   12: inner_dim      (int32_t)
 *   16: outer_num      (int32_t)
 *   20: inv_n_is2      (float)
 *   24: epsilon        (float)
 *   28: scale_x        (float)
 *   32: s_total_base   (int32_t)
 *
 * Note: PIE 4-bit AR register encoding supports: s0, s1, a0..a5, t3..t6, s8..s11.
 */

    .option push
    .option norvc

#include "dl_esp32p4_common.inc"

/* Pass 1 (s16): Compute 64-bit unsigned sum-of-squares for one row.
 * When track_minmax=1 and n > 255, also tracks exact row min_x (a6) and max_x (a7).
 * Inputs:  a1 = x_row (preserved), s0 = n (preserved), 0..7(sp) scratch
 * Outputs: s9:s8 = sumsq_val (uint64); if track_minmax && n > 255: a6 = min_x, a7 = max_x
 * Clobbers: t0, t1, t2, t3, t4, t5, t6, s10, q0, q1, q2, q4, q5
 */
.macro p4_rms_pass1_s16 track_minmax=0
    srli t0, s0, 3                      // t0 = n / 8
    li   s8, 0
    li   s9, 0
    mv   t6, a1                         // t6 = x_row scan ptr (4-bit PIE reg)
    beqz t0, .Lp4_p1_s16_tail\@

.if \track_minmax
    li   t1, 255
    bgt  s0, t1, .Lp4_p1_s16_long\@
.endif

    andi t1, a1, 15
    bnez t1, .Lp4_p1_s16_unaligned\@

    mv   t5, t0
.Lp4_p1_s16_sq_al_chunk\@:
    li   t4, 63
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Lp4_p1_s16_sq_al_lp\@, .Lp4_p1_s16_sq_al\@
        esp.vld.128.ip      q0, t6, 16
.Lp4_p1_s16_sq_al\@: esp.vmulas.s16.xacc q0, q0
    esp32p4_hwlp_end t1, .Lp4_p1_s16_sq_al_lp\@
    mv   s10, sp
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Lp4_p1_s16_sq_al_chunk\@
    j    .Lp4_p1_s16_tail\@

.Lp4_p1_s16_unaligned\@:
    esp.ld.128.usar.ip q1, t6, 16
    mv   t5, t0
.Lp4_p1_s16_sq_un_chunk\@:
    li   t4, 63
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Lp4_p1_s16_sq_un_lp\@, .Lp4_p1_s16_sq_un\@
        esp.ld.128.usar.ip  q2, t6, 16
        esp.src.q.qup       q0, q1, q2
.Lp4_p1_s16_sq_un\@: esp.vmulas.s16.xacc q0, q0
    esp32p4_hwlp_end t1, .Lp4_p1_s16_sq_un_lp\@
    mv   s10, sp
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Lp4_p1_s16_sq_un_chunk\@
    addi t6, t6, -16
    j    .Lp4_p1_s16_tail\@

.if \track_minmax
.Lp4_p1_s16_long\@:
    li   t3, 0x7fff7fff
    esp.movi.32.q q4, t3, 0
    esp.movi.32.q q4, t3, 1
    esp.movi.32.q q4, t3, 2
    esp.movi.32.q q4, t3, 3
    lui  t4, 0x80008
    esp.movi.32.q q5, t4, 0
    esp.movi.32.q q5, t4, 1
    esp.movi.32.q q5, t4, 2
    esp.movi.32.q q5, t4, 3

    andi t1, a1, 15
    bnez t1, .Lp4_p1_s16_unaligned_long\@

    mv   t5, t0
.Lp4_p1_s16_sq_al_mm_chunk\@:
    li   t4, 63
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Lp4_p1_s16_sq_al_mm_lp\@, .Lp4_p1_s16_sq_al_mm\@
        esp.vld.128.ip      q0, t6, 16
        esp.vmin.s16        q4, q4, q0
        esp.vmax.s16        q5, q5, q0
.Lp4_p1_s16_sq_al_mm\@: esp.vmulas.s16.xacc q0, q0
    esp32p4_hwlp_end t1, .Lp4_p1_s16_sq_al_mm_lp\@
    mv   s10, sp
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Lp4_p1_s16_sq_al_mm_chunk\@
    j    .Lp4_p1_s16_reduce_mm\@

.Lp4_p1_s16_unaligned_long\@:
    esp.ld.128.usar.ip q1, t6, 16
    mv   t5, t0
.Lp4_p1_s16_sq_un_mm_chunk\@:
    li   t4, 63
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Lp4_p1_s16_sq_un_mm_lp\@, .Lp4_p1_s16_sq_un_mm\@
        esp.ld.128.usar.ip  q2, t6, 16
        esp.src.q.qup       q0, q1, q2
        esp.vmin.s16        q4, q4, q0
        esp.vmax.s16        q5, q5, q0
.Lp4_p1_s16_sq_un_mm\@: esp.vmulas.s16.xacc q0, q0
    esp32p4_hwlp_end t1, .Lp4_p1_s16_sq_un_mm_lp\@
    mv   s10, sp
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Lp4_p1_s16_sq_un_mm_chunk\@
    addi t6, t6, -16

.Lp4_p1_s16_reduce_mm\@:
    esp.min.s16.a q4, t3
    esp.max.s16.a q5, t4
    slli a6, t3, 16
    srai a6, a6, 16
    slli a7, t4, 16
    srai a7, a7, 16
.endif

.Lp4_p1_s16_tail\@:
    andi t1, s0, 7
    beqz t1, .Lp4_p1_s16_done\@
.if \track_minmax
    li   t2, 255
    bgt  s0, t2, .Lp4_p1_s16_tail_mm\@
.endif
.Lp4_p1_s16_tail_lp\@:
    lh   t3, 0(t6)
    mul  t4, t3, t3
    add  s8, s8, t4
    sltu t4, s8, t4
    add  s9, s9, t4
    addi t6, t6, 2
    addi t1, t1, -1
    bnez t1, .Lp4_p1_s16_tail_lp\@
.if \track_minmax
    j    .Lp4_p1_s16_done\@
.Lp4_p1_s16_tail_mm\@:
    lh   t3, 0(t6)
    bge  t3, a6, 1f
    mv   a6, t3
1:
    ble  t3, a7, 2f
    mv   a7, t3
2:
    mul  t4, t3, t3
    add  s8, s8, t4
    sltu t4, s8, t4
    add  s9, s9, t4
    addi t6, t6, 2
    addi t1, t1, -1
    bnez t1, .Lp4_p1_s16_tail_mm\@
.endif
.Lp4_p1_s16_done\@:
.endm

/* Pass 1 (s8): Compute exact 64-bit unsigned sum-of-squares for one row.
 * Uses 2^20-vector (16,777,216-element) chunks so 40-bit signed XACC stays <= 2^38 < 2^39-1.
 * When track_minmax=1 and n > 255, also tracks exact row min_x (a6) and max_x (a7).
 * Inputs:  a1 = x_row (preserved), s0 = n (preserved), 0..7(sp) scratch
 * Outputs: s8 = sumsq_lo (uint32), s9 = sumsq_hi (uint32); if track_minmax && n > 255: a6 = min_x, a7 = max_x
 * Clobbers: t0, t1, t2, t3, t4, t5, t6, s10, q0, q1, q2, q4, q5
 */
.macro p4_rms_pass1_s8 track_minmax=0
    srli t0, s0, 4                      // t0 = n / 16
    li   s8, 0
    li   s9, 0
    mv   t6, a1                         // t6 = x_row scan ptr (4-bit PIE reg)
    beqz t0, .Lp4_p1_s8_tail\@

.if \track_minmax
    li   t1, 255
    bgt  s0, t1, .Lp4_p1_s8_long\@
.endif

    andi t1, a1, 15
    bnez t1, .Lp4_p1_s8_unaligned\@

    mv   t5, t0
.Lp4_p1_s8_sq_al_chunk\@:
    lui  t4, 0x100                      // 1,048,576 vectors (max XACC = 2^38 < 2^39-1)
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Lp4_p1_s8_sq_al_lp\@, .Lp4_p1_s8_sq_al\@
        esp.vld.128.ip     q0, t6, 16
.Lp4_p1_s8_sq_al\@: esp.vmulas.s8.xacc q0, q0
    esp32p4_hwlp_end t1, .Lp4_p1_s8_sq_al_lp\@
    mv   s10, sp
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Lp4_p1_s8_sq_al_chunk\@
    j    .Lp4_p1_s8_tail\@

.Lp4_p1_s8_unaligned\@:
    esp.ld.128.usar.ip q1, t6, 16
    mv   t5, t0
.Lp4_p1_s8_sq_un_chunk\@:
    lui  t4, 0x100                      // 1,048,576 vectors (max XACC = 2^38 < 2^39-1)
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Lp4_p1_s8_sq_un_lp\@, .Lp4_p1_s8_sq_un\@
        esp.ld.128.usar.ip q2, t6, 16
        esp.src.q.qup      q0, q1, q2
.Lp4_p1_s8_sq_un\@: esp.vmulas.s8.xacc q0, q0
    esp32p4_hwlp_end t1, .Lp4_p1_s8_sq_un_lp\@
    mv   s10, sp
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Lp4_p1_s8_sq_un_chunk\@
    addi t6, t6, -16
    j    .Lp4_p1_s8_tail\@

.if \track_minmax
.Lp4_p1_s8_long\@:
    li   t3, 0x7f7f7f7f
    esp.movi.32.q q4, t3, 0
    esp.movi.32.q q4, t3, 1
    esp.movi.32.q q4, t3, 2
    esp.movi.32.q q4, t3, 3
    li   t4, 0x80808080
    esp.movi.32.q q5, t4, 0
    esp.movi.32.q q5, t4, 1
    esp.movi.32.q q5, t4, 2
    esp.movi.32.q q5, t4, 3

    andi t1, a1, 15
    bnez t1, .Lp4_p1_s8_unaligned_long\@

    mv   t5, t0
.Lp4_p1_s8_sq_al_mm_chunk\@:
    lui  t4, 0x100                      // 1,048,576 vectors (max XACC = 2^38 < 2^39-1)
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Lp4_p1_s8_sq_al_mm_lp\@, .Lp4_p1_s8_sq_al_mm\@
        esp.vld.128.ip     q0, t6, 16
        esp.vmin.s8        q4, q4, q0
        esp.vmax.s8        q5, q5, q0
.Lp4_p1_s8_sq_al_mm\@: esp.vmulas.s8.xacc q0, q0
    esp32p4_hwlp_end t1, .Lp4_p1_s8_sq_al_mm_lp\@
    mv   s10, sp
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Lp4_p1_s8_sq_al_mm_chunk\@
    j    .Lp4_p1_s8_reduce_mm\@

.Lp4_p1_s8_unaligned_long\@:
    esp.ld.128.usar.ip q1, t6, 16
    mv   t5, t0
.Lp4_p1_s8_sq_un_mm_chunk\@:
    lui  t4, 0x100                      // 1,048,576 vectors (max XACC = 2^38 < 2^39-1)
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Lp4_p1_s8_sq_un_mm_lp\@, .Lp4_p1_s8_sq_un_mm\@
        esp.ld.128.usar.ip q2, t6, 16
        esp.src.q.qup      q0, q1, q2
        esp.vmin.s8        q4, q4, q0
        esp.vmax.s8        q5, q5, q0
.Lp4_p1_s8_sq_un_mm\@: esp.vmulas.s8.xacc q0, q0
    esp32p4_hwlp_end t1, .Lp4_p1_s8_sq_un_mm_lp\@
    mv   s10, sp
    esp.st.s.xacc.ip s10, 8
    lw   t1, 0(sp)
    lw   t3, 4(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Lp4_p1_s8_sq_un_mm_chunk\@
    addi t6, t6, -16

.Lp4_p1_s8_reduce_mm\@:
    esp.min.s8.a q4, t3
    esp.max.s8.a q5, t4
    slli a6, t3, 24
    srai a6, a6, 24
    slli a7, t4, 24
    srai a7, a7, 24
.endif

.Lp4_p1_s8_tail\@:
    andi t1, s0, 15
    beqz t1, .Lp4_p1_s8_done\@
.if \track_minmax
    li   t2, 255
    bgt  s0, t2, .Lp4_p1_s8_tail_mm\@
.endif
.Lp4_p1_s8_tail_lp\@:
    lb   t3, 0(t6)
    mul  t4, t3, t3
    add  s8, s8, t4
    sltu t4, s8, t4
    add  s9, s9, t4
    addi t6, t6, 1
    addi t1, t1, -1
    bnez t1, .Lp4_p1_s8_tail_lp\@
.if \track_minmax
    j    .Lp4_p1_s8_done\@
.Lp4_p1_s8_tail_mm\@:
    lb   t3, 0(t6)
    bge  t3, a6, 1f
    mv   a6, t3
1:
    ble  t3, a7, 2f
    mv   a7, t3
2:
    mul  t4, t3, t3
    add  s8, s8, t4
    sltu t4, s8, t4
    add  s9, s9, t4
    addi t6, t6, 1
    addi t1, t1, -1
    bnez t1, .Lp4_p1_s8_tail_mm\@
.endif
.Lp4_p1_s8_done\@:
.endm

/* Cold-path per-row int64 scalar Pass 2 when Stage-1 u exceeds int16 or s_total < 0.
 * Computes unclamped int32 u = round_shift(x * m_row, s1), exact int64 acc = u * w,
 * saturating left shift for s2 < 0 or HALF_EVEN right shift for s2 >= 0, and saturates to T.
 * Inputs:
 *   a0=y, a1=x, a2=w_base, s0=n, t2=m_row, t3=s1 (in [0, 31]), t4=s2 (in [-31, 31])
 */
.macro p4_rms_pass2_scalar_cold is_s16, next_row_label
    mv   s1,  t2                        // s1  = m_row
    mv   s8,  a2                        // s8  = w_ptr
    mv   s10, s0                        // s10 = remaining elements
.Lp4_rms_cold_lp\@:
.if \is_s16
    lh   t0, 0(a1)
    addi a1, a1, 2
    lh   s9, 0(s8)
    addi s8, s8, 2
.else
    lb   t0, 0(a1)
    addi a1, a1, 1
    lb   s9, 0(s8)
    addi s8, s8, 1
.endif
    mul  t1, t0, s1
    mulh t2, t0, s1                     // t2:t1 = p = x * m_row (|p| < 2^30)
    p4_round_shift64_he t1, t2, t3, t0, t5, t6  // t1 = unclamped int32 u
    mul  t5, t1, s9
    mulh t6, t1, s9                     // t6:t5 = acc = int64(u) * int64(w)
    bgez t4, .Lp4_rms_cold_rshift\@
    neg  t0, t4                         // L = -s2 in [1, 31]
    p4_lshift64_sat61 t5, t6, t0, t1, t2
    j    .Lp4_rms_cold_sat\@
.Lp4_rms_cold_rshift\@:
    p4_round_shift64_he t5, t6, t4, t0, t1, t2
.Lp4_rms_cold_sat\@:
.if \is_s16
    p4_sat64 t5, t6, -32768, 32767, t0
    sh   t5, 0(a0)
    addi a0, a0, 2
.else
    p4_sat64 t5, t6, -128, 127, t0
    sb   t5, 0(a0)
    addi a0, a0, 1
.endif
    addi s10, s10, -1
    bnez s10, .Lp4_rms_cold_lp\@
    j    \next_row_label
.endm

/* Compute per-row dynamic fixed-point parameters in registers.
 * Inputs:
 *   s0   = n (inner_dim)
 *   s8   = sumsq_lo (uint32)
 *   s9   = sumsq_hi (uint32)
 *   a6   = min_x (valid if s0 > 255)
 *   a7   = max_x (valid if s0 > 255)
 *   a4   = args (RMSNormTaskArgs *)
 *   ft7  = 2^32, ft9 = inv_n_is2, ft10 = epsilon, ft11 = scale_x
 * Outputs:
 *   t3 = s1 (Stage-1 shift)
 *   t4 = s2 (Stage-2 shift)
 *   q7 = slot 0 populated with m_row (15-bit positive int16)
 *   Branches to fallback_label if s_total < 0 or Stage-1 u exceeds int16 (with t2=m_row, t3=s1, t4=s2).
 */
.macro p4_rms_compute_row_header k_bits_plus1, fallback_label
    fcvt.s.wu ft1, s8, rne
    beqz      s9, 1f
    fcvt.s.wu ft2, s9, rne
    fmul.s    ft2, ft2, ft7, rne
    fadd.s    ft1, ft1, ft2, rne
1:
    fmul.s    ft1, ft1, ft9, rne
    fadd.s    ft1, ft1, ft10, rne       // ms_eps = sumsq_f * inv_n_is2 + epsilon
    fsqrt.s   ft1, ft1, rne
    fdiv.s    ft1, ft11, ft1, rne       // g_rms = scale_x / sqrtf(ms_eps)

    fmv.x.w   t0, ft1
    srli      t1, t0, 23
    andi      t1, t1, 0xFF
    addi      t1, t1, -126              // t1 = e_rms
    slli      t4, t0, 9
    srli      t4, t4, 17                // bits[22:8]
    lui       t0, 0x8                   // 0x8000
    or        t4, t4, t0
    addi      t4, t4, 1
    srli      t4, t4, 1                 // t4 = m_row
    bne       t4, t0, 2f
    srli      t4, t0, 1                 // 0x4000 = 16384
    addi      t1, t1, 1
2:
    mv        t2, t4                    // t2 = m_row (for cold path)
    esp.movi.32.q q7, t4, 0             // q7[0] = m_row

    li        t3, 4
    sub       t3, t3, t1                // 4 - e_rms
    li        t5, 0
    li        t6, \k_bits_plus1
    esp.sat   t3, t5, t6                // t3 = s1_min = clamp(4 - e_rms, 0, k_bits_plus1)
    mv        t0, t3                    // t0 = s1_min
    mv        s10, t3                   // s10 = s1_min (preserved for Tier-1 check)

    lw        t3, 32(a4)                // s_total_base
    sub       t1, t3, t1                // t1 = s_total
    bltz      t1, 4f
    addi      t3, t1, -14               // s_total - 14
    bge       t3, t0, 3f
    mv        t3, t0
3:
    li        t6, 31
    esp.sat   t3, t5, t6                // s1 = clamp(s1, 0, 31)
    sub       t4, t1, t3                // s_total - s1
    esp.sat   t4, t5, t6                // t4 = s2 = clamp(s_total - s1, 0, 31)
    sub       t3, t1, t4                // s_total - s2
    esp.sat   t3, t5, t6                // t3 = s1 = clamp(s_total - s2, 0, 31) (t5 is already 0)

    // Exact two-tier Stage-1 int16 range check (B-02)
    li        t5, 255
    bgt       s0, t5, 7f
    blt       t3, s10, \fallback_label  // n <= 255: impossible unless s1 < s1_min
    j         5f
7:
    li        t5, 16
    bge       t3, t5, 5f                // s1 >= 16: |p| < 2^30 guarantees |u| <= 32767
    mul       t6, a7, t2                // p_max = max_x * m_row
    li        s10, 32767
    sll       s10, s10, t3              // 32767 << s1
    beqz      t3, 8f
    addi      t5, t3, -1
    li        s1, 1
    sll       s1, s1, t5                // s1 = half = 1 << (s1 - 1)
    addi      t5, s1, -1                // half - 1
    add       s10, s10, t5              // s10 = hi_thresh
    bgt       t6, s10, \fallback_label
    mul       t6, a6, t2                // p_min = min_x * m_row
    li        s10, -32768
    sll       s10, s10, t3              // -32768 << s1
    sub       s10, s10, s1              // s10 = lo_thresh
    blt       t6, s10, \fallback_label
    j         5f
8:
    bgt       t6, s10, \fallback_label  // s1 == 0: p_max > 32767
    mul       t6, a6, t2                // p_min = min_x * m_row
    li        s10, -32768
    blt       t6, s10, \fallback_label  // s1 == 0: p_min < -32768
    j         5f
4:
    li        t3, 0                     // s1 = 0
    li        t5, -31
    mv        t4, t1
    bge       t4, t5, 6f
    mv        t4, t5                    // t4 = s2 = max(s_total, -31) in [-31, -1]
6:
    j         \fallback_label
5:
.endm


/* ==========================================================================
 * 1. dl_esp32p4_s16_rmsnorm
 * a0 = args (RMSNormTaskArgs *)
 * ========================================================================== */
    .section .text.dl_esp32p4_s16_rmsnorm, "ax", @progbits
    .balign 4
    .global dl_esp32p4_s16_rmsnorm
    .type   dl_esp32p4_s16_rmsnorm, @function
dl_esp32p4_s16_rmsnorm:
    mv   a4, a0                         // a4 = args
    lw   a5, 16(a4)                     // a5 = outer_num
    blez a5, .Ls16_ret
    lw   a0, 0(a4)                      // a0 = output
    lw   a1, 4(a4)                      // a1 = input
    lw   a2, 8(a4)                      // a2 = scale
    addi sp, sp, -80
    sw   s0,  48(sp)
    sw   s1,  52(sp)
    sw   s8,  56(sp)
    sw   s9,  60(sp)
    sw   s10, 64(sp)
    sw   s11, 68(sp)

    esp.movx.r.cfg t6
    li   t1, 0xffffff0f
    and  t6, t6, t1
    ori  t6, t6, 0x60
    esp.movx.w.cfg t6

    flw  ft9,  20(a4)                   // inv_n_is2
    flw  ft10, 24(a4)                   // epsilon
    flw  ft11, 28(a4)                   // scale_x
    lui  t0, 0x4f800
    fmv.w.x ft7, t0                     // 2^32
    lw   s0, 12(a4)                     // s0 = n (inner_dim)

.Ls16_row_loop:
    // ---------------- Pass 1: Compute sumsq_val (s9:s8) and optional min/max (a6, a7) ----------------
    p4_rms_pass1_s16 1

    // ---------------- Row Header: Compute m_row, s1, s2 ----------------
    p4_rms_compute_row_header 17, .Ls16_p2_cold

    // ---------------- Pass 2: Two-stage QACC Scaling ----------------
    srli t0, s0, 3                      // t0 = n / 8
    mv   s8, a2                         // s8 = w_ptr
    beqz t0, .Ls16_p2_tail

    or   t1, a0, a1
    andi t1, t1, 15
    bnez t1, .Ls16_p2_unaligned

    esp32p4_hwlp_begin 0, t0, .Ls16_p2_al_chk, .Ls16_p2_al_end
        esp.vld.128.ip       q0, a1, 16
        esp.vld.128.ip       q1, s8, 16
        esp.zero.qacc
        esp.vsmulas.s16.qacc q0, q7, 0
        esp.srcmb.s16.qacc   q0, t3, 1
        esp.zero.qacc
        esp.vmulas.s16.qacc  q0, q1
        esp.srcmb.s16.qacc   q3, t4, 1
.Ls16_p2_al_end: esp.vst.128.ip q3, a0, 16
    esp32p4_hwlp_end t0, .Ls16_p2_al_chk
    j    .Ls16_p2_tail

.Ls16_p2_unaligned:
    mv   t6, a1
    esp.ld.128.usar.ip q6, t6, 16
.Ls16_p2_un_loop:
    esp.ld.128.usar.ip   q5, t6, 16
    esp.src.q.qup        q0, q6, q5
    esp.vld.128.ip       q1, s8, 16
    esp.zero.qacc
    esp.vsmulas.s16.qacc q0, q7, 0
    esp.srcmb.s16.qacc   q0, t3, 1
    esp.zero.qacc
    esp.vmulas.s16.qacc  q0, q1
    esp.srcmb.s16.qacc   q3, t4, 1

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
    bnez t0, .Ls16_p2_un_loop

.Ls16_p2_tail:
    andi t1, s0, 7
    beqz t1, .Ls16_next_row
    addi t2, sp, 16                     // tmp_x at 16(sp)
    addi t5, sp, 32                     // tmp_w at 32(sp)
    mv   t0, t1
.Ls16_p2_copy_in:
    lh   s1,  0(a1)
    lh   s10, 0(s8)
    sh   s1,  0(t2)
    sh   s10, 0(t5)
    addi a1, a1, 2
    addi s8, s8, 2
    addi t2, t2, 2
    addi t5, t5, 2
    addi t0, t0, -1
    bnez t0, .Ls16_p2_copy_in

    addi s8, sp, 16
    esp.vld.128.ip       q0, s8, 16
    esp.vld.128.ip       q1, s8, -16
    esp.zero.qacc
    esp.vsmulas.s16.qacc q0, q7, 0
    esp.srcmb.s16.qacc   q0, t3, 1
    esp.zero.qacc
    esp.vmulas.s16.qacc  q0, q1
    esp.srcmb.s16.qacc   q3, t4, 1
    esp.vst.128.ip       q3, s8, 0

    mv   t0, t1
.Ls16_p2_copy_out:
    lh   s1, 0(s8)
    sh   s1, 0(a0)
    addi s8, s8, 2
    addi a0, a0, 2
    addi t0, t0, -1
    bnez t0, .Ls16_p2_copy_out
    j    .Ls16_next_row

.Ls16_p2_cold:
    p4_rms_pass2_scalar_cold 1, .Ls16_next_row

.Ls16_next_row:
    addi a5, a5, -1
    bnez a5, .Ls16_row_loop

    lw   s0,  48(sp)
    lw   s1,  52(sp)
    lw   s8,  56(sp)
    lw   s9,  60(sp)
    lw   s10, 64(sp)
    lw   s11, 68(sp)
    addi sp, sp, 80
.Ls16_ret:
    ret
    .size dl_esp32p4_s16_rmsnorm, .-dl_esp32p4_s16_rmsnorm


/* ==========================================================================
 * 2. dl_esp32p4_s8_rmsnorm
 * a0 = args (RMSNormTaskArgs *)
 * ========================================================================== */
    .section .text.dl_esp32p4_s8_rmsnorm, "ax", @progbits
    .balign 4
    .global dl_esp32p4_s8_rmsnorm
    .type   dl_esp32p4_s8_rmsnorm, @function
dl_esp32p4_s8_rmsnorm:
    mv   a4, a0                         // a4 = args
    lw   a5, 16(a4)                     // a5 = outer_num
    blez a5, .Ls8_ret
    lw   a0, 0(a4)                      // a0 = output
    lw   a1, 4(a4)                      // a1 = input
    lw   a2, 8(a4)                      // a2 = scale
    addi sp, sp, -80
    sw   s0,  48(sp)
    sw   s1,  52(sp)
    sw   s8,  56(sp)
    sw   s9,  60(sp)
    sw   s10, 64(sp)
    sw   s11, 68(sp)

    esp.movx.r.cfg t6
    li   t1, 0xffffff0f
    and  t6, t6, t1
    ori  t6, t6, 0x60
    esp.movx.w.cfg t6

    flw  ft9,  20(a4)                   // inv_n_is2
    flw  ft10, 24(a4)                   // epsilon
    flw  ft11, 28(a4)                   // scale_x
    lui  t0, 0x4f800
    fmv.w.x ft7, t0                     // 2^32
    lw   s0, 12(a4)                     // s0 = n (inner_dim)

.Ls8_row_loop:
    // ---------------- Pass 1: Compute sumsq_val (s8, s9) and optional min/max (a6, a7) ----------------
    p4_rms_pass1_s8 1

    // ---------------- Row Header: Compute m_row, s1, s2 ----------------
    p4_rms_compute_row_header 9, .Ls8_p2_cold

    // ---------------- Pass 2: Two-stage QACC Scaling ----------------
    srli t0, s0, 4                      // t0 = n / 16
    mv   s8, a2                         // s8 = w_ptr
    beqz t0, .Ls8_p2_tail

    or   t1, a0, a1
    andi t1, t1, 15
    bnez t1, .Ls8_p2_unaligned

    esp32p4_hwlp_begin 0, t0, .Ls8_p2_al_chk, .Ls8_p2_al_end
        esp.vldext.s8.ip     q0, q1, a1, 16
        esp.vldext.s8.ip     q2, q3, s8, 16
        esp.zero.qacc
        esp.vsmulas.s16.qacc q0, q7, 0
        esp.srcmb.s16.qacc   q0, t3, 1
        esp.zero.qacc
        esp.vsmulas.s16.qacc q1, q7, 0
        esp.srcmb.s16.qacc   q1, t3, 1
        esp.zero.qacc
        esp.vmulas.s16.qacc  q0, q2
        esp.srcmb.s8.qacc    q0, t4, 1
        esp.zero.qacc
        esp.vmulas.s16.qacc  q1, q3
        esp.srcmb.s8.qacc    q1, t4, 1
        esp.vunzip.8         q0, q1
.Ls8_p2_al_end: esp.vst.128.ip q0, a0, 16
    esp32p4_hwlp_end t0, .Ls8_p2_al_chk
    j    .Ls8_p2_tail

.Ls8_p2_unaligned:
    mv   t6, a1
    esp.ld.128.usar.ip q6, t6, 16
.Ls8_p2_un_loop:
    esp.ld.128.usar.ip   q5, t6, 16
    esp.src.q.qup        q0, q6, q5
    esp.zero.q           q2
    esp.vcmp.lt.s8       q1, q0, q2
    esp.vzip.8           q0, q1
    esp.vldext.s8.ip     q2, q3, s8, 16
    esp.zero.qacc
    esp.vsmulas.s16.qacc q0, q7, 0
    esp.srcmb.s16.qacc   q0, t3, 1
    esp.zero.qacc
    esp.vsmulas.s16.qacc q1, q7, 0
    esp.srcmb.s16.qacc   q1, t3, 1
    esp.zero.qacc
    esp.vmulas.s16.qacc  q0, q2
    esp.srcmb.s8.qacc    q0, t4, 1
    esp.zero.qacc
    esp.vmulas.s16.qacc  q1, q3
    esp.srcmb.s8.qacc    q1, t4, 1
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
    bnez t0, .Ls8_p2_un_loop

.Ls8_p2_tail:
    andi t1, s0, 15
    beqz t1, .Ls8_next_row
    addi t2, sp, 16                     // tmp_x at 16(sp)
    addi t5, sp, 32                     // tmp_w at 32(sp)
    mv   t0, t1
.Ls8_p2_copy_in:
    lb   s1,  0(a1)
    lb   s10, 0(s8)
    sb   s1,  0(t2)
    sb   s10, 0(t5)
    addi a1, a1, 1
    addi s8, s8, 1
    addi t2, t2, 1
    addi t5, t5, 1
    addi t0, t0, -1
    bnez t0, .Ls8_p2_copy_in

    addi s8, sp, 16
    esp.vldext.s8.ip     q0, q1, s8, 16
    esp.vldext.s8.ip     q2, q3, s8, -16
    esp.zero.qacc
    esp.vsmulas.s16.qacc q0, q7, 0
    esp.srcmb.s16.qacc   q0, t3, 1
    esp.zero.qacc
    esp.vsmulas.s16.qacc q1, q7, 0
    esp.srcmb.s16.qacc   q1, t3, 1
    esp.zero.qacc
    esp.vmulas.s16.qacc  q0, q2
    esp.srcmb.s8.qacc    q0, t4, 1
    esp.zero.qacc
    esp.vmulas.s16.qacc  q1, q3
    esp.srcmb.s8.qacc    q1, t4, 1
    esp.vunzip.8         q0, q1
    esp.vst.128.ip       q0, s8, 0

    mv   t0, t1
.Ls8_p2_copy_out:
    lb   s1, 0(s8)
    sb   s1, 0(a0)
    addi s8, s8, 1
    addi a0, a0, 1
    addi t0, t0, -1
    bnez t0, .Ls8_p2_copy_out
    j    .Ls8_next_row

.Ls8_p2_cold:
    p4_rms_pass2_scalar_cold 0, .Ls8_next_row

.Ls8_next_row:
    addi a5, a5, -1
    bnez a5, .Ls8_row_loop

    lw   s0,  48(sp)
    lw   s1,  52(sp)
    lw   s8,  56(sp)
    lw   s9,  60(sp)
    lw   s10, 64(sp)
    lw   s11, 68(sp)
    addi sp, sp, 80
.Ls8_ret:
    ret
    .size dl_esp32p4_s8_rmsnorm, .-dl_esp32p4_s8_rmsnorm


/* ==========================================================================
 * 3. dl_esp32p4_s16_rmsnorm_f32w (legacy FP32 scale compatibility kernel)
 * Pass 1: PIE V2 SIMD XACC sum-of-squares (reused macro).
 * Pass 2: 4-way unrolled scalar hardware FPU with round-half-even & saturation.
 * a0 = args (RMSNormArgs *, args.scale_x holds 2^(e_x - e_y))
 * ========================================================================== */
    .section .text.dl_esp32p4_s16_rmsnorm_f32w, "ax", @progbits
    .balign 4
    .global dl_esp32p4_s16_rmsnorm_f32w
    .type   dl_esp32p4_s16_rmsnorm_f32w, @function
dl_esp32p4_s16_rmsnorm_f32w:
    mv   a4, a0                         // a4 = args
    lw   a5, 16(a4)                     // a5 = outer_num
    blez a5, .Ls16w_ret
    lw   a0, 0(a4)                      // a0 = output
    lw   a1, 4(a4)                      // a1 = input
    lw   a2, 8(a4)                      // a2 = scale (const float *)
    addi sp, sp, -32
    sw   s0,  16(sp)
    sw   s8,  20(sp)
    sw   s9,  24(sp)
    sw   s10, 28(sp)

    flw  ft9,  20(a4)                   // inv_n_is2
    flw  ft10, 24(a4)                   // epsilon
    flw  ft11, 28(a4)                   // scale_factor = 2^(e_x - e_y)
    lui  t0, 0x4f800
    fmv.w.x ft7, t0                     // 2^32
    li   t0, 32767
    fcvt.s.w ft2, t0                    // INT16_MAX
    li   t0, -32768
    fcvt.s.w ft3, t0                    // INT16_MIN
    lw   s0, 12(a4)                     // s0 = n (inner_dim)

.Ls16w_row_loop:
    p4_rms_pass1_s16

    fcvt.s.wu ft0, s8, rne
    beqz      s9, 1f
    fcvt.s.wu ft1, s9, rne
    fmul.s    ft1, ft1, ft7, rne
    fadd.s    ft0, ft0, ft1, rne
1:
    fmul.s    ft0, ft0, ft9, rne
    fadd.s    ft0, ft0, ft10, rne       // ms_eps
    fsqrt.s   ft0, ft0, rne
    fdiv.s    ft0, ft11, ft0, rne       // ft0 = rms_gain = 2^(e_x - e_y) / sqrt(ms_eps)

    mv   s8, a2                         // s8 = scale_f32 ptr
    srli t2, s0, 2                      // t2 = n / 4
    beqz t2, .Ls16w_p2_tail
.Ls16w_p2_main:
    lh       t3, 0(a1)
    lh       t4, 2(a1)
    lh       t5, 4(a1)
    lh       t6, 6(a1)
    fcvt.s.w ft4, t3
    fcvt.s.w ft5, t4
    fcvt.s.w ft6, t5
    fcvt.s.w ft8, t6
    flw      fa0,  0(s8)
    flw      fa1,  4(s8)
    flw      fa2,  8(s8)
    flw      fa3, 12(s8)
    fmul.s   ft4, ft4, ft0
    fmul.s   ft5, ft5, ft0
    fmul.s   ft6, ft6, ft0
    fmul.s   ft8, ft8, ft0
    fmul.s   ft4, ft4, fa0
    fmul.s   ft5, ft5, fa1
    fmul.s   ft6, ft6, fa2
    fmul.s   ft8, ft8, fa3
    fmin.s   ft4, ft4, ft2
    fmax.s   ft4, ft4, ft3
    fmin.s   ft5, ft5, ft2
    fmax.s   ft5, ft5, ft3
    fmin.s   ft6, ft6, ft2
    fmax.s   ft6, ft6, ft3
    fmin.s   ft8, ft8, ft2
    fmax.s   ft8, ft8, ft3
    fcvt.w.s t3, ft4, rne
    fcvt.w.s t4, ft5, rne
    fcvt.w.s t5, ft6, rne
    fcvt.w.s t6, ft8, rne
    sh       t3, 0(a0)
    sh       t4, 2(a0)
    sh       t5, 4(a0)
    sh       t6, 6(a0)
    addi     a1, a1, 8
    addi     s8, s8, 16
    addi     a0, a0, 8
    addi     t2, t2, -1
    bnez     t2, .Ls16w_p2_main

.Ls16w_p2_tail:
    andi t2, s0, 3
    beqz t2, .Ls16w_next_row
.Ls16w_p2_tail_lp:
    lh       t3, 0(a1)
    flw      fa0, 0(s8)
    fcvt.s.w ft4, t3
    fmul.s   ft4, ft4, ft0
    fmul.s   ft4, ft4, fa0
    fmin.s   ft4, ft4, ft2
    fmax.s   ft4, ft4, ft3
    fcvt.w.s t3, ft4, rne
    sh       t3, 0(a0)
    addi     a1, a1, 2
    addi     s8, s8, 4
    addi     a0, a0, 2
    addi     t2, t2, -1
    bnez     t2, .Ls16w_p2_tail_lp

.Ls16w_next_row:
    addi a5, a5, -1
    bnez a5, .Ls16w_row_loop

    lw   s0,  16(sp)
    lw   s8,  20(sp)
    lw   s9,  24(sp)
    lw   s10, 28(sp)
    addi sp, sp, 32
.Ls16w_ret:
    ret
    .size dl_esp32p4_s16_rmsnorm_f32w, .-dl_esp32p4_s16_rmsnorm_f32w


/* ==========================================================================
 * 4. dl_esp32p4_s8_rmsnorm_f32w (legacy FP32 scale compatibility kernel)
 * Pass 1: PIE V2 SIMD XACC sum-of-squares (reused macro).
 * Pass 2: 4-way unrolled scalar hardware FPU with round-half-even & saturation.
 * a0 = args (RMSNormArgs *, args.scale_x holds 2^(e_x - e_y))
 * ========================================================================== */
    .section .text.dl_esp32p4_s8_rmsnorm_f32w, "ax", @progbits
    .balign 4
    .global dl_esp32p4_s8_rmsnorm_f32w
    .type   dl_esp32p4_s8_rmsnorm_f32w, @function
dl_esp32p4_s8_rmsnorm_f32w:
    mv   a4, a0                         // a4 = args
    lw   a5, 16(a4)                     // a5 = outer_num
    blez a5, .Ls8w_ret
    lw   a0, 0(a4)                      // a0 = output
    lw   a1, 4(a4)                      // a1 = input
    lw   a2, 8(a4)                      // a2 = scale (const float *)
    addi sp, sp, -32
    sw   s0,  16(sp)
    sw   s8,  20(sp)
    sw   s9,  24(sp)
    sw   s10, 28(sp)

    flw  ft9,  20(a4)                   // inv_n_is2
    flw  ft10, 24(a4)                   // epsilon
    flw  ft11, 28(a4)                   // scale_factor = 2^(e_x - e_y)
    lui  t0, 0x4f800
    fmv.w.x ft7, t0                     // 2^32
    li   t0, 127
    fcvt.s.w ft2, t0                    // INT8_MAX
    li   t0, -128
    fcvt.s.w ft3, t0                    // INT8_MIN
    lw   s0, 12(a4)                     // s0 = n (inner_dim)

.Ls8w_row_loop:
    p4_rms_pass1_s8

    fcvt.s.wu ft0, s8, rne
    beqz      s9, 1f
    fcvt.s.wu ft1, s9, rne
    fmul.s    ft1, ft1, ft7, rne
    fadd.s    ft0, ft0, ft1, rne
1:
    fmul.s    ft0, ft0, ft9, rne
    fadd.s    ft0, ft0, ft10, rne       // ms_eps
    fsqrt.s   ft0, ft0, rne
    fdiv.s    ft0, ft11, ft0, rne       // ft0 = rms_gain = 2^(e_x - e_y) / sqrt(ms_eps)

    mv   s8, a2                         // s8 = scale_f32 ptr
    srli t2, s0, 2                      // t2 = n / 4
    beqz t2, .Ls8w_p2_tail
.Ls8w_p2_main:
    lb       t3, 0(a1)
    lb       t4, 1(a1)
    lb       t5, 2(a1)
    lb       t6, 3(a1)
    fcvt.s.w ft4, t3
    fcvt.s.w ft5, t4
    fcvt.s.w ft6, t5
    fcvt.s.w ft8, t6
    flw      fa0,  0(s8)
    flw      fa1,  4(s8)
    flw      fa2,  8(s8)
    flw      fa3, 12(s8)
    fmul.s   ft4, ft4, ft0
    fmul.s   ft5, ft5, ft0
    fmul.s   ft6, ft6, ft0
    fmul.s   ft8, ft8, ft0
    fmul.s   ft4, ft4, fa0
    fmul.s   ft5, ft5, fa1
    fmul.s   ft6, ft6, fa2
    fmul.s   ft8, ft8, fa3
    fmin.s   ft4, ft4, ft2
    fmax.s   ft4, ft4, ft3
    fmin.s   ft5, ft5, ft2
    fmax.s   ft5, ft5, ft3
    fmin.s   ft6, ft6, ft2
    fmax.s   ft6, ft6, ft3
    fmin.s   ft8, ft8, ft2
    fmax.s   ft8, ft8, ft3
    fcvt.w.s t3, ft4, rne
    fcvt.w.s t4, ft5, rne
    fcvt.w.s t5, ft6, rne
    fcvt.w.s t6, ft8, rne
    sb       t3, 0(a0)
    sb       t4, 1(a0)
    sb       t5, 2(a0)
    sb       t6, 3(a0)
    addi     a1, a1, 4
    addi     s8, s8, 16
    addi     a0, a0, 4
    addi     t2, t2, -1
    bnez     t2, .Ls8w_p2_main

.Ls8w_p2_tail:
    andi t2, s0, 3
    beqz t2, .Ls8w_next_row
.Ls8w_p2_tail_lp:
    lb       t3, 0(a1)
    flw      fa0, 0(s8)
    fcvt.s.w ft4, t3
    fmul.s   ft4, ft4, ft0
    fmul.s   ft4, ft4, fa0
    fmin.s   ft4, ft4, ft2
    fmax.s   ft4, ft4, ft3
    fcvt.w.s t3, ft4, rne
    sb       t3, 0(a0)
    addi     a1, a1, 1
    addi     s8, s8, 4
    addi     a0, a0, 1
    addi     t2, t2, -1
    bnez     t2, .Ls8w_p2_tail_lp

.Ls8w_next_row:
    addi a5, a5, -1
    bnez a5, .Ls8w_row_loop

    lw   s0,  16(sp)
    lw   s8,  20(sp)
    lw   s9,  24(sp)
    lw   s10, 28(sp)
    addi sp, sp, 32
.Ls8w_ret:
    ret
    .size dl_esp32p4_s8_rmsnorm_f32w, .-dl_esp32p4_s8_rmsnorm_f32w

    .option pop
