/*
 * All-in-Assembly PIE V2 SIMD LayerNormalization kernels for ESP32-P4.
 *
 * Fuses inside a single assembly call across all outer_num rows:
 *   1. Pass 1: SIMD XACC reduction for row sum and sum-of-squares (with 64-bit watermark & tail).
 *   2. Row Header: FPU + bit-manipulation dynamic fixed-point decomposition (Scheme B: m_row, c_mean, s1, s2, b_mul).
 *   3. Pass 2: Two-stage QACC SIMD affine transformation (with aligned, unaligned, and tail handling).
 *
 * Note: PIE 4-bit AR register encoding supports: s0, s1, a0..a5, t3..t6, s8..s11.
 */

    .option push
    .option norvc

#include "dl_esp32p4_common.inc"

.macro p4_ln_load_qacc_s11
    esp.ld.qacc.l.l.128.ip s11, 0
    esp.ld.qacc.l.h.128.ip s11, 0
    esp.ld.qacc.h.l.128.ip s11, 0
    esp.ld.qacc.h.h.128.ip s11, 0
.endm

/* Cold-path per-row int64 scalar Pass 2 when Stage-1 u exceeds int16, s2 < 0,
 * or bias exists with delta_b outside [0, 14].
 * Computes unclamped int32 u = round_shift(p, s1) and exact int64 acc = u * w.
 * Inputs:
 *   a0=y, a1=x, a2=w_base, a3=b_base, a4=args, a5=outer_num, s0=n, s11=sp
 *   t0=delta_b, t2=m_row, t3=s1, t4=s2, 0(sp)=c_mean_lo, 4(sp)=c_mean_hi
 */
.macro p4_ln_pass2_scalar_extreme is_s16, next_row_label
    mv   s1,  t2                        // s1  = m_row
    mv   a6,  t0                        // a6  = delta_b
    mv   s8,  a2                        // s8  = w_ptr
    mv   s9,  a3                        // s9  = b_ptr
    mv   s10, s0                        // s10 = remaining elements
.Lp4_ext_lp\@:
.if \is_s16
    lh   t0, 0(a1)
    addi a1, a1, 2
.else
    lb   t0, 0(a1)
    addi a1, a1, 1
.endif
    mul  t1, t0, s1
    mulh t2, t0, s1                     // t2:t1 = x * m_row
    lw   t5, 0(sp)                      // c_mean_lo
    lw   t6, 4(sp)                      // c_mean_hi
    add  t1, t1, t5
    sltu t0, t1, t5
    add  t2, t2, t6
    add  t2, t2, t0                     // t2:t1 = p = x * m_row + c_mean
    p4_round_shift64_he t1, t2, t3, t0, t5, t6  // t1 = unclamped int32 u (|p| < 2^31)

    li   t0, 1
    beqz a2, .Lp4_ext_w_done\@
.if \is_s16
    lh   t0, 0(s8)
    addi s8, s8, 2
.else
    lb   t0, 0(s8)
    addi s8, s8, 1
.endif
.Lp4_ext_w_done\@:
    mul  t5, t1, t0
    mulh t6, t1, t0                     // t6:t5 = acc = int64(u) * int64(w)

    bgez t4, .Lp4_ext_lshift_done\@
    neg  t0, t4                         // L = -s2 in [1, 31]
    p4_lshift64_sat61 t5, t6, t0, t1, t2
.Lp4_ext_lshift_done\@:

    li   t1, -512
    ble  a6, t1, .Lp4_ext_bias_done\@   // no bias (sentinel <= -512)
.if \is_s16
    lh   t0, 0(s9)
    addi s9, s9, 2
.else
    lb   t0, 0(s9)
    addi s9, s9, 1
.endif
    bltz a6, .Lp4_ext_neg_db\@

    // delta_b >= 0: shift left by k = min(delta_b, 47) without int64 overflow
    mv   t1, a6
    beqz t1, 4f                         // k == 0: avoid sra by (32 & 31 == 0)
    li   t2, 47
    ble  t1, t2, 1f
    mv   t1, t2
1:
    li   t2, 32
    bge  t1, t2, 2f
    sub  t2, t2, t1                     // 32 - k (in [1, 31])
    sra  t2, t0, t2                     // b_hi = b >>a (32 - k)
    sll  t1, t0, t1                     // b_lo = b << k
    j    3f
4:
    srai t2, t0, 31                     // k == 0: b_hi = sign(b)
    mv   t1, t0                         // b_lo = b
    j    3f
2:
    addi t2, t1, -32                    // k - 32
    sll  t2, t0, t2                     // b_hi = b << (k - 32)
    li   t1, 0                          // b_lo = 0
3:
    add  t5, t5, t1
    sltu t1, t5, t1
    add  t6, t6, t2
    add  t6, t6, t1
    j    .Lp4_ext_bias_done\@

.Lp4_ext_neg_db\@:
    // delta_b < 0: 32-bit HALF_EVEN right shift by r = -delta_b (r >= 16 -> 0 for int8/int16)
    neg  t1, a6
    li   t2, 16
    bge  t1, t2, .Lp4_ext_bias_done\@
    sra  t2, t0, t1                     // q = b >>a r
    addi t1, t1, -1
    li   a7, 1
    sll  a7, a7, t1                     // half = 1 << (r - 1)
    slli t1, a7, 1
    addi t1, t1, -1                     // mask = (half << 1) - 1
    and  t0, t0, t1                     // rem
    andi t1, t2, 1                      // lsb
    add  t0, t0, t1
    sltu t1, a7, t0                     // inc
    add  t0, t2, t1                     // b_term
    srai t2, t0, 31                     // b_term_hi
    add  t5, t5, t0
    sltu t0, t5, t0
    add  t6, t6, t2
    add  t6, t6, t0

.Lp4_ext_bias_done\@:
    p4_round_shift64_he t5, t6, t4, t0, t1, t2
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
    bnez s10, .Lp4_ext_lp\@
    j    \next_row_label
.endm

/* Compute per-row Scheme-B dynamic fixed-point parameters in registers.
 * Inputs:
 *   s0  = n (inner_dim)
 *   s1  = sum_val (int32)
 *   s8  = sumsq_lo (uint32)
 *   s9  = sumsq_hi (uint32)
 *   s11 = sp (points to 16B qacc_init1 slot at 0(sp))
 *   a4  = cfg
 *   ft7 = 2^32, ft8 = inv_n, ft9 = inv_n2_is2, ft10 = epsilon, ft11 = scale_x
 * Outputs:
 *   t3 = s1 (Stage-1 shift)
 *   t4 = s2 (Stage-2 shift)
 *   q7 = packed [m_row (int16), b_mul (int16), ...]
 *   0..15(sp) = [int64(c_mean), int64(c_mean)]
 *   Branches to fallback_label if bias is present (e_b_minus_y > -512) and delta_b not in [0, 14].
 */
.macro p4_ln_compute_row_header k_bits_plus1, fallback_label
    fcvt.s.w  ft0, s1, rne
    fmul.s    ft0, ft0, ft8, rne        // ft0 = mean_q = float(sum_val) * inv_n

    mul       t0, s8, s0
    mulhu     t1, s8, s0
    mul       t2, s9, s0
    add       t1, t1, t2                // t1:t0 = (int64_t)n * sumsq_val
    mul       t2, s1, s1
    mulh      t3, s1, s1                // t3:t2 = (int64_t)sum_val * sum_val
    sltu      t4, t0, t2
    sub       t0, t0, t2
    sub       t1, t1, t3
    sub       t1, t1, t4                // t1:t0 = var_num
    bgez      t1, 1f
    li        t0, 0
    li        t1, 0
1:
    fcvt.s.wu ft1, t0, rne
    beqz      t1, 2f
    fcvt.s.wu ft2, t1, rne
    fmul.s    ft2, ft2, ft7, rne
    fadd.s    ft1, ft1, ft2, rne
2:
    fmul.s    ft1, ft1, ft9, rne
    fadd.s    ft1, ft1, ft10, rne       // var_eps = var_num_f * inv_n2_is2 + epsilon
    fsqrt.s   ft1, ft1, rne
    fdiv.s    ft1, ft11, ft1, rne       // g_std = scale_x / sqrtf(var_eps)

    fmv.x.w   t0, ft1
    srli      t1, t0, 23
    andi      t1, t1, 0xFF
    addi      t1, t1, -126              // t1 = e_std
    slli      t2, t0, 9
    srli      t2, t2, 17                // bits[22:8]
    lui       t0, 0x8                   // 0x8000
    or        t2, t2, t0
    addi      t2, t2, 1
    srli      t2, t2, 1                 // t2 = m_row
    bne       t2, t0, 3f
    srli      t2, t0, 1                 // 0x4000 = 16384
    addi      t1, t1, 1
3:
    li        t3, 4
    sub       t3, t3, t1                // 4 - e_std
    li        t5, 0
    li        t6, \k_bits_plus1
    esp.sat   t3, t5, t6                // t3 = s1_min = clamp(4 - e_std, 0, k_bits_plus1)
    mv        t0, t3                    // t0 = s1_min
    mv        s10, t3                   // s10 = s1_min (preserved for Tier-1 check)

    lw        t3, 40(a4)                // s_total_base
    sub       t1, t3, t1                // t1 = s_total
    bltz      t1, 6f
    lw        t4, 48(a4)                // s2_max
    sub       t3, t1, t4                // s_total - s2_max
    bge       t3, t0, 4f
    mv        t3, t0
4:
    li        t6, 31
    esp.sat   t3, t5, t6                // s1 = clamp(s1, 0, 31)
    sub       t4, t1, t3                // s_total - s1
    esp.sat   t4, t5, t6                // t4 = s2 = clamp(s_total - s1, 0, 31)
    sub       t3, t1, t4                // s_total - s2
    esp.sat   t3, t5, t6                // t3 = s1 = clamp(s_total - s2, 0, 31) (t5 is already 0)
    j         7f
6:
    li        t3, 0                     // s1 = 0
    li        t5, -31
    mv        t4, t1
    bge       t4, t5, 7f
    mv        t4, t5                    // t4 = s2 = max(s_total, -31) in [-31, -1]
7:
    fcvt.s.w  ft2, t2, rne
    fmul.s    ft2, ft0, ft2, rne
    fneg.s    ft2, ft2
    fcvt.w.s  t0, ft2, rne              // t0 = c_mean = round(-mean_q * m_row)
    srai      t1, t0, 31
    sw        t0, 0(sp)
    sw        t1, 4(sp)
    sw        t0, 8(sp)
    sw        t1, 12(sp)

    lw        t5, 44(a4)                // e_b_minus_y
    bgez      t4, 8f
    mv        t0, t5                    // s2 < 0: delta_b = e_b_minus_y (or <= -512 sentinel)
    j         \fallback_label
8:
    li        t1, 0                     // b_mul = 0
    li        t6, -512
    ble       t5, t6, 9f                // e_b_minus_y <= -512 -> no bias
    add       t0, t4, t5                // delta_b = s2 + e_b_minus_y
    li        t6, -(\k_bits_plus1 - 1)  // -8 (s8) / -16 (s16): shift_and_round(b, -delta_b) == 0
    ble       t0, t6, 9f                // negligible bias rounds to 0 -> treat as no bias
    bltz      t0, \fallback_label
    li        t5, 14
    bgt       t0, t5, \fallback_label
    li        t1, 1
    sll       t1, t1, t0                // b_mul = 1 << delta_b
    j         10f
9:
    li        t0, -1024                 // no-bias sentinel if Stage-1 check routes to fallback
10:
    // Exact two-tier Stage-1 int16 range check (B-02): preserves t0=delta_b, t1=b_mul, t2=m_row, t3=s1, t4=s2
    li        t5, 256
    bgt       s0, t5, 11f
    blt       t3, s10, \fallback_label  // n <= 256: impossible unless s1 < s1_min
    j         5f
11:
    li        t5, 16
    bge       t3, t5, 5f                // s1 >= 16: |p| < 2^31 guarantees |u| <= 32767
    lw        s8, 0(sp)                 // s8 = c_mean
    mul       t6, a7, t2                // max_x * m_row
    add       t6, t6, s8                // p_max = max_x * m_row + c_mean (|p_max| < 2^31)
    li        s10, 32767
    sll       s10, s10, t3              // 32767 << s1
    beqz      t3, 12f
    addi      t5, t3, -1
    li        s1, 1
    sll       s1, s1, t5                // s1 = half = 1 << (s1 - 1)
    addi      t5, s1, -1                // half - 1
    add       s10, s10, t5              // s10 = hi_thresh
    bgt       t6, s10, \fallback_label
    mul       t6, a6, t2                // min_x * m_row
    add       t6, t6, s8                // p_min = min_x * m_row + c_mean
    li        s10, -32768
    sll       s10, s10, t3              // -32768 << s1
    sub       s10, s10, s1              // s10 = lo_thresh
    blt       t6, s10, \fallback_label
    j         5f
12:
    bgt       t6, s10, \fallback_label  // s1 == 0: p_max > 32767
    mul       t6, a6, t2                // min_x * m_row
    add       t6, t6, s8                // p_min
    li        s10, -32768
    blt       t6, s10, \fallback_label  // s1 == 0: p_min < -32768
5:
    slli      t1, t1, 16
    or        t5, t2, t1                // t5 = (b_mul << 16) | m_row
    esp.movi.32.q q7, t5, 0
.endm


/* ==========================================================================
 * 1. dl_esp32p4_s16_layernorm
 * a0 = args (LayerNormTaskArgs *)
 * ========================================================================== */
    .section .text.dl_esp32p4_s16_layernorm, "ax", @progbits
    .balign 4
    .global dl_esp32p4_s16_layernorm
    .type   dl_esp32p4_s16_layernorm, @function
dl_esp32p4_s16_layernorm:
    mv   a4, a0                         // a4 = args
    lw   a5, 20(a4)                     // a5 = outer_num
    blez a5, .Ls16_ret
    lw   a0, 0(a4)                      // a0 = output
    lw   a1, 4(a4)                      // a1 = input
    lw   a2, 8(a4)                      // a2 = scale
    lw   a3, 12(a4)                     // a3 = bias
    addi sp, sp, -112
    sw   s0,  80(sp)
    sw   s1,  84(sp)
    sw   s8,  88(sp)
    sw   s9,  92(sp)
    sw   s10, 96(sp)
    sw   s11, 100(sp)
    mv   s11, sp                        // s11 = sp (16B aligned for esp.ld.qacc)

    // 16B all-1s buffer at 64..79(sp) for null scale / null bias SIMD loads.
    li   t0, 0x00010001
    sw   t0, 64(sp)
    sw   t0, 68(sp)
    sw   t0, 72(sp)
    sw   t0, 76(sp)
    li   t0, 16
    bnez a2, 1f
    li   t0, 0
1:
    sw   t0, 104(sp)                    // w_step = scale ? 16 : 0
    lw   t1, 44(a4)                     // e_b_minus_y
    li   t2, -512
    li   t0, 16
    beqz a3, 2f
    bgt  t1, t2, 3f
2:
    li   t0, 0
3:
    sw   t0, 108(sp)                    // b_step = has_bias ? 16 : 0

    esp.movx.r.cfg t6
    li   t1, 0xffffff0f
    and  t6, t6, t1
    ori  t6, t6, 0x60
    esp.movx.w.cfg t6

    flw  ft8,  24(a4)                   // inv_n
    flw  ft9,  28(a4)                   // inv_n2_is2
    flw  ft10, 32(a4)                   // epsilon
    flw  ft11, 36(a4)                   // scale_x
    lui  t0, 0x4f800
    fmv.w.x ft7, t0                     // 2^32
    lw   s0, 16(a4)                     // s0 = n (inner_dim)

.Ls16_row_loop:
    // ---------------- Pass 1: Compute sum_val (s1) and sumsq_val (s9:s8) ----------------
    srli t0, s0, 3                      // t0 = n / 8
    li   s1, 0
    li   s8, 0
    li   s9, 0
    mv   t6, a1                         // t6 = x_row scan ptr (4-bit PIE reg!)
    beqz t0, .Ls16_p1_tail

    esp.zero.q q0
    esp.vcmp.eq.s16 q6, q0, q0
    esp.vsub.s16 q6, q0, q6             // q6 = all 1s (int16)

    andi t1, a1, 15
    bnez t1, .Ls16_p1_unaligned

    // Aligned Pass 1: sum (+ min/max when n > 256)
    li   t1, 256
    bgt  s0, t1, .Ls16_p1_sum_al_mm
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t0, t1, .Ls16_p1_sum_al_chk, .Ls16_p1_sum_al
        esp.vld.128.ip      q0, t6, 16
.Ls16_p1_sum_al: esp.vmulas.s16.xacc q0, q6
    esp32p4_hwlp_end t1, .Ls16_p1_sum_al_chk
    esp.srs.s.xacc s1, s8               // s8 is 0 -> s1 = sum_val
    j    .Ls16_p1_sq_al_start
.Ls16_p1_sum_al_mm:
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
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t0, t1, .Ls16_p1_sum_al_mm_chk, .Ls16_p1_sum_al_mm_end
        esp.vld.128.ip      q0, t6, 16
        esp.vmin.s16        q4, q4, q0
        esp.vmax.s16        q5, q5, q0
.Ls16_p1_sum_al_mm_end: esp.vmulas.s16.xacc q0, q6
    esp32p4_hwlp_end t1, .Ls16_p1_sum_al_mm_chk
    esp.srs.s.xacc s1, s8
    esp.min.s16.a q4, t3
    esp.max.s16.a q5, t4
    slli a6, t3, 16
    srai a6, a6, 16
    slli a7, t4, 16
    srai a7, a7, 16

.Ls16_p1_sq_al_start:
    // Aligned Pass 1: sumsq (chunked by 63 blocks for 40-bit XACC safety)
    mv   t6, a1
    mv   t5, t0
.Ls16_p1_sq_al_chunk:
    li   t4, 63
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Ls16_p1_sq_al_chk, .Ls16_p1_sq_al
        esp.vld.128.ip      q0, t6, 16
.Ls16_p1_sq_al: esp.vmulas.s16.xacc q0, q0
    esp32p4_hwlp_end t1, .Ls16_p1_sq_al_chk
    addi s10, sp, 16
    esp.st.s.xacc.ip s10, 8
    lw   t1, 16(sp)
    lw   t3, 20(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Ls16_p1_sq_al_chunk
    j    .Ls16_p1_tail

.Ls16_p1_unaligned:
    li   t1, 256
    bgt  s0, t1, .Ls16_p1_sum_un_mm
    esp.zero.xacc
    esp.ld.128.usar.ip q1, t6, 16
    esp32p4_hwlp_begin_ro 0, t0, t1, .Ls16_p1_sum_un_chk, .Ls16_p1_sum_un
        esp.ld.128.usar.ip  q2, t6, 16
        esp.src.q.qup       q0, q1, q2
.Ls16_p1_sum_un: esp.vmulas.s16.xacc q0, q6
    esp32p4_hwlp_end t1, .Ls16_p1_sum_un_chk
    esp.srs.s.xacc s1, s8
    j    .Ls16_p1_sq_un_start
.Ls16_p1_sum_un_mm:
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
    esp.zero.xacc
    esp.ld.128.usar.ip q1, t6, 16
    esp32p4_hwlp_begin_ro 0, t0, t1, .Ls16_p1_sum_un_mm_chk, .Ls16_p1_sum_un_mm_end
        esp.ld.128.usar.ip  q2, t6, 16
        esp.src.q.qup       q0, q1, q2
        esp.vmin.s16        q4, q4, q0
        esp.vmax.s16        q5, q5, q0
.Ls16_p1_sum_un_mm_end: esp.vmulas.s16.xacc q0, q6
    esp32p4_hwlp_end t1, .Ls16_p1_sum_un_mm_chk
    esp.srs.s.xacc s1, s8
    esp.min.s16.a q4, t3
    esp.max.s16.a q5, t4
    slli a6, t3, 16
    srai a6, a6, 16
    slli a7, t4, 16
    srai a7, a7, 16

.Ls16_p1_sq_un_start:
    mv   t6, a1
    esp.ld.128.usar.ip q1, t6, 16
    mv   t5, t0
.Ls16_p1_sq_un_chunk:
    li   t4, 63
    blt  t5, t4, 1f
    j    2f
1:  mv   t4, t5
2:
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t4, t1, .Ls16_p1_sq_un_chk, .Ls16_p1_sq_un
        esp.ld.128.usar.ip  q2, t6, 16
        esp.src.q.qup       q0, q1, q2
.Ls16_p1_sq_un: esp.vmulas.s16.xacc q0, q0
    esp32p4_hwlp_end t1, .Ls16_p1_sq_un_chk
    addi s10, sp, 16
    esp.st.s.xacc.ip s10, 8
    lw   t1, 16(sp)
    lw   t3, 20(sp)
    add  s8, s8, t1
    sltu t1, s8, t1
    add  s9, s9, t3
    add  s9, s9, t1
    sub  t5, t5, t4
    bnez t5, .Ls16_p1_sq_un_chunk
    addi t6, t6, -16

.Ls16_p1_tail:
    andi t1, s0, 7
    beqz t1, .Ls16_header
    li   t2, 256
    bgt  s0, t2, .Ls16_p1_tail_mm
.Ls16_p1_tail_lp:
    lh   t3, 0(t6)
    add  s1, s1, t3
    mul  t4, t3, t3
    add  s8, s8, t4
    sltu t4, s8, t4
    add  s9, s9, t4
    addi t6, t6, 2
    addi t1, t1, -1
    bnez t1, .Ls16_p1_tail_lp
    j    .Ls16_header
.Ls16_p1_tail_mm:
    lh   t3, 0(t6)
    bge  t3, a6, 1f
    mv   a6, t3
1:
    ble  t3, a7, 2f
    mv   a7, t3
2:
    add  s1, s1, t3
    mul  t4, t3, t3
    add  s8, s8, t4
    sltu t4, s8, t4
    add  s9, s9, t4
    addi t6, t6, 2
    addi t1, t1, -1
    bnez t1, .Ls16_p1_tail_mm

.Ls16_header:
    // ---------------- Row Header: Compute m_row, c_mean, s1, s2, b_mul ----------------
    p4_ln_compute_row_header 17, .Ls16_p2_extreme_bias

    // ---------------- Pass 2: Two-stage QACC Affine Transform ----------------
    srli t0, s0, 3                      // t0 = n / 8
    lw   s10, 104(sp)                   // s10 = w_step (0 or 16)
    lw   s1,  108(sp)                   // s1  = b_step (0 or 16)
    mv   s8, a2                         // s8 = w_ptr
    bnez s10, 1f
    addi s8, sp, 64                     // ones_buf
1:
    mv   s9, a3                         // s9 = b_ptr
    bnez s1, 2f
    addi s9, sp, 64                     // safe 16B readable slot (b_mul == 0)
2:
    beqz t0, .Ls16_p2_tail

    or   t1, a0, a1
    andi t1, t1, 15
    bnez t1, .Ls16_p2_unaligned

    esp32p4_hwlp_begin 0, t0, .Ls16_p2_al_chk, .Ls16_p2_al_end
        esp.vld.128.ip       q0, a1, 16
        esp.vld.128.xp       q1, s8, s10
        esp.vld.128.xp       q2, s9, s1
        p4_ln_load_qacc_s11
        esp.vsmulas.s16.qacc q0, q7, 0
        esp.srcmb.s16.qacc   q0, t3, 1
        esp.zero.qacc
        esp.vsmulas.s16.qacc q2, q7, 1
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
    esp.vld.128.xp       q1, s8, s10
    esp.vld.128.xp       q2, s9, s1
    p4_ln_load_qacc_s11
    esp.vsmulas.s16.qacc q0, q7, 0
    esp.srcmb.s16.qacc   q0, t3, 1
    esp.zero.qacc
    esp.vsmulas.s16.qacc q2, q7, 1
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
    srli s10, s10, 3                    // w_elem_step: 0 or 2
    srli s1,  s1,  3                    // b_elem_step: 0 or 2
    addi t2, sp, 16                     // tmp_x
    addi t5, sp, 32                     // tmp_w
    addi t6, sp, 48                     // tmp_b
    mv   t0, t1
.Ls16_p2_copy_in:
    lh   a6, 0(a1)
    sh   a6, 0(t2)
    lh   a6, 0(s8)
    sh   a6, 0(t5)
    lh   a6, 0(s9)
    sh   a6, 0(t6)
    addi a1, a1, 2
    add  s8, s8, s10
    add  s9, s9, s1
    addi t2, t2, 2
    addi t5, t5, 2
    addi t6, t6, 2
    addi t0, t0, -1
    bnez t0, .Ls16_p2_copy_in

    addi s8, sp, 16
    esp.vld.128.ip       q0, s8, 16
    esp.vld.128.ip       q1, s8, 16
    esp.vld.128.ip       q2, s8, -32
    p4_ln_load_qacc_s11
    esp.vsmulas.s16.qacc q0, q7, 0
    esp.srcmb.s16.qacc   q0, t3, 1
    esp.zero.qacc
    esp.vsmulas.s16.qacc q2, q7, 1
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

.Ls16_p2_extreme_bias:
    p4_ln_pass2_scalar_extreme 1, .Ls16_next_row

.Ls16_next_row:
    addi a5, a5, -1
    bnez a5, .Ls16_row_loop

    lw   s0,  80(sp)
    lw   s1,  84(sp)
    lw   s8,  88(sp)
    lw   s9,  92(sp)
    lw   s10, 96(sp)
    lw   s11, 100(sp)
    addi sp, sp, 112
.Ls16_ret:
    ret
    .size dl_esp32p4_s16_layernorm, .-dl_esp32p4_s16_layernorm


/* ==========================================================================
 * 2. dl_esp32p4_s8_layernorm
 * a0 = args (LayerNormTaskArgs *)
 * ========================================================================== */
    .section .text.dl_esp32p4_s8_layernorm, "ax", @progbits
    .balign 4
    .global dl_esp32p4_s8_layernorm
    .type   dl_esp32p4_s8_layernorm, @function
dl_esp32p4_s8_layernorm:
    mv   a4, a0                         // a4 = args
    lw   a5, 20(a4)                     // a5 = outer_num
    blez a5, .Ls8_ret
    lw   a0, 0(a4)                      // a0 = output
    lw   a1, 4(a4)                      // a1 = input
    lw   a2, 8(a4)                      // a2 = scale
    lw   a3, 12(a4)                     // a3 = bias
    addi sp, sp, -112
    sw   s0,  80(sp)
    sw   s1,  84(sp)
    sw   s8,  88(sp)
    sw   s9,  92(sp)
    sw   s10, 96(sp)
    sw   s11, 100(sp)
    mv   s11, sp                        // s11 = sp (16B aligned for esp.ld.qacc)

    // 16B all-1s buffer at 64..79(sp) for null scale / null bias SIMD loads.
    li   t0, 0x01010101
    sw   t0, 64(sp)
    sw   t0, 68(sp)
    sw   t0, 72(sp)
    sw   t0, 76(sp)
    li   t0, 16
    bnez a2, 1f
    li   t0, 0
1:
    sw   t0, 104(sp)                    // w_step = scale ? 16 : 0
    lw   t1, 44(a4)                     // e_b_minus_y
    li   t2, -512
    li   t0, 16
    beqz a3, 2f
    bgt  t1, t2, 3f
2:
    li   t0, 0
3:
    sw   t0, 108(sp)                    // b_step = has_bias ? 16 : 0

    esp.movx.r.cfg t6
    li   t1, 0xffffff0f
    and  t6, t6, t1
    ori  t6, t6, 0x60
    esp.movx.w.cfg t6

    flw  ft8,  24(a4)                   // inv_n
    flw  ft9,  28(a4)                   // inv_n2_is2
    flw  ft10, 32(a4)                   // epsilon
    flw  ft11, 36(a4)                   // scale_x
    lui  t0, 0x4f800
    fmv.w.x ft7, t0                     // 2^32
    lw   s0, 16(a4)                     // s0 = n (inner_dim)

.Ls8_row_loop:
    // ---------------- Pass 1: Compute sum_val (s1) and sumsq_val (s8) ----------------
    srli t0, s0, 4                      // t0 = n / 16
    li   s1, 0
    li   s8, 0
    li   s9, 0
    mv   t6, a1                         // t6 = x_row scan ptr (4-bit PIE reg!)
    beqz t0, .Ls8_p1_tail

    esp.zero.q q0
    esp.vcmp.eq.s8 q6, q0, q0
    esp.vsub.s8 q6, q0, q6              // q6 = all 1s (int8)

    andi t1, a1, 15
    bnez t1, .Ls8_p1_unaligned

    li   t1, 256
    bgt  s0, t1, .Ls8_p1_sum_al_mm
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t0, t1, .Ls8_p1_sum_al_chk, .Ls8_p1_sum_al
        esp.vld.128.ip     q0, t6, 16
.Ls8_p1_sum_al: esp.vmulas.s8.xacc q0, q6
    esp32p4_hwlp_end t1, .Ls8_p1_sum_al_chk
    esp.srs.s.xacc s1, s9
    j    .Ls8_p1_sq_al_start
.Ls8_p1_sum_al_mm:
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
    esp.zero.xacc
    esp32p4_hwlp_begin_ro 0, t0, t1, .Ls8_p1_sum_al_mm_chk, .Ls8_p1_sum_al_mm_end
        esp.vld.128.ip     q0, t6, 16
        esp.vmin.s8        q4, q4, q0
        esp.vmax.s8        q5, q5, q0
.Ls8_p1_sum_al_mm_end: esp.vmulas.s8.xacc q0, q6
    esp32p4_hwlp_end t1, .Ls8_p1_sum_al_mm_chk
    esp.srs.s.xacc s1, s9
    esp.min.s8.a q4, t3
    esp.max.s8.a q5, t4
    slli a6, t3, 24
    srai a6, a6, 24
    slli a7, t4, 24
    srai a7, a7, 24

.Ls8_p1_sq_al_start:
    mv   t6, a1
    esp.zero.xacc
    esp32p4_hwlp_begin 0, t0, .Ls8_p1_sq_al_chk, .Ls8_p1_sq_al
        esp.vld.128.ip     q0, t6, 16
.Ls8_p1_sq_al: esp.vmulas.s8.xacc q0, q0
    esp32p4_hwlp_end t0, .Ls8_p1_sq_al_chk
    esp.srs.s.xacc s8, s9
    j    .Ls8_p1_tail

.Ls8_p1_unaligned:
    li   t1, 256
    bgt  s0, t1, .Ls8_p1_sum_un_mm
    esp.zero.xacc
    esp.ld.128.usar.ip q1, t6, 16
    esp32p4_hwlp_begin_ro 0, t0, t1, .Ls8_p1_sum_un_chk, .Ls8_p1_sum_un
        esp.ld.128.usar.ip q2, t6, 16
        esp.src.q.qup      q0, q1, q2
.Ls8_p1_sum_un: esp.vmulas.s8.xacc q0, q6
    esp32p4_hwlp_end t1, .Ls8_p1_sum_un_chk
    esp.srs.s.xacc s1, s9
    j    .Ls8_p1_sq_un_start
.Ls8_p1_sum_un_mm:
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
    esp.zero.xacc
    esp.ld.128.usar.ip q1, t6, 16
    esp32p4_hwlp_begin_ro 0, t0, t1, .Ls8_p1_sum_un_mm_chk, .Ls8_p1_sum_un_mm_end
        esp.ld.128.usar.ip q2, t6, 16
        esp.src.q.qup      q0, q1, q2
        esp.vmin.s8        q4, q4, q0
        esp.vmax.s8        q5, q5, q0
.Ls8_p1_sum_un_mm_end: esp.vmulas.s8.xacc q0, q6
    esp32p4_hwlp_end t1, .Ls8_p1_sum_un_mm_chk
    esp.srs.s.xacc s1, s9
    esp.min.s8.a q4, t3
    esp.max.s8.a q5, t4
    slli a6, t3, 24
    srai a6, a6, 24
    slli a7, t4, 24
    srai a7, a7, 24

.Ls8_p1_sq_un_start:
    mv   t6, a1
    esp.zero.xacc
    esp.ld.128.usar.ip q1, t6, 16
    esp32p4_hwlp_begin 0, t0, .Ls8_p1_sq_un_chk, .Ls8_p1_sq_un
        esp.ld.128.usar.ip q2, t6, 16
        esp.src.q.qup      q0, q1, q2
.Ls8_p1_sq_un: esp.vmulas.s8.xacc q0, q0
    esp32p4_hwlp_end t0, .Ls8_p1_sq_un_chk
    esp.srs.s.xacc s8, s9
    addi t6, t6, -16

.Ls8_p1_tail:
    andi t1, s0, 15
    beqz t1, .Ls8_header
    li   t2, 256
    bgt  s0, t2, .Ls8_p1_tail_mm
.Ls8_p1_tail_lp:
    lb   t3, 0(t6)
    add  s1, s1, t3
    mul  t4, t3, t3
    add  s8, s8, t4
    addi t6, t6, 1
    addi t1, t1, -1
    bnez t1, .Ls8_p1_tail_lp
    j    .Ls8_header
.Ls8_p1_tail_mm:
    lb   t3, 0(t6)
    bge  t3, a6, 1f
    mv   a6, t3
1:
    ble  t3, a7, 2f
    mv   a7, t3
2:
    add  s1, s1, t3
    mul  t4, t3, t3
    add  s8, s8, t4
    addi t6, t6, 1
    addi t1, t1, -1
    bnez t1, .Ls8_p1_tail_mm

.Ls8_header:
    // ---------------- Row Header: Compute m_row, c_mean, s1, s2, b_mul ----------------
    p4_ln_compute_row_header 9, .Ls8_p2_extreme_bias

    // ---------------- Pass 2: Two-stage QACC Affine Transform ----------------
    srli t0, s0, 4                      // t0 = n / 16
    lw   s10, 104(sp)                   // s10 = w_step (0 or 16)
    lw   s1,  108(sp)                   // s1  = b_step (0 or 16)
    mv   s8, a2                         // s8 = w_ptr
    bnez s10, 1f
    addi s8, sp, 64                     // ones_buf
1:
    mv   s9, a3                         // s9 = b_ptr
    bnez s1, 2f
    addi s9, sp, 64                     // safe 16B readable slot (b_mul == 0)
2:
    beqz t0, .Ls8_p2_tail

    or   t1, a0, a1
    andi t1, t1, 15
    bnez t1, .Ls8_p2_unaligned

    esp32p4_hwlp_begin 0, t0, .Ls8_p2_al_chk, .Ls8_p2_al_end
        esp.vldext.s8.ip     q0, q1, a1, 16
        esp.vldext.s8.xp     q2, q3, s8, s10
        esp.vldext.s8.xp     q4, q5, s9, s1
        p4_ln_load_qacc_s11
        esp.vsmulas.s16.qacc q0, q7, 0
        esp.srcmb.s16.qacc   q0, t3, 1
        p4_ln_load_qacc_s11
        esp.vsmulas.s16.qacc q1, q7, 0
        esp.srcmb.s16.qacc   q1, t3, 1
        esp.zero.qacc
        esp.vsmulas.s16.qacc q4, q7, 1
        esp.vmulas.s16.qacc  q0, q2
        esp.srcmb.s8.qacc    q0, t4, 1
        esp.zero.qacc
        esp.vsmulas.s16.qacc q5, q7, 1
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
    esp.vldext.s8.xp     q2, q3, s8, s10
    esp.vldext.s8.xp     q4, q5, s9, s1
    p4_ln_load_qacc_s11
    esp.vsmulas.s16.qacc q0, q7, 0
    esp.srcmb.s16.qacc   q0, t3, 1
    p4_ln_load_qacc_s11
    esp.vsmulas.s16.qacc q1, q7, 0
    esp.srcmb.s16.qacc   q1, t3, 1
    esp.zero.qacc
    esp.vsmulas.s16.qacc q4, q7, 1
    esp.vmulas.s16.qacc  q0, q2
    esp.srcmb.s8.qacc    q0, t4, 1
    esp.zero.qacc
    esp.vsmulas.s16.qacc q5, q7, 1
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
    srli s10, s10, 4                    // w_elem_step: 0 or 1
    srli s1,  s1,  4                    // b_elem_step: 0 or 1
    addi t2, sp, 16                     // tmp_x
    addi t5, sp, 32                     // tmp_w
    addi t6, sp, 48                     // tmp_b
    mv   t0, t1
.Ls8_p2_copy_in:
    lb   a6, 0(a1)
    sb   a6, 0(t2)
    lb   a6, 0(s8)
    sb   a6, 0(t5)
    lb   a6, 0(s9)
    sb   a6, 0(t6)
    addi a1, a1, 1
    add  s8, s8, s10
    add  s9, s9, s1
    addi t2, t2, 1
    addi t5, t5, 1
    addi t6, t6, 1
    addi t0, t0, -1
    bnez t0, .Ls8_p2_copy_in

    addi s8, sp, 16
    esp.vldext.s8.ip     q0, q1, s8, 16
    esp.vldext.s8.ip     q2, q3, s8, 16
    esp.vldext.s8.ip     q4, q5, s8, -32
    p4_ln_load_qacc_s11
    esp.vsmulas.s16.qacc q0, q7, 0
    esp.srcmb.s16.qacc   q0, t3, 1
    p4_ln_load_qacc_s11
    esp.vsmulas.s16.qacc q1, q7, 0
    esp.srcmb.s16.qacc   q1, t3, 1
    esp.zero.qacc
    esp.vsmulas.s16.qacc q4, q7, 1
    esp.vmulas.s16.qacc  q0, q2
    esp.srcmb.s8.qacc    q0, t4, 1
    esp.zero.qacc
    esp.vsmulas.s16.qacc q5, q7, 1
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

.Ls8_p2_extreme_bias:
    p4_ln_pass2_scalar_extreme 0, .Ls8_next_row

.Ls8_next_row:
    addi a5, a5, -1
    bnez a5, .Ls8_row_loop

    lw   s0,  80(sp)
    lw   s1,  84(sp)
    lw   s8,  88(sp)
    lw   s9,  92(sp)
    lw   s10, 96(sp)
    lw   s11, 100(sp)
    addi sp, sp, 112
.Ls8_ret:
    ret
    .size dl_esp32p4_s8_layernorm, .-dl_esp32p4_s8_layernorm

    .option pop
