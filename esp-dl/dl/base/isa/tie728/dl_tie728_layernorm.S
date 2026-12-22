/*
 * All-in-Assembly PIE V1 (TIE728) SIMD LayerNormalization kernels for ESP32-S3.
 *
 * Fuses inside a single assembly call across all outer_num rows:
 *   1. Pass 1: SIMD ACCX reduction for row sum and sum-of-squares (with 64-bit watermark & tail).
 *   2. Row Header: Hardware FPU sqrt/div + bit-manipulation dynamic fixed-point decomposition (Scheme B).
 *   3. Pass 2: Two-stage QACC SIMD affine transformation (with aligned, unaligned, and tail handling).
 */

#include "dl_tie728_common.inc"

/* Cold-path per-row int64 scalar Pass 2 when Stage-1 u exceeds int16, s2 < 0,
 * s8 s2 < 8, or bias exists with delta_b outside [0, 14].
 * Computes unclamped int32 u = round_shift(p, s1) and exact int64 acc = u * w.
 * Inputs:
 *   a2=y, a3=x, a4=w_step, a5=b_step, a6=args, a7=outer_num, a8=delta_b
 *   80(sp)=s1, 84(sp)=s2, 88(sp)=m_row, 92(sp)=c_mean
 */
.macro s3_ln_pass2_scalar_extreme is_s16, next_row_label
    s32i   a8, sp, 96                   // 96(sp)  = delta_b
    l32i   a9, sp, 160                  // w_base
    s32i   a9, sp, 100                  // 100(sp) = w_ptr
    l32i   a9, sp, 164                  // b_base
    s32i   a9, sp, 104                  // 104(sp) = b_ptr
    l32i   a8, a6, 16                   // n (inner_dim)
    s32i   a8, sp, 108                  // 108(sp) = remaining elements
.Ls3_ext_lp\@:
.if \is_s16
    l16si  a8, a3, 0
    addi   a3, a3, 2
.else
    l8ui   a8, a3, 0
    sext   a8, a8, 7
    addi   a3, a3, 1
.endif
    l32i   a9, sp, 88                   // m_row
    mull   a10, a8, a9
    mulsh  a11, a8, a9                  // a11:a10 = x * m_row
    l32i   a8, sp, 92                   // c_mean
    srai   a9, a8, 31                   // c_mean_hi
    add.n  a10, a10, a8
    saltu  a8, a10, a8
    add.n  a11, a11, a9
    add.n  a11, a11, a8                 // a11:a10 = p = x * m_row + c_mean
    l32i   a12, sp, 80                  // s1
    s3_round_shift64_hu a10, a11, a12, a8, a9  // a10 = unclamped int32 u (|p| < 2^31)

    movi.n a8, 1
    beqz   a4, .Ls3_ext_w_done\@
    l32i   a12, sp, 100                 // w_ptr
.if \is_s16
    l16si  a8, a12, 0
    addi   a12, a12, 2
.else
    l8ui   a8, a12, 0
    sext   a8, a8, 7
    addi   a12, a12, 1
.endif
    s32i   a12, sp, 100
.Ls3_ext_w_done\@:
    mull   a9, a10, a8
    mulsh  a10, a10, a8                 // a10:a9 = acc = int64(u) * int64(w)

    l32i   a12, sp, 84                  // s2
    bgez   a12, .Ls3_ext_lshift_done\@
    neg    a12, a12                     // L = -s2 in [1, 31]
    s3_lshift64_sat61 a9, a10, a12, a8, a11
.Ls3_ext_lshift_done\@:

    l32i   a12, sp, 96                  // delta_b
    movi   a13, -512
    bge    a13, a12, .Ls3_ext_bias_done\@ // no bias (sentinel <= -512)

    l32i   a13, sp, 104                 // b_ptr
.if \is_s16
    l16si  a11, a13, 0
    addi   a13, a13, 2
.else
    l8ui   a11, a13, 0
    sext   a11, a11, 7
    addi   a13, a13, 1
.endif
    s32i   a13, sp, 104

    bltz   a12, .Ls3_ext_neg_db\@

    // delta_b >= 0: shift left by k = min(delta_b, 47) without int64 overflow
    beqz   a12, 1f                      // k == 0: avoid ssr(32) wrapping to 0
    movi   a13, 47
    min    a12, a12, a13
    bgei   a12, 32, 2f
    movi   a13, 32
    sub    a13, a13, a12                // 32 - k (in [1, 31])
    ssr    a13
    sra    a13, a11                     // b_hi = b >>a (32 - k)
    ssl    a12
    sll    a11, a11                     // b_lo = b << k
    j      3f
1:
    srai   a13, a11, 31                 // k == 0: b_hi = sign(b), b_lo = b
    j      3f
2:
    addi   a12, a12, -32                // k - 32
    ssl    a12
    sll    a13, a11                     // b_hi = b << (k - 32)
    movi.n a11, 0                       // b_lo = 0
3:
    add.n  a9, a9, a11
    saltu  a11, a9, a11
    add.n  a10, a10, a13
    add.n  a10, a10, a11
    j      .Ls3_ext_bias_done\@

.Ls3_ext_neg_db\@:
    // delta_b < 0: 32-bit HALF_UP right shift by r = -delta_b (r >= 16 -> 0 for int8/int16)
    neg    a13, a12
    bgei   a13, 16, .Ls3_ext_bias_done\@
    addi   a14, a13, -1
    ssl    a14
    movi.n a14, 1
    sll    a14, a14                     // half = 1 << (r - 1)
    add.n  a11, a11, a14                // b + half (overflow-free for int8/int16)
    ssr    a13
    sra    a11, a11                     // b_term = (b + half) >>a r
    srai   a12, a11, 31                 // b_term_hi
    add.n  a9, a9, a11
    saltu  a11, a9, a11
    add.n  a10, a10, a12
    add.n  a10, a10, a11

.Ls3_ext_bias_done\@:
    l32i   a12, sp, 84                  // s2
    s3_round_shift64_hu a9, a10, a12, a8, a11
.if \is_s16
    s3_sat64 a9, a10, -32768, 32767, a8, a11
    s16i   a9, a2, 0
    addi   a2, a2, 2
.else
    s3_sat64 a9, a10, -128, 127, a8, a11
    s8i    a9, a2, 0
    addi   a2, a2, 1
.endif
    l32i   a8, sp, 108
    addi   a8, a8, -1
    s32i   a8, sp, 108
    bnez   a8, .Ls3_ext_lp\@
    j      \next_row_label
.endm

/* Compute per-row Scheme-B dynamic fixed-point parameters.
 * Inputs:
 *   a6  = cfg
 *   a13 = sum_val (int32)
 *   a14 = sumsq_lo (uint32)
 *   a15 = sumsq_hi (uint32)
 * Outputs:
 *   80(sp) = s1 (Stage-1 shift)
 *   84(sp) = s2 (Stage-2 shift)
 *   88(sp) = m_row (int32)
 *   92(sp) = c_mean (int32)
 *   q7     = packed [m_row (int16), b_mul (int16), ...]
 *   0..19(sp)  = packed qacc_init1
 *   32..51(sp) = packed qacc_init2
 *   Branches to fallback_label if (is_s8 && s2 < 8) or (has_bias && delta_b not in [0, 14]).
 *   On fallback, a8 = delta_b (or e_b_minus_y <= -512 sentinel when no bias).
 */
.macro s3_ln_compute_row_header k_bits_plus1, is_s8, fallback_label
    l32i     a8,  a6, 16                // a8 = n (inner_dim)
    lsi      f1,  a6, 24                // inv_n
    float.s  f11, a13, 0
    mul.s    f11, f11, f1               // f11 = mean_q = float(sum_val) * inv_n

    mull     a9,  a14, a8
    muluh    a10, a14, a8
    mull     a11, a15, a8
    add.n    a10, a10, a11              // a10:a9 = (int64_t)n * sumsq_val
    mull     a11, a13, a13
    mulsh    a12, a13, a13              // a12:a11 = (int64_t)sum_val * sum_val
    saltu    a8,  a9,  a11
    sub      a9,  a9,  a11
    sub      a10, a10, a12
    sub      a10, a10, a8               // a10:a9 = var_num
    bgez     a10, 1f
    movi.n   a9,  0
    movi.n   a10, 0
1:
    ufloat.s f1,  a9, 0
    beqz     a10, 2f
    movi     a8,  0x4f800000            // 2^32
    wfr      f2,  a8
    ufloat.s f3,  a10, 0
    mul.s    f3,  f3, f2
    add.s    f1,  f1, f3
2:
    lsi      f2,  a6, 28                // inv_n2_is2
    lsi      f3,  a6, 32                // epsilon
    mul.s    f1,  f1, f2
    add.s    f1,  f1, f3                // f1 = var_eps
    tie728_fpu_sqrt_f1_to_f0                // f0 = sqrtf(var_eps)
    mov.s    f2,  f0
    lsi      f1,  a6, 36                // scale_x
    tie728_fpu_div_f1_f2_to_f0              // f0 = g_std = scale_x / sqrtf(var_eps)

    rfr      a8,  f0
    extui    a9,  a8, 23, 8
    addi     a9,  a9, -126              // a9 = e_std
    extui    a10, a8, 8, 15
    movi     a8,  0x8000
    or       a10, a10, a8
    addi.n   a10, a10, 1
    srli     a10, a10, 1                // a10 = m_row
    bne      a10, a8, 3f
    movi     a10, 0x4000
    addi.n   a9,  a9, 1
3:
    movi.n   a8,  4
    sub      a8,  a8, a9                // 4 - e_std
    movi.n   a11, 0
    movi.n   a12, \k_bits_plus1
    max      a8,  a8, a11
    min      a8,  a8, a12               // a8 = s1_min
    s32i     a8,  sp, 60                // 60(sp) = s1_min (for Tier-1 check)

    l32i     a11, a6, 40                // s_total_base
    sub      a9,  a11, a9               // a9 = s_total
    bltz     a9,  10f
    l32i     a12, a6, 48                // s2_max
    sub      a11, a9, a12               // s_total - s2_max
    max      a11, a11, a8               // s1 = max(s1_min, s_total - s2_max)
    movi.n   a13, 0
    movi.n   a14, 31
    max      a11, a11, a13
    min      a11, a11, a14              // s1 = clamp(s1, 0, 31)
    sub      a12, a9, a11               // s_total - s1
    max      a12, a12, a13
    min      a12, a12, a14              // a12 = s2 = clamp(s_total - s1, 0, 31)
    sub      a11, a9, a12               // s_total - s2
    max      a11, a11, a13
    min      a11, a11, a14              // a11 = s1 = clamp(s_total - s2, 0, 31)
    j        11f
10:
    movi.n   a11, 0                     // s1 = 0
    movi     a13, -31
    max      a12, a9, a13               // a12 = s2 = max(s_total, -31) in [-31, -1]
11:
    s32i     a11, sp, 80                // 80(sp) = s1
    s32i     a12, sp, 84                // 84(sp) = s2

    // c_mean = floor(-mean_q * float(m_row) + 0.5f)
    float.s  f1,  a10, 0
    mul.s    f1,  f11, f1
    neg.s    f1,  f1
    movi     a8,  0x3f000000            // 0.5f
    wfr      f2,  a8
    add.s    f1,  f1, f2
    floor.s  a8,  f1, 0                 // a8 = c_mean
    s32i     a8,  sp, 92                // 92(sp) = c_mean (for cold path / qacc_init1)
    s32i     a10, sp, 88                // 88(sp) = m_row (saved across cold path)

    l32i     a12, sp, 84                // s2
    bgez     a12, 12f
    l32i     a8,  a6, 44                // s2 < 0: delta_b = e_b_minus_y (or <= -512 sentinel)
    j        \fallback_label
12:
    l32i     a8,  a6, 44                // e_b_minus_y
    movi.n   a9,  0                     // b_mul = 0
    movi     a13, -512
    bge      a13, a8, 8f                // no bias: keep a8 <= -512 sentinel
    add.n    a8,  a12, a8               // delta_b = s2 + e_b_minus_y
    movi     a13, -(\k_bits_plus1 - 1)  // -8 (s8) / -16 (s16): shift_and_round(b, -delta_b) == 0
    bge      a13, a8, 9f                // negligible bias rounds to 0 -> treat as no bias
.if \is_s8
    blti     a12, 8, 7f                 // s2 < 8 cannot use (s2 - 8) high-byte trick
.endif
    bltz     a8,  7f
    movi.n   a13, 14
    blt      a13, a8, 7f
    ssl      a8
    movi.n   a9,  1
    sll      a9,  a9                    // b_mul = 1 << delta_b
    j        13f
9:
    movi     a8, -1024                  // no-bias sentinel if s2 < 8 or Stage-1 check routes to fallback
8:
.if \is_s8
    blti     a12, 8, 7f                 // s2 < 8 & no-bias -> fallback (a8 <= -512)
.endif
13:
    // Exact two-tier Stage-1 int16 range check (B-02): preserves a8=delta_b, a9=b_mul, a10=m_row, a11=s1
    l32i     a13, a6, 16                // a13 = n
    movi     a14, 256
    blt      a14, a13, 14f              // n > 256 -> Tier 2
    l32i     a14, sp, 60                // s1_min
    blt      a11, a14, 7f               // n <= 256: impossible unless s1 < s1_min
    j        6f
14:
    bgei     a11, 16, 6f                // s1 >= 16: |p| < 2^31 guarantees |u| <= 32767
    l32i     a13, sp, 56                // max_x
    l32i     a14, sp, 92                // c_mean
    mull     a13, a13, a10              // max_x * m_row
    add.n    a13, a13, a14              // p_max = max_x * m_row + c_mean
    movi     a15, 32767
    ssl      a11
    sll      a15, a15                   // 32767 << s1
    beqz     a11, 15f
    addi.n   a12, a11, -1
    ssl      a12
    movi.n   a12, 1
    sll      a12, a12                   // a12 = half = 1 << (s1 - 1)
    addi.n   a14, a12, -1               // half - 1
    add.n    a15, a15, a14              // a15 = hi_thresh
    blt      a15, a13, 7f               // p_max > hi_thresh
    l32i     a13, sp, 52                // min_x
    l32i     a14, sp, 92                // c_mean
    mull     a13, a13, a10              // min_x * m_row
    add.n    a13, a13, a14              // p_min = min_x * m_row + c_mean
    movi     a15, -32768
    ssl      a11
    sll      a15, a15                   // -32768 << s1
    sub      a15, a15, a12              // a15 = lo_thresh
    blt      a13, a15, 7f               // p_min < lo_thresh
    j        6f
15:
    blt      a15, a13, 7f               // s1 == 0: p_max > 32767
    l32i     a13, sp, 52                // min_x
    mull     a13, a13, a10
    add.n    a13, a13, a14              // p_min = min_x * m_row + c_mean (a14 = c_mean)
    movi     a15, -32768
    blt      a13, a15, 7f               // s1 == 0: p_min < -32768
    j        6f
7:
    j        \fallback_label
6:
    slli     a9,  a9, 16
    extui    a10, a10, 0, 16
    or       a10, a10, a9               // (b_mul << 16) | m_row
    ee.movi.32.q q7, a10, 0

    // Pack qacc_init1 = sext64(c_mean) + (s1 > 0 ? (1ULL << (s1 - 1)) : 0)
    l32i     a8,  sp, 92                // c_mean
    l32i     a11, sp, 80                // s1
    srai     a9,  a8, 31
    beqz     a11, 4f
    addi.n   a13, a11, -1
    ssl      a13
    movi.n   a13, 1
    sll      a13, a13                   // 1u << (s1 - 1)
    add.n    a8,  a8, a13
    saltu    a13, a8, a13
    add.n    a9,  a9, a13
4:
    tie728_pack_qacc_const 0

    // Pack qacc_init2 = (s2 > 0 ? (1ULL << (s2 - 1)) : 0)
    l32i     a12, sp, 84                // s2
    movi.n   a8,  0
    movi.n   a9,  0
    beqz     a12, 5f
    addi.n   a13, a12, -1
    ssl      a13
    movi.n   a8,  1
    sll      a8,  a8
5:
    tie728_pack_qacc_const 32
.endm


/* ==========================================================================
 * 1. dl_tie728_s16_layernorm
 * a2 = args (LayerNormTaskArgs *)
 * ========================================================================== */
    .section .text.dl_tie728_s16_layernorm, "ax", @progbits
    .balign 4
    .global dl_tie728_s16_layernorm
    .type   dl_tie728_s16_layernorm, @function
dl_tie728_s16_layernorm:
    entry sp, 192
    mov.n a6, a2                        // a6 = args
    l32i  a7, a6, 20                    // a7 = outer_num
    bgei  a7, 1, 1f
    retw
1:
    l32i  a2, a6, 0                     // a2 = output
    l32i  a3, a6, 4                     // a3 = input

    // 16B all-1s buffer at 144..159(sp) for null scale / null bias SIMD loads.
    movi   a8, 0x00010001
    s32i   a8, sp, 144
    s32i   a8, sp, 148
    s32i   a8, sp, 152
    s32i   a8, sp, 156
    l32i   a8, a6, 8                    // scale
    movi.n a4, 16                       // a4 = w_step
    bnez   a8, 2f
    addi   a8, sp, 144                  // ones_buf
    movi.n a4, 0
2:
    s32i   a8, sp, 160                  // 160(sp) = w_base
    l32i   a8, a6, 12                   // bias
    l32i   a9, a6, 44                   // e_b_minus_y
    movi   a10, -512
    movi.n a5, 16                       // a5 = b_step
    beqz   a8, 3f
    blt    a10, a9, 4f
3:
    addi   a8, sp, 144                  // safe 16B readable slot (b_mul == 0)
    movi.n a5, 0
4:
    s32i   a8, sp, 164                  // 164(sp) = b_base

.Ls16_row_loop:
    // ---------------- Pass 1: Compute sum_val (a13) and sumsq_val (a15:a14) ----------------
    l32i   a8,  a6, 16                  // a8 = n (inner_dim)
    srai   a9,  a8, 3                   // a9 = n / 8
    movi.n a13, 0                       // sum_val
    movi.n a14, 0                       // sumsq_lo
    movi.n a15, 0                       // sumsq_hi
    mov.n  a10, a3                      // a10 = x_row scan ptr
    beqz   a9,  .Ls16_p1_tail

    ee.zero.q q0
    ee.vcmp.eq.s16 q6, q0, q0
    ee.vsubs.s16 q6, q0, q6             // q6 = all 1s (int16)

    extui  a11, a3, 0, 4
    bnez   a11, .Ls16_p1_unaligned

    // Aligned Pass 1: sum (+ min/max when n > 256)
    movi   a11, 256
    blt    a11, a8, .Ls16_p1_sum_al_mm
    ee.zero.accx
    loopgtz a9, .Ls16_p1_sum_al
        ee.vld.128.ip      q0, a10, 16
        ee.vmulas.s16.accx q0, q6
.Ls16_p1_sum_al:
    ee.srs.accx a13, a14, 0             // a14 is 0 -> a13 = sum_val
    j      .Ls16_p1_sq_al_start
.Ls16_p1_sum_al_mm:
    tie728_init_minmax_s16
    ee.zero.accx
    loopgtz a9, .Ls16_p1_sum_al_mm_end
        ee.vld.128.ip      q0, a10, 16
        ee.vmin.s16        q4, q4, q0
        ee.vmax.s16        q5, q5, q0
        ee.vmulas.s16.accx q0, q6
.Ls16_p1_sum_al_mm_end:
    ee.srs.accx a13, a14, 0
    tie728_reduce_minmax_s16 52, 56

.Ls16_p1_sq_al_start:
    // Aligned Pass 1: sumsq (chunked by 63 blocks for 40-bit ACCX safety)
    mov.n  a10, a3
.Ls16_p1_sq_al_chunk:
    movi.n a11, 63
    blt    a9, a11, 1f
    j      2f
1:  mov.n  a11, a9
2:
    ee.zero.accx
    loopgtz a11, .Ls16_p1_sq_al
        ee.vld.128.ip      q0, a10, 16
        ee.vmulas.s16.accx q0, q0
.Ls16_p1_sq_al:
    rur.accx_0 a12
    rur.accx_1 a8
    extui  a8,  a8, 0, 8
    add.n  a14, a14, a12
    saltu  a12, a14, a12
    add.n  a15, a15, a8
    add.n  a15, a15, a12
    sub    a9,  a9, a11
    bnez   a9,  .Ls16_p1_sq_al_chunk
    j      .Ls16_p1_tail

.Ls16_p1_unaligned:
    movi   a11, 256
    blt    a11, a8, .Ls16_p1_sum_un_mm
    ee.zero.accx
    ee.ld.128.usar.ip q1, a10, 16
    loopgtz a9, .Ls16_p1_sum_un
        ee.ld.128.usar.ip  q2, a10, 16
        ee.src.q.qup       q0, q1, q2
        ee.vmulas.s16.accx q0, q6
.Ls16_p1_sum_un:
    ee.srs.accx a13, a14, 0
    j      .Ls16_p1_sq_un_start
.Ls16_p1_sum_un_mm:
    tie728_init_minmax_s16
    ee.zero.accx
    ee.ld.128.usar.ip q1, a10, 16
    loopgtz a9, .Ls16_p1_sum_un_mm_end
        ee.ld.128.usar.ip  q2, a10, 16
        ee.src.q.qup       q0, q1, q2
        ee.vmin.s16        q4, q4, q0
        ee.vmax.s16        q5, q5, q0
        ee.vmulas.s16.accx q0, q6
.Ls16_p1_sum_un_mm_end:
    ee.srs.accx a13, a14, 0
    tie728_reduce_minmax_s16 52, 56

.Ls16_p1_sq_un_start:
    mov.n  a10, a3
    ee.ld.128.usar.ip q1, a10, 16
    l32i   a8,  a6, 16
    srai   a9,  a8, 3
.Ls16_p1_sq_un_chunk:
    movi.n a11, 63
    blt    a9, a11, 1f
    j      2f
1:  mov.n  a11, a9
2:
    ee.zero.accx
    loopgtz a11, .Ls16_p1_sq_un
        ee.ld.128.usar.ip  q2, a10, 16
        ee.src.q.qup       q0, q1, q2
        ee.vmulas.s16.accx q0, q0
.Ls16_p1_sq_un:
    rur.accx_0 a12
    rur.accx_1 a8
    extui  a8,  a8, 0, 8
    add.n  a14, a14, a12
    saltu  a12, a14, a12
    add.n  a15, a15, a8
    add.n  a15, a15, a12
    sub    a9,  a9, a11
    bnez   a9,  .Ls16_p1_sq_un_chunk
    addi   a10, a10, -16

.Ls16_p1_tail:
    l32i   a8, a6, 16
    extui  a9, a8, 0, 3
    beqz   a9, .Ls16_header
    movi   a11, 256
    blt    a11, a8, .Ls16_p1_tail_mm
.Ls16_p1_tail_lp:
    l16si  a11, a10, 0
    add.n  a13, a13, a11
    mull   a12, a11, a11
    add.n  a14, a14, a12
    saltu  a12, a14, a12
    add.n  a15, a15, a12
    addi   a10, a10, 2
    addi   a9,  a9, -1
    bnez   a9,  .Ls16_p1_tail_lp
    j      .Ls16_header
.Ls16_p1_tail_mm:
    l32i   a8,  sp, 52                  // min_x
    l32i   a12, sp, 56                  // max_x
.Ls16_p1_tail_mm_lp:
    l16si  a11, a10, 0
    min    a8,  a8,  a11
    max    a12, a12, a11
    add.n  a13, a13, a11
    mull   a11, a11, a11
    add.n  a14, a14, a11
    saltu  a11, a14, a11
    add.n  a15, a15, a11
    addi   a10, a10, 2
    addi   a9,  a9, -1
    bnez   a9,  .Ls16_p1_tail_mm_lp
    s32i   a8,  sp, 52
    s32i   a12, sp, 56

.Ls16_header:
    // ---------------- Row Header: Compute m_row, c_mean, s1, s2, b_mul ----------------
    s3_ln_compute_row_header 17, 0, .Ls16_p2_extreme_bias

    // ---------------- Pass 2: Two-stage QACC Affine Transform ----------------
    l32i   a8,  sp, 80                  // a8 = s1
    l32i   a9,  sp, 84                  // a9 = s2
    l32i   a10, a6, 16                  // n
    srai   a11, a10, 3                  // a11 = n / 8
    l32i   a12, sp, 160                 // a12 = w_ptr
    l32i   a13, sp, 164                 // a13 = b_ptr
    beqz   a11, .Ls16_p2_tail

    or     a15, a2, a3
    extui  a15, a15, 0, 4
    bnez   a15, .Ls16_p2_unaligned

    loopgtz a11, .Ls16_p2_al_end
        ee.vld.128.ip       q0, a3, 16
        ee.vld.128.xp       q1, a12, a4
        ee.vld.128.xp       q2, a13, a5
        tie728_load_qacc     0
        ee.vsmulas.s16.qacc q0, q7, 0
        ee.srcmb.s16.qacc   q0, a8, 0
        tie728_load_qacc     32
        ee.vsmulas.s16.qacc q2, q7, 1
        ee.vmulas.s16.qacc  q0, q1
        ee.srcmb.s16.qacc   q3, a9, 0
        ee.vst.128.ip       q3, a2, 16
.Ls16_p2_al_end:
    j      .Ls16_p2_tail

.Ls16_p2_unaligned:
    mov.n  a10, a3
    ee.ld.128.usar.ip q6, a10, 16
    loopgtz a11, .Ls16_p2_un_end
        ee.ld.128.usar.ip   q5, a10, 16
        ee.src.q.qup        q0, q6, q5
        ee.vld.128.xp       q1, a12, a4
        ee.vld.128.xp       q2, a13, a5
        tie728_load_qacc     0
        ee.vsmulas.s16.qacc q0, q7, 0
        ee.srcmb.s16.qacc   q0, a8, 0
        tie728_load_qacc     32
        ee.vsmulas.s16.qacc q2, q7, 1
        ee.vmulas.s16.qacc  q0, q1
        ee.srcmb.s16.qacc   q3, a9, 0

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
.Ls16_p2_un_end:

.Ls16_p2_tail:
    l32i   a10, a6, 16
    extui  a11, a10, 0, 3
    beqz   a11, .Ls16_next_row
    srli   a4, a4, 3                    // w_elem_step: 0 or 2
    srli   a5, a5, 3                    // b_elem_step: 0 or 2
    addi   a10, sp, 96                  // tmp_x at 96(sp), tmp_w at 112(sp), tmp_b at 128(sp)
    mov.n  a15, a11
.Ls16_p2_copy_in:
    l16si  a14, a3, 0
    s16i   a14, a10, 0
    l16si  a14, a12, 0
    s16i   a14, a10, 16
    l16si  a14, a13, 0
    s16i   a14, a10, 32
    addi   a3,  a3, 2
    add.n  a12, a12, a4
    add.n  a13, a13, a5
    addi   a10, a10, 2
    addi   a15, a15, -1
    bnez   a15, .Ls16_p2_copy_in
    slli   a4, a4, 3                    // restore w_step: 0 or 16
    slli   a5, a5, 3                    // restore b_step: 0 or 16

    addi   a10, sp, 96
    ee.vld.128.ip       q0, a10, 16
    ee.vld.128.ip       q1, a10, 16
    ee.vld.128.ip       q2, a10, -32
    tie728_load_qacc     0
    ee.vsmulas.s16.qacc q0, q7, 0
    ee.srcmb.s16.qacc   q0, a8, 0
    tie728_load_qacc     32
    ee.vsmulas.s16.qacc q2, q7, 1
    ee.vmulas.s16.qacc  q0, q1
    ee.srcmb.s16.qacc   q3, a9, 0
    ee.vst.128.ip       q3, a10, 0

    mov.n  a15, a11
.Ls16_p2_copy_out:
    l16si  a14, a10, 0
    s16i   a14, a2, 0
    addi   a10, a10, 2
    addi   a2,  a2, 2
    addi   a15, a15, -1
    bnez   a15, .Ls16_p2_copy_out
    j      .Ls16_next_row

.Ls16_p2_extreme_bias:
    s3_ln_pass2_scalar_extreme 1, .Ls16_next_row

.Ls16_next_row:
    addi   a7, a7, -1
    bnez   a7, .Ls16_row_loop
.Ls16_ret:
    retw
    .size dl_tie728_s16_layernorm, .-dl_tie728_s16_layernorm


/* ==========================================================================
 * 2. dl_tie728_s8_layernorm
 * a2 = args (LayerNormTaskArgs *)
 * ========================================================================== */
    .section .text.dl_tie728_s8_layernorm, "ax", @progbits
    .balign 4
    .global dl_tie728_s8_layernorm
    .type   dl_tie728_s8_layernorm, @function
dl_tie728_s8_layernorm:
    entry sp, 192
    mov.n a6, a2                        // a6 = args
    l32i  a7, a6, 20                    // a7 = outer_num
    bgei  a7, 1, 1f
    retw
1:
    l32i  a2, a6, 0                     // a2 = output
    l32i  a3, a6, 4                     // a3 = input

    // 16B all-1s buffer at 144..159(sp) for null scale / null bias SIMD loads.
    movi   a8, 0x01010101
    s32i   a8, sp, 144
    s32i   a8, sp, 148
    s32i   a8, sp, 152
    s32i   a8, sp, 156
    l32i   a8, a6, 8                    // scale
    movi.n a4, 16                       // a4 = w_step
    bnez   a8, 2f
    addi   a8, sp, 144                  // ones_buf
    movi.n a4, 0
2:
    s32i   a8, sp, 160                  // 160(sp) = w_base
    l32i   a8, a6, 12                   // bias
    l32i   a9, a6, 44                   // e_b_minus_y
    movi   a10, -512
    movi.n a5, 16                       // a5 = b_step
    beqz   a8, 3f
    blt    a10, a9, 4f
3:
    addi   a8, sp, 144                  // safe 16B readable slot (b_mul == 0)
    movi.n a5, 0
4:
    s32i   a8, sp, 164                  // 164(sp) = b_base

.Ls8_row_loop:
    // ---------------- Pass 1: Compute sum_val (a13) and sumsq_val (a14) ----------------
    l32i   a8,  a6, 16                  // a8 = n (inner_dim)
    srai   a9,  a8, 4                   // a9 = n / 16
    movi.n a13, 0                       // sum_val
    movi.n a14, 0                       // sumsq_lo
    movi.n a15, 0                       // sumsq_hi = 0
    mov.n  a10, a3                      // a10 = x_row scan ptr
    beqz   a9,  .Ls8_p1_tail

    ee.zero.q q0
    ee.vcmp.eq.s8 q6, q0, q0
    ee.vsubs.s8 q6, q0, q6              // q6 = all 1s (int8)

    extui  a11, a3, 0, 4
    bnez   a11, .Ls8_p1_unaligned

    movi   a11, 256
    blt    a11, a8, .Ls8_p1_sum_al_mm
    ee.zero.accx
    loopgtz a9, .Ls8_p1_sum_al
        ee.vld.128.ip     q0, a10, 16
        ee.vmulas.s8.accx q0, q6
.Ls8_p1_sum_al:
    ee.srs.accx a13, a15, 0
    j      .Ls8_p1_sq_al_start
.Ls8_p1_sum_al_mm:
    tie728_init_minmax_s8
    ee.zero.accx
    loopgtz a9, .Ls8_p1_sum_al_mm_end
        ee.vld.128.ip     q0, a10, 16
        ee.vmin.s8        q4, q4, q0
        ee.vmax.s8        q5, q5, q0
        ee.vmulas.s8.accx q0, q6
.Ls8_p1_sum_al_mm_end:
    ee.srs.accx a13, a15, 0
    tie728_reduce_minmax_s8 52, 56

.Ls8_p1_sq_al_start:
    mov.n  a10, a3
    ee.zero.accx
    loopgtz a9, .Ls8_p1_sq_al
        ee.vld.128.ip     q0, a10, 16
        ee.vmulas.s8.accx q0, q0
.Ls8_p1_sq_al:
    ee.srs.accx a14, a15, 0
    j      .Ls8_p1_tail

.Ls8_p1_unaligned:
    movi   a11, 256
    blt    a11, a8, .Ls8_p1_sum_un_mm
    ee.zero.accx
    ee.ld.128.usar.ip q1, a10, 16
    loopgtz a9, .Ls8_p1_sum_un
        ee.ld.128.usar.ip q2, a10, 16
        ee.src.q.qup      q0, q1, q2
        ee.vmulas.s8.accx q0, q6
.Ls8_p1_sum_un:
    ee.srs.accx a13, a15, 0
    j      .Ls8_p1_sq_un_start
.Ls8_p1_sum_un_mm:
    tie728_init_minmax_s8
    ee.zero.accx
    ee.ld.128.usar.ip q1, a10, 16
    loopgtz a9, .Ls8_p1_sum_un_mm_end
        ee.ld.128.usar.ip q2, a10, 16
        ee.src.q.qup      q0, q1, q2
        ee.vmin.s8        q4, q4, q0
        ee.vmax.s8        q5, q5, q0
        ee.vmulas.s8.accx q0, q6
.Ls8_p1_sum_un_mm_end:
    ee.srs.accx a13, a15, 0
    tie728_reduce_minmax_s8 52, 56

.Ls8_p1_sq_un_start:
    mov.n  a10, a3
    ee.zero.accx
    ee.ld.128.usar.ip q1, a10, 16
    loopgtz a9, .Ls8_p1_sq_un
        ee.ld.128.usar.ip q2, a10, 16
        ee.src.q.qup      q0, q1, q2
        ee.vmulas.s8.accx q0, q0
.Ls8_p1_sq_un:
    ee.srs.accx a14, a15, 0
    addi   a10, a10, -16

.Ls8_p1_tail:
    l32i   a8, a6, 16
    extui  a9, a8, 0, 4
    beqz   a9, .Ls8_header
    movi   a11, 256
    blt    a11, a8, .Ls8_p1_tail_mm
.Ls8_p1_tail_lp:
    l8ui   a11, a10, 0
    sext   a11, a11, 7
    add.n  a13, a13, a11
    mull   a12, a11, a11
    add.n  a14, a14, a12
    addi   a10, a10, 1
    addi   a9,  a9, -1
    bnez   a9,  .Ls8_p1_tail_lp
    j      .Ls8_header
.Ls8_p1_tail_mm:
    l32i   a8,  sp, 52                  // min_x
    l32i   a12, sp, 56                  // max_x
.Ls8_p1_tail_mm_lp:
    l8ui   a11, a10, 0
    sext   a11, a11, 7
    min    a8,  a8,  a11
    max    a12, a12, a11
    add.n  a13, a13, a11
    mull   a11, a11, a11
    add.n  a14, a14, a11
    addi   a10, a10, 1
    addi   a9,  a9, -1
    bnez   a9,  .Ls8_p1_tail_mm_lp
    s32i   a8,  sp, 52
    s32i   a12, sp, 56

.Ls8_header:
    // ---------------- Row Header: Compute m_row, c_mean, s1, s2, b_mul ----------------
    s3_ln_compute_row_header 9, 1, .Ls8_p2_extreme_bias

    // ---------------- Pass 2: Two-stage QACC Affine Transform ----------------
    l32i   a8,  sp, 80                  // a8 = s1
    l32i   a9,  sp, 84                  // a9 = s2
    addi   a9,  a9, -8                  // s2 - 8 (high-byte int8 saturation trick!)
    l32i   a10, a6, 16                  // n
    srai   a11, a10, 4                  // a11 = n / 16
    l32i   a12, sp, 160                 // a12 = w_ptr
    l32i   a13, sp, 164                 // a13 = b_ptr
    ee.zero.q q6
    beqz   a11, .Ls8_p2_tail

    or     a15, a2, a3
    extui  a15, a15, 0, 4
    bnez   a15, .Ls8_p2_unaligned

    loopgtz a11, .Ls8_p2_al_end
        ee.vld.128.ip       q0, a3, 16
        ee.vcmp.lt.s8       q1, q0, q6
        ee.vzip.8           q0, q1
        ee.vld.128.xp       q2, a12, a4
        ee.vcmp.lt.s8       q3, q2, q6
        ee.vzip.8           q2, q3
        ee.vld.128.xp       q4, a13, a5
        ee.vcmp.lt.s8       q5, q4, q6
        ee.vzip.8           q4, q5
        tie728_load_qacc     0
        ee.vsmulas.s16.qacc q0, q7, 0
        ee.srcmb.s16.qacc   q0, a8, 0
        tie728_load_qacc     0
        ee.vsmulas.s16.qacc q1, q7, 0
        ee.srcmb.s16.qacc   q1, a8, 0
        tie728_load_qacc     32
        ee.vsmulas.s16.qacc q4, q7, 1
        ee.vmulas.s16.qacc  q0, q2
        ee.srcmb.s16.qacc   q0, a9, 0
        tie728_load_qacc     32
        ee.vsmulas.s16.qacc q5, q7, 1
        ee.vmulas.s16.qacc  q1, q3
        ee.srcmb.s16.qacc   q1, a9, 0
        ee.vunzip.8         q0, q1
        ee.vst.128.ip       q1, a2, 16
.Ls8_p2_al_end:
    j      .Ls8_p2_tail

.Ls8_p2_unaligned:
    mov.n  a10, a3
    ee.ld.128.usar.ip q5, a10, 16
    loopgtz a11, .Ls8_p2_un_end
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
        ee.vld.128.xp       q2, a12, a4
        ee.vcmp.lt.s8       q3, q2, q6
        ee.vzip.8           q2, q3
        ee.vld.128.xp       q4, a13, a5
        ee.vcmp.lt.s8       q6, q4, q6
        ee.vzip.8           q4, q6
        tie728_load_qacc     32
        ee.vsmulas.s16.qacc q4, q7, 1
        ee.vmulas.s16.qacc  q0, q2
        ee.srcmb.s16.qacc   q0, a9, 0
        tie728_load_qacc     32
        ee.vsmulas.s16.qacc q6, q7, 1
        ee.vmulas.s16.qacc  q1, q3
        ee.srcmb.s16.qacc   q1, a9, 0
        ee.vunzip.8         q0, q1
        ee.zero.q           q6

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
.Ls8_p2_un_end:

.Ls8_p2_tail:
    l32i   a10, a6, 16
    extui  a11, a10, 0, 4
    beqz   a11, .Ls8_next_row
    srli   a4, a4, 4                    // w_elem_step: 0 or 1
    srli   a5, a5, 4                    // b_elem_step: 0 or 1
    addi   a10, sp, 96                  // tmp_x at 96(sp), tmp_w at 112(sp), tmp_b at 128(sp)
    mov.n  a15, a11
.Ls8_p2_copy_in:
    l8ui   a14, a3, 0
    s8i    a14, a10, 0
    l8ui   a14, a12, 0
    s8i    a14, a10, 16
    l8ui   a14, a13, 0
    s8i    a14, a10, 32
    addi   a3,  a3, 1
    add.n  a12, a12, a4
    add.n  a13, a13, a5
    addi   a10, a10, 1
    addi   a15, a15, -1
    bnez   a15, .Ls8_p2_copy_in
    slli   a4, a4, 4                    // restore w_step: 0 or 16
    slli   a5, a5, 4                    // restore b_step: 0 or 16

    addi   a10, sp, 96
    ee.vld.128.ip       q0, a10, 16
    ee.vcmp.lt.s8       q1, q0, q6
    ee.vzip.8           q0, q1
    ee.vld.128.ip       q2, a10, 16
    ee.vcmp.lt.s8       q3, q2, q6
    ee.vzip.8           q2, q3
    ee.vld.128.ip       q4, a10, -32
    ee.vcmp.lt.s8       q5, q4, q6
    ee.vzip.8           q4, q5
    tie728_load_qacc     0
    ee.vsmulas.s16.qacc q0, q7, 0
    ee.srcmb.s16.qacc   q0, a8, 0
    tie728_load_qacc     0
    ee.vsmulas.s16.qacc q1, q7, 0
    ee.srcmb.s16.qacc   q1, a8, 0
    tie728_load_qacc     32
    ee.vsmulas.s16.qacc q4, q7, 1
    ee.vmulas.s16.qacc  q0, q2
    ee.srcmb.s16.qacc   q0, a9, 0
    tie728_load_qacc     32
    ee.vsmulas.s16.qacc q5, q7, 1
    ee.vmulas.s16.qacc  q1, q3
    ee.srcmb.s16.qacc   q1, a9, 0
    ee.vunzip.8         q0, q1
    ee.vst.128.ip       q1, a10, 0

    mov.n  a15, a11
.Ls8_p2_copy_out:
    l8ui   a14, a10, 0
    s8i    a14, a2, 0
    addi   a10, a10, 1
    addi   a2,  a2, 1
    addi   a15, a15, -1
    bnez   a15, .Ls8_p2_copy_out
    j      .Ls8_next_row

.Ls8_p2_extreme_bias:
    s3_ln_pass2_scalar_extreme 0, .Ls8_next_row

.Ls8_next_row:
    addi   a7, a7, -1
    bnez   a7, .Ls8_row_loop
.Ls8_ret:
    retw
    .size dl_tie728_s8_layernorm, .-dl_tie728_s8_layernorm
