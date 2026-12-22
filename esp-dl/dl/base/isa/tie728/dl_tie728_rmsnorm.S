/*
 * All-in-Assembly PIE V1 (TIE728) SIMD RMSNormalization kernels for ESP32-S3.
 *
 * Fuses inside a single assembly call across all outer_num rows:
 *   1. Pass 1: SIMD ACCX reduction for row sum-of-squares (with 64-bit watermark & tail).
 *   2. Row Header: Hardware FPU sqrt/div + bit-manipulation dynamic fixed-point decomposition (m_row, s1, s2).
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
 */

#include "dl_tie728_common.inc"

/* Pass 1 (s16): Compute 64-bit unsigned sum-of-squares for one row.
 * When track_minmax=1 and n > 255, also stores exact row min_x at 52(sp) and max_x at 56(sp).
 * Inputs:  a3 = x_row (preserved), a6 = args (preserved)
 * Outputs: a15:a14 = sumsq_val (uint64)
 * Clobbers: a8..a12, q0..q2, q4, q5
 */
.macro s3_rms_pass1_s16 track_minmax=0
    l32i   a8,  a6, 12                  // a8 = n (inner_dim)
    srai   a9,  a8, 3                   // a9 = n / 8
    movi.n a14, 0                       // sumsq_lo
    movi.n a15, 0                       // sumsq_hi
    mov.n  a10, a3                      // a10 = x_row scan ptr
    beqz   a9,  .Ls3_p1_s16_tail\@

.if \track_minmax
    movi   a11, 255
    blt    a11, a8, .Ls3_p1_s16_long\@
.endif

    extui  a11, a3, 0, 4
    bnez   a11, .Ls3_p1_s16_unaligned\@

    mov.n  a11, a9
.Ls3_p1_s16_sq_al_chunk\@:
    movi.n a12, 63
    min    a12, a11, a12
    ee.zero.accx
    loopgtz a12, .Ls3_p1_s16_sq_al\@
        ee.vld.128.ip      q0, a10, 16
        ee.vmulas.s16.accx q0, q0
.Ls3_p1_s16_sq_al\@:
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls3_p1_s16_sq_al_chunk\@
    j      .Ls3_p1_s16_tail\@

.Ls3_p1_s16_unaligned\@:
    ee.ld.128.usar.ip q1, a10, 16
    mov.n  a11, a9
.Ls3_p1_s16_sq_un_chunk\@:
    movi.n a12, 63
    min    a12, a11, a12
    ee.zero.accx
    loopgtz a12, .Ls3_p1_s16_sq_un\@
        ee.ld.128.usar.ip  q2, a10, 16
        ee.src.q.qup       q0, q1, q2
        ee.vmulas.s16.accx q0, q0
.Ls3_p1_s16_sq_un\@:
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls3_p1_s16_sq_un_chunk\@
    addi   a10, a10, -16
    j      .Ls3_p1_s16_tail\@

.if \track_minmax
.Ls3_p1_s16_long\@:
    tie728_init_minmax_s16

    extui  a11, a3, 0, 4
    bnez   a11, .Ls3_p1_s16_unaligned_long\@

    mov.n  a11, a9
.Ls3_p1_s16_sq_al_mm_chunk\@:
    movi.n a12, 63
    min    a12, a11, a12
    ee.zero.accx
    loopgtz a12, .Ls3_p1_s16_sq_al_mm\@
        ee.vld.128.ip      q0, a10, 16
        ee.vmin.s16        q4, q4, q0
        ee.vmax.s16        q5, q5, q0
        ee.vmulas.s16.accx q0, q0
.Ls3_p1_s16_sq_al_mm\@:
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls3_p1_s16_sq_al_mm_chunk\@
    j      .Ls3_p1_s16_reduce_mm\@

.Ls3_p1_s16_unaligned_long\@:
    ee.ld.128.usar.ip q1, a10, 16
    mov.n  a11, a9
.Ls3_p1_s16_sq_un_mm_chunk\@:
    movi.n a12, 63
    min    a12, a11, a12
    ee.zero.accx
    loopgtz a12, .Ls3_p1_s16_sq_un_mm\@
        ee.ld.128.usar.ip  q2, a10, 16
        ee.src.q.qup       q0, q1, q2
        ee.vmin.s16        q4, q4, q0
        ee.vmax.s16        q5, q5, q0
        ee.vmulas.s16.accx q0, q0
.Ls3_p1_s16_sq_un_mm\@:
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls3_p1_s16_sq_un_mm_chunk\@
    addi   a10, a10, -16

.Ls3_p1_s16_reduce_mm\@:
    tie728_reduce_minmax_s16 52, 56
.endif

.Ls3_p1_s16_tail\@:
    l32i   a8, a6, 12
    extui  a9, a8, 0, 3
    beqz   a9, .Ls3_p1_s16_done\@
.if \track_minmax
    movi   a11, 255
    blt    a11, a8, .Ls3_p1_s16_tail_mm\@
.endif
.Ls3_p1_s16_tail_lp\@:
    l16si  a11, a10, 0
    mull   a12, a11, a11
    add.n  a14, a14, a12
    saltu  a12, a14, a12
    add.n  a15, a15, a12
    addi   a10, a10, 2
    addi   a9,  a9, -1
    bnez   a9,  .Ls3_p1_s16_tail_lp\@
.if \track_minmax
    j      .Ls3_p1_s16_done\@
.Ls3_p1_s16_tail_mm\@:
    l32i   a8,  sp, 52                  // min_x
    l32i   a12, sp, 56                  // max_x
.Ls3_p1_s16_tail_mm_lp\@:
    l16si  a11, a10, 0
    min    a8,  a8,  a11
    max    a12, a12, a11
    mull   a11, a11, a11
    add.n  a14, a14, a11
    saltu  a11, a14, a11
    add.n  a15, a15, a11
    addi   a10, a10, 2
    addi   a9,  a9, -1
    bnez   a9,  .Ls3_p1_s16_tail_mm_lp\@
    s32i   a8,  sp, 52
    s32i   a12, sp, 56
.endif
.Ls3_p1_s16_done\@:
.endm

/* Pass 1 (s8): Compute exact 64-bit unsigned sum-of-squares for one row.
 * Uses 2^20-vector (16,777,216-element) chunks so 40-bit signed ACCX stays <= 2^38 < 2^39-1.
 * When track_minmax=1 and n > 255, also stores exact row min_x at 52(sp) and max_x at 56(sp).
 * Inputs:  a3 = x_row (preserved), a6 = args (preserved)
 * Outputs: a14 = sumsq_lo (uint32), a15 = sumsq_hi (uint32)
 * Clobbers: a8..a12, q0..q2, q4, q5
 */
.macro s3_rms_pass1_s8 track_minmax=0
    l32i   a8,  a6, 12                  // a8 = n (inner_dim)
    srai   a9,  a8, 4                   // a9 = n / 16
    movi.n a14, 0                       // sumsq_lo
    movi.n a15, 0                       // sumsq_hi
    mov.n  a10, a3                      // a10 = x_row scan ptr
    beqz   a9,  .Ls3_p1_s8_tail\@

.if \track_minmax
    movi   a11, 255
    blt    a11, a8, .Ls3_p1_s8_long\@
.endif

    extui  a11, a3, 0, 4
    bnez   a11, .Ls3_p1_s8_unaligned\@

    mov.n  a11, a9
.Ls3_p1_s8_sq_al_chunk\@:
    movi   a12, 0x100000                // 1,048,576 vectors (max ACCX = 2^38 < 2^39-1)
    min    a12, a11, a12
    ee.zero.accx
    loopgtz a12, .Ls3_p1_s8_sq_al\@
        ee.vld.128.ip     q0, a10, 16
        ee.vmulas.s8.accx q0, q0
.Ls3_p1_s8_sq_al\@:
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls3_p1_s8_sq_al_chunk\@
    j      .Ls3_p1_s8_tail\@

.Ls3_p1_s8_unaligned\@:
    ee.ld.128.usar.ip q1, a10, 16
    mov.n  a11, a9
.Ls3_p1_s8_sq_un_chunk\@:
    movi   a12, 0x100000                // 1,048,576 vectors (max ACCX = 2^38 < 2^39-1)
    min    a12, a11, a12
    ee.zero.accx
    loopgtz a12, .Ls3_p1_s8_sq_un\@
        ee.ld.128.usar.ip q2, a10, 16
        ee.src.q.qup      q0, q1, q2
        ee.vmulas.s8.accx q0, q0
.Ls3_p1_s8_sq_un\@:
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls3_p1_s8_sq_un_chunk\@
    addi   a10, a10, -16
    j      .Ls3_p1_s8_tail\@

.if \track_minmax
.Ls3_p1_s8_long\@:
    tie728_init_minmax_s8

    extui  a11, a3, 0, 4
    bnez   a11, .Ls3_p1_s8_unaligned_long\@

    mov.n  a11, a9
.Ls3_p1_s8_sq_al_mm_chunk\@:
    movi   a12, 0x100000                // 1,048,576 vectors (max ACCX = 2^38 < 2^39-1)
    min    a12, a11, a12
    ee.zero.accx
    loopgtz a12, .Ls3_p1_s8_sq_al_mm\@
        ee.vld.128.ip     q0, a10, 16
        ee.vmin.s8        q4, q4, q0
        ee.vmax.s8        q5, q5, q0
        ee.vmulas.s8.accx q0, q0
.Ls3_p1_s8_sq_al_mm\@:
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls3_p1_s8_sq_al_mm_chunk\@
    j      .Ls3_p1_s8_reduce_mm\@

.Ls3_p1_s8_unaligned_long\@:
    ee.ld.128.usar.ip q1, a10, 16
    mov.n  a11, a9
.Ls3_p1_s8_sq_un_mm_chunk\@:
    movi   a12, 0x100000                // 1,048,576 vectors (max ACCX = 2^38 < 2^39-1)
    min    a12, a11, a12
    ee.zero.accx
    loopgtz a12, .Ls3_p1_s8_sq_un_mm\@
        ee.ld.128.usar.ip q2, a10, 16
        ee.src.q.qup      q0, q1, q2
        ee.vmin.s8        q4, q4, q0
        ee.vmax.s8        q5, q5, q0
        ee.vmulas.s8.accx q0, q0
.Ls3_p1_s8_sq_un_mm\@:
    rur.accx_0 a8
    rur.accx_1 a9
    extui      a9,  a9, 0, 8
    add.n      a14, a14, a8
    saltu      a8,  a14, a8
    add.n      a15, a15, a9
    add.n      a15, a15, a8
    sub        a11, a11, a12
    bnez       a11, .Ls3_p1_s8_sq_un_mm_chunk\@
    addi   a10, a10, -16

.Ls3_p1_s8_reduce_mm\@:
    tie728_reduce_minmax_s8 52, 56
.endif

.Ls3_p1_s8_tail\@:
    l32i   a8, a6, 12
    extui  a9, a8, 0, 4
    beqz   a9, .Ls3_p1_s8_done\@
.if \track_minmax
    movi   a11, 255
    blt    a11, a8, .Ls3_p1_s8_tail_mm\@
.endif
.Ls3_p1_s8_tail_lp\@:
    l8ui   a11, a10, 0
    sext   a11, a11, 7
    mull   a12, a11, a11
    add.n  a14, a14, a12
    saltu  a12, a14, a12
    add.n  a15, a15, a12
    addi   a10, a10, 1
    addi   a9,  a9, -1
    bnez   a9,  .Ls3_p1_s8_tail_lp\@
.if \track_minmax
    j      .Ls3_p1_s8_done\@
.Ls3_p1_s8_tail_mm\@:
    l32i   a8,  sp, 52                  // min_x
    l32i   a12, sp, 56                  // max_x
.Ls3_p1_s8_tail_mm_lp\@:
    l8ui   a11, a10, 0
    sext   a11, a11, 7
    min    a8,  a8,  a11
    max    a12, a12, a11
    mull   a11, a11, a11
    add.n  a14, a14, a11
    saltu  a11, a14, a11
    add.n  a15, a15, a11
    addi   a10, a10, 1
    addi   a9,  a9, -1
    bnez   a9,  .Ls3_p1_s8_tail_mm_lp\@
    s32i   a8,  sp, 52
    s32i   a12, sp, 56
.endif
.Ls3_p1_s8_done\@:
.endm

/* Cold-path per-row int64 scalar Pass 2 when Stage-1 u exceeds int16, s2 < 0, or (s8 && s2 < 8).
 * Computes unclamped int32 u = round_shift(x * m_row, s1), exact int64 acc = u * w,
 * saturating left shift for s2 < 0 or HALF_UP right shift for s2 >= 0, and saturates to T.
 * Inputs:
 *   a2=y, a3=x, a4=w_base, a6=args, 80(sp)=s1, 84(sp)=s2, 88(sp)=m_row
 */
.macro s3_rms_pass2_scalar_cold is_s16, next_row_label
    l32i   a5,  sp, 88                  // a5  = m_row
    mov.n  a12, a4                      // a12 = w_ptr
    l32i   a13, a6, 12                  // a13 = remaining elements (n)
.Ls3_rms_cold_lp\@:
.if \is_s16
    l16si  a10, a3, 0
    addi   a3,  a3, 2
    l16si  a15, a12, 0
    addi   a12, a12, 2
.else
    l8ui   a10, a3, 0
    sext   a10, a10, 7
    addi   a3,  a3, 1
    l8ui   a15, a12, 0
    sext   a15, a15, 7
    addi   a12, a12, 1
.endif
    mull   a8,  a10, a5                 // p_lo = x * m_row
    mulsh  a9,  a10, a5                 // p_hi (|p| < 2^30)
    l32i   a14, sp, 80                  // s1 in [0, 31]
    s3_round_shift64_hu a8, a9, a14, a10, a11  // a8 = unclamped int32 u
    mull   a10, a8, a15                 // acc_lo = int64(u) * int64(w)
    mulsh  a11, a8, a15                 // acc_hi
    l32i   a14, sp, 84                  // s2 in [-31, 31]
    bgez   a14, .Ls3_rms_cold_rshift\@
    neg    a14, a14                     // L = -s2 in [1, 31]
    s3_lshift64_sat61 a10, a11, a14, a8, a9
    j      .Ls3_rms_cold_sat\@
.Ls3_rms_cold_rshift\@:
    s3_round_shift64_hu a10, a11, a14, a8, a9
.Ls3_rms_cold_sat\@:
.if \is_s16
    s3_sat64 a10, a11, -32768, 32767, a8, a9
    s16i   a10, a2, 0
    addi   a2,  a2, 2
.else
    s3_sat64 a10, a11, -128, 127, a8, a9
    s8i    a10, a2, 0
    addi   a2,  a2, 1
.endif
    addi   a13, a13, -1
    bnez   a13, .Ls3_rms_cold_lp\@
    j      \next_row_label
.endm

/* Compute per-row dynamic fixed-point parameters.
 * Inputs:
 *   a6  = args (RMSNormTaskArgs *)
 *   a14 = sumsq_lo (uint32)
 *   a15 = sumsq_hi (uint32)
 *   52(sp)=min_x, 56(sp)=max_x (valid if n > 255)
 * Outputs:
 *   80(sp) = s1 (Stage-1 shift)
 *   84(sp) = s2 (Stage-2 shift)
 *   88(sp) = m_row (int32)
 *   q7     = slot 0 populated with m_row (int16)
 *   0..19(sp)  = packed qacc_init1 (1ULL << (s1 - 1))
 *   32..51(sp) = packed qacc_init2 (1ULL << (s2 - 1))
 *   Branches to fallback_label if s2 < 0, (is_s8 && s2 < 8), or Stage-1 u exceeds int16.
 */
.macro s3_rms_compute_row_header k_bits_plus1, is_s8, fallback_label
    ufloat.s f1,  a14, 0
    beqz     a15, 1f
    movi     a8,  0x4f800000            // 2^32
    wfr      f2,  a8
    ufloat.s f3,  a15, 0
    mul.s    f3,  f3, f2
    add.s    f1,  f1, f3
1:
    lsi      f2,  a6, 20                // inv_n_is2
    lsi      f3,  a6, 24                // epsilon
    mul.s    f1,  f1, f2
    add.s    f1,  f1, f3                // f1 = ms_eps
    tie728_fpu_sqrt_f1_to_f0                // f0 = sqrtf(ms_eps)
    mov.s    f2,  f0
    lsi      f1,  a6, 28                // scale_x
    tie728_fpu_div_f1_f2_to_f0              // f0 = g_rms = scale_x / sqrtf(ms_eps)

    rfr      a8,  f0
    extui    a9,  a8, 23, 8
    addi     a9,  a9, -126              // a9 = e_rms
    extui    a10, a8, 8, 15
    movi     a8,  0x8000
    or       a10, a10, a8
    addi.n   a10, a10, 1
    srli     a10, a10, 1                // a10 = m_row
    bne      a10, a8, 2f
    movi     a10, 0x4000
    addi.n   a9,  a9, 1
2:
    s32i     a10, sp, 88                // 88(sp) = m_row (for cold path)
    ee.movi.32.q q7, a10, 0             // q7[0] = m_row

    movi.n   a8,  4
    sub      a8,  a8, a9                // 4 - e_rms
    movi.n   a11, 0
    movi.n   a12, \k_bits_plus1
    max      a8,  a8, a11
    min      a8,  a8, a12               // a8 = s1_min
    s32i     a8,  sp, 60                // 60(sp) = s1_min (for Tier-1 check)

    l32i     a11, a6, 32                // s_total_base
    sub      a9,  a11, a9               // a9 = s_total
    bltz     a9,  5f
    addi     a11, a9, -14               // s_total - 14
    max      a11, a11, a8               // s1 = max(s1_min, s_total - 14)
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
    s32i     a11, sp, 80                // 80(sp) = s1
    s32i     a12, sp, 84                // 84(sp) = s2
.if \is_s8
    blti     a12, 8, 7f                 // s2 < 8 cannot use (s2 - 8) high-byte trick
.endif

    // Exact two-tier Stage-1 int16 range check (B-02): a10 = m_row, a11 = s1
    l32i     a13, a6, 12                // a13 = n
    movi     a14, 255
    blt      a14, a13, 8f               // n > 255 -> Tier 2
    l32i     a14, sp, 60                // s1_min
    blt      a11, a14, 7f               // n <= 255: impossible unless s1 < s1_min
    j        6f
8:
    bgei     a11, 16, 6f                // s1 >= 16: |p| < 2^30 guarantees |u| <= 32767
    l32i     a13, sp, 56                // max_x
    mull     a13, a13, a10              // p_max = max_x * m_row
    movi     a15, 32767
    ssl      a11
    sll      a15, a15                   // 32767 << s1
    beqz     a11, 9f
    addi.n   a12, a11, -1
    ssl      a12
    movi.n   a12, 1
    sll      a12, a12                   // a12 = half = 1 << (s1 - 1)
    addi.n   a14, a12, -1               // half - 1
    add.n    a15, a15, a14              // a15 = hi_thresh
    blt      a15, a13, 7f               // p_max > hi_thresh
    l32i     a13, sp, 52                // min_x
    mull     a13, a13, a10              // p_min = min_x * m_row
    movi     a15, -32768
    ssl      a11
    sll      a15, a15                   // -32768 << s1
    sub      a15, a15, a12              // a15 = lo_thresh
    blt      a13, a15, 7f               // p_min < lo_thresh
    j        6f
9:
    blt      a15, a13, 7f               // s1 == 0: p_max > 32767
    l32i     a13, sp, 52                // min_x
    mull     a13, a13, a10              // p_min = min_x * m_row
    movi     a15, -32768
    blt      a13, a15, 7f               // s1 == 0: p_min < -32768
    j        6f
5:
    movi.n   a11, 0                     // s1 = 0
    movi     a13, -31
    max      a12, a9, a13               // a12 = s2 = max(s_total, -31) in [-31, -1]
    s32i     a11, sp, 80
    s32i     a12, sp, 84
7:
    j        \fallback_label
6:
    // Pack qacc_init1 = (s1 > 0 ? (1ULL << (s1 - 1)) : 0)
    movi.n   a8,  0
    movi.n   a9,  0
    blti     a11, 1, 3f
    addi.n   a13, a11, -1
    ssl      a13
    movi.n   a8,  1
    sll      a8,  a8
3:
    tie728_pack_qacc_const 0

    // Pack qacc_init2 = (s2 > 0 ? (1ULL << (s2 - 1)) : 0)
    l32i     a12, sp, 84                // s2
    movi.n   a8,  0
    movi.n   a9,  0
    blti     a12, 1, 4f
    addi.n   a13, a12, -1
    ssl      a13
    movi.n   a8,  1
    sll      a8,  a8
4:
    tie728_pack_qacc_const 32
.endm


/* ==========================================================================
 * 1. dl_tie728_s16_rmsnorm
 * a2 = args (RMSNormTaskArgs *)
 * ========================================================================== */
    .section .text.dl_tie728_s16_rmsnorm, "ax", @progbits
    .balign 4
    .global dl_tie728_s16_rmsnorm
    .type   dl_tie728_s16_rmsnorm, @function
dl_tie728_s16_rmsnorm:
    entry sp, 160
    mov.n a6, a2                        // a6 = args
    l32i  a7, a6, 16                    // a7 = outer_num
    bgei  a7, 1, 1f
    retw
1:
    l32i  a2, a6, 0                     // a2 = output
    l32i  a3, a6, 4                     // a3 = input
    l32i  a4, a6, 8                     // a4 = scale

.Ls16_row_loop:
    // ---------------- Pass 1: Compute sumsq_val (a15:a14) and optional min/max ----------------
    s3_rms_pass1_s16 1

    // ---------------- Row Header: Compute m_row, s1, s2 ----------------
    s3_rms_compute_row_header 17, 0, .Ls16_p2_cold

    // ---------------- Pass 2: Two-stage QACC Scaling ----------------
    l32i   a8,  sp, 80                  // a8 = s1
    l32i   a9,  sp, 84                  // a9 = s2
    l32i   a10, a6, 12                  // n
    srai   a11, a10, 3                  // a11 = n / 8
    mov.n  a12, a4                      // a12 = w_ptr
    beqz   a11, .Ls16_p2_tail

    or     a15, a2, a3
    extui  a15, a15, 0, 4
    bnez   a15, .Ls16_p2_unaligned

    loopgtz a11, .Ls16_p2_al_end
        ee.vld.128.ip       q0, a3, 16
        ee.vld.128.ip       q1, a12, 16
        tie728_load_qacc    0
        ee.vsmulas.s16.qacc q0, q7, 0
        ee.srcmb.s16.qacc   q0, a8, 0
        tie728_load_qacc    32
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
        ee.vld.128.ip       q1, a12, 16
        tie728_load_qacc    0
        ee.vsmulas.s16.qacc q0, q7, 0
        ee.srcmb.s16.qacc   q0, a8, 0
        tie728_load_qacc    32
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
    l32i   a10, a6, 12
    extui  a11, a10, 0, 3
    beqz   a11, .Ls16_next_row
    addi   a10, sp, 96                  // tmp_x at 96(sp), tmp_w at 112(sp)
    mov.n  a15, a11
.Ls16_p2_copy_in:
    l16si  a14, a3, 0
    s16i   a14, a10, 0
    l16si  a14, a12, 0
    s16i   a14, a10, 16
    addi   a3,  a3, 2
    addi   a12, a12, 2
    addi   a10, a10, 2
    addi   a15, a15, -1
    bnez   a15, .Ls16_p2_copy_in

    addi   a10, sp, 96
    ee.vld.128.ip       q0, a10, 16
    ee.vld.128.ip       q1, a10, -16
    tie728_load_qacc    0
    ee.vsmulas.s16.qacc q0, q7, 0
    ee.srcmb.s16.qacc   q0, a8, 0
    tie728_load_qacc    32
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

.Ls16_p2_cold:
    s3_rms_pass2_scalar_cold 1, .Ls16_next_row

.Ls16_next_row:
    addi   a7, a7, -1
    bnez   a7, .Ls16_row_loop
    retw
    .size dl_tie728_s16_rmsnorm, .-dl_tie728_s16_rmsnorm


/* ==========================================================================
 * 2. dl_tie728_s8_rmsnorm
 * a2 = args (RMSNormTaskArgs *)
 * ========================================================================== */
    .section .text.dl_tie728_s8_rmsnorm, "ax", @progbits
    .balign 4
    .global dl_tie728_s8_rmsnorm
    .type   dl_tie728_s8_rmsnorm, @function
dl_tie728_s8_rmsnorm:
    entry sp, 160
    mov.n a6, a2                        // a6 = args
    l32i  a7, a6, 16                    // a7 = outer_num
    bgei  a7, 1, 1f
    retw
1:
    l32i  a2, a6, 0                     // a2 = output
    l32i  a3, a6, 4                     // a3 = input
    l32i  a4, a6, 8                     // a4 = scale

.Ls8_row_loop:
    // ---------------- Pass 1: Compute sumsq_val (a14, a15) and optional min/max ----------------
    s3_rms_pass1_s8 1

    // ---------------- Row Header: Compute m_row, s1, s2 ----------------
    s3_rms_compute_row_header 9, 1, .Ls8_p2_cold

    // ---------------- Pass 2: Two-stage QACC Scaling ----------------
    l32i   a8,  sp, 80                  // a8 = s1
    l32i   a9,  sp, 84                  // a9 = s2
    addi   a9,  a9, -8                  // s2 - 8 (high-byte int8 saturation trick!)
    l32i   a10, a6, 12                  // n
    srai   a11, a10, 4                  // a11 = n / 16
    mov.n  a12, a4                      // a12 = w_ptr
    ee.zero.q q6
    beqz   a11, .Ls8_p2_tail

    or     a15, a2, a3
    extui  a15, a15, 0, 4
    bnez   a15, .Ls8_p2_unaligned

    loopgtz a11, .Ls8_p2_al_end
        ee.vld.128.ip       q0, a3, 16
        ee.vcmp.lt.s8       q1, q0, q6
        ee.vzip.8           q0, q1
        ee.vld.128.ip       q2, a12, 16
        ee.vcmp.lt.s8       q3, q2, q6
        ee.vzip.8           q2, q3
        tie728_load_qacc    0
        ee.vsmulas.s16.qacc q0, q7, 0
        ee.srcmb.s16.qacc   q0, a8, 0
        tie728_load_qacc    0
        ee.vsmulas.s16.qacc q1, q7, 0
        ee.srcmb.s16.qacc   q1, a8, 0
        tie728_load_qacc    32
        ee.vmulas.s16.qacc  q0, q2
        ee.srcmb.s16.qacc   q0, a9, 0
        tie728_load_qacc    32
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
        tie728_load_qacc    0
        ee.vsmulas.s16.qacc q0, q7, 0
        ee.srcmb.s16.qacc   q0, a8, 0
        tie728_load_qacc    0
        ee.vsmulas.s16.qacc q1, q7, 0
        ee.srcmb.s16.qacc   q1, a8, 0
        ee.vld.128.ip       q2, a12, 16
        ee.vcmp.lt.s8       q3, q2, q6
        ee.vzip.8           q2, q3
        tie728_load_qacc    32
        ee.vmulas.s16.qacc  q0, q2
        ee.srcmb.s16.qacc   q0, a9, 0
        tie728_load_qacc    32
        ee.vmulas.s16.qacc  q1, q3
        ee.srcmb.s16.qacc   q1, a9, 0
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
.Ls8_p2_un_end:

.Ls8_p2_tail:
    l32i   a10, a6, 12
    extui  a11, a10, 0, 4
    beqz   a11, .Ls8_next_row
    addi   a10, sp, 96                  // tmp_x at 96(sp), tmp_w at 112(sp)
    mov.n  a15, a11
.Ls8_p2_copy_in:
    l8ui   a14, a3, 0
    s8i    a14, a10, 0
    l8ui   a14, a12, 0
    s8i    a14, a10, 16
    addi   a3,  a3, 1
    addi   a12, a12, 1
    addi   a10, a10, 1
    addi   a15, a15, -1
    bnez   a15, .Ls8_p2_copy_in

    addi   a10, sp, 96
    ee.vld.128.ip       q0, a10, 16
    ee.vcmp.lt.s8       q1, q0, q6
    ee.vzip.8           q0, q1
    ee.vld.128.ip       q2, a10, -16
    ee.vcmp.lt.s8       q3, q2, q6
    ee.vzip.8           q2, q3
    tie728_load_qacc    0
    ee.vsmulas.s16.qacc q0, q7, 0
    ee.srcmb.s16.qacc   q0, a8, 0
    tie728_load_qacc    0
    ee.vsmulas.s16.qacc q1, q7, 0
    ee.srcmb.s16.qacc   q1, a8, 0
    tie728_load_qacc    32
    ee.vmulas.s16.qacc  q0, q2
    ee.srcmb.s16.qacc   q0, a9, 0
    tie728_load_qacc    32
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

.Ls8_p2_cold:
    s3_rms_pass2_scalar_cold 0, .Ls8_next_row

.Ls8_next_row:
    addi   a7, a7, -1
    bnez   a7, .Ls8_row_loop
    retw
    .size dl_tie728_s8_rmsnorm, .-dl_tie728_s8_rmsnorm


/* ==========================================================================
 * 3. dl_tie728_s16_rmsnorm_f32w (legacy FP32 scale compatibility kernel)
 * Pass 1: PIE V1 (TIE728) SIMD ACCX sum-of-squares (reused macro).
 * Pass 2: 4-way unrolled scalar hardware FPU with round-half-up & saturation.
 * a2 = args (RMSNormArgs *, args.scale_x holds 2^(e_x - e_y))
 * ========================================================================== */
    .section .text.dl_tie728_s16_rmsnorm_f32w, "ax", @progbits
    .balign 4
    .global dl_tie728_s16_rmsnorm_f32w
    .type   dl_tie728_s16_rmsnorm_f32w, @function
dl_tie728_s16_rmsnorm_f32w:
    entry sp, 32
    mov.n a6, a2                        // a6 = args
    l32i  a7, a6, 16                    // a7 = outer_num
    bgei  a7, 1, 1f
    retw
1:
    l32i  a2, a6, 0                     // a2 = output
    l32i  a3, a6, 4                     // a3 = input
    l32i  a4, a6, 8                     // a4 = scale (const float *)

    movi  a8,  0x3f000000               // 0.5f
    wfr   f10, a8
    lsi   f11, a6, 20                   // inv_n_is2
    lsi   f12, a6, 24                   // epsilon
    lsi   f13, a6, 28                   // scale_factor = 2^(e_x - e_y)
    movi  a8,  0x4f800000               // 2^32
    wfr   f14, a8

.Ls16w_row_loop:
    s3_rms_pass1_s16

    ufloat.s f1, a14, 0
    beqz     a15, 2f
    ufloat.s f3, a15, 0
    mul.s    f3, f3, f14
    add.s    f1, f1, f3
2:
    mul.s    f3, f1, f11
    add.s    f3, f3, f12                // ms_eps = sumsq_f * inv_n_is2 + epsilon
    mov.s    f1, f3
    tie728_fpu_sqrt_f1_to_f0                // f0 = sqrtf(ms_eps)
    mov.s    f2, f0
    mov.s    f1, f13                    // 2^(e_x - e_y)
    tie728_fpu_div_f1_f2_to_f0              // f0 = rms_gain

    mov.s  f1,  f10                     // f1 = 0.5f
    mov.n  a5,  a4                      // a5 = scale_f32 ptr
    movi   a14, 32767                   // INT16_MAX
    movi   a15, -32768                  // INT16_MIN
    l32i   a12, a6, 12                  // a12 = n
    srai   a13, a12, 2                  // a13 = n / 4
    loopnez a13, .Ls16w_p2_main_end
        l16si   a8,  a3, 0
        l16si   a9,  a3, 2
        l16si   a10, a3, 4
        l16si   a11, a3, 6
        float.s f2,  a8,  0
        float.s f3,  a9,  0
        float.s f4,  a10, 0
        float.s f5,  a11, 0
        lsi     f6,  a5, 0
        lsi     f7,  a5, 4
        lsi     f8,  a5, 8
        lsi     f9,  a5, 12
        mul.s   f2,  f2, f0
        mul.s   f3,  f3, f0
        mul.s   f4,  f4, f0
        mul.s   f5,  f5, f0
        mul.s   f2,  f2, f6
        mul.s   f3,  f3, f7
        mul.s   f4,  f4, f8
        mul.s   f5,  f5, f9
        add.s   f2,  f2, f1
        add.s   f3,  f3, f1
        add.s   f4,  f4, f1
        add.s   f5,  f5, f1
        floor.s a8,  f2, 0
        floor.s a9,  f3, 0
        floor.s a10, f4, 0
        floor.s a11, f5, 0
        min     a8,  a8,  a14
        max     a8,  a8,  a15
        min     a9,  a9,  a14
        max     a9,  a9,  a15
        min     a10, a10, a14
        max     a10, a10, a15
        min     a11, a11, a14
        max     a11, a11, a15
        s16i    a8,  a2, 0
        s16i    a9,  a2, 2
        s16i    a10, a2, 4
        s16i    a11, a2, 6
        addi    a3,  a3, 8
        addi    a5,  a5, 16
        addi    a2,  a2, 8
.Ls16w_p2_main_end:

    extui   a13, a12, 0, 2              // a13 = n % 4
    loopnez a13, .Ls16w_p2_tail_end
        l16si   a8, a3, 0
        float.s f2, a8, 0
        lsi     f6, a5, 0
        mul.s   f2, f2, f0
        mul.s   f2, f2, f6
        add.s   f2, f2, f1
        floor.s a8, f2, 0
        min     a8, a8, a14
        max     a8, a8, a15
        s16i    a8, a2, 0
        addi    a3, a3, 2
        addi    a5, a5, 4
        addi    a2, a2, 2
.Ls16w_p2_tail_end:

    addi   a7, a7, -1
    bnez   a7, .Ls16w_row_loop
    retw
    .size dl_tie728_s16_rmsnorm_f32w, .-dl_tie728_s16_rmsnorm_f32w


/* ==========================================================================
 * 4. dl_tie728_s8_rmsnorm_f32w (legacy FP32 scale compatibility kernel)
 * Pass 1: PIE V1 (TIE728) SIMD ACCX sum-of-squares (reused macro).
 * Pass 2: 4-way unrolled scalar hardware FPU with round-half-up & saturation.
 * a2 = args (RMSNormArgs *, args.scale_x holds 2^(e_x - e_y))
 * ========================================================================== */
    .section .text.dl_tie728_s8_rmsnorm_f32w, "ax", @progbits
    .balign 4
    .global dl_tie728_s8_rmsnorm_f32w
    .type   dl_tie728_s8_rmsnorm_f32w, @function
dl_tie728_s8_rmsnorm_f32w:
    entry sp, 32
    mov.n a6, a2                        // a6 = args
    l32i  a7, a6, 16                    // a7 = outer_num
    bgei  a7, 1, 1f
    retw
1:
    l32i  a2, a6, 0                     // a2 = output
    l32i  a3, a6, 4                     // a3 = input
    l32i  a4, a6, 8                     // a4 = scale (const float *)

    movi  a8,  0x3f000000               // 0.5f
    wfr   f10, a8
    movi  a8,  0x4f800000               // 2^32
    wfr   f14, a8
    lsi   f11, a6, 20                   // inv_n_is2
    lsi   f12, a6, 24                   // epsilon
    lsi   f13, a6, 28                   // scale_factor = 2^(e_x - e_y)

.Ls8w_row_loop:
    s3_rms_pass1_s8

    ufloat.s f1, a14, 0
    beqz     a15, 2f
    ufloat.s f3, a15, 0
    mul.s    f3, f3, f14
    add.s    f1, f1, f3
2:
    mul.s    f3, f1, f11
    add.s    f3, f3, f12                // ms_eps = sumsq_f * inv_n_is2 + epsilon
    mov.s    f1, f3
    tie728_fpu_sqrt_f1_to_f0                // f0 = sqrtf(ms_eps)
    mov.s    f2, f0
    mov.s    f1, f13                    // 2^(e_x - e_y)
    tie728_fpu_div_f1_f2_to_f0              // f0 = rms_gain

    mov.s  f1,  f10                     // f1 = 0.5f
    mov.n  a5,  a4                      // a5 = scale_f32 ptr
    movi   a14, 127                     // INT8_MAX
    movi   a15, -128                    // INT8_MIN
    l32i   a12, a6, 12                  // a12 = n
    srai   a13, a12, 2                  // a13 = n / 4
    loopnez a13, .Ls8w_p2_main_end
        l8ui    a8,  a3, 0
        l8ui    a9,  a3, 1
        l8ui    a10, a3, 2
        l8ui    a11, a3, 3
        sext    a8,  a8,  7
        sext    a9,  a9,  7
        sext    a10, a10, 7
        sext    a11, a11, 7
        float.s f2,  a8,  0
        float.s f3,  a9,  0
        float.s f4,  a10, 0
        float.s f5,  a11, 0
        lsi     f6,  a5, 0
        lsi     f7,  a5, 4
        lsi     f8,  a5, 8
        lsi     f9,  a5, 12
        mul.s   f2,  f2, f0
        mul.s   f3,  f3, f0
        mul.s   f4,  f4, f0
        mul.s   f5,  f5, f0
        mul.s   f2,  f2, f6
        mul.s   f3,  f3, f7
        mul.s   f4,  f4, f8
        mul.s   f5,  f5, f9
        add.s   f2,  f2, f1
        add.s   f3,  f3, f1
        add.s   f4,  f4, f1
        add.s   f5,  f5, f1
        floor.s a8,  f2, 0
        floor.s a9,  f3, 0
        floor.s a10, f4, 0
        floor.s a11, f5, 0
        min     a8,  a8,  a14
        max     a8,  a8,  a15
        min     a9,  a9,  a14
        max     a9,  a9,  a15
        min     a10, a10, a14
        max     a10, a10, a15
        min     a11, a11, a14
        max     a11, a11, a15
        s8i     a8,  a2, 0
        s8i     a9,  a2, 1
        s8i     a10, a2, 2
        s8i     a11, a2, 3
        addi    a3,  a3, 4
        addi    a5,  a5, 16
        addi    a2,  a2, 4
.Ls8w_p2_main_end:

    extui   a13, a12, 0, 2              // a13 = n % 4
    loopnez a13, .Ls8w_p2_tail_end
        l8ui    a8, a3, 0
        sext    a8, a8, 7
        float.s f2, a8, 0
        lsi     f6, a5, 0
        mul.s   f2, f2, f0
        mul.s   f2, f2, f6
        add.s   f2, f2, f1
        floor.s a8, f2, 0
        min     a8, a8, a14
        max     a8, a8, a15
        s8i     a8, a2, 0
        addi    a3, a3, 1
        addi    a5, a5, 4
        addi    a2, a2, 1
.Ls8w_p2_tail_end:

    addi   a7, a7, -1
    bnez   a7, .Ls8w_row_loop
    retw
    .size dl_tie728_s8_rmsnorm_f32w, .-dl_tie728_s8_rmsnorm_f32w
