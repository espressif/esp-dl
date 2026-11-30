############################################################################################################################################################
####
#### Zero-spill 2x4 (2 output channels x 4 interleaved pixels) and 4x1 (4 output channels x 1 pixel) mul16s kernels
#### Fits all 8 (or 4) accumulators in Xtensa windowed registers a8..a15 with 0 stack spills.
#### Works on both ESP32 (with loopgtz) and ESP32-S2 (with bltu).
####
############################################################################################################################################################

# void dl_xtensa_w8a16_conv2d_mac_2x4(const int8_t *f0, const int8_t *f1, const int16_t *xp, const int16_t *xe, int32_t *acc)
# Precondition: xe - xp must be a non-negative multiple of 8 bytes (4 interleaved int16 pixels per input channel).
    .section .iram1.dl_xtensa_w8a16_conv2d_mac_2x4, "ax", @progbits
    .global dl_xtensa_w8a16_conv2d_mac_2x4
    .type dl_xtensa_w8a16_conv2d_mac_2x4, @function
    .align 4
dl_xtensa_w8a16_conv2d_mac_2x4:
    entry sp, 48
    s32i a6, sp, 0
    movi.n a8, 0
    movi.n a9, 0
    movi.n a10, 0
    movi.n a11, 0
    movi.n a12, 0
    movi.n a13, 0
    movi.n a14, 0
    movi.n a15, 0
    bgeu a4, a5, 2f
#if __XCHAL_HAVE_LOOPS
    sub a6, a5, a4
    srli a6, a6, 3
    loopgtz a6, 2f
#endif
1:
    l8ui a6, a2, 0
    l16si a7, a4, 0
    sext a6, a6, 7
    mul16s a7, a6, a7
    add.n a8, a8, a7
    l16si a7, a4, 2
    mul16s a7, a6, a7
    add.n a9, a9, a7
    l16si a7, a4, 4
    mul16s a7, a6, a7
    add.n a10, a10, a7
    l16si a7, a4, 6
    mul16s a6, a6, a7
    add.n a11, a11, a6

    l8ui a6, a3, 0
    sext a6, a6, 7
    mul16s a7, a6, a7
    add.n a15, a15, a7
    l16si a7, a4, 0
    mul16s a7, a6, a7
    add.n a12, a12, a7
    l16si a7, a4, 2
    mul16s a7, a6, a7
    add.n a13, a13, a7
    l16si a7, a4, 4
    mul16s a6, a6, a7
    addi.n a2, a2, 1
    addi.n a3, a3, 1
    addi.n a4, a4, 8
    add.n a14, a14, a6
#if !__XCHAL_HAVE_LOOPS
    bltu a4, a5, 1b
#endif
2:
    l32i a6, sp, 0
    s32i.n a8, a6, 0
    s32i.n a9, a6, 4
    s32i.n a10, a6, 8
    s32i.n a11, a6, 12
    s32i.n a12, a6, 16
    s32i.n a13, a6, 20
    s32i.n a14, a6, 24
    s32i.n a15, a6, 28
    retw
    .size dl_xtensa_w8a16_conv2d_mac_2x4, .-dl_xtensa_w8a16_conv2d_mac_2x4

# Frame size for the 4x1 kernels below; under the Xtensa windowed ABI the 7th
# argument (acc) is spilled by the caller at sp + FRAME_SIZE_4X1.
    .equ FRAME_SIZE_4X1, 32

# void dl_xtensa_s8_conv2d_mac_4x1(const int8_t *f0, const int8_t *f1, const int8_t *f2, const int8_t *f3,
#                           const int8_t *xp, const int8_t *xe, int32_t *acc)
    .section .iram1.dl_xtensa_s8_conv2d_mac_4x1, "ax", @progbits
    .global dl_xtensa_s8_conv2d_mac_4x1
    .type dl_xtensa_s8_conv2d_mac_4x1, @function
    .align 4
dl_xtensa_s8_conv2d_mac_4x1:
    entry sp, FRAME_SIZE_4X1
    movi.n a8, 0
    movi.n a9, 0
    movi.n a10, 0
    movi.n a11, 0
    bgeu a6, a7, 2f
#if __XCHAL_HAVE_LOOPS
    sub a12, a7, a6
    loopgtz a12, 2f
#endif
1:
    l8ui a12, a6, 0
    l8ui a13, a2, 0
    l8ui a14, a3, 0
    sext a12, a12, 7
    sext a13, a13, 7
    sext a14, a14, 7
    mul16s a13, a13, a12
    mul16s a14, a14, a12
    l8ui a15, a4, 0
    add.n a8, a8, a13
    l8ui a13, a5, 0
    add.n a9, a9, a14
    sext a15, a15, 7
    sext a13, a13, 7
    mul16s a15, a15, a12
    mul16s a13, a13, a12
    addi.n a2, a2, 1
    addi.n a3, a3, 1
    addi.n a4, a4, 1
    addi.n a5, a5, 1
    addi.n a6, a6, 1
    add.n a10, a10, a15
    add.n a11, a11, a13
#if !__XCHAL_HAVE_LOOPS
    bltu a6, a7, 1b
#endif
2:
    l32i a12, sp, FRAME_SIZE_4X1
    s32i.n a8, a12, 0
    s32i.n a9, a12, 4
    s32i.n a10, a12, 8
    s32i.n a11, a12, 12
    retw
    .size dl_xtensa_s8_conv2d_mac_4x1, .-dl_xtensa_s8_conv2d_mac_4x1

# void dl_xtensa_w8a16_conv2d_mac_4x1(const int8_t *f0, const int8_t *f1, const int8_t *f2, const int8_t *f3,
#                              const int16_t *xp, const int16_t *xe, int32_t *acc)
    .section .iram1.dl_xtensa_w8a16_conv2d_mac_4x1, "ax", @progbits
    .global dl_xtensa_w8a16_conv2d_mac_4x1
    .type dl_xtensa_w8a16_conv2d_mac_4x1, @function
    .align 4
dl_xtensa_w8a16_conv2d_mac_4x1:
    entry sp, FRAME_SIZE_4X1
    movi.n a8, 0
    movi.n a9, 0
    movi.n a10, 0
    movi.n a11, 0
    bgeu a6, a7, 2f
#if __XCHAL_HAVE_LOOPS
    sub a12, a7, a6
    srli a12, a12, 1
    loopgtz a12, 2f
#endif
1:
    l16si a12, a6, 0
    l8ui a13, a2, 0
    l8ui a14, a3, 0
    sext a13, a13, 7
    sext a14, a14, 7
    mul16s a13, a13, a12
    mul16s a14, a14, a12
    l8ui a15, a4, 0
    add.n a8, a8, a13
    l8ui a13, a5, 0
    add.n a9, a9, a14
    sext a15, a15, 7
    sext a13, a13, 7
    mul16s a15, a15, a12
    mul16s a13, a13, a12
    addi.n a2, a2, 1
    addi.n a3, a3, 1
    addi.n a4, a4, 1
    addi.n a5, a5, 1
    addi.n a6, a6, 2
    add.n a10, a10, a15
    add.n a11, a11, a13
#if !__XCHAL_HAVE_LOOPS
    bltu a6, a7, 1b
#endif
2:
    l32i a12, sp, FRAME_SIZE_4X1
    s32i.n a8, a12, 0
    s32i.n a9, a12, 4
    s32i.n a10, a12, 8
    s32i.n a11, a12, 12
    retw
    .size dl_xtensa_w8a16_conv2d_mac_4x1, .-dl_xtensa_w8a16_conv2d_mac_4x1
