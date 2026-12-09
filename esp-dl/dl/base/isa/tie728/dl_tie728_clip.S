    .section .text.dl_pie_s8_clip, "ax", @progbits
    .balign 4
    .global dl_pie_s8_clip
    .type dl_pie_s8_clip, @function
dl_pie_s8_clip:
    entry   sp, 16
    l32i    a3, a2, 0   # output
    l32i    a4, a2, 4   # input
    l32i    a5, a2, 8   # vector count
    addi    a6, a2, 12
    addi    a7, a2, 16
    ee.vldbc.8.ip q1, a6, 0
    ee.vldbc.8.ip q2, a7, 0
    loopgtz a5, 1f
        ee.vld.128.ip q0, a4, 16
        ee.vmax.s8 q0, q0, q1
        ee.vmin.s8 q0, q0, q2
        ee.vst.128.ip q0, a3, 16
1:  retw.n
    .size dl_pie_s8_clip, .-dl_pie_s8_clip

    .section .text.dl_pie_s16_clip, "ax", @progbits
    .balign 4
    .global dl_pie_s16_clip
    .type dl_pie_s16_clip, @function
dl_pie_s16_clip:
    entry   sp, 16
    l32i    a3, a2, 0   # output
    l32i    a4, a2, 4   # input
    l32i    a5, a2, 8   # vector count
    addi    a6, a2, 12
    addi    a7, a2, 16
    ee.vldbc.16.ip q1, a6, 0
    ee.vldbc.16.ip q2, a7, 0
    loopgtz a5, 1f
        ee.vld.128.ip q0, a4, 16
        ee.vmax.s16 q0, q0, q1
        ee.vmin.s16 q0, q0, q2
        ee.vst.128.ip q0, a3, 16
1:  retw.n
    .size dl_pie_s16_clip, .-dl_pie_s16_clip
