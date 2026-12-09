    .option push
    .option norvc
    .macro clip bits
    .section .text.dl_pie_s\bits\()_clip, "ax", @progbits
    .balign 4
    .global dl_pie_s\bits\()_clip
    .type dl_pie_s\bits\()_clip, @function
dl_pie_s\bits\()_clip:
    lw      a1, 0(a0)   # output
    lw      a2, 4(a0)   # input
    lw      a3, 8(a0)   # positive vector count, checked by caller
    addi    a4, a0, 12
    addi    a5, a0, 16
    esp.vldbc.\bits\().ip q1, a4, 0
    esp.vldbc.\bits\().ip q2, a5, 0
    esp.lp.setup 0, a3, 1f
        esp.vld.128.ip q0, a2, 16
        esp.vmax.s\bits q0, q0, q1
        esp.vmin.s\bits q0, q0, q2
1:      esp.vst.128.ip q0, a1, 16
    ret
    .size dl_pie_s\bits\()_clip, .-dl_pie_s\bits\()_clip
    .endm

    clip 8
    clip 16
    .option pop
