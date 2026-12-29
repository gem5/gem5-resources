/* Copyright (c) 2026 Bobby R. Bruce
 * SPDX-License-Identifier: BSD-3-Clause
 */

/* Single hart, M-mode. s0 is the first inaccessible byte. */
    .section .text.init
    .globl rvtest_entry_point
rvtest_entry_point:
    la      t0, trap
    csrw    mtvec, t0
    li      s1, 0
    li      t0, 0x600
    csrs    mstatus, t0
    vsetivli t0, 4, e8, m2, tu, mu
    li      s3, 4
    bne     t0, s3, fail

    /* Lock a 4 KiB NAPOT region with no permissions, even in M-mode. */
    la      s0, guard
    srli    t0, s0, 2
    ori     t0, t0, 511
    csrw    pmpaddr0, t0
    li      t0, 0x98
    csrw    pmpcfg0, t0
    j       test

    /* Accept exactly one synchronous fault at the specified instruction. */
    .macro expect_fault cause, instruction:vararg
    la      s1, 1f
    li      s2, \cause
1:  \instruction
    bnez    s1, fail
    .endm

    .balign 4
trap:
    beqz    s1, fail
    csrr    t0, mepc
    bne     t0, s1, fail
    csrr    t0, mcause
    bne     t0, s2, fail
    csrr    t0, mtval
    bne     t0, s0, fail
    csrr    t0, vl
    bne     t0, s3, fail
    csrr    t0, vstart
    bnez    t0, fail
    addi    t0, s1, 4
    csrw    mepc, t0
    li      s1, 0
    mret

    /* Check packed bytes in little-endian order, one field at a time. */
    .macro check_field reg, expected
    la      a0, scratch
    vse8.v  \reg, (a0)
    lwu     a1, (a0)
    li      a2, \expected
    bne     a1, a2, fail
    .endm

pass:
    la      a1, passed
    j       exit
fail:
    la      a1, failed
exit:
    /* Sail consumes HTIF. gem5 continues to SYS_EXIT_EXTENDED. */
    ld      t0, 8(a1)
    slli    t0, t0, 1
    ori     t0, t0, 1
    la      t1, tohost
    sd      t0, (t1)
    li      a0, 0x20
    .option push
    .option norvc
    slli    zero, zero, 0x1f
    ebreak
    srai    zero, zero, 7
    .option pop
    j       fail

    .section .rodata
    .balign 8
passed:  .dword 0x20026, 0
failed:  .dword 0x20026, 1

    .section .data
    .balign 4096
scratch: .word 0
    .balign 8
    .globl tohost
tohost:  .dword 0
    .globl fromhost
fromhost: .dword 0
    .space 4068
    .byte 0x11, 0x21, 0x12, 0x22
guard:
    .space 4096

    .section .text.init
test:
