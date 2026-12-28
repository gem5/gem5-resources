// Copyright (c) 2026 The Regents of The University of California
// SPDX-License-Identifier: BSD-3-Clause

    .option norelax
    .text
    .globl _start
_start:
    la t0, fail
    csrw mtvec, t0
    li t0, -1
    csrw pmpaddr0, t0
    li t0, 0x0f
    csrw pmpcfg0, t0

    // Use Sv39 for S-mode data accesses, keeping instruction fetch in M.
    la t0, root
    srli t0, t0, 12
    li t1, 8 << 60
    or t0, t0, t1
    csrw satp, t0
    sfence.vma
    li t0, (1 << 17) | (1 << 11)  // MPRV, MPP=S
    csrw mstatus, t0

    li s0, 0x2000
    li s1, 0x3000
    li s2, 0x5000
    li s3, 0x1122334455667788
    srli s4, s3, 32
    // Initialize both pages and warm their TLB entries.
#ifdef REPLAY
    sw s3, -4(s0)
#else
    sw zero, -4(s0)
#endif
    sw zero, 0(s0)
    fence rw, rw
#ifdef REPLAY
    // Leave the store alias cold. Only the second half of the younger
    // load overlaps this store, which takes longer to translate.
    sw s4, 0(s1)
    ld t1, -4(s0)
    bne t1, s3, fail
#else
    lw t1, 0(s1)
    lw t2, -4(s2)
    lw t3, 0(s2)
    fence rw, rw
    // Delay commit so the loads must obtain data from the store queue.
    .balign 64
    div t1, s3, s4
    div t1, t1, s4
    sd s3, -4(s0)
    lwu t2, 0(s1)
    ld t3, -4(s2)
    bne t2, s4, fail
    bne t3, s3, fail
#endif
    la a1, pass_args
    j exit
fail:
    la a1, fail_args
exit:
    csrw mstatus, zero
    li a0, 0x18  // RV64 SYS_EXIT takes a pointer to {reason, status}.
    .balign 16
    slli zero, zero, 31
    ebreak
    srai zero, zero, 7
    j fail

    .balign 8
pass_args:
    .dword 0x20026, 0
fail_args:
    .dword 0x20026, 1

    // The linker places .text at 0x80000000. Keep the page tables at
    // fixed offsets from that base. V is set on both non-leaf PTEs.
    .org 0x1000
root:
    .dword (0x80002000 >> 2) | 1
    .org 0x2000
middle:
    .dword (0x80003000 >> 2) | 1
    .org 0x3000
leaves:
    // V, R, W, A and D. VA pairs 1/2 and 4/5 alias the same pages.
    // VA page 3 aliases only the second page of each pair.
    .equ first, (0x80010000 >> 2) | 0xc7
    .equ second, (0x80030000 >> 2) | 0xc7
    .dword 0, first, second, second, first, second

    .section .license,"",@progbits
    .incbin "LICENSE"
