/*
 * Copyright (c) 2026 Xudong Zhang
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met: redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer;
 * redistributions in binary form must reproduce the above copyright
 * notice, this list of conditions and the following disclaimer in the
 * documentation and/or other materials provided with the distribution;
 * neither the name of the copyright holders nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

    .syntax unified
    .arch armv7-a
    .fpu neon-vfpv4
    .text
    .arm
    .global _start

_start:
    /* Exception vector table at 0x00000000 */
    b       reset
    b       undef_handler
    b       fail
    b       fail
    b       fail
    b       fail
    b       fail
    b       fail

undef_handler:
    add     r8, r8, #1
    mrs     r10, spsr
    tst     r10, #0x20          /* Check Thumb state (SPSR.T) */
    subne   r9, lr, #2          /* Faulting PC for Thumb */
    subeq   r9, lr, #4          /* Faulting PC for ARM */
    addne   lr, lr, #2          /* Skip 32-bit Thumb-2 instruction */
    movs    pc, lr

reset:
    /* Set stack pointer above literal/scratch area */
    adr     sp, stack_top

    /* Enable CP10/CP11 full access in CPACR */
    mrc     p15, 0, r0, c1, c0, 2
    orr     r0, r0, #0x00f00000
    mcr     p15, 0, r0, c1, c0, 2
    isb

    /* Disable VFP/NEON via FPEXC.EN = 0 */
    mov     r0, #0
    vmsr    fpexc, r0

    mov     r8, #0              /* Undef fault counter */
    mov     r9, #0              /* Last faulting PC */
    adr     r4, scratch_buf     /* Valid memory address for NEON/VFP */
    add     r6, r4, #44
    mov     r7, r6

    /* Case 1: Condition-failed A32 VSTRHI must not trap */
    mov     r0, #0
    cmp     r0, #1
    vstrhi  s11, [ip]
    cmp     r8, #0
    bne     fail

    /* Case 2: Condition-failed A32 FLDMDBXCS must not trap or write back */
    mov     r0, #0
    cmp     r0, #1
    fldmdbxcs r6!, {d4-d8}
    cmp     r8, #0
    bne     fail
    cmp     r6, r7
    bne     fail

    /* Case 3: Condition-failed T32 IT-predicated NEON VLD1HI.8 must not trap */
    adr     r0, thumb_test + 1
    bx      r0

    .thumb
    .align  2
thumb_test:
    movs    r0, #0
    cmp     r0, #1
    it      hi
    vld1hi.8 {d0}, [r4]
    adr     r0, arm_resume
    bx      r0

    .arm
    .align  2
arm_resume:
    cmp     r8, #0
    bne     fail

    /* Case 4: Condition-passed control VSTRCC must trap at exact PC */
    mov     r0, #0
    cmp     r0, #1
control_vstrcc:
    vstrcc  s11, [ip]
    cmp     r8, #1
    bne     fail
    adr     r0, control_vstrcc
    cmp     r9, r0
    bne     fail

    /* Pass: ARM semihosting SYS_EXIT (0x18), ADP_Stopped_ApplicationExit */
    mov     r0, #0x18
    ldr     r1, =0x00020026
    svc     #0x123456

fail:
    /* Fail: ARM semihosting SYS_EXIT_EXTENDED (0x20), exit code 1 */
    mov     r0, #0x20
    adr     r1, fail_block
    svc     #0x123456
1:  b       1b

    .align  2
fail_block:
    .word   0x00020026          /* ADP_Stopped_ApplicationExit */
    .word   1                   /* Non-zero exit code */

scratch_buf:
    .space  0xc0
stack_top:
    .ltorg
