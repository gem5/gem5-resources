/* Copyright (c) 2026 Bobby R. Bruce
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "common.h"

    /* Verify both permissions before masking the same addresses. */
    expect_fault 5, vlseg2e8.v v8, (s0)
    expect_fault 7, vsseg2e8.v v8, (s0)
    vmv.v.i v8, -1
    vmv.v.i v10, -2
    vsetvli t0, zero, e8, m2, tu, mu
    vmclr.m v0
    vsetivli t0, 4, e8, m2, tu, mu
    la a0, scratch
    vsm.v v0, (a0)
    lbu t0, (a0)
    bnez t0, fail
    vsseg2e8.v v8, (s0), v0.t
    vlseg2e8.v v8, (s0), v0.t
    check_field v8, 0xffffffff
    check_field v10, 0xfefefefe

    /* Enable two segments. Only masked-off segments cross into the guard. */
    vid.v   v2
    vmsleu.vi v0, v2, 1
    addi    t1, s0, -4
    vlseg2e8.v v8, (t1), v0.t
    check_field v8, 0xffff1211
    check_field v10, 0xfefe2221
    vlseg2e8ff.v v8, (t1), v0.t
    csrr    t0, vl
    bne     t0, s3, fail
    check_field v8, 0xffff1211
    check_field v10, 0xfefe2221
    vmv.v.i v8, 3
    vmv.v.i v10, 4
    vsseg2e8.v v8, (t1), v0.t
    lwu     t0, (t1)
    li      t2, 0x04030403
    bne     t0, t2, fail
    j       pass
