/* Copyright (c) 2026 Bobby R. Bruce
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "common.h"

    /* With lane zero enabled, the protected address must fault. */
    vmv.v.i v4, 0
    expect_fault 5, vloxei8.v v8, (s0), v4
    li      t2, 2
    expect_fault 7, vsse8.v v8, (s0), t2

    /* Stride and offsets both select bytes -4, -2, 0, 2 from the guard. */
    addi    t1, s0, -4
    vid.v   v4
    vmsleu.vi v0, v4, 1
    vsll.vi v4, v4, 1
    vmv.v.i v8, -1
    vlse8.v v8, (t1), t2, v0.t
    check_field v8, 0xffff1211
    vmv.v.i v8, -2
    vluxei8.v v8, (t1), v4, v0.t
    check_field v8, 0xfefe1211
    vmv.v.i v8, 3
    vsoxei8.v v8, (t1), v4, v0.t
    lwu     t0, (t1)
    li      t3, 0x22032103
    bne     t0, t3, fail
    vmv.v.i v8, 4
    vsse8.v v8, (t1), t2, v0.t
    lwu     t0, (t1)
    li      t3, 0x22042104
    bne     t0, t3, fail
    csrr    t0, vl
    bne     t0, s3, fail
    j       pass
