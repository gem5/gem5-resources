/* Copyright (c) 2026 Bobby R. Bruce
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "common.h"

    /* A fault in element zero must trap without shortening vl. */
    expect_fault 5, vlseg2e8ff.v v8, (s0)

    /* Element two faults. Only the two complete segments are defined. */
    addi    t1, s0, -4
    vlseg2e8ff.v v8, (t1)
    csrr    t0, vl
    li      t2, 2
    bne     t0, t2, fail
    csrr    t0, vstart
    bnez    t0, fail
    check_field v8, 0x1211
    check_field v10, 0x2221
    j       pass
