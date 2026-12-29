/* Copyright (c) 2026 Bobby R. Bruce
 * SPDX-License-Identifier: BSD-3-Clause
 */

ENTRY(rvtest_entry_point)
SECTIONS
{
    . = 0x80000000;
    .text : { *(.text.init) *(.text) }
    .rodata : { *(.rodata) }
    .data : { *(.data) }
}
