# Copyright (c) 2026 Xudong Zhang
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met: redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer;
# redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution;
# neither the name of the copyright holders nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Wrap the flat Arm image in the single load segment used by gem5."""

import argparse
import struct
from pathlib import Path


def make_elf(code: bytes) -> bytes:
    vaddr = 0
    p_offset = 0x1000
    memsz = max(len(code) + 0x200, 0x1000)
    ehdr = struct.pack(
        "<16sHHIIIIIHHHHHH",
        b"\x7fELF\x01\x01\x01\x00" + b"\x00" * 8,
        2,
        40,  # EM_ARM
        1,
        vaddr,
        52,
        0,
        0x05000400,  # EABI5, hard-float ABI
        52,
        32,
        1,
        40,
        0,
        0,
    )
    phdr = struct.pack(
        "<IIIIIIII",
        1,  # PT_LOAD
        p_offset,
        vaddr,
        vaddr,
        len(code),
        memsz,
        7,  # Read, write and execute (scratch data shares this page).
        0x1000,
    )
    image = (ehdr + phdr).ljust(p_offset, b"\x00") + code
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=Path, help="Raw .text section")
    parser.add_argument("elf", type=Path, help="Output ELF file")
    args = parser.parse_args()
    args.elf.write_bytes(make_elf(args.text.read_bytes()))
