---
title: Arm predicated VFP and NEON memory instructions
layout: default
permalink: resources/arm-predicated-vfp-mem
author: ["Xudong Zhang"]
license: BSD-3-Clause
---

This bare-metal AArch32 test reproduces
[gem5 issue #3676](https://github.com/gem5/gem5/issues/3676).
With `FPEXC.EN` clear, the CPU must skip the A32 `VSTRHI` and `FLDMDBXCS`
and the IT-predicated T32 `VLD1HI.8` when their conditions fail. The test
also checks that the skipped load leaves its base register unchanged.
A condition-passed `VSTRCC` must raise exactly one undefined instruction
exception at the expected address.

## Building the published ELF

Run these commands in this directory with Clang, LLD, llvm-objcopy and
Python 3 on your path. The exception vectors start at address zero.

```sh
clang --target=arm-none-eabi -marm -march=armv7-a -mfpu=neon-vfpv4 \
    -c arm-predicated-vfp-mem.S -o test.o
ld.lld --image-base=0 -Ttext=0 -e _start test.o -o test.elf
llvm-objcopy -O binary -j .text test.elf test.bin
python3 make_elf.py test.bin arm-predicated-vfp-mem.elf
```

The [assembly](https://gist.github.com/canxin121/e4d8612567df10e1bd4cc4956baa5499/5749d619fa7b172f8b841bcfdde526824d3313d3)
produces a 452-byte image. The last step uses the ELF layout from the
[original regression test](https://github.com/gem5/gem5/blob/ccc907b02804850eb5d45f35a987e3a7c5f4aafd/tests/gem5/arm_isa/configs/arm-predicated-vfp-mem.py)
to put that image in a single loadable segment. The resulting 4,548-byte
ELF for version `1.0.0` has SHA-256
`18c2839084a8f06c10f11031370e6eee0283a49d79697ecfa8176686d0171dd3`.

## Running in gem5

Use the ELF as the workload on a 32-bit Arm full-system configuration
with RAM at address zero and Arm semihosting enabled.

```python
from gem5.resources.resource import obtain_resource
from m5.objects import ArmFsWorkload

binary = obtain_resource("arm-predicated-vfp-mem", resource_version="1.0.0")
system.workload = ArmFsWorkload(object_file=binary.get_local_path())
```

The test exits through semihosting with code 0 on success and 1 on failure.
