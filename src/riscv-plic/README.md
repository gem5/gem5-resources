# RISC-V PLIC bare-metal test

This RV64 program exercises the platform-level interrupt controller on
gem5's HiFive platform. It checks interrupt delivery, claim and completion,
priority thresholds, and the interaction between software and external
SEIP. The final case claims both the UART (source 10) and VirtIO RNG
(source 8) on one context before completing either interrupt.

The program and build rules come from Roger Chang's
[gem5 PR #3619](https://github.com/gem5/gem5/tree/a79b614288495cbdfe101101ffd44a2889ec0d75/tests/test-progs/riscv-plic/src).
The build uses the `medany` code model so the program can address the
virtqueue above `0x80000000`.

## Build

Run `make` in this directory with the `riscv64-unknown-elf-` GCC toolchain,
or use Clang and LLD as follows.

```sh
make CC="clang --target=riscv64-unknown-elf -fuse-ld=lld"
```

The output is `riscv-plic`. The published binary is available in gem5 as
`obtain_resource("riscv-plic", resource_version="1.0.0")`.

## Run

From the gem5 checkout with the UART and RNG configuration in
[PR #3619](https://github.com/gem5/gem5/pull/3619), run the local build
with the following command.

```sh
build/ALL/gem5.opt \
    tests/gem5/riscv-unittests/riscv_baremetal/configs/riscv_baremetal.py \
    /path/to/gem5-resources/src/riscv-plic/riscv-plic
```

The guest exits through semihosting with status zero on success. On
failure the exit code identifies the failed `CHECK` in `riscv-plic.c`.
