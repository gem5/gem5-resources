# RISC-V Zfa assembly tests

These standalone RV64 Linux programs run in gem5 syscall emulation mode.
Each exits with zero on success and a nonzero status on failure.

| Resource ID | What it checks |
| --- | --- |
| `riscv-zfa-fminmax-h` | Half-precision `fminm.h` and `fmaxm.h` results and exception flags |
| `riscv-zfa-fcvtmod-w-d` | Modular conversion, sign extension and exception flags for `fcvtmod.w.d` |

Run `make` in this directory with a RISC-V GNU toolchain that supports Zfh
and Zfa. The default compiler is `riscv64-unknown-elf-gcc`. To use a Linux
cross-compiler, run `make CROSS_COMPILE=riscv64-linux-gnu-` instead.

The sources come from [gem5's half-precision test](https://github.com/gem5/gem5/blob/25d0cf4d0feeca7d60985be93d211cfa8c953397/tests/test-progs/riscv-zfa/src/fminmax-h.S)
and [gem5 PR #3966](https://github.com/gem5/gem5/pull/3966).
