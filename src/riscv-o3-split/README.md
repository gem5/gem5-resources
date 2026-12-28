# Scalar RISC-V O3 split accesses

`riscv-o3-split-suite` supplements the [RISC-V Architectural Certification
Tests](https://github.com/riscv/riscv-arch-test) with two gem5-specific
checks. The Svadu alias test uses aligned words. The Sv misaligned-page
tests check invalid superpage mappings. These tests need a valid mapping
where one access spans two nonadjacent physical pages, and they check
which path the O3 load/store queue takes.

Both ELFs run in machine mode with `MPRV` and `MPP=S` so that data
accesses use Sv39. The workloads enable misaligned accesses to RAM.
Virtual pages 1 and 4 map to `0x80010000`. Pages 2, 3 and 5 map to
`0x80030000`. All pages are 4 KiB.

* `riscv-o3-split-replay-run` stores a word at `0x3000` through a cold
  translation. A younger eight-byte load at `0x1ffc` has both translations
  cached. Only its second half aliases the store. The load must replay
  and return `0x1122334455667788`.
* `riscv-o3-split-forward-run` holds up commit with dependent divides.
  An eight-byte store at `0x1ffc` supplies the upper word to a load at
  `0x3000` and both halves to a load at `0x4ffc`. The expected results
  are `0x11223344` and `0x1122334455667788`, respectively.

The ELFs exit through semihosting with status zero on success and one
on a mismatch or unexpected trap. The gem5 TestLib tests also check
the O3 memory ordering and store forwarding counters.

## Rebuild and run

With GNU Make, Clang and LLD 22.1.8, and Python 3 on PATH, run the
following from this directory. No RISC-V sysroot is needed.

```sh
make
python3 resources.py
export GEM5_RESOURCE_JSON="$PWD/build/local.json"
```

The build creates `build/elfs/replay.elf` and `build/elfs/forward.elf`.
The catalogs in `build/local.json` and `build/resources.json` use local
and distribution URLs, respectively. Each workload pins its own binary
at version `1.0.0`. From the gem5 repository root, run for example

```sh
build/ALL/gem5.opt \
    tests/gem5/riscv-unittests/riscv_baremetal/configs/riscv_baremetal.py \
    --cpu=o3 --max-insts=100000 --workload riscv-o3-split-replay-run 1.0.0
```

The [BSD 3-Clause license](LICENSE) is included in the non-allocated
`.license` section of each ELF.
