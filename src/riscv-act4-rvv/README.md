# RISC-V vector instruction tests

The `riscv-rvv-act-suite` version `2.0.0` contains 19 RV64
ACT4 workloads. Each workload names one self-checking ELF. Nine of these
binaries were published with suite version `1.0.0`, and ten are new.
The earlier suite and its binaries remain available. The
`riscv-rvv-memory-suite` version `1.0.0` contains two scalar-checked
memory fault regressions. All 21 workloads use the bare-metal runner in
[gem5 PR #4016][runner].

## Provenance

The 19 selected assembly files are unchanged outputs of the [ACT4
generator][act] at revision
`5cea4c08876c1844c827a878987c8d2f8b8cd305`. The build uses
that revision's `config/gem5/gem5-rv64-max` configuration and Sail
RISC-V 0.17.1 for independent expected signatures. The ELFs carry
[ACT4 notices](NOTICE), [Apache-2.0](COPYING.APACHE), and
[BSD-3-Clause](COPYING.BSD) in a non-allocated `.license` section.
The two assembly regressions in `regressions/` are BSD-3-Clause and
check architectural outcomes using scalar instructions.

Four additional generated ACT4 sources are in `known-failures/`.
Two-field ordered and unordered indexed loads and stores build with
Sail signatures but fail on gem5 at active element zero. They are
preserved for the simulator fix and excluded from the published suite.
The failing ELFs are never represented as passing coverage.

## Build

From the gem5-resources root, install LLVM 22 with `ld.lld`,
Sail RISC-V 0.17.1, and Python, then use a fresh output directory.

```sh
git clone -b act4 https://github.com/riscv/riscv-arch-test.git riscv-arch-test
git -C riscv-arch-test checkout 5cea4c08876c1844c827a878987c8d2f8b8cd305
python3 -m venv act4-venv
act4-venv/bin/pip install -e riscv-arch-test/framework \
  -e riscv-arch-test/generators/testgen \
  -e riscv-arch-test/generators/coverage
python3 src/riscv-act4-rvv/build.py \
  --act4 riscv-arch-test \
  --act act4-venv/bin/act \
  --clang /path/to/clang \
  --objdump /path/to/llvm-objdump \
  --objcopy /path/to/llvm-objcopy \
  --sail /path/to/sail_riscv_sim
```

To regenerate ACT4 candidate assembly, run
`act4-venv/bin/testgen riscv-arch-test/testplans -o generated-tests
--extensions Zve32x,Zve64x`. The build uses the checked-in snapshot in
`tests/`, listed by `selected-tests.txt`. It writes 21 ELFs,
`SHA256SUMS`, a distribution catalog, and a local catalog to `build/`.
Check the reference digests from the build directory with
`shasum -a 256 -c SHA256SUMS`.

## Running

Set `GEM5_RESOURCE_JSON` to the absolute path of `build/local.json`,
then use gem5's TestLib suite discovery.

```sh
cd gem5/tests
./main.py list gem5/riscv-unittests/riscv_baremetal -q --suites |
    grep '/test_rvv.py:'
```

The 19 ACT4 workloads cover six unit-stride segmented, four strided,
two strided segmented, four indexed, one arithmetic, and two reduction
instructions. The fault-only-first ACT4 case uses valid memory. The
gem5 ACT4 profile leaves the fault address macro undefined, so three
conditional fault injection cases in that generated source are
omitted. The `segmented-ff` regression checks an element-zero access
fault, a later suppressed fault, the resulting `vl`, and loaded data.
The `masked-index-stride` regression checks that masked-off strided
and indexed accesses to a PMP-protected page do not fault, and that
the same page faults when accessed.

The passing selection is based on execution of each ELF on gem5's
atomic CPU with VLEN 256 and ELEN 64. It is measured instruction
behavior in these ELFs, not complete coverage of the ACT4 testplans.
The protected-page `masked-segment` reproducer is retained in
`regressions/` and currently fails on gem5 when a fully masked
`vlseg2e8.v` takes a load access fault on the protected page. The
preceding fully masked `vsseg2e8.v` completes.

[act]: https://github.com/riscv/riscv-arch-test/tree/5cea4c08876c1844c827a878987c8d2f8b8cd305/generators/testgen
[runner]: https://github.com/gem5/gem5/pull/4016
