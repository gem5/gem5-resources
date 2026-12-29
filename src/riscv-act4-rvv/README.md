# RISC-V ACT4 vector instruction tests

`riscv-rvv-act-suite` version `1.0.0` contains nine RV64 workloads.
Each workload pins a separate self-checking ELF for the shared
`riscv_baremetal.py` runner in [gem5 PR #4016][runner].
The 19 catalog records comprise nine binaries, nine workloads and one suite.

## Provenance and licenses

The nine assembly files are unchanged outputs of the [ACT4 generator][act]
at revision `5cea4c08876c1844c827a878987c8d2f8b8cd305`.
The build uses that revision's `config/gem5/gem5-rv64-max` model macros,
linker script, UDB and Sail configuration. ACT4 runs a signature ELF on
Sail and embeds the reference results in the final self-checking ELF.

Each ELF includes [NOTICE](NOTICE), [Apache-2.0](COPYING.APACHE) and
[BSD-3-Clause](COPYING.BSD) in a non-allocated `.license` section.
The catalog generator follows [gem5-resources PR #94][mmu].

## Build

Run from the gem5-resources root with LLVM 22 (including `ld.lld`),
Sail RISC-V 0.17.1 and Python installed. Use a fresh output directory.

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

To regenerate the upstream assembly candidates from the pinned testplans,
run `act4-venv/bin/testgen riscv-arch-test/testplans -o generated-tests
--extensions Zve32x,Zve64x`. The checked-in nine files are the selected
generated snapshot. `selected-tests.txt` identifies them and the build uses
those checked-in files as its inputs.

The build writes the stripped ELFs to `src/riscv-act4-rvv/build/bin/`.
From that directory run `shasum -a 256 -c ../../SHA256SUMS` to check the
reference hashes. The build also writes a proposed distribution catalog
to `build/resources.json` and a local catalog to `build/local.json`.

## Running locally

From the gem5-resources root set

```sh
export GEM5_RESOURCE_JSON="$PWD/src/riscv-act4-rvv/build/local.json"
```

From the gem5 checkout with `build/ALL/gem5.opt` built, select the
RVV workload UIDs. The local catalog contains only the RVV suite.

```sh
cd tests
cache=$(mktemp -d)
./main.py list gem5/riscv-unittests/riscv_baremetal -q --suites |
    grep '/test_rvv.py:' |
    while read -r uid
    do
        ./main.py run --uid "$uid" --skip-build --bin-path "$cache" || exit 1
    done
```

Inside gem5, select workloads by extension or instruction family.

```python
from gem5.resources.resource import obtain_resource

suite = obtain_resource("riscv-rvv-act-suite", resource_version="1.0.0")
for workload in suite.with_input_group("segmented-load"):
    print(workload.get_id(), workload.get_parameters()["binary"].get_id())
```

The extension groups are `zve32x` (seven) and `zve64x` (two).
There are four segmented loads, two segmented stores, two reductions and
one arithmetic workload. The `fault-only-first` group selects one of
the four loads. The profile and extensions come from `gem5_isa.json`.
The runner's defaults match VLEN 256, ELEN 64 and MSU privilege modes.

The selected sources include masking, tail policies and EMUL >= 2 with
VL below VLMAX. The gem5 ACT4 profile omits the fault address macro,
so the fault-only-first ELF excludes conditional fault injection cases.
This subset does not measure full testplan coverage.

[act]: https://github.com/riscv/riscv-arch-test/tree/5cea4c08876c1844c827a878987c8d2f8b8cd305/generators/testgen
[runner]: https://github.com/gem5/gem5/pull/4016
[mmu]: https://github.com/gem5/gem5-resources/pull/94
