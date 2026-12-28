# RV64 page table tests for gem5

This directory builds `riscv-mmu-act-suite` version `1.0.0`
for gem5's `tests/gem5/riscv-unittests/riscv_baremetal/test_mmu.py`.
It contains 33 workloads, each with its own scalar RV64 ELF.
The tests cover Sv39, Sv48, Sv57, PMP checks during page walks,
Svnapot, Svade, Svadu and Sv39x4 two-stage translation. They are a
subset of the [RISC-V Architectural Certification Tests][act].

The [assembly](tests/priv) is copied unchanged from the
[privileged tests at the pinned ACT4 revision][priv]. The build checks
each file against that revision and uses its environment, linker script
and gem5 model macros.
ACT runs each signature generator on Sail, then builds the self-checking
ELF. See [NOTICE](NOTICE) and the included licenses for attribution.

## Build

Use LLVM 22.1.8 (`clang`, `ld.lld`, `llvm-objdump`, `llvm-objcopy`),
[Sail 0.17.1][sail] (`sail_riscv_sim`), Git and `uv` on PATH.
The ACT lockfile pins the Python packages. From this directory run

```sh
export MMU="$PWD"
work=$(mktemp -d)
git init -q "$work"
cd "$work"
git fetch --depth=1 https://github.com/riscv/riscv-arch-test.git \
    5cea4c08876c1844c827a878987c8d2f8b8cd305
git checkout -q --detach FETCH_HEAD
uv run --frozen --package act python "$MMU/build.py"
ls "$MMU/build/elfs"
```

## Resources

The build writes one standalone ELF per source into `build/elfs/`. Each
ELF carries the upstream notices and both licenses in a non-allocated
`.license` section. Inspect it with `llvm-readelf -p .license <elf>`.

`build/resources.json` contains the proposed public records in dependency
order. Each binary has a separate URL, size and MD5. A workload pins
that binary and supplies the ISA profile and extensions for gem5's
`riscv_baremetal.py` configuration. The suite pins all 33 workloads and
groups them by test family and translation mode. A timing repeat uses
the same workload as the atomic run. All IDs start at version `1.0.0`.

For example, the invalid-PTE binary has ID
`riscv-mmu-act-sv-sv39-invalid-pte-smode`. Its workload adds `-run`.
The workload function `set_bare_metal_workload` is provided by the
bare-metal test configuration. It requires full-system operation.

For local runs, point gem5 to the generated catalog with file URLs.

```sh
export GEM5_RESOURCE_JSON="$MMU/build/local.json"
```

To inspect the suite inside gem5 and fetch a single member, use

```python
from gem5.resources.resource import obtain_resource

suite = obtain_resource("riscv-mmu-act-suite", resource_version="1.0.0")
guest_tests = suite.with_input_group("hypervisor")
workload = next(iter(guest_tests))
binary = workload.get_parameters()["binary"]
print(workload.get_id(), binary.get_local_path())
```

When publishing, upload each binary to its versioned URL, register the
binary records, then the workloads, then the suite. Keep generated
catalogs and ELFs out of source control.

## Reference configuration

The pinned gem5 ACT configuration uses privileged ISA 1.11. The build
selects 1.13 for `menvcfg`, enables Svade and Svadu and removes the vector
extensions from both UDB and Sail, including vector startup code. It uses
three reference configurations for the ordinary tests, H tests and the
Svnapot-disabled test. They model the features used by these tests only.

For H, the build reuses the RV64 Rocket configuration's H parameters,
sets gem5's VMID width and delegation bits and uses no external guest
interrupt files. Sail emits zero transformed instructions for final
faults. The tests retain the upstream trap handlers and checks.

[act]: https://github.com/riscv/riscv-arch-test
[priv]: https://github.com/riscv/riscv-arch-test/tree/5cea4c08876c1844c827a878987c8d2f8b8cd305/tests/priv
[sail]: https://github.com/riscv/sail-riscv/releases/tag/0.17.1
