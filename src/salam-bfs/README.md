---
title: SALAM breadth-first search
layout: default
permalink: resources/salam-bfs
shortdoc: Run breadth-first search on a SALAM accelerator.
author: ["Akanksha Chaudhari", "Matt Sinclair"]
---

Breadth-first search (BFS) finds how many edges it takes to reach each node
from a starting node. In this example, the Arm host starts the `top` kernel.
`top` uses DMA to move the graph into local memory, starts the `bfs` kernel,
and copies the results back. The host runs BFS on the CPU and checks every
node's level and the number of nodes at each level.

The main files are under `src/bfs/`.

- `sw/main.cpp` sets up the graph, starts the accelerator, and checks the
  results.
- `hw/top.c` moves data and starts `hw/bfs.c`, which traverses the graph.
- `config.yml` describes the accelerators, local memory, and timing.

## Build

Use a gem5 checkout with SALAM support from
[gem5 PR #2429](https://github.com/gem5/gem5/pull/2429). Build gem5 with
LLVM 18 and `--with-salam`.

```sh
export M5_PATH=/path/to/gem5
cd "$M5_PATH"
LLVM_CONFIG=/usr/bin/llvm-config-18 scons build/ARM/gem5.opt --with-salam
```

To build BFS from source, install Clang 18, Python with PyYAML, GNU Make, and
the Arm bare-metal GCC and G++ toolchain with newlib. Run these commands
from `gem5-resources/src/salam-bfs`.

```sh
export ACC_BENCH_PATH="$PWD/src"
"$M5_PATH/util/SALAM-tools/SALAM-Configurator/systembuilder.py" \
    --sys-name bfs --bench-path bfs
make -C src/bfs
```

The configurator generates the address header from `config.yml`. Make
compiles the host to `sw/main.elf` and the two kernels to `hw/top.ll` and
`hw/bfs.ll`. Use `make -C src/bfs clean` to remove those build files.

## Run

Set `BFS_DIR` to `src/bfs` after building, or to the directory where you
extracted the prebuilt BFS bundle. Both contain the host ELF, kernel IR,
and `config.yml`.

```sh
BFS_DIR="$PWD/src/bfs"
"$M5_PATH/build/ARM/gem5.opt" -d m5out-bfs -re \
    "$M5_PATH/configs/example/gem5_library/salam/arm-baremetal-salam.py" \
    --binary "$BFS_DIR/sw/main.elf" --accpath "$BFS_DIR"
tail -n 1 m5out-bfs/board.terminal
```

The terminal should say `Check Passed`. The run exits through `m5_exit`.

See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) for
the license and original credits.
