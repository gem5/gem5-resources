# Copyright (c) 2026 The Regents of The University of California
# SPDX-License-Identifier: BSD-3-Clause

CLANG ?= clang
FLAGS = --target=riscv64-unknown-elf -march=rv64im_zicsr -mabi=lp64 \
        -fuse-ld=lld -nostdlib -Wl,-Ttext=0x80000000,-N

.PHONY: all
all: build/elfs/replay.elf build/elfs/forward.elf

build/elfs/replay.elf: FLAGS += -DREPLAY
build/elfs/%.elf: split.S LICENSE
	@mkdir -p $(@D)
	$(CLANG) $(FLAGS) $< -o $@
