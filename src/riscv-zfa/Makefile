# SPDX-License-Identifier: BSD-3-Clause

CROSS_COMPILE ?= riscv64-unknown-elf-
PROGRAMS := fminmax-h fcvtmod-w-d

.PHONY: all clean
all: $(PROGRAMS)

fminmax-h: ARCH := rv64gc_zfh
fcvtmod-w-d: ARCH := rv64gc_zfa

$(PROGRAMS): %: %.S
	$(CROSS_COMPILE)gcc -march=$(ARCH) -mabi=lp64d -nostdlib -static \
	    -Wl,--build-id=none,-s -o $@ $<

clean:
	$(RM) $(PROGRAMS)
