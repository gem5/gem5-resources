# Linux SE syscall regression guests

This directory builds three static, 64-bit Linux guests for the
gem5/gem5 TestLib suite at tests/gem5/se_mode/syscalls.
The source is versioned here. Publish the three binaries as resource IDs
x86-se-syscalls, arm-se-syscalls, and riscv-se-syscalls, each at
version 1.0.0. No source resource is needed.

Run make on a Linux host with x86_64-linux-gnu-gcc,
aarch64-linux-gnu-gcc, and riscv64-linux-gnu-gcc. The Makefile uses
static linking and strips the binaries. To run before publication, generate
a local catalog with python3 local_catalog.py > build/local.json, then
set GEM5_RESOURCE_JSON to the absolute path of that catalog. The catalog
uses file URLs to the locally built binaries and their MD5 hashes.

The guests check return values, errno, and guest-visible effects for
39 distinct Linux syscall entry points across these common areas:

- Files and paths: openat, close, read, write, pread64, pwrite64,
  readv, writev, lseek, fstat, fstatat, ftruncate, faccessat, fcntl,
  dup, mkdirat, symlinkat, readlinkat, renameat, and unlinkat.
- Memory: mmap, munmap, mremap, and brk.
- Time and usage: clock_gettime, gettimeofday, and getrusage.
- Identity and synchronization: uname, getcwd, getpid, getppid,
  getuid, geteuid, getgid, getegid, gettid, tgkill, futex, and pipe2.

The test runs each guest once on an atomic core and requires
build/ALL/gem5.opt.

RV64 SE does not dispatch readv, and AArch64 SE does not dispatch
pipe2. Those operations run only on the guests with handlers. RV64 SE
also defines MREMAP_FIXED as 0x20, while Linux guests use 0x2.
The normal RV64 suite omits only the fixed-destination check so other
regressions remain visible. The check itself remains in syscalls.c.
To reproduce this defect, run the RV64 binary with an additional fixed
argument through the TestLib configuration. It currently fails at the
misaligned fixed-destination assertion.

For a local reproduction after building the guests and generating the
catalog, run the following from the gem5 checkout in a Linux environment:

    GEM5_RESOURCE_JSON=/absolute/path/to/build/local.json \
      build/ALL/gem5.opt tests/gem5/se_mode/syscalls/configs/run.py \
      riscv --fixed

A second SE defect affects all three guests. Relative openat joins the
directory descriptor's saved path and the filename without a separator.
The normal suite opens the directory using a trailing slash, then tests
relative openat and renameat through that descriptor. Use --relative to
reproduce the no-slash failure. The guest checks that the created file is
visible at the expected path and currently fails with ENOENT.

The tests cover common operations, not every syscall or every branch in
the handlers. Coverage percentages require an instrumented gem5 run.
