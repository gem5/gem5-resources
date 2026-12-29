# Linux SE syscall regression guests

This directory builds three static, 64-bit Linux guests for the
gem5/gem5 TestLib suite at tests/gem5/se_mode/syscalls.
The source is versioned here. Publish the three binaries as resource IDs
x86-se-syscalls, arm-se-syscalls, and riscv-se-syscalls, each at
version 3.0.0. No source resource is needed.

Run make on a Linux host with x86_64-linux-gnu-gcc,
aarch64-linux-gnu-gcc, and riscv64-linux-gnu-gcc. The Makefile uses
static linking and strips the binaries. To run before publication, generate
a local catalog with python3 local_catalog.py > build/local.json, then
set GEM5_RESOURCE_JSON to the absolute path of that catalog. The catalog
uses file URLs to the locally built binaries and their MD5 hashes.

The guests check return values, errno, and guest-visible effects for
the following operations:

- Files and paths: openat, close, read, write, pread64, pwrite64,
  readv, writev, lseek, fstat, fstatat, ftruncate, faccessat, fcntl,
  dup, mkdirat, symlinkat, readlinkat, renameat, and unlinkat.
- Memory: mmap, munmap, mremap, and brk.
- Time and usage: clock_gettime, gettimeofday, and getrusage.
- Identity and synchronization: uname, getcwd, getpid, getppid,
  getuid, geteuid, getgid, getegid, gettid, tgkill, futex, and pipe2.
  x86-64 and RV64 also exercise socketpair.

For a native Linux reference run, pass one unused absolute file path
in a private temporary directory as the only argument. The reference
checks include zero and invalid vector counts, partial reads across
buffers, EOF, and preservation of bytes outside the returned range.
RV64 Linux uses renameat2 with zero flags for the directory rename.

TestLib passes a second argument, `--se`. This also checks the process
IDs configured by the launcher and the SE accounting model. SE charges
simulated CPU time to user time alone and returns zero thread counters
as specified in [gem5 PR #3796](https://github.com/gem5/gem5/pull/3796).
These accounting expectations do not apply on Linux. RV64 SE currently
uses the legacy renameat entry at 38, which Linux RV64 does not expose.

Each guest now exercises the fixed-destination mremap check, vectored
reads and writes, pipes, and relative openat paths using directory
descriptors without a trailing slash. These cases guard the simulator
fixes in [gem5 PR #4015](https://github.com/gem5/gem5/pull/4015).
The test runs each guest once on an atomic core and requires
build/ALL/gem5.opt.

The tests cover common operations, not every syscall or every branch in
the handlers. Coverage percentages require an instrumented gem5 run.
