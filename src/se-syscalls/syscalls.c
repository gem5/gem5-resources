/*
 * Copyright (c) 2026 The Regents of The University of California
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met: redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer;
 * redistributions in binary form must reproduce the above copyright
 * notice, this list of conditions and the following disclaimer in the
 * documentation and/or other materials provided with the distribution;
 * neither the name of the copyright holders nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/utsname.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

_Static_assert(sizeof(long) == 8, "Requires a 64-bit Linux ABI");

static int se_mode;

#define CHECK(expr)                                                         \
    do {                                                                    \
        if (!(expr)) {                                                      \
            fprintf(stderr, "%s:%d: %s failed (errno=%d)\n",                 \
                    __func__, __LINE__, #expr, errno);                      \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while (0)

#define EXPECT_ERROR(call, error)                                           \
    do {                                                                    \
        errno = 0;                                                          \
        CHECK((call) == -1 && errno == (error));                            \
    } while (0)

static void
check_remap(void)
{
    const size_t page = sysconf(_SC_PAGESIZE);
    const size_t len = page + 1;
    const int flags = MAP_PRIVATE | MAP_ANONYMOUS;
    unsigned char *p = mmap(NULL, len, PROT_READ | PROT_WRITE, flags, -1, 0);
    CHECK(p != MAP_FAILED);
    p[0] = 11;
    p[page - 1] = 22;
    p[2 * page - 1] = 33;

    EXPECT_ERROR(syscall(SYS_mremap, p, 0, len, 0), EINVAL);
    EXPECT_ERROR(syscall(SYS_mremap, p, len, 0, 0), EINVAL);
    // The first size whose page rounding would wrap to zero.
    const size_t overflow = SIZE_MAX - page + 2;
    EXPECT_ERROR(syscall(SYS_mremap, p, overflow, len, 0), EINVAL);
    EXPECT_ERROR(syscall(SYS_mremap, p, len, overflow, 0), EINVAL);
    EXPECT_ERROR(syscall(SYS_mremap, p + 1, len, len, 0), EINVAL);
    EXPECT_ERROR(syscall(SYS_mremap, p, len, len,
                         MREMAP_MAYMOVE | MREMAP_FIXED, p + 1), EINVAL);
    CHECK(p[0] == 11 && p[page - 1] == 22 && p[2 * page - 1] == 33);

    // Both lengths round to two pages. This must not require MAYMOVE.
    CHECK(mremap(p, len, 2 * page - 1, 0) == p);
    CHECK(p[2 * page - 1] == 33);

    const size_t grown = 2 * page + 1;
    unsigned char *q = mremap(p, len, grown, MREMAP_MAYMOVE);
    CHECK(q != MAP_FAILED && (uintptr_t)q % page == 0);
    CHECK(q[0] == 11 && q[page - 1] == 22 && q[2 * page - 1] == 33);
    CHECK(q[2 * page] == 0 && q[3 * page - 1] == 0);
    volatile unsigned char *last = q + 3 * page - 1;
    *last = 44;
    CHECK(*last == 44);
    CHECK(mremap(q, grown, len, 0) == q);
    CHECK(q[0] == 11 && q[page - 1] == 22 && q[2 * page - 1] == 33);
    // The rounded-off page is now available. Reclaim it and make sure
    // a subsequent in-place expansion cannot overwrite its contents.
    unsigned char *guard = mmap(q + 2 * page, page, PROT_READ | PROT_WRITE,
                                flags, -1, 0);
    CHECK(guard == q + 2 * page && guard[page - 1] == 0);
    guard[0] = 55;
    EXPECT_ERROR(syscall(SYS_mremap, q, len, grown, 0), ENOMEM);
    CHECK(guard[0] == 55 && q[2 * page - 1] == 33);

    // Move the original two pages to a separate, page-aligned address.
    unsigned char *dst = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE,
                              flags, -1, 0);
    CHECK(dst != MAP_FAILED);
    CHECK(munmap(dst, 2 * page) == 0);
    CHECK(mremap(q, len, len, MREMAP_MAYMOVE | MREMAP_FIXED, dst) == dst);
    CHECK(dst[0] == 11 && dst[page - 1] == 22 && dst[2 * page - 1] == 33);
    CHECK(guard[0] == 55);
    CHECK(munmap(dst, 2 * page) == 0);
    CHECK(munmap(guard, page) == 0);
}

static long
cpu_usec(void)
{
    struct timespec t;
    CHECK(syscall(SYS_clock_gettime, CLOCK_PROCESS_CPUTIME_ID, &t) == 0);
    return t.tv_sec * 1000000 + t.tv_nsec / 1000;
}

static void
check_accounting(const struct rusage *r)
{
    CHECK(r->ru_utime.tv_sec >= 0 && r->ru_stime.tv_sec >= 0);
    CHECK(r->ru_utime.tv_usec >= 0 && r->ru_utime.tv_usec < 1000000);
    CHECK(r->ru_stime.tv_usec >= 0 && r->ru_stime.tv_usec < 1000000);
    CHECK(r->ru_maxrss >= 0 && r->ru_minflt >= 0 && r->ru_majflt >= 0);
    CHECK(r->ru_inblock >= 0 && r->ru_oublock >= 0);
    CHECK(r->ru_nvcsw >= 0 && r->ru_nivcsw >= 0);
}

static void
check_usage(void)
{
    // Poison every field so a missing write cannot look like a valid zero.
    struct rusage usage;
    const struct rusage zero = {0};
    _Static_assert(sizeof(usage) == 18 * sizeof(long), "Linux rusage layout");
    memset(&usage, 0xa5, sizeof(usage));
    long before = cpu_usec();
    CHECK(syscall(SYS_getrusage, RUSAGE_SELF, &usage) == 0);
    long after = cpu_usec();
    check_accounting(&usage);
    CHECK(before >= 0 && after >= before);
    if (se_mode) {
        // SE charges simulated process time to user time alone.
        long used = usage.ru_utime.tv_sec * 1000000 + usage.ru_utime.tv_usec;
        CHECK(before > 0 && before <= used && used <= after);
        usage.ru_utime = zero.ru_utime;
        CHECK(memcmp(&usage, &zero, sizeof(usage)) == 0);
    }

    memset(&usage, 0xa5, sizeof(usage));
    CHECK(syscall(SYS_getrusage, RUSAGE_CHILDREN, &usage) == 0);
    CHECK(memcmp(&usage, &zero, sizeof(usage)) == 0);
    memset(&usage, 0xa5, sizeof(usage));
    CHECK(syscall(SYS_getrusage, RUSAGE_THREAD, &usage) == 0);
    check_accounting(&usage);
    // gem5 PR #3796 specifies zero accounting for this selector in SE.
    if (se_mode)
        CHECK(memcmp(&usage, &zero, sizeof(usage)) == 0);

    memset(&usage, 0xa5, sizeof(usage));
    const struct rusage original = usage;
    EXPECT_ERROR(syscall(SYS_getrusage, -2, &usage), EINVAL);
    CHECK(memcmp(&usage, &original, sizeof(usage)) == 0);
    EXPECT_ERROR(syscall(SYS_getrusage, 2, &usage), EINVAL);
    CHECK(memcmp(&usage, &original, sizeof(usage)) == 0);
}

static int
scratch_file(const char *path)
{
    int fd = openat(AT_FDCWD, path, O_CREAT | O_EXCL | O_RDWR, 0600);
    CHECK(fd >= 0);
    CHECK(unlinkat(AT_FDCWD, path, 0) == 0);
    return fd;
}

static void
check_vectors(const char *path)
{
    int fd = scratch_file(path);
    int copy = dup(fd);
    CHECK(copy >= 0 && copy != fd);

    // Make the last legal entry observable. Use a real extra entry so
    // a missing count check cannot accidentally access unmapped memory.
    enum { Limit = 1024 };
    static struct iovec many[Limit + 1];
    many[Limit - 1] = (struct iovec){"!", 1};
    many[Limit] = (struct iovec){"?", 1};
    CHECK(syscall(SYS_writev, fd, many, 0) == 0);
    EXPECT_ERROR(syscall(SYS_writev, fd, NULL, -1L), EINVAL);
    EXPECT_ERROR(syscall(SYS_writev, fd, NULL, Limit + 1), EINVAL);
    EXPECT_ERROR(syscall(SYS_writev, fd, many, Limit + 1), EINVAL);
    CHECK(lseek(copy, 0, SEEK_CUR) == 0);
    struct iovec out[] = {{"ab", 2}, {"", 0}, {"cdef", 4}};
    CHECK(syscall(SYS_writev, fd, out, 3) == 6);
    CHECK(syscall(SYS_writev, fd, many, Limit) == 1);
    CHECK(lseek(copy, 0, SEEK_CUR) == 7);
    CHECK(close(fd) == 0);
    EXPECT_ERROR(dup(fd), EBADF);
    EXPECT_ERROR(syscall(SYS_writev, fd, out, 3), EBADF);
    CHECK(lseek(copy, 0, SEEK_SET) == 0);

    char bytes[8] = ".......";
    struct iovec in[] = {{bytes, 1}, {bytes + 1, 0}, {bytes + 1, 5}};
    many[Limit - 1] = (struct iovec){bytes + 6, 1};
    many[Limit] = (struct iovec){bytes + 7, 1};
    EXPECT_ERROR(syscall(SYS_readv, fd, in, 3), EBADF);
    CHECK(syscall(SYS_readv, copy, many, 0) == 0);
    EXPECT_ERROR(syscall(SYS_readv, copy, NULL, -1L), EINVAL);
    EXPECT_ERROR(syscall(SYS_readv, copy, NULL, Limit + 1), EINVAL);
    EXPECT_ERROR(syscall(SYS_readv, copy, many, Limit + 1), EINVAL);
    CHECK(lseek(copy, 0, SEEK_CUR) == 0);
    CHECK(memcmp(bytes, ".......", 8) == 0);
    CHECK(syscall(SYS_readv, copy, in, 3) == 6);
    CHECK(memcmp(bytes, "abcdef.", 8) == 0);
    CHECK(syscall(SYS_readv, copy, many, Limit) == 1);
    CHECK(memcmp(bytes, "abcdef!", 8) == 0);
    CHECK(lseek(copy, 0, SEEK_CUR) == 7);

    // Cross-check the write against a scalar read. Leave three bytes
    // for a read ending in the middle of the second nonempty vector.
    CHECK(lseek(copy, 0, SEEK_SET) == 0);
    memset(bytes, '.', sizeof(bytes));
    CHECK(read(copy, bytes, 4) == 4 && memcmp(bytes, "abcd", 4) == 0);
    memset(bytes, '.', sizeof(bytes));
    struct iovec partial[] = {
        {bytes, 1}, {NULL, 0}, {bytes + 1, 4}, {bytes + 5, 3}
    };
    CHECK(syscall(SYS_readv, copy, partial, 4) == 3);
    CHECK(memcmp(bytes, "ef!.....", 8) == 0);
    CHECK(lseek(copy, 0, SEEK_CUR) == 7);
    memset(bytes, '#', sizeof(bytes));
    CHECK(syscall(SYS_readv, copy, partial, 4) == 0);
    CHECK(memcmp(bytes, "########", 8) == 0);
    CHECK(close(copy) == 0);
}

static void
check_stream(int reader, int writer)
{
    char data[6] = ".....";
    struct iovec in[] = {{data, 1}, {data + 1, 4}};
    CHECK(syscall(SYS_readv, reader, NULL, 0) == 0);
    CHECK(write(writer, "xyz", 3) == 3);
    CHECK(syscall(SYS_readv, reader, in, 2) == 3);
    CHECK(memcmp(data, "xyz..", sizeof(data)) == 0);
    CHECK(close(writer) == 0);
    CHECK(syscall(SYS_readv, reader, in, 2) == 0);
    CHECK(memcmp(data, "xyz..", sizeof(data)) == 0);
    CHECK(close(reader) == 0);
}

static void
check_pipe(void)
{
    int fds[2] = {-1, -1};
    CHECK(pipe2(fds, 0) == 0);
    CHECK(fds[0] >= 0 && fds[1] >= 0 && fds[0] != fds[1]);
    struct iovec out[] = {{"pi", 2}, {"pe", 2}};
    CHECK(syscall(SYS_writev, fds[1], out, 2) == 4);
    CHECK(close(fds[1]) == 0);
    char bytes[4];
    CHECK(read(fds[0], bytes, sizeof(bytes)) == 4);
    CHECK(memcmp(bytes, "pipe", 4) == 0);
    CHECK(read(fds[0], bytes, sizeof(bytes)) == 0);
    CHECK(close(fds[0]) == 0);

    CHECK(pipe2(fds, 0) == 0);
    EXPECT_ERROR(syscall(SYS_writev, fds[0], NULL, 0), EBADF);
    EXPECT_ERROR(syscall(SYS_readv, fds[1], NULL, 0), EBADF);
    struct iovec empty = {NULL, 0};
    CHECK(syscall(SYS_readv, fds[0], &empty, 1) == 0);
    check_stream(fds[0], fds[1]);

#if defined(__x86_64__) || defined(__riscv)
    // AArch64 SE has no socketpair handler.
    CHECK(syscall(SYS_socketpair, AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    check_stream(fds[0], fds[1]);
#endif
}


static void
check_file_basics(const char *path)
{
    struct stat st;
    EXPECT_ERROR(syscall(SYS_openat, AT_FDCWD, path, O_RDONLY, 0), ENOENT);
    int fd = syscall(SYS_openat, AT_FDCWD, path,
                     O_CREAT | O_EXCL | O_RDWR, 0600);
    CHECK(fd >= 0);
    CHECK((syscall(SYS_fcntl, fd, F_GETFL, 0) & O_ACCMODE) == O_RDWR);
    CHECK(syscall(SYS_write, fd, "abcd", 4) == 4);
    CHECK(syscall(SYS_lseek, fd, 0, SEEK_CUR) == 4);
    CHECK(syscall(SYS_pwrite64, fd, "Z", 1, 1) == 1);
    CHECK(syscall(SYS_lseek, fd, 0, SEEK_CUR) == 4);
    char bytes[8] = {0};
    CHECK(syscall(SYS_pread64, fd, bytes, 4, 0) == 4);
    CHECK(memcmp(bytes, "aZcd", 4) == 0);
    CHECK(syscall(SYS_lseek, fd, 0, SEEK_CUR) == 4);
    CHECK(syscall(SYS_lseek, fd, 0, SEEK_SET) == 0);
    CHECK(syscall(SYS_read, fd, bytes, 4) == 4);
    CHECK(memcmp(bytes, "aZcd", 4) == 0);
    CHECK(syscall(SYS_read, fd, bytes, 1) == 0);
    CHECK(syscall(SYS_fstat, fd, &st) == 0);
    CHECK(S_ISREG(st.st_mode) && st.st_size == 4);
    CHECK(syscall(SYS_newfstatat, AT_FDCWD, path, &st, 0) == 0);
    CHECK(S_ISREG(st.st_mode) && st.st_size == 4);
    CHECK(syscall(SYS_faccessat, AT_FDCWD, path, R_OK, 0) == 0);
    CHECK(syscall(SYS_ftruncate, fd, 8) == 0);
    CHECK(syscall(SYS_fstat, fd, &st) == 0 && st.st_size == 8);
    CHECK(syscall(SYS_pread64, fd, bytes, 4, 4) == 4);
    CHECK(bytes[0] == 0 && bytes[1] == 0 &&
          bytes[2] == 0 && bytes[3] == 0);

    unsigned char *map = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE, fd, 0);
    CHECK(map != MAP_FAILED);
    CHECK(memcmp(map, "aZcd", 4) == 0);
    CHECK(munmap(map, 4096) == 0);
    CHECK(syscall(SYS_close, fd) == 0);
    EXPECT_ERROR(syscall(SYS_read, fd, bytes, 1), EBADF);
    CHECK(syscall(SYS_unlinkat, AT_FDCWD, path, 0) == 0);
    EXPECT_ERROR(syscall(SYS_faccessat, AT_FDCWD, path, F_OK, 0), ENOENT);
}


static void
check_paths(const char *path)
{
    char dir[4096];
    char item[4096], alias[4096], moved[4096];
    CHECK((size_t)snprintf(dir, sizeof(dir), "%s-dir", path) < sizeof(dir));
    CHECK((size_t)snprintf(item, sizeof(item), "%s/item", dir) < sizeof(item));
    CHECK((size_t)snprintf(alias, sizeof(alias), "%s/alias", dir) < sizeof(alias));
    CHECK((size_t)snprintf(moved, sizeof(moved), "%s/moved", dir) < sizeof(moved));
    CHECK(syscall(SYS_mkdirat, AT_FDCWD, dir, 0700) == 0);
    int dfd = syscall(SYS_openat, AT_FDCWD, dir,
                      O_RDONLY | O_DIRECTORY, 0);
    CHECK(dfd >= 0);
    int fd = syscall(SYS_openat, dfd, "item",
                     O_CREAT | O_EXCL | O_RDWR, 0600);
    CHECK(fd >= 0);
    CHECK(syscall(SYS_write, fd, "ok", 2) == 2);
    CHECK(syscall(SYS_close, fd) == 0);
    CHECK(syscall(SYS_symlinkat, item, AT_FDCWD, alias) == 0);
    char target[4096] = {0};
    long n = syscall(SYS_readlinkat, AT_FDCWD, alias,
                     target, sizeof(target));
    CHECK(n > 0 && (size_t)n == strlen(item) &&
          memcmp(target, item, (size_t)n) == 0);
    struct stat st;
    CHECK(syscall(SYS_newfstatat, AT_FDCWD, item, &st, 0) == 0);
#ifdef SYS_renameat
    CHECK(syscall(SYS_renameat, dfd, "item", dfd, "moved") == 0);
#else
    // RV64 Linux uses renameat2. SE exposes the legacy entry instead.
    if (se_mode)
        CHECK(syscall(38, dfd, "item", dfd, "moved") == 0);
    else
        CHECK(syscall(SYS_renameat2, dfd, "item", dfd, "moved", 0) == 0);
#endif
    EXPECT_ERROR(syscall(SYS_openat, dfd, "item", O_RDONLY, 0), ENOENT);
    fd = syscall(SYS_openat, dfd, "moved", O_RDONLY, 0);
    CHECK(fd >= 0);
    char bytes[2];
    CHECK(syscall(SYS_read, fd, bytes, sizeof(bytes)) == 2);
    CHECK(memcmp(bytes, "ok", sizeof(bytes)) == 0);
    CHECK(syscall(SYS_close, fd) == 0);
    CHECK(syscall(SYS_unlinkat, dfd, "moved", 0) == 0);
    CHECK(syscall(SYS_unlinkat, AT_FDCWD, alias, 0) == 0);
    CHECK(syscall(SYS_close, dfd) == 0);
    CHECK(syscall(SYS_unlinkat, AT_FDCWD, dir, AT_REMOVEDIR) == 0);
}

static void
check_identity_and_time(void)
{
    struct utsname name;
    CHECK(syscall(SYS_uname, &name) == 0);
    CHECK(strcmp(name.sysname, "Linux") == 0);
#if defined(__aarch64__)
    CHECK(strcmp(name.machine, "aarch64") == 0);
#elif defined(__x86_64__)
    CHECK(strcmp(name.machine, "x86_64") == 0);
#elif defined(__riscv)
    CHECK(strcmp(name.machine, "riscv64") == 0);
#endif
    CHECK(syscall(SYS_getuid) >= 0);
    CHECK(syscall(SYS_geteuid) >= 0);
    CHECK(syscall(SYS_getgid) >= 0);
    CHECK(syscall(SYS_getegid) >= 0);
    CHECK(syscall(SYS_getppid) >= 0);
    if (se_mode) {
        // The launcher supplies distinct IDs to catch swapped fields.
        CHECK(syscall(SYS_getuid) == 1011);
        CHECK(syscall(SYS_geteuid) == 1012);
        CHECK(syscall(SYS_getgid) == 1021);
        CHECK(syscall(SYS_getegid) == 1022);
        CHECK(syscall(SYS_getppid) == 42);
    }

    char cwd[4096] = {0};
    EXPECT_ERROR(syscall(SYS_getcwd, cwd, 1), ERANGE);
    long n = syscall(SYS_getcwd, cwd, sizeof(cwd));
    CHECK(n > 1 && (size_t)n <= sizeof(cwd) && cwd[0] == '/' &&
          cwd[n - 1] == 0);
    char exe[4096] = {0};
    n = syscall(SYS_readlinkat, AT_FDCWD, "/proc/self/exe",
                exe, sizeof(exe));
    CHECK(n > 0 && (size_t)n < sizeof(exe) && exe[0] == '/');

    struct timespec mono, real;
    EXPECT_ERROR(syscall(SYS_clock_gettime, 0x7fffffff, &mono), EINVAL);
    CHECK(syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &mono) == 0);
    CHECK(syscall(SYS_clock_gettime, CLOCK_REALTIME, &real) == 0);
    CHECK(mono.tv_sec >= 0 && mono.tv_nsec >= 0 &&
          mono.tv_nsec < 1000000000);
    CHECK(real.tv_sec > 0 && real.tv_nsec >= 0 &&
          real.tv_nsec < 1000000000);
    struct timeval now;
    CHECK(syscall(SYS_gettimeofday, &now, NULL) == 0);
    CHECK(now.tv_sec > 0 && now.tv_usec >= 0 &&
          now.tv_usec < 1000000);
    struct timespec later;
    CHECK(syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &later) == 0);
    CHECK(later.tv_sec > mono.tv_sec ||
          (later.tv_sec == mono.tv_sec && later.tv_nsec >= mono.tv_nsec));
    CHECK(syscall(SYS_clock_gettime, CLOCK_REALTIME, &later) == 0);
    long wall_us = now.tv_sec * 1000000 + now.tv_usec;
    CHECK(real.tv_sec * 1000000 + real.tv_nsec / 1000 <= wall_us);
    CHECK(wall_us <= later.tv_sec * 1000000 + later.tv_nsec / 1000);
    CHECK(syscall(SYS_brk, 0) > 0);
}
static void
check_process(void)
{
    long pid = syscall(SYS_getpid);
    long tid = syscall(SYS_gettid);
    CHECK(pid > 0 && pid == tid);
    CHECK(syscall(SYS_tgkill, pid, tid, 0) == 0);
    EXPECT_ERROR(syscall(SYS_tgkill, pid + 1, tid, 0), ESRCH);
    EXPECT_ERROR(syscall(SYS_tgkill, pid, tid + 1, 0), ESRCH);

    // A mismatched value must return immediately, without a second thread.
    int word = 7;
    EXPECT_ERROR(syscall(SYS_futex, &word, FUTEX_WAIT_PRIVATE, 8,
                         NULL, NULL, 0), EAGAIN);
    CHECK(syscall(SYS_futex, &word, FUTEX_WAKE_PRIVATE, 1,
                  NULL, NULL, 0) == 0);
    CHECK(word == 7);
}

int
main(int argc, char **argv)
{
    CHECK(argc == 2 || (argc == 3 && strcmp(argv[2], "--se") == 0));
    se_mode = argc == 3;
    check_remap();
    check_usage();
    check_vectors(argv[1]);
    check_file_basics(argv[1]);
    check_paths(argv[1]);
    check_identity_and_time();
    check_pipe();
    check_process();
    puts("SE syscalls: PASS");
    return EXIT_SUCCESS;
}
