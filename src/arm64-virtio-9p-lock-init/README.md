# AArch64 init for the VirtIO 9P checkpoint test

The [VirtIO 9P checkpoint test](https://github.com/gem5/gem5/pull/3176)
boots Linux with this program as `/sbin/init` on a 9P root filesystem.
The host holds a write lock on `/locktest/lock`. While the parent waits
for that lock, the child takes a checkpoint and creates
`/locktest/checkpointed`. The host creates `/locktest/released` before
unlocking the file. The parent checks for that marker after acquiring
the lock and reports success or failure through gem5's m5 operations.

## Building the binary

Version `1.0.0` uses the guest program from
[gem5 commit 3d2b6f0108](https://github.com/gem5/gem5/blob/3d2b6f0108d4ddd27e347f2df9ffb8e9d27ab98b/tests/gem5/virtio_9p_tests/guest/lock_init.c)
and the m5 headers and assembly from the same revision. Set `GEM5` to
the path to that gem5 checkout. From this directory, run the following
with an AArch64 Linux GCC toolchain and static libc installed.

```sh
aarch64-linux-gnu-gcc -static -O2 -Wall -I"$GEM5/include" \
    -o arm64-virtio-9p-lock-init lock_init.c \
    "$GEM5/util/m5/src/abi/arm64/m5op.S"
```

The published binary was built with GCC 15.2.0 on Ubuntu 26.04.
The source license and copyright notice are in [lock_init.c](lock_init.c).

## Installing the resource in a guest root

With `root` pointing to the test's prepared root directory and `sbin`
already created, the gem5 configuration can install the binary as follows.

```python
import os
import shutil

from gem5.resources.resource import obtain_resource

init = obtain_resource("arm64-virtio-9p-lock-init", resource_version="1.0.0")
dest = os.path.join(root, "sbin", "init")
shutil.copyfile(init.get_local_path(), dest)
os.chmod(dest, 0o755)
```
