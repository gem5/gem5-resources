/*
 * Copyright (c) 2026 Google LLC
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

#include <stdint.h>

#define CLINT_MTIME 0x0200BFF8UL
#define PLIC_BASE 0x0C000000UL
#define UART_BASE 0x10000000UL
#define UART_IER (UART_BASE + 1UL)
#define UART_IER_THRI 0x02U
#define UART_IRQ 10U

/* Legacy VirtIO MMIO RNG, used as a second PLIC interrupt source. */
#define RNG_BASE 0x10007000UL
#define RNG_IRQ 8U
#define VIRTIO_MMIO_GUEST_PAGE_SIZE 0x028UL
#define VIRTIO_MMIO_QUEUE_SEL 0x030UL
#define VIRTIO_MMIO_QUEUE_NUM_MAX 0x034UL
#define VIRTIO_MMIO_QUEUE_ALIGN 0x03CUL
#define VIRTIO_MMIO_QUEUE_PFN 0x040UL
#define VIRTIO_MMIO_QUEUE_NOTIFY 0x050UL
#define VIRTIO_MMIO_INTERRUPT_ACK 0x064UL
#define VIRTIO_MMIO_STATUS 0x070UL
#define VIRTIO_STATUS_ACK 1U
#define VIRTIO_STATUS_DRIVER 2U
#define VIRTIO_STATUS_DRIVER_OK 4U
#define VIRTQ_DESC_F_WRITE 2U
#define VIRTQ_PAGE_SIZE 4096UL
#define RNG_QUEUE_SIZE 16U

#define MIP_SSIP (1UL << 1)
#define MIP_SEIP (1UL << 9)
#define MIP_MEIP (1UL << 11)

#define PLIC_PRIO(src) (PLIC_BASE + 4UL * (src))
#define PLIC_PENDING(word) (PLIC_BASE + 0x1000UL + 4UL * (word))
#define PLIC_ENABLE(ctx, word)                                                \
    (PLIC_BASE + 0x2000UL + 0x80UL * (ctx) + 4UL * (word))
#define PLIC_THRESHOLD(ctx) (PLIC_BASE + 0x200000UL + 0x1000UL * (ctx))
#define PLIC_CLAIM(ctx) (PLIC_BASE + 0x200004UL + 0x1000UL * (ctx))

static uint8_t stack[4096] __attribute__((aligned(16), used));

struct virtq_desc
{
    uint64_t addr;
    uint32_t len;
    uint16_t flags;
    uint16_t next;
};

/*
 * Legacy virtqueue: the descriptor table and the available ring are in
 * the first page, and the used ring starts at the next page.
 */
static uint8_t rng_ring[2 * VIRTQ_PAGE_SIZE]
    __attribute__((aligned(VIRTQ_PAGE_SIZE)));
static uint8_t rng_buf[16];
static uint16_t rng_avail_idx;

static inline uint32_t
mmio_read32(uintptr_t addr)
{
    return *(volatile uint32_t *)addr;
}

static inline void
mmio_write32(uintptr_t addr, uint32_t val)
{
    *(volatile uint32_t *)addr = val;
}

static inline uint64_t
mmio_read64(uintptr_t addr)
{
    return *(volatile uint64_t *)addr;
}

static inline void
mmio_write8(uintptr_t addr, uint8_t val)
{
    *(volatile uint8_t *)addr = val;
}

static inline uint64_t
read_mip(void)
{
    uint64_t val;
    __asm__ volatile("csrr %0, mip" : "=r"(val));
    return val;
}

static inline void
set_mip(uint64_t bits)
{
    __asm__ volatile("csrs mip, %0" : : "r"(bits));
}

static inline void
clear_mip(uint64_t bits)
{
    __asm__ volatile("csrc mip, %0" : : "r"(bits));
}

static __attribute__((noreturn)) void
semihost_exit(uint64_t code)
{
    volatile uint64_t args[2] = {0x20026UL, code};
    register uint64_t a0 __asm__("a0") = 0x20UL;
    register uint64_t a1 __asm__("a1") = (uint64_t)args;
    __asm__ volatile(".option push\n"
                     ".option norvc\n"
                     "slli zero, zero, 0x1f\n"
                     "ebreak\n"
                     "srai zero, zero, 7\n"
                     ".option pop\n"
                     : "+r"(a0)
                     : "r"(a1)
                     : "memory");
    for (;;) {}
}

#define CHECK(cond, code)                                                     \
    do {                                                                      \
        if (!(cond)) {                                                        \
            semihost_exit(code);                                              \
        }                                                                     \
    } while (0)

/*
 * Wait for CLINT mtime (100 MHz => 10 ns/tick) to advance by `ticks`.
 * Used to wait past UART8250's 225 ns TX interrupt cooldown and the
 * PLIC 3-cycle input latency independently of CPU model speed.
 */
static void
wait_mtime(uint64_t ticks)
{
    uint64_t start = mmio_read64(CLINT_MTIME);
    while ((mmio_read64(CLINT_MTIME) - start) < ticks) {}
}

static void
uart_post(void)
{
    mmio_write8(UART_IER, UART_IER_THRI);
    wait_mtime(30);
}

static void
uart_clear(void)
{
    mmio_write8(UART_IER, 0);
    wait_mtime(5);
}

static uint32_t
plic_is_pending(uint32_t src)
{
    return (mmio_read32(PLIC_PENDING(src >> 5)) >> (src & 0x1F)) & 1U;
}

static void
plic_set_enable(uint32_t ctx, uint32_t src, int enable)
{
    uint32_t val = mmio_read32(PLIC_ENABLE(ctx, src >> 5));
    uint32_t bit = 1U << (src & 0x1F);
    val = enable ? (val | bit) : (val & ~bit);
    mmio_write32(PLIC_ENABLE(ctx, src >> 5), val);
}

static void
rng_setup(void)
{
    mmio_write32(RNG_BASE + VIRTIO_MMIO_STATUS, 0);
    mmio_write32(RNG_BASE + VIRTIO_MMIO_STATUS,
                 VIRTIO_STATUS_ACK | VIRTIO_STATUS_DRIVER);
    mmio_write32(RNG_BASE + VIRTIO_MMIO_GUEST_PAGE_SIZE, VIRTQ_PAGE_SIZE);
    mmio_write32(RNG_BASE + VIRTIO_MMIO_QUEUE_SEL, 0);
    mmio_write32(RNG_BASE + VIRTIO_MMIO_QUEUE_ALIGN, VIRTQ_PAGE_SIZE);
    mmio_write32(RNG_BASE + VIRTIO_MMIO_QUEUE_PFN,
                 (uint32_t)((uintptr_t)rng_ring / VIRTQ_PAGE_SIZE));
    mmio_write32(RNG_BASE + VIRTIO_MMIO_STATUS, VIRTIO_STATUS_ACK |
                                                    VIRTIO_STATUS_DRIVER |
                                                    VIRTIO_STATUS_DRIVER_OK);
}

/* Index of the used ring, which the device bumps when it fills a buffer. */
static uint16_t
rng_used_idx(void)
{
    return *(volatile uint16_t *)(rng_ring + VIRTQ_PAGE_SIZE + 2);
}

/* Queue one buffer; the device fills it and raises its interrupt. */
static void
rng_post(void)
{
    volatile struct virtq_desc *desc = (volatile struct virtq_desc *)rng_ring;
    volatile uint16_t *avail =
        (volatile uint16_t *)(rng_ring +
                              RNG_QUEUE_SIZE * sizeof(struct virtq_desc));

    desc[0].addr = (uintptr_t)rng_buf;
    desc[0].len = sizeof(rng_buf);
    desc[0].flags = VIRTQ_DESC_F_WRITE;
    desc[0].next = 0;
    avail[2 + (rng_avail_idx % RNG_QUEUE_SIZE)] = 0;
    __sync_synchronize();
    avail[1] = ++rng_avail_idx;
    __sync_synchronize();
    mmio_write32(RNG_BASE + VIRTIO_MMIO_QUEUE_NOTIFY, 0);
    wait_mtime(30);
}

/* Acknowledge the used-ring interrupt, which deasserts the RNG line. */
static void
rng_clear(void)
{
    mmio_write32(RNG_BASE + VIRTIO_MMIO_INTERRUPT_ACK, 1);
    wait_mtime(5);
}

static void __attribute__((used, noinline))
run_tests(void)
{
    /* Configure UART IRQ (source 10) for M-mode context 0. */
    mmio_write32(PLIC_PRIO(UART_IRQ), 1);
    mmio_write32(PLIC_THRESHOLD(0), 0);
    mmio_write32(PLIC_THRESHOLD(1), 0);
    plic_set_enable(0, UART_IRQ, 1);
    plic_set_enable(1, UART_IRQ, 0);

    /*
     * 1. Clear + reassert while claimed:
     *    post; claim -> 10; clear; post; claim -> 0 (held);
     *    complete(10); claim -> 10 (forwarded since still asserted).
     */
    uart_post();
    CHECK((read_mip() & MIP_MEIP) != 0, 1);
    CHECK(plic_is_pending(UART_IRQ) == 1, 2);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == UART_IRQ, 3);
    CHECK((read_mip() & MIP_MEIP) == 0, 4);
    CHECK(plic_is_pending(UART_IRQ) == 0, 5);

    uart_clear();
    uart_post();
    CHECK(plic_is_pending(UART_IRQ) == 0, 6);
    CHECK((read_mip() & MIP_MEIP) == 0, 7);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == 0, 8);

    mmio_write32(PLIC_CLAIM(0), UART_IRQ);
    CHECK(plic_is_pending(UART_IRQ) == 1, 9);
    CHECK((read_mip() & MIP_MEIP) != 0, 10);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == UART_IRQ, 11);

    uart_clear();
    mmio_write32(PLIC_CLAIM(0), UART_IRQ);
    CHECK(plic_is_pending(UART_IRQ) == 0, 12);
    CHECK((read_mip() & MIP_MEIP) == 0, 13);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == 0, 14);

    /*
     * 2. Clear + reassert + clear while claimed:
     *    post; claim -> 10; clear; post; clear; complete(10); claim -> 0.
     */
    uart_post();
    CHECK(mmio_read32(PLIC_CLAIM(0)) == UART_IRQ, 20);
    uart_clear();
    uart_post();
    uart_clear();
    mmio_write32(PLIC_CLAIM(0), UART_IRQ);
    CHECK(plic_is_pending(UART_IRQ) == 0, 21);
    CHECK((read_mip() & MIP_MEIP) == 0, 22);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == 0, 23);

    /*
     * 3. Deassert before claim is not retracted by the gateway.
     */
    uart_post();
    uart_clear();
    CHECK(plic_is_pending(UART_IRQ) == 1, 30);
    CHECK((read_mip() & MIP_MEIP) != 0, 31);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == UART_IRQ, 32);
    mmio_write32(PLIC_CLAIM(0), UART_IRQ);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == 0, 33);

    /*
     * 4a. Disabling enable bit while claimed does not release the claim
     *     or prematurely re-pend a level-sensitive interrupt.
     */
    uart_post();
    CHECK(mmio_read32(PLIC_CLAIM(0)) == UART_IRQ, 40);
    plic_set_enable(0, UART_IRQ, 0);
    CHECK(plic_is_pending(UART_IRQ) == 0, 41);
    uart_clear();
    plic_set_enable(0, UART_IRQ, 1);
    CHECK((read_mip() & MIP_MEIP) == 0, 42);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == 0, 43);
    mmio_write32(PLIC_CLAIM(0), UART_IRQ);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == 0, 44);

    /*
     * 4b. Completion while disabled is silently ignored; claim stays
     *     active until completed while enabled.
     */
    uart_post();
    CHECK(mmio_read32(PLIC_CLAIM(0)) == UART_IRQ, 45);
    plic_set_enable(0, UART_IRQ, 0);
    mmio_write32(PLIC_CLAIM(0), UART_IRQ); /* Ignored while disabled. */
    plic_set_enable(0, UART_IRQ, 1);
    CHECK((read_mip() & MIP_MEIP) == 0, 46);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == 0, 47);
    mmio_write32(PLIC_CLAIM(0), UART_IRQ); /* Now completes & re-pends. */
    CHECK((read_mip() & MIP_MEIP) != 0, 48);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == UART_IRQ, 49);
    uart_clear();
    mmio_write32(PLIC_CLAIM(0), UART_IRQ);

    /*
     * 5. Priority threshold masks MEIP notification, not manual claim.
     */
    mmio_write32(PLIC_PRIO(UART_IRQ), 2);
    mmio_write32(PLIC_THRESHOLD(0), 2);
    uart_post();
    CHECK((read_mip() & MIP_MEIP) == 0, 50);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == UART_IRQ, 51);
    uart_clear();
    mmio_write32(PLIC_CLAIM(0), UART_IRQ);
    mmio_write32(PLIC_THRESHOLD(0), 0);

    /*
     * 6. Multi-context (M-mode + S-mode): claim synchronously drops both
     *    MEIP and SEIP, and another enabled context can complete.
     */
    plic_set_enable(1, UART_IRQ, 1);
    uart_post();
    CHECK((read_mip() & (MIP_MEIP | MIP_SEIP)) == (MIP_MEIP | MIP_SEIP), 60);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == UART_IRQ, 61);
    CHECK((read_mip() & (MIP_MEIP | MIP_SEIP)) == 0, 62);
    CHECK(mmio_read32(PLIC_CLAIM(1)) == 0, 63);
    mmio_write32(PLIC_CLAIM(1), UART_IRQ);
    CHECK((read_mip() & (MIP_MEIP | MIP_SEIP)) == (MIP_MEIP | MIP_SEIP), 64);
    CHECK(mmio_read32(PLIC_CLAIM(1)) == UART_IRQ, 65);
    uart_clear();
    mmio_write32(PLIC_CLAIM(1), UART_IRQ);
    CHECK((read_mip() & (MIP_MEIP | MIP_SEIP)) == 0, 66);
    plic_set_enable(1, UART_IRQ, 0);

    /*
     * 7. mip.SEIP is the OR of the software-writable bit and the PLIC
     *    signal: PLIC updates with nothing pending (claim reads, register
     *    writes) must not clear SEIP set by M-mode software.
     */
    set_mip(MIP_SEIP);
    CHECK((read_mip() & MIP_SEIP) != 0, 70);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == 0, 71);
    CHECK(mmio_read32(PLIC_CLAIM(1)) == 0, 72);
    mmio_write32(PLIC_THRESHOLD(1), 0);
    CHECK((read_mip() & MIP_SEIP) != 0, 73);
    clear_mip(MIP_SEIP);
    CHECK((read_mip() & MIP_SEIP) == 0, 74);

    /*
     * 8. Software writes do not clear the PLIC SEIP signal, and CSRRS/CSRRC
     *    on mip only use the software-writable SEIP bit.
     */
    plic_set_enable(1, UART_IRQ, 1);
    uart_post();
    CHECK((read_mip() & MIP_SEIP) != 0, 80);
    clear_mip(MIP_SEIP); /* Clears only the software-writable bit. */
    CHECK((read_mip() & MIP_SEIP) != 0, 81);
    set_mip(MIP_SSIP); /* Read-modify-write while the PLIC drives SEIP. */
    clear_mip(MIP_SSIP);
    CHECK(mmio_read32(PLIC_CLAIM(1)) == UART_IRQ, 82);
    CHECK((read_mip() & MIP_SEIP) == 0, 83); /* No software SEIP latched. */

    mmio_write32(PLIC_CLAIM(1), UART_IRQ); /* Re-pends: still asserted. */
    CHECK((read_mip() & MIP_SEIP) != 0, 84);
    set_mip(MIP_SEIP); /* Set software SEIP while the PLIC drives SEIP. */
    CHECK(mmio_read32(PLIC_CLAIM(1)) == UART_IRQ, 85);
    CHECK((read_mip() & MIP_SEIP) != 0, 86);
    clear_mip(MIP_SEIP);
    CHECK((read_mip() & MIP_SEIP) == 0, 87);
    uart_clear();
    mmio_write32(PLIC_CLAIM(1), UART_IRQ);
    CHECK(mmio_read32(PLIC_CLAIM(1)) == 0, 88);
    plic_set_enable(1, UART_IRQ, 0);

    /*
     * 9. Two sources claimed by the same context before either is
     *    completed: the first claim returns the higher-priority UART and
     *    keeps MEIP asserted, the second returns the lower-priority RNG,
     *    and a third returns 0.
     */
    rng_setup();
    CHECK(mmio_read32(RNG_BASE + VIRTIO_MMIO_QUEUE_NUM_MAX) == RNG_QUEUE_SIZE,
          90);
    mmio_write32(PLIC_PRIO(UART_IRQ), 2);
    mmio_write32(PLIC_PRIO(RNG_IRQ), 1);
    plic_set_enable(0, UART_IRQ, 1);
    plic_set_enable(0, RNG_IRQ, 1);
    uart_post();
    rng_post();
    CHECK(rng_used_idx() == 1, 91);
    CHECK(plic_is_pending(UART_IRQ) == 1, 92);
    CHECK(plic_is_pending(RNG_IRQ) == 1, 93);
    CHECK((read_mip() & MIP_MEIP) != 0, 94);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == UART_IRQ, 95);
    CHECK((read_mip() & MIP_MEIP) != 0, 96);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == RNG_IRQ, 97);
    CHECK((read_mip() & MIP_MEIP) == 0, 98);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == 0, 99);
    uart_clear();
    rng_clear();
    mmio_write32(PLIC_CLAIM(0), RNG_IRQ);
    mmio_write32(PLIC_CLAIM(0), UART_IRQ);
    CHECK(mmio_read32(PLIC_CLAIM(0)) == 0, 100);
    CHECK((read_mip() & MIP_MEIP) == 0, 101);
    plic_set_enable(0, RNG_IRQ, 0);

    semihost_exit(0);
}

void __attribute__((naked, section(".text.init")))
_start(void)
{
    __asm__ volatile("la sp, stack\n"
                     "li t0, 4096\n"
                     "add sp, sp, t0\n"
                     "j run_tests\n");
}
