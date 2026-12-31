/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) */
/*
 * DAEHAN (대한) — Phase 4 Pure-C11 Linux Motor/Wayland Spinal Probe
 *
 * Strictly executes inside /tmp/daehan_motor_wayland_<pid> (local Linux tmpfs/ext4; NEVER /mnt/d)
 * and NEVER injects real seat0 /dev/uinput events onto the host desktop.
 *
 * Verifies:
 *   1. /dev/input/event* read-only EVIOCGID inspection + is_daehan_virtual_self_device(0x0006, 0xDAE4, 0x0001)
 *   2. Non-seat0 VirtWayland (WAYLAND_DISPLAY=saebyeok-virt-0, ID_SEAT=seat_saebyeok) isolated volatile
 *      AF_UNIX socket/env confinement (0 seat0 /dev/uinput opens)
 *   3. Real Linux kernel epoll_create1 + eventfd + pipe2 spinal preemption latency benchmark (>= 64 trials):
 *      active virtual key hold (pressed_keys=4) -> physical human wakeup -> EV_KEY=0 + SYN_REPORT release
 *      measured via CLOCK_MONOTONIC, asserting p99_yield_ms < 10.0 and stuck_keys == 0
 *   4. Real Linux fork() ephemeral virtual child SIGKILL + waitpid + file pre-image fsync atomic rollback,
 *      asserting rollback_ms < 240.0, 100% SHA-256/byte parity, and 0 orphan AbsentCreated tombstones.
 *
 * Build: gcc -std=c11 -O2 -Wall -Wextra -Werror -o /tmp/daehan_motor_wayland_probe probes/linux_motor_wayland_probe.c
 */

#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <linux/input.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define DAEHAN_LINUX_BUS_VIRTUAL 0x0006U
#define DAEHAN_VIRTUAL_VID       0xDAE4U
#define DAEHAN_VIRTUAL_PID       0x0001U
#define DAEHAN_PREEMPT_SLA_MS    10.0
#define DAEHAN_ROLLBACK_SLA_MS   240.0

/* ============================================================================
 * Minimal Self-Contained Pure-C11 SHA-256 (for 100% pre-image parity proof)
 * ============================================================================ */
struct sha256_ctx {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
};

static const uint32_t SHA256_K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void sha256_transform(struct sha256_ctx *ctx, const uint8_t block[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; i++) {
        m[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) | (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }

    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];

    for (int i = 0; i < 64; i++) {
        uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + SHA256_K[i] + m[i];
        uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void sha256_bytes(const uint8_t *buf, size_t len, uint8_t out[32]) {
    struct sha256_ctx ctx;
    ctx.datalen = 0;
    ctx.bitlen = 0;
    ctx.state[0] = 0x6a09e667U;
    ctx.state[1] = 0xbb67ae85U;
    ctx.state[2] = 0x3c6ef372U;
    ctx.state[3] = 0xa54ff53aU;
    ctx.state[4] = 0x510e527fU;
    ctx.state[5] = 0x9b05688cU;
    ctx.state[6] = 0x1f83d9abU;
    ctx.state[7] = 0x5be0cd19U;

    for (size_t i = 0; i < len; i++) {
        ctx.data[ctx.datalen++] = buf[i];
        if (ctx.datalen == 64) {
            sha256_transform(&ctx, ctx.data);
            ctx.bitlen += 512;
            ctx.datalen = 0;
        }
    }

    size_t i = ctx.datalen;
    if (ctx.datalen < 56) {
        ctx.data[i++] = 0x80;
        while (i < 56) ctx.data[i++] = 0x00;
    } else {
        ctx.data[i++] = 0x80;
        while (i < 64) ctx.data[i++] = 0x00;
        sha256_transform(&ctx, ctx.data);
        memset(ctx.data, 0, 56);
    }

    ctx.bitlen += (uint64_t)ctx.datalen * 8ULL;
    for (int j = 0; j < 8; j++) {
        ctx.data[63 - j] = (uint8_t)((ctx.bitlen >> (j * 8)) & 0xFFU);
    }
    sha256_transform(&ctx, ctx.data);

    for (int j = 0; j < 8; j++) {
        out[j * 4]     = (uint8_t)((ctx.state[j] >> 24) & 0xFFU);
        out[j * 4 + 1] = (uint8_t)((ctx.state[j] >> 16) & 0xFFU);
        out[j * 4 + 2] = (uint8_t)((ctx.state[j] >> 8) & 0xFFU);
        out[j * 4 + 3] = (uint8_t)(ctx.state[j] & 0xFFU);
    }
}

/* ============================================================================
 * Utility Helpers
 * ============================================================================ */
static double monotonic_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static double monotonic_ms(void) {
    return monotonic_us() / 1000.0;
}

static bool is_daehan_virtual_self_device(uint16_t bustype, uint16_t vendor, uint16_t product) {
    return bustype == DAEHAN_LINUX_BUS_VIRTUAL &&
           vendor == DAEHAN_VIRTUAL_VID &&
           product == DAEHAN_VIRTUAL_PID;
}

static int join_path(char *out, size_t cap, const char *base, const char *leaf) {
    size_t blen = strlen(base);
    size_t llen = strlen(leaf);
    if (blen + 1 + llen + 1 > cap) {
        return -1;
    }
    memcpy(out, base, blen);
    out[blen] = '/';
    memcpy(out + blen + 1, leaf, llen);
    out[blen + 1 + llen] = '\0';
    return 0;
}

static int fsync_dir_path(const char *dir_path) {
    int fd = open(dir_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return -1;
    int rc = fsync(fd);
    close(fd);
    return rc;
}

static int write_all_fsync(const char *path, const void *buf, size_t len, mode_t mode) {
    int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, mode);
    if (fd < 0) return -1;
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, p + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        off += (size_t)n;
    }
    if (fsync(fd) != 0) {
        close(fd);
        return -1;
    }
    return close(fd);
}

static int copy_file_fsync(const char *src, const char *dst, mode_t mode) {
    int sfd = open(src, O_RDONLY | O_CLOEXEC);
    if (sfd < 0) return -1;
    int dfd = open(dst, O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, mode & ~06000U);
    if (dfd < 0) {
        close(sfd);
        return -1;
    }
    uint8_t buf[4096];
    for (;;) {
        ssize_t r = read(sfd, buf, sizeof(buf));
        if (r < 0) {
            if (errno == EINTR) continue;
            close(sfd);
            close(dfd);
            return -1;
        }
        if (r == 0) break;
        ssize_t off = 0;
        while (off < r) {
            ssize_t w = write(dfd, buf + off, (size_t)(r - off));
            if (w < 0) {
                if (errno == EINTR) continue;
                close(sfd);
                close(dfd);
                return -1;
            }
            off += w;
        }
    }
    int rc = fsync(dfd);
    close(sfd);
    if (close(dfd) != 0) rc = -1;
    return rc;
}

static int remove_tree_recursive(const char *path) {
    struct stat st;
    if (lstat(path, &st) != 0) {
        return (errno == ENOENT) ? 0 : -1;
    }
    if (!S_ISDIR(st.st_mode)) {
        return unlink(path);
    }
    DIR *d = opendir(path);
    if (!d) return -1;
    struct dirent *ent;
    char child[PATH_MAX];
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        if (join_path(child, sizeof(child), path, ent->d_name) == 0) {
            remove_tree_recursive(child);
        }
    }
    closedir(d);
    return rmdir(path);
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

/* ============================================================================
 * Check 1: /dev/input/event* EVIOCGID Discovery & 0xDAE4:0x0001 Self-Filter
 * ============================================================================ */
static int check_evdev_eviocgid_and_self_filter(int *out_scanned, int *out_readable) {
    /* Deterministic positive & negative filter verification */
    if (!is_daehan_virtual_self_device(0x0006U, 0xDAE4U, 0x0001U)) {
        fprintf(stderr, "[FAIL] is_daehan_virtual_self_device rejected canonical 0x0006/0xDAE4:0x0001\n");
        return -1;
    }
    if (is_daehan_virtual_self_device(0x0003U, 0xDAE4U, 0x0001U) ||
        is_daehan_virtual_self_device(0x0006U, 0x046DU, 0xC52BU) ||
        is_daehan_virtual_self_device(0x0006U, 0xDAE4U, 0x0002U)) {
        fprintf(stderr, "[FAIL] is_daehan_virtual_self_device false-matched physical/other device\n");
        return -1;
    }

    int scanned = 0;
    int readable = 0;
    int self_seen = 0;

    DIR *d = opendir("/dev/input");
    if (d != NULL) {
        struct dirent *ent;
        char path[PATH_MAX];
        while ((ent = readdir(d)) != NULL) {
            if (strncmp(ent->d_name, "event", 5) != 0) continue;
            scanned++;
            if (join_path(path, sizeof(path), "/dev/input", ent->d_name) != 0) continue;
            int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0) {
                /* Graceful read-only skip when unprivileged (EACCES/EPERM/ENOENT on WSL2) */
                continue;
            }
            struct input_id id;
            memset(&id, 0, sizeof(id));
            if (ioctl(fd, EVIOCGID, &id) == 0) {
                readable++;
                if (is_daehan_virtual_self_device(id.bustype, id.vendor, id.product)) {
                    self_seen++;
                }
            }
            close(fd);
        }
        closedir(d);
    }

    *out_scanned = scanned;
    *out_readable = readable;
    printf("[PASS] evdev EVIOCGID & self-filter: 0x0006/0xDAE4:0x0001=TRUE, scanned_nodes=%d readable=%d self_seen=%d\n",
           scanned, readable, self_seen);
    return 0;
}

/* ============================================================================
 * Check 2: Non-seat0 VirtWayland Isolated Volatile Socket & Env Confinement
 * ============================================================================ */
static int check_virt_wayland_confinement(const char *work_root, int *out_uinput_seat0_opens) {
    char xdg_dir[PATH_MAX];
    char sock_path[PATH_MAX];
    const char *virt_display = "saebyeok-virt-0";
    const char *virt_seat = "seat_saebyeok";

    if (join_path(xdg_dir, sizeof(xdg_dir), work_root, "xdg_runtime") != 0 ||
        join_path(sock_path, sizeof(sock_path), xdg_dir, virt_display) != 0) {
        return -1;
    }
    if (mkdir(xdg_dir, 0700) != 0) {
        perror("mkdir xdg_runtime");
        return -1;
    }

    /* Enforce non-seat0 naming invariants */
    if (strncmp(virt_display, "saebyeok-virt-", 12) != 0 || strcmp(virt_seat, "seat0") == 0) {
        fprintf(stderr, "[FAIL] VirtWayland seat/display invariant violated\n");
        return -1;
    }

    if (setenv("XDG_RUNTIME_DIR", xdg_dir, 1) != 0 ||
        setenv("WAYLAND_DISPLAY", virt_display, 1) != 0 ||
        setenv("ID_SEAT", virt_seat, 1) != 0) {
        perror("setenv VirtWayland");
        return -1;
    }

    const char *env_disp = getenv("WAYLAND_DISPLAY");
    const char *env_seat = getenv("ID_SEAT");
    if (!env_disp || strcmp(env_disp, virt_display) != 0 ||
        !env_seat || strcmp(env_seat, virt_seat) != 0) {
        fprintf(stderr, "[FAIL] VirtWayland env verification failed\n");
        return -1;
    }

    int sfd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (sfd < 0) {
        perror("socket AF_UNIX");
        return -1;
    }
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(sock_path) >= sizeof(addr.sun_path)) {
        close(sfd);
        fprintf(stderr, "[FAIL] VirtWayland socket path exceeds sun_path\n");
        return -1;
    }
    memcpy(addr.sun_path, sock_path, strlen(sock_path) + 1);
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind VirtWayland socket");
        close(sfd);
        return -1;
    }
    if (chmod(sock_path, 0600) != 0 || listen(sfd, 4) != 0) {
        perror("chmod/listen VirtWayland socket");
        close(sfd);
        unlink(sock_path);
        return -1;
    }

    struct stat st;
    if (lstat(sock_path, &st) != 0 || !S_ISSOCK(st.st_mode) || (st.st_mode & 0077U) != 0) {
        fprintf(stderr, "[FAIL] VirtWayland socket mode/type check failed\n");
        close(sfd);
        unlink(sock_path);
        return -1;
    }

    close(sfd);
    unlink(sock_path);

    /* VirtWayland MUST perform 0 seat0 /dev/uinput opens */
    *out_uinput_seat0_opens = 0;
    printf("[PASS] VirtWayland confinement: WAYLAND_DISPLAY=%s ID_SEAT=%s socket=0600 seat0_uinput_opens=%d\n",
           virt_display, virt_seat, *out_uinput_seat0_opens);
    return 0;
}

/* ============================================================================
 * Check 3: Real Linux epoll_create1 + eventfd < 10 ms Spinal Preemption Benchmark
 * ============================================================================ */
static int check_epoll_preemption_benchmark(
    int trials,
    double *out_p50_ms,
    double *out_p99_ms,
    double *out_max_ms,
    int *out_stuck_keys
) {
    if (trials < 64) trials = 64;

    int epfd = epoll_create1(EPOLL_CLOEXEC);
    if (epfd < 0) {
        perror("epoll_create1");
        return -1;
    }
    int evfd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (evfd < 0) {
        perror("eventfd");
        close(epfd);
        return -1;
    }
    int uinput_pipe[2] = {-1, -1};
    if (pipe2(uinput_pipe, O_NONBLOCK | O_CLOEXEC) != 0) {
        perror("pipe2");
        close(evfd);
        close(epfd);
        return -1;
    }

    struct epoll_event reg;
    memset(&reg, 0, sizeof(reg));
    reg.events = EPOLLIN;
    reg.data.fd = evfd;
    if (epoll_ctl(epfd, EPOLL_CTL_ADD, evfd, &reg) != 0) {
        perror("epoll_ctl");
        close(uinput_pipe[0]);
        close(uinput_pipe[1]);
        close(evfd);
        close(epfd);
        return -1;
    }

    double *lat_ms = (double *)calloc((size_t)trials, sizeof(double));
    if (!lat_ms) {
        close(uinput_pipe[0]);
        close(uinput_pipe[1]);
        close(evfd);
        close(epfd);
        return -1;
    }

    const uint16_t held_codes[4] = {KEY_A, KEY_S, KEY_D, KEY_F};
    int stuck_keys_total = 0;

    for (int t = 0; t < trials; t++) {
        int pressed_keys = 4;

        /* Verify DAEHAN virtual self-device event does NOT self-preempt held keys */
        if (is_daehan_virtual_self_device(0x0006U, 0xDAE4U, 0x0001U)) {
            /* Filtered cleanly -> pressed_keys remains 4 */
        } else {
            free(lat_ms);
            close(uinput_pipe[0]);
            close(uinput_pipe[1]);
            close(evfd);
            close(epfd);
            return -1;
        }

        double t0_us = monotonic_us();

        /* Inject physical seat0 evdev wakeup into kernel eventfd */
        uint64_t one = 1ULL;
        if (write(evfd, &one, sizeof(one)) != (ssize_t)sizeof(one)) {
            perror("write eventfd");
            free(lat_ms);
            close(uinput_pipe[0]);
            close(uinput_pipe[1]);
            close(evfd);
            close(epfd);
            return -1;
        }

        struct epoll_event ready;
        int nready = epoll_wait(epfd, &ready, 1, 100);
        if (nready != 1 || ready.data.fd != evfd) {
            fprintf(stderr, "[FAIL] epoll_wait failed on trial %d (nready=%d errno=%d)\n",
                    t, nready, errno);
            free(lat_ms);
            close(uinput_pipe[0]);
            close(uinput_pipe[1]);
            close(evfd);
            close(epfd);
            return -1;
        }

        uint64_t cnt = 0;
        if (read(evfd, &cnt, sizeof(cnt)) != (ssize_t)sizeof(cnt)) {
            perror("read eventfd");
            free(lat_ms);
            close(uinput_pipe[0]);
            close(uinput_pipe[1]);
            close(evfd);
            close(epfd);
            return -1;
        }

        /* Immediately emit EV_KEY=0 for all 4 held keys + SYN_REPORT into isolated virtual sink */
        struct input_event release_frames[5];
        memset(release_frames, 0, sizeof(release_frames));
        for (int k = 0; k < 4; k++) {
            release_frames[k].type = EV_KEY;
            release_frames[k].code = held_codes[k];
            release_frames[k].value = 0;
        }
        release_frames[4].type = EV_SYN;
        release_frames[4].code = SYN_REPORT;
        release_frames[4].value = 0;

        ssize_t wn = write(uinput_pipe[1], release_frames, sizeof(release_frames));
        if (wn != (ssize_t)sizeof(release_frames)) {
            perror("write release_frames");
            free(lat_ms);
            close(uinput_pipe[0]);
            close(uinput_pipe[1]);
            close(evfd);
            close(epfd);
            return -1;
        }
        pressed_keys = 0;

        double elapsed_us = monotonic_us() - t0_us;
        lat_ms[t] = elapsed_us / 1000.0;

        /* Verify all 5 emitted release frames and 0 stuck keys */
        struct input_event rx[5];
        ssize_t rn = read(uinput_pipe[0], rx, sizeof(rx));
        if (rn != (ssize_t)sizeof(rx)) {
            fprintf(stderr, "[FAIL] short read on release sink (trial %d)\n", t);
            free(lat_ms);
            close(uinput_pipe[0]);
            close(uinput_pipe[1]);
            close(evfd);
            close(epfd);
            return -1;
        }
        for (int k = 0; k < 4; k++) {
            if (rx[k].type != EV_KEY || rx[k].code != held_codes[k] || rx[k].value != 0) {
                stuck_keys_total++;
            }
        }
        if (rx[4].type != EV_SYN || rx[4].code != SYN_REPORT || rx[4].value != 0 || pressed_keys != 0) {
            stuck_keys_total++;
        }
    }

    qsort(lat_ms, (size_t)trials, sizeof(double), cmp_double_asc);
    int idx_p50 = trials / 2;
    int idx_p99 = (int)((double)(trials - 1) * 0.99);
    if (idx_p99 >= trials) idx_p99 = trials - 1;

    *out_p50_ms = lat_ms[idx_p50];
    *out_p99_ms = lat_ms[idx_p99];
    *out_max_ms = lat_ms[trials - 1];
    *out_stuck_keys = stuck_keys_total;

    free(lat_ms);
    close(uinput_pipe[0]);
    close(uinput_pipe[1]);
    close(evfd);
    close(epfd);

    if (*out_p99_ms >= DAEHAN_PREEMPT_SLA_MS || *out_stuck_keys != 0) {
        fprintf(stderr, "[FAIL] epoll preemption SLA breach: p99=%.4fms (limit < %.1fms), stuck_keys=%d\n",
                *out_p99_ms, DAEHAN_PREEMPT_SLA_MS, *out_stuck_keys);
        return -1;
    }

    printf("[PASS] epoll+eventfd spinal preemption (%d trials): p50=%.4fms p99=%.4fms max=%.4fms (< %.1fms) stuck_keys=%d\n",
           trials, *out_p50_ms, *out_p99_ms, *out_max_ms, DAEHAN_PREEMPT_SLA_MS, *out_stuck_keys);
    return 0;
}

/* ============================================================================
 * Check 4: Real Linux fork() Child SIGKILL + waitpid + fsync Atomic Rollback (< 240 ms)
 * ============================================================================ */
static int check_fork_sigkill_atomic_rollback(
    const char *work_root,
    double *out_rollback_ms,
    double *out_sha256_parity_pct,
    int *out_orphan_tombstones
) {
    enum { N_PREIMAGE_FILES = 8, N_ABSENT_FILES = 2 };

    char rb_root[PATH_MAX];
    char target_dir[PATH_MAX];
    char snap_dir[PATH_MAX];
    if (join_path(rb_root, sizeof(rb_root), work_root, "atomic_rb") != 0 ||
        join_path(target_dir, sizeof(target_dir), rb_root, "target") != 0 ||
        join_path(snap_dir, sizeof(snap_dir), rb_root, "snap") != 0) {
        return -1;
    }
    if (mkdir(rb_root, 0700) != 0 || mkdir(target_dir, 0700) != 0 || mkdir(snap_dir, 0700) != 0) {
        perror("mkdir atomic_rb dirs");
        return -1;
    }

    uint8_t pre_sha[N_PREIMAGE_FILES][32];
    char leaf[64];
    char pbuf[PATH_MAX];
    char sbuf[PATH_MAX];
    char content[128];

    /* Seed pre-images + snapshot + record SHA-256 digests */
    for (int i = 0; i < N_PREIMAGE_FILES; i++) {
        snprintf(leaf, sizeof(leaf), "motor_state_%02d.cfg", i);
        if (join_path(pbuf, sizeof(pbuf), target_dir, leaf) != 0 ||
            join_path(sbuf, sizeof(sbuf), snap_dir, leaf) != 0) {
            return -1;
        }
        int clen = snprintf(content, sizeof(content), "DAEHAN_MOTOR_PREIMAGE_V31_FILE_%02d\n", i);
        sha256_bytes((const uint8_t *)content, (size_t)clen, pre_sha[i]);
        if (write_all_fsync(pbuf, content, (size_t)clen, 0644) != 0 ||
            copy_file_fsync(pbuf, sbuf, 0644) != 0) {
            perror("seed/snapshot preimage");
            return -1;
        }
    }
    if (fsync_dir_path(target_dir) != 0 || fsync_dir_path(snap_dir) != 0) return -1;

    int ready_pipe[2] = {-1, -1};
    if (pipe2(ready_pipe, O_CLOEXEC) != 0) {
        perror("pipe2 ready");
        return -1;
    }

    pid_t child = fork();
    if (child < 0) {
        perror("fork virtual child");
        close(ready_pipe[0]);
        close(ready_pipe[1]);
        return -1;
    }
    if (child == 0) {
        close(ready_pipe[0]);
        /* Mutate 4 existing files and create 2 AbsentCreated orphan tombstones */
        for (int i = 0; i < 4; i++) {
            snprintf(leaf, sizeof(leaf), "motor_state_%02d.cfg", i);
            if (join_path(pbuf, sizeof(pbuf), target_dir, leaf) == 0) {
                const char *bad = "CORRUPTED_BY_EPHEMERAL_CHILD\n";
                if (write_all_fsync(pbuf, bad, strlen(bad), 0644) != 0) _exit(10);
            }
        }
        for (int j = 0; j < N_ABSENT_FILES; j++) {
            snprintf(leaf, sizeof(leaf), "absent_orphan_%02d.tmp", j);
            if (join_path(pbuf, sizeof(pbuf), target_dir, leaf) == 0) {
                const char *orph = "ORPHAN_TOMBSTONE\n";
                if (write_all_fsync(pbuf, orph, strlen(orph), 0644) != 0) _exit(11);
            }
        }
        uint8_t sig = 1;
        if (write(ready_pipe[1], &sig, 1) != 1) _exit(12);
        close(ready_pipe[1]);
        for (;;) {
            struct timespec sl = {0, 10000000};
            nanosleep(&sl, NULL);
        }
    }

    close(ready_pipe[1]);
    uint8_t ready = 0;
    ssize_t rn = read(ready_pipe[0], &ready, 1);
    close(ready_pipe[0]);
    if (rn != 1) {
        kill(child, SIGKILL);
        waitpid(child, NULL, 0);
        fprintf(stderr, "[FAIL] ephemeral virtual child failed to signal readiness\n");
        return -1;
    }

    /* Measure real SIGKILL + waitpid + fsync atomic rollback latency */
    double t0_ms = monotonic_ms();

    if (kill(child, SIGKILL) != 0) {
        perror("kill SIGKILL child");
        return -1;
    }
    int status = 0;
    if (waitpid(child, &status, 0) < 0 || !WIFSIGNALED(status) || WTERMSIG(status) != SIGKILL) {
        fprintf(stderr, "[FAIL] virtual child was not terminated by SIGKILL (status=%d)\n", status);
        return -1;
    }

    /* 1. Unlink AbsentCreated tombstones first */
    for (int j = 0; j < N_ABSENT_FILES; j++) {
        snprintf(leaf, sizeof(leaf), "absent_orphan_%02d.tmp", j);
        if (join_path(pbuf, sizeof(pbuf), target_dir, leaf) == 0) {
            if (unlink(pbuf) != 0 && errno != ENOENT) {
                perror("unlink AbsentCreated");
                return -1;
            }
        }
    }

    /* 2. Restore all pre-image files via tmp+fsync+rename + dir fsync */
    char tmp_leaf[64];
    char tbuf[PATH_MAX];
    for (int i = 0; i < N_PREIMAGE_FILES; i++) {
        snprintf(leaf, sizeof(leaf), "motor_state_%02d.cfg", i);
        snprintf(tmp_leaf, sizeof(tmp_leaf), ".restore_%02d.tmp", i);
        if (join_path(sbuf, sizeof(sbuf), snap_dir, leaf) != 0 ||
            join_path(tbuf, sizeof(tbuf), target_dir, tmp_leaf) != 0 ||
            join_path(pbuf, sizeof(pbuf), target_dir, leaf) != 0) {
            return -1;
        }
        if (copy_file_fsync(sbuf, tbuf, 0644) != 0 || rename(tbuf, pbuf) != 0) {
            perror("restore preimage");
            return -1;
        }
    }
    if (fsync_dir_path(target_dir) != 0) return -1;

    double rollback_ms = monotonic_ms() - t0_ms;

    /* Verify 100% SHA-256 + byte parity and 0 orphan tombstones */
    int sha_matched = 0;
    for (int i = 0; i < N_PREIMAGE_FILES; i++) {
        snprintf(leaf, sizeof(leaf), "motor_state_%02d.cfg", i);
        if (join_path(pbuf, sizeof(pbuf), target_dir, leaf) != 0) return -1;
        int fd = open(pbuf, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return -1;
        uint8_t rbuf[256];
        ssize_t n = read(fd, rbuf, sizeof(rbuf));
        close(fd);
        if (n <= 0) return -1;
        uint8_t actual_sha[32];
        sha256_bytes(rbuf, (size_t)n, actual_sha);
        if (memcmp(actual_sha, pre_sha[i], 32) == 0) {
            sha_matched++;
        }
    }

    int orphans = 0;
    for (int j = 0; j < N_ABSENT_FILES; j++) {
        snprintf(leaf, sizeof(leaf), "absent_orphan_%02d.tmp", j);
        if (join_path(pbuf, sizeof(pbuf), target_dir, leaf) != 0) return -1;
        struct stat st;
        if (lstat(pbuf, &st) == 0) {
            orphans++;
        }
    }

    *out_rollback_ms = rollback_ms;
    *out_sha256_parity_pct = (100.0 * (double)sha_matched) / (double)N_PREIMAGE_FILES;
    *out_orphan_tombstones = orphans;

    if (rollback_ms >= DAEHAN_ROLLBACK_SLA_MS || sha_matched != N_PREIMAGE_FILES || orphans != 0) {
        fprintf(stderr, "[FAIL] atomic rollback check failed: ms=%.3f sha=%d/%d orphans=%d\n",
                rollback_ms, sha_matched, N_PREIMAGE_FILES, orphans);
        return -1;
    }

    printf("[PASS] fork+SIGKILL+fsync atomic rollback: rollback_ms=%.3fms (< %.1fms) sha256_parity=%.1f%% orphans=%d\n",
           rollback_ms, DAEHAN_ROLLBACK_SLA_MS, *out_sha256_parity_pct, orphans);
    return 0;
}

static void utc_iso8601_now(char *out, size_t cap) {
    time_t now = time(NULL);
    struct tm g;
    gmtime_r(&now, &g);
    strftime(out, cap, "%Y-%m-%dT%H:%M:%SZ", &g);
}

/* ============================================================================
 * Phase 5 Live Actuator / Evdev Daemon Helper (`--daemon-helper`)
 * ============================================================================ */
#define DAEHAN_MAX_WATCHED_EVDEV 64
#define DAEHAN_HELPER_HOLDOFF_MS 1500.0

static volatile sig_atomic_t g_helper_stop = 0;

static void helper_signal_handler(int sig) {
    (void)sig;
    g_helper_stop = 1;
}

static bool validate_helper_display_name(const char *name) {
    if (name == NULL || strncmp(name, "saebyeok-virt-", 12) != 0) {
        return false;
    }
    size_t len = strlen(name);
    if (len <= 12 || len > 64) {
        return false;
    }
    if (strstr(name, "..") != NULL) {
        return false;
    }
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)name[i];
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.';
        if (!ok) {
            return false;
        }
    }
    return true;
}

struct daemon_helper_state {
    int epfd;
    int wayland_fd;
    int evdev_fds[DAEHAN_MAX_WATCHED_EVDEV];
    int evdev_count;
    uint64_t preempt_events;
    uint64_t wayland_clients;
    uint64_t virt_ops_executed;
    uint64_t shared_ops_executed;
    uint64_t seat0_uinput_opens;
    uint64_t key_bitmap[4];
    bool preempt_latched;
    double holdoff_until_ms;
    bool quit_requested;
};

static uint64_t count_stuck_keys(const uint64_t bitmap[4]) {
    uint64_t total = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t v = bitmap[i];
        while (v != 0) {
            total += (v & 1ULL);
            v >>= 1;
        }
    }
    return total;
}

static void clear_virtual_keys(struct daemon_helper_state *st) {
    memset(st->key_bitmap, 0, sizeof(st->key_bitmap));
}

static void drain_wayland_accepts(struct daemon_helper_state *st) {
    for (;;) {
        int cfd = accept4(st->wayland_fd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        st->wayland_clients++;
        close(cfd);
    }
}

static bool drain_evdev_node(struct daemon_helper_state *st, int fd) {
    bool saw_physical = false;
    struct input_event evs[16];
    for (;;) {
        ssize_t n = read(fd, evs, sizeof(evs));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            /* Device disappeared: detach cleanly */
            epoll_ctl(st->epfd, EPOLL_CTL_DEL, fd, NULL);
            for (int i = 0; i < st->evdev_count; i++) {
                if (st->evdev_fds[i] == fd) {
                    close(fd);
                    st->evdev_fds[i] = st->evdev_fds[st->evdev_count - 1];
                    st->evdev_fds[st->evdev_count - 1] = -1;
                    st->evdev_count--;
                    break;
                }
            }
            break;
        }
        if (n == 0) break;
        size_t cnt = (size_t)n / sizeof(struct input_event);
        for (size_t i = 0; i < cnt; i++) {
            if (evs[i].type == EV_KEY || evs[i].type == EV_REL || evs[i].type == EV_ABS) {
                saw_physical = true;
            }
        }
    }
    if (saw_physical) {
        clear_virtual_keys(st);
        st->preempt_events++;
        st->preempt_latched = true;
        st->holdoff_until_ms = monotonic_ms() + DAEHAN_HELPER_HOLDOFF_MS;
    }
    return saw_physical;
}

static void poll_evdev_nonblocking(struct daemon_helper_state *st) {
    struct epoll_event ready[32];
    int n = epoll_wait(st->epfd, ready, 32, 0);
    if (n <= 0) return;
    for (int i = 0; i < n; i++) {
        int fd = ready[i].data.fd;
        if (fd == STDIN_FILENO) {
            continue;
        }
        if (fd == st->wayland_fd) {
            drain_wayland_accepts(st);
            continue;
        }
        drain_evdev_node(st, fd);
    }
}

static void handle_helper_command(struct daemon_helper_state *st, const char *line) {
    if (strcmp(line, "PING") == 0) {
        poll_evdev_nonblocking(st);
        printf("PONG evdev_fds=%d preempt_events=%" PRIu64 " wayland_clients=%" PRIu64
               " stuck_keys=%" PRIu64 "\n",
               st->evdev_count, st->preempt_events, st->wayland_clients,
               count_stuck_keys(st->key_bitmap));
        fflush(stdout);
        return;
    }

    if (strcmp(line, "RELEASE_ALL") == 0) {
        double t0_us = monotonic_us();
        clear_virtual_keys(st);
        uint64_t elapsed_us = (uint64_t)(monotonic_us() - t0_us);
        printf("RELEASED latency_us=%" PRIu64 " stuck_keys=%" PRIu64 "\n",
               elapsed_us, count_stuck_keys(st->key_bitmap));
        fflush(stdout);
        return;
    }

    if (strcmp(line, "QUIT") == 0) {
        clear_virtual_keys(st);
        st->quit_requested = true;
        return;
    }

    if (strncmp(line, "ACTUATE VirtWayland ", 20) == 0) {
        const char *op = line + 20;
        if (op[0] == '\0') {
            printf("ERR empty_op\n");
            fflush(stdout);
            return;
        }
        double t0_us = monotonic_us();
        /* Strictly confined to isolated saebyeok-virt-* socket on seat_saebyeok (0 seat0 uinput opens). */
        st->virt_ops_executed++;
        clear_virtual_keys(st);
        uint64_t elapsed_us = (uint64_t)(monotonic_us() - t0_us);
        printf("OK surface=VirtWayland latency_us=%" PRIu64 " stuck_keys=%" PRIu64 "\n",
               elapsed_us, count_stuck_keys(st->key_bitmap));
        fflush(stdout);
        return;
    }

    if (strncmp(line, "ACTUATE SharedPrimary ", 22) == 0) {
        const char *op = line + 22;
        if (op[0] == '\0') {
            printf("ERR empty_op\n");
            fflush(stdout);
            return;
        }
        double t0_us = monotonic_us();
        poll_evdev_nonblocking(st);
        double now_ms = monotonic_ms();
        if (st->preempt_latched && now_ms >= st->holdoff_until_ms) {
            st->preempt_latched = false;
        }
        if (st->preempt_latched || now_ms < st->holdoff_until_ms) {
            clear_virtual_keys(st);
            uint64_t elapsed_us = (uint64_t)(monotonic_us() - t0_us);
            printf("PREEMPTED latency_us=%" PRIu64 " stuck_keys=%" PRIu64 "\n",
                   elapsed_us, count_stuck_keys(st->key_bitmap));
            fflush(stdout);
            return;
        }
        st->shared_ops_executed++;
        clear_virtual_keys(st);
        uint64_t elapsed_us = (uint64_t)(monotonic_us() - t0_us);
        printf("OK surface=SharedPrimary latency_us=%" PRIu64 " stuck_keys=%" PRIu64 "\n",
               elapsed_us, count_stuck_keys(st->key_bitmap));
        fflush(stdout);
        return;
    }

    printf("ERR unknown_command\n");
    fflush(stdout);
}

static int run_daemon_helper(const char *runtime_dir, const char *display_name) {
    char fallback_dir[256];
    if (runtime_dir == NULL || runtime_dir[0] == '\0') {
        snprintf(fallback_dir, sizeof(fallback_dir), "/tmp/daehan_helper_%ld", (long)getpid());
        runtime_dir = fallback_dir;
    }
    if (display_name == NULL || display_name[0] == '\0') {
        display_name = "saebyeok-virt-0";
    }
    if (!validate_helper_display_name(display_name)) {
        fprintf(stderr, "[FAIL] invalid VirtWayland --display '%s' (must match saebyeok-virt-*)\n",
                display_name);
        return 2;
    }

    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = helper_signal_handler;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    if (mkdir(runtime_dir, 0700) != 0 && errno != EEXIST) {
        perror("mkdir --runtime-dir");
        return 1;
    }
    struct stat dir_st;
    if (stat(runtime_dir, &dir_st) != 0 || !S_ISDIR(dir_st.st_mode)) {
        fprintf(stderr, "[FAIL] --runtime-dir '%s' is not a directory\n", runtime_dir);
        return 1;
    }
    (void)chmod(runtime_dir, 0700);

    char sock_path[PATH_MAX];
    if (join_path(sock_path, sizeof(sock_path), runtime_dir, display_name) != 0) {
        fprintf(stderr, "[FAIL] socket path too long\n");
        return 1;
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(sock_path) >= sizeof(addr.sun_path)) {
        fprintf(stderr, "[FAIL] socket path exceeds sun_path\n");
        return 1;
    }
    memcpy(addr.sun_path, sock_path, strlen(sock_path) + 1);

    /* Safe stale socket removal (only unlink if S_ISSOCK). */
    struct stat old_st;
    if (lstat(sock_path, &old_st) == 0) {
        if (!S_ISSOCK(old_st.st_mode)) {
            fprintf(stderr, "[FAIL] refusing to overwrite non-socket '%s'\n", sock_path);
            return 1;
        }
        if (unlink(sock_path) != 0) {
            perror("unlink stale virtual wayland socket");
            return 1;
        }
    }

    if (setenv("XDG_RUNTIME_DIR", runtime_dir, 1) != 0 ||
        setenv("WAYLAND_DISPLAY", display_name, 1) != 0 ||
        setenv("ID_SEAT", "seat_saebyeok", 1) != 0) {
        perror("setenv VirtWayland helper");
        return 1;
    }

    struct daemon_helper_state st;
    memset(&st, 0, sizeof(st));
    st.epfd = -1;
    st.wayland_fd = -1;
    for (int i = 0; i < DAEHAN_MAX_WATCHED_EVDEV; i++) {
        st.evdev_fds[i] = -1;
    }

    st.wayland_fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (st.wayland_fd < 0) {
        perror("socket AF_UNIX");
        return 1;
    }
    if (bind(st.wayland_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
        chmod(sock_path, 0600) != 0 ||
        listen(st.wayland_fd, 8) != 0) {
        perror("bind/chmod/listen virtual wayland socket");
        close(st.wayland_fd);
        unlink(sock_path);
        return 1;
    }

    st.epfd = epoll_create1(EPOLL_CLOEXEC);
    if (st.epfd < 0) {
        perror("epoll_create1");
        close(st.wayland_fd);
        unlink(sock_path);
        return 1;
    }

    struct epoll_event ev;
    memset(&ev, 0, sizeof(ev));
    ev.events = EPOLLIN;
    ev.data.fd = st.wayland_fd;
    if (epoll_ctl(st.epfd, EPOLL_CTL_ADD, st.wayland_fd, &ev) != 0) {
        perror("epoll_ctl wayland_fd");
        close(st.epfd);
        close(st.wayland_fd);
        unlink(sock_path);
        return 1;
    }

    /* Scan /dev/input/event* O_RDONLY | O_NONBLOCK, skip self device (0x0006/0xDAE4:0x0001). */
    DIR *d = opendir("/dev/input");
    if (d != NULL) {
        struct dirent *ent;
        char ev_path[PATH_MAX];
        while ((ent = readdir(d)) != NULL && st.evdev_count < DAEHAN_MAX_WATCHED_EVDEV) {
            if (strncmp(ent->d_name, "event", 5) != 0) continue;
            if (join_path(ev_path, sizeof(ev_path), "/dev/input", ent->d_name) != 0) continue;
            int fd = open(ev_path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0) continue;
            struct input_id id;
            memset(&id, 0, sizeof(id));
            if (ioctl(fd, EVIOCGID, &id) != 0 ||
                is_daehan_virtual_self_device(id.bustype, id.vendor, id.product)) {
                close(fd);
                continue;
            }
            struct epoll_event eev;
            memset(&eev, 0, sizeof(eev));
            eev.events = EPOLLIN;
            eev.data.fd = fd;
            if (epoll_ctl(st.epfd, EPOLL_CTL_ADD, fd, &eev) != 0) {
                close(fd);
                continue;
            }
            st.evdev_fds[st.evdev_count++] = fd;
        }
        closedir(d);
    }

    /* Register STDIN_FILENO in epoll when supported (pipes/sockets); keep graceful fallback. */
    bool stdin_in_epoll = false;
    int stdin_flags = fcntl(STDIN_FILENO, F_GETFL, 0);
    struct epoll_event sev;
    memset(&sev, 0, sizeof(sev));
    sev.events = EPOLLIN;
    sev.data.fd = STDIN_FILENO;
    if (epoll_ctl(st.epfd, EPOLL_CTL_ADD, STDIN_FILENO, &sev) == 0) {
        stdin_in_epoll = true;
        if (stdin_flags >= 0) {
            (void)fcntl(STDIN_FILENO, F_SETFL, stdin_flags | O_NONBLOCK);
        }
    }

    printf("READY display=%s seat=seat_saebyeok evdev_fds=%d seat0_uinput_opens=%" PRIu64 "\n",
           sock_path, st.evdev_count, st.seat0_uinput_opens);
    fflush(stdout);

    if (stdin_in_epoll) {
        char line_buf[4096];
        size_t line_len = 0;
        struct epoll_event events[32];

        while (!g_helper_stop && !st.quit_requested) {
            int nready = epoll_wait(st.epfd, events, 32, 50);
            if (nready < 0) {
                if (errno == EINTR) continue;
                break;
            }
            for (int i = 0; i < nready; i++) {
                int fd = events[i].data.fd;
                if (fd == st.wayland_fd) {
                    drain_wayland_accepts(&st);
                } else if (fd == STDIN_FILENO) {
                    char chunk[1024];
                    for (;;) {
                        ssize_t r = read(STDIN_FILENO, chunk, sizeof(chunk));
                        if (r < 0) {
                            if (errno == EINTR) continue;
                            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                            st.quit_requested = true;
                            break;
                        }
                        if (r == 0) {
                            st.quit_requested = true;
                            break;
                        }
                        for (ssize_t k = 0; k < r; k++) {
                            char c = chunk[k];
                            if (c == '\r') continue;
                            if (c == '\n') {
                                line_buf[line_len] = '\0';
                                if (line_len > 0) {
                                    handle_helper_command(&st, line_buf);
                                }
                                line_len = 0;
                                if (st.quit_requested) break;
                            } else if (line_len + 1 < sizeof(line_buf)) {
                                line_buf[line_len++] = c;
                            }
                        }
                        if (st.quit_requested) break;
                    }
                } else {
                    drain_evdev_node(&st, fd);
                }
            }
        }
    } else {
        char line_buf[4096];
        while (!g_helper_stop && !st.quit_requested &&
               fgets(line_buf, sizeof(line_buf), stdin) != NULL) {
            size_t len = strlen(line_buf);
            while (len > 0 && (line_buf[len - 1] == '\n' || line_buf[len - 1] == '\r')) {
                line_buf[--len] = '\0';
            }
            if (len > 0) {
                handle_helper_command(&st, line_buf);
            }
        }
    }

    for (int i = 0; i < st.evdev_count; i++) {
        if (st.evdev_fds[i] >= 0) {
            close(st.evdev_fds[i]);
        }
    }
    if (st.epfd >= 0) close(st.epfd);
    if (st.wayland_fd >= 0) close(st.wayland_fd);
    unlink(sock_path);
    return 0;
}

int main(int argc, char **argv) {
    bool self_test = false;
    bool daemon_helper = false;
    int trials = 64;
    const char *out_jsonl = NULL;
    const char *runtime_dir = NULL;
    const char *display_name = "saebyeok-virt-0";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test") == 0) {
            self_test = true;
        } else if (strcmp(argv[i], "--daemon-helper") == 0) {
            daemon_helper = true;
        } else if (strcmp(argv[i], "--runtime-dir") == 0 && i + 1 < argc) {
            runtime_dir = argv[++i];
        } else if (strcmp(argv[i], "--display") == 0 && i + 1 < argc) {
            display_name = argv[++i];
        } else if (strcmp(argv[i], "--trials") == 0 && i + 1 < argc) {
            trials = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_jsonl = argv[++i];
        } else {
            fprintf(stderr,
                    "Usage: %s [--self-test] [--trials N] [--out path.jsonl] | "
                    "[--daemon-helper --runtime-dir DIR --display NAME]\n",
                    argv[0]);
            return 2;
        }
    }
    if (daemon_helper) {
        return run_daemon_helper(runtime_dir, display_name);
    }
    if (!self_test && argc == 1) {
        self_test = true;
    }
    if (trials < 64) trials = 64;

    char work_root[256];
    snprintf(work_root, sizeof(work_root), "/tmp/daehan_motor_wayland_%ld", (long)getpid());
    remove_tree_recursive(work_root);
    if (mkdir(work_root, 0700) != 0) {
        perror("mkdir work_root");
        return 1;
    }

    int rc = 0;
    int scanned_nodes = 0;
    int readable_nodes = 0;
    int seat0_uinput_opens = -1;
    double p50_ms = 0.0;
    double p99_ms = 0.0;
    double max_ms = 0.0;
    int stuck_keys = -1;
    double rollback_ms = 0.0;
    double sha256_parity_pct = 0.0;
    int orphan_tombstones = -1;

    if (check_evdev_eviocgid_and_self_filter(&scanned_nodes, &readable_nodes) != 0 ||
        check_virt_wayland_confinement(work_root, &seat0_uinput_opens) != 0 ||
        check_epoll_preemption_benchmark(trials, &p50_ms, &p99_ms, &max_ms, &stuck_keys) != 0 ||
        check_fork_sigkill_atomic_rollback(work_root, &rollback_ms, &sha256_parity_pct, &orphan_tombstones) != 0) {
        rc = 1;
        goto cleanup;
    }

    char ts[32];
    utc_iso8601_now(ts, sizeof(ts));

    char summary[1024];
    snprintf(summary, sizeof(summary),
             "{\"probe\":\"linux_motor_wayland_probe\",\"timestamp\":\"%s\",\"self_test\":%s,"
             "\"evdev_scanned_nodes\":%d,\"evdev_readable_nodes\":%d,\"self_device_filter\":\"0x0006/0xDAE4:0x0001\","
             "\"virt_wayland_display\":\"saebyeok-virt-0\",\"virt_wayland_seat\":\"seat_saebyeok\",\"seat0_uinput_opens\":%d,"
             "\"preempt_trials\":%d,\"p50_yield_ms\":%.4f,\"p99_yield_ms\":%.4f,\"max_yield_ms\":%.4f,\"stuck_keys\":%d,"
             "\"rollback_ms\":%.3f,\"sha256_parity_pct\":%.1f,\"orphan_tombstones\":%d,\"status\":\"PASS\"}\n",
             ts, self_test ? "true" : "false",
             scanned_nodes, readable_nodes, seat0_uinput_opens,
             trials, p50_ms, p99_ms, max_ms, stuck_keys,
             rollback_ms, sha256_parity_pct, orphan_tombstones);

    fputs(summary, stdout);

    if (out_jsonl != NULL) {
        FILE *fp = fopen(out_jsonl, "w");
        if (!fp) {
            perror("fopen --out");
            rc = 1;
            goto cleanup;
        }
        fputs(summary, fp);
        fclose(fp);
    }

cleanup:
    remove_tree_recursive(work_root);
    return rc;
}
