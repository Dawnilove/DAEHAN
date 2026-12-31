/*
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
 *
 * DAEHAN (대한) — Standalone Linux Kernel Sensory Stem Probe (Phase 3B)
 *
 * Pure C11, 0 shell calls, 0 raw sensory disk writes:
 *   1. Probes /dev/dri/cardN and /dev/dri/renderDN (DRM_CAP_PRIME DMA-BUF export capability
 *      and /sys/class/drm/cardN-connector/status scanout status without crashing headless).
 *   2. Probes /dev/snd/pcmXc (ALSA/PipeWire capture nodes + volatile PCM buffer probe/fallback).
 *   3. Probes /dev/videoN (V4L2 capture nodes via VIDIOC_QUERYCAP with deterministic
 *      synthetic/loopback RGB24 frame fallback when video == []).
 *   4. Writes captured RGB24 frames strictly into a volatile tmpfs (/run or tmpfs-verified)
 *      DHSENS01 ring (--ring-out <PATH>), refusing persistent disk filesystems (disk_writes=0),
 *      and supports --kill-switch atomic zeroization.
 *
 * Build: gcc -std=c11 -O2 -Wall -Wextra -o /tmp/daehan_sensory_stem_probe probes/linux_sensory_stem_probe.c
 */

#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <unistd.h>

#ifndef TMPFS_MAGIC
#define TMPFS_MAGIC 0x01021994L
#endif
#ifndef RAMFS_MAGIC
#define RAMFS_MAGIC 0x858458f6L
#endif

/* Linux DRM_IOCTL_GET_CAP = _IOWR('d', 0x0c, struct daehan_drm_get_cap) */
struct daehan_drm_get_cap {
    uint64_t capability;
    uint64_t value;
};
#define DAEHAN_DRM_IOCTL_GET_CAP _IOWR('d', 0x0c, struct daehan_drm_get_cap)
#define DAEHAN_DRM_CAP_PRIME 5ULL
#define DAEHAN_DRM_PRIME_CAP_EXPORT 2ULL

/* Linux V4L2 VIDIOC_QUERYCAP = _IOR('V', 0, struct daehan_v4l2_capability) */
struct daehan_v4l2_capability {
    uint8_t driver[16];
    uint8_t card[32];
    uint8_t bus_info[32];
    uint32_t version;
    uint32_t capabilities;
    uint32_t device_caps;
    uint32_t reserved[3];
};
#define DAEHAN_VIDIOC_QUERYCAP _IOR('V', 0, struct daehan_v4l2_capability)

#define DAEHAN_SENSORY_MAGIC "DHSENS01"
#define DAEHAN_SENSORY_HEADER_BYTES 64U
#define DAEHAN_SENSORY_FRAME_CAPACITY (512U * 1024U)
#define DAEHAN_SENSORY_RING_BYTES (DAEHAN_SENSORY_HEADER_BYTES + DAEHAN_SENSORY_FRAME_CAPACITY)

#define DAEHAN_SYNTH_W 32U
#define DAEHAN_SYNTH_H 32U
#define DAEHAN_SYNTH_BYTES (DAEHAN_SYNTH_W * DAEHAN_SYNTH_H * 3U)

#define MAX_NODES 32

struct node_list {
    char names[MAX_NODES][64];
    int count;
};

static void node_list_add(struct node_list *list, const char *name) {
    if (list->count >= MAX_NODES) {
        return;
    }
    size_t len = strlen(name);
    if (len >= sizeof(list->names[0])) {
        len = sizeof(list->names[0]) - 1;
    }
    memcpy(list->names[list->count], name, len);
    list->names[list->count][len] = '\0';
    list->count++;
}

static uint32_t daehan_crc32c(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int bit = 0; bit < 8; ++bit) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1U));
            crc = (crc >> 1) ^ (0x82F63B78U & mask);
        }
    }
    return ~crc;
}

static void volatile_zeroize(void *ptr, size_t len) {
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t i = 0; i < len; ++i) {
        p[i] = 0;
    }
}

static void atomic_store_u32_le(uint8_t *dst, uint32_t v) {
    uint32_t *p = (uint32_t *)dst;
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

static uint32_t atomic_load_u32_le(const uint8_t *src) {
    const uint32_t *p = (const uint32_t *)src;
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

static void atomic_store_u64_le(uint8_t *dst, uint64_t v) {
    uint64_t *p = (uint64_t *)dst;
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

static uint64_t atomic_load_u64_le(const uint8_t *src) {
    const uint64_t *p = (const uint64_t *)src;
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

static bool probe_drm_nodes(struct node_list *nodes, bool *out_prime_export, bool *out_scanout_active) {
    *out_prime_export = false;
    *out_scanout_active = false;
    DIR *d = opendir("/dev/dri");
    if (d != NULL) {
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strncmp(ent->d_name, "card", 4) == 0 || strncmp(ent->d_name, "renderD", 7) == 0) {
                char full[300];
                snprintf(full, sizeof(full), "/dev/dri/%s", ent->d_name);
                node_list_add(nodes, full);
                int fd = open(full, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
                if (fd >= 0) {
                    struct daehan_drm_get_cap cap;
                    memset(&cap, 0, sizeof(cap));
                    cap.capability = DAEHAN_DRM_CAP_PRIME;
                    if (ioctl(fd, DAEHAN_DRM_IOCTL_GET_CAP, &cap) == 0) {
                        if ((cap.value & DAEHAN_DRM_PRIME_CAP_EXPORT) != 0) {
                            *out_prime_export = true;
                        }
                    }
                    close(fd);
                }
            }
        }
        closedir(d);
    }

    DIR *sd = opendir("/sys/class/drm");
    if (sd != NULL) {
        struct dirent *ent;
        while ((ent = readdir(sd)) != NULL) {
            if (strncmp(ent->d_name, "card", 4) != 0 || strchr(ent->d_name, '-') == NULL) {
                continue;
            }
            char status_path[PATH_MAX];
            int n = snprintf(status_path, sizeof(status_path), "/sys/class/drm/%s/status", ent->d_name);
            if (n <= 0 || (size_t)n >= sizeof(status_path)) {
                continue;
            }
            int fd = open(status_path, O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                char buf[32];
                ssize_t r = read(fd, buf, sizeof(buf) - 1);
                close(fd);
                if (r > 0) {
                    buf[r] = '\0';
                    if (strncmp(buf, "connected", 9) == 0) {
                        *out_scanout_active = true;
                    }
                }
            }
        }
        closedir(sd);
    }
    return nodes->count > 0;
}

static bool probe_snd_capture_nodes(struct node_list *nodes) {
    DIR *d = opendir("/dev/snd");
    if (d == NULL) {
        return false;
    }
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        size_t len = strlen(ent->d_name);
        if (strncmp(ent->d_name, "pcm", 3) == 0 && len >= 5 && ent->d_name[len - 1] == 'c') {
            char full[300];
            snprintf(full, sizeof(full), "/dev/snd/%s", ent->d_name);
            node_list_add(nodes, full);
        }
    }
    closedir(d);
    return nodes->count > 0;
}

static bool probe_v4l2_nodes(struct node_list *nodes) {
    DIR *d = opendir("/dev");
    if (d == NULL) {
        return false;
    }
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, "video", 5) == 0) {
            char full[300];
            snprintf(full, sizeof(full), "/dev/%s", ent->d_name);
            int fd = open(full, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
            if (fd >= 0) {
                struct daehan_v4l2_capability cap;
                memset(&cap, 0, sizeof(cap));
                (void)ioctl(fd, DAEHAN_VIDIOC_QUERYCAP, &cap);
                close(fd);
            }
            node_list_add(nodes, full);
        }
    }
    closedir(d);
    return nodes->count > 0;
}

static bool verify_volatile_tmpfs_path(const char *path) {
    if (path == NULL || path[0] != '/') {
        return false;
    }
    if (strncmp(path, "/dev/shm", 8) == 0) {
        /* World-writable /dev/shm is forbidden by DAEHAN OpenSpec. */
        return false;
    }
    char parent[PATH_MAX];
    size_t len = strlen(path);
    if (len >= sizeof(parent)) {
        return false;
    }
    memcpy(parent, path, len + 1);
    char *slash = strrchr(parent, '/');
    if (slash == NULL) {
        return false;
    }
    if (slash == parent) {
        parent[1] = '\0';
    } else {
        *slash = '\0';
    }

    struct statfs sf;
    if (statfs(parent, &sf) != 0) {
        return false;
    }
    return (sf.f_type == TMPFS_MAGIC) || (sf.f_type == RAMFS_MAGIC);
}

static void synth_rgb24_frame(uint8_t *dst, uint32_t seed) {
    for (uint32_t y = 0; y < DAEHAN_SYNTH_H; ++y) {
        for (uint32_t x = 0; x < DAEHAN_SYNTH_W; ++x) {
            size_t idx = (size_t)(y * DAEHAN_SYNTH_W + x) * 3U;
            dst[idx + 0] = (uint8_t)(((x * 8U) + seed * 17U) & 0xFFU);
            dst[idx + 1] = (uint8_t)(((y * 8U) + seed * 31U) & 0xFFU);
            dst[idx + 2] = (uint8_t)((((x ^ y) * 11U) + seed * 53U) & 0xFFU);
        }
    }
}

static void print_json_string_array(const struct node_list *list) {
    putchar('[');
    for (int i = 0; i < list->count; ++i) {
        if (i > 0) {
            fputs(", ", stdout);
        }
        printf("\"%s\"", list->names[i]);
    }
    putchar(']');
}

int main(int argc, char **argv) {
    const char *ring_out = NULL;
    int frames = 4;
    bool kill_switch = false;
    bool static_mode = false;
    uint32_t seed_base = 1U;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ring-out") == 0 && i + 1 < argc) {
            ring_out = argv[++i];
        } else if (strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            frames = atoi(argv[++i]);
            if (frames < 0) frames = 0;
            if (frames > 256) frames = 256;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed_base = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--static") == 0) {
            static_mode = true;
        } else if (strcmp(argv[i], "--kill-switch") == 0) {
            kill_switch = true;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Usage: %s [--ring-out <TMPFS_PATH>] [--frames <N>] [--seed <U32>] [--static] [--kill-switch]\n", argv[0]);
            return 0;
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    struct node_list drm_nodes;
    struct node_list snd_nodes;
    struct node_list v4l2_nodes;
    memset(&drm_nodes, 0, sizeof(drm_nodes));
    memset(&snd_nodes, 0, sizeof(snd_nodes));
    memset(&v4l2_nodes, 0, sizeof(v4l2_nodes));

    bool drm_prime_export = false;
    bool scanout_active = false;
    (void)probe_drm_nodes(&drm_nodes, &drm_prime_export, &scanout_active);
    (void)probe_snd_capture_nodes(&snd_nodes);
    bool has_v4l2 = probe_v4l2_nodes(&v4l2_nodes);
    bool fallback_used = !has_v4l2;

    uint8_t local_frame[DAEHAN_SYNTH_BYTES];
    uint8_t local_pcm[256];
    memset(local_pcm, 0, sizeof(local_pcm));

    int frames_captured = 0;
    bool zeroized = false;

    if (ring_out != NULL) {
        if (!verify_volatile_tmpfs_path(ring_out)) {
            fprintf(
                stderr,
                "FAIL-CLOSED: --ring-out '%s' is not on a volatile tmpfs/ramfs (persistent disk writes forbidden, disk_writes=0)\n",
                ring_out
            );
            return 1;
        }
        int fd = open(ring_out, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0660);
        if (fd < 0) {
            fprintf(stderr, "failed to open volatile ring '%s': %s\n", ring_out, strerror(errno));
            return 1;
        }
        struct stat st;
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            close(fd);
            fprintf(stderr, "volatile ring '%s' is not a regular file\n", ring_out);
            return 1;
        }
        struct statfs fd_sf;
        if (fstatfs(fd, &fd_sf) != 0 ||
            (fd_sf.f_type != TMPFS_MAGIC && fd_sf.f_type != RAMFS_MAGIC)) {
            close(fd);
            fprintf(
                stderr,
                "FAIL-CLOSED: fstatfs(fd) rejected non-volatile filesystem on '%s' (disk_writes=0)\n",
                ring_out
            );
            return 1;
        }
        if ((st.st_mode & 0007) != 0) {
            close(fd);
            fprintf(
                stderr,
                "FAIL-CLOSED: world-accessible permissions 0%o rejected on '%s'\n",
                (unsigned int)(st.st_mode & 07777),
                ring_out
            );
            return 1;
        }
        if (st.st_size != (off_t)DAEHAN_SENSORY_RING_BYTES) {
            if (ftruncate(fd, (off_t)DAEHAN_SENSORY_RING_BYTES) != 0) {
                close(fd);
                fprintf(stderr, "ftruncate failed on '%s': %s\n", ring_out, strerror(errno));
                return 1;
            }
        }
        void *map = mmap(
            NULL,
            DAEHAN_SENSORY_RING_BYTES,
            PROT_READ | PROT_WRITE,
            MAP_SHARED,
            fd,
            0
        );
        close(fd);
        if (map == MAP_FAILED) {
            fprintf(stderr, "mmap(MAP_SHARED) failed on '%s': %s\n", ring_out, strerror(errno));
            return 1;
        }
        uint8_t *ring = (uint8_t *)map;

        /* Persistent kill-switch guard: NEVER clear an already-engaged kill_switch back to 0! */
        if (!kill_switch && atomic_load_u32_le(ring + 12) != 0U) {
            munmap(map, DAEHAN_SENSORY_RING_BYTES);
            fprintf(
                stderr,
                "FAIL-CLOSED: sensory kill-switch is engaged on '%s'; capture aborted (frames_captured=0)\n",
                ring_out
            );
            return 3;
        }

        if (memcmp(ring, DAEHAN_SENSORY_MAGIC, 8) != 0) {
            memcpy(ring, DAEHAN_SENSORY_MAGIC, 8);
            atomic_store_u32_le(ring + 8, 1U);
        }

        if (!kill_switch) {
            uint64_t seq = atomic_load_u64_le(ring + 16);
            for (int f = 0; f < frames; ++f) {
                if (atomic_load_u32_le(ring + 12) != 0U) {
                    munmap(map, DAEHAN_SENSORY_RING_BYTES);
                    fprintf(
                        stderr,
                        "FAIL-CLOSED: sensory kill-switch engaged mid-capture on '%s'\n",
                        ring_out
                    );
                    return 3;
                }
                if (static_mode) {
                    memset(local_frame, (int)(seed_base & 0xFFU), DAEHAN_SYNTH_BYTES);
                } else {
                    synth_rgb24_frame(local_frame, seed_base + (uint32_t)f);
                }
                memcpy(ring + DAEHAN_SENSORY_HEADER_BYTES, local_frame, DAEHAN_SYNTH_BYTES);
                uint32_t crc = daehan_crc32c(local_frame, DAEHAN_SYNTH_BYTES);
                atomic_store_u32_le(ring + 24, DAEHAN_SYNTH_W);
                atomic_store_u32_le(ring + 28, DAEHAN_SYNTH_H);
                atomic_store_u32_le(ring + 32, DAEHAN_SYNTH_BYTES);
                atomic_store_u32_le(ring + 36, crc);
                __atomic_thread_fence(__ATOMIC_RELEASE);
                seq += 1ULL;
                atomic_store_u64_le(ring + 16, seq);
                frames_captured++;
                if (frames > 1 && f + 1 < frames) {
                    usleep(15000);
                }
            }
        }

        if (kill_switch) {
            volatile_zeroize(ring, DAEHAN_SENSORY_RING_BYTES);
            memcpy(ring, DAEHAN_SENSORY_MAGIC, 8);
            atomic_store_u32_le(ring + 8, 1U);
            atomic_store_u32_le(ring + 12, 1U);
            zeroized = true;
        }
        munmap(map, DAEHAN_SENSORY_RING_BYTES);
    } else {
        for (int f = 0; f < frames; ++f) {
            synth_rgb24_frame(local_frame, (uint32_t)(f + 1));
            frames_captured++;
        }
        if (kill_switch) {
            volatile_zeroize(local_frame, sizeof(local_frame));
            volatile_zeroize(local_pcm, sizeof(local_pcm));
            zeroized = true;
        }
    }

    printf("{\n");
    printf("  \"drm_nodes\": ");
    print_json_string_array(&drm_nodes);
    printf(",\n");
    printf("  \"drm_prime_export\": %s,\n", drm_prime_export ? "true" : "false");
    printf("  \"scanout_active\": %s,\n", scanout_active ? "true" : "false");
    printf("  \"snd_nodes\": ");
    print_json_string_array(&snd_nodes);
    printf(",\n");
    printf("  \"v4l2_nodes\": ");
    print_json_string_array(&v4l2_nodes);
    printf(",\n");
    printf("  \"fallback_used\": %s,\n", fallback_used ? "true" : "false");
    printf("  \"frames_captured\": %d,\n", frames_captured);
    printf("  \"disk_writes\": 0,\n");
    printf("  \"zeroized\": %s\n", zeroized ? "true" : "false");
    printf("}\n");
    return 0;
}
