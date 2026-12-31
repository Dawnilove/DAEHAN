/* SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 */
/* Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN) */
/*
 * SAEBYEOK — Hardened C11 Linux Kernel Landlock v1..v5+ Execve & TCP Air-Gap Helper
 *
 * Enforces genuine Linux kernel Landlock LSM (`PR_SET_NO_NEW_PRIVS` +
 * `landlock_create_ruleset` + `landlock_add_rule` + `landlock_restrict_self` + `execv`)
 * for isolated subprocess confinement without requiring `unsafe` inside `saebyeok-gate`.
 *
 * Security Guarantees (Default-Deny + Subtree & Intermediate Symlink Defense):
 *   1. Zero Intermediate Symlinks & Zero TOCTOU (`open_nofollow_chain_from_root`):
 *      Every `--cwd`, `--home`, and `--ro` path is traversed component-by-component from `/`
 *      via `openat(..., O_PATH | O_NOFOLLOW | O_CLOEXEC)`. Any intermediate or leaf symlink,
 *      `.` or `..` segment fails closed with `ELOOP`/`EINVAL` (`exit 126`), and the opened
 *      file descriptor is passed directly to `landlock_add_rule` and `fchdir`.
 *   2. Broad Ancestor & Host Home Rejection:
 *      Rejects `/`, shallow system roots (`/home`, `/home/<user>`, `/root`, `/etc`, `/proc`,
 *      `/sys`, `/boot`, `/dev`, `/var`, `/tmp` top-level), and any directory matching or
 *      containing the real passwd/env home directory of the current UID.
 *   3. Fail-Closed Pre-Rule Subtree Inspection (`verify_clean_subtree_fd`):
 *      Because kernel Landlock `PATH_BENEATH` grants subtree access without blacklist
 *      carve-outs, every `--cwd`, `--home`, and `--ro` directory is recursively audited with
 *      `AT_SYMLINK_NOFOLLOW` (hard ceiling: depth <= 16, entries <= 4096) BEFORE adding a rule.
 *      Any descendant credential/config file (`.ssh`, `.gnupg`, `.aws`, `.config`, `.git`,
 *      `.env*`, `tokens.*`, `models.toml`, `*_hmac.key`, `*.pem`, `*.key`, etc.), descendant
 *      symlink, or special device/socket/FIFO node aborts setup immediately (`exit 126`).
 *   4. Complete TCP Network Air-Gap (Kernel Landlock ABI >= 4):
 *      Enables `LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP` with `0`
 *      port rules, blocking all IPv4/IPv6 TCP `bind()` and `connect()` syscalls with `EACCES`.
 *
 * Build:
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror \
 *       probes/saebyeok_landlock_exec.c -o target/release/saebyeok_landlock_exec
 *
 * Usage:
 *   saebyeok_landlock_exec --check-abi
 *   saebyeok_landlock_exec --cwd <DIR> --home <DIR> [--ro <PATH>]... -- <BIN> [ARGS...]
 */

#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pwd.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#ifndef __NR_landlock_create_ruleset
#define __NR_landlock_create_ruleset 444
#endif
#ifndef __NR_landlock_add_rule
#define __NR_landlock_add_rule 445
#endif
#ifndef __NR_landlock_restrict_self
#define __NR_landlock_restrict_self 446
#endif

#define SAEBYEOK_LANDLOCK_CREATE_RULESET_VERSION (1U << 0)
#define SAEBYEOK_LANDLOCK_RULE_PATH_BENEATH      1U

/* ABI v1..v5+ filesystem access bitmasks (ABI v5 adds LANDLOCK_ACCESS_FS_IOCTL_DEV = 1ULL << 15) */
#define SAEBYEOK_LL_FS_ABI_V1    ((1ULL << 13) - 1ULL)
#define SAEBYEOK_LL_FS_ABI_V2    ((1ULL << 14) - 1ULL)
#define SAEBYEOK_LL_FS_ABI_V3_V4 ((1ULL << 15) - 1ULL)
#define SAEBYEOK_LL_FS_ABI_V5    ((1ULL << 16) - 1ULL)

#define SAEBYEOK_LL_EXECUTE      (1ULL << 0)
#define SAEBYEOK_LL_WRITE_FILE   (1ULL << 1)
#define SAEBYEOK_LL_READ_FILE    (1ULL << 2)
#define SAEBYEOK_LL_READ_DIR     (1ULL << 3)
#define SAEBYEOK_LL_MAKE_CHAR    (1ULL << 6)
#define SAEBYEOK_LL_MAKE_BLOCK   (1ULL << 11)

/* ABI v4+ TCP network access bitmasks (0 rules added => complete TCP air-gap) */
#define SAEBYEOK_LL_NET_BIND_TCP    (1ULL << 0)
#define SAEBYEOK_LL_NET_CONNECT_TCP (1ULL << 1)
#define SAEBYEOK_LL_NET_ABI_V4      (SAEBYEOK_LL_NET_BIND_TCP | SAEBYEOK_LL_NET_CONNECT_TCP)

#define SAEBYEOK_LL_RO_DIR       (SAEBYEOK_LL_EXECUTE | SAEBYEOK_LL_READ_FILE | SAEBYEOK_LL_READ_DIR)
#define SAEBYEOK_LL_RO_EXEC_FILE (SAEBYEOK_LL_EXECUTE | SAEBYEOK_LL_READ_FILE)
#define SAEBYEOK_LL_RO_DATA_FILE (SAEBYEOK_LL_READ_FILE)
#define SAEBYEOK_LL_RW_DEV_FILE  (SAEBYEOK_LL_READ_FILE | SAEBYEOK_LL_WRITE_FILE)

#define SAEBYEOK_MAX_RO_PATHS          16
#define SAEBYEOK_MAX_SUBTREE_DEPTH     16
#define SAEBYEOK_MAX_SUBTREE_ENTRIES   4096
#define SAEBYEOK_LANDLOCK_EXIT         126

struct saebyeok_landlock_ruleset_attr_v1 {
    uint64_t handled_access_fs;
};

struct saebyeok_landlock_ruleset_attr_v4 {
    uint64_t handled_access_fs;
    uint64_t handled_access_net;
};

struct saebyeok_landlock_path_beneath_attr {
    uint64_t allowed_access;
    int32_t parent_fd;
} __attribute__((packed));

struct dev_ino_pair {
    bool valid;
    dev_t dev;
    ino_t ino;
};

static void fail_setup(const char *msg, int err_num) {
    if (err_num != 0) {
        fprintf(stderr, "SAEBYEOK_LANDLOCK_SETUP_FAILED: %s (errno=%d: %s)\n",
                msg, err_num, strerror(err_num));
    } else {
        fprintf(stderr, "SAEBYEOK_LANDLOCK_SETUP_FAILED: %s\n", msg);
    }
    _exit(SAEBYEOK_LANDLOCK_EXIT);
}

static bool ascii_eq_ci(const char *a, const char *b) {
    while (*a != '\0' && *b != '\0') {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

static bool ascii_starts_with_ci(const char *s, const char *prefix) {
    while (*prefix != '\0') {
        if (*s == '\0' || tolower((unsigned char)*s) != tolower((unsigned char)*prefix)) {
            return false;
        }
        ++s;
        ++prefix;
    }
    return true;
}

static bool ascii_ends_with_ci(const char *s, const char *suffix) {
    size_t slen = strlen(s);
    size_t xlen = strlen(suffix);
    if (slen < xlen) {
        return false;
    }
    return ascii_eq_ci(s + (slen - xlen), suffix);
}

static bool ascii_contains_ci(const char *haystack, const char *needle) {
    size_t hlen = strlen(haystack);
    size_t nlen = strlen(needle);
    if (nlen == 0 || hlen < nlen) {
        return false;
    }
    for (size_t i = 0; i + nlen <= hlen; ++i) {
        size_t j = 0;
        for (; j < nlen; ++j) {
            unsigned char a = (unsigned char)haystack[i + j];
            unsigned char b = (unsigned char)needle[j];
            if (tolower(a) != tolower(b)) {
                break;
            }
        }
        if (j == nlen) {
            return true;
        }
    }
    return false;
}

/* Checks a single filename/directory component against protected credential/config patterns. */
static bool entry_name_is_denied(const char *name) {
    if (name == NULL || name[0] == '\0') {
        return true;
    }
    /* Strip trailing dots/spaces for case-insensitive segment matching (e.g. ".git.") */
    char trimmed[NAME_MAX + 1];
    size_t nlen = strlen(name);
    if (nlen > NAME_MAX) {
        return true;
    }
    memcpy(trimmed, name, nlen + 1);
    while (nlen > 0 && (trimmed[nlen - 1] == '.' || trimmed[nlen - 1] == ' ')) {
        if (nlen == 1 && trimmed[0] == '.') {
            break;
        }
        trimmed[--nlen] = '\0';
    }

    static const char *const exact_denied[] = {
        ".ssh",
        ".gnupg",
        ".aws",
        ".kube",
        ".docker",
        ".config",
        ".git",
        ".netrc",
        ".npmrc",
        ".pypirc",
        ".saebyeok",
        ".daehan",
        "tokens.json",
        "tokens.toml",
        "models.toml",
        "health_hmac.key",
        "gate_hmac.key",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "authorized_keys",
        "credentials",
        "credentials.json",
    };
    for (size_t i = 0; i < sizeof(exact_denied) / sizeof(exact_denied[0]); ++i) {
        if (ascii_eq_ci(trimmed, exact_denied[i])) {
            return true;
        }
    }

    if (ascii_eq_ci(trimmed, ".env") || ascii_starts_with_ci(trimmed, ".env.")) {
        return true;
    }

    static const char *const suffix_denied[] = {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".kdbx",
    };
    for (size_t i = 0; i < sizeof(suffix_denied) / sizeof(suffix_denied[0]); ++i) {
        if (ascii_ends_with_ci(trimmed, suffix_denied[i])) {
            return true;
        }
    }
    return false;
}

static bool path_is_denied(const char *path) {
    if (path == NULL || path[0] == '\0') {
        return true;
    }
    if (strstr(path, "..") != NULL) {
        return true;
    }
    static const char *const denied_tokens[] = {
        "/.ssh",
        "/.config/saebyeok",
        "/.config/daehan",
        "tokens.json",
        "tokens.toml",
        "models.toml",
        "health_hmac.key",
        "gate_hmac.key",
        "/.aws",
        "/.gnupg",
        "/.env",
        "/.git",
    };
    for (size_t i = 0; i < sizeof(denied_tokens) / sizeof(denied_tokens[0]); ++i) {
        if (ascii_contains_ci(path, denied_tokens[i])) {
            return true;
        }
    }
    return false;
}

static void record_home_and_ancestors(
    const char *raw_home,
    struct dev_ino_pair *forbidden_out,
    size_t cap,
    size_t *count_io
) {
    if (raw_home == NULL || raw_home[0] != '/') {
        return;
    }
    char resolved[PATH_MAX];
    const char *base = realpath(raw_home, resolved);
    if (base == NULL) {
        base = raw_home;
    }
    char buf[PATH_MAX];
    size_t blen = strlen(base);
    if (blen == 0 || blen >= sizeof(buf)) {
        return;
    }
    memcpy(buf, base, blen + 1);
    while (true) {
        struct stat st;
        if (stat(buf, &st) == 0 && *count_io < cap) {
            forbidden_out[*count_io].valid = true;
            forbidden_out[*count_io].dev = st.st_dev;
            forbidden_out[*count_io].ino = st.st_ino;
            (*count_io)++;
        }
        if (strcmp(buf, "/") == 0) {
            break;
        }
        char *slash = strrchr(buf, '/');
        if (slash == NULL) {
            break;
        }
        if (slash == buf) {
            buf[1] = '\0';
        } else {
            *slash = '\0';
        }
    }
}

static size_t collect_forbidden_home_ancestors(struct dev_ino_pair *out, size_t cap) {
    size_t count = 0;
    const char *env_home = getenv("HOME");
    record_home_and_ancestors(env_home, out, cap, &count);

    struct passwd *pw = getpwuid(getuid());
    if (pw != NULL && pw->pw_dir != NULL) {
        record_home_and_ancestors(pw->pw_dir, out, cap, &count);
    }
    return count;
}

/*
 * Stepwise `openat(..., O_PATH | O_NOFOLLOW | O_CLOEXEC)` from `/` so NO intermediate or leaf
 * symlink can ever be traversed, and NO `.` / `..` component is accepted.
 * Enforces minimum component depth policies (rejects `/`, `/home`, `/home/<user>`, `/root`,
 * `/etc`, `/proc`, `/sys`, `/boot`, `/dev`, top-level `/tmp`, top-level `/var`, and any directory
 * matching the user's home directory or any ancestor of it).
 */
static int open_user_path_strict_nofollow(
    const char *path,
    bool must_be_dir,
    const struct dev_ino_pair *forbidden_ancestors,
    size_t forbidden_count,
    struct stat *out_st
) {
    if (path == NULL || path[0] != '/') {
        errno = EINVAL;
        return -1;
    }

    int cur_fd = open("/", O_PATH | O_DIRECTORY | O_CLOEXEC);
    if (cur_fd < 0) {
        return -1;
    }

    char first_seg[NAME_MAX + 1];
    first_seg[0] = '\0';
    size_t depth = 0;
    const char *p = path;

    while (*p != '\0') {
        while (*p == '/') {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        const char *end = p;
        while (*end != '\0' && *end != '/') {
            ++end;
        }
        size_t seg_len = (size_t)(end - p);
        if (seg_len == 0 || seg_len > NAME_MAX) {
            close(cur_fd);
            errno = ENAMETOOLONG;
            return -1;
        }

        char seg[NAME_MAX + 1];
        memcpy(seg, p, seg_len);
        seg[seg_len] = '\0';

        if (strcmp(seg, ".") == 0 || strcmp(seg, "..") == 0 || entry_name_is_denied(seg)) {
            close(cur_fd);
            errno = EACCES;
            return -1;
        }
        if (depth == 0) {
            memcpy(first_seg, seg, seg_len + 1);
        }

        int next_fd = openat(cur_fd, seg, O_PATH | O_NOFOLLOW | O_CLOEXEC);
        int saved_err = errno;
        close(cur_fd);
        if (next_fd < 0) {
            errno = saved_err;
            return -1;
        }

        struct stat st;
        if (fstat(next_fd, &st) != 0) {
            saved_err = errno;
            close(next_fd);
            errno = saved_err;
            return -1;
        }
        if (S_ISLNK(st.st_mode)) {
            close(next_fd);
            errno = ELOOP;
            return -1;
        }

        /* Check if more non-slash path components follow; if so, this component MUST be a dir. */
        const char *lookahead = end;
        while (*lookahead == '/') {
            ++lookahead;
        }
        if (*lookahead != '\0' && !S_ISDIR(st.st_mode)) {
            close(next_fd);
            errno = ENOTDIR;
            return -1;
        }

        cur_fd = next_fd;
        depth++;
        p = end;
    }

    /* Reject `/` (depth 0) and any single-component top-level root (`/tmp`, `/home`, `/var`, ...). */
    if (depth < 2) {
        close(cur_fd);
        errno = EACCES;
        return -1;
    }

    /* Reject sensitive OS trees and broad user home roots (`/home/<user>`, `/Users/<user>`, `/root/...`). */
    if (ascii_eq_ci(first_seg, "etc")
        || ascii_eq_ci(first_seg, "proc")
        || ascii_eq_ci(first_seg, "sys")
        || ascii_eq_ci(first_seg, "boot")
        || ascii_eq_ci(first_seg, "dev")
        || ascii_eq_ci(first_seg, "root")) {
        close(cur_fd);
        errno = EACCES;
        return -1;
    }
    if ((ascii_eq_ci(first_seg, "home") || ascii_eq_ci(first_seg, "users")) && depth < 3) {
        close(cur_fd);
        errno = EACCES;
        return -1;
    }

    struct stat final_st;
    if (fstat(cur_fd, &final_st) != 0) {
        int saved = errno;
        close(cur_fd);
        errno = saved;
        return -1;
    }
    if (must_be_dir && !S_ISDIR(final_st.st_mode)) {
        close(cur_fd);
        errno = ENOTDIR;
        return -1;
    }
    if (!S_ISDIR(final_st.st_mode) && !S_ISREG(final_st.st_mode)) {
        close(cur_fd);
        errno = EACCES;
        return -1;
    }

    /* Reject if target equals the user's real home directory or any ancestor of it. */
    for (size_t i = 0; i < forbidden_count; ++i) {
        if (forbidden_ancestors[i].valid
            && forbidden_ancestors[i].dev == final_st.st_dev
            && forbidden_ancestors[i].ino == final_st.st_ino) {
            close(cur_fd);
            errno = EACCES;
            return -1;
        }
    }

    if (out_st != NULL) {
        *out_st = final_st;
    }
    return cur_fd;
}

static void scan_dir_fd_recursive(int dir_rd_fd, size_t depth, size_t *entries_seen) {
    if (depth > SAEBYEOK_MAX_SUBTREE_DEPTH) {
        close(dir_rd_fd);
        fail_setup("sandbox directory exceeds maximum Landlock subtree depth (16)", E2BIG);
    }

    DIR *dirp = fdopendir(dir_rd_fd);
    if (dirp == NULL) {
        int saved = errno;
        close(dir_rd_fd);
        fail_setup("fdopendir failed during Landlock subtree verification", saved);
    }

    while (true) {
        errno = 0;
        struct dirent *de = readdir(dirp);
        if (de == NULL) {
            if (errno != 0) {
                int saved = errno;
                closedir(dirp);
                fail_setup("readdir failed during Landlock subtree verification", saved);
            }
            break;
        }
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) {
            continue;
        }

        (*entries_seen)++;
        if (*entries_seen > SAEBYEOK_MAX_SUBTREE_ENTRIES) {
            closedir(dirp);
            fail_setup("sandbox directory exceeds 4096-entry Landlock subtree audit cap", E2BIG);
        }

        if (entry_name_is_denied(de->d_name)) {
            closedir(dirp);
            fail_setup("sandbox subtree contains denied credential or configuration entry", EACCES);
        }

        int cur_dfd = dirfd(dirp);
        struct stat st;
        if (fstatat(cur_dfd, de->d_name, &st, AT_SYMLINK_NOFOLLOW) != 0) {
            int saved = errno;
            closedir(dirp);
            fail_setup("fstatat failed during Landlock subtree verification", saved);
        }

        if (S_ISLNK(st.st_mode)) {
            closedir(dirp);
            fail_setup("symlink inside Landlock sandbox subtree is forbidden", ELOOP);
        }
        if (!S_ISDIR(st.st_mode) && !S_ISREG(st.st_mode)) {
            closedir(dirp);
            fail_setup("special device/FIFO/socket inside Landlock sandbox subtree is forbidden", EACCES);
        }

        if (S_ISDIR(st.st_mode)) {
            int child_fd = openat(
                cur_dfd,
                de->d_name,
                O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC
            );
            if (child_fd < 0) {
                int saved = errno;
                closedir(dirp);
                fail_setup("openat child dir failed during Landlock subtree verification", saved);
            }
            scan_dir_fd_recursive(child_fd, depth + 1, entries_seen);
        }
    }

    closedir(dirp);
}

/* Verifies an already-opened `O_PATH` directory fd has a 100% clean subtree before `PATH_BENEATH`. */
static void verify_clean_subtree_fd(int path_fd) {
    int rd_fd = openat(path_fd, ".", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (rd_fd < 0) {
        fail_setup("unable to open sandbox directory for pre-rule subtree inspection", errno);
    }
    size_t entries_seen = 0;
    scan_dir_fd_recursive(rd_fd, 0, &entries_seen);
}

static uint64_t query_landlock_fs_mask(long *out_abi) {
    errno = 0;
    long abi = syscall(
        __NR_landlock_create_ruleset,
        NULL,
        0,
        SAEBYEOK_LANDLOCK_CREATE_RULESET_VERSION
    );
    if (abi < 1) {
        return 0;
    }
    if (out_abi != NULL) {
        *out_abi = abi;
    }
    if (abi >= 5) {
        return SAEBYEOK_LL_FS_ABI_V5;
    }
    if (abi >= 3) {
        return SAEBYEOK_LL_FS_ABI_V3_V4;
    }
    if (abi == 2) {
        return SAEBYEOK_LL_FS_ABI_V2;
    }
    return SAEBYEOK_LL_FS_ABI_V1;
}

static int create_landlock_ruleset(long abi, uint64_t fs_mask) {
    if (abi >= 4) {
        struct saebyeok_landlock_ruleset_attr_v4 attr4;
        memset(&attr4, 0, sizeof(attr4));
        attr4.handled_access_fs = fs_mask;
        attr4.handled_access_net = SAEBYEOK_LL_NET_ABI_V4;
        return (int)syscall(__NR_landlock_create_ruleset, &attr4, sizeof(attr4), 0);
    }
    struct saebyeok_landlock_ruleset_attr_v1 attr1;
    memset(&attr1, 0, sizeof(attr1));
    attr1.handled_access_fs = fs_mask;
    return (int)syscall(__NR_landlock_create_ruleset, &attr1, sizeof(attr1), 0);
}

static int add_rule_for_open_fd(
    int ruleset_fd,
    int fd,
    const struct stat *st,
    uint64_t dir_access,
    uint64_t file_access,
    uint64_t fs_mask,
    bool required
) {
    uint64_t access = S_ISDIR(st->st_mode) ? (dir_access & fs_mask) : (file_access & fs_mask);
    if (access == 0) {
        if (required) {
            errno = EINVAL;
            return -1;
        }
        return 0;
    }

    struct saebyeok_landlock_path_beneath_attr rule;
    memset(&rule, 0, sizeof(rule));
    rule.allowed_access = access;
    rule.parent_fd = fd;

    return (int)syscall(
        __NR_landlock_add_rule,
        ruleset_fd,
        SAEBYEOK_LANDLOCK_RULE_PATH_BENEATH,
        &rule,
        0
    );
}

static int add_system_path_rule(
    int ruleset_fd,
    const char *path,
    uint64_t dir_access,
    uint64_t file_access,
    uint64_t fs_mask,
    bool required
) {
    errno = 0;
    int fd = open(path, O_PATH | O_CLOEXEC);
    if (fd < 0) {
        int e = errno;
        if (!required && (e == ENOENT || e == ENOTDIR || e == EACCES || e == ELOOP)) {
            return 0;
        }
        return -1;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return -1;
    }

    int rc = add_rule_for_open_fd(ruleset_fd, fd, &st, dir_access, file_access, fs_mask, required);
    int saved = errno;
    close(fd);
    errno = saved;
    return rc;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--check-abi") == 0) {
        long abi = 0;
        uint64_t mask = query_landlock_fs_mask(&abi);
        if (mask == 0 || abi < 1) {
            fail_setup("kernel Landlock LSM unavailable", errno);
        }
        printf("SAEBYEOK_LANDLOCK_ABI=%ld NET_TCP_AIRGAP=%d\n", abi, abi >= 4 ? 1 : 0);
        return 0;
    }

    const char *cwd_path = NULL;
    const char *home_path = NULL;
    const char *ro_paths[SAEBYEOK_MAX_RO_PATHS];
    size_t ro_count = 0;
    int target_idx = -1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--") == 0) {
            target_idx = i + 1;
            break;
        }
        if (strcmp(argv[i], "--cwd") == 0 && i + 1 < argc) {
            cwd_path = argv[++i];
        } else if (strcmp(argv[i], "--home") == 0 && i + 1 < argc) {
            home_path = argv[++i];
        } else if (strcmp(argv[i], "--ro") == 0 && i + 1 < argc) {
            if (ro_count >= SAEBYEOK_MAX_RO_PATHS) {
                fail_setup("too many --ro paths", 0);
            }
            ro_paths[ro_count++] = argv[++i];
        } else {
            fail_setup("invalid argument syntax", 0);
        }
    }

    if (cwd_path == NULL || home_path == NULL || target_idx < 0 || target_idx >= argc) {
        fail_setup("missing --cwd, --home, or target binary after --", 0);
    }

    const char *target_bin = argv[target_idx];
    if (cwd_path[0] != '/' || home_path[0] != '/' || target_bin[0] != '/') {
        fail_setup("cwd, home, and target binary must be absolute paths", 0);
    }
    if (path_is_denied(cwd_path) || path_is_denied(home_path) || path_is_denied(target_bin)) {
        fail_setup("path overlaps Landlock-denied credential or configuration path", 0);
    }
    for (size_t i = 0; i < ro_count; ++i) {
        if (ro_paths[i][0] != '/' || path_is_denied(ro_paths[i])) {
            fail_setup("--ro path must be absolute and non-denied", 0);
        }
    }
    for (int i = target_idx + 1; i < argc; ++i) {
        if (path_is_denied(argv[i])) {
            fail_setup("target argv references Landlock-denied credential or config path", 0);
        }
    }

    /* Resolve target binary to a regular executable file (reject directories/devices). */
    char resolved_bin[PATH_MAX];
    if (realpath(target_bin, resolved_bin) == NULL) {
        fail_setup("realpath(target_bin) failed", errno);
    }
    if (path_is_denied(resolved_bin)) {
        fail_setup("resolved target binary overlaps Landlock-denied path", 0);
    }
    struct stat bin_check_st;
    if (stat(resolved_bin, &bin_check_st) != 0 || !S_ISREG(bin_check_st.st_mode)) {
        fail_setup("target binary must resolve to a regular executable file", errno);
    }

    struct dev_ino_pair forbidden_ancestors[64];
    memset(forbidden_ancestors, 0, sizeof(forbidden_ancestors));
    size_t forbidden_count = collect_forbidden_home_ancestors(
        forbidden_ancestors,
        sizeof(forbidden_ancestors) / sizeof(forbidden_ancestors[0])
    );

    /* Open and audit --cwd, --home, and --ro BEFORE creating/adding Landlock rules (zero TOCTOU). */
    struct stat cwd_st;
    int cwd_fd = open_user_path_strict_nofollow(
        cwd_path,
        true,
        forbidden_ancestors,
        forbidden_count,
        &cwd_st
    );
    if (cwd_fd < 0) {
        fail_setup("--cwd rejected (intermediate symlink, shallow/home root, or invalid dir)", errno);
    }
    verify_clean_subtree_fd(cwd_fd);

    struct stat home_st;
    int home_fd = open_user_path_strict_nofollow(
        home_path,
        true,
        forbidden_ancestors,
        forbidden_count,
        &home_st
    );
    if (home_fd < 0) {
        int saved = errno;
        close(cwd_fd);
        fail_setup("--home rejected (intermediate symlink, shallow/home root, or invalid dir)", saved);
    }
    verify_clean_subtree_fd(home_fd);

    int ro_fds[SAEBYEOK_MAX_RO_PATHS];
    struct stat ro_sts[SAEBYEOK_MAX_RO_PATHS];
    for (size_t i = 0; i < ro_count; ++i) {
        ro_fds[i] = open_user_path_strict_nofollow(
            ro_paths[i],
            false,
            forbidden_ancestors,
            forbidden_count,
            &ro_sts[i]
        );
        if (ro_fds[i] < 0) {
            int saved = errno;
            for (size_t k = 0; k < i; ++k) {
                close(ro_fds[k]);
            }
            close(home_fd);
            close(cwd_fd);
            fail_setup("--ro rejected (intermediate symlink, shallow/home root, or invalid path)", saved);
        }
        if (S_ISDIR(ro_sts[i].st_mode)) {
            verify_clean_subtree_fd(ro_fds[i]);
        }
    }

    long abi = 0;
    uint64_t fs_mask = query_landlock_fs_mask(&abi);
    if (fs_mask == 0 || abi < 1) {
        fail_setup("kernel Landlock LSM unavailable", errno);
    }

    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        fail_setup("prctl(PR_SET_NO_NEW_PRIVS) failed", errno);
    }

    int ruleset_fd = create_landlock_ruleset(abi, fs_mask);
    if (ruleset_fd < 0) {
        fail_setup("landlock_create_ruleset failed", errno);
    }

    uint64_t rw_dir_access = fs_mask & ~(SAEBYEOK_LL_MAKE_CHAR | SAEBYEOK_LL_MAKE_BLOCK);

    /* 1. Required RW isolated sandbox dirs (using pre-verified O_PATH fds directly) */
    if (add_rule_for_open_fd(ruleset_fd, cwd_fd, &cwd_st, rw_dir_access, 0, fs_mask, true) != 0) {
        int saved = errno;
        close(ruleset_fd);
        fail_setup("landlock_add_rule(--cwd) failed", saved);
    }
    if (add_rule_for_open_fd(ruleset_fd, home_fd, &home_st, rw_dir_access, 0, fs_mask, true) != 0) {
        int saved = errno;
        close(ruleset_fd);
        fail_setup("landlock_add_rule(--home) failed", saved);
    }
    close(home_fd);

    /* 2. Required canonical target binary (read + execute regular file only) */
    if (add_system_path_rule(
            ruleset_fd,
            resolved_bin,
            0,
            SAEBYEOK_LL_RO_EXEC_FILE,
            fs_mask,
            true
        ) != 0) {
        int saved = errno;
        close(cwd_fd);
        close(ruleset_fd);
        fail_setup("landlock_add_rule(target_bin) failed", saved);
    }

    /* 3. Optional caller-provided read-only paths (using pre-verified O_PATH fds) */
    for (size_t i = 0; i < ro_count; ++i) {
        int rc = add_rule_for_open_fd(
            ruleset_fd,
            ro_fds[i],
            &ro_sts[i],
            SAEBYEOK_LL_RO_DIR,
            SAEBYEOK_LL_RO_EXEC_FILE,
            fs_mask,
            true
        );
        int saved = errno;
        close(ro_fds[i]);
        if (rc != 0) {
            for (size_t k = i + 1; k < ro_count; ++k) {
                close(ro_fds[k]);
            }
            close(cwd_fd);
            close(ruleset_fd);
            fail_setup("landlock_add_rule(--ro) failed", saved);
        }
    }

    /* 4. Standard system runtime dirs (read-only + execute) */
    static const char *const ro_exec_dirs[] = {
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/lib32",
        "/etc/ssl",
        "/etc/ca-certificates",
        "/etc/ld.so.conf.d",
        "/etc/alternatives",
        "/proc/self",
    };
    for (size_t i = 0; i < sizeof(ro_exec_dirs) / sizeof(ro_exec_dirs[0]); ++i) {
        if (add_system_path_rule(
                ruleset_fd,
                ro_exec_dirs[i],
                SAEBYEOK_LL_RO_DIR,
                SAEBYEOK_LL_RO_EXEC_FILE,
                fs_mask,
                false
            ) != 0) {
            int saved = errno;
            close(cwd_fd);
            close(ruleset_fd);
            fail_setup("landlock_add_rule(system_ro_dir) failed", saved);
        }
    }

    /* 5. Essential system read-only runtime config & CSPRNG device files */
    static const char *const ro_data_files[] = {
        "/etc/ld.so.cache",
        "/etc/ld.so.conf",
        "/etc/localtime",
        "/dev/zero",
        "/dev/urandom",
        "/dev/random",
    };
    for (size_t i = 0; i < sizeof(ro_data_files) / sizeof(ro_data_files[0]); ++i) {
        if (add_system_path_rule(
                ruleset_fd,
                ro_data_files[i],
                SAEBYEOK_LL_RO_DIR,
                SAEBYEOK_LL_RO_DATA_FILE,
                fs_mask,
                false
            ) != 0) {
            int saved = errno;
            close(cwd_fd);
            close(ruleset_fd);
            fail_setup("landlock_add_rule(system_ro_file) failed", saved);
        }
    }

    /* 6. /dev/null read+write for standard CLI stream redirections */
    if (add_system_path_rule(
            ruleset_fd,
            "/dev/null",
            0,
            SAEBYEOK_LL_RW_DEV_FILE,
            fs_mask,
            false
        ) != 0) {
        int saved = errno;
        close(cwd_fd);
        close(ruleset_fd);
        fail_setup("landlock_add_rule(/dev/null) failed", saved);
    }

    /* 0 LANDLOCK_RULE_NET_PORT rules added: when ABI >= 4, TCP bind/connect is 100% air-gapped! */
    if (syscall(__NR_landlock_restrict_self, ruleset_fd, 0) != 0) {
        int saved = errno;
        close(cwd_fd);
        close(ruleset_fd);
        fail_setup("landlock_restrict_self failed", saved);
    }
    close(ruleset_fd);

    /* Zero-TOCTOU chdir via the exact pre-verified cwd_fd! */
    if (fchdir(cwd_fd) != 0) {
        int saved = errno;
        close(cwd_fd);
        fail_setup("fchdir(--cwd) failed", saved);
    }
    close(cwd_fd);

    execv(resolved_bin, &argv[target_idx]);
    fail_setup("execv(target_bin) failed", errno);
    return SAEBYEOK_LANDLOCK_EXIT;
}
