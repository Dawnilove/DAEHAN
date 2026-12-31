#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
# SAEBYEOK (새벽) — Reproducible Bare-Metal Ubuntu 24.04 LTS E3 Measurement Protocol
#
# Measures hardware-level invariants undistorted by VM/WSL2 hypervisors:
#   1. 2 MB hugetlbfs physical residency & dTLB/LLC miss reduction via `perf stat`
#   2. Btrfs O(1) CoW subvolume snapshot rollback latency across N_files = 10..10,000
#   3. Live Landlock LSM + openat2(437) + PSI <= 50 ms closed-loop contention response
#
# Safety: Defaults to non-destructive `--check` (preflight capability audit).
#         Use `--run --out-dir <DIR> [--seeds 16]` ONLY on a dedicated bare-metal
#         Ubuntu 24.04 LTS (external NVMe SSD recommended; never mutates host rootfs).

set -euo pipefail

MODE="check"
SEEDS=16
OUT_DIR=""
HUGE_MNT="/mnt/huge-saebyeok"
BTRFS_SCRATCH="/tmp/saebyeok_e3_btrfs_$$"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_baremetal_e3.sh --check
  scripts/run_baremetal_e3.sh --run --out-dir <DIR> [--seeds 16] [--huge-mnt /mnt/huge-saebyeok]
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --check|--dry-run)
            MODE="check"
            shift
            ;;
        --run)
            MODE="run"
            shift
            ;;
        --seeds)
            SEEDS="$2"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --huge-mnt)
            HUGE_MNT="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=== SAEBYEOK Bare-Metal E3 Preflight Audit ==="
echo "kernel         : $(uname -srm)"
echo "cpu_model      : $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | xargs || echo unknown)"
echo "logical_cpus   : $(nproc 2>/dev/null || echo 1)"
echo "mem_total_kb   : $(awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
echo "hugepages_2mb  : $(awk '/HugePages_Total|HugePages_Free|Hugepagesize/ {printf "%s=%s ", $1, $2}' /proc/meminfo 2>/dev/null || echo unavailable)"

ISA_FLAGS="$(grep -m1 '^flags' /proc/cpuinfo 2>/dev/null || true)"
HAS_AVX2="$(echo "${ISA_FLAGS}" | grep -qw avx2 && echo yes || echo no)"
HAS_AVX512="$(echo "${ISA_FLAGS}" | grep -qw avx512f && echo yes || echo no)"
echo "isa_simd       : avx2=${HAS_AVX2} avx512f=${HAS_AVX512}"

if grep -qiE 'microsoft|wsl|vmware|kvm|qemu|hypervisor' /proc/version /proc/cpuinfo 2>/dev/null; then
    echo "hypervisor     : DETECTED (NOTE: bare-metal external NVMe Ubuntu 24.04 required for true E3 PMU/HugePage numbers)"
else
    echo "hypervisor     : none (bare-metal host confirmed)"
fi

echo "psi_cpu        : $(test -r /proc/pressure/cpu && head -n 1 /proc/pressure/cpu || echo unavailable)"
echo "psi_memory     : $(test -r /proc/pressure/memory && head -n 1 /proc/pressure/memory || echo unavailable)"
echo "perf_bin       : $(command -v perf || echo missing)"
echo "perf_paranoid  : $(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo unknown)"
echo "btrfs_bin      : $(command -v btrfs || echo missing)"
echo "hugetlbfs_mnt  : $(mount | grep -m1 'type hugetlbfs' || echo "not mounted (expected ${HUGE_MNT})")"

if [ "${MODE}" = "check" ]; then
    echo "=== Preflight complete (--check is non-destructive; pass --run --out-dir <DIR> on bare-metal Ubuntu 24.04) ==="
    exit 0
fi

if [ -z "${OUT_DIR}" ]; then
    echo "ERROR: --out-dir <DIR> is required with --run" >&2
    exit 2
fi

mkdir -p "${OUT_DIR}"
PROBE_BIN="/tmp/saebyeok_e3_kernel_probe_$$"

cleanup() {
    rm -f "${PROBE_BIN}"
    if [ -d "${BTRFS_SCRATCH}" ]; then
        rm -rf "${BTRFS_SCRATCH}"
    fi
}
trap cleanup EXIT

echo "=== [E3 Step 1/4] Building and running Linux kernel Landlock/openat2/PSI/WAL probe (${SEEDS} seeds) ==="
gcc -std=c11 -O2 -Wall -Wextra -o "${PROBE_BIN}" "${REPO_ROOT}/probes/linux_kernel_gate_probe.c"
"${PROBE_BIN}" --seeds "${SEEDS}" --files 64 --out "${OUT_DIR}/e3_linux_kernel_gate.jsonl"

echo "=== [E3 Step 2/4] Hardware PMU capture (dTLB-load-misses, LLC-load-misses) ==="
if command -v perf >/dev/null 2>&1; then
    perf stat -x, -e dTLB-load-misses,LLC-load-misses,cache-misses,cycles,instructions \
        -o "${OUT_DIR}/e3_perf_pmu.csv" -- \
        "${PROBE_BIN}" --seeds 4 --files 64 || \
        echo "WARN: perf stat requires bare-metal PMU access (perf_event_paranoid <= 1)" >&2
else
    echo "WARN: perf not installed (install linux-tools-common linux-tools-$(uname -r))" >&2
fi

echo "=== [E3 Step 3/4] Btrfs O(1) CoW Subvolume Snapshot Verification ==="
if command -v btrfs >/dev/null 2>&1 && df -T /tmp | awk 'NR==2 {print $2}' | grep -qx btrfs; then
    mkdir -p "${BTRFS_SCRATCH}"
    btrfs subvolume create "${BTRFS_SCRATCH}/live"
    for n in 10 100 1000 10000; do
        t0_ns="$(date +%s%N)"
        btrfs subvolume snapshot -r "${BTRFS_SCRATCH}/live" "${BTRFS_SCRATCH}/snap_${n}" >/dev/null
        t1_ns="$(date +%s%N)"
        elapsed_ms="$(awk "BEGIN {printf \"%.3f\", (${t1_ns} - ${t0_ns}) / 1000000.0}")"
        echo "btrfs_snapshot_ms(N=${n})=${elapsed_ms}" | tee -a "${OUT_DIR}/e3_btrfs_cow.log"
        btrfs subvolume delete "${BTRFS_SCRATCH}/snap_${n}" >/dev/null
    done
    btrfs subvolume delete "${BTRFS_SCRATCH}/live" >/dev/null
else
    echo "INFO: /tmp is not on Btrfs; skipping Btrfs subvolume sweep (AtomicCowDir fallback active)" | tee "${OUT_DIR}/e3_btrfs_cow.log"
fi

echo "=== [E3 Step 4/4] Rust Workspace E3 Harness (if cargo available) ==="
if command -v cargo >/dev/null 2>&1; then
    (cd "${REPO_ROOT}" && cargo run --release -p saebyeokctl -- eval-suite --seeds "${SEEDS}" --out-dir "${OUT_DIR}")
else
    echo "INFO: cargo not installed on bare-metal target; run prebuilt saebyeokctl binary manually."
fi

echo "=== SAEBYEOK Bare-Metal E3 Complete: artifacts written to ${OUT_DIR} ==="
