#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GATE_PROBE_SRC="${REPO_ROOT}/probes/linux_kernel_gate_probe.c"
MOTOR_PROBE_SRC="${REPO_ROOT}/probes/linux_motor_wayland_probe.c"
GATE_PROBE_BIN="/tmp/saebyeok_linux_kernel_gate_probe_$$"
MOTOR_PROBE_BIN="/tmp/saebyeok_motor_wayland_probe_$$"
DEFAULT_GATE_JSONL="/tmp/saebyeok_wsl2_e2_trials_$$.jsonl"
DEFAULT_MOTOR_JSONL="/tmp/saebyeok_wsl2_e2_motor_$$.jsonl"
HELPER_RUNTIME_DIR="/tmp/saebyeok_helper_e2_$$"
DAEMON_HELPER_PID=""

cleanup() {
    if [ -n "${DAEMON_HELPER_PID}" ]; then
        kill "${DAEMON_HELPER_PID}" 2>/dev/null || true
        wait "${DAEMON_HELPER_PID}" 2>/dev/null || true
    fi
    rm -rf "${HELPER_RUNTIME_DIR}"
    rm -f "${GATE_PROBE_BIN}" "${MOTOR_PROBE_BIN}" "${DEFAULT_GATE_JSONL}" "${DEFAULT_MOTOR_JSONL}"
}
trap cleanup EXIT

echo "[SAEBYEOK WSL2 E2] Compiling ${GATE_PROBE_SRC} -> ${GATE_PROBE_BIN} (-Werror)"
gcc -std=c11 -O2 -Wall -Wextra -Werror -o "${GATE_PROBE_BIN}" "${GATE_PROBE_SRC}"

echo "[SAEBYEOK WSL2 E2] Compiling ${MOTOR_PROBE_SRC} -> ${MOTOR_PROBE_BIN} (-Werror)"
gcc -std=c11 -O2 -Wall -Wextra -Werror -o "${MOTOR_PROBE_BIN}" "${MOTOR_PROBE_SRC}"

if [ "$#" -gt 0 ]; then
    echo "[SAEBYEOK WSL2 E2] Running kernel gate probe with custom args: $*"
    "${GATE_PROBE_BIN}" "$@"
else
    echo "[SAEBYEOK WSL2 E2] Running 16-seed Landlock + openat2 + PSI + SIGKILL WAL probe..."
    "${GATE_PROBE_BIN}" --seeds 16 --files 64 --out "${DEFAULT_GATE_JSONL}"
    LINE_COUNT="$(wc -l < "${DEFAULT_GATE_JSONL}")"
    echo "[SAEBYEOK WSL2 E2] Verified kernel gate JSONL trial records emitted: ${LINE_COUNT} lines"
    head -n 1 "${DEFAULT_GATE_JSONL}"

    echo "[SAEBYEOK WSL2 E2] Running Pure-C11 Wayland seat isolation + <10ms epoll yield + <240ms atomic rollback probe..."
    "${MOTOR_PROBE_BIN}" --self-test --out "${DEFAULT_MOTOR_JSONL}"
    MOTOR_LINES="$(wc -l < "${DEFAULT_MOTOR_JSONL}")"
    echo "[SAEBYEOK WSL2 E2] Verified motor/wayland JSONL summary emitted: ${MOTOR_LINES} line(s)"

    echo "[SAEBYEOK WSL2 E2] Verifying C11 --daemon-helper live AF_UNIX + evdev pipe lifecycle..."
    mkdir -p "${HELPER_RUNTIME_DIR}"
    chmod 0700 "${HELPER_RUNTIME_DIR}"
    HELPER_SOCK="${HELPER_RUNTIME_DIR}/saebyeok-virt-0"
    coproc HELPER { "${MOTOR_PROBE_BIN}" --daemon-helper --runtime-dir "${HELPER_RUNTIME_DIR}" --display "saebyeok-virt-0"; }
    DAEMON_HELPER_PID="${HELPER_PID}"

    read -r -t 5 READY_LINE <&"${HELPER[0]}"
    echo "[SAEBYEOK WSL2 E2] helper READY: ${READY_LINE}"
    case "${READY_LINE}" in
        "READY display=${HELPER_SOCK} seat=seat_saebyeok evdev_fds="*" seat0_uinput_opens=0") ;;
        *) echo "[FAIL] unexpected READY banner: ${READY_LINE}" >&2; exit 1 ;;
    esac

    if [ ! -S "${HELPER_SOCK}" ]; then
        echo "[FAIL] virtual Wayland socket was not created: ${HELPER_SOCK}" >&2
        exit 1
    fi
    SOCK_MODE="$(stat -c '%a' "${HELPER_SOCK}")"
    if [ "${SOCK_MODE}" != "600" ]; then
        echo "[FAIL] expected 0600 on ${HELPER_SOCK}, got ${SOCK_MODE}" >&2
        exit 1
    fi

    printf 'PING\n' >&"${HELPER[1]}"
    read -r -t 5 PONG_LINE <&"${HELPER[0]}"
    echo "[SAEBYEOK WSL2 E2] helper PING: ${PONG_LINE}"
    case "${PONG_LINE}" in
        "PONG evdev_fds="*" preempt_events="*" wayland_clients="*" stuck_keys=0") ;;
        *) echo "[FAIL] unexpected PONG line: ${PONG_LINE}" >&2; exit 1 ;;
    esac

    printf 'ACTUATE VirtWayland PointerMove(640,360)\n' >&"${HELPER[1]}"
    read -r -t 5 ACT_LINE <&"${HELPER[0]}"
    echo "[SAEBYEOK WSL2 E2] helper ACTUATE: ${ACT_LINE}"
    case "${ACT_LINE}" in
        "OK surface=VirtWayland latency_us="*" stuck_keys=0") ;;
        *) echo "[FAIL] unexpected ACTUATE line: ${ACT_LINE}" >&2; exit 1 ;;
    esac

    printf 'RELEASE_ALL\n' >&"${HELPER[1]}"
    read -r -t 5 REL_LINE <&"${HELPER[0]}"
    echo "[SAEBYEOK WSL2 E2] helper RELEASE_ALL: ${REL_LINE}"
    case "${REL_LINE}" in
        "RELEASED latency_us="*" stuck_keys=0") ;;
        *) echo "[FAIL] unexpected RELEASE_ALL line: ${REL_LINE}" >&2; exit 1 ;;
    esac

    printf 'QUIT\n' >&"${HELPER[1]}"
    wait "${DAEMON_HELPER_PID}"
    DAEMON_HELPER_PID=""

    if [ -e "${HELPER_SOCK}" ]; then
        echo "[FAIL] virtual Wayland socket was not unlinked on QUIT: ${HELPER_SOCK}" >&2; exit 1
    fi
    echo "[SAEBYEOK WSL2 E2] Verified --daemon-helper READY->PING->ACTUATE->RELEASE_ALL->QUIT & clean socket unlink (seat0_uinput_opens=0, stuck_keys=0)"
fi
