#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#
# Idempotent bare-metal Ubuntu 24.04 deployment script for SAEBYEOK (BlackBuddle/DAEHAN fork)
# on saebyeok-4070s:
#   1. Builds --release Rust binaries (saebyeokd, saebyeok-gated, saebyeokctl) and C11 Wayland/evdev helper
#   2. Prepares ~/models/saebyeok-runtime/ read-only symlinks (default model id: saebyeok-resident; never mutates immutable source models)
#   3. Provisions ~/.config/saebyeok/gate_hmac.key (0600, 64 hex chars) + ~/saebyeok-{sandbox,state} (0700)
#   4. Installs systemd --user units (saebyeok-gated.service + saebyeokd.service, optional --lm-head-lora via SAEBYEOK_LM_HEAD_LORA)
#   5. Reloads, enables/starts both services, verifies live gate-status & daemon-ping, and optionally installs SAEBYEOK Solace desktop launcher

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SOURCE_MODEL_DIR="${SOURCE_MODEL_DIR:-${HOME}/models/Qwen4-35B-A3B-saebyeok}"
RUNTIME_MODEL_DIR="${RUNTIME_MODEL_DIR:-${HOME}/models/saebyeok-runtime}"
DEFAULT_MODEL_NAME="${SAEBYEOK_DEFAULT_MODEL:-saebyeok-resident}"
export DEFAULT_MODEL_NAME
LM_HEAD_LORA_PATH="${SAEBYEOK_LM_HEAD_LORA:-}"
SAEBYEOKD_LORA_FLAG=""
if [ -n "${LM_HEAD_LORA_PATH}" ]; then
    SAEBYEOKD_LORA_FLAG=" --lm-head-lora ${LM_HEAD_LORA_PATH}"
fi
CONFIG_DIR="${HOME}/.config/saebyeok"
HMAC_KEY_FILE="${CONFIG_DIR}/gate_hmac.key"
SANDBOX_ROOT="${HOME}/saebyeok-sandbox"
STATE_ROOT="${HOME}/saebyeok-state"
SYSTEMD_USER_DIR="${HOME}/.config/systemd/user"
XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export XDG_RUNTIME_DIR

RELEASE_DIR="${REPO_ROOT}/target/release"
SAEBYEOKGATED_BIN="${RELEASE_DIR}/saebyeok-gated"
SAEBYEOKD_BIN="${RELEASE_DIR}/saebyeokd"
SAEBYEOKCTL_BIN="${RELEASE_DIR}/saebyeokctl"
HELPER_BIN="${RELEASE_DIR}/saebyeok_motor_wayland_probe"

echo "[1/5] Building release Rust binaries (saebyeokd, saebyeok-gated, saebyeokctl) and C11 motor helper..."
cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release \
    --bin saebyeokd --bin saebyeok-gated --bin saebyeokctl

gcc -std=c11 -O2 -Wall -Wextra -Werror \
    -o "${HELPER_BIN}" \
    "${REPO_ROOT}/probes/linux_motor_wayland_probe.c"
chmod 0755 "${HELPER_BIN}"

echo "[2/5] Preparing read-only runtime model symlinks in ${RUNTIME_MODEL_DIR} (model=${DEFAULT_MODEL_NAME})..."
if [ ! -d "${SOURCE_MODEL_DIR}" ]; then
    echo "ERROR: immutable source model directory not found: ${SOURCE_MODEL_DIR}" >&2
    exit 1
fi
mkdir -p "${RUNTIME_MODEL_DIR}"
for fname in model.saebyeok-hot model.saebyeok-slab tokenizer.json; do
    src="${SOURCE_MODEL_DIR}/${fname}"
    if [ ! -f "${src}" ]; then
        echo "ERROR: required model file missing: ${src}" >&2
        exit 1
    fi
    ln -sfn "${src}" "${RUNTIME_MODEL_DIR}/${fname}"
done
for opt_fname in model.saebyeok-ple model.saebyeok-vis; do
    if [ -f "${SOURCE_MODEL_DIR}/${opt_fname}" ]; then
        ln -sfn "${SOURCE_MODEL_DIR}/${opt_fname}" "${RUNTIME_MODEL_DIR}/${opt_fname}"
    fi
done

echo "[3/5] Provisioning 0600 operator HMAC key and 0700 sandbox/state directories..."
mkdir -p "${CONFIG_DIR}" "${SANDBOX_ROOT}" "${STATE_ROOT}" "${SYSTEMD_USER_DIR}"
chmod 0700 "${CONFIG_DIR}" "${SANDBOX_ROOT}" "${STATE_ROOT}"

if [ ! -f "${HMAC_KEY_FILE}" ]; then
    (
        umask 077
        od -An -tx1 -N32 /dev/urandom | tr -d ' \n' > "${HMAC_KEY_FILE}"
        printf '\n' >> "${HMAC_KEY_FILE}"
    )
    chmod 0600 "${HMAC_KEY_FILE}"
    echo "  generated new 256-bit HMAC key at ${HMAC_KEY_FILE} (0600)"
else
    chmod 0600 "${HMAC_KEY_FILE}"
    echo "  preserving existing HMAC key at ${HMAC_KEY_FILE} (0600)"
fi

echo "[4/5] Writing systemd --user unit files (saebyeok-gated.service, saebyeokd.service)..."
cat > "${SYSTEMD_USER_DIR}/saebyeok-gated.service" <<EOF
[Unit]
Description=SAEBYEOK Ring-3 Privileged Spinal Motor & WAL Gate (saebyeok-gated)
StartLimitBurst=5
StartLimitIntervalSec=60

[Service]
Type=notify
WatchdogSec=15s
LimitNOFILE=65536
LimitMEMLOCK=infinity
OOMScoreAdjust=100
RuntimeDirectory=saebyeok-gate
RuntimeDirectoryMode=0750
ExecStart=${SAEBYEOKGATED_BIN} --serve --sandbox-root ${SANDBOX_ROOT} --state-root ${STATE_ROOT} --agent-sock %t/saebyeok-gate/agent.sock --approve-sock %t/saebyeok-gate/approve.sock --hmac-key-file ${HMAC_KEY_FILE} --helper-bin ${HELPER_BIN} --runtime-dir %t/saebyeok-gate
Restart=on-failure
RestartSec=2s

[Install]
WantedBy=default.target
EOF

cat > "${SYSTEMD_USER_DIR}/saebyeokd.service" <<EOF
[Unit]
Description=SAEBYEOK Resident Multimodal Inference & PSI Daemon (saebyeokd)
After=saebyeok-gated.service
Requires=saebyeok-gated.service
StartLimitBurst=5
StartLimitIntervalSec=60

[Service]
Type=notify
TimeoutStartSec=300s
WatchdogSec=15s
LimitNOFILE=65536
LimitMEMLOCK=infinity
OOMScoreAdjust=300
RuntimeDirectory=saebyeok
RuntimeDirectoryMode=0750
ExecStart=${SAEBYEOKD_BIN} --backend native --model-dir ${RUNTIME_MODEL_DIR}${SAEBYEOKD_LORA_FLAG} --ipc-ring %t/saebyeok/ipc.ring --sensory-ring %t/saebyeok/sensory.ring --gate-sock %t/saebyeok-gate/agent.sock
Restart=on-failure
RestartSec=3s

[Install]
WantedBy=default.target
EOF

echo "[5/5] Reloading systemd --user, starting dual daemons, and verifying live readiness..."
systemctl --user daemon-reload
systemctl --user enable --now saebyeok-gated.service saebyeokd.service

GATE_SOCK="${XDG_RUNTIME_DIR}/saebyeok-gate/agent.sock"
IPC_RING="${XDG_RUNTIME_DIR}/saebyeok/ipc.ring"

for _ in $(seq 1 60); do
    if [ -S "${GATE_SOCK}" ]; then
        break
    fi
    sleep 1
done

for _ in $(seq 1 240); do
    if "${SAEBYEOKCTL_BIN}" daemon-ping --ipc-ring "${IPC_RING}" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

echo "--- Live saebyeok-gated status ---"
"${SAEBYEOKCTL_BIN}" gate-status --gate-sock "${GATE_SOCK}"

echo "--- Live saebyeokd daemon-ping ---"
"${SAEBYEOKCTL_BIN}" daemon-ping --ipc-ring "${IPC_RING}"

if [ -f "${REPO_ROOT}/scripts/install_saebyeok_solace.sh" ] && { [ -d "${HOME}/Desktop" ] || [ -d "${HOME}/.local/share/applications" ]; }; then
    echo "--- Installing optional SAEBYEOK Solace desktop companion launcher ---"
    bash "${REPO_ROOT}/scripts/install_saebyeok_solace.sh"
fi

echo "DEPLOY OK: saebyeok-gated.service and saebyeokd.service are live and verified."
