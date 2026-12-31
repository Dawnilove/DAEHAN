#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#
# Single-Partition Raw-NVMe Hippocampus udev Isolation Installer (`0660 root:saebyeok`).
#
# Security & Blast-Radius Invariants:
#   1. NEVER adds any user to the OS-wide `disk` group (keeps OS/root NVMe & SATA partitions
#      strictly `root:disk` `0660`).
#   2. Refuses mounted partitions, active swap partitions, or partitions carrying any filesystem/RAID
#      superblock (`blkid -p -s TYPE`).
#   3. Enforces `2 MiB` physical start-sector alignment (`(start * 512) % 2097152 == 0`).
#   4. Pins BOTH `ID_PART_ENTRY_NAME` and `ID_PART_ENTRY_UUID` in
#      `/etc/udev/rules.d/99-saebyeok-hippocampus.rules` to prevent external spoofed-label devices
#      from inheriting `0660` permissions.

set -euo pipefail
export PATH="${PATH}:/usr/sbin:/sbin"

PARTLABEL="saebyeok-hippocampus"
GROUP_NAME="saebyeok"
TARGET_USER="${SUDO_USER:-}"
MODE="dry-run"
RULE_PATH="/etc/udev/rules.d/99-saebyeok-hippocampus.rules"

usage() {
    cat <<'EOF'
Usage:
  scripts/install_hippocampus_udev.sh --dry-run [--partlabel saebyeok-hippocampus] [--group saebyeok] [--user <USER>]
  sudo scripts/install_hippocampus_udev.sh --apply [--partlabel saebyeok-hippocampus] [--group saebyeok] [--user <USER>]
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --dry-run)
            MODE="dry-run"
            shift
            ;;
        --apply)
            MODE="apply"
            shift
            ;;
        --partlabel)
            if [ "$#" -lt 2 ]; then
                echo "ERROR: --partlabel requires an argument" >&2
                exit 2
            fi
            PARTLABEL="$2"
            shift 2
            ;;
        --group)
            if [ "$#" -lt 2 ]; then
                echo "ERROR: --group requires an argument" >&2
                exit 2
            fi
            GROUP_NAME="$2"
            shift 2
            ;;
        --user)
            if [ "$#" -lt 2 ]; then
                echo "ERROR: --user requires an argument" >&2
                exit 2
            fi
            TARGET_USER="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

validate_ident() {
    local label="$1"
    local value="$2"
    if [[ ! "${value}" =~ ^[A-Za-z0-9._-]+$ ]]; then
        echo "ERROR: invalid ${label} '${value}' (must match ^[A-Za-z0-9._-]+$)" >&2
        exit 2
    fi
}

validate_ident "--partlabel" "${PARTLABEL}"
validate_ident "--group" "${GROUP_NAME}"
if [ -n "${TARGET_USER}" ]; then
    validate_ident "--user" "${TARGET_USER}"
fi

case "${GROUP_NAME}" in
    root|disk|sudo|adm|wheel|kmem)
        echo "ERROR: forbidden privileged group '${GROUP_NAME}' for raw hippocampus isolation" >&2
        exit 2
        ;;
esac

if ! command -v blkid >/dev/null 2>&1; then
    echo "ERROR: required command 'blkid' not found in PATH; refusing to bypass superblock probe" >&2
    exit 1
fi

SYMLINK_PATH="/dev/disk/by-partlabel/${PARTLABEL}"
if [ ! -e "${SYMLINK_PATH}" ]; then
    echo "ERROR: raw partition symlink '${SYMLINK_PATH}' does not exist" >&2
    exit 1
fi

CANON_DEV="$(readlink -f "${SYMLINK_PATH}")"
if [ ! -b "${CANON_DEV}" ]; then
    echo "ERROR: resolved target '${CANON_DEV}' is not a block device" >&2
    exit 1
fi

KNAME="$(basename "${CANON_DEV}")"
SYS_DIR="/sys/class/block/${KNAME}"
if [ ! -f "${SYS_DIR}/partition" ]; then
    echo "ERROR: '${CANON_DEV}' is not a partition (whole-disk exposure forbidden)" >&2
    exit 1
fi

if [ ! -d "${SYS_DIR}/holders" ]; then
    echo "ERROR: sysfs holders directory '${SYS_DIR}/holders' missing; refusing" >&2
    exit 1
fi
HOLDERS="$(find "${SYS_DIR}/holders" -mindepth 1 -maxdepth 1)"
if [ -n "${HOLDERS}" ]; then
    echo "ERROR: '${CANON_DEV}' has active kernel holders under '${SYS_DIR}/holders' (dm/LVM/MD); refusing" >&2
    exit 1
fi

if ! command -v findmnt >/dev/null 2>&1; then
    echo "ERROR: 'findmnt' utility is required" >&2
    exit 1
fi
if findmnt -n -S "${CANON_DEV}" >/dev/null 2>&1; then
    echo "ERROR: '${CANON_DEV}' is currently mounted; refusing raw hippocampus exposure" >&2
    exit 1
fi

if awk 'NR>1 {print $1}' /proc/swaps 2>/dev/null | grep -Fxq "${CANON_DEV}"; then
    echo "ERROR: '${CANON_DEV}' is active swap; refusing raw hippocampus exposure" >&2
    exit 1
fi

START_SECTOR="$(cat "${SYS_DIR}/start")"
SIZE_SECTORS="$(cat "${SYS_DIR}/size")"
START_BYTES=$(( START_SECTOR * 512 ))
if [ $(( START_BYTES % 2097152 )) -ne 0 ]; then
    echo "ERROR: '${CANON_DEV}' start sector ${START_SECTOR} is NOT 2 MiB-aligned" >&2
    exit 1
fi

UDEV_PROPS="$(udevadm info -q property -n "${CANON_DEV}")"
ENTRY_NAME="$(printf '%s\n' "${UDEV_PROPS}" | awk -F= '$1=="ID_PART_ENTRY_NAME" {print $2; exit}')"
ENTRY_UUID="$(printf '%s\n' "${UDEV_PROPS}" | awk -F= '$1=="ID_PART_ENTRY_UUID" {print $2; exit}')"

if [ "${ENTRY_NAME}" != "${PARTLABEL}" ] || [ -z "${ENTRY_UUID}" ]; then
    echo "ERROR: GPT metadata mismatch on '${CANON_DEV}' (NAME='${ENTRY_NAME}', UUID='${ENTRY_UUID}')" >&2
    exit 1
fi
validate_ident "ID_PART_ENTRY_NAME" "${ENTRY_NAME}"
validate_ident "ID_PART_ENTRY_UUID" "${ENTRY_UUID}"

if [ "$(id -u)" -eq 0 ]; then
    set +e
    BLKID_OUT="$(blkid -p -o export "${CANON_DEV}" 2>&1)"
    BLKID_RC=$?
    set -e
    if [ "${BLKID_RC}" -eq 2 ]; then
        : # Clean: zero superblocks/signatures probed
    elif [ "${BLKID_RC}" -eq 0 ]; then
        if printf '%s\n' "${BLKID_OUT}" | grep -Eq '^(TYPE|PTTYPE)='; then
            echo "ERROR: '${CANON_DEV}' contains filesystem/RAID/partition-table superblock; refusing" >&2
            printf '%s\n' "${BLKID_OUT}" | grep -E '^(TYPE|PTTYPE)=' >&2 || true
            exit 1
        fi
    else
        echo "ERROR: blkid superblock probe failed on '${CANON_DEV}' (rc=${BLKID_RC}): ${BLKID_OUT}" >&2
        exit 1
    fi
elif [ "${MODE}" = "dry-run" ]; then
    echo "NOTE: non-root dry-run skipped blkid superblock probe (enforced under sudo --apply)"
fi

RULE_LINE="SUBSYSTEM==\"block\", ENV{DEVTYPE}==\"partition\", ENV{ID_PART_ENTRY_NAME}==\"${ENTRY_NAME}\", ENV{ID_PART_ENTRY_UUID}==\"${ENTRY_UUID}\", OWNER=\"root\", GROUP=\"${GROUP_NAME}\", MODE=\"0660\""

echo "=== SAEBYEOK Raw Hippocampus udev Isolation Audit (${MODE}) ==="
echo "  symlink        : ${SYMLINK_PATH} -> ${CANON_DEV}"
echo "  start_sector   : ${START_SECTOR} (2 MiB aligned: YES)"
echo "  size_sectors   : ${SIZE_SECTORS} ($(( SIZE_SECTORS * 512 / 1073741824 )) GiB)"
echo "  part_uuid      : ${ENTRY_UUID}"
echo "  target_group   : ${GROUP_NAME} (operator_user=${TARGET_USER:-<none>})"
echo "  rule_path      : ${RULE_PATH}"
echo "  udev_rule      : ${RULE_LINE}"

if [ "${MODE}" = "dry-run" ]; then
    echo "=== Dry-run complete (0 system files changed) ==="
    exit 0
fi

if [ "$(id -u)" -ne 0 ]; then
    echo "ERROR: --apply requires root privileges (run via sudo)" >&2
    exit 1
fi

if ! getent group "${GROUP_NAME}" >/dev/null 2>&1; then
    groupadd --system "${GROUP_NAME}"
fi

if [ -n "${TARGET_USER}" ] && [ "${TARGET_USER}" != "root" ]; then
    if id -nG "${TARGET_USER}" | tr ' ' '\n' | grep -Fxq "disk"; then
        echo "WARN: user '${TARGET_USER}' is already in 'disk' group (unexpected)" >&2
    fi
    usermod -aG "${GROUP_NAME}" "${TARGET_USER}"
fi

TMP_RULE="$(mktemp /etc/udev/rules.d/.99-saebyeok-hippocampus.rules.XXXXXX)"
chmod 0644 "${TMP_RULE}"
chown root:root "${TMP_RULE}"
printf '%s\n%s\n' \
    "# SAEBYEOK (BlackBuddle/DAEHAN fork) — Single-partition raw NVMe Hippocampus isolation (0660 root:${GROUP_NAME})" \
    "${RULE_LINE}" > "${TMP_RULE}"
mv -f "${TMP_RULE}" "${RULE_PATH}"

udevadm control --reload-rules
udevadm trigger --action=change --subsystem-match=block --sysname-match="${KNAME}"
udevadm settle

ACTUAL_STAT="$(stat -c '%a %U:%G' "${CANON_DEV}")"
if [ "${ACTUAL_STAT}" != "660 root:${GROUP_NAME}" ]; then
    echo "ERROR: post-trigger permission mismatch on '${CANON_DEV}': got '${ACTUAL_STAT}', expected '660 root:${GROUP_NAME}'" >&2
    exit 1
fi

echo "  verified_stat  : ${ACTUAL_STAT} (${CANON_DEV})"
echo "=== Raw Hippocampus udev 0660 isolation ACTIVE ==="
