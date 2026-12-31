#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
#
# SAEBYEOK Non-Destructive Multi-Daemon systemd Verifier & User-Unit Renderer
# Audits all 6 stack units (3 core daemons + 3 Apache-2.0 station/edge adapters)
# without calling privileged escalation, overwriting live systemd directories,
# or restarting active services.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE=""
RENDER_OUT_DIR=""

usage() {
  cat <<'EOF'
Usage: deploy_saebyeok_stack.sh <--verify-units | --dry-run | --render-user-units <OUT_DIR> | -h | --help>

Managed 6-Unit Stack (OOMScoreAdjust survival hierarchy & P/E-core isolation):
  1. adapters/saebyeok-ai-gate/systemd/saebyeok-ai-gate.service       (OOM=-900, E-cores 16 17)
  2. adapters/saebyeok-edge/systemd/saebyeok-edge.service             (OOM=-600, E-core  23)
  3. systemd/saebyeok-gated.service                                   (OOM=-200, E-cores 16-23)
  4. adapters/saebyeok-ros2-reader/systemd/saebyeok-ros2-reader.service (OOM=-200, E-cores 18 19)
  5. systemd/saebyeok-gateway.service                                 (OOM= 100, E-cores 16-23, 127.0.0.1:18080)
  6. systemd/saebyeokd.service                                        (OOM= 300, P-cores 0 2 4 6 8 10 12 14)

Modes (strictly non-destructive; never invokes privilege escalation or live restarts):
  --verify-units                 Verify all 5 operational invariants across the 6 unit templates
  --dry-run                      Run --verify-units and print deployment & rendering plan without writes
  --render-user-units <OUT_DIR>  Render rootless systemd --user units into <OUT_DIR> and re-verify
  -h, --help                     Show this help message
EOF
}

if [[ $# -eq 0 ]]; then
  usage >&2
  exit 2
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --verify-units)
      if [[ -n "${MODE}" ]]; then
        echo "[ERROR] Specify only one primary mode flag." >&2
        exit 2
      fi
      MODE="verify"
      shift
      ;;
    --dry-run)
      if [[ -n "${MODE}" ]]; then
        echo "[ERROR] Specify only one primary mode flag." >&2
        exit 2
      fi
      MODE="dry-run"
      shift
      ;;
    --render-user-units)
      if [[ -n "${MODE}" ]]; then
        echo "[ERROR] Specify only one primary mode flag." >&2
        exit 2
      fi
      if [[ $# -lt 2 || -z "${2:-}" || "${2:-}" == -* ]]; then
        echo "[ERROR] --render-user-units requires a target <OUT_DIR> path." >&2
        exit 2
      fi
      MODE="render"
      RENDER_OUT_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

python3 - "${REPO_ROOT}" "${MODE}" "${RENDER_OUT_DIR}" <<'PY'
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

repo_root = Path(sys.argv[1]).resolve()
mode = sys.argv[2]
render_out_raw = sys.argv[3]

UNITS_SPEC = [
    ("saebyeok-ai-gate", repo_root / "adapters/saebyeok-ai-gate/systemd/saebyeok-ai-gate.service", False),
    ("saebyeok-edge", repo_root / "adapters/saebyeok-edge/systemd/saebyeok-edge.service", False),
    ("saebyeok-gated", repo_root / "systemd/saebyeok-gated.service", True),
    ("saebyeok-ros2-reader", repo_root / "adapters/saebyeok-ros2-reader/systemd/saebyeok-ros2-reader.service", False),
    ("saebyeok-gateway", repo_root / "systemd/saebyeok-gateway.service", True),
    ("saebyeokd", repo_root / "systemd/saebyeokd.service", True),
]

EXPECTED_OOM_SYSTEM = {
    "saebyeok-ai-gate": -900,
    "saebyeok-edge": -600,
    "saebyeok-gated": -200,
    "saebyeok-ros2-reader": -200,
    "saebyeok-gateway": 100,
    "saebyeokd": 300,
}

EXPECTED_OOM_USER = {
    "saebyeok-ai-gate": 0,
    "saebyeok-edge": 50,
    "saebyeok-gated": 100,
    "saebyeok-ros2-reader": 100,
    "saebyeok-gateway": 200,
    "saebyeokd": 300,
}

PCORE_PRIMARY_SET = {0, 2, 4, 6, 8, 10, 12, 14}
ECORE_SET = set(range(16, 24))
ALLOWED_LOOPBACK_ADDRS = {"127.0.0.1/32", "127.0.0.1", "::1/128", "::1", "localhost"}
FORBIDDEN_EXEC_BASENAMES = {"sh", "bash", "dash", "zsh", "ksh", "csh", "tcsh", "env"}

SHELL_C_RE = re.compile(
    r"(?:"
    r"(?:^|[\s=/\"'+@!:-])(?:ba|da|z)?sh(?:\s|$|\"|')"
    r"|(?:^|[\s=/\"'+@!:-])(?:/usr)?/bin/env(?:\s|$|\"|')"
    r"|(?:^|[\s=/\"'+@!:-])env\s+"
    r"|(?:^|[\s=/\"'+@!:-])python(?:3(?:\.\d+)?)?(?:\s+-[A-Za-z]+)*\s+-[uBEISOqv]*c(?:\s|$|\"|')"
    r")"
)
FORBIDDEN_BIND_RES = [
    ("reserved port :8080", re.compile(r"(?<![0-9]):8080(?![0-9])|(?:^|\b)PORT\s*=\s*8080(?![0-9])")),
    ("reserved port :8081", re.compile(r"(?<![0-9]):8081(?![0-9])|(?:^|\b)PORT\s*=\s*8081(?![0-9])")),
    ("reserved port :8443", re.compile(r"(?<![0-9]):8443(?![0-9])|(?:^|\b)PORT\s*=\s*8443(?![0-9])")),
    ("reserved port :7447", re.compile(r"(?<![0-9]):7447(?![0-9])|(?:^|\b)PORT\s*=\s*7447(?![0-9])")),
    ("wildcard bind 0.0.0.0", re.compile(r"\b0\.0\.0\.0\b")),
]
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RAW_TOKEN_RE = re.compile(r"sbt_[0-9a-fA-F]{4,}_[0-9a-fA-F]{16,}")


def active_lines(text: str) -> list[str]:
    result: list[str] = []
    buf = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith(";"):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
        else:
            result.append((buf + stripped).strip())
            buf = ""
    if buf.strip():
        result.append(buf.strip())
    return result


def parse_directives(lines: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for line in lines:
        if line.startswith("[") and line.endswith("]"):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            out.setdefault(k.strip(), []).append(v.strip())
    return out


def split_tokens(values: list[str]) -> list[str]:
    tokens: list[str] = []
    for item in values:
        tokens.extend(item.split())
    return tokens


def parse_cpu_affinity(spec: str) -> set[int]:
    cores: set[int] = set()
    for tok in spec.split():
        if "-" in tok:
            s_str, e_str = tok.split("-", 1)
            start, end = int(s_str), int(e_str)
            if start > end:
                raise ValueError(f"inverted CPU range '{tok}'")
            cores.update(range(start, end + 1))
        else:
            cores.add(int(tok))
    if not cores:
        raise ValueError("empty CPUAffinity")
    return cores


def verify_unit_set(
    unit_entries: list[tuple[str, Path, bool]],
    label: str,
    *,
    is_user_mode: bool = False,
) -> dict[str, dict[str, object]]:
    errors: list[str] = []
    parsed_meta: dict[str, dict[str, object]] = {}
    expected_oom = EXPECTED_OOM_USER if is_user_mode else EXPECTED_OOM_SYSTEM

    # Invariant 1: All 6 unit files exist and are non-empty regular files (no symlinks)
    if len(unit_entries) != 6:
        errors.append(f"[{label}] expected 6 units, got {len(unit_entries)}")

    for name, path, is_core in unit_entries:
        if path.is_symlink():
            errors.append(f"[INV-1] symlink unit file rejected for '{name}': {path}")
            continue
        if not path.is_file():
            errors.append(f"[INV-1] missing unit file for '{name}': {path}")
            continue
        content = path.read_text(encoding="utf-8")
        if not content.strip():
            errors.append(f"[INV-1] empty unit file for '{name}': {path}")
            continue

        lines = active_lines(content)
        directives = parse_directives(lines)

        for required_sec in ("[Unit]", "[Service]", "[Install]"):
            if required_sec not in lines:
                errors.append(f"[INV-1] {name}: missing section {required_sec} in {path}")

        exec_starts = directives.get("ExecStart", [])
        if not exec_starts:
            errors.append(f"[INV-1] {name}: missing ExecStart= directive")

        # Account separation & non-root enforcement across ALL 6 units
        user_vals = directives.get("User", [])
        group_vals = directives.get("Group", [])
        supp_groups = split_tokens(directives.get("SupplementaryGroups", []))
        unit_user = ""
        if not is_user_mode:
            if len(user_vals) != 1 or not user_vals[0]:
                errors.append(f"[INV-1] {name}: missing single non-privileged User= directive")
            else:
                unit_user = user_vals[0]
                if unit_user.lower() == "root" or unit_user == "0":
                    errors.append(f"[INV-1] {name}: forbidden root execution User={unit_user}")
            if len(group_vals) != 1 or not group_vals[0]:
                errors.append(f"[INV-1] {name}: missing single non-privileged Group= directive")
            elif group_vals[0].lower() == "root" or group_vals[0] == "0":
                errors.append(f"[INV-1] {name}: forbidden root group Group={group_vals[0]}")
        else:
            for root_only_key in ("User", "Group", "SupplementaryGroups"):
                if directives.get(root_only_key):
                    errors.append(
                        f"[INV-1] {name}: root-only directive '{root_only_key}=' must be stripped in user mode"
                    )
            if is_core and not directives.get("StateDirectory"):
                errors.append(f"[INV-1] {name}: StateDirectory= must be preserved in user mode")
            if name in ("saebyeok-gated", "saebyeokd", "saebyeok-gateway", "saebyeok-edge") and not directives.get(
                "ConfigurationDirectory"
            ):
                errors.append(f"[INV-1] {name}: ConfigurationDirectory= must be preserved in user mode")

        # Invariant 2: Zero shell, /usr/bin/env, or python3 -c invocations across all Exec* directives
        for exec_key, exec_vals in directives.items():
            if not exec_key.startswith("Exec") or exec_key in ("ExecPaths", "ExecSearchPath"):
                continue
            for val in exec_vals:
                if SHELL_C_RE.search(val):
                    errors.append(
                        f"[INV-2] {name}: forbidden shell/env/python-c invocation in {exec_key}='{val}'"
                    )
                stripped_cmd = val.lstrip("-+@!:")
                cmd_bin = stripped_cmd.split()[0] if stripped_cmd.split() else ""
                if not (cmd_bin.startswith("/") or cmd_bin.startswith("%h/")):
                    errors.append(
                        f"[INV-2] {name}: {exec_key} must execute an explicit binary path, got '{cmd_bin}'"
                    )
                bin_name = Path(cmd_bin.replace("%h", "/opt/user_home")).name
                if bin_name in FORBIDDEN_EXEC_BASENAMES:
                    errors.append(
                        f"[INV-2] {name}: {exec_key} invokes forbidden wrapper binary '{bin_name}'"
                    )

        # Invariant 3: Zero port conflicts, loopback confinement, and zero secrets/emails//home/ across ALL 6 units
        for line in lines:
            for reason, pat in FORBIDDEN_BIND_RES:
                if pat.search(line):
                    errors.append(f"[INV-3] {name}: forbidden {reason} matched in '{line}'")

        ip_deny = split_tokens(directives.get("IPAddressDeny", []))
        ip_allow = split_tokens(directives.get("IPAddressAllow", []))
        if "any" not in ip_deny:
            errors.append(f"[INV-3] {name}: missing IPAddressDeny=any")
        if "127.0.0.1/32" not in ip_allow:
            errors.append(f"[INV-3] {name}: missing IPAddressAllow=127.0.0.1/32")
        non_loopback = [addr for addr in ip_allow if addr not in ALLOWED_LOOPBACK_ADDRS]
        if non_loopback:
            errors.append(f"[INV-3] {name}: non-loopback IPAddressAllow entries detected: {non_loopback}")
        if EMAIL_RE.search(content):
            errors.append(f"[INV-3] {name}: email literal detected in {path}")
        if RAW_TOKEN_RE.search(content):
            errors.append(f"[INV-3] {name}: raw sbt_ token literal detected in {path}")
        if "/home/" in content:
            errors.append(f"[INV-3] {name}: hardcoded /home/ path detected in {path}")

        # Unit-specific security & lifecycle contract assertions
        if name == "saebyeok-gateway":
            joined_exec = " ".join(exec_starts)
            for req_token in ("127.0.0.1:18080", "--token-store", "--models-toml", "--health-hmac-key"):
                if req_token not in joined_exec:
                    errors.append(f"[INV-3] saebyeok-gateway: ExecStart missing required '{req_token}'")
            if directives.get("Type", [""])[-1] != "notify":
                errors.append("[INV-3] saebyeok-gateway: Type must be 'notify'")
            if directives.get("TimeoutStartSec", [""])[-1] != "30s":
                errors.append("[INV-3] saebyeok-gateway: TimeoutStartSec must be '30s'")
            if directives.get("WatchdogSec", [""])[-1] != "15s":
                errors.append("[INV-3] saebyeok-gateway: WatchdogSec must be '15s'")
            req_units = set(split_tokens(directives.get("Requires", [])))
            part_of_units = set(split_tokens(directives.get("PartOf", [])))
            wants_units = set(split_tokens(directives.get("Wants", [])))
            if not {"saebyeok-gated.service", "saebyeokd.service"}.issubset(req_units):
                errors.append(
                    "[INV-3] saebyeok-gateway: Requires= must include saebyeok-gated.service and saebyeokd.service"
                )
            if "saebyeokd.service" not in part_of_units or "saebyeokd.service" in wants_units:
                errors.append(
                    "[INV-3] saebyeok-gateway: must bind lifecycle via PartOf=saebyeokd.service (not Wants=)"
                )
            if not is_user_mode:
                if not {"saebyeok-ipc", "saebyeok-ros"}.issubset(set(supp_groups)):
                    errors.append(
                        "[INV-3] saebyeok-gateway: SupplementaryGroups= must include saebyeok-ipc and saebyeok-ros"
                    )
                if directives.get("ConfigurationDirectoryMode", [""])[-1] != "0755":
                    errors.append("[INV-3] saebyeok-gateway: ConfigurationDirectoryMode must be '0755'")
                ro_paths = set(split_tokens(directives.get("ReadOnlyPaths", [])))
                rw_paths = set(split_tokens(directives.get("ReadWritePaths", [])))
                if not {"/opt/saebyeok", "/etc/saebyeok"}.issubset(ro_paths):
                    errors.append("[INV-3] saebyeok-gateway: ReadOnlyPaths must include /opt/saebyeok and /etc/saebyeok")
                if rw_paths != {"/var/lib/saebyeok/gateway", "%t/saebyeok"}:
                    errors.append(
                        f"[INV-3] saebyeok-gateway: ReadWritePaths must be '/var/lib/saebyeok/gateway %t/saebyeok', got {sorted(rw_paths)}"
                    )

        if name == "saebyeokd":
            if directives.get("RuntimeDirectoryPreserve", [""])[-1] != "restart":
                errors.append("[INV-3] saebyeokd: RuntimeDirectoryPreserve must be 'restart'")
            if not is_user_mode:
                if "saebyeok-ipc" not in supp_groups:
                    errors.append("[INV-3] saebyeokd: missing SupplementaryGroups=saebyeok-ipc")
                ro_paths = set(split_tokens(directives.get("ReadOnlyPaths", [])))
                rw_paths = set(split_tokens(directives.get("ReadWritePaths", [])))
                if not {"/opt/saebyeok", "/etc/saebyeok"}.issubset(ro_paths):
                    errors.append("[INV-3] saebyeokd: ReadOnlyPaths must include /opt/saebyeok and /etc/saebyeok")
                if rw_paths != {"/var/lib/saebyeok/engine"}:
                    errors.append(
                        f"[INV-3] saebyeokd: ReadWritePaths must be '/var/lib/saebyeok/engine', got {sorted(rw_paths)}"
                    )

        if name == "saebyeok-gated":
            if directives.get("RuntimeDirectory", [""])[-1] != "saebyeok-gate":
                errors.append("[INV-3] saebyeok-gated: RuntimeDirectory must be 'saebyeok-gate'")
            if directives.get("RuntimeDirectoryMode", [""])[-1] != "0750":
                errors.append("[INV-3] saebyeok-gated: RuntimeDirectoryMode must be '0750'")
            if not is_user_mode:
                if group_vals and group_vals[-1] != "saebyeok-ipc":
                    errors.append("[INV-3] saebyeok-gated: Group must be 'saebyeok-ipc'")
                if directives.get("ConfigurationDirectoryMode", [""])[-1] != "0755":
                    errors.append("[INV-3] saebyeok-gated: ConfigurationDirectoryMode must be '0755'")
                ro_paths = set(split_tokens(directives.get("ReadOnlyPaths", [])))
                rw_paths = set(split_tokens(directives.get("ReadWritePaths", [])))
                if not {"/opt/saebyeok", "/etc/saebyeok"}.issubset(ro_paths):
                    errors.append("[INV-3] saebyeok-gated: ReadOnlyPaths must include /opt/saebyeok and /etc/saebyeok")
                if rw_paths != {"/var/lib/saebyeok/gate", "/var/lib/saebyeok/sandbox"}:
                    errors.append(
                        f"[INV-3] saebyeok-gated: ReadWritePaths must be '/var/lib/saebyeok/gate /var/lib/saebyeok/sandbox', got {sorted(rw_paths)}"
                    )

        if name == "saebyeok-ai-gate":
            joined_exec = " ".join(exec_starts)
            if "/robot/" in joined_exec:
                errors.append(
                    "[INV-3] saebyeok-ai-gate: live /robot/ safety topic forbidden in unit template"
                )
            if "--topic /saebyeok/ai_gate/heartbeat" not in joined_exec:
                errors.append(
                    "[INV-3] saebyeok-ai-gate: ExecStart must default to isolated --topic /saebyeok/ai_gate/heartbeat"
                )

        if name == "saebyeok-ros2-reader":
            if directives.get("RuntimeDirectory", [""])[-1] != "saebyeok-ros2":
                errors.append(
                    "[INV-6] saebyeok-ros2-reader: RuntimeDirectory must be isolated as 'saebyeok-ros2'"
                )

        if name == "saebyeok-edge":
            env_joined = "\n".join(directives.get("Environment", []))
            for req_env in ("SAEBYEOK_EDGE_BEARER_TOKEN_FILE=", "SAEBYEOK_EDGE_SERVER_TOKEN_FILE="):
                if req_env not in env_joined:
                    errors.append(f"[INV-3] saebyeok-edge: missing required Environment '{req_env}...'")
            if directives.get("LockPersonality", [""])[-1] != "yes":
                errors.append("[INV-3] saebyeok-edge: missing LockPersonality=yes")
            if directives.get("SystemCallArchitectures", [""])[-1] != "native":
                errors.append("[INV-3] saebyeok-edge: missing SystemCallArchitectures=native")
            af_set = set(split_tokens(directives.get("RestrictAddressFamilies", [])))
            if not {"AF_UNIX", "AF_INET"}.issubset(af_set):
                errors.append("[INV-3] saebyeok-edge: RestrictAddressFamilies must include AF_UNIX and AF_INET")
            if not is_user_mode:
                ro_paths = set(split_tokens(directives.get("ReadOnlyPaths", [])))
                if not {"/opt/saebyeok/adapters/saebyeok-edge", "/etc/saebyeok"}.issubset(ro_paths):
                    errors.append(
                        "[INV-3] saebyeok-edge: ReadOnlyPaths must include /opt/saebyeok/adapters/saebyeok-edge and /etc/saebyeok"
                    )

        # Verify Nice= bounds (and non-negative clamp in user mode)
        for nice_raw in directives.get("Nice", []):
            try:
                nice_int = int(nice_raw)
                if not (-20 <= nice_int <= 19):
                    errors.append(f"[INV-4] {name}: Nice={nice_int} out of -20..19")
                elif is_user_mode and nice_int < 0:
                    errors.append(f"[INV-4] {name}: negative Nice={nice_int} forbidden in rootless user mode")
            except ValueError:
                errors.append(f"[INV-4] {name}: non-integer Nice='{nice_raw}'")

        # Parse OOMScoreAdjust for Invariant 4
        oom_vals = directives.get("OOMScoreAdjust", [])
        if len(oom_vals) != 1:
            errors.append(f"[INV-4] {name}: expected single OOMScoreAdjust=, found {len(oom_vals)}")
            oom_int = None
        else:
            try:
                oom_int = int(oom_vals[0])
                lower_oom = 0 if is_user_mode else -1000
                if not (lower_oom <= oom_int <= 1000):
                    errors.append(f"[INV-4] {name}: OOMScoreAdjust={oom_int} out of {lower_oom}..1000")
            except ValueError:
                errors.append(f"[INV-4] {name}: non-integer OOMScoreAdjust='{oom_vals[0]}'")
                oom_int = None

        # Parse CPUAffinity for Invariant 5
        aff_vals = directives.get("CPUAffinity", [])
        if not aff_vals:
            errors.append(f"[INV-5] {name}: missing CPUAffinity= directive")
            cores_set: set[int] = set()
        else:
            try:
                cores_set = parse_cpu_affinity(" ".join(aff_vals))
            except ValueError as exc:
                errors.append(f"[INV-5] {name}: invalid CPUAffinity '{aff_vals}': {exc}")
                cores_set = set()

        parsed_meta[name] = {
            "path": path,
            "user": unit_user,
            "oom": oom_int,
            "cores": cores_set,
            "runtime_dirs": split_tokens(directives.get("RuntimeDirectory", [])),
            "exec": exec_starts[0] if exec_starts else "",
        }

    # Invariant 6: Physical RuntimeDirectory uniqueness across all 6 units
    runtime_dir_owners: dict[str, str] = {}
    for name, _, _ in unit_entries:
        if name not in parsed_meta:
            continue
        rdirs: list[str] = parsed_meta[name]["runtime_dirs"]  # type: ignore[assignment]
        seen_in_unit: set[str] = set()
        for raw_rdir in rdirs:
            cleaned_rdir = raw_rdir.strip().strip("/")
            if not cleaned_rdir:
                continue
            top_rdir = cleaned_rdir.split("/", 1)[0]
            if top_rdir in seen_in_unit:
                continue
            seen_in_unit.add(top_rdir)
            prev_owner = runtime_dir_owners.get(top_rdir)
            if prev_owner is not None and prev_owner != name:
                errors.append(
                    f"[INV-6] RuntimeDirectory collision on '{top_rdir}' between '{prev_owner}' and '{name}'"
                )
            else:
                runtime_dir_owners[top_rdir] = name

    # Cross-unit OS account separation between saebyeok-gated and saebyeokd/saebyeok-gateway
    if not is_user_mode and all(k in parsed_meta for k in ("saebyeok-gated", "saebyeokd", "saebyeok-gateway")):
        gate_u = str(parsed_meta["saebyeok-gated"]["user"])
        saebyeokd_u = str(parsed_meta["saebyeokd"]["user"])
        gateway_u = str(parsed_meta["saebyeok-gateway"]["user"])
        if gate_u and (gate_u == saebyeokd_u or gate_u == gateway_u):
            errors.append(
                f"[INV-1] saebyeok-gated User='{gate_u}' must be isolated from saebyeokd ('{saebyeokd_u}') and saebyeok-gateway ('{gateway_u}')"
            )

    # Invariant 4: Global OOM hierarchy across all 6 units
    if all(name in parsed_meta and parsed_meta[name]["oom"] is not None for name, _, _ in unit_entries):
        oom = {k: int(v["oom"]) for k, v in parsed_meta.items()}  # type: ignore[arg-type]
        for uname, exp_val in expected_oom.items():
            if oom[uname] != exp_val:
                errors.append(
                    f"[INV-4] {uname}: OOMScoreAdjust={oom[uname]} differs from contract {exp_val}"
                )
        if not (
            oom["saebyeok-ai-gate"]
            < oom["saebyeok-edge"]
            < oom["saebyeok-gated"]
            <= oom["saebyeok-ros2-reader"]
            < oom["saebyeok-gateway"]
            < oom["saebyeokd"]
        ):
            errors.append(
                "[INV-4] OOMScoreAdjust hierarchy violated: "
                f"ai-gate({oom['saebyeok-ai-gate']}) < edge({oom['saebyeok-edge']}) < "
                f"saebyeok-gated({oom['saebyeok-gated']}) <= ros2-reader({oom['saebyeok-ros2-reader']}) < "
                f"gateway({oom['saebyeok-gateway']}) < saebyeokd({oom['saebyeokd']})"
            )

    # Invariant 5: Strict P-core vs E-core isolation
    if all(name in parsed_meta and bool(parsed_meta[name]["cores"]) for name, _, _ in unit_entries):
        saebyeokd_cores: set[int] = parsed_meta["saebyeokd"]["cores"]  # type: ignore[assignment]
        if saebyeokd_cores != PCORE_PRIMARY_SET:
            errors.append(
                f"[INV-5] saebyeokd CPUAffinity {sorted(saebyeokd_cores)} must equal physical P-cores {sorted(PCORE_PRIMARY_SET)}"
            )
        gateway_cores: set[int] = parsed_meta["saebyeok-gateway"]["cores"]  # type: ignore[assignment]
        if gateway_cores != ECORE_SET:
            errors.append(
                f"[INV-5] saebyeok-gateway CPUAffinity {sorted(gateway_cores)} must equal E-cores {sorted(ECORE_SET)}"
            )
        for name, _, _ in unit_entries:
            if name == "saebyeokd":
                continue
            unit_cores: set[int] = parsed_meta[name]["cores"]  # type: ignore[assignment]
            if not unit_cores.issubset(ECORE_SET):
                errors.append(
                    f"[INV-5] {name} CPUAffinity {sorted(unit_cores)} escapes E-core pool {sorted(ECORE_SET)}"
                )
            overlap = saebyeokd_cores & unit_cores
            if overlap:
                errors.append(
                    f"[INV-5] P/E-core collision between saebyeokd and {name} on CPUs {sorted(overlap)}"
                )

    if errors:
        print(f"=== SAEBYEOK STACK VERIFY ({label}): FAIL ({len(errors)} violation(s)) ===", file=sys.stderr)
        for err in errors:
            print(f"  [FAIL] {err}", file=sys.stderr)
        sys.exit(1)

    print(f"=== SAEBYEOK STACK VERIFY ({label}): PASS ===")
    print(
        "  [PASS] INV-1: All 6 systemd unit files valid; non-root account isolation enforced "
        "(saebyeok-gated separated from saebyeokd/saebyeok-gateway)"
        if not is_user_mode
        else "  [PASS] INV-1: All 6 rendered user units valid; root-only directives stripped and State/ConfigurationDirectory preserved"
    )
    print("  [PASS] INV-2: Zero shell/env/python-c wrappers; all Exec* invoke explicit binary paths")
    if not is_user_mode:
        print(
            "  [PASS] INV-3: All 6 units enforce IPAddressDeny=any + loopback-only IPAddressAllow, "
            "0 forbidden binds, and 0 email/sbt_ token//home/ leaks"
        )
    else:
        print(
            "  [PASS] INV-3: Rendered user units keep 0 forbidden binds and 0 leaks "
            "(NOTE: kernel IPAddressDeny, negative OOMScoreAdjust, and ProtectSystem/ReadOnlyPaths "
            "are NOT enforced in unprivileged systemd --user; 127.0.0.1 loopback bind + auth tokens act as active boundary)"
        )
    print(
        "  [PASS] INV-4: OOMScoreAdjust hierarchy verified: "
        f"saebyeok-ai-gate({expected_oom['saebyeok-ai-gate']}) < "
        f"saebyeok-edge({expected_oom['saebyeok-edge']}) < "
        f"saebyeok-gated({expected_oom['saebyeok-gated']}) <= "
        f"saebyeok-ros2-reader({expected_oom['saebyeok-ros2-reader']}) < "
        f"saebyeok-gateway({expected_oom['saebyeok-gateway']}) < "
        f"saebyeokd({expected_oom['saebyeokd']})"
    )
    print(
        "  [PASS] INV-5: CPU P/E-core isolation verified: "
        "saebyeokd=[0,2,4,6,8,10,12,14] (P-cores) disjoint from gateway/gate/adapters subset of [16..23] (E-cores)"
    )
    print(
        "  [PASS] INV-6: RuntimeDirectory physical isolation verified across all 6 units "
        f"(owners={sorted(runtime_dir_owners.items())})"
    )
    return parsed_meta


meta = verify_unit_set(UNITS_SPEC, "source-templates", is_user_mode=False)

if mode == "verify":
    sys.exit(0)

if mode == "dry-run":
    print("\n=== SAEBYEOK NON-DESTRUCTIVE DEPLOYMENT DRY-RUN PLAN ===")
    print("  Mode            : DRY-RUN (0 files written, 0 services restarted, 0 privileged calls)")
    for idx, (name, path, is_core) in enumerate(UNITS_SPEC, start=1):
        rel = path.relative_to(repo_root)
        oom_v = meta[name]["oom"]
        user_v = meta[name]["user"]
        cores_v = ",".join(str(c) for c in sorted(meta[name]["cores"]))  # type: ignore[arg-type]
        tier = "core" if is_core else "adapter"
        print(f"  [{idx}/6] {name}.service ({tier}, User={user_v}) | OOM={oom_v:+d} | CPUs=[{cores_v}] | src={rel}")
    print("  Next Step (Safe): ./scripts/deploy_saebyeok_stack.sh --render-user-units <STAGING_DIR>")
    sys.exit(0)

if mode == "render":
    expanded_out = os.path.expanduser(render_out_raw)
    abs_out = Path(os.path.abspath(expanded_out))
    for candidate in (abs_out, *abs_out.parents):
        if candidate.is_symlink():
            print(
                f"[ERROR] Refusing to write through symlink output path component '{candidate}' (target={render_out_raw})",
                file=sys.stderr,
            )
            sys.exit(1)

    out_dir = abs_out.resolve()
    home_dir = Path.home().resolve()
    xdg_cfg = Path(os.environ.get("XDG_CONFIG_HOME", str(home_dir / ".config"))).expanduser().resolve()
    xdg_data = Path(os.environ.get("XDG_DATA_HOME", str(home_dir / ".local" / "share"))).expanduser().resolve()
    xdg_runtime_env = os.environ.get("XDG_RUNTIME_DIR", "").strip()

    raw_forbidden_paths = [
        repo_root,
        Path("/etc/systemd"),
        Path("/lib/systemd"),
        Path("/usr/lib/systemd"),
        Path("/run/systemd"),
        Path(f"/run/user/{os.getuid()}/systemd"),
        home_dir / ".config" / "systemd",
        home_dir / ".local" / "share" / "systemd",
        xdg_cfg / "systemd",
        xdg_data / "systemd",
    ]
    if xdg_runtime_env:
        raw_forbidden_paths.append(Path(xdg_runtime_env).expanduser() / "systemd")

    forbidden_roots: list[Path] = []
    for p in raw_forbidden_paths:
        norm_p = Path(os.path.abspath(str(p)))
        if norm_p not in forbidden_roots:
            forbidden_roots.append(norm_p)
        res_p = p.resolve()
        if res_p not in forbidden_roots:
            forbidden_roots.append(res_p)

    for check_target in (abs_out, out_dir):
        if check_target == Path("/"):
            print(f"[ERROR] Refusing to write into filesystem root: {check_target}", file=sys.stderr)
            sys.exit(1)
        for froot in forbidden_roots:
            if check_target == froot or froot in check_target.parents:
                print(
                    f"[ERROR] Refusing to write into protected repository or systemd directory '{froot}': {check_target}",
                    file=sys.stderr,
                )
                sys.exit(1)

    if out_dir.exists() and not out_dir.is_dir():
        print(f"[ERROR] Output path exists and is not a directory: {out_dir}", file=sys.stderr)
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)

    for name, _, _ in UNITS_SPEC:
        dst_check = out_dir / f"{name}.service"
        if dst_check.is_symlink():
            print(f"[ERROR] Refusing to overwrite symlink destination file: {dst_check}", file=sys.stderr)
            sys.exit(1)
        if dst_check.exists() and not dst_check.is_file():
            print(f"[ERROR] Destination exists and is not a regular file: {dst_check}", file=sys.stderr)
            sys.exit(1)

    DROP_PREFIXES = (
        "User=",
        "Group=",
        "SupplementaryGroups=",
        "ProtectSystem=",
        "ProtectHome=",
        "ProtectKernelTunables=",
        "ProtectControlGroups=",
        "ReadOnlyPaths=",
        "ReadWritePaths=",
    )
    HOME_ADAPTER_RE = re.compile(r"/home/[^/\s\"']+/[^\s\"']*adapters/saebyeok-edge")
    nofollow_flag = getattr(os, "O_NOFOLLOW", 0)

    USER_MODE_NOTICE = (
        "# [USER-MODE NOTICE] Unprivileged systemd --user does NOT enforce kernel IPAddressDeny,\n"
        "# OOMScoreAdjust < 100, or mount-namespace ProtectSystem/ProtectHome/ReadOnlyPaths.\n"
        "# Application-layer 127.0.0.1 loopback bind and Bearer/HMAC authentication provide the active boundary."
    )

    def coalesce_logical_lines(raw: str) -> list[str]:
        logical: list[str] = []
        buf = ""
        for raw_line in raw.splitlines():
            s = raw_line.strip()
            if buf:
                if s.endswith("\\") and not s.startswith("#") and not s.startswith(";"):
                    buf += raw_line.rstrip()[:-1] + " "
                else:
                    logical.append(buf + raw_line.lstrip())
                    buf = ""
                continue
            if s and not s.startswith("#") and not s.startswith(";") and s.endswith("\\"):
                buf = raw_line.rstrip()[:-1] + " "
            else:
                logical.append(raw_line)
        if buf:
            logical.append(buf.rstrip())
        return logical

    rendered_entries: list[tuple[str, Path, bool]] = []
    for name, src_path, is_core in UNITS_SPEC:
        raw_text = src_path.read_text(encoding="utf-8")
        out_lines: list[str] = []
        notice_inserted = False
        for line in coalesce_logical_lines(raw_text):
            stripped = line.strip()
            if not notice_inserted and stripped == "[Unit]":
                out_lines.append(USER_MODE_NOTICE)
                notice_inserted = True
            if not stripped.startswith("#") and any(stripped.startswith(p) for p in DROP_PREFIXES):
                continue
            if not stripped.startswith("#") and stripped.startswith("OOMScoreAdjust="):
                out_lines.append(f"OOMScoreAdjust={EXPECTED_OOM_USER[name]}")
                continue
            if not stripped.startswith("#") and stripped.startswith("Nice="):
                raw_nice = stripped.split("=", 1)[1].strip()
                try:
                    nice_val = int(raw_nice)
                except ValueError:
                    nice_val = 0
                out_lines.append(f"Nice={max(0, nice_val)}")
                continue
            transformed = HOME_ADAPTER_RE.sub("%h/.local/share/saebyeok/adapters/saebyeok-edge", line)
            transformed = transformed.replace("/opt/saebyeok", "%h/.local/share/saebyeok")
            transformed = transformed.replace("/var/lib/saebyeok", "%h/.local/state/saebyeok")
            transformed = transformed.replace("/etc/saebyeok", "%h/.config/saebyeok")
            transformed = transformed.replace("Environment=XDG_RUNTIME_DIR=/run", "Environment=XDG_RUNTIME_DIR=%t")
            transformed = transformed.replace("/run/saebyeok", "%t/saebyeok")
            if stripped == "WantedBy=multi-user.target":
                transformed = "WantedBy=default.target"
            out_lines.append(transformed)

        dst_path = out_dir / f"{name}.service"
        payload = ("\n".join(out_lines) + "\n").encode("utf-8")
        fd = os.open(dst_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | nofollow_flag, 0o644)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
        rendered_entries.append((name, dst_path, is_core))

    verify_unit_set(rendered_entries, f"rendered-user-units:{out_dir}", is_user_mode=True)
    print(
        "  [USER-MODE NOTICE] Stripped root-only mount/account directives (User/Group/ProtectSystem/ProtectHome/ReadOnlyPaths);\n"
        "                     IPAddressDeny and OOMScoreAdjust<100 are not kernel-enforced in unprivileged systemd --user."
    )
    print(f"=== RENDER COMPLETE: 6 rootless user units written to {out_dir} ===")
    sys.exit(0)
PY
