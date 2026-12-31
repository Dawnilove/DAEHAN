#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SAEBYEOK M2 Remote Security: configure Tailscale Serve HTTPS -> 127.0.0.1:18080
# with mandatory Funnel OFF verification, protected-port blocking, and targeted teardown.

set -euo pipefail

PORT="18080"
MODE="apply"
DRY_RUN="0"

usage() {
  cat <<'EOF'
Usage: setup_tailscale_serve.sh [--port <PORT>] [--dry-run] [--status] [--reset]

Options:
  --port <PORT>   Loopback gateway port (default: 18080; <1024 and protected ports 8080/8081/8443/7447 forbidden)
  --dry-run       Print planned commands without modifying Tailscale Serve config
  --status        Inspect current Tailscale Serve config and verify Funnel is OFF
  --reset         Remove Tailscale Serve HTTPS :443 proxy entry without wiping unrelated serve ports
  -h, --help      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      if [[ $# -lt 2 || -z "${2:-}" || "${2:-}" == -* ]]; then
        echo "[ERROR] --port requires an integer port argument." >&2
        exit 2
      fi
      PORT="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN="1"
      shift
      ;;
    --status)
      MODE="status"
      shift
      ;;
    --reset)
      MODE="reset"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! [[ "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1024 || PORT > 65535 )); then
  echo "[ERROR] Invalid port '$PORT': must be an integer in 1024..65535" >&2
  exit 2
fi

case "$PORT" in
  8080|8081|8443|7447)
    echo "[ERROR] Port ${PORT} is a reserved workstation service port (8080/8081/8443/7447 forbidden); use 18080." >&2
    exit 2
    ;;
esac

if ! command -v tailscale >/dev/null 2>&1; then
  echo "[ERROR] 'tailscale' CLI not found in PATH." >&2
  exit 1
fi

query_serve_status_json() {
  local err_file json_out rc=0
  err_file="$(mktemp)"
  if json_out="$(tailscale serve status --json 2>"$err_file")"; then
    rc=0
  else
    rc=$?
  fi
  if (( rc != 0 )); then
    echo "[FAIL] Failed to query 'tailscale serve status --json' (rc=${rc}): $(cat "$err_file")" >&2
    rm -f "$err_file"
    return 1
  fi
  rm -f "$err_file"
  printf '%s' "$json_out"
}

verify_funnel_off() {
  local json_out
  if ! json_out="$(query_serve_status_json)"; then
    exit 1
  fi
  if ! python3 -c '
import json, sys
raw = sys.stdin.read().strip()
data = json.loads(raw) if raw else {}
if not isinstance(data, dict):
    sys.exit(1)
af = data.get("AllowFunnel")
if af is True:
    sys.exit(1)
if isinstance(af, dict) and any(v is True for v in af.values()):
    sys.exit(1)
' <<<"$json_out"; then
    echo "[FAIL] Tailscale Funnel is ENABLED or status JSON was malformed! Public internet exposure is strictly forbidden." >&2
    echo "       Disable Funnel on :443 before proceeding: sudo tailscale funnel --https=443 off" >&2
    exit 1
  fi
  echo "[PASS] Tailscale Funnel check: OFF (no public exposure)"
}

verify_loopback_listener() {
  if ! command -v ss >/dev/null 2>&1; then
    echo "[WARN] 'ss' not available; skipping listener audit."
    return 0
  fi
  local listeners bad_addrs
  listeners="$(ss -tlnH "sport = :${PORT}" 2>/dev/null || true)"
  if [[ -z "$listeners" ]]; then
    echo "[INFO] No process currently listening on :${PORT} (start gateway service first)."
    return 0
  fi
  bad_addrs="$(awk '{print $4}' <<<"$listeners" | grep -Ev "^(127\.[0-9.]+|\[::1\]):${PORT}$" || true)"
  if [[ -n "$bad_addrs" ]]; then
    echo "[FAIL] Non-loopback listener detected on :${PORT} (strict loopback whitelist violated):" >&2
    echo "$bad_addrs" >&2
    exit 1
  fi
  echo "[PASS] Loopback-only listener verified on 127.0.0.1:${PORT}"
}

case "$MODE" in
  status)
    echo "=== SAEBYEOK Tailscale Serve Status ==="
    tailscale serve status || true
    verify_funnel_off
    verify_loopback_listener
    ;;
  reset)
    TARGET="http://127.0.0.1:${PORT}"
    if [[ "$DRY_RUN" == "1" ]]; then
      echo "[DRY-RUN] tailscale serve --https=443 off  (targeted teardown for ${TARGET}; unrelated serve ports preserved)"
    else
      json_out="$(query_serve_status_json)"
      if ! python3 - "${TARGET}" <<<"$json_out" <<'PY'
import json, sys
target = sys.argv[1]
raw = sys.stdin.read().strip()
data = json.loads(raw) if raw else {}
web = data.get("Web") or {}
matched_443 = False
other_443 = False
for host_port, spec in web.items():
    if not str(host_port).endswith(":443"):
        continue
    handlers = (spec or {}).get("Handlers") or {}
    for _, h in handlers.items():
        proxy = (h or {}).get("Proxy", "")
        if proxy == target:
            matched_443 = True
        elif proxy:
            other_443 = True
if other_443 and not matched_443:
    sys.stderr.write(f"[WARN] HTTPS :443 points to another target (not {target}); refusing blind teardown.\n")
    sys.exit(2)
sys.exit(0)
PY
      then
        exit 1
      fi
      tailscale serve --https=443 off
      echo "[PASS] Tailscale Serve HTTPS :443 entry removed (unrelated serve ports preserved)."
    fi
    ;;
  apply)
    TARGET="http://127.0.0.1:${PORT}"
    echo "=== SAEBYEOK Tailscale Serve Setup (HTTPS :443 -> ${TARGET}) ==="
    if [[ "$DRY_RUN" == "1" ]]; then
      echo "[DRY-RUN] verify_funnel_off (pre-flight)"
      echo "[DRY-RUN] verify_loopback_listener"
      echo "[DRY-RUN] tailscale serve --bg --https=443 ${TARGET}"
      echo "[DRY-RUN] verify_funnel_off (post-apply)"
      exit 0
    fi
    verify_funnel_off
    verify_loopback_listener
    tailscale serve --bg --https=443 "${TARGET}"
    if ! (verify_funnel_off); then
      tailscale serve --https=443 off >/dev/null 2>&1 || true
      echo "[FAIL] Post-apply Funnel check failed; rolled back HTTPS :443 serve proxy." >&2
      exit 1
    fi
    echo "[PASS] Tailscale Serve HTTPS proxy is active -> ${TARGET}"
    echo "       Check FQDN with: tailscale status --self --json | python3 -c \"import sys,json; print(json.load(sys.stdin)['Self']['DNSName'].rstrip('.'))\""
    ;;
esac
