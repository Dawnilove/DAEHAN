#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
# Idempotent user-space OS launcher & icon installer for SAEBYEOK Solace (撫民).
# Zero sudo, zero apt, zero pip, zero GTK_THEME exports.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SVG_SRC="${REPO_ROOT}/desktop/assets/saebyeok-solace.svg"
DESKTOP_SRC="${REPO_ROOT}/desktop/assets/saebyeok-solace.desktop"
if [[ ! -f "${DESKTOP_SRC}" && -f "${REPO_ROOT}/desktop/saebyeok-solace.desktop" ]]; then
  DESKTOP_SRC="${REPO_ROOT}/desktop/saebyeok-solace.desktop"
fi

BIN_DIR="${HOME}/.local/bin"
BIN_DST="${BIN_DIR}/saebyeok-solace"

HICOLOR_DIR="${HOME}/.local/share/icons/hicolor/scalable/apps"
HICOLOR_ICON="${HICOLOR_DIR}/saebyeok-solace.svg"

NAJEON_THEME_ROOT="${HOME}/.local/share/icons/Saebyeok-Najeon"
NAJEON_ICON_DIR="${NAJEON_THEME_ROOT}/scalable/apps"
NAJEON_ICON="${NAJEON_ICON_DIR}/saebyeok-solace.svg"

APP_DIR="${HOME}/.local/share/applications"
APP_DESKTOP="${APP_DIR}/saebyeok-solace.desktop"

DESKTOP_DIR="${HOME}/Desktop"
DESKTOP_SHORTCUT="${DESKTOP_DIR}/SAEBYEOK-Solace.desktop"

ensure_dbus_session() {
  if [[ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
    local bus="/run/user/$(id -u)/bus"
    if [[ -S "${bus}" ]]; then
      export DBUS_SESSION_BUS_ADDRESS="unix:path=${bus}"
    fi
  fi
}

render_desktop_file() {
  local target="$1"
  local mode="$2"
  local content
  content="$(<"${DESKTOP_SRC}")"
  content="${content//__HOME__/${HOME}}"
  printf '%s\n' "${content}" > "${target}"
  chmod "${mode}" "${target}"
}

do_install() {
  if [[ ! -f "${SVG_SRC}" ]]; then
    echo "[ERROR] Missing SVG asset: ${SVG_SRC}" >&2
    exit 1
  fi
  if [[ ! -f "${DESKTOP_SRC}" ]]; then
    echo "[ERROR] Missing desktop entry template: ${DESKTOP_SRC}" >&2
    exit 1
  fi

  mkdir -p "${BIN_DIR}" "${HICOLOR_DIR}" "${APP_DIR}"

  cat > "${BIN_DST}" <<EOF
#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
set -euo pipefail
unset GTK_THEME || true
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/desktop\${PYTHONPATH:+:\${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
exec python3 -m desktop.saebyeok_solace.main "\$@"
EOF
  chmod 0755 "${BIN_DST}"

  install -m 0644 "${SVG_SRC}" "${HICOLOR_ICON}"

  if [[ -d "${NAJEON_THEME_ROOT}" ]]; then
    mkdir -p "${NAJEON_ICON_DIR}"
    install -m 0644 "${SVG_SRC}" "${NAJEON_ICON}"
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
      gtk-update-icon-cache -f -t "${NAJEON_THEME_ROOT}" >/dev/null 2>&1 || true
    fi
  fi
  if command -v gtk-update-icon-cache >/dev/null 2>&1 && [[ -f "${HOME}/.local/share/icons/hicolor/index.theme" ]]; then
    gtk-update-icon-cache -f -t "${HOME}/.local/share/icons/hicolor" >/dev/null 2>&1 || true
  fi

  render_desktop_file "${APP_DESKTOP}" 0644
  if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${APP_DIR}" >/dev/null 2>&1 || true
  fi

  mkdir -p "${DESKTOP_DIR}"
  render_desktop_file "${DESKTOP_SHORTCUT}" 0755
  ensure_dbus_session
  if command -v gio >/dev/null 2>&1 && [[ -n "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
    gio set "${DESKTOP_SHORTCUT}" metadata::trusted true >/dev/null 2>&1 || true
  fi

  echo "[OK] Installed SAEBYEOK Solace launcher, icon, and desktop shortcut."
}

do_check() {
  local errors=0

  if [[ ! -x "${BIN_DST}" ]]; then
    echo "[FAIL] Missing or non-executable wrapper: ${BIN_DST}" >&2
    errors=$((errors + 1))
  fi

  if [[ ! -f "${HICOLOR_ICON}" ]]; then
    echo "[FAIL] Missing hicolor icon: ${HICOLOR_ICON}" >&2
    errors=$((errors + 1))
  else
    local sz
    sz="$(wc -c < "${HICOLOR_ICON}")"
    if (( sz >= 12288 )); then
      echo "[FAIL] Hicolor icon exceeds 12 KB (${sz} bytes)" >&2
      errors=$((errors + 1))
    fi
  fi

  if [[ -d "${NAJEON_THEME_ROOT}" && ! -f "${NAJEON_ICON}" ]]; then
    echo "[FAIL] Saebyeok-Najeon theme directory present but icon missing: ${NAJEON_ICON}" >&2
    errors=$((errors + 1))
  fi

  if [[ ! -f "${APP_DESKTOP}" ]]; then
    echo "[FAIL] Missing application menu desktop entry: ${APP_DESKTOP}" >&2
    errors=$((errors + 1))
  elif grep -q '__HOME__' "${APP_DESKTOP}"; then
    echo "[FAIL] Unexpanded __HOME__ placeholder in ${APP_DESKTOP}" >&2
    errors=$((errors + 1))
  fi

  if [[ ! -x "${DESKTOP_SHORTCUT}" ]]; then
    echo "[FAIL] Missing or non-executable Desktop shortcut (0755 required): ${DESKTOP_SHORTCUT}" >&2
    errors=$((errors + 1))
  elif grep -q '__HOME__' "${DESKTOP_SHORTCUT}"; then
    echo "[FAIL] Unexpanded __HOME__ placeholder in ${DESKTOP_SHORTCUT}" >&2
    errors=$((errors + 1))
  fi

  ensure_dbus_session
  if [[ -f "${DESKTOP_SHORTCUT}" ]] && command -v gio >/dev/null 2>&1 && [[ -n "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
    if ! gio info -a metadata::trusted "${DESKTOP_SHORTCUT}" 2>/dev/null | grep -q 'metadata::trusted: true'; then
      echo "[WARN] Desktop shortcut metadata::trusted not set to true (GVFS/DING may prompt)" >&2
    fi
  fi

  if (( errors > 0 )); then
    echo "[CHECK FAIL] ${errors} issue(s) found." >&2
    exit 1
  fi
  echo "[CHECK PASS] SAEBYEOK Solace OS launcher & icon installation valid."
}

do_uninstall() {
  rm -f "${BIN_DST}" "${HICOLOR_ICON}" "${NAJEON_ICON}" "${APP_DESKTOP}" "${DESKTOP_SHORTCUT}"
  if command -v update-desktop-database >/dev/null 2>&1 && [[ -d "${APP_DIR}" ]]; then
    update-desktop-database "${APP_DIR}" >/dev/null 2>&1 || true
  fi
  if command -v gtk-update-icon-cache >/dev/null 2>&1 && [[ -d "${NAJEON_THEME_ROOT}" ]]; then
    gtk-update-icon-cache -f -t "${NAJEON_THEME_ROOT}" >/dev/null 2>&1 || true
  fi
  echo "[OK] Uninstalled SAEBYEOK Solace user-space launcher & icons."
}

case "${1:-}" in
  "")
    do_install
    ;;
  --check)
    do_check
    ;;
  --uninstall)
    do_uninstall
    ;;
  -h|--help)
    echo "Usage: $0 [--check | --uninstall]"
    ;;
  *)
    echo "[ERROR] Unknown option: $1 (expected --check or --uninstall)" >&2
    exit 2
    ;;
esac
