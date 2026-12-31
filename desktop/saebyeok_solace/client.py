# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Stdlib loopback-only HTTP client for `/v1/solace/*` and `/v1/models*`, plus
human-click-only `0600` operator HMAC-SHA256 signer matching `daehan_contract::PendingApproval`.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
import stat
import struct
from typing import Any
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

from . import DEFAULT_BRIDGE_URL, DEFAULT_HMAC_KEY_PATH
from .models import (
    ApprovalChallenge,
    ApproveRequest,
    ApproveResponse,
    PlanRequest,
    PlanResponse,
    SolaceStatus,
)


def validate_loopback_url(url: str) -> str:
    """Enforce loopback-only (`127.0.0.1`, `::1`, `localhost`) bridge URLs (fail-closed)."""
    parsed = urlparse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported bridge scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if host != "localhost":
        try:
            ip = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError(f"Non-loopback bridge host rejected: {host!r}") from exc
        if not ip.is_loopback:
            raise ValueError(f"Non-loopback bridge IP rejected: {host!r}")
    return url.rstrip("/")


def compute_approval_hmac_hex(
    secret_key: bytes,
    session_id: str,
    nonce_hex: str,
    action_digest_hex: str,
    expires_unix_ms: int,
) -> str:
    """Compute exact HMAC-SHA256 matching `daehan_contract::PendingApproval::compute_hmac`.

    Preimage:
      (len(session_id_utf8) as u64).to_le_bytes()
      || session_id_utf8
      || challenge_nonce (16 bytes)
      || action_sha256 (32 bytes)
      || expires_unix_ms.to_le_bytes() (u64)
    """
    nonce_bytes = bytes.fromhex(nonce_hex)
    digest_bytes = bytes.fromhex(action_digest_hex)
    if len(nonce_bytes) != 16:
        raise ValueError(f"Expected 16-byte challenge_nonce, got {len(nonce_bytes)} bytes")
    if len(digest_bytes) != 32:
        raise ValueError(f"Expected 32-byte action_sha256, got {len(digest_bytes)} bytes")
    sid_bytes = session_id.encode("utf-8")
    msg = (
        struct.pack("<Q", len(sid_bytes))
        + sid_bytes
        + nonce_bytes
        + digest_bytes
        + struct.pack("<Q", int(expires_unix_ms))
    )
    return hmac.new(secret_key, msg, hashlib.sha256).hexdigest()


def inspect_hmac_key_status(path: str | Path = DEFAULT_HMAC_KEY_PATH) -> dict[str, Any]:
    """Check key presence and POSIX 0600 permissions WITHOUT reading or exposing secret bytes."""
    p = Path(os.path.expanduser(str(path)))
    if not p.exists():
        return {"path": str(p), "exists": False, "mode_ok": False, "status_ko": "승인 키 없음"}
    if not p.is_file():
        return {"path": str(p), "exists": False, "mode_ok": False, "status_ko": "승인 키 파일 아님"}
    if os.name == "posix":
        mode = stat.S_IMODE(p.stat().st_mode)
        mode_ok = (mode & 0o077) == 0
        return {
            "path": str(p),
            "exists": True,
            "mode_ok": mode_ok,
            "mode_octal": f"{mode:04o}",
            "status_ko": "0600 안전 확인" if mode_ok else f"권한 과다 ({mode:04o} -> 0600 필요)",
        }
    return {"path": str(p), "exists": True, "mode_ok": True, "mode_octal": "win", "status_ko": "로컬 승인 키 확인"}


def load_operator_hmac_key(path: str | Path = DEFAULT_HMAC_KEY_PATH, enforce_0600: bool = True) -> bytes:
    """Read local operator HMAC key STRICTLY inside the physical human-click approval handler.

    Supports raw 32-byte binary keys, 64-char hex keys (with optional whitespace/newline),
    or raw secret bytes (>= 16 bytes). Rejects group/world-readable POSIX permissions.
    """
    p = Path(os.path.expanduser(str(path)))
    if not p.is_file():
        raise FileNotFoundError(f"Operator HMAC key file not found: {p}")
    if enforce_0600 and os.name == "posix":
        mode = stat.S_IMODE(p.stat().st_mode)
        if (mode & 0o077) != 0:
            raise PermissionError(f"Operator HMAC key file must be 0600 (got {mode:04o}): {p}")
    raw = p.read_bytes()
    if len(raw) == 32:
        return raw
    stripped = raw.strip()
    if len(stripped) == 64:
        try:
            return bytes.fromhex(stripped.decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            pass
    if len(stripped) >= 16:
        return stripped
    raise ValueError(f"Operator HMAC key too short ({len(raw)} bytes)")


def sign_approval_challenge_from_key_file(
    challenge: ApprovalChallenge,
    hmac_key_file: str | Path = DEFAULT_HMAC_KEY_PATH,
    enforce_0600: bool = True,
) -> ApproveRequest:
    """Read `gate_hmac.key` and produce a signed `ApproveRequest` strictly upon human click."""
    key = load_operator_hmac_key(hmac_key_file, enforce_0600=enforce_0600)
    mac_hex = compute_approval_hmac_hex(
        secret_key=key,
        session_id=challenge.session_id,
        nonce_hex=challenge.nonce_hex,
        action_digest_hex=challenge.action_digest_hex,
        expires_unix_ms=challenge.expires_unix_ms,
    )
    return ApproveRequest(
        session_id=challenge.session_id,
        nonce_hex=challenge.nonce_hex,
        action_digest_hex=challenge.action_digest_hex,
        provided_hmac_hex=mac_hex,
    )


class SolaceBridgeClient:
    """Stdlib urllib.request loopback HTTP client for `daehanctl serve-openai` Solace routes."""

    def __init__(
        self,
        bridge_url: str = DEFAULT_BRIDGE_URL,
        timeout_sec: float = 15.0,
    ) -> None:
        self._bridge_url = validate_loopback_url(bridge_url)
        self._timeout_sec = max(0.5, float(timeout_sec))

    @property
    def bridge_url(self) -> str:
        return self._bridge_url

    def set_bridge_url(self, url: str) -> None:
        self._bridge_url = validate_loopback_url(url)

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self._bridge_url}{path}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urlrequest.Request(url, data=data, headers=headers, method=method)
        try:
            with urlrequest.urlopen(req, timeout=timeout_sec or self._timeout_sec) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return json.loads(body) if body.strip() else {}
        except urlerror.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} on {path}: {err_body[:240]}") from exc
        except (urlerror.URLError, TimeoutError, OSError) as exc:
            raise ConnectionError(f"Bridge unreachable ({url}): {exc}") from exc

    def get_status(self, timeout_sec: float = 1.5) -> SolaceStatus:
        try:
            data = self._request_json("GET", "/v1/solace/status", timeout_sec=timeout_sec)
            return SolaceStatus.from_dict(data)
        except Exception as exc:
            return SolaceStatus(connected=False, error=str(exc))

    def post_plan(self, req: PlanRequest, timeout_sec: float = 30.0) -> PlanResponse:
        data = self._request_json("POST", "/v1/solace/plan", req.to_dict(), timeout_sec=timeout_sec)
        return PlanResponse.from_dict(data)

    def post_approve(self, req: ApproveRequest, timeout_sec: float = 5.0) -> ApproveResponse:
        data = self._request_json("POST", "/v1/solace/approve", req.to_dict(), timeout_sec=timeout_sec)
        return ApproveResponse.from_dict(data)

    def post_cancel(self, session_id: str, reason: str = "user_button", timeout_sec: float = 1.5) -> dict[str, Any]:
        return self._request_json(
            "POST",
            "/v1/solace/cancel",
            {"session_id": session_id, "reason": reason},
            timeout_sec=timeout_sec,
        )

    def post_rollback(self, session_id: str, reason: str = "user_rollback", timeout_sec: float = 5.0) -> dict[str, Any]:
        return self._request_json(
            "POST",
            "/v1/solace/rollback",
            {"session_id": session_id, "reason": reason},
            timeout_sec=timeout_sec,
        )

    def list_models(self, timeout_sec: float = 2.0) -> list[str]:
        try:
            data = self._request_json("GET", "/v1/models", timeout_sec=timeout_sec)
            items = data.get("data") or []
            return [str(m.get("id", "")) for m in items if isinstance(m, dict) and m.get("id")]
        except Exception:
            return []
