# SPDX-License-Identifier: Apache-2.0
"""Decoupled HTTP/HTTPS readiness observer for the local inference endpoint.

Strictly isolated from the 10 Hz heartbeat deadline loop: runs only on an
optional background observer thread and never reads or logs raw bearer tokens.
"""
from __future__ import annotations

import http.client
import json
from pathlib import Path
import ssl
from typing import Callable
from urllib.parse import urlsplit

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_PROBE_BODY_BYTES = 65536


class LlmProbeConfigError(ValueError):
    """Raised when `--llm-health-url` or `--llm-token-file` configuration is unsafe."""


def _read_token_file(token_file: Path) -> str:
    if token_file.is_symlink():
        raise LlmProbeConfigError(f"symlink token file rejected: {token_file}")
    if not token_file.is_file():
        raise LlmProbeConfigError(f"token file not found: {token_file}")
    token = token_file.read_text(encoding="utf-8").strip()
    if not token or any(ord(ch) <= 32 or ord(ch) >= 127 for ch in token):
        raise LlmProbeConfigError(f"token file empty or contains non-printable ASCII: {token_file}")
    return token


def build_http_llm_health_probe(
    url: str,
    *,
    token_file: str | Path | None = None,
    timeout_s: float = 1.5,
) -> Callable[[], bool]:
    """Build a zero-dependency HTTP/HTTPS readiness probe callable."""
    if not isinstance(url, str) or not url.strip():
        raise LlmProbeConfigError("llm health URL must be a non-empty string")
    parsed = urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("http", "https") or not host:
        raise LlmProbeConfigError(f"invalid llm health URL scheme or host: {url!r}")
    if scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise LlmProbeConfigError(
            f"plaintext HTTP probe forbidden for non-loopback host {host!r}"
        )
    port = parsed.port or (443 if scheme == "https" else 80)
    target_path = parsed.path or "/readyz"
    if parsed.query:
        raise LlmProbeConfigError("query parameters forbidden in llm health URL")

    resolved_token_path: Path | None = None
    if token_file is not None and str(token_file).strip():
        resolved_token_path = Path(token_file)
        _read_token_file(resolved_token_path)

    effective_timeout = max(0.1, float(timeout_s))

    def _probe() -> bool:
        headers: dict[str, str] = {"Accept": "application/json"}
        if resolved_token_path is not None:
            tok = _read_token_file(resolved_token_path)
            headers["Authorization"] = f"Bearer {tok}"

        if scheme == "https":
            ctx = ssl.create_default_context()
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                host,
                port,
                timeout=effective_timeout,
                context=ctx,
            )
        else:
            conn = http.client.HTTPConnection(host, port, timeout=effective_timeout)
        try:
            conn.request("GET", target_path, headers=headers)
            resp = conn.getresponse()
            raw = resp.read(_MAX_PROBE_BODY_BYTES + 1)
            if resp.status != 200 or len(raw) > _MAX_PROBE_BODY_BYTES:
                return False
            if not raw.strip():
                return True
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return False
            if isinstance(payload, dict):
                if "ready" in payload:
                    return payload["ready"] is True
                if "status" in payload:
                    return str(payload["status"]).lower() in {"ok", "alive", "healthy", "ready"}
            return True
        finally:
            conn.close()

    return _probe
