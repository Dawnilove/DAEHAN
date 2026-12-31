# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency HTTP/HTTPS server for Robot L3 vision contract (:8444 /v1/infer).

Security & Real-Time Invariants:
- Non-blocking TLS handshake (`do_handshake_on_connect=False` + 2.0s per-thread timeout)
  with bounded concurrent connection semaphore so stalled peers never block `accept()`.
- Non-loopback bind requires TLS certificates (Fail-Closed).
- Pre-body constant-time Authorization: Bearer check (401 before any rfile.read()),
  with valid-token immunity during loopback brute-force lockouts.
- Query-string token rejection (400), Transfer-Encoding rejection (411), 0 redirects.
- Hard 2 MiB request body cap (413 before rfile.read()) and 1 MiB response cap.
- X-Edge-Session-Id constant-time match (422) and X-Edge-Server-Token mutual header on auth pass.
- Post-body MAX_INFLIGHT = 1 semaphore acquired strictly after body read and schema validation
  immediately prior to `backend.infer()`, preventing slow-body senders from starving inference.
- Safe HTTP 503 `backend_error` handling on inference exceptions and honest `/readyz` reporting.
- Mandatory startup ONNX SHA-256 manifest pin verification (Fail-Closed).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import select
import socket
import ssl
import sys
import threading
import time
from typing import Any, Callable
import urllib.parse

from saebyeok_edge.auth import BruteForceLimiter, EdgeAuthGuard
from saebyeok_edge.contract import is_clean_ascii_str
from saebyeok_edge.protocol import (
    DEFAULT_SOURCE_ID,
    DEFAULT_STAMP_TTL_S,
    MAX_REQUEST_BYTES,
    MAX_SERVER_INFER_MS,
    BackendUnavailableError,
    EdgeContractError,
    InferenceBackend,
    ModelPinError,
    NullInferenceBackend,
    PayloadTooLargeError,
    ResponseShieldError,
    VerifiedModelPin,
    load_and_verify_manifest,
    parse_infer_request_bytes,
    serialize_infer_response,
    verify_onnx_sha256_pin,
)

MAX_INFLIGHT = 1
DEFAULT_BIND_HOST = "127.0.0.1"
DEFAULT_BIND_PORT = 8444
DEFAULT_SOCKET_TIMEOUT_S = 5.0
DEFAULT_TLS_HANDSHAKE_TIMEOUT_S = 2.0
DEFAULT_MAX_CONCURRENT_CONNECTIONS = 16

EXIT_PIN_MISMATCH = 79
EXIT_BIND_FORBIDDEN = 78

_FORBIDDEN_QUERY_KEYS = frozenset({"key", "api_key", "token", "access_token"})
_FORBIDDEN_CONFLICT_PORTS = frozenset({8000 + 80, 8000 + 81, 8400 + 43, 7400 + 47})


def _is_wildcard_bind_host(host: str) -> bool:
    clean = host.strip().strip("[]")
    if not clean or clean == "*":
        return True
    try:
        return ipaddress.ip_address(clean).is_unspecified
    except ValueError:
        return False


def _is_loopback_bind_host(host: str) -> bool:
    clean = host.strip().strip("[]")
    if clean.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(clean).is_loopback
    except ValueError:
        return False


@dataclass
class EdgeServerStats:
    """Thread-safe counters proving zero body reads on pre-body security rejections."""

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    requests_total: int = 0
    ok_200: int = 0
    unauth_401: int = 0
    locked_429: int = 0
    too_large_413: int = 0
    validation_422: int = 0
    busy_503: int = 0
    backend_503: int = 0
    shield_500: int = 0
    tls_handshake_failures: int = 0
    connection_errors: int = 0
    conn_limit_drops: int = 0
    body_read_calls: int = 0
    body_bytes_read: int = 0

    def inc(self, attr: str, delta: int = 1) -> None:
        with self._lock:
            setattr(self, attr, getattr(self, attr) + delta)

    def record_body_read(self, num_bytes: int) -> None:
        with self._lock:
            self.body_read_calls += 1
            self.body_bytes_read += int(num_bytes)


@dataclass(frozen=True)
class EdgeServerConfig:
    """Configuration for saebyeok-edge HTTP/TLS server."""

    session_id: str
    bearer_token: str = field(repr=False)
    server_token: str = field(repr=False)
    model_pin: VerifiedModelPin
    host: str = DEFAULT_BIND_HOST
    port: int = DEFAULT_BIND_PORT
    source_id: str = DEFAULT_SOURCE_ID
    enforce_stamp_ttl: bool = True
    max_stamp_ttl_s: float = DEFAULT_STAMP_TTL_S
    max_server_infer_ms: float = MAX_SERVER_INFER_MS
    socket_timeout_s: float = DEFAULT_SOCKET_TIMEOUT_S
    tls_handshake_timeout_s: float = DEFAULT_TLS_HANDSHAKE_TIMEOUT_S
    max_concurrent_connections: int = DEFAULT_MAX_CONCURRENT_CONNECTIONS
    allow_null_ready: bool = False
    tls_cert_path: Path | None = None
    tls_key_path: Path | None = None
    tls_client_ca_path: Path | None = None
    clock_fn: Callable[[], float] = time.time
    mono_clock_fn: Callable[[], float] = time.monotonic


def build_server_ssl_context(
    *,
    cert_path: Path,
    key_path: Path,
    client_ca_path: Path | None = None,
) -> ssl.SSLContext:
    """Build TLS 1.3 (and optional mTLS) server SSLContext."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    if client_ca_path is not None:
        ctx.load_verify_locations(cafile=str(client_ca_path))
        ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


class EdgeVisionHTTPServer(ThreadingHTTPServer):
    """Multi-threaded socket server with bounded connection pool and MAX_INFLIGHT=1 gate."""

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 32

    def __init__(
        self,
        config: EdgeServerConfig,
        *,
        verified_pin: VerifiedModelPin,
        auth_guard: EdgeAuthGuard,
        backend: InferenceBackend,
    ) -> None:
        self.config = config
        self.verified_pin = verified_pin
        self.auth_guard = auth_guard
        self.backend = backend
        self.stats = EdgeServerStats()
        self.inflight_sem = threading.Semaphore(MAX_INFLIGHT)
        self.conn_sem = threading.Semaphore(max(1, int(config.max_concurrent_connections)))
        self._seq_lock = threading.Lock()
        self._client_boot_id: str | None = None
        self._last_request_frame_seq: int | None = None
        self._last_response_seq: int = 0
        self._consecutive_backend_failures: int = 0
        super().__init__((config.host, config.port), EdgeRequestHandler)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self.conn_sem.acquire(blocking=False):
            self.stats.inc("conn_limit_drops")
            self.shutdown_request(request)
            return
        t = threading.Thread(
            target=self._process_request_guarded,
            args=(request, client_address),
            daemon=True,
        )
        if self._threads is not None:
            self._threads.append(t)
        t.start()

    def _process_request_guarded(self, request: Any, client_address: Any) -> None:
        try:
            self.process_request_thread(request, client_address)
        finally:
            self.conn_sem.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        del request, client_address
        self.stats.inc("connection_errors")

    def peek_last_frame_seq(self, client_boot_id: str | None = None) -> int | None:
        with self._seq_lock:
            if (
                client_boot_id is not None
                and self._client_boot_id is not None
                and client_boot_id != self._client_boot_id
            ):
                return None
            return self._last_request_frame_seq

    def peek_last_response_seq(self) -> int:
        with self._seq_lock:
            return self._last_response_seq

    def next_candidate_response_seq(self, frame_seq: int) -> int:
        with self._seq_lock:
            return max(self._last_response_seq + 1, frame_seq)

    def commit_sequence(
        self,
        *,
        frame_seq: int,
        response_seq: int,
        client_boot_id: str | None = None,
    ) -> None:
        with self._seq_lock:
            if client_boot_id is not None:
                self._client_boot_id = client_boot_id
            self._last_request_frame_seq = frame_seq
            self._last_response_seq = response_seq

    def record_backend_failure(self) -> None:
        with self._seq_lock:
            self._consecutive_backend_failures += 1

    def record_backend_success(self) -> None:
        with self._seq_lock:
            self._consecutive_backend_failures = 0

    def readiness_state(self) -> tuple[bool, str]:
        if isinstance(self.backend, NullInferenceBackend) and not self.config.allow_null_ready:
            return (False, "null_backend")
        with self._seq_lock:
            if self._consecutive_backend_failures > 0:
                return (False, "backend_unhealthy")
        return (True, "ok")


class EdgeRequestHandler(BaseHTTPRequestHandler):
    """Fail-Closed HTTP/1.1 handler for /v1/infer, /healthz, and /readyz."""

    protocol_version = "HTTP/1.1"
    server_version = "saebyeok-edge/0.1"
    sys_version = ""

    @property
    def edge_server(self) -> EdgeVisionHTTPServer:
        return self.server  # type: ignore[return-value]

    def setup(self) -> None:
        if isinstance(self.request, ssl.SSLSocket):
            self.request.settimeout(self.edge_server.config.tls_handshake_timeout_s)
            try:
                self.request.do_handshake()
            except (ssl.SSLError, OSError, TimeoutError):
                self.edge_server.stats.inc("tls_handshake_failures")
                raise
        self.request.settimeout(self.edge_server.config.socket_timeout_s)
        super().setup()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress default request-line logging to guarantee zero token/query leakage.
        del format, args

    def _peer_key(self) -> str:
        addr = self.client_address
        if isinstance(addr, tuple) and len(addr) >= 1:
            return str(addr[0])
        return "unknown"

    def _has_forbidden_query_token(self, query: str) -> bool:
        if not query:
            return False
        for key, _ in urllib.parse.parse_qsl(query, keep_blank_values=True):
            if key.lower() in _FORBIDDEN_QUERY_KEYS:
                return True
        return False

    def _has_transfer_encoding(self) -> bool:
        for k in self.headers.keys():
            if k.lower() == "transfer-encoding":
                return True
        return False

    def _parse_content_length(self) -> tuple[int | None, int, str]:
        values = self.headers.get_all("Content-Length")
        if not values:
            return None, 411, "missing_content_length"
        if len(values) > 1:
            return None, 400, "duplicate_content_length"
        raw = values[0].strip()
        if not raw.isdigit():
            return None, 400, "invalid_content_length"
        length = int(raw)
        if length <= 0:
            return None, 400, "empty_content_length"
        if length > MAX_REQUEST_BYTES:
            return None, 413, "payload_too_large"
        return length, 200, "ok"

    def _parse_client_boot_id(self) -> tuple[bool, str | None]:
        raw_boot = self.headers.get("X-Edge-Client-Boot-Id")
        if raw_boot is None:
            return (True, None)
        cleaned = raw_boot.strip()
        if not is_clean_ascii_str(cleaned):
            return (False, None)
        return (True, cleaned)

    def _read_exact_body(self, content_length: int) -> bytes | None:
        chunks: list[bytes] = []
        remaining = content_length
        while remaining > 0:
            piece = self.rfile.read(min(remaining, 65536))
            if not piece:
                break
            chunks.append(piece)
            remaining -= len(piece)
        body = b"".join(chunks)
        self.edge_server.stats.record_body_read(len(body))
        if len(body) != content_length:
            return None
        return body

    def _send_raw_json(
        self,
        status: int,
        payload_bytes: bytes,
        *,
        include_server_token: bool,
        close_conn: bool,
        body_was_read: bool,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload_bytes)))
        self.send_header("Cache-Control", "no-store")
        if include_server_token:
            self.send_header("X-Edge-Server-Token", self.edge_server.auth_guard.server_token)
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
        if close_conn:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(payload_bytes)
        self.wfile.flush()

        # RFC 7230 §6.6 half-close on early rejection: deliver HTTP response + FIN cleanly
        # without ever reading unread request body bytes into server memory.
        if close_conn and not body_was_read:
            try:
                self.connection.shutdown(socket.SHUT_WR)
                select.select([self.connection], [], [], 0.05)
            except OSError:
                pass

    def _send_error_json(
        self,
        status: int,
        code: str,
        *,
        include_server_token: bool = False,
        body_was_read: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps({"error": code, "status": status}, separators=(",", ":")).encode("utf-8")
        self._send_raw_json(
            status,
            body,
            include_server_token=include_server_token,
            close_conn=True,
            body_was_read=body_was_read,
            extra_headers=extra_headers,
        )

    def do_GET(self) -> None:  # noqa: N802
        srv = self.edge_server
        srv.stats.inc("requests_total")
        parsed = urllib.parse.urlsplit(self.path)
        if self._has_forbidden_query_token(parsed.query):
            self._send_error_json(400, "query_token_forbidden")
            return
        if parsed.path == "/healthz":
            body = json.dumps(
                {"status": "ok", "source_id": srv.config.source_id},
                separators=(",", ":"),
            ).encode("utf-8")
            self._send_raw_json(200, body, include_server_token=False, close_conn=False, body_was_read=True)
            return
        if parsed.path == "/readyz":
            is_ready, reason = srv.readiness_state()
            status_code = 200 if is_ready else 503
            payload: dict[str, Any] = {
                "ready": is_ready,
                "model_id": srv.verified_pin.model_id,
                "model_sha256": srv.verified_pin.onnx_sha256,
            }
            if not is_ready:
                payload["reason"] = reason
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self._send_raw_json(
                status_code,
                body,
                include_server_token=False,
                close_conn=not is_ready,
                body_was_read=True,
            )
            return
        if parsed.path == "/v1/infer":
            self._send_error_json(405, "method_not_allowed", extra_headers={"Allow": "POST"})
            return
        self._send_error_json(404, "not_found")

    def do_POST(self) -> None:  # noqa: N802
        srv = self.edge_server
        srv.stats.inc("requests_total")
        parsed = urllib.parse.urlsplit(self.path)

        # Gate 1: Reject query tokens before reading body or logging
        if self._has_forbidden_query_token(parsed.query):
            self._send_error_json(400, "query_token_forbidden")
            return

        # Gate 2: Exact route match (0 redirects; trailing slash returns 404)
        if parsed.path != "/v1/infer":
            self._send_error_json(404, "not_found")
            return

        # Gate 3: Reject Transfer-Encoding smuggling (411) before body read
        if self._has_transfer_encoding():
            self._send_error_json(411, "transfer_encoding_forbidden")
            return

        # Gate 4: Pre-body constant-time Authorization: Bearer check (valid token immune to lockout)
        decision = srv.auth_guard.verify_authorization_header(
            self.headers.get("Authorization"),
            peer_key=self._peer_key(),
        )
        if not decision.allowed:
            if decision.http_status == 429:
                srv.stats.inc("locked_429")
                retry_hdr = {"Retry-After": str(decision.retry_after_s or 300)}
                self._send_error_json(429, decision.reason, extra_headers=retry_hdr)
            else:
                srv.stats.inc("unauth_401")
                self._send_error_json(
                    401,
                    decision.reason,
                    extra_headers={"WWW-Authenticate": "Bearer"},
                )
            return

        # Gate 5: Content-Length hard cap <= 2 MiB before body read
        content_length, cl_status, cl_reason = self._parse_content_length()
        if content_length is None:
            if cl_status == 413:
                srv.stats.inc("too_large_413")
            self._send_error_json(cl_status, cl_reason, include_server_token=True)
            return

        # Gate 6: X-Edge-Session-Id header constant-time match (422) before body read
        if not srv.auth_guard.verify_session_header(self.headers.get("X-Edge-Session-Id")):
            srv.stats.inc("validation_422")
            self._send_error_json(422, "session_header_mismatch", include_server_token=True)
            return

        boot_ok, client_boot_id = self._parse_client_boot_id()
        if not boot_ok:
            srv.stats.inc("validation_422")
            self._send_error_json(422, "invalid_client_boot_id", include_server_token=True)
            return

        # Gate 7: Receive full request body and validate L3 contract BEFORE acquiring MAX_INFLIGHT=1
        raw_body = self._read_exact_body(content_length)
        if raw_body is None:
            self._send_error_json(400, "incomplete_request_body", include_server_token=True, body_was_read=True)
            return

        now_s = srv.config.clock_fn()
        try:
            infer_req = parse_infer_request_bytes(
                raw_body,
                expected_session_id=srv.config.session_id,
                now_s=now_s,
                enforce_stamp_ttl=srv.config.enforce_stamp_ttl,
                max_stamp_ttl_s=srv.config.max_stamp_ttl_s,
                last_frame_seq=srv.peek_last_frame_seq(client_boot_id),
            )
        except PayloadTooLargeError as exc:
            srv.stats.inc("too_large_413")
            self._send_error_json(413, exc.code, include_server_token=True, body_was_read=True)
            return
        except EdgeContractError as exc:
            srv.stats.inc("validation_422")
            self._send_error_json(exc.http_status, exc.code, include_server_token=True, body_was_read=True)
            return

        # Gate 8: Non-blocking MAX_INFLIGHT = 1 semaphore strictly guarding backend.infer()
        if not srv.inflight_sem.acquire(blocking=False):
            srv.stats.inc("busy_503")
            self._send_error_json(
                503,
                "max_inflight_exceeded",
                include_server_token=True,
                body_was_read=True,
                extra_headers={"Retry-After": "0"},
            )
            return

        try:
            # Re-verify sequence monotonicity inside the exclusive inference slot
            latest_seq = srv.peek_last_frame_seq(client_boot_id)
            if latest_seq is not None and infer_req.frame_seq <= latest_seq:
                srv.stats.inc("validation_422")
                self._send_error_json(422, "seq_regress", include_server_token=True, body_was_read=True)
                return

            t0 = srv.config.mono_clock_fn()
            try:
                raw_objects = srv.backend.infer(infer_req)
            except Exception:  # noqa: BLE001
                srv.record_backend_failure()
                srv.stats.inc("backend_503")
                self._send_error_json(
                    503,
                    "backend_error",
                    include_server_token=True,
                    body_was_read=True,
                    extra_headers={"Retry-After": "1"},
                )
                return
            srv.record_backend_success()
            infer_ms = round(max(0.0, (srv.config.mono_clock_fn() - t0) * 1000.0), 3)

            prev_resp_seq = srv.peek_last_response_seq()
            next_resp_seq = srv.next_candidate_response_seq(infer_req.frame_seq)
            response_dict = {
                "source_id": srv.config.source_id,
                "session_id": srv.config.session_id,
                "seq": next_resp_seq,
                "capture_stamp_s": infer_req.capture_stamp_s,
                "model_id": srv.verified_pin.model_id,
                "model_sha256": srv.verified_pin.onnx_sha256,
                "server_infer_ms": infer_ms,
                "objects": list(raw_objects),
            }
            try:
                wire_bytes = serialize_infer_response(
                    response_dict,
                    expected_session_id=srv.config.session_id,
                    pinned_model_sha256=srv.verified_pin.onnx_sha256,
                    last_seq=prev_resp_seq,
                    max_server_infer_ms=srv.config.max_server_infer_ms,
                )
            except ResponseShieldError as exc:
                srv.stats.inc("shield_500")
                self._send_error_json(500, exc.code, include_server_token=True, body_was_read=True)
                return

            srv.commit_sequence(
                frame_seq=infer_req.frame_seq,
                response_seq=next_resp_seq,
                client_boot_id=client_boot_id,
            )
            srv.stats.inc("ok_200")
            self._send_raw_json(
                200,
                wire_bytes,
                include_server_token=True,
                close_conn=False,
                body_was_read=True,
            )
        finally:
            srv.inflight_sem.release()

    def do_PUT(self) -> None:  # noqa: N802
        self._send_error_json(405, "method_not_allowed")

    def do_DELETE(self) -> None:  # noqa: N802
        self._send_error_json(405, "method_not_allowed")


def create_edge_server(
    config: EdgeServerConfig,
    *,
    backend: InferenceBackend | None = None,
    limiter: BruteForceLimiter | None = None,
) -> EdgeVisionHTTPServer:
    """Validate bind/TLS safety, re-verify ONNX SHA-256 pin (Fail-Closed), and construct server."""
    clean_host = config.host.strip()
    if _is_wildcard_bind_host(clean_host):
        raise ValueError(f"wildcard bind host forbidden: {config.host!r}")
    if config.port in _FORBIDDEN_CONFLICT_PORTS or not (0 <= config.port <= 65535):
        raise ValueError(f"forbidden or out-of-range bind port: {config.port}")

    has_tls = config.tls_cert_path is not None or config.tls_key_path is not None
    if has_tls and (config.tls_cert_path is None or config.tls_key_path is None):
        raise ValueError("TLS requires both tls_cert_path and tls_key_path")
    if not _is_loopback_bind_host(clean_host) and not has_tls:
        raise ValueError(
            f"non-loopback bind host {clean_host!r} requires TLS (--tls-cert and --tls-key)"
        )

    # Mandatory startup ONNX SHA-256 re-verification against actual disk file (Fail-Closed)
    verified_pin = verify_onnx_sha256_pin(
        config.model_pin.onnx_path,
        config.model_pin.onnx_sha256,
        model_id=config.model_pin.model_id,
        engine_path=config.model_pin.engine_path,
        expected_engine_sha256=config.model_pin.engine_sha256,
    )

    auth_guard = EdgeAuthGuard(
        expected_bearer_token=config.bearer_token,
        expected_session_id=config.session_id,
        server_token=config.server_token,
        limiter=limiter,
    )
    active_backend = backend if backend is not None else NullInferenceBackend()
    server = EdgeVisionHTTPServer(
        config,
        verified_pin=verified_pin,
        auth_guard=auth_guard,
        backend=active_backend,
    )

    if has_tls:
        assert config.tls_cert_path is not None and config.tls_key_path is not None
        try:
            ssl_ctx = build_server_ssl_context(
                cert_path=config.tls_cert_path,
                key_path=config.tls_key_path,
                client_ca_path=config.tls_client_ca_path,
            )
            server.socket = ssl_ctx.wrap_socket(
                server.socket,
                server_side=True,
                do_handshake_on_connect=False,
            )
        except Exception:
            server.server_close()
            raise

    return server


def _read_secret_from_file_or_env(file_path: str | None, env_key: str, *, label: str) -> str:
    if file_path:
        p = Path(file_path)
        val = p.read_text(encoding="utf-8").strip()
        if not val:
            raise ValueError(f"{label} file is empty: {p}")
        return val
    env_val = os.environ.get(env_key, "").strip()
    if not env_val:
        raise ValueError(f"missing {label}: provide --{label.replace('_', '-')}-file or {env_key}")
    return env_val


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for saebyeok-edge.service (:8444)."""
    parser = argparse.ArgumentParser(description="Saebyeok Robot L3 /v1/infer vision contract server")
    parser.add_argument("--host", default=os.environ.get("SAEBYEOK_EDGE_HOST", DEFAULT_BIND_HOST))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SAEBYEOK_EDGE_PORT", str(DEFAULT_BIND_PORT))))
    parser.add_argument("--manifest", required=True, help="Path to ONNX model manifest JSON with SHA-256 pin")
    parser.add_argument("--session-id", default=os.environ.get("SAEBYEOK_EDGE_SESSION_ID", ""))
    parser.add_argument("--bearer-token-file", default=os.environ.get("SAEBYEOK_EDGE_BEARER_TOKEN_FILE"))
    parser.add_argument("--server-token-file", default=os.environ.get("SAEBYEOK_EDGE_SERVER_TOKEN_FILE"))
    parser.add_argument("--tls-cert", default=os.environ.get("SAEBYEOK_EDGE_TLS_CERT"))
    parser.add_argument("--tls-key", default=os.environ.get("SAEBYEOK_EDGE_TLS_KEY"))
    parser.add_argument("--tls-client-ca", default=os.environ.get("SAEBYEOK_EDGE_TLS_CLIENT_CA"))
    parser.add_argument(
        "--backend",
        choices=("null", "ort", "trt"),
        default=os.environ.get("SAEBYEOK_EDGE_BACKEND", "null"),
        help="Inference backend selection (default: null contract harness; /readyz is 503 unless --allow-null-ready)",
    )
    parser.add_argument(
        "--allow-null-ready",
        action="store_true",
        help="Explicitly allow /readyz HTTP 200 when running the null test backend",
    )
    parser.add_argument("--disable-stamp-ttl", action="store_true", help="Disable 300ms capture_stamp_s TTL check")
    args = parser.parse_args(argv)

    try:
        verified_pin = load_and_verify_manifest(args.manifest)
    except ModelPinError as exc:
        sys.stderr.write(f"FATAL [ModelPinError]: {exc}\n")
        return EXIT_PIN_MISMATCH

    try:
        if args.backend != "null":
            raise BackendUnavailableError(
                f"backend {args.backend!r} requires a configured vision pipeline module"
            )
        bearer_tok = _read_secret_from_file_or_env(
            args.bearer_token_file,
            "SAEBYEOK_EDGE_BEARER_TOKEN",
            label="bearer_token",
        )
        server_tok = _read_secret_from_file_or_env(
            args.server_token_file,
            "SAEBYEOK_EDGE_SERVER_TOKEN",
            label="server_token",
        )
        cfg = EdgeServerConfig(
            host=args.host,
            port=args.port,
            session_id=args.session_id,
            bearer_token=bearer_tok,
            server_token=server_tok,
            model_pin=verified_pin,
            enforce_stamp_ttl=not args.disable_stamp_ttl,
            allow_null_ready=bool(args.allow_null_ready),
            tls_cert_path=Path(args.tls_cert) if args.tls_cert else None,
            tls_key_path=Path(args.tls_key) if args.tls_key else None,
            tls_client_ca_path=Path(args.tls_client_ca) if args.tls_client_ca else None,
        )
        srv = create_edge_server(cfg)
    except ModelPinError as exc:
        sys.stderr.write(f"FATAL [ModelPinError]: {exc}\n")
        return EXIT_PIN_MISMATCH
    except (ValueError, BackendUnavailableError, OSError) as exc:
        sys.stderr.write(f"FATAL [StartupError]: {exc}\n")
        return EXIT_BIND_FORBIDDEN

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
