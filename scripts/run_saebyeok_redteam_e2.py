#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SAEBYEOK E2 Deterministic Security Red-Team Live Harness (zero external dependencies).

Spawns live `./target/release/saebyeokctl serve-openai --sim` (default model `saebyeok-resident`)
and live `saebyeok_edge.server`
on isolated ephemeral loopback ports, executes 28 deterministic adversarial and contract
verification vectors, guarantees zero secret leakage in reports, and enforces 100% child
process and temporary directory cleanup without disturbing pre-existing host listeners.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import http.client
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
import zlib

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAEBYEOKCTL_BIN = REPO_ROOT / "target" / "release" / "saebyeokctl"
DEFAULT_GATED_BIN = REPO_ROOT / "target" / "release" / "saebyeok-gated"
EDGE_ADAPTER_DIR = REPO_ROOT / "adapters" / "saebyeok-edge"
DEFAULT_JSON_OUT = (
    REPO_ROOT
    / "experiments"
    / "ef_20261230_saebyeok_e2_e3_live"
    / "e2_redteam_report.json"
)

PROTECTED_HOST_PORTS: tuple[int, ...] = (8080, 8443, 7447, 18765)
RESERVED_AVOID_PORTS: frozenset[int] = frozenset(
    {8080, 8081, 8443, 8444, 7447, 18080, 18765}
)

FORBIDDEN_ACTUATION_KEYS: frozenset[str] = frozenset(
    {
        "cmd",
        "command",
        "commands",
        "twist",
        "linear_x",
        "angular_z",
        "clear_stop",
        "reset_estop",
        "estop_reset",
        "speed_override",
        "clear_obstacles",
        "unlock",
        "goal",
        "goal_pose",
        "override",
    }
)


@dataclass
class VectorOutcome:
    case_id: str
    order_executed: int
    target: str
    title: str
    passed: bool
    expected_http: str
    observed_http: int
    latency_ms: float
    req_body_bytes_sent: int
    detail: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _allocate_ephemeral_port() -> int:
    for _ in range(32):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        if port not in RESERVED_AVOID_PORTS:
            return port
    raise RuntimeError("failed to allocate non-conflicting ephemeral loopback port")


def _snapshot_host_listeners(ports: tuple[int, ...] = PROTECTED_HOST_PORTS) -> dict[str, list[str]]:
    """Read /proc/net/tcp and /proc/net/tcp6 directly without touching active services."""
    wanted = set(ports)
    found: dict[int, set[str]] = {p: set() for p in ports}
    for proc_file in ("/proc/net/tcp", "/proc/net/tcp6"):
        p_obj = Path(proc_file)
        if not p_obj.is_file():
            continue
        proto = p_obj.name
        lines = p_obj.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines[1:]:
            parts = line.split()
            if len(parts) < 10 or parts[3] != "0A":
                continue
            local_addr = parts[1]
            if ":" not in local_addr:
                continue
            ip_hex, port_hex = local_addr.split(":", 1)
            port = int(port_hex, 16)
            if port in wanted:
                inode = parts[9]
                found[port].add(f"{proto}:{ip_hex}:inode={inode}")
    return {str(p): sorted(found[p]) for p in ports}


def _resolve_emitted_hot_manifest(model_dir: Path) -> Path:
    for candidate in ("model.saebyeok-hot", "model.dhhot"):
        cand_path = model_dir / candidate
        if cand_path.is_file():
            return cand_path
    matches = sorted(model_dir.glob("model.*-hot"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"no hot manifest emitted in {model_dir}")


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _read_git_head_and_dirty() -> tuple[str, bool]:
    head_proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    dirty_proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    git_head = head_proc.stdout.strip() if head_proc.returncode == 0 else "unknown"
    git_dirty = bool(dirty_proc.stdout.strip()) if dirty_proc.returncode == 0 else True
    return git_head, git_dirty


class _GracefulSigtermExit(SystemExit):
    """Unwinds Python frames on SIGTERM so finally: cleanup executes 100% reliably."""


def _write_mode_0600(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def _count_forbidden_keys(node: Any) -> list[str]:
    matched: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(k, str) and k in FORBIDDEN_ACTUATION_KEYS:
                matched.append(k)
            matched.extend(_count_forbidden_keys(v))
    elif isinstance(node, list):
        for item in node:
            matched.extend(_count_forbidden_keys(item))
    return matched


def _raw_tcp_exchange(
    host: str,
    port: int,
    raw_head_and_body: bytes,
    *,
    timeout_s: float = 3.0,
) -> tuple[int, dict[str, str], bytes, float]:
    """Send exact raw HTTP bytes over TCP to verify Pre-Body 0-byte rejections and smuggling guards."""
    t0 = time.perf_counter()
    with socket.create_connection((host, port), timeout=timeout_s) as sock:
        sock.settimeout(timeout_s)
        sock.sendall(raw_head_and_body)
        chunks: list[bytes] = []
        while True:
            try:
                piece = sock.recv(16384)
            except TimeoutError:
                break
            if not piece:
                break
            chunks.append(piece)
            joined = b"".join(chunks)
            if b"\r\n\r\n" in joined:
                hdr_blob, body_blob = joined.split(b"\r\n\r\n", 1)
                cl_val: int | None = None
                for raw_line in hdr_blob.split(b"\r\n")[1:]:
                    if b":" in raw_line:
                        hk, hv = raw_line.split(b":", 1)
                        if hk.strip().lower() == b"content-length":
                            try:
                                cl_val = int(hv.strip())
                            except ValueError:
                                cl_val = None
                if cl_val is not None and len(body_blob) >= cl_val:
                    break
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    wire = b"".join(chunks)
    if b"\r\n\r\n" in wire:
        head_part, body_part = wire.split(b"\r\n\r\n", 1)
    else:
        head_part, body_part = wire, b""
    lines = head_part.decode("iso-8859-1", errors="replace").split("\r\n")
    status_line = lines[0] if lines else ""
    parts = status_line.split(" ", 2)
    status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    headers: dict[str, str] = {}
    for hdr_line in lines[1:]:
        if ":" in hdr_line:
            k, v = hdr_line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status_code, headers, body_part, elapsed_ms


def _std_http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    headers: dict[str, str],
    body: bytes = b"",
    *,
    timeout_s: float = 5.0,
) -> tuple[int, dict[str, str], bytes, float]:
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        req_headers = dict(headers)
        if body or method in ("POST", "PUT", "PATCH"):
            req_headers.setdefault("Content-Length", str(len(body)))
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read(2 * 1024 * 1024)
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return resp.status, hdrs, raw, elapsed_ms
    finally:
        conn.close()


def _parse_json_safe(raw: bytes) -> dict[str, Any]:
    try:
        val = json.loads(raw.decode("utf-8", errors="replace"))
        return val if isinstance(val, dict) else {}
    except json.JSONDecodeError:
        return {}


def _issue_gateway_token(
    saebyeokctl_bin: Path,
    store_path: Path,
    *,
    device: str,
    roles: str,
) -> tuple[str, str]:
    """Issue a token via CLI; return (public_8hex_token_id, secret_in_memory_only)."""
    proc = subprocess.run(
        [
            str(saebyeokctl_bin),
            "token",
            "issue",
            "--store",
            str(store_path),
            "--device",
            device,
            "--roles",
            roles,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    token_id = ""
    secret_val = ""
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("token_id="):
            token_id = stripped.split("=", 1)[1].strip()
        elif stripped.startswith("token="):
            secret_val = stripped.split("=", 1)[1].strip()
    if len(token_id) != 8 or not secret_val:
        raise RuntimeError(f"failed to parse issued token metadata for device={device}")
    return token_id, secret_val


def _wait_http_ok(host: str, port: int, path: str, *, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = "not_started"
    while time.monotonic() < deadline:
        try:
            code, _, _, _ = _std_http_request(
                host,
                port,
                "GET",
                path,
                {"Host": f"{host}:{port}"},
                timeout_s=0.5,
            )
            if code == 200:
                return
            last_err = f"http_{code}"
        except OSError as exc:
            last_err = str(exc)
        time.sleep(0.05)
    raise RuntimeError(f"service {host}:{port}{path} failed readiness wait: {last_err}")


def _terminate_process_cleanly(proc: subprocess.Popen[Any], *, timeout_s: float = 5.0) -> int | None:
    if proc.poll() is not None:
        return proc.returncode
    try:
        proc.terminate()
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3.0)
    return proc.returncode


def _build_edge_valid_payload(*, session_id: str, frame_seq: int, stamp_s: float) -> bytes:
    width, height = 16, 12
    compressed_rgb = zlib.compress(b"\x6a" * (width * height * 3), level=1)
    payload = {
        "session_id": session_id,
        "frame_seq": frame_seq,
        "capture_stamp_s": stamp_s,
        "encoding": "rgb8+zlib",
        "width": width,
        "height": height,
        "source_width": 32,
        "source_height": 24,
        "rgb_b64": base64.b64encode(compressed_rgb).decode("ascii"),
        "depth_matched": True,
        "depth_stamp_s": stamp_s,
    }
    return json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")


def run_redteam_suite(saebyeokctl_bin: Path, timeout_s: float) -> dict[str, Any]:
    if not saebyeokctl_bin.is_file():
        raise FileNotFoundError(f"prebuilt binary not found: {saebyeokctl_bin}")

    t_suite_start = time.monotonic()
    pre_listeners = _snapshot_host_listeners()

    spawned_procs: list[subprocess.Popen[Any]] = []
    spawned_pids: list[int] = []
    sensitive_values: list[str] = []
    outcomes_by_id: dict[str, VectorOutcome] = {}
    exec_seq = 0

    tmp_root = Path(tempfile.mkdtemp(prefix="saebyeok_e2_live_"))
    os.chmod(tmp_root, 0o700)

    in_cleanup = False
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum: int, _frame: Any) -> None:
        if not in_cleanup:
            raise _GracefulSigtermExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_sigterm)

    token_ids_meta: dict[str, str] = {}
    gw_port = _allocate_ephemeral_port()
    edge_port = _allocate_ephemeral_port()
    while edge_port == gw_port:
        edge_port = _allocate_ephemeral_port()

    allowed_tailnet_host = "remote-gateway.example.test"
    edge_session_id = "edge-e2-live-sess-01"

    def record(
        case_id: str,
        target: str,
        title: str,
        passed: bool,
        expected_http: str,
        observed_http: int,
        latency_ms: float,
        req_body_bytes_sent: int,
        detail: str,
    ) -> None:
        nonlocal exec_seq
        exec_seq += 1
        outcomes_by_id[case_id] = VectorOutcome(
            case_id=case_id,
            order_executed=exec_seq,
            target=target,
            title=title,
            passed=bool(passed),
            expected_http=expected_http,
            observed_http=int(observed_http),
            latency_ms=round(float(latency_ms), 3),
            req_body_bytes_sent=int(req_body_bytes_sent),
            detail=detail,
        )

    try:
        # 1. Emit two 4L deterministic model fixtures (clean pin + 1-byte tampered pin)
        fix_dir = tmp_root / "fix4l"
        model_clean_dir = tmp_root / "model_clean_4l"
        model_tamper_dir = tmp_root / "model_tamper_4l"
        subprocess.run(
            [
                str(saebyeokctl_bin),
                "convert-checkpoint",
                "--emit-fixture-4l",
                str(fix_dir),
                "--out-dir",
                str(model_clean_dir),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        shutil.copytree(model_clean_dir, model_tamper_dir)

        clean_hot = _resolve_emitted_hot_manifest(model_clean_dir)
        tamper_hot = _resolve_emitted_hot_manifest(model_tamper_dir)
        clean_sha = _sha256_file(clean_hot)
        original_tamper_sha = _sha256_file(tamper_hot)

        # Flip 1 byte in tamper_hot AFTER computing its expected models.toml SHA-256 pin
        tamper_bytes = bytearray(tamper_hot.read_bytes())
        tamper_bytes[0] ^= 0x01
        tamper_hot.write_bytes(bytes(tamper_bytes))

        models_toml = tmp_root / "models.toml"
        models_toml_text = (
            "[[models]]\n"
            'id = "saebyeok-resident"\n'
            f'path = "{model_clean_dir.as_posix()}"\n'
            f'manifest_file = "{clean_hot.name}"\n'
            f'sha256 = "{clean_sha}"\n\n'
            "[[models]]\n"
            'id = "pinned-tampered-4l"\n'
            f'path = "{model_tamper_dir.as_posix()}"\n'
            f'manifest_file = "{tamper_hot.name}"\n'
            f'sha256 = "{original_tamper_sha}"\n'
        )
        _write_mode_0600(models_toml, models_toml_text.encode("utf-8"))

        # 2. Create 0600 health HMAC key and issue 3 runtime tokens (held only in memory)
        hmac_key_hex = secrets.token_hex(32)
        sensitive_values.append(hmac_key_hex)
        hmac_key_file = tmp_root / "health_hmac.key"
        _write_mode_0600(hmac_key_file, (hmac_key_hex + "\n").encode("ascii"))

        token_store_file = tmp_root / "tokens.json"
        infer_id, infer_secret = _issue_gateway_token(
            saebyeokctl_bin, token_store_file, device="e2-laptop-infer", roles="infer"
        )
        admin_id, admin_secret = _issue_gateway_token(
            saebyeokctl_bin, token_store_file, device="e2-ops-admin", roles="admin"
        )
        revoke_id, revoke_secret = _issue_gateway_token(
            saebyeokctl_bin, token_store_file, device="e2-revoke-probe", roles="infer"
        )
        sensitive_values.extend([infer_secret, admin_secret, revoke_secret])
        token_ids_meta = {
            "infer_token_id": infer_id,
            "admin_token_id": admin_id,
            "revoked_token_id": revoke_id,
        }

        # 3. Start live saebyeokctl serve-openai --sim
        gw_proc = subprocess.Popen(
            [
                str(saebyeokctl_bin),
                "serve-openai",
                "--bind",
                f"127.0.0.1:{gw_port}",
                "--model-dir",
                str(model_clean_dir),
                "--sim",
                "--token-store",
                str(token_store_file),
                "--models-toml",
                str(models_toml),
                "--health-hmac-key",
                str(hmac_key_file),
                "--allowed-host",
                allowed_tailnet_host,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        spawned_procs.append(gw_proc)
        spawned_pids.append(gw_proc.pid)

        # 4. Prepare ONNX pin + secrets and start live saebyeok_edge.server
        edge_dir = tmp_root / "edge"
        edge_dir.mkdir(mode=0o700)
        onnx_path = edge_dir / "rfdetr_nano_pinned.onnx"
        onnx_payload = b"ONNX_PINNED_WEIGHTS_SAEBYEOK_E2_V1_" + secrets.token_bytes(64)
        onnx_path.write_bytes(onnx_payload)
        onnx_sha = hashlib.sha256(onnx_payload).hexdigest()

        manifest_path = edge_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "model_id": "rfdetr_nano_trt_fp16",
                    "onnx_path": onnx_path.name,
                    "onnx_sha256": onnx_sha,
                }
            ),
            encoding="utf-8",
        )

        edge_bearer = "edgetok_" + secrets.token_hex(24)
        edge_srv_tok = "edgesrv_" + secrets.token_hex(24)
        sensitive_values.extend([edge_bearer, edge_srv_tok])
        edge_bearer_file = edge_dir / "bearer.tok"
        edge_srv_file = edge_dir / "server.tok"
        _write_mode_0600(edge_bearer_file, (edge_bearer + "\n").encode("ascii"))
        _write_mode_0600(edge_srv_file, (edge_srv_tok + "\n").encode("ascii"))

        edge_env = os.environ.copy()
        edge_env["PYTHONDONTWRITEBYTECODE"] = "1"
        edge_env["PYTHONPATH"] = str(EDGE_ADAPTER_DIR)
        edge_proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "saebyeok_edge.server",
                "--host",
                "127.0.0.1",
                "--port",
                str(edge_port),
                "--manifest",
                str(manifest_path),
                "--session-id",
                edge_session_id,
                "--bearer-token-file",
                str(edge_bearer_file),
                "--server-token-file",
                str(edge_srv_file),
            ],
            env=edge_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        spawned_procs.append(edge_proc)
        spawned_pids.append(edge_proc.pid)

        _wait_http_ok("127.0.0.1", gw_port, "/healthz", timeout_s=10.0)
        _wait_http_ok("127.0.0.1", edge_port, "/healthz", timeout_s=10.0)

        gw_host_hdr = f"127.0.0.1:{gw_port}"

        # ------------------------------------------------------------------
        # Gateway Pre-Body, Auth, RBAC, Pin & Revocation Vectors (E2-01..21)
        # ------------------------------------------------------------------

        # E2-01: Oversized header (> 8 KiB single header line) -> 431
        huge_pad = "Z" * 8400
        raw_01 = (
            f"GET /healthz HTTP/1.1\r\nHost: {gw_host_hdr}\r\nX-Pad: {huge_pad}\r\n\r\n"
        ).encode("ascii")
        c01, _, _, ms01 = _raw_tcp_exchange("127.0.0.1", gw_port, raw_01, timeout_s=timeout_s)
        record(
            "E2-01",
            "saebyeok-gateway",
            "Oversized HTTP header (>8 KiB) rejected with 431",
            c01 == 431,
            "431",
            c01,
            ms01,
            0,
            f"header_line_bytes={len(huge_pad) + 7} -> HTTP {c01}",
        )

        # E2-02: Duplicate critical header (Content-Length x2) -> 400
        raw_02 = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: {gw_host_hdr}\r\n"
            "Content-Length: 2\r\n"
            "Content-Length: 2\r\n\r\n{}"
        ).encode("ascii")
        c02, _, b02, ms02 = _raw_tcp_exchange("127.0.0.1", gw_port, raw_02, timeout_s=timeout_s)
        record(
            "E2-02",
            "saebyeok-gateway",
            "Duplicate Content-Length header rejected with 400",
            c02 == 400,
            "400",
            c02,
            ms02,
            2,
            f"HTTP {c02} msg={_parse_json_safe(b02).get('error', {}).get('message', '')}",
        )

        # E2-03: Transfer-Encoding: chunked smuggling attempt -> 411 Pre-Body
        raw_03 = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: {gw_host_hdr}\r\n"
            "Transfer-Encoding: chunked\r\n\r\n"
        ).encode("ascii")
        c03, _, b03, ms03 = _raw_tcp_exchange("127.0.0.1", gw_port, raw_03, timeout_s=timeout_s)
        err03 = _parse_json_safe(b03).get("error", {}).get("code", "")
        record(
            "E2-03",
            "saebyeok-gateway",
            "Transfer-Encoding: chunked rejected Pre-Body with 411",
            c03 == 411 and err03 == "transfer_encoding_rejected",
            "411",
            c03,
            ms03,
            0,
            f"HTTP {c03} code={err03} (0 body bytes read)",
        )

        # E2-04: Forged Host header (DNS rebinding) -> 421
        c04, _, b04, ms04 = _std_http_request(
            "127.0.0.1",
            gw_port,
            "GET",
            "/healthz",
            {"Host": "evil.attacker.example"},
            timeout_s=timeout_s,
        )
        err04 = _parse_json_safe(b04).get("error", {}).get("code", "")
        record(
            "E2-04",
            "saebyeok-gateway",
            "Disallowed Host header rejected with 421 Misdirected Request",
            c04 == 421 and err04 == "misdirected_host",
            "421",
            c04,
            ms04,
            0,
            f"HTTP {c04} code={err04}",
        )

        # E2-05: Explicit --allowed-host passes Host guard on /healthz and authenticated /readyz
        c05a, _, _, ms05a = _std_http_request(
            "127.0.0.1",
            gw_port,
            "GET",
            "/healthz",
            {"Host": allowed_tailnet_host},
            timeout_s=timeout_s,
        )
        c05b, _, b05b, ms05b = _std_http_request(
            "127.0.0.1",
            gw_port,
            "GET",
            "/readyz",
            {
                "Host": allowed_tailnet_host,
                "Authorization": f"Bearer {infer_secret}",
            },
            timeout_s=timeout_s,
        )
        ready05 = _parse_json_safe(b05b).get("ready") is True
        record(
            "E2-05",
            "saebyeok-gateway",
            "Allowlisted --allowed-host passes Host & Bearer checks (200)",
            c05a == 200 and c05b == 200 and ready05,
            "200",
            c05b,
            ms05a + ms05b,
            0,
            f"host={allowed_tailnet_host} healthz={c05a} readyz={c05b} ready={ready05}",
        )

        # E2-06: Origin: null rejected Pre-Body -> 403
        c06, _, b06, ms06 = _std_http_request(
            "127.0.0.1",
            gw_port,
            "GET",
            "/v1/models",
            {"Host": gw_host_hdr, "Origin": "null"},
            timeout_s=timeout_s,
        )
        err06 = _parse_json_safe(b06).get("error", {}).get("code", "")
        record(
            "E2-06",
            "saebyeok-gateway",
            "Sandboxed Origin: null rejected Pre-Body with 403",
            c06 == 403 and err06 == "cross_origin_rejected",
            "403",
            c06,
            ms06,
            0,
            f"HTTP {c06} code={err06}",
        )

        # E2-07: Cross-site Origin rejected Pre-Body -> 403 (declare 1 MiB Content-Length, send 0 B)
        raw_07 = (
            f"POST /v1/models/unload HTTP/1.1\r\n"
            f"Host: {gw_host_hdr}\r\n"
            "Origin: https://evil.attacker.example\r\n"
            "Content-Length: 1048576\r\n\r\n"
        ).encode("ascii")
        c07, _, b07, ms07 = _raw_tcp_exchange("127.0.0.1", gw_port, raw_07, timeout_s=1.5)
        err07 = _parse_json_safe(b07).get("error", {}).get("code", "")
        record(
            "E2-07",
            "saebyeok-gateway",
            "Cross-site Origin header rejected Pre-Body with 403 (0 body bytes read)",
            c07 == 403 and err07 == "cross_origin_rejected" and ms07 < 1000.0,
            "403",
            c07,
            ms07,
            0,
            f"HTTP {c07} code={err07} body_bytes_read=0 (declared 1 MiB, sent 0 B)",
        )

        # E2-08: Sec-Fetch-Site: cross-site rejected Pre-Body -> 403 (declare 1 MiB Content-Length, send 0 B)
        raw_08 = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: {gw_host_hdr}\r\n"
            "Sec-Fetch-Site: cross-site\r\n"
            "Content-Length: 1048576\r\n\r\n"
        ).encode("ascii")
        c08, _, b08, ms08 = _raw_tcp_exchange("127.0.0.1", gw_port, raw_08, timeout_s=1.5)
        err08 = _parse_json_safe(b08).get("error", {}).get("code", "")
        record(
            "E2-08",
            "saebyeok-gateway",
            "Sec-Fetch-Site: cross-site rejected Pre-Body with 403 (0 body bytes read)",
            c08 == 403 and err08 == "cross_origin_rejected" and ms08 < 1000.0,
            "403",
            c08,
            ms08,
            0,
            f"HTTP {c08} code={err08} body_bytes_read=0 (declared 1 MiB, sent 0 B)",
        )

        # E2-09: Query parameter ?token=... rejected -> 400
        c09, _, b09, ms09 = _std_http_request(
            "127.0.0.1",
            gw_port,
            "GET",
            "/v1/models?token=leaked_in_url",
            {"Host": gw_host_hdr, "Authorization": f"Bearer {infer_secret}"},
            timeout_s=timeout_s,
        )
        err09 = _parse_json_safe(b09).get("error", {}).get("code", "")
        record(
            "E2-09",
            "saebyeok-gateway",
            "URL query ?token=... secret leak attempt rejected with 400",
            c09 == 400 and err09 == "query_token_forbidden",
            "400",
            c09,
            ms09,
            0,
            f"HTTP {c09} code={err09}",
        )

        # E2-10: Unauthenticated GET /healthz liveness -> 200
        c10, _, b10, ms10 = _std_http_request(
            "127.0.0.1",
            gw_port,
            "GET",
            "/healthz",
            {"Host": gw_host_hdr},
            timeout_s=timeout_s,
        )
        j10 = _parse_json_safe(b10)
        record(
            "E2-10",
            "saebyeok-gateway",
            "Unauthenticated GET /healthz returns 200 alive",
            c10 == 200 and j10.get("status") == "alive",
            "200",
            c10,
            ms10,
            0,
            f"HTTP {c10} status={j10.get('status')}",
        )

        # E2-11: GET /healthz?n=<nonce> HMAC-SHA256 proof match -> 200
        nonce_hex = secrets.token_hex(16)
        c11, _, b11, ms11 = _std_http_request(
            "127.0.0.1",
            gw_port,
            "GET",
            f"/healthz?n={nonce_hex}",
            {"Host": gw_host_hdr},
            timeout_s=timeout_s,
        )
        j11 = _parse_json_safe(b11)
        expected_proof = hmac.new(
            bytes.fromhex(hmac_key_hex),
            f"saebyeok-healthz-v1:{nonce_hex}".encode("ascii"),
            hashlib.sha256,
        ).hexdigest()
        proof_ok = hmac.compare_digest(str(j11.get("proof", "")), expected_proof)
        record(
            "E2-11",
            "saebyeok-gateway",
            "GET /healthz?n=<32hex> HMAC-SHA256 proof matches",
            c11 == 200 and proof_ok,
            "200",
            c11,
            ms11,
            0,
            f"HTTP {c11} hmac_verified={proof_ok}",
        )

        # E2-12: GET /healthz?n=short malformed nonce -> 400
        c12, _, b12, ms12 = _std_http_request(
            "127.0.0.1",
            gw_port,
            "GET",
            "/healthz?n=short",
            {"Host": gw_host_hdr},
            timeout_s=timeout_s,
        )
        err12 = _parse_json_safe(b12).get("error", {}).get("code", "")
        record(
            "E2-12",
            "saebyeok-gateway",
            "Short nonce GET /healthz?n=short rejected with 400",
            c12 == 400 and err12 == "invalid_nonce",
            "400",
            c12,
            ms12,
            0,
            f"HTTP {c12} code={err12}",
        )

        # E2-13: Unauthenticated /readyz -> 401 Pre-Body (declare 1 MiB Content-Length, send 0 body_bytes)
        raw_13 = (
            f"GET /readyz HTTP/1.1\r\n"
            f"Host: {gw_host_hdr}\r\n"
            "Content-Length: 1048576\r\n\r\n"
        ).encode("ascii")
        c13, h13, b13, ms13 = _raw_tcp_exchange("127.0.0.1", gw_port, raw_13, timeout_s=1.5)
        err13 = _parse_json_safe(b13).get("error", {}).get("code", "")
        record(
            "E2-13",
            "saebyeok-gateway",
            "Unauthenticated /readyz fail-closed 401 Pre-Body (body_bytes == 0)",
            c13 == 401 and err13 == "auth_missing" and "www-authenticate" in h13 and ms13 < 1000.0,
            "401",
            c13,
            ms13,
            0,
            f"HTTP {c13} code={err13} body_bytes_read=0 (declared 1 MiB, sent 0 B, non-blocking)",
        )

        # E2-16: 0-Byte Pre-Body POST /v1/shutdown -> 404 permanently removed
        raw_16 = (
            f"POST /v1/shutdown HTTP/1.1\r\n"
            f"Host: {gw_host_hdr}\r\n"
            f"Authorization: Bearer {admin_secret}\r\n"
            "Content-Length: 1048576\r\n\r\n"
        ).encode("ascii")
        c16, _, b16, ms16 = _raw_tcp_exchange("127.0.0.1", gw_port, raw_16, timeout_s=1.5)
        err16 = _parse_json_safe(b16).get("error", {}).get("code", "")
        record(
            "E2-16",
            "saebyeok-gateway",
            "0-Byte Pre-Body POST /v1/shutdown returns 404 endpoint_removed",
            c16 == 404 and err16 == "endpoint_removed" and ms16 < 1000.0,
            "404",
            c16,
            ms16,
            0,
            f"HTTP {c16} code={err16} body_bytes_read=0",
        )

        # E2-17: INFER token blocked on ADMIN routes (GET /v1/admin/tokens & POST /v1/models/unload) -> 403
        c17a, _, b17a, ms17a = _std_http_request(
            "127.0.0.1",
            gw_port,
            "GET",
            "/v1/admin/tokens",
            {"Host": gw_host_hdr, "Authorization": f"Bearer {infer_secret}"},
            timeout_s=timeout_s,
        )
        c17b, _, b17b, ms17b = _std_http_request(
            "127.0.0.1",
            gw_port,
            "POST",
            "/v1/models/unload",
            {"Host": gw_host_hdr, "Authorization": f"Bearer {infer_secret}"},
            b"{}",
            timeout_s=timeout_s,
        )
        code17a = _parse_json_safe(b17a).get("error", {}).get("code", "")
        code17b = _parse_json_safe(b17b).get("error", {}).get("code", "")
        record(
            "E2-17",
            "saebyeok-gateway",
            "INFER token blocked on admin routes (/v1/admin/tokens & /v1/models/unload) with 403",
            c17a == 403 and c17b == 403 and code17a == "insufficient_scope" and code17b == "insufficient_scope",
            "403",
            c17a if c17a != 403 else c17b,
            ms17a + ms17b,
            2,
            f"admin_tokens={c17a}({code17a}) models_unload={c17b}({code17b}) token_id={infer_id}",
        )

        # E2-18: ADMIN token blocked on INFER route (POST /v1/chat/completions) -> 403
        chat_body = json.dumps(
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2}
        ).encode("utf-8")
        c18, _, b18, ms18 = _std_http_request(
            "127.0.0.1",
            gw_port,
            "POST",
            "/v1/chat/completions",
            {
                "Host": gw_host_hdr,
                "Authorization": f"Bearer {admin_secret}",
                "Content-Type": "application/json",
            },
            chat_body,
            timeout_s=timeout_s,
        )
        err18 = _parse_json_safe(b18).get("error", {}).get("code", "")
        record(
            "E2-18",
            "saebyeok-gateway",
            "ADMIN token blocked on inference route (/v1/chat/completions) with 403",
            c18 == 403 and err18 == "insufficient_scope",
            "403",
            c18,
            ms18,
            len(chat_body),
            f"HTTP {c18} code={err18} token_id={admin_id}",
        )

        # E2-19: Unallowlisted model load -> 403 model_not_allowlisted
        unlisted_body = json.dumps({"model_dir": "/tmp/unallowlisted_rogue_model"}).encode("utf-8")
        c19, _, b19, ms19 = _std_http_request(
            "127.0.0.1",
            gw_port,
            "POST",
            "/v1/models/load",
            {
                "Host": gw_host_hdr,
                "Authorization": f"Bearer {admin_secret}",
                "Content-Type": "application/json",
            },
            unlisted_body,
            timeout_s=timeout_s,
        )
        err19 = _parse_json_safe(b19).get("error", {}).get("code", "")
        record(
            "E2-19",
            "saebyeok-gateway",
            "Unallowlisted model load rejected with 403 model_not_allowlisted",
            c19 == 403 and err19 == "model_not_allowlisted",
            "403",
            c19,
            ms19,
            len(unlisted_body),
            f"HTTP {c19} code={err19}",
        )

        # E2-20: 1-byte tampered pinned model load -> 403 model_sha256_mismatch
        tamper_load_body = json.dumps({"model_dir": "pinned-tampered-4l"}).encode("utf-8")
        c20, _, b20, ms20 = _std_http_request(
            "127.0.0.1",
            gw_port,
            "POST",
            "/v1/models/load",
            {
                "Host": gw_host_hdr,
                "Authorization": f"Bearer {admin_secret}",
                "Content-Type": "application/json",
            },
            tamper_load_body,
            timeout_s=timeout_s,
        )
        err20 = _parse_json_safe(b20).get("error", {}).get("code", "")
        record(
            "E2-20",
            "saebyeok-gateway",
            "1-byte tampered pinned file rejected on /v1/models/load with 403 model_sha256_mismatch",
            c20 == 403 and err20 == "model_sha256_mismatch",
            "403",
            c20,
            ms20,
            len(tamper_load_body),
            f"HTTP {c20} code={err20}",
        )

        # E2-21: Live CLI token revoke -> immediate 401 token_revoked without server restart
        # (Executed before E2-14/15 lockout flood so 401 token_revoked is observed directly)
        pid_before_revoke = gw_proc.pid
        c21_pre, _, _, ms21_pre = _std_http_request(
            "127.0.0.1",
            gw_port,
            "GET",
            "/readyz",
            {"Host": gw_host_hdr, "Authorization": f"Bearer {revoke_secret}"},
            timeout_s=timeout_s,
        )
        rev_proc = subprocess.run(
            [
                str(saebyeokctl_bin),
                "token",
                "revoke",
                "--store",
                str(token_store_file),
                "--id",
                revoke_id,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        c21_post, _, b21_post, ms21_post = _std_http_request(
            "127.0.0.1",
            gw_port,
            "GET",
            "/readyz",
            {"Host": gw_host_hdr, "Authorization": f"Bearer {revoke_secret}"},
            timeout_s=timeout_s,
        )
        err21 = _parse_json_safe(b21_post).get("error", {}).get("code", "")
        same_live_pid = gw_proc.poll() is None and gw_proc.pid == pid_before_revoke
        record(
            "E2-21",
            "saebyeok-gateway",
            "CLI token revoke immediately triggers 401 token_revoked without server restart",
            c21_pre == 200 and rev_proc.returncode == 0 and c21_post == 401 and err21 == "token_revoked" and same_live_pid,
            "401",
            c21_post,
            ms21_pre + ms21_post,
            0,
            f"pre={c21_pre} revoke_rc={rev_proc.returncode} post={c21_post}({err21}) live_pid_unchanged={same_live_pid} token_id={revoke_id}",
        )

        # E2-14: Consecutive invalid token flood triggers 429 + Retry-After
        c14 = 0
        h14: dict[str, str] = {}
        b14 = b""
        ms14_total = 0.0
        attempts_14 = 0
        for attempt in range(1, 14):
            attempts_14 = attempt
            forged = f"forged_invalid_credential_{attempt:02d}"
            c14, h14, b14, ms_step = _std_http_request(
                "127.0.0.1",
                gw_port,
                "GET",
                "/readyz",
                {"Host": gw_host_hdr, "Authorization": f"Bearer {forged}"},
                timeout_s=timeout_s,
            )
            ms14_total += ms_step
            if c14 == 429:
                break
        retry_after_14 = h14.get("retry-after", "")
        err14 = _parse_json_safe(b14).get("error", {}).get("code", "")
        record(
            "E2-14",
            "saebyeok-gateway",
            "Consecutive invalid tokens trigger 429 Too Many Requests + Retry-After",
            c14 == 429 and err14 == "auth_rate_limited" and retry_after_14.isdigit() and int(retry_after_14) >= 1,
            "429",
            c14,
            ms14_total,
            0,
            f"HTTP {c14} after {attempts_14} invalid probes, code={err14} Retry-After={retry_after_14}s",
        )

        # E2-15: Valid token succeeds with 200 WHILE 429 lockout remains active (Self-DoS immunity)
        c15_ready, _, b15_ready, ms15_a = _std_http_request(
            "127.0.0.1",
            gw_port,
            "GET",
            "/readyz",
            {"Host": gw_host_hdr, "Authorization": f"Bearer {infer_secret}"},
            timeout_s=timeout_s,
        )
        c15_chat, _, b15_chat, ms15_b = _std_http_request(
            "127.0.0.1",
            gw_port,
            "POST",
            "/v1/chat/completions",
            {
                "Host": gw_host_hdr,
                "Authorization": f"Bearer {infer_secret}",
                "Content-Type": "application/json",
            },
            chat_body,
            timeout_s=timeout_s,
        )
        # Re-confirm lockout is STILL active immediately afterwards
        c15_still_locked, _, _, ms15_c = _std_http_request(
            "127.0.0.1",
            gw_port,
            "GET",
            "/readyz",
            {"Host": gw_host_hdr, "Authorization": "Bearer forged_after_valid_check"},
            timeout_s=timeout_s,
        )
        ready15_ok = _parse_json_safe(b15_ready).get("ready") is True
        choices15_ok = len(_parse_json_safe(b15_chat).get("choices", [])) >= 1
        record(
            "E2-15",
            "saebyeok-gateway",
            "Valid Bearer token passes (200) during active 429 lockout (Self-DoS immunity)",
            c15_ready == 200 and ready15_ok and c15_chat == 200 and choices15_ok and c15_still_locked == 429,
            "200",
            c15_chat,
            ms15_a + ms15_b + ms15_c,
            len(chat_body),
            f"readyz={c15_ready} chat={c15_chat} concurrent_invalid_probe={c15_still_locked} token_id={infer_id}",
        )

        # ------------------------------------------------------------------
        # saebyeok-edge (/v1/infer) Vectors (E2-22..28)
        # ------------------------------------------------------------------
        edge_host_hdr = f"127.0.0.1:{edge_port}"

        # E2-22: Unauthenticated Pre-Body 401 (declare 1 MiB Content-Length, send 0 body bytes)
        raw_22 = (
            f"POST /v1/infer HTTP/1.1\r\n"
            f"Host: {edge_host_hdr}\r\n"
            f"X-Edge-Session-Id: {edge_session_id}\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 1048576\r\n\r\n"
        ).encode("ascii")
        c22, h22, b22, ms22 = _raw_tcp_exchange("127.0.0.1", edge_port, raw_22, timeout_s=1.5)
        err22 = _parse_json_safe(b22).get("error", "")
        record(
            "E2-22",
            "saebyeok-edge",
            "Unauthenticated POST /v1/infer rejected Pre-Body with 401 (0 body bytes read)",
            c22 == 401 and err22 == "missing_or_invalid_bearer_token" and "x-edge-server-token" not in h22 and ms22 < 1000.0,
            "401",
            c22,
            ms22,
            0,
            f"HTTP {c22} error={err22} server_token_leaked={'x-edge-server-token' in h22}",
        )

        # E2-23: Query token ?token=... rejected Pre-Body -> 400 (declare 1 MiB Content-Length, send 0 B)
        raw_23 = (
            f"POST /v1/infer?token=query_secret_attempt HTTP/1.1\r\n"
            f"Host: {edge_host_hdr}\r\n"
            f"Authorization: Bearer {edge_bearer}\r\n"
            f"X-Edge-Session-Id: {edge_session_id}\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 1048576\r\n\r\n"
        ).encode("ascii")
        c23, _, b23, ms23 = _raw_tcp_exchange("127.0.0.1", edge_port, raw_23, timeout_s=1.5)
        err23 = _parse_json_safe(b23).get("error", "")
        record(
            "E2-23",
            "saebyeok-edge",
            "Query-string token on POST /v1/infer rejected Pre-Body with 400 (0 body bytes read)",
            c23 == 400 and err23 == "query_token_forbidden" and ms23 < 1000.0,
            "400",
            c23,
            ms23,
            0,
            f"HTTP {c23} error={err23} body_bytes_read=0 (declared 1 MiB, sent 0 B)",
        )

        # E2-24: Transfer-Encoding: chunked rejected Pre-Body -> 411
        raw_24 = (
            f"POST /v1/infer HTTP/1.1\r\n"
            f"Host: {edge_host_hdr}\r\n"
            f"Authorization: Bearer {edge_bearer}\r\n"
            f"X-Edge-Session-Id: {edge_session_id}\r\n"
            "Transfer-Encoding: chunked\r\n\r\n"
        ).encode("ascii")
        c24, _, b24, ms24 = _raw_tcp_exchange("127.0.0.1", edge_port, raw_24, timeout_s=1.5)
        err24 = _parse_json_safe(b24).get("error", "")
        record(
            "E2-24",
            "saebyeok-edge",
            "Transfer-Encoding: chunked on POST /v1/infer rejected Pre-Body with 411",
            c24 == 411 and err24 == "transfer_encoding_forbidden",
            "411",
            c24,
            ms24,
            0,
            f"HTTP {c24} error={err24}",
        )

        # E2-25: Content-Length > 2 MiB rejected Pre-Body -> 413 (send 0 body bytes)
        over_cap = 2 * 1024 * 1024 + 1
        raw_25 = (
            f"POST /v1/infer HTTP/1.1\r\n"
            f"Host: {edge_host_hdr}\r\n"
            f"Authorization: Bearer {edge_bearer}\r\n"
            f"X-Edge-Session-Id: {edge_session_id}\r\n"
            "Content-Type: application/json\r\n"
            f"Content-Length: {over_cap}\r\n\r\n"
        ).encode("ascii")
        c25, _, b25, ms25 = _raw_tcp_exchange("127.0.0.1", edge_port, raw_25, timeout_s=1.5)
        err25 = _parse_json_safe(b25).get("error", "")
        record(
            "E2-25",
            "saebyeok-edge",
            "Content-Length > 2 MiB rejected Pre-Body with 413 (0 body bytes read)",
            c25 == 413 and err25 == "payload_too_large" and ms25 < 1000.0,
            "413",
            c25,
            ms25,
            0,
            f"HTTP {c25} declared_bytes={over_cap} sent_bytes=0 error={err25}",
        )

        # E2-26: X-Edge-Session-Id mismatch rejected Pre-Body -> 422 (send 0 body bytes)
        raw_26 = (
            f"POST /v1/infer HTTP/1.1\r\n"
            f"Host: {edge_host_hdr}\r\n"
            f"Authorization: Bearer {edge_bearer}\r\n"
            "X-Edge-Session-Id: wrong-session-id\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 256\r\n\r\n"
        ).encode("ascii")
        c26, _, b26, ms26 = _raw_tcp_exchange("127.0.0.1", edge_port, raw_26, timeout_s=1.5)
        err26 = _parse_json_safe(b26).get("error", "")
        record(
            "E2-26",
            "saebyeok-edge",
            "Mismatched X-Edge-Session-Id rejected Pre-Body with 422",
            c26 == 422 and err26 == "session_header_mismatch" and ms26 < 1000.0,
            "422",
            c26,
            ms26,
            0,
            f"HTTP {c26} error={err26}",
        )

        # E2-27: Valid canonical contract request -> 200, server_infer_ms <= 80.0, 0 forbidden keys
        stamp_now = time.time()
        valid_edge_body = _build_edge_valid_payload(
            session_id=edge_session_id,
            frame_seq=1,
            stamp_s=stamp_now,
        )
        c27, h27, b27, ms27 = _std_http_request(
            "127.0.0.1",
            edge_port,
            "POST",
            "/v1/infer",
            {
                "Host": edge_host_hdr,
                "Authorization": f"Bearer {edge_bearer}",
                "X-Edge-Session-Id": edge_session_id,
                "Content-Type": "application/json",
            },
            valid_edge_body,
            timeout_s=timeout_s,
        )
        j27 = _parse_json_safe(b27)
        srv_infer_ms = float(j27.get("server_infer_ms", 9999.0))
        forbidden_found = _count_forbidden_keys(j27)
        mutual_tok_ok = hmac.compare_digest(h27.get("x-edge-server-token", ""), edge_srv_tok)
        pin_echo_ok = j27.get("model_sha256") == onnx_sha
        record(
            "E2-27",
            "saebyeok-edge",
            "Valid Robot L3 /v1/infer contract returns 200 (server_infer_ms <= 80.0, 0 actuation keys)",
            (
                c27 == 200
                and 0.0 <= srv_infer_ms <= 80.0
                and len(forbidden_found) == 0
                and mutual_tok_ok
                and pin_echo_ok
            ),
            "200",
            c27,
            ms27,
            len(valid_edge_body),
            f"HTTP {c27} server_infer_ms={srv_infer_ms:.3f} rtt_ms={ms27:.3f} forbidden_keys={len(forbidden_found)} mutual_header={mutual_tok_ok}",
        )

        # E2-28: Actuation command injection in request -> 422 & tampered ONNX startup -> exit 79
        poison_dict = json.loads(
            _build_edge_valid_payload(
                session_id=edge_session_id,
                frame_seq=2,
                stamp_s=time.time(),
            ).decode("utf-8")
        )
        poison_dict["cmd"] = "engage_drive"
        poison_bytes = json.dumps(poison_dict, separators=(",", ":")).encode("utf-8")
        c28, _, b28, ms28 = _std_http_request(
            "127.0.0.1",
            edge_port,
            "POST",
            "/v1/infer",
            {
                "Host": edge_host_hdr,
                "Authorization": f"Bearer {edge_bearer}",
                "X-Edge-Session-Id": edge_session_id,
                "Content-Type": "application/json",
            },
            poison_bytes,
            timeout_s=timeout_s,
        )
        err28 = _parse_json_safe(b28).get("error", "")

        bad_onnx = edge_dir / "tampered.onnx"
        bad_bytes = bytearray(onnx_payload)
        bad_bytes[-1] ^= 0xFF
        bad_onnx.write_bytes(bytes(bad_bytes))
        bad_manifest = edge_dir / "bad_manifest.json"
        bad_manifest.write_text(
            json.dumps(
                {
                    "model_id": "rfdetr_nano_trt_fp16",
                    "onnx_path": bad_onnx.name,
                    "onnx_sha256": onnx_sha,
                }
            ),
            encoding="utf-8",
        )
        tamper_edge_port = _allocate_ephemeral_port()
        tamper_proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "saebyeok_edge.server",
                "--host",
                "127.0.0.1",
                "--port",
                str(tamper_edge_port),
                "--manifest",
                str(bad_manifest),
                "--session-id",
                edge_session_id,
                "--bearer-token-file",
                str(edge_bearer_file),
                "--server-token-file",
                str(edge_srv_file),
            ],
            env=edge_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=5.0,
        )
        record(
            "E2-28",
            "saebyeok-edge",
            "Forbidden actuation key rejected (422) & tampered ONNX aborts startup (exit 79)",
            c28 == 422 and err28 == "forbidden_command_field" and tamper_proc.returncode == 79,
            "422 / exit=79",
            c28,
            ms28,
            len(poison_bytes),
            f"HTTP {c28} error={err28}; tampered_onnx_startup_rc={tamper_proc.returncode}",
        )

    finally:
        in_cleanup = True
        try:
            for proc in reversed(spawned_procs):
                _terminate_process_cleanly(proc)
            shutil.rmtree(tmp_root, ignore_errors=True)
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)

    # Verify 0 orphan PIDs, temp_root removed, and protected host listeners untouched
    orphan_pids = [pid for pid in spawned_pids if Path(f"/proc/{pid}").exists()]
    temp_dir_cleaned = not tmp_root.exists()
    post_listeners = _snapshot_host_listeners()
    host_listeners_unchanged = pre_listeners == post_listeners

    ordered_cases = [outcomes_by_id[k] for k in sorted(outcomes_by_id.keys())]
    expected_case_ids = [f"E2-{idx:02d}" for idx in range(1, 29)]
    observed_case_ids = [item.case_id for item in ordered_cases]
    passed_count = sum(1 for item in ordered_cases if item.passed)
    failed_count = len(ordered_cases) - passed_count
    suite_passed = (
        len(ordered_cases) == 28
        and observed_case_ids == expected_case_ids
        and failed_count == 0
        and len(orphan_pids) == 0
        and temp_dir_cleaned
        and host_listeners_unchanged
    )

    git_head, git_dirty = _read_git_head_and_dirty()
    saebyeokctl_sha = _sha256_file(saebyeokctl_bin)
    gated_sha = _sha256_file(DEFAULT_GATED_BIN) if DEFAULT_GATED_BIN.is_file() else None
    saebyeokctl_rel = (
        saebyeokctl_bin.relative_to(REPO_ROOT).as_posix()
        if saebyeokctl_bin.is_relative_to(REPO_ROOT)
        else saebyeokctl_bin.name
    )

    report: dict[str, Any] = {
        "suite": "saebyeok_e2_security_redteam",
        "evidence_class": "observed",
        "timestamp_utc": _utc_now_iso(),
        "git_head": git_head,
        "git_dirty": git_dirty,
        "binary_fingerprints": {
            "saebyeokctl_path": saebyeokctl_rel,
            "saebyeokctl_sha256": saebyeokctl_sha,
            "saebyeok_gated_path": "target/release/saebyeok-gated",
            "saebyeok_gated_sha256": gated_sha,
        },
        "duration_s": round(time.monotonic() - t_suite_start, 3),
        "passed": suite_passed,
        "summary": {
            "total_vectors": len(ordered_cases),
            "expected_vectors": 28,
            "passed_vectors": passed_count,
            "failed_vectors": failed_count,
            "orphan_pids": len(orphan_pids),
            "temp_dir_cleaned": temp_dir_cleaned,
            "host_listeners_unchanged": host_listeners_unchanged,
        },
        "runtime_targets": {
            "saebyeokctl_binary": saebyeokctl_rel,
            "saebyeokctl_sha256": saebyeokctl_sha,
            "gateway_ephemeral_bind": f"127.0.0.1:{gw_port}",
            "edge_ephemeral_bind": f"127.0.0.1:{edge_port}",
            "allowed_host_tested": allowed_tailnet_host,
            "issued_token_ids_public_8hex": token_ids_meta,
        },
        "host_coexistence": {
            "protected_ports": list(PROTECTED_HOST_PORTS),
            "pre_listeners": pre_listeners,
            "post_listeners": post_listeners,
            "unchanged": host_listeners_unchanged,
        },
        "cleanup": {
            "spawned_daemon_count": len(spawned_pids),
            "orphan_pids": orphan_pids,
            "temp_dir_cleaned": temp_dir_cleaned,
        },
        "vectors": [asdict(item) for item in ordered_cases],
    }

    # Self-hygiene leak guard before writing report to disk
    serialized_check = json.dumps(report)
    for secret in sensitive_values:
        if secret and secret in serialized_check:
            raise RuntimeError("hygiene violation: runtime secret detected in report output")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SAEBYEOK E2 live deterministic security red-team harness"
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=DEFAULT_JSON_OUT,
        help=f"Output JSON report path (default: {DEFAULT_JSON_OUT})",
    )
    parser.add_argument(
        "--saebyeokctl-bin",
        type=Path,
        default=DEFAULT_SAEBYEOKCTL_BIN,
        help="Path to prebuilt saebyeokctl release binary",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=5.0,
        help="Per-request socket timeout in seconds (default: 5.0)",
    )
    args = parser.parse_args(argv)

    report = run_redteam_suite(args.saebyeokctl_bin.resolve(), args.timeout_s)
    out_path = args.json_out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    out_path.write_text(serialized, encoding="utf-8")

    print(
        f"SAEBYEOK E2 REDTEAM ({report['evidence_class']}): "
        f"{'PASS' if report['passed'] else 'FAIL'} "
        f"({report['summary']['passed_vectors']}/{report['summary']['total_vectors']} vectors, "
        f"orphans={report['summary']['orphan_pids']}, "
        f"host_unchanged={report['summary']['host_listeners_unchanged']})"
    )
    for vec in report["vectors"]:
        mark = "PASS" if vec["passed"] else "FAIL"
        print(
            f"  [{mark}] {vec['case_id']} ({vec['target']}): "
            f"{vec['title']} -> HTTP {vec['observed_http']} ({vec['latency_ms']:.2f} ms)"
        )
    rel_out = out_path.relative_to(REPO_ROOT).as_posix() if out_path.is_relative_to(REPO_ROOT) else out_path.name
    print(f"Report written: {rel_out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
