# SPDX-License-Identifier: Apache-2.0
"""Unit and contract verification suite for saebyeok-edge (:8444 /v1/infer)."""
from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import sys
import threading
import time
from typing import Any
import zlib

import pytest

from saebyeok_edge.auth import verify_constant_time_token
from saebyeok_edge.protocol import (
    DEFAULT_MODEL_ID,
    DEFAULT_SOURCE_ID,
    FORBIDDEN_COMMAND_KEYS,
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    EdgeInferRequest,
    EdgeObject,
    ModelPinError,
    ResponseShieldError,
    VerifiedModelPin,
    load_and_verify_manifest,
    serialize_infer_response,
    validate_edge_wire_response,
    verify_onnx_sha256_pin,
)
from saebyeok_edge.server import (
    EXIT_PIN_MISMATCH,
    MAX_INFLIGHT,
    EdgeServerConfig,
    EdgeVisionHTTPServer,
    create_edge_server,
    main as edge_cli_main,
)

EXPECTED_FORBIDDEN_15 = frozenset(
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


def _runtime_secret(label: str) -> str:
    return f"test_{label}_{secrets.token_hex(16)}"


def _create_pinned_onnx(tmp_path: Path, payload: bytes = b"ONNX_DUMMY_WEIGHTS_V1") -> tuple[Path, Path, str]:
    onnx_file = tmp_path / "rfdetr_nano.onnx"
    onnx_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "model_id": DEFAULT_MODEL_ID,
                "onnx_path": onnx_file.name,
                "onnx_sha256": digest,
            }
        ),
        encoding="utf-8",
    )
    return onnx_file, manifest_file, digest


def _sample_object() -> EdgeObject:
    return EdgeObject(
        class_id="person",
        confidence=0.94,
        footprint=((1.1, 0.25), (1.5, 0.25), (1.5, -0.25), (1.1, -0.25)),
        track_id=12,
        vx=0.15,
        vy=-0.04,
        cov_xy=(0.01, 0.0, 0.0, 0.01),
        bbox_px=(100, 60, 80, 180),
    )


class _RunningServer:
    def __init__(
        self,
        server: EdgeVisionHTTPServer,
        *,
        bearer_token: str,
        server_token: str,
        session_id: str,
        model_sha256: str,
    ) -> None:
        self.server = server
        self.bearer_token = bearer_token
        self.server_token = server_token
        self.session_id = session_id
        self.model_sha256 = model_sha256
        self.host, self.port = server.server_address[:2]
        self._thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)

    def __enter__(self) -> _RunningServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2.0)


def _start_test_server(
    tmp_path: Path,
    *,
    backend: Any = None,
    clock_fn: Any = None,
    enforce_stamp_ttl: bool = True,
) -> _RunningServer:
    _, manifest_path, digest = _create_pinned_onnx(tmp_path)
    pin = load_and_verify_manifest(manifest_path)
    bearer_tok = _runtime_secret("client")
    srv_tok = _runtime_secret("server")
    session_id = "edge-sess-01"

    if backend is None:
        class _DefaultDetBackend:
            def infer(self, req: EdgeInferRequest) -> list[EdgeObject]:
                del req
                return [_sample_object()]

        backend = _DefaultDetBackend()

    cfg = EdgeServerConfig(
        host="127.0.0.1",
        port=0,
        session_id=session_id,
        bearer_token=bearer_tok,
        server_token=srv_tok,
        model_pin=pin,
        enforce_stamp_ttl=enforce_stamp_ttl,
        clock_fn=clock_fn or time.time,
    )
    srv = create_edge_server(cfg, backend=backend)
    return _RunningServer(
        srv,
        bearer_token=bearer_tok,
        server_token=srv_tok,
        session_id=session_id,
        model_sha256=digest,
    )


def _valid_request_dict(
    *,
    session_id: str = "edge-sess-01",
    frame_seq: int | None = 1,
    capture_stamp_s: float = 1000.0,
    encoding: str = "jpeg",
    width: int = 16,
    height: int = 12,
) -> dict[str, Any]:
    if encoding == "jpeg":
        raw_img = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
    elif encoding == "rgb8+zlib":
        raw_img = zlib.compress(b"\x7f" * (width * height * 3), level=1)
    elif encoding == "mono8+zlib":
        raw_img = zlib.compress(b"\x7f" * (width * height), level=1)
    else:
        raw_img = b"invalid"

    payload: dict[str, Any] = {
        "session_id": session_id,
        "capture_stamp_s": capture_stamp_s,
        "encoding": encoding,
        "width": width,
        "height": height,
        "source_width": width * 2,
        "source_height": height * 2,
        "rgb_b64": base64.b64encode(raw_img).decode("ascii"),
        "depth_matched": True,
        "depth_stamp_s": capture_stamp_s,
    }
    if frame_seq is not None:
        payload["frame_seq"] = frame_seq
    return payload


def _http_post(
    host: str,
    port: int,
    path: str,
    body: bytes,
    headers: dict[str, str],
    *,
    timeout: float = 2.0,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        try:
            conn.request("POST", path, body=body, headers=headers)
        except (BrokenPipeError, ConnectionResetError):
            # Pre-body rejection (e.g. 401/411/413) may close the socket while large body is still sending.
            pass
        resp = conn.getresponse()
        raw = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, raw
    finally:
        conn.close()


def test_1_roundtrip_all_edge_protocol_fields_and_aliases(tmp_path: Path) -> None:
    fixed_now = 1_700_000_100.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        auth_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }

        # Frame 0 (jpeg) -> response seq must be >= 1 (> last_seq=0), followed by seq alias and zlib encodings
        encodings = [("jpeg", "frame_seq", 0), ("rgb8+zlib", "frame_seq", 1), ("mono8+zlib", "seq", 2)]
        last_resp_seq = 0
        ext_proto_raw = os.environ.get("SAEBYEOK_EXT_EDGE_CLIENT_SRC", "").strip()
        ext_guard = None
        if ext_proto_raw:
            ext_proto_root = Path(ext_proto_raw)
            if (ext_proto_root / "edge_protocol.py").is_file():
                if str(ext_proto_root) not in sys.path:
                    sys.path.insert(0, str(ext_proto_root))
                from edge_protocol import EdgeResultGuard  # type: ignore[import-not-found]

                ext_guard = EdgeResultGuard(
                    session_id=env.session_id,
                    allowed_model_sha256=frozenset({env.model_sha256}),
                )

        for enc, seq_key, f_seq in encodings:
            stamp_s = fixed_now - 0.025
            req_dict = _valid_request_dict(
                session_id=env.session_id,
                frame_seq=None,
                capture_stamp_s=stamp_s,
                encoding=enc,
            )
            req_dict[seq_key] = f_seq
            raw_req = json.dumps(req_dict, separators=(",", ":"), allow_nan=False).encode("utf-8")

            status, hdrs, raw_resp = _http_post(env.host, env.port, "/v1/infer", raw_req, auth_headers)
            assert status == 200
            assert status not in {301, 302, 303, 307, 308}
            assert "location" not in hdrs
            assert verify_constant_time_token(hdrs.get("x-edge-server-token"), env.server_token)
            assert len(raw_resp) <= MAX_RESPONSE_BYTES

            parsed = validate_edge_wire_response(
                raw_resp,
                expected_session_id=env.session_id,
                allowed_model_sha256=frozenset({env.model_sha256}),
                last_seq=last_resp_seq,
                expected_capture_stamp_s=stamp_s,
            )
            assert parsed.source_id == DEFAULT_SOURCE_ID == "saebyeok-l3-4070s"
            assert parsed.session_id == env.session_id
            assert parsed.seq > last_resp_seq
            assert abs(parsed.capture_stamp_s - stamp_s) <= 0.001
            assert parsed.model_id == DEFAULT_MODEL_ID == "rfdetr_nano_trt_fp16"
            assert parsed.model_sha256 == env.model_sha256
            assert 0.0 <= parsed.server_infer_ms <= 80.0
            assert len(parsed.objects) == 1

            obj = parsed.objects[0]
            assert obj.class_id == "person"
            assert 0.0 <= obj.confidence <= 1.0
            assert 3 <= len(obj.footprint) <= 16
            for x, y in obj.footprint:
                assert -10.0 <= x <= 10.0 and -10.0 <= y <= 10.0
            assert obj.track_id == 12
            assert isinstance(obj.vx, float) and isinstance(obj.vy, float)
            assert len(obj.cov_xy) == 4
            assert obj.bbox_px == (100, 60, 80, 180)
            assert all(isinstance(v, int) and not isinstance(v, bool) for v in obj.bbox_px)

            if ext_guard is not None:
                val = ext_guard.validate_bytes(
                    raw_resp,
                    now_stamp_s=fixed_now,
                    expected_capture_stamp_s=stamp_s,
                )
                assert val.ok is True, f"external edge guard failed: {val.reason}"

            last_resp_seq = parsed.seq

        # Regressed frame_seq (<= 2) must be rejected with 422
        regressed = _valid_request_dict(session_id=env.session_id, frame_seq=2, capture_stamp_s=fixed_now - 0.01)
        st_reg, _, _ = _http_post(env.host, env.port, "/v1/infer", json.dumps(regressed).encode(), auth_headers)
        assert st_reg == 422

        # Stale capture_stamp_s (> 0.300s TTL) must be rejected with 422
        stale = _valid_request_dict(session_id=env.session_id, frame_seq=3, capture_stamp_s=fixed_now - 0.450)
        st_stale, _, _ = _http_post(env.host, env.port, "/v1/infer", json.dumps(stale).encode(), auth_headers)
        assert st_stale == 422

        # X-Edge-Session-Id header mismatch must return 422 without body read
        reads_before = env.server.stats.body_read_calls
        bad_sess_headers = dict(auth_headers, **{"X-Edge-Session-Id": "wrong-session"})
        valid_next = _valid_request_dict(session_id=env.session_id, frame_seq=4, capture_stamp_s=fixed_now)
        st_sess, _, _ = _http_post(env.host, env.port, "/v1/infer", json.dumps(valid_next).encode(), bad_sess_headers)
        assert st_sess == 422
        assert env.server.stats.body_read_calls == reads_before

        # Trailing slash must return 404 (0 redirects)
        st_slash, hdrs_slash, _ = _http_post(
            env.host, env.port, "/v1/infer/", json.dumps(valid_next).encode(), auth_headers
        )
        assert st_slash == 404
        assert "location" not in hdrs_slash


def test_2_unauthenticated_401_without_reading_body_and_bruteforce_429(tmp_path: Path) -> None:
    with _start_test_server(tmp_path) as env:
        assert env.server.stats.body_read_calls == 0
        assert env.server.stats.body_bytes_read == 0

        # Physical proof that rfile.read() is never called before auth:
        # Declare Content-Length: 1048576 (1 MiB) over raw TCP and send ZERO body bytes.
        # If the server attempted to read even 1 byte of body, this socket would block until timeout.
        with socket.create_connection((env.host, env.port), timeout=1.0) as sock:
            raw_headers = (
                "POST /v1/infer HTTP/1.1\r\n"
                f"Host: {env.host}:{env.port}\r\n"
                "Content-Type: application/json\r\n"
                f"X-Edge-Session-Id: {env.session_id}\r\n"
                "Content-Length: 1048576\r\n"
                "\r\n"
            ).encode("ascii")
            t0 = time.monotonic()
            sock.sendall(raw_headers)
            resp_chunk = sock.recv(4096)
            elapsed = time.monotonic() - t0

        assert elapsed < 0.5
        status_line = resp_chunk.split(b"\r\n", 1)[0]
        assert b"401" in status_line
        assert b"x-edge-server-token" not in resp_chunk.lower()
        assert env.server.stats.body_read_calls == 0
        assert env.server.stats.body_bytes_read == 0

        # Invalid bearer token via standard HTTP client -> 401 and still 0 body bytes read
        wrong_tok = _runtime_secret("wrong")
        bad_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {wrong_tok}",
            "X-Edge-Session-Id": env.session_id,
        }
        st, hdrs, _ = _http_post(env.host, env.port, "/v1/infer", b'{"test":1}', bad_headers)
        assert st == 401
        assert "x-edge-server-token" not in hdrs
        assert env.server.stats.body_read_calls == 0
        assert env.server.stats.body_bytes_read == 0

        # Query token (?key=...) forbidden -> 400 before reading body
        st_q, _, _ = _http_post(
            env.host,
            env.port,
            f"/v1/infer?key={env.bearer_token}",
            b"{}",
            {"Authorization": f"Bearer {env.bearer_token}", "X-Edge-Session-Id": env.session_id},
        )
        assert st_q == 400
        assert env.server.stats.body_read_calls == 0

        # Exhaust remaining brute-force attempts (10 total invalid auths) -> 429 Retry-After: 300
        for _ in range(9):
            _http_post(env.host, env.port, "/v1/infer", b"{}", bad_headers)
        st_429, hdrs_429, _ = _http_post(env.host, env.port, "/v1/infer", b"{}", bad_headers)
        assert st_429 == 429
        assert hdrs_429.get("retry-after") == "300"
        assert env.server.stats.body_read_calls == 0


def test_3_payload_over_2mib_rejected_with_413_and_zlib_bomb_blocked(tmp_path: Path) -> None:
    fixed_now = 1_700_000_200.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }

        # 1) Header declares 2 MiB + 1 byte with zero body bytes sent -> instant 413 without body read
        with socket.create_connection((env.host, env.port), timeout=1.0) as sock:
            req_hdr = (
                "POST /v1/infer HTTP/1.1\r\n"
                f"Host: {env.host}:{env.port}\r\n"
                f"Authorization: Bearer {env.bearer_token}\r\n"
                f"X-Edge-Session-Id: {env.session_id}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {MAX_REQUEST_BYTES + 1}\r\n"
                "\r\n"
            ).encode("ascii")
            sock.sendall(req_hdr)
            resp_raw = sock.recv(4096)
        assert b"413" in resp_raw.split(b"\r\n", 1)[0]
        assert env.server.stats.body_read_calls == 0

        # 2) Full HTTP client sending > 2 MiB payload -> 413
        oversized_body = b"A" * (MAX_REQUEST_BYTES + 128)
        st_big, _, _ = _http_post(env.host, env.port, "/v1/infer", oversized_body, headers)
        assert st_big == 413
        assert env.server.stats.body_read_calls == 0

        # 3) Transfer-Encoding: chunked rejected with 411 before body read
        with socket.create_connection((env.host, env.port), timeout=1.0) as sock:
            te_req = (
                "POST /v1/infer HTTP/1.1\r\n"
                f"Host: {env.host}:{env.port}\r\n"
                f"Authorization: Bearer {env.bearer_token}\r\n"
                f"X-Edge-Session-Id: {env.session_id}\r\n"
                "Transfer-Encoding: chunked\r\n"
                "\r\n"
            ).encode("ascii")
            sock.sendall(te_req)
            te_resp = sock.recv(4096)
        assert b"411" in te_resp.split(b"\r\n", 1)[0]
        assert env.server.stats.body_read_calls == 0

        # 4) Compressed < 2 MiB body that expands > 16 MiB via rgb8+zlib -> 413 bomb shield
        bomb_zlib = zlib.compress(b"\x00" * (17 * 1024 * 1024), level=9)
        assert len(bomb_zlib) < 100_000
        bomb_req = _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        bomb_req["encoding"] = "rgb8+zlib"
        bomb_req["rgb_b64"] = base64.b64encode(bomb_zlib).decode("ascii")
        st_bomb, _, _ = _http_post(env.host, env.port, "/v1/infer", json.dumps(bomb_req).encode(), headers)
        assert st_bomb == 413


def test_4_max_inflight_1_rejects_concurrent_requests_with_503_retry_after_0(tmp_path: Path) -> None:
    assert MAX_INFLIGHT == 1
    fixed_now = 1_700_000_300.0
    entered = threading.Event()
    release = threading.Event()

    class _BlockingBackend:
        def infer(self, req: EdgeInferRequest) -> list[EdgeObject]:
            if req.frame_seq == 1:
                entered.set()
                release.wait(timeout=2.0)
            return [_sample_object()]

    with _start_test_server(tmp_path, backend=_BlockingBackend(), clock_fn=lambda: fixed_now) as env:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }
        req1 = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        req2 = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=2, capture_stamp_s=fixed_now)
        ).encode("utf-8")

        first_outcome: list[tuple[int, dict[str, str], bytes]] = []

        def _run_first() -> None:
            first_outcome.append(_http_post(env.host, env.port, "/v1/infer", req1, headers, timeout=3.0))

        t1 = threading.Thread(target=_run_first, daemon=True)
        t1.start()
        assert entered.wait(timeout=1.5), "First request did not enter inference backend"

        # While request 1 is in flight, concurrent requests must return 503 + Retry-After: 0 immediately
        t_start = time.monotonic()
        st2, hdrs2, _ = _http_post(env.host, env.port, "/v1/infer", req2, headers, timeout=1.0)
        reject_ms = (time.monotonic() - t_start) * 1000.0
        assert st2 == 503
        assert hdrs2.get("retry-after") == "0"
        assert reject_ms < 150.0

        # Release request 1 -> completes with 200, semaphore is freed, subsequent request 3 succeeds with 200
        release.set()
        t1.join(timeout=2.0)
        assert len(first_outcome) == 1
        assert first_outcome[0][0] == 200

        req3 = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=3, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st3, _, _ = _http_post(env.host, env.port, "/v1/infer", req3, headers)
        assert st3 == 200


@pytest.mark.parametrize("forbidden_key", sorted(EXPECTED_FORBIDDEN_15))
def test_5_all_15_forbidden_command_keys_and_nan_blocked(tmp_path: Path, forbidden_key: str) -> None:
    assert FORBIDDEN_COMMAND_KEYS == EXPECTED_FORBIDDEN_15
    assert len(FORBIDDEN_COMMAND_KEYS) == 15

    fixed_now = 1_700_000_400.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }

        # Top-level forbidden command key in request -> 422
        bad_req = _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        bad_req[forbidden_key] = 0.5
        st_top, _, _ = _http_post(env.host, env.port, "/v1/infer", json.dumps(bad_req).encode(), headers)
        assert st_top == 422

        # Outbound response shield must also block forbidden key injection with ResponseShieldError
        poisoned_resp = {
            "source_id": DEFAULT_SOURCE_ID,
            "session_id": env.session_id,
            "seq": 1,
            "capture_stamp_s": fixed_now,
            "model_id": DEFAULT_MODEL_ID,
            "model_sha256": env.model_sha256,
            "server_infer_ms": 4.2,
            "objects": [
                {
                    "class_id": "person",
                    "confidence": 0.9,
                    "footprint": [[1.0, 0.0], [1.2, 0.2], [1.0, 0.2]],
                    "track_id": 1,
                    "vx": 0.0,
                    "vy": 0.0,
                    "cov_xy": [0.0, 0.0, 0.0, 0.0],
                    "bbox_px": [10, 10, 20, 20],
                    forbidden_key: True,
                }
            ],
        }
        with pytest.raises(ResponseShieldError):
            serialize_infer_response(
                poisoned_resp,
                expected_session_id=env.session_id,
                pinned_model_sha256=env.model_sha256,
                last_seq=0,
            )


def test_5b_nan_inf_and_response_bounds_rejected(tmp_path: Path) -> None:
    fixed_now = 1_700_000_450.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }
        for literal in ("NaN", "Infinity", "-Infinity"):
            raw_nan = (
                '{"session_id":"' + env.session_id + '","frame_seq":1,"capture_stamp_s":' + literal + ","
                '"encoding":"jpeg","width":16,"height":12,"source_width":16,"source_height":12,'
                '"rgb_b64":"//j/2Q==","depth_matched":false}'
            ).encode("utf-8")
            st, _, _ = _http_post(env.host, env.port, "/v1/infer", raw_nan, headers)
            assert st == 422

        # Outbound response NaN and > 80ms SLA violation must fail closed
        base_resp = {
            "source_id": DEFAULT_SOURCE_ID,
            "session_id": env.session_id,
            "seq": 1,
            "capture_stamp_s": fixed_now,
            "model_id": DEFAULT_MODEL_ID,
            "model_sha256": env.model_sha256,
            "server_infer_ms": 85.0,
            "objects": [],
        }
        with pytest.raises(ResponseShieldError):
            serialize_infer_response(
                base_resp,
                expected_session_id=env.session_id,
                pinned_model_sha256=env.model_sha256,
                last_seq=0,
            )

        nan_resp = dict(base_resp, server_infer_ms=float("nan"))
        with pytest.raises(ResponseShieldError):
            serialize_infer_response(
                nan_resp,
                expected_session_id=env.session_id,
                pinned_model_sha256=env.model_sha256,
                last_seq=0,
            )


def test_6_sha256_pin_mismatch_fails_closed_at_startup(tmp_path: Path) -> None:
    onnx_file, manifest_file, valid_sha = _create_pinned_onnx(tmp_path, b"CLEAN_RFDETR_NANO_ONNX")

    # 1) Exact pin succeeds
    pin = load_and_verify_manifest(manifest_file)
    assert isinstance(pin, VerifiedModelPin)
    assert pin.onnx_sha256 == valid_sha

    # 2) 1-byte bit flip in ONNX file -> Fail-Closed ModelPinError
    tampered = bytearray(onnx_file.read_bytes())
    tampered[0] ^= 0x01
    onnx_file.write_bytes(bytes(tampered))

    with pytest.raises(ModelPinError):
        load_and_verify_manifest(manifest_file)

    with pytest.raises(ModelPinError):
        verify_onnx_sha256_pin(onnx_file, valid_sha)

    # 3) Server startup refuses unverified / mismatched pin
    forged_pin = VerifiedModelPin(
        model_id=DEFAULT_MODEL_ID,
        onnx_path=onnx_file,
        onnx_sha256=valid_sha,
    )
    cfg = EdgeServerConfig(
        host="127.0.0.1",
        port=0,
        session_id="edge-sess-01",
        bearer_token=_runtime_secret("b"),
        server_token=_runtime_secret("s"),
        model_pin=forged_pin,
    )
    with pytest.raises(ModelPinError):
        create_edge_server(cfg)

    # 4) Symlink ONNX target must also fail closed
    onnx_file.write_bytes(b"CLEAN_RFDETR_NANO_ONNX")
    sym_onnx = tmp_path / "symlink_model.onnx"
    sym_onnx.symlink_to(onnx_file)
    with pytest.raises(ModelPinError):
        verify_onnx_sha256_pin(sym_onnx, valid_sha)

    # 5) CLI main() exits with EXIT_PIN_MISMATCH (79) when ONNX file is tampered
    tampered_bytes = bytearray(onnx_file.read_bytes())
    tampered_bytes[-1] ^= 0xFF
    onnx_file.write_bytes(bytes(tampered_bytes))
    rc = edge_cli_main(["--manifest", str(manifest_file), "--session-id", "edge-sess-01"])
    assert rc == EXIT_PIN_MISMATCH == 79


def test_7_burst_10_concurrent_requests_and_outbound_shield_e2e(tmp_path: Path) -> None:
    fixed_now = 1_700_000_600.0
    entered = threading.Event()
    release = threading.Event()

    class _SlowThenPoisonBackend:
        def infer(self, req: EdgeInferRequest) -> list[Any]:
            if req.frame_seq == 1:
                entered.set()
                release.wait(timeout=2.0)
                return [_sample_object()]
            # Frame >= 100 attempts to smuggle a forbidden command key out of the server
            return [
                {
                    "class_id": "person",
                    "confidence": 0.9,
                    "footprint": [[1.0, 0.0], [1.2, 0.2], [1.0, 0.2]],
                    "track_id": 1,
                    "vx": 0.0,
                    "vy": 0.0,
                    "cov_xy": [0.0, 0.0, 0.0, 0.0],
                    "bbox_px": [10, 10, 20, 20],
                    "override": True,
                }
            ]

    with _start_test_server(tmp_path, backend=_SlowThenPoisonBackend(), clock_fn=lambda: fixed_now) as env:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }
        req1 = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        ).encode("utf-8")

        res_first: list[int] = []
        t_holder = threading.Thread(
            target=lambda: res_first.append(_http_post(env.host, env.port, "/v1/infer", req1, headers)[0]),
            daemon=True,
        )
        t_holder.start()
        assert entered.wait(timeout=1.5)

        # Fire 9 concurrent requests while slot 1 is active -> all 9 must immediately get 503 + Retry-After: 0
        barrier = threading.Barrier(9)
        burst_results: list[tuple[int, str | None]] = []
        burst_lock = threading.Lock()

        def _burst_worker(idx: int) -> None:
            payload = json.dumps(
                _valid_request_dict(session_id=env.session_id, frame_seq=10 + idx, capture_stamp_s=fixed_now)
            ).encode("utf-8")
            barrier.wait(timeout=1.5)
            st, hdrs, _ = _http_post(env.host, env.port, "/v1/infer", payload, headers)
            with burst_lock:
                burst_results.append((st, hdrs.get("retry-after")))

        workers = [threading.Thread(target=_burst_worker, args=(i,), daemon=True) for i in range(9)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=2.0)

        release.set()
        t_holder.join(timeout=2.0)
        assert res_first == [200]
        assert len(burst_results) == 9
        assert all(st == 503 and ra == "0" for st, ra in burst_results)

        # Poisoned backend output with forbidden key -> HTTP 500 shield, zero actuation key leaked
        poison_req = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=100, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st_p, _, body_p = _http_post(env.host, env.port, "/v1/infer", poison_req, headers)
        assert st_p == 500
        assert b"override" not in body_p


def test_8_external_edge_client_full_transport_interoperability(tmp_path: Path) -> None:
    ext_proto_raw = os.environ.get("SAEBYEOK_EXT_EDGE_CLIENT_SRC", "").strip()
    if not ext_proto_raw or not (Path(ext_proto_raw) / "edge_client.py").is_file():
        pytest.skip("optional external edge client package not configured on this machine")

    ext_proto_root = Path(ext_proto_raw)
    if str(ext_proto_root) not in sys.path:
        sys.path.insert(0, str(ext_proto_root))
    from edge_client import EdgeClientConfig, EdgeOffloadClient  # type: ignore[import-not-found]
    from edge_encoding import ENCODING_JPEG, EncodedFrame  # type: ignore[import-not-found]
    from edge_protocol import build_edge_request_bytes  # type: ignore[import-not-found]

    now_wall = time.time()
    with _start_test_server(tmp_path) as env:
        client_cfg = EdgeClientConfig(
            endpoint_url=f"http://{env.host}:{env.port}/v1/infer",
            session_id=env.session_id,
            allowed_model_sha256=frozenset({env.model_sha256}),
            allow_insecure_loopback=True,
            bearer_token=env.bearer_token,
            expected_server_token=env.server_token,
            timeout_ms=200.0,
        )
        client = EdgeOffloadClient(client_cfg)
        enc_frame = EncodedFrame(
            data=b"\xff\xd8\xff\xd9",
            encoding=ENCODING_JPEG,
            width=320,
            height=240,
            source_width=640,
            source_height=480,
        )
        req_bytes = build_edge_request_bytes(
            session_id=env.session_id,
            frame_seq=1,
            capture_stamp_s=now_wall,
            frame=enc_frame,
            depth_stamp_s=now_wall,
        )
        outcome = client.infer_once(
            req_bytes,
            now_mono=time.monotonic(),
            now_stamp_s=now_wall,
            capture_stamp_s=now_wall,
        )
        assert outcome.ok is True, f"EdgeOffloadClient failed: {outcome.reason}"
        assert outcome.result is not None
        assert outcome.result.source_id == "saebyeok-l3-4070s"
        assert outcome.result.model_id == "rfdetr_nano_trt_fp16"
        assert outcome.result.seq == 1


# ---------------------------------------------------------------------------
# 9. Wave 1 regressions: 5-module protocol split, non-blocking TLS handshake,
#    post-body MAX_INFLIGHT=1 acquisition, valid-token lockout immunity,
#    non-loopback plaintext refusal, backend exception 503, and readyz honesty
# ---------------------------------------------------------------------------


def _generate_ephemeral_tls_cert(tmp_path: Path) -> tuple[Path, Path]:
    import subprocess

    cert_path = tmp_path / "ephemeral_edge.crt"
    key_path = tmp_path / "ephemeral_edge.key"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    return cert_path, key_path


def test_9_protocol_split_into_5_layered_modules_with_clean_dag() -> None:
    import ast
    from saebyeok_edge import codec, contract, model_pin, protocol, shield

    assert contract.FORBIDDEN_COMMAND_KEYS is protocol.FORBIDDEN_COMMAND_KEYS
    assert model_pin.verify_onnx_sha256_pin is protocol.verify_onnx_sha256_pin
    assert shield.serialize_infer_response is protocol.serialize_infer_response
    assert codec.parse_infer_request_bytes is protocol.parse_infer_request_bytes

    pkg_dir = Path(contract.__file__).resolve().parent
    # Verify contract.py is pure leaf layer (imports zero sibling saebyeok_edge modules)
    contract_tree = ast.parse((pkg_dir / "contract.py").read_text(encoding="utf-8"))
    for node in ast.walk(contract_tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("saebyeok_edge"), (
                f"contract.py must not depend on sibling module {node.module}"
            )
            assert node.level == 0, "contract.py must not use relative sibling imports"


def test_10_stalled_tls_clients_do_not_block_healthy_https_requests(tmp_path: Path) -> None:
    import ssl

    cert_p, key_p = _generate_ephemeral_tls_cert(tmp_path)
    _, manifest_path, _ = _create_pinned_onnx(tmp_path)
    pin = load_and_verify_manifest(manifest_path)
    bearer_tok = _runtime_secret("tls_cli")
    srv_tok = _runtime_secret("tls_srv")
    session_id = "edge-tls-sess-01"

    class _FastBackend:
        def infer(self, req: EdgeInferRequest) -> list[EdgeObject]:
            del req
            return [_sample_object()]

    cfg = EdgeServerConfig(
        host="127.0.0.1",
        port=0,
        session_id=session_id,
        bearer_token=bearer_tok,
        server_token=srv_tok,
        model_pin=pin,
        enforce_stamp_ttl=False,
        tls_cert_path=cert_p,
        key_path_placeholder=None,  # type: ignore[call-arg]
    ) if False else EdgeServerConfig(
        host="127.0.0.1",
        port=0,
        session_id=session_id,
        bearer_token=bearer_tok,
        server_token=srv_tok,
        model_pin=pin,
        enforce_stamp_ttl=False,
        tls_cert_path=cert_p,
        tls_key_path=key_p,
    )
    srv = create_edge_server(cfg, backend=_FastBackend())
    with _RunningServer(
        srv,
        bearer_token=bearer_tok,
        server_token=srv_tok,
        session_id=session_id,
        model_sha256=pin.onnx_sha256,
    ) as env:
        # Open 4 raw TCP connections that NEVER send a TLS ClientHello
        stalled_socks = [socket.create_connection((env.host, env.port), timeout=1.0) for _ in range(4)]
        try:
            time.sleep(0.05)
            cli_ctx = ssl.create_default_context(cafile=str(cert_p))
            req_bytes = json.dumps(
                _valid_request_dict(session_id=session_id, frame_seq=1, capture_stamp_s=1000.0)
            ).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {bearer_tok}",
                "X-Edge-Session-Id": session_id,
            }
            t0 = time.perf_counter()
            conn = http.client.HTTPSConnection(env.host, env.port, timeout=1.0, context=cli_ctx)
            try:
                conn.request("POST", "/v1/infer", body=req_bytes, headers=headers)
                resp = conn.getresponse()
                resp.read()
                status = resp.status
            finally:
                conn.close()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            assert status == 200
            assert elapsed_ms < 400.0, f"Stalled TLS peers delayed healthy request: {elapsed_ms:.2f} ms"
        finally:
            for s in stalled_socks:
                s.close()


def test_11_slow_body_sender_does_not_hold_max_inflight_inference_slot(tmp_path: Path) -> None:
    fixed_now = 1_700_000_700.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        slow_body = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        ).encode("utf-8")

        # Slow client sends full headers + first half of body, then stalls before sending the rest
        slow_sock = socket.create_connection((env.host, env.port), timeout=2.0)
        try:
            raw_hdr = (
                "POST /v1/infer HTTP/1.1\r\n"
                f"Host: {env.host}:{env.port}\r\n"
                f"Authorization: Bearer {env.bearer_token}\r\n"
                f"X-Edge-Session-Id: {env.session_id}\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(slow_body)}\r\n"
                "\r\n"
            ).encode("ascii")
            slow_sock.sendall(raw_hdr + slow_body[:20])
            time.sleep(0.08)

            # While slow_sock is still streaming body bytes, a fast peer must acquire the slot and get 200 OK
            fast_headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {env.bearer_token}",
                "X-Edge-Session-Id": env.session_id,
            }
            fast_body = json.dumps(
                _valid_request_dict(session_id=env.session_id, frame_seq=2, capture_stamp_s=fixed_now)
            ).encode("utf-8")
            st_fast, _, _ = _http_post(env.host, env.port, "/v1/infer", fast_body, fast_headers, timeout=1.0)
            assert st_fast == 200
        finally:
            slow_sock.close()


def test_12_valid_bearer_token_is_immune_during_loopback_bruteforce_lockout(tmp_path: Path) -> None:
    fixed_now = 1_700_000_800.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        bad_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {_runtime_secret('attacker')}",
            "X-Edge-Session-Id": env.session_id,
        }
        # Trigger lockout on 127.0.0.1 with 10 failures + verify 11th bad token gets 429
        for _ in range(10):
            st_fail, _, _ = _http_post(env.host, env.port, "/v1/infer", b"{}", bad_headers)
            assert st_fail == 401
        st_locked, _, _ = _http_post(env.host, env.port, "/v1/infer", b"{}", bad_headers)
        assert st_locked == 429

        # Valid Bearer token from the same loopback IP must still pass with 200 OK!
        good_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }
        good_body = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st_good, _, _ = _http_post(env.host, env.port, "/v1/infer", good_body, good_headers)
        assert st_good == 200

        # Attacker with invalid token MUST remain locked out with 429 (valid request does not clear active ban)
        st_still_locked, _, _ = _http_post(env.host, env.port, "/v1/infer", b"{}", bad_headers)
        assert st_still_locked == 429


def test_13_non_loopback_without_tls_refused_and_backend_exception_returns_503(tmp_path: Path) -> None:
    _, manifest_path, _ = _create_pinned_onnx(tmp_path)
    pin = load_and_verify_manifest(manifest_path)

    # 1) Non-loopback bind without TLS must fail closed at startup
    insecure_cfg = EdgeServerConfig(
        host="192.0.2.10",
        port=8444,
        session_id="edge-sess-01",
        bearer_token=_runtime_secret("b"),
        server_token=_runtime_secret("s"),
        model_pin=pin,
    )
    with pytest.raises(ValueError, match="TLS"):
        create_edge_server(insecure_cfg)

    # 2) NullInferenceBackend default /readyz must return 503 (not pretending a real model is loaded)
    null_cfg = EdgeServerConfig(
        host="127.0.0.1",
        port=0,
        session_id="edge-sess-01",
        bearer_token=_runtime_secret("b2"),
        server_token=_runtime_secret("s2"),
        model_pin=pin,
    )
    null_srv = create_edge_server(null_cfg)
    with _RunningServer(
        null_srv,
        bearer_token=null_cfg.bearer_token,
        server_token=null_cfg.server_token,
        session_id=null_cfg.session_id,
        model_sha256=pin.onnx_sha256,
    ) as null_env:
        conn = http.client.HTTPConnection(null_env.host, null_env.port, timeout=1.0)
        try:
            conn.request("GET", "/readyz")
            r = conn.getresponse()
            ready_payload = json.loads(r.read().decode("utf-8"))
            assert r.status == 503
            assert ready_payload["ready"] is False
        finally:
            conn.close()

    # 3) Backend infer() raising an exception must safely return HTTP 503 backend_error and free slot
    should_crash = True

    class _FlakyBackend:
        def infer(self, req: EdgeInferRequest) -> list[EdgeObject]:
            del req
            if should_crash:
                raise RuntimeError("simulated CUDA execution failure")
            return [_sample_object()]

    fixed_now = 1_700_000_900.0
    with _start_test_server(tmp_path, backend=_FlakyBackend(), clock_fn=lambda: fixed_now) as env:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
        }
        req1 = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st_err, hdrs_err, body_err = _http_post(env.host, env.port, "/v1/infer", req1, headers)
        assert st_err == 503
        assert json.loads(body_err.decode("utf-8"))["error"] == "backend_error"
        assert verify_constant_time_token(hdrs_err.get("x-edge-server-token"), env.server_token)

        # Recover backend -> slot was properly released and next request succeeds with 200
        should_crash = False
        req2 = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=2, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st_ok, _, _ = _http_post(env.host, env.port, "/v1/infer", req2, headers)
        assert st_ok == 200


def test_14_client_boot_id_resets_frame_seq_and_truncated_zlib_400(tmp_path: Path) -> None:
    fixed_now = 1_700_000_950.0
    with _start_test_server(tmp_path, clock_fn=lambda: fixed_now) as env:
        base_headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {env.bearer_token}",
            "X-Edge-Session-Id": env.session_id,
            "X-Edge-Client-Boot-Id": "pi-boot-alpha-1",
        }
        req_high = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=10, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st1, _, raw1 = _http_post(env.host, env.port, "/v1/infer", req_high, base_headers)
        assert st1 == 200
        resp1_seq = json.loads(raw1.decode("utf-8"))["seq"]

        # Same boot ID sending lower frame_seq=1 -> rejected with 422
        req_low = json.dumps(
            _valid_request_dict(session_id=env.session_id, frame_seq=1, capture_stamp_s=fixed_now)
        ).encode("utf-8")
        st_same_boot, _, _ = _http_post(env.host, env.port, "/v1/infer", req_low, base_headers)
        assert st_same_boot == 422

        # Client restarts with a NEW boot ID -> frame_seq=1 accepted, while outbound response seq stays monotonic!
        restarted_headers = dict(base_headers, **{"X-Edge-Client-Boot-Id": "pi-boot-beta-2"})
        st_new_boot, _, raw_new = _http_post(env.host, env.port, "/v1/infer", req_low, restarted_headers)
        assert st_new_boot == 200
        resp2_seq = json.loads(raw_new.decode("utf-8"))["seq"]
        assert resp2_seq > resp1_seq

        # Truncated zlib stream (not a >16 MiB bomb) must return 400 rather than 413
        valid_zlib = zlib.compress(b"\x7f" * (16 * 12 * 3), level=1)
        truncated_zlib = valid_zlib[:-3]
        trunc_req = _valid_request_dict(session_id=env.session_id, frame_seq=2, capture_stamp_s=fixed_now)
        trunc_req["encoding"] = "rgb8+zlib"
        trunc_req["rgb_b64"] = base64.b64encode(truncated_zlib).decode("ascii")
        st_trunc, _, _ = _http_post(
            env.host, env.port, "/v1/infer", json.dumps(trunc_req).encode(), restarted_headers
        )
        assert st_trunc == 400


