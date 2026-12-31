#!/usr/bin/env python3
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Permanent zero-dependency Chaos & Live Hardware Verification Probe (C1-C6) for
대한-새벽 (DAEHAN-SAEBYEOK).

Exercises live saebyeokctl serve-openai / saebyeokd / saebyeok-gated / saebyeokctl mcp-serve
pathways without injecting physical seat0 mouse/keyboard input. Uses Python stdlib and
ctypes libcuda.so.1 only.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any


REPLACEMENT_CHAR = "\ufffd"
DEFAULT_GATEWAY_URL = "http://127.0.0.1:18080"
DEFAULT_RESIDENT_MODEL = "daehan-saebyeok"


def _load_bearer_token(token_file: str) -> str | None:
    if token_file:
        p = Path(os.path.expanduser(token_file))
        st = p.stat()
        if sys.platform != "win32" and (st.st_mode & 0o077) != 0:
            raise PermissionError(f"insecure permissions on token file {p} (expected 0600)")
        tok = p.read_text(encoding="utf-8").strip()
        if not tok:
            raise ValueError(f"token file {p} is empty")
        return tok
    env_tok = os.environ.get("SAEBYEOK_API_KEY", "").strip()
    return env_tok or None


def _auth_headers(bearer_token: str | None) -> dict[str, str]:
    if bearer_token:
        return {"Authorization": f"Bearer {bearer_token}"}
    return {}


def _parse_base_url(base_url: str) -> tuple[str, int, str]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    return host, port, prefix


def _http_request(
    base_url: str,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    bearer_token: str | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, str], bytes]:
    host, port, prefix = _parse_base_url(base_url)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        hdrs = {"Connection": "close"}
        hdrs.update(_auth_headers(bearer_token))
        if headers:
            hdrs.update(headers)
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        conn.request(method, f"{prefix}{path}", body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, raw
    finally:
        conn.close()


def _http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    bearer_token: str | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, str], bytes]:
    raw_body = (
        None
        if payload is None
        else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    )
    return _http_request(
        base_url,
        method,
        path,
        body=raw_body,
        bearer_token=bearer_token,
        timeout=timeout,
    )


def _discover_model(base_url: str, bearer_token: str | None) -> str:
    try:
        status, _, raw = _http_request(
            base_url, "GET", "/v1/models", bearer_token=bearer_token, timeout=15.0
        )
        if status == 200:
            doc = json.loads(raw.decode("utf-8", errors="replace"))
            data = doc.get("data")
            if isinstance(data, list) and data:
                mid = data[0].get("id")
                if isinstance(mid, str) and mid.strip():
                    return mid.strip()
    except Exception:
        pass
    return DEFAULT_RESIDENT_MODEL


def _stream_sse_request(
    base_url: str,
    path: str,
    payload: dict[str, Any],
    bearer_token: str | None = None,
    timeout: float = 120.0,
) -> tuple[int, str, int]:
    host, port, prefix = _parse_base_url(base_url)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Connection": "close",
        }
        hdrs.update(_auth_headers(bearer_token))
        conn.request("POST", f"{prefix}{path}", body=body, headers=hdrs)
        resp = conn.getresponse()
        status = resp.status
        chunks: list[bytes] = []
        line_count = 0
        while True:
            line = resp.readline()
            if not line:
                break
            chunks.append(line)
            if line.strip():
                line_count += 1
        raw = b"".join(chunks)
        text = raw.decode("utf-8", errors="replace")
        return status, text, line_count
    finally:
        conn.close()


def _stream_then_rst_abort(
    base_url: str,
    path: str,
    payload: dict[str, Any],
    bearer_token: str | None = None,
    abort_after_chunks: int = 5,
    timeout: float = 60.0,
) -> dict[str, Any]:
    host, port, prefix = _parse_base_url(base_url)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    auth_line = f"Authorization: Bearer {bearer_token}\r\n" if bearer_token else ""
    req_wire = (
        f"POST {prefix}{path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"{auth_line}"
        f"Content-Type: application/json\r\n"
        f"Accept: text/event-stream\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body

    sock = socket.create_connection((host, port), timeout=timeout)
    try:
        sock.settimeout(timeout)
        sock.sendall(req_wire)
        buf = b""
        chunks_seen = 0
        header_done = False
        while chunks_seen < abort_after_chunks:
            data = sock.recv(4096)
            if not data:
                break
            buf += data
            if not header_done and b"\r\n\r\n" in buf:
                header_done = True
                _, buf = buf.split(b"\r\n\r\n", 1)
            if header_done:
                chunks_seen += buf.count(b"data:")
                if chunks_seen < abort_after_chunks and buf.count(b"\n") >= abort_after_chunks:
                    chunks_seen = abort_after_chunks
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        return {"aborted": True, "chunks_seen": chunks_seen}
    finally:
        try:
            sock.close()
        except Exception:
            pass


def _service_main_pid(unit: str) -> int | None:
    if sys.platform != "linux":
        return None
    try:
        out = subprocess.check_output(
            ["systemctl", "--user", "show", "-p", "MainPID", "--value", unit],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10.0,
        ).strip()
        pid = int(out)
        return pid if pid > 0 else None
    except Exception:
        return None


def _count_journal_panics(since_iso: str) -> tuple[int, list[str]]:
    if sys.platform != "linux":
        return 0, []
    cmd = [
        "journalctl",
        "--user",
        "-u",
        "saebyeokd.service",
        "-u",
        "saebyeok-gated.service",
        "-u",
        "saebyeok-openai.service",
        "--since",
        since_iso,
        "--no-pager",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=15.0)
    except Exception as exc:
        return 1, [f"journalctl invocation failed: {exc}"]
    hits = [
        line
        for line in out.splitlines()
        if "panicked at" in line
        or "RUST_BACKTRACE" in line
        or "SIGSEGV" in line
        or "SIGABRT" in line
    ]
    return len(hits), hits[:10]


def run_c1(
    base_url: str, model: str, since_iso: str, bearer_token: str | None
) -> dict[str, Any]:
    """C1: Streaming UTF-8 emoji/Korean + multi-byte stop_sequences across 3 APIs."""
    daemon_pid_before = _service_main_pid("saebyeokd.service")
    prompt = (
        "다음 한국어 기술 용어(인덱스, 트랜잭션, 링 버퍼)와 이모지(😊🚀🎉👨‍👩‍👧‍👦)를 "
        "포함해 한 문장으로 답하고 끝을 '입니다' 또는 '🚀'로 마무리하세요."
    )
    stop_seqs = ["입니다", "🚀"]
    checks: list[dict[str, Any]] = []

    cases = [
        (
            "chat_completions",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 48,
                "temperature": 0.2,
                "stream": True,
                "stop": stop_seqs,
            },
        ),
        (
            "anthropic_messages",
            "/v1/messages",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 48,
                "temperature": 0.2,
                "stream": True,
                "stop_sequences": stop_seqs,
            },
        ),
        (
            "openai_responses",
            "/v1/responses",
            {
                "model": model,
                "input": prompt,
                "max_output_tokens": 48,
                "temperature": 0.2,
                "stream": True,
            },
        ),
    ]

    all_ok = True
    for name, path, payload in cases:
        t0 = time.monotonic()
        status, text, lines = _stream_sse_request(
            base_url, path, payload, bearer_token=bearer_token
        )
        fffd_count = text.count(REPLACEMENT_CHAR)
        ok = status == 200 and fffd_count == 0 and lines > 0
        if not ok:
            all_ok = False
        checks.append(
            {
                "endpoint": name,
                "path": path,
                "status": status,
                "sse_lines": lines,
                "fffd_count": fffd_count,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "pass": ok,
            }
        )

    daemon_pid_after = _service_main_pid("saebyeokd.service")
    restarted = (
        daemon_pid_before is not None
        and daemon_pid_after is not None
        and daemon_pid_before != daemon_pid_after
    )
    panic_count, panic_samples = _count_journal_panics(since_iso)
    if restarted or panic_count > 0:
        all_ok = False
    return {
        "id": "C1",
        "pass": all_ok,
        "checks": checks,
        "saebyeokd_restarted": restarted,
        "journal_panics": panic_count,
        "panic_samples": panic_samples,
    }


def run_c2(base_url: str, model: str, bearer_token: str | None) -> dict[str, Any]:
    """C2: Malformed & boundary payload rejection."""
    checks: list[dict[str, Any]] = []
    all_ok = True

    def _record(name: str, status: int, expected: set[int], detail: str = "") -> None:
        nonlocal all_ok
        ok = status in expected
        if not ok:
            all_ok = False
        checks.append(
            {
                "case": name,
                "status": status,
                "expected": sorted(expected),
                "pass": ok,
                "detail": detail[:160],
            }
        )

    s, _, b = _http_json(
        base_url,
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": []},
        bearer_token=bearer_token,
    )
    _record("empty_messages", s, {400}, b.decode("utf-8", errors="replace"))

    s, _, b = _http_json(
        base_url,
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
        bearer_token=bearer_token,
    )
    _record("max_tokens_zero", s, {400}, b.decode("utf-8", errors="replace"))

    s, _, b = _http_json(
        base_url,
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": "hi"}], "temperature": -1.0},
        bearer_token=bearer_token,
    )
    _record("temperature_negative", s, {400}, b.decode("utf-8", errors="replace"))

    s, _, b = _http_json(
        base_url,
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": "hi"}], "temperature": 999.0},
        bearer_token=bearer_token,
    )
    _record("temperature_999", s, {400}, b.decode("utf-8", errors="replace"))

    s, _, b = _http_request(
        base_url,
        "POST",
        "/v1/chat/completions",
        body=b'{"model":"x","messages":[{"role":"user","content":"broken"',
        bearer_token=bearer_token,
    )
    _record("malformed_json", s, {400}, b.decode("utf-8", errors="replace"))

    big_prompt = " ".join(f"tok{i}_인덱스" for i in range(5200))
    s, _, b = _http_json(
        base_url,
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": big_prompt}],
            "max_tokens": 8,
            "stream": False,
        },
        bearer_token=bearer_token,
        timeout=60.0,
    )
    _record(
        "oversized_prompt_non_stream",
        s,
        {400, 413, 422},
        b.decode("utf-8", errors="replace"),
    )

    s, _, b = _http_json(
        base_url,
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": big_prompt}],
            "max_tokens": 8,
            "stream": True,
        },
        bearer_token=bearer_token,
        timeout=60.0,
    )
    body_txt = b.decode("utf-8", errors="replace")
    stream_oversize_ok = (s in {400, 413, 422}) or (s == 200 and '"error"' in body_txt.lower())
    if not stream_oversize_ok:
        all_ok = False
    checks.append(
        {
            "case": "oversized_prompt_stream",
            "status": s,
            "expected": [400, 413, 422],
            "pass": stream_oversize_ok,
            "detail": body_txt[:160],
        }
    )

    s, _, b = _http_request(
        base_url, "GET", "/v1/chaos_unknown_endpoint_404", bearer_token=bearer_token
    )
    _record("unknown_endpoint_404", s, {404}, b.decode("utf-8", errors="replace"))

    return {"id": "C2", "pass": all_ok, "checks": checks}


def run_c3(base_url: str, model: str, bearer_token: str | None) -> dict[str, Any]:
    """C3: 4 concurrent streams + 2 RST aborts + 2 /v1/solace/cancel -> 2 survivors succeed."""
    payload_long = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "트랜잭션과 링 버퍼를 예시와 함께 3문장으로 설명하세요. 🚀",
            }
        ],
        "max_tokens": 48,
        "temperature": 0.2,
        "stream": True,
    }
    payload_abort = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "1부터 40까지 숫자를 쉼표로 구분해 차례대로 출력하세요.",
            }
        ],
        "max_tokens": 96,
        "temperature": 0.0,
        "stream": True,
    }

    survivors: list[dict[str, Any]] = []
    aborts: list[dict[str, Any]] = []
    cancels: list[dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        surv_futs = [
            pool.submit(
                _stream_sse_request,
                base_url,
                "/v1/chat/completions",
                payload_long,
                bearer_token,
                150.0,
            )
            for _ in range(2)
        ]
        abort_futs = [
            pool.submit(
                _stream_then_rst_abort,
                base_url,
                "/v1/chat/completions",
                payload_abort,
                bearer_token,
                5,
                60.0,
            )
            for _ in range(2)
        ]
        time.sleep(0.15)
        cancel_futs = [
            pool.submit(
                _http_json,
                base_url,
                "POST",
                "/v1/solace/cancel",
                {"plan_id": f"chaos-cancel-{i}", "reason": "chaos_live_probe"},
                bearer_token,
                30.0,
            )
            for i in range(2)
        ]

        for fut in abort_futs:
            try:
                aborts.append(fut.result(timeout=90.0))
            except Exception as exc:
                aborts.append({"aborted": False, "error": str(exc)})

        for fut in cancel_futs:
            try:
                st, _, raw = fut.result(timeout=45.0)
                cancels.append(
                    {
                        "status": st,
                        "ok": st in {200, 404, 409, 501},
                        "body": raw.decode("utf-8", errors="replace")[:120],
                    }
                )
            except Exception as exc:
                cancels.append({"status": 0, "ok": False, "error": str(exc)})

        for idx, fut in enumerate(surv_futs):
            try:
                st, txt, lines = fut.result(timeout=180.0)
                fffd = txt.count(REPLACEMENT_CHAR)
                survivors.append(
                    {
                        "worker": idx,
                        "status": st,
                        "sse_lines": lines,
                        "fffd_count": fffd,
                        "pass": st == 200 and lines > 0 and fffd == 0,
                    }
                )
            except Exception as exc:
                survivors.append({"worker": idx, "status": 0, "pass": False, "error": str(exc)})

    all_ok = (
        len(survivors) == 2
        and all(s.get("pass") for s in survivors)
        and all(c.get("ok") for c in cancels)
    )
    return {
        "id": "C3",
        "pass": all_ok,
        "survivors": survivors,
        "aborts": aborts,
        "cancels": cancels,
    }


def _read_mcp_ndjson_line(proc: subprocess.Popen[bytes], timeout: float = 15.0) -> str:
    result: dict[str, Any] = {}

    def _reader() -> None:
        assert proc.stdout is not None
        raw = proc.stdout.readline()
        result["line"] = raw.decode("utf-8", errors="replace")

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError("timed out reading NDJSON line from saebyeokctl mcp-serve")
    return result.get("line", "")


def _read_mcp_content_length(proc: subprocess.Popen[bytes], timeout: float = 15.0) -> str:
    result: dict[str, Any] = {}

    def _reader() -> None:
        assert proc.stdout is not None
        headers: dict[str, str] = {}
        while True:
            line = proc.stdout.readline()
            if not line:
                result["body"] = ""
                return
            if line in (b"\r\n", b"\n"):
                break
            text = line.decode("ascii", errors="replace")
            if ":" in text:
                k, v = text.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        clen = int(headers.get("content-length", "0"))
        body = proc.stdout.read(clen) if clen > 0 else b""
        result["body"] = body.decode("utf-8", errors="replace")

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError("timed out reading Content-Length frame from saebyeokctl mcp-serve")
    return result.get("body", "")


def _kill_proc_safely(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
    except Exception:
        pass


def run_c4(
    mcp_bin: str, base_url: str, token_file: str, bearer_token: str | None
) -> dict[str, Any]:
    """C4: saebyeokctl mcp-serve stdio chaos (>12 KiB Korean NDJSON, Content-Length, -32700, -32602, EOF)."""
    resolved = os.path.expanduser(mcp_bin)
    checks: list[dict[str, Any]] = []
    if not Path(resolved).is_file():
        return {"id": "C4", "pass": False, "error": f"mcp binary not found: {resolved}"}

    mcp_argv = [resolved, "mcp-serve", "--bridge-url", base_url]
    if token_file:
        mcp_argv.extend(["--token-file", os.path.expanduser(token_file)])
    child_env = os.environ.copy()
    if bearer_token and not token_file:
        child_env["SAEBYEOK_API_KEY"] = bearer_token

    all_ok = True
    spawned_pids: list[int] = []

    proc1: subprocess.Popen[bytes] | None = None
    try:
        proc1 = subprocess.Popen(
            mcp_argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=child_env,
        )
        spawned_pids.append(proc1.pid)
        assert proc1.stdin is not None

        big_korean = "인덱스_트랜잭션_링버퍼_🚀_" * 420
        assert len(big_korean.encode("utf-8")) >= 12 * 1024
        big_req = (
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 101,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "clientInfo": {"name": "chaos_live_probe", "note": big_korean},
                    },
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        big_bytes = big_req.encode("utf-8")
        proc1.stdin.write(big_bytes)
        proc1.stdin.flush()
        line1 = _read_mcp_ndjson_line(proc1)
        doc1 = json.loads(line1)
        ok_big = doc1.get("id") == 101 and "result" in doc1 and REPLACEMENT_CHAR not in line1
        if not ok_big:
            all_ok = False
        checks.append(
            {"case": "ndjson_gt_12kib_korean", "bytes_sent": len(big_bytes), "pass": ok_big}
        )

        proc1.stdin.write(b"{not valid json at all\n")
        proc1.stdin.flush()
        line2 = _read_mcp_ndjson_line(proc1)
        doc2 = json.loads(line2)
        code2 = (doc2.get("error") or {}).get("code")
        ok_parse = code2 == -32700
        if not ok_parse:
            all_ok = False
        checks.append({"case": "malformed_json_32700", "code": code2, "pass": ok_parse})

        unk_req = (
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 102,
                    "method": "tools/call",
                    "params": {"name": "chaos_unknown_tool_xyz", "arguments": {}},
                }
            )
            + "\n"
        )
        proc1.stdin.write(unk_req.encode("utf-8"))
        proc1.stdin.flush()
        line3 = _read_mcp_ndjson_line(proc1)
        doc3 = json.loads(line3)
        code3 = (doc3.get("error") or {}).get("code")
        ok_unk = doc3.get("id") == 102 and code3 == -32602
        if not ok_unk:
            all_ok = False
        checks.append({"case": "unknown_tool_32602", "code": code3, "pass": ok_unk})

        proc1.stdin.close()
        rc1 = proc1.wait(timeout=10.0)
        ok_rc1 = rc1 == 0
        if not ok_rc1:
            all_ok = False
        checks.append({"case": "ndjson_session_exit", "rc": rc1, "pass": ok_rc1})
    except Exception as exc:
        all_ok = False
        checks.append({"case": "ndjson_session_exception", "error": str(exc), "pass": False})
    finally:
        _kill_proc_safely(proc1)

    proc2: subprocess.Popen[bytes] | None = None
    try:
        proc2 = subprocess.Popen(
            mcp_argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=child_env,
        )
        spawned_pids.append(proc2.pid)
        assert proc2.stdin is not None
        body = json.dumps(
            {"jsonrpc": "2.0", "id": 201, "method": "tools/list", "params": {}}
        ).encode("utf-8")
        frame = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        proc2.stdin.write(frame)
        proc2.stdin.flush()
        reply_txt = _read_mcp_content_length(proc2)
        doc_cl = json.loads(reply_txt)
        tools = (doc_cl.get("result") or {}).get("tools")
        ok_cl = doc_cl.get("id") == 201 and isinstance(tools, list) and len(tools) >= 7
        if not ok_cl:
            all_ok = False
        checks.append(
            {
                "case": "content_length_tools_list",
                "tool_count": len(tools) if isinstance(tools, list) else 0,
                "pass": ok_cl,
            }
        )
        proc2.stdin.close()
        rc2 = proc2.wait(timeout=10.0)
        if rc2 != 0:
            all_ok = False
        checks.append({"case": "content_length_exit", "rc": rc2, "pass": rc2 == 0})
    except Exception as exc:
        all_ok = False
        checks.append({"case": "content_length_exception", "error": str(exc), "pass": False})
    finally:
        _kill_proc_safely(proc2)

    proc3: subprocess.Popen[bytes] | None = None
    try:
        proc3 = subprocess.Popen(
            mcp_argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=child_env,
        )
        spawned_pids.append(proc3.pid)
        assert proc3.stdin is not None
        proc3.stdin.close()
        rc3 = proc3.wait(timeout=10.0)
        ok_eof = rc3 == 0
        if not ok_eof:
            all_ok = False
        checks.append({"case": "immediate_eof_rc0", "rc": rc3, "pass": ok_eof})
    except Exception as exc:
        all_ok = False
        checks.append({"case": "immediate_eof_exception", "error": str(exc), "pass": False})
    finally:
        _kill_proc_safely(proc3)

    orphans = []
    for pid in spawned_pids:
        try:
            os.kill(pid, 0)
            orphans.append(pid)
        except OSError:
            pass
    if orphans:
        all_ok = False
    checks.append({"case": "zero_orphan_pids", "orphans": orphans, "pass": len(orphans) == 0})

    return {"id": "C4", "pass": all_ok, "checks": checks}


def run_c5(
    base_url: str, model: str, skip_vram: bool, bearer_token: str | None
) -> dict[str, Any]:
    """C5: External libcuda.so.1 512 MiB then 1024 MiB VRAM pressure + 64-token live inference."""
    if skip_vram:
        return {"id": "C5", "pass": True, "skipped": True, "reason": "--skip-vram specified"}

    lib_name = "libcuda.so.1" if sys.platform == "linux" else "nvcuda.dll"
    try:
        libcuda = ctypes.CDLL(lib_name)
    except OSError as exc:
        return {"id": "C5", "pass": False, "error": f"failed to load {lib_name}: {exc}"}

    cuInit = libcuda.cuInit
    cuInit.argtypes = [ctypes.c_uint]
    cuInit.restype = ctypes.c_int

    cuDeviceGet = libcuda.cuDeviceGet
    cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    cuDeviceGet.restype = ctypes.c_int

    cuCtxCreate = getattr(libcuda, "cuCtxCreate_v2", libcuda.cuCtxCreate)
    cuCtxCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
    cuCtxCreate.restype = ctypes.c_int

    cuCtxDestroy = getattr(libcuda, "cuCtxDestroy_v2", libcuda.cuCtxDestroy)
    cuCtxDestroy.argtypes = [ctypes.c_void_p]
    cuCtxDestroy.restype = ctypes.c_int

    cuMemAlloc = getattr(libcuda, "cuMemAlloc_v2", libcuda.cuMemAlloc)
    cuMemAlloc.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    cuMemAlloc.restype = ctypes.c_int

    cuMemFree = getattr(libcuda, "cuMemFree_v2", libcuda.cuMemFree)
    cuMemFree.argtypes = [ctypes.c_uint64]
    cuMemFree.restype = ctypes.c_int

    rc = cuInit(0)
    if rc != 0:
        return {"id": "C5", "pass": False, "error": f"cuInit(0) failed rc={rc}"}
    dev = ctypes.c_int(0)
    rc = cuDeviceGet(ctypes.byref(dev), 0)
    if rc != 0:
        return {"id": "C5", "pass": False, "error": f"cuDeviceGet failed rc={rc}"}

    ctx = ctypes.c_void_p(0)
    rc = cuCtxCreate(ctypes.byref(ctx), 0, dev.value)
    if rc != 0:
        return {"id": "C5", "pass": False, "error": f"cuCtxCreate failed rc={rc}"}

    stages: list[dict[str, Any]] = []
    all_ok = True
    try:
        for mib in (512, 1024):
            dptr = ctypes.c_uint64(0)
            allocated = False
            freed = False
            infer_ok = False
            st = 0
            t0 = time.monotonic()
            try:
                alloc_rc = cuMemAlloc(ctypes.byref(dptr), mib * 1024 * 1024)
                allocated = alloc_rc == 0 and dptr.value != 0
                if not allocated:
                    all_ok = False
                    stages.append(
                        {"mib": mib, "allocated": False, "alloc_rc": alloc_rc, "pass": False}
                    )
                    continue

                t0 = time.monotonic()
                st, _, raw = _http_json(
                    base_url,
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": model,
                        "messages": [
                            {
                                "role": "user",
                                "content": f"VRAM 압박 {mib}MiB 상태에서 링 버퍼 안정성을 간결히 설명하세요.",
                            }
                        ],
                        "max_tokens": 64,
                        "temperature": 0.1,
                        "stream": False,
                    },
                    bearer_token=bearer_token,
                    timeout=180.0,
                )
                txt = raw.decode("utf-8", errors="replace")
                infer_ok = st == 200 and REPLACEMENT_CHAR not in txt and '"choices"' in txt
                if not infer_ok:
                    all_ok = False
            finally:
                if allocated and dptr.value != 0:
                    free_rc = cuMemFree(dptr.value)
                    freed = free_rc == 0
                    if not freed:
                        all_ok = False
            stages.append(
                {
                    "mib": mib,
                    "allocated": allocated,
                    "freed": freed,
                    "http_status": st,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "pass": allocated and freed and infer_ok,
                }
            )
    finally:
        if ctx.value:
            cuCtxDestroy(ctx)

    return {"id": "C5", "pass": all_ok, "stages": stages}


def run_c6(base_url: str, since_iso: str, bearer_token: str | None) -> dict[str, Any]:
    """C6: Service liveness, /v1/health HTTP 200, 0 panics in journalctl, 0 stray probe PIDs."""
    units = ["saebyeokd", "saebyeok-gated", "saebyeok-openai"]
    unit_states: dict[str, str] = {}
    units_ok = True
    if sys.platform == "linux":
        for u in units:
            try:
                out = subprocess.check_output(
                    ["systemctl", "--user", "is-active", u],
                    text=True,
                    stderr=subprocess.STDOUT,
                    timeout=10.0,
                ).strip()
            except subprocess.CalledProcessError as exc:
                out = (exc.output or "").strip() or f"rc={exc.returncode}"
            except Exception as exc:
                out = f"error:{exc}"
            unit_states[u] = out
            if out != "active":
                units_ok = False
    else:
        for u in units:
            unit_states[u] = "non-linux-skipped"

    health_status, _, health_raw = _http_request(
        base_url, "GET", "/v1/health", bearer_token=bearer_token, timeout=15.0
    )
    health_ok = health_status == 200

    panic_count, panic_samples = _count_journal_panics(since_iso)
    panics_ok = panic_count == 0

    stray_pids: list[str] = []
    if sys.platform == "linux":
        try:
            ps_out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True, timeout=10.0)
            my_pid = str(os.getpid())
            for line in ps_out.splitlines():
                s = line.strip()
                if not s:
                    continue
                parts = s.split(None, 1)
                if len(parts) < 2:
                    continue
                pid_s, args_s = parts
                if pid_s == my_pid:
                    continue
                if "saebyeokctl mcp-serve" in args_s and base_url in args_s:
                    stray_pids.append(f"{pid_s}:{args_s}")
        except Exception:
            pass
    stray_ok = len(stray_pids) == 0

    all_ok = units_ok and health_ok and panics_ok and stray_ok
    return {
        "id": "C6",
        "pass": all_ok,
        "units": unit_states,
        "health_status": health_status,
        "health_body": health_raw.decode("utf-8", errors="replace")[:240],
        "journal_panics": panic_count,
        "panic_samples": panic_samples,
        "stray_probe_pids": stray_pids,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="DAEHAN-SAEBYEOK zero-dependency live chaos probe (C1-C6)."
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_GATEWAY_URL,
        help="saebyeokctl serve-openai loopback base URL",
    )
    parser.add_argument(
        "--mcp-bin",
        default="~/.local/bin/saebyeokctl",
        help="Path to saebyeokctl binary",
    )
    parser.add_argument(
        "--token-file",
        default="",
        help="Optional 0600 Bearer token file (falls back to SAEBYEOK_API_KEY env)",
    )
    parser.add_argument(
        "--skip-vram",
        action="store_true",
        help="Skip C5 libcuda.so.1 VRAM pressure",
    )
    parser.add_argument(
        "--json-out",
        default="",
        help="Optional output path for JSON report",
    )
    args = parser.parse_args(argv)

    bearer_token = _load_bearer_token(args.token_file)
    since_iso = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    t_start = time.monotonic()
    model = _discover_model(args.base_url, bearer_token)

    results: dict[str, Any] = {
        "started_at": since_iso,
        "base_url": args.base_url,
        "model": model,
        "scenarios": [],
    }

    c1 = run_c1(args.base_url, model, since_iso, bearer_token)
    c2 = run_c2(args.base_url, model, bearer_token)
    c3 = run_c3(args.base_url, model, bearer_token)
    c4 = run_c4(args.mcp_bin, args.base_url, args.token_file, bearer_token)
    c5 = run_c5(args.base_url, model, args.skip_vram, bearer_token)
    c6 = run_c6(args.base_url, since_iso, bearer_token)

    scenarios = [c1, c2, c3, c4, c5, c6]
    results["scenarios"] = scenarios
    results["elapsed_sec"] = round(time.monotonic() - t_start, 2)
    results["all_pass"] = all(bool(s.get("pass")) for s in scenarios)

    if args.json_out:
        out_path = Path(os.path.expanduser(args.json_out))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    for s in scenarios:
        status_str = "PASS" if s.get("pass") else "FAIL"
        print(f"[{s['id']}] {status_str}")
    print(f"SUMMARY: {'ALL PASS' if results['all_pass'] else 'FAILED'} ({results['elapsed_sec']}s)")
    return 0 if results["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
