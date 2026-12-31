#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SAEBYEOK M2 Remote Laptop Diagnostic Tool (zero external dependencies).

Verifies remote Tailscale HTTPS or SSH-tunneled loopback connectivity, `/healthz`
HMAC-SHA256 identity proof, `/readyz` fail-closed auth & readiness, Pre-Body
Host/Origin guards, `/v1/shutdown` removal, and optional 4-bit RBAC separation.

Fail-Closed Exit Semantics:
  - Returns exit code `0` ONLY when every required check reaches `PASS` and zero
    checks reach `FAIL`.
  - Any `FAIL` OR any `SKIP` on a required check (such as missing Bearer token or
    missing HMAC key without explicit `--skip-hmac`) returns exit code `1`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import hmac
import http.client
import json
import os
from pathlib import Path
import secrets
import ssl
import sys
import time
from typing import Optional
from urllib.parse import urlparse

FORBIDDEN_CLOUD_HOSTS = (
    "api.openai.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "openrouter.ai",
)

MAX_RESPONSE_READ_BYTES = 1024 * 1024


@dataclass
class CheckResult:
    name: str
    status: str  # PASS | FAIL | SKIP
    detail: str
    latency_ms: float = 0.0
    required: bool = True


def evaluate_overall_verdict(results: list[CheckResult]) -> bool:
    """Fail-closed verdict: every required check must be PASS and zero checks may be FAIL."""
    if not results:
        return False
    if any(r.status == "FAIL" for r in results):
        return False
    required_checks = [r for r in results if r.required]
    if not required_checks:
        return False
    return all(r.status == "PASS" for r in required_checks)


def _load_secret(env_name: str, file_path: Optional[str]) -> Optional[str]:
    if file_path:
        raw = Path(file_path).read_text(encoding="utf-8").strip()
        if raw:
            return raw
    val = os.environ.get(env_name, "").strip()
    return val if val else None


def _http_request(
    parsed,
    method: str,
    path: str,
    headers: dict[str, str],
    body: bytes = b"",
    timeout: float = 5.0,
) -> tuple[int, dict[str, str], bytes, float]:
    t0 = time.perf_counter()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if parsed.scheme == "https":
        ctx = ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, port, timeout=timeout, context=ctx
        )
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        req_headers = dict(headers)
        if body or method in ("POST", "PUT", "PATCH"):
            req_headers.setdefault("Content-Length", str(len(body)))
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read(MAX_RESPONSE_READ_BYTES + 1)
        if len(data) > MAX_RESPONSE_READ_BYTES:
            raise ValueError(f"response body exceeded {MAX_RESPONSE_READ_BYTES} bytes")
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return resp.status, resp_hdrs, data, elapsed_ms
    finally:
        conn.close()


def run_diagnostics(args: argparse.Namespace) -> list[CheckResult]:
    results: list[CheckResult] = []
    parsed = urlparse(args.url.rstrip("/"))
    skip_hmac_allowed = bool(getattr(args, "skip_hmac", False))

    # 1. Endpoint policy check (no cloud fallback, valid scheme)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or not host:
        results.append(CheckResult("endpoint_policy", "FAIL", f"invalid URL scheme/host: {args.url}"))
        return results
    if any(host == bad or host.endswith("." + bad) for bad in FORBIDDEN_CLOUD_HOSTS):
        results.append(CheckResult("endpoint_policy", "FAIL", f"cloud host forbidden: {host}"))
        return results
    if parsed.scheme == "http" and host not in ("127.0.0.1", "localhost", "::1"):
        results.append(
            CheckResult(
                "endpoint_policy",
                "FAIL",
                f"plaintext HTTP forbidden for non-loopback host '{host}' (use Tailscale HTTPS)",
            )
        )
        return results
    results.append(CheckResult("endpoint_policy", "PASS", f"{parsed.scheme}://{host}"))

    try:
        token = _load_secret(args.token_env, args.token_file)
    except OSError as exc:
        results.append(CheckResult("readyz_authenticated", "FAIL", f"failed to read token file: {exc}"))
        return results

    try:
        hmac_key_hex = _load_secret(args.hmac_key_env, args.hmac_key_file)
    except OSError as exc:
        results.append(CheckResult("healthz_hmac", "FAIL", f"failed to read HMAC key file: {exc}"))
        return results

    # 2. GET /healthz (unauthenticated liveness)
    try:
        code, _, data, ms = _http_request(parsed, "GET", "/healthz", {}, timeout=args.timeout)
        payload = json.loads(data.decode("utf-8", errors="replace"))
        if code == 200 and payload.get("status") == "alive":
            results.append(CheckResult("healthz_alive", "PASS", f"HTTP 200 alive ({ms:.1f} ms)", ms))
        else:
            results.append(CheckResult("healthz_alive", "FAIL", f"HTTP {code}: {payload}", ms))
    except Exception as exc:
        results.append(CheckResult("healthz_alive", "FAIL", f"connection failed: {exc}"))
        return results

    # 3. GET /healthz?n=<nonce> HMAC-SHA256 identity proof
    if hmac_key_hex:
        try:
            key_bytes = bytes.fromhex(hmac_key_hex)
            if len(key_bytes) != 32:
                raise ValueError("HMAC key must be 32 bytes (64 hex chars)")
            nonce = secrets.token_hex(16)
            code, _, data, ms = _http_request(
                parsed, "GET", f"/healthz?n={nonce}", {}, timeout=args.timeout
            )
            payload = json.loads(data.decode("utf-8", errors="replace"))
            expected = hmac.new(
                key_bytes, f"saebyeok-healthz-v1:{nonce}".encode("ascii"), hashlib.sha256
            ).hexdigest()
            if code == 200 and hmac.compare_digest(str(payload.get("proof", "")), expected):
                results.append(CheckResult("healthz_hmac", "PASS", f"HMAC-SHA256 verified ({ms:.1f} ms)", ms))
            else:
                results.append(CheckResult("healthz_hmac", "FAIL", f"HTTP {code} proof mismatch", ms))
        except Exception as exc:
            results.append(CheckResult("healthz_hmac", "FAIL", f"HMAC verification error: {exc}"))
    else:
        results.append(
            CheckResult(
                "healthz_hmac",
                "SKIP",
                f"no key in {args.hmac_key_env}/--hmac-key-file",
                required=not skip_hmac_allowed,
            )
        )

    # 4. Unauthenticated GET /readyz must fail-closed with 401 (429 indicates active lockout, not verified 401)
    try:
        code, _, _, ms = _http_request(parsed, "GET", "/readyz", {}, timeout=args.timeout)
        if code == 401:
            results.append(CheckResult("unauth_readyz_blocked", "PASS", f"fail-closed HTTP {code}", ms))
        elif code == 429:
            results.append(
                CheckResult(
                    "unauth_readyz_blocked",
                    "FAIL",
                    "HTTP 429 lockout active during unauth probe; retry after lockout clears",
                    ms,
                )
            )
        else:
            results.append(
                CheckResult("unauth_readyz_blocked", "FAIL", f"expected 401 without token, got {code}", ms)
            )
    except Exception as exc:
        results.append(CheckResult("unauth_readyz_blocked", "FAIL", f"error: {exc}"))

    # 5. Authenticated GET /readyz (REQUIRED)
    if token:
        auth_hdr = {"Authorization": f"Bearer {token}"}
        try:
            code, _, data, ms = _http_request(parsed, "GET", "/readyz", auth_hdr, timeout=args.timeout)
            payload = json.loads(data.decode("utf-8", errors="replace"))
            if code == 200 and payload.get("ready") is True:
                model_id = payload.get("model", {}).get("id", "unknown")
                results.append(CheckResult("readyz_authenticated", "PASS", f"ready=true model={model_id}", ms))
            else:
                reason = payload.get("reason", f"http_{code}")
                results.append(CheckResult("readyz_authenticated", "FAIL", f"HTTP {code} reason={reason}", ms))
        except Exception as exc:
            results.append(CheckResult("readyz_authenticated", "FAIL", f"error: {exc}"))

        # 6. Authenticated GET /v1/models (REQUIRED)
        try:
            code, _, data, ms = _http_request(parsed, "GET", "/v1/models", auth_hdr, timeout=args.timeout)
            payload = json.loads(data.decode("utf-8", errors="replace"))
            count = len(payload.get("data", [])) if isinstance(payload, dict) else 0
            if code == 200 and count >= 1:
                results.append(CheckResult("models_list", "PASS", f"HTTP 200 ({count} model(s))", ms))
            else:
                results.append(CheckResult("models_list", "FAIL", f"HTTP {code} count={count}", ms))
        except Exception as exc:
            results.append(CheckResult("models_list", "FAIL", f"error: {exc}"))
    else:
        results.append(
            CheckResult(
                "readyz_authenticated",
                "SKIP",
                f"required token missing in {args.token_env}/--token-file",
                required=True,
            )
        )
        results.append(
            CheckResult(
                "models_list",
                "SKIP",
                f"required token missing in {args.token_env}/--token-file",
                required=True,
            )
        )

    # 7. Origin header cross-site guard -> 403
    try:
        code, _, _, ms = _http_request(
            parsed,
            "GET",
            "/healthz",
            {"Origin": "https://evil.attacker.example"},
            timeout=args.timeout,
        )
        if code == 403:
            results.append(CheckResult("origin_header_guard", "PASS", "cross-origin blocked (HTTP 403)", ms))
        else:
            results.append(CheckResult("origin_header_guard", "FAIL", f"expected 403, got HTTP {code}", ms))
    except Exception as exc:
        results.append(CheckResult("origin_header_guard", "FAIL", f"error: {exc}"))

    # 8. Host header rebinding guard -> explicit HTTP 421/400/403/404 required (connection drops are FAIL!)
    try:
        code, _, _, ms = _http_request(
            parsed,
            "GET",
            "/healthz",
            {"Host": "evil.attacker.example"},
            timeout=args.timeout,
        )
        if code in (400, 403, 404, 421):
            results.append(CheckResult("host_header_guard", "PASS", f"disallowed Host rejected (HTTP {code})", ms))
        else:
            results.append(CheckResult("host_header_guard", "FAIL", f"expected 421/400/403, got HTTP {code}", ms))
    except Exception as exc:
        results.append(CheckResult("host_header_guard", "FAIL", f"connection/TLS failure during Host check: {exc}"))

    # 9. /v1/shutdown permanently removed -> 404
    try:
        code, _, _, ms = _http_request(parsed, "POST", "/v1/shutdown", {}, b"", timeout=args.timeout)
        if code == 404:
            results.append(CheckResult("shutdown_removed", "PASS", "POST /v1/shutdown -> HTTP 404", ms))
        else:
            results.append(CheckResult("shutdown_removed", "FAIL", f"expected 404, got HTTP {code}", ms))
    except Exception as exc:
        results.append(CheckResult("shutdown_removed", "FAIL", f"error: {exc}"))

    # 10. Optional RBAC separation check (becomes REQUIRED when --check-rbac is requested)
    if args.check_rbac:
        if not token:
            results.append(
                CheckResult(
                    "rbac_separation",
                    "SKIP",
                    "--check-rbac requested without Bearer token",
                    required=True,
                )
            )
        else:
            try:
                code, _, _, ms = _http_request(
                    parsed,
                    "GET",
                    "/v1/admin/tokens",
                    {"Authorization": f"Bearer {token}"},
                    b"",
                    timeout=args.timeout,
                )
                if code == 403:
                    results.append(
                        CheckResult(
                            "rbac_separation",
                            "PASS",
                            "INFER token blocked on admin tokens list (403)",
                            ms,
                            required=True,
                        )
                    )
                else:
                    results.append(
                        CheckResult(
                            "rbac_separation",
                            "FAIL",
                            f"expected 403 for INFER token, got HTTP {code}",
                            ms,
                            required=True,
                        )
                    )
            except Exception as exc:
                results.append(CheckResult("rbac_separation", "FAIL", f"error: {exc}", required=True))
    else:
        results.append(
            CheckResult(
                "rbac_separation",
                "SKIP",
                "pass --check-rbac with an INFER token to verify",
                required=False,
            )
        )

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SAEBYEOK M2 remote laptop security & readiness doctor")
    parser.add_argument("--url", required=True, help="Gateway URL (https://<tailnet-host> or http://127.0.0.1:18080)")
    parser.add_argument("--token-env", default="SAEBYEOK_TOKEN", help="Env var containing sbt_ Bearer token")
    parser.add_argument("--token-file", default=None, help="Optional file containing sbt_ Bearer token")
    parser.add_argument("--hmac-key-env", default="SAEBYEOK_HEALTH_HMAC_KEY", help="Env var containing 64-hex HMAC key")
    parser.add_argument("--hmac-key-file", default=None, help="Optional file containing 64-hex HMAC key")
    parser.add_argument(
        "--skip-hmac",
        action="store_true",
        help="Explicitly allow skipping /healthz HMAC verification when client does not hold the HMAC key",
    )
    parser.add_argument("--timeout", type=float, default=5.0, help="Per-check HTTP timeout in seconds")
    parser.add_argument("--check-rbac", action="store_true", help="Verify INFER token receives 403 on admin route")
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    args = parser.parse_args(argv)

    results = run_diagnostics(args)
    overall_passed = evaluate_overall_verdict(results)
    failed = [r for r in results if r.status == "FAIL"]
    passed = [r for r in results if r.status == "PASS"]
    skipped = [r for r in results if r.status == "SKIP"]
    required_skipped = [r for r in results if r.status == "SKIP" and r.required]

    if args.json:
        print(
            json.dumps(
                {
                    "passed": overall_passed,
                    "summary": {
                        "pass": len(passed),
                        "fail": len(failed),
                        "skip": len(skipped),
                        "required_skip": len(required_skipped),
                    },
                    "checks": [asdict(r) for r in results],
                },
                indent=2,
            )
        )
    else:
        print(f"SAEBYEOK Remote Doctor ({args.url})")
        print("-" * 72)
        for r in results:
            req_tag = "REQ" if r.required else "OPT"
            print(f"[{r.status:4s}][{req_tag}] {r.name:24s} {r.detail}")
        print("-" * 72)
        verdict_str = "PASS" if overall_passed else "FAIL"
        print(
            f"Verdict: {verdict_str} "
            f"(PASS={len(passed)} FAIL={len(failed)} SKIP={len(skipped)} REQUIRED_SKIP={len(required_skipped)})"
        )

    return 0 if overall_passed else 1


if __name__ == "__main__":
    sys.exit(main())
