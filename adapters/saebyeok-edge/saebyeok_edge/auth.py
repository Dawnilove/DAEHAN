# SPDX-License-Identifier: Apache-2.0
"""Constant-time Bearer authentication, session guard, and brute-force rate limiter."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import hmac
import threading
import time
from typing import Callable

DEFAULT_MAX_AUTH_FAILURES = 10
DEFAULT_LOCKOUT_SECONDS = 300.0
DEFAULT_MAX_TRACKED_PEERS = 4096
MAX_SESSION_ID_LEN = 64

_DUMMY_SHA256 = hashlib.sha256(b"saebyeok_edge_constant_time_dummy_pad").digest()


def _is_printable_token(value: str | None) -> bool:
    if not isinstance(value, str) or not value:
        return False
    return all(33 <= ord(ch) < 127 for ch in value)


def _is_clean_header_id(value: str | None, *, max_len: int = MAX_SESSION_ID_LEN) -> bool:
    if not isinstance(value, str) or not value or len(value) > max_len:
        return False
    return all(32 <= ord(ch) < 127 for ch in value) and bool(value.strip())


def verify_constant_time_token(provided: str | None, expected: str | None) -> bool:
    """Compare two secret tokens in constant time without leaking token length."""
    valid_prov = _is_printable_token(provided)
    valid_exp = _is_printable_token(expected)

    prov_bytes = provided.encode("utf-8") if isinstance(provided, str) else b""
    exp_bytes = expected.encode("utf-8") if isinstance(expected, str) else b""

    digest_prov = hashlib.sha256(prov_bytes).digest() if valid_prov else _DUMMY_SHA256
    digest_exp = hashlib.sha256(exp_bytes).digest() if valid_exp else _DUMMY_SHA256

    digest_match = hmac.compare_digest(digest_prov, digest_exp)
    if not (valid_prov and valid_exp):
        return False
    raw_match = hmac.compare_digest(prov_bytes, exp_bytes)
    return bool(digest_match & raw_match)


def extract_bearer_token(authorization_header: str | None) -> str | None:
    """Extract RFC 6750 Bearer token from an Authorization header value."""
    if not isinstance(authorization_header, str) or not authorization_header:
        return None
    prefix = "Bearer "
    if len(authorization_header) <= len(prefix):
        return None
    if not authorization_header[: len(prefix)].lower() == "bearer ":
        return None
    candidate = authorization_header[len(prefix):].strip()
    if not _is_printable_token(candidate):
        return None
    return candidate


@dataclass
class _PeerRecord:
    failures: int = 0
    locked_until_mono: float = -1.0


@dataclass(frozen=True)
class AuthDecision:
    """Pre-body authentication verdict."""

    allowed: bool
    http_status: int
    reason: str
    retry_after_s: int | None = None


class BruteForceLimiter:
    """Monotonic-clock bounded LRU brute-force limiter (10 failures -> 300s 429 lockout)."""

    def __init__(
        self,
        *,
        max_failures: int = DEFAULT_MAX_AUTH_FAILURES,
        lockout_seconds: float = DEFAULT_LOCKOUT_SECONDS,
        max_tracked_peers: int = DEFAULT_MAX_TRACKED_PEERS,
        mono_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_failures < 1 or lockout_seconds <= 0.0 or max_tracked_peers < 1:
            raise ValueError("invalid BruteForceLimiter bounds")
        self._max_failures = int(max_failures)
        self._lockout_s = float(lockout_seconds)
        self._max_peers = int(max_tracked_peers)
        self._clock = mono_clock
        self._lock = threading.Lock()
        self._peers: OrderedDict[str, _PeerRecord] = OrderedDict()

    def _evict_if_full_locked(self, now_mono: float) -> bool:
        if len(self._peers) < self._max_peers:
            return True
        expired_keys = [
            k
            for k, rec in self._peers.items()
            if rec.locked_until_mono > 0.0 and now_mono >= rec.locked_until_mono
        ]
        for k in expired_keys:
            self._peers.pop(k, None)
        if len(self._peers) < self._max_peers:
            return True
        for k, rec in list(self._peers.items()):
            if rec.locked_until_mono <= now_mono:
                self._peers.pop(k, None)
                return True
        # Table completely saturated by active lockouts: fail closed.
        return False

    def check_lockout(self, peer_key: str) -> int | None:
        """Return remaining Retry-After seconds if peer is locked, else None."""
        now_mono = self._clock()
        with self._lock:
            rec = self._peers.get(peer_key)
            if rec is None:
                return None
            if rec.locked_until_mono > now_mono:
                self._peers.move_to_end(peer_key)
                remaining = max(1, int(round(rec.locked_until_mono - now_mono)))
                return remaining
            if rec.locked_until_mono > 0.0 and now_mono >= rec.locked_until_mono:
                self._peers.pop(peer_key, None)
            return None

    def record_failure(self, peer_key: str) -> int | None:
        """Increment failure counter; return Retry-After seconds if lockout threshold reached."""
        now_mono = self._clock()
        with self._lock:
            rec = self._peers.get(peer_key)
            if rec is None:
                if not self._evict_if_full_locked(now_mono):
                    return int(round(self._lockout_s))
                rec = _PeerRecord()
                self._peers[peer_key] = rec
            else:
                self._peers.move_to_end(peer_key)

            if rec.locked_until_mono > now_mono:
                return max(1, int(round(rec.locked_until_mono - now_mono)))

            rec.failures += 1
            if rec.failures > self._max_failures:
                rec.locked_until_mono = now_mono + self._lockout_s
                return int(round(self._lockout_s))
            if rec.failures == self._max_failures:
                # Arm lockout on the 10th consecutive invalid attempt so the 11th immediately returns 429
                rec.locked_until_mono = now_mono + self._lockout_s
            return None

    def record_success(self, peer_key: str) -> None:
        now_mono = self._clock()
        with self._lock:
            rec = self._peers.get(peer_key)
            if rec is not None and rec.locked_until_mono <= now_mono:
                self._peers.pop(peer_key, None)


class EdgeAuthGuard:
    """Dual authentication guard for pre-body Bearer and X-Edge-Session-Id headers."""

    def __init__(
        self,
        *,
        expected_bearer_token: str,
        expected_session_id: str,
        server_token: str,
        limiter: BruteForceLimiter | None = None,
    ) -> None:
        if not _is_printable_token(expected_bearer_token):
            raise ValueError("expected_bearer_token must be non-empty printable ASCII without spaces")
        if not _is_clean_header_id(expected_session_id):
            raise ValueError("expected_session_id must be non-empty clean ASCII (<=64 chars)")
        if not _is_printable_token(server_token):
            raise ValueError("server_token must be non-empty printable ASCII without spaces")

        self._expected_bearer = expected_bearer_token
        self._expected_session_id = expected_session_id
        self._server_token = server_token
        self._limiter = limiter if limiter is not None else BruteForceLimiter()

    @property
    def server_token(self) -> str:
        return self._server_token

    @property
    def expected_session_id(self) -> str:
        return self._expected_session_id

    def verify_authorization_header(
        self,
        authorization_header: str | None,
        *,
        peer_key: str,
    ) -> AuthDecision:
        """Verify Authorization: Bearer in constant time before any request body read.

        Valid Bearer tokens remain immune to peer-IP brute-force lockouts so a rogue
        loopback process cannot self-DoS legitimate local station clients, while
        invalid/missing tokens continue to receive HTTP 429 throughout the lockout window.
        """
        candidate = extract_bearer_token(authorization_header)
        ok = verify_constant_time_token(candidate, self._expected_bearer)
        if ok:
            self._limiter.record_success(peer_key)
            return AuthDecision(allowed=True, http_status=200, reason="ok")

        retry_after = self._limiter.check_lockout(peer_key)
        if retry_after is not None:
            return AuthDecision(
                allowed=False,
                http_status=429,
                reason="too_many_auth_failures",
                retry_after_s=retry_after,
            )

        self._limiter.record_failure(peer_key)
        return AuthDecision(
            allowed=False,
            http_status=401,
            reason="missing_or_invalid_bearer_token",
        )

    def verify_session_header(self, session_header: str | None) -> bool:
        """Verify X-Edge-Session-Id header against the pinned session ID in constant time."""
        if not _is_clean_header_id(session_header):
            hmac.compare_digest(_DUMMY_SHA256, _DUMMY_SHA256)
            return False
        assert isinstance(session_header, str)
        prov_digest = hashlib.sha256(session_header.encode("utf-8")).digest()
        exp_digest = hashlib.sha256(self._expected_session_id.encode("utf-8")).digest()
        return hmac.compare_digest(prov_digest, exp_digest) and hmac.compare_digest(
            session_header.encode("utf-8"),
            self._expected_session_id.encode("utf-8"),
        )
