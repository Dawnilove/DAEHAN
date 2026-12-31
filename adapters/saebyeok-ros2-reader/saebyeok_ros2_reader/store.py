# SPDX-License-Identifier: Apache-2.0
"""In-memory telemetry state accumulator with dirty tracking, TTL evaluation, and event rings."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import os
import threading
import time
from typing import Any

from .summarize import sanitize_payload
from .topics import ALLOWED_TOPICS, TopicSpec, validate_topic


def default_mono_ms() -> float:
    return time.monotonic_ns() / 1_000_000.0


def default_wall_s() -> float:
    return time.time()


@dataclass(slots=True)
class _LatestTopicSlot:
    spec: TopicSpec
    seq: int = 0
    last_rx_mono_ms: float | None = None
    last_rx_wall_s: float | None = None
    data: Any = None


@dataclass(slots=True)
class _EventRingSlot:
    spec: TopicSpec
    total_received: int = 0
    last_rx_mono_ms: float | None = None
    last_rx_wall_s: float | None = None
    events: deque[dict[str, Any]] = field(default_factory=deque)


class TelemetryStore:
    """Thread-safe telemetry store tracking dirty state for deadline-bounded snapshot flushes."""

    def __init__(
        self,
        *,
        clock_mono_ms: Callable[[], float] = default_mono_ms,
        clock_wall_s: Callable[[], float] = default_wall_s,
    ) -> None:
        self._clock_mono_ms = clock_mono_ms
        self._clock_wall_s = clock_wall_s
        self._lock = threading.Lock()
        self._dirty = False
        self._latest_slots: dict[str, _LatestTopicSlot] = {}
        self._ring_slots: dict[str, _EventRingSlot] = {}
        for topic, spec in ALLOWED_TOPICS.items():
            if spec.ring_buffer_max is not None:
                self._ring_slots[topic] = _EventRingSlot(
                    spec=spec,
                    events=deque(maxlen=spec.ring_buffer_max),
                )
            else:
                self._latest_slots[topic] = _LatestTopicSlot(spec=spec)

    @property
    def is_dirty(self) -> bool:
        with self._lock:
            return self._dirty

    def mark_dirty(self) -> None:
        with self._lock:
            self._dirty = True

    def take_dirty(self) -> bool:
        with self._lock:
            was_dirty = self._dirty
            self._dirty = False
            return was_dirty

    def ingest_message(
        self,
        topic: str,
        payload: Any,
        *,
        received_mono_ms: float | None = None,
        received_wall_s: float | None = None,
    ) -> None:
        """Record an incoming sample from a whitelisted topic and mark the store dirty."""
        spec = validate_topic(topic)
        rx_mono = (
            float(received_mono_ms)
            if received_mono_ms is not None
            else float(self._clock_mono_ms())
        )
        rx_wall = (
            float(received_wall_s)
            if received_wall_s is not None
            else float(self._clock_wall_s())
        )
        sanitized = sanitize_payload(payload, topic_spec=spec)

        with self._lock:
            self._dirty = True
            if spec.ring_buffer_max is not None:
                ring_slot = self._ring_slots[spec.topic]
                ring_slot.total_received += 1
                ring_slot.last_rx_mono_ms = rx_mono
                ring_slot.last_rx_wall_s = rx_wall
                ring_slot.events.append(
                    {
                        "seq": ring_slot.total_received,
                        "rx_mono_ms": round(rx_mono, 3),
                        "rx_wall_s": round(rx_wall, 6),
                        "tainted": True,
                        "data": sanitized,
                    }
                )
                return

            slot = self._latest_slots[spec.topic]
            slot.seq += 1
            slot.last_rx_mono_ms = rx_mono
            slot.last_rx_wall_s = rx_wall
            slot.data = sanitized

    def is_topic_stale(self, topic: str, *, now_mono_ms: float | None = None) -> bool:
        """Evaluate station TTL staleness for a whitelisted topic."""
        spec = validate_topic(topic)
        now_ms = (
            float(now_mono_ms)
            if now_mono_ms is not None
            else float(self._clock_mono_ms())
        )
        with self._lock:
            if spec.ring_buffer_max is not None:
                ring_slot = self._ring_slots[spec.topic]
                return ring_slot.total_received == 0
            slot = self._latest_slots[spec.topic]
            if slot.last_rx_mono_ms is None or spec.ttl_ms is None:
                return True
            age_ms = max(0.0, now_ms - slot.last_rx_mono_ms)
            return age_ms > float(spec.ttl_ms)

    def build_snapshot(
        self,
        *,
        node_name: str,
        verified_env: Mapping[str, str],
        subscribed_topics: tuple[str, ...],
        now_mono_ms: float | None = None,
    ) -> dict[str, Any]:
        """Construct a JSON-serializable state snapshot from accumulated slots."""
        now_ms = (
            float(now_mono_ms)
            if now_mono_ms is not None
            else float(self._clock_mono_ms())
        )
        now_wall = float(self._clock_wall_s())
        topics_out: dict[str, Any] = {}

        with self._lock:
            for topic, spec in ALLOWED_TOPICS.items():
                if spec.ring_buffer_max is not None:
                    ring_slot = self._ring_slots[topic]
                    received = ring_slot.total_received > 0
                    topics_out[topic] = {
                        "key": spec.key,
                        "ring_capacity": spec.ring_buffer_max,
                        "count": len(ring_slot.events),
                        "total_received": ring_slot.total_received,
                        "received": received,
                        "stale": not received,
                        "last_rx_mono_ms": (
                            round(ring_slot.last_rx_mono_ms, 3)
                            if ring_slot.last_rx_mono_ms is not None
                            else None
                        ),
                        "last_rx_wall_s": (
                            round(ring_slot.last_rx_wall_s, 6)
                            if ring_slot.last_rx_wall_s is not None
                            else None
                        ),
                        "tainted": True,
                        "events": list(ring_slot.events),
                    }
                else:
                    slot = self._latest_slots[topic]
                    received = slot.last_rx_mono_ms is not None
                    if received and slot.last_rx_mono_ms is not None and spec.ttl_ms is not None:
                        age_ms: float | None = max(0.0, now_ms - slot.last_rx_mono_ms)
                        stale = age_ms > float(spec.ttl_ms)
                    else:
                        age_ms = None
                        stale = True
                    topics_out[topic] = {
                        "key": spec.key,
                        "ttl_ms": spec.ttl_ms,
                        "seq": slot.seq,
                        "received": received,
                        "stale": stale,
                        "age_ms": round(age_ms, 3) if age_ms is not None else None,
                        "last_rx_mono_ms": (
                            round(slot.last_rx_mono_ms, 3)
                            if slot.last_rx_mono_ms is not None
                            else None
                        ),
                        "last_rx_wall_s": (
                            round(slot.last_rx_wall_s, 6)
                            if slot.last_rx_wall_s is not None
                            else None
                        ),
                        "tainted": True,
                        "data": slot.data,
                    }

        return {
            "schema_version": 1,
            "node_name": node_name,
            "pid": os.getpid(),
            "generated_mono_ms": round(now_ms, 3),
            "generated_wall_s": round(now_wall, 6),
            "environment": dict(verified_env),
            "publishers_count": 0,
            "inbound_command_sockets": 0,
            "subscribed_topics": list(subscribed_topics),
            "topics": topics_out,
        }
