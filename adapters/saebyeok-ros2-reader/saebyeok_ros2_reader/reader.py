#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unidirectional ROS 2 telemetry snapshot reader with 200ms (5 Hz) dirty-deadline flushing."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from pathlib import Path
import signal
import time
from typing import Any

from .readonly_guard import (
    ReadOnlyNode,
    create_live_readonly_node,
    verify_ros2_environment,
)
from .snapshot_writer import (
    DEFAULT_RUNTIME_SUBDIR,
    AtomicSnapshotWriter,
    resolve_snapshot_path,
)
from .store import TelemetryStore, default_mono_ms, default_wall_s
from .summarize import sanitize_payload, summarize_compressed_image
from .topics import ALLOWED_TOPICS, validate_topic

DEFAULT_FLUSH_INTERVAL_MS = 200
DEFAULT_KEEPALIVE_INTERVAL_MS = 1000


class Ros2SnapshotReader:
    """Coordinates whitelisted ROS 2 subscriptions, `TelemetryStore`, and `AtomicSnapshotWriter`."""

    def __init__(
        self,
        *,
        node: ReadOnlyNode | None = None,
        snapshot_path: Path | str | None = None,
        env: Mapping[str, str] | None = None,
        hard_exit: bool = False,
        clock_mono_ms: Callable[[], float] = default_mono_ms,
        clock_wall_s: Callable[[], float] = default_wall_s,
        flush_interval_ms: int = DEFAULT_FLUSH_INTERVAL_MS,
        keepalive_interval_ms: int = DEFAULT_KEEPALIVE_INTERVAL_MS,
    ) -> None:
        if flush_interval_ms <= 0:
            raise ValueError("flush_interval_ms must be positive")
        if keepalive_interval_ms < flush_interval_ms:
            keepalive_interval_ms = flush_interval_ms

        self._verified_env = verify_ros2_environment(env)
        self._node = (
            node
            if node is not None
            else ReadOnlyNode(
                "saebyeok_ros2_reader",
                hard_exit=hard_exit,
                verify_env=True,
                env=self._verified_env,
            )
        )
        self._clock_mono_ms = clock_mono_ms
        self._clock_wall_s = clock_wall_s
        self._flush_interval_ms = float(flush_interval_ms)
        self._keepalive_interval_ms = float(keepalive_interval_ms)
        self._last_flush_mono_ms: float | None = None

        self._store = TelemetryStore(
            clock_mono_ms=clock_mono_ms,
            clock_wall_s=clock_wall_s,
        )
        resolved_target = resolve_snapshot_path(snapshot_path, env=env)
        self._writer = AtomicSnapshotWriter(resolved_target, fsync_on_write=False)

    @property
    def node(self) -> ReadOnlyNode:
        return self._node

    @property
    def store(self) -> TelemetryStore:
        return self._store

    @property
    def writer(self) -> AtomicSnapshotWriter:
        return self._writer

    @property
    def snapshot_path(self) -> Path:
        return self._writer.target_path

    @property
    def is_dirty(self) -> bool:
        return self._store.is_dirty

    def register_subscription(
        self,
        topic: str,
        msg_type: Any,
        qos_profile: Any = 10,
    ) -> Any:
        """Bind a whitelisted topic on `ReadOnlyNode` directly to `ingest_message`."""
        spec = validate_topic(topic)

        def _on_msg(msg: Any) -> None:
            self.ingest_message(spec.topic, msg)

        return self._node.create_subscription(msg_type, spec.topic, _on_msg, qos_profile)

    def ingest_message(
        self,
        topic: str,
        payload: Any,
        *,
        received_mono_ms: float | None = None,
        received_wall_s: float | None = None,
    ) -> None:
        """Record an incoming telemetry sample from one of the 9 whitelisted topics."""
        self._store.ingest_message(
            topic,
            payload,
            received_mono_ms=received_mono_ms,
            received_wall_s=received_wall_s,
        )

    def is_topic_stale(self, topic: str, *, now_mono_ms: float | None = None) -> bool:
        """Evaluate station TTL staleness for a whitelisted topic."""
        return self._store.is_topic_stale(topic, now_mono_ms=now_mono_ms)

    def build_snapshot(self, *, now_mono_ms: float | None = None) -> dict[str, Any]:
        """Construct the unidirectional JSON-serializable state snapshot."""
        return self._store.build_snapshot(
            node_name=self._node.node_name,
            verified_env=self._verified_env,
            subscribed_topics=self._node.subscribed_topics,
            now_mono_ms=now_mono_ms,
        )

    def write_snapshot(self, *, now_mono_ms: float | None = None) -> Path:
        """Atomically write snapshot immediately and reset dirty/flush deadline markers."""
        now_ms = (
            float(now_mono_ms)
            if now_mono_ms is not None
            else float(self._clock_mono_ms())
        )
        self._store.take_dirty()
        payload_dict = self.build_snapshot(now_mono_ms=now_ms)
        written = self._writer.write(payload_dict)
        self._last_flush_mono_ms = now_ms
        return written

    def flush_if_due(
        self,
        *,
        now_mono_ms: float | None = None,
        force: bool = False,
    ) -> bool:
        """Flush snapshot only when dirty at the 200ms (5 Hz) deadline or 1.0s keepalive."""
        now_ms = (
            float(now_mono_ms)
            if now_mono_ms is not None
            else float(self._clock_mono_ms())
        )
        if force or self._last_flush_mono_ms is None:
            self.write_snapshot(now_mono_ms=now_ms)
            return True

        elapsed_ms = now_ms - self._last_flush_mono_ms
        if elapsed_ms < self._flush_interval_ms:
            return False

        if self._store.is_dirty or elapsed_ms >= self._keepalive_interval_ms:
            self.write_snapshot(now_mono_ms=now_ms)
            return True
        return False


def _build_topic_qos(spec_topic: str) -> Any:
    spec = validate_topic(spec_topic)
    try:
        from rclpy.qos import QoSProfile, ReliabilityPolicy  # type: ignore[import-not-found]

        policy = (
            ReliabilityPolicy.BEST_EFFORT
            if spec.qos_best_effort
            else ReliabilityPolicy.RELIABLE
        )
        return QoSProfile(depth=spec.qos_depth, reliability=policy)
    except ImportError:
        return spec.qos_depth


def _discover_and_bind_live_topics(reader: Ros2SnapshotReader, raw_node: Any) -> None:
    """Discover currently advertised whitelisted topics and bind subscriptions."""
    from rosidl_runtime_py.utilities import get_message  # type: ignore[import-not-found]

    already = set(reader.node.subscribed_topics)
    for topic_name, type_names in raw_node.get_topic_names_and_types():
        if topic_name not in ALLOWED_TOPICS or topic_name in already or not type_names:
            continue
        try:
            msg_cls = get_message(type_names[0])
        except Exception:
            continue
        reader.register_subscription(topic_name, msg_cls, _build_topic_qos(topic_name))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SAEBYEOK Read-Only ROS 2 Telemetry Snapshot Reader"
    )
    parser.add_argument(
        "--snapshot-path",
        "--output",
        dest="snapshot_path",
        type=Path,
        default=None,
        help=(
            f"Override output path (defaults to $XDG_RUNTIME_DIR/{DEFAULT_RUNTIME_SUBDIR}/ros2_state.json "
            f"or /run/{DEFAULT_RUNTIME_SUBDIR}/ros2_state.json)"
        ),
    )
    parser.add_argument(
        "--flush-interval-ms",
        type=int,
        default=DEFAULT_FLUSH_INTERVAL_MS,
        help=f"Minimum dirty-snapshot flush interval in milliseconds (default: {DEFAULT_FLUSH_INTERVAL_MS} = 5 Hz cap)",
    )
    parser.add_argument(
        "--keepalive-interval-ms",
        type=int,
        default=DEFAULT_KEEPALIVE_INTERVAL_MS,
        help=f"Idle keepalive snapshot interval in milliseconds (default: {DEFAULT_KEEPALIVE_INTERVAL_MS})",
    )
    parser.add_argument(
        "--hard-trap",
        action="store_true",
        help="Enable os._exit(77) hard process termination on any actuation violation",
    )
    parser.add_argument(
        "--dry-run-once",
        action="store_true",
        help="Verify environment, write one atomic snapshot, and exit 0",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.flush_interval_ms <= 0:
        raise ValueError("--flush-interval-ms must be positive")
    if args.keepalive_interval_ms <= 0:
        raise ValueError("--keepalive-interval-ms must be positive")

    if args.dry_run_once:
        reader = Ros2SnapshotReader(
            snapshot_path=args.snapshot_path,
            hard_exit=args.hard_trap,
            flush_interval_ms=args.flush_interval_ms,
            keepalive_interval_ms=args.keepalive_interval_ms,
        )
        reader.write_snapshot()
        return 0

    import rclpy  # type: ignore[import-not-found]

    stop_requested = False

    def _handle_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    rclpy.init()
    ro_node: ReadOnlyNode | None = None
    try:
        ro_node = create_live_readonly_node(
            "saebyeok_ros2_reader",
            hard_exit=True,
        )
        reader = Ros2SnapshotReader(
            node=ro_node,
            snapshot_path=args.snapshot_path,
            hard_exit=True,
            flush_interval_ms=args.flush_interval_ms,
            keepalive_interval_ms=args.keepalive_interval_ms,
        )
        reader.flush_if_due(force=True)

        flush_s = args.flush_interval_ms / 1000.0
        next_flush_mono = time.monotonic() + flush_s
        next_discover_mono = 0.0
        raw_backend = ro_node.raw_backend_node

        while rclpy.ok() and not stop_requested:
            now_mono = time.monotonic()
            if raw_backend is not None and now_mono >= next_discover_mono:
                _discover_and_bind_live_topics(reader, raw_backend)
                next_discover_mono = now_mono + 2.0

            wait_s = max(0.0, min(next_flush_mono, next_discover_mono) - time.monotonic())
            if raw_backend is not None:
                rclpy.spin_once(raw_backend, timeout_sec=min(wait_s, flush_s))
            else:
                time.sleep(min(wait_s, flush_s))

            if time.monotonic() >= next_flush_mono:
                try:
                    reader.flush_if_due()
                except OSError:
                    reader.writer.record_write_error()
                next_flush_mono = time.monotonic() + flush_s
    finally:
        if ro_node is not None:
            ro_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


__all__ = [
    "DEFAULT_FLUSH_INTERVAL_MS",
    "DEFAULT_KEEPALIVE_INTERVAL_MS",
    "Ros2SnapshotReader",
    "build_arg_parser",
    "main",
    "resolve_snapshot_path",
    "sanitize_payload",
    "summarize_compressed_image",
]


if __name__ == "__main__":
    raise SystemExit(main())
