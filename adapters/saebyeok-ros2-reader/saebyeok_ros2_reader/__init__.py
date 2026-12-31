# SPDX-License-Identifier: Apache-2.0
"""Read-only ROS 2 telemetry reader package for SAEBYEOK."""
from __future__ import annotations

from .readonly_guard import (
    REQUIRED_ROS2_ENV,
    ReadOnlyNode,
    ReadOnlyViolationError,
    Ros2EnvironmentError,
    verify_ros2_environment,
)
from .snapshot_writer import (
    DEFAULT_RUNTIME_SUBDIR,
    AtomicSnapshotWriter,
    resolve_snapshot_path,
)
from .store import TelemetryStore
from .summarize import sanitize_payload, summarize_compressed_image
from .topics import (
    ALLOWED_TOPICS,
    FROZEN_TOPIC_WHITELIST,
    TopicSpec,
    TopicWhitelistError,
    validate_topic,
)

__all__ = [
    "ALLOWED_TOPICS",
    "AtomicSnapshotWriter",
    "DEFAULT_RUNTIME_SUBDIR",
    "FROZEN_TOPIC_WHITELIST",
    "REQUIRED_ROS2_ENV",
    "ReadOnlyNode",
    "ReadOnlyViolationError",
    "Ros2EnvironmentError",
    "Ros2SnapshotReader",
    "TelemetryStore",
    "TopicSpec",
    "TopicWhitelistError",
    "resolve_snapshot_path",
    "sanitize_payload",
    "summarize_compressed_image",
    "validate_topic",
    "verify_ros2_environment",
]


def __getattr__(name: str) -> object:
    if name == "Ros2SnapshotReader":
        from .reader import Ros2SnapshotReader

        return Ros2SnapshotReader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
