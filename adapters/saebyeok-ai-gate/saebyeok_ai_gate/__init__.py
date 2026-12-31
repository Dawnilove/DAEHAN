# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU 10 Hz AI gate heartbeat daemon and chrony (< 10 ms) clock guard."""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from saebyeok_ai_gate.clock_guard import (
        DEFAULT_CHRONY_MONITOR_INTERVAL_S,
        DEFAULT_MAX_CLOCK_BOUND_MS,
        EXIT_CLOCK_UNSYNCED,
        ChronyCheckResult,
        ChronyGateError,
        ChronyParseError,
        ChronyRuntimeMonitor,
        ChronyTrackingRecord,
        check_chrony_sync,
        evaluate_chrony_gate,
        parse_chrony_tracking_csv,
    )
    from saebyeok_ai_gate.heartbeat_daemon import (
        DEFAULT_HEARTBEAT_HZ,
        DEFAULT_HEARTBEAT_PERIOD_S,
        DEFAULT_ROS2_TOPIC,
        DEFAULT_SOURCE_ID,
        EXIT_LIVE_TOPIC_FORBIDDEN,
        LIVE_SAFETY_TOPIC_PREFIX,
        UINT32_MAX,
        AtomicBool,
        GpuContaminationError,
        HeartbeatDaemon,
        HeartbeatGenerator,
        HeartbeatSample,
        HeartbeatTransport,
        InMemoryTransport,
        LiveSafetyTopicForbiddenError,
        NullTransport,
        Ros2RclpyTransport,
        validate_heartbeat_topic,
        verify_zero_gpu_contamination,
    )
    from saebyeok_ai_gate.llm_probe import (
        LlmProbeConfigError,
        build_http_llm_health_probe,
    )

_CLOCK_EXPORTS = frozenset({
    "ChronyCheckResult",
    "ChronyGateError",
    "ChronyParseError",
    "ChronyRuntimeMonitor",
    "ChronyTrackingRecord",
    "DEFAULT_CHRONY_MONITOR_INTERVAL_S",
    "DEFAULT_MAX_CLOCK_BOUND_MS",
    "EXIT_CLOCK_UNSYNCED",
    "check_chrony_sync",
    "evaluate_chrony_gate",
    "parse_chrony_tracking_csv",
})

_DAEMON_EXPORTS = frozenset({
    "AtomicBool",
    "DEFAULT_HEARTBEAT_HZ",
    "DEFAULT_HEARTBEAT_PERIOD_S",
    "DEFAULT_ROS2_TOPIC",
    "DEFAULT_SOURCE_ID",
    "EXIT_LIVE_TOPIC_FORBIDDEN",
    "GpuContaminationError",
    "HeartbeatDaemon",
    "HeartbeatGenerator",
    "HeartbeatSample",
    "HeartbeatTransport",
    "InMemoryTransport",
    "LIVE_SAFETY_TOPIC_PREFIX",
    "LiveSafetyTopicForbiddenError",
    "NullTransport",
    "Ros2RclpyTransport",
    "UINT32_MAX",
    "validate_heartbeat_topic",
    "verify_zero_gpu_contamination",
})

_PROBE_EXPORTS = frozenset({
    "LlmProbeConfigError",
    "build_http_llm_health_probe",
})

__all__ = sorted(_CLOCK_EXPORTS | _DAEMON_EXPORTS | _PROBE_EXPORTS)


def __getattr__(name: str) -> object:
    if name in _CLOCK_EXPORTS:
        mod = importlib.import_module("saebyeok_ai_gate.clock_guard")
        return getattr(mod, name)
    if name in _DAEMON_EXPORTS:
        mod = importlib.import_module("saebyeok_ai_gate.heartbeat_daemon")
        return getattr(mod, name)
    if name in _PROBE_EXPORTS:
        mod = importlib.import_module("saebyeok_ai_gate.llm_probe")
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

