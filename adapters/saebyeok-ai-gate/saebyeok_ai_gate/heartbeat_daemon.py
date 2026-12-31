# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU 10.0 Hz (100.0 ms) AI gate heartbeat daemon (`saebyeok-ai-gate`).

Invariants enforced at startup and throughout process lifetime:
  1. Zero GPU/ML dependencies: self-audits `/proc/self/maps` and `sys.modules`
     to guarantee zero `libcuda` / `libnvidia` / ML runtime presence.
  2. Drift-free 10.0 Hz monotonic deadline loop emitting monotonic `uint32` `seq`
     and `source_id="ai_gate"` (`/saebyeok/ai_gate/heartbeat` by default; live
     `/robot/*` safety topics require explicit `--allow-live-safety-topic`).
  3. Fault isolation: `AtomicBool(gate_core_healthy)` is strictly decoupled from
     `AtomicBool(llm_engine_healthy)` so resident LLM engine OOM, restart,
     or hang never stalls or drops a single 10 Hz heartbeat tick.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import sys
import threading
import time
from typing import Callable, Mapping, Protocol, Sequence

from saebyeok_ai_gate.clock_guard import (
    DEFAULT_CHRONY_MONITOR_INTERVAL_S,
    DEFAULT_MAX_CLOCK_BOUND_MS,
    ChronyCheckResult,
    ChronyRuntimeMonitor,
)
from saebyeok_ai_gate.llm_probe import (
    LlmProbeConfigError,
    build_http_llm_health_probe,
)

DEFAULT_SOURCE_ID = "ai_gate"
DEFAULT_HEARTBEAT_HZ = 10.0
DEFAULT_HEARTBEAT_PERIOD_S = 0.1
DEFAULT_HEARTBEAT_PERIOD_NS = 100_000_000
DEFAULT_ROS2_TOPIC = "/saebyeok/ai_gate/heartbeat"
LIVE_SAFETY_TOPIC_PREFIX = "/robot/"
EXIT_LIVE_TOPIC_FORBIDDEN = 78
PUBLISH_STALL_NS = 1_000_000_000
DEFAULT_LLM_PROBE_INTERVAL_S = 2.0
UINT32_MAX = 0xFFFF_FFFF
NANOSECONDS_PER_SECOND = 1_000_000_000

FORBIDDEN_SHARED_OBJECTS: tuple[str, ...] = (
    "libcuda",
    "libnvidia",
    "libcudart",
    "libcublas",
    "libnvinfer",
)

FORBIDDEN_MODULE_PREFIXES: tuple[str, ...] = (
    "torch",
    "onnxruntime",
    "tensorrt",
    "pycuda",
    "cupy",
)


class GpuContaminationError(RuntimeError):
    """Raised if any GPU driver library or ML runtime is mapped into the daemon."""


class LiveSafetyTopicForbiddenError(PermissionError):
    """Raised when targeting `/robot/*` without `--allow-live-safety-topic`."""


def validate_heartbeat_topic(
    topic: str,
    *,
    allow_live_safety_topic: bool = False,
) -> str:
    """Enforce isolated default topic and fail closed on live `/robot/*` topics."""
    if not isinstance(topic, str) or not topic.strip():
        raise LiveSafetyTopicForbiddenError("heartbeat topic must be a non-empty string")
    cleaned = topic.strip()
    if not cleaned.startswith("/") or any(ch.isspace() or ch == "\x00" for ch in cleaned):
        raise LiveSafetyTopicForbiddenError(f"malformed ROS 2 heartbeat topic: {topic!r}")
    normalized_segments = [seg for seg in cleaned.split("/") if seg and seg != "."]
    if ".." in normalized_segments:
        raise LiveSafetyTopicForbiddenError(f"path traversal forbidden in topic: {topic!r}")
    canonical = "/" + "/".join(normalized_segments)
    live_prefix = os.environ.get("SAEBYEOK_LIVE_SAFETY_PREFIX", LIVE_SAFETY_TOPIC_PREFIX).strip() or LIVE_SAFETY_TOPIC_PREFIX
    live_root = live_prefix.rstrip("/")
    if (
        canonical == live_root
        or canonical.startswith(live_root + "/")
    ) and not allow_live_safety_topic:
        raise LiveSafetyTopicForbiddenError(
            f"live safety topic {canonical!r} refused without explicit --allow-live-safety-topic"
        )
    return canonical


class AtomicBool:
    """Thread-safe boolean cell providing explicit load/store/compare_exchange semantics."""

    def __init__(self, initial: bool = True) -> None:
        self._lock = threading.Lock()
        self._value = bool(initial)

    def load(self) -> bool:
        with self._lock:
            return self._value

    def store(self, value: bool) -> None:
        with self._lock:
            self._value = bool(value)

    def compare_exchange(self, expected: bool, desired: bool) -> bool:
        with self._lock:
            if self._value is bool(expected):
                self._value = bool(desired)
                return True
            return False

    def __bool__(self) -> bool:
        return self.load()

    def __repr__(self) -> str:
        return f"AtomicBool({self.load()!r})"


def verify_zero_gpu_contamination(
    *,
    maps_path: str | Path = "/proc/self/maps",
    maps_text: str | None = None,
    loaded_modules: Mapping[str, object] | None = None,
) -> None:
    """Self-verify that zero GPU libraries or ML packages exist in this process."""
    modules = sys.modules if loaded_modules is None else loaded_modules
    for mod_name in list(modules.keys()):
        lowered_mod = mod_name.lower()
        for prefix in FORBIDDEN_MODULE_PREFIXES:
            if lowered_mod == prefix or lowered_mod.startswith(f"{prefix}."):
                raise GpuContaminationError(
                    f"forbidden ML/GPU Python module loaded in heartbeat daemon: {mod_name!r}"
                )

    content = maps_text
    if content is None:
        path_obj = Path(maps_path)
        if path_obj.exists():
            content = path_obj.read_text(encoding="utf-8", errors="replace")
        else:
            content = ""

    for lineno, line in enumerate(content.splitlines(), start=1):
        lowered_line = line.lower()
        for token in FORBIDDEN_SHARED_OBJECTS:
            if token in lowered_line:
                raise GpuContaminationError(
                    f"forbidden GPU shared object {token!r} mapped at {maps_path}:{lineno}: {line.strip()}"
                )


@dataclass(frozen=True)
class HeartbeatSample:
    """Single 10 Hz heartbeat wire payload (`stamp`, `seq`, `source_id`, `mono_ns`)."""

    stamp_sec: int
    stamp_nanosec: int
    seq: int
    source_id: str
    mono_ns: int

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


class HeartbeatGenerator:
    """Monotonic `uint32` sequence generator wrapping `0xFFFF_FFFF -> 1`."""

    def __init__(self, source_id: str = DEFAULT_SOURCE_ID) -> None:
        if not source_id or not isinstance(source_id, str):
            raise ValueError("source_id must be a non-empty string")
        self.source_id = source_id
        self._seq = 0

    @property
    def current_seq(self) -> int:
        return self._seq

    def next_sample(
        self,
        *,
        wall_ns: int | None = None,
        mono_ns: int | None = None,
    ) -> HeartbeatSample:
        now_wall_ns = time.time_ns() if wall_ns is None else int(wall_ns)
        now_mono_ns = time.monotonic_ns() if mono_ns is None else int(mono_ns)
        if now_wall_ns < 0:
            now_wall_ns = 0
        stamp_sec, stamp_nanosec = divmod(now_wall_ns, NANOSECONDS_PER_SECOND)
        self._seq = 1 if self._seq >= UINT32_MAX else self._seq + 1
        return HeartbeatSample(
            stamp_sec=int(stamp_sec),
            stamp_nanosec=int(stamp_nanosec),
            seq=self._seq,
            source_id=self.source_id,
            mono_ns=now_mono_ns,
        )


class HeartbeatTransport(Protocol):
    """Injectable transport abstraction decoupling timing logic from ROS 2 middleware."""

    def publish(self, sample: HeartbeatSample) -> None:
        """Emit a single heartbeat sample."""

    def close(self) -> None:
        """Release any underlying transport resources."""


class NullTransport:
    """Zero-op transport for dry-run verification."""

    def publish(self, sample: HeartbeatSample) -> None:
        _ = sample

    def close(self) -> None:
        return None


class JsonLinesTransport:
    """Line-buffered JSON transport writing each heartbeat to a file-like stream."""

    def __init__(self, stream: object | None = None) -> None:
        self._stream = sys.stdout if stream is None else stream

    def publish(self, sample: HeartbeatSample) -> None:
        write_fn = getattr(self._stream, "write", None)
        flush_fn = getattr(self._stream, "flush", None)
        if callable(write_fn):
            write_fn(json.dumps(sample.to_dict(), sort_keys=True) + "\n")
        if callable(flush_fn):
            flush_fn()

    def close(self) -> None:
        return None


class InMemoryTransport:
    """Thread-safe in-memory transport for deterministic unit testing and jitter measurement."""

    def __init__(
        self,
        on_publish: Callable[[HeartbeatSample], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._samples: list[HeartbeatSample] = []
        self._closed = False
        self._on_publish = on_publish

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def snapshot(self) -> list[HeartbeatSample]:
        with self._lock:
            return list(self._samples)

    def count(self) -> int:
        with self._lock:
            return len(self._samples)

    def intervals_ms(self) -> list[float]:
        samples = self.snapshot()
        return [
            (samples[idx].mono_ns - samples[idx - 1].mono_ns) / 1_000_000.0
            for idx in range(1, len(samples))
        ]

    def publish(self, sample: HeartbeatSample) -> None:
        with self._lock:
            self._samples.append(sample)
        if self._on_publish is not None:
            self._on_publish(sample)

    def close(self) -> None:
        with self._lock:
            self._closed = True


class Ros2RclpyTransport:
    """ROS 2 publisher transport emitting `Heartbeat` messages on the configured topic."""

    def __init__(
        self,
        *,
        topic: str = DEFAULT_ROS2_TOPIC,
        node_name: str = "saebyeok_ai_gate",
        qos_depth: int = 5,
    ) -> None:
        msg_pkg = os.environ.get("SAEBYEOK_HEARTBEAT_MSG_PKG", "saebyeok_msgs.msg").strip() or "saebyeok_msgs.msg"
        try:
            rclpy_mod = importlib.import_module("rclpy")
            qos_mod = importlib.import_module("rclpy.qos")
            hb_msgs_mod = importlib.import_module(msg_pkg)
        except ImportError as exc:  # pragma: no cover - requires live ROS 2 environment
            raise RuntimeError(
                f"ROS 2 rclpy and {msg_pkg} are required for Ros2RclpyTransport"
            ) from exc

        self._rclpy = rclpy_mod
        self._heartbeat_cls = getattr(hb_msgs_mod, "Heartbeat")
        self._owns_context = not bool(rclpy_mod.ok())
        if self._owns_context:
            rclpy_mod.init()

        qos_profile = qos_mod.QoSProfile(
            depth=int(qos_depth),
            reliability=qos_mod.ReliabilityPolicy.RELIABLE,
        )
        self._node = rclpy_mod.create_node(node_name)
        self._publisher = self._node.create_publisher(
            self._heartbeat_cls,
            topic,
            qos_profile,
        )

    def publish(self, sample: HeartbeatSample) -> None:  # pragma: no cover - live ROS 2 path
        msg = self._heartbeat_cls()
        msg.stamp.sec = int(sample.stamp_sec)
        msg.stamp.nanosec = int(sample.stamp_nanosec)
        msg.seq = int(sample.seq)
        msg.source_id = str(sample.source_id)
        self._publisher.publish(msg)
        self._rclpy.spin_once(self._node, timeout_sec=0.0)

    def close(self) -> None:  # pragma: no cover - live ROS 2 path
        try:
            self._node.destroy_node()
        finally:
            if self._owns_context and self._rclpy.ok():
                self._rclpy.shutdown()


class SdNotifier:
    """Minimal pure-stdlib systemd `NOTIFY_SOCKET` client (`READY=1` / `WATCHDOG=1`)."""

    def __init__(self, notify_socket: str | None = None) -> None:
        raw_addr = os.environ.get("NOTIFY_SOCKET", "") if notify_socket is None else notify_socket
        if raw_addr.startswith("@"):
            raw_addr = "\0" + raw_addr[1:]
        self._address = raw_addr

    @property
    def enabled(self) -> bool:
        return bool(self._address)

    def notify(self, state: str) -> bool:
        if not self._address:
            return False
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
                sock.sendto(state.encode("utf-8"), self._address)
            return True
        except OSError:
            return False


class HeartbeatDaemon:
    """10.0 Hz pure-CPU heartbeat daemon isolated from resident LLM engine faults."""

    def __init__(
        self,
        *,
        transport: HeartbeatTransport,
        hz: float = DEFAULT_HEARTBEAT_HZ,
        source_id: str = DEFAULT_SOURCE_ID,
        gate_core_healthy: AtomicBool | None = None,
        llm_engine_healthy: AtomicBool | None = None,
        llm_health_probe: Callable[[], bool] | None = None,
        llm_probe_interval_s: float = DEFAULT_LLM_PROBE_INTERVAL_S,
        chrony_monitor: ChronyRuntimeMonitor | None = None,
        sd_notifier: SdNotifier | None = None,
        verify_gpu_on_init: bool = True,
    ) -> None:
        if not isinstance(hz, (int, float)) or isinstance(hz, bool) or not math.isfinite(hz) or hz <= 0.0:
            raise ValueError(f"hz must be positive finite, got {hz!r}")
        if verify_gpu_on_init:
            verify_zero_gpu_contamination()

        self._transport = transport
        self._hz = float(hz)
        self._period_ns = max(1, int(round(NANOSECONDS_PER_SECOND / self._hz)))
        self._generator = HeartbeatGenerator(source_id=source_id)

        # Decoupled atomic health flags:
        # - gate_core_healthy controls fail-closed heartbeat emission for this gate itself.
        # - llm_engine_healthy tracks resident LLM engine status ONLY (new planning 503), NEVER halting heartbeats.
        self.gate_core_healthy = gate_core_healthy if gate_core_healthy is not None else AtomicBool(True)
        self.llm_engine_healthy = llm_engine_healthy if llm_engine_healthy is not None else AtomicBool(True)

        self._llm_health_probe = llm_health_probe
        self._llm_probe_interval_s = max(0.01, float(llm_probe_interval_s))
        self._chrony_monitor = chrony_monitor
        self._sd_notifier = sd_notifier if sd_notifier is not None else SdNotifier()

        self._stop_event = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._llm_thread: threading.Thread | None = None
        self._stats_lock = threading.Lock()
        self._emitted_ticks = 0
        self._suppressed_ticks = 0
        self._transport_errors = 0
        self._last_ok_ns: int | None = None
        self._last_llm_error: str = ""

    @property
    def hz(self) -> float:
        return self._hz

    @property
    def period_ms(self) -> float:
        return self._period_ns / 1_000_000.0

    @property
    def emitted_ticks(self) -> int:
        with self._stats_lock:
            return self._emitted_ticks

    @property
    def suppressed_ticks(self) -> int:
        with self._stats_lock:
            return self._suppressed_ticks

    @property
    def transport_errors(self) -> int:
        with self._stats_lock:
            return self._transport_errors

    @property
    def last_llm_error(self) -> str:
        with self._stats_lock:
            return self._last_llm_error

    @property
    def latest_clock_status(self) -> ChronyCheckResult | None:
        return None if self._chrony_monitor is None else self._chrony_monitor.latest

    @property
    def last_ok_ns(self) -> int | None:
        with self._stats_lock:
            return self._last_ok_ns

    def report_llm_unhealthy(self, reason: str = "llm_unavailable") -> None:
        """Mark resident LLM engine unhealthy without touching `gate_core_healthy`."""
        changed = self.llm_engine_healthy.compare_exchange(True, False)
        self.llm_engine_healthy.store(False)
        with self._stats_lock:
            self._last_llm_error = str(reason)
        if changed:
            self._sd_notifier.notify("STATUS=llm_healthy=0")

    def report_llm_healthy(self) -> None:
        """Mark resident LLM engine healthy again."""
        changed = self.llm_engine_healthy.compare_exchange(False, True)
        self.llm_engine_healthy.store(True)
        with self._stats_lock:
            self._last_llm_error = ""
        if changed:
            self._sd_notifier.notify("STATUS=llm_healthy=1")

    def emit_once(self) -> HeartbeatSample | None:
        """Execute one heartbeat tick immediately if `gate_core_healthy` is True."""
        if not self.gate_core_healthy.load():
            with self._stats_lock:
                self._suppressed_ticks += 1
            return None

        sample = self._generator.next_sample()
        try:
            self._transport.publish(sample)
        except Exception:  # noqa: BLE001
            with self._stats_lock:
                self._transport_errors += 1
            raise

        ok_ns = time.monotonic_ns()
        with self._stats_lock:
            self._emitted_ticks += 1
            self._last_ok_ns = ok_ns
        return sample

    def run(self, *, max_ticks: int | None = None) -> int:
        """Run the drift-free 10 Hz heartbeat loop synchronously in the calling thread."""
        if max_ticks is not None and max_ticks <= 0:
            raise ValueError(f"max_ticks must be positive when set, got {max_ticks!r}")

        verify_zero_gpu_contamination()

        if self._chrony_monitor is not None:
            self._chrony_monitor.start()
        if self._llm_health_probe is not None:
            self._start_llm_probe_thread()

        ready_notified = False
        next_deadline_ns = time.monotonic_ns()
        last_watchdog_ns = next_deadline_ns
        watchdog_interval_ns = 1_000_000_000  # 1.0s ping for WatchdogSec=3s
        stall_limit_ns = max(PUBLISH_STALL_NS, 3 * self._period_ns)
        ticks_done = 0

        try:
            while not self._stop_event.is_set():
                now_mono_ns = time.monotonic_ns()
                remaining_ns = next_deadline_ns - now_mono_ns
                if remaining_ns > 0:
                    if self._stop_event.wait(remaining_ns / NANOSECONDS_PER_SECOND):
                        break

                published_sample: HeartbeatSample | None = None
                try:
                    published_sample = self.emit_once()
                except Exception:  # noqa: BLE001
                    # Keep loop alive on transient middleware hiccups unless explicitly stopped;
                    # sustained publish failure withholds WATCHDOG=1 so systemd recovers cleanly.
                    pass

                if published_sample is not None and not ready_notified:
                    self._sd_notifier.notify("READY=1")
                    ready_notified = True

                ticks_done += 1
                now_after_ns = time.monotonic_ns()
                if now_after_ns - last_watchdog_ns >= watchdog_interval_ns:
                    last_ok = self.last_ok_ns
                    if (
                        self.gate_core_healthy.load()
                        and last_ok is not None
                        and (now_after_ns - last_ok) < stall_limit_ns
                    ):
                        self._sd_notifier.notify("WATCHDOG=1")
                    last_watchdog_ns = now_after_ns

                if max_ticks is not None and ticks_done >= max_ticks:
                    break

                next_deadline_ns += self._period_ns
                if now_after_ns > next_deadline_ns + self._period_ns:
                    # Resync to next future grid point without catch-up burst on extreme host stall.
                    missed = (now_after_ns - next_deadline_ns) // self._period_ns
                    next_deadline_ns += missed * self._period_ns
        finally:
            self._sd_notifier.notify("STOPPING=1")
            self._stop_event.set()
            self._join_llm_probe_thread()
            if self._chrony_monitor is not None:
                self._chrony_monitor.stop()

        return ticks_done

    def start_background(self, *, max_ticks: int | None = None) -> None:
        """Launch the 10 Hz heartbeat loop on a dedicated high-priority thread."""
        if self._hb_thread is not None and self._hb_thread.is_alive():
            return
        self._stop_event.clear()
        self._hb_thread = threading.Thread(
            target=self.run,
            kwargs={"max_ticks": max_ticks},
            name="saebyeok-ai-gate-10hz",
            daemon=True,
        )
        self._hb_thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        """Signal the daemon to stop and join background threads cleanly."""
        self._stop_event.set()
        hb_thread = self._hb_thread
        if hb_thread is not None and hb_thread.is_alive():
            hb_thread.join(timeout=timeout_s)
        self._hb_thread = None
        self._join_llm_probe_thread(timeout_s=timeout_s)
        if self._chrony_monitor is not None:
            self._chrony_monitor.stop(timeout_s=timeout_s)
        self._transport.close()

    def _start_llm_probe_thread(self) -> None:
        if self._llm_thread is not None and self._llm_thread.is_alive():
            return
        self._llm_thread = threading.Thread(
            target=self._run_llm_probe_loop,
            name="saebyeok-llm-health-observer",
            daemon=True,
        )
        self._llm_thread.start()

    def _join_llm_probe_thread(self, timeout_s: float = 1.0) -> None:
        llm_thread = self._llm_thread
        if llm_thread is not None and llm_thread.is_alive():
            llm_thread.join(timeout=timeout_s)
        self._llm_thread = None

    def _run_llm_probe_loop(self) -> None:
        probe = self._llm_health_probe
        if probe is None:
            return
        while not self._stop_event.is_set():
            try:
                ok = bool(probe())
            except Exception as exc:  # noqa: BLE001
                self.report_llm_unhealthy(f"{type(exc).__name__}:{exc}")
            else:
                if ok:
                    self.report_llm_healthy()
                else:
                    self.report_llm_unhealthy("probe_returned_false")
            if self._stop_event.wait(self._llm_probe_interval_s):
                break


def create_transport(mode: str, *, topic: str = DEFAULT_ROS2_TOPIC) -> HeartbeatTransport:
    """Instantiate transport by CLI mode (`auto`, `ros2`, `stdout`, `null`)."""
    normalized = mode.strip().lower()
    if normalized == "null":
        return NullTransport()
    if normalized == "stdout":
        return JsonLinesTransport()
    if normalized == "ros2":
        return Ros2RclpyTransport(topic=topic)
    if normalized == "auto":
        try:
            return Ros2RclpyTransport(topic=topic)
        except RuntimeError:
            return NullTransport()
    raise ValueError(f"unsupported transport mode: {mode!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SAEBYEOK pure-CPU 10 Hz AI gate heartbeat daemon (Apache-2.0)."
    )
    parser.add_argument(
        "--hz",
        type=float,
        default=DEFAULT_HEARTBEAT_HZ,
        help="Heartbeat emission frequency in Hz (default: 10.0).",
    )
    parser.add_argument(
        "--topic",
        type=str,
        default=DEFAULT_ROS2_TOPIC,
        help=f"ROS 2 heartbeat topic name (default: {DEFAULT_ROS2_TOPIC}).",
    )
    parser.add_argument(
        "--allow-live-safety-topic",
        action="store_true",
        help="Explicitly authorize publishing onto live /robot/* safety topics.",
    )
    parser.add_argument(
        "--source-id",
        type=str,
        default=DEFAULT_SOURCE_ID,
        help=f"Heartbeat source_id field (default: {DEFAULT_SOURCE_ID}).",
    )
    parser.add_argument(
        "--transport",
        choices=("auto", "ros2", "stdout", "null"),
        default="auto",
        help="Transport backend: 'ros2', 'stdout', 'null', or 'auto' (default: auto).",
    )
    parser.add_argument(
        "--chrony-interval-s",
        type=float,
        default=DEFAULT_CHRONY_MONITOR_INTERVAL_S,
        help="Background chrony runtime watch interval in seconds; 0 disables (default: 60.0).",
    )
    parser.add_argument(
        "--max-clock-bound-ms",
        type=float,
        default=DEFAULT_MAX_CLOCK_BOUND_MS,
        help="Maximum allowed chrony clock bound in ms for runtime monitoring (default: 10.0).",
    )
    parser.add_argument(
        "--llm-health-url",
        type=str,
        default=None,
        help="Optional loopback HTTP or HTTPS readiness URL for decoupled LLM health observation.",
    )
    parser.add_argument(
        "--llm-token-file",
        type=str,
        default=None,
        help="Optional file containing Bearer token for --llm-health-url readiness checks.",
    )
    parser.add_argument(
        "--llm-probe-interval-s",
        type=float,
        default=DEFAULT_LLM_PROBE_INTERVAL_S,
        help="Interval in seconds between decoupled LLM health probes (default: 2.0).",
    )
    parser.add_argument(
        "--max-ticks",
        type=int,
        default=None,
        help="Optional tick limit for deterministic self-tests; runs until SIGTERM/SIGINT when omitted.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    verify_zero_gpu_contamination()

    try:
        validated_topic = validate_heartbeat_topic(
            args.topic,
            allow_live_safety_topic=bool(args.allow_live_safety_topic),
        )
    except LiveSafetyTopicForbiddenError as exc:
        sys.stderr.write(f"E_LIVE_SAFETY_TOPIC_FORBIDDEN: {exc}\n")
        return EXIT_LIVE_TOPIC_FORBIDDEN

    llm_probe: Callable[[], bool] | None = None
    llm_healthy_cell: AtomicBool | None = None
    if args.llm_health_url:
        try:
            llm_probe = build_http_llm_health_probe(
                args.llm_health_url,
                token_file=args.llm_token_file,
            )
        except LlmProbeConfigError as exc:
            sys.stderr.write(f"E_LLM_PROBE_CONFIG: {exc}\n")
            return EXIT_LIVE_TOPIC_FORBIDDEN
        llm_healthy_cell = AtomicBool(False)

    transport = create_transport(args.transport, topic=validated_topic)
    chrony_monitor = (
        ChronyRuntimeMonitor(
            interval_s=args.chrony_interval_s,
            max_bound_ms=args.max_clock_bound_ms,
        )
        if args.chrony_interval_s > 0.0
        else None
    )
    daemon = HeartbeatDaemon(
        transport=transport,
        hz=args.hz,
        source_id=args.source_id,
        llm_engine_healthy=llm_healthy_cell,
        llm_health_probe=llm_probe,
        llm_probe_interval_s=args.llm_probe_interval_s,
        chrony_monitor=chrony_monitor,
    )

    def _handle_signal(signum: int, _frame: object) -> None:
        _ = signum
        daemon._stop_event.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        daemon.run(max_ticks=args.max_ticks)
    finally:
        transport.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
