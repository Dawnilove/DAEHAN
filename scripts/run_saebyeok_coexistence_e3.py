#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SAEBYEOK E3 Multi-Daemon Real-Time SLA & Zero-Conflict Host Coexistence Live Harness.

Concurrently launches and load-tests all 5 SAEBYEOK runtime processes on real host
hardware (multi-core CPU + dGPU + ROS 2 Jazzy CycloneDDS + chrony)
without disturbing pre-existing host services (`127.0.0.1:8080`, `127.0.0.1:8443`,
`:7447`, `127.0.0.1:18765`):
  1. `saebyeok-gated --serve` (isolated sandbox/WAL + dual IPC sockets)
  2. `saebyeokctl serve-openai --sim` (continuous JSON + SSE streaming LLM load, default model `daehan-saebyeok`)
  3. `saebyeok_edge.server` (continuous ~20 Hz L3 `/v1/infer` load; H1 oracle p99 <= 80.0 ms)
  4. `saebyeok_ai_gate.heartbeat_daemon` (chrony < 10.0 ms gate + live ROS 2
     10 Hz `Heartbeat` emission + 0 `libcuda` mappings; H2 oracle max_gap < 150.0 ms)
  5. `saebyeok_ros2_reader.reader` (T0 AST gate + live ROS 2 read-only node with
     0 DDS publishers & atomic telemetry snapshot; H5 oracle VmSwap == 0 kB & host unchanged)
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import hmac
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import zlib

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAEBYEOKCTL_BIN = REPO_ROOT / "target" / "release" / "saebyeokctl"
DEFAULT_GATED_BIN = REPO_ROOT / "target" / "release" / "saebyeok-gated"
EDGE_ADAPTER_DIR = REPO_ROOT / "adapters" / "saebyeok-edge"
AI_GATE_ADAPTER_DIR = REPO_ROOT / "adapters" / "saebyeok-ai-gate"
ROS2_READER_ADAPTER_DIR = REPO_ROOT / "adapters" / "saebyeok-ros2-reader"
CHRONY_CHECK_SCRIPT = AI_GATE_ADAPTER_DIR / "check_chrony_gate.py"
ROS2_AST_CHECK_SCRIPT = ROS2_READER_ADAPTER_DIR / "tools" / "t0_ros2_readonly_check.py"

DEFAULT_JSON_OUT = (
    REPO_ROOT
    / "experiments"
    / "ef_20261230_saebyeok_e2_e3_live"
    / "e3_coexistence_report.json"
)

PROTECTED_HOST_PORTS: tuple[int, ...] = (8080, 8443, 7447, 18765)
RESERVED_AVOID_PORTS: frozenset[int] = frozenset(
    {8080, 8081, 8443, 8444, 7447, 18080, 18765}
)

# Isolated heartbeat topic prevents transient E3 teardown from arming & latching a live
# robot `gate_watchdog` subscribed to `/robot/ai_gate/heartbeat` during tests.
DEFAULT_E3_HB_TOPIC = "/saebyeok_e3_live/ai_gate/heartbeat"

FORBIDDEN_GPU_SO_TOKENS: tuple[str, ...] = (
    "libcuda",
    "libnvidia",
    "libcudart",
    "libcublas",
    "libnvinfer",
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


def _validate_hb_topic(hb_topic: str, *, allow_live_station_topic: bool) -> str:
    cleaned = hb_topic.strip()
    if not cleaned.startswith("/"):
        raise ValueError(f"--hb-topic must start with '/': {hb_topic!r}")
    collapsed = re.sub(r"/+", "/", cleaned)
    if collapsed.startswith("/robot/") and not allow_live_station_topic:
        raise ValueError(
            f"refusing live robot topic {hb_topic!r}: publishing transient E3 test packets "
            "to /robot/* can arm and latch live gate_watchdog ESTOP on teardown "
            "(pass --allow-live-station-topic only on an isolated non-live bench)"
        )
    return cleaned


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


def _snapshot_host_listeners(ports: tuple[int, ...] = PROTECTED_HOST_PORTS) -> dict[str, list[str]]:
    wanted = set(ports)
    found: dict[int, set[str]] = {p: set() for p in ports}
    for proc_file in ("/proc/net/tcp", "/proc/net/tcp6"):
        p_obj = Path(proc_file)
        if not p_obj.is_file():
            continue
        proto = p_obj.name
        for line in p_obj.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
            parts = line.split()
            if len(parts) < 10 or parts[3] != "0A":
                continue
            local_addr = parts[1]
            if ":" not in local_addr:
                continue
            ip_hex, port_hex = local_addr.split(":", 1)
            port = int(port_hex, 16)
            if port in wanted:
                found[port].add(f"{proto}:{ip_hex}:inode={parts[9]}")
    return {str(p): sorted(found[p]) for p in ports}


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summarize_series(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "mean": 0.0,
            "stdev": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    mean_v = sum(ordered) / n
    var_v = sum((x - mean_v) ** 2 for x in ordered) / n
    return {
        "count": n,
        "min": round(ordered[0], 3),
        "mean": round(mean_v, 3),
        "stdev": round(math.sqrt(var_v), 3),
        "p50": round(_percentile(ordered, 0.50), 3),
        "p95": round(_percentile(ordered, 0.95), 3),
        "p99": round(_percentile(ordered, 0.99), 3),
        "max": round(ordered[-1], 3),
    }


def _read_host_hardware_profile() -> dict[str, Any]:
    cpu_model = "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    mem_total_kb = 0
    mem_avail_kb = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                mem_total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                mem_avail_kb = int(line.split()[1])

    gpu_info = "unavailable"
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        proc = subprocess.run(
            [
                nvsmi,
                "--query-gpu=name,memory.total,memory.used,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=3.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            gpu_info = proc.stdout.strip().splitlines()[0]

    uname_info = os.uname()
    return {
        "kernel": f"{uname_info.sysname} {uname_info.release}",
        "arch": uname_info.machine,
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count() or 1,
        "mem_total_kb": mem_total_kb,
        "mem_available_kb_at_start": mem_avail_kb,
        "gpu": gpu_info,
    }


def _discover_robot_msgs_prefix() -> tuple[Path | None, str]:
    """Discover saebyeok_msgs prefix prioritizing SAEBYEOK_MSGS_PREFIX and AMENT_PREFIX_PATH."""
    candidates: list[tuple[Path, str]] = []
    for raw_entry in os.environ.get("SAEBYEOK_MSGS_PREFIX", "").split(":"):
        entry = raw_entry.strip()
        if entry:
            candidates.append((Path(entry), "SAEBYEOK_MSGS_PREFIX"))

    for env_key in ("AMENT_PREFIX_PATH", "CMAKE_PREFIX_PATH"):
        for raw_entry in os.environ.get(env_key, "").split(":"):
            entry = raw_entry.strip()
            if not entry:
                continue
            p = Path(entry)
            candidates.append((p, env_key))
            if p.name != "saebyeok_msgs":
                candidates.append((p / "saebyeok_msgs", env_key))

    candidates.append((Path("/opt/saebyeok/install/saebyeok_msgs"), "system_opt"))

    for cand, source in candidates:
        site_dir = cand / "lib" / "python3.12" / "site-packages"
        lib_dir = cand / "lib"
        if (site_dir / "saebyeok_msgs").is_dir() and lib_dir.is_dir():
            return cand, source
    return None, "none"


def _build_ros2_jazzy_env(*, extra_pythonpaths: list[Path]) -> tuple[dict[str, str], dict[str, Any]]:
    """Construct pure ROS 2 Jazzy + CycloneDDS + LOCALHOST env dict with zero shell usage."""
    ros_root = Path("/opt/ros/jazzy")
    if not ros_root.is_dir():
        raise RuntimeError("/opt/ros/jazzy directory is not installed on this host")

    py_paths: list[str] = [str(p) for p in extra_pythonpaths]
    ld_paths: list[str] = []
    ament_prefixes: list[str] = []

    msgs_cand, msgs_source = _discover_robot_msgs_prefix()
    if msgs_cand is not None:
        py_paths.append(str(msgs_cand / "lib" / "python3.12" / "site-packages"))
        ld_paths.append(str(msgs_cand / "lib"))
        ament_prefixes.append(str(msgs_cand))

    for ros_py in (
        ros_root / "lib" / "python3.12" / "site-packages",
        ros_root / "local" / "lib" / "python3.12" / "dist-packages",
    ):
        if ros_py.is_dir():
            py_paths.append(str(ros_py))

    for ros_lib in (
        ros_root / "lib",
        ros_root / "lib" / "x86_64-linux-gnu",
    ):
        if ros_lib.is_dir():
            ld_paths.append(str(ros_lib))

    ament_prefixes.append(str(ros_root))

    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "").strip()
    if existing_ld:
        ld_paths.append(existing_ld)

    domain_id = os.environ.get("ROS_DOMAIN_ID", "0").strip() or "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = ":".join(py_paths)
    env["LD_LIBRARY_PATH"] = ":".join(ld_paths)
    env["AMENT_PREFIX_PATH"] = ":".join(ament_prefixes)
    env["ROS_DOMAIN_ID"] = domain_id
    env["RMW_IMPLEMENTATION"] = "rmw_cyclonedds_cpp"
    env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"

    meta = {
        "ros_distro_root": str(ros_root),
        "ROS_DOMAIN_ID": domain_id,
        "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp",
        "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
        "robot_msgs_overlay_detected": msgs_cand is not None,
        "robot_msgs_discovery_source": msgs_source,
    }
    return env, meta


def _inspect_proc_status_and_maps(pid: int) -> dict[str, Any]:
    status_path = Path(f"/proc/{pid}/status")
    maps_path = Path(f"/proc/{pid}/maps")
    vm_rss_kb = 0
    vm_peak_kb = 0
    vm_swap_kb = 0
    threads = 0
    if status_path.is_file():
        for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                vm_rss_kb = int(line.split()[1])
            elif line.startswith("VmPeak:"):
                vm_peak_kb = int(line.split()[1])
            elif line.startswith("VmSwap:"):
                vm_swap_kb = int(line.split()[1])
            elif line.startswith("Threads:"):
                threads = int(line.split()[1])

    gpu_mappings: list[str] = []
    if maps_path.is_file():
        for line in maps_path.read_text(encoding="utf-8", errors="replace").splitlines():
            lowered = line.lower()
            for tok in FORBIDDEN_GPU_SO_TOKENS:
                if tok in lowered:
                    parts = line.split()
                    gpu_mappings.append(parts[-1] if parts else tok)
                    break

    return {
        "alive": status_path.is_file(),
        "vm_rss_kb": vm_rss_kb,
        "vm_peak_kb": vm_peak_kb,
        "vm_swap_kb": vm_swap_kb,
        "threads": threads,
        "gpu_shared_object_mappings": sorted(set(gpu_mappings)),
    }


def _issue_gateway_token(
    saebyeokctl_bin: Path,
    store_path: Path,
    *,
    device: str,
    roles: str,
) -> tuple[str, str]:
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
        raise RuntimeError("failed to parse runtime token metadata")
    return token_id, secret_val


def _wait_http_ok(host: str, port: int, path: str, *, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            conn = http.client.HTTPConnection(host, port, timeout=0.5)
            conn.request("GET", path, headers={"Host": f"{host}:{port}"})
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return
        except OSError:
            pass
        time.sleep(0.05)
    raise RuntimeError(f"readiness check timed out for http://{host}:{port}{path}")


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


def _count_forbidden_keys(node: Any) -> int:
    count = 0
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(k, str) and k in FORBIDDEN_ACTUATION_KEYS:
                count += 1
            count += _count_forbidden_keys(v)
    elif isinstance(node, list):
        for item in node:
            count += _count_forbidden_keys(item)
    return count


# ---------------------------------------------------------------------------
# Subprocess Mode: Read-Only ROS 2 Subscriber & DDS Graph Auditor
# ---------------------------------------------------------------------------


def _run_internal_ros2_observer(
    hb_topic: str,
    out_json_path: Path,
    stop_file_path: Path | None = None,
) -> int:
    """Runs inside ROS 2 Jazzy env subprocess (`shell=False`) until stop_file or signal."""
    import importlib
    import rclpy  # type: ignore[import-not-found]
    from rclpy.qos import QoSProfile, ReliabilityPolicy  # type: ignore[import-not-found]

    msg_pkg = os.environ.get("SAEBYEOK_HEARTBEAT_MSG_PKG", "saebyeok_msgs.msg").strip() or "saebyeok_msgs.msg"
    msgs_mod = importlib.import_module(msg_pkg)
    Heartbeat = getattr(msgs_mod, "Heartbeat")
    SafetyState = getattr(msgs_mod, "SafetyState")

    stop_flag = False

    def _on_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    try:
        from rclpy.signals import SignalHandlerOptions  # type: ignore[import-not-found]

        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except Exception:
        rclpy.init()

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    node = rclpy.create_node(
        "saebyeok_e3_ro_observer",
        enable_rosout=False,
        start_parameter_services=False,
        enable_logger_service=False,
    )

    hb_rx_mono_ns: list[int] = []
    hb_seqs: list[int] = []
    hb_stamp_ages_ms: list[float] = []
    bad_source_count = 0
    first_hb_announced = False

    host_safety_samples = 0
    host_safety_estop_count = 0
    host_safety_gate_fault_count = 0

    qos_hb = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

    def _on_hb(msg: Any) -> None:
        nonlocal bad_source_count, first_hb_announced
        rx_mono = time.monotonic_ns()
        rx_wall = time.time()
        msg_stamp_s = float(msg.stamp.sec) + float(msg.stamp.nanosec) * 1e-9
        hb_rx_mono_ns.append(rx_mono)
        hb_seqs.append(int(msg.seq))
        hb_stamp_ages_ms.append((rx_wall - msg_stamp_s) * 1000.0)
        if str(msg.source_id) != "ai_gate":
            bad_source_count += 1
        if not first_hb_announced:
            first_hb_announced = True
            sys.stdout.write("FIRST_HB\n")
            sys.stdout.flush()

    def _on_host_safety(msg: Any) -> None:
        nonlocal host_safety_samples, host_safety_estop_count, host_safety_gate_fault_count
        host_safety_samples += 1
        if bool(msg.estop_hw):
            host_safety_estop_count += 1
        if not bool(msg.gate_ok):
            host_safety_gate_fault_count += 1

    node.create_subscription(Heartbeat, hb_topic, _on_hb, qos_hb)
    node.create_subscription(SafetyState, "/robot/safety/state", _on_host_safety, 5)

    # Notify parent harness that DDS subscriptions are active
    sys.stdout.write("READY\n")
    sys.stdout.flush()

    reader_discovered = False
    reader_publisher_checks = 0
    max_reader_publishers_seen = 0
    cmd_vel_publishers_by_saebyeok = 0
    last_graph_audit = 0.0
    observer_exceptions: list[str] = []
    recorded_stop_mono_ns: int | None = None

    def _read_stop_mono_ns() -> int | None:
        if stop_file_path is None or not stop_file_path.exists():
            return None
        try:
            raw_txt = stop_file_path.read_text(encoding="utf-8").strip()
            for tok in raw_txt.splitlines():
                stripped = tok.strip()
                if stripped.isdigit():
                    return int(stripped)
        except OSError:
            pass
        return time.monotonic_ns()

    try:
        while rclpy.ok() and not stop_flag:
            if stop_file_path is not None and stop_file_path.exists():
                recorded_stop_mono_ns = _read_stop_mono_ns()
                break
            try:
                rclpy.spin_once(node, timeout_sec=0.05)
                now_m = time.monotonic()
                if now_m - last_graph_audit >= 1.0:
                    last_graph_audit = now_m
                    names_ns = node.get_node_names_and_namespaces()
                    if any(name == "saebyeok_ros2_reader" for name, _ in names_ns):
                        reader_discovered = True
                        pubs = node.get_publisher_names_and_types_by_node(
                            "saebyeok_ros2_reader", "/"
                        )
                        reader_publisher_checks += 1
                        if len(pubs) > max_reader_publishers_seen:
                            max_reader_publishers_seen = len(pubs)
                        for t_name, _ in pubs:
                            if "cmd_vel" in t_name:
                                cmd_vel_publishers_by_saebyeok += 1
            except BaseException as exc:
                stop_requested = stop_flag or (
                    stop_file_path is not None and stop_file_path.exists()
                )
                if stop_requested:
                    recorded_stop_mono_ns = _read_stop_mono_ns() or time.monotonic_ns()
                else:
                    observer_exceptions.append(f"{type(exc).__name__}: {exc}")
                break
    finally:
        if recorded_stop_mono_ns is None:
            recorded_stop_mono_ns = _read_stop_mono_ns() or time.monotonic_ns()
        try:
            node.destroy_node()
        except Exception as exc:
            observer_exceptions.append(f"destroy_node:{type(exc).__name__}: {exc}")
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception as exc:
            observer_exceptions.append(f"shutdown:{type(exc).__name__}: {exc}")

        gaps_ms = [
            (hb_rx_mono_ns[i] - hb_rx_mono_ns[i - 1]) / 1_000_000.0
            for i in range(1, len(hb_rx_mono_ns))
        ]
        trailing_silence_ms: float | None = (
            round((recorded_stop_mono_ns - hb_rx_mono_ns[-1]) / 1_000_000.0, 3)
            if hb_rx_mono_ns
            else None
        )
        seq_regressions = 0
        seq_missed = 0
        for i in range(1, len(hb_seqs)):
            diff = hb_seqs[i] - hb_seqs[i - 1]
            if diff <= 0:
                seq_regressions += 1
            elif diff > 1:
                seq_missed += diff - 1

        # Watchdog thresholds (300ms gate_lock, 450ms estop, 50ms skew)
        gate_lock_events = sum(1 for g in gaps_ms if g >= 300.0) + bad_source_count + seq_regressions
        estop_events = sum(1 for g in gaps_ms if g >= 450.0)
        future_skew_violations = sum(
            1 for age_ms in hb_stamp_ages_ms if age_ms < -50.0 or age_ms > 300.0
        )

        payload = {
            "hb_topic": hb_topic,
            "samples_received": len(hb_rx_mono_ns),
            "first_seq": hb_seqs[0] if hb_seqs else None,
            "last_seq": hb_seqs[-1] if hb_seqs else None,
            "stop_mono_ns": recorded_stop_mono_ns,
            "last_hb_rx_mono_ns": hb_rx_mono_ns[-1] if hb_rx_mono_ns else None,
            "trailing_silence_ms": trailing_silence_ms,
            "observer_exception_count": len(observer_exceptions),
            "observer_exceptions": observer_exceptions,
            "seq_regressions": seq_regressions,
            "seq_missed": seq_missed,
            "bad_source_count": bad_source_count,
            "future_or_stale_stamp_violations": future_skew_violations,
            "gate_lock": gate_lock_events,
            "estop": estop_events,
            "gap_ms": _summarize_series(gaps_ms),
            "stamp_age_ms": _summarize_series(hb_stamp_ages_ms),
            "ros2_reader_dds_audit": {
                "node_discovered_in_dds": reader_discovered,
                "graph_audit_polls": reader_publisher_checks,
                "max_publishers_seen": max_reader_publishers_seen,
                "cmd_vel_publishers_by_reader": cmd_vel_publishers_by_saebyeok,
            },
            "host_robot_safety_coexistence": {
                "live_safety_state_samples": host_safety_samples,
                "estop_hw_events_during_e3": host_safety_estop_count,
                "gate_fault_events_during_e3": host_safety_gate_fault_count,
            },
        }
        out_json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0 if not observer_exceptions else 1


# ---------------------------------------------------------------------------
# Main E3 Coexistence Harness
# ---------------------------------------------------------------------------


def run_coexistence_e3(
    *,
    duration_s: float,
    saebyeokctl_bin: Path,
    gated_bin: Path,
    hb_topic: str,
    allow_live_station_topic: bool = False,
) -> dict[str, Any]:
    if duration_s <= 0.0:
        raise ValueError("--duration-s must be positive")
    hb_topic = _validate_hb_topic(
        hb_topic,
        allow_live_station_topic=allow_live_station_topic,
    )
    if not saebyeokctl_bin.is_file():
        raise FileNotFoundError(f"missing binary: {saebyeokctl_bin}")
    if not gated_bin.is_file():
        raise FileNotFoundError(f"missing binary: {gated_bin}")

    t_run_start = time.monotonic()
    hw_profile = _read_host_hardware_profile()
    pre_listeners = _snapshot_host_listeners()

    # Preflight 1: chrony < 10.0 ms clock gate
    chrony_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(CHRONY_CHECK_SCRIPT),
            "--max-bound-ms",
            "10.0",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        chrony_report = json.loads(chrony_proc.stdout.strip() or "{}")
    except json.JSONDecodeError:
        chrony_report = {"raw_stdout": chrony_proc.stdout.strip()}
    chrony_passed = chrony_proc.returncode == 0 and bool(chrony_report.get("passed"))

    # Preflight 2: T0 ROS 2 read-only AST gate
    ast_proc = subprocess.run(
        [sys.executable, "-B", str(ROS2_AST_CHECK_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    t0_ros2_ast_passed = ast_proc.returncode == 0

    ros_env_ai_gate, ros_env_meta = _build_ros2_jazzy_env(
        extra_pythonpaths=[AI_GATE_ADAPTER_DIR]
    )
    ros_env_reader, _ = _build_ros2_jazzy_env(
        extra_pythonpaths=[ROS2_READER_ADAPTER_DIR]
    )
    ros_env_observer, _ = _build_ros2_jazzy_env(extra_pythonpaths=[])

    tmp_root = Path(tempfile.mkdtemp(prefix="saebyeok_e3_live_"))
    os.chmod(tmp_root, 0o700)

    in_cleanup = False
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum: int, _frame: Any) -> None:
        if not in_cleanup:
            raise _GracefulSigtermExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_sigterm)

    gw_port = _allocate_ephemeral_port()
    edge_port = _allocate_ephemeral_port()
    while edge_port == gw_port:
        edge_port = _allocate_ephemeral_port()

    spawned_procs: dict[str, subprocess.Popen[Any]] = {}
    spawned_pids: dict[str, int] = {}
    sensitive_values: list[str] = []

    mid_listeners: dict[str, list[str]] = {}
    proc_telemetry_history: dict[str, list[dict[str, Any]]] = {
        "saebyeok_gated": [],
        "saebyeok_gateway": [],
        "saebyeok_edge": [],
        "saebyeok_ai_gate": [],
        "saebyeok_ros2_reader": [],
    }
    gated_ping_ok = 0
    gated_ping_fail = 0

    llm_json_latencies_ms: list[float] = []
    llm_sse_latencies_ms: list[float] = []
    llm_sse_chunks_total = 0
    llm_errors = 0

    edge_rtt_ms: list[float] = []
    edge_server_infer_ms: list[float] = []
    edge_errors = 0
    edge_forbidden_key_leaks = 0

    observer_result: dict[str, Any] = {}
    ros2_snapshot_summary: dict[str, Any] = {}

    try:
        # 1. Start ROS 2 read-only observer first so 0 initial heartbeats are missed
        observer_json_path = tmp_root / "ros2_observer.json"
        observer_stop_path = tmp_root / "ros2_observer.stop"
        obs_proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--internal-ros2-observer",
                "--hb-topic",
                hb_topic,
                "--observer-out",
                str(observer_json_path),
                "--observer-stop-file",
                str(observer_stop_path),
            ],
            env=ros_env_observer,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        spawned_procs["ros2_observer"] = obs_proc
        spawned_pids["ros2_observer"] = obs_proc.pid
        ready_line = obs_proc.stdout.readline().strip() if obs_proc.stdout else ""
        if ready_line != "READY":
            stderr_tail = obs_proc.stderr.read() if obs_proc.stderr else ""
            raise RuntimeError(f"ROS 2 observer failed startup: {ready_line!r} {stderr_tail}")

        # 2. Launch Daemon 1: saebyeok-gated --serve
        gated_dir = tmp_root / "gated"
        gated_dir.mkdir(mode=0o700)
        agent_sock = gated_dir / "agent.sock"
        approve_sock = gated_dir / "approve.sock"
        gated_proc = subprocess.Popen(
            [
                str(gated_bin),
                "--sandbox-root",
                str(gated_dir / "sandbox"),
                "--state-root",
                str(gated_dir / "state"),
                "--agent-sock",
                str(agent_sock),
                "--approve-sock",
                str(approve_sock),
                "--runtime-dir",
                str(gated_dir / "rt"),
                "--sim",
                "--serve",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        spawned_procs["saebyeok_gated"] = gated_proc
        spawned_pids["saebyeok_gated"] = gated_proc.pid

        deadline_sock = time.monotonic() + 8.0
        while time.monotonic() < deadline_sock and not agent_sock.exists():
            time.sleep(0.05)
        if not agent_sock.exists():
            raise RuntimeError("saebyeok-gated agent.sock did not appear within timeout")

        # 3. Launch Daemon 2: saebyeokctl serve-openai --sim
        fix_dir = tmp_root / "fix4l"
        model_dir = tmp_root / "model4l"
        subprocess.run(
            [
                str(saebyeokctl_bin),
                "convert-checkpoint",
                "--emit-fixture-4l",
                str(fix_dir),
                "--out-dir",
                str(model_dir),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        emitted_hot = _resolve_emitted_hot_manifest(model_dir)
        hot_sha = _sha256_file(emitted_hot)
        models_toml = tmp_root / "models.toml"
        _write_mode_0600(
            models_toml,
            (
                "[[models]]\n"
                'id = "saebyeok-resident"\n'
                f'path = "{model_dir.as_posix()}"\n'
                f'manifest_file = "{emitted_hot.name}"\n'
                f'sha256 = "{hot_sha}"\n'
            ).encode("utf-8"),
        )
        hmac_hex = secrets.token_hex(32)
        sensitive_values.append(hmac_hex)
        hmac_file = tmp_root / "health_hmac.key"
        _write_mode_0600(hmac_file, (hmac_hex + "\n").encode("ascii"))

        token_store = tmp_root / "tokens.json"
        infer_token_id, infer_secret = _issue_gateway_token(
            saebyeokctl_bin,
            token_store,
            device="e3-coexist-load",
            roles="infer",
        )
        sensitive_values.append(infer_secret)

        gw_proc = subprocess.Popen(
            [
                str(saebyeokctl_bin),
                "serve-openai",
                "--bind",
                f"127.0.0.1:{gw_port}",
                "--model-dir",
                str(model_dir),
                "--sim",
                "--gate-sock",
                str(agent_sock),
                "--token-store",
                str(token_store),
                "--models-toml",
                str(models_toml),
                "--health-hmac-key",
                str(hmac_file),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        spawned_procs["saebyeok_gateway"] = gw_proc
        spawned_pids["saebyeok_gateway"] = gw_proc.pid

        # 4. Launch Daemon 3: saebyeok_edge.server
        edge_dir = tmp_root / "edge"
        edge_dir.mkdir(mode=0o700)
        onnx_file = edge_dir / "rfdetr_nano_e3.onnx"
        onnx_bytes = b"ONNX_PINNED_WEIGHTS_SAEBYEOK_E3_" + secrets.token_bytes(64)
        onnx_file.write_bytes(onnx_bytes)
        onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()
        manifest_file = edge_dir / "manifest.json"
        manifest_file.write_text(
            json.dumps(
                {
                    "model_id": "rfdetr_nano_trt_fp16",
                    "onnx_path": onnx_file.name,
                    "onnx_sha256": onnx_sha,
                }
            ),
            encoding="utf-8",
        )
        edge_session_id = "edge-e3-live-sess-01"
        edge_bearer = "edge_e3_cli_" + secrets.token_hex(24)
        edge_srv_tok = "edge_e3_srv_" + secrets.token_hex(24)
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
                str(manifest_file),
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
        spawned_procs["saebyeok_edge"] = edge_proc
        spawned_pids["saebyeok_edge"] = edge_proc.pid

        # 5. Launch Daemon 5: saebyeok-ros2-reader (live LOCALHOST)
        xdg_rt = tmp_root / "xdg_rt"
        xdg_rt.mkdir(mode=0o700)
        ros_env_reader_run = dict(ros_env_reader)
        ros_env_reader_run["XDG_RUNTIME_DIR"] = str(xdg_rt)
        snapshot_path = xdg_rt / "saebyeok-ros2" / "ros2_state.json"
        reader_proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "saebyeok_ros2_reader.reader",
                "--flush-interval-ms",
                "100",
                "--hard-trap",
            ],
            env=ros_env_reader_run,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        spawned_procs["saebyeok_ros2_reader"] = reader_proc
        spawned_pids["saebyeok_ros2_reader"] = reader_proc.pid

        _wait_http_ok("127.0.0.1", gw_port, "/healthz", timeout_s=10.0)
        _wait_http_ok("127.0.0.1", edge_port, "/healthz", timeout_s=10.0)

        deadline_snap = time.monotonic() + 8.0
        while time.monotonic() < deadline_snap and not snapshot_path.is_file():
            time.sleep(0.05)
        if not snapshot_path.is_file():
            raise RuntimeError("saebyeok-ros2-reader did not emit initial ros2_state.json")

        # 6. Launch Daemon 4: saebyeok-ai-gate 10.0 Hz live ROS 2 publisher
        ai_gate_proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "saebyeok_ai_gate",
                "--transport",
                "ros2",
                "--hz",
                "10.0",
                "--topic",
                hb_topic,
                "--chrony-interval-s",
                "15.0",
                "--max-clock-bound-ms",
                "10.0",
            ],
            env=ros_env_ai_gate,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        spawned_procs["saebyeok_ai_gate"] = ai_gate_proc
        spawned_pids["saebyeok_ai_gate"] = ai_gate_proc.pid

        # Wait for the observer to confirm receipt of the first 10 Hz heartbeat before starting
        # the timed measurement window so Python/rclpy import overhead does not eat into samples.
        first_hb_line = obs_proc.stdout.readline().strip() if obs_proc.stdout else ""
        if first_hb_line != "FIRST_HB":
            stderr_tail = obs_proc.stderr.read() if obs_proc.stderr else ""
            raise RuntimeError(
                f"saebyeok_ai_gate did not deliver initial heartbeat to observer: "
                f"{first_hb_line!r} {stderr_tail}"
            )

        # ------------------------------------------------------------------
        # Concurrent Load & Telemetry Window (`duration_s` seconds)
        # ------------------------------------------------------------------
        stop_load = threading.Event()
        window_end = time.monotonic() + duration_s

        def _llm_load_worker() -> None:
            nonlocal llm_sse_chunks_total, llm_errors
            turn = 0
            gw_hdrs = {
                "Host": f"127.0.0.1:{gw_port}",
                "Authorization": f"Bearer {infer_secret}",
                "Content-Type": "application/json",
            }
            while not stop_load.is_set() and time.monotonic() < window_end:
                turn += 1
                use_stream = (turn % 2) == 0
                req_payload = json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"coexistence probe turn {turn}"}
                        ],
                        "max_tokens": 6,
                        "temperature": 0.0,
                        "stream": use_stream,
                    }
                ).encode("utf-8")
                t0 = time.perf_counter()
                conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=10.0)
                try:
                    conn.request("POST", "/v1/chat/completions", body=req_payload, headers=gw_hdrs)
                    resp = conn.getresponse()
                    raw = resp.read()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if resp.status != 200:
                        llm_errors += 1
                    elif use_stream:
                        text = raw.decode("utf-8", errors="replace")
                        if "data: [DONE]" in text:
                            chunks = sum(
                                1
                                for ln in text.splitlines()
                                if ln.startswith("data: {")
                            )
                            llm_sse_chunks_total += chunks
                            llm_sse_latencies_ms.append(dt_ms)
                        else:
                            llm_errors += 1
                    else:
                        parsed = json.loads(raw.decode("utf-8", errors="replace"))
                        if len(parsed.get("choices", [])) >= 1:
                            llm_json_latencies_ms.append(dt_ms)
                        else:
                            llm_errors += 1
                except Exception:
                    if not stop_load.is_set():
                        llm_errors += 1
                finally:
                    conn.close()

        def _edge_vision_worker() -> None:
            nonlocal edge_errors, edge_forbidden_key_leaks
            seq = 0
            width, height = 16, 12
            precompressed_rgb_b64 = base64.b64encode(
                zlib.compress(b"\x55" * (width * height * 3), level=1)
            ).decode("ascii")
            edge_hdrs = {
                "Host": f"127.0.0.1:{edge_port}",
                "Authorization": f"Bearer {edge_bearer}",
                "X-Edge-Session-Id": edge_session_id,
                "Content-Type": "application/json",
            }
            next_tick = time.monotonic()
            while not stop_load.is_set() and time.monotonic() < window_end:
                seq += 1
                stamp_s = time.time()
                body = json.dumps(
                    {
                        "session_id": edge_session_id,
                        "frame_seq": seq,
                        "capture_stamp_s": stamp_s,
                        "encoding": "rgb8+zlib",
                        "width": width,
                        "height": height,
                        "source_width": 32,
                        "source_height": 24,
                        "rgb_b64": precompressed_rgb_b64,
                        "depth_matched": True,
                        "depth_stamp_s": stamp_s,
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                t0 = time.perf_counter()
                conn = http.client.HTTPConnection("127.0.0.1", edge_port, timeout=2.0)
                try:
                    conn.request("POST", "/v1/infer", body=body, headers=edge_hdrs)
                    resp = conn.getresponse()
                    raw = resp.read()
                    rtt = (time.perf_counter() - t0) * 1000.0
                    srv_tok_hdr = resp.getheader("X-Edge-Server-Token") or ""
                    if resp.status != 200 or not hmac.compare_digest(srv_tok_hdr, edge_srv_tok):
                        edge_errors += 1
                    else:
                        parsed = json.loads(raw.decode("utf-8", errors="replace"))
                        leaks = _count_forbidden_keys(parsed)
                        edge_forbidden_key_leaks += leaks
                        edge_rtt_ms.append(rtt)
                        edge_server_infer_ms.append(float(parsed.get("server_infer_ms", 999.0)))
                except Exception:
                    if not stop_load.is_set():
                        edge_errors += 1
                finally:
                    conn.close()

                next_tick += 0.050  # 20 Hz vision frame cadence
                sleep_s = next_tick - time.monotonic()
                if sleep_s > 0:
                    stop_load.wait(sleep_s)
                else:
                    next_tick = time.monotonic()

        t_llm = threading.Thread(target=_llm_load_worker, name="e3-llm-load", daemon=True)
        t_edge = threading.Thread(target=_edge_vision_worker, name="e3-edge-load", daemon=True)
        t_llm.start()
        t_edge.start()

        # Main thread polls `/proc/<pid>/status`, `/proc/<pid>/maps`, `saebyeok-gated` IPC, and mid-run listeners
        captured_mid = False
        half_point = time.monotonic() + (duration_s * 0.5)
        daemon_keys = (
            "saebyeok_gated",
            "saebyeok_gateway",
            "saebyeok_edge",
            "saebyeok_ai_gate",
            "saebyeok_ros2_reader",
        )
        while time.monotonic() < window_end:
            for d_key in daemon_keys:
                proc_obj = spawned_procs[d_key]
                if proc_obj.poll() is not None:
                    raise RuntimeError(
                        f"daemon {d_key} exited prematurely with rc={proc_obj.returncode}"
                    )
                proc_telemetry_history[d_key].append(
                    _inspect_proc_status_and_maps(proc_obj.pid)
                )

            ping = subprocess.run(
                [str(saebyeokctl_bin), "gate-status", "--gate-sock", str(agent_sock)],
                capture_output=True,
                text=True,
                check=False,
                timeout=3.0,
            )
            if ping.returncode == 0:
                gated_ping_ok += 1
            else:
                gated_ping_fail += 1

            if not captured_mid and time.monotonic() >= half_point:
                mid_listeners = _snapshot_host_listeners()
                captured_mid = True

            remaining = window_end - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(2.0, remaining))

        if not captured_mid:
            mid_listeners = _snapshot_host_listeners()

        stop_load.set()
        t_llm.join(timeout=5.0)
        t_edge.join(timeout=5.0)

        # Record exact monotonic timestamp immediately prior to terminating saebyeok_ai_gate
        # to enforce the H2 trailing-blackout oracle: (stop_mono_ns - hb_rx_mono_ns[-1]) / 1e6 < 250.0 ms.
        stop_mono_ns = time.monotonic_ns()
        _terminate_process_cleanly(spawned_procs["saebyeok_ai_gate"], timeout_s=5.0)
        time.sleep(0.08)
        observer_stop_tmp = tmp_root / "ros2_observer.stop.tmp"
        observer_stop_tmp.write_text(f"{stop_mono_ns}\n", encoding="utf-8")
        observer_stop_tmp.replace(observer_stop_path)
        try:
            spawned_procs["ros2_observer"].wait(timeout=4.0)
        except subprocess.TimeoutExpired:
            _terminate_process_cleanly(spawned_procs["ros2_observer"], timeout_s=3.0)

        if observer_json_path.is_file():
            observer_result = json.loads(observer_json_path.read_text(encoding="utf-8"))

        if snapshot_path.is_file():
            snap_data = json.loads(snapshot_path.read_text(encoding="utf-8"))
            topics_map = snap_data.get("topics", {})
            live_received_topics = sorted(
                t_name
                for t_name, t_entry in topics_map.items()
                if isinstance(t_entry, dict) and t_entry.get("received") is True
            )
            ros2_snapshot_summary = {
                "schema_version": snap_data.get("schema_version"),
                "node_name": snap_data.get("node_name"),
                "environment": snap_data.get("environment"),
                "publishers_count": snap_data.get("publishers_count"),
                "inbound_command_sockets": snap_data.get("inbound_command_sockets"),
                "subscribed_topics_count": len(snap_data.get("subscribed_topics", [])),
                "live_received_topics_count": len(live_received_topics),
                "live_received_topics": live_received_topics,
            }

    finally:
        in_cleanup = True
        try:
            for name in reversed(list(spawned_procs.keys())):
                _terminate_process_cleanly(spawned_procs[name], timeout_s=5.0)
            shutil.rmtree(tmp_root, ignore_errors=True)
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)

    orphan_pids = {
        name: pid
        for name, pid in spawned_pids.items()
        if Path(f"/proc/{pid}").exists()
    }
    temp_dir_cleaned = not tmp_root.exists()
    post_listeners = _snapshot_host_listeners()
    host_listeners_unchanged = (
        pre_listeners == mid_listeners == post_listeners
    )

    # Aggregate per-daemon memory / swap / GPU library isolation summaries
    daemon_summaries: dict[str, Any] = {}
    max_vmswap_any_daemon_kb = 0
    for d_key, samples in proc_telemetry_history.items():
        max_rss = max((int(s["vm_rss_kb"]) for s in samples), default=0)
        max_swap = max((int(s["vm_swap_kb"]) for s in samples), default=0)
        max_vmswap_any_daemon_kb = max(max_vmswap_any_daemon_kb, max_swap)
        gpu_libs = sorted(
            {lib for s in samples for lib in s.get("gpu_shared_object_mappings", [])}
        )
        daemon_summaries[d_key] = {
            "samples": len(samples),
            "max_vm_rss_kb": max_rss,
            "max_vm_swap_kb": max_swap,
            "gpu_shared_object_mappings": gpu_libs,
            "gpu_mapping_count": len(gpu_libs),
        }

    edge_rtt_stats = _summarize_series(edge_rtt_ms)
    edge_srv_stats = _summarize_series(edge_server_infer_ms)
    llm_json_stats = _summarize_series(llm_json_latencies_ms)
    llm_sse_stats = _summarize_series(llm_sse_latencies_ms)

    hb_gap_stats = observer_result.get("gap_ms", _summarize_series([]))
    hb_samples = int(observer_result.get("samples_received", 0))
    hb_max_gap_ms = float(hb_gap_stats.get("max", 9999.0))
    raw_trailing_silence = observer_result.get("trailing_silence_ms")
    hb_trailing_silence_ms: float | None = (
        float(raw_trailing_silence) if raw_trailing_silence is not None else None
    )
    observer_exceptions = list(observer_result.get("observer_exceptions", []))
    observer_exception_count = int(
        observer_result.get("observer_exception_count", len(observer_exceptions))
    )
    hb_gate_lock = int(observer_result.get("gate_lock", 999))
    hb_estop = int(observer_result.get("estop", 999))
    ai_gate_gpu_maps = int(
        daemon_summaries.get("saebyeok_ai_gate", {}).get("gpu_mapping_count", 999)
    )

    dds_audit = observer_result.get("ros2_reader_dds_audit", {})
    reader_discovered = bool(dds_audit.get("node_discovered_in_domain_96", False))
    reader_max_pubs = int(dds_audit.get("max_publishers_seen", 999))
    snap_pubs = ros2_snapshot_summary.get("publishers_count")

    # Pre-registered E3 Hypothesis Verdicts (H1, H2, H5)
    min_expected_hb = int(duration_s * 9.5)
    min_expected_edge = 100 if duration_s >= 30.0 else max(10, int(duration_s * 10))

    h1_pass = (
        int(edge_rtt_stats["count"]) >= min_expected_edge
        and edge_errors == 0
        and edge_forbidden_key_leaks == 0
        and float(edge_rtt_stats["p99"]) <= 80.0
        and float(edge_srv_stats["p99"]) <= 12.0
        and (int(llm_json_stats["count"]) + int(llm_sse_stats["count"])) >= 20
        and llm_errors == 0
    )

    h2_pass = (
        chrony_passed
        and hb_samples >= min_expected_hb
        and hb_max_gap_ms < 150.0
        and hb_trailing_silence_ms is not None
        and hb_trailing_silence_ms < 250.0
        and observer_exception_count == 0
        and hb_gate_lock == 0
        and hb_estop == 0
        and int(observer_result.get("seq_regressions", 1)) == 0
        and int(observer_result.get("seq_missed", 1)) == 0
        and ai_gate_gpu_maps == 0
    )

    host_safety_obs = observer_result.get("host_robot_safety_coexistence", {})
    host_safety_unharmed = (
        int(host_safety_obs.get("estop_hw_events_during_e3", 0)) == 0
        and int(host_safety_obs.get("gate_fault_events_during_e3", 0)) == 0
    )

    h5_pass = (
        t0_ros2_ast_passed
        and reader_discovered
        and reader_max_pubs == 0
        and snap_pubs == 0
        and max_vmswap_any_daemon_kb == 0
        and gated_ping_ok >= 1
        and gated_ping_fail == 0
        and host_listeners_unchanged
        and host_safety_unharmed
        and len(orphan_pids) == 0
        and temp_dir_cleaned
    )

    overall_passed = h1_pass and h2_pass and h5_pass

    git_head, git_dirty = _read_git_head_and_dirty()
    saebyeokctl_sha = _sha256_file(saebyeokctl_bin)
    gated_sha = _sha256_file(gated_bin)
    saebyeokctl_rel = (
        saebyeokctl_bin.relative_to(REPO_ROOT).as_posix()
        if saebyeokctl_bin.is_relative_to(REPO_ROOT)
        else saebyeokctl_bin.name
    )
    gated_rel = (
        gated_bin.relative_to(REPO_ROOT).as_posix()
        if gated_bin.is_relative_to(REPO_ROOT)
        else gated_bin.name
    )

    report: dict[str, Any] = {
        "suite": "saebyeok_e3_multidaemon_coexistence",
        "evidence_class": "observed",
        "timestamp_utc": _utc_now_iso(),
        "git_head": git_head,
        "git_dirty": git_dirty,
        "binary_fingerprints": {
            "saebyeokctl_path": saebyeokctl_rel,
            "saebyeokctl_sha256": saebyeokctl_sha,
            "saebyeok_gated_path": gated_rel,
            "saebyeok_gated_sha256": gated_sha,
        },
        "configured_duration_s": duration_s,
        "total_elapsed_s": round(time.monotonic() - t_run_start, 3),
        "passed": overall_passed,
        "hypotheses": {
            "H1_vision_infer_sla_under_llm_load": {
                "passed": h1_pass,
                "execution_mode": "NullInferenceBackend + saebyeokctl --sim (loopback contract & scheduler isolation)",
                "oracle": "samples >= 100, errors == 0, rtt_p99_ms <= 80.0, server_infer_p99_ms <= 12.0 under concurrent LLM JSON+SSE load",
                "observed_samples": edge_rtt_stats["count"],
                "observed_rtt_p99_ms": edge_rtt_stats["p99"],
                "observed_server_infer_p99_ms": edge_srv_stats["p99"],
                "observed_llm_turns": int(llm_json_stats["count"]) + int(llm_sse_stats["count"]),
            },
            "H2_ai_gate_10hz_isolation_and_chrony": {
                "passed": h2_pass,
                "oracle": (
                    f"chrony_bound_ms < 10.0, ros2_hb_samples >= {min_expected_hb} (int(duration_s * 9.5)), "
                    "max_gap_ms < 150.0, trailing_silence_ms < 250.0, observer_exceptions == 0, "
                    "gate_lock == 0, estop == 0, libcuda_mappings == 0"
                ),
                "min_expected_hb": min_expected_hb,
                "observed_chrony_bound_ms": chrony_report.get("total_bound_ms"),
                "observed_hb_samples": hb_samples,
                "observed_hb_p50_gap_ms": hb_gap_stats.get("p50"),
                "observed_hb_p99_gap_ms": hb_gap_stats.get("p99"),
                "observed_hb_max_gap_ms": hb_gap_stats.get("max"),
                "observed_trailing_silence_ms": hb_trailing_silence_ms,
                "observed_observer_exception_count": observer_exception_count,
                "observed_observer_exceptions": observer_exceptions,
                "observed_gate_lock": hb_gate_lock,
                "observed_estop": hb_estop,
                "observed_libcuda_mappings": ai_gate_gpu_maps,
            },
            "H5_zero_conflict_coexistence_and_readonly_ros2": {
                "passed": h5_pass,
                "oracle": "host listeners (:8080, :8443, :7447, :18765) socket inodes unchanged pre/mid/post, T0 AST PASS, ROS 2 Publishers == 0, all daemons VmSwap == 0 kB, 0 orphan PIDs",
                "t0_ros2_readonly_ast_passed": t0_ros2_ast_passed,
                "ros2_reader_discovered_in_dds": reader_discovered,
                "ros2_reader_dds_publishers": reader_max_pubs,
                "ros2_reader_snapshot_publishers": snap_pubs,
                "max_vmswap_kb_across_all_daemons": max_vmswap_any_daemon_kb,
                "host_listeners_unchanged": host_listeners_unchanged,
                "host_robot_safety_unharmed": host_safety_unharmed,
                "orphan_pids_count": len(orphan_pids),
            },
        },
        "host_hardware": hw_profile,
        "binaries": {
            "saebyeokctl": {
                "path": saebyeokctl_rel,
                "sha256": saebyeokctl_sha,
            },
            "saebyeok_gated": {
                "path": gated_rel,
                "sha256": gated_sha,
            },
            "gateway_token_id_public_8hex": infer_token_id,
        },
        "chrony_clock_gate": {
            "passed": chrony_passed,
            "exit_code": chrony_proc.returncode,
            "metrics": chrony_report,
        },
        "ros2_environment": ros_env_meta,
        "workloads": {
            "saebyeok_gated_ipc": {
                "ping_ok": gated_ping_ok,
                "ping_fail": gated_ping_fail,
            },
            "saebyeok_gateway_llm_sim": {
                "ephemeral_bind": f"127.0.0.1:{gw_port}",
                "json_turns": llm_json_stats,
                "sse_stream_turns": llm_sse_stats,
                "sse_chunks_received": llm_sse_chunks_total,
                "errors": llm_errors,
            },
            "saebyeok_edge_vision_contract": {
                "ephemeral_bind": f"127.0.0.1:{edge_port}",
                "backend_mode": "NullInferenceBackend (wire-contract & SHA-256 pin verified; physical RF-DETR TRT .engine excluded)",
                "rtt_ms": edge_rtt_stats,
                "server_infer_ms": edge_srv_stats,
                "errors": edge_errors,
                "forbidden_actuation_key_leaks": edge_forbidden_key_leaks,
            },
            "saebyeok_ai_gate_10hz_ros2": observer_result,
            "saebyeok_ros2_reader_snapshot": ros2_snapshot_summary,
        },
        "daemon_resource_isolation": daemon_summaries,
        "host_coexistence": {
            "protected_ports": list(PROTECTED_HOST_PORTS),
            "pre_listeners": pre_listeners,
            "mid_listeners": mid_listeners,
            "post_listeners": post_listeners,
            "unchanged_pre_mid_post": host_listeners_unchanged,
        },
        "cleanup": {
            "spawned_processes": len(spawned_pids),
            "orphan_pids": orphan_pids,
            "temp_dir_cleaned": temp_dir_cleaned,
        },
    }

    serialized_check = json.dumps(report)
    for secret in sensitive_values:
        if secret and secret in serialized_check:
            raise RuntimeError("hygiene violation: runtime secret detected in E3 report")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SAEBYEOK E3 live multi-daemon SLA & host coexistence harness"
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=32.0,
        help="Concurrent load measurement duration in seconds (default: 32.0)",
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
        "--gated-bin",
        type=Path,
        default=DEFAULT_GATED_BIN,
        help="Path to prebuilt saebyeok-gated release binary",
    )
    parser.add_argument(
        "--hb-topic",
        type=str,
        default=DEFAULT_E3_HB_TOPIC,
        help=f"ROS 2 heartbeat topic (default: {DEFAULT_E3_HB_TOPIC})",
    )
    parser.add_argument(
        "--allow-live-station-topic",
        action="store_true",
        help="Explicitly override the /robot/* live-robot safety guard (bench only)",
    )
    parser.add_argument(
        "--internal-ros2-observer",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--observer-out",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--observer-stop-file",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)

    if args.internal_ros2_observer:
        if args.observer_out is None:
            raise ValueError("--observer-out required with --internal-ros2-observer")
        return _run_internal_ros2_observer(
            args.hb_topic,
            args.observer_out,
            args.observer_stop_file,
        )

    try:
        validated_topic = _validate_hb_topic(
            args.hb_topic,
            allow_live_station_topic=bool(args.allow_live_station_topic),
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    report = run_coexistence_e3(
        duration_s=args.duration_s,
        saebyeokctl_bin=args.saebyeokctl_bin.resolve(),
        gated_bin=args.gated_bin.resolve(),
        hb_topic=validated_topic,
        allow_live_station_topic=bool(args.allow_live_station_topic),
    )
    out_path = args.json_out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    h1 = report["hypotheses"]["H1_vision_infer_sla_under_llm_load"]
    h2 = report["hypotheses"]["H2_ai_gate_10hz_isolation_and_chrony"]
    h5 = report["hypotheses"]["H5_zero_conflict_coexistence_and_readonly_ros2"]
    print(
        f"SAEBYEOK E3 COEXISTENCE ({report['evidence_class']}, {report['configured_duration_s']:.1f}s): "
        f"{'PASS' if report['passed'] else 'FAIL'}"
    )
    print(
        f"  [{'PASS' if h1['passed'] else 'FAIL'}] H1 /v1/infer SLA under LLM load: "
        f"n={h1['observed_samples']} rtt_p99={h1['observed_rtt_p99_ms']}ms "
        f"srv_p99={h1['observed_server_infer_p99_ms']}ms llm_turns={h1['observed_llm_turns']}"
    )
    print(
        f"  [{'PASS' if h2['passed'] else 'FAIL'}] H2 10Hz AI Gate & Chrony: "
        f"chrony_bound={h2['observed_chrony_bound_ms']}ms n={h2['observed_hb_samples']}>={h2['min_expected_hb']} "
        f"p50={h2['observed_hb_p50_gap_ms']}ms p99={h2['observed_hb_p99_gap_ms']}ms "
        f"max={h2['observed_hb_max_gap_ms']}ms trailing_silence={h2['observed_trailing_silence_ms']}ms "
        f"obs_exc={h2['observed_observer_exception_count']} gate_lock={h2['observed_gate_lock']} "
        f"estop={h2['observed_estop']} libcuda_maps={h2['observed_libcuda_mappings']}"
    )
    print(
        f"  [{'PASS' if h5['passed'] else 'FAIL'}] H5 Host Coexistence & ReadOnly ROS 2: "
        f"dds_pubs={h5['ros2_reader_dds_publishers']} snap_pubs={h5['ros2_reader_snapshot_publishers']} "
        f"max_swap={h5['max_vmswap_kb_across_all_daemons']}kB "
        f"host_unchanged={h5['host_listeners_unchanged']} orphans={h5['orphan_pids_count']}"
    )
    rel_out = out_path.relative_to(REPO_ROOT).as_posix() if out_path.is_relative_to(REPO_ROOT) else out_path.name
    print(f"Report written: {rel_out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
