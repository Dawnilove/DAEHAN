# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `saebyeok-ai-gate` (10 Hz pure-CPU heartbeat daemon & chrony guard).

Covers:
  1. Zero-GPU / `libcuda` self-verification & static Apache-2.0 / zero-ML import audit
  2. `chronyc -c tracking` CSV parsing (valid, -33.9 ms rejection, stratum errors, malformed inputs)
  3. 10.0 Hz (100.0 ms) 20-tick continuous emission jitter and monotonic `seq` verification
  4. Uninterrupted 10 Hz heartbeat emission under resident LLM engine OOM / crash / hang
  5. `systemd/saebyeok-ai-gate.service` security & isolation directive contract verification
"""
from __future__ import annotations

import ast
from pathlib import Path
import time

import pytest

import check_chrony_gate
from saebyeok_ai_gate.clock_guard import (
    EXIT_CLOCK_UNSYNCED,
    ChronyCheckResult,
    ChronyParseError,
    ChronyRuntimeMonitor,
    evaluate_chrony_gate,
    parse_chrony_tracking_csv,
)
from saebyeok_ai_gate.heartbeat_daemon import (
    DEFAULT_SOURCE_ID,
    UINT32_MAX,
    AtomicBool,
    GpuContaminationError,
    HeartbeatDaemon,
    HeartbeatGenerator,
    InMemoryTransport,
    verify_zero_gpu_contamination,
)

ADAPTER_ROOT = Path(__file__).resolve().parent.parent

# Standard 14-column `chronyc -c tracking` CSV fixtures:
# ref_id,ref_name,stratum,ref_time,system_time,last_offset,rms_offset,freq_ppm,resid_freq,skew,root_delay,root_dispersion,update_interval,leap_status
CSV_HEALTHY = (
    "A29FC801,162.159.200.1,2,1735536000.123456789,"
    "-0.000420000,-0.000050000,0.000120000,4.123,0.002,0.031,"
    "0.008500000,0.001100000,64.2,Normal\n"
)

# Real-host `systemd-timesyncd` drift fixture (-33.9 ms offset -> MUST REJECT)
CSV_OFFSET_MINUS_33_9_MS = (
    "A29FC801,162.159.200.1,2,1735536000.123456789,"
    "-0.033900000,-0.031000000,0.014237000,15.200,0.120,1.450,"
    "0.015000000,0.001200000,64.0,Normal\n"
)

CSV_DISPERSION_PUSHES_OVER_10_MS = (
    "A29FC801,162.159.200.1,3,1735536000.123456789,"
    "0.004500000,0.001000000,0.002000000,3.000,0.010,0.100,"
    "0.010000000,0.006000000,64.0,Normal\n"
)

CSV_EXACT_10_MS_BOUNDARY = (
    "A29FC801,162.159.200.1,2,1735536000.123456789,"
    "-0.008000000,-0.001000000,0.001000000,1.000,0.001,0.050,"
    "0.005000000,0.002000000,64.0,Normal\n"
)

CSV_STRATUM_ZERO = (
    "00000000,,0,0.000000000,"
    "0.000000000,0.000000000,0.000000000,0.000,0.000,0.000,"
    "0.000000000,0.000000000,0.0,Normal\n"
)

CSV_STRATUM_11 = (
    "A29FC801,162.159.200.1,11,1735536000.123456789,"
    "0.000100000,0.000010000,0.000050000,1.000,0.001,0.010,"
    "0.004000000,0.000500000,64.0,Normal\n"
)

CSV_NOT_SYNCHRONISED = (
    "7F7F0101,127.127.1.1,2,1735536000.123456789,"
    "0.000000000,0.000000000,0.000000000,0.000,0.000,0.000,"
    "0.000000000,0.000000000,0.0,Not synchronised\n"
)


# ---------------------------------------------------------------------------
# 1. Zero-GPU / `libcuda` self-verification & Apache-2.0 source hygiene tests
# ---------------------------------------------------------------------------


def test_live_process_has_zero_gpu_libraries_loaded() -> None:
    """Self-verification against real `/proc/self/maps` and `sys.modules` must pass."""
    verify_zero_gpu_contamination()


def test_gpu_self_check_rejects_libcuda_and_libnvidia_in_proc_maps() -> None:
    """Any mapped `libcuda` or `libnvidia` shared object must abort startup immediately."""
    fake_maps_cuda = (
        "7f1234000000-7f1234020000 r-xp 00000000 103:02 12345 /usr/lib/x86_64-linux-gnu/libc.so.6\n"
        "7f1235000000-7f1236800000 r-xp 00000000 103:02 99999 /usr/lib/x86_64-linux-gnu/libcuda.so.550.120\n"
    )
    with pytest.raises(GpuContaminationError, match="libcuda"):
        verify_zero_gpu_contamination(maps_text=fake_maps_cuda, loaded_modules={})

    fake_maps_nvidia = (
        "7f1235000000-7f1235200000 r-xp 00000000 103:02 88888 /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1\n"
    )
    with pytest.raises(GpuContaminationError, match="libnvidia"):
        verify_zero_gpu_contamination(maps_text=fake_maps_nvidia, loaded_modules={})


@pytest.mark.parametrize("bad_module", ["torch", "torch.cuda", "onnxruntime", "tensorrt"])
def test_gpu_self_check_rejects_ml_modules(bad_module: str) -> None:
    """Any imported ML/GPU module in `sys.modules` must fail self-verification."""
    with pytest.raises(GpuContaminationError):
        verify_zero_gpu_contamination(maps_text="", loaded_modules={bad_module: object()})


def test_all_python_files_have_spdx_apache2_header_and_zero_ml_imports() -> None:
    """Every `.py` file must declare Apache-2.0 in top 5 lines and import zero ML packages."""
    forbidden_imports = {"torch", "onnxruntime", "tensorrt", "pycuda", "cupy"}
    py_files = sorted(ADAPTER_ROOT.rglob("*.py"))
    assert len(py_files) >= 4

    for py_path in py_files:
        lines = py_path.read_text(encoding="utf-8").splitlines()
        top_five = "\n".join(lines[:5])
        assert "# SPDX-License-Identifier: Apache-2.0" in top_five, (
            f"Missing Apache-2.0 SPDX header in top 5 lines of {py_path}"
        )

        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_pkg = alias.name.split(".", 1)[0]
                    assert root_pkg not in forbidden_imports, f"Forbidden import {alias.name} in {py_path}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                root_pkg = node.module.split(".", 1)[0]
                assert root_pkg not in forbidden_imports, f"Forbidden from-import {node.module} in {py_path}"


# ---------------------------------------------------------------------------
# 2. `chronyc -c tracking` CSV parser and `< 10.0 ms` gate tests
# ---------------------------------------------------------------------------


def test_chrony_csv_healthy_passes_gate_and_cli() -> None:
    """Stratum 2 with |-0.42 ms| + 1.10 ms = 1.52 ms (< 10.0 ms) must pass."""
    rec = parse_chrony_tracking_csv(CSV_HEALTHY)
    assert rec.stratum == 2
    assert pytest.approx(rec.signed_offset_ms, abs=1e-6) == -0.42
    assert pytest.approx(rec.root_dispersion_ms, abs=1e-6) == 1.10
    assert pytest.approx(rec.total_bound_ms, abs=1e-6) == 1.52

    verdict = evaluate_chrony_gate(CSV_HEALTHY, max_bound_ms=10.0)
    assert verdict.passed is True
    assert verdict.reason == "ok"

    exit_code = check_chrony_gate.main(["--csv-input", CSV_HEALTHY, "--max-bound-ms", "10.0"])
    assert exit_code == 0


def test_chrony_csv_rejects_minus_33_9_ms_offset() -> None:
    """Host `systemd-timesyncd`-level offset (-33.9 ms) must be rejected deterministically."""
    verdict = evaluate_chrony_gate(CSV_OFFSET_MINUS_33_9_MS, max_bound_ms=10.0)
    assert verdict.passed is False
    assert verdict.reason == "bound_exceeded"
    assert pytest.approx(verdict.signed_offset_ms, abs=1e-4) == -33.9
    assert verdict.total_bound_ms >= 35.0

    exit_code = check_chrony_gate.main(
        ["--csv-input", CSV_OFFSET_MINUS_33_9_MS, "--max-bound-ms", "10.0"]
    )
    assert exit_code == EXIT_CLOCK_UNSYNCED


def test_chrony_csv_rejects_combined_offset_plus_dispersion_and_exact_boundary() -> None:
    """(|offset| + root_dispersion)*1000 >= 10.0 ms must fail even when |offset| alone < 10 ms."""
    verdict_combined = evaluate_chrony_gate(CSV_DISPERSION_PUSHES_OVER_10_MS, max_bound_ms=10.0)
    assert verdict_combined.passed is False
    assert verdict_combined.reason == "bound_exceeded"
    assert pytest.approx(verdict_combined.total_bound_ms, abs=1e-4) == 10.5

    verdict_boundary = evaluate_chrony_gate(CSV_EXACT_10_MS_BOUNDARY, max_bound_ms=10.0)
    assert verdict_boundary.passed is False
    assert verdict_boundary.reason == "bound_exceeded"
    assert pytest.approx(verdict_boundary.total_bound_ms, abs=1e-6) == 10.0


@pytest.mark.parametrize("stratum_ok", [1, 10])
def test_chrony_stratum_inclusive_bounds_1_to_10_pass(stratum_ok: int) -> None:
    """Stratum boundaries 1 and 10 must both be accepted when offset bound < 10 ms."""
    csv_row = (
        f"A29FC801,162.159.200.1,{stratum_ok},1735536000.0,"
        "0.000200000,0.0,0.000100000,1.0,0.0,0.0,0.001000000,0.000500000,64.0,Normal\n"
    )
    verdict = evaluate_chrony_gate(csv_row, max_bound_ms=10.0)
    assert verdict.passed is True


def test_chrony_csv_rejects_invalid_stratum_and_unsynchronised_leap() -> None:
    """Stratum 0, Stratum > 10 (e.g. 11, 16), and 'Not synchronised' must all be rejected."""
    v_zero = evaluate_chrony_gate(CSV_STRATUM_ZERO, max_bound_ms=10.0)
    assert v_zero.passed is False
    assert v_zero.reason in {"unsynchronised_leap_status", "invalid_stratum"}

    v_eleven = evaluate_chrony_gate(CSV_STRATUM_11, max_bound_ms=10.0)
    assert v_eleven.passed is False
    assert v_eleven.reason == "invalid_stratum"

    v_unsync = evaluate_chrony_gate(CSV_NOT_SYNCHRONISED, max_bound_ms=10.0)
    assert v_unsync.passed is False
    assert v_unsync.reason == "unsynchronised_leap_status"


@pytest.mark.parametrize(
    "bad_csv",
    [
        "",
        "   \n",
        "only,three,columns\n",
        "A29FC801,host,not_an_int,0,0,0,0,0,0,0,0,0,0,Normal\n",
        "A29FC801,host,2,0,nan,0,0,0,0,0,0,0,0,Normal\n",
        "A29FC801,host,2,0,0,0,0,0,0,0,0,-0.001,0,Normal\n",
    ],
)
def test_chrony_parser_rejects_malformed_inputs(bad_csv: str) -> None:
    with pytest.raises(ChronyParseError):
        parse_chrony_tracking_csv(bad_csv)


def test_chrony_runtime_monitor_updates_in_background() -> None:
    """Runtime monitor must poll non-blockingly and invoke violation callback on drift."""
    responses = iter([CSV_HEALTHY, CSV_OFFSET_MINUS_33_9_MS])
    violations: list[ChronyCheckResult] = []

    def _fetch() -> str:
        try:
            return next(responses)
        except StopIteration:
            return CSV_OFFSET_MINUS_33_9_MS

    monitor = ChronyRuntimeMonitor(
        interval_s=0.05,
        max_bound_ms=10.0,
        csv_fetcher=_fetch,
        on_violation=violations.append,
    )
    monitor.start()
    try:
        assert monitor.latest is not None
        assert monitor.latest.passed is True
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not violations:
            time.sleep(0.01)
        assert len(violations) >= 1
        assert violations[0].reason == "bound_exceeded"
    finally:
        monitor.stop()


# ---------------------------------------------------------------------------
# 3. 10 Hz (100.0 ms) 20-tick continuous emission jitter & monotonic seq test
# ---------------------------------------------------------------------------


def test_10hz_20_ticks_continuous_jitter_and_monotonic_seq() -> None:
    """20 consecutive 10 Hz ticks must maintain monotonic seq 1..20, source_id='ai_gate', and bounded jitter."""
    transport = InMemoryTransport()
    daemon = HeartbeatDaemon(transport=transport, hz=10.0, source_id="ai_gate")

    emitted = daemon.run(max_ticks=20)
    assert emitted == 20

    samples = transport.snapshot()
    assert len(samples) == 20
    assert [s.seq for s in samples] == list(range(1, 21))
    assert all(s.source_id == DEFAULT_SOURCE_ID for s in samples)
    assert all(s.stamp_sec > 0 and 0 <= s.stamp_nanosec < 1_000_000_000 for s in samples)

    intervals_ms = transport.intervals_ms()
    assert len(intervals_ms) == 19
    mean_dt_ms = sum(intervals_ms) / len(intervals_ms)
    max_dt_ms = max(intervals_ms)
    min_dt_ms = min(intervals_ms)

    # Target period is 100.0 ms; NOVA watchdog gate_lock is 300.0 ms and H2 SLA requires max_gap < 150.0 ms.
    assert 92.0 <= mean_dt_ms <= 108.0, f"mean interval drifted from 100.0 ms: {mean_dt_ms:.3f} ms"
    assert max_dt_ms < 140.0, f"max interval {max_dt_ms:.3f} ms violated < 150 ms safety margin"
    assert min_dt_ms > 70.0, f"min interval {min_dt_ms:.3f} ms indicates bursty emission"


def test_sequence_wraps_cleanly_at_uint32_max() -> None:
    gen = HeartbeatGenerator(source_id="ai_gate")
    gen._seq = UINT32_MAX - 1
    s1 = gen.next_sample(wall_ns=1_500_000_000, mono_ns=100)
    s2 = gen.next_sample(wall_ns=1_600_000_000, mono_ns=200)
    assert s1.seq == UINT32_MAX
    assert s2.seq == 1


# ---------------------------------------------------------------------------
# 4. Resident LLM engine failure / OOM / hang isolation tests
# ---------------------------------------------------------------------------


def test_heartbeat_uninterrupted_during_llm_oom_crash_and_blocking_hang() -> None:
    """Resident LLM engine OOM, crash, or 250 ms probe stall must NEVER interrupt or delay 10 Hz heartbeats."""
    call_idx = 0

    def _chaotic_llm_probe() -> bool:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            raise MemoryError("simulated resident LLM GPU VRAM OOM")
        if call_idx == 2:
            # Simulate a slow/hanging LLM UDS/HTTP socket (> 2 heartbeat periods)
            time.sleep(0.24)
            raise ConnectionRefusedError("simulated resident LLM SIGKILL restart")
        return False

    gate_core_healthy = AtomicBool(True)
    llm_engine_healthy = AtomicBool(True)
    transport = InMemoryTransport()
    daemon = HeartbeatDaemon(
        transport=transport,
        hz=10.0,
        gate_core_healthy=gate_core_healthy,
        llm_engine_healthy=llm_engine_healthy,
        llm_health_probe=_chaotic_llm_probe,
        llm_probe_interval_s=0.03,
    )

    daemon.start_background(max_ticks=12)
    try:
        time.sleep(0.15)
        daemon.report_llm_unhealthy("explicit_llm_engine_oom_notification")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and transport.count() < 12:
            time.sleep(0.02)
    finally:
        daemon.stop()

    samples = transport.snapshot()
    assert len(samples) == 12
    assert [s.seq for s in samples] == list(range(1, 13))
    assert gate_core_healthy.load() is True
    assert llm_engine_healthy.load() is False
    assert daemon.suppressed_ticks == 0

    intervals_ms = transport.intervals_ms()
    assert max(intervals_ms) < 145.0, (
        f"LLM stall bled into 10 Hz heartbeat loop: max_dt_ms={max(intervals_ms):.3f}"
    )


def test_gate_core_unhealthy_atomic_flag_fails_closed() -> None:
    """Only `gate_core_healthy=False` (internal gate fault) suppresses heartbeats."""
    gate_flag = AtomicBool(False)
    transport = InMemoryTransport()
    daemon = HeartbeatDaemon(transport=transport, gate_core_healthy=gate_flag)

    assert daemon.emit_once() is None
    assert transport.count() == 0
    assert daemon.suppressed_ticks == 1

    gate_flag.store(True)
    sample = daemon.emit_once()
    assert sample is not None
    assert sample.seq == 1
    assert transport.count() == 1


# ---------------------------------------------------------------------------
# 5. `systemd/saebyeok-ai-gate.service` template directive verification
# ---------------------------------------------------------------------------


def test_systemd_unit_enforces_ecore_affinity_oom_swap_and_network_isolation() -> None:
    unit_path = ADAPTER_ROOT / "systemd" / "saebyeok-ai-gate.service"
    assert unit_path.is_file()
    content = unit_path.read_text(encoding="utf-8")

    required_directives = [
        "CPUAffinity=16 17",
        "Nice=-10",
        "OOMScoreAdjust=-900",
        "MemorySwapMax=0",
        "IPAddressDeny=any",
        "IPAddressAllow=127.0.0.1/32",
        "check_chrony_gate.py",
    ]
    for directive in required_directives:
        assert directive in content, f"Missing required systemd directive {directive!r} in {unit_path}"


def test_sd_notifier_delivers_ready_and_stopping_over_unix_dgram(tmp_path: Path) -> None:
    """`SdNotifier` must emit `READY=1` and `STOPPING=1` datagrams when `NOTIFY_SOCKET` is configured."""
    import socket as std_socket
    from saebyeok_ai_gate.heartbeat_daemon import SdNotifier

    sock_path = tmp_path / "notify.sock"
    with std_socket.socket(std_socket.AF_UNIX, std_socket.SOCK_DGRAM) as server:
        server.bind(str(sock_path))
        server.settimeout(1.0)

        notifier = SdNotifier(notify_socket=str(sock_path))
        transport = InMemoryTransport()
        daemon = HeartbeatDaemon(transport=transport, hz=20.0, sd_notifier=notifier)
        daemon.run(max_ticks=2)

        received: list[str] = []
        while True:
            try:
                payload = server.recv(256).decode("utf-8")
                received.append(payload)
            except TimeoutError:
                break

    assert "READY=1" in received
    assert "STOPPING=1" in received


# ---------------------------------------------------------------------------
# 6. Wave 1 regressions: isolated topic default, exit 78 guard, publish-based
#    watchdog gating, and CLI --llm-health-url / --llm-token-file wiring
# ---------------------------------------------------------------------------


def test_default_topic_is_isolated_and_live_robot_topic_rejected_exit_78() -> None:
    """Default topic must be `/saebyeok/ai_gate/heartbeat`; `/robot/*` without flag exits 78."""
    from saebyeok_ai_gate import heartbeat_daemon as hbd

    assert hbd.DEFAULT_ROS2_TOPIC == "/saebyeok/ai_gate/heartbeat"

    # Without --allow-live-safety-topic, any /robot/ topic must fail closed with exit code 78
    rc_blocked = hbd.main(
        [
            "--transport",
            "null",
            "--topic",
            "/robot/ai_gate/heartbeat",
            "--chrony-interval-s",
            "0",
            "--max-ticks",
            "1",
        ]
    )
    assert rc_blocked == 78

    # With explicit --allow-live-safety-topic, emission is permitted
    rc_allowed = hbd.main(
        [
            "--transport",
            "null",
            "--topic",
            "/robot/ai_gate/heartbeat",
            "--allow-live-safety-topic",
            "--chrony-interval-s",
            "0",
            "--max-ticks",
            "1",
        ]
    )
    assert rc_allowed == 0


def test_systemd_unit_uses_isolated_topic_explicit_ros2_transport_and_mixed_killmode() -> None:
    unit_path = ADAPTER_ROOT / "systemd" / "saebyeok-ai-gate.service"
    content = unit_path.read_text(encoding="utf-8")
    assert "--topic /saebyeok/ai_gate/heartbeat" in content
    assert "/robot/ai_gate/heartbeat" not in content
    assert "--transport ros2" in content
    assert "KillMode=mixed" in content


def test_watchdog_stops_pinging_when_publish_continuously_fails(tmp_path: Path) -> None:
    """Watchdog `WATCHDOG=1` must only fire while recent publish succeeded (`_last_ok_ns`)."""
    import socket as std_socket
    from saebyeok_ai_gate.heartbeat_daemon import SdNotifier

    class _FailingAfterFirstTransport:
        def __init__(self) -> None:
            self.calls = 0

        def publish(self, sample: object) -> None:
            _ = sample
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("simulated DDS middleware publish stall")

        def close(self) -> None:
            return None

    sock_path = tmp_path / "wd_stall.sock"
    with std_socket.socket(std_socket.AF_UNIX, std_socket.SOCK_DGRAM) as server:
        server.bind(str(sock_path))
        server.settimeout(0.2)

        notifier = SdNotifier(notify_socket=str(sock_path))
        daemon = HeartbeatDaemon(
            transport=_FailingAfterFirstTransport(),
            hz=25.0,
            sd_notifier=notifier,
        )
        # 35 ticks at 25 Hz (~1.4s): tick 1 succeeds at t=0, ticks 2..35 fail -> past 1.0s stall window,
        # so the 1.0s watchdog check must suppress WATCHDOG=1.
        daemon.run(max_ticks=35)

        datagrams: list[str] = []
        while True:
            try:
                datagrams.append(server.recv(256).decode("utf-8"))
            except TimeoutError:
                break

    assert "READY=1" in datagrams
    assert "WATCHDOG=1" not in datagrams


def test_watchdog_pings_when_publish_succeeds_across_interval(tmp_path: Path) -> None:
    """Healthy continuous publishing past 1.0s must emit `WATCHDOG=1`."""
    import socket as std_socket
    from saebyeok_ai_gate.heartbeat_daemon import SdNotifier

    sock_path = tmp_path / "wd_ok.sock"
    with std_socket.socket(std_socket.AF_UNIX, std_socket.SOCK_DGRAM) as server:
        server.bind(str(sock_path))
        server.settimeout(0.2)

        notifier = SdNotifier(notify_socket=str(sock_path))
        transport = InMemoryTransport()
        daemon = HeartbeatDaemon(transport=transport, hz=25.0, sd_notifier=notifier)
        daemon.run(max_ticks=30)

        datagrams: list[str] = []
        while True:
            try:
                datagrams.append(server.recv(256).decode("utf-8"))
            except TimeoutError:
                break

    assert "READY=1" in datagrams
    assert "WATCHDOG=1" in datagrams


def test_cli_llm_health_url_and_token_file_probe_decoupled_from_heartbeat(tmp_path: Path) -> None:
    """`main()` must wire `--llm-health-url` and `--llm-token-file` without blocking heartbeats."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import secrets
    import threading
    from saebyeok_ai_gate import heartbeat_daemon as hbd

    expected_token = "probe_tok_" + secrets.token_hex(12)
    tok_file = tmp_path / "llm_probe.tok"
    tok_file.write_text(expected_token + "\n", encoding="utf-8")

    seen_auth_headers: list[str] = []
    respond_ready = False

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            seen_auth_headers.append(self.headers.get("Authorization", ""))
            code = 200 if respond_ready else 503
            body = b'{"ready":true}' if respond_ready else b'{"ready":false}'
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: object) -> None:
            del fmt, args

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    try:
        rc = hbd.main(
            [
                "--transport",
                "null",
                "--hz",
                "25.0",
                "--chrony-interval-s",
                "0",
                "--llm-health-url",
                f"http://127.0.0.1:{port}/readyz",
                "--llm-token-file",
                str(tok_file),
                "--llm-probe-interval-s",
                "0.05",
                "--max-ticks",
                "4",
            ]
        )
        assert rc == 0
        assert any(h == f"Bearer {expected_token}" for h in seen_auth_headers)
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=1.0)


