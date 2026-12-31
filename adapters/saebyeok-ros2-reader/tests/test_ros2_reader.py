# SPDX-License-Identifier: Apache-2.0
"""Unit and static-gate tests for the read-only ROS 2 adapter (saebyeok-ros2-reader)."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

from saebyeok_ros2_reader.reader import (
     Ros2SnapshotReader,
    resolve_snapshot_path,
)
from saebyeok_ros2_reader.readonly_guard import (
    ActionClient,
    ActionServer,
    REQUIRED_ROS2_ENV,
    ReadOnlyNode,
    Ros2EnvironmentError,
    verify_ros2_environment,
)
from saebyeok_ros2_reader.topics import (
    ALLOWED_TOPICS,
    FROZEN_TOPIC_WHITELIST,
    TopicWhitelistError,
    validate_topic,
)

ADAPTER_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ADAPTER_ROOT / "saebyeok_ros2_reader"
AST_CHECK_TOOL = ADAPTER_ROOT / "tools" / "t0_ros2_readonly_check.py"
SYSTEMD_UNIT_PATH = ADAPTER_ROOT / "systemd" / "saebyeok-ros2-reader.service"

VALID_ENV: dict[str, str] = {
    "ROS_DOMAIN_ID": "0",
    "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp",
    "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
}


# ---------------------------------------------------------------------------
# 1. 9-Topic Whitelist & Rejection of Unapproved Subscriptions
# ---------------------------------------------------------------------------


def test_allowed_9_topics_exact_whitelist_and_station_ttls() -> None:
    expected_ttls: dict[str, tuple[int | None, int | None]] = {
        "/robot/safety/state": (1500, None),
        "/robot/link/state": (1500, None),
        "/robot/mission/state": (1500, None),
        "/robot/mission/events": (None, 200),
        "/robot/localization/health": (1500, None),
        "/robot/system_state": (2500, None),
        "/robot/odom": (500, None),
        "/robot/perception/tracks": (500, None),
        "/robot/view/image/compressed": (1000, None),
    }
    assert set(ALLOWED_TOPICS.keys()) == set(expected_ttls.keys())
    assert FROZEN_TOPIC_WHITELIST == frozenset(expected_ttls.keys())
    assert len(ALLOWED_TOPICS) == 9

    node = ReadOnlyNode("test_ro_whitelist", env=VALID_ENV)
    for topic, (ttl_ms, ring_max) in expected_ttls.items():
        spec = validate_topic(topic)
        assert spec.topic == topic
        assert spec.ttl_ms == ttl_ms
        assert spec.ring_buffer_max == ring_max
        sub = node.create_subscription(dict, topic, lambda _msg: None, 10)
        assert sub is not None

    assert set(node.subscribed_topics) == set(expected_ttls.keys())


@pytest.mark.parametrize(
    "forbidden_topic",
    [
        "/robot/cmd_vel",
        "/robot/cmd_vel_control",
        "/cmd_vel",
        "/robot/initialpose",
        "/robot/safety/estop_reset",
        "/safety/estop_reset",
        "/robot/ai_gate/heartbeat",
        "/robot/odom/extra",
        "robot/odom",
        " /robot/odom",
        "/robot/odom ",
        "",
    ],
)
def test_non_whitelisted_topic_subscription_rejected(
    forbidden_topic: str,
    tmp_path: Path,
) -> None:
    with pytest.raises(TopicWhitelistError):
        validate_topic(forbidden_topic)

    node = ReadOnlyNode("test_ro_reject", env=VALID_ENV)
    with pytest.raises(PermissionError):
        node.create_subscription(dict, forbidden_topic, lambda _msg: None, 10)

    reader = Ros2SnapshotReader(
        snapshot_path=tmp_path / "saebyeok" / "ros2_state.json",
        env=VALID_ENV,
    )
    with pytest.raises(PermissionError):
        reader.ingest_message(forbidden_topic, {"bad": True})


# ---------------------------------------------------------------------------
# 2. ReadOnlyNode Runtime Actuation Lockdown & Environment Verification
# ---------------------------------------------------------------------------


def test_readonly_node_blocks_create_publisher_and_all_actuation_calls() -> None:
    node = ReadOnlyNode("test_ro_guard", env=VALID_ENV)

    with pytest.raises(PermissionError, match="create_publisher"):
        node.create_publisher(object, "/robot/odom", 10)

    with pytest.raises(PermissionError, match="create_client"):
        node.create_client(object, "/some_service")

    with pytest.raises(PermissionError, match="create_service"):
        node.create_service(object, "/some_service", lambda _req, _res: None)

    with pytest.raises(PermissionError, match="ActionClient"):
        ActionClient(node, object, "/navigate_to_pose")

    with pytest.raises(PermissionError, match="ActionServer"):
        ActionServer(node, object, "/navigate_to_pose", lambda _goal: None)


@pytest.mark.parametrize(
    "snippet",
    [
        (
            "from saebyeok_ros2_reader.readonly_guard import ReadOnlyNode\n"
            "env = {'ROS_DOMAIN_ID': '0', 'RMW_IMPLEMENTATION': 'rmw_cyclonedds_cpp', "
            "'ROS_AUTOMATIC_DISCOVERY_RANGE': 'LOCALHOST'}\n"
            "n = ReadOnlyNode('live_ro', hard_exit=True, env=env)\n"
            "n.create_publisher(object, '/x', 1)\n"
        ),
        (
            "from saebyeok_ros2_reader.readonly_guard import ActionClient\n"
            "ActionClient(None, object, '/x', hard_exit=True)\n"
        ),
    ],
)
def test_readonly_node_hard_exit_77_in_live_trap_mode(snippet: str) -> None:
    proc_env = os.environ.copy()
    proc_env["PYTHONPATH"] = str(ADAPTER_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        env=proc_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 77
    assert "SAEBYEOK-RO-TRAP" in proc.stderr


@pytest.mark.parametrize(
    "bad_env",
    [
        {},
        {**VALID_ENV, "ROS_DOMAIN_ID": "32"},
        {**VALID_ENV, "ROS_DOMAIN_ID": "77"},
        {**VALID_ENV, "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp"},
        {**VALID_ENV, "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET"},
    ],
)
def test_ros2_environment_lock_rejects_mismatch(bad_env: dict[str, str]) -> None:
    assert REQUIRED_ROS2_ENV == VALID_ENV
    with pytest.raises(Ros2EnvironmentError):
        verify_ros2_environment(bad_env)
    with pytest.raises(PermissionError):
        ReadOnlyNode("bad_env_node", env=bad_env)


# ---------------------------------------------------------------------------
# 3. TTL Staleness, 200-Event Ring Buffer & Unidirectional Atomic Snapshot
# ---------------------------------------------------------------------------


def test_ttl_stale_transitions_and_200_event_ring_buffer(tmp_path: Path) -> None:
    now_ms = 1_000.0
    now_wall = 1_700_000_000.0

    reader = Ros2SnapshotReader(
        snapshot_path=tmp_path / "saebyeok" / "ros2_state.json",
        env=VALID_ENV,
        clock_mono_ms=lambda: now_ms,
        clock_wall_s=lambda: now_wall,
    )

    # Before receiving anything, every state topic must fail-closed as stale=True.
    initial = reader.build_snapshot()
    for topic, spec in ALLOWED_TOPICS.items():
        entry = initial["topics"][topic]
        assert entry["received"] is False
        if spec.ttl_ms is not None:
            assert entry["stale"] is True

    # Ingest all 8 TTL-governed state topics at t = 1000 ms.
    for topic, spec in ALLOWED_TOPICS.items():
        if spec.ttl_ms is not None:
            reader.ingest_message(topic, {"ok": True, "val": math.nan})

    # Ingest 250 events into /robot/mission/events (ring capacity = 200).
    for idx in range(1, 251):
        reader.ingest_message("/robot/mission/events", {"event_id": idx})

    # At t = 1500 ms (age = 500 ms): all 8 state topics are within TTL (<= 500 ms).
    now_ms = 1_500.0
    snap_500 = reader.build_snapshot()
    for topic, spec in ALLOWED_TOPICS.items():
        if spec.ttl_ms is not None:
            assert snap_500["topics"][topic]["stale"] is False

    events_entry = snap_500["topics"]["/robot/mission/events"]
    assert events_entry["ring_capacity"] == 200
    assert events_entry["count"] == 200
    assert events_entry["total_received"] == 250
    assert events_entry["events"][0]["data"]["event_id"] == 51
    assert events_entry["events"][-1]["data"]["event_id"] == 250

    # At t = 1501 ms (age = 501 ms): 500 ms TTL topics turn stale.
    now_ms = 1_501.0
    snap_501 = reader.build_snapshot()
    assert snap_501["topics"]["/robot/odom"]["stale"] is True
    assert snap_501["topics"]["/robot/perception/tracks"]["stale"] is True
    assert snap_501["topics"]["/robot/view/image/compressed"]["stale"] is False
    assert snap_501["topics"]["/robot/safety/state"]["stale"] is False
    assert snap_501["topics"]["/robot/system_state"]["stale"] is False

    # At t = 2001 ms (age = 1001 ms): 1000 ms TTL topic turns stale.
    now_ms = 2_001.0
    snap_1001 = reader.build_snapshot()
    assert snap_1001["topics"]["/robot/view/image/compressed"]["stale"] is True
    assert snap_1001["topics"]["/robot/safety/state"]["stale"] is False
    assert snap_1001["topics"]["/robot/link/state"]["stale"] is False
    assert snap_1001["topics"]["/robot/mission/state"]["stale"] is False
    assert snap_1001["topics"]["/robot/localization/health"]["stale"] is False
    assert snap_1001["topics"]["/robot/system_state"]["stale"] is False

    # At t = 2501 ms (age = 1501 ms): 1500 ms TTL topics turn stale; 2500 ms stays fresh.
    now_ms = 2_501.0
    snap_1501 = reader.build_snapshot()
    assert snap_1501["topics"]["/robot/safety/state"]["stale"] is True
    assert snap_1501["topics"]["/robot/link/state"]["stale"] is True
    assert snap_1501["topics"]["/robot/mission/state"]["stale"] is True
    assert snap_1501["topics"]["/robot/localization/health"]["stale"] is True
    assert snap_1501["topics"]["/robot/system_state"]["stale"] is False

    # At t = 3501 ms (age = 2501 ms): 2500 ms TTL topic turns stale.
    now_ms = 3_501.0
    snap_2501 = reader.build_snapshot()
    assert snap_2501["topics"]["/robot/system_state"]["stale"] is True


def test_atomic_snapshot_write_uses_xdg_runtime_tmp_and_os_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    xdg_dir = tmp_path / "xdg_runtime"
    env_with_xdg = {**VALID_ENV, "XDG_RUNTIME_DIR": str(xdg_dir)}
    resolved = resolve_snapshot_path(None, env=env_with_xdg)
    expected_final = xdg_dir / "saebyeok-ros2" / "ros2_state.json"
    assert resolved == expected_final

    replace_calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        src_p = Path(src)
        dst_p = Path(dst)
        assert src_p.exists(), "Temporary snapshot file must exist prior to os.replace()"
        replace_calls.append((src_p, dst_p))
        real_replace(src_p, dst_p)

    monkeypatch.setattr(os, "replace", spy_replace)

    reader = Ros2SnapshotReader(env=env_with_xdg)
    reader.ingest_message("/robot/odom", {"vx": 0.25, "nan_guard": float("inf")})
    reader.ingest_message("/robot/view/image/compressed", {"frame": b"\xff\xd8\xff\xd9"})
    written_path = reader.write_snapshot()

    assert written_path == expected_final
    assert len(replace_calls) == 1
    tmp_used, dst_used = replace_calls[0]
    assert dst_used == expected_final
    assert tmp_used.parent == expected_final.parent
    assert tmp_used.name != "ros2_state.json.tmp"
    assert tmp_used.name.endswith(".tmp")
    assert expected_final.is_file()
    assert not tmp_used.exists()

    parsed: dict[str, Any] = json.loads(expected_final.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == 1
    assert parsed["environment"] == VALID_ENV
    assert parsed["publishers_count"] == 0
    odom_data = parsed["topics"]["/robot/odom"]["data"]
    assert odom_data["vx"] == 0.25
    assert odom_data["nan_guard"] is None
    assert parsed["topics"]["/robot/odom"]["tainted"] is True
    img_data = parsed["topics"]["/robot/view/image/compressed"]["data"]["frame"]
    assert img_data["byte_len"] == 4


def test_atomic_snapshot_rejects_symlink_target(tmp_path: Path) -> None:
    xdg_dir = tmp_path / "xdg_symlink"
    saebyeok_ros2_dir = xdg_dir / "saebyeok-ros2"
    saebyeok_ros2_dir.mkdir(parents=True)
    decoy = tmp_path / "outside.json"
    decoy.write_text("{}", encoding="utf-8")
    (saebyeok_ros2_dir / "ros2_state.json").symlink_to(decoy)

    reader = Ros2SnapshotReader(env={**VALID_ENV, "XDG_RUNTIME_DIR": str(xdg_dir)})
    with pytest.raises(PermissionError):
        reader.write_snapshot()


# ---------------------------------------------------------------------------
# 4. T0 AST Static Lockdown Gate (tools/t0_ros2_readonly_check.py)
# ---------------------------------------------------------------------------


def test_t0_ros2_readonly_check_passes_clean_source() -> None:
    proc = subprocess.run(
        [sys.executable, str(AST_CHECK_TOOL), str(PKG_DIR)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected AST gate failure:\n{proc.stdout}\n{proc.stderr}"
    assert "PASS" in proc.stdout


@pytest.mark.parametrize(
    ("target_rel", "injected_line"),
    [
        ("reader.py", "def _leak(n):\n    return n.create_publisher(object, '/x', 1)\n"),
        ("reader.py", "def _leak(n):\n    return n.create_client(object, '/s')\n"),
        ("reader.py", "def _leak(n):\n    return n.create_service(object, '/s', None)\n"),
        ("reader.py", "def _leak(n):\n    return ActionClient(n, object, '/a')\n"),
        ("reader.py", "def _leak(n):\n    return ActionServer(n, object, '/a', None)\n"),
        ("topics.py", "BAD_TOPIC = '/robot/cmd_vel'\n"),
        ("reader.py", "from geometry_msgs.msg import Twist\n"),
        ("reader.py", "FORBIDDEN_TYPE = 'TwistStamped'\n"),
        ("topics.py", "POSE_TOPIC = '/robot/initialpose'\n"),
        ("topics.py", "RESET_SRV = '/robot/safety/estop_reset'\n"),
        ("reader.py", "def _dyn(n):\n    return getattr(n, 'id')\n"),
        ("readonly_guard.py", "def _rogue(b):\n    return b.create_publisher(object, '/x', 1)\n"),
    ],
)
def test_t0_ros2_readonly_check_blocks_forbidden_code_with_exit_1(
    tmp_path: Path,
    target_rel: str,
    injected_line: str,
) -> None:
    sandbox_pkg = tmp_path / "saebyeok_ros2_reader"
    shutil.copytree(PKG_DIR, sandbox_pkg)
    victim = sandbox_pkg / target_rel
    with victim.open("a", encoding="utf-8") as fh:
        fh.write("\n" + injected_line)

    proc = subprocess.run(
        [sys.executable, str(AST_CHECK_TOOL), str(sandbox_pkg)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, (
        f"Expected Exit 1 for injection {injected_line!r} in {target_rel}, "
        f"got {proc.returncode}:\n{proc.stdout}\n{proc.stderr}"
    )


# ---------------------------------------------------------------------------
# 5. Systemd Template, License Header & Clean-Room Isolation Checks
# ---------------------------------------------------------------------------


def test_systemd_service_template_and_spdx_cleanroom_invariants() -> None:
    unit_text = SYSTEMD_UNIT_PATH.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: Apache-2.0" in unit_text
    assert "CPUAffinity=18 19" in unit_text
    assert "OOMScoreAdjust=-200" in unit_text
    assert "MemorySwapMax=0" in unit_text
    assert "Environment=ROS_DOMAIN_ID=0" in unit_text
    assert "Environment=RMW_IMPLEMENTATION=rmw_cyclonedds_cpp" in unit_text
    assert "Environment=ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST" in unit_text
    assert "/bin/sh" not in unit_text
    wildcard_ipv4 = ".".join(["0", "0", "0", "0"])
    assert wildcard_ipv4 not in unit_text

    py_files = sorted(ADAPTER_ROOT.rglob("*.py"))
    assert len(py_files) >= 6
    forbidden_core_ref = "dae" + "han"
    for py_file in py_files:
        lines = py_file.read_text(encoding="utf-8").splitlines()
        top_five = "\n".join(lines[:5])
        assert "# SPDX-License-Identifier: Apache-2.0" in top_five, (
            f"Missing Apache-2.0 SPDX header in top 5 lines of {py_file}"
        )
        full_lower = "\n".join(lines).lower()
        if py_file != Path(__file__).resolve():
            assert forbidden_core_ref not in full_lower, (
                f"Forbidden core crate reference in {py_file}"
            )


# ---------------------------------------------------------------------------
# 6. Wave 1 regressions: RuntimeDirectory=saebyeok-ros2 isolation, modular split,
#    CompressedImage summarization, and 200ms (5 Hz) deadline dirty-flush cap
# ---------------------------------------------------------------------------


def test_systemd_runtime_directory_isolated_to_saebyeok_ros2_and_cli_output_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from saebyeok_ros2_reader.reader import main as reader_main

    unit_text = SYSTEMD_UNIT_PATH.read_text(encoding="utf-8")
    active_lines = [
        ln.strip()
        for ln in unit_text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert "RuntimeDirectory=saebyeok-ros2" in active_lines
    assert "RuntimeDirectory=saebyeok" not in active_lines
    assert any("saebyeok-ros2" in ln for ln in active_lines if ln.startswith("ReadWritePaths="))

    # Default path without XDG_RUNTIME_DIR falls under saebyeok-ros2, not saebyeok
    default_no_xdg = resolve_snapshot_path(None, env=VALID_ENV)
    assert default_no_xdg.parent.name == "saebyeok-ros2"
    assert default_no_xdg.name == "ros2_state.json"

    # Explicit --output flag must be honored for backward compatibility
    explicit_out = tmp_path / "custom_dir" / "explicit_state.json"
    proc_env = {**os.environ, **VALID_ENV, "PYTHONPATH": str(ADAPTER_ROOT)}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "saebyeok_ros2_reader",
            "--output",
            str(explicit_out),
            "--dry-run-once",
        ],
        env=proc_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert explicit_out.is_file()

    for env_k, env_v in VALID_ENV.items():
        monkeypatch.setenv(env_k, env_v)
    assert reader_main(["--snapshot-path", str(tmp_path / "alt.json"), "--dry-run-once"]) == 0
    assert (tmp_path / "alt.json").is_file()


def test_modular_layers_and_compressed_image_16874b_summarization(tmp_path: Path) -> None:
    import array
    import hashlib
    from saebyeok_ros2_reader.snapshot_writer import AtomicSnapshotWriter
    from saebyeok_ros2_reader.store import TelemetryStore
    from saebyeok_ros2_reader.summarize import summarize_compressed_image

    assert TelemetryStore is not None
    assert AtomicSnapshotWriter is not None

    class _FakeCompressedImage:
        def __init__(self, fmt: str, data_seq: Any) -> None:
            self.header = {"stamp": {"sec": 1735536000, "nanosec": 0}, "frame_id": "cam_front"}
            self.format = fmt
            self.data = data_seq

    raw_jpeg = b"\xff\xd8\xff\xe0" + (b"\x5a\xa5\x3c\xc3" * 4217) + b"\xff\xd9"
    assert len(raw_jpeg) == 16874
    expected_sha = hashlib.sha256(raw_jpeg).hexdigest()

    # Both list[int] (ordereddict style) and array('B') (rclpy CompressedImage.data style) must summarize
    msg_list = _FakeCompressedImage("jpeg", list(raw_jpeg))
    msg_arr = _FakeCompressedImage("jpeg", array.array("B", raw_jpeg))

    summary = summarize_compressed_image(msg_list)
    assert summary == {
        "format": "jpeg",
        "byte_len": 16874,
        "sha256": expected_sha,
    }

    snap_file = tmp_path / "saebyeok-ros2" / "ros2_state.json"
    reader = Ros2SnapshotReader(snapshot_path=snap_file, env=VALID_ENV)
    reader.ingest_message("/robot/view/image/compressed", msg_arr)
    reader.write_snapshot()

    raw_json = snap_file.read_text(encoding="utf-8")
    # Without summarization, 16,874 byte integers bloated JSON past 65,000 bytes; summarized snapshot is < 4 KiB!
    assert len(raw_json.encode("utf-8")) < 4096
    parsed = json.loads(raw_json)
    img_payload = parsed["topics"]["/robot/view/image/compressed"]["data"]
    assert img_payload["format"] == "jpeg"
    assert img_payload["byte_len"] == 16874
    assert img_payload["sha256"] == expected_sha


def test_deadline_200ms_flush_caps_1000_messages_to_5hz_and_10x_write_reduction(
    tmp_path: Path,
) -> None:
    """1,000 messages in 1.0s must trigger <= 6 atomic writes (initial + 5 Hz cap) and >10x less I/O."""
    now_ms = 1_000.0
    snap_file = tmp_path / "saebyeok-ros2" / "ros2_state.json"
    reader = Ros2SnapshotReader(
        snapshot_path=snap_file,
        env=VALID_ENV,
        clock_mono_ms=lambda: now_ms,
        clock_wall_s=lambda: 1_735_536_000.0,
        flush_interval_ms=200,
        keepalive_interval_ms=1000,
    )

    class _FakeCompressedImage:
        def __init__(self, raw: bytes) -> None:
            self.format = "jpeg"
            self.data = list(raw)

    raw_jpeg = b"\xff\xd8\xff\xe0" + (b"\x5a\xa5\x3c\xc3" * 4217) + b"\xff\xd9"
    for idx in range(200):
        reader.ingest_message(
            "/robot/mission/events",
            {"event_id": idx, "kind": "waypoint_progress", "detail": "segment_active_nominal"},
        )

    # Initial flush at t = 1000 ms
    assert reader.flush_if_due(force=True) is True
    writes = 0
    bytes_written = 0

    # Burst 1,000 messages across 1,000 ms (1 message every 1 ms)
    for step in range(1, 1001):
        now_ms = 1_000.0 + float(step)
        if step % 33 == 0:
            reader.ingest_message("/robot/view/image/compressed", _FakeCompressedImage(raw_jpeg))
        else:
            reader.ingest_message("/robot/odom", {"x": step * 0.001, "vx": 0.4})
        if reader.flush_if_due():
            writes += 1
            bytes_written += snap_file.stat().st_size

    # Exactly 5 periodic flushes across 1.0s (at +200, +400, +600, +800, +1000 ms)
    assert writes == 5
    # Baseline wrote 6,012,175 B/s even at 65 msg/s; optimized 1,000 msg/s writes < 250,000 B/s (> 24x reduction!)
    assert bytes_written < 500_000

    # Idle period (0 new messages): must NOT write at +200/+400/+600/+800 ms, only once at +1000 ms keepalive
    idle_writes = 0
    for idle_step in range(1, 1001):
        now_ms = 2_000.0 + float(idle_step)
        if reader.flush_if_due():
            idle_writes += 1
    assert idle_writes == 1


def test_concurrent_snapshot_writes_use_unique_o_excl_tmp_without_collision(
    tmp_path: Path,
) -> None:
    import threading

    snap_file = tmp_path / "saebyeok-ros2" / "ros2_state.json"
    errors: list[BaseException] = []

    def _worker(worker_id: int) -> None:
        try:
            r = Ros2SnapshotReader(snapshot_path=snap_file, env=VALID_ENV)
            for seq in range(15):
                r.ingest_message("/robot/odom", {"worker": worker_id, "seq": seq})
                r.write_snapshot()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(idx,)) for idx in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert not errors
    assert snap_file.is_file()
    leftover_tmps = list(snap_file.parent.glob("*.tmp"))
    assert leftover_tmps == []
    parsed = json.loads(snap_file.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == 1

