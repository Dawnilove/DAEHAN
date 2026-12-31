# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""CLI & GUI entrypoint for DAEHAN Solace (撫民)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

from . import APP_ID, DEFAULT_BRIDGE_URL, DEFAULT_HMAC_KEY_PATH, __version__
from .actuator import SimBackend, SolaceActuator, probe_x11_libraries
from .app import NAJEON_GTK4_CSS, SolaceAppController, run_gtk4_app, validate_gtk4_css
from .client import SolaceBridgeClient, inspect_hmac_key_status
from .eye import (
    FrameChangeDetector,
    capture_x11_root_frame,
    discover_monitors,
    harvest_atspi_elements,
)
from .models import (
    ACCENT_FG,
    ACCENT_JADE,
    DesktopExecOp,
    MonitorRect,
    MotionProfile,
    SolaceMode,
    point_in_monitor_union,
)
from .overlay import OverlayController
from .pointer_motion import HumanPointerGuard, PacerStatus, PointerMotionPacer
from .voice import PipeWireVoicePipeline


def _ensure_x11_env_defaults() -> None:
    """Ensure GTK_THEME is never set and populate default :1 XAUTHORITY on Linux if needed."""
    os.environ.pop("GTK_THEME", None)
    if os.name == "posix" and not os.environ.get("DISPLAY"):
        gdm_xauth = Path(f"/run/user/{os.getuid()}/gdm/Xauthority")
        if gdm_xauth.is_file():
            os.environ.setdefault("DISPLAY", ":1")
            os.environ.setdefault("XAUTHORITY", str(gdm_xauth))


def _audit_svg_asset() -> dict[str, Any]:
    svg_path = Path(__file__).resolve().parent.parent / "assets" / "daehan-solace.svg"
    if not svg_path.is_file():
        return {"exists": False, "valid_xml": False, "under_12kb": False}
    raw = svg_path.read_bytes()
    valid_xml = True
    try:
        root = ET.fromstring(raw)
        viewbox = root.attrib.get("viewBox", "")
    except ET.ParseError:
        valid_xml = False
        viewbox = ""
    return {
        "exists": True,
        "bytes": len(raw),
        "under_12kb": len(raw) < 12 * 1024,
        "valid_xml": valid_xml,
        "viewBox": viewbox,
    }


def run_self_check(
    bridge_url: str = DEFAULT_BRIDGE_URL,
    hmac_key_file: str = DEFAULT_HMAC_KEY_PATH,
    sim: bool = False,
) -> tuple[int, dict[str, Any]]:
    """Run non-disruptive readiness audit covering all Solace subsystems."""
    monitors = discover_monitors(sim=sim)
    elements, atspi_ok = harvest_atspi_elements(monitors, sim=sim)

    # Static-screen suppression check (0 spurious changes on identical frames)
    detector = FrameChangeDetector()
    frame = capture_x11_root_frame(sim=True)
    assert frame is not None
    first_changed = detector.has_changed(*frame)
    second_changed = detector.has_changed(*frame)
    static_suppression_ok = bool(first_changed and not second_changed)

    # Duktio PointerMotionPacer & HumanPointerGuard dry-run
    sleeps: list[int] = []
    pacer = PointerMotionPacer(sleeper=sleeps.append)
    pacer.set_last_position(0.1, 0.1)
    moves: list[tuple[float, float]] = []
    up_count = 0

    def _up() -> None:
        nonlocal up_count
        up_count += 1

    st = pacer.click(
        MotionProfile.NATURAL,
        0.5,
        0.5,
        1,
        lambda nx, ny: (moves.append((nx, ny)), True)[1],
        lambda _tap: True,
        _up,
    )
    guard = HumanPointerGuard(clock=lambda: 10_000)
    guard.record_ai_move_observed(500, 500, True)
    mid_yield = guard.check_mid_action_yield(520, 500, True, now_ms=10_010)
    co_use_profile = guard.effective_profile(MotionProfile.NATURAL, now_ms=15_000)
    pacer_ok = (st is PacerStatus.OK) and (len(moves) >= 6) and (up_count == 1) and mid_yield.yielded and (co_use_profile is MotionProfile.INSTANT)

    # GuideOnly hard-block check on SimActuator
    sim_act = SolaceActuator(monitors=monitors, backend=SimBackend(), sim=True)
    guide_rep = sim_act.execute_ops([DesktopExecOp("PointerMove", {"x_px": 1500, "y_px": 500})], SolaceMode.GUIDE_ONLY)
    guide_block_ok = guide_rep.status == "BLOCKED_GUIDE_ONLY" and guide_rep.executed_ops == 0

    # Isolated overlay worker handshake + clean 0-orphan teardown
    overlay_ok = False
    overlay_info: dict[str, Any] = {}
    try:
        with OverlayController(monitors=monitors, sim=False, headless_subprocess=sim) as ov:
            pong = ov.ping(timeout_sec=3.0)
            overlay_ok = pong is not None and pong.get("event") == "pong"
            overlay_info = {"ready": ov.ready_info, "pong": pong}
    except Exception as exc:
        overlay_info = {"error": str(exc)}

    # GTK4 CSS check (when GTK4 installed; static token audit always runs)
    gtk4_css_ok, gtk4_css_errs = validate_gtk4_css()
    css_token_ok = (ACCENT_JADE in NAJEON_GTK4_CSS) and (ACCENT_FG in NAJEON_GTK4_CSS) and ("GTK_THEME" not in NAJEON_GTK4_CSS)

    # Bridge probe (non-fatal if offline during standalone check)
    client = SolaceBridgeClient(bridge_url)
    bridge_status = client.get_status(timeout_sec=1.0)
    voice_caps = PipeWireVoicePipeline.probe_capabilities()
    svg_audit = _audit_svg_asset()
    hmac_status = inspect_hmac_key_status(hmac_key_file)
    x11_libs = probe_x11_libraries()

    report: dict[str, Any] = {
        "app_id": APP_ID,
        "version": __version__,
        "sim": sim,
        "monitors": [m.to_dict() for m in monitors],
        "dead_zone_rejected": not point_in_monitor_union(MonitorRect.daehan_4070s_dual(), 1500, 1500),
        "atspi_bus_available": atspi_ok,
        "atspi_elements_sampled": len(elements),
        "static_screen_suppression_ok": static_suppression_ok,
        "duktio_pacer_guard_ok": pacer_ok,
        "guide_only_hard_block_ok": guide_block_ok,
        "overlay_worker_ok": overlay_ok,
        "overlay_worker": overlay_info,
        "gtk4_css_runtime_ok": gtk4_css_ok,
        "gtk4_css_errors": gtk4_css_errs,
        "najeon_css_tokens_ok": css_token_ok,
        "svg_audit": svg_audit,
        "hmac_key_status": hmac_status,
        "x11_libraries": x11_libs,
        "voice": {
            "available": voice_caps.available,
            "gpu_vram_mib": voice_caps.gpu_vram_mib,
            "summary": voice_caps.status_summary_ko(),
        },
        "bridge": {
            "url": client.bridge_url,
            "connected": bridge_status.connected,
            "state": bridge_status.state.value,
            "model_id": bridge_status.model_id,
        },
    }

    core_ok = (
        bool(monitors)
        and report["dead_zone_rejected"]
        and static_suppression_ok
        and pacer_ok
        and guide_block_ok
        and overlay_ok
        and css_token_ok
        and bool(svg_audit.get("valid_xml"))
        and bool(svg_audit.get("under_12kb"))
        and (sim or gtk4_css_ok or (os.name != "posix"))
    )
    return (0 if core_ok else 1, report)


def run_overlay_demo(duration_sec: float = 2.0, sim: bool = False) -> int:
    """Launch isolated overlay worker, render Najeon SpringCursor + ripple + SoM + spotlight, and exit cleanly."""
    monitors = discover_monitors(sim=sim)
    dur = max(0.2, min(15.0, float(duration_sec)))
    primary = next((m for m in monitors if m.is_primary), monitors[0])
    cx = primary.x + primary.width // 2
    cy = primary.y + primary.height // 2

    with OverlayController(monitors=monitors, sim=False, headless_subprocess=sim) as ov:
        ov.set_hud("GUIDE", visible=True)
        elems, _ = harvest_atspi_elements(monitors, sim=True)
        ov.show_marks(elems)
        ov.spotlight(
            bounds=(cx - 110, cy - 30, 220, 60),
            caption="DAEHAN Solace (撫民) 나전 오버레이 데모",
            mark_id=1,
            step_ordinal=1,
        )
        ov.arrow(from_px=(cx - 220, cy - 110), to_px=(cx - 110, cy - 30), label="안내 대상")
        ov.send_cursor_event("move", coord=(cx - 260, cy - 120))
        time.sleep(min(0.25, dur * 0.2))
        ov.send_cursor_event("move", coord=(cx, cy))
        time.sleep(min(0.25, dur * 0.2))
        ov.send_cursor_event("click", coord=(cx, cy), label="확인")
        rem = dur - min(0.5, dur * 0.4)
        if rem > 0:
            time.sleep(rem)
        ov.clear_all()
    return 0


def run_guide_cli(
    goal: str,
    bridge_url: str = DEFAULT_BRIDGE_URL,
    hmac_key_file: str = DEFAULT_HMAC_KEY_PATH,
    sim: bool = False,
) -> int:
    """Run one-shot GuideOnly plan (0 OS actuation) and print Korean guidance."""
    controller = SolaceAppController(
        bridge_url=bridge_url,
        hmac_key_file=hmac_key_file,
        sim=sim,
    )
    try:
        controller.set_mode(SolaceMode.GUIDE_ONLY)
        resp = controller.submit_goal(goal)
        if resp is None:
            print(f"[DAEHAN Solace] {controller.status_headline_ko}: {controller.status_detail_ko}")
            return 1 if not sim else 0
        print(resp.plan.assistant_message_ko or controller.status_detail_ko)
        return 0
    finally:
        controller.close()


def main(argv: list[str] | None = None) -> int:
    _ensure_x11_env_defaults()
    parser = argparse.ArgumentParser(
        prog="daehan-solace",
        description="DAEHAN Solace (撫民) — HPE-BrainOS Local AI Desktop Companion",
    )
    parser.add_argument("--bridge-url", default=DEFAULT_BRIDGE_URL, help="Loopback bridge URL")
    parser.add_argument("--hmac-key-file", default=DEFAULT_HMAC_KEY_PATH, help="Local 0600 operator HMAC key path")
    parser.add_argument("--self-check", action="store_true", help="Run non-disruptive readiness audit and exit")
    parser.add_argument("--overlay-demo", action="store_true", help="Run click-through Najeon overlay demo and exit")
    parser.add_argument("--duration", type=float, default=2.0, help="Overlay demo duration in seconds")
    parser.add_argument("--guide", type=str, default=None, help="Run one-shot GuideOnly screen guidance")
    parser.add_argument("--sim", action="store_true", help="Headless simulation mode (0 OS input injection)")

    args = parser.parse_args(argv)

    if args.self_check:
        rc, report = run_self_check(
            bridge_url=args.bridge_url,
            hmac_key_file=args.hmac_key_file,
            sim=args.sim,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return rc

    if args.overlay_demo:
        return run_overlay_demo(duration_sec=args.duration, sim=args.sim)

    if args.guide is not None:
        return run_guide_cli(
            goal=args.guide,
            bridge_url=args.bridge_url,
            hmac_key_file=args.hmac_key_file,
            sim=args.sim,
        )

    return run_gtk4_app(
        bridge_url=args.bridge_url,
        hmac_key_file=args.hmac_key_file,
        sim=args.sim,
    )


if __name__ == "__main__":
    raise SystemExit(main())
