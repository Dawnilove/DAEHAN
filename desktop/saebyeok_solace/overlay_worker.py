# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Isolated GTK3 + Cairo click-through multi-monitor overlay worker for DAEHAN Solace.

CRITICAL ISOLATION INVARIANT:
- This module imports ONLY `Gtk 3.0` + `cairo` (NEVER `Gtk 4.0`).
- Runs as a dedicated child process communicating via UTF-8 JSON-lines over stdin/stdout.
- Also provides pure-Python `OverlaySceneState` and `--headless` mode for deterministic
  cross-platform tests on Windows and headless Linux.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import queue
import signal
import sys
import threading
import time
from typing import Any

from .models import (
    ACCENT_FG,
    ACCENT_GOLD,
    ACCENT_JADE,
    BG_0,
    BG_1,
    BORDER_HAIRLINE,
    FG_1,
    STATUS_WARN,
    MonitorRect,
    REDACTED_MASK,
    clamp_to_monitor_union,
    hex_to_rgb_float,
    virtual_bounds,
)
from .pointer_motion import (
    OverlayEvent,
    OverlaySlotPool,
    PillMode,
    THINKING_BREATH_ALPHA_MAX,
    THINKING_BREATH_ALPHA_MIN,
    sanitize_badge,
)

MAX_JSON_LINE_BYTES: int = 65_536
TICK_INTERVAL_MS: int = 16  # 60 Hz active animation loop; stopped at 0% idle CPU when inactive


@dataclass
class SomMarkVisual:
    mark_id: int
    bounds: tuple[int, int, int, int]
    label: str
    is_password: bool = False


@dataclass
class SpotlightVisual:
    mark_id: int | None
    bounds: tuple[int, int, int, int]
    caption: str
    step_ordinal: int = 1


@dataclass
class ArrowVisual:
    from_px: tuple[int, int]
    to_px: tuple[int, int]
    label: str | None = None


class OverlaySceneState:
    """Pure scene & JSON-lines command processor shared by GTK3/Cairo and headless modes."""

    def __init__(self, monitors: list[MonitorRect] | None = None) -> None:
        self.monitors: list[MonitorRect] = monitors if monitors else MonitorRect.daehan_4070s_dual()
        self.pool: OverlaySlotPool = OverlaySlotPool()
        self.marks: list[SomMarkVisual] = []
        self.spotlights: list[SpotlightVisual] = []
        self.arrows: list[ArrowVisual] = []
        self.hud_mode: str = "GUIDE"
        self.hud_visible: bool = False
        self.shutdown_requested: bool = False

    def bounding_rect(self) -> tuple[int, int, int, int]:
        return virtual_bounds(self.monitors)

    def primary_monitor(self) -> MonitorRect:
        for m in self.monitors:
            if m.is_primary:
                return m
        return self.monitors[0]

    def has_visuals(self) -> bool:
        return (
            self.pool.any_needs_tick()
            or bool(self.marks)
            or bool(self.spotlights)
            or bool(self.arrows)
            or self.hud_visible
        )

    def needs_tick(self) -> bool:
        """Return True ONLY when spring/ripple/fade/breath animations require 60 Hz timer ticks."""
        return self.pool.any_needs_tick()

    def step(self, dt_ms: float) -> None:
        self.pool.step(dt_ms)

    def clear_all(self) -> None:
        self.pool.force_hide_all()
        self.marks.clear()
        self.spotlights.clear()
        self.arrows.clear()
        self.hud_visible = False

    def _clamp_point(self, px: int, py: int) -> tuple[int, int]:
        clamped = clamp_to_monitor_union(self.monitors, int(px), int(py))
        if clamped is not None:
            return (clamped[0], clamped[1])
        m = self.primary_monitor()
        return m.clamp_px(int(px), int(py))

    def _clamp_bounds(self, raw: list[Any] | tuple[Any, ...]) -> tuple[int, int, int, int]:
        bx, by, bw, bh = int(round(raw[0])), int(round(raw[1])), max(4, int(round(raw[2]))), max(4, int(round(raw[3])))
        cx, cy = self._clamp_point(bx + bw // 2, by + bh // 2)
        return (cx - bw // 2, cy - bh // 2, bw, bh)

    def process_command(self, cmd: dict[str, Any]) -> dict[str, Any] | None:
        op = str(cmd.get("op", "")).strip().lower()
        if op == "ping":
            return {
                "event": "pong",
                "seq": int(cmd.get("seq", 0)),
                "active_slots": len(self.pool.active_slots()),
                "needs_tick": self.needs_tick(),
                "marks": len(self.marks),
                "spotlights": len(self.spotlights),
            }
        if op == "set_monitors":
            raw_mons = cmd.get("monitors") or []
            parsed = [MonitorRect.from_dict(m) for m in raw_mons if isinstance(m, dict)]
            if parsed:
                self.monitors = parsed
            return None
        if op == "set_hud":
            self.hud_mode = str(cmd.get("mode", "GUIDE"))[:24]
            self.hud_visible = bool(cmd.get("visible", True))
            return None
        if op == "cursor_event":
            ev_dict = dict(cmd)
            if isinstance(ev_dict.get("coord"), (list, tuple)) and len(ev_dict["coord"]) == 2:
                cx, cy = self._clamp_point(int(round(ev_dict["coord"][0])), int(round(ev_dict["coord"][1])))
                ev_dict["coord"] = [cx, cy]
            if isinstance(ev_dict.get("bounds"), (list, tuple)) and len(ev_dict["bounds"]) == 4:
                ev_dict["bounds"] = list(self._clamp_bounds(ev_dict["bounds"]))
            ev = OverlayEvent.from_dict(ev_dict)
            self.pool.apply(ev)
            if ev.kind.value != "hide":
                self.hud_visible = True
            return None
        if op == "show_marks":
            raw_marks = cmd.get("marks") or []
            new_marks: list[SomMarkVisual] = []
            for item in raw_marks[:64]:
                if not isinstance(item, dict):
                    continue
                raw_b = item.get("bounds")
                if not isinstance(raw_b, (list, tuple)) or len(raw_b) != 4:
                    continue
                is_pw = bool(item.get("is_password", False))
                lbl = REDACTED_MASK if is_pw else (sanitize_badge(str(item.get("label", ""))) or "")
                new_marks.append(
                    SomMarkVisual(
                        mark_id=max(1, min(64, int(item.get("mark_id", len(new_marks) + 1)))),
                        bounds=self._clamp_bounds(raw_b),
                        label=lbl,
                        is_password=is_pw,
                    )
                )
            self.marks = new_marks
            if self.marks:
                self.hud_visible = True
            return None
        if op == "spotlight":
            raw_b = cmd.get("bounds")
            if isinstance(raw_b, (list, tuple)) and len(raw_b) == 4:
                cap = sanitize_badge(str(cmd.get("caption", ""))) or ""
                if len(self.spotlights) >= 8:
                    self.spotlights.pop(0)
                self.spotlights.append(
                    SpotlightVisual(
                        mark_id=int(cmd["mark_id"]) if cmd.get("mark_id") is not None else None,
                        bounds=self._clamp_bounds(raw_b),
                        caption=cap,
                        step_ordinal=max(1, int(cmd.get("step_ordinal", 1))),
                    )
                )
                self.hud_visible = True
            return None
        if op == "arrow":
            raw_from = cmd.get("from_px")
            raw_to = cmd.get("to_px")
            if (
                isinstance(raw_from, (list, tuple))
                and len(raw_from) == 2
                and isinstance(raw_to, (list, tuple))
                and len(raw_to) == 2
            ):
                fx, fy = self._clamp_point(int(round(raw_from[0])), int(round(raw_from[1])))
                tx, ty = self._clamp_point(int(round(raw_to[0])), int(round(raw_to[1])))
                lbl = sanitize_badge(cmd.get("label")) if isinstance(cmd.get("label"), str) else None
                if len(self.arrows) >= 8:
                    self.arrows.pop(0)
                self.arrows.append(ArrowVisual(from_px=(fx, fy), to_px=(tx, ty), label=lbl))
                self.hud_visible = True
            return None
        if op == "clear_all":
            self.clear_all()
            return None
        if op == "shutdown":
            self.clear_all()
            self.shutdown_requested = True
            return {"event": "exiting", "reason": "shutdown"}
        return None


def _emit_json(obj: dict[str, Any]) -> None:
    try:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except OSError:
        pass


def _parent_exited(initial_ppid: int) -> bool:
    if os.name == "posix":
        ppid = os.getppid()
        return ppid == 1 or (initial_ppid > 1 and ppid != initial_ppid)
    return False


# ---------------------------------------------------------------------------
# Headless Worker Loop (Windows / Headless Linux CI / --sim)
# ---------------------------------------------------------------------------
def _run_headless_worker() -> int:
    scene = OverlaySceneState()
    initial_ppid = os.getppid()
    _emit_json(
        {
            "event": "ready",
            "pid": os.getpid(),
            "gtk_version": "headless",
            "click_through": True,
            "monitors": len(scene.monitors),
        }
    )

    last_t = time.monotonic()
    for raw_line in sys.stdin:
        if _parent_exited(initial_ppid):
            _emit_json({"event": "exiting", "reason": "ppid_lost"})
            return 0
        if len(raw_line.encode("utf-8", errors="ignore")) > MAX_JSON_LINE_BYTES:
            continue
        line = raw_line.strip()
        if not line:
            continue
        now = time.monotonic()
        scene.step((now - last_t) * 1000.0)
        last_t = now
        try:
            cmd = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(cmd, dict):
            continue
        reply = scene.process_command(cmd)
        if reply is not None:
            _emit_json(reply)
        if scene.shutdown_requested:
            return 0

    _emit_json({"event": "exiting", "reason": "eof"})
    return 0


# ---------------------------------------------------------------------------
# Isolated GTK3 + Cairo Click-Through Worker (Ubuntu 24.04 X11)
# ---------------------------------------------------------------------------
def _draw_rounded_rect(ctx: Any, x: float, y: float, w: float, h: float, r: float) -> None:
    rad = min(r, w * 0.5, h * 0.5)
    ctx.new_sub_path()
    ctx.arc(x + w - rad, y + rad, rad, -math.pi * 0.5, 0.0)
    ctx.arc(x + w - rad, y + h - rad, rad, 0.0, math.pi * 0.5)
    ctx.arc(x + rad, y + h - rad, rad, math.pi * 0.5, math.pi)
    ctx.arc(x + rad, y + rad, rad, math.pi, math.pi * 1.5)
    ctx.close_path()


def _render_cairo_scene(ctx: Any, scene: OverlaySceneState) -> None:
    import cairo  # type: ignore[import-not-found]

    ctx.set_operator(cairo.OPERATOR_CLEAR)
    ctx.paint()
    ctx.set_operator(cairo.OPERATOR_OVER)

    if not scene.has_visuals():
        return

    vx, vy, vw, vh = scene.bounding_rect()
    jade = hex_to_rgb_float(ACCENT_JADE)
    gold = hex_to_rgb_float(ACCENT_GOLD)
    bg_pill = hex_to_rgb_float(BG_1)
    border = hex_to_rgb_float(BORDER_HAIRLINE)
    fg_pearl = hex_to_rgb_float(FG_1)
    ink_dark = hex_to_rgb_float(ACCENT_FG)
    outline_dark = hex_to_rgb_float(BG_0)
    amber = hex_to_rgb_float(STATUS_WARN)

    ctx.select_font_face("Noto Sans CJK KR", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)

    # 1. Set-of-Mark [1..N] badges
    for m in scene.marks:
        bx, by, bw, bh = m.bounds
        lx = bx - vx
        ly = by - vy
        # Subtle target frame
        _draw_rounded_rect(ctx, lx, ly, max(12, bw), max(12, bh), 6.0)
        ctx.set_source_rgba(*jade, 0.78)
        ctx.set_line_width(1.6)
        ctx.stroke()

        # Badge pill (#3EC9B0 fill + #0B0E11 mandatory dark ink B-01)
        tag = f"[{m.mark_id}]"
        ctx.set_font_size(11.5)
        ext = ctx.text_extents(tag)
        pw = max(22.0, ext.width + 10.0)
        ph = 18.0
        px = max(2.0, min(vw - pw - 2.0, lx))
        py = max(2.0, ly - ph - 2.0) if ly >= ph + 4.0 else min(vh - ph - 2.0, ly + 2.0)
        _draw_rounded_rect(ctx, px, py, pw, ph, 4.0)
        ctx.set_source_rgba(*jade, 0.96)
        ctx.fill_preserve()
        ctx.set_source_rgba(*gold, 0.85)
        ctx.set_line_width(1.0)
        ctx.stroke()
        ctx.set_source_rgba(*ink_dark, 1.0)
        ctx.move_to(px + (pw - ext.width) * 0.5 - ext.x_bearing, py + (ph + ext.height) * 0.5 - 1.0)
        ctx.show_text(tag)

    # 2. Skydive Spotlights (Circle/Callout + Label)
    for sp in scene.spotlights:
        bx, by, bw, bh = sp.bounds
        lx = bx - vx
        ly = by - vy
        _draw_rounded_rect(ctx, lx - 3.0, ly - 3.0, bw + 6.0, bh + 6.0, 10.0)
        ctx.set_source_rgba(*jade, 0.14)
        ctx.fill_preserve()
        ctx.set_source_rgba(*jade, 0.95)
        ctx.set_line_width(2.4)
        ctx.stroke()

        _draw_rounded_rect(ctx, lx - 6.0, ly - 6.0, bw + 12.0, bh + 12.0, 12.0)
        ctx.set_source_rgba(*gold, 0.75)
        ctx.set_line_width(1.1)
        ctx.stroke()

        if sp.caption:
            prefix = f"{sp.step_ordinal}. " if sp.step_ordinal > 0 else ""
            cap_text = f"{prefix}{sp.caption}"
            ctx.set_font_size(12.5)
            ext = ctx.text_extents(cap_text)
            pw = min(320.0, ext.width + 20.0)
            ph = 28.0
            px = max(6.0, min(vw - pw - 6.0, lx))
            py = ly + bh + 10.0
            if py + ph > vh - 6.0:
                py = max(6.0, ly - ph - 10.0)
            _draw_rounded_rect(ctx, px, py, pw, ph, 7.0)
            ctx.set_source_rgba(*bg_pill, 0.92)
            ctx.fill_preserve()
            ctx.set_source_rgba(*gold, 0.85)
            ctx.set_line_width(1.2)
            ctx.stroke()
            ctx.set_source_rgba(*fg_pearl, 0.98)
            ctx.move_to(px + 10.0, py + 18.5)
            ctx.show_text(cap_text)

    # 3. Skydive Arrows
    for arr in scene.arrows:
        fx, fy = arr.from_px[0] - vx, arr.from_px[1] - vy
        tx, ty = arr.to_px[0] - vx, arr.to_px[1] - vy
        ctx.set_source_rgba(*gold, 0.95)
        ctx.set_line_width(2.5)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(fx, fy)
        ctx.line_to(tx, ty)
        ctx.stroke()

        angle = math.atan2(ty - fy, tx - fx)
        head = 11.0
        ctx.move_to(tx, ty)
        ctx.line_to(tx - head * math.cos(angle - 0.45), ty - head * math.sin(angle - 0.45))
        ctx.line_to(tx - head * math.cos(angle + 0.45), ty - head * math.sin(angle + 0.45))
        ctx.close_path()
        ctx.set_source_rgba(*jade, 0.98)
        ctx.fill()

        if arr.label:
            ctx.set_font_size(11.5)
            ext = ctx.text_extents(arr.label)
            mx = (fx + tx) * 0.5 - (ext.width + 14.0) * 0.5
            my = (fy + ty) * 0.5 - 26.0
            pw = ext.width + 14.0
            ph = 22.0
            mx = max(4.0, min(vw - pw - 4.0, mx))
            my = max(4.0, min(vh - ph - 4.0, my))
            _draw_rounded_rect(ctx, mx, my, pw, ph, 6.0)
            ctx.set_source_rgba(*bg_pill, 0.92)
            ctx.fill_preserve()
            ctx.set_source_rgba(*border, 0.95)
            ctx.set_line_width(1.0)
            ctx.stroke()
            ctx.set_source_rgba(*fg_pearl, 0.98)
            ctx.move_to(mx + 7.0, my + 15.0)
            ctx.show_text(arr.label)

    # 4. Active Duktio SpringCursor Slots (ripples + 5-sample motion blur + cursor + auto-flip Najeon pill)
    for slot in scene.pool.active_slots():
        core = slot.core
        master = core.master_alpha()
        if master <= 0.002 or not core.cursor.initialized:
            continue
        cx = core.cursor.x - vx
        cy = core.cursor.y - vy

        # 4a. Dual concentric click ripples (#3EC9B0 outer + #E6F2EE inner)
        for rip in core.active_ripples():
            rx = rip.x - vx
            ry = rip.y - vy
            ctx.new_sub_path()
            ctx.arc(rx, ry, rip.outer.radius, 0.0, math.tau)
            ctx.set_source_rgba(*jade, rip.outer.alpha * master)
            ctx.set_line_width(rip.outer.stroke_width)
            ctx.stroke()
            if rip.inner is not None:
                ctx.new_sub_path()
                ctx.arc(rx, ry, rip.inner.radius, 0.0, math.tau)
                ctx.set_source_rgba(*fg_pearl, rip.inner.alpha * master)
                ctx.set_line_width(rip.inner.stroke_width)
                ctx.stroke()

        # 4b. 5-sample directional motion blur ghosts
        for g in reversed(core.motion_blur()):
            _draw_cursor_triangle(ctx, cx + g.dx, cy + g.dy, g.scale, jade, outline_dark, jade, g.alpha * master)

        # 4c. Main Najeon AI cursor arrow (with click squash 0.84->1.0)
        _draw_cursor_triangle(ctx, cx, cy, core.cursor_scale(), fg_pearl, outline_dark, jade, master)

        # 4d. Auto-flipping Najeon status pill (S-01 / S-02 compliant)
        pill = core.active_pill()
        if pill is not None:
            ctx.set_font_size(12.0)
            ext = ctx.text_extents(pill.text)
            pw = max(56.0, min(180.0, ext.width + 32.0))
            ph = 26.0
            px = cx + 18.0
            if px + pw > vw - 6.0:
                px = cx - 10.0 - pw
            px = max(6.0, min(vw - pw - 6.0, px))
            py = cy + 20.0
            if py + ph > vh - 6.0:
                py = cy - 10.0 - ph
            py = max(6.0, min(vh - ph - 6.0, py))

            _draw_rounded_rect(ctx, px, py, pw, ph, 6.0)
            ctx.set_source_rgba(*bg_pill, 0.92 * master)
            ctx.fill_preserve()
            ctx.set_source_rgba(*(amber if pill.locked else border), 0.95 * master)
            ctx.set_line_width(1.1)
            ctx.stroke()

            icon_x = px + 11.0
            icon_y = py + ph * 0.5
            if pill.locked:
                # Amber lock glyph (#E0B866)
                ctx.set_source_rgba(*amber, master)
                ctx.arc(icon_x, icon_y - 2.2, 2.6, math.pi, 0.0)
                ctx.set_line_width(1.3)
                ctx.stroke()
                _draw_rounded_rect(ctx, icon_x - 3.6, icon_y - 1.5, 7.2, 5.5, 1.2)
                ctx.fill()
            elif pill.mode is PillMode.THINKING:
                b = max(THINKING_BREATH_ALPHA_MIN, min(THINKING_BREATH_ALPHA_MAX, core.thinking_breath_alpha()))
                span = max(1e-4, THINKING_BREATH_ALPHA_MAX - THINKING_BREATH_ALPHA_MIN)
                norm = (b - THINKING_BREATH_ALPHA_MIN) / span
                ctx.new_sub_path()
                ctx.arc(icon_x, icon_y, 3.6 + 0.65 * norm, 0.0, math.tau)
                ctx.set_source_rgba(*jade, 0.28 * b * master)
                ctx.set_line_width(0.9)
                ctx.stroke()
                ctx.new_sub_path()
                ctx.arc(icon_x, icon_y, 2.2 + 0.5 * norm, 0.0, math.tau)
                ctx.set_source_rgba(*jade, b * master)
                ctx.fill()
            else:
                ctx.new_sub_path()
                ctx.arc(icon_x, icon_y, 2.6, 0.0, math.tau)
                ctx.set_source_rgba(*jade, master)
                ctx.fill()

            ctx.set_source_rgba(*(amber if pill.locked else fg_pearl), 0.96 * master)
            ctx.move_to(px + 21.0, py + 17.0)
            ctx.show_text(pill.text)

    # 5. Top-right HUD pill on primary monitor
    if scene.hud_visible:
        pm = scene.primary_monitor()
        hud_text = f"DAEHAN SOLACE · {scene.hud_mode} · ESC×2 STOP"
        ctx.set_font_size(11.5)
        ext = ctx.text_extents(hud_text)
        pw = ext.width + 28.0
        ph = 26.0
        px = (pm.x - vx) + pm.width - pw - 16.0
        py = (pm.y - vy) + 40.0
        _draw_rounded_rect(ctx, px, py, pw, ph, 7.0)
        ctx.set_source_rgba(*bg_pill, 0.92)
        ctx.fill_preserve()
        ctx.set_source_rgba(*gold, 0.72)
        ctx.set_line_width(1.0)
        ctx.stroke()
        ctx.new_sub_path()
        ctx.arc(px + 10.0, py + ph * 0.5, 3.0, 0.0, math.tau)
        ctx.set_source_rgba(*jade, 1.0)
        ctx.fill()
        ctx.set_source_rgba(*fg_pearl, 0.96)
        ctx.move_to(px + 19.0, py + 17.0)
        ctx.show_text(hud_text)


def _draw_cursor_triangle(
    ctx: Any,
    tip_x: float,
    tip_y: float,
    scale: float,
    fill: tuple[float, float, float],
    outline: tuple[float, float, float],
    accent_dot: tuple[float, float, float],
    alpha: float,
) -> None:
    if alpha <= 0.004:
        return
    s = max(0.5, min(2.5, scale))
    ctx.new_path()
    ctx.move_to(tip_x, tip_y)
    ctx.line_to(tip_x, tip_y + 20.0 * s)
    ctx.line_to(tip_x + 14.5 * s, tip_y + 14.2 * s)
    ctx.close_path()
    ctx.set_source_rgba(*fill, alpha)
    ctx.fill_preserve()
    ctx.set_source_rgba(*outline, alpha * 0.92)
    ctx.set_line_width(1.35 * min(1.5, s))
    ctx.stroke()

    ctx.new_sub_path()
    ctx.arc(tip_x + 4.8 * s, tip_y + 12.8 * s, 1.7 * s, 0.0, math.tau)
    ctx.set_source_rgba(*accent_dot, alpha)
    ctx.fill()


def _run_gtk3_worker() -> int:
    import gi  # type: ignore[import-not-found]

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, GLib, Gtk  # type: ignore[import-not-found]
    import cairo  # type: ignore[import-not-found]

    scene = OverlaySceneState()
    initial_ppid = os.getppid()
    cmd_queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=128)

    window = Gtk.Window(type=Gtk.WindowType.POPUP)
    window.set_title("DAEHAN Solace Overlay")
    window.set_decorated(False)
    window.set_keep_above(True)
    window.set_skip_taskbar_hint(True)
    window.set_skip_pager_hint(True)
    window.set_accept_focus(False)
    window.set_app_paintable(True)
    window.stick()

    screen = window.get_screen()
    visual = screen.get_rgba_visual() if screen is not None else None
    if visual is not None:
        window.set_visual(visual)

    def _apply_click_through(widget: Any, *_args: Any) -> None:
        empty_region = cairo.Region()
        widget.input_shape_combine_region(empty_region)
        gdk_win = widget.get_window()
        if gdk_win is not None:
            gdk_win.input_shape_combine_region(empty_region, 0, 0)

    def _sync_geometry() -> None:
        vx, vy, vw, vh = scene.bounding_rect()
        window.move(vx, vy)
        window.resize(vw, vh)
        _apply_click_through(window)

    window.connect("realize", _apply_click_through)
    window.connect("size-allocate", _apply_click_through)

    drawing = Gtk.DrawingArea()
    drawing.connect("draw", lambda _w, ctx: (_render_cairo_scene(ctx, scene), False)[1])
    window.add(drawing)
    _sync_geometry()
    window.show_all()
    _apply_click_through(window)

    tick_source_id: list[int | None] = [None]
    last_tick: list[float] = [time.monotonic()]

    def _ensure_tick() -> None:
        if scene.needs_tick() and tick_source_id[0] is None:
            last_tick[0] = time.monotonic()
            tick_source_id[0] = GLib.timeout_add(TICK_INTERVAL_MS, _on_tick)

    def _on_tick() -> bool:
        now = time.monotonic()
        dt_ms = (now - last_tick[0]) * 1000.0
        last_tick[0] = now
        scene.step(dt_ms)
        drawing.queue_draw()
        if not scene.needs_tick():
            tick_source_id[0] = None
            return False  # 0% idle CPU when inactive
        return True

    def _drain_commands() -> bool:
        dirty = False
        while True:
            try:
                item = cmd_queue.get_nowait()
            except queue.Empty:
                break
            if item is None:
                _emit_json({"event": "exiting", "reason": "eof"})
                Gtk.main_quit()
                return False
            op = str(item.get("op", "")).lower()
            reply = scene.process_command(item)
            if op == "set_monitors":
                _sync_geometry()
            if reply is not None:
                _emit_json(reply)
            if scene.shutdown_requested:
                Gtk.main_quit()
                return False
            dirty = True
        if dirty:
            drawing.queue_draw()
            _ensure_tick()
        return False

    def _stdin_reader() -> None:
        try:
            for raw_line in sys.stdin:
                if len(raw_line.encode("utf-8", errors="ignore")) > MAX_JSON_LINE_BYTES:
                    continue
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    cmd = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(cmd, dict):
                    cmd_queue.put(cmd)
                    GLib.idle_add(_drain_commands)
        finally:
            cmd_queue.put(None)
            GLib.idle_add(_drain_commands)

    def _check_parent() -> bool:
        if _parent_exited(initial_ppid):
            _emit_json({"event": "exiting", "reason": "ppid_lost"})
            Gtk.main_quit()
            return False
        return True

    signal.signal(signal.SIGTERM, lambda *_a: GLib.idle_add(Gtk.main_quit))
    GLib.timeout_add(1000, _check_parent)
    reader = threading.Thread(target=_stdin_reader, name="solace-overlay-stdin", daemon=True)
    reader.start()

    gtk_ver = f"{Gtk.get_major_version()}.{Gtk.get_minor_version()}"
    _emit_json(
        {
            "event": "ready",
            "pid": os.getpid(),
            "gtk_version": gtk_ver,
            "click_through": True,
            "monitors": len(scene.monitors),
        }
    )

    Gtk.main()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DAEHAN Solace GTK3/Cairo Click-Through Overlay Worker")
    parser.add_argument("--headless", action="store_true", help="Run pure-Python headless JSON-lines worker")
    args = parser.parse_args(argv)
    if args.headless:
        return _run_headless_worker()
    try:
        return _run_gtk3_worker()
    except Exception:
        return _run_headless_worker()


if __name__ == "__main__":
    raise SystemExit(main())
