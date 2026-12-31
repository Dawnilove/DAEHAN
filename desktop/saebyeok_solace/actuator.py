# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Bounded X11/XTest GUI actuator driven strictly by PointerMotionPacer + HumanPointerGuard.

Safety invariants:
- `0` raw shell commands anywhere.
- `GuideOnly` mode unconditionally blocks all OS input actuation (`0` ops executed).
- Actuation target coordinates MUST satisfy `point_in_monitor_union` and lie outside
  `solace_window_bounds` (NEVER clamped; fail-closed).
- Intermediate cross-monitor glide waypoints are clamped via `clamp_to_monitor_union`.
- Physical preemption (`Double-Esc` or human pointer drift >= 12px) triggers `< 2 ms`
  abort + `ReleaseAll` + `/v1/solace/cancel` callback.
- `--sim` mode executes deterministically in memory with `0` OS input injection.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import os
import threading
import time
from typing import Any, Callable, Protocol

from .models import (
    ALLOWED_MODIFIER_KEYCODES,
    DesktopExecOp,
    MonitorRect,
    MotionProfile,
    SOLACE_MAX_BOUNDED_OPS,
    SOLACE_MAX_KEY_MODIFIERS,
    SOLACE_MAX_SCROLL_DELTA,
    SOLACE_MAX_TYPE_TEXT_CHARS,
    SolaceMode,
    clamp_to_monitor_union,
    is_valid_keycode,
    point_in_monitor_union,
    point_in_rect,
    virtual_bounds,
)
from .overlay import OverlayController
from .pointer_motion import HumanPointerGuard, PacerStatus, PointerMotionPacer

X11_EVDEV_KEYCODE_OFFSET: int = 8
X11_ESC_KEYCODE: int = 9  # Linux KEY_ESC (1) + 8
DOUBLE_ESC_WINDOW_MS: int = 450


class ActuatorBackend(Protocol):
    def query_pointer(self) -> tuple[int, int] | None: ...
    def is_escape_pressed(self) -> bool: ...
    def move_pointer(self, x: int, y: int) -> bool: ...
    def mouse_button(self, button: int, is_press: bool) -> bool: ...
    def key_event(self, linux_keycode: int, is_press: bool) -> bool: ...
    def type_char(self, ch: str) -> bool: ...
    def release_all(self) -> None: ...
    def close(self) -> None: ...


def probe_x11_libraries() -> dict[str, Any]:
    """Check whether libX11.so.6 and libXtst.so.6 are loadable without injecting any input."""
    if os.name != "posix":
        return {"libX11": False, "libXtst": False, "display_openable": False, "platform": os.name}
    libx11_ok = False
    libxtst_ok = False
    display_ok = False
    try:
        x11 = ctypes.CDLL("libX11.so.6")
        libx11_ok = True
        try:
            ctypes.CDLL("libXtst.so.6")
            libxtst_ok = True
        except OSError:
            libxtst_ok = False
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        dpy = x11.XOpenDisplay(None)
        if dpy:
            display_ok = True
            x11.XCloseDisplay(dpy)
    except OSError:
        pass
    return {
        "libX11": libx11_ok,
        "libXtst": libxtst_ok,
        "display_openable": display_ok,
        "platform": os.name,
    }


class X11Backend:
    """ctypes libX11.so.6 + libXtst.so.6 backend (Linux X11 only)."""

    def __init__(self) -> None:
        self._x11 = ctypes.CDLL("libX11.so.6")
        self._xtst = ctypes.CDLL("libXtst.so.6")
        self._x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        self._x11.XOpenDisplay.restype = ctypes.c_void_p
        self._x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        self._x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
        self._x11.XDefaultRootWindow.restype = ctypes.c_ulong
        self._x11.XFlush.argtypes = [ctypes.c_void_p]
        self._x11.XQueryPointer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint),
        ]
        self._x11.XQueryPointer.restype = ctypes.c_int
        self._x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char * 32]
        self._x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
        self._x11.XStringToKeysym.restype = ctypes.c_ulong
        self._x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self._x11.XKeysymToKeycode.restype = ctypes.c_ubyte

        self._xtst.XTestFakeMotionEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ulong,
        ]
        self._xtst.XTestFakeButtonEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_ulong,
        ]
        self._xtst.XTestFakeKeyEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_ulong,
        ]

        self._dpy = self._x11.XOpenDisplay(None)
        if not self._dpy:
            raise RuntimeError("XOpenDisplay(None) failed")
        self._root = self._x11.XDefaultRootWindow(self._dpy)
        self._lock = threading.Lock()
        self._pressed_keys: set[int] = set()
        self._pressed_buttons: set[int] = set()

    def query_pointer(self) -> tuple[int, int] | None:
        with self._lock:
            if not self._dpy:
                return None
            root_ret = ctypes.c_ulong()
            child_ret = ctypes.c_ulong()
            rx = ctypes.c_int()
            ry = ctypes.c_int()
            wx = ctypes.c_int()
            wy = ctypes.c_int()
            mask = ctypes.c_uint()
            ok = self._x11.XQueryPointer(
                self._dpy,
                self._root,
                ctypes.byref(root_ret),
                ctypes.byref(child_ret),
                ctypes.byref(rx),
                ctypes.byref(ry),
                ctypes.byref(wx),
                ctypes.byref(wy),
                ctypes.byref(mask),
            )
            return (int(rx.value), int(ry.value)) if ok else None

    def is_escape_pressed(self) -> bool:
        with self._lock:
            if not self._dpy:
                return False
            keys = (ctypes.c_char * 32)()
            self._x11.XQueryKeymap(self._dpy, keys)
            byte_val = keys[X11_ESC_KEYCODE // 8][0]
            return bool(byte_val & (1 << (X11_ESC_KEYCODE % 8)))

    def move_pointer(self, x: int, y: int) -> bool:
        with self._lock:
            if not self._dpy:
                return False
            self._xtst.XTestFakeMotionEvent(self._dpy, -1, int(x), int(y), 0)
            self._x11.XFlush(self._dpy)
            return True

    def mouse_button(self, button: int, is_press: bool) -> bool:
        with self._lock:
            if not self._dpy:
                return False
            b = int(button)
            self._xtst.XTestFakeButtonEvent(self._dpy, b, 1 if is_press else 0, 0)
            self._x11.XFlush(self._dpy)
            if is_press:
                self._pressed_buttons.add(b)
            else:
                self._pressed_buttons.discard(b)
            return True

    def key_event(self, linux_keycode: int, is_press: bool) -> bool:
        if not is_valid_keycode(linux_keycode):
            return False
        x_kc = int(linux_keycode) + X11_EVDEV_KEYCODE_OFFSET
        with self._lock:
            if not self._dpy:
                return False
            self._xtst.XTestFakeKeyEvent(self._dpy, x_kc, 1 if is_press else 0, 0)
            self._x11.XFlush(self._dpy)
            if is_press:
                self._pressed_keys.add(x_kc)
            else:
                self._pressed_keys.discard(x_kc)
            return True

    def type_char(self, ch: str) -> bool:
        if not ch:
            return False
        cp = ord(ch)
        if cp == 0x0A or cp == 0x0D:
            sym_name = b"Return"
        elif cp == 0x09:
            sym_name = b"Tab"
        elif cp == 0x20:
            sym_name = b"space"
        elif 0x21 <= cp <= 0x7E:
            sym_name = f"U{cp:04X}".encode("ascii")
        else:
            sym_name = f"U{cp:04X}".encode("ascii")

        with self._lock:
            if not self._dpy:
                return False
            keysym = self._x11.XStringToKeysym(sym_name)
            if not keysym:
                return False
            kc = int(self._x11.XKeysymToKeycode(self._dpy, keysym))
            if kc == 0:
                return False
            need_shift = ch.isupper() or ch in '~!@#$%^&*()_+{}|:"<>?'
            shift_kc = 42 + X11_EVDEV_KEYCODE_OFFSET
            try:
                if need_shift:
                    self._xtst.XTestFakeKeyEvent(self._dpy, shift_kc, 1, 0)
                self._xtst.XTestFakeKeyEvent(self._dpy, kc, 1, 0)
                self._xtst.XTestFakeKeyEvent(self._dpy, kc, 0, 0)
            finally:
                if need_shift:
                    self._xtst.XTestFakeKeyEvent(self._dpy, shift_kc, 0, 0)
                self._x11.XFlush(self._dpy)
            return True

    def release_all(self) -> None:
        with self._lock:
            if not self._dpy:
                return
            for b in list(self._pressed_buttons) + [1, 2, 3]:
                self._xtst.XTestFakeButtonEvent(self._dpy, int(b), 0, 0)
            self._pressed_buttons.clear()
            all_keys = set(self._pressed_keys) | {k + X11_EVDEV_KEYCODE_OFFSET for k in ALLOWED_MODIFIER_KEYCODES}
            for kc in all_keys:
                self._xtst.XTestFakeKeyEvent(self._dpy, int(kc), 0, 0)
            self._pressed_keys.clear()
            self._x11.XFlush(self._dpy)

    def close(self) -> None:
        with self._lock:
            if self._dpy:
                self._x11.XCloseDisplay(self._dpy)
                self._dpy = None


class SimBackend:
    """In-memory simulation backend (`--sim`) with zero OS input injection."""

    def __init__(self, initial_pos: tuple[int, int] = (1500, 500)) -> None:
        self.cursor_x: int = int(initial_pos[0])
        self.cursor_y: int = int(initial_pos[1])
        self.escape_pressed: bool = False
        self.events: list[tuple[str, Any]] = []
        self.pressed_buttons: set[int] = set()
        self.pressed_keys: set[int] = set()
        self.release_all_count: int = 0

    def query_pointer(self) -> tuple[int, int] | None:
        return (self.cursor_x, self.cursor_y)

    def is_escape_pressed(self) -> bool:
        return self.escape_pressed

    def move_pointer(self, x: int, y: int) -> bool:
        self.cursor_x = int(x)
        self.cursor_y = int(y)
        self.events.append(("move", (self.cursor_x, self.cursor_y)))
        return True

    def mouse_button(self, button: int, is_press: bool) -> bool:
        b = int(button)
        if is_press:
            self.pressed_buttons.add(b)
            self.events.append(("button_down", b))
        else:
            self.pressed_buttons.discard(b)
            self.events.append(("button_up", b))
        return True

    def key_event(self, linux_keycode: int, is_press: bool) -> bool:
        if not is_valid_keycode(linux_keycode):
            return False
        if is_press:
            self.pressed_keys.add(linux_keycode)
            self.events.append(("key_down", linux_keycode))
        else:
            self.pressed_keys.discard(linux_keycode)
            self.events.append(("key_up", linux_keycode))
        return True

    def type_char(self, ch: str) -> bool:
        # Never log raw characters in plain logs; record masked event count only
        self.events.append(("type_char", len(ch)))
        return True

    def release_all(self) -> None:
        self.pressed_buttons.clear()
        self.pressed_keys.clear()
        self.release_all_count += 1
        self.events.append(("release_all", self.release_all_count))

    def close(self) -> None:
        pass


class DoubleEscDetector:
    """Rising-edge Double-Esc detector triggering within DOUBLE_ESC_WINDOW_MS (450 ms)."""

    def __init__(self, window_ms: int = DOUBLE_ESC_WINDOW_MS) -> None:
        self._window_ms = max(100, int(window_ms))
        self._was_down: bool = False
        self._last_press_ms: int = 0

    def update(self, is_down: bool, now_ms: int) -> bool:
        triggered = False
        if is_down and not self._was_down:
            if self._last_press_ms > 0 and (now_ms - self._last_press_ms) <= self._window_ms:
                triggered = True
                self._last_press_ms = 0
            else:
                self._last_press_ms = now_ms
        self._was_down = bool(is_down)
        return triggered


@dataclass
class ActuationReport:
    status: str  # "OK" | "BLOCKED_GUIDE_ONLY" | "BLOCKED_INVALID" | "PREEMPTED" | "FAILED"
    executed_ops: int = 0
    preempt_reason: str | None = None
    error: str | None = None
    effective_profile: MotionProfile = MotionProfile.NATURAL
    release_all_invoked: bool = False
    log_entries: list[str] = field(default_factory=list)


class SolaceActuator:
    """High-level bounded GUI executor combining PointerMotionPacer, HumanPointerGuard,
    double-Esc preemption, and OverlayController visual hooks.
    """

    def __init__(
        self,
        monitors: list[MonitorRect] | None = None,
        backend: ActuatorBackend | None = None,
        guard: HumanPointerGuard | None = None,
        pacer: PointerMotionPacer | None = None,
        overlay: OverlayController | None = None,
        sim: bool = False,
        on_preempt: Callable[[str], None] | None = None,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self.monitors: list[MonitorRect] = monitors if monitors else MonitorRect.daehan_4070s_dual()
        self.sim: bool = bool(sim)
        self.backend: ActuatorBackend = backend if backend is not None else (SimBackend() if self.sim else X11Backend())
        self._clock_ms = clock_ms if clock_ms is not None else (lambda: int(time.monotonic() * 1000.0))
        self.guard: HumanPointerGuard = guard if guard is not None else HumanPointerGuard(clock=self._clock_ms)
        self.pacer: PointerMotionPacer = pacer if pacer is not None else PointerMotionPacer(
            sleeper=(lambda _ms: None) if self.sim else None
        )
        self.overlay: OverlayController | None = overlay
        self._on_preempt = on_preempt
        self._abort_event = threading.Event()
        self._abort_reason: str | None = None
        self._double_esc = DoubleEscDetector()
        self._solace_bounds: tuple[int, int, int, int] | None = None

    def set_solace_window_bounds(self, bounds: tuple[int, int, int, int] | None) -> None:
        self._solace_bounds = bounds

    def request_abort(self, reason: str = "estop") -> None:
        self._abort_reason = reason
        self._abort_event.set()
        self.guard.trigger_external_yield(now_ms=self._clock_ms())
        self.backend.release_all()
        if self.overlay is not None:
            self.overlay.clear_all()
        if self._on_preempt is not None:
            self._on_preempt(reason)

    def clear_abort(self) -> None:
        self._abort_event.clear()
        self._abort_reason = None

    def _to_norm(self, x: int, y: int) -> tuple[float, float]:
        vx, vy, vw, vh = virtual_bounds(self.monitors)
        nx = (x - vx) / float(max(1, vw - 1))
        ny = (y - vy) / float(max(1, vh - 1))
        return (max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny)))

    def _from_norm_clamped(self, nx: float, ny: float) -> tuple[int, int]:
        vx, vy, vw, vh = virtual_bounds(self.monitors)
        raw_x = vx + int(round(nx * max(1, vw - 1)))
        raw_y = vy + int(round(ny * max(1, vh - 1)))
        clamped = clamp_to_monitor_union(self.monitors, raw_x, raw_y)
        if clamped is not None:
            return (clamped[0], clamped[1])
        return (raw_x, raw_y)

    def _validate_target_point(self, x: int, y: int) -> str | None:
        if not point_in_monitor_union(self.monitors, x, y):
            return f"좌표 ({x}, {y})가 활성 모니터 합집합 범위를 벗어났습니다"
        if point_in_rect(self._solace_bounds, x, y):
            return f"좌표 ({x}, {y})가 Solace 자체 창 내부여서 차단되었습니다"
        return None

    def _check_preemption_mid_action(self) -> bool:
        if self._abort_event.is_set():
            return True
        now = self._clock_ms()
        if self._double_esc.update(self.backend.is_escape_pressed(), now):
            self.request_abort("double_esc")
            return True
        cur = self.backend.query_pointer()
        if cur is not None:
            decision = self.guard.check_mid_action_yield(cur[0], cur[1], True, now_ms=now)
            if decision.yielded:
                self.request_abort(decision.reason or "human_pointer_yield")
                return True
        return False

    def execute_ops(
        self,
        ops: list[DesktopExecOp],
        mode: SolaceMode,
        configured_profile: MotionProfile = MotionProfile.NATURAL,
    ) -> ActuationReport:
        """Execute validated SolaceDesktopExecOp sequence with strict safety & preemption checks."""
        if mode is SolaceMode.GUIDE_ONLY:
            return ActuationReport(
                status="BLOCKED_GUIDE_ONLY",
                executed_ops=0,
                error="보기만 (안내) 모드에서는 OS 입력 조작이 구조적으로 차단됩니다",
            )

        if len(ops) > SOLACE_MAX_BOUNDED_OPS:
            return ActuationReport(
                status="BLOCKED_INVALID",
                executed_ops=0,
                error=f"단일 실행 한도({SOLACE_MAX_BOUNDED_OPS}) 초과",
            )

        self.clear_abort()
        now = self._clock_ms()
        cur = self.backend.query_pointer()
        if cur is not None:
            pre = self.guard.check_before_action(cur[0], cur[1], True, now_ms=now)
            if pre.yielded:
                return ActuationReport(
                    status="PREEMPTED",
                    executed_ops=0,
                    preempt_reason=pre.reason,
                    effective_profile=MotionProfile.INSTANT,
                    release_all_invoked=False,
                )
            self.pacer.set_last_position(*self._to_norm(cur[0], cur[1]))

        eff_profile = self.guard.effective_profile(configured_profile, now_ms=now)
        executed = 0
        logs: list[str] = []

        def _move_norm(nx: float, ny: float) -> bool:
            if self._check_preemption_mid_action():
                return False
            px, py = self._from_norm_clamped(nx, ny)
            ok = self.backend.move_pointer(px, py)
            if ok:
                self.guard.record_ai_move_observed(px, py, True)
                if self.overlay is not None:
                    self.overlay.send_cursor_event("move", coord=(px, py))
            return ok

        try:
            for op in ops:
                if self._check_preemption_mid_action():
                    return ActuationReport(
                        status="PREEMPTED",
                        executed_ops=executed,
                        preempt_reason=self._abort_reason or "human_pointer_yield",
                        effective_profile=eff_profile,
                        release_all_invoked=True,
                        log_entries=logs,
                    )
                kind = op.op
                p = op.params
                if kind == "ReleaseAll":
                    self.backend.release_all()
                    executed += 1
                    logs.append("모든 입력 해제 (ReleaseAll)")
                elif kind == "PointerMove":
                    x, y = int(p.get("x_px", p.get("x", -1))), int(p.get("y_px", p.get("y", -1)))
                    err = self._validate_target_point(x, y)
                    if err:
                        return ActuationReport("BLOCKED_INVALID", executed, error=err, effective_profile=eff_profile)
                    tx, ty = self._to_norm(x, y)
                    st = self.pacer.glide_to(eff_profile, tx, ty, _move_norm, self._check_preemption_mid_action)
                    if st is PacerStatus.ABORTED:
                        return ActuationReport("PREEMPTED", executed, self._abort_reason, effective_profile=eff_profile, release_all_invoked=True)
                    if st is PacerStatus.FAILED:
                        return ActuationReport("FAILED", executed, error="PointerMove 실패", effective_profile=eff_profile)
                    executed += 1
                    logs.append(f"포인터 이동 ({x}, {y})")
                elif kind in ("ButtonClick", "Click"):
                    btn = max(1, min(3, int(p.get("button", 1))))
                    taps = max(1, min(3, int(p.get("tap_count", 1))))
                    if "x_px" in p or "x" in p:
                        x, y = int(p.get("x_px", p.get("x", -1))), int(p.get("y_px", p.get("y", -1)))
                        err = self._validate_target_point(x, y)
                        if err:
                            return ActuationReport("BLOCKED_INVALID", executed, error=err, effective_profile=eff_profile)
                    else:
                        c = self.backend.query_pointer()
                        if c is None:
                            return ActuationReport("FAILED", executed, error="현재 포인터 좌표 조회 실패")
                        x, y = c
                        err = self._validate_target_point(x, y)
                        if err:
                            return ActuationReport("BLOCKED_INVALID", executed, error=err, effective_profile=eff_profile)
                    tx, ty = self._to_norm(x, y)

                    def _on_down(tap_idx: int, _btn: int = btn, _x: int = x, _y: int = y) -> bool:
                        if tap_idx == 0 and self.overlay is not None:
                            self.overlay.send_cursor_event("click", coord=(_x, _y))
                        return self.backend.mouse_button(_btn, True)

                    st = self.pacer.click(
                        eff_profile,
                        tx,
                        ty,
                        taps,
                        _move_norm,
                        _on_down,
                        lambda _btn=btn: self.backend.mouse_button(_btn, False),
                        self._check_preemption_mid_action,
                    )
                    if st is PacerStatus.ABORTED:
                        return ActuationReport("PREEMPTED", executed, self._abort_reason, effective_profile=eff_profile, release_all_invoked=True)
                    if st is PacerStatus.FAILED:
                        return ActuationReport("FAILED", executed, error="Click 실패", effective_profile=eff_profile)
                    executed += 1
                    logs.append(f"클릭 ({x}, {y}) button={btn} x{taps}")
                elif kind == "Drag":
                    sx = int(p.get("start_x_px", -1))
                    sy = int(p.get("start_y_px", -1))
                    ex = int(p.get("end_x_px", -1))
                    ey = int(p.get("end_y_px", -1))
                    btn = max(1, min(3, int(p.get("button", 1))))
                    for coord_x, coord_y in ((sx, sy), (ex, ey)):
                        err = self._validate_target_point(coord_x, coord_y)
                        if err:
                            return ActuationReport("BLOCKED_INVALID", executed, error=err, effective_profile=eff_profile)
                    nsx, nsy = self._to_norm(sx, sy)
                    nex, ney = self._to_norm(ex, ey)
                    st = self.pacer.drag(
                        eff_profile,
                        nsx,
                        nsy,
                        nex,
                        ney,
                        _move_norm,
                        lambda _btn=btn: self.backend.mouse_button(_btn, True),
                        lambda _btn=btn: self.backend.mouse_button(_btn, False),
                        self._check_preemption_mid_action,
                    )
                    if st is PacerStatus.ABORTED:
                        return ActuationReport("PREEMPTED", executed, self._abort_reason, effective_profile=eff_profile, release_all_invoked=True)
                    if st is PacerStatus.FAILED:
                        return ActuationReport("FAILED", executed, error="Drag 실패", effective_profile=eff_profile)
                    executed += 1
                    logs.append(f"드래그 ({sx},{sy}) -> ({ex},{ey})")
                elif kind == "KeyTap":
                    kc = int(p.get("keycode", 0))
                    if not is_valid_keycode(kc):
                        return ActuationReport("BLOCKED_INVALID", executed, error=f"차단된 키코드: {kc}", effective_profile=eff_profile)
                    if self.overlay is not None:
                        self.overlay.send_cursor_event("key", label=f"key:{kc}")
                    try:
                        if not self.backend.key_event(kc, True):
                            return ActuationReport("FAILED", executed, error="KeyTap 실패")
                    finally:
                        self.backend.key_event(kc, False)
                    executed += 1
                    logs.append(f"키 입력 (keycode={kc})")
                elif kind == "KeyCombo":
                    mods = [int(m) for m in (p.get("modifiers") or [])]
                    kc = int(p.get("keycode", 0))
                    if (
                        len(mods) == 0
                        or len(mods) > SOLACE_MAX_KEY_MODIFIERS
                        or any(m not in ALLOWED_MODIFIER_KEYCODES for m in mods)
                        or not is_valid_keycode(kc)
                    ):
                        return ActuationReport("BLOCKED_INVALID", executed, error="허용되지 않은 조합키", effective_profile=eff_profile)
                    pressed_mods: list[int] = []
                    try:
                        for m in mods:
                            if not self.backend.key_event(m, True):
                                return ActuationReport("FAILED", executed, error="조합키 modifier 실패")
                            pressed_mods.append(m)
                        self.backend.key_event(kc, True)
                        self.backend.key_event(kc, False)
                    finally:
                        for m in reversed(pressed_mods):
                            self.backend.key_event(m, False)
                    executed += 1
                    logs.append(f"조합키 ({len(mods)} mods + {kc})")
                elif kind == "TypeText":
                    text = str(p.get("text_utf8", ""))
                    pw = bool(p.get("password_field", False))
                    if len(text) > SOLACE_MAX_TYPE_TEXT_CHARS:
                        return ActuationReport("BLOCKED_INVALID", executed, error="TypeText 최대 길이(512) 초과", effective_profile=eff_profile)
                    if self.overlay is not None:
                        # S-01 & S-02: NEVER send raw text to overlay!
                        self.overlay.send_cursor_event("typing", password=pw)
                    for ch in text:
                        if self._check_preemption_mid_action():
                            return ActuationReport("PREEMPTED", executed, self._abort_reason, effective_profile=eff_profile, release_all_invoked=True)
                        if not self.backend.type_char(ch):
                            return ActuationReport("FAILED", executed, error="문자 입력 실패")
                    executed += 1
                    logs.append("비밀번호 입력 (••••)" if pw else f"텍스트 입력 ({len(text)}자)")
                elif kind == "Scroll":
                    x = int(p.get("x_px", p.get("x", -1)))
                    y = int(p.get("y_px", p.get("y", -1)))
                    dx = int(p.get("delta_x", 0))
                    dy = int(p.get("delta_y", 0))
                    err = self._validate_target_point(x, y)
                    if err:
                        return ActuationReport("BLOCKED_INVALID", executed, error=err, effective_profile=eff_profile)
                    if abs(dx) > SOLACE_MAX_SCROLL_DELTA or abs(dy) > SOLACE_MAX_SCROLL_DELTA:
                        return ActuationReport("BLOCKED_INVALID", executed, error="Scroll delta 한도(12) 초과", effective_profile=eff_profile)
                    tx, ty = self._to_norm(x, y)
                    st = self.pacer.glide_to(eff_profile, tx, ty, _move_norm, self._check_preemption_mid_action)
                    if st is not PacerStatus.OK:
                        return ActuationReport("PREEMPTED" if st is PacerStatus.ABORTED else "FAILED", executed, self._abort_reason)
                    # XTest buttons: 4=up, 5=down, 6=left, 7=right
                    for button, count in ((4 if dy > 0 else 5, abs(dy)), (6 if dx < 0 else 7, abs(dx))):
                        for _ in range(count):
                            if self._check_preemption_mid_action():
                                return ActuationReport("PREEMPTED", executed, self._abort_reason, release_all_invoked=True)
                            self.backend.mouse_button(button, True)
                            self.backend.mouse_button(button, False)
                    executed += 1
                    logs.append(f"스크롤 ({x}, {y}) dx={dx} dy={dy}")
                else:
                    return ActuationReport("BLOCKED_INVALID", executed, error=f"알 수 없는 동작: {kind}")

            end_cur = self.backend.query_pointer()
            if end_cur is not None:
                self.guard.on_action_finished(end_cur[0], end_cur[1], True, yielded_by_human=False, now_ms=self._clock_ms())
            return ActuationReport(
                status="OK",
                executed_ops=executed,
                effective_profile=eff_profile,
                log_entries=logs,
            )
        finally:
            if self._abort_event.is_set():
                self.backend.release_all()
