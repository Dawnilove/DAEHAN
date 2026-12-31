# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""1:1 deterministic Python port of Duktio PointerMotionPacer, HumanPointerGuard,
and SpringCursor / OverlayCore / OverlaySlotPool physics & S-01/S-02 security rules.

Zero OS/GUI dependencies — safely runnable on Windows and headless Linux.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
import threading
import time
from typing import Any, Callable

from .models import MotionProfile, SOLACE_REDACTED_MASK, validate_actor_id

# ---------------------------------------------------------------------------
# 1. PointerMotionPacer (1:1 port of Duktio PointerMotionPacer.java)
# ---------------------------------------------------------------------------
SKIP_GLIDE_DISTANCE: float = 0.005


class PacerStatus(str, Enum):
    OK = "OK"
    ABORTED = "ABORTED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class MotionProfileTimings:
    wire_id: str
    glide_min_ms: int
    glide_max_ms: int
    glide_min_steps: int
    glide_max_steps: int
    click_settle_ms: int
    click_hold_ms: int
    double_click_gap_ms: int
    drag_pre_glide_min_ms: int
    drag_pre_glide_max_ms: int
    drag_pre_glide_min_steps: int
    drag_pre_glide_max_steps: int
    drag_start_settle_ms: int
    drag_post_down_hold_ms: int
    drag_min_ms: int
    drag_max_ms: int
    drag_min_steps: int
    drag_max_steps: int
    drag_end_settle_ms: int
    inter_step_breath_ms: int

    @classmethod
    def for_profile(cls, profile: MotionProfile | None) -> "MotionProfileTimings":
        p = profile if profile is not None else MotionProfile.NATURAL
        return PROFILE_TIMINGS[p]


PROFILE_TIMINGS: dict[MotionProfile, MotionProfileTimings] = {
    MotionProfile.NATURAL: MotionProfileTimings(
        wire_id="natural",
        glide_min_ms=100,
        glide_max_ms=260,
        glide_min_steps=6,
        glide_max_steps=16,
        click_settle_ms=35,
        click_hold_ms=40,
        double_click_gap_ms=75,
        drag_pre_glide_min_ms=90,
        drag_pre_glide_max_ms=220,
        drag_pre_glide_min_steps=6,
        drag_pre_glide_max_steps=14,
        drag_start_settle_ms=40,
        drag_post_down_hold_ms=45,
        drag_min_ms=180,
        drag_max_ms=450,
        drag_min_steps=12,
        drag_max_steps=30,
        drag_end_settle_ms=40,
        inter_step_breath_ms=50,
    ),
    MotionProfile.FAST: MotionProfileTimings(
        wire_id="fast",
        glide_min_ms=50,
        glide_max_ms=130,
        glide_min_steps=4,
        glide_max_steps=8,
        click_settle_ms=20,
        click_hold_ms=25,
        double_click_gap_ms=45,
        drag_pre_glide_min_ms=50,
        drag_pre_glide_max_ms=120,
        drag_pre_glide_min_steps=4,
        drag_pre_glide_max_steps=8,
        drag_start_settle_ms=20,
        drag_post_down_hold_ms=25,
        drag_min_ms=100,
        drag_max_ms=220,
        drag_min_steps=8,
        drag_max_steps=16,
        drag_end_settle_ms=20,
        inter_step_breath_ms=20,
    ),
    MotionProfile.INSTANT: MotionProfileTimings(
        wire_id="instant",
        glide_min_ms=0,
        glide_max_ms=0,
        glide_min_steps=1,
        glide_max_steps=1,
        click_settle_ms=0,
        click_hold_ms=0,
        double_click_gap_ms=0,
        drag_pre_glide_min_ms=0,
        drag_pre_glide_max_ms=0,
        drag_pre_glide_min_steps=1,
        drag_pre_glide_max_steps=1,
        drag_start_settle_ms=0,
        drag_post_down_hold_ms=0,
        drag_min_ms=0,
        drag_max_ms=0,
        drag_min_steps=1,
        drag_max_steps=1,
        drag_end_settle_ms=0,
        inter_step_breath_ms=0,
    ),
}


def _java_round(value: float) -> int:
    """Match Java Math.round(double): floor(value + 0.5) for non-negative values."""
    return int(math.floor(value + 0.5))


def clamp01(v: float) -> float:
    if not math.isfinite(v):
        return 0.5
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return float(v)


def cubic_ease_out(t: float) -> float:
    """Cubic ease-out curve: 1 - (1 - t)^3."""
    c = clamp01(t)
    inv = 1.0 - c
    return 1.0 - (inv * inv * inv)


def smoothstep(t: float) -> float:
    """Smoothstep curve for drag interpolation: 3t^2 - 2t^3."""
    c = clamp01(t)
    return c * c * (3.0 - 2.0 * c)


def interpolate_steps(min_steps: int, max_steps: int, dist_frac: float) -> int:
    f = clamp01(dist_frac)
    lo = max(1, int(min_steps))
    hi = max(lo, int(max_steps))
    return lo + _java_round((hi - lo) * f)


def interpolate_duration(min_ms: int, max_ms: int, dist_frac: float) -> int:
    f = clamp01(dist_frac)
    lo = max(0, int(min_ms))
    hi = max(lo, int(max_ms))
    return lo + _java_round((hi - lo) * f)


def _default_sleep_ms(ms: int) -> None:
    if ms > 0:
        time.sleep(ms / 1000.0)


class PointerMotionPacer:
    """Deterministic pointer motion pacer with injectable sleeper and abort check.

    Guarantees `on_mouse_up()` in `finally` whenever a mouse button was pressed.
    """

    def __init__(self, sleeper: Callable[[int], None] | None = None) -> None:
        self._sleeper = sleeper if sleeper is not None else _default_sleep_ms
        self._lock = threading.Lock()
        self._last_norm_x: float = math.nan
        self._last_norm_y: float = math.nan

    def has_last_position(self) -> bool:
        with self._lock:
            return math.isfinite(self._last_norm_x) and math.isfinite(self._last_norm_y)

    @property
    def last_norm_x(self) -> float:
        with self._lock:
            return self._last_norm_x

    @property
    def last_norm_y(self) -> float:
        with self._lock:
            return self._last_norm_y

    def set_last_position(self, nx: float, ny: float) -> None:
        with self._lock:
            self._last_norm_x = clamp01(nx)
            self._last_norm_y = clamp01(ny)

    def reset_position(self) -> None:
        with self._lock:
            self._last_norm_x = math.nan
            self._last_norm_y = math.nan

    def glide_to(
        self,
        profile: MotionProfile | None,
        target_x: float,
        target_y: float,
        move_sink: Callable[[float, float], bool],
        abort_check: Callable[[], bool] | None = None,
    ) -> PacerStatus:
        p = profile if profile is not None else MotionProfile.NATURAL
        t = MotionProfileTimings.for_profile(p)
        return self._glide_with_timing(
            p,
            target_x,
            target_y,
            t.glide_min_ms,
            t.glide_max_ms,
            t.glide_min_steps,
            t.glide_max_steps,
            move_sink,
            abort_check,
        )

    def click(
        self,
        profile: MotionProfile | None,
        target_x: float,
        target_y: float,
        tap_count: int,
        move_sink: Callable[[float, float], bool],
        on_mouse_down: Callable[[int], bool],
        on_mouse_up: Callable[[], None] | None,
        abort_check: Callable[[], bool] | None = None,
    ) -> PacerStatus:
        """Glide -> settle -> mouseDown(tap_index) -> hold -> mouseUp (finally guaranteed)."""
        p = profile if profile is not None else MotionProfile.NATURAL
        t = MotionProfileTimings.for_profile(p)
        taps = max(1, min(3, int(tap_count)))

        glide_status = self.glide_to(p, target_x, target_y, move_sink, abort_check)
        if glide_status is not PacerStatus.OK:
            return glide_status
        if t.click_settle_ms > 0 and not self._sleep_checked(t.click_settle_ms, abort_check):
            return PacerStatus.ABORTED

        for tap in range(taps):
            if tap > 0 and t.double_click_gap_ms > 0:
                if not self._sleep_checked(t.double_click_gap_ms, abort_check):
                    return PacerStatus.ABORTED
            if self._is_aborted(abort_check):
                return PacerStatus.ABORTED
            pressed = False
            try:
                if not on_mouse_down(tap):
                    return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.FAILED
                pressed = True
                if on_mouse_up is not None and t.click_hold_ms > 0:
                    if not self._sleep_checked(t.click_hold_ms, abort_check):
                        return PacerStatus.ABORTED
            finally:
                if pressed and on_mouse_up is not None:
                    on_mouse_up()
        return PacerStatus.OK

    def drag(
        self,
        profile: MotionProfile | None,
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        move_sink: Callable[[float, float], bool],
        on_mouse_down: Callable[[], bool],
        on_mouse_up: Callable[[], None] | None,
        abort_check: Callable[[], bool] | None = None,
    ) -> PacerStatus:
        """Pre-glide -> settle -> mouseDown -> post-down hold -> smoothstep drag -> settle -> mouseUp (finally)."""
        p = profile if profile is not None else MotionProfile.NATURAL
        t = MotionProfileTimings.for_profile(p)
        sx = clamp01(start_x)
        sy = clamp01(start_y)
        ex = clamp01(end_x)
        ey = clamp01(end_y)

        pre_glide = self._glide_with_timing(
            p,
            sx,
            sy,
            t.drag_pre_glide_min_ms,
            t.drag_pre_glide_max_ms,
            t.drag_pre_glide_min_steps,
            t.drag_pre_glide_max_steps,
            move_sink,
            abort_check,
        )
        if pre_glide is not PacerStatus.OK:
            return pre_glide
        if t.drag_start_settle_ms > 0 and not self._sleep_checked(t.drag_start_settle_ms, abort_check):
            return PacerStatus.ABORTED
        if self._is_aborted(abort_check):
            return PacerStatus.ABORTED

        pressed = False
        try:
            if not on_mouse_down():
                return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.FAILED
            pressed = True

            if t.drag_post_down_hold_ms > 0 and not self._sleep_checked(t.drag_post_down_hold_ms, abort_check):
                return PacerStatus.ABORTED

            if p is MotionProfile.INSTANT:
                if self._is_aborted(abort_check):
                    return PacerStatus.ABORTED
                if not move_sink(ex, ey):
                    return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.FAILED
                self.set_last_position(ex, ey)
                if self._is_aborted(abort_check):
                    return PacerStatus.ABORTED
            else:
                dist = math.hypot(ex - sx, ey - sy)
                frac = min(1.0, dist)
                steps = interpolate_steps(t.drag_min_steps, t.drag_max_steps, frac)
                total_ms = interpolate_duration(t.drag_min_ms, t.drag_max_ms, frac)
                step_ms = max(1, _java_round(total_ms / float(steps))) if steps > 0 else 0

                for i in range(1, steps + 1):
                    if self._is_aborted(abort_check):
                        return PacerStatus.ABORTED
                    u = i / float(steps)
                    eased = smoothstep(u)
                    cx = ex if i == steps else clamp01(sx + (ex - sx) * eased)
                    cy = ey if i == steps else clamp01(sy + (ey - sy) * eased)
                    if not move_sink(cx, cy):
                        return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.FAILED
                    self.set_last_position(cx, cy)
                    if self._is_aborted(abort_check):
                        return PacerStatus.ABORTED
                    if i < steps and step_ms > 0 and not self._sleep_checked(step_ms, abort_check):
                        return PacerStatus.ABORTED

            if t.drag_end_settle_ms > 0 and not self._sleep_checked(t.drag_end_settle_ms, abort_check):
                return PacerStatus.ABORTED
            return PacerStatus.OK
        finally:
            if pressed and on_mouse_up is not None:
                on_mouse_up()

    def _glide_with_timing(
        self,
        profile: MotionProfile,
        target_x: float,
        target_y: float,
        min_ms: int,
        max_ms: int,
        min_steps: int,
        max_steps: int,
        move_sink: Callable[[float, float], bool],
        abort_check: Callable[[], bool] | None,
    ) -> PacerStatus:
        tx = clamp01(target_x)
        ty = clamp01(target_y)
        if self._is_aborted(abort_check):
            return PacerStatus.ABORTED

        with self._lock:
            sx = self._last_norm_x
            sy = self._last_norm_y
            has_prev = math.isfinite(sx) and math.isfinite(sy)

        dist = math.hypot(tx - sx, ty - sy) if has_prev else 0.0
        if profile is MotionProfile.INSTANT or not has_prev or dist < SKIP_GLIDE_DISTANCE or max_steps <= 1:
            if not move_sink(tx, ty):
                return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.FAILED
            self.set_last_position(tx, ty)
            return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.OK

        frac = min(1.0, dist)
        steps = interpolate_steps(min_steps, max_steps, frac)
        total_ms = interpolate_duration(min_ms, max_ms, frac)
        step_ms = max(1, _java_round(total_ms / float(steps))) if steps > 0 else 0

        for i in range(1, steps + 1):
            if self._is_aborted(abort_check):
                return PacerStatus.ABORTED
            u = i / float(steps)
            eased = cubic_ease_out(u)
            cx = tx if i == steps else clamp01(sx + (tx - sx) * eased)
            cy = ty if i == steps else clamp01(sy + (ty - sy) * eased)
            if not move_sink(cx, cy):
                return PacerStatus.ABORTED if self._is_aborted(abort_check) else PacerStatus.FAILED
            self.set_last_position(cx, cy)
            if self._is_aborted(abort_check):
                return PacerStatus.ABORTED
            if i < steps and step_ms > 0 and not self._sleep_checked(step_ms, abort_check):
                return PacerStatus.ABORTED
        return PacerStatus.OK

    def _sleep_checked(self, ms: int, abort_check: Callable[[], bool] | None) -> bool:
        if self._is_aborted(abort_check):
            return False
        if ms > 0:
            self._sleeper(ms)
        return not self._is_aborted(abort_check)

    @staticmethod
    def _is_aborted(abort_check: Callable[[], bool] | None) -> bool:
        return abort_check is not None and bool(abort_check())


# ---------------------------------------------------------------------------
# 2. HumanPointerGuard (1:1 port of Duktio HumanPointerGuard.java)
# ---------------------------------------------------------------------------
DEFAULT_MID_ACTION_THRESHOLD_PX: int = 12
DEFAULT_BETWEEN_ACTION_THRESHOLD_PX: int = 20
DEFAULT_RAPID_SEQUENCE_WINDOW_MS: int = 3_000
DEFAULT_YIELD_COOLDOWN_MS: int = 2_500
DEFAULT_CO_USE_FAST_WINDOW_MS: int = 15_000


@dataclass(frozen=True)
class YieldDecision:
    yielded: bool
    retry_after_ms: int
    reason: str | None


def _default_clock_ms() -> int:
    return int(time.monotonic() * 1000.0)


class HumanPointerGuard:
    """Human-Yield & co-use INSTANT auto-switch state detector."""

    def __init__(
        self,
        clock: Callable[[], int] | None = None,
        mid_action_threshold_px: int = DEFAULT_MID_ACTION_THRESHOLD_PX,
        between_action_threshold_px: int = DEFAULT_BETWEEN_ACTION_THRESHOLD_PX,
        rapid_sequence_window_ms: int = DEFAULT_RAPID_SEQUENCE_WINDOW_MS,
        yield_cooldown_ms: int = DEFAULT_YIELD_COOLDOWN_MS,
        co_use_fast_window_ms: int = DEFAULT_CO_USE_FAST_WINDOW_MS,
    ) -> None:
        self._clock = clock if clock is not None else _default_clock_ms
        self._mid_action_threshold_px = max(1, int(mid_action_threshold_px))
        self._between_action_threshold_px = max(1, int(between_action_threshold_px))
        self._rapid_sequence_window_ms = max(0, int(rapid_sequence_window_ms))
        self._yield_cooldown_ms = max(100, int(yield_cooldown_ms))
        self._co_use_fast_window_ms = max(0, int(co_use_fast_window_ms))
        self._lock = threading.Lock()

        self._yield_until_ms: int = 0
        self._last_human_active_at_ms: int = 0
        self._last_ai_obs_x: int = 0
        self._last_ai_obs_y: int = 0
        self._has_last_ai_observed: bool = False
        self._last_ended_x: int = 0
        self._last_ended_y: int = 0
        self._has_last_ended_pos: bool = False
        self._last_action_ended_at_ms: int = 0

    @property
    def yield_cooldown_ms(self) -> int:
        return self._yield_cooldown_ms

    def set_yield_cooldown_ms(self, cooldown_ms: int) -> None:
        with self._lock:
            self._yield_cooldown_ms = max(100, min(10_000, int(cooldown_ms)))

    def check_before_action(
        self,
        cur_x: int,
        cur_y: int,
        has_cur: bool,
        external_human_input_at_ms: int = 0,
        now_ms: int | None = None,
    ) -> YieldDecision:
        with self._lock:
            now = int(now_ms) if now_ms is not None else int(self._clock())
            if (
                external_human_input_at_ms > 0
                and now >= external_human_input_at_ms
                and (now - external_human_input_at_ms) < self._yield_cooldown_ms
            ):
                self._last_human_active_at_ms = max(self._last_human_active_at_ms, external_human_input_at_ms)
                self._yield_until_ms = max(self._yield_until_ms, external_human_input_at_ms + self._yield_cooldown_ms)
            if now < self._yield_until_ms:
                return YieldDecision(True, self._yield_until_ms - now, "cooldown")
            if (
                has_cur
                and self._has_last_ended_pos
                and now >= self._last_action_ended_at_ms
                and (now - self._last_action_ended_at_ms) <= self._rapid_sequence_window_ms
            ):
                dx = cur_x - self._last_ended_x
                dy = cur_y - self._last_ended_y
                if (dx * dx + dy * dy) >= self._between_action_threshold_px * self._between_action_threshold_px:
                    self._last_human_active_at_ms = now
                    self._yield_until_ms = now + self._yield_cooldown_ms
                    self._has_last_ended_pos = False
                    self._has_last_ai_observed = False
                    return YieldDecision(True, self._yield_cooldown_ms, "moved_between_actions")
            self._has_last_ai_observed = False
            return YieldDecision(False, 0, None)

    def record_ai_move_observed(self, obs_x: int, obs_y: int, has_obs: bool = True) -> None:
        with self._lock:
            self._last_ai_obs_x = int(obs_x)
            self._last_ai_obs_y = int(obs_y)
            self._has_last_ai_observed = bool(has_obs)

    def check_mid_action_yield(
        self,
        cur_x: int,
        cur_y: int,
        has_cur: bool,
        external_human_input_at_ms: int = 0,
        now_ms: int | None = None,
    ) -> YieldDecision:
        with self._lock:
            now = int(now_ms) if now_ms is not None else int(self._clock())
            if (
                external_human_input_at_ms > 0
                and now >= external_human_input_at_ms
                and (now - external_human_input_at_ms) < self._yield_cooldown_ms
            ):
                self._last_human_active_at_ms = max(self._last_human_active_at_ms, external_human_input_at_ms)
                self._yield_until_ms = max(self._yield_until_ms, external_human_input_at_ms + self._yield_cooldown_ms)
                self._has_last_ai_observed = False
                self._has_last_ended_pos = False
                return YieldDecision(True, self._yield_until_ms - now, "external_human_input")
            if now < self._yield_until_ms:
                return YieldDecision(True, self._yield_until_ms - now, "cooldown")
            if has_cur and self._has_last_ai_observed:
                dx = cur_x - self._last_ai_obs_x
                dy = cur_y - self._last_ai_obs_y
                if (dx * dx + dy * dy) >= self._mid_action_threshold_px * self._mid_action_threshold_px:
                    self._last_human_active_at_ms = now
                    self._yield_until_ms = now + self._yield_cooldown_ms
                    self._has_last_ai_observed = False
                    self._has_last_ended_pos = False
                    return YieldDecision(True, self._yield_cooldown_ms, "moved_during_action")
            return YieldDecision(False, 0, None)

    def on_action_finished(
        self,
        end_x: int,
        end_y: int,
        has_end: bool,
        yielded_by_human: bool,
        now_ms: int | None = None,
    ) -> None:
        with self._lock:
            now = int(now_ms) if now_ms is not None else int(self._clock())
            self._has_last_ai_observed = False
            if not yielded_by_human and has_end:
                self._last_ended_x = int(end_x)
                self._last_ended_y = int(end_y)
                self._has_last_ended_pos = True
                self._last_action_ended_at_ms = now
            else:
                self._has_last_ended_pos = False

    def trigger_external_yield(self, now_ms: int | None = None) -> None:
        """Record an explicit human preemption event (e.g. Double-Esc or E-Stop)."""
        with self._lock:
            now = int(now_ms) if now_ms is not None else int(self._clock())
            self._last_human_active_at_ms = now
            self._yield_until_ms = max(self._yield_until_ms, now + self._yield_cooldown_ms)
            self._has_last_ai_observed = False
            self._has_last_ended_pos = False

    def effective_profile(
        self,
        configured: MotionProfile | None,
        now_ms: int | None = None,
    ) -> MotionProfile:
        base = configured if configured is not None else MotionProfile.NATURAL
        if base is MotionProfile.INSTANT:
            return MotionProfile.INSTANT
        with self._lock:
            now = int(now_ms) if now_ms is not None else int(self._clock())
            if (
                self._last_human_active_at_ms > 0
                and now >= self._last_human_active_at_ms
                and (now - self._last_human_active_at_ms) <= self._co_use_fast_window_ms
            ):
                return MotionProfile.INSTANT
            return base

    def remaining_cooldown_ms(self, now_ms: int | None = None) -> int:
        with self._lock:
            now = int(now_ms) if now_ms is not None else int(self._clock())
            return max(0, self._yield_until_ms - now)

    def co_use_remaining_ms(self, now_ms: int | None = None) -> int:
        with self._lock:
            now = int(now_ms) if now_ms is not None else int(self._clock())
            if self._last_human_active_at_ms <= 0 or now < self._last_human_active_at_ms:
                return 0
            rem = self._co_use_fast_window_ms - (now - self._last_human_active_at_ms)
            return max(0, rem)

    def reset(self) -> None:
        with self._lock:
            self._yield_until_ms = 0
            self._last_human_active_at_ms = 0
            self._has_last_ai_observed = False
            self._has_last_ended_pos = False
            self._last_action_ended_at_ms = 0


# ---------------------------------------------------------------------------
# 3. SpringCursor, OverlayCore & OverlaySlotPool (1:1 port of Duktio core.rs)
# ---------------------------------------------------------------------------
REDACTED_MASK: str = SOLACE_REDACTED_MASK
MIN_OVERLAY_SLOTS: int = 1
DEFAULT_OVERLAY_SLOTS: int = 4
HARD_MAX_SLOTS: int = 16
DEFAULT_ACTOR_ID: str = "primary"
MAX_QUEUED_EVENTS: int = 64

DEFAULT_SPRING_OMEGA: float = 30.0
MOTION_BLUR_SPEED_THRESHOLD: float = 420.0
MOTION_BLUR_SAMPLES: int = 5
MOTION_BLUR_SHUTTER_SEC: float = 0.022
MOTION_BLUR_MAX_TRAIL_PX: float = 46.0
CLICK_SQUASH_MIN: float = 0.84
CLICK_SQUASH_MS: float = 140.0
RIPPLE_DURATION_MS: float = 340.0
RIPPLE_INNER_DELAY_MS: float = 32.0
TYPING_DOT_STEP_MS: int = 260
THINKING_DOT_STEP_MS: int = 450
THINKING_BREATH_PERIOD_MS: float = 1800.0
THINKING_BREATH_ALPHA_MIN: float = 0.55
THINKING_BREATH_ALPHA_MAX: float = 1.0
DEFAULT_THINKING_LABEL: str = "생각 중"
IDLE_HOLD_MS: float = 1400.0
THINKING_HOLD_MS: float = 12_000.0
IDLE_FADE_MS: float = 300.0
MAX_BADGE_CHARS: int = 28


class OverlayKind(str, Enum):
    MOVE = "move"
    CLICK = "click"
    TYPING = "typing"
    KEY = "key"
    READ = "read"
    THINKING = "thinking"
    HIDE = "hide"

    @classmethod
    def parse(cls, raw: str | None) -> "OverlayKind | None":
        if not raw:
            return None
        norm = raw.strip().lower()
        for k in cls:
            if k.value == norm:
                return k
        return None


class LifecyclePhase(str, Enum):
    INACTIVE = "Inactive"
    ACTIVE = "Active"
    FADING = "Fading"


class PillMode(str, Enum):
    TYPING = "Typing"
    KEY = "Key"
    READ = "Read"
    THINKING = "Thinking"


def clamp_max_slots(raw: int) -> int:
    return max(MIN_OVERLAY_SLOTS, min(HARD_MAX_SLOTS, int(raw)))


def sanitize_badge(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    cleaned = "".join(ch for ch in s if (ord(ch) >= 0x20 and ord(ch) != 0x7F and not (0x80 <= ord(ch) <= 0x9F)))
    cleaned = cleaned[:MAX_BADGE_CHARS].strip()
    return cleaned if cleaned else None


def sanitize_thinking_base(raw: str | None) -> str:
    clean = sanitize_badge(raw)
    if clean is None:
        return DEFAULT_THINKING_LABEL
    stripped = clean.rstrip(".").strip()
    if not stripped:
        return DEFAULT_THINKING_LABEL
    max_base = max(0, MAX_BADGE_CHARS - 3)
    final_base = stripped[:max_base].rstrip()
    return final_base if final_base else DEFAULT_THINKING_LABEL


def thinking_breath_alpha_at(anim_ms: float) -> float:
    phase = (max(0.0, anim_ms) / THINKING_BREATH_PERIOD_MS) * math.tau
    wave = 0.5 * (1.0 + math.cos(phase))
    val = THINKING_BREATH_ALPHA_MIN + (THINKING_BREATH_ALPHA_MAX - THINKING_BREATH_ALPHA_MIN) * wave
    return max(THINKING_BREATH_ALPHA_MIN, min(THINKING_BREATH_ALPHA_MAX, val))


@dataclass(frozen=True)
class GhostSample:
    dx: float
    dy: float
    alpha: float
    scale: float


@dataclass(frozen=True)
class RingVisual:
    radius: float
    alpha: float
    stroke_width: float


@dataclass(frozen=True)
class DualRippleSample:
    x: float
    y: float
    outer: RingVisual
    inner: RingVisual | None


@dataclass
class PillVisual:
    mode: PillMode
    text: str
    locked: bool


def format_slot_pill_text(ordinal: int, pill: PillVisual) -> str:
    """S-01 & S-02 compliant pill formatter: locked emits ONLY '••••'; never accepts actor_id."""
    if pill.locked:
        return REDACTED_MASK
    ord_clamped = max(1, min(HARD_MAX_SLOTS, int(ordinal)))
    return f"#{ord_clamped} {pill.text}"


@dataclass
class OverlayEvent:
    kind: OverlayKind
    actor_id: str | None = None
    max_slots: int | None = None
    target_hwnd: int | None = None
    bounds: tuple[int, int, int, int] | None = None
    coord: tuple[int, int] | None = None
    label: str | None = None
    password: bool = False
    enabled: bool | None = None

    def effective_actor_id(self) -> str:
        return self.actor_id if self.actor_id is not None else DEFAULT_ACTOR_ID

    @classmethod
    def hide(cls) -> "OverlayEvent":
        return cls(kind=OverlayKind.HIDE)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OverlayEvent":
        """Parse overlay event enforcing S-01 (password stripping) and S-02 (typing payload stripping) at ingress."""
        enabled = data.get("enabled")
        if enabled is not None and not isinstance(enabled, bool):
            enabled = bool(enabled)

        raw_max_slots = data.get("max_slots")
        max_slots = clamp_max_slots(int(round(raw_max_slots))) if raw_max_slots is not None else None

        raw_actor = data.get("actor_id")
        actor_id = validate_actor_id(raw_actor) if raw_actor is not None else None

        kind_raw = data.get("kind")
        if kind_raw is None:
            if enabled is not None or max_slots is not None:
                kind = OverlayKind.HIDE
            else:
                raise ValueError("overlay_event requires kind")
        else:
            parsed = OverlayKind.parse(str(kind_raw))
            if parsed is None:
                raise ValueError(f"unknown overlay_event kind: {kind_raw!r}")
            kind = parsed

        raw_bounds = data.get("bounds")
        bounds = None
        if isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 4:
            bounds = (int(round(raw_bounds[0])), int(round(raw_bounds[1])), int(round(raw_bounds[2])), int(round(raw_bounds[3])))

        raw_coord = data.get("coord")
        coord = None
        if isinstance(raw_coord, (list, tuple)) and len(raw_coord) == 2:
            coord = (int(round(raw_coord[0])), int(round(raw_coord[1])))

        password = bool(data.get("password", False))
        # S-01 & S-02: discard raw label immediately at ingress for password fields or typing events
        if password or kind is OverlayKind.TYPING:
            label = None
        else:
            raw_lbl = data.get("label")
            label = sanitize_badge(str(raw_lbl)) if isinstance(raw_lbl, str) else None

        raw_hwnd = data.get("target_hwnd")
        target_hwnd = int(raw_hwnd) if isinstance(raw_hwnd, (int, float)) and raw_hwnd > 0 else None

        return cls(
            kind=kind,
            actor_id=actor_id,
            max_slots=max_slots,
            target_hwnd=target_hwnd,
            bounds=bounds,
            coord=coord,
            label=label,
            password=password,
            enabled=enabled,
        )


def enqueue_overlay_event(queue: deque[OverlayEvent], event: OverlayEvent, max_queue: int = MAX_QUEUED_EVENTS) -> None:
    if (
        event.kind in (OverlayKind.MOVE, OverlayKind.THINKING)
        and not event.password
        and event.enabled is None
        and event.max_slots is None
        and queue
    ):
        last = queue[-1]
        if (
            last.kind is event.kind
            and not last.password
            and last.enabled is None
            and last.max_slots is None
            and last.target_hwnd == event.target_hwnd
            and last.effective_actor_id() == event.effective_actor_id()
        ):
            queue[-1] = event
            return
    cap = max(1, int(max_queue))
    while len(queue) >= cap:
        queue.popleft()
    queue.append(event)


@dataclass
class SpringCursor:
    """Analytical critically damped 2D harmonic oscillator (zeta = 1.0, 0% overshoot)."""

    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    target_x: float = 0.0
    target_y: float = 0.0
    omega: float = DEFAULT_SPRING_OMEGA
    initialized: bool = False

    def set_target(self, tx: float, ty: float) -> None:
        self.target_x = float(tx)
        self.target_y = float(ty)
        if not self.initialized:
            self.x = float(tx)
            self.y = float(ty)
            self.vx = 0.0
            self.vy = 0.0
            self.initialized = True

    def step(self, dt_sec: float) -> None:
        if not self.initialized:
            return
        dt = max(0.0, min(0.1, float(dt_sec)))
        if dt <= 0.0:
            return
        w = self.omega
        exp_term = math.exp(-w * dt)

        dx = self.x - self.target_x
        c2x = self.vx + w * dx
        self.x = self.target_x + (dx + c2x * dt) * exp_term
        self.vx = (c2x - w * (dx + c2x * dt)) * exp_term

        dy = self.y - self.target_y
        c2y = self.vy + w * dy
        self.y = self.target_y + (dy + c2y * dt) * exp_term
        self.vy = (c2y - w * (dy + c2y * dt)) * exp_term

        if self.distance_to_target() < 0.25 and self.speed() < 8.0:
            self.x = self.target_x
            self.y = self.target_y
            self.vx = 0.0
            self.vy = 0.0

    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def distance_to_target(self) -> float:
        return math.hypot(self.x - self.target_x, self.y - self.target_y)

    def motion_blur_samples(self, count: int = MOTION_BLUR_SAMPLES) -> list[GhostSample]:
        speed = self.speed()
        if speed <= MOTION_BLUR_SPEED_THRESHOLD:
            return []
        n = max(4, min(6, int(count)))
        trail_len = max(2.5, min(MOTION_BLUR_MAX_TRAIL_PX, (speed - MOTION_BLUR_SPEED_THRESHOLD) * MOTION_BLUR_SHUTTER_SEC))
        intensity = max(0.12, min(1.0, (speed - MOTION_BLUR_SPEED_THRESHOLD) / 1400.0))
        ux = -self.vx / speed
        uy = -self.vy / speed

        out: list[GhostSample] = []
        for i in range(1, n + 1):
            frac = float(i) / float(n)
            dist = trail_len * frac
            falloff = 1.0 - 0.15 * float(i - 1)
            alpha = max(0.02, min(0.40, 0.36 * intensity * falloff))
            out.append(
                GhostSample(
                    dx=ux * dist,
                    dy=uy * dist,
                    alpha=alpha,
                    scale=1.0 - 0.04 * frac,
                )
            )
        return out


@dataclass
class _RippleInstance:
    x: float
    y: float
    elapsed_ms: float = 0.0


@dataclass
class _PillState:
    mode: PillMode
    base_label: str
    locked: bool
    anim_ms: float
    ttl_ms: float


class OverlayCore:
    """Pure state machine for one AI cursor + ripples + status pill + idle auto-hide."""

    def __init__(self) -> None:
        self.enabled: bool = True
        self.phase: LifecyclePhase = LifecyclePhase.INACTIVE
        self.target_hwnd: int | None = None
        self.target_bounds: tuple[int, int, int, int] | None = None
        self.cursor: SpringCursor = SpringCursor()
        self._squash_elapsed_ms: float | None = None
        self._ripples: list[_RippleInstance] = []
        self._pill: _PillState | None = None
        self._hold_ms: float = IDLE_HOLD_MS
        self._idle_ms: float = 0.0
        self._master_alpha: float = 0.0

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        if not self.enabled:
            self.force_hide()

    def apply(self, ev: OverlayEvent) -> None:
        if ev.enabled is not None:
            self.enabled = ev.enabled
            if not ev.enabled:
                self.force_hide()
                return
        if not self.enabled or ev.kind is OverlayKind.HIDE:
            self.force_hide()
            return

        if ev.target_hwnd is not None:
            if self.target_hwnd != ev.target_hwnd:
                self.target_hwnd = ev.target_hwnd
                self.target_bounds = None
        elif ev.bounds is not None and self.target_bounds is None:
            self.target_bounds = ev.bounds

        point: tuple[int, int] | None = ev.coord
        if point is None and ev.bounds is not None:
            bx, by, bw, bh = ev.bounds
            if bw > 0 and bh > 0:
                point = (bx + bw // 2, by + bh // 2)

        if point is not None:
            self.cursor.set_target(float(point[0]), float(point[1]))
        elif not self.cursor.initialized:
            return

        self._idle_ms = 0.0
        self._hold_ms = THINKING_HOLD_MS if ev.kind is OverlayKind.THINKING else IDLE_HOLD_MS
        self.phase = LifecyclePhase.ACTIVE
        self._master_alpha = 1.0

        if ev.kind is OverlayKind.MOVE:
            if ev.password:
                self._pill = _PillState(PillMode.READ, REDACTED_MASK, True, 0.0, 1000.0)
            elif self._pill is not None and self._pill.mode is PillMode.THINKING:
                self._pill = None
        elif ev.kind is OverlayKind.CLICK:
            self._squash_elapsed_ms = 0.0
            rx, ry = (float(point[0]), float(point[1])) if point is not None else (self.cursor.target_x, self.cursor.target_y)
            if len(self._ripples) >= 4:
                self._ripples.pop(0)
            self._ripples.append(_RippleInstance(rx, ry, 0.0))
            if ev.password:
                self._pill = _PillState(PillMode.KEY, REDACTED_MASK, True, 0.0, 1450.0)
            else:
                lbl = sanitize_badge(ev.label)
                if lbl is not None:
                    self._pill = _PillState(PillMode.KEY, lbl, False, 0.0, 1350.0)
                elif self._pill is not None and self._pill.mode is PillMode.THINKING:
                    self._pill = None
        elif ev.kind is OverlayKind.TYPING:
            base_label, locked = (REDACTED_MASK, True) if ev.password else ("typing", False)
            prev_anim = (
                self._pill.anim_ms
                if (self._pill is not None and self._pill.mode is PillMode.TYPING and self._pill.locked == locked)
                else 0.0
            )
            self._pill = _PillState(PillMode.TYPING, base_label, locked, prev_anim, 1500.0)
        elif ev.kind is OverlayKind.KEY:
            if ev.password:
                base_label, locked = REDACTED_MASK, True
            else:
                base_label, locked = sanitize_badge(ev.label) or "키 입력", False
            self._pill = _PillState(PillMode.KEY, base_label, locked, 0.0, 1500.0)
        elif ev.kind is OverlayKind.READ:
            if ev.password:
                base_label, locked = REDACTED_MASK, True
            else:
                base_label, locked = sanitize_badge(ev.label) or "화면 확인", False
            self._pill = _PillState(PillMode.READ, base_label, locked, 0.0, 1200.0)
        elif ev.kind is OverlayKind.THINKING:
            self._squash_elapsed_ms = None
            self._ripples.clear()
            if ev.password:
                base_label, locked = REDACTED_MASK, True
            else:
                base_label, locked = sanitize_thinking_base(ev.label), False
            prev_anim = (
                self._pill.anim_ms
                if (self._pill is not None and self._pill.mode is PillMode.THINKING and self._pill.locked == locked)
                else 0.0
            )
            self._pill = _PillState(PillMode.THINKING, base_label, locked, prev_anim, THINKING_HOLD_MS + IDLE_FADE_MS)

    def force_hide(self) -> None:
        self.phase = LifecyclePhase.INACTIVE
        self._master_alpha = 0.0
        self._ripples.clear()
        self._pill = None
        self._squash_elapsed_ms = None
        self._hold_ms = IDLE_HOLD_MS
        self._idle_ms = IDLE_HOLD_MS + IDLE_FADE_MS

    def step(self, dt_ms: float) -> None:
        if self.phase is LifecyclePhase.INACTIVE or not self.enabled:
            return
        dt = max(0.0, float(dt_ms))
        self.cursor.step(dt / 1000.0)

        if self._squash_elapsed_ms is not None:
            self._squash_elapsed_ms += dt
            if self._squash_elapsed_ms >= CLICK_SQUASH_MS:
                self._squash_elapsed_ms = None

        for r in self._ripples:
            r.elapsed_ms += dt
        self._ripples = [r for r in self._ripples if r.elapsed_ms < RIPPLE_DURATION_MS]

        if self._pill is not None:
            self._pill.anim_ms += dt
            self._pill.ttl_ms -= dt
            if self._pill.ttl_ms <= 0.0:
                self._pill = None

        self._idle_ms += dt
        hold = self._hold_ms
        if self._idle_ms < hold:
            self.phase = LifecyclePhase.ACTIVE
            self._master_alpha = 1.0
        elif self._idle_ms < hold + IDLE_FADE_MS:
            self.phase = LifecyclePhase.FADING
            u = (self._idle_ms - hold) / IDLE_FADE_MS
            self._master_alpha = max(0.0, min(1.0, 1.0 - u))
        else:
            self.force_hide()

    def needs_tick(self) -> bool:
        return self.enabled and self.phase is not LifecyclePhase.INACTIVE

    def master_alpha(self) -> float:
        return self._master_alpha

    def is_thinking(self) -> bool:
        return self._pill is not None and self._pill.mode is PillMode.THINKING

    def thinking_breath_alpha(self) -> float:
        if self._pill is not None and self._pill.mode is PillMode.THINKING and not self._pill.locked:
            return thinking_breath_alpha_at(self._pill.anim_ms)
        return 1.0

    def cursor_scale(self) -> float:
        if self._squash_elapsed_ms is None:
            return 1.0
        u = max(0.0, min(1.0, self._squash_elapsed_ms / CLICK_SQUASH_MS))
        ease = 1.0 - (1.0 - u) * (1.0 - u)
        return CLICK_SQUASH_MIN + (1.0 - CLICK_SQUASH_MIN) * ease

    def motion_blur(self) -> list[GhostSample]:
        return self.cursor.motion_blur_samples(MOTION_BLUR_SAMPLES)

    def active_ripples(self) -> list[DualRippleSample]:
        out: list[DualRippleSample] = []
        for r in self._ripples:
            u = max(0.0, min(1.0, r.elapsed_ms / RIPPLE_DURATION_MS))
            ease_out = 1.0 - ((1.0 - u) ** 3)
            outer = RingVisual(
                radius=6.0 + 22.0 * ease_out,
                alpha=max(0.0, min(1.0, 0.85 * ((1.0 - u) ** 1.4))),
                stroke_width=2.0,
            )
            inner: RingVisual | None = None
            if r.elapsed_ms >= RIPPLE_INNER_DELAY_MS:
                u_in = max(
                    0.0,
                    min(1.0, (r.elapsed_ms - RIPPLE_INNER_DELAY_MS) / (RIPPLE_DURATION_MS - RIPPLE_INNER_DELAY_MS)),
                )
                ease_in = 1.0 - ((1.0 - u_in) ** 3)
                inner = RingVisual(
                    radius=3.5 + 14.5 * ease_in,
                    alpha=max(0.0, min(1.0, 0.65 * ((1.0 - u_in) ** 1.4))),
                    stroke_width=1.5,
                )
            out.append(DualRippleSample(x=r.x, y=r.y, outer=outer, inner=inner))
        return out

    def active_pill(self) -> PillVisual | None:
        if self._pill is None:
            return None
        p = self._pill
        if p.locked:
            return PillVisual(mode=p.mode, text=REDACTED_MASK, locked=True)
        if p.mode is PillMode.TYPING:
            dots = (int(p.anim_ms) // TYPING_DOT_STEP_MS) % 3 + 1
            text = f"{p.base_label}{'.' * dots}"
        elif p.mode is PillMode.THINKING:
            dots = (int(p.anim_ms) // THINKING_DOT_STEP_MS) % 3 + 1
            text = f"{p.base_label}{'.' * dots}"
        else:
            text = p.base_label
        return PillVisual(mode=p.mode, text=text, locked=False)

    def active_pill_for_slot(self, ordinal: int) -> PillVisual | None:
        pill = self.active_pill()
        if pill is None:
            return None
        return PillVisual(
            mode=pill.mode,
            text=format_slot_pill_text(ordinal, pill),
            locked=pill.locked,
        )


@dataclass
class PureSlot:
    actor_id: str
    ordinal: int
    core: OverlayCore
    last_used_seq: int


class OverlaySlotPool:
    """Multi-pointer slot pool (1..=16, default 4) matching Duktio core.rs."""

    def __init__(self, max_slots: int = DEFAULT_OVERLAY_SLOTS) -> None:
        self._enabled: bool = True
        self._active_max_slots: int = clamp_max_slots(max_slots)
        self._seq: int = 0
        self._slots: list[PureSlot | None] = [None] * HARD_MAX_SLOTS

    @property
    def active_max_slots(self) -> int:
        return self._active_max_slots

    @property
    def enabled(self) -> bool:
        return self._enabled

    def active_slots(self) -> list[PureSlot]:
        return [s for s in self._slots[: self._active_max_slots] if s is not None and s.core.needs_tick()]

    def all_slots(self) -> list[PureSlot]:
        return [s for s in self._slots[: self._active_max_slots] if s is not None]

    def any_needs_tick(self) -> bool:
        return self._enabled and any(s is not None and s.core.needs_tick() for s in self._slots[: self._active_max_slots])

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        for slot in self._slots:
            if slot is not None:
                slot.core.set_enabled(self._enabled)

    def set_max_slots(self, max_slots: int) -> list[int]:
        clamped = clamp_max_slots(max_slots)
        self._active_max_slots = clamped
        dropped: list[int] = []
        for idx in range(clamped, HARD_MAX_SLOTS):
            old = self._slots[idx]
            if old is not None:
                old.core.force_hide()
                self._slots[idx] = None
                dropped.append(idx)
        return dropped

    def force_hide_all(self) -> None:
        for slot in self._slots:
            if slot is not None:
                slot.core.force_hide()

    def step(self, dt_ms: float) -> None:
        if not self._enabled:
            return
        for slot in self._slots[: self._active_max_slots]:
            if slot is not None:
                slot.core.step(dt_ms)

    def apply(self, ev: OverlayEvent) -> int | None:
        if ev.max_slots is not None:
            self.set_max_slots(ev.max_slots)
        if ev.enabled is not None:
            self.set_enabled(ev.enabled)
            if not ev.enabled:
                return None
        if ev.kind is OverlayKind.HIDE:
            if ev.actor_id is None:
                self.force_hide_all()
            else:
                for slot in self._slots[: self._active_max_slots]:
                    if slot is not None and slot.actor_id == ev.actor_id:
                        slot.core.force_hide()
                        break
            return None
        if not self._enabled:
            return None

        actor_id = ev.effective_actor_id()
        idx, evicted = self._select_slot_index(actor_id)
        self._seq += 1
        existing = self._slots[idx]
        if existing is not None:
            if evicted:
                existing.core = OverlayCore()
                existing.core.set_enabled(self._enabled)
                existing.actor_id = actor_id
            existing.last_used_seq = self._seq
            slot = existing
        else:
            core = OverlayCore()
            core.set_enabled(self._enabled)
            slot = PureSlot(actor_id=actor_id, ordinal=idx + 1, core=core, last_used_seq=self._seq)
            self._slots[idx] = slot
        slot.core.apply(ev)
        return idx

    def _select_slot_index(self, actor_id: str) -> tuple[int, bool]:
        cap = self._active_max_slots
        for i in range(cap):
            slot = self._slots[i]
            if slot is not None and slot.actor_id == actor_id:
                return (i, False)
        if actor_id == DEFAULT_ACTOR_ID:
            return (0, self._slots[0] is not None)
        order = list(range(1, cap)) + [0]
        for i in order:
            if self._slots[i] is None:
                return (i, False)
        for target_phase in (LifecyclePhase.INACTIVE, LifecyclePhase.FADING, LifecyclePhase.ACTIVE):
            best: tuple[tuple[int, bool], int] | None = None
            for i in order:
                slot = self._slots[i]
                if slot is not None and slot.core.phase is target_phase:
                    key = (slot.last_used_seq, i == 0)
                    if best is None or key < best[0]:
                        best = (key, i)
            if best is not None:
                return (best[1], True)
        return (0, self._slots[0] is not None)
