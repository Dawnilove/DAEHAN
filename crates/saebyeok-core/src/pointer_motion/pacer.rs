// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! 1:1 deterministic, zero-I/O pure-Rust `PointerMotionPacer` (`Natural` / `Fast` / `Instant`).

use saebyeok_contract::SolaceMotionProfile;

/// Normalized distance below which multi-step gliding is skipped in favor of a single 0 ms move.
pub const SKIP_GLIDE_DISTANCE: f64 = 0.005;

/// Final status returned by [`PointerMotionPacer`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacerStatus {
    Ok,
    Aborted,
    Failed,
}

/// Exact timing and step tables for [`SolaceMotionProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MotionProfileTimings {
    pub wire_id: &'static str,
    pub glide_min_ms: u64,
    pub glide_max_ms: u64,
    pub glide_min_steps: u32,
    pub glide_max_steps: u32,
    pub click_settle_ms: u64,
    pub click_hold_ms: u64,
    pub double_click_gap_ms: u64,
    pub drag_pre_glide_min_ms: u64,
    pub drag_pre_glide_max_ms: u64,
    pub drag_pre_glide_min_steps: u32,
    pub drag_pre_glide_max_steps: u32,
    pub drag_start_settle_ms: u64,
    pub drag_post_down_hold_ms: u64,
    pub drag_min_ms: u64,
    pub drag_max_ms: u64,
    pub drag_min_steps: u32,
    pub drag_max_steps: u32,
    pub drag_end_settle_ms: u64,
    pub inter_step_breath_ms: u64,
}

impl MotionProfileTimings {
    #[must_use]
    pub const fn for_profile(profile: SolaceMotionProfile) -> Self {
        match profile {
            SolaceMotionProfile::Natural => Self {
                wire_id: "natural",
                glide_min_ms: 100,
                glide_max_ms: 260,
                glide_min_steps: 6,
                glide_max_steps: 16,
                click_settle_ms: 35,
                click_hold_ms: 40,
                double_click_gap_ms: 75,
                drag_pre_glide_min_ms: 90,
                drag_pre_glide_max_ms: 220,
                drag_pre_glide_min_steps: 6,
                drag_pre_glide_max_steps: 14,
                drag_start_settle_ms: 40,
                drag_post_down_hold_ms: 45,
                drag_min_ms: 180,
                drag_max_ms: 450,
                drag_min_steps: 12,
                drag_max_steps: 30,
                drag_end_settle_ms: 40,
                inter_step_breath_ms: 50,
            },
            SolaceMotionProfile::Fast => Self {
                wire_id: "fast",
                glide_min_ms: 50,
                glide_max_ms: 130,
                glide_min_steps: 4,
                glide_max_steps: 8,
                click_settle_ms: 20,
                click_hold_ms: 25,
                double_click_gap_ms: 45,
                drag_pre_glide_min_ms: 50,
                drag_pre_glide_max_ms: 120,
                drag_pre_glide_min_steps: 4,
                drag_pre_glide_max_steps: 8,
                drag_start_settle_ms: 20,
                drag_post_down_hold_ms: 25,
                drag_min_ms: 100,
                drag_max_ms: 220,
                drag_min_steps: 8,
                drag_max_steps: 16,
                drag_end_settle_ms: 20,
                inter_step_breath_ms: 20,
            },
            SolaceMotionProfile::Instant => Self {
                wire_id: "instant",
                glide_min_ms: 0,
                glide_max_ms: 0,
                glide_min_steps: 1,
                glide_max_steps: 1,
                click_settle_ms: 0,
                click_hold_ms: 0,
                double_click_gap_ms: 0,
                drag_pre_glide_min_ms: 0,
                drag_pre_glide_max_ms: 0,
                drag_pre_glide_min_steps: 1,
                drag_pre_glide_max_steps: 1,
                drag_start_settle_ms: 0,
                drag_post_down_hold_ms: 0,
                drag_min_ms: 0,
                drag_max_ms: 0,
                drag_min_steps: 1,
                drag_max_steps: 1,
                drag_end_settle_ms: 0,
                inter_step_breath_ms: 0,
            },
        }
    }
}

/// Clamp `v` into `[0.0, 1.0]`; non-finite inputs map to `0.5`.
#[must_use]
pub fn clamp01(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.5;
    }
    v.clamp(0.0, 1.0)
}

/// Cubic ease-out curve `1 - (1 - t)^3` used for pointer glides.
#[must_use]
pub fn cubic_ease_out(t: f64) -> f64 {
    let c = clamp01(t);
    let inv = 1.0 - c;
    1.0 - (inv * inv * inv)
}

/// Smoothstep curve `3t^2 - 2t^3` used for drag interpolation.
#[must_use]
pub fn smoothstep(t: f64) -> f64 {
    let c = clamp01(t);
    c * c * (3.0 - 2.0 * c)
}

#[must_use]
pub fn interpolate_steps(min_steps: u32, max_steps: u32, dist_frac: f64) -> u32 {
    let f = clamp01(dist_frac);
    let lo = min_steps.max(1);
    let hi = max_steps.max(lo);
    lo + ((hi - lo) as f64 * f).round() as u32
}

#[must_use]
pub fn interpolate_duration(min_ms: u64, max_ms: u64, dist_frac: f64) -> u64 {
    let f = clamp01(dist_frac);
    let hi = max_ms.max(min_ms);
    min_ms + ((hi - min_ms) as f64 * f).round() as u64
}

struct MouseReleaseGuard<'a, U: FnMut()> {
    pressed: bool,
    on_up: Option<&'a mut U>,
}

impl<'a, U: FnMut()> MouseReleaseGuard<'a, U> {
    fn new(on_up: Option<&'a mut U>) -> Self {
        Self {
            pressed: false,
            on_up,
        }
    }

    fn mark_pressed(&mut self) {
        self.pressed = true;
    }
}

impl<U: FnMut()> Drop for MouseReleaseGuard<'_, U> {
    fn drop(&mut self) {
        if self.pressed {
            if let Some(cb) = self.on_up.as_mut() {
                cb();
            }
        }
    }
}

/// Deterministic normalized-coordinate pointer motion pacer (`Natural` / `Fast` / `Instant`).
#[derive(Debug, Clone, Default)]
pub struct PointerMotionPacer {
    last_norm: Option<(f64, f64)>,
}

impl PointerMotionPacer {
    #[must_use]
    pub const fn new() -> Self {
        Self { last_norm: None }
    }

    #[must_use]
    pub const fn has_last_position(&self) -> bool {
        self.last_norm.is_some()
    }

    #[must_use]
    pub const fn last_norm_position(&self) -> Option<(f64, f64)> {
        self.last_norm
    }

    pub fn set_last_position(&mut self, nx: f64, ny: f64) {
        self.last_norm = Some((clamp01(nx), clamp01(ny)));
    }

    pub fn reset_position(&mut self) {
        self.last_norm = None;
    }

    pub fn glide_to<S, M, A>(
        &mut self,
        profile: SolaceMotionProfile,
        target_x: f64,
        target_y: f64,
        sleeper: &mut S,
        move_sink: &mut M,
        abort_check: &mut A,
    ) -> PacerStatus
    where
        S: FnMut(u64),
        M: FnMut(f64, f64) -> bool,
        A: FnMut() -> bool,
    {
        let t = MotionProfileTimings::for_profile(profile);
        self.glide_with_timing(
            profile,
            target_x,
            target_y,
            t.glide_min_ms,
            t.glide_max_ms,
            t.glide_min_steps,
            t.glide_max_steps,
            sleeper,
            move_sink,
            abort_check,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn click<S, M, D, U, A>(
        &mut self,
        profile: SolaceMotionProfile,
        target_x: f64,
        target_y: f64,
        tap_count: u8,
        sleeper: &mut S,
        move_sink: &mut M,
        on_tap_down: &mut D,
        mut on_mouse_up: Option<&mut U>,
        abort_check: &mut A,
    ) -> PacerStatus
    where
        S: FnMut(u64),
        M: FnMut(f64, f64) -> bool,
        D: FnMut(u8) -> bool,
        U: FnMut(),
        A: FnMut() -> bool,
    {
        let t = MotionProfileTimings::for_profile(profile);
        let taps = tap_count.clamp(1, 3);

        let glide_status = self.glide_to(profile, target_x, target_y, sleeper, move_sink, abort_check);
        if glide_status != PacerStatus::Ok {
            return glide_status;
        }
        if t.click_settle_ms > 0 && !sleep_checked(t.click_settle_ms, sleeper, abort_check) {
            return PacerStatus::Aborted;
        }

        for tap in 0..taps {
            if tap > 0
                && t.double_click_gap_ms > 0
                && !sleep_checked(t.double_click_gap_ms, sleeper, abort_check)
            {
                return PacerStatus::Aborted;
            }
            if abort_check() {
                return PacerStatus::Aborted;
            }
            let has_up = on_mouse_up.is_some();
            let mut guard = MouseReleaseGuard::new(on_mouse_up.as_deref_mut());
            if !on_tap_down(tap) {
                return if abort_check() {
                    PacerStatus::Aborted
                } else {
                    PacerStatus::Failed
                };
            }
            guard.mark_pressed();
            if has_up && t.click_hold_ms > 0 && !sleep_checked(t.click_hold_ms, sleeper, abort_check) {
                return PacerStatus::Aborted;
            }
            drop(guard);
        }
        PacerStatus::Ok
    }

    #[allow(clippy::too_many_arguments)]
    pub fn drag<S, M, D, U, A>(
        &mut self,
        profile: SolaceMotionProfile,
        start_x: f64,
        start_y: f64,
        end_x: f64,
        end_y: f64,
        sleeper: &mut S,
        move_sink: &mut M,
        on_mouse_down: &mut D,
        on_mouse_up: Option<&mut U>,
        abort_check: &mut A,
    ) -> PacerStatus
    where
        S: FnMut(u64),
        M: FnMut(f64, f64) -> bool,
        D: FnMut() -> bool,
        U: FnMut(),
        A: FnMut() -> bool,
    {
        let t = MotionProfileTimings::for_profile(profile);
        let sx = clamp01(start_x);
        let sy = clamp01(start_y);
        let ex = clamp01(end_x);
        let ey = clamp01(end_y);

        let pre_glide = self.glide_with_timing(
            profile,
            sx,
            sy,
            t.drag_pre_glide_min_ms,
            t.drag_pre_glide_max_ms,
            t.drag_pre_glide_min_steps,
            t.drag_pre_glide_max_steps,
            sleeper,
            move_sink,
            abort_check,
        );
        if pre_glide != PacerStatus::Ok {
            return pre_glide;
        }
        if t.drag_start_settle_ms > 0
            && !sleep_checked(t.drag_start_settle_ms, sleeper, abort_check)
        {
            return PacerStatus::Aborted;
        }
        if abort_check() {
            return PacerStatus::Aborted;
        }

        let mut guard = MouseReleaseGuard::new(on_mouse_up);
        if !on_mouse_down() {
            return if abort_check() {
                PacerStatus::Aborted
            } else {
                PacerStatus::Failed
            };
        }
        guard.mark_pressed();

        if t.drag_post_down_hold_ms > 0
            && !sleep_checked(t.drag_post_down_hold_ms, sleeper, abort_check)
        {
            return PacerStatus::Aborted;
        }

        if profile == SolaceMotionProfile::Instant {
            if abort_check() {
                return PacerStatus::Aborted;
            }
            if !move_sink(ex, ey) {
                return if abort_check() {
                    PacerStatus::Aborted
                } else {
                    PacerStatus::Failed
                };
            }
            self.set_last_position(ex, ey);
            if abort_check() {
                return PacerStatus::Aborted;
            }
        } else {
            let dist = (ex - sx).hypot(ey - sy);
            let frac = dist.min(1.0);
            let steps = interpolate_steps(t.drag_min_steps, t.drag_max_steps, frac);
            let total_ms = interpolate_duration(t.drag_min_ms, t.drag_max_ms, frac);
            let step_ms = if steps > 0 {
                ((total_ms as f64) / (steps as f64)).round().max(1.0) as u64
            } else {
                0
            };

            for i in 1..=steps {
                if abort_check() {
                    return PacerStatus::Aborted;
                }
                let u = f64::from(i) / f64::from(steps);
                let eased = smoothstep(u);
                let cx = if i == steps {
                    ex
                } else {
                    clamp01(sx + (ex - sx) * eased)
                };
                let cy = if i == steps {
                    ey
                } else {
                    clamp01(sy + (ey - sy) * eased)
                };
                if !move_sink(cx, cy) {
                    return if abort_check() {
                        PacerStatus::Aborted
                    } else {
                        PacerStatus::Failed
                    };
                }
                self.set_last_position(cx, cy);
                if abort_check() {
                    return PacerStatus::Aborted;
                }
                if i < steps && step_ms > 0 && !sleep_checked(step_ms, sleeper, abort_check) {
                    return PacerStatus::Aborted;
                }
            }
        }

        if t.drag_end_settle_ms > 0 && !sleep_checked(t.drag_end_settle_ms, sleeper, abort_check) {
            return PacerStatus::Aborted;
        }
        drop(guard);
        PacerStatus::Ok
    }

    #[allow(clippy::too_many_arguments)]
    fn glide_with_timing<S, M, A>(
        &mut self,
        profile: SolaceMotionProfile,
        target_x: f64,
        target_y: f64,
        min_ms: u64,
        max_ms: u64,
        min_steps: u32,
        max_steps: u32,
        sleeper: &mut S,
        move_sink: &mut M,
        abort_check: &mut A,
    ) -> PacerStatus
    where
        S: FnMut(u64),
        M: FnMut(f64, f64) -> bool,
        A: FnMut() -> bool,
    {
        let tx = clamp01(target_x);
        let ty = clamp01(target_y);
        if abort_check() {
            return PacerStatus::Aborted;
        }

        let prev = self.last_norm;
        let dist = prev.map_or(0.0, |(sx, sy)| (tx - sx).hypot(ty - sy));
        if profile == SolaceMotionProfile::Instant
            || prev.is_none()
            || dist < SKIP_GLIDE_DISTANCE
            || max_steps <= 1
        {
            if !move_sink(tx, ty) {
                return if abort_check() {
                    PacerStatus::Aborted
                } else {
                    PacerStatus::Failed
                };
            }
            self.set_last_position(tx, ty);
            return if abort_check() {
                PacerStatus::Aborted
            } else {
                PacerStatus::Ok
            };
        }

        let (sx, sy) = prev.unwrap_or((tx, ty));
        let frac = dist.min(1.0);
        let steps = interpolate_steps(min_steps, max_steps, frac);
        let total_ms = interpolate_duration(min_ms, max_ms, frac);
        let step_ms = if steps > 0 {
            ((total_ms as f64) / (steps as f64)).round().max(1.0) as u64
        } else {
            0
        };

        for i in 1..=steps {
            if abort_check() {
                return PacerStatus::Aborted;
            }
            let u = f64::from(i) / f64::from(steps);
            let eased = cubic_ease_out(u);
            let cx = if i == steps {
                tx
            } else {
                clamp01(sx + (tx - sx) * eased)
            };
            let cy = if i == steps {
                ty
            } else {
                clamp01(sy + (ty - sy) * eased)
            };
            if !move_sink(cx, cy) {
                return if abort_check() {
                    PacerStatus::Aborted
                } else {
                    PacerStatus::Failed
                };
            }
            self.set_last_position(cx, cy);
            if abort_check() {
                return PacerStatus::Aborted;
            }
            if i < steps && step_ms > 0 && !sleep_checked(step_ms, sleeper, abort_check) {
                return PacerStatus::Aborted;
            }
        }
        PacerStatus::Ok
    }
}

fn sleep_checked<S, A>(ms: u64, sleeper: &mut S, abort_check: &mut A) -> bool
where
    S: FnMut(u64),
    A: FnMut() -> bool,
{
    if abort_check() {
        return false;
    }
    if ms > 0 {
        sleeper(ms);
    }
    !abort_check()
}
