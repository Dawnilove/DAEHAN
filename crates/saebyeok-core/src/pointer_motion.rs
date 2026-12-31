// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! 1:1 deterministic, zero-I/O pure-Rust `PointerMotionPacer`, `HumanPointerGuard`, and
//! `SpringCursor` / `OverlayCore` / `OverlaySlotPool` (`S-01`/`S-02`; `#![forbid(unsafe_code)]`).

mod human_guard;
mod overlay_core;
mod pacer;
mod slot_pool;

pub use human_guard::{
    HumanPointerGuard, YieldDecision, DEFAULT_BETWEEN_ACTION_THRESHOLD_PX,
    DEFAULT_CO_USE_FAST_WINDOW_MS, DEFAULT_MID_ACTION_THRESHOLD_PX,
    DEFAULT_RAPID_SEQUENCE_WINDOW_MS, DEFAULT_YIELD_COOLDOWN_MS,
};
pub use overlay_core::{
    clamp_max_slots, clip_sprite_to_window, enqueue_overlay_event, format_slot_pill_text,
    parse_max_slots, parse_overlay_actor_id, sanitize_badge, thinking_breath_alpha_at,
    ClippedPlacement, DualRippleSample, GhostSample, LifecyclePhase, OverlayCore, OverlayEvent,
    OverlayKind, PillMode, PillVisual, RingVisual, SpringCursor, CLICK_SQUASH_MIN, CLICK_SQUASH_MS,
    DEFAULT_ACTOR_ID, DEFAULT_OVERLAY_SLOTS, DEFAULT_SPRING_OMEGA, DEFAULT_THINKING_LABEL,
    HARD_MAX_SLOTS, IDLE_FADE_MS, IDLE_HOLD_MS, MAX_ACTOR_ID_LEN, MAX_BADGE_CHARS,
    MAX_QUEUED_EVENTS, MIN_OVERLAY_SLOTS, MOTION_BLUR_MAX_TRAIL_PX, MOTION_BLUR_SAMPLES,
    MOTION_BLUR_SHUTTER_SEC, MOTION_BLUR_SPEED_THRESHOLD, REDACTED_MASK, RIPPLE_DURATION_MS,
    RIPPLE_INNER_DELAY_MS, THINKING_BREATH_ALPHA_MAX, THINKING_BREATH_ALPHA_MIN,
    THINKING_BREATH_PERIOD_MS, THINKING_DOT_STEP_MS, THINKING_HOLD_MS, TYPING_DOT_STEP_MS,
};
pub use pacer::{
    clamp01, cubic_ease_out, interpolate_duration, interpolate_steps, smoothstep,
    MotionProfileTimings, PacerStatus, PointerMotionPacer, SKIP_GLIDE_DISTANCE,
};
pub use slot_pool::{select_slot_index, OverlaySlotPool, PureSlot, SlotChoice, SlotMeta};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_mini::parse_json;
    use saebyeok_contract::SolaceMotionProfile;
    use std::collections::VecDeque;

    #[test]
    fn profile_timing_tables_and_curves() {
        let nat = MotionProfileTimings::for_profile(SolaceMotionProfile::Natural);
        assert_eq!(
            (nat.glide_min_ms, nat.glide_max_ms, nat.glide_min_steps, nat.glide_max_steps),
            (100, 260, 6, 16)
        );
        assert!((clamp01(f64::NAN) - 0.5).abs() < 1e-12);
        assert!((cubic_ease_out(0.5) - 0.875).abs() < 1e-12);
        assert!((smoothstep(0.5) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn click_and_drag_guarantee_mouse_up_on_mid_hold_abort() {
        use core::cell::Cell;

        let mut pacer = PointerMotionPacer::new();
        pacer.set_last_position(0.1, 0.1);
        let mut up_count = 0usize;
        let abort_now = Cell::new(false);
        let st = pacer.click(
            SolaceMotionProfile::Natural,
            0.5,
            0.5,
            2,
            &mut |ms| {
                if ms == 40 {
                    abort_now.set(true);
                }
            },
            &mut |_, _| true,
            &mut |_| true,
            Some(&mut || {
                up_count += 1;
            }),
            &mut || abort_now.get(),
        );
        assert_eq!(st, PacerStatus::Aborted);
        assert_eq!(up_count, 1);
    }

    #[test]
    fn human_pointer_guard_mid_action_and_couse_instant() {
        let mut guard = HumanPointerGuard::new();
        guard.record_ai_move_observed(Some((100, 100)));
        let mid = guard.check_mid_action_yield(1_020, Some((112, 100)), 0);
        assert!(mid.yielded);
        assert_eq!(mid.reason, Some("moved_during_action"));
        assert_eq!(
            guard.effective_profile(5_000, SolaceMotionProfile::Natural),
            SolaceMotionProfile::Instant
        );
    }

    #[test]
    fn spring_cursor_nan_guard_and_critically_damped_convergence() {
        let mut c = SpringCursor::default();
        c.set_target(100.0, 200.0);
        // [P1-BUG-11]: NaN / Inf / negative dt_sec must NEVER poison cursor coordinates!
        c.step(f32::NAN);
        c.step(f32::INFINITY);
        c.step(-0.5);
        assert_eq!((c.x, c.y, c.vx, c.vy), (100.0, 200.0, 0.0, 0.0));

        c.set_target(900.0, 200.0);
        c.step(0.016);
        assert_eq!(c.motion_blur_samples(MOTION_BLUR_SAMPLES).len(), 5);
        for _ in 0..40 {
            c.step(0.010);
            assert!(c.x <= 900.001);
        }
        assert_eq!((c.x, c.y, c.vx, c.vy), (900.0, 200.0, 0.0, 0.0));
    }

    #[test]
    fn overlay_core_nan_guard_s01_s02_redaction_and_i64_clip_overflow_safety() {
        let raw_pw = parse_json(
            r#"{"kind":"key","coord":[120,120],"label":"SecretPw!","password":true}"#,
        )
        .unwrap();
        let ev_pw = OverlayEvent::from_json(&raw_pw).unwrap();
        assert!(ev_pw.label.is_none());

        let mut pool = OverlaySlotPool::default();
        let idx = pool.apply(ev_pw).unwrap();
        pool.step(f32::NAN); // NaN dt_ms must be ignored fail-closed
        let slot = pool.slot(idx).unwrap();
        let pill = slot.core.active_pill_for_slot(slot.ordinal).unwrap();
        assert_eq!(pill.text, REDACTED_MASK);

        // [P1-BUG-11]: Extreme coordinates near i32::MAX / i32::MIN must not panic on overflow!
        let extreme = clip_sprite_to_window(
            [i32::MAX - 4, 100],
            [64, 64],
            [-16, 0],
            Some([i32::MAX - 100, 0, 100, 200]),
        );
        // `ox = (i32::MAX - 4) - (-16)` overflows `i32` cleanly -> returns `None` instead of panicking!
        assert!(extreme.is_none());

        let valid_edge = clip_sprite_to_window(
            [i32::MAX - 10, 100],
            [64, 64],
            [10, 10],
            Some([i32::MAX - 100, 50, 100, 100]),
        )
        .unwrap();
        assert_eq!(valid_edge.local_clip[2], 20);

        let mut q = VecDeque::new();
        for x in 0..5 {
            enqueue_overlay_event(
                &mut q,
                OverlayEvent::from_cursor_event(Some("agent-1"), "move", Some([x, 10]), None, None, false)
                    .unwrap(),
                MAX_QUEUED_EVENTS,
            );
        }
        assert_eq!(q.len(), 1);
    }
}
