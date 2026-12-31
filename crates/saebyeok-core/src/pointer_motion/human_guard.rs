// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure, clock-injected `HumanPointerGuard` yield detector and `15 s` co-use `Instant` switcher.

use saebyeok_contract::SolaceMotionProfile;

pub const DEFAULT_MID_ACTION_THRESHOLD_PX: i32 = 12;
pub const DEFAULT_BETWEEN_ACTION_THRESHOLD_PX: i32 = 20;
pub const DEFAULT_RAPID_SEQUENCE_WINDOW_MS: u64 = 3_000;
pub const DEFAULT_YIELD_COOLDOWN_MS: u64 = 2_500;
pub const DEFAULT_CO_USE_FAST_WINDOW_MS: u64 = 15_000;

/// Result of human-pointer preemption check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YieldDecision {
    pub yielded: bool,
    pub retry_after_ms: u64,
    pub reason: Option<&'static str>,
}

/// Pure, clock-injected human-pointer yield detector and co-use `Instant` switcher.
#[derive(Debug, Clone)]
pub struct HumanPointerGuard {
    mid_action_threshold_px: i32,
    between_action_threshold_px: i32,
    rapid_sequence_window_ms: u64,
    yield_cooldown_ms: u64,
    co_use_fast_window_ms: u64,
    yield_until_ms: u64,
    last_human_active_at_ms: u64,
    last_ai_obs: Option<(i32, i32)>,
    last_ended_pos: Option<(i32, i32)>,
    last_action_ended_at_ms: u64,
}

impl Default for HumanPointerGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl HumanPointerGuard {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mid_action_threshold_px: DEFAULT_MID_ACTION_THRESHOLD_PX,
            between_action_threshold_px: DEFAULT_BETWEEN_ACTION_THRESHOLD_PX,
            rapid_sequence_window_ms: DEFAULT_RAPID_SEQUENCE_WINDOW_MS,
            yield_cooldown_ms: DEFAULT_YIELD_COOLDOWN_MS,
            co_use_fast_window_ms: DEFAULT_CO_USE_FAST_WINDOW_MS,
            yield_until_ms: 0,
            last_human_active_at_ms: 0,
            last_ai_obs: None,
            last_ended_pos: None,
            last_action_ended_at_ms: 0,
        }
    }

    #[must_use]
    pub fn with_config(
        mid_action_threshold_px: i32,
        between_action_threshold_px: i32,
        rapid_sequence_window_ms: u64,
        yield_cooldown_ms: u64,
        co_use_fast_window_ms: u64,
    ) -> Self {
        Self {
            mid_action_threshold_px: mid_action_threshold_px.max(1),
            between_action_threshold_px: between_action_threshold_px.max(1),
            rapid_sequence_window_ms,
            yield_cooldown_ms: yield_cooldown_ms.max(100),
            co_use_fast_window_ms,
            yield_until_ms: 0,
            last_human_active_at_ms: 0,
            last_ai_obs: None,
            last_ended_pos: None,
            last_action_ended_at_ms: 0,
        }
    }

    pub fn record_external_human_input(&mut self, now_ms: u64) {
        self.last_human_active_at_ms = self.last_human_active_at_ms.max(now_ms);
        self.yield_until_ms = self
            .yield_until_ms
            .max(now_ms.saturating_add(self.yield_cooldown_ms));
        self.last_ai_obs = None;
        self.last_ended_pos = None;
    }

    #[must_use]
    pub const fn remaining_cooldown_ms(&self, now_ms: u64) -> u64 {
        self.yield_until_ms.saturating_sub(now_ms)
    }

    pub fn check_before_action(
        &mut self,
        now_ms: u64,
        cur_pos: Option<(i32, i32)>,
        external_human_input_at_ms: u64,
    ) -> YieldDecision {
        if external_human_input_at_ms > 0
            && now_ms >= external_human_input_at_ms
            && (now_ms - external_human_input_at_ms) < self.yield_cooldown_ms
        {
            self.last_human_active_at_ms =
                self.last_human_active_at_ms.max(external_human_input_at_ms);
            self.yield_until_ms = self
                .yield_until_ms
                .max(external_human_input_at_ms.saturating_add(self.yield_cooldown_ms));
        }
        if now_ms < self.yield_until_ms {
            return YieldDecision {
                yielded: true,
                retry_after_ms: self.yield_until_ms - now_ms,
                reason: Some("cooldown"),
            };
        }
        if let (Some((cur_x, cur_y)), Some((end_x, end_y))) = (cur_pos, self.last_ended_pos) {
            if now_ms >= self.last_action_ended_at_ms
                && (now_ms - self.last_action_ended_at_ms) <= self.rapid_sequence_window_ms
            {
                let dx = i64::from(cur_x) - i64::from(end_x);
                let dy = i64::from(cur_y) - i64::from(end_y);
                let thresh = i64::from(self.between_action_threshold_px);
                if dx * dx + dy * dy >= thresh * thresh {
                    self.last_human_active_at_ms = now_ms;
                    self.yield_until_ms = now_ms.saturating_add(self.yield_cooldown_ms);
                    self.last_ended_pos = None;
                    self.last_ai_obs = None;
                    return YieldDecision {
                        yielded: true,
                        retry_after_ms: self.yield_cooldown_ms,
                        reason: Some("moved_between_actions"),
                    };
                }
            }
        }
        self.last_ai_obs = None;
        YieldDecision {
            yielded: false,
            retry_after_ms: 0,
            reason: None,
        }
    }

    pub fn record_ai_move_observed(&mut self, obs_pos: Option<(i32, i32)>) {
        self.last_ai_obs = obs_pos;
    }

    pub fn check_mid_action_yield(
        &mut self,
        now_ms: u64,
        cur_pos: Option<(i32, i32)>,
        external_human_input_at_ms: u64,
    ) -> YieldDecision {
        if external_human_input_at_ms > 0
            && now_ms >= external_human_input_at_ms
            && (now_ms - external_human_input_at_ms) < self.yield_cooldown_ms
        {
            self.last_human_active_at_ms =
                self.last_human_active_at_ms.max(external_human_input_at_ms);
            self.yield_until_ms = self
                .yield_until_ms
                .max(external_human_input_at_ms.saturating_add(self.yield_cooldown_ms));
            self.last_ai_obs = None;
            self.last_ended_pos = None;
            return YieldDecision {
                yielded: true,
                retry_after_ms: self.yield_until_ms - now_ms,
                reason: Some("external_human_input"),
            };
        }
        if now_ms < self.yield_until_ms {
            return YieldDecision {
                yielded: true,
                retry_after_ms: self.yield_until_ms - now_ms,
                reason: Some("cooldown"),
            };
        }
        if let (Some((cur_x, cur_y)), Some((obs_x, obs_y))) = (cur_pos, self.last_ai_obs) {
            let dx = i64::from(cur_x) - i64::from(obs_x);
            let dy = i64::from(cur_y) - i64::from(obs_y);
            let thresh = i64::from(self.mid_action_threshold_px);
            if dx * dx + dy * dy >= thresh * thresh {
                self.last_human_active_at_ms = now_ms;
                self.yield_until_ms = now_ms.saturating_add(self.yield_cooldown_ms);
                self.last_ai_obs = None;
                self.last_ended_pos = None;
                return YieldDecision {
                    yielded: true,
                    retry_after_ms: self.yield_cooldown_ms,
                    reason: Some("moved_during_action"),
                };
            }
        }
        YieldDecision {
            yielded: false,
            retry_after_ms: 0,
            reason: None,
        }
    }

    pub fn on_action_finished(
        &mut self,
        now_ms: u64,
        end_pos: Option<(i32, i32)>,
        yielded_by_human: bool,
    ) {
        self.last_ai_obs = None;
        if !yielded_by_human {
            if let Some(pos) = end_pos {
                self.last_ended_pos = Some(pos);
                self.last_action_ended_at_ms = now_ms;
                return;
            }
        }
        self.last_ended_pos = None;
    }

    #[must_use]
    pub const fn effective_profile(
        &self,
        now_ms: u64,
        configured: SolaceMotionProfile,
    ) -> SolaceMotionProfile {
        if matches!(configured, SolaceMotionProfile::Instant) {
            return SolaceMotionProfile::Instant;
        }
        if self.last_human_active_at_ms > 0
            && now_ms >= self.last_human_active_at_ms
            && (now_ms - self.last_human_active_at_ms) <= self.co_use_fast_window_ms
        {
            return SolaceMotionProfile::Instant;
        }
        configured
    }

    pub fn reset(&mut self) {
        self.yield_until_ms = 0;
        self.last_human_active_at_ms = 0;
        self.last_ai_obs = None;
        self.last_ended_pos = None;
        self.last_action_ended_at_ms = 0;
    }
}
