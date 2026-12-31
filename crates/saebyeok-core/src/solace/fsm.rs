// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `SolaceSessionFsm` with fail-closed `EStop` latch (`[P1-BUG-10]`: requires explicit
//! `acknowledge_estop()` before planning or actuation can resume), single-use HMAC approval,
//! `HumanPointerGuard`, and `OverlaySlotPool`.

use saebyeok_contract::{
    ct_eq, parse_hex_16, parse_hex_32, to_hex_lower, BoundedGuiOp, PendingApproval,
    SolaceActionPlan, SolaceApproveRequest, SolaceApproveResponse, SolaceCancelResponse,
    SolaceMode, SolaceMotionProfile, SolaceOverlayOp, SolaceRiskTier, SolaceSessionState,
    SOLACE_APPROVAL_TTL_MS,
};

use crate::pointer_motion::{HumanPointerGuard, OverlayEvent, OverlaySlotPool};

use super::geometry_sanitize::{SolaceApprovalError, SolaceValidationError};

/// Result of submitting a compiled [`SolaceActionPlan`] into [`SolaceSessionFsm`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SolaceFsmPlanOutcome {
    pub state: SolaceSessionState,
    pub wire_plan: SolaceActionPlan,
    pub approval_nonce_hex: Option<String>,
    pub approval_session_id: Option<String>,
    pub action_digest_hex: Option<String>,
    pub approval_expires_unix_ms: Option<u64>,
}

/// Pure finite state machine governing a `SAEBYEOK Solace` session (`0` OS I/O).
#[derive(Debug, Clone)]
pub struct SolaceSessionFsm {
    state: SolaceSessionState,
    estop_latched: bool,
    mode: SolaceMode,
    motion_profile: SolaceMotionProfile,
    pointer_guard: HumanPointerGuard,
    overlay_pool: OverlaySlotPool,
    pending_approval: Option<PendingApproval>,
    armed_plan: Option<SolaceActionPlan>,
}

impl Default for SolaceSessionFsm {
    fn default() -> Self {
        Self::new()
    }
}

impl SolaceSessionFsm {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: SolaceSessionState::Idle,
            estop_latched: false,
            mode: SolaceMode::GuideOnly,
            motion_profile: SolaceMotionProfile::Natural,
            pointer_guard: HumanPointerGuard::new(),
            overlay_pool: OverlaySlotPool::default(),
            pending_approval: None,
            armed_plan: None,
        }
    }

    #[must_use]
    pub const fn state(&self) -> SolaceSessionState {
        self.state
    }

    /// True while an emergency stop (`cancel("estop", ...)`) is latched awaiting [`Self::acknowledge_estop`].
    #[must_use]
    pub const fn is_estop_latched(&self) -> bool {
        self.estop_latched
    }

    /// Explicit operator acknowledgement releasing an active `EStop` latch back to `Idle`.
    pub fn acknowledge_estop(&mut self) {
        self.pending_approval = None;
        self.armed_plan = None;
        self.overlay_pool.force_hide_all();
        self.estop_latched = false;
        self.state = SolaceSessionState::Idle;
    }

    #[must_use]
    pub const fn mode(&self) -> SolaceMode {
        self.mode
    }

    #[must_use]
    pub const fn motion_profile(&self) -> SolaceMotionProfile {
        self.motion_profile
    }

    #[must_use]
    pub fn has_pending_approval(&self) -> bool {
        !self.estop_latched && self.pending_approval.as_ref().is_some_and(|p| !p.consumed)
    }

    #[must_use]
    pub const fn effective_motion_profile(&self, now_ms: u64) -> SolaceMotionProfile {
        self.pointer_guard
            .effective_profile(now_ms, self.motion_profile)
    }

    #[must_use]
    pub const fn human_yield_remaining_ms(&self, now_ms: u64) -> u64 {
        self.pointer_guard.remaining_cooldown_ms(now_ms)
    }

    pub fn pointer_guard_mut(&mut self) -> &mut HumanPointerGuard {
        &mut self.pointer_guard
    }

    pub fn overlay_pool(&self) -> &OverlaySlotPool {
        &self.overlay_pool
    }

    pub fn overlay_pool_mut(&mut self) -> &mut OverlaySlotPool {
        &mut self.overlay_pool
    }

    pub fn apply_cursor_event(
        &mut self,
        actor_id: Option<&str>,
        kind: &str,
        coord: Option<[i32; 2]>,
        bounds: Option<[i32; 4]>,
        label: Option<&str>,
        password: bool,
    ) -> Result<Option<usize>, SolaceValidationError> {
        if self.estop_latched {
            self.overlay_pool.force_hide_all();
            return Ok(None);
        }
        let ev = OverlayEvent::from_cursor_event(actor_id, kind, coord, bounds, label, password)
            .map_err(SolaceValidationError::InvalidActorId)?;
        Ok(self.overlay_pool.apply(ev))
    }

    /// Mark the session as actively planning a turn (no-op while `EStop` is latched).
    pub fn begin_planning(&mut self, mode: SolaceMode, motion_profile: SolaceMotionProfile) {
        if self.estop_latched || self.state == SolaceSessionState::EStop {
            self.estop_latched = true;
            self.state = SolaceSessionState::EStop;
            return;
        }
        self.mode = mode;
        self.motion_profile = motion_profile;
        self.state = SolaceSessionState::Planning;
    }

    /// Submit a compiled plan into the FSM.
    pub fn submit_plan(
        &mut self,
        mut plan: SolaceActionPlan,
        now_unix_ms: u64,
        challenge_nonce: [u8; 16],
    ) -> SolaceFsmPlanOutcome {
        self.pending_approval = None;
        self.armed_plan = None;

        // [P1-BUG-10]: Fail-closed E-Stop latch — blocks all plans and forces 0 executable ops
        // until an explicit `acknowledge_estop()` call.
        if self.estop_latched || self.state == SolaceSessionState::EStop {
            self.estop_latched = true;
            self.state = SolaceSessionState::EStop;
            plan.risk_tier = SolaceRiskTier::Blocked;
            plan.requires_approval = false;
            plan.overlay_ops.clear();
            plan.bounded_gui_ops.clear();
            plan.desktop_exec_ops.clear();
            return SolaceFsmPlanOutcome {
                state: SolaceSessionState::EStop,
                wire_plan: plan,
                approval_nonce_hex: None,
                approval_session_id: None,
                action_digest_hex: None,
                approval_expires_unix_ms: None,
            };
        }

        self.mode = plan.mode;
        self.motion_profile = plan.motion_profile;

        if plan.risk_tier == SolaceRiskTier::Blocked {
            self.state = SolaceSessionState::Error;
            return SolaceFsmPlanOutcome {
                state: self.state,
                wire_plan: plan,
                approval_nonce_hex: None,
                approval_session_id: None,
                action_digest_hex: None,
                approval_expires_unix_ms: None,
            };
        }

        let has_ops = !plan.bounded_gui_ops.is_empty() || !plan.desktop_exec_ops.is_empty();
        if plan.mode == SolaceMode::GuideOnly || !has_ops {
            self.state = if plan.overlay_ops.is_empty() {
                SolaceSessionState::Idle
            } else {
                SolaceSessionState::Guiding
            };
            return SolaceFsmPlanOutcome {
                state: self.state,
                wire_plan: plan,
                approval_nonce_hex: None,
                approval_session_id: None,
                action_digest_hex: None,
                approval_expires_unix_ms: None,
            };
        }

        if plan.requires_approval {
            let expires_ms = now_unix_ms.saturating_add(SOLACE_APPROVAL_TTL_MS);
            let pending = PendingApproval {
                session_id: plan.session_id.clone(),
                challenge_nonce,
                action_sha256: plan.plan_sha256,
                expires_mono_ms: expires_ms,
                consumed: false,
            };
            let nonce_hex = to_hex_lower(&challenge_nonce);
            let digest_hex = plan.action_digest_hex();
            let sess = plan.session_id.clone();

            let mut wire_plan = plan.clone();
            wire_plan.bounded_gui_ops.clear();
            wire_plan.desktop_exec_ops.clear();

            self.pending_approval = Some(pending);
            self.armed_plan = Some(plan);
            self.state = SolaceSessionState::AwaitingApproval;

            return SolaceFsmPlanOutcome {
                state: self.state,
                wire_plan,
                approval_nonce_hex: Some(nonce_hex),
                approval_session_id: Some(sess),
                action_digest_hex: Some(digest_hex),
                approval_expires_unix_ms: Some(expires_ms),
            };
        }

        self.state = SolaceSessionState::Executing;
        SolaceFsmPlanOutcome {
            state: self.state,
            wire_plan: plan,
            approval_nonce_hex: None,
            approval_session_id: None,
            action_digest_hex: None,
            approval_expires_unix_ms: None,
        }
    }

    pub fn approve(
        &mut self,
        req: &SolaceApproveRequest,
        operator_hmac_key: &[u8],
        now_unix_ms: u64,
    ) -> Result<SolaceApproveResponse, SolaceApprovalError> {
        if self.estop_latched || self.state == SolaceSessionState::EStop {
            return Err(SolaceApprovalError::NoPendingApproval);
        }
        let Some(pending) = self.pending_approval.as_mut() else {
            return Err(SolaceApprovalError::NoPendingApproval);
        };
        if pending.consumed {
            return Err(SolaceApprovalError::AlreadyConsumed);
        }

        let nonce = parse_hex_16(&req.nonce_hex)
            .ok_or(SolaceApprovalError::MalformedHex("nonce_hex"))?;
        let digest = parse_hex_32(&req.action_digest_hex)
            .ok_or(SolaceApprovalError::MalformedHex("action_digest_hex"))?;
        let provided_hmac = parse_hex_32(&req.provided_hmac_hex)
            .ok_or(SolaceApprovalError::MalformedHex("provided_hmac_hex"))?;

        if pending.session_id != req.session_id || !ct_eq(&pending.challenge_nonce, &nonce) {
            return Err(SolaceApprovalError::SessionOrNonceMismatch);
        }
        if now_unix_ms > pending.expires_mono_ms {
            return Err(SolaceApprovalError::Expired);
        }
        if !pending.verify_and_consume(operator_hmac_key, &provided_hmac, now_unix_ms, &digest) {
            return Err(SolaceApprovalError::InvalidHmacOrDigest);
        }

        let Some(plan) = self.armed_plan.take() else {
            return Err(SolaceApprovalError::NoPendingApproval);
        };
        self.state = SolaceSessionState::Executing;
        Ok(SolaceApproveResponse {
            state: self.state,
            plan_id: plan.plan_id.clone(),
            action_digest_hex: plan.action_digest_hex(),
            bounded_gui_ops: plan.bounded_gui_ops,
            desktop_exec_ops: plan.desktop_exec_ops,
            overlay_ops: plan.overlay_ops,
        })
    }

    /// Immediate `< 1 ms` preemption / E-Stop / operator rejection.
    pub fn cancel(&mut self, reason: &str, now_ms: u64) -> SolaceCancelResponse {
        self.pending_approval = None;
        self.armed_plan = None;
        self.overlay_pool.force_hide_all();

        if self.estop_latched && reason != "estop_ack" {
            self.pointer_guard.record_external_human_input(now_ms);
            self.state = SolaceSessionState::EStop;
        } else {
            match reason {
                "estop" => {
                    self.pointer_guard.record_external_human_input(now_ms);
                    self.estop_latched = true;
                    self.state = SolaceSessionState::EStop;
                }
                "estop_ack" => {
                    self.estop_latched = false;
                    self.state = SolaceSessionState::Idle;
                }
                "operator_reject" => {
                    self.state = SolaceSessionState::Idle;
                }
                _ => {
                    self.pointer_guard.record_external_human_input(now_ms);
                    self.state = SolaceSessionState::Preempted;
                }
            }
        }

        SolaceCancelResponse {
            state: self.state,
            release_all: true,
            release_ops: vec![BoundedGuiOp::ReleaseAll],
            overlay_ops: vec![SolaceOverlayOp::ClearAll],
        }
    }

    /// Reset FSM cleanly to `Idle` after rollback completion (preserves `EStop` latch if active).
    pub fn rollback_reset(&mut self) {
        self.pending_approval = None;
        self.armed_plan = None;
        self.overlay_pool.force_hide_all();
        if !self.estop_latched {
            self.state = SolaceSessionState::Idle;
        }
    }
}
