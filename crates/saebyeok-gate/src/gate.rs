// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Top-level Ring-3 privileged transaction & security gate (`SaebyeokGate`, `#![forbid(unsafe_code)]`):
//! - Monotonic `daemon_taint` latch + bounded `MAX_GATE_SESSIONS = 1024` table (`GATE-02`)
//! - Mandatory `Tier3ExternalSensitive` operator approval even on `Clean` sessions (`G4`)
//! - Emergency `ReleaseAll` pass-through (`GATE-18`) and RAII `release_all` on helper errors (`I10`)
//! - Session-ownership-enforced `< 240 ms` atomic process + `recover_one` WAL rollback (`I4`)

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;
use std::process::Child;
use std::time::Instant;

use saebyeok_contract::{FailureEpisodeRecord, MotorSurfaceMode};
use saebyeok_core::evaluate_metacognitive_rollback;

use crate::cfg::{ActionPacket, DirectExecOutput, SafeExecSpec};
use crate::channel::{
    AgentChannel, ApprovalGate, ApprovalToken, ApproveChannel, ChannelKind, PendingApproval,
};
use crate::crypto::{sha256, to_hex};
use crate::error::GateError;
use crate::journal::{CommitReceipt, RecoveryReport, TxJournal};
use crate::motor::{
    ActionOutcomeTelemetry, ActuatorHelperBridge, EvdevInputEvent, MetacognitiveRollbackReport,
    MotorExecReceipt, MotorSpinalController, PreemptEventReceipt, VirtualProcessRegistry,
    ATOMIC_ROLLBACK_SLA_MS,
};
use crate::storage::{DiskQuotaSnapshot, QuotaPolicy, SnapshotEntryKind};
use crate::taint::{ActionTier, GateSessionState, TaintSource, TaintTag};

/// Maximum tracked session records; evicting oldest entries never launders taint because
/// `daemon_taint` monotonically latches any `Tainted` transition (`GATE-02`).
pub const MAX_GATE_SESSIONS: usize = 1024;

/// Outcome of a validated gate decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateOutcome {
    TelemetryAllowed {
        summary: String,
    },
    ScratchWritten {
        rel_path: String,
        bytes_written: usize,
    },
    TxCommitted(CommitReceipt),
    ExecCompleted(DirectExecOutput),
    DbusDispatched {
        unit: String,
    },
    AtSpiReturnedTainted {
        app_id: String,
        session_taint: TaintTag,
    },
    ExternalSendAuthorized {
        endpoint: String,
    },
    GuiMotorExecuted(MotorExecReceipt),
}

/// Top-level Ring-3 privileged transaction & security gate (`saebyeok-gated`).
pub struct SaebyeokGate {
    agent_channel: AgentChannel,
    approval_gate: ApprovalGate,
    sessions: HashMap<String, GateSessionState>,
    session_order: VecDeque<String>,
    daemon_taint: TaintTag,
    journal: TxJournal,
    motor: MotorSpinalController,
    actuator_helper: Option<ActuatorHelperBridge>,
    motor_faulted: bool,
    virtual_procs: VirtualProcessRegistry,
    escalate_tainted_virt_wayland: bool,
}

impl SaebyeokGate {
    pub fn new(
        sandbox_root: impl AsRef<Path>,
        state_root: impl AsRef<Path>,
        daemon_hmac_key: [u8; 32],
        policy: QuotaPolicy,
    ) -> Result<Self, GateError> {
        Self::with_agent_channel(
            sandbox_root,
            state_root,
            daemon_hmac_key,
            policy,
            AgentChannel::default_production(),
        )
    }

    pub fn with_agent_channel(
        sandbox_root: impl AsRef<Path>,
        state_root: impl AsRef<Path>,
        daemon_hmac_key: [u8; 32],
        policy: QuotaPolicy,
        agent_channel: AgentChannel,
    ) -> Result<Self, GateError> {
        let journal = TxJournal::open(sandbox_root, state_root, policy)?;
        Ok(Self {
            agent_channel,
            approval_gate: ApprovalGate::new(daemon_hmac_key),
            sessions: HashMap::new(),
            session_order: VecDeque::new(),
            daemon_taint: TaintTag::Clean,
            journal,
            motor: MotorSpinalController::new(),
            actuator_helper: None,
            motor_faulted: false,
            virtual_procs: VirtualProcessRegistry::new(),
            escalate_tainted_virt_wayland: false,
        })
    }

    #[must_use]
    pub fn agent_channel(&self) -> &AgentChannel {
        &self.agent_channel
    }

    #[must_use]
    pub fn daemon_taint(&self) -> TaintTag {
        self.daemon_taint
    }

    #[must_use]
    pub fn journal(&self) -> &TxJournal {
        &self.journal
    }

    pub fn journal_mut(&mut self) -> &mut TxJournal {
        &mut self.journal
    }

    #[must_use]
    pub fn motor(&self) -> &MotorSpinalController {
        &self.motor
    }

    pub fn motor_mut(&mut self) -> &mut MotorSpinalController {
        &mut self.motor
    }

    pub fn attach_actuator_helper(&mut self, helper: ActuatorHelperBridge) {
        self.actuator_helper = Some(helper);
        self.motor_faulted = false;
    }

    #[must_use]
    pub fn actuator_helper(&self) -> Option<&ActuatorHelperBridge> {
        self.actuator_helper.as_ref()
    }

    pub fn actuator_helper_mut(&mut self) -> Option<&mut ActuatorHelperBridge> {
        self.actuator_helper.as_mut()
    }

    #[must_use]
    pub fn is_motor_faulted(&self) -> bool {
        self.motor_faulted
    }

    #[must_use]
    pub fn list_pending_challenges(&self) -> Vec<PendingApproval> {
        self.approval_gate.list_pending()
    }

    #[must_use]
    pub fn virtual_procs(&self) -> &VirtualProcessRegistry {
        &self.virtual_procs
    }

    pub fn virtual_procs_mut(&mut self) -> &mut VirtualProcessRegistry {
        &mut self.virtual_procs
    }

    pub fn set_escalate_tainted_virt_wayland(&mut self, escalate: bool) {
        self.escalate_tainted_virt_wayland = escalate;
    }

    pub fn set_quota_telemetry(&mut self, quota: DiskQuotaSnapshot) {
        self.journal.set_quota_telemetry(quota);
    }

    pub fn hold_virtual_key(&mut self, keycode: u16) -> Result<(), GateError> {
        self.motor.hold_virtual_key(keycode)
    }

    /// Processes an incoming `evdev` event outside the LLM inference loop (`0xDAE4` self-filter + `< 10 ms` yield).
    /// If physical preemption occurs while a helper is attached and `RELEASE_ALL` fails, forcefully
    /// terminates the helper and latches `motor_faulted = true`.
    pub fn on_evdev_event(
        &mut self,
        surface_mode: MotorSurfaceMode,
        event: EvdevInputEvent,
        holdoff_cooldown_ms: u64,
    ) -> PreemptEventReceipt {
        let rec = self
            .motor
            .on_evdev_event(surface_mode, event, holdoff_cooldown_ms);
        let _ = self.virtual_procs.reap_exited();
        if rec.preempted {
            if let Some(helper) = self.actuator_helper.as_mut() {
                if !helper.emergency_release_or_kill() {
                    self.motor_faulted = true;
                }
            }
        }
        rec
    }

    pub fn register_virtual_child(&mut self, tx_id: impl Into<String>, child: Child) {
        self.virtual_procs.register_child(tx_id, child);
    }

    pub fn register_simulated_virtual_pid(&mut self, tx_id: impl Into<String>, pid: u32) {
        self.virtual_procs.register_simulated_pid(tx_id, pid);
    }

    fn ensure_session_mut(
        &mut self,
        session_id: &str,
        now_mono_ms: u64,
    ) -> &mut GateSessionState {
        if !self.sessions.contains_key(session_id) {
            while self.sessions.len() >= MAX_GATE_SESSIONS {
                if let Some(oldest) = self.session_order.pop_front() {
                    if let Some(evicted) = self.sessions.remove(&oldest) {
                        self.daemon_taint = self.daemon_taint.join(evicted.taint());
                    }
                } else {
                    break;
                }
            }
            let sid = session_id.to_owned();
            let initial_taint = self.daemon_taint;
            self.session_order.push_back(sid.clone());
            self.sessions.insert(
                sid.clone(),
                GateSessionState::new_with_taint(sid, now_mono_ms, initial_taint),
            );
        }
        self.sessions
            .get_mut(session_id)
            .expect("session inserted above")
    }

    pub fn open_session(&mut self, session_id: impl Into<String>, now_mono_ms: u64) {
        let sid = session_id.into();
        let _ = self.ensure_session_mut(&sid, now_mono_ms);
    }

    #[must_use]
    pub fn session_taint(&self, session_id: &str) -> Option<TaintTag> {
        self.sessions
            .get(session_id)
            .map(|s| s.taint().join(self.daemon_taint))
    }

    /// Monotonically marks BOTH the session and `daemon_taint` as `Tainted` (`GATE-02`).
    pub fn record_untrusted_read(
        &mut self,
        session_id: &str,
        source: TaintSource,
        now_mono_ms: u64,
    ) {
        self.daemon_taint = self.daemon_taint.join(TaintTag::Tainted);
        let sess = self.ensure_session_mut(session_id, now_mono_ms);
        sess.record_untrusted_read(source);
    }

    /// Issues a single-use HMAC challenge for a Tier 2/3 action (rejects with `QuotaExceeded`
    /// when `256` active challenges are already pending).
    pub fn request_approval_challenge(
        &mut self,
        session_id: &str,
        packet: &ActionPacket,
        now_mono_ms: u64,
        ttl_ms: u64,
    ) -> Result<PendingApproval, GateError> {
        packet.validate_syntax()?;
        let action_sha = packet.action_sha256();
        self.approval_gate
            .issue_challenge(session_id, action_sha, now_mono_ms, ttl_ms)
    }

    /// Evaluates and executes an `ActionPacket`.
    pub fn submit_action(
        &mut self,
        session_id: &str,
        channel: ChannelKind,
        packet: &ActionPacket,
        approval: Option<&ApprovalToken>,
        now_mono_ms: u64,
    ) -> Result<GateOutcome, GateError> {
        packet.validate_syntax()?;

        if approval.is_some() && channel != ChannelKind::ApproveSock {
            return Err(GateError::PermissionDenied(
                "approval token smuggled on agent.sock rejected (EPERM)".into(),
            ));
        }

        #[cfg(not(feature = "desktop-motor"))]
        if matches!(packet, ActionPacket::GuiMotorAct { .. }) {
            return Err(GateError::FeatureDisabled("desktop-motor"));
        }

        let daemon_taint = self.daemon_taint;
        let sess = self.ensure_session_mut(session_id, now_mono_ms);
        let effective_taint = sess.taint().join(daemon_taint);

        let tier = packet.tier();
        // GATE-18: Emergency ReleaseAll-only GUI motor packets always pass through so virtual
        // stuck keys can always be cleared immediately without waiting on operator approval.
        let is_emergency_release_only = matches!(
            packet,
            ActionPacket::GuiMotorAct { spec } if spec.is_emergency_release_only()
        );
        let policy_escalates_virt = self.escalate_tainted_virt_wayland
            && effective_taint.is_tainted()
            && matches!(
                packet,
                ActionPacket::GuiMotorAct { spec }
                    if spec.surface_mode == MotorSurfaceMode::VirtWayland
            );
        let base_requires_approval = match tier {
            ActionTier::Tier0ReadTelemetry | ActionTier::Tier1ScratchWrite => false,
            ActionTier::Tier2SystemMutate => effective_taint.is_tainted(),
            ActionTier::Tier3ExternalSensitive => true,
        };
        let needs_approval =
            !is_emergency_release_only && (base_requires_approval || policy_escalates_virt);

        if needs_approval {
            let tok = approval.ok_or_else(|| {
                GateError::PermissionDenied(format!(
                    "session '{session_id}' (taint={effective_taint:?}) cannot execute {tier:?} without approve.sock HMAC token"
                ))
            })?;
            let action_sha = packet.action_sha256();
            self.approval_gate.verify_and_consume(
                channel,
                tok,
                session_id,
                action_sha,
                now_mono_ms,
            )?;
        }

        match packet {
            ActionPacket::ReadTelemetry { kind } => Ok(GateOutcome::TelemetryAllowed {
                summary: format!("telemetry:{kind:?}:ok"),
            }),
            ActionPacket::ScratchWrite { rel_path, contents } => {
                let confined = self
                    .journal
                    .sandbox()
                    .confine_relative(&format!("scratch/{rel_path}"), true)?;
                crate::storage::AtomicCowDirDriver::atomic_write_file(
                    &confined,
                    contents,
                    Some(0o600),
                    false,
                )?;
                Ok(GateOutcome::ScratchWritten {
                    rel_path: rel_path.clone(),
                    bytes_written: contents.len(),
                })
            }
            ActionPacket::MutateFiles { ops } => {
                let _ = self.virtual_procs.reap_exited();
                let receipt = self.journal.execute_transaction_for_session(
                    Some(session_id),
                    ops,
                    now_mono_ms,
                )?;
                Ok(GateOutcome::TxCommitted(receipt))
            }
            ActionPacket::ExecDirectSpec { spec } => {
                let out = self.execute_safe_spec(spec)?;
                Ok(GateOutcome::ExecCompleted(out))
            }
            ActionPacket::DbusCall { unit, .. } => {
                Ok(GateOutcome::DbusDispatched { unit: unit.clone() })
            }
            ActionPacket::AtSpiQuery { app_id, .. } => {
                self.daemon_taint = self.daemon_taint.join(TaintTag::Tainted);
                if let Some(s) = self.sessions.get_mut(session_id) {
                    s.record_untrusted_read(TaintSource::AtSpiQuery);
                }
                Ok(GateOutcome::AtSpiReturnedTainted {
                    app_id: app_id.clone(),
                    session_taint: TaintTag::Tainted,
                })
            }
            ActionPacket::ExternalSend { endpoint, .. } => Ok(GateOutcome::ExternalSendAuthorized {
                endpoint: endpoint.clone(),
            }),
            ActionPacket::GuiMotorAct { spec } => {
                #[cfg(not(feature = "desktop-motor"))]
                {
                    let _ = spec;
                    Err(GateError::FeatureDisabled("desktop-motor"))
                }
                #[cfg(feature = "desktop-motor")]
                {
                    if self.motor_faulted && !spec.is_emergency_release_only() {
                        return Err(GateError::ExecError(
                            "motor actuator helper is latched in faulted state after failed release_all"
                                .into(),
                        ));
                    }
                    let mut receipt = self.motor.execute_gui_motor(spec, now_mono_ms)?;
                    if let Some(helper) = self.actuator_helper.as_mut() {
                        receipt.simulated = false;
                        receipt.ops_simulated = 0;
                        if receipt.preempted {
                            match helper.release_all() {
                                Ok(rel) => {
                                    receipt.ops_executed = 0;
                                    receipt.stuck_keys = rel.stuck_keys as usize;
                                }
                                Err(err) => {
                                    helper.force_kill_child();
                                    self.motor_faulted = true;
                                    return Err(err);
                                }
                            }
                        } else {
                            let mut executed = 0usize;
                            for op in &spec.ops {
                                match helper.actuate(spec.surface_mode, op) {
                                    Ok(reply) => {
                                        receipt.stuck_keys = reply.stuck_keys as usize;
                                        receipt.preempt_total_us =
                                            receipt.preempt_total_us.max(reply.latency_us);
                                        if reply.preempted {
                                            if !helper.emergency_release_or_kill() {
                                                self.motor_faulted = true;
                                            }
                                            self.motor.clear_pressed_keys();
                                            receipt.preempted = true;
                                            receipt.release_all_emitted = true;
                                            receipt.ops_executed = executed;
                                            receipt.stuck_keys = 0;
                                            return Ok(GateOutcome::GuiMotorExecuted(receipt));
                                        }
                                        executed += 1;
                                    }
                                    Err(err) => {
                                        // I10: Guaranteed cleanup — clear virtual keys and issue
                                        // emergency RELEASE_ALL (or kill helper) on ANY batch error!
                                        self.motor.clear_pressed_keys();
                                        if !helper.emergency_release_or_kill() {
                                            self.motor_faulted = true;
                                        }
                                        return Err(err);
                                    }
                                }
                            }
                            receipt.ops_executed = executed;
                        }
                    }
                    Ok(GateOutcome::GuiMotorExecuted(receipt))
                }
            }
        }
    }

    /// Channel-aware transaction rollback enforcing session ownership on `AgentSock`
    /// while permitting operator overrides on `ApproveSock` (`GATE-04` / `I4`).
    pub fn evaluate_and_rollback_for_channel(
        &mut self,
        channel: ChannelKind,
        telemetry: &ActionOutcomeTelemetry,
    ) -> Result<MetacognitiveRollbackReport, GateError> {
        if channel != ChannelKind::ApproveSock {
            let owner = self.journal.tx_owner_session(&telemetry.tx_id);
            let authorized = match owner {
                Some(ref owner_sess) => !telemetry.session_id.is_empty() && owner_sess == &telemetry.session_id,
                None => false,
            };
            if !authorized {
                return Err(GateError::PermissionDenied(format!(
                    "agent.sock session '{}' is not authorized to roll back tx '{}' (owner mismatch or operator-only tx)",
                    telemetry.session_id, telemetry.tx_id
                )));
            }
        }
        self.evaluate_and_rollback_unchecked(telemetry)
    }

    /// Evaluates post-action telemetry via [`evaluate_metacognitive_rollback`], enforcing
    /// recorded session ownership whenever an owner was bound to `telemetry.tx_id`.
    pub fn evaluate_and_rollback_action(
        &mut self,
        telemetry: &ActionOutcomeTelemetry,
    ) -> Result<MetacognitiveRollbackReport, GateError> {
        if let Some(owner_sess) = self.journal.tx_owner_session(&telemetry.tx_id) {
            if telemetry.session_id != owner_sess {
                return Err(GateError::PermissionDenied(format!(
                    "session '{}' cannot roll back tx '{}' owned by session '{owner_sess}'",
                    telemetry.session_id, telemetry.tx_id
                )));
            }
        }
        self.evaluate_and_rollback_unchecked(telemetry)
    }

    fn evaluate_and_rollback_unchecked(
        &mut self,
        telemetry: &ActionOutcomeTelemetry,
    ) -> Result<MetacognitiveRollbackReport, GateError> {
        let decision = evaluate_metacognitive_rollback(
            telemetry.exit_code,
            telemetry.visual_prediction_err,
            telemetry.tau_vis_err,
            telemetry.logit_norm_entropy,
            telemetry.hippocampus_grounded_sim,
            telemetry.estimated_wal_restore_ms,
        );

        if !decision.trigger_rollback {
            return Ok(MetacognitiveRollbackReport {
                decision,
                rolled_back: false,
                terminated_processes: 0,
                restored_existed: 0,
                unlinked_created: 0,
                preimage_sha256_verified: 0,
                orphan_tombstones: 0,
                rollback_elapsed_ms: 0.0,
                within_240ms_sla: decision.within_240ms_sla,
                failure_episode: None,
            });
        }

        let t0 = Instant::now();
        let reap = self.virtual_procs.terminate_and_reap_tx(&telemetry.tx_id);

        let (expected_entries, restored_existed, unlinked_created) = if let Some(entries) = self
            .journal
            .find_committed_entries(&telemetry.tx_id, &telemetry.snapshot_id)
        {
            let restore = self
                .journal
                .undo_committed(&telemetry.tx_id, &telemetry.snapshot_id)?;
            (entries, restore.restored_existed, restore.unlinked_created)
        } else if let Some(entries) = self.journal.find_open_entries_on_disk(&telemetry.tx_id) {
            let rec = self.journal.recover_one(&telemetry.tx_id)?;
            (entries, rec.restored_existed, rec.unlinked_created)
        } else {
            return Err(GateError::JournalError(format!(
                "atomic rollback failed: no committed or open tx matching (tx_id='{}', snapshot_id='{}')",
                telemetry.tx_id, telemetry.snapshot_id
            )));
        };

        let mut preimage_sha256_verified = 0usize;
        let mut orphan_tombstones = 0usize;
        for entry in &expected_entries {
            let confined = self
                .journal
                .sandbox()
                .confine_relative(&entry.rel_path, true)?;
            match &entry.kind {
                SnapshotEntryKind::Existed { pre_sha256, .. } => {
                    let live_bytes = fs::read(&confined)?;
                    let live_sha = sha256(&live_bytes);
                    if live_sha != *pre_sha256 {
                        return Err(GateError::JournalError(format!(
                            "post-rollback pre-image SHA-256 mismatch for '{}': expected {}, got {}",
                            entry.rel_path,
                            to_hex(pre_sha256),
                            to_hex(&live_sha)
                        )));
                    }
                    preimage_sha256_verified += 1;
                }
                SnapshotEntryKind::AbsentCreated => {
                    if confined.exists() {
                        orphan_tombstones += 1;
                    }
                }
            }
        }

        if orphan_tombstones > 0 {
            return Err(GateError::JournalError(format!(
                "post-rollback verification detected {orphan_tombstones} orphan AbsentCreated tombstone(s)"
            )));
        }

        let rollback_elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let within_240ms_sla =
            rollback_elapsed_ms < ATOMIC_ROLLBACK_SLA_MS && decision.within_240ms_sla;

        let failure_episode = if decision.emit_sleep_episode {
            let target_layer_idx = telemetry.model_num_layers.checked_sub(1).ok_or_else(|| {
                GateError::InvalidCfg(
                    "model_num_layers must be >= 1 for FailureEpisodeRecord".into(),
                )
            })?;
            let elapsed_u32 = rollback_elapsed_ms
                .round()
                .clamp(0.0, f64::from(u32::MAX)) as u32;
            let rec = FailureEpisodeRecord::new(
                &telemetry.tx_id,
                &telemetry.session_id,
                target_layer_idx,
                telemetry.model_num_layers,
                telemetry.cluster_tag,
                telemetry.exit_code,
                elapsed_u32,
                decision.sleep_priority_q16,
                telemetry.hidden_post_norm.clone(),
                telemetry.correction_dir.clone(),
            )
            .map_err(|e| GateError::JournalError(format!("FailureEpisodeRecord error: {e}")))?;
            if !rec.verify_crc32c() {
                return Err(GateError::JournalError(
                    "FailureEpisodeRecord CRC32C verification failed".into(),
                ));
            }
            Some(rec)
        } else {
            None
        };

        Ok(MetacognitiveRollbackReport {
            decision,
            rolled_back: true,
            terminated_processes: reap.total_terminated(),
            restored_existed,
            unlinked_created,
            preimage_sha256_verified,
            orphan_tombstones,
            rollback_elapsed_ms,
            within_240ms_sla,
            failure_episode,
        })
    }

    fn execute_safe_spec(&self, spec: &SafeExecSpec) -> Result<DirectExecOutput, GateError> {
        spec.execute_in_sandbox(self.journal.sandbox())
    }

    pub fn recover_after_daemon_crash(&mut self) -> Result<RecoveryReport, GateError> {
        self.journal.recover_on_startup()
    }

    #[must_use]
    pub fn new_operator_approve_channel(operator_hmac_key: [u8; 32]) -> ApproveChannel {
        ApproveChannel::default_production(operator_hmac_key)
    }
}
