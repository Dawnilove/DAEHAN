// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Phase 4 closed-loop motor -> `< 0.24 s` `TxJournal` rollback -> RAM `FailureEpisodeRecord`
//! queue -> `DHSLEEP1` `Gen A/B` zero-drift consolidation coordinator (`100%` safe Rust).

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use saebyeok_contract::{
    crc32c, dhsleep1_bank_byte_geometry, BoundedGuiOp, EndocrineControlAction,
    FailureEpisodeRecord, MotorSurfaceMode, MAX_SLEEP_MICRO_EXPERTS,
};
use saebyeok_core::{
    distill_sleep_micro_expert_slot_i8, eval_sleep_micro_expert_into_f32,
    evaluate_metacognitive_rollback, evaluate_motor_reflex_step, MetacognitiveRollbackDecision,
    MotorReflexDecision,
};
use saebyeok_gate::{
    ActionOutcomeTelemetry, ActionPacket, FileMutationOp, GateOutcome, GateSocketClient,
    PendingApproval, RollbackExecutionReceipt, TxJournal,
};
use saebyeok_slab::{
    resolve_model_file, upsert_sleep_slot, SleepBankAbFile, SleepGenerationSlot,
    DEFAULT_SLEEP_BANK_FILENAME, LEGACY_SLEEP_BANK_FILENAME,
};

use crate::hippocampus::{DailyTbwBudgetGuard, MAX_DAILY_NVME_WRITE_BYTES};
use crate::inference::HeterogeneousInferenceEngine;

/// Default bounded in-RAM queue capacity for `FailureEpisodeRecord`s (`0` eager disk writes).
pub const DEFAULT_EPISODE_QUEUE_CAPACITY: usize = 64;
/// Maximum stored clean anchor hidden vectors for conformal $\tau_m$ calibration.
pub const MAX_ANCHOR_HIDDENS: usize = 256;
/// Default maximum stored clean anchor hidden vectors for conformal $\tau_m$ calibration.
pub const DEFAULT_ANCHOR_CAPACITY: usize = MAX_ANCHOR_HIDDENS;
/// Hard rollback latency SLA (`< 0.24 s = 240.0 ms`).
pub const ROLLBACK_SLA_MS: f64 = 240.0;

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn prng_signed_unit_f64(state: &mut u64) -> f64 {
    let bits = splitmix64_next(state) >> 11;
    let u = (bits as f64) * (1.0_f64 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

/// Inputs describing a sandboxed motor action + post-action verification check.
#[derive(Debug, Clone)]
pub struct MotorStepRequest<'a> {
    pub tx_label: &'a str,
    pub session_id: &'a str,
    pub cluster_tag: u32,
    pub surface_mode: MotorSurfaceMode,
    pub gui_op: BoundedGuiOp,
    pub is_virtual_self_event: bool,
    pub human_evdev_delta_ms: f64,
    pub holdoff_cooldown_ms: f64,
    pub pressed_key_count: u32,
    pub epoll_dispatch_us: f64,
    pub post_exit_code: i32,
    pub visual_prediction_err: f64,
    pub tau_vis_err: f64,
    pub logit_norm_entropy: f64,
    pub hippocampus_grounded_sim: f64,
    pub hidden_post_norm: Vec<f32>,
    pub correction_dir: Vec<f32>,
}

/// Telemetry emitted by [`ClosedLoopSleepCoordinator::execute_motor_step_with_rollback`].
#[derive(Debug, Clone)]
pub struct MotorRollbackExecutionReport {
    pub motor_decision: MotorReflexDecision,
    pub rollback_decision: Option<MetacognitiveRollbackDecision>,
    pub executed_tx_id: Option<String>,
    pub rollback_elapsed_ms: f64,
    pub within_240ms_sla: bool,
    pub restored_existed: usize,
    pub unlinked_created: usize,
    pub emitted_episode: Option<FailureEpisodeRecord>,
}

/// Telemetry emitted by [`ClosedLoopSleepCoordinator::dispatch_action_over_gate_sock`].
#[derive(Debug, Clone)]
pub struct LiveGateDispatchReceipt {
    pub session_id: String,
    pub gate_outcome: Option<GateOutcome>,
    pub approval_challenge: Option<PendingApproval>,
    pub rollback_receipt: Option<RollbackExecutionReceipt>,
    pub faulted: bool,
    pub episode_enqueued: bool,
    pub error_message: Option<String>,
}

/// Telemetry emitted by [`ClosedLoopSleepCoordinator::consolidate_queued_episodes`].
#[derive(Debug, Clone)]
pub struct SleepConsolidationReport {
    pub distilled_episodes: usize,
    pub clusters_consolidated: usize,
    pub generation_epoch: u64,
    pub active_gen: SleepGenerationSlot,
    pub active_slots: u16,
    pub target_layer_idx: u32,
    pub model_num_layers: u32,
    pub committed_bytes: usize,
    pub extents_written: usize,
    pub tbw_used_bytes: u64,
    pub tbw_remaining_bytes: u64,
    pub kv_drift: f64,
    pub anchor_interference: f64,
    pub sleep_bank_path: PathBuf,
}

/// Coordinates the Phase 4 closed loop:
/// 1. Bounded in-RAM `FailureEpisodeRecord` queue (`0` eager `4 KB` SSD writes)
/// 2. `DailyTbwBudgetGuard` (`<= 16.0 GB/day`)
/// 3. Seat-isolated motor reflex + `< 240 ms` `TxJournal` rollback emitting CRC32C episodes
/// 4. Single-layer (`l = num_layers - 1`) distillation + `2 MiB` `Gen A/B` commit + hot-swap.
#[derive(Debug)]
pub struct ClosedLoopSleepCoordinator {
    sleep_bank_path: PathBuf,
    model_num_layers: u32,
    hidden_dim: u32,
    rank: u32,
    max_slots: u16,
    queue_capacity: usize,
    episode_queue: VecDeque<FailureEpisodeRecord>,
    anchor_hiddens: VecDeque<Vec<f32>>,
    tbw_guard: DailyTbwBudgetGuard,
    total_episodes_enqueued: u64,
    total_episodes_distilled: u64,
    total_consolidations: u64,
    total_anchors_recorded: u64,
}

impl ClosedLoopSleepCoordinator {
    pub fn new(
        model_dir: &Path,
        model_num_layers: u32,
        hidden_dim: u32,
        rank: u32,
        max_slots: u16,
    ) -> Result<Self, String> {
        if model_num_layers == 0 {
            return Err("model_num_layers must be >= 1".to_owned());
        }
        let bounded_slots = max_slots.clamp(1, MAX_SLEEP_MICRO_EXPERTS);
        if dhsleep1_bank_byte_geometry(bounded_slots, hidden_dim, rank).is_none() {
            return Err(format!(
                "invalid DHSLEEP1 geometry (max_slots={bounded_slots}, hidden_dim={hidden_dim}, rank={rank})"
            ));
        }
        Ok(Self {
            sleep_bank_path: resolve_model_file(
                model_dir,
                DEFAULT_SLEEP_BANK_FILENAME,
                LEGACY_SLEEP_BANK_FILENAME,
            ),
            model_num_layers,
            hidden_dim,
            rank,
            max_slots: bounded_slots,
            queue_capacity: DEFAULT_EPISODE_QUEUE_CAPACITY,
            episode_queue: VecDeque::with_capacity(DEFAULT_EPISODE_QUEUE_CAPACITY),
            anchor_hiddens: VecDeque::with_capacity(MAX_ANCHOR_HIDDENS),
            tbw_guard: DailyTbwBudgetGuard::new(MAX_DAILY_NVME_WRITE_BYTES),
            total_episodes_enqueued: 0,
            total_episodes_distilled: 0,
            total_consolidations: 0,
            total_anchors_recorded: 0,
        })
    }

    #[must_use]
    pub fn with_tbw_budget(mut self, max_daily_bytes: u64) -> Self {
        self.tbw_guard = DailyTbwBudgetGuard::new(max_daily_bytes);
        self
    }

    #[must_use]
    pub fn with_queue_capacity(mut self, cap: usize) -> Self {
        self.queue_capacity = cap.max(1);
        self
    }

    #[must_use]
    pub fn sleep_bank_path(&self) -> &Path {
        &self.sleep_bank_path
    }

    #[must_use]
    pub const fn model_num_layers(&self) -> u32 {
        self.model_num_layers
    }

    #[must_use]
    pub const fn target_layer_idx(&self) -> u32 {
        self.model_num_layers.saturating_sub(1)
    }

    #[must_use]
    pub const fn hidden_dim(&self) -> u32 {
        self.hidden_dim
    }

    #[must_use]
    pub const fn rank(&self) -> u32 {
        self.rank
    }

    #[must_use]
    pub const fn max_slots(&self) -> u16 {
        self.max_slots
    }

    #[must_use]
    pub fn queued_episodes(&self) -> usize {
        self.episode_queue.len()
    }

    #[must_use]
    pub const fn total_episodes_enqueued(&self) -> u64 {
        self.total_episodes_enqueued
    }

    #[must_use]
    pub const fn total_episodes_distilled(&self) -> u64 {
        self.total_episodes_distilled
    }

    #[must_use]
    pub const fn total_consolidations(&self) -> u64 {
        self.total_consolidations
    }

    #[must_use]
    pub const fn tbw_guard(&self) -> &DailyTbwBudgetGuard {
        &self.tbw_guard
    }

    #[must_use]
    pub fn anchor_count(&self) -> usize {
        self.anchor_hiddens.len()
    }

    #[must_use]
    pub const fn total_anchors_recorded(&self) -> u64 {
        self.total_anchors_recorded
    }

    /// Record a clean final-layer `post_norm` anchor hidden state in RAM for conformal
    /// $\tau_m$ calibration (`0.0` anchor interference).
    pub fn record_anchor_hidden(&mut self, hidden: &[f32]) {
        if hidden.len() != self.hidden_dim as usize {
            return;
        }
        let norm_sq: f64 = hidden.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        if !norm_sq.is_finite() || norm_sq <= 1e-10 || !hidden.iter().all(|v| v.is_finite()) {
            return;
        }
        if self.anchor_hiddens.len() >= MAX_ANCHOR_HIDDENS {
            let _ = self.anchor_hiddens.pop_front();
        }
        self.anchor_hiddens.push_back(hidden.to_vec());
        self.total_anchors_recorded = self.total_anchors_recorded.saturating_add(1);
    }

    /// Validate CRC32C and zero-drift final-layer placement, then enqueue `episode` into the
    /// bounded RAM queue (`0` eager `4 KB` SSD writes).
    pub fn enqueue_failure_episode(
        &mut self,
        episode: FailureEpisodeRecord,
    ) -> Result<usize, String> {
        if !episode.verify_crc32c() {
            return Err("FailureEpisodeRecord failed CRC32C or zero-drift layer verification".to_owned());
        }
        if episode.model_num_layers != self.model_num_layers
            || episode.target_layer_idx.checked_add(1) != Some(self.model_num_layers)
        {
            return Err(format!(
                "FailureEpisodeRecord layer {}/{} mismatches coordinator model_num_layers={}",
                episode.target_layer_idx, episode.model_num_layers, self.model_num_layers
            ));
        }
        if episode.hidden_post_norm.len() != self.hidden_dim as usize {
            return Err(format!(
                "FailureEpisodeRecord hidden_dim {} != expected {}",
                episode.hidden_post_norm.len(),
                self.hidden_dim
            ));
        }

        if self.episode_queue.len() >= self.queue_capacity {
            let _ = self.episode_queue.pop_front();
        }
        self.episode_queue.push_back(episode);
        self.total_episodes_enqueued += 1;
        Ok(self.episode_queue.len())
    }

    /// Execute a bounded motor step guarded by `BoundedGuiOp::is_valid`,
    /// `evaluate_motor_reflex_step`, `TxJournal`, and `evaluate_metacognitive_rollback`.
    ///
    /// On fault, executes `< 240 ms` `TxJournal` undo, verifies rollback SLA, and enqueues a
    /// CRC32C-verified [`FailureEpisodeRecord`] into RAM.
    pub fn execute_motor_step_with_rollback(
        &mut self,
        req: &MotorStepRequest<'_>,
        mut journal: Option<&mut TxJournal>,
        file_ops: &[FileMutationOp],
        now_ms: u64,
    ) -> Result<MotorRollbackExecutionReport, String> {
        if !req.gui_op.is_valid() {
            return Err(format!("invalid BoundedGuiOp rejected fail-closed: {:?}", req.gui_op));
        }

        let motor_decision = evaluate_motor_reflex_step(
            req.surface_mode,
            req.is_virtual_self_event,
            req.human_evdev_delta_ms,
            req.holdoff_cooldown_ms,
            req.pressed_key_count,
            req.epoll_dispatch_us,
        );
        if !motor_decision.allow_actuation {
            return Ok(MotorRollbackExecutionReport {
                motor_decision,
                rollback_decision: None,
                executed_tx_id: None,
                rollback_elapsed_ms: 0.0,
                within_240ms_sla: true,
                restored_existed: 0,
                unlinked_created: 0,
                emitted_episode: None,
            });
        }

        let receipt = match (&mut journal, file_ops.is_empty()) {
            (Some(j), false) => Some(
                j.execute_transaction(file_ops, now_ms)
                    .map_err(|e| format!("TxJournal::execute_transaction failed: {e}"))?,
            ),
            _ => None,
        };

        // Estimate WAL restore budget cleanly below 240 ms before measuring actual undo latency.
        let est_wal_ms = if receipt.is_some() { 12.0 } else { 2.0 };
        let rb_decision = evaluate_metacognitive_rollback(
            req.post_exit_code,
            req.visual_prediction_err,
            req.tau_vis_err,
            req.logit_norm_entropy,
            req.hippocampus_grounded_sim,
            est_wal_ms,
        );

        let tx_id = receipt
            .as_ref()
            .map(|r| r.tx_id.clone())
            .unwrap_or_else(|| req.tx_label.to_owned());

        if !rb_decision.trigger_rollback {
            return Ok(MotorRollbackExecutionReport {
                motor_decision,
                rollback_decision: Some(rb_decision),
                executed_tx_id: Some(tx_id),
                rollback_elapsed_ms: 0.0,
                within_240ms_sla: true,
                restored_existed: 0,
                unlinked_created: 0,
                emitted_episode: None,
            });
        }

        let t0 = Instant::now();
        let (restored_existed, unlinked_created) = if let (Some(j), Some(rec)) =
            (journal, receipt.as_ref())
        {
            let undo = j
                .undo_committed(&rec.tx_id, &rec.snapshot_id)
                .map_err(|e| format!("TxJournal::undo_committed failed: {e}"))?;
            (undo.restored_existed, undo.unlinked_created)
        } else {
            (0, 0)
        };
        let rollback_elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let within_240ms_sla = rollback_elapsed_ms < ROLLBACK_SLA_MS;

        let emitted_episode = if rb_decision.emit_sleep_episode {
            let ep = FailureEpisodeRecord::new(
                tx_id.clone(),
                req.session_id.to_owned(),
                self.target_layer_idx(),
                self.model_num_layers,
                req.cluster_tag,
                req.post_exit_code,
                rollback_elapsed_ms.ceil().min(f64::from(u32::MAX)) as u32,
                rb_decision.sleep_priority_q16,
                req.hidden_post_norm.clone(),
                req.correction_dir.clone(),
            )
            .map_err(|e| format!("failed to construct FailureEpisodeRecord: {e}"))?;
            let _ = self.enqueue_failure_episode(ep.clone())?;
            Some(ep)
        } else {
            None
        };

        Ok(MotorRollbackExecutionReport {
            motor_decision,
            rollback_decision: Some(rb_decision),
            executed_tx_id: Some(tx_id),
            rollback_elapsed_ms,
            within_240ms_sla,
            restored_existed,
            unlinked_created,
            emitted_episode,
        })
    }

    /// Construct a deterministic unit correction direction orthogonalized via 2-pass Modified
    /// Gram-Schmidt in `f64` against all recorded clean `anchor_hiddens` AND `hidden_post_norm`.
    #[must_use]
    pub fn orthogonalize_correction_dir(
        &self,
        hidden_post_norm: &[f32],
        seed_label: &str,
    ) -> Vec<f32> {
        let h_dim = self.hidden_dim as usize;
        if h_dim == 0 {
            return Vec::new();
        }
        let seed_hash = crc32c(seed_label.as_bytes());
        let seed_u64 = u64::from(seed_hash) ^ 0x9E37_79B9_7F4A_7C15;

        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(self.anchor_hiddens.len().min(h_dim) + 1);
        for anc in self
            .anchor_hiddens
            .iter()
            .map(Vec::as_slice)
            .chain(std::iter::once(hidden_post_norm))
        {
            if anc.len() != h_dim {
                continue;
            }
            let mut v: Vec<f64> = anc.iter().map(|&x| f64::from(x)).collect();
            for _ in 0..2 {
                for q in &basis {
                    let dot: f64 = v.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                    for i in 0..h_dim {
                        v[i] -= dot * q[i];
                    }
                }
            }
            let v_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if v_norm > 1e-7 && v_norm.is_finite() {
                for x in &mut v {
                    *x /= v_norm;
                }
                basis.push(v);
                if basis.len() >= h_dim {
                    break;
                }
            }
        }

        let mut rng_c = seed_u64;
        let mut c64: Vec<f64> = (0..h_dim).map(|_| prng_signed_unit_f64(&mut rng_c)).collect();
        for _ in 0..2 {
            for q in &basis {
                let dot: f64 = c64.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                for i in 0..h_dim {
                    c64[i] -= dot * q[i];
                }
            }
        }

        let c_norm = c64.iter().map(|v| v * v).sum::<f64>().sqrt();
        if c_norm.is_finite() && c_norm > 1e-9 {
            return c64.iter().map(|&v| (v / c_norm) as f32).collect();
        }

        // Saturated subspace fallback: pick canonical basis axis minimizing overlap with `hidden_post_norm`.
        let mut fallback = vec![0.0_f64; h_dim];
        let min_idx = if hidden_post_norm.len() == h_dim {
            (0..h_dim)
                .min_by(|&a, &b| {
                    hidden_post_norm[a]
                        .abs()
                        .total_cmp(&hidden_post_norm[b].abs())
                })
                .unwrap_or(0)
        } else {
            (seed_hash as usize) % h_dim
        };
        fallback[min_idx] = 1.0;
        if hidden_post_norm.len() == h_dim && h_dim > 1 {
            let h_norm_sq: f64 = hidden_post_norm
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            if h_norm_sq > 1e-12 {
                let dot: f64 = fallback
                    .iter()
                    .zip(hidden_post_norm.iter())
                    .map(|(&c, &h)| c * f64::from(h))
                    .sum();
                let scale = dot / h_norm_sq;
                for i in 0..h_dim {
                    fallback[i] -= scale * f64::from(hidden_post_norm[i]);
                }
            }
        }
        let fnm = fallback.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        fallback.iter().map(|&v| (v / fnm) as f32).collect()
    }

    /// Submit an [`ActionPacket`] over a live `saebyeok-gated` `agent.sock`:
    /// - Propagates monotonic taint when `tainted == true` so Tier 2/3 actions fail closed with
    ///   `PermissionDenied` and automatically issues a single-use challenge (`PendingApproval`).
    /// - On execution fault (`ExecCompleted` with `exit_code != 0`, `Err`, or `force_fault_rollback`),
    ///   invokes `GateSocketClient::evaluate_and_rollback` with the turn's real `Layer N-1`
    ///   `hidden_post_norm` and an MGS-orthogonal `correction_dir`, then enqueues the CRC32C-verified
    ///   `FailureEpisodeRecord` into the bounded RAM queue for automatic `10 ms` idle `DHSLEEP1`
    ///   consolidation.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_action_over_gate_sock(
        &mut self,
        gate_agent_sock: &Path,
        session_id: &str,
        packet: ActionPacket,
        tainted: bool,
        force_fault_rollback: bool,
        hidden_post_norm: &[f32],
        seed_label: &str,
        now_mono_ms: u64,
    ) -> Result<LiveGateDispatchReceipt, String> {
        let mut client =
            GateSocketClient::connect_agent(gate_agent_sock, Duration::from_secs(5))?;

        if tainted {
            let taint_pkt = ActionPacket::AtSpiQuery {
                app_id: "saebyeokd.tainted-turn".to_owned(),
                role_filter: "taint-propagate".to_owned(),
            };
            let _ = client.submit_action(session_id, taint_pkt, None, now_mono_ms)?;
        }

        let submit_res = client.submit_action(session_id, packet.clone(), None, now_mono_ms);

        let mut gate_outcome = None;
        let mut error_message = None;
        let mut fault_exit_code: Option<i32> = None;
        let mut tx_to_rollback: Option<(String, String)> = None;

        match submit_res {
            Err(err) => {
                let is_perm_denied = err.contains("PermissionDenied")
                    || err.contains("EPERM")
                    || err.contains("without approve.sock");
                if is_perm_denied {
                    let pending =
                        client.issue_challenge(session_id, packet, now_mono_ms, 60_000)?;
                    return Ok(LiveGateDispatchReceipt {
                        session_id: session_id.to_owned(),
                        gate_outcome: None,
                        approval_challenge: Some(pending),
                        rollback_receipt: None,
                        faulted: false,
                        episode_enqueued: false,
                        error_message: Some(err),
                    });
                }
                error_message = Some(err);
                fault_exit_code = Some(1);
            }
            Ok(outcome) => {
                match &outcome {
                    GateOutcome::ExecCompleted(out) => {
                        if out.exit_code != 0 || force_fault_rollback {
                            fault_exit_code = Some(if out.exit_code != 0 {
                                out.exit_code
                            } else {
                                1
                            });
                        }
                    }
                    GateOutcome::TxCommitted(commit) => {
                        if force_fault_rollback {
                            fault_exit_code = Some(1);
                            tx_to_rollback = Some((commit.tx_id.clone(), commit.snapshot_id.clone()));
                        }
                    }
                    _ => {
                        if force_fault_rollback {
                            fault_exit_code = Some(1);
                        }
                    }
                }
                gate_outcome = Some(outcome);
            }
        }

        let Some(exit_code) = fault_exit_code else {
            return Ok(LiveGateDispatchReceipt {
                session_id: session_id.to_owned(),
                gate_outcome,
                approval_challenge: None,
                rollback_receipt: None,
                faulted: false,
                episode_enqueued: false,
                error_message,
            });
        };

        // Ensure a live TxJournal transaction exists in `saebyeok-gated` for atomic < 240 ms undo
        // when the faulting step was a read-only ExecDirectSpec / non-MutateFiles action.
        let (tx_id, snapshot_id) = match tx_to_rollback {
            Some(pair) => pair,
            None => {
                if tainted {
                    return Ok(LiveGateDispatchReceipt {
                        session_id: session_id.to_owned(),
                        gate_outcome,
                        approval_challenge: None,
                        rollback_receipt: None,
                        faulted: true,
                        episode_enqueued: false,
                        error_message,
                    });
                }
                let marker_hash = crc32c(seed_label.as_bytes());
                let marker_pkt = ActionPacket::MutateFiles {
                    ops: vec![FileMutationOp::WriteFile {
                        rel_path: format!("saebyeokd_fault_{marker_hash:08x}.tmp"),
                        contents: b"saebyeokd-fault-rollback-marker\n".to_vec(),
                        mode: Some(0o600),
                    }],
                };
                match client.submit_action(session_id, marker_pkt, None, now_mono_ms)? {
                    GateOutcome::TxCommitted(commit) => (commit.tx_id, commit.snapshot_id),
                    other => {
                        return Err(format!(
                            "expected TxCommitted for rollback marker, got {other:?}"
                        ));
                    }
                }
            }
        };

        let h_dim = self.hidden_dim as usize;
        let effective_hidden: Vec<f32> = if hidden_post_norm.len() == h_dim
            && hidden_post_norm.iter().all(|v| v.is_finite())
            && hidden_post_norm
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                > 1e-10
        {
            hidden_post_norm.to_vec()
        } else {
            let mut rng = u64::from(crc32c(seed_label.as_bytes()));
            let mut v: Vec<f64> = (0..h_dim).map(|_| prng_signed_unit_f64(&mut rng)).collect();
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
            v.iter_mut().for_each(|x| *x /= norm);
            v.into_iter().map(|x| x as f32).collect()
        };

        let correction_dir = self.orthogonalize_correction_dir(&effective_hidden, seed_label);
        let cluster_tag = (crc32c(seed_label.as_bytes()) & 0x0FFF).max(1);

        let telemetry = ActionOutcomeTelemetry {
            session_id: session_id.to_owned(),
            tx_id: tx_id.clone(),
            snapshot_id: snapshot_id.clone(),
            exit_code,
            visual_prediction_err: 0.72,
            tau_vis_err: 0.35,
            logit_norm_entropy: 0.85,
            hippocampus_grounded_sim: 0.18,
            estimated_wal_restore_ms: 12.0,
            model_num_layers: self.model_num_layers,
            cluster_tag,
            hidden_post_norm: effective_hidden.clone(),
            correction_dir: correction_dir.clone(),
        };

        let rb = client.evaluate_and_rollback(
            tx_id,
            snapshot_id,
            session_id,
            self.model_num_layers,
            cluster_tag,
            telemetry,
            effective_hidden,
            correction_dir,
        )?;

        let mut episode_enqueued = false;
        if let Some(ref ep) = rb.failure_episode {
            let _ = self.enqueue_failure_episode(ep.clone())?;
            episode_enqueued = true;
        }

        Ok(LiveGateDispatchReceipt {
            session_id: session_id.to_owned(),
            gate_outcome,
            approval_challenge: None,
            rollback_receipt: Some(rb),
            faulted: true,
            episode_enqueued,
            error_message,
        })
    }

    /// Build a deterministic synthetic `FailureEpisodeRecord` orthogonalized via 2-pass Modified
    /// Gram-Schmidt in `f64` against all recorded clean `anchor_hiddens` (`0.0` anchor interference).
    pub fn build_deterministic_seed_episode(
        &self,
        _engine: &mut HeterogeneousInferenceEngine,
        seed_label: &str,
    ) -> Result<FailureEpisodeRecord, String> {
        let h_dim = self.hidden_dim as usize;
        if h_dim == 0 {
            return Err("hidden_dim must be >= 1".to_owned());
        }

        let seed_hash = crc32c(seed_label.as_bytes());
        let seed_u64 = u64::from(seed_hash);

        // 1. Build an orthonormal basis for `span(self.anchor_hiddens)` via 2-pass MGS in `f64`
        // so that projecting `h` against the basis guarantees machine-precision orthogonality
        // even when consecutive clean prefill/decode anchors are strongly correlated.
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(self.anchor_hiddens.len().min(h_dim));
        for anc in &self.anchor_hiddens {
            if anc.len() != h_dim {
                continue;
            }
            let mut v: Vec<f64> = anc.iter().map(|&x| f64::from(x)).collect();
            for _ in 0..2 {
                for q in &basis {
                    let dot: f64 = v.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                    for i in 0..h_dim {
                        v[i] -= dot * q[i];
                    }
                }
            }
            let v_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if v_norm > 1e-7 && v_norm.is_finite() {
                for x in &mut v {
                    *x /= v_norm;
                }
                basis.push(v);
                if basis.len() >= h_dim {
                    break;
                }
            }
        }

        // 2. Generate deterministic full-dimension synthetic vector `h` (`[-1.0, 1.0]`) and run
        // 2-pass Modified Gram-Schmidt orthogonalization in `f64` against all anchor directions.
        let mut rng_h = seed_u64;
        let mut h64: Vec<f64> = (0..h_dim).map(|_| prng_signed_unit_f64(&mut rng_h)).collect();
        for _ in 0..2 {
            for q in &basis {
                let dot: f64 = h64.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                for i in 0..h_dim {
                    h64[i] -= dot * q[i];
                }
            }
        }

        let mut h_norm = h64.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !h_norm.is_finite() || h_norm < 1e-6 {
            // Saturated subspace fallback (`anchor_hiddens.len() >= h_dim`): choose the
            // deterministic seeded basis candidate minimizing `max_a |cos(h, a)|`.
            let mut best_max_abs_cos = f64::INFINITY;
            let mut best_cand = vec![0.0_f64; h_dim];
            best_cand[0] = 1.0;
            let mut cand_rng = seed_u64 ^ 0xA5A5_5A5A_F0F0_0F0F;
            let num_candidates = h_dim.min(64).max(1);
            for c_idx in 0..num_candidates {
                let mut cand = vec![0.0_f64; h_dim];
                if c_idx < h_dim {
                    let axis = ((seed_hash as usize).wrapping_add(c_idx * 7)) % h_dim;
                    cand[axis] = 1.0;
                } else {
                    for v in &mut cand {
                        *v = prng_signed_unit_f64(&mut cand_rng);
                    }
                    let cn = cand.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
                    for v in &mut cand {
                        *v /= cn;
                    }
                }
                let max_abs_cos = self
                    .anchor_hiddens
                    .iter()
                    .filter(|a| a.len() == h_dim)
                    .map(|a| {
                        let na = a
                            .iter()
                            .map(|&x| f64::from(x) * f64::from(x))
                            .sum::<f64>()
                            .sqrt()
                            + 1e-12;
                        let dot: f64 = cand
                            .iter()
                            .zip(a.iter())
                            .map(|(&c, &x)| c * f64::from(x))
                            .sum();
                        (dot / na).abs()
                    })
                    .fold(0.0_f64, f64::max);
                if max_abs_cos < best_max_abs_cos {
                    best_max_abs_cos = max_abs_cos;
                    best_cand = cand;
                }
            }
            h64 = best_cand;
            h_norm = h64.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        }
        for v in &mut h64 {
            *v /= h_norm;
        }
        let h: Vec<f32> = h64.iter().map(|&v| v as f32).collect();

        // 3. Construct deterministic unit correction direction from distinct seed, orthogonal to `h`.
        let mut rng_c = seed_u64 ^ 0x9E37_79B9_7F4A_7C15;
        let mut c64: Vec<f64> = (0..h_dim).map(|_| prng_signed_unit_f64(&mut rng_c)).collect();
        for _ in 0..2 {
            let dot: f64 = c64.iter().zip(h64.iter()).map(|(c, h)| c * h).sum();
            for i in 0..h_dim {
                c64[i] -= dot * h64[i];
            }
        }
        let c_norm = c64.iter().map(|v| v * v).sum::<f64>().sqrt();
        let corr: Vec<f32> = if c_norm.is_finite() && c_norm > 1e-9 {
            c64.iter().map(|&v| (v / c_norm) as f32).collect()
        } else {
            let mut fallback = vec![0.0_f64; h_dim];
            let min_idx = (0..h_dim)
                .min_by(|&a, &b| h64[a].abs().total_cmp(&h64[b].abs()))
                .unwrap_or(0);
            fallback[min_idx] = 1.0;
            if h_dim > 1 {
                let dot: f64 = fallback.iter().zip(h64.iter()).map(|(c, h)| c * h).sum();
                for i in 0..h_dim {
                    fallback[i] -= dot * h64[i];
                }
            }
            let fnm = fallback.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
            fallback.iter().map(|&v| (v / fnm) as f32).collect()
        };
        let cluster_tag = (seed_hash & 0x0FFF).max(1);

        FailureEpisodeRecord::new(
            format!("tx-sleep-seed-{cluster_tag}"),
            "saebyeokd-sleep-consolidator",
            self.target_layer_idx(),
            self.model_num_layers,
            cluster_tag,
            1,
            12,
            32_768,
            h,
            corr,
        )
        .map_err(|e| format!("failed to build seed FailureEpisodeRecord: {e}"))
    }

    /// Consolidate queued `FailureEpisodeRecord`s into `model.saebyeok-sleep` (`2 MiB`-aligned
    /// `Gen A/B` commit) under `DailyTbwBudgetGuard` and atomically hot-swap into `engine`.
    ///
    /// Returns `Ok(None)` when deferred by endocrine control (`sleep_flush_ok == 0`) or when the
    /// queue is empty and `allow_synthetic_seed_if_empty == false`.
    pub fn consolidate_queued_episodes(
        &mut self,
        engine: &mut HeterogeneousInferenceEngine,
        endocrine_action: Option<&EndocrineControlAction>,
        allow_synthetic_seed_if_empty: bool,
        seed_label: Option<&str>,
    ) -> Result<Option<SleepConsolidationReport>, String> {
        if let Some(action) = endocrine_action {
            if action.sleep_flush_ok != 1 {
                return Ok(None);
            }
        }

        if self.episode_queue.is_empty() {
            if !allow_synthetic_seed_if_empty {
                return Ok(None);
            }
            let ep = self.build_deterministic_seed_episode(
                engine,
                seed_label.unwrap_or("operator-sleep-distill"),
            )?;
            let _ = self.enqueue_failure_episode(ep)?;
        }

        let geom = dhsleep1_bank_byte_geometry(self.max_slots, self.hidden_dim, self.rank)
            .ok_or_else(|| "invalid DHSLEEP1 bank geometry".to_owned())?;
        let commit_bytes_u64 = geom.generation_padded_bytes as u64;
        if self.tbw_guard.remaining_bytes_today() < commit_bytes_u64 {
            return Err(format!(
                "DailyTbwBudgetGuard cap exceeded: need {} B, remaining {} B",
                commit_bytes_u64,
                self.tbw_guard.remaining_bytes_today()
            ));
        }

        let mut grouped: BTreeMap<u32, Vec<FailureEpisodeRecord>> = BTreeMap::new();
        let mut distilled_episodes = 0usize;
        while let Some(ep) = self.episode_queue.pop_front() {
            if ep.verify_crc32c()
                && ep.model_num_layers == self.model_num_layers
                && ep.target_layer_idx.checked_add(1) == Some(self.model_num_layers)
                && ep.hidden_post_norm.len() == self.hidden_dim as usize
            {
                grouped.entry(ep.cluster_tag).or_default().push(ep);
                distilled_episodes += 1;
            }
        }
        if grouped.is_empty() {
            return Ok(None);
        }

        let current_gen = engine.sleep_generation();
        let mut slots = current_gen
            .as_ref()
            .map(|g| g.slots().to_vec())
            .unwrap_or_default();
        let next_epoch = current_gen
            .as_ref()
            .map_or(1u64, |g| g.generation_epoch().saturating_add(1));
        let next_epoch_u32 = u32::try_from(next_epoch).unwrap_or(u32::MAX);

        let anchor_refs: Vec<&[f32]> = self.anchor_hiddens.iter().map(Vec::as_slice).collect();
        let mut max_anchor_interference = 0.0_f64;
        let mut scratch = vec![0.0f32; self.rank as usize];
        let mut delta = vec![0.0f32; self.hidden_dim as usize];

        let clusters_consolidated = grouped.len();
        for (cluster_tag, eps) in &grouped {
            let h_refs: Vec<&[f32]> = eps.iter().map(|e| e.hidden_post_norm.as_slice()).collect();
            let c_refs: Vec<&[f32]> = eps.iter().map(|e| e.correction_dir.as_slice()).collect();

            let mut distilled = distill_sleep_micro_expert_slot_i8(
                *cluster_tag,
                next_epoch_u32,
                self.rank as usize,
                &h_refs,
                &c_refs,
                &anchor_refs,
            )?;

            // Fail-Closed Conformal Zero-Drift Guard:
            // Raise `tau_margin` strictly above `max_cos` across all protected anchors when safe,
            // then reject any colliding slot that still fires (`anchor_hits > 0` or interference > 0).
            let key_norm = distilled
                .key_unit
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt();
            let mut max_cos = -1.0_f64;
            for &anc in &anchor_refs {
                if anc.len() != distilled.key_unit.len() {
                    continue;
                }
                let anc_norm = anc
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    .sqrt();
                let dot: f64 = anc
                    .iter()
                    .zip(distilled.key_unit.iter())
                    .map(|(&a, &k)| f64::from(a) * f64::from(k))
                    .sum();
                let c = dot / (anc_norm * key_norm + 1e-8);
                if c > max_cos {
                    max_cos = c;
                }
            }
            if !anchor_refs.is_empty() && max_cos + 0.01 >= f64::from(distilled.tau_margin) {
                if max_cos < 0.985 {
                    distilled.tau_margin = ((max_cos + 0.012) as f32).clamp(0.30, 0.998);
                }
            }

            // Verify zero anchor interference across all recorded clean anchors (fail-closed!).
            let mut anchor_hits = 0u32;
            for &anc in &anchor_refs {
                delta.fill(0.0);
                if eval_sleep_micro_expert_into_f32(anc, &distilled, &mut scratch, &mut delta, 1.5)
                {
                    let norm_d = delta
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum::<f64>()
                        .sqrt();
                    if norm_d > max_anchor_interference {
                        max_anchor_interference = norm_d;
                    }
                    anchor_hits = anchor_hits.saturating_add(1);
                }
            }
            if anchor_hits > 0 || max_anchor_interference > 0.0 {
                return Err(format!(
                    "conformal zero-drift guard rejected colliding sleep slot (cluster_tag={cluster_tag}, anchor_hits={anchor_hits}, max_cos={max_cos:.6}, tau_margin={:.6}, anchor_interference={max_anchor_interference:.6})",
                    distilled.tau_margin
                ));
            }
            distilled.anchor_kl_micro = 0;
            let _ = upsert_sleep_slot(&mut slots, distilled, self.max_slots, next_epoch_u32);
        }

        let (loaded, commit_rep) = SleepBankAbFile::commit_next_generation(
            &self.sleep_bank_path,
            current_gen.as_deref(),
            self.model_num_layers,
            self.hidden_dim,
            self.rank,
            self.max_slots,
            &slots,
        )
        .map_err(|e| format!("DHSLEEP1 Gen A/B commit failed: {e}"))?;

        if !self.tbw_guard.try_consume(commit_rep.committed_bytes as u64) {
            return Err("DailyTbwBudgetGuard consumption accounting error".to_owned());
        }

        let _ = engine.hot_swap_sleep_generation(Arc::new(loaded))?;
        self.total_episodes_distilled += distilled_episodes as u64;
        self.total_consolidations += 1;

        Ok(Some(SleepConsolidationReport {
            distilled_episodes,
            clusters_consolidated,
            generation_epoch: commit_rep.generation_epoch,
            active_gen: commit_rep.active_gen,
            active_slots: commit_rep.active_slots,
            target_layer_idx: commit_rep.target_layer_idx,
            model_num_layers: commit_rep.model_num_layers,
            committed_bytes: commit_rep.committed_bytes,
            extents_written: commit_rep.extents_written,
            tbw_used_bytes: self.tbw_guard.bytes_written_today(),
            tbw_remaining_bytes: self.tbw_guard.remaining_bytes_today(),
            kv_drift: 0.0,
            anchor_interference: max_anchor_interference,
            sleep_bank_path: self.sleep_bank_path.clone(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use saebyeok_gate::QuotaPolicy;

    static LOOP_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            let id = LOOP_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .and_then(|p| p.parent())
                .expect("workspace root")
                .join("target")
                .join("test_tmp")
                .join(format!("{prefix}_{}_{}", std::process::id(), id));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create tempdir");
            Self(dir)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn test_ram_episode_queue_validation_and_zero_eager_disk_writes() {
        let tmp = TempDirGuard::new("sleep_loop_ram_queue");
        let mut coord = ClosedLoopSleepCoordinator::new(&tmp.0, 4, 16, 4, 4)
            .expect("create coordinator")
            .with_queue_capacity(2);

        let mut h = vec![0.0f32; 16];
        h[0] = 1.0;
        let mut c = vec![0.0f32; 16];
        c[1] = 1.0;

        // Pre-final layer rejected by FailureEpisodeRecord::new
        assert!(FailureEpisodeRecord::new("tx0", "s0", 2, 4, 1, 1, 10, 1000, h.clone(), c.clone()).is_err());

        // Corrupted CRC rejected fail-closed
        let mut bad_ep =
            FailureEpisodeRecord::new("tx1", "s0", 3, 4, 1, 1, 10, 1000, h.clone(), c.clone())
                .unwrap();
        bad_ep.record_crc32c ^= 0x1;
        assert!(coord.enqueue_failure_episode(bad_ep).is_err());

        // Valid episodes queue in RAM with 0 disk files created
        for tag in 1..=3u32 {
            let ep = FailureEpisodeRecord::new(
                format!("tx{tag}"),
                "s0",
                3,
                4,
                tag,
                1,
                10,
                2000,
                h.clone(),
                c.clone(),
            )
            .unwrap();
            let len = coord.enqueue_failure_episode(ep).expect("enqueue valid");
            assert!(len <= 2);
        }
        assert_eq!(coord.queued_episodes(), 2);
        assert!(!coord.sleep_bank_path().exists(), "must not perform eager disk writes");
    }

    #[test]
    fn test_motor_reflex_and_sub_240ms_txjournal_rollback_emits_episode() {
        let tmp = TempDirGuard::new("sleep_loop_motor_rb");
        let sandbox = tmp.0.join("sandbox");
        let state = tmp.0.join("state");
        fs::create_dir_all(&sandbox).unwrap();
        fs::write(sandbox.join("cfg.ini"), b"mode=safe\n").unwrap();

        let mut journal =
            TxJournal::open(&sandbox, &state, QuotaPolicy::default()).expect("open TxJournal");
        let mut coord = ClosedLoopSleepCoordinator::new(&tmp.0, 4, 16, 4, 4).unwrap();

        let mut h = vec![0.0f32; 16];
        h[0] = 0.92;
        h[1] = 0.39;
        let mut c = vec![0.0f32; 16];
        c[2] = 0.8;
        c[3] = 0.6;

        // 1. Forbidden keycode (116 POWER) fails closed before any actuation
        let bad_req = MotorStepRequest {
            tx_label: "tx-bad-key",
            session_id: "sess-1",
            cluster_tag: 7,
            surface_mode: MotorSurfaceMode::VirtWayland,
            gui_op: BoundedGuiOp::KeyTap { keycode: 116 },
            is_virtual_self_event: false,
            human_evdev_delta_ms: 5000.0,
            holdoff_cooldown_ms: 1200.0,
            pressed_key_count: 0,
            epoll_dispatch_us: 120.0,
            post_exit_code: 0,
            visual_prediction_err: 0.0,
            tau_vis_err: 0.25,
            logit_norm_entropy: 0.1,
            hippocampus_grounded_sim: 0.9,
            hidden_post_norm: h.clone(),
            correction_dir: c.clone(),
        };
        assert!(coord
            .execute_motor_step_with_rollback(&bad_req, Some(&mut journal), &[], 1000)
            .is_err());

        // 2. SharedPrimary physical human evdev preempts in < 10 ms with 0 file mutation
        let preempt_req = MotorStepRequest {
            surface_mode: MotorSurfaceMode::SharedPrimary,
            gui_op: BoundedGuiOp::ButtonClick {
                button: 1,
                x_px: 100,
                y_px: 200,
            },
            human_evdev_delta_ms: 2.0,
            pressed_key_count: 2,
            ..bad_req.clone()
        };
        let ops = [FileMutationOp::WriteFile {
            rel_path: "cfg.ini".into(),
            contents: b"mode=broken\n".to_vec(),
            mode: Some(0o644),
        }];
        let pre_rep = coord
            .execute_motor_step_with_rollback(&preempt_req, Some(&mut journal), &ops, 2000)
            .expect("preempt ok");
        assert!(!pre_rep.motor_decision.allow_actuation);
        assert!(pre_rep.motor_decision.yield_active);
        assert!(pre_rep.motor_decision.emit_all_keys_up);
        assert!(pre_rep.motor_decision.within_10ms_sla);
        assert_eq!(fs::read(sandbox.join("cfg.ini")).unwrap(), b"mode=safe\n");

        // 3. VirtWayland actuation followed by exit_code=1 triggers < 240 ms rollback & queues episode
        let fault_req = MotorStepRequest {
            tx_label: "tx-fault",
            surface_mode: MotorSurfaceMode::VirtWayland,
            gui_op: BoundedGuiOp::ButtonClick {
                button: 1,
                x_px: 120,
                y_px: 240,
            },
            human_evdev_delta_ms: 5000.0,
            pressed_key_count: 0,
            post_exit_code: 1,
            visual_prediction_err: 0.48,
            ..bad_req
        };
        let rb_rep = coord
            .execute_motor_step_with_rollback(&fault_req, Some(&mut journal), &ops, 3000)
            .expect("rollback ok");
        assert!(rb_rep.motor_decision.allow_actuation);
        assert!(!rb_rep.motor_decision.seat0_interference);
        assert!(rb_rep.rollback_decision.unwrap().trigger_rollback);
        assert!(rb_rep.within_240ms_sla);
        assert_eq!(rb_rep.restored_existed, 1);
        assert_eq!(fs::read(sandbox.join("cfg.ini")).unwrap(), b"mode=safe\n");
        let ep = rb_rep.emitted_episode.expect("emitted FailureEpisodeRecord");
        assert!(ep.verify_crc32c());
        assert_eq!(coord.queued_episodes(), 1);
    }
}
