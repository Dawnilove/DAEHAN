// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Single-threaded Policy Actor loop (`preempt > approve > agent` priority draining),
//! server-owned monotonic clock (`GATE-03`), channel privilege enforcement (`GATE-04`),
//! and `WATCHDOG=1` progress heartbeat decoupled from client socket reads (`I1` / `B4`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TryRecvError};
use std::time::{Duration, Instant};

use saebyeok_contract::MotorSurfaceMode;
use saebyeok_core::json_escape_str;

use crate::cfg::ActionPacket;
use crate::channel::{ChannelKind, MAX_APPROVAL_TTL_MS};
use crate::error::GateError;
use crate::gate::SaebyeokGate;
use crate::motor::DEFAULT_HOLDOFF_COOLDOWN_MS;

use super::codec::normalize_rollback_telemetry;
use super::{sd_notify_state, GateRpcRequest, GateRpcResponse, GateServerConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RequestPriority {
    Preempt,
    Approve,
    Agent,
}

pub(super) struct ActorWorkItem {
    pub(super) channel: ChannelKind,
    pub(super) req: GateRpcRequest,
    pub(super) reply_tx: SyncSender<GateRpcResponse>,
}

#[derive(Default)]
pub(super) struct ServerCounters {
    pub(super) requests_handled: u64,
    pub(super) agent_requests: u64,
    pub(super) approve_requests: u64,
    pub(super) rejected_smuggling_attempts: u64,
    pub(super) rollbacks: u64,
    pub(super) stop_requested: bool,
    pub(super) sd_notify_watchdog_count: u64,
}

pub(super) fn classify_request_priority(
    channel: ChannelKind,
    req: &GateRpcRequest,
) -> RequestPriority {
    let is_emergency_release = matches!(
        req,
        GateRpcRequest::SubmitAction {
            packet: ActionPacket::GuiMotorAct { spec },
            ..
        } if spec.is_emergency_release_only()
    );
    if is_emergency_release
        || (channel == ChannelKind::ApproveSock
            && matches!(req, GateRpcRequest::InjectPhysicalEvdev { .. }))
    {
        RequestPriority::Preempt
    } else if channel == ChannelKind::ApproveSock {
        RequestPriority::Approve
    } else {
        RequestPriority::Agent
    }
}

#[inline]
fn daemon_now_mono_ms(epoch_start: Instant) -> u64 {
    (epoch_start.elapsed().as_millis() as u64).max(1)
}

fn build_status_json(
    cfg: &GateServerConfig,
    gate: &mut SaebyeokGate,
    counters: &ServerCounters,
) -> String {
    let mut helper_active = false;
    let mut wayland_display = cfg.wayland_display.clone();
    let mut evdev_watched_fds = 0u64;
    let mut helper_preempts = 0u64;
    let mut helper_seat0_opens = 0u64;

    if let Some(helper) = gate.actuator_helper_mut() {
        helper_active = true;
        if let Ok(st) = helper.ping() {
            wayland_display = st.display_path;
            evdev_watched_fds = st.evdev_fds;
            helper_preempts = st.preempt_events;
            helper_seat0_opens = st.seat0_uinput_opens;
        } else {
            let st = helper.status();
            wayland_display = st.display_path.clone();
            evdev_watched_fds = st.evdev_fds;
            helper_preempts = st.preempt_events;
            helper_seat0_opens = st.seat0_uinput_opens;
        }
    }

    let preemptions = gate
        .motor()
        .total_preemptions()
        .saturating_add(helper_preempts);
    let seat0_uinput_opens = gate
        .motor()
        .uinput_seat0_opens()
        .saturating_add(helper_seat0_opens);
    let agent_str = cfg.agent_sock.to_string_lossy();
    let approve_str = cfg.approve_sock.to_string_lossy();

    format!(
        "{{\"daemon\":\"saebyeok-gated\",\"daemon_pid\":{},\"agent_sock\":{},\"approve_sock\":{},\"helper_active\":{},\"wayland_display\":{},\"evdev_watched_fds\":{},\"preemptions\":{},\"rollbacks\":{},\"seat0_uinput_opens\":{},\"requests_handled\":{},\"pending_challenges\":{},\"forbid_unsafe\":true}}",
        std::process::id(),
        json_escape_str(&agent_str),
        json_escape_str(&approve_str),
        helper_active,
        json_escape_str(&wayland_display),
        evdev_watched_fds,
        preemptions,
        counters.rollbacks,
        seat0_uinput_opens,
        counters.requests_handled,
        gate.list_pending_challenges().len(),
    )
}

fn dispatch_request(
    cfg: &GateServerConfig,
    gate: &mut SaebyeokGate,
    counters: &mut ServerCounters,
    channel: ChannelKind,
    req: GateRpcRequest,
    daemon_now_ms: u64,
) -> GateRpcResponse {
    counters.requests_handled = counters.requests_handled.saturating_add(1);
    match channel {
        ChannelKind::AgentSock => {
            counters.agent_requests = counters.agent_requests.saturating_add(1);
        }
        ChannelKind::ApproveSock => {
            counters.approve_requests = counters.approve_requests.saturating_add(1);
        }
    }

    match req {
        GateRpcRequest::PingStatus => {
            GateRpcResponse::StatusJson(build_status_json(cfg, gate, counters))
        }
        GateRpcRequest::SubmitAction {
            session_id,
            packet,
            approval,
            now_mono_ms: _untrusted_client_now,
        } => {
            if channel == ChannelKind::AgentSock && approval.is_some() {
                counters.rejected_smuggling_attempts =
                    counters.rejected_smuggling_attempts.saturating_add(1);
                return GateRpcResponse::ActionOutcome(Err(GateError::PermissionDenied(
                    "approval token smuggled on agent.sock rejected".into(),
                )
                .to_string()));
            }
            let res = gate
                .submit_action(&session_id, channel, &packet, approval.as_ref(), daemon_now_ms)
                .map_err(|e| e.to_string());
            GateRpcResponse::ActionOutcome(res)
        }
        GateRpcRequest::EvaluateAndRollback {
            tx_id,
            snapshot_id,
            session_id,
            model_num_layers,
            cluster_tag,
            outcome,
            hidden_post_norm,
            correction_dir,
        } => {
            let effective = normalize_rollback_telemetry(
                &tx_id,
                &snapshot_id,
                &session_id,
                model_num_layers,
                cluster_tag,
                &outcome,
                &hidden_post_norm,
                &correction_dir,
            );
            match gate.evaluate_and_rollback_for_channel(channel, &effective) {
                Ok(receipt) => {
                    if receipt.rolled_back {
                        counters.rollbacks = counters.rollbacks.saturating_add(1);
                    }
                    GateRpcResponse::RollbackOutcome(Ok(receipt))
                }
                Err(err) => {
                    if matches!(err, GateError::PermissionDenied(_)) {
                        counters.rejected_smuggling_attempts =
                            counters.rejected_smuggling_attempts.saturating_add(1);
                    }
                    GateRpcResponse::RollbackOutcome(Err(err.to_string()))
                }
            }
        }
        GateRpcRequest::IssueChallenge {
            session_id,
            packet,
            now_mono_ms: _untrusted_client_now,
            ttl_ms,
        } => {
            let clamped_ttl = ttl_ms.clamp(1, MAX_APPROVAL_TTL_MS);
            let res = gate
                .request_approval_challenge(&session_id, &packet, daemon_now_ms, clamped_ttl)
                .map_err(|e| e.to_string());
            GateRpcResponse::ChallengeIssued(res)
        }
        GateRpcRequest::ListPendingChallenges => {
            if channel != ChannelKind::ApproveSock {
                counters.rejected_smuggling_attempts =
                    counters.rejected_smuggling_attempts.saturating_add(1);
                return GateRpcResponse::Error(
                    GateError::PermissionDenied(
                        "ListPendingChallenges is only permitted on approve.sock".into(),
                    )
                    .to_string(),
                );
            }
            GateRpcResponse::PendingChallenges(gate.list_pending_challenges())
        }
        GateRpcRequest::ApproveAndSubmit {
            session_id,
            packet,
            token,
            now_mono_ms: _untrusted_client_now,
        } => {
            if channel != ChannelKind::ApproveSock {
                counters.rejected_smuggling_attempts =
                    counters.rejected_smuggling_attempts.saturating_add(1);
                return GateRpcResponse::ActionOutcome(Err(GateError::PermissionDenied(
                    "ApproveAndSubmit is only permitted on approve.sock".into(),
                )
                .to_string()));
            }
            let res = gate
                .submit_action(
                    &session_id,
                    ChannelKind::ApproveSock,
                    &packet,
                    Some(&token),
                    daemon_now_ms,
                )
                .map_err(|e| e.to_string());
            GateRpcResponse::ActionOutcome(res)
        }
        GateRpcRequest::InjectPhysicalEvdev { mut event } => {
            if channel != ChannelKind::ApproveSock {
                counters.rejected_smuggling_attempts =
                    counters.rejected_smuggling_attempts.saturating_add(1);
                return GateRpcResponse::Error(
                    GateError::PermissionDenied(
                        "InjectPhysicalEvdev is only permitted on approve.sock".into(),
                    )
                    .to_string(),
                );
            }
            event.event_mono_ms = daemon_now_ms;
            let rec = gate.on_evdev_event(
                MotorSurfaceMode::SharedPrimary,
                event,
                DEFAULT_HOLDOFF_COOLDOWN_MS,
            );
            GateRpcResponse::PreemptOutcome(rec)
        }
        GateRpcRequest::DaemonStop => {
            if channel != ChannelKind::ApproveSock {
                counters.rejected_smuggling_attempts =
                    counters.rejected_smuggling_attempts.saturating_add(1);
                return GateRpcResponse::Error(
                    GateError::PermissionDenied(
                        "DaemonStop is only permitted on approve.sock".into(),
                    )
                    .to_string(),
                );
            }
            counters.stop_requested = true;
            GateRpcResponse::Stopping
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_policy_actor_loop(
    cfg: &GateServerConfig,
    gate: &mut SaebyeokGate,
    counters: &mut ServerCounters,
    preempt_rx: &Receiver<ActorWorkItem>,
    approve_rx: &Receiver<ActorWorkItem>,
    agent_rx: &Receiver<ActorWorkItem>,
    wake_rx: &Receiver<()>,
    server_stop: &AtomicBool,
    external_shutdown: Option<&AtomicBool>,
    tick_interval: Duration,
    watchdog_interval: Duration,
) {
    let epoch_start = Instant::now();
    let mut last_watchdog = Instant::now();
    let wait_slice = tick_interval.min(watchdog_interval).max(Duration::from_millis(2));

    loop {
        if external_shutdown.is_some_and(|f| f.load(Ordering::Relaxed)) {
            server_stop.store(true, Ordering::Release);
            break;
        }

        if last_watchdog.elapsed() >= watchdog_interval {
            if let Ok(true) = sd_notify_state("WATCHDOG=1") {
                counters.sd_notify_watchdog_count =
                    counters.sd_notify_watchdog_count.saturating_add(1);
            }
            last_watchdog = Instant::now();
        }

        // Strict priority selection: 1) ALL Preempt, 2) Approve, 3) single Agent step.
        let next_item = match preempt_rx.try_recv() {
            Ok(item) => Some(item),
            Err(TryRecvError::Empty | TryRecvError::Disconnected) => match approve_rx.try_recv() {
                Ok(item) => Some(item),
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => match agent_rx.try_recv() {
                    Ok(item) => Some(item),
                    Err(TryRecvError::Empty | TryRecvError::Disconnected) => None,
                },
            },
        };

        if let Some(item) = next_item {
            let now_ms = daemon_now_mono_ms(epoch_start);
            let resp = dispatch_request(cfg, gate, counters, item.channel, item.req, now_ms);
            let _ = item.reply_tx.send(resp);

            if let Some(limit) = cfg.max_requests {
                if counters.requests_handled >= limit {
                    counters.stop_requested = true;
                }
            }
            if counters.stop_requested {
                server_stop.store(true, Ordering::Release);
                break;
            }
            continue;
        }

        let _ = wake_rx.recv_timeout(wait_slice);
    }
}
