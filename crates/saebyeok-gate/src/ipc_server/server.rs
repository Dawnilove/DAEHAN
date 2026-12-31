// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Multi-channel non-starving IPC server (`run_gate_server` / `run_gate_server_with_shutdown`):
//! - Independent `approve.sock` (`8` concurrent permits) and `agent.sock` (`32` concurrent permits)
//!   acceptors and frame-reader workers (`<= 500 ms` total frame reception deadline!)
//! - Priority `mpsc::sync_channel` handoff (`preempt > approve > agent`) to the single Policy Actor
//! - Guarantees `< 20 ms` (`< 1 ms` typical) `approve.sock` & `WATCHDOG=1` responsiveness even
//!   when `16+` silent clients simultaneously occupy `agent.sock` (`I1` / `B4`).

use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::channel::{AgentChannel, ApproveChannel, ChannelKind};
use crate::gate::SaebyeokGate;
use crate::motor::ActuatorHelperBridge;

use super::actor::{
    classify_request_priority, run_policy_actor_loop, ActorWorkItem, RequestPriority,
    ServerCounters,
};
use super::codec::decode_rpc_request;
use super::frame::{
    read_ipc_frame_with_deadline, write_response_frame_bounded, FrameReadError,
};
use super::transport::{AcceptPoll, BoundEndpoint, EndpointStream};
use super::{
    sd_notify_state, GateRpcResponse, GateServerConfig, GateServerSummary,
    GATE_IPC_SERVER_FRAME_DEADLINE_MS, GATE_IPC_TICK_MS, GATE_IPC_WATCHDOG_INTERVAL_MS,
};

const MAX_APPROVE_CONCURRENT_READERS: usize = 8;
const MAX_AGENT_CONCURRENT_READERS: usize = 32;
const ACCEPT_IDLE_POLL: Duration = Duration::from_millis(2);

struct BoundedSemaphore {
    active: Mutex<usize>,
    cvar: Condvar,
    max_permits: usize,
}

impl BoundedSemaphore {
    fn new(max_permits: usize) -> Arc<Self> {
        Arc::new(Self {
            active: Mutex::new(0),
            cvar: Condvar::new(),
            max_permits,
        })
    }

    fn acquire_interruptible(self: &Arc<Self>, stop_flag: &AtomicBool) -> Option<SemaphorePermit> {
        let mut guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
        while *guard >= self.max_permits {
            if stop_flag.load(Ordering::Acquire) {
                return None;
            }
            let (next, _) = self
                .cvar
                .wait_timeout(guard, Duration::from_millis(10))
                .unwrap_or_else(|e| e.into_inner());
            guard = next;
        }
        if stop_flag.load(Ordering::Acquire) {
            return None;
        }
        *guard += 1;
        Some(SemaphorePermit {
            sem: Arc::clone(self),
        })
    }
}

struct SemaphorePermit {
    sem: Arc<BoundedSemaphore>,
}

impl Drop for SemaphorePermit {
    fn drop(&mut self) {
        let mut guard = self.sem.active.lock().unwrap_or_else(|e| e.into_inner());
        *guard = guard.saturating_sub(1);
        self.sem.cvar.notify_one();
    }
}

struct ActiveWorkerTracker {
    active: Mutex<usize>,
    cvar: Condvar,
}

impl ActiveWorkerTracker {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            active: Mutex::new(0),
            cvar: Condvar::new(),
        })
    }

    fn track(self: &Arc<Self>) -> ActiveWorkerGuard {
        let mut g = self.active.lock().unwrap_or_else(|e| e.into_inner());
        *g += 1;
        ActiveWorkerGuard {
            tracker: Arc::clone(self),
        }
    }

    fn wait_all_finished(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut g = self.active.lock().unwrap_or_else(|e| e.into_inner());
        while *g > 0 {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (next, _) = self
                .cvar
                .wait_timeout(g, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            g = next;
        }
    }
}

struct ActiveWorkerGuard {
    tracker: Arc<ActiveWorkerTracker>,
}

impl Drop for ActiveWorkerGuard {
    fn drop(&mut self) {
        let mut g = self.tracker.active.lock().unwrap_or_else(|e| e.into_inner());
        *g = g.saturating_sub(1);
        if *g == 0 {
            self.tracker.cvar.notify_all();
        }
    }
}

#[derive(Clone)]
struct ActorInboxSenders {
    preempt_tx: SyncSender<ActorWorkItem>,
    approve_tx: SyncSender<ActorWorkItem>,
    agent_tx: SyncSender<ActorWorkItem>,
    wake_tx: SyncSender<()>,
}

fn handle_connection_worker(
    channel: ChannelKind,
    mut stream: EndpointStream,
    frame_timeout: Duration,
    senders: ActorInboxSenders,
    stop_flag: Arc<AtomicBool>,
    _permit: SemaphorePermit,
    _worker_guard: ActiveWorkerGuard,
) {
    let deadline = Instant::now() + frame_timeout;
    let raw = match read_ipc_frame_with_deadline(&mut stream, deadline, &stop_flag) {
        Ok(bytes) => bytes,
        Err(FrameReadError::TimeoutOrEof | FrameReadError::Aborted) => return,
        Err(FrameReadError::Protocol(err)) => {
            let resp = GateRpcResponse::Error(format!("DHG1 frame error: {err}"));
            write_response_frame_bounded(&mut stream, &resp, frame_timeout);
            return;
        }
    };

    let req = match decode_rpc_request(&raw) {
        Ok(r) => r,
        Err(err) => {
            let resp = GateRpcResponse::Error(format!("DHG1 decode error: {err}"));
            write_response_frame_bounded(&mut stream, &resp, frame_timeout);
            return;
        }
    };

    let priority = classify_request_priority(channel, &req);
    let (reply_tx, reply_rx) = sync_channel::<GateRpcResponse>(1);
    let item = ActorWorkItem {
        channel,
        req,
        reply_tx,
    };

    let target_tx = match priority {
        RequestPriority::Preempt => &senders.preempt_tx,
        RequestPriority::Approve => &senders.approve_tx,
        RequestPriority::Agent => &senders.agent_tx,
    };

    if target_tx.send(item).is_err() {
        return;
    }
    let _ = senders.wake_tx.try_send(());

    if let Ok(response) = reply_rx.recv() {
        write_response_frame_bounded(&mut stream, &response, frame_timeout);
    }
}

fn run_channel_acceptor(
    channel: ChannelKind,
    endpoint: Arc<BoundEndpoint>,
    max_concurrent: usize,
    frame_timeout: Duration,
    senders: ActorInboxSenders,
    stop_flag: Arc<AtomicBool>,
    worker_tracker: Arc<ActiveWorkerTracker>,
) {
    let sem = BoundedSemaphore::new(max_concurrent);
    while !stop_flag.load(Ordering::Acquire) {
        match endpoint.poll_accept() {
            AcceptPoll::Accepted(stream) => {
                let Some(permit) = sem.acquire_interruptible(&stop_flag) else {
                    break;
                };
                let worker_guard = worker_tracker.track();
                let senders_clone = senders.clone();
                let stop_clone = Arc::clone(&stop_flag);
                if thread::Builder::new()
                    .name(match channel {
                        ChannelKind::ApproveSock => "sbg-approve-io".to_owned(),
                        ChannelKind::AgentSock => "sbg-agent-io".to_owned(),
                    })
                    .spawn(move || {
                        handle_connection_worker(
                            channel,
                            stream,
                            frame_timeout,
                            senders_clone,
                            stop_clone,
                            permit,
                            worker_guard,
                        );
                    })
                    .is_err()
                {
                    thread::sleep(Duration::from_millis(10));
                }
            }
            AcceptPoll::Empty => {
                thread::sleep(ACCEPT_IDLE_POLL);
            }
            AcceptPoll::TransientBackoff(delay) => {
                thread::sleep(delay);
            }
        }
    }
}

/// Runs the resident dual-socket `saebyeok-gated --serve` loop until `DaemonStop` or `max_requests`.
pub fn run_gate_server(cfg: &GateServerConfig) -> Result<GateServerSummary, String> {
    run_gate_server_with_shutdown(cfg, None)
}

/// Runs the resident dual-socket `saebyeok-gated --serve` loop with an optional external shutdown signal.
pub fn run_gate_server_with_shutdown(
    cfg: &GateServerConfig,
    shutdown_flag: Option<Arc<AtomicBool>>,
) -> Result<GateServerSummary, String> {
    if cfg.agent_sock == cfg.approve_sock {
        return Err("agent_sock and approve_sock MUST be physically separated paths".into());
    }
    let agent_path_str = cfg.agent_sock.to_string_lossy().into_owned();
    let approve_path_str = cfg.approve_sock.to_string_lossy().into_owned();
    let agent_channel = AgentChannel::with_path(&agent_path_str).map_err(|e| e.to_string())?;
    let _approve_channel =
        ApproveChannel::new(&approve_path_str, cfg.daemon_hmac_key).map_err(|e| e.to_string())?;

    fs::create_dir_all(&cfg.sandbox_root).map_err(|e| {
        format!(
            "failed to create sandbox_root '{}': {e}",
            cfg.sandbox_root.display()
        )
    })?;
    fs::create_dir_all(&cfg.state_root).map_err(|e| {
        format!(
            "failed to create state_root '{}': {e}",
            cfg.state_root.display()
        )
    })?;

    let mut gate = SaebyeokGate::with_agent_channel(
        &cfg.sandbox_root,
        &cfg.state_root,
        cfg.daemon_hmac_key,
        cfg.quota_policy,
        agent_channel,
    )
    .map_err(|e| e.to_string())?;
    gate.set_escalate_tainted_virt_wayland(cfg.escalate_tainted_virt_wayland);

    if let Some(ref helper_bin) = cfg.helper_bin {
        let runtime_dir = cfg
            .runtime_dir
            .clone()
            .unwrap_or_else(|| cfg.state_root.join("runtime"));
        let bridge = ActuatorHelperBridge::spawn(helper_bin, &runtime_dir, &cfg.wayland_display)
            .map_err(|e| e.to_string())?;
        gate.attach_actuator_helper(bridge);
    }

    let agent_endpoint = Arc::new(BoundEndpoint::bind(&cfg.agent_sock)?);
    let approve_endpoint = Arc::new(BoundEndpoint::bind(&cfg.approve_sock)?);

    let sd_notify_ready_sent = sd_notify_state("READY=1")?;

    let frame_deadline = cfg
        .socket_timeout
        .min(Duration::from_millis(GATE_IPC_SERVER_FRAME_DEADLINE_MS))
        .max(Duration::from_millis(10));
    let tick_interval = if cfg.tick_interval.is_zero() {
        Duration::from_millis(GATE_IPC_TICK_MS)
    } else {
        cfg.tick_interval
    };
    let watchdog_interval = if cfg.watchdog_interval.is_zero() {
        Duration::from_millis(GATE_IPC_WATCHDOG_INTERVAL_MS)
    } else {
        cfg.watchdog_interval
    };

    let (preempt_tx, preempt_rx) = sync_channel::<ActorWorkItem>(32);
    let (approve_tx, approve_rx) = sync_channel::<ActorWorkItem>(64);
    let (agent_tx, agent_rx) = sync_channel::<ActorWorkItem>(128);
    let (wake_tx, wake_rx) = sync_channel::<()>(1);

    let senders = ActorInboxSenders {
        preempt_tx,
        approve_tx,
        agent_tx,
        wake_tx,
    };
    let server_stop = Arc::new(AtomicBool::new(false));
    let worker_tracker = ActiveWorkerTracker::new();

    let approve_ep_clone = Arc::clone(&approve_endpoint);
    let approve_senders = senders.clone();
    let approve_stop = Arc::clone(&server_stop);
    let approve_tracker = Arc::clone(&worker_tracker);
    let approve_accept_handle = thread::Builder::new()
        .name("sbg-accept-approve".to_owned())
        .spawn(move || {
            run_channel_acceptor(
                ChannelKind::ApproveSock,
                approve_ep_clone,
                MAX_APPROVE_CONCURRENT_READERS,
                frame_deadline,
                approve_senders,
                approve_stop,
                approve_tracker,
            );
        })
        .map_err(|e| format!("failed to spawn approve acceptor thread: {e}"))?;

    let agent_ep_clone = Arc::clone(&agent_endpoint);
    let agent_senders = senders;
    let agent_stop = Arc::clone(&server_stop);
    let agent_tracker = Arc::clone(&worker_tracker);
    let agent_accept_handle = thread::Builder::new()
        .name("sbg-accept-agent".to_owned())
        .spawn(move || {
            run_channel_acceptor(
                ChannelKind::AgentSock,
                agent_ep_clone,
                MAX_AGENT_CONCURRENT_READERS,
                frame_deadline,
                agent_senders,
                agent_stop,
                agent_tracker,
            );
        })
        .map_err(|e| format!("failed to spawn agent acceptor thread: {e}"))?;

    let mut counters = ServerCounters::default();
    run_policy_actor_loop(
        cfg,
        &mut gate,
        &mut counters,
        &preempt_rx,
        &approve_rx,
        &agent_rx,
        &wake_rx,
        &server_stop,
        shutdown_flag.as_deref(),
        tick_interval,
        watchdog_interval,
    );

    server_stop.store(true, Ordering::Release);
    drop(preempt_rx);
    drop(approve_rx);
    drop(agent_rx);

    let _ = approve_accept_handle.join();
    let _ = agent_accept_handle.join();
    worker_tracker.wait_all_finished(Duration::from_secs(2));

    let sd_notify_stopping_sent = sd_notify_state("STOPPING=1").unwrap_or(false);

    let (helper_active, wayland_display, evdev_watched_fds, helper_preempts, helper_seat0_opens) =
        if let Some(helper) = gate.actuator_helper() {
            let st = helper.status();
            (
                true,
                st.display_path.clone(),
                st.evdev_fds,
                st.preempt_events,
                st.seat0_uinput_opens,
            )
        } else {
            (false, cfg.wayland_display.clone(), 0, 0, 0)
        };

    let summary = GateServerSummary {
        daemon_pid: std::process::id(),
        agent_sock: agent_path_str,
        approve_sock: approve_path_str,
        requests_handled: counters.requests_handled,
        agent_requests: counters.agent_requests,
        approve_requests: counters.approve_requests,
        rejected_smuggling_attempts: counters.rejected_smuggling_attempts,
        preemptions: gate
            .motor()
            .total_preemptions()
            .saturating_add(helper_preempts),
        rollbacks: counters.rollbacks,
        seat0_uinput_opens: gate
            .motor()
            .uinput_seat0_opens()
            .saturating_add(helper_seat0_opens),
        helper_active,
        wayland_display,
        evdev_watched_fds,
        sd_notify_ready_sent,
        sd_notify_watchdog_count: counters.sd_notify_watchdog_count,
        sd_notify_stopping_sent,
        stopped_cleanly: true,
    };

    drop(agent_endpoint);
    drop(approve_endpoint);
    drop(gate);

    Ok(summary)
}
