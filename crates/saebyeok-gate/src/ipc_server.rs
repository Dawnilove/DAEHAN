// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! CRC32C-framed dual-socket `saebyeok-gated --serve` RPC subsystem (`DHG1` magic,
//! `<= 65,536 B`, per-channel non-starving acceptors + `<= 500 ms` bounded frame-reader pools,
//! priority policy actor `preempt > approve > agent`, `0700` dir / `0600` Unix sockets,
//! and pure-safe `sd_notify`, `#![forbid(unsafe_code)]`).

mod actor;
mod client;
mod codec;
mod frame;
mod server;
mod transport;

use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::UnixDatagram;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::cfg::ActionPacket;
use crate::channel::{ApprovalToken, PendingApproval};
use crate::gate::GateOutcome;
use crate::motor::{
    ActionOutcomeTelemetry, EvdevInputEvent, MetacognitiveRollbackReport, PreemptEventReceipt,
    DEFAULT_VIRT_WAYLAND_DISPLAY,
};
use crate::storage::QuotaPolicy;

pub use self::client::GateSocketClient;
pub use self::codec::{
    decode_rpc_request, decode_rpc_response, encode_rpc_request, encode_rpc_response,
};
pub use self::frame::{read_ipc_frame, write_ipc_frame};
pub use self::server::{run_gate_server, run_gate_server_with_shutdown};

/// 4-byte wire magic prefix for `saebyeok-gated` IPC frames.
pub const GATE_IPC_MAGIC: [u8; 4] = *b"DHG1";
/// Maximum allowed serialized payload size (`65,536 B`).
pub const GATE_IPC_MAX_PAYLOAD_BYTES: usize = 65_536;
/// Default client socket read/write timeout (`5,000 ms`).
pub const GATE_IPC_DEFAULT_TIMEOUT_MS: u64 = 5_000;
/// Hard per-connection total frame reception deadline (`500 ms`) enforced on server workers (`B4`).
pub const GATE_IPC_SERVER_FRAME_DEADLINE_MS: u64 = 500;
/// Non-blocking dual-socket poll / actor idle tick interval (`10 ms`).
pub const GATE_IPC_TICK_MS: u64 = 10;
/// `systemd` `WATCHDOG=1` keepalive period (`5,000 ms`).
pub const GATE_IPC_WATCHDOG_INTERVAL_MS: u64 = 5_000;

/// Canonical rollback execution receipt transmitted over `GateRpcResponse::RollbackOutcome`.
pub type RollbackExecutionReceipt = MetacognitiveRollbackReport;

/// Sends a pure-safe `sd_notify(3)` datagram (`READY=1`, `WATCHDOG=1`, `STOPPING=1`)
/// to `$NOTIFY_SOCKET` (`@` abstract Linux socket or filesystem Unix datagram path).
/// Returns `Ok(true)` when delivered, `Ok(false)` when `NOTIFY_SOCKET` is unset/empty.
pub fn sd_notify_state(state: &str) -> Result<bool, String> {
    if state.is_empty() {
        return Err("sd_notify state payload must not be empty".into());
    }
    let raw = match std::env::var_os("NOTIFY_SOCKET") {
        Some(v) if !v.is_empty() => v,
        _ => return Ok(false),
    };
    let bytes = raw.as_bytes();
    let sock = UnixDatagram::unbound()
        .map_err(|e| format!("sd_notify UnixDatagram::unbound failed: {e}"))?;

    if bytes.starts_with(b"@") {
        #[cfg(target_os = "linux")]
        {
            use std::os::linux::net::SocketAddrExt;
            use std::os::unix::net::SocketAddr;
            let addr = SocketAddr::from_abstract_name(&bytes[1..])
                .map_err(|e| format!("sd_notify invalid abstract NOTIFY_SOCKET: {e}"))?;
            sock.send_to_addr(state.as_bytes(), &addr)
                .map_err(|e| format!("sd_notify send_to_addr failed: {e}"))?;
            return Ok(true);
        }
        #[cfg(not(target_os = "linux"))]
        {
            return Err("abstract NOTIFY_SOCKET is only supported on Linux".into());
        }
    }

    let target = Path::new(&raw);
    sock.send_to(state.as_bytes(), target)
        .map_err(|e| format!("sd_notify send_to '{}' failed: {e}", target.display()))?;
    Ok(true)
}

/// RPC request envelope received on either `agent.sock` or `approve.sock`.
#[derive(Debug, Clone, PartialEq)]
pub enum GateRpcRequest {
    PingStatus,
    SubmitAction {
        session_id: String,
        packet: ActionPacket,
        approval: Option<ApprovalToken>,
        now_mono_ms: u64,
    },
    EvaluateAndRollback {
        tx_id: String,
        snapshot_id: String,
        session_id: String,
        model_num_layers: u32,
        cluster_tag: u32,
        outcome: ActionOutcomeTelemetry,
        hidden_post_norm: Vec<f32>,
        correction_dir: Vec<f32>,
    },
    IssueChallenge {
        session_id: String,
        packet: ActionPacket,
        now_mono_ms: u64,
        ttl_ms: u64,
    },
    /// Permitted ONLY on `approve.sock`; rejected with `PermissionDenied` (`EPERM`) on `agent.sock`.
    ListPendingChallenges,
    /// Permitted ONLY on `approve.sock`; rejected with `PermissionDenied` (`EPERM`) on `agent.sock`.
    ApproveAndSubmit {
        session_id: String,
        packet: ActionPacket,
        token: ApprovalToken,
        now_mono_ms: u64,
    },
    /// Permitted ONLY on `approve.sock`; rejected with `PermissionDenied` (`EPERM`) on `agent.sock`.
    InjectPhysicalEvdev {
        event: EvdevInputEvent,
    },
    /// Permitted ONLY on `approve.sock`; rejected with `PermissionDenied` (`EPERM`) on `agent.sock`.
    DaemonStop,
}

/// RPC response envelope returned by `saebyeok-gated --serve`.
#[derive(Debug, Clone, PartialEq)]
pub enum GateRpcResponse {
    StatusJson(String),
    ActionOutcome(Result<GateOutcome, String>),
    RollbackOutcome(Result<RollbackExecutionReceipt, String>),
    ChallengeIssued(Result<PendingApproval, String>),
    PendingChallenges(Vec<PendingApproval>),
    PreemptOutcome(PreemptEventReceipt),
    Stopping,
    Error(String),
}

/// Runtime configuration for [`run_gate_server`].
#[derive(Debug, Clone)]
pub struct GateServerConfig {
    pub sandbox_root: PathBuf,
    pub state_root: PathBuf,
    pub agent_sock: PathBuf,
    pub approve_sock: PathBuf,
    pub daemon_hmac_key: [u8; 32],
    pub quota_policy: QuotaPolicy,
    pub helper_bin: Option<PathBuf>,
    pub runtime_dir: Option<PathBuf>,
    pub wayland_display: String,
    pub socket_timeout: Duration,
    pub tick_interval: Duration,
    pub watchdog_interval: Duration,
    pub max_requests: Option<u64>,
    pub escalate_tainted_virt_wayland: bool,
}

impl GateServerConfig {
    #[must_use]
    pub fn new(
        sandbox_root: impl Into<PathBuf>,
        state_root: impl Into<PathBuf>,
        agent_sock: impl Into<PathBuf>,
        approve_sock: impl Into<PathBuf>,
        daemon_hmac_key: [u8; 32],
    ) -> Self {
        Self {
            sandbox_root: sandbox_root.into(),
            state_root: state_root.into(),
            agent_sock: agent_sock.into(),
            approve_sock: approve_sock.into(),
            daemon_hmac_key,
            quota_policy: QuotaPolicy::default(),
            helper_bin: None,
            runtime_dir: None,
            wayland_display: DEFAULT_VIRT_WAYLAND_DISPLAY.to_string(),
            socket_timeout: Duration::from_millis(GATE_IPC_DEFAULT_TIMEOUT_MS),
            tick_interval: Duration::from_millis(GATE_IPC_TICK_MS),
            watchdog_interval: Duration::from_millis(GATE_IPC_WATCHDOG_INTERVAL_MS),
            max_requests: None,
            escalate_tainted_virt_wayland: false,
        }
    }
}

/// Clean-shutdown summary returned by [`run_gate_server`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateServerSummary {
    pub daemon_pid: u32,
    pub agent_sock: String,
    pub approve_sock: String,
    pub requests_handled: u64,
    pub agent_requests: u64,
    pub approve_requests: u64,
    pub rejected_smuggling_attempts: u64,
    pub preemptions: u64,
    pub rollbacks: u64,
    pub seat0_uinput_opens: u64,
    pub helper_active: bool,
    pub wayland_display: String,
    pub evdev_watched_fds: u64,
    pub sd_notify_ready_sent: bool,
    pub sd_notify_watchdog_count: u64,
    pub sd_notify_stopping_sent: bool,
    pub stopped_cleanly: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motor::GuiMotorSpec;
    use saebyeok_contract::BoundedGuiOp;
    use std::io::Cursor;

    #[test]
    fn dhg1_frame_roundtrip_and_corruption_rejected() {
        let req = GateRpcRequest::SubmitAction {
            session_id: "sess-codec".into(),
            packet: ActionPacket::GuiMotorAct {
                spec: GuiMotorSpec::virt_wayland(
                    DEFAULT_VIRT_WAYLAND_DISPLAY,
                    vec![
                        BoundedGuiOp::PointerMove { x_px: 320, y_px: 240 },
                        BoundedGuiOp::ButtonClick {
                            button: 1,
                            x_px: 320,
                            y_px: 240,
                        },
                        BoundedGuiOp::KeyTap { keycode: 30 },
                        BoundedGuiOp::ReleaseAll,
                    ],
                ),
            },
            approval: None,
            now_mono_ms: 42_000,
        };
        let payload = encode_rpc_request(&req).expect("encode req");
        let mut wire = Vec::new();
        write_ipc_frame(&mut wire, &payload).expect("write frame");
        assert_eq!(&wire[0..4], b"DHG1");

        let decoded_bytes = read_ipc_frame(&mut Cursor::new(&wire)).expect("read frame");
        let decoded_req = decode_rpc_request(&decoded_bytes).expect("decode req");
        assert_eq!(decoded_req, req);

        let mut corrupted = wire.clone();
        corrupted[10] ^= 0xFF;
        assert!(read_ipc_frame(&mut Cursor::new(&corrupted)).is_err());

        let too_big = vec![0xABu8; GATE_IPC_MAX_PAYLOAD_BYTES + 1];
        assert!(write_ipc_frame(&mut Vec::new(), &too_big).is_err());
    }

    #[test]
    fn sd_notify_state_empty_rejected_and_unset_returns_false() {
        assert!(sd_notify_state("").is_err());
        if std::env::var_os("NOTIFY_SOCKET").is_none() {
            assert_eq!(sd_notify_state("READY=1").unwrap(), false);
        }
    }
}
