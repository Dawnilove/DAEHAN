// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Typed CRC32C-framed RPC client (`GateSocketClient`) bound to `agent.sock` or `approve.sock`.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::cfg::ActionPacket;
use crate::channel::{
    AgentChannel, ApprovalToken, ApproveChannel, ChannelKind, PendingApproval,
};
use crate::gate::GateOutcome;
use crate::motor::{ActionOutcomeTelemetry, EvdevInputEvent, PreemptEventReceipt};

use super::codec::{decode_rpc_response, encode_rpc_request};
use super::frame::{read_ipc_frame, write_ipc_frame};
use super::transport::{verify_endpoint_ready, EndpointStream};
use super::{GateRpcRequest, GateRpcResponse, RollbackExecutionReceipt};

/// Typed CRC32C-framed RPC client bound to either `agent.sock` or `approve.sock`.
#[derive(Debug, Clone)]
pub struct GateSocketClient {
    channel: ChannelKind,
    endpoint_path: PathBuf,
    timeout: Duration,
}

impl GateSocketClient {
    /// Connects a typed client to the unprivileged `agent.sock` endpoint.
    pub fn connect_agent(path: impl AsRef<Path>, timeout: Duration) -> Result<Self, String> {
        let p = path.as_ref();
        let _ = AgentChannel::with_path(p.to_string_lossy().into_owned())
            .map_err(|e| e.to_string())?;
        verify_endpoint_ready(p)?;
        Ok(Self {
            channel: ChannelKind::AgentSock,
            endpoint_path: p.to_path_buf(),
            timeout,
        })
    }

    /// Connects a typed client to the privileged operator `approve.sock` endpoint.
    pub fn connect_approve(path: impl AsRef<Path>, timeout: Duration) -> Result<Self, String> {
        let p = path.as_ref();
        let _ = ApproveChannel::new(p.to_string_lossy().into_owned(), [0u8; 32])
            .map_err(|e| e.to_string())?;
        verify_endpoint_ready(p)?;
        Ok(Self {
            channel: ChannelKind::ApproveSock,
            endpoint_path: p.to_path_buf(),
            timeout,
        })
    }

    #[must_use]
    pub const fn channel_kind(&self) -> ChannelKind {
        self.channel
    }

    #[must_use]
    pub fn endpoint_path(&self) -> &Path {
        &self.endpoint_path
    }

    /// Sends one `DHG1` CRC32C-framed [`GateRpcRequest`] and decodes [`GateRpcResponse`].
    pub fn send_request(&mut self, req: &GateRpcRequest) -> Result<GateRpcResponse, String> {
        let payload = encode_rpc_request(req)?;
        let mut stream = EndpointStream::connect(&self.endpoint_path, self.timeout)?;
        write_ipc_frame(&mut stream, &payload)?;
        let resp_bytes = read_ipc_frame(&mut stream)?;
        decode_rpc_response(&resp_bytes)
    }

    pub fn ping_status(&mut self) -> Result<String, String> {
        match self.send_request(&GateRpcRequest::PingStatus)? {
            GateRpcResponse::StatusJson(s) => Ok(s),
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected PingStatus response: {other:?}")),
        }
    }

    pub fn submit_action(
        &mut self,
        session_id: impl Into<String>,
        packet: ActionPacket,
        approval: Option<ApprovalToken>,
        now_mono_ms: u64,
    ) -> Result<GateOutcome, String> {
        let req = GateRpcRequest::SubmitAction {
            session_id: session_id.into(),
            packet,
            approval,
            now_mono_ms,
        };
        match self.send_request(&req)? {
            GateRpcResponse::ActionOutcome(res) => res,
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected SubmitAction response: {other:?}")),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_and_rollback(
        &mut self,
        tx_id: impl Into<String>,
        snapshot_id: impl Into<String>,
        session_id: impl Into<String>,
        model_num_layers: u32,
        cluster_tag: u32,
        outcome: ActionOutcomeTelemetry,
        hidden_post_norm: Vec<f32>,
        correction_dir: Vec<f32>,
    ) -> Result<RollbackExecutionReceipt, String> {
        let req = GateRpcRequest::EvaluateAndRollback {
            tx_id: tx_id.into(),
            snapshot_id: snapshot_id.into(),
            session_id: session_id.into(),
            model_num_layers,
            cluster_tag,
            outcome,
            hidden_post_norm,
            correction_dir,
        };
        match self.send_request(&req)? {
            GateRpcResponse::RollbackOutcome(res) => res,
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected EvaluateAndRollback response: {other:?}")),
        }
    }

    pub fn issue_challenge(
        &mut self,
        session_id: impl Into<String>,
        packet: ActionPacket,
        now_mono_ms: u64,
        ttl_ms: u64,
    ) -> Result<PendingApproval, String> {
        let req = GateRpcRequest::IssueChallenge {
            session_id: session_id.into(),
            packet,
            now_mono_ms,
            ttl_ms,
        };
        match self.send_request(&req)? {
            GateRpcResponse::ChallengeIssued(res) => res,
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected IssueChallenge response: {other:?}")),
        }
    }

    pub fn list_pending_challenges(&mut self) -> Result<Vec<PendingApproval>, String> {
        match self.send_request(&GateRpcRequest::ListPendingChallenges)? {
            GateRpcResponse::PendingChallenges(items) => Ok(items),
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!(
                "unexpected ListPendingChallenges response: {other:?}"
            )),
        }
    }

    pub fn approve_and_submit(
        &mut self,
        session_id: impl Into<String>,
        packet: ActionPacket,
        token: ApprovalToken,
        now_mono_ms: u64,
    ) -> Result<GateOutcome, String> {
        let req = GateRpcRequest::ApproveAndSubmit {
            session_id: session_id.into(),
            packet,
            token,
            now_mono_ms,
        };
        match self.send_request(&req)? {
            GateRpcResponse::ActionOutcome(res) => res,
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected ApproveAndSubmit response: {other:?}")),
        }
    }

    pub fn inject_physical_evdev(
        &mut self,
        event: EvdevInputEvent,
    ) -> Result<PreemptEventReceipt, String> {
        let req = GateRpcRequest::InjectPhysicalEvdev { event };
        match self.send_request(&req)? {
            GateRpcResponse::PreemptOutcome(rec) => Ok(rec),
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected InjectPhysicalEvdev response: {other:?}")),
        }
    }

    pub fn request_stop(&mut self) -> Result<(), String> {
        match self.send_request(&GateRpcRequest::DaemonStop)? {
            GateRpcResponse::Stopping => Ok(()),
            GateRpcResponse::Error(e) => Err(e),
            other => Err(format!("unexpected DaemonStop response: {other:?}")),
        }
    }
}
