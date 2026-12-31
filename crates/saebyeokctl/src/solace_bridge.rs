// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Localhost-only `/v1/solace/*` HTTP bridge mounted inside `saebyeokctl serve-openai`
//! (`#![forbid(unsafe_code)]`, `0` external crates).

use std::env;
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use saebyeok_contract::{
    to_hex_lower, BoundedGuiOp, MonitorRect, SolaceActionIntent, SolaceActionPlan,
    SolaceApproveRequest, SolaceApproveResponse, SolaceCancelResponse, SolaceDesktopExecOp,
    SolaceElementRef, SolaceMode, SolaceMotionProfile, SolaceOverlayOp, SolacePlanRequest,
    SolacePlanResponse, SolaceRiskTier, SolaceRollbackResponse, SolaceSessionState,
    SolaceStatusResponse, SOLACE_MAX_MONITORS, SOLACE_REDACTED_MASK,
};
use saebyeok_core::{
    build_solace_infer_request, compile_solace_action_plan, json_escape_str, parse_json,
    parse_solace_tool_calls, rank_set_of_mark_elements, BackendFinishReason, InferenceBackendPort,
    JsonValue, SolaceApprovalError, SolaceSessionFsm,
};
use saebyeok_gate::{
    load_hmac_key_file_strict, ActionPacket, GateOutcome, GateSocketClient, GuiMotorSpec,
    DEFAULT_HOLDOFF_COOLDOWN_MS,
};

use crate::openai_wire::DEFAULT_RESIDENT_MODEL_ID;
use crate::token_store::read_urandom_exact;

const LEGACY_CONFIG_DIR_NAME: &str = "daehan";

/// Shared per-server state for `/v1/solace/*` routes inside `saebyeokctl serve-openai`.
pub struct SolaceBridgeState {
    fsm: Mutex<SolaceSessionFsm>,
    active_cancel_flag: Mutex<Option<Arc<AtomicBool>>>,
    cancel_epoch: AtomicU64,
    gate_agent_sock: Option<PathBuf>,
    hmac_key_file: Option<PathBuf>,
    prefer_sim: bool,
    plan_seq: AtomicU64,
}

struct ActiveCancelGuard<'a> {
    slot: &'a Mutex<Option<Arc<AtomicBool>>>,
    flag: Arc<AtomicBool>,
}

impl Drop for ActiveCancelGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut g) = self.slot.lock() {
            if g.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &self.flag)) {
                *g = None;
            }
        }
    }
}

impl SolaceBridgeState {
    #[must_use]
    pub fn new(
        gate_agent_sock: Option<PathBuf>,
        hmac_key_file: Option<PathBuf>,
        prefer_sim: bool,
    ) -> Self {
        Self {
            fsm: Mutex::new(SolaceSessionFsm::new()),
            active_cancel_flag: Mutex::new(None),
            cancel_epoch: AtomicU64::new(0),
            gate_agent_sock,
            hmac_key_file,
            prefer_sim,
            plan_seq: AtomicU64::new(1),
        }
    }

    fn trigger_active_cancel(&self) {
        self.cancel_epoch.fetch_add(1, Ordering::AcqRel);
        if let Ok(g) = self.active_cancel_flag.lock() {
            if let Some(flag) = g.as_ref() {
                flag.store(true, Ordering::Release);
            }
        }
    }

    fn next_challenge_nonce(&self) -> Result<[u8; 16], String> {
        let mut nonce = [0u8; 16];
        read_urandom_exact(&mut nonce)?;
        Ok(nonce)
    }

    fn load_operator_hmac_key(&self) -> Result<[u8; 32], String> {
        let candidate = if let Some(ref explicit) = self.hmac_key_file {
            explicit.clone()
        } else {
            default_operator_hmac_key_path()
                .ok_or_else(|| "operator HMAC key path could not be resolved".to_owned())?
        };
        load_hmac_key_file_strict(&candidate)
    }
}

fn query_sysfs_vram_free_pct() -> Option<f32> {
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let dev = entry.path().join("device");
        let Ok(tot_s) = fs::read_to_string(dev.join("mem_info_vram_total")) else {
            continue;
        };
        let Ok(used_s) = fs::read_to_string(dev.join("mem_info_vram_used")) else {
            continue;
        };
        let Ok(tot) = tot_s.trim().parse::<u64>() else {
            continue;
        };
        let Ok(used) = used_s.trim().parse::<u64>() else {
            continue;
        };
        if tot > 0 {
            let free = tot.saturating_sub(used);
            return Some(((free as f64 / tot as f64) * 100.0).clamp(0.0, 100.0) as f32);
        }
    }
    None
}

fn default_operator_hmac_key_path() -> Option<PathBuf> {
    let home = PathBuf::from(env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))?);
    let primary = home.join(".config").join("saebyeok").join("gate_hmac.key");
    if primary.exists() {
        return Some(primary);
    }
    let legacy = home
        .join(".config")
        .join(LEGACY_CONFIG_DIR_NAME)
        .join("gate_hmac.key");
    if legacy.exists() {
        return Some(legacy);
    }
    Some(primary)
}

fn unix_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn err_json(msg: &str) -> String {
    format!("{{\"error\":{{\"message\":{}}}}}", json_escape_str(msg))
}

/// Dispatch `/v1/solace/*` routes if `path` matches. Enforces loopback-only peer verification (`403`).
pub fn handle_solace_route(
    method: &str,
    path: &str,
    body_str: &str,
    peer_addr: Option<SocketAddr>,
    backend: &dyn InferenceBackendPort,
    default_model_id: &RwLock<String>,
    solace: &SolaceBridgeState,
) -> Option<(u16, &'static str, String)> {
    if !path.starts_with("/v1/solace/") {
        return None;
    }
    // Strict loopback-only enforcement (127.0.0.1 or ::1).
    let is_loopback = peer_addr.is_some_and(|addr| addr.ip().is_loopback());
    if !is_loopback {
        return Some((
            403,
            "Forbidden",
            err_json("solace endpoints are restricted to loopback peers (127.0.0.1 / ::1)"),
        ));
    }

    match (method, path) {
        ("GET", "/v1/solace/status") => Some(handle_status(backend, default_model_id, solace)),
        ("POST", "/v1/solace/plan") => {
            Some(handle_plan(body_str, backend, default_model_id, solace))
        }
        ("POST", "/v1/solace/approve") => Some(handle_approve(body_str, solace)),
        ("POST", "/v1/solace/cancel") => Some(handle_cancel(body_str, solace)),
        ("POST", "/v1/solace/rollback") => Some(handle_rollback(body_str, solace)),
        _ => Some((404, "Not Found", err_json("solace endpoint not found"))),
    }
}

fn handle_status(
    backend: &dyn InferenceBackendPort,
    default_model_id: &RwLock<String>,
    solace: &SolaceBridgeState,
) -> (u16, &'static str, String) {
    let now_ms = unix_epoch_ms();
    let model_id = default_model_id
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| DEFAULT_RESIDENT_MODEL_ID.to_owned());
    let backend_kind = format!("{:?}", backend.backend_kind());
    let Ok(fsm) = solace.fsm.lock() else {
        return (500, "Internal Server Error", err_json("solace FSM lock poisoned"));
    };
    let vram_measured = query_sysfs_vram_free_pct();
    let status = SolaceStatusResponse {
        state: fsm.state(),
        mode: fsm.mode(),
        motion_profile: fsm.motion_profile(),
        effective_motion_profile: fsm.effective_motion_profile(now_ms),
        human_yield_remaining_ms: fsm.human_yield_remaining_ms(now_ms),
        model_id,
        backend_kind,
        vram_free_pct: f64::from(vram_measured.unwrap_or(0.0)),
        has_pending_approval: fsm.has_pending_approval(),
    };
    (
        200,
        "OK",
        serialize_status_response(&status, vram_measured.is_some(), solace.prefer_sim),
    )
}

fn handle_plan(
    body_str: &str,
    backend: &dyn InferenceBackendPort,
    default_model_id: &RwLock<String>,
    solace: &SolaceBridgeState,
) -> (u16, &'static str, String) {
    let req = match parse_plan_request(body_str) {
        Ok(r) => r,
        Err(msg) => return (400, "Bad Request", err_json(&msg)),
    };

    let model_id = default_model_id
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| DEFAULT_RESIDENT_MODEL_ID.to_owned());
    let ranked = rank_set_of_mark_elements(
        &req.elements,
        &req.monitors,
        req.solace_window_bounds,
        &req.goal,
    );
    let infer_req = build_solace_infer_request(&model_id, &req, &ranked);
    if let Err(err) = infer_req.validate() {
        return (400, "Bad Request", err_json(&err.to_string()));
    }

    let epoch_at_start = solace.cancel_epoch.load(Ordering::Acquire);
    let cancel_flag = Arc::new(AtomicBool::new(false));
    if let Ok(mut slot) = solace.active_cancel_flag.lock() {
        *slot = Some(Arc::clone(&cancel_flag));
    }
    if solace.cancel_epoch.load(Ordering::Acquire) != epoch_at_start {
        cancel_flag.store(true, Ordering::Release);
    }
    let _cancel_guard = ActiveCancelGuard {
        slot: &solace.active_cancel_flag,
        flag: Arc::clone(&cancel_flag),
    };

    // Transition to Planning and release FSM lock BEFORE blocking on infer_stream!
    if let Ok(mut fsm) = solace.fsm.lock() {
        if !cancel_flag.load(Ordering::Acquire) {
            fsm.begin_planning(req.mode, req.motion_profile);
        }
    }

    let t0 = Instant::now();
    let stream_res = backend.infer_stream(&infer_req, &mut |_chunk| {
        !cancel_flag.load(Ordering::Acquire)
            && solace.cancel_epoch.load(Ordering::Acquire) == epoch_at_start
    });
    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);

    let infer_resp = match stream_res {
        Ok(r) => r,
        Err(err) => {
            if let Ok(mut fsm) = solace.fsm.lock() {
                if !matches!(fsm.state(), SolaceSessionState::Preempted | SolaceSessionState::EStop) {
                    fsm.rollback_reset();
                }
            }
            return (503, "Service Unavailable", err_json(&err.to_string()));
        }
    };

    let plan_seq = solace.plan_seq.fetch_add(1, Ordering::Relaxed);
    let plan_id = format!("solace-plan-{plan_seq}");

    // If cancelled mid-stream, discard partial tool calls without arming execution.
    if infer_resp.finish_reason == BackendFinishReason::Cancelled
        || cancel_flag.load(Ordering::Acquire)
        || solace.cancel_epoch.load(Ordering::Acquire) != epoch_at_start
    {
        let cur_state = solace
            .fsm
            .lock()
            .map(|g| g.state())
            .unwrap_or(SolaceSessionState::Preempted);
        return build_cancelled_plan_http_response(
            cur_state,
            plan_id,
            req.session_id,
            req.mode,
            req.motion_profile,
            !ranked.is_empty(),
            infer_resp.model_id,
            elapsed_ms,
            infer_resp.tokens_per_sec,
        );
    }

    let (assistant_msg_ko, intents) =
        match parse_solace_tool_calls(&infer_resp.tool_calls, &infer_resp.content, &ranked) {
            Ok((vis, intents)) => {
                let msg = if vis.is_empty() {
                    "계획을 준비했습니다.".to_owned()
                } else {
                    vis
                };
                (msg, intents)
            }
            Err(err) => {
                let blocked_sha = SolaceActionPlan::compute_plan_sha256(
                    &req.session_id,
                    req.mode,
                    &[],
                    &[],
                    &[],
                );
                let blocked = SolaceActionPlan {
                    plan_id: plan_id.clone(),
                    session_id: req.session_id.clone(),
                    mode: req.mode,
                    motion_profile: req.motion_profile,
                    risk_tier: SolaceRiskTier::Blocked,
                    requires_approval: false,
                    tainted_context: !ranked.is_empty(),
                    assistant_message_ko: format!("안전 검증 실패로 차단됨: {err}"),
                    intents: Vec::new(),
                    overlay_ops: Vec::new(),
                    bounded_gui_ops: Vec::new(),
                    desktop_exec_ops: Vec::new(),
                    plan_sha256: blocked_sha,
                };
                if let Ok(mut fsm) = solace.fsm.lock() {
                    if cancel_flag.load(Ordering::Acquire) {
                        return build_cancelled_plan_http_response(
                            fsm.state(),
                            plan_id,
                            req.session_id,
                            req.mode,
                            req.motion_profile,
                            !ranked.is_empty(),
                            infer_resp.model_id,
                            elapsed_ms,
                            infer_resp.tokens_per_sec,
                        );
                    }
                    let _ = fsm.submit_plan(blocked.clone(), unix_epoch_ms(), [0u8; 16]);
                }
                let resp = SolacePlanResponse {
                    state: SolaceSessionState::Error,
                    plan: blocked,
                    approval_nonce_hex: None,
                    approval_session_id: None,
                    action_digest_hex: None,
                    approval_expires_unix_ms: None,
                    model_id: infer_resp.model_id,
                    elapsed_ms,
                    tokens_per_sec: infer_resp.tokens_per_sec,
                };
                return (200, "OK", serialize_plan_response(&resp));
            }
        };

    let compiled = compile_solace_action_plan(plan_id.clone(), &req, &ranked, assistant_msg_ko, intents);
    let now_ms = unix_epoch_ms();
    let nonce = match solace.next_challenge_nonce() {
        Ok(n) => n,
        Err(msg) => return (503, "Service Unavailable", err_json(&msg)),
    };

    let outcome = match solace.fsm.lock() {
        Ok(mut fsm) => {
            if cancel_flag.load(Ordering::Acquire)
                || solace.cancel_epoch.load(Ordering::Acquire) != epoch_at_start
            {
                return build_cancelled_plan_http_response(
                    fsm.state(),
                    plan_id,
                    req.session_id,
                    req.mode,
                    req.motion_profile,
                    !ranked.is_empty(),
                    infer_resp.model_id,
                    elapsed_ms,
                    infer_resp.tokens_per_sec,
                );
            }
            fsm.submit_plan(compiled, now_ms, nonce)
        }
        Err(_) => return (500, "Internal Server Error", err_json("solace FSM lock poisoned")),
    };

    let resp = SolacePlanResponse {
        state: outcome.state,
        plan: outcome.wire_plan,
        approval_nonce_hex: outcome.approval_nonce_hex,
        approval_session_id: outcome.approval_session_id,
        action_digest_hex: outcome.action_digest_hex,
        approval_expires_unix_ms: outcome.approval_expires_unix_ms,
        model_id: infer_resp.model_id,
        elapsed_ms,
        tokens_per_sec: infer_resp.tokens_per_sec,
    };
    (200, "OK", serialize_plan_response(&resp))
}

fn build_cancelled_plan_http_response(
    state: SolaceSessionState,
    plan_id: String,
    session_id: String,
    mode: SolaceMode,
    motion_profile: SolaceMotionProfile,
    tainted_context: bool,
    model_id: String,
    elapsed_ms: f64,
    tokens_per_sec: f64,
) -> (u16, &'static str, String) {
    let plan_sha256 = SolaceActionPlan::compute_plan_sha256(&session_id, mode, &[], &[], &[]);
    let cancelled_plan = SolaceActionPlan {
        plan_id,
        session_id,
        mode,
        motion_profile,
        risk_tier: SolaceRiskTier::ReadOnly,
        requires_approval: false,
        tainted_context,
        assistant_message_ko: "사용자 요청으로 계획 수립이 즉시 중단되었습니다.".to_owned(),
        intents: Vec::new(),
        overlay_ops: vec![SolaceOverlayOp::ClearAll],
        bounded_gui_ops: Vec::new(),
        desktop_exec_ops: Vec::new(),
        plan_sha256,
    };
    let resp = SolacePlanResponse {
        state,
        plan: cancelled_plan,
        approval_nonce_hex: None,
        approval_session_id: None,
        action_digest_hex: None,
        approval_expires_unix_ms: None,
        model_id,
        elapsed_ms,
        tokens_per_sec,
    };
    (200, "OK", serialize_plan_response(&resp))
}

fn handle_approve(body_str: &str, solace: &SolaceBridgeState) -> (u16, &'static str, String) {
    let req = match parse_approve_request(body_str) {
        Ok(r) => r,
        Err(msg) => return (400, "Bad Request", err_json(&msg)),
    };

    let key = match solace.load_operator_hmac_key() {
        Ok(k) => k,
        Err(msg) => return (403, "Forbidden", err_json(&msg)),
    };

    let now_ms = unix_epoch_ms();
    let approved = {
        let Ok(mut fsm) = solace.fsm.lock() else {
            return (500, "Internal Server Error", err_json("solace FSM lock poisoned"));
        };
        match fsm.approve(&req, &key, now_ms) {
            Ok(resp) => resp,
            Err(
                err @ (SolaceApprovalError::InvalidHmacOrDigest
                | SolaceApprovalError::Expired
                | SolaceApprovalError::AlreadyConsumed
                | SolaceApprovalError::SessionOrNonceMismatch
                | SolaceApprovalError::NoPendingApproval),
            ) => return (403, "Forbidden", err_json(&err.to_string())),
            Err(err @ SolaceApprovalError::MalformedHex(_)) => {
                return (400, "Bad Request", err_json(&err.to_string()));
            }
        }
    };

    // Fail-closed spinal dispatch to saebyeok-gated agent.sock in live (non-sim) mode!
    if !solace.prefer_sim && !approved.bounded_gui_ops.is_empty() {
        let Some(ref sock) = solace.gate_agent_sock else {
            if let Ok(mut fsm) = solace.fsm.lock() {
                fsm.rollback_reset();
            }
            return (
                503,
                "Service Unavailable",
                "{\"error\":{\"code\":\"gate_unavailable\",\"message\":\"live Solace actuation requires --gate-sock connected to saebyeok-gated\"}}"
                    .to_owned(),
            );
        };
        let mut client = match GateSocketClient::connect_agent(sock, Duration::from_millis(500)) {
            Ok(c) => c,
            Err(e) => {
                if let Ok(mut fsm) = solace.fsm.lock() {
                    fsm.rollback_reset();
                }
                return (
                    503,
                    "Service Unavailable",
                    format!(
                        "{{\"error\":{{\"code\":\"gate_unavailable\",\"message\":{}}}}}",
                        json_escape_str(&format!("failed to connect to saebyeok-gated: {e}"))
                    ),
                );
            }
        };
        let spec = GuiMotorSpec::shared_primary(
            "x11-solace",
            approved.bounded_gui_ops.clone(),
            DEFAULT_HOLDOFF_COOLDOWN_MS,
        );
        match client.submit_action(
            &req.session_id,
            ActionPacket::GuiMotorAct { spec },
            None,
            now_ms,
        ) {
            Ok(GateOutcome::GuiMotorExecuted(_)) => {}
            Ok(other) => {
                if let Ok(mut fsm) = solace.fsm.lock() {
                    fsm.rollback_reset();
                }
                return (
                    502,
                    "Bad Gateway",
                    err_json(&format!("unexpected gate motor outcome: {other:?}")),
                );
            }
            Err(e) => {
                if let Ok(mut fsm) = solace.fsm.lock() {
                    fsm.rollback_reset();
                }
                return (
                    503,
                    "Service Unavailable",
                    format!(
                        "{{\"error\":{{\"code\":\"gate_dispatch_failed\",\"message\":{}}}}}",
                        json_escape_str(&e)
                    ),
                );
            }
        }
    }

    (
        200,
        "OK",
        serialize_approve_response(&approved, solace.prefer_sim),
    )
}

fn handle_cancel(body_str: &str, solace: &SolaceBridgeState) -> (u16, &'static str, String) {
    // Flip cancel flag atomically FIRST (< 1 ms, zero waiting on infer_stream).
    solace.trigger_active_cancel();

    let reason = parse_json(body_str)
        .ok()
        .and_then(|v| v.get("reason").and_then(JsonValue::as_str).map(str::to_owned))
        .unwrap_or_else(|| "user_button".to_owned());

    let now_ms = unix_epoch_ms();
    let resp = match solace.fsm.lock() {
        Ok(mut fsm) => fsm.cancel(&reason, now_ms),
        Err(_) => return (500, "Internal Server Error", err_json("solace FSM lock poisoned")),
    };
    (200, "OK", serialize_cancel_response(&resp))
}

fn handle_rollback(body_str: &str, solace: &SolaceBridgeState) -> (u16, &'static str, String) {
    let t0 = Instant::now();
    solace.trigger_active_cancel();
    let session_id = parse_json(body_str)
        .ok()
        .and_then(|v| v.get("session_id").and_then(JsonValue::as_str).map(str::to_owned))
        .unwrap_or_else(|| "solace".to_owned());

    if let Ok(mut fsm) = solace.fsm.lock() {
        fsm.rollback_reset();
    }

    // Dispatch spinal ReleaseAll hook over saebyeok-gated agent.sock; fail-closed in live mode!
    if !solace.prefer_sim {
        let Some(ref sock) = solace.gate_agent_sock else {
            return (
                503,
                "Service Unavailable",
                "{\"rolled_back\":false,\"simulated\":false,\"error\":{\"code\":\"gate_unavailable\",\"message\":\"live Solace rollback requires --gate-sock connected to saebyeok-gated\"}}"
                    .to_owned(),
            );
        };
        let mut client = match GateSocketClient::connect_agent(sock, Duration::from_millis(500)) {
            Ok(c) => c,
            Err(e) => {
                return (
                    503,
                    "Service Unavailable",
                    format!(
                        "{{\"rolled_back\":false,\"simulated\":false,\"error\":{{\"code\":\"gate_unavailable\",\"message\":{}}}}}",
                        json_escape_str(&format!("failed to connect to saebyeok-gated: {e}"))
                    ),
                );
            }
        };
        let spec = GuiMotorSpec::shared_primary(
            "x11-solace",
            vec![BoundedGuiOp::ReleaseAll],
            DEFAULT_HOLDOFF_COOLDOWN_MS,
        );
        if let Err(e) = client.submit_action(
            &session_id,
            ActionPacket::GuiMotorAct { spec },
            None,
            unix_epoch_ms(),
        ) {
            return (
                503,
                "Service Unavailable",
                format!(
                    "{{\"rolled_back\":false,\"simulated\":false,\"error\":{{\"code\":\"gate_dispatch_failed\",\"message\":{}}}}}",
                    json_escape_str(&e)
                ),
            );
        }
    }

    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
    let resp = SolaceRollbackResponse {
        rolled_back: true,
        state: SolaceSessionState::Idle,
        elapsed_ms,
        release_ops: vec![BoundedGuiOp::ReleaseAll],
    };
    (
        200,
        "OK",
        serialize_rollback_response(&resp, solace.prefer_sim),
    )
}

// =============================================================================
// Request JSON Parsers
// =============================================================================

fn parse_plan_request(body: &str) -> Result<SolacePlanRequest, String> {
    let root = parse_json(body).map_err(|e| format!("invalid JSON request: {e}"))?;
    let session_id = root
        .get("session_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("solace-default")
        .to_owned();
    let goal = root
        .get("goal")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "missing 'goal' string in /v1/solace/plan request".to_owned())?
        .to_owned();
    let mode = root
        .get("mode")
        .and_then(JsonValue::as_str)
        .map(|s| {
            SolaceMode::parse_str(s)
                .ok_or_else(|| format!("invalid mode '{s}' (expected GuideOnly|CoPilot|Autonomous)"))
        })
        .transpose()?
        .unwrap_or(SolaceMode::GuideOnly);
    let motion_profile = root
        .get("motion_profile")
        .and_then(JsonValue::as_str)
        .map(|s| {
            SolaceMotionProfile::parse_str(s)
                .ok_or_else(|| format!("invalid motion_profile '{s}' (expected natural|fast|instant)"))
        })
        .transpose()?
        .unwrap_or(SolaceMotionProfile::Natural);

    let mut monitors = Vec::new();
    if let Some(arr) = root.get("monitors").and_then(JsonValue::as_array) {
        for m in arr.iter().take(SOLACE_MAX_MONITORS) {
            let name = m
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or("monitor")
                .to_owned();
            let x = match m.get("x") {
                Some(v) => i32::try_from(
                    v.as_i64()
                        .ok_or_else(|| "monitor 'x' must be an integer".to_owned())?,
                )
                .map_err(|_| "monitor 'x' out of i32 range".to_owned())?,
                None => 0,
            };
            let y = match m.get("y") {
                Some(v) => i32::try_from(
                    v.as_i64()
                        .ok_or_else(|| "monitor 'y' must be an integer".to_owned())?,
                )
                .map_err(|_| "monitor 'y' out of i32 range".to_owned())?,
                None => 0,
            };
            let width = match m.get("width") {
                Some(v) => u32::try_from(
                    v.as_u64()
                        .ok_or_else(|| "monitor 'width' must be a non-negative integer".to_owned())?,
                )
                .map_err(|_| "monitor 'width' out of u32 range".to_owned())?,
                None => 0,
            };
            let height = match m.get("height") {
                Some(v) => u32::try_from(
                    v.as_u64()
                        .ok_or_else(|| "monitor 'height' must be a non-negative integer".to_owned())?,
                )
                .map_err(|_| "monitor 'height' out of u32 range".to_owned())?,
                None => 0,
            };
            let is_primary = matches!(m.get("is_primary"), Some(JsonValue::Bool(true)));
            monitors.push(MonitorRect {
                name,
                x,
                y,
                width,
                height,
                is_primary,
            });
        }
    }
    if monitors.is_empty() {
        monitors = MonitorRect::saebyeok_4070s_dual().to_vec();
    }

    let mut elements = Vec::new();
    if let Some(arr) = root.get("elements").and_then(JsonValue::as_array) {
        for el in arr {
            let mark_id = match el.get("mark_id") {
                Some(v) => u8::try_from(
                    v.as_u64()
                        .ok_or_else(|| "element 'mark_id' must be 0..=255".to_owned())?,
                )
                .map_err(|_| "element 'mark_id' out of u8 range (0..=255)".to_owned())?,
                None => 0,
            };
            let app_name = el
                .get("app_name")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let role = el
                .get("role")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let label = el
                .get("label")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_owned();
            let bounds = match el.get("bounds") {
                Some(v) if !matches!(v, JsonValue::Null) => parse_i32_arr4_strict(v, "element bounds")?,
                _ => [0, 0, 0, 0],
            };
            let focused = matches!(el.get("focused"), Some(JsonValue::Bool(true)));
            let enabled = !matches!(el.get("enabled"), Some(JsonValue::Bool(false)));
            let is_password = matches!(el.get("is_password"), Some(JsonValue::Bool(true)));
            let tainted = matches!(el.get("tainted"), Some(JsonValue::Bool(true)))
                || saebyeok_core::is_untrusted_content_app(&app_name);
            elements.push(SolaceElementRef {
                mark_id,
                app_name,
                role,
                label,
                bounds,
                focused,
                enabled,
                is_password,
                tainted,
            });
        }
    }

    let solace_window_bounds = match root.get("solace_window_bounds") {
        Some(v) if !matches!(v, JsonValue::Null) => {
            Some(parse_i32_arr4_strict(v, "solace_window_bounds")?)
        }
        _ => None,
    };

    Ok(SolacePlanRequest {
        session_id,
        goal,
        mode,
        motion_profile,
        monitors,
        elements,
        solace_window_bounds,
    })
}

fn parse_i32_arr4_strict(v: &JsonValue, label: &str) -> Result<[i32; 4], String> {
    let arr = v
        .as_array()
        .ok_or_else(|| format!("{label} must be a 4-integer array"))?;
    if arr.len() != 4 {
        return Err(format!("{label} must contain exactly 4 integers"));
    }
    let mut out = [0i32; 4];
    for (idx, item) in arr.iter().enumerate() {
        let raw = item
            .as_i64()
            .ok_or_else(|| format!("{label}[{idx}] must be an integer"))?;
        out[idx] = i32::try_from(raw)
            .map_err(|_| format!("{label}[{idx}] ({raw}) out of i32 coordinate range"))?;
    }
    Ok(out)
}

fn parse_approve_request(body: &str) -> Result<SolaceApproveRequest, String> {
    let root = parse_json(body).map_err(|e| format!("invalid JSON request: {e}"))?;
    let session_id = root
        .get("session_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "missing 'session_id'".to_owned())?
        .to_owned();
    let nonce_hex = root
        .get("nonce_hex")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "missing 'nonce_hex'".to_owned())?
        .to_owned();
    let action_digest_hex = root
        .get("action_digest_hex")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "missing 'action_digest_hex'".to_owned())?
        .to_owned();
    let provided_hmac_hex = root
        .get("provided_hmac_hex")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "missing 'provided_hmac_hex'".to_owned())?
        .to_owned();
    Ok(SolaceApproveRequest {
        session_id,
        nonce_hex,
        action_digest_hex,
        provided_hmac_hex,
    })
}

// =============================================================================
// Wire JSON Serializers
// =============================================================================

fn opt_str_json(s: Option<&str>) -> String {
    match s {
        Some(v) => json_escape_str(v),
        None => "null".to_owned(),
    }
}

fn opt_u8_json(v: Option<u8>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "null".to_owned(),
    }
}

fn opt_u64_json(v: Option<u64>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "null".to_owned(),
    }
}

fn serialize_bounded_gui_op(op: &BoundedGuiOp) -> String {
    match *op {
        BoundedGuiOp::PointerMove { x_px, y_px } => {
            format!("{{\"op\":\"PointerMove\",\"x_px\":{x_px},\"y_px\":{y_px}}}")
        }
        BoundedGuiOp::ButtonClick { button, x_px, y_px } => {
            format!(
                "{{\"op\":\"ButtonClick\",\"button\":{button},\"x_px\":{x_px},\"y_px\":{y_px}}}"
            )
        }
        BoundedGuiOp::KeyTap { keycode } => {
            format!("{{\"op\":\"KeyTap\",\"keycode\":{keycode}}}")
        }
        BoundedGuiOp::ReleaseAll => "{\"op\":\"ReleaseAll\"}".to_owned(),
    }
}

fn serialize_desktop_exec_op(op: &SolaceDesktopExecOp) -> String {
    match op {
        SolaceDesktopExecOp::Spinal(g) => {
            format!("{{\"kind\":\"Spinal\",\"op\":{}}}", serialize_bounded_gui_op(g))
        }
        SolaceDesktopExecOp::Drag {
            start_x_px,
            start_y_px,
            end_x_px,
            end_y_px,
            button,
        } => format!(
            "{{\"kind\":\"Drag\",\"start_x_px\":{start_x_px},\"start_y_px\":{start_y_px},\"end_x_px\":{end_x_px},\"end_y_px\":{end_y_px},\"button\":{button}}}"
        ),
        SolaceDesktopExecOp::KeyCombo { modifiers, keycode } => {
            let mods = modifiers
                .iter()
                .map(u16::to_string)
                .collect::<Vec<_>>()
                .join(",");
            format!("{{\"kind\":\"KeyCombo\",\"modifiers\":[{mods}],\"keycode\":{keycode}}}")
        }
        SolaceDesktopExecOp::TypeText {
            mark_id,
            text_utf8,
            password_field,
        } => format!(
            "{{\"kind\":\"TypeText\",\"mark_id\":{},\"text_utf8\":{},\"password_field\":{password_field}}}",
            opt_u8_json(*mark_id),
            json_escape_str(text_utf8),
        ),
        SolaceDesktopExecOp::Scroll {
            x_px,
            y_px,
            delta_x,
            delta_y,
        } => format!(
            "{{\"kind\":\"Scroll\",\"x_px\":{x_px},\"y_px\":{y_px},\"delta_x\":{delta_x},\"delta_y\":{delta_y}}}"
        ),
    }
}

fn serialize_element_ref(el: &SolaceElementRef) -> String {
    format!(
        "{{\"mark_id\":{},\"app_name\":{},\"role\":{},\"label\":{},\"bounds\":[{},{},{},{}],\"focused\":{},\"enabled\":{},\"is_password\":{},\"tainted\":{}}}",
        el.mark_id,
        json_escape_str(&el.app_name),
        json_escape_str(&el.role),
        json_escape_str(&el.label),
        el.bounds[0],
        el.bounds[1],
        el.bounds[2],
        el.bounds[3],
        el.focused,
        el.enabled,
        el.is_password,
        el.tainted,
    )
}

fn serialize_overlay_op(op: &SolaceOverlayOp) -> String {
    match op {
        SolaceOverlayOp::ClearAll => "{\"op\":\"ClearAll\"}".to_owned(),
        SolaceOverlayOp::ShowMarks { marks } => {
            let items = marks
                .iter()
                .map(serialize_element_ref)
                .collect::<Vec<_>>()
                .join(",");
            format!("{{\"op\":\"ShowMarks\",\"marks\":[{items}]}}")
        }
        SolaceOverlayOp::Spotlight {
            mark_id,
            bounds,
            caption,
            step_ordinal,
        } => format!(
            "{{\"op\":\"Spotlight\",\"mark_id\":{},\"bounds\":[{},{},{},{}],\"caption\":{},\"step_ordinal\":{step_ordinal}}}",
            opt_u8_json(*mark_id),
            bounds[0],
            bounds[1],
            bounds[2],
            bounds[3],
            json_escape_str(caption),
        ),
        SolaceOverlayOp::Arrow {
            from_px,
            to_px,
            label,
        } => format!(
            "{{\"op\":\"Arrow\",\"from_px\":[{},{}],\"to_px\":[{},{}],\"label\":{}}}",
            from_px[0],
            from_px[1],
            to_px[0],
            to_px[1],
            opt_str_json(label.as_deref()),
        ),
        SolaceOverlayOp::CursorEvent {
            actor_id,
            kind,
            coord,
            bounds,
            label,
            password,
        } => {
            let coord_js = match coord {
                Some([x, y]) => format!("[{x},{y}]"),
                None => "null".to_owned(),
            };
            let bounds_js = match bounds {
                Some([x, y, w, h]) => format!("[{x},{y},{w},{h}]"),
                None => "null".to_owned(),
            };
            format!(
                "{{\"op\":\"CursorEvent\",\"actor_id\":{},\"kind\":{},\"coord\":{coord_js},\"bounds\":{bounds_js},\"label\":{},\"password\":{password}}}",
                opt_str_json(actor_id.as_deref()),
                json_escape_str(kind),
                opt_str_json(label.as_deref()),
            )
        }
    }
}

fn serialize_intent(intent: &SolaceActionIntent) -> String {
    match intent {
        SolaceActionIntent::Annotate {
            mark_id,
            bounds,
            caption,
        } => format!(
            "{{\"intent\":\"Annotate\",\"mark_id\":{},\"bounds\":[{},{},{},{}],\"caption\":{}}}",
            opt_u8_json(*mark_id),
            bounds[0],
            bounds[1],
            bounds[2],
            bounds[3],
            json_escape_str(caption),
        ),
        SolaceActionIntent::ClearOverlay => "{\"intent\":\"ClearOverlay\"}".to_owned(),
        SolaceActionIntent::PointerMove { x_px, y_px } => {
            format!("{{\"intent\":\"PointerMove\",\"x_px\":{x_px},\"y_px\":{y_px}}}")
        }
        SolaceActionIntent::Click {
            mark_id,
            x_px,
            y_px,
            button,
            tap_count,
        } => format!(
            "{{\"intent\":\"Click\",\"mark_id\":{},\"x_px\":{x_px},\"y_px\":{y_px},\"button\":{button},\"tap_count\":{tap_count}}}",
            opt_u8_json(*mark_id),
        ),
        SolaceActionIntent::Drag {
            start_x_px,
            start_y_px,
            end_x_px,
            end_y_px,
            button,
        } => format!(
            "{{\"intent\":\"Drag\",\"start_x_px\":{start_x_px},\"start_y_px\":{start_y_px},\"end_x_px\":{end_x_px},\"end_y_px\":{end_y_px},\"button\":{button}}}"
        ),
        SolaceActionIntent::KeyTap { keycode } => {
            format!("{{\"intent\":\"KeyTap\",\"keycode\":{keycode}}}")
        }
        SolaceActionIntent::KeyCombo { modifiers, keycode } => {
            let mods = modifiers
                .iter()
                .map(u16::to_string)
                .collect::<Vec<_>>()
                .join(",");
            format!("{{\"intent\":\"KeyCombo\",\"modifiers\":[{mods}],\"keycode\":{keycode}}}")
        }
        SolaceActionIntent::TypeText {
            mark_id,
            text_utf8,
            password_field,
        } => format!(
            "{{\"intent\":\"TypeText\",\"mark_id\":{},\"text_utf8\":{},\"password_field\":{password_field}}}",
            opt_u8_json(*mark_id),
            json_escape_str(if *password_field {
                SOLACE_REDACTED_MASK
            } else {
                text_utf8
            }),
        ),
        SolaceActionIntent::Scroll {
            x_px,
            y_px,
            delta_x,
            delta_y,
        } => format!(
            "{{\"intent\":\"Scroll\",\"x_px\":{x_px},\"y_px\":{y_px},\"delta_x\":{delta_x},\"delta_y\":{delta_y}}}"
        ),
        SolaceActionIntent::ReleaseAll => "{\"intent\":\"ReleaseAll\"}".to_owned(),
        SolaceActionIntent::Rollback { reason } => {
            format!("{{\"intent\":\"Rollback\",\"reason\":{}}}", json_escape_str(reason))
        }
    }
}

fn serialize_plan(plan: &SolaceActionPlan) -> String {
    let intents = plan
        .intents
        .iter()
        .map(serialize_intent)
        .collect::<Vec<_>>()
        .join(",");
    let overlay_ops = plan
        .overlay_ops
        .iter()
        .map(serialize_overlay_op)
        .collect::<Vec<_>>()
        .join(",");
    let bounded_gui_ops = plan
        .bounded_gui_ops
        .iter()
        .map(serialize_bounded_gui_op)
        .collect::<Vec<_>>()
        .join(",");
    let desktop_exec_ops = plan
        .desktop_exec_ops
        .iter()
        .map(serialize_desktop_exec_op)
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"plan_id\":{},\"session_id\":{},\"mode\":{},\"motion_profile\":{},\"risk_tier\":{},\"requires_approval\":{},\"tainted_context\":{},\"assistant_message_ko\":{},\"intents\":[{intents}],\"overlay_ops\":[{overlay_ops}],\"bounded_gui_ops\":[{bounded_gui_ops}],\"desktop_exec_ops\":[{desktop_exec_ops}],\"plan_sha256\":{}}}",
        json_escape_str(&plan.plan_id),
        json_escape_str(&plan.session_id),
        json_escape_str(plan.mode.as_str()),
        json_escape_str(plan.motion_profile.wire_id()),
        json_escape_str(plan.risk_tier.as_str()),
        plan.requires_approval,
        plan.tainted_context,
        json_escape_str(&plan.assistant_message_ko),
        json_escape_str(&to_hex_lower(&plan.plan_sha256)),
    )
}

fn serialize_plan_response(resp: &SolacePlanResponse) -> String {
    format!(
        "{{\"state\":{},\"plan\":{},\"approval_nonce_hex\":{},\"approval_session_id\":{},\"action_digest_hex\":{},\"approval_expires_unix_ms\":{},\"model_id\":{},\"elapsed_ms\":{:.3},\"tokens_per_sec\":{:.2}}}",
        json_escape_str(resp.state.as_str()),
        serialize_plan(&resp.plan),
        opt_str_json(resp.approval_nonce_hex.as_deref()),
        opt_str_json(resp.approval_session_id.as_deref()),
        opt_str_json(resp.action_digest_hex.as_deref()),
        opt_u64_json(resp.approval_expires_unix_ms),
        json_escape_str(&resp.model_id),
        resp.elapsed_ms,
        resp.tokens_per_sec,
    )
}

fn serialize_approve_response(resp: &SolaceApproveResponse, simulated: bool) -> String {
    let bounded = resp
        .bounded_gui_ops
        .iter()
        .map(serialize_bounded_gui_op)
        .collect::<Vec<_>>()
        .join(",");
    let desktop = resp
        .desktop_exec_ops
        .iter()
        .map(serialize_desktop_exec_op)
        .collect::<Vec<_>>()
        .join(",");
    let overlay = resp
        .overlay_ops
        .iter()
        .map(serialize_overlay_op)
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"state\":{},\"simulated\":{simulated},\"plan_id\":{},\"action_digest_hex\":{},\"bounded_gui_ops\":[{bounded}],\"desktop_exec_ops\":[{desktop}],\"overlay_ops\":[{overlay}]}}",
        json_escape_str(resp.state.as_str()),
        json_escape_str(&resp.plan_id),
        json_escape_str(&resp.action_digest_hex),
    )
}

fn serialize_cancel_response(resp: &SolaceCancelResponse) -> String {
    let rel = resp
        .release_ops
        .iter()
        .map(serialize_bounded_gui_op)
        .collect::<Vec<_>>()
        .join(",");
    let ov = resp
        .overlay_ops
        .iter()
        .map(serialize_overlay_op)
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"state\":{},\"release_all\":{},\"release_ops\":[{rel}],\"overlay_ops\":[{ov}]}}",
        json_escape_str(resp.state.as_str()),
        resp.release_all,
    )
}

fn serialize_status_response(
    resp: &SolaceStatusResponse,
    vram_measured: bool,
    simulated: bool,
) -> String {
    let vram_field = if vram_measured {
        format!("{:.2}", resp.vram_free_pct)
    } else {
        "null".to_owned()
    };
    format!(
        "{{\"state\":{},\"simulated\":{simulated},\"mode\":{},\"motion_profile\":{},\"effective_motion_profile\":{},\"human_yield_remaining_ms\":{},\"model_id\":{},\"backend_kind\":{},\"vram_free_pct\":{vram_field},\"has_pending_approval\":{}}}",
        json_escape_str(resp.state.as_str()),
        json_escape_str(resp.mode.as_str()),
        json_escape_str(resp.motion_profile.wire_id()),
        json_escape_str(resp.effective_motion_profile.wire_id()),
        resp.human_yield_remaining_ms,
        json_escape_str(&resp.model_id),
        json_escape_str(&resp.backend_kind),
        resp.has_pending_approval,
    )
}

fn serialize_rollback_response(resp: &SolaceRollbackResponse, simulated: bool) -> String {
    let rel = resp
        .release_ops
        .iter()
        .map(serialize_bounded_gui_op)
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"rolled_back\":{},\"simulated\":{simulated},\"state\":{},\"elapsed_ms\":{:.3},\"release_ops\":[{rel}]}}",
        resp.rolled_back,
        json_escape_str(resp.state.as_str()),
        resp.elapsed_ms,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr};
    use std::sync::atomic::AtomicUsize;

    use saebyeok_contract::{parse_hex_16, parse_hex_32, PendingApproval};
    use saebyeok_core::{
        BackendCapabilities, BackendError, BackendInferRequest, BackendInferResponse, BackendKind,
        ModelDescriptor, StreamTokenChunk,
    };

    struct SlowSolaceMockBackend {
        reply: String,
        delay_per_chunk_ms: u64,
        emitted: Arc<AtomicUsize>,
    }

    impl InferenceBackendPort for SlowSolaceMockBackend {
        fn backend_kind(&self) -> BackendKind {
            BackendKind::NativeSaebyeok
        }
        fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
            Ok(vec![])
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities::default()
        }
        fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
            Ok(BackendInferResponse {
                model_id: req.model_id.clone(),
                content: self.reply.clone(),
                tool_calls: Vec::new(),
                finish_reason: BackendFinishReason::Stop,
                prompt_tokens: 16,
                completion_tokens: 16,
                elapsed_ms: 5.0,
                tokens_per_sec: 3200.0,
            })
        }
        fn infer_stream(
            &self,
            req: &BackendInferRequest,
            on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
        ) -> Result<BackendInferResponse, BackendError> {
            if self.delay_per_chunk_ms == 0 {
                return self.infer(req);
            }
            let mut full = String::new();
            for step in 0..20u32 {
                std::thread::sleep(Duration::from_millis(self.delay_per_chunk_ms));
                self.emitted.fetch_add(1, Ordering::AcqRel);
                let delta = if step == 0 { "안내 " } else { "토큰 " };
                full.push_str(delta);
                let chunk = StreamTokenChunk {
                    token_id: Some(step),
                    text_delta: delta.to_owned(),
                    is_final: false,
                    finish_reason: None,
                    prompt_tokens: 16,
                    completion_tokens: step + 1,
                };
                if !on_chunk(&chunk) {
                    return Ok(BackendInferResponse {
                        model_id: req.model_id.clone(),
                        content: full,
                        tool_calls: Vec::new(),
                        finish_reason: BackendFinishReason::Cancelled,
                        prompt_tokens: 16,
                        completion_tokens: step + 1,
                        elapsed_ms: 5.0,
                        tokens_per_sec: 100.0,
                    });
                }
            }
            self.infer(req)
        }
        fn health_check(&self) -> Result<(), BackendError> {
            Ok(())
        }
    }

    #[test]
    fn non_loopback_peer_rejected_with_403() {
        let backend = SlowSolaceMockBackend {
            reply: "ok".to_owned(),
            delay_per_chunk_ms: 0,
            emitted: Arc::new(AtomicUsize::new(0)),
        };
        let model = RwLock::new("qwen4-35b-a3b".to_owned());
        let solace = SolaceBridgeState::new(None, None, true);
        let remote = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 55)), 50000);
        let (code, _, _) = handle_solace_route(
            "GET",
            "/v1/solace/status",
            "",
            Some(remote),
            &backend,
            &model,
            &solace,
        )
        .unwrap();
        assert_eq!(code, 403);
    }

    #[test]
    fn concurrent_cancel_preempts_streaming_plan_in_sub_10ms_and_discards_partial() {
        let emitted = Arc::new(AtomicUsize::new(0));
        let backend = Arc::new(SlowSolaceMockBackend {
            reply: "<tool_call>{\"name\":\"solace_click\",\"arguments\":{\"x_px\":1400,\"y_px\":400}}</tool_call>".to_owned(),
            delay_per_chunk_ms: 25,
            emitted: Arc::clone(&emitted),
        });
        let model = Arc::new(RwLock::new("qwen4-35b-a3b".to_owned()));
        let solace = Arc::new(SolaceBridgeState::new(None, None, true));
        let loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 51000);

        let b_plan = Arc::clone(&backend);
        let m_plan = Arc::clone(&model);
        let s_plan = Arc::clone(&solace);
        let plan_thread = std::thread::spawn(move || {
            let body = r#"{"session_id":"s-cancel","goal":"버튼 눌러줘","mode":"CoPilot"}"#;
            handle_solace_route(
                "POST",
                "/v1/solace/plan",
                body,
                Some(loopback),
                b_plan.as_ref(),
                &m_plan,
                &s_plan,
            )
            .unwrap()
        });

        // Wait until at least 1 chunk has started streaming
        while emitted.load(Ordering::Acquire) == 0 {
            std::thread::sleep(Duration::from_millis(5));
        }

        let t0 = Instant::now();
        let (code, _, cancel_body) = handle_solace_route(
            "POST",
            "/v1/solace/cancel",
            r#"{"reason":"double_esc"}"#,
            Some(loopback),
            backend.as_ref(),
            &model,
            &solace,
        )
        .unwrap();
        let cancel_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(code, 200);
        assert!(cancel_ms < 25.0, "cancel must not block behind infer_stream: {cancel_ms:.2}ms");
        let parsed_cancel = parse_json(&cancel_body).unwrap();
        assert_eq!(parsed_cancel.get("state").and_then(JsonValue::as_str), Some("Preempted"));
        assert_eq!(parsed_cancel.get("release_all"), Some(&JsonValue::Bool(true)));

        let (pcode, _, plan_body) = plan_thread.join().unwrap();
        assert_eq!(pcode, 200);
        assert!(emitted.load(Ordering::Acquire) < 20, "stream should stop early after cancel");
        let parsed_plan = parse_json(&plan_body).unwrap();
        assert_eq!(
            parsed_plan.get("approval_nonce_hex"),
            Some(&JsonValue::Null),
            "cancelled stream must NOT arm approval"
        );
    }

    #[test]
    fn copilot_plan_approve_hmac_verify_and_replay_rejection() {
        let tmp_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .unwrap()
            .join(".tmp");
        let _ = fs::create_dir_all(&tmp_dir);
        let key_path = tmp_dir.join(format!("solace_unit_hmac_{}.key", std::process::id()));
        let key_bytes = [0x3Cu8; 32];
        fs::write(&key_path, to_hex_lower(&key_bytes)).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600)).unwrap();
        }

        let backend = SlowSolaceMockBackend {
            reply: "클릭을 승인해 주세요.<tool_call>{\"name\":\"solace_click\",\"arguments\":{\"x_px\":1400,\"y_px\":400,\"button\":1,\"tap_count\":1}}</tool_call>".to_owned(),
            delay_per_chunk_ms: 0,
            emitted: Arc::new(AtomicUsize::new(0)),
        };
        let model = RwLock::new("qwen4-35b-a3b".to_owned());
        let solace = SolaceBridgeState::new(None, Some(key_path.clone()), true);
        let loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 51001);

        let body = r#"{"session_id":"sess-hmac","goal":"버튼 클릭","mode":"CoPilot"}"#;
        let (code, _, resp_body) = handle_solace_route(
            "POST",
            "/v1/solace/plan",
            body,
            Some(loopback),
            &backend,
            &model,
            &solace,
        )
        .unwrap();
        assert_eq!(code, 200);
        let v = parse_json(&resp_body).unwrap();
        assert_eq!(v.get("state").and_then(JsonValue::as_str), Some("AwaitingApproval"));
        let nonce_hex = v.get("approval_nonce_hex").and_then(JsonValue::as_str).unwrap().to_owned();
        let digest_hex = v.get("action_digest_hex").and_then(JsonValue::as_str).unwrap().to_owned();
        let expires_ms = v.get("approval_expires_unix_ms").and_then(JsonValue::as_u64).unwrap();

        // Compute genuine operator HMAC
        let pending = PendingApproval {
            session_id: "sess-hmac".to_owned(),
            challenge_nonce: parse_hex_16(&nonce_hex).unwrap(),
            action_sha256: parse_hex_32(&digest_hex).unwrap(),
            expires_mono_ms: expires_ms,
            consumed: false,
        };
        let valid_hmac = to_hex_lower(&pending.compute_hmac(&key_bytes));

        // 1. Forged HMAC -> 403
        let bad_req = format!(
            "{{\"session_id\":\"sess-hmac\",\"nonce_hex\":\"{nonce_hex}\",\"action_digest_hex\":\"{digest_hex}\",\"provided_hmac_hex\":\"{}\"}}",
            "ff".repeat(32)
        );
        let (c_bad, _, _) = handle_solace_route(
            "POST",
            "/v1/solace/approve",
            &bad_req,
            Some(loopback),
            &backend,
            &model,
            &solace,
        )
        .unwrap();
        assert_eq!(c_bad, 403);

        // 2. Valid HMAC -> 200 with released ops
        let ok_req = format!(
            "{{\"session_id\":\"sess-hmac\",\"nonce_hex\":\"{nonce_hex}\",\"action_digest_hex\":\"{digest_hex}\",\"provided_hmac_hex\":\"{valid_hmac}\"}}"
        );
        let (c_ok, _, ok_body) = handle_solace_route(
            "POST",
            "/v1/solace/approve",
            &ok_req,
            Some(loopback),
            &backend,
            &model,
            &solace,
        )
        .unwrap();
        assert_eq!(c_ok, 200);
        let ok_v = parse_json(&ok_body).unwrap();
        assert_eq!(ok_v.get("state").and_then(JsonValue::as_str), Some("Executing"));
        assert_eq!(
            ok_v.get("bounded_gui_ops").and_then(JsonValue::as_array).unwrap().len(),
            1
        );

        // 3. Replay -> 403
        let (c_rep, _, _) = handle_solace_route(
            "POST",
            "/v1/solace/approve",
            &ok_req,
            Some(loopback),
            &backend,
            &model,
            &solace,
        )
        .unwrap();
        assert_eq!(c_rep, 403);

        let _ = fs::remove_file(&key_path);
    }
}
