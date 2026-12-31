// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Hardened OpenAI-compatible wire codec, Fail-Closed DoS bounds (`<= 8 MiB` text / `<= 32 MiB`
//! multimodal, JSON depth `<= 64`), 4-field `usage` & `timings` formatters, canonical
//! `OpenAiErrorCode` envelopes, bounded FIFO wait-queue (`--queue-timeout`), and graceful
//! `Drain` coordinator with `generation_epoch` (`#![forbid(unsafe_code)]`, `0` external crates).

use std::collections::VecDeque;
use std::net::TcpStream;
use std::path::Path;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use saebyeok_contract::{GatewayHealthSnapshot, KvQuantMode, OpenAiErrorCode, TurnTimingsReport};
use saebyeok_core::{
    json_escape_str, parse_json, BackendChatMessage, BackendChatRole, BackendError,
    BackendInferRequest, BackendToolDef, ExtendedSamplingParams, JsonValue,
};

use crate::openai_wire_tools::parse_chat_message_content_bounded;
pub use crate::openai_wire_tools::{
    error_type_for_code, format_wire_error_json, parse_chat_message_content,
    parse_tool_choice_policy, restore_assistant_tool_calls_content, OpenAiWireError,
    SseReasoningAndToolSplitter,
};
use crate::vlm::wire_images::{body_hints_multimodal_image, MAX_MULTIMODAL_BODY_BYTES};

/// Official external brand and UI/ACP display title (`대한-새벽 (DAEHAN-SAEBYEOK)`).
pub const BRAND_DISPLAY_NAME: &str = "대한-새벽 (DAEHAN-SAEBYEOK)";
/// Canonical `owned_by` organization string returned by `GET /v1/models`.
pub const BRAND_OWNED_BY: &str = "daehan-saebyeok";
/// Canonical default resident model ID exposed on `GET /v1/models` and `saebyeokctl acp`.
pub const DEFAULT_RESIDENT_MODEL_ID: &str = "daehan-saebyeok";
/// Backward-compatible resident model alias (`saebyeok-resident`).
pub const LEGACY_SAEBYEOK_RESIDENT_MODEL_ID: &str = "saebyeok-resident";
/// Backward-compatible resident model alias (`daehan-resident`).
pub const LEGACY_DAEHAN_RESIDENT_MODEL_ID: &str = "daehan-resident";

/// Hard Fail-Closed OpenAI HTTP request body limit for text-only payloads (`8 MiB`).
pub const MAX_OPENAI_BODY_BYTES: usize = 8 * 1024 * 1024;
/// Hard Fail-Closed JSON nesting depth limit preventing parser stack overflow / DoS.
pub const MAX_JSON_NESTING_DEPTH: usize = 64;
/// Default wait-queue timeout for saturated inference slots (`30 s`).
pub const DEFAULT_QUEUE_TIMEOUT_SECS: u64 = 30;
/// Maximum simultaneous requests permitted inside the bounded FIFO wait queue.
pub const MAX_QUEUED_REQUESTS: usize = 32;

const QUEUE_POLL_SLICE: Duration = Duration::from_millis(20);

/// Returns `true` when `model_id` is one of the canonical or legacy resident model aliases.
#[must_use]
pub fn is_resident_model_alias(model_id: &str) -> bool {
    let base = model_id
        .trim()
        .split_once('#')
        .map_or(model_id.trim(), |(m, _)| m);
    let base = base
        .strip_prefix("daehan-saebyeok/")
        .or_else(|| base.strip_prefix("saebyeok/"))
        .unwrap_or(base);
    matches!(
        base,
        DEFAULT_RESIDENT_MODEL_ID
            | LEGACY_SAEBYEOK_RESIDENT_MODEL_ID
            | LEGACY_DAEHAN_RESIDENT_MODEL_ID
            | "qwen4-35b-a3b"
            | "default"
    )
}

/// Normalizes requested model IDs, mapping `"daehan-saebyeok"`, `"saebyeok-resident"`,
/// `"daehan-resident"`, and `"default"` to the currently loaded `default_model_id`.
#[must_use]
pub fn resolve_requested_model_id(raw: Option<&str>, default_model_id: &str) -> String {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => default_model_id.to_owned(),
        Some(m) if is_resident_model_alias(m) => default_model_id.to_owned(),
        Some(m) => m.to_owned(),
    }
}

/// Canonical HTTP reason phrase for wire error and health status codes.
#[must_use]
pub const fn http_status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        411 => "Length Required",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        421 => "Misdirected Request",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

fn contains_internal_host_path(msg: &str) -> bool {
    let low = msg.to_ascii_lowercase();
    if low.contains(".saebyeok-slab")
        || low.contains(".saebyeok-hot")
        || low.contains(".daehan-slab")
        || low.contains(".daehan-hot")
        || msg.contains("\\\\")
    {
        return true;
    }
    let b = msg.as_bytes();
    for i in 0..b.len() {
        if b[i].is_ascii_alphabetic()
            && i + 2 < b.len()
            && b[i + 1] == b':'
            && matches!(b[i + 2], b'\\' | b'/')
        {
            return true;
        }
        if b[i] == b'/'
            && i + 2 < b.len()
            && b[i + 1].is_ascii_alphabetic()
            && [
                "/home/", "/root/", "/var/", "/tmp/", "/etc/", "/mnt/", "/opt/", "/usr/",
                "/users/", "/data/", "/run/",
            ]
            .iter()
            .any(|p| low[i..].starts_with(p))
        {
            return true;
        }
    }
    false
}

/// Mask internal host paths from external 5xx error messages while logging diagnostics server-side.
#[must_use]
pub fn sanitize_external_error_message(status: u16, raw: &str) -> String {
    if status >= 500 && contains_internal_host_path(raw) {
        eprintln!("[saebyeokctl 5xx masked] {raw}");
        return "internal backend error; check server logs for details".to_owned();
    }
    raw.to_owned()
}

/// Map a [`BackendError`] to `(OpenAiErrorCode, http_status, status_text, error_json)`.
#[must_use]
pub fn map_backend_error_to_wire(
    err: &BackendError,
) -> (OpenAiErrorCode, u16, &'static str, String) {
    let (code, status_override) = match err {
        BackendError::ModelNotFound(_) => (OpenAiErrorCode::ModelNotFound, None),
        BackendError::BackendUnavailable(_) => (OpenAiErrorCode::DaemonUnavailable, None),
        BackendError::RateLimited { .. } => (OpenAiErrorCode::CapacityExhausted, Some(429)),
        BackendError::Timeout { .. } => (OpenAiErrorCode::CapacityExhausted, Some(503)),
        BackendError::InvalidRequest(msg) => {
            let l = msg.to_ascii_lowercase();
            if l.contains("context") || l.contains("max_seq_len") || l.contains("too long") {
                (OpenAiErrorCode::ContextLengthExceeded, None)
            } else {
                (OpenAiErrorCode::InvalidRequest, None)
            }
        }
        BackendError::InferenceFailed(msg) => {
            let l = msg.to_ascii_lowercase();
            if l.contains("context") || l.contains("max_seq_len") {
                (OpenAiErrorCode::ContextLengthExceeded, None)
            } else {
                (OpenAiErrorCode::DaemonUnavailable, Some(500))
            }
        }
    };
    let status = status_override.unwrap_or_else(|| code.http_status());
    let safe_msg = sanitize_external_error_message(status, &err.to_string());
    (
        code,
        status,
        http_status_text(status),
        format_wire_error_json(code, &safe_msg),
    )
}

/// Enforce `8 MiB` text / `32 MiB` multimodal body limit and `<= 64` JSON nesting depth prior to parsing.
pub fn validate_http_json_body_bounds(
    body: &str,
    supports_vision: bool,
) -> Result<(), OpenAiWireError> {
    let limit = if supports_vision && body_hints_multimodal_image(body) {
        MAX_MULTIMODAL_BODY_BYTES
    } else {
        MAX_OPENAI_BODY_BYTES
    };
    if body.len() > limit {
        return Err(OpenAiWireError::with_status(
            OpenAiErrorCode::InvalidRequest,
            413,
            format!("request body exceeds {limit} B limit"),
        ));
    }
    check_json_nesting_depth(body, MAX_JSON_NESTING_DEPTH)
}

/// Fail-Closed pre-parse JSON nesting depth validator (handles quoted strings & escapes safely).
pub fn check_json_nesting_depth(body: &str, max_depth: usize) -> Result<(), OpenAiWireError> {
    let (mut depth, mut in_string, mut escaped) = (0usize, false, false);
    for b in body.bytes() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth = depth.saturating_add(1);
                if depth > max_depth {
                    return Err(OpenAiWireError::new(
                        OpenAiErrorCode::InvalidRequest,
                        format!("JSON nesting depth exceeds maximum allowed limit ({max_depth})"),
                    ));
                }
            }
            b'}' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    Ok(())
}

/// Parsed OpenAI `/v1/chat/completions` request including extended sampling, stream & image flags.
#[derive(Debug, Clone)]
pub struct ParsedChatRequest {
    pub infer_req: BackendInferRequest,
    pub stream: bool,
    pub include_usage: bool,
    pub has_images: bool,
    pub extended_sampling: ExtendedSamplingParams,
}

fn parse_finite_f32(
    root: &JsonValue,
    key: &str,
    default: f32,
    min: f32,
    max: f32,
) -> Result<f32, OpenAiWireError> {
    let Some(v) = root.get(key) else {
        return Ok(default);
    };
    if matches!(v, JsonValue::Null) {
        return Ok(default);
    }
    let raw = v.as_f64().ok_or_else(|| {
        OpenAiWireError::new(
            OpenAiErrorCode::InvalidRequest,
            format!("field '{key}' must be a finite number"),
        )
    })?;
    let f = raw as f32;
    if !f.is_finite() || f < min || f > max {
        return Err(OpenAiWireError::new(
            OpenAiErrorCode::InvalidRequest,
            format!("field '{key}' must be finite and in [{min}, {max}] (got {raw})"),
        ));
    }
    Ok(f)
}

pub(crate) fn parse_checked_u32_tokens(
    root: &JsonValue,
    keys: &[&str],
    default: u32,
) -> Result<u32, OpenAiWireError> {
    for &key in keys {
        if let Some(v) = root.get(key) {
            if matches!(v, JsonValue::Null) {
                continue;
            }
            let raw = v.as_i64().or_else(|| v.as_u64().and_then(|u| i64::try_from(u).ok()));
            let Some(n) = raw else {
                return Err(OpenAiWireError::new(
                    OpenAiErrorCode::InvalidRequest,
                    format!("field '{key}' must be a positive 32-bit integer"),
                ));
            };
            if n <= 0 {
                return Err(OpenAiWireError::new(
                    OpenAiErrorCode::InvalidRequest,
                    format!("field '{key}' must be >= 1 (got {n})"),
                ));
            }
            return u32::try_from(n).map_err(|_| {
                OpenAiWireError::new(
                    OpenAiErrorCode::InvalidRequest,
                    format!("field '{key}' ({n}) exceeds u32 maximum"),
                )
            });
        }
    }
    Ok(default)
}

/// Strict role parser mapping `"developer"` -> `System` and rejecting unknown roles with `400`.
pub fn parse_strict_chat_role(role_raw: Option<&str>) -> Result<BackendChatRole, OpenAiWireError> {
    match role_raw.unwrap_or("user").trim() {
        "system" | "developer" => Ok(BackendChatRole::System),
        "user" => Ok(BackendChatRole::User),
        "assistant" => Ok(BackendChatRole::Assistant),
        "tool" => Ok(BackendChatRole::Tool),
        other => Err(OpenAiWireError::new(
            OpenAiErrorCode::InvalidRequest,
            format!(
                "unsupported message role '{other}' (expected system|developer|user|assistant|tool)"
            ),
        )),
    }
}

/// Full v3.6 OpenAI `/v1/chat/completions` parser with `8 MiB`/`32 MiB` DoS bounds, depth `<= 64`,
/// multimodal `PNG` + `JPEG` + `BMP` + `PPM` + `sensory://<slot>`, `assistant.tool_calls` restoration,
/// and `tool_choice`.
pub fn parse_chat_request_v36(
    body: &str,
    default_model_id: &str,
    supports_vision: bool,
    sensory_ring_path: Option<&Path>,
) -> Result<ParsedChatRequest, OpenAiWireError> {
    validate_http_json_body_bounds(body, supports_vision)?;
    let root = parse_json(body).map_err(|e| {
        OpenAiWireError::new(
            OpenAiErrorCode::InvalidRequest,
            format!("invalid JSON request body: {e}"),
        )
    })?;
    if let Some(mods) = root
        .get("modalities")
        .filter(|v| !matches!(v, JsonValue::Null))
    {
        let arr = mods.as_array().ok_or_else(|| {
            OpenAiWireError::new(
                OpenAiErrorCode::UnsupportedModality,
                "unsupported non-array 'modalities'",
            )
        })?;
        if arr.iter().any(|m| m.as_str() != Some("text")) {
            return Err(OpenAiWireError::new(
                OpenAiErrorCode::UnsupportedModality,
                "only 'text' output modality is supported",
            ));
        }
    }

    let model_id = resolve_requested_model_id(
        root.get("model").and_then(JsonValue::as_str),
        default_model_id,
    );
    let raw_msgs = root
        .get("messages")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            OpenAiWireError::new(
                OpenAiErrorCode::InvalidRequest,
                "request missing 'messages' array",
            )
        })?;
    let mut messages = Vec::with_capacity(raw_msgs.len());
    let mut total_images = 0usize;
    for item in raw_msgs {
        let role = parse_strict_chat_role(item.get("role").and_then(JsonValue::as_str))?;
        let (mut content, images) = match item.get("content") {
            Some(cval) => parse_chat_message_content_bounded(
                cval,
                supports_vision,
                sensory_ring_path,
                &mut total_images,
            )?,
            None => (String::new(), Vec::new()),
        };
        if role == BackendChatRole::Assistant {
            content = restore_assistant_tool_calls_content(content, item.get("tool_calls"))?;
        }
        let mut msg = BackendChatMessage::new(role, content);
        msg.images = images;
        msg.name = item
            .get("name")
            .and_then(JsonValue::as_str)
            .map(str::to_owned);
        msg.tool_call_id = item
            .get("tool_call_id")
            .and_then(JsonValue::as_str)
            .map(str::to_owned);
        messages.push(msg);
    }
    if body.len() > MAX_OPENAI_BODY_BYTES && total_images == 0 {
        return Err(OpenAiWireError::with_status(
            OpenAiErrorCode::InvalidRequest,
            413,
            format!(
                "text-only request body ({} B) exceeds {} B (8 MiB) limit",
                body.len(),
                MAX_OPENAI_BODY_BYTES
            ),
        ));
    }

    let max_tokens =
        parse_checked_u32_tokens(&root, &["max_tokens", "max_completion_tokens"], 128)?;
    let temperature = parse_finite_f32(&root, "temperature", 0.0, 0.0, 2.0)?;
    let top_p = parse_finite_f32(&root, "top_p", 1.0, 1e-6, 1.0)?;
    let min_p = parse_finite_f32(&root, "min_p", 0.0, 0.0, 1.0)?;
    let presence_penalty = parse_finite_f32(&root, "presence_penalty", 0.0, -2.0, 2.0)?;
    let frequency_penalty = parse_finite_f32(&root, "frequency_penalty", 0.0, -2.0, 2.0)?;
    let repetition_penalty = parse_finite_f32(&root, "repetition_penalty", 1.0, 0.01, 10.0)?;
    let seed = root.get("seed").and_then(JsonValue::as_u64);
    let stream = matches!(root.get("stream"), Some(JsonValue::Bool(true)));
    let enable_thinking = matches!(root.get("enable_thinking"), Some(JsonValue::Bool(true)));
    let include_usage = root
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .is_some_and(|v| matches!(v, JsonValue::Bool(true)));

    let mut stop_sequences = Vec::new();
    if let Some(stop_v) = root.get("stop") {
        if let Some(s) = stop_v.as_str() {
            stop_sequences.push(s.to_owned());
        } else if let Some(arr) = stop_v.as_array() {
            stop_sequences.extend(arr.iter().filter_map(JsonValue::as_str).map(str::to_owned));
        }
    }

    let mut tools = Vec::new();
    if let Some(arr) = root.get("tools").and_then(JsonValue::as_array) {
        for entry in arr {
            let func = entry.get("function").unwrap_or(entry);
            tools.push(BackendToolDef {
                name: func
                    .get("name")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned(),
                description: func
                    .get("description")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_owned(),
                parameters_json: func
                    .get("parameters")
                    .map(JsonValue::to_json_string)
                    .unwrap_or_default(),
            });
        }
    }
    let tool_choice = parse_tool_choice_policy(root.get("tool_choice"))?;

    Ok(ParsedChatRequest {
        infer_req: BackendInferRequest {
            model_id,
            messages,
            max_tokens,
            temperature,
            top_p,
            stop_sequences,
            tools,
            tool_choice,
            seed,
            enable_thinking,
        },
        stream,
        include_usage,
        has_images: total_images > 0,
        extended_sampling: ExtendedSamplingParams {
            temperature,
            top_p,
            min_p,
            presence_penalty,
            frequency_penalty,
            repetition_penalty,
            seed: seed.unwrap_or(0x9E37_79B9_7F4A_7C15),
        },
    })
}

/// Separate `<think>...</think>` blocks from visible content without altering `<tool_call>` blocks.
#[must_use]
pub fn split_non_stream_reasoning(raw: &str) -> (String, String) {
    saebyeok_core::split_thinking_and_content(raw)
}

/// Estimate reasoning token count deterministically when the backend did not supply one directly.
#[must_use]
pub fn estimate_reasoning_tokens(reasoning_text: &str, reported_reasoning_tokens: u32) -> u32 {
    if reported_reasoning_tokens > 0 {
        return reported_reasoning_tokens;
    }
    if reasoning_text.is_empty() {
        return 0;
    }
    let words = reasoning_text.split_whitespace().count();
    let by_bytes = reasoning_text.len().div_ceil(4);
    words.max(by_bytes).max(1).min(u32::MAX as usize) as u32
}

/// Format 4-field precision OpenAI `usage` JSON object.
#[must_use]
pub fn format_usage_json(
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    reasoning_tokens: u32,
) -> String {
    let total_tokens = prompt_tokens.saturating_add(completion_tokens);
    let safe_cached = cached_tokens.min(prompt_tokens);
    let safe_reasoning = reasoning_tokens.min(completion_tokens);
    format!(
        "{{\"prompt_tokens\":{prompt_tokens},\"prompt_tokens_details\":{{\"cached_tokens\":{safe_cached}}},\"completion_tokens\":{completion_tokens},\"completion_tokens_details\":{{\"reasoning_tokens\":{safe_reasoning}}},\"total_tokens\":{total_tokens}}}"
    )
}

/// Format structured `timings` JSON object from [`TurnTimingsReport`].
#[must_use]
pub fn format_timings_json(t: &TurnTimingsReport) -> String {
    let safe = |v: f64| if v.is_finite() && v >= 0.0 { v } else { 0.0 };
    format!(
        "{{\"ttft_ms\":{:.3},\"prefill_tok_s\":{:.2},\"decode_tok_s\":{:.2},\"spec_proposed\":{},\"spec_accepted\":{},\"gpu_hit_pct\":{:.2},\"sol_pct\":{:.2}}}",
        safe(t.ttft_ms),
        safe(t.prefill_tok_s),
        safe(t.decode_tok_s),
        t.spec_proposed,
        t.spec_accepted,
        safe(t.gpu_hit_pct),
        safe(t.sol_pct),
    )
}

/// Format live `GET /v1/health` JSON payload from [`GatewayHealthSnapshot`].
#[must_use]
pub fn format_health_json(snap: &GatewayHealthSnapshot) -> String {
    let status = if snap.ready { "ok" } else { "unhealthy" };
    let kv_free = if snap.kv_free_pct.is_finite() {
        snap.kv_free_pct.clamp(0.0, 100.0)
    } else {
        0.0
    };
    format!(
        "{{\"status\":\"{status}\",\"server\":\"saebyeokctl\",\"brand\":{},\"ready\":{},\"draining\":{},\"free_slots\":{},\"total_slots\":{},\"kv_free_pct\":{:.2},\"queued_requests\":{},\"generation_epoch\":{},\"kv_quant\":{}}}",
        json_escape_str(BRAND_DISPLAY_NAME),
        snap.ready,
        snap.draining,
        snap.free_slots,
        snap.total_slots,
        kv_free,
        snap.queued_requests,
        snap.generation_epoch,
        json_escape_str(snap.kv_quant.as_str()),
    )
}

/// Non-blocking disconnect check for a client `TcpStream` (`Ok(0)` EOF or peer reset).
#[must_use]
pub fn probe_tcp_peer_disconnected(stream: &TcpStream) -> bool {
    let Ok(dup) = stream.try_clone() else {
        return false;
    };
    if dup.set_nonblocking(true).is_err() {
        return false;
    }
    let mut buf = [0u8; 1];
    match dup.peek(&mut buf) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) => !matches!(
            e.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
        ),
    }
}

#[derive(Debug)]
struct AdmissionState {
    total_slots: u32,
    active_slots: u32,
    draining: bool,
    waiting: VecDeque<u64>,
    next_ticket: u64,
    generation_epoch: u64,
    kv_quant: KvQuantMode,
    kv_free_pct: f32,
}

/// Bounded FIFO inference slot queue and graceful `Drain` coordinator (`Mutex + Condvar`).
/// Keeps inference admission strictly separate from control routes (`/healthz`, `/readyz`,
/// `/v1/models`, `/v1/runtime/status`) so control planes never starve under load.
#[derive(Debug)]
pub struct GatewayAdmissionControl {
    state: Mutex<AdmissionState>,
    cv: Condvar,
}

impl GatewayAdmissionControl {
    #[must_use]
    pub fn new(total_slots: u32, kv_quant: KvQuantMode) -> Self {
        Self {
            state: Mutex::new(AdmissionState {
                total_slots: total_slots.max(1),
                active_slots: 0,
                draining: false,
                waiting: VecDeque::new(),
                next_ticket: 1,
                generation_epoch: 1,
                kv_quant,
                kv_free_pct: 100.0,
            }),
            cv: Condvar::new(),
        }
    }

    #[must_use]
    pub fn active_slots(&self) -> u32 {
        self.state.lock().map(|g| g.active_slots).unwrap_or(0)
    }

    pub fn update_kv_free_pct(&self, kv_free_pct: f32) {
        if let Ok(mut g) = self.state.lock() {
            g.kv_free_pct = if kv_free_pct.is_finite() {
                kv_free_pct.clamp(0.0, 100.0)
            } else {
                0.0
            };
        }
    }

    /// Acquire one FIFO inference slot, reclaiming immediately on disconnect, timeout, or drain.
    pub fn try_acquire_infer<'a>(
        &'a self,
        queue_timeout: Duration,
        client_disconnected: &dyn Fn() -> bool,
    ) -> Result<InferSlotGuard<'a>, OpenAiWireError> {
        let mut st = self.state.lock().map_err(|_| {
            OpenAiWireError::new(
                OpenAiErrorCode::DaemonUnavailable,
                "gateway admission lock poisoned",
            )
        })?;
        if st.draining {
            return Err(OpenAiWireError::new(
                OpenAiErrorCode::CapacityExhausted,
                "gateway is draining",
            ));
        }
        if st.active_slots < st.total_slots && st.waiting.is_empty() {
            st.active_slots += 1;
            return Ok(InferSlotGuard { ctl: self });
        }
        if queue_timeout.is_zero() {
            return Err(OpenAiWireError::new(
                OpenAiErrorCode::CapacityExhausted,
                "all inference slots saturated (queue_timeout=0)",
            ));
        }
        if st.waiting.len() >= MAX_QUEUED_REQUESTS {
            return Err(OpenAiWireError::new(
                OpenAiErrorCode::CapacityExhausted,
                "inference wait queue is full",
            ));
        }

        let ticket = st.next_ticket;
        st.next_ticket = st.next_ticket.wrapping_add(1).max(1);
        st.waiting.push_back(ticket);
        let deadline = Instant::now() + queue_timeout;
        loop {
            if st.draining {
                st.waiting.retain(|&t| t != ticket);
                self.cv.notify_all();
                return Err(OpenAiWireError::new(
                    OpenAiErrorCode::CapacityExhausted,
                    "gateway entered drain",
                ));
            }
            if st.waiting.front().copied() == Some(ticket) && st.active_slots < st.total_slots {
                st.waiting.pop_front();
                st.active_slots += 1;
                self.cv.notify_all();
                return Ok(InferSlotGuard { ctl: self });
            }
            if client_disconnected() {
                st.waiting.retain(|&t| t != ticket);
                self.cv.notify_all();
                return Err(OpenAiWireError::new(
                    OpenAiErrorCode::CapacityExhausted,
                    "queued client disconnected",
                ));
            }
            let now = Instant::now();
            if now >= deadline {
                st.waiting.retain(|&t| t != ticket);
                self.cv.notify_all();
                return Err(OpenAiWireError::new(
                    OpenAiErrorCode::CapacityExhausted,
                    format!(
                        "timed out waiting {} s for an inference slot",
                        queue_timeout.as_secs()
                    ),
                ));
            }
            let wait_for = deadline
                .saturating_duration_since(now)
                .min(QUEUE_POLL_SLICE);
            let Ok((next, _)) = self.cv.wait_timeout(st, wait_for) else {
                return Err(OpenAiWireError::new(
                    OpenAiErrorCode::DaemonUnavailable,
                    "gateway admission lock poisoned during wait",
                ));
            };
            st = next;
        }
    }

    /// Enter graceful `Drain` (`draining = true`, `ready = false`) and wait for active slots to finish.
    pub fn begin_drain_and_wait(&self, max_wait: Duration) -> DrainGuard<'_> {
        let mut drained_cleanly = false;
        if let Ok(mut st) = self.state.lock() {
            st.draining = true;
            self.cv.notify_all();
            let deadline = Instant::now() + max_wait;
            loop {
                if st.active_slots == 0 {
                    drained_cleanly = true;
                    break;
                }
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                let rem = deadline
                    .saturating_duration_since(now)
                    .min(QUEUE_POLL_SLICE);
                let Ok((next, _)) = self.cv.wait_timeout(st, rem) else {
                    break;
                };
                st = next;
            }
        }
        DrainGuard {
            ctl: self,
            drained_cleanly,
            finished: false,
        }
    }

    /// Non-blocking snapshot of gateway capacity, KV headroom, drain state, and `generation_epoch`.
    #[must_use]
    pub fn health_snapshot(&self, backend_healthy: bool) -> GatewayHealthSnapshot {
        match self.state.lock() {
            Ok(st) => GatewayHealthSnapshot {
                ready: backend_healthy && !st.draining,
                draining: st.draining,
                free_slots: st.total_slots.saturating_sub(st.active_slots),
                total_slots: st.total_slots,
                kv_free_pct: st.kv_free_pct,
                queued_requests: st.waiting.len().min(u32::MAX as usize) as u32,
                generation_epoch: st.generation_epoch,
                kv_quant: st.kv_quant,
            },
            Err(_) => GatewayHealthSnapshot {
                ready: false,
                draining: true,
                free_slots: 0,
                total_slots: 0,
                kv_free_pct: 0.0,
                queued_requests: 0,
                generation_epoch: 0,
                kv_quant: KvQuantMode::RhtInt8,
            },
        }
    }
}

/// RAII guard releasing an active inference slot and waking FIFO waiters immediately on drop.
pub struct InferSlotGuard<'a> {
    ctl: &'a GatewayAdmissionControl,
}

impl Drop for InferSlotGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut st) = self.ctl.state.lock() {
            st.active_slots = st.active_slots.saturating_sub(1);
            self.ctl.cv.notify_all();
        }
    }
}

/// RAII guard enforcing graceful `Drain` state restoration and `generation_epoch` bump on swap.
pub struct DrainGuard<'a> {
    ctl: &'a GatewayAdmissionControl,
    drained_cleanly: bool,
    finished: bool,
}

impl DrainGuard<'_> {
    #[must_use]
    pub const fn drained_cleanly(&self) -> bool {
        self.drained_cleanly
    }

    pub fn finish_permanent_shutdown(mut self) {
        self.finished = true;
    }

    pub fn finish_swap(mut self, next_kv_quant: Option<KvQuantMode>) -> u64 {
        self.finished = true;
        if let Ok(mut st) = self.ctl.state.lock() {
            st.generation_epoch = st.generation_epoch.saturating_add(1);
            if let Some(m) = next_kv_quant {
                st.kv_quant = m;
            }
            st.draining = false;
            self.ctl.cv.notify_all();
            return st.generation_epoch;
        }
        0
    }
}

impl Drop for DrainGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            if let Ok(mut st) = self.ctl.state.lock() {
                st.draining = false;
                self.ctl.cv.notify_all();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use saebyeok_core::{encode_base64, RgbImage};

    #[test]
    fn model_alias_resolution_and_jpeg_array_content_parsing() {
        assert_eq!(
            resolve_requested_model_id(Some("daehan-saebyeok"), "loaded-qwen"),
            "loaded-qwen"
        );
        assert_eq!(
            resolve_requested_model_id(Some("saebyeok-resident"), "loaded-qwen"),
            "loaded-qwen"
        );
        assert_eq!(
            resolve_requested_model_id(Some("daehan-resident"), "loaded-qwen"),
            "loaded-qwen"
        );
        assert_eq!(
            resolve_requested_model_id(Some("explicit-other"), "loaded-qwen"),
            "explicit-other"
        );

        let img = RgbImage::from_raw_rgb24(8, 8, vec![200u8; 8 * 8 * 3]).unwrap();
        let jpg = img.to_jpeg_bytes(90).unwrap();
        let uri = format!("data:image/jpeg;base64,{}", encode_base64(&jpg));
        let body = format!(
            "{{\"model\":\"daehan-saebyeok\",\"messages\":[{{\"role\":\"developer\",\"content\":\"Be accurate\"}},{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"Describe frame\"}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{uri}\"}}}}]}}],\"max_tokens\":64}}"
        );
        let parsed = parse_chat_request_v36(&body, "daehan-saebyeok", true, None)
            .expect("parse multimodal JPEG chat request");
        assert!(parsed.has_images);
        assert_eq!(parsed.infer_req.messages.len(), 2);
        assert_eq!(parsed.infer_req.messages[0].role, BackendChatRole::System);
        assert!(parsed.infer_req.messages[1].content.contains("Describe frame"));
        assert_eq!(parsed.infer_req.messages[1].images.len(), 1);
        assert_eq!(parsed.infer_req.messages[1].images[0].width, 8);

        // Unknown role rejected with 400
        let bad_role = r#"{"messages":[{"role":"hacker","content":"hi"}]}"#;
        assert_eq!(
            parse_chat_request_v36(bad_role, "daehan-saebyeok", true, None)
                .unwrap_err()
                .http_status,
            400
        );
    }
}
