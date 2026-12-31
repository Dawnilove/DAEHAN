// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Hardened pure-Rust stdlib bounded multi-threaded HTTP/1.1 loopback gateway
//! (`saebyeokctl serve-openai`, `#![forbid(unsafe_code)]`, `0` external crates, `0` cloud fallback):
//! - Brand & model identity: `'대한-새벽 (DAEHAN-SAEBYEOK)'`, canonical resident ID
//!   `"daehan-saebyeok"` (`owned_by: "daehan-saebyeok"`), backward-compatible aliases
//!   `"saebyeok-resident"` and `"daehan-resident"`.
//! - Pre-Body 5-stage zero-read security gate (`TE 411 -> Host 421 -> Origin/Sec-Fetch-Site 403 ->
//!   Bearer/x-api-key RBAC 401/403/429 -> CL 413`, `32 MiB` multimodal allowed ONLY after
//!   `ROLE_INFER` auth on vision backends; `/v1/shutdown` permanently `404`).
//! - Multimodal VLM (`PNG` + pure-Rust Baseline `JPEG` + `BMP` + `PPM` + `sensory://<slot>`)
//!   across `/v1/chat/completions`, `/v1/messages`, and `/v1/responses`.
//! - `< 50 ms` (`20 ms` `TcpStream::peek`) client disconnect cancellation propagating straight to
//!   `SLOT_OFF_CANCEL_EPOCH` on `saebyeokd` shared IPC.
//! - Dedicated control-plane headroom + bounded FIFO inference admission (`GatewayAdmissionControl`)
//!   + `/v1/runtime/{status,lease,release,unload}`, `/v1/reclaim`, and `/v1/ros2/state`.

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use saebyeok_contract::{
    IpcControlOp, IpcControlPacket, IpcLargePromptPayload, KvQuantMode, TurnTimingsReport,
};
use saebyeok_core::{
    json_escape_str, parse_json, parse_structured_tool_calls_with_policy, BackendCapabilities,
    BackendChatMessage, BackendChatRole, BackendError, BackendFinishReason, BackendInferRequest,
    BackendInferResponse, BackendKind, BackendToolCall, BackendToolDef, InferenceBackendPort,
    JsonValue, ModelDescriptor, StreamTokenChunk, ToolChoicePolicy, VramLeaseTable, CHUNK_MIB,
    MIN_VRAM_HEADROOM_PCT,
};
use saebyeokd::{
    send_control_over_shared_ipc, send_large_prompt_over_shared_ipc,
    send_large_prompt_stream_over_shared_ipc_cancellable, NativeSaebyeokBackend, SharedIpcRing,
    DEFAULT_SHARED_RING_SLOTS,
};

use crate::agent_compat::{handle_anthropic_count_tokens, handle_anthropic_messages_v36};
use crate::agent_compat_responses::handle_openai_responses_v36;
pub use crate::external_openai::{
    DaemonBackendMode, ExternalOpenAiBackend, ExternalOpenAiConfig, DEFAULT_OPENAI_API_KEY_ENV,
};
use crate::http_gateway_util::{
    classify_ipc_backend_error, unix_epoch_secs, validate_gateway_infer_request, write_http_json,
    write_http_json_with_headers, ClientDisconnectWatcher,
};
use crate::model_pin::{ModelPinError, ModelPinRegistry};
use crate::openai_wire::{
    estimate_reasoning_tokens, format_health_json, format_timings_json, format_usage_json,
    http_status_text, is_resident_model_alias, map_backend_error_to_wire, parse_chat_request_v36,
    probe_tcp_peer_disconnected, sanitize_external_error_message, split_non_stream_reasoning,
    GatewayAdmissionControl, SseReasoningAndToolSplitter, BRAND_DISPLAY_NAME, BRAND_OWNED_BY,
    DEFAULT_QUEUE_TIMEOUT_SECS, MAX_OPENAI_BODY_BYTES,
};
pub use crate::openai_wire::{
    DEFAULT_RESIDENT_MODEL_ID, LEGACY_DAEHAN_RESIDENT_MODEL_ID as LEGACY_RESIDENT_MODEL_ID,
    LEGACY_SAEBYEOK_RESIDENT_MODEL_ID,
};
use crate::ros2_state::read_ros2_state_http_response;
#[cfg(feature = "desktop-motor")]
use crate::solace_bridge::{handle_solace_route, SolaceBridgeState};
use crate::token_store::{
    compute_healthz_hmac, load_or_create_health_hmac_key, now_unix_secs, AuthFailure,
    AuthFailureLimiter, RoleMask, TokenStore, ROLE_ACTUATE, ROLE_ADMIN, ROLE_INFER, ROLE_READ,
};
use crate::vlm::resize_grid::smart_resize_for_slot_cap;
use crate::vlm::wire_images::{
    create_or_open_default_dhsens02, derive_multi_sensory_ring_path, publish_rgb_image_to_dhsens02,
    MAX_IMAGES_PER_REQUEST, MAX_MULTIMODAL_BODY_BYTES,
};
use crate::webui::try_handle_webui_route;

/// Canonical loopback-only bind address for `saebyeokctl serve-openai`.
pub const DEFAULT_OPENAI_BIND_ADDR: &str = "127.0.0.1:18080";
/// Total concurrent HTTP worker ceiling (`16` inference + `8` dedicated control-plane headroom).
pub const MAX_CONCURRENT_HTTP_WORKERS: usize = 24;
/// Concurrent active inference slots managed by [`GatewayAdmissionControl`].
pub const DEFAULT_INFER_SLOTS: u32 = 8;

const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024;
const MAX_HEADERS: usize = 128;
const MAX_TOTAL_HEADER_BYTES: usize = 64 * 1024;
const CLIENT_HEAD_DEADLINE_SECS: u64 = 3;
const CLIENT_BODY_READ_TIMEOUT_SECS: u64 = 20;
const CLIENT_WRITE_TIMEOUT_SECS: u64 = 60;
const BUSY_503_WRITE_TIMEOUT_MS: u64 = 250;

/// Validates that `bind_addr` resolves strictly to a loopback IP (`127.0.0.0/8` or `::1`),
/// rejecting `0.0.0.0`, `[::]`, LAN, and external interfaces fail-closed.
pub fn validate_loopback_bind_addr(bind_addr: &str) -> Result<SocketAddr, String> {
    let trimmed = bind_addr.trim();
    if trimmed.is_empty() {
        return Err("bind address must not be empty".to_owned());
    }
    if let Some(port_str) = trimmed.strip_prefix("localhost:") {
        let port = port_str
            .parse::<u16>()
            .map_err(|_| format!("invalid port in loopback bind address '{trimmed}'"))?;
        return Ok(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port));
    }
    let addr: SocketAddr = trimmed.parse().map_err(|_| {
        format!(
            "invalid loopback bind address '{trimmed}' (expected 127.0.0.1:<port> or [::1]:<port>)"
        )
    })?;
    if !addr.ip().is_loopback() {
        return Err(format!(
            "non-loopback bind address '{}' rejected fail-closed (only loopback 127.0.0.1 or [::1] allowed)",
            addr.ip()
        ));
    }
    Ok(addr)
}

/// Configuration for `saebyeokctl serve-openai`.
#[derive(Debug, Clone)]
pub struct OpenAiServerConfig {
    pub bind_addr: String,
    pub allowed_hosts: Vec<String>,
    pub backend_mode: DaemonBackendMode,
    pub model_dir: Option<PathBuf>,
    pub ipc_ring_path: Option<PathBuf>,
    pub sensory_ring_path: Option<PathBuf>,
    pub ros2_state_path: Option<PathBuf>,
    pub openai_endpoint: Option<String>,
    pub openai_model: Option<String>,
    pub openai_api_key_env: String,
    pub prefer_sim: bool,
    pub max_seq_len: usize,
    pub max_requests: Option<u64>,
    pub queue_timeout_secs: u64,
    pub gate_agent_sock: Option<PathBuf>,
    pub hmac_key_file: Option<PathBuf>,
    pub token_store_path: Option<PathBuf>,
    pub models_toml_path: Option<PathBuf>,
    pub health_hmac_key_file: Option<PathBuf>,
}

impl Default for OpenAiServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: DEFAULT_OPENAI_BIND_ADDR.to_owned(),
            allowed_hosts: Vec::new(),
            backend_mode: DaemonBackendMode::Native,
            model_dir: None,
            ipc_ring_path: None,
            sensory_ring_path: None,
            ros2_state_path: None,
            openai_endpoint: None,
            openai_model: None,
            openai_api_key_env: DEFAULT_OPENAI_API_KEY_ENV.to_owned(),
            prefer_sim: false,
            max_seq_len: 4096,
            max_requests: None,
            queue_timeout_secs: DEFAULT_QUEUE_TIMEOUT_SECS,
            gate_agent_sock: None,
            hmac_key_file: None,
            token_store_path: None,
            models_toml_path: None,
            health_hmac_key_file: None,
        }
    }
}

fn serialize_tool_defs_json(tools: &[BackendToolDef]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let items: Vec<String> = tools
        .iter()
        .map(|t| {
            let params = if t.parameters_json.trim().is_empty() {
                "{}"
            } else {
                t.parameters_json.trim()
            };
            format!(
                "{{\"type\":\"function\",\"function\":{{\"name\":{},\"description\":{},\"parameters\":{params}}}}}",
                json_escape_str(&t.name),
                json_escape_str(&t.description),
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

fn parse_tool_calls_from_ipc_json(raw: &str) -> Vec<BackendToolCall> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let Ok(JsonValue::Array(arr)) = parse_json(trimmed) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (idx, item) in arr.iter().enumerate() {
        let id = item
            .get("id")
            .and_then(JsonValue::as_str)
            .map_or_else(|| format!("call_ipc_{idx}"), str::to_owned);
        let name = item
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let arguments_json = match item.get("arguments") {
            Some(JsonValue::String(s)) => s.clone(),
            Some(other) => other.to_json_string(),
            None => "{}".to_owned(),
        };
        if !name.is_empty() {
            out.push(BackendToolCall {
                id,
                name,
                arguments_json,
            });
        }
    }
    out
}

fn finish_code_to_reason(code: u8) -> BackendFinishReason {
    match code {
        2 => BackendFinishReason::Length,
        3 => BackendFinishReason::ToolCalls,
        4 => BackendFinishReason::Cancelled,
        _ => BackendFinishReason::Stop,
    }
}

/// Formats multi-turn messages with explicit ChatML boundaries (`<|im_start|>role...<|im_end|>`)
/// when assistant/tool turns are present so user strings cannot spoof role delimiters, while
/// keeping single-turn user prompts clean for PrefixStateSnapshot parity.
#[must_use]
pub fn format_multiturn_chatml_messages(
    messages: &[BackendChatMessage],
) -> (Option<String>, String) {
    let mut system_parts = Vec::new();
    let mut turns: Vec<&BackendChatMessage> = Vec::new();
    for m in messages {
        if m.role == BackendChatRole::System {
            if !m.content.is_empty() {
                system_parts.push(m.content.as_str());
            }
        } else {
            turns.push(m);
        }
    }
    let sys = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n"))
    };

    if turns.len() == 1 && turns[0].role == BackendChatRole::User {
        return (sys, turns[0].content.clone());
    }

    let mut out = String::new();
    for m in turns {
        match m.role {
            BackendChatRole::User => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&m.content);
                out.push_str("<|im_end|>\n");
            }
            BackendChatRole::Assistant => {
                out.push_str("<|im_start|>assistant\n");
                out.push_str(&m.content);
                out.push_str("<|im_end|>\n");
            }
            BackendChatRole::Tool => {
                out.push_str("<|im_start|>user\n<tool_response>\n");
                out.push_str(&m.content);
                out.push_str("\n</tool_response><|im_end|>\n");
            }
            BackendChatRole::System => {}
        }
    }
    out.push_str("<|im_start|>assistant\n");
    (sys, out)
}

/// [`InferenceBackendPort`] bridge forwarding requests to a resident `saebyeokd` daemon over
/// `MAP_SHARED` `SharedIpcRing` (`--ipc-ring <PATH>`) with `DHSENS02` VLM staging, `< 50 ms`
/// `SLOT_OFF_CANCEL_EPOCH` cancellation, and live runtime VRAM lease/reclaim RPCs.
pub struct IpcRingOpenAiBackend {
    ipc_ring_path: PathBuf,
    sensory_ring_override: Option<PathBuf>,
    model_id: RwLock<String>,
    unloaded: AtomicBool,
    req_seq: AtomicU64,
    multimodal_stage_lock: Mutex<()>,
    last_turn_timings: RwLock<TurnTimingsReport>,
    last_kv_free_pct: RwLock<f32>,
}

impl IpcRingOpenAiBackend {
    #[must_use]
    pub fn new(ipc_ring_path: PathBuf, model_id: impl Into<String>) -> Self {
        Self {
            ipc_ring_path,
            sensory_ring_override: None,
            model_id: RwLock::new(model_id.into()),
            unloaded: AtomicBool::new(false),
            req_seq: AtomicU64::new(1),
            multimodal_stage_lock: Mutex::new(()),
            last_turn_timings: RwLock::new(TurnTimingsReport::default()),
            last_kv_free_pct: RwLock::new(100.0),
        }
    }

    #[must_use]
    pub fn with_sensory_ring_path(mut self, path: Option<PathBuf>) -> Self {
        self.sensory_ring_override = path;
        self
    }

    #[must_use]
    pub fn last_turn_timings(&self) -> TurnTimingsReport {
        self.last_turn_timings
            .read()
            .map(|g| *g)
            .unwrap_or_default()
    }

    #[must_use]
    pub fn last_kv_free_pct(&self) -> f32 {
        self.last_kv_free_pct.read().map(|g| *g).unwrap_or(100.0)
    }

    fn current_model_id(&self) -> String {
        self.model_id
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| DEFAULT_RESIDENT_MODEL_ID.to_owned())
    }

    fn ensure_model_matches(&self, req_model_id: &str) -> Result<(), BackendError> {
        if self.unloaded.load(Ordering::Acquire) {
            return Err(BackendError::BackendUnavailable(
                "resident model is currently unloaded (POST /v1/models/load required)".to_owned(),
            ));
        }
        let cur = self.current_model_id();
        if req_model_id == cur || is_resident_model_alias(req_model_id) {
            Ok(())
        } else {
            Err(BackendError::ModelNotFound(req_model_id.to_owned()))
        }
    }

    /// Stages decoded multimodal `RgbImage`s into `ipc_0..ipc_7` slots of `sensory_multi.ring`
    /// (`DHSENS02`), smart-resizing oversized frames onto a `32x32` ViT grid when needed.
    pub fn stage_multimodal_images(
        &self,
        req: &BackendInferRequest,
    ) -> Result<Vec<String>, BackendError> {
        let images: Vec<&saebyeok_core::RgbImage> =
            req.messages.iter().flat_map(|m| m.images.iter()).collect();
        if images.is_empty() {
            return Ok(Vec::new());
        }
        if images.len() > MAX_IMAGES_PER_REQUEST {
            return Err(BackendError::InvalidRequest(format!(
                "too many images ({}) for IPC sensory_multi.ring staging (max {MAX_IMAGES_PER_REQUEST})",
                images.len()
            )));
        }
        let sensory_path = self
            .sensory_ring_override
            .clone()
            .unwrap_or_else(|| derive_multi_sensory_ring_path(&self.ipc_ring_path));
        let ring = create_or_open_default_dhsens02(&sensory_path).map_err(|e| {
            BackendError::BackendUnavailable(format!(
                "failed to open sensory_multi.ring for IPC image staging: {e}"
            ))
        })?;
        let now_ns = unix_epoch_secs().saturating_mul(1_000_000_000);
        let cap = ring.slot_payload_cap();
        let mut slot_names = Vec::with_capacity(images.len());
        for (idx, img) in images.into_iter().enumerate() {
            let slot_name = format!("ipc_{idx}");
            if img.data.len() <= cap {
                publish_rgb_image_to_dhsens02(&ring, &slot_name, img, now_ns)
                    .map_err(|e| BackendError::InvalidRequest(format!("stage {slot_name}: {e}")))?;
            } else {
                let (resized, _) = smart_resize_for_slot_cap(img, cap).map_err(|e| {
                    BackendError::InvalidRequest(format!("resize {slot_name}: {e}"))
                })?;
                publish_rgb_image_to_dhsens02(&ring, &slot_name, &resized, now_ns)
                    .map_err(|e| BackendError::InvalidRequest(format!("stage {slot_name}: {e}")))?;
            }
            slot_names.push(slot_name);
        }
        Ok(slot_names)
    }

    #[must_use]
    pub fn build_large_prompt(
        &self,
        req: &BackendInferRequest,
        stream: bool,
        sensory_slots: Vec<String>,
    ) -> IpcLargePromptPayload {
        let (sys_opt, body) = format_multiturn_chatml_messages(&req.messages);
        let system_utf8 = sys_opt.unwrap_or_default();
        let tool_choice_utf8 = match &req.tool_choice {
            ToolChoicePolicy::Auto => String::new(),
            ToolChoicePolicy::None => "none".to_owned(),
            ToolChoicePolicy::Required => "required".to_owned(),
            ToolChoicePolicy::Named(name) => format!("named:{}", name.trim()),
        };
        let has_external_images = !sensory_slots.is_empty();
        let temp_milli = (req.temperature.clamp(0.0, 2.0) * 1000.0).round() as u16;
        let top_p_milli = (req.top_p.clamp(0.0, 1.0) * 1000.0).round() as u16;
        IpcLargePromptPayload {
            request_id: self.req_seq.fetch_add(1, Ordering::Relaxed),
            max_new_tokens: req.max_tokens.max(1),
            temperature_milli: temp_milli,
            top_p_milli,
            tainted: has_external_images,
            stream,
            enable_thinking: req.enable_thinking,
            seed: req.seed,
            model_id: req.model_id.clone(),
            prompt_utf8: body,
            stop_sequences: req.stop_sequences.clone(),
            tools_json: serialize_tool_defs_json(&req.tools),
            sensory_slots,
            system_utf8,
            tool_choice_utf8,
        }
    }

    /// Streaming IPC round-trip propagating `cancel_flag` to `SLOT_OFF_CANCEL_EPOCH` in `< 50 ms`.
    pub fn infer_stream_cancellable(
        &self,
        req: &BackendInferRequest,
        cancel_flag: Option<&AtomicBool>,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        validate_gateway_infer_request(req)?;
        self.ensure_model_matches(&req.model_id)?;
        let t0 = Instant::now();
        let has_images = req.messages.iter().any(|m| !m.images.is_empty());
        let _mm_guard = if has_images {
            Some(
                self.multimodal_stage_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            )
        } else {
            None
        };
        let sensory_slots = self.stage_multimodal_images(req)?;
        let payload = self.build_large_prompt(req, true, sensory_slots);
        let mut content = String::new();
        let mut prompt_tokens = 0u32;
        let mut completion_tokens = 0u32;
        let mut first_token_ms: Option<f64> = None;
        let mut finish_reason = BackendFinishReason::Stop;
        let mut error_msg: Option<String> = None;

        send_large_prompt_stream_over_shared_ipc_cancellable(
            &self.ipc_ring_path,
            &payload,
            Duration::from_secs(180),
            cancel_flag,
            |delta| {
                let is_legacy_err = delta.is_final
                    && delta.finish_reason_code == 4
                    && delta.prompt_tokens == 0
                    && delta.completion_tokens == 0
                    && delta.text_delta.starts_with("ERROR:");
                if delta.is_error() || is_legacy_err {
                    error_msg = Some(delta.text_delta.clone());
                    return false;
                }
                if first_token_ms.is_none() && (!delta.text_delta.is_empty() || delta.is_final) {
                    first_token_ms = Some((t0.elapsed().as_secs_f64() * 1000.0).max(0.001));
                }
                if !delta.text_delta.is_empty() {
                    content.push_str(&delta.text_delta);
                }
                if delta.prompt_tokens > 0 {
                    prompt_tokens = delta.prompt_tokens;
                }
                if delta.completion_tokens > 0 {
                    completion_tokens = delta.completion_tokens;
                }
                if delta.is_final {
                    finish_reason = finish_code_to_reason(delta.finish_reason_code);
                }
                let chunk = StreamTokenChunk {
                    token_id: delta.token_id,
                    text_delta: delta.text_delta.clone(),
                    is_final: delta.is_final,
                    finish_reason: if delta.is_final {
                        Some(finish_reason.as_str().to_owned())
                    } else {
                        None
                    },
                    prompt_tokens,
                    completion_tokens,
                };
                let keep = on_chunk(&chunk);
                if !keep && !delta.is_final {
                    finish_reason = BackendFinishReason::Cancelled;
                }
                keep
            },
        )
        .map_err(BackendError::BackendUnavailable)?;

        if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
            finish_reason = BackendFinishReason::Cancelled;
        }
        if let Some(err) = error_msg {
            return Err(classify_ipc_backend_error(&err));
        }

        let (cleaned, tool_calls) = if !req.tools.is_empty()
            || content.contains("<tool_call>")
            || content.contains("<|tool_call|>")
        {
            parse_structured_tool_calls_with_policy(&content, &req.tools, &req.tool_choice)
        } else {
            (content.clone(), Vec::new())
        };
        let final_content = if tool_calls.is_empty() {
            content
        } else {
            cleaned
        };
        if !tool_calls.is_empty() && finish_reason != BackendFinishReason::Cancelled {
            finish_reason = BackendFinishReason::ToolCalls;
        }

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
        let ttft_ms = first_token_ms.unwrap_or(elapsed_ms).min(elapsed_ms);
        let decode_ms = (elapsed_ms - ttft_ms).max(0.001);
        let tps = f64::from(completion_tokens) * 1000.0 / elapsed_ms;
        if let Ok(mut g) = self.last_turn_timings.write() {
            *g = TurnTimingsReport {
                ttft_ms,
                prefill_tok_s: if ttft_ms > 0.0 {
                    f64::from(prompt_tokens) * 1000.0 / ttft_ms
                } else {
                    0.0
                },
                decode_tok_s: if decode_ms > 0.0 {
                    f64::from(completion_tokens) * 1000.0 / decode_ms
                } else {
                    0.0
                },
                ..TurnTimingsReport::default()
            };
        }
        Ok(BackendInferResponse {
            model_id: self.current_model_id(),
            content: final_content,
            tool_calls,
            finish_reason,
            prompt_tokens,
            completion_tokens,
            elapsed_ms,
            tokens_per_sec: tps,
        })
    }

    pub fn send_control_rpc(
        &self,
        op: IpcControlOp,
        payload_json: &str,
        timeout: Duration,
    ) -> Result<String, String> {
        let pkt = IpcControlPacket {
            op,
            request_id: self.req_seq.fetch_add(1, Ordering::Relaxed),
            max_new_tokens: 0,
            temperature_milli: 0,
            tainted: false,
            use_sensory_ring: false,
            prompt_utf8: payload_json.to_owned(),
            image_path_utf8: String::new(),
        };
        let (resp, _) = send_control_over_shared_ipc(&self.ipc_ring_path, &pkt, timeout)?;
        Ok(resp.text_utf8)
    }
}

impl InferenceBackendPort for IpcRingOpenAiBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeSaebyeok
    }

    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        if self.unloaded.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }
        let id = self.current_model_id();
        Ok(vec![ModelDescriptor {
            id: id.clone(),
            display_name: format!("{BRAND_DISPLAY_NAME} ({id})"),
            backend: BackendKind::NativeSaebyeok,
            arch_spec: None,
            capabilities: self.capabilities(),
            quantization_label: "saebyeokd-ipc".to_owned(),
        }])
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: true,
            supports_speculative: true,
            supports_ple: true,
            max_context_tokens: 32_768,
        }
    }

    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        validate_gateway_infer_request(req)?;
        self.ensure_model_matches(&req.model_id)?;
        let t0 = Instant::now();
        let has_images = req.messages.iter().any(|m| !m.images.is_empty());
        let _mm_guard = if has_images {
            Some(
                self.multimodal_stage_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            )
        } else {
            None
        };
        let sensory_slots = self.stage_multimodal_images(req)?;
        let payload = self.build_large_prompt(req, false, sensory_slots);
        let (resp, rtt_ms) = send_large_prompt_over_shared_ipc(
            &self.ipc_ring_path,
            &payload,
            Duration::from_secs(180),
        )
        .map_err(BackendError::BackendUnavailable)?;
        let is_legacy_err = resp.finish_reason_code == 4
            && resp.prompt_tokens == 0
            && resp.completion_tokens == 0
            && resp.text_utf8.starts_with("ERROR:");
        if resp.is_error() || is_legacy_err {
            return Err(classify_ipc_backend_error(&resp.text_utf8));
        }
        if let Some(timings) = resp.timings {
            if let Ok(mut g) = self.last_turn_timings.write() {
                *g = timings;
            }
            if let Ok(mut g) = self.last_kv_free_pct.write() {
                *g = resp.kv_free_pct;
            }
        }
        let tool_calls = parse_tool_calls_from_ipc_json(&resp.tool_calls_json);
        let finish_reason = if !tool_calls.is_empty() {
            BackendFinishReason::ToolCalls
        } else {
            finish_code_to_reason(resp.finish_reason_code)
        };
        let elapsed_ms = rtt_ms.max(t0.elapsed().as_secs_f64() * 1000.0).max(0.001);
        let tps = f64::from(resp.completion_tokens) * 1000.0 / elapsed_ms;
        Ok(BackendInferResponse {
            model_id: self.current_model_id(),
            content: resp.text_utf8,
            tool_calls,
            finish_reason,
            prompt_tokens: resp.prompt_tokens,
            completion_tokens: resp.completion_tokens,
            elapsed_ms,
            tokens_per_sec: tps,
        })
    }

    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        self.infer_stream_cancellable(req, None, on_chunk)
    }

    fn hot_swap_model(&self, model_dir: &str) -> Result<ModelDescriptor, BackendError> {
        let resp_text = self
            .send_control_rpc(
                IpcControlOp::HotSwapModel,
                model_dir,
                Duration::from_secs(240),
            )
            .map_err(BackendError::BackendUnavailable)?;
        if resp_text.starts_with("ERROR:") {
            return Err(classify_ipc_backend_error(&resp_text));
        }
        let new_id = parse_json(&resp_text)
            .ok()
            .and_then(|v| v.get("model").and_then(JsonValue::as_str).map(str::to_owned))
            .unwrap_or_else(|| {
                PathBuf::from(model_dir)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(DEFAULT_RESIDENT_MODEL_ID)
                    .to_owned()
            });
        if let Ok(mut g) = self.model_id.write() {
            *g = new_id.clone();
        }
        self.unloaded.store(false, Ordering::Release);
        Ok(ModelDescriptor {
            id: new_id.clone(),
            display_name: format!("{BRAND_DISPLAY_NAME} ({new_id})"),
            backend: BackendKind::NativeSaebyeok,
            arch_spec: None,
            capabilities: self.capabilities(),
            quantization_label: "saebyeokd-ipc".to_owned(),
        })
    }

    fn unload_model(&self) -> Result<(), BackendError> {
        let resp_text = self
            .send_control_rpc(IpcControlOp::UnloadModel, "", Duration::from_secs(30))
            .map_err(BackendError::BackendUnavailable)?;
        if resp_text.starts_with("ERROR:") {
            return Err(classify_ipc_backend_error(&resp_text));
        }
        self.unloaded.store(true, Ordering::Release);
        Ok(())
    }

    fn health_check(&self) -> Result<(), BackendError> {
        let ring = SharedIpcRing::open_client(&self.ipc_ring_path, DEFAULT_SHARED_RING_SLOTS)
            .map_err(|e| BackendError::BackendUnavailable(e.to_string()))?;
        if ring.daemon_pid() == 0 || ring.shutdown_requested() {
            return Err(BackendError::BackendUnavailable(
                "resident saebyeokd not active".to_owned(),
            ));
        }
        Ok(())
    }
}

struct BuiltBackendBundle {
    backend: Arc<dyn InferenceBackendPort>,
    ipc_backend: Option<Arc<IpcRingOpenAiBackend>>,
    default_model_id: String,
    sensory_ring_path: Option<PathBuf>,
}

fn build_backend(cfg: &OpenAiServerConfig) -> Result<BuiltBackendBundle, String> {
    if cfg.backend_mode == DaemonBackendMode::ExternalOpenAi {
        let ep = cfg
            .openai_endpoint
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or("--openai-endpoint <URL> is required with --backend openai")?;
        let model = cfg
            .openai_model
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or("--openai-model <NAME> is required with --backend openai")?;
        let mut ext_cfg = ExternalOpenAiConfig::new(ep, model);
        ext_cfg.api_key_env = cfg.openai_api_key_env.clone();
        let backend = ExternalOpenAiBackend::new(ext_cfg).map_err(|e| e.to_string())?;
        return Ok(BuiltBackendBundle {
            backend: Arc::new(backend),
            ipc_backend: None,
            default_model_id: model.to_owned(),
            sensory_ring_path: cfg.sensory_ring_path.clone(),
        });
    }

    if let Some(ref model_dir) = cfg.model_dir {
        let backend = NativeSaebyeokBackend::load(model_dir, cfg.prefer_sim, cfg.max_seq_len)?;
        let default_id = backend.model_id();
        return Ok(BuiltBackendBundle {
            backend: Arc::new(backend),
            ipc_backend: None,
            default_model_id: default_id,
            sensory_ring_path: cfg.sensory_ring_path.clone(),
        });
    }

    if let Some(ref ipc_ring) = cfg.ipc_ring_path {
        let sensory = cfg
            .sensory_ring_path
            .clone()
            .or_else(|| Some(derive_multi_sensory_ring_path(ipc_ring)));
        let ipc = Arc::new(
            IpcRingOpenAiBackend::new(ipc_ring.clone(), DEFAULT_RESIDENT_MODEL_ID)
                .with_sensory_ring_path(sensory.clone()),
        );
        let dyn_backend: Arc<dyn InferenceBackendPort> = ipc.clone();
        return Ok(BuiltBackendBundle {
            backend: dyn_backend,
            ipc_backend: Some(ipc),
            default_model_id: DEFAULT_RESIDENT_MODEL_ID.to_owned(),
            sensory_ring_path: sensory,
        });
    }

    Err("serve-openai requires --model-dir <DIR>, --ipc-ring <PATH>, or --backend openai --openai-endpoint <URL> --openai-model <NAME>".to_owned())
}

fn format_tool_calls_openai_json(tool_calls: &[BackendToolCall]) -> String {
    let items: Vec<String> = tool_calls
        .iter()
        .enumerate()
        .map(|(idx, tc)| {
            format!(
                "{{\"index\":{idx},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                json_escape_str(&tc.id),
                json_escape_str(&tc.name),
                json_escape_str(&tc.arguments_json),
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

#[derive(Debug)]
struct ParsedHttpHead {
    method: String,
    path: String,
    raw_query: Option<String>,
    content_length: usize,
    has_transfer_encoding: bool,
    host: Option<String>,
    origin: Option<String>,
    sec_fetch_site: Option<String>,
    authorization: Option<String>,
    x_api_key: Option<String>,
    x_goog_api_key: Option<String>,
}

fn is_allowed_host_authority(authority: &str, allowed_hosts: &[String]) -> bool {
    let trimmed = authority.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b <= 0x20 || b == 0x7F || matches!(b, b'/' | b'\\' | b'@' | b'?' | b'#'))
    {
        return false;
    }
    if allowed_hosts
        .iter()
        .any(|h| h.trim().eq_ignore_ascii_case(trimmed))
    {
        return true;
    }
    if let Some(after_bracket) = trimmed.strip_prefix('[') {
        let Some(close_idx) = after_bracket.find(']') else {
            return false;
        };
        let host_part = &after_bracket[..close_idx];
        let rem = &after_bracket[close_idx + 1..];
        if !rem.is_empty() {
            let Some(port_str) = rem.strip_prefix(':') else {
                return false;
            };
            let Ok(port) = port_str.parse::<u16>() else {
                return false;
            };
            if port == 0 {
                return false;
            }
        }
        return host_part
            .parse::<Ipv6Addr>()
            .is_ok_and(|ipv6| ipv6.is_loopback());
    }

    let (host_part, port_opt) = match trimmed.split_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (trimmed, None),
    };
    if host_part.is_empty() || host_part.contains(':') {
        return false;
    }
    if let Some(port_str) = port_opt {
        let Ok(port) = port_str.parse::<u16>() else {
            return false;
        };
        if port == 0 {
            return false;
        }
    }
    if host_part.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(ipv4) = host_part.parse::<Ipv4Addr>() {
        return ipv4.is_loopback();
    }
    allowed_hosts
        .iter()
        .any(|h| h.trim().eq_ignore_ascii_case(host_part))
}

fn is_allowed_host_header(raw_host: Option<&str>, allowed_hosts: &[String]) -> bool {
    raw_host.is_some_and(|h| is_allowed_host_authority(h, allowed_hosts))
}

fn is_allowed_origin_header(raw_origin: &str, allowed_hosts: &[String]) -> bool {
    let trimmed = raw_origin.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("null")
        || trimmed.bytes().any(|b| b <= 0x20 || b == 0x7F)
    {
        return false;
    }
    let Some(authority) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
    else {
        return false;
    };
    // Exact scheme://host[:port] match ONLY (no trailing slash, path, or query suffix).
    is_allowed_host_authority(authority, allowed_hosts)
}

#[derive(Debug)]
enum HttpHeadError {
    HeaderTooLarge(&'static str),
    BadRequest(String),
    Io(String),
}

fn read_bounded_http_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    context: &str,
) -> Result<Option<(usize, String)>, HttpHeadError> {
    let mut buf = Vec::new();
    let n = reader
        .by_ref()
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut buf)
        .map_err(|e| HttpHeadError::Io(format!("{context}: {e}")))?;
    if n == 0 {
        return Ok(None);
    }
    if n > max_bytes {
        return Err(HttpHeadError::HeaderTooLarge(
            "HTTP request line or header exceeds 8 KiB limit",
        ));
    }
    let line = String::from_utf8(buf)
        .map_err(|_| HttpHeadError::BadRequest(format!("{context}: invalid UTF-8")))?;
    Ok(Some((n, line)))
}

fn parse_strict_ascii_usize(raw: &str) -> Option<usize> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    raw.parse::<usize>().ok()
}

fn read_http_request_head_with_deadline<R: BufRead>(
    reader: &mut R,
    deadline_stream: Option<&TcpStream>,
) -> Result<Option<ParsedHttpHead>, HttpHeadError> {
    let head_deadline = Instant::now() + Duration::from_secs(CLIENT_HEAD_DEADLINE_SECS);
    let refresh_deadline = |sock: Option<&TcpStream>| -> Result<(), HttpHeadError> {
        if let Some(s) = sock {
            let now = Instant::now();
            if now >= head_deadline {
                return Err(HttpHeadError::Io(
                    "HTTP header read exceeded 3s total deadline".to_owned(),
                ));
            }
            let _ = s.set_read_timeout(Some(head_deadline.saturating_duration_since(now)));
        }
        Ok(())
    };

    refresh_deadline(deadline_stream)?;
    let Some((req_n, req_line)) =
        read_bounded_http_line(reader, MAX_REQUEST_LINE_BYTES, "read HTTP request line")?
    else {
        return Ok(None);
    };
    if !req_line.ends_with('\n') {
        return Err(HttpHeadError::BadRequest(
            "incomplete HTTP request line (EOF before LF)".to_owned(),
        ));
    }

    let trimmed_req = req_line.trim_end_matches(['\r', '\n']);
    let tokens: Vec<&str> = trimmed_req.split_whitespace().collect();
    if tokens.len() != 3 {
        return Err(HttpHeadError::BadRequest(
            "malformed HTTP request line (expected METHOD SP TARGET SP HTTP/1.x)".to_owned(),
        ));
    }
    let method = tokens[0].to_owned();
    let raw_target = tokens[1];
    let version = tokens[2];
    if !matches!(version, "HTTP/1.1" | "HTTP/1.0") {
        return Err(HttpHeadError::BadRequest(format!(
            "unsupported HTTP version '{version}'"
        )));
    }
    if !raw_target.starts_with('/') {
        return Err(HttpHeadError::BadRequest(
            "HTTP request target must start with '/'".to_owned(),
        ));
    }
    let (path, raw_query) = match raw_target.split_once('?') {
        Some((p, q)) => (p.to_owned(), Some(q.to_owned())),
        None => (raw_target.to_owned(), None),
    };

    let mut content_length = 0usize;
    let mut saw_content_length = false;
    let mut has_transfer_encoding = false;
    let mut host: Option<String> = None;
    let mut origin: Option<String> = None;
    let mut sec_fetch_site: Option<String> = None;
    let mut authorization: Option<String> = None;
    let mut x_api_key: Option<String> = None;
    let mut x_goog_api_key: Option<String> = None;
    let mut header_count = 0usize;
    let mut total_header_bytes = req_n;
    if total_header_bytes > MAX_TOTAL_HEADER_BYTES {
        return Err(HttpHeadError::HeaderTooLarge(
            "HTTP headers exceed 64 KiB total limit",
        ));
    }

    let mut saw_blank_terminator = false;
    loop {
        refresh_deadline(deadline_stream)?;
        let Some((n, line)) =
            read_bounded_http_line(reader, MAX_REQUEST_LINE_BYTES, "read HTTP header")?
        else {
            break;
        };
        if line == "\r\n" || line == "\n" {
            saw_blank_terminator = true;
            break;
        }
        if !line.ends_with('\n') {
            return Err(HttpHeadError::BadRequest(
                "incomplete HTTP header line".to_owned(),
            ));
        }
        header_count = header_count.saturating_add(1);
        if header_count > MAX_HEADERS {
            return Err(HttpHeadError::HeaderTooLarge(
                "HTTP header count exceeds 128 limit",
            ));
        }
        total_header_bytes = total_header_bytes.saturating_add(n);
        if total_header_bytes > MAX_TOTAL_HEADER_BYTES {
            return Err(HttpHeadError::HeaderTooLarge(
                "HTTP headers exceed 64 KiB total limit",
            ));
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err(HttpHeadError::BadRequest(
                "malformed HTTP header line (missing ':')".to_owned(),
            ));
        };
        let key = k.trim();
        let val = v.trim();
        if key.is_empty() || key.bytes().any(|b| b <= 0x20 || b == 0x7F) {
            return Err(HttpHeadError::BadRequest(
                "invalid HTTP header field name".to_owned(),
            ));
        }
        if key.eq_ignore_ascii_case("transfer-encoding") {
            has_transfer_encoding = true;
        } else if key.eq_ignore_ascii_case("content-length") {
            if saw_content_length {
                return Err(HttpHeadError::BadRequest(
                    "duplicate Content-Length header".to_owned(),
                ));
            }
            saw_content_length = true;
            content_length = parse_strict_ascii_usize(val).ok_or_else(|| {
                HttpHeadError::BadRequest("invalid Content-Length header".to_owned())
            })?;
        } else if key.eq_ignore_ascii_case("host") {
            if host.is_some() {
                return Err(HttpHeadError::BadRequest(
                    "duplicate Host header".to_owned(),
                ));
            }
            host = Some(val.to_owned());
        } else if key.eq_ignore_ascii_case("origin") {
            if origin.is_some() {
                return Err(HttpHeadError::BadRequest(
                    "duplicate Origin header".to_owned(),
                ));
            }
            origin = Some(val.to_owned());
        } else if key.eq_ignore_ascii_case("sec-fetch-site") {
            sec_fetch_site = Some(val.to_owned());
        } else if key.eq_ignore_ascii_case("authorization") {
            if authorization.is_some() {
                return Err(HttpHeadError::BadRequest(
                    "duplicate Authorization header".to_owned(),
                ));
            }
            authorization = Some(val.to_owned());
        } else if key.eq_ignore_ascii_case("x-api-key") {
            if x_api_key.is_some() {
                return Err(HttpHeadError::BadRequest(
                    "duplicate x-api-key header".to_owned(),
                ));
            }
            x_api_key = Some(val.to_owned());
        } else if key.eq_ignore_ascii_case("x-goog-api-key") {
            if x_goog_api_key.is_some() {
                return Err(HttpHeadError::BadRequest(
                    "duplicate x-goog-api-key header".to_owned(),
                ));
            }
            x_goog_api_key = Some(val.to_owned());
        }
    }

    if !saw_blank_terminator {
        return Err(HttpHeadError::BadRequest(
            "incomplete HTTP request headers (EOF before blank line)".to_owned(),
        ));
    }

    Ok(Some(ParsedHttpHead {
        method,
        path,
        raw_query,
        content_length,
        has_transfer_encoding,
        host,
        origin,
        sec_fetch_site,
        authorization,
        x_api_key,
        x_goog_api_key,
    }))
}

#[cfg(test)]
fn read_http_request_head<R: BufRead>(
    reader: &mut R,
) -> Result<Option<ParsedHttpHead>, HttpHeadError> {
    read_http_request_head_with_deadline(reader, None)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RouteRoleRequirement {
    Unauthenticated,
    AllOf(u8),
    AnyOf(u8),
}

impl RouteRoleRequirement {
    fn is_satisfied_by(self, mask: RoleMask) -> bool {
        match self {
            Self::Unauthenticated => true,
            Self::AllOf(req) => mask.has_all(req),
            Self::AnyOf(req) => mask.has_any(req),
        }
    }

    const fn required_bits(self) -> u8 {
        match self {
            Self::Unauthenticated => 0,
            Self::AllOf(b) | Self::AnyOf(b) => b,
        }
    }
}

fn required_role_for_route(method: &str, path: &str) -> RouteRoleRequirement {
    if method == "GET" && path == "/healthz" {
        return RouteRoleRequirement::Unauthenticated;
    }
    if method == "POST" && (path == "/v1/shutdown" || path == "/shutdown") {
        return RouteRoleRequirement::Unauthenticated;
    }
    match (method, path) {
        ("GET", "/readyz")
        | ("GET", "/health")
        | ("GET", "/v1/health")
        | ("GET", "/v1/models")
        | ("GET", "/v1/runtime/status")
        | ("GET", "/v1/ros2/state") => RouteRoleRequirement::AllOf(ROLE_READ),
        ("GET", p) if p == "/ui" || p.starts_with("/ui/") => RouteRoleRequirement::AllOf(ROLE_READ),
        ("POST", "/v1/chat/completions")
        | ("POST", "/v1/messages")
        | ("POST", "/v1/messages/count_tokens")
        | ("POST", "/v1/responses")
        | ("POST", "/v1/embeddings") => RouteRoleRequirement::AllOf(ROLE_INFER),
        ("POST", "/v1/runtime/lease") | ("POST", "/v1/runtime/release") => {
            RouteRoleRequirement::AnyOf(ROLE_INFER | ROLE_ADMIN)
        }
        ("POST", "/v1/models/load")
        | ("POST", "/v1/models/unload")
        | ("POST", "/v1/runtime/unload")
        | ("POST", "/v1/reclaim")
        | ("GET", "/v1/admin/tokens") => RouteRoleRequirement::AllOf(ROLE_ADMIN),
        ("POST", p) if p.starts_with("/v1/admin/tokens/") => {
            RouteRoleRequirement::AllOf(ROLE_ADMIN)
        }
        (_, p) if p.starts_with("/v1/solace/") => RouteRoleRequirement::AllOf(ROLE_ACTUATE),
        _ => RouteRoleRequirement::AllOf(ROLE_READ),
    }
}

fn is_multimodal_infer_route(method: &str, path: &str) -> bool {
    method == "POST"
        && matches!(
            path,
            "/v1/chat/completions"
                | "/v1/messages"
                | "/v1/messages/count_tokens"
                | "/v1/responses"
        )
}

fn query_contains_forbidden_secret_param(query: &str) -> bool {
    query.split('&').any(|pair| {
        let key = pair.split('=').next().unwrap_or("");
        key.eq_ignore_ascii_case("token")
            || key.eq_ignore_ascii_case("api_key")
            || key.eq_ignore_ascii_case("key")
    })
}

pub(crate) struct RemoteSecurityState {
    pub token_store: Option<Arc<TokenStore>>,
    pub auth_limiter: Arc<AuthFailureLimiter>,
    pub model_pins: Option<Arc<ModelPinRegistry>>,
    pub health_hmac_key: Option<[u8; 32]>,
    pub admission: Arc<GatewayAdmissionControl>,
    pub queue_timeout: Duration,
    pub model_unloaded: AtomicBool,
    pub local_leases: Mutex<VramLeaseTable>,
    pub started_at: Instant,
    pub sensory_ring_path: Option<PathBuf>,
    pub ros2_state_path: Option<PathBuf>,
}

impl RemoteSecurityState {
    #[cfg(test)]
    pub(crate) fn new_with_defaults() -> Self {
        Self {
            token_store: None,
            auth_limiter: Arc::new(AuthFailureLimiter::default_config()),
            model_pins: None,
            health_hmac_key: None,
            admission: Arc::new(GatewayAdmissionControl::new(
                DEFAULT_INFER_SLOTS,
                KvQuantMode::RhtInt8,
            )),
            queue_timeout: Duration::from_secs(DEFAULT_QUEUE_TIMEOUT_SECS),
            model_unloaded: AtomicBool::new(false),
            local_leases: Mutex::new(VramLeaseTable::new()),
            started_at: Instant::now(),
            sensory_ring_path: None,
            ros2_state_path: None,
        }
    }
}

struct ServerState {
    backend: Arc<dyn InferenceBackendPort>,
    ipc_backend: Option<Arc<IpcRingOpenAiBackend>>,
    default_model_id: RwLock<String>,
    allowed_hosts: Vec<String>,
    req_counter: AtomicU64,
    active_workers: AtomicUsize,
    #[cfg(feature = "desktop-motor")]
    solace: Arc<SolaceBridgeState>,
    security: Arc<RemoteSecurityState>,
}

struct WorkerSlotGuard {
    counter: Arc<ServerState>,
}

impl Drop for WorkerSlotGuard {
    fn drop(&mut self) {
        self.counter.active_workers.fetch_sub(1, Ordering::AcqRel);
    }
}

fn map_daemon_control_error_to_http(raw_err: &str) -> (u16, &'static str, String) {
    let cleaned = raw_err
        .strip_prefix("ERROR:")
        .map(str::trim)
        .unwrap_or_else(|| raw_err.trim());
    let low = cleaned.to_ascii_lowercase();
    let (code, status, err_code) = if low.contains("not found") || low.contains("unknown lease") {
        (404, "Not Found", "lease_not_found")
    } else if low.contains("insufficient")
        || low.contains("headroom")
        || low.contains("max active")
        || low.contains("exhausted")
    {
        (409, "Conflict", "vram_lease_conflict")
    } else if low.contains("invalid")
        || low.contains("requires")
        || low.contains("ttl")
        || low.contains("holder")
        || low.contains("need_mib")
        || low.contains("pid")
    {
        (400, "Bad Request", "invalid_runtime_request")
    } else {
        (503, "Service Unavailable", "runtime_control_failed")
    };
    let safe = sanitize_external_error_message(code, cleaned);
    let body = format!(
        "{{\"error\":{{\"code\":{},\"message\":{}}}}}",
        json_escape_str(err_code),
        json_escape_str(&safe)
    );
    (code, status, body)
}

fn handle_runtime_status(
    ipc_backend: Option<&IpcRingOpenAiBackend>,
    backend: &dyn InferenceBackendPort,
    default_model_id: &RwLock<String>,
    security: &RemoteSecurityState,
) -> (u16, &'static str, String) {
    if let Some(ipc) = ipc_backend {
        match ipc.send_control_rpc(IpcControlOp::RuntimeStatus, "", Duration::from_secs(5)) {
            Ok(text) if !text.starts_with("ERROR:") => return (200, "OK", text),
            Ok(err) => return map_daemon_control_error_to_http(&err),
            Err(err) => {
                let safe = sanitize_external_error_message(503, &err);
                return (
                    503,
                    "Service Unavailable",
                    format!(
                        "{{\"error\":{{\"code\":\"daemon_unavailable\",\"message\":{}}}}}",
                        json_escape_str(&safe)
                    ),
                );
            }
        }
    }

    let now_ms = security.started_at.elapsed().as_millis() as u64;
    let mut leases_guard = match security.local_leases.lock() {
        Ok(g) => g,
        Err(_) => {
            return (
                500,
                "Internal Server Error",
                "{\"error\":{\"code\":\"internal_error\",\"message\":\"lease table lock poisoned\"}}"
                    .to_owned(),
            );
        }
    };
    let _ = leases_guard.reap_expired_and_dead(now_ms, &|_, _| true);
    let unloaded = security.model_unloaded.load(Ordering::Acquire);
    let healthy = backend.health_check().is_ok() && !unloaded;
    let snap = security.admission.health_snapshot(healthy);
    let cur_model = default_model_id
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| DEFAULT_RESIDENT_MODEL_ID.to_owned());
    let runtime_state = if unloaded {
        "UNLOADED"
    } else if snap.draining {
        "DRAINING"
    } else {
        "READY"
    };
    let leased_mib = leases_guard.active_leased_mib();
    let vram_total_mib = 12_288.0_f64;
    let vram_free_mib = (vram_total_mib - leased_mib).max(0.0);
    let leases_items: Vec<String> = leases_guard
        .active_leases()
        .map(|e| {
            format!(
                "{{\"lease_id\":{},\"holder\":{},\"bound_pid\":{},\"granted_mib\":{},\"granted_chunks\":{},\"expires_at_mono_ms\":{}}}",
                e.lease_id,
                json_escape_str(&e.holder),
                e.holder_pid,
                e.granted_mib,
                e.granted_chunks,
                e.expires_at_mono_ms,
            )
        })
        .collect();
    let body = format!(
        "{{\"status\":\"ok\",\"schema_version\":\"saebyeok.runtime.status.v1\",\"brand\":{},\"model_id\":{},\"runtime_state\":{},\"chunk_size_mib\":{},\"vram_total_mib\":{:.1},\"vram_free_mib\":{:.1},\"vision_pinned_mib\":0.0,\"vq_active_chunks\":0,\"active_leases_count\":{},\"leased_mib\":{:.1},\"leased_chunks\":{},\"free_slots\":{},\"total_slots\":{},\"leases\":[{}]}}",
        json_escape_str(BRAND_DISPLAY_NAME),
        json_escape_str(&cur_model),
        json_escape_str(runtime_state),
        CHUNK_MIB,
        vram_total_mib,
        vram_free_mib,
        leases_guard.active_count(),
        leased_mib,
        leases_guard.active_leased_chunks(),
        snap.free_slots,
        snap.total_slots,
        leases_items.join(","),
    );
    (200, "OK", body)
}

fn handle_runtime_lease(
    body_str: &str,
    ipc_backend: Option<&IpcRingOpenAiBackend>,
    security: &RemoteSecurityState,
) -> (u16, &'static str, String) {
    let val = match parse_json(body_str) {
        Ok(v @ JsonValue::Object(_)) => v,
        _ => {
            return (
                400,
                "Bad Request",
                "{\"error\":{\"code\":\"invalid_runtime_request\",\"message\":\"POST /v1/runtime/lease requires a JSON object body\"}}"
                    .to_owned(),
            );
        }
    };

    if let Some(ipc) = ipc_backend {
        match ipc.send_control_rpc(
            IpcControlOp::RuntimeVramLease,
            body_str,
            Duration::from_secs(10),
        ) {
            Ok(text) if !text.starts_with("ERROR:") => return (200, "OK", text),
            Ok(err) => return map_daemon_control_error_to_http(&err),
            Err(err) => return map_daemon_control_error_to_http(&err),
        }
    }

    let now_ms = security.started_at.elapsed().as_millis() as u64;
    let ttl_ms = val
        .get("ttl_ms")
        .and_then(JsonValue::as_u64)
        .or_else(|| {
            val.get("ttl_secs")
                .and_then(JsonValue::as_u64)
                .map(|s| s.saturating_mul(1000))
        })
        .unwrap_or(900_000);
    let mut leases = match security.local_leases.lock() {
        Ok(g) => g,
        Err(_) => {
            return (
                500,
                "Internal Server Error",
                "{\"error\":{\"code\":\"internal_error\",\"message\":\"lease table lock poisoned\"}}"
                    .to_owned(),
            );
        }
    };

    if let Some(renew_id) = val.get("renew_lease_id").and_then(JsonValue::as_u64) {
        return match leases.renew_lease(renew_id, ttl_ms, now_ms) {
            Ok(entry) => (
                200,
                "OK",
                format!(
                    "{{\"status\":\"ok\",\"state\":\"ACTIVE\",\"lease_id\":{},\"holder\":{},\"granted_mib\":{},\"granted_chunks\":{},\"expires_at_mono_ms\":{}}}",
                    entry.lease_id,
                    json_escape_str(&entry.holder),
                    entry.granted_mib,
                    entry.granted_chunks,
                    entry.expires_at_mono_ms,
                ),
            ),
            Err(e) => map_daemon_control_error_to_http(&e.to_string()),
        };
    }

    let holder = val
        .get("holder")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .trim();
    let need_mib = val
        .get("need_mib")
        .and_then(JsonValue::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);
    let pid = val
        .get("pid")
        .and_then(JsonValue::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);

    match leases.acquire_lease(
        holder,
        pid,
        0,
        need_mib,
        ttl_ms,
        12_288.0,
        MIN_VRAM_HEADROOM_PCT,
        0.0,
        now_ms,
    ) {
        Ok(entry) => (
            200,
            "OK",
            format!(
                "{{\"status\":\"ok\",\"state\":\"ACTIVE\",\"lease_id\":{},\"holder\":{},\"bound_pid\":{},\"requested_mib\":{},\"granted_mib\":{},\"granted_chunks\":{},\"evicted_vq_chunks\":0,\"expires_at_mono_ms\":{}}}",
                entry.lease_id,
                json_escape_str(&entry.holder),
                entry.holder_pid,
                entry.requested_mib,
                entry.granted_mib,
                entry.granted_chunks,
                entry.expires_at_mono_ms,
            ),
        ),
        Err(e) => map_daemon_control_error_to_http(&e.to_string()),
    }
}

fn handle_runtime_release(
    body_str: &str,
    ipc_backend: Option<&IpcRingOpenAiBackend>,
    security: &RemoteSecurityState,
) -> (u16, &'static str, String) {
    let Some(lease_id) = parse_json(body_str)
        .ok()
        .and_then(|v| v.get("lease_id").and_then(JsonValue::as_u64))
    else {
        return (
            400,
            "Bad Request",
            "{\"error\":{\"code\":\"invalid_runtime_request\",\"message\":\"POST /v1/runtime/release requires integer 'lease_id'\"}}"
                .to_owned(),
        );
    };

    if let Some(ipc) = ipc_backend {
        match ipc.send_control_rpc(
            IpcControlOp::RuntimeVramRelease,
            body_str,
            Duration::from_secs(10),
        ) {
            Ok(text) if !text.starts_with("ERROR:") => return (200, "OK", text),
            Ok(err) => return map_daemon_control_error_to_http(&err),
            Err(err) => return map_daemon_control_error_to_http(&err),
        }
    }

    let mut leases = match security.local_leases.lock() {
        Ok(g) => g,
        Err(_) => {
            return (
                500,
                "Internal Server Error",
                "{\"error\":{\"code\":\"internal_error\",\"message\":\"lease table lock poisoned\"}}"
                    .to_owned(),
            );
        }
    };
    let released = leases.release_lease(lease_id);
    let (prev_state, rel_mib, rel_chunks) = match released {
        Some(e) => ("ACTIVE", e.granted_mib, e.granted_chunks),
        None => ("RELEASED", 0, 0),
    };
    (
        200,
        "OK",
        format!(
            "{{\"status\":\"ok\",\"lease_id\":{lease_id},\"previous_state\":\"{prev_state}\",\"state\":\"RELEASED\",\"released_mib\":{rel_mib},\"released_chunks\":{rel_chunks},\"active_leases_count\":{}}}",
            leases.active_count()
        ),
    )
}

fn execute_backend_turn_cancellable(
    backend: &dyn InferenceBackendPort,
    ipc_backend: Option<&IpcRingOpenAiBackend>,
    req: &BackendInferRequest,
    want_stream: bool,
    cancel_flag: &AtomicBool,
    on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
) -> Result<BackendInferResponse, BackendError> {
    if let Some(ipc) = ipc_backend {
        return ipc.infer_stream_cancellable(req, Some(cancel_flag), on_chunk);
    }
    if !want_stream && backend.backend_kind() == BackendKind::ExternalOpenAi {
        return backend.infer(req);
    }
    let mut guarded_cb = |chunk: &StreamTokenChunk| -> bool {
        if cancel_flag.load(Ordering::Acquire) {
            return false;
        }
        on_chunk(chunk)
    };
    backend.infer_stream(req, &mut guarded_cb)
}

#[cfg(test)]
fn handle_http_connection(
    stream: TcpStream,
    backend: &dyn InferenceBackendPort,
    default_model_id: &RwLock<String>,
    allowed_hosts: &[String],
    req_counter: &AtomicU64,
    #[cfg(feature = "desktop-motor")] solace: &SolaceBridgeState,
) -> Result<(), String> {
    let sec = RemoteSecurityState::new_with_defaults();
    handle_http_connection_with_security(
        stream,
        backend,
        None,
        default_model_id,
        allowed_hosts,
        req_counter,
        #[cfg(feature = "desktop-motor")]
        solace,
        &sec,
    )
}

#[allow(clippy::too_many_arguments)]
fn handle_http_connection_with_security(
    mut stream: TcpStream,
    backend: &dyn InferenceBackendPort,
    ipc_backend: Option<&IpcRingOpenAiBackend>,
    default_model_id: &RwLock<String>,
    allowed_hosts: &[String],
    req_counter: &AtomicU64,
    #[cfg(feature = "desktop-motor")] solace: &SolaceBridgeState,
    security: &RemoteSecurityState,
) -> Result<(), String> {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(Duration::from_secs(CLIENT_WRITE_TIMEOUT_SECS)));
    #[cfg(feature = "desktop-motor")]
    let peer_addr = stream.peer_addr().ok();

    let reader_sock = stream
        .try_clone()
        .map_err(|e| format!("TcpStream clone failed: {e}"))?;
    let mut reader = BufReader::new(reader_sock);
    let head = match read_http_request_head_with_deadline(&mut reader, Some(&stream)) {
        Ok(Some(h)) => h,
        Ok(None) => return Ok(()),
        Err(HttpHeadError::HeaderTooLarge(msg)) => {
            let json = format!(
                "{{\"error\":{{\"code\":\"header_too_large\",\"message\":{}}}}}",
                json_escape_str(msg)
            );
            let _ = write_http_json(&mut stream, 431, "Request Header Fields Too Large", &json);
            return Ok(());
        }
        Err(HttpHeadError::BadRequest(msg)) => {
            let json = format!(
                "{{\"error\":{{\"code\":\"invalid_http_head\",\"message\":{}}}}}",
                json_escape_str(&msg)
            );
            let _ = write_http_json(&mut stream, 400, "Bad Request", &json);
            return Ok(());
        }
        Err(HttpHeadError::Io(msg)) => return Err(msg),
    };
    let method = head.method.as_str();
    let path = head.path.as_str();
    let content_length = head.content_length;

    // =========================================================================
    // Pre-Body 5-Stage Security Gate (0 body bytes read prior to RBAC!)
    // =========================================================================
    // Stage 1: Reject Transfer-Encoding (411)
    if head.has_transfer_encoding {
        let _ = write_http_json(
            &mut stream,
            411,
            "Length Required",
            "{\"error\":{\"code\":\"transfer_encoding_rejected\",\"message\":\"Transfer-Encoding is forbidden; explicit Content-Length required\"}}",
        );
        return Ok(());
    }
    // Stage 2: Strict Host allowlist (421)
    if !is_allowed_host_header(head.host.as_deref(), allowed_hosts) {
        let _ = write_http_json(
            &mut stream,
            421,
            "Misdirected Request",
            "{\"error\":{\"code\":\"misdirected_host\",\"message\":\"Host header rejected: only loopback or allowed hosts permitted\"}}",
        );
        return Ok(());
    }
    // Stage 3: Cross-Origin / Sec-Fetch-Site guard (403)
    if head.sec_fetch_site.as_deref().is_some_and(|s| {
        s.eq_ignore_ascii_case("cross-site") || s.eq_ignore_ascii_case("same-site")
    }) {
        let _ = write_http_json(
            &mut stream,
            403,
            "Forbidden",
            "{\"error\":{\"code\":\"cross_origin_rejected\",\"message\":\"cross-origin browser fetch blocked\"}}",
        );
        return Ok(());
    }
    if let Some(ref orig) = head.origin {
        if !is_allowed_origin_header(orig, allowed_hosts) {
            let _ = write_http_json(
                &mut stream,
                403,
                "Forbidden",
                "{\"error\":{\"code\":\"cross_origin_rejected\",\"message\":\"Origin header rejected by loopback guard\"}}",
            );
            return Ok(());
        }
    }

    if let Some(ref q) = head.raw_query {
        if query_contains_forbidden_secret_param(q) {
            let _ = write_http_json(
                &mut stream,
                400,
                "Bad Request",
                "{\"error\":{\"code\":\"query_token_forbidden\",\"message\":\"tokens must be passed via Authorization Bearer or x-api-key header, never in URL query\"}}",
            );
            return Ok(());
        }
    }

    // Liveness `/healthz` + optional `?n=<nonce>` HMAC-SHA256 proof (0 body read)
    if method == "GET" && path == "/healthz" {
        match head.raw_query.as_deref() {
            None | Some("") => {
                let _ = write_http_json(
                    &mut stream,
                    200,
                    "OK",
                    "{\"status\":\"alive\",\"service\":\"saebyeok-gateway\",\"proto_version\":1}",
                );
            }
            Some(q) => {
                let nonce = q.strip_prefix("n=").filter(|v| !v.contains('&'));
                let Some(nonce_raw) = nonce else {
                    let _ = write_http_json(
                        &mut stream,
                        400,
                        "Bad Request",
                        "{\"error\":{\"code\":\"invalid_nonce\",\"message\":\"expected single query parameter n=<32..64 hex>\"}}",
                    );
                    return Ok(());
                };
                let Some(ref key) = security.health_hmac_key else {
                    let _ = write_http_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "{\"error\":{\"code\":\"health_hmac_not_configured\",\"message\":\"health HMAC key is not configured\"}}",
                    );
                    return Ok(());
                };
                match compute_healthz_hmac(key, nonce_raw) {
                    Ok((norm_nonce, proof)) => {
                        let json = format!(
                            "{{\"status\":\"alive\",\"service\":\"saebyeok-gateway\",\"proto_version\":1,\"nonce\":{},\"proof\":{}}}",
                            json_escape_str(&norm_nonce),
                            json_escape_str(&proof),
                        );
                        let _ = write_http_json(&mut stream, 200, "OK", &json);
                    }
                    Err(code) => {
                        let json = format!(
                            "{{\"error\":{{\"code\":{},\"message\":\"nonce must be 32..=64 ASCII hex chars\"}}}}",
                            json_escape_str(code)
                        );
                        let _ = write_http_json(&mut stream, 400, "Bad Request", &json);
                    }
                }
            }
        }
        return Ok(());
    }

    // Permanently removed shutdown routes (0 body read -> 404)
    if method == "POST" && (path == "/v1/shutdown" || path == "/shutdown") {
        let _ = write_http_json(
            &mut stream,
            404,
            "Not Found",
            "{\"error\":{\"code\":\"endpoint_removed\",\"message\":\"remote shutdown endpoint has been permanently removed\"}}",
        );
        return Ok(());
    }

    // Stage 4: Pre-Body 0-Byte Bearer / x-api-key SHA-256 Auth + 4-bit RBAC Gate
    if let Some(ref store) = security.token_store {
        let req_role = required_role_for_route(method, path);
        if req_role != RouteRoleRequirement::Unauthenticated {
            match store.authenticate_headers_with_x_api_key(
                &security.auth_limiter,
                head.authorization.as_deref(),
                head.x_api_key.as_deref(),
                head.x_goog_api_key.as_deref(),
                now_unix_secs(),
            ) {
                Ok(principal) => {
                    if !req_role.is_satisfied_by(principal.role_mask) {
                        let json = format!(
                            "{{\"error\":{{\"code\":\"insufficient_scope\",\"message\":\"token lacks required 4-bit RBAC permission\",\"required_mask\":{},\"token_mask\":{}}}}}",
                            req_role.required_bits(),
                            principal.role_mask.bits()
                        );
                        let _ = write_http_json(&mut stream, 403, "Forbidden", &json);
                        return Ok(());
                    }
                }
                Err(AuthFailure::RateLimited { retry_after_s }) => {
                    let json = format!(
                        "{{\"error\":{{\"code\":\"auth_rate_limited\",\"retryable\":true,\"retry_after_s\":{retry_after_s},\"message\":\"too many failed authentication attempts; retry after {retry_after_s}s\"}}}}"
                    );
                    let _ = write_http_json_with_headers(
                        &mut stream,
                        429,
                        "Too Many Requests",
                        &[("Retry-After", retry_after_s.to_string())],
                        &json,
                    );
                    return Ok(());
                }
                Err(err) => {
                    let (code, text) = err.http_status();
                    let json = format!(
                        "{{\"error\":{{\"code\":{},\"message\":\"authentication required\"}}}}",
                        json_escape_str(err.error_code())
                    );
                    let _ = write_http_json_with_headers(
                        &mut stream,
                        code,
                        text,
                        &[(
                            "WWW-Authenticate",
                            "Bearer realm=\"daehan-saebyeok\"".to_owned(),
                        )],
                        &json,
                    );
                    return Ok(());
                }
            }
        }
    }

    // Stage 5: Post-Auth Content-Length bound (`32 MiB` ONLY on authenticated multimodal vision routes, `8 MiB` otherwise)
    let supports_vision = backend.capabilities().supports_vision;
    let body_ceiling = if supports_vision && is_multimodal_infer_route(method, path) {
        MAX_MULTIMODAL_BODY_BYTES
    } else {
        MAX_OPENAI_BODY_BYTES
    };
    if content_length > body_ceiling {
        let json = format!(
            "{{\"error\":{{\"code\":\"payload_too_large\",\"message\":\"request body ({content_length} B) exceeds {body_ceiling} B limit\"}}}}"
        );
        let _ = write_http_json(&mut stream, 413, "Payload Too Large", &json);
        return Ok(());
    }

    // Zero-body embedded `/ui` dashboard assets
    if try_handle_webui_route(&mut stream, method, path)
        .map_err(|e| format!("webui write error: {e}"))?
    {
        return Ok(());
    }

    let _ = stream.set_read_timeout(Some(Duration::from_secs(CLIENT_BODY_READ_TIMEOUT_SECS)));
    let mut body_bytes = Vec::with_capacity(content_length.min(16_384));
    if content_length > 0 {
        let read_n = reader
            .by_ref()
            .take(content_length as u64)
            .read_to_end(&mut body_bytes)
            .map_err(|e| format!("read HTTP body: {e}"))?;
        if read_n < content_length {
            return Err(format!(
                "read HTTP body: unexpected EOF (got {read_n} of {content_length} bytes)"
            ));
        }
    }
    let Ok(body_str) = std::str::from_utf8(&body_bytes) else {
        let _ = write_http_json(
            &mut stream,
            400,
            "Bad Request",
            "{\"error\":{\"code\":\"invalid_utf8_body\",\"message\":\"request body is not valid UTF-8\"}}",
        );
        return Ok(());
    };

    if path.starts_with("/v1/solace/") {
        #[cfg(feature = "desktop-motor")]
        {
            if let Some((code, status_text, json_body)) = handle_solace_route(
                method,
                path,
                body_str,
                peer_addr,
                backend,
                default_model_id,
                solace,
            ) {
                let _ = write_http_json(&mut stream, code, status_text, &json_body);
                return Ok(());
            }
        }
        #[cfg(not(feature = "desktop-motor"))]
        {
            let _ = write_http_json(
                &mut stream,
                501,
                "Not Implemented",
                "{\"error\":{\"code\":\"desktop_motor_disabled\",\"message\":\"desktop-motor feature is not enabled in this build\"}}",
            );
            return Ok(());
        }
    }

    match (method, path) {
        ("GET", "/readyz") => {
            let health_ok = backend.health_check().is_ok();
            let unloaded = security.model_unloaded.load(Ordering::Acquire);
            let models_res = backend.list_models();
            let active_infer = security.admission.active_slots();
            let cur_model = default_model_id
                .read()
                .map(|g| g.clone())
                .unwrap_or_else(|_| DEFAULT_RESIDENT_MODEL_ID.to_owned());
            let (ready, reason, model_count) = match (health_ok, unloaded, models_res) {
                (false, _, _) => (false, "backend_unhealthy", 0usize),
                (true, true, _) => (false, "model_unloaded", 0usize),
                (true, false, Err(_)) => (false, "model_unavailable", 0usize),
                (true, false, Ok(ref list)) if list.is_empty() => (false, "model_unloaded", 0usize),
                (true, false, Ok(ref list)) => (true, "ok", list.len()),
            };
            let json = format!(
                "{{\"ready\":{ready},\"reason\":{},\"brand\":{},\"model\":{{\"id\":{},\"state\":{},\"count\":{model_count}}},\"queue\":{{\"active\":{active_infer},\"capacity\":{DEFAULT_INFER_SLOTS}}},\"auth_enabled\":{},\"model_pin_enabled\":{}}}",
                json_escape_str(reason),
                json_escape_str(BRAND_DISPLAY_NAME),
                json_escape_str(&cur_model),
                json_escape_str(if ready { "ready" } else { "not_ready" }),
                security.token_store.is_some(),
                security.model_pins.is_some(),
            );
            if ready {
                let _ = write_http_json(&mut stream, 200, "OK", &json);
            } else {
                let _ = write_http_json(&mut stream, 503, "Service Unavailable", &json);
            }
        }
        ("GET", "/health") | ("GET", "/v1/health") => {
            if let Some(ipc) = ipc_backend {
                security
                    .admission
                    .update_kv_free_pct(ipc.last_kv_free_pct());
            }
            let backend_ok = backend.health_check().is_ok()
                && !security.model_unloaded.load(Ordering::Acquire);
            let snap = security.admission.health_snapshot(backend_ok);
            let json = format_health_json(&snap);
            if snap.ready {
                let _ = write_http_json(&mut stream, 200, "OK", &json);
            } else {
                let _ = write_http_json(&mut stream, 503, "Service Unavailable", &json);
            }
        }
        ("GET", "/v1/models") => {
            if security.model_unloaded.load(Ordering::Acquire) {
                let _ = write_http_json(&mut stream, 200, "OK", "{\"object\":\"list\",\"data\":[]}");
                return Ok(());
            }
            match backend.list_models() {
                Ok(models) => {
                    let created = unix_epoch_secs();
                    let entries: Vec<String> = models
                        .iter()
                        .map(|m| {
                            format!(
                                "{{\"id\":{},\"name\":{},\"object\":\"model\",\"created\":{created},\"owned_by\":{},\"backend\":{},\"quantization\":{}}}",
                                json_escape_str(&m.id),
                                json_escape_str(BRAND_DISPLAY_NAME),
                                json_escape_str(BRAND_OWNED_BY),
                                json_escape_str(&format!("{:?}", m.backend)),
                                json_escape_str(&m.quantization_label),
                            )
                        })
                        .collect();
                    let json = format!("{{\"object\":\"list\",\"data\":[{}]}}", entries.join(","));
                    let _ = write_http_json(&mut stream, 200, "OK", &json);
                }
                Err(err) => {
                    let (_, code, text, json) = map_backend_error_to_wire(&err);
                    let _ = write_http_json(&mut stream, code, text, &json);
                }
            }
        }
        ("GET", "/v1/runtime/status") => {
            let (code, text, json) =
                handle_runtime_status(ipc_backend, backend, default_model_id, security);
            let _ = write_http_json(&mut stream, code, text, &json);
        }
        ("POST", "/v1/runtime/lease") => {
            let (code, text, json) = handle_runtime_lease(body_str, ipc_backend, security);
            let _ = write_http_json(&mut stream, code, text, &json);
        }
        ("POST", "/v1/runtime/release") => {
            let (code, text, json) = handle_runtime_release(body_str, ipc_backend, security);
            let _ = write_http_json(&mut stream, code, text, &json);
        }
        ("GET", "/v1/ros2/state") => {
            let (code, text, json) =
                read_ros2_state_http_response(security.ros2_state_path.as_deref());
            let _ = write_http_json(&mut stream, code, text, &json);
        }
        ("POST", "/v1/reclaim") => {
            if let Some(ipc) = ipc_backend {
                match ipc.send_control_rpc(
                    IpcControlOp::ReclaimMemoryNow,
                    "",
                    Duration::from_secs(30),
                ) {
                    Ok(text) if !text.starts_with("ERROR:") => {
                        let _ = write_http_json(&mut stream, 200, "OK", &text);
                    }
                    Ok(err) => {
                        let (c, t, j) = map_daemon_control_error_to_http(&err);
                        let _ = write_http_json(&mut stream, c, t, &j);
                    }
                    Err(err) => {
                        let (c, t, j) = map_daemon_control_error_to_http(&err);
                        let _ = write_http_json(&mut stream, c, t, &j);
                    }
                }
            } else {
                let _ = write_http_json(
                    &mut stream,
                    200,
                    "OK",
                    "{\"status\":\"ok\",\"reclaimed\":true}",
                );
            }
        }
        ("POST", "/v1/models/load") => {
            let requested_model = parse_json(body_str)
                .ok()
                .and_then(|v| {
                    v.get("model_id")
                        .or_else(|| v.get("model_dir"))
                        .and_then(JsonValue::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_default();
            if requested_model.trim().is_empty() {
                let _ = write_http_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    "{\"error\":{\"code\":\"invalid_request\",\"message\":\"missing 'model_id' (or 'model_dir') string in request body\"}}",
                );
                return Ok(());
            }
            let effective_model_dir = if let Some(ref pins) = security.model_pins {
                match pins.verify_model_load(&requested_model) {
                    Ok(pinned) => pinned.path.to_string_lossy().into_owned(),
                    Err(ModelPinError::NotAllowlisted(msg)) => {
                        let json = format!(
                            "{{\"error\":{{\"code\":\"model_not_allowlisted\",\"message\":{}}}}}",
                            json_escape_str(&format!(
                                "model '{msg}' is not allowlisted in model_pin.toml"
                            ))
                        );
                        let _ = write_http_json(&mut stream, 403, "Forbidden", &json);
                        return Ok(());
                    }
                    Err(err @ ModelPinError::HashMismatch { .. }) => {
                        eprintln!("[saebyeokctl model_pin rejected] {err}");
                        let json = format!(
                            "{{\"error\":{{\"code\":\"model_sha256_mismatch\",\"message\":{}}}}}",
                            json_escape_str(&err.public_http_message())
                        );
                        let _ = write_http_json(&mut stream, 403, "Forbidden", &json);
                        return Ok(());
                    }
                    Err(err @ ModelPinError::Io(_)) => {
                        eprintln!("[saebyeokctl model_pin io] {err}");
                        let _ = write_http_json(
                            &mut stream,
                            503,
                            "Service Unavailable",
                            "{\"error\":{\"code\":\"model_pin_io_error\",\"message\":\"pinned model file verification failed\"}}",
                        );
                        return Ok(());
                    }
                }
            } else {
                requested_model
            };
            let drain_guard = security
                .admission
                .begin_drain_and_wait(Duration::from_secs(10));
            let swap_res = backend.hot_swap_model(&effective_model_dir);
            let _new_epoch = drain_guard.finish_swap(None);
            match swap_res {
                Ok(desc) => {
                    security.model_unloaded.store(false, Ordering::Release);
                    if let Ok(mut g) = default_model_id.write() {
                        *g = desc.id.clone();
                    }
                    let json = format!(
                        "{{\"loaded\":true,\"id\":{},\"display_name\":{},\"backend\":{},\"quantization\":{}}}",
                        json_escape_str(&desc.id),
                        json_escape_str(&desc.display_name),
                        json_escape_str(&format!("{:?}", desc.backend)),
                        json_escape_str(&desc.quantization_label),
                    );
                    let _ = write_http_json(&mut stream, 200, "OK", &json);
                }
                Err(err) => {
                    let (_, code, text, json) = map_backend_error_to_wire(&err);
                    let _ = write_http_json(&mut stream, code, text, &json);
                }
            }
        }
        ("POST", "/v1/models/unload") | ("POST", "/v1/runtime/unload") => {
            let drain_guard = security
                .admission
                .begin_drain_and_wait(Duration::from_secs(5));
            let unload_res = backend.unload_model();
            let _ = drain_guard.finish_swap(None);
            match unload_res {
                Ok(()) => {
                    security.model_unloaded.store(true, Ordering::Release);
                    let _ = write_http_json(
                        &mut stream,
                        200,
                        "OK",
                        "{\"status\":\"ok\",\"unloaded\":true}",
                    );
                }
                Err(err) => {
                    let (_, code, text, json) = map_backend_error_to_wire(&err);
                    let _ = write_http_json(&mut stream, code, text, &json);
                }
            }
        }
        ("GET", "/v1/admin/tokens") => {
            let Some(ref store) = security.token_store else {
                let _ = write_http_json(
                    &mut stream,
                    503,
                    "Service Unavailable",
                    "{\"error\":{\"code\":\"token_store_disabled\",\"message\":\"token store is not configured\"}}",
                );
                return Ok(());
            };
            match store.list_records() {
                Ok((epoch, recs)) => {
                    let items: Vec<String> = recs
                        .iter()
                        .map(|r| {
                            let exp = r
                                .expires_unix_s
                                .map_or_else(|| "null".to_owned(), |v| v.to_string());
                            let rev = r
                                .revoked_unix_s
                                .map_or_else(|| "null".to_owned(), |v| v.to_string());
                            format!(
                                "{{\"token_id\":{},\"device_label\":{},\"role_mask\":{},\"roles\":{},\"created_unix_s\":{},\"expires_unix_s\":{exp},\"revoked_unix_s\":{rev}}}",
                                json_escape_str(&r.token_id),
                                json_escape_str(&r.device_label),
                                r.role_mask.bits(),
                                json_escape_str(&r.role_mask.format_names()),
                                r.created_unix_s,
                            )
                        })
                        .collect();
                    let json = format!(
                        "{{\"auth_epoch\":{epoch},\"tokens\":[{}]}}",
                        items.join(",")
                    );
                    let _ = write_http_json(&mut stream, 200, "OK", &json);
                }
                Err(err) => {
                    let safe = sanitize_external_error_message(500, &err);
                    let json = format!("{{\"error\":{{\"message\":{}}}}}", json_escape_str(&safe));
                    let _ = write_http_json(&mut stream, 500, "Internal Server Error", &json);
                }
            }
        }
        ("POST", p) if p.starts_with("/v1/admin/tokens/") && p.ends_with("/revoke") => {
            let Some(ref store) = security.token_store else {
                let _ = write_http_json(
                    &mut stream,
                    503,
                    "Service Unavailable",
                    "{\"error\":{\"code\":\"token_store_disabled\",\"message\":\"token store is not configured\"}}",
                );
                return Ok(());
            };
            let Some(id_part) = p
                .strip_prefix("/v1/admin/tokens/")
                .and_then(|s| s.strip_suffix("/revoke"))
                .filter(|id| id.len() == 8 && id.bytes().all(|b| b.is_ascii_hexdigit()))
            else {
                let _ = write_http_json(
                    &mut stream,
                    400,
                    "Bad Request",
                    "{\"error\":{\"code\":\"invalid_token_id\",\"message\":\"expected 8-hex token_id\"}}",
                );
                return Ok(());
            };
            match store.revoke_token(id_part, now_unix_secs()) {
                Ok(true) => {
                    let json = format!(
                        "{{\"revoked\":true,\"token_id\":{}}}",
                        json_escape_str(id_part)
                    );
                    let _ = write_http_json(&mut stream, 200, "OK", &json);
                }
                Ok(false) => {
                    let _ = write_http_json(
                        &mut stream,
                        404,
                        "Not Found",
                        "{\"error\":{\"code\":\"token_not_found\",\"message\":\"token not found or already revoked\"}}",
                    );
                }
                Err(err) => {
                    let safe = sanitize_external_error_message(500, &err);
                    let json = format!("{{\"error\":{{\"message\":{}}}}}", json_escape_str(&safe));
                    let _ = write_http_json(&mut stream, 500, "Internal Server Error", &json);
                }
            }
        }
        ("POST", "/v1/messages/count_tokens") => {
            return handle_anthropic_count_tokens(
                &mut stream,
                body_str,
                supports_vision,
                default_model_id,
                security.sensory_ring_path.as_deref(),
            );
        }
        ("POST", "/v1/messages") => {
            let check_sock = stream.try_clone().ok();
            let _slot = match security
                .admission
                .try_acquire_infer(security.queue_timeout, &|| {
                    check_sock
                        .as_ref()
                        .is_some_and(probe_tcp_peer_disconnected)
                }) {
                Ok(g) => g,
                Err(wire_err) => {
                    let _ = write_http_json_with_headers(
                        &mut stream,
                        wire_err.http_status,
                        http_status_text(wire_err.http_status),
                        &[("Retry-After", "1".to_owned())],
                        &wire_err.to_json(),
                    );
                    return Ok(());
                }
            };
            return handle_anthropic_messages_v36(
                &mut stream,
                body_str,
                supports_vision,
                default_model_id,
                req_counter,
                security.sensory_ring_path.as_deref(),
                &|req, cancel_flag, cb| {
                    execute_backend_turn_cancellable(
                        backend,
                        ipc_backend,
                        req,
                        true,
                        cancel_flag,
                        cb,
                    )
                },
            );
        }
        ("POST", "/v1/responses") => {
            let check_sock = stream.try_clone().ok();
            let _slot = match security
                .admission
                .try_acquire_infer(security.queue_timeout, &|| {
                    check_sock
                        .as_ref()
                        .is_some_and(probe_tcp_peer_disconnected)
                }) {
                Ok(g) => g,
                Err(wire_err) => {
                    let _ = write_http_json_with_headers(
                        &mut stream,
                        wire_err.http_status,
                        http_status_text(wire_err.http_status),
                        &[("Retry-After", "1".to_owned())],
                        &wire_err.to_json(),
                    );
                    return Ok(());
                }
            };
            return handle_openai_responses_v36(
                &mut stream,
                body_str,
                supports_vision,
                default_model_id,
                req_counter,
                security.sensory_ring_path.as_deref(),
                &|req, cancel_flag, cb| {
                    execute_backend_turn_cancellable(
                        backend,
                        ipc_backend,
                        req,
                        true,
                        cancel_flag,
                        cb,
                    )
                },
            );
        }
        ("POST", "/v1/chat/completions") => {
            let cur_default = default_model_id
                .read()
                .map(|g| g.clone())
                .unwrap_or_else(|_| DEFAULT_RESIDENT_MODEL_ID.to_owned());
            let parsed_req = match parse_chat_request_v36(
                body_str,
                &cur_default,
                supports_vision,
                security.sensory_ring_path.as_deref(),
            ) {
                Ok(v) => v,
                Err(wire_err) => {
                    let _ = write_http_json(
                        &mut stream,
                        wire_err.http_status,
                        http_status_text(wire_err.http_status),
                        &wire_err.to_json(),
                    );
                    return Ok(());
                }
            };
            let infer_req = parsed_req.infer_req;
            let want_stream = parsed_req.stream;
            let include_usage = parsed_req.include_usage;

            if let Err(err) = validate_gateway_infer_request(&infer_req) {
                let (_, code, text, json) = map_backend_error_to_wire(&err);
                let _ = write_http_json(&mut stream, code, text, &json);
                return Ok(());
            }

            let check_sock = stream.try_clone().ok();
            let _slot = match security
                .admission
                .try_acquire_infer(security.queue_timeout, &|| {
                    check_sock
                        .as_ref()
                        .is_some_and(probe_tcp_peer_disconnected)
                }) {
                Ok(g) => g,
                Err(wire_err) => {
                    let _ = write_http_json_with_headers(
                        &mut stream,
                        wire_err.http_status,
                        http_status_text(wire_err.http_status),
                        &[("Retry-After", "1".to_owned())],
                        &wire_err.to_json(),
                    );
                    return Ok(());
                }
            };

            let cancel_flag = Arc::new(AtomicBool::new(false));
            let _watcher = ClientDisconnectWatcher::spawn(&stream, Arc::clone(&cancel_flag));

            let seq = req_counter.fetch_add(1, Ordering::Relaxed);
            let created = unix_epoch_secs();
            let chat_id = format!("chatcmpl-saebyeok-{seq}");

            if want_stream {
                let header = "HTTP/1.1 200 OK\r\n\
                              Content-Type: text/event-stream; charset=utf-8\r\n\
                              X-Saebyeok-Server: saebyeokctl\r\n\
                              Cache-Control: no-cache\r\n\
                              Connection: close\r\n\r\n";
                let id_js = json_escape_str(&chat_id);
                let model_js = json_escape_str(&infer_req.model_id);
                let role_ev = format!(
                    "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_js},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n"
                );
                let mut sse_started = false;
                let mut write_failed = false;
                let mut splitter = SseReasoningAndToolSplitter::new();
                let mut reasoning_acc = String::new();

                let mut stream_cb = |chunk: &StreamTokenChunk| -> bool {
                    if cancel_flag.load(Ordering::Acquire) {
                        return false;
                    }
                    if !sse_started {
                        if stream.write_all(header.as_bytes()).is_err()
                            || stream.write_all(role_ev.as_bytes()).is_err()
                            || stream.flush().is_err()
                        {
                            write_failed = true;
                            cancel_flag.store(true, Ordering::Release);
                            return false;
                        }
                        sse_started = true;
                    }
                    let (reasoning_delta, visible_delta) = splitter.push(&chunk.text_delta);
                    if !reasoning_delta.is_empty() {
                        reasoning_acc.push_str(&reasoning_delta);
                        let ev = format!(
                            "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_js},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}\n\n",
                            json_escape_str(&reasoning_delta),
                        );
                        if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                            write_failed = true;
                            cancel_flag.store(true, Ordering::Release);
                            return false;
                        }
                    }
                    if !visible_delta.is_empty() {
                        let ev = format!(
                            "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_js},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                            json_escape_str(&visible_delta),
                        );
                        if stream.write_all(ev.as_bytes()).is_err() || stream.flush().is_err() {
                            write_failed = true;
                            cancel_flag.store(true, Ordering::Release);
                            return false;
                        }
                    }
                    true
                };

                let res = execute_backend_turn_cancellable(
                    backend,
                    ipc_backend,
                    &infer_req,
                    true,
                    &cancel_flag,
                    &mut stream_cb,
                );
                match res {
                    Ok(mut resp) => {
                        if !write_failed && !cancel_flag.load(Ordering::Acquire) {
                            if !sse_started
                                && (stream.write_all(header.as_bytes()).is_err()
                                    || stream.write_all(role_ev.as_bytes()).is_err())
                            {
                                return Ok(());
                            }
                            let (r_tail, v_tail) = splitter.finish();
                            if !r_tail.is_empty() {
                                reasoning_acc.push_str(&r_tail);
                                let ev = format!(
                                    "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_js},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}\n\n",
                                    json_escape_str(&r_tail),
                                );
                                let _ = stream.write_all(ev.as_bytes());
                            }
                            if !v_tail.is_empty() {
                                let ev = format!(
                                    "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_js},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n",
                                    json_escape_str(&v_tail),
                                );
                                let _ = stream.write_all(ev.as_bytes());
                            }
                            if resp.tool_calls.is_empty()
                                && (!infer_req.tools.is_empty()
                                    || resp.content.contains("<tool_call>")
                                    || resp.content.contains("<|tool_call|>"))
                            {
                                let (_, parsed) = parse_structured_tool_calls_with_policy(
                                    &resp.content,
                                    &infer_req.tools,
                                    &infer_req.tool_choice,
                                );
                                if !parsed.is_empty() {
                                    resp.tool_calls = parsed;
                                    if resp.finish_reason != BackendFinishReason::Cancelled {
                                        resp.finish_reason = BackendFinishReason::ToolCalls;
                                    }
                                }
                            }
                            let resp_model_js = json_escape_str(&resp.model_id);
                            if !resp.tool_calls.is_empty() {
                                let tc_json = format_tool_calls_openai_json(&resp.tool_calls);
                                let tc_ev = format!(
                                    "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{resp_model_js},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":{tc_json}}},\"finish_reason\":null}}]}}\n\n"
                                );
                                let _ = stream.write_all(tc_ev.as_bytes());
                            }
                            let finish_ev = format!(
                                "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{resp_model_js},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}\n\n",
                                json_escape_str(resp.finish_reason.as_str()),
                            );
                            let _ = stream.write_all(finish_ev.as_bytes());
                            if include_usage {
                                let r_tok = estimate_reasoning_tokens(&reasoning_acc, 0);
                                let usage_js = format_usage_json(
                                    resp.prompt_tokens,
                                    0,
                                    resp.completion_tokens,
                                    r_tok,
                                );
                                let usage_ev = format!(
                                    "data: {{\"id\":{id_js},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{resp_model_js},\"choices\":[],\"usage\":{usage_js}}}\n\n"
                                );
                                let _ = stream.write_all(usage_ev.as_bytes());
                            }
                            let _ = stream.write_all(b"data: [DONE]\n\n");
                            let _ = stream.flush();
                        }
                    }
                    Err(err) => {
                        if !write_failed && !cancel_flag.load(Ordering::Acquire) {
                            let (_, code, status, json) = map_backend_error_to_wire(&err);
                            if !sse_started {
                                let _ = write_http_json(&mut stream, code, status, &json);
                            } else {
                                let err_ev = format!("data: {json}\n\ndata: [DONE]\n\n");
                                let _ = stream.write_all(err_ev.as_bytes());
                                let _ = stream.flush();
                            }
                        }
                    }
                }
            } else {
                let mut noop = |_chunk: &StreamTokenChunk| !cancel_flag.load(Ordering::Acquire);
                match execute_backend_turn_cancellable(
                    backend,
                    ipc_backend,
                    &infer_req,
                    false,
                    &cancel_flag,
                    &mut noop,
                ) {
                    Ok(mut resp) => {
                        if !cancel_flag.load(Ordering::Acquire) {
                            if resp.tool_calls.is_empty()
                                && (!infer_req.tools.is_empty()
                                    || resp.content.contains("<tool_call>")
                                    || resp.content.contains("<|tool_call|>"))
                            {
                                let (cleaned, parsed) = parse_structured_tool_calls_with_policy(
                                    &resp.content,
                                    &infer_req.tools,
                                    &infer_req.tool_choice,
                                );
                                if !parsed.is_empty() {
                                    resp.content = cleaned;
                                    resp.tool_calls = parsed;
                                    resp.finish_reason = BackendFinishReason::ToolCalls;
                                }
                            }
                            let (reasoning_text, visible_content) =
                                split_non_stream_reasoning(&resp.content);
                            let reasoning_field = if reasoning_text.is_empty() {
                                String::new()
                            } else {
                                format!(
                                    ",\"reasoning_content\":{}",
                                    json_escape_str(&reasoning_text)
                                )
                            };
                            let tool_calls_field = if resp.tool_calls.is_empty() {
                                String::new()
                            } else {
                                format!(
                                    ",\"tool_calls\":{}",
                                    format_tool_calls_openai_json(&resp.tool_calls)
                                )
                            };
                            let r_tok = estimate_reasoning_tokens(&reasoning_text, 0);
                            let usage_js = format_usage_json(
                                resp.prompt_tokens,
                                0,
                                resp.completion_tokens,
                                r_tok,
                            );
                            let timings_field = ipc_backend
                                .map(|ipc| {
                                    format!(
                                        ",\"timings\":{}",
                                        format_timings_json(&ipc.last_turn_timings())
                                    )
                                })
                                .unwrap_or_default();
                            let json = format!(
                                "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}{reasoning_field}{tool_calls_field}}},\"finish_reason\":{}}}],\"usage\":{usage_js}{timings_field}}}",
                                json_escape_str(&chat_id),
                                json_escape_str(&resp.model_id),
                                json_escape_str(&visible_content),
                                json_escape_str(resp.finish_reason.as_str()),
                            );
                            let _ = write_http_json(&mut stream, 200, "OK", &json);
                        }
                    }
                    Err(err) => {
                        if !cancel_flag.load(Ordering::Acquire) {
                            let (_, code, text, json) = map_backend_error_to_wire(&err);
                            let _ = write_http_json(&mut stream, code, text, &json);
                        }
                    }
                }
            }
        }
        _ => {
            let _ = write_http_json(
                &mut stream,
                404,
                "Not Found",
                "{\"error\":{\"code\":\"endpoint_not_found\",\"message\":\"endpoint not found\"}}",
            );
        }
    }
    Ok(())
}

/// Bind and serve OpenAI/Anthropic/Responses/Runtime HTTP/1.1 requests on a bounded worker pool.
pub fn run_openai_server(
    cfg: &OpenAiServerConfig,
    shutdown_flag: Arc<AtomicBool>,
) -> Result<(SocketAddr, u64), String> {
    let validated_bind = validate_loopback_bind_addr(&cfg.bind_addr)?;
    let has_remote_host = cfg
        .allowed_hosts
        .iter()
        .any(|h| !is_allowed_host_authority(h, &[]));
    if has_remote_host && cfg.token_store_path.is_none() {
        return Err(
            "fail-closed: --allowed-host with non-loopback host requires --token-store <PATH>"
                .to_owned(),
        );
    }

    let bundle = build_backend(cfg)?;
    let listener = TcpListener::bind(validated_bind)
        .map_err(|e| format!("failed to bind '{}': {e}", cfg.bind_addr))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("local_addr failed: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("set_nonblocking failed: {e}"))?;

    println!(
        "saebyeokctl serve-openai listening on http://{local_addr} (brand=\"{BRAND_DISPLAY_NAME}\", model={}, backend={:?}, max_workers={MAX_CONCURRENT_HTTP_WORKERS})",
        bundle.default_model_id,
        bundle.backend.backend_kind()
    );
    let _ = std::io::stdout().flush();

    let token_store = match cfg.token_store_path {
        Some(ref p) => Some(Arc::new(TokenStore::load_from_file(p, false)?)),
        None => None,
    };
    let model_pins = match cfg.models_toml_path {
        Some(ref p) => Some(Arc::new(ModelPinRegistry::load_from_file(p)?)),
        None => None,
    };
    let health_hmac_key = match cfg.health_hmac_key_file {
        Some(ref p) => Some(load_or_create_health_hmac_key(p)?),
        None => None,
    };
    let security = Arc::new(RemoteSecurityState {
        token_store,
        auth_limiter: Arc::new(AuthFailureLimiter::default_config()),
        model_pins,
        health_hmac_key,
        admission: Arc::new(GatewayAdmissionControl::new(
            DEFAULT_INFER_SLOTS,
            KvQuantMode::RhtInt8,
        )),
        queue_timeout: Duration::from_secs(cfg.queue_timeout_secs),
        model_unloaded: AtomicBool::new(false),
        local_leases: Mutex::new(VramLeaseTable::new()),
        started_at: Instant::now(),
        sensory_ring_path: bundle.sensory_ring_path,
        ros2_state_path: cfg.ros2_state_path.clone(),
    });

    let state = Arc::new(ServerState {
        backend: bundle.backend,
        ipc_backend: bundle.ipc_backend,
        default_model_id: RwLock::new(bundle.default_model_id),
        allowed_hosts: cfg.allowed_hosts.clone(),
        req_counter: AtomicU64::new(1),
        active_workers: AtomicUsize::new(0),
        #[cfg(feature = "desktop-motor")]
        solace: Arc::new(SolaceBridgeState::new(
            cfg.gate_agent_sock.clone(),
            cfg.hmac_key_file.clone(),
            cfg.prefer_sim,
        )),
        security,
    });

    let mut served = 0u64;
    let _ = saebyeok_gate::sd_notify_state("READY=1");
    let mut last_watchdog = Instant::now();

    while !shutdown_flag.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((mut stream, peer)) => {
                if !peer.ip().is_loopback() {
                    drop(stream);
                    continue;
                }
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let prev = state.active_workers.fetch_add(1, Ordering::AcqRel);
                if prev >= MAX_CONCURRENT_HTTP_WORKERS {
                    state.active_workers.fetch_sub(1, Ordering::AcqRel);
                    let _ = stream
                        .set_write_timeout(Some(Duration::from_millis(BUSY_503_WRITE_TIMEOUT_MS)));
                    let _ = write_http_json_with_headers(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        &[("Retry-After", "1".to_owned())],
                        "{\"error\":{\"code\":\"capacity_exhausted\",\"message\":\"server busy: max concurrent HTTP workers reached\"}}",
                    );
                    continue;
                }
                let st = Arc::clone(&state);
                let spawn_res = std::thread::Builder::new()
                    .name("saebyeok-openai-worker".to_owned())
                    .spawn(move || {
                        let _guard = WorkerSlotGuard {
                            counter: Arc::clone(&st),
                        };
                        if let Err(err) = handle_http_connection_with_security(
                            stream,
                            st.backend.as_ref(),
                            st.ipc_backend.as_deref(),
                            &st.default_model_id,
                            &st.allowed_hosts,
                            &st.req_counter,
                            #[cfg(feature = "desktop-motor")]
                            st.solace.as_ref(),
                            st.security.as_ref(),
                        ) {
                            eprintln!("saebyeokctl serve-openai connection error: {err}");
                        }
                    });
                if let Err(err) = spawn_res {
                    state.active_workers.fetch_sub(1, Ordering::AcqRel);
                    eprintln!("saebyeokctl serve-openai worker spawn failed: {err}");
                    continue;
                }
                served += 1;
                if let Some(limit) = cfg.max_requests {
                    if served >= limit {
                        break;
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                if last_watchdog.elapsed() >= Duration::from_secs(5) {
                    let _ = saebyeok_gate::sd_notify_state("WATCHDOG=1");
                    last_watchdog = Instant::now();
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::Interrupted
                        | ErrorKind::ConnectionAborted
                        | ErrorKind::ConnectionReset
                        | ErrorKind::TimedOut
                ) =>
            {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                return Err(format!("serve-openai accept error: {e}"));
            }
        }
    }

    let _ = saebyeok_gate::sd_notify_state("STOPPING=1");
    let drain_guard = state
        .security
        .admission
        .begin_drain_and_wait(Duration::from_secs(5));
    drain_guard.finish_permanent_shutdown();
    let drain_deadline = Instant::now() + Duration::from_secs(5);
    while state.active_workers.load(Ordering::Acquire) > 0 && Instant::now() < drain_deadline {
        std::thread::sleep(Duration::from_millis(5));
    }

    Ok((local_addr, served))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct DummyBackend;

    impl InferenceBackendPort for DummyBackend {
        fn backend_kind(&self) -> BackendKind {
            BackendKind::NativeSaebyeok
        }
        fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
            Ok(vec![ModelDescriptor {
                id: DEFAULT_RESIDENT_MODEL_ID.to_owned(),
                display_name: BRAND_DISPLAY_NAME.to_owned(),
                backend: BackendKind::NativeSaebyeok,
                arch_spec: None,
                capabilities: BackendCapabilities {
                    supports_vision: true,
                    ..BackendCapabilities::default()
                },
                quantization_label: "test".to_owned(),
            }])
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                supports_vision: true,
                ..BackendCapabilities::default()
            }
        }
        fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
            let img_count: usize = req.messages.iter().map(|m| m.images.len()).sum();
            Ok(BackendInferResponse {
                model_id: req.model_id.clone(),
                content: format!("ok_images={img_count}"),
                tool_calls: Vec::new(),
                finish_reason: BackendFinishReason::Stop,
                prompt_tokens: 8,
                completion_tokens: 4,
                elapsed_ms: 2.0,
                tokens_per_sec: 2000.0,
            })
        }
        fn health_check(&self) -> Result<(), BackendError> {
            Ok(())
        }
    }

    struct FinalChunkWithBodyAndToolBackend;

    impl InferenceBackendPort for FinalChunkWithBodyAndToolBackend {
        fn backend_kind(&self) -> BackendKind {
            BackendKind::NativeSaebyeok
        }
        fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
            Ok(vec![ModelDescriptor {
                id: "final-delta-model".to_owned(),
                display_name: "Final Delta Model".to_owned(),
                backend: BackendKind::NativeSaebyeok,
                arch_spec: None,
                capabilities: BackendCapabilities::default(),
                quantization_label: "test".to_owned(),
            }])
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities::default()
        }
        fn infer(&self, _req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
            Ok(BackendInferResponse {
                model_id: "final-delta-model".to_owned(),
                content: "<think>plan</think>Checking weather <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Seoul\"}}</tool_call>".to_owned(),
                tool_calls: Vec::new(),
                finish_reason: BackendFinishReason::Stop,
                prompt_tokens: 5,
                completion_tokens: 12,
                elapsed_ms: 4.0,
                tokens_per_sec: 3000.0,
            })
        }
        fn health_check(&self) -> Result<(), BackendError> {
            Ok(())
        }
    }

    fn send_raw_with_security(
        raw_request: &str,
        allowed_hosts: &[String],
        security: &RemoteSecurityState,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().unwrap();
        let req = raw_request.to_owned();
        let client_handle = std::thread::spawn(move || {
            let mut client = TcpStream::connect(addr).expect("connect");
            let _ = client.write_all(req.as_bytes());
            let _ = client.flush();
            let mut resp = String::new();
            let _ = client.read_to_string(&mut resp);
            resp
        });
        let (server_stream, _) = listener.accept().expect("accept");
        let backend = DummyBackend;
        let def_model = RwLock::new(DEFAULT_RESIDENT_MODEL_ID.to_owned());
        let counter = AtomicU64::new(1);
        #[cfg(feature = "desktop-motor")]
        let solace = SolaceBridgeState::new(None, None, true);
        let _ = handle_http_connection_with_security(
            server_stream,
            &backend,
            None,
            &def_model,
            allowed_hosts,
            &counter,
            #[cfg(feature = "desktop-motor")]
            &solace,
            security,
        );
        client_handle.join().expect("client join")
    }

    fn send_raw_once(raw_http: &str, allowed_hosts: &[String]) -> String {
        let sec = RemoteSecurityState::new_with_defaults();
        send_raw_with_security(raw_http, allowed_hosts, &sec)
    }

    #[test]
    fn http_head_rejects_oversized_malformed_and_incomplete_headers() {
        let long_path = "a".repeat(MAX_REQUEST_LINE_BYTES + 32);
        let raw_req = format!("GET /{long_path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let mut r1 = BufReader::new(Cursor::new(raw_req.into_bytes()));
        assert!(matches!(
            read_http_request_head(&mut r1),
            Err(HttpHeadError::HeaderTooLarge(_))
        ));

        // Premature EOF without \r\n\r\n blank line MUST reject as BadRequest!
        let truncated = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n";
        let mut rt = BufReader::new(Cursor::new(&truncated[..]));
        assert!(matches!(
            read_http_request_head(&mut rt),
            Err(HttpHeadError::BadRequest(_))
        ));

        // Non-digit Content-Length ("+10") rejected
        let plus_cl = b"POST /v1/models/unload HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: +2\r\n\r\n{}";
        let mut rp = BufReader::new(Cursor::new(&plus_cl[..]));
        assert!(matches!(
            read_http_request_head(&mut rp),
            Err(HttpHeadError::BadRequest(_))
        ));
    }

    #[test]
    fn sse_splits_thinking_holds_back_tool_call_markup_and_emits_structured_tool_calls() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().expect("local_addr");
        let client_handle = std::thread::spawn(move || {
            let mut client = TcpStream::connect(addr).expect("connect");
            let body = r#"{"model":"final-delta-model","messages":[{"role":"user","content":"weather?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object"}}}],"stream":true}"#;
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            client.write_all(req.as_bytes()).expect("write req");
            client.flush().expect("flush");
            let mut resp = String::new();
            client.read_to_string(&mut resp).expect("read resp");
            resp
        });

        let (server_stream, _) = listener.accept().expect("accept");
        let backend = FinalChunkWithBodyAndToolBackend;
        let def_model = RwLock::new("final-delta-model".to_owned());
        let counter = AtomicU64::new(1);
        #[cfg(feature = "desktop-motor")]
        let solace = SolaceBridgeState::new(None, None, true);
        handle_http_connection(
            server_stream,
            &backend,
            &def_model,
            &[],
            &counter,
            #[cfg(feature = "desktop-motor")]
            &solace,
        )
        .expect("handle_http_connection");

        let resp = client_handle.join().expect("client join");
        assert!(resp.contains("\"reasoning_content\":\"plan\""), "got: {resp}");
        assert!(resp.contains("Checking weather"), "got: {resp}");
        assert!(
            !resp.contains("<tool_call>"),
            "raw <tool_call> tag must never leak into content deltas: {resp}"
        );
        assert!(resp.contains("\"tool_calls\":["), "got: {resp}");
        assert!(resp.contains("\"finish_reason\":\"tool_calls\""), "got: {resp}");
        assert!(resp.contains("data: [DONE]"), "got: {resp}");
    }

    #[test]
    fn pre_body_security_gate_rbac_x_api_key_runtime_leases_and_brand_models() {
        use crate::token_store::{RoleMask, TokenStoreSnapshot};
        use saebyeok_core::{encode_base64, RgbImage};
        use saebyeok_gate::crypto::{hmac_sha256, sha256, to_hex};

        // 0. Brand check on GET /v1/models
        let models_resp = send_raw_once("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:18080\r\n\r\n", &[]);
        assert!(models_resp.starts_with("HTTP/1.1 200 OK"), "models: {models_resp}");
        assert!(models_resp.contains("\"id\":\"daehan-saebyeok\""));
        assert!(models_resp.contains("\"owned_by\":\"daehan-saebyeok\""));
        assert!(models_resp.contains(BRAND_DISPLAY_NAME));

        // JPEG multimodal array content -> 200 OK with ok_images=1
        let img = RgbImage::from_raw_rgb24(8, 8, vec![120u8; 8 * 8 * 3]).unwrap();
        let jpg_uri = format!(
            "data:image/jpeg;base64,{}",
            encode_base64(&img.to_jpeg_bytes(90).unwrap())
        );
        let jpg_body = format!(
            "{{\"model\":\"saebyeok-resident\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"describe\"}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"{jpg_uri}\"}}}}]}}]}}"
        );
        let jpg_resp = send_raw_once(
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:18080\r\nContent-Length: {}\r\n\r\n{jpg_body}",
                jpg_body.len()
            ),
            &[],
        );
        assert!(jpg_resp.starts_with("HTTP/1.1 200 OK"), "jpeg chat: {jpg_resp}");
        assert!(jpg_resp.contains("ok_images=1"), "jpeg chat: {jpg_resp}");

        // Setup RBAC store + model pin
        let store = Arc::new(TokenStore::in_memory(TokenStoreSnapshot::default()));
        let now = now_unix_secs();
        let (infer_tok, infer_rec) = store
            .issue_token("laptop-orca", RoleMask::parse("infer").unwrap(), None, now)
            .unwrap();
        let (read_tok, _) = store
            .issue_token("viewer-node", RoleMask::parse("read").unwrap(), None, now)
            .unwrap();
        let (admin_tok, _) = store
            .issue_token("desktop-admin", RoleMask::parse("admin").unwrap(), None, now)
            .unwrap();

        let pin_dir = std::env::temp_dir().join(format!("saebyeok_srv_pin_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&pin_dir);
        std::fs::create_dir_all(&pin_dir).unwrap();
        let manifest = pin_dir.join("model.dhslab");
        std::fs::write(&manifest, b"PINNED_MODEL_OK").unwrap();
        let digest_hex = to_hex(&sha256(b"PINNED_MODEL_OK"));
        let pins = Arc::new(
            ModelPinRegistry::parse_toml(&format!(
                "[[models]]\nid = \"pinned-qwen\"\npath = \"{}\"\nmanifest_file = \"model.dhslab\"\nsha256 = \"{digest_hex}\"\n",
                pin_dir.display()
            ))
            .unwrap(),
        );

        let hmac_key = [0xABu8; 32];
        let mut sec = RemoteSecurityState::new_with_defaults();
        sec.token_store = Some(Arc::clone(&store));
        sec.auth_limiter = Arc::new(AuthFailureLimiter::new(60, 2, 30));
        sec.model_pins = Some(pins);
        sec.health_hmac_key = Some(hmac_key);

        // Unauthenticated 20 MiB payload MUST fail with 401 BEFORE 413!
        let unauth_big = send_raw_with_security(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:18080\r\nContent-Length: 20971520\r\n\r\n",
            &[],
            &sec,
        );
        assert!(
            unauth_big.starts_with("HTTP/1.1 401 Unauthorized"),
            "unauthenticated large payload must reject at Stage 4 (401) before Stage 5 (413): {unauth_big}"
        );

        // Sec-Fetch-Site: same-site rejected with 403
        let same_site = send_raw_with_security(
            "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1:18080\r\nSec-Fetch-Site: same-site\r\n\r\n",
            &[],
            &sec,
        );
        assert!(same_site.starts_with("HTTP/1.1 403 Forbidden"));

        // HMAC /healthz
        let nonce = "0123456789abcdef0123456789abcdef";
        let hz_hmac = send_raw_with_security(
            &format!("GET /healthz?n={nonce} HTTP/1.1\r\nHost: 127.0.0.1:18080\r\n\r\n"),
            &[],
            &sec,
        );
        let expected_proof = to_hex(&hmac_sha256(
            &hmac_key,
            format!("saebyeok-healthz-v1:{nonce}").as_bytes(),
        ));
        assert!(hz_hmac.contains(&expected_proof));

        // x-api-key works for Anthropic / runtime routes; ROLE_INFER can lease & release VRAM, ROLE_READ cannot!
        let lease_body = "{\"holder\":\"vlm-preproc\",\"need_mib\":256,\"ttl_ms\":60000}";
        let read_lease = send_raw_with_security(
            &format!(
                "POST /v1/runtime/lease HTTP/1.1\r\nHost: 127.0.0.1:18080\r\nAuthorization: Bearer {read_tok}\r\nContent-Length: {}\r\n\r\n{lease_body}",
                lease_body.len()
            ),
            &[],
            &sec,
        );
        assert!(read_lease.starts_with("HTTP/1.1 403 Forbidden"), "read on lease: {read_lease}");

        let infer_lease = send_raw_with_security(
            &format!(
                "POST /v1/runtime/lease HTTP/1.1\r\nHost: 127.0.0.1:18080\r\nx-api-key: {infer_tok}\r\nContent-Length: {}\r\n\r\n{lease_body}",
                lease_body.len()
            ),
            &[],
            &sec,
        );
        assert!(infer_lease.starts_with("HTTP/1.1 200 OK"), "infer on lease: {infer_lease}");
        assert!(infer_lease.contains("\"granted_chunks\":4"));

        // Model pin hash mismatch hides internal SHA-256 values while preserving error code
        std::fs::write(&manifest, b"TAMPERED_PAYLOAD").unwrap();
        let tamper_body = "{\"model_id\":\"pinned-qwen\"}";
        let load_tamper = send_raw_with_security(
            &format!(
                "POST /v1/models/load HTTP/1.1\r\nHost: 127.0.0.1:18080\r\nAuthorization: Bearer {admin_tok}\r\nContent-Length: {}\r\n\r\n{tamper_body}",
                tamper_body.len()
            ),
            &[],
            &sec,
        );
        assert!(load_tamper.starts_with("HTTP/1.1 403 Forbidden"));
        assert!(load_tamper.contains("model_sha256_mismatch"));
        assert!(!load_tamper.contains(&digest_hex), "expected SHA-256 must not leak externally");

        let _ = store.revoke_token(&infer_rec.token_id, now + 1);
        let _ = std::fs::remove_dir_all(&pin_dir);
    }
}
