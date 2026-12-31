// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unified Resident `saebyeokd` OS Service Loop (`0` `unsafe`, `0` per-request model reload):
//! - Loads native `DHHOT002` v2 (`Qwen3.6`), `DHHOT002` v3 (`Qwen4` / Dense), OR external OpenAI
//!   backend under one unified Sentinel / Sleep / Power FSM / Background-Reclamation loop (`0`
//!   `dummy_hidden` bypass).
//! - Services cross-process `MAP_SHARED` [`SharedIpcRing`] RPCs:
//!   - Legacy `<= 4 KiB` `DHPR` (`IpcPromptPacket`) & `DHCT` (`IpcControlPacket`, ops `1..=10`)
//!   - Framed `<= 4 MiB` `DHFR` (`IpcFramePacket` + `IpcLargePromptPayload` / `IpcLargeResponsePayload`)
//!   - True per-token streaming `DHST` (`IpcStreamDeltaPacket`) with instant disconnect cancellation
//! - Runs `10 ms` `PSI` + 4-Queue Lyapunov endocrine ticks + `2-Stage P8 / DPMS-Off DeepSleep`
//!   power FSM (`0` `D3cold` while `scanout_active == 1`)
//! - Runs `500 ms` periodic background `PSI` / `MemAvailable` / GPU VRAM / idle reclamation even
//!   when `0` inference requests arrive (`cuMemFree` -> `0` chunks, `MADV_DONTNEED`, PLE shrink).

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use saebyeok_contract::{
    encode_message_frames, peek_ipc_magic, validate_hot_weights_metadata, BoundedGuiOp, FfnKind,
    GpuPowerState, HotWeightsHeader, IpcControlOp, IpcControlPacket, IpcFrameAssembler,
    IpcFrameKind, IpcFramePacket, IpcLargePromptPayload, IpcLargeResponsePayload, IpcPromptPacket,
    IpcResponsePacket, IpcStreamDeltaPacket, KvQuantMode, MotorSurfaceMode, SuperSlabHeader,
    TurnTimingsReport, VisionWeightsHeader, DEFAULT_SLEEP_MICRO_RANK, HOT_TENSOR_DESCRIPTOR_SIZE,
    HOT_WEIGHTS_HEADER_SIZE, IPC_CONTROL_MAGIC, IPC_FRAME_FLAG_CANCELLED,
    IPC_FRAME_FLAG_HAS_TOOL_CALL, IPC_FRAME_FLAG_TAINTED, IPC_FRAME_MAGIC, IPC_PACKET_MAX_BYTES,
    IPC_PROMPT_MAGIC, IPC_STREAM_CHUNK_MAGIC, IPC_STREAM_DELTA_MAX_BYTES, MAX_SLEEP_MICRO_EXPERTS,
    SAEBYEOK_HOT_ABI_VERSION, SAEBYEOK_HOT_ABI_VERSION_V3, SAEBYEOK_HOT_MAGIC,
    SAEBYEOK_SLAB_ABI_VERSION, SAEBYEOK_SLAB_MAGIC, SAEBYEOK_VIRTUAL_INPUT_PID,
    SAEBYEOK_VIRTUAL_INPUT_VID, SAEBYEOK_VIS_ABI_VERSION, SAEBYEOK_VIS_MAGIC,
    SUPERSLAB_HEADER_SIZE, VISION_WEIGHTS_HEADER_SIZE,
};
use saebyeok_core::{
    endocrine_controller_step, evaluate_motor_reflex_step, json_escape_str, parse_json,
    parse_structured_tool_calls, parse_structured_tool_calls_with_policy,
    split_thinking_and_content, BackendChatMessage, BackendChatRole, BackendFinishReason,
    BackendInferRequest, BackendToolCall, BackendToolDef, BackgroundReclaimPolicy,
    InferenceBackendPort, JsonValue, LyapunovDeficitQueues, RgbImage, TokenizerCodec,
    ToolChoicePolicy, VramLeaseTable, CHUNK_MIB, MAX_VRAM_HEADROOM_PCT, MIN_VRAM_HEADROOM_PCT,
};
use saebyeok_cortex_gpu::CortexBackendKind;
use saebyeok_gate::{
    parse_safe_exec_request, sd_notify_state, to_hex, ActionPacket, FileMutationOp,
    GateSocketClient, GuiMotorSpec, DEFAULT_HOLDOFF_COOLDOWN_MS, DEFAULT_VIRT_WAYLAND_DISPLAY,
};
use saebyeok_slab::{
    resolve_model_file, ModelArchSidecar, DEFAULT_HOT_FILENAME, DEFAULT_SLAB_FILENAME,
    DEFAULT_VIS_FILENAME, LEGACY_HOT_FILENAME, LEGACY_SLAB_FILENAME, LEGACY_VIS_FILENAME,
    MODEL_ARCH_SIDECAR_FILENAME,
};

use crate::backend::build_tools_system_prompt;
use crate::composable_engine::ComposableV3Engine;
use crate::inference::{
    read_host_meminfo_mib, validate_tool_calls_in_text, BackgroundReclaimReport,
    HeterogeneousInferenceEngine, PromptTurnOptions,
};
use crate::ipc_ring::{
    next_logical_ipc_client_id, IpcError, SharedIpcRing, StreamClientAction, DEFAULT_IPC_RING_PATH,
    DEFAULT_SHARED_RING_SLOTS,
};
use crate::lm_head_lora::LmHeadLoraAdapter;
use crate::psi::read_live_linux_psi;
use crate::sensory_slots::{derive_multi_sensory_ring_path, MultiSlotSensoryRing};
use crate::sentinel::{
    SensorySentinel, SentinelDecision, SharedSensoryRing, DEFAULT_SENSORY_FRAME_CAPACITY,
};
use crate::sleep_loop::{ClosedLoopSleepCoordinator, ROLLBACK_SLA_MS};
use crate::turn_helpers::TurnExecutionHooks;
use crate::watchdog_progress::{ProgressWatchdog, ProgressWatchdogState};

fn read_live_linux_pid_ticks_strict(pid: u32) -> Option<u64> {
    if pid == 0 {
        return None;
    }
    #[cfg(target_os = "linux")]
    {
        let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let rparen = stat.rfind(')')?;
        let rest = stat.get(rparen + 1..)?;
        let mut fields = rest.split_ascii_whitespace();
        let state = fields.next()?;
        if matches!(state, "Z" | "X" | "x") {
            return None;
        }
        // Field 3 (`state`) consumed above -> field 22 (`starttime`) is 18 steps further.
        let ticks = fields.nth(18)?.parse::<u64>().ok()?;
        (ticks > 0).then_some(ticks)
    }
    #[cfg(not(target_os = "linux"))]
    {
        Some(1)
    }
}

fn is_linux_pid_alive_with_ticks(pid: u32, expected_ticks: u64) -> bool {
    let Some(live_ticks) = read_live_linux_pid_ticks_strict(pid) else {
        return false;
    };
    expected_ticks == 0 || live_ticks == expected_ticks
}

/// Optional pre-built [`InferenceBackendPort`] injected by in-process Layer-4 test harnesses
/// while keeping `saebyeokd` `100%` free of network socket imports (`docs/INVARIANTS.md` Clause 19).
#[derive(Clone)]
pub struct InjectedBackendSlot {
    pub backend: Arc<dyn InferenceBackendPort>,
    pub default_model_id: String,
}

impl InjectedBackendSlot {
    #[must_use]
    pub fn new(
        backend: Arc<dyn InferenceBackendPort>,
        default_model_id: impl Into<String>,
    ) -> Self {
        Self {
            backend,
            default_model_id: default_model_id.into(),
        }
    }
}

impl core::fmt::Debug for InjectedBackendSlot {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("InjectedBackendSlot")
            .field("backend_kind", &self.backend.backend_kind())
            .field("default_model_id", &self.default_model_id)
            .finish()
    }
}

/// Configuration for running the resident [`run_resident_daemon`] service loop.
#[derive(Debug, Clone)]
pub struct ResidentDaemonConfig {
    pub model_dir: PathBuf,
    pub injected_backend: Option<InjectedBackendSlot>,
    pub ipc_ring_path: PathBuf,
    pub sensory_ring_path: Option<PathBuf>,
    /// Optional explicit path for the `DHSENS02` named multi-slot sensory ring
    /// (`sensory://<slot>`; defaults to `<ipc_dir>/sensory_multi.ring`).
    pub multi_sensory_ring_path: Option<PathBuf>,
    pub gate_agent_sock: Option<PathBuf>,
    pub prefer_sim: bool,
    pub max_seq_len: usize,
    pub l3_bytes: u64,
    pub idle_deepsleep_sec: f64,
    pub scanout_active: bool,
    pub num_slots: usize,
    pub max_requests: Option<u64>,
    /// Proportional free-VRAM headroom floor percentage (Clause 8/13; clamped `>= 12.0`).
    pub vram_headroom_pct: f64,
    /// Idle seconds before periodic background reclamation checks host pressure (`100%` warm cache
    /// preserved when RAM & VRAM are healthy and no external VRAM lease is active).
    pub idle_reclaim_secs: u64,
    /// Optional path to a PEFT `lm_head` LoRA directory or `.safetensors` file (`--lm-head-lora` /
    /// `SAEBYEOK_LM_HEAD_LORA`). Applied orthogonally after final RMSNorm (`0 B` base weight mutation).
    pub lm_head_lora_path: Option<PathBuf>,
    /// KV cache quantization mode (`rht_int8` default or `f32`).
    pub kv_quant_mode: KvQuantMode,
}

impl Default for ResidentDaemonConfig {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::new(),
            injected_backend: None,
            ipc_ring_path: PathBuf::from(DEFAULT_IPC_RING_PATH),
            sensory_ring_path: None,
            multi_sensory_ring_path: None,
            gate_agent_sock: None,
            prefer_sim: false,
            max_seq_len: 4096,
            l3_bytes: 16 * 1024 * 1024,
            idle_deepsleep_sec: 1800.0,
            scanout_active: true,
            num_slots: DEFAULT_SHARED_RING_SLOTS,
            max_requests: None,
            vram_headroom_pct: MIN_VRAM_HEADROOM_PCT,
            idle_reclaim_secs: 180,
            lm_head_lora_path: None,
            kv_quant_mode: KvQuantMode::RhtInt8,
        }
    }
}

/// Summary emitted when the resident daemon exits cleanly (`daemon-stop` or `max_requests`).
#[derive(Debug, Clone)]
pub struct ResidentDaemonSummary {
    pub uptime_ms: u64,
    pub requests_served: u64,
    pub hot_expert_evals: u64,
    pub cold_expert_evals: u64,
    pub sentinel_suppressed_frames: u64,
    pub sentinel_wakeup_frames: u64,
    pub sensory_killed: bool,
    pub vision_loaded: bool,
    pub sleep_epoch: u64,
    pub sleep_active_slots: u16,
    pub sleep_hits: u64,
    pub gate_actions_dispatched: u64,
    pub gate_rollbacks_triggered: u64,
    pub gate_challenges_issued: u64,
    pub sleep_anchors_recorded: u64,
}

/// Hard DoS/memory-leak bounds for resident `DHFR` reassembly & pending multi-frame response state.
const IPC_FRAME_STATE_MAX_ENTRIES: usize = 8;
const IPC_FRAME_STATE_MAX_BYTES: usize = 16 * 1024 * 1024;
const IPC_FRAME_STATE_TTL: Duration = Duration::from_secs(30);

struct TimedFrameAssembler {
    assembler: IpcFrameAssembler,
    last_touched: Instant,
}

struct TimedPendingResponse {
    frames: VecDeque<Vec<u8>>,
    total_bytes: usize,
    last_touched: Instant,
}

/// Bounded fail-closed IPC frame state tracker (`<= 8` concurrent entries per table,
/// `<= 16 MiB` total buffered bytes, `30 s` stale TTL eviction on background tick & ingress).
struct BoundedIpcFrameState {
    frame_assemblers: HashMap<(u32, u64), TimedFrameAssembler>,
    pending_resp_frames: HashMap<(u32, u64), TimedPendingResponse>,
    max_entries: usize,
    max_total_bytes: usize,
    ttl: Duration,
}

impl BoundedIpcFrameState {
    fn new(max_entries: usize, max_total_bytes: usize, ttl: Duration) -> Self {
        Self {
            frame_assemblers: HashMap::new(),
            pending_resp_frames: HashMap::new(),
            max_entries,
            max_total_bytes,
            ttl,
        }
    }

    fn default_bounded() -> Self {
        Self::new(
            IPC_FRAME_STATE_MAX_ENTRIES,
            IPC_FRAME_STATE_MAX_BYTES,
            IPC_FRAME_STATE_TTL,
        )
    }

    fn total_buffered_bytes(&self) -> usize {
        let asm_bytes: usize = self
            .frame_assemblers
            .values()
            .map(|e| e.assembler.buffered_bytes())
            .sum();
        let resp_bytes: usize = self
            .pending_resp_frames
            .values()
            .map(|e| e.total_bytes)
            .sum();
        asm_bytes.saturating_add(resp_bytes)
    }

    fn evict_expired(&mut self, now: Instant) -> usize {
        let before = self.frame_assemblers.len() + self.pending_resp_frames.len();
        let ttl = self.ttl;
        self.frame_assemblers
            .retain(|_, e| now.saturating_duration_since(e.last_touched) < ttl);
        self.pending_resp_frames
            .retain(|_, e| now.saturating_duration_since(e.last_touched) < ttl);
        let after = self.frame_assemblers.len() + self.pending_resp_frames.len();
        before.saturating_sub(after)
    }

    fn push_prompt_frame(
        &mut self,
        key: (u32, u64),
        frame: &IpcFramePacket,
        now: Instant,
    ) -> Result<Option<Vec<u8>>, String> {
        let _ = self.evict_expired(now);
        let incoming = frame.payload.len();
        let exists = self.frame_assemblers.contains_key(&key);
        if !exists && self.frame_assemblers.len() >= self.max_entries {
            return Err(format!(
                "DHFR assembler capacity saturated (max {} concurrent entries)",
                self.max_entries
            ));
        }
        if self.total_buffered_bytes().saturating_add(incoming) > self.max_total_bytes {
            return Err(format!(
                "DHFR buffered byte limit exceeded (max {} bytes)",
                self.max_total_bytes
            ));
        }
        let entry = self
            .frame_assemblers
            .entry(key)
            .or_insert_with(|| TimedFrameAssembler {
                assembler: IpcFrameAssembler::new(frame.header.msg_id, IpcFrameKind::Prompt),
                last_touched: now,
            });
        match entry.assembler.push_frame(frame) {
            Ok(false) => {
                entry.last_touched = now;
                Ok(None)
            }
            Ok(true) => {
                let finished = self
                    .frame_assemblers
                    .remove(&key)
                    .ok_or_else(|| "DHFR assembler missing on finish".to_owned())?
                    .assembler
                    .finish()
                    .map_err(|e| format!("DHFR finish failed: {e}"))?;
                Ok(Some(finished.1))
            }
            Err(e) => {
                self.frame_assemblers.remove(&key);
                Err(format!("DHFR reassembly failed: {e}"))
            }
        }
    }

    fn queue_pending_response(
        &mut self,
        key: (u32, u64),
        frames: VecDeque<Vec<u8>>,
        now: Instant,
    ) -> Result<(), String> {
        let _ = self.evict_expired(now);
        let added_bytes: usize = frames.iter().map(Vec::len).sum();
        if added_bytes > self.max_total_bytes {
            return Err(format!(
                "DHFR pending response exceeds max {} bytes",
                self.max_total_bytes
            ));
        }
        self.pending_resp_frames.remove(&key);
        while self.pending_resp_frames.len() >= self.max_entries
            || self.total_buffered_bytes().saturating_add(added_bytes) > self.max_total_bytes
        {
            let oldest_key = self
                .pending_resp_frames
                .iter()
                .min_by_key(|(_, e)| e.last_touched)
                .map(|(&k, _)| k);
            let Some(evict_k) = oldest_key else {
                break;
            };
            self.pending_resp_frames.remove(&evict_k);
        }
        if self.pending_resp_frames.len() >= self.max_entries
            || self.total_buffered_bytes().saturating_add(added_bytes) > self.max_total_bytes
        {
            return Err("DHFR pending response buffer saturated".to_owned());
        }
        self.pending_resp_frames.insert(
            key,
            TimedPendingResponse {
                frames,
                total_bytes: added_bytes,
                last_touched: now,
            },
        );
        Ok(())
    }

    fn pop_pending_response(&mut self, key: (u32, u64), now: Instant) -> Option<Vec<u8>> {
        let _ = self.evict_expired(now);
        let mut should_remove = false;
        let wire = if let Some(entry) = self.pending_resp_frames.get_mut(&key) {
            let next = entry.frames.pop_front();
            if let Some(ref w) = next {
                entry.total_bytes = entry.total_bytes.saturating_sub(w.len());
                entry.last_touched = now;
            }
            if entry.frames.is_empty() {
                should_remove = true;
            }
            next
        } else {
            None
        };
        if should_remove {
            self.pending_resp_frames.remove(&key);
        }
        wire
    }
}

/// Load a pure-Rust PPM (`P6`/`P3`) or square raw RGB24 image from disk.
pub fn load_rgb_image_file(path: &Path) -> Result<RgbImage, String> {
    let raw = fs::read(path)
        .map_err(|e| format!("failed to read image file '{}': {e}", path.display()))?;
    if raw.len() >= 2 && (raw.starts_with(b"P6") || raw.starts_with(b"P3")) {
        return RgbImage::from_ppm_bytes(&raw);
    }
    if raw.len() % 3 == 0 && !raw.is_empty() {
        let pixels = raw.len() / 3;
        let side = (pixels as f64).sqrt().round() as usize;
        if side > 0 && side * side == pixels {
            return RgbImage::from_raw_rgb24(side, side, raw);
        }
    }
    Err(format!(
        "unsupported image format for '{}' (expected Netpbm P6/P3 PPM or square raw RGB24)",
        path.display()
    ))
}

fn power_state_label(state: GpuPowerState) -> &'static str {
    match state {
        GpuPowerState::P0Active => "P0Active",
        GpuPowerState::P8LightSleep => "P8LightSleep",
        GpuPowerState::DeepSleep => "DeepSleep",
    }
}

fn clamp_headroom_pct(pct: f64) -> f64 {
    if !pct.is_finite() || pct < MIN_VRAM_HEADROOM_PCT {
        MIN_VRAM_HEADROOM_PCT
    } else if pct > MAX_VRAM_HEADROOM_PCT {
        MAX_VRAM_HEADROOM_PCT
    } else {
        pct
    }
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

fn encode_response_packet(resp: &IpcResponsePacket) -> Result<Vec<u8>, String> {
    let mut wire = vec![0u8; IPC_PACKET_MAX_BYTES];
    let n = resp
        .encode_into(&mut wire)
        .map_err(|e| format!("IpcResponsePacket encode failed: {e}"))?;
    wire.truncate(n);
    Ok(wire)
}

fn encode_frame_packet(frame: &IpcFramePacket) -> Result<Vec<u8>, String> {
    let mut wire = vec![0u8; IPC_PACKET_MAX_BYTES];
    let n = frame
        .encode_into(&mut wire)
        .map_err(|e| format!("IpcFramePacket encode failed: {e}"))?;
    wire.truncate(n);
    Ok(wire)
}

fn encode_stream_delta_packet(pkt: &IpcStreamDeltaPacket) -> Result<Vec<u8>, String> {
    let mut wire = vec![0u8; IPC_PACKET_MAX_BYTES];
    let n = pkt
        .encode_into(&mut wire)
        .map_err(|e| format!("IpcStreamDeltaPacket encode failed: {e}"))?;
    wire.truncate(n);
    Ok(wire)
}

fn unix_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn finish_reason_to_code(fr: BackendFinishReason) -> u8 {
    match fr {
        BackendFinishReason::Stop => 1,
        BackendFinishReason::Length => 2,
        BackendFinishReason::ToolCalls => 3,
        BackendFinishReason::Cancelled => 4,
    }
}

fn serialize_tool_calls_json(tool_calls: &[BackendToolCall]) -> String {
    if tool_calls.is_empty() {
        return String::new();
    }
    let items: Vec<String> = tool_calls
        .iter()
        .map(|tc| {
            format!(
                "{{\"id\":{},\"name\":{},\"arguments\":{}}}",
                json_escape_str(&tc.id),
                json_escape_str(&tc.name),
                json_escape_str(&tc.arguments_json),
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

fn parse_tools_json_defs(tools_json: &str) -> Vec<BackendToolDef> {
    let trimmed = tools_json.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let Ok(JsonValue::Array(arr)) = parse_json(trimmed) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in &arr {
        let func = entry.get("function").unwrap_or(entry);
        let Some(name) = func.get("name").and_then(JsonValue::as_str) else {
            continue;
        };
        if name.trim().is_empty() {
            continue;
        }
        let description = func
            .get("description")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters_json = func
            .get("parameters")
            .map(JsonValue::to_json_string)
            .unwrap_or_else(|| "{}".to_owned());
        out.push(BackendToolDef {
            name: name.to_owned(),
            description,
            parameters_json,
        });
    }
    out
}

struct ParsedGateAction {
    session_override: Option<String>,
    packet: ActionPacket,
    force_fault_rollback: bool,
    label: String,
}

fn extract_xml_attr<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("{key}=\"");
    let start = attrs.find(&needle)? + needle.len();
    let rest = &attrs[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn collect_turn_gate_actions(
    prompt_utf8: &str,
    validated_tool_calls: &[String],
) -> Vec<ParsedGateAction> {
    let mut actions = Vec::new();
    let mut seen_cmds: Vec<String> = Vec::new();

    for cmd in validated_tool_calls {
        if let Ok(spec) = parse_safe_exec_request(cmd) {
            seen_cmds.push(cmd.clone());
            actions.push(ParsedGateAction {
                session_override: None,
                packet: ActionPacket::ExecDirectSpec { spec },
                force_fault_rollback: false,
                label: cmd.clone(),
            });
        }
    }

    let (prompt_tools, _) = validate_tool_calls_in_text(prompt_utf8, false);
    for cmd in prompt_tools {
        if seen_cmds.contains(&cmd) {
            continue;
        }
        if let Ok(spec) = parse_safe_exec_request(&cmd) {
            seen_cmds.push(cmd.clone());
            actions.push(ParsedGateAction {
                session_override: None,
                packet: ActionPacket::ExecDirectSpec { spec },
                force_fault_rollback: false,
                label: cmd,
            });
        }
    }

    let mut rest = prompt_utf8;
    while let Some(open_idx) = rest.find("<action_mutate ") {
        let after_open = &rest[open_idx + "<action_mutate ".len()..];
        let Some(gt_idx) = after_open.find('>') else {
            break;
        };
        let attrs = &after_open[..gt_idx];
        let body_start = &after_open[gt_idx + 1..];
        let Some(close_idx) = body_start.find("</action_mutate>") else {
            break;
        };
        let body = &body_start[..close_idx];
        if let Some(rel_path) = extract_xml_attr(attrs, "path") {
            let force_fault = extract_xml_attr(attrs, "fault")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            let session_override = extract_xml_attr(attrs, "session")
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let packet = ActionPacket::MutateFiles {
                ops: vec![FileMutationOp::WriteFile {
                    rel_path: rel_path.to_owned(),
                    contents: body.as_bytes().to_vec(),
                    mode: Some(0o644),
                }],
            };
            if packet.validate_syntax().is_ok() {
                actions.push(ParsedGateAction {
                    session_override,
                    packet,
                    force_fault_rollback: force_fault,
                    label: format!("mutate:{rel_path}"),
                });
            }
        }
        rest = &body_start[close_idx + "</action_mutate>".len()..];
    }

    let mut gui_rest = prompt_utf8;
    while let Some(open_idx) = gui_rest.find("<action_gui ") {
        let after_open = &gui_rest[open_idx + "<action_gui ".len()..];
        let Some(close_idx) = after_open.find("/>") else {
            break;
        };
        let attrs = &after_open[..close_idx];
        let surface_str = extract_xml_attr(attrs, "surface").unwrap_or("virt-wayland");
        let op_str = extract_xml_attr(attrs, "op").unwrap_or("release-all");
        let x_px = extract_xml_attr(attrs, "x")
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(0);
        let y_px = extract_xml_attr(attrs, "y")
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(0);
        let button = extract_xml_attr(attrs, "button")
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(1);
        let keycode = extract_xml_attr(attrs, "keycode")
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(0);
        let gui_op = match op_str {
            "release-all" => Some(BoundedGuiOp::ReleaseAll),
            "pointer-move" => Some(BoundedGuiOp::PointerMove { x_px, y_px }),
            "button-click" => Some(BoundedGuiOp::ButtonClick { button, x_px, y_px }),
            "key-tap" if keycode > 0 => Some(BoundedGuiOp::KeyTap { keycode }),
            _ => None,
        };
        if let Some(op) = gui_op {
            let spec = match surface_str {
                "shared-primary" => {
                    let disp = extract_xml_attr(attrs, "display").unwrap_or("wayland-0");
                    Some(GuiMotorSpec::shared_primary(
                        disp,
                        vec![op],
                        DEFAULT_HOLDOFF_COOLDOWN_MS,
                    ))
                }
                "virt-wayland" => {
                    let disp =
                        extract_xml_attr(attrs, "display").unwrap_or(DEFAULT_VIRT_WAYLAND_DISPLAY);
                    Some(GuiMotorSpec::virt_wayland(disp, vec![op]))
                }
                _ => None,
            };
            if let Some(valid_spec) = spec.filter(|s| s.validate().is_ok()) {
                let session_override = extract_xml_attr(attrs, "session")
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let force_fault = extract_xml_attr(attrs, "fault")
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
                actions.push(ParsedGateAction {
                    session_override,
                    packet: ActionPacket::GuiMotorAct { spec: valid_spec },
                    force_fault_rollback: force_fault,
                    label: format!("gui:{surface_str}:{op_str}"),
                });
            }
        }
        gui_rest = &after_open[close_idx + "/>".len()..];
    }

    actions
}

struct TurnGateExecutionOutcome {
    any_faulted: bool,
    metadata_lines: Vec<String>,
    first_action_label: Option<String>,
    dispatched: u64,
    rollbacks: u64,
    challenges: u64,
}

#[allow(clippy::too_many_arguments)]
fn execute_turn_actions_over_gate_with_hidden(
    gate_agent_sock: &Path,
    sleep_coord: &mut ClosedLoopSleepCoordinator,
    hidden_post_norm: Option<&[f32]>,
    request_id: u64,
    tainted: bool,
    prompt_utf8: &str,
    validated_tool_calls: &[String],
) -> TurnGateExecutionOutcome {
    let actions = collect_turn_gate_actions(prompt_utf8, validated_tool_calls);
    let mut out = TurnGateExecutionOutcome {
        any_faulted: false,
        metadata_lines: Vec::new(),
        first_action_label: actions.first().map(|a| a.label.clone()),
        dispatched: 0,
        rollbacks: 0,
        challenges: 0,
    };
    if actions.is_empty() {
        return out;
    }

    let now_ms = unix_epoch_ms();
    let default_session = format!("saebyeokd-req-{request_id}");
    let hidden_slice = hidden_post_norm.unwrap_or(&[]);

    for (idx, act) in actions.into_iter().enumerate() {
        let session_id = act
            .session_override
            .as_deref()
            .unwrap_or(&default_session);
        let seed_label = format!("{}:{request_id}:{idx}", act.label);
        out.dispatched += 1;

        match sleep_coord.dispatch_action_over_gate_sock(
            gate_agent_sock,
            session_id,
            act.packet,
            tainted,
            act.force_fault_rollback,
            hidden_slice,
            &seed_label,
            now_ms,
        ) {
            Ok(rec) => {
                if let Some(chal) = rec.approval_challenge {
                    out.challenges += 1;
                    out.metadata_lines.push(format!(
                        "APPROVAL_REQUIRED nonce={} session={} action_sha256={}",
                        to_hex(&chal.challenge_nonce),
                        chal.session_id,
                        to_hex(&chal.action_sha256),
                    ));
                } else if rec.faulted {
                    out.any_faulted = true;
                    if let Some(rb) = rec.rollback_receipt {
                        if rb.rolled_back {
                            out.rollbacks += 1;
                        }
                        out.metadata_lines.push(format!(
                            "GATE_ROLLBACK rolled_back={} ms={:.3} within_240ms={} episode_enqueued={}",
                            rb.rolled_back,
                            rb.rollback_elapsed_ms,
                            rb.within_240ms_sla,
                            rec.episode_enqueued,
                        ));
                    } else if let Some(err) = rec.error_message {
                        out.metadata_lines.push(format!("GATE_FAULT {err}"));
                    }
                }
            }
            Err(err) => {
                out.metadata_lines.push(format!("GATE_ERROR {err}"));
            }
        }
    }

    out
}

fn probe_live_gate_connection(gate_agent_sock: Option<&Path>) -> (bool, String) {
    match gate_agent_sock {
        Some(path) => {
            let ok = GateSocketClient::connect_agent(path, Duration::from_millis(500))
                .and_then(|mut client| client.ping_status())
                .is_ok();
            let path_json = json_escape_str(&path.to_string_lossy());
            (ok, path_json)
        }
        None => (false, "null".to_owned()),
    }
}

enum DaemonRuntimeSlot {
    NativeHetero {
        engine: Box<HeterogeneousInferenceEngine>,
        model_id: String,
        model_dir: PathBuf,
    },
    NativeComposable {
        engine: Box<ComposableV3Engine>,
        model_id: String,
        model_dir: PathBuf,
    },
    Unloaded {
        last_model_dir: Option<PathBuf>,
    },
    InjectedPort {
        backend: Arc<dyn InferenceBackendPort>,
        default_model_id: String,
    },
}

fn parse_tool_choice_utf8(raw: &str) -> ToolChoicePolicy {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        ToolChoicePolicy::Auto
    } else if trimmed.eq_ignore_ascii_case("none") {
        ToolChoicePolicy::None
    } else if trimmed.eq_ignore_ascii_case("required") {
        ToolChoicePolicy::Required
    } else if let Some(named) = trimmed.strip_prefix("named:") {
        let fn_name = named.trim();
        if fn_name.is_empty() {
            ToolChoicePolicy::Auto
        } else {
            ToolChoicePolicy::Named(fn_name.to_owned())
        }
    } else {
        ToolChoicePolicy::Named(trimmed.to_owned())
    }
}

fn release_runtime_slot_gpu(slot: &mut DaemonRuntimeSlot) {
    match slot {
        DaemonRuntimeSlot::NativeHetero { engine, .. } => {
            let _ = engine.release_gpu_resources();
        }
        DaemonRuntimeSlot::NativeComposable { engine, .. } => {
            let _ = engine.release_gpu_resources();
        }
        DaemonRuntimeSlot::Unloaded { .. } | DaemonRuntimeSlot::InjectedPort { .. } => {}
    }
}

fn load_native_runtime_slot_with_kv(
    model_dir: &Path,
    prefer_sim: bool,
    max_seq_len: usize,
    vram_headroom_pct: f64,
    lm_head_lora_path: Option<&Path>,
    kv_quant_mode: KvQuantMode,
) -> Result<DaemonRuntimeSlot, String> {
    let hot_path = resolve_model_file(model_dir, DEFAULT_HOT_FILENAME, LEGACY_HOT_FILENAME);
    let mut f = File::open(&hot_path)
        .map_err(|e| format!("failed to open '{}': {e}", hot_path.display()))?;
    let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
    f.read_exact(&mut hdr_buf)
        .map_err(|e| format!("failed to read DHHOT002 header '{}': {e}", hot_path.display()))?;
    let hdr = HotWeightsHeader::from_le_bytes(&hdr_buf);
    if hdr.magic != SAEBYEOK_HOT_MAGIC {
        return Err(format!("invalid DHHOT002 magic in '{}'", hot_path.display()));
    }
    if !hdr.verify_crc32c() {
        return Err(format!(
            "corrupted DHHOT002 header CRC32C in '{}'",
            hot_path.display()
        ));
    }
    let dir_id = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("saebyeok-native")
        .to_owned();

    match hdr.abi_version {
        SAEBYEOK_HOT_ABI_VERSION => {
            let mut eng = HeterogeneousInferenceEngine::load_with_headroom(
                model_dir,
                prefer_sim,
                max_seq_len,
                vram_headroom_pct,
            )?;
            if eng.kv_quant_mode() != kv_quant_mode {
                let _ = eng.set_kv_quant_mode(kv_quant_mode);
            }
            if let Some(lora_path) = lm_head_lora_path {
                eng.load_lm_head_lora(lora_path)?;
            }
            Ok(DaemonRuntimeSlot::NativeHetero {
                engine: Box::new(eng),
                model_id: dir_id,
                model_dir: model_dir.to_path_buf(),
            })
        }
        SAEBYEOK_HOT_ABI_VERSION_V3 => {
            let has_arch_sidecar = model_dir.join(MODEL_ARCH_SIDECAR_FILENAME).is_file();
            let slab_path =
                resolve_model_file(model_dir, DEFAULT_SLAB_FILENAME, LEGACY_SLAB_FILENAME);
            let is_large_moe_v3 = hdr.experts_per_layer > 0
                && slab_path.is_file()
                && (hdr.hidden_dim >= 1024 || !has_arch_sidecar);
            if is_large_moe_v3 {
                let mut eng = HeterogeneousInferenceEngine::load_with_headroom(
                    model_dir,
                    prefer_sim,
                    max_seq_len,
                    vram_headroom_pct,
                )?;
                if eng.kv_quant_mode() != kv_quant_mode {
                    let _ = eng.set_kv_quant_mode(kv_quant_mode);
                }
                if let Some(lora_path) = lm_head_lora_path {
                    eng.load_lm_head_lora(lora_path)?;
                }
                Ok(DaemonRuntimeSlot::NativeHetero {
                    engine: Box::new(eng),
                    model_id: dir_id,
                    model_dir: model_dir.to_path_buf(),
                })
            } else {
                let mut eng = ComposableV3Engine::load_with_headroom_and_kv_quant(
                    model_dir,
                    prefer_sim,
                    max_seq_len,
                    vram_headroom_pct,
                    kv_quant_mode,
                )?;
                if let Some(lora_path) = lm_head_lora_path {
                    eng.load_lm_head_lora(lora_path)?;
                }
                Ok(DaemonRuntimeSlot::NativeComposable {
                    engine: Box::new(eng),
                    model_id: dir_id,
                    model_dir: model_dir.to_path_buf(),
                })
            }
        }
        other => Err(format!(
            "unsupported DHHOT002 abi_version {other} in '{}'",
            hot_path.display()
        )),
    }
}

#[allow(dead_code)]
fn load_native_runtime_slot(
    model_dir: &Path,
    prefer_sim: bool,
    max_seq_len: usize,
    vram_headroom_pct: f64,
    lm_head_lora_path: Option<&Path>,
) -> Result<DaemonRuntimeSlot, String> {
    load_native_runtime_slot_with_kv(
        model_dir,
        prefer_sim,
        max_seq_len,
        vram_headroom_pct,
        lm_head_lora_path,
        KvQuantMode::RhtInt8,
    )
}

fn build_sleep_coordinator_for_slot(
    slot: &DaemonRuntimeSlot,
    fallback_dir: &Path,
) -> Result<ClosedLoopSleepCoordinator, String> {
    match slot {
        DaemonRuntimeSlot::NativeHetero { engine, model_dir, .. } => {
            let (sleep_rank, sleep_max_slots) = match engine.sleep_generation() {
                Some(g) => (g.header().rank, g.header().max_slots),
                None => (
                    DEFAULT_SLEEP_MICRO_RANK
                        .min(engine.header().hidden_dim)
                        .max(1),
                    MAX_SLEEP_MICRO_EXPERTS,
                ),
            };
            ClosedLoopSleepCoordinator::new(
                model_dir,
                u32::from(engine.header().num_layers),
                engine.header().hidden_dim,
                sleep_rank,
                sleep_max_slots,
            )
        }
        DaemonRuntimeSlot::NativeComposable { engine, model_dir, .. } => {
            let h = engine.header().hidden_dim.max(1);
            let rank = DEFAULT_SLEEP_MICRO_RANK.min(h).max(1);
            ClosedLoopSleepCoordinator::new(
                model_dir,
                u32::from(engine.header().num_layers).max(1),
                h,
                rank,
                MAX_SLEEP_MICRO_EXPERTS,
            )
        }
        DaemonRuntimeSlot::Unloaded { .. } | DaemonRuntimeSlot::InjectedPort { .. } => {
            ClosedLoopSleepCoordinator::new(fallback_dir, 40, 16, 4, 4)
        }
    }
}

/// Non-destructive preflight validation of a target native model directory BEFORE touching or
/// unloading the currently active runtime slot.
///
/// Validates directory existence, `tokenizer.json`, `model.saebyeok-hot` (`DHHOT002` header CRC32C,
/// topology, and non-overlapping tensor descriptor table), tokenizer-vocabulary intersection,
/// `model.saebyeok-slab` (`DHSLAB02` header CRC32C & topology match) / `model_arch.json` sidecar,
/// optional `model.saebyeok-vis` (`DHVIS001` header CRC32C), and optional `lm_head_lora_path`.
fn preflight_validate_native_model_dir(
    model_dir: &Path,
    max_seq_len: usize,
    lm_head_lora_path: Option<&Path>,
) -> Result<u64, String> {
    if max_seq_len == 0 {
        return Err("max_seq_len must be >= 1".to_owned());
    }
    if !model_dir.is_dir() {
        return Err(format!(
            "target model directory '{}' does not exist",
            model_dir.display()
        ));
    }
    if let Some(lora_path) = lm_head_lora_path {
        LmHeadLoraAdapter::preflight_validate_path(lora_path)?;
    }

    let tok_path = model_dir.join("tokenizer.json");
    let tok_json = fs::read_to_string(&tok_path)
        .map_err(|e| format!("failed to read '{}': {e}", tok_path.display()))?;
    let tokenizer = TokenizerCodec::from_tokenizer_json(&tok_json)
        .map_err(|e| format!("failed to parse '{}': {e}", tok_path.display()))?;

    let hot_path = resolve_model_file(model_dir, DEFAULT_HOT_FILENAME, LEGACY_HOT_FILENAME);
    let mut hot_file = File::open(&hot_path)
        .map_err(|e| format!("failed to open '{}': {e}", hot_path.display()))?;
    let hot_len = hot_file
        .metadata()
        .map_err(|e| format!("failed to stat '{}': {e}", hot_path.display()))?
        .len();
    let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
    hot_file
        .read_exact(&mut hdr_buf)
        .map_err(|e| format!("failed to read DHHOT002 header '{}': {e}", hot_path.display()))?;
    let preview = HotWeightsHeader::from_le_bytes(&hdr_buf);
    if preview.magic != SAEBYEOK_HOT_MAGIC {
        return Err(format!("invalid DHHOT002 magic in '{}'", hot_path.display()));
    }
    if preview.abi_version != SAEBYEOK_HOT_ABI_VERSION
        && preview.abi_version != SAEBYEOK_HOT_ABI_VERSION_V3
    {
        return Err(format!(
            "unsupported DHHOT002 abi_version {} in '{}'",
            preview.abi_version,
            hot_path.display()
        ));
    }
    if !preview.verify_crc32c() {
        return Err(format!(
            "corrupted DHHOT002 header CRC32C in '{}'",
            hot_path.display()
        ));
    }

    let desc_bytes_len = (preview.tensor_count as usize)
        .checked_mul(HOT_TENSOR_DESCRIPTOR_SIZE)
        .ok_or_else(|| "DHHOT002 tensor descriptor table size overflow".to_owned())?;
    let min_meta_bytes = (HOT_WEIGHTS_HEADER_SIZE as u64)
        .checked_add(desc_bytes_len as u64)
        .ok_or_else(|| "DHHOT002 metadata offset overflow".to_owned())?;
    if hot_len < min_meta_bytes {
        return Err(format!(
            "truncated DHHOT002 file '{}' ({} B < {} B metadata)",
            hot_path.display(),
            hot_len,
            min_meta_bytes
        ));
    }
    let mut desc_bytes = vec![0u8; desc_bytes_len];
    hot_file
        .read_exact(&mut desc_bytes)
        .map_err(|e| format!("failed to read DHHOT002 descriptors '{}': {e}", hot_path.display()))?;
    let (hdr, _) = validate_hot_weights_metadata(hot_len, &hdr_buf, &desc_bytes)
        .map_err(|e| format!("DHHOT002 metadata validation failed in '{}': {e}", hot_path.display()))?;

    let vocab_size = hdr.vocab_size as usize;
    if !(0..vocab_size).any(|id| tokenizer.id_to_token(id as u32).is_some()) {
        return Err("tokenizer has no valid token IDs within model vocab_size".to_owned());
    }

    let slab_path = resolve_model_file(model_dir, DEFAULT_SLAB_FILENAME, LEGACY_SLAB_FILENAME);
    let validate_slab_header = |check_topo: bool| -> Result<(), String> {
        let mut sf = File::open(&slab_path)
            .map_err(|e| format!("failed to open '{}': {e}", slab_path.display()))?;
        let mut sbuf = [0u8; SUPERSLAB_HEADER_SIZE];
        sf.read_exact(&mut sbuf)
            .map_err(|e| format!("failed to read DHSLAB02 header '{}': {e}", slab_path.display()))?;
        let shdr = SuperSlabHeader::from_le_bytes(&sbuf);
        if shdr.magic != SAEBYEOK_SLAB_MAGIC
            || shdr.abi_version != SAEBYEOK_SLAB_ABI_VERSION
            || !shdr.verify_crc32c()
        {
            return Err(format!("invalid DHSLAB02 header in '{}'", slab_path.display()));
        }
        if check_topo
            && (shdr.layer_count != u32::from(hdr.num_layers)
                || shdr.experts_per_layer != u32::from(hdr.experts_per_layer)
                || shdr.hidden_dim != hdr.hidden_dim
                || shdr.intermediate_dim != hdr.intermediate_dim)
        {
            return Err(format!(
                "topology mismatch between model.saebyeok-hot and model.saebyeok-slab in '{}'",
                model_dir.display()
            ));
        }
        Ok(())
    };

    let is_hetero = hdr.abi_version == SAEBYEOK_HOT_ABI_VERSION
        || (hdr.abi_version == SAEBYEOK_HOT_ABI_VERSION_V3
            && hdr.hidden_dim >= 1024
            && hdr.experts_per_layer > 0
            && slab_path.is_file());

    if is_hetero {
        validate_slab_header(true)?;
        let vis_path = resolve_model_file(model_dir, DEFAULT_VIS_FILENAME, LEGACY_VIS_FILENAME);
        if vis_path.is_file() {
            let mut vf = File::open(&vis_path)
                .map_err(|e| format!("failed to open '{}': {e}", vis_path.display()))?;
            let mut vbuf = [0u8; VISION_WEIGHTS_HEADER_SIZE];
            vf.read_exact(&mut vbuf)
                .map_err(|e| format!("failed to read DHVIS001 header '{}': {e}", vis_path.display()))?;
            let vhdr = VisionWeightsHeader::from_le_bytes(&vbuf);
            if vhdr.magic != SAEBYEOK_VIS_MAGIC
                || vhdr.abi_version != SAEBYEOK_VIS_ABI_VERSION
                || !vhdr.verify_crc32c()
                || vhdr.out_hidden_size != hdr.hidden_dim
            {
                return Err(format!("invalid DHVIS001 header in '{}'", vis_path.display()));
            }
        }
    } else {
        let sidecar_path = model_dir.join(MODEL_ARCH_SIDECAR_FILENAME);
        let sidecar_json = fs::read_to_string(&sidecar_path)
            .map_err(|e| format!("failed to read '{}': {e}", sidecar_path.display()))?;
        let sidecar = ModelArchSidecar::from_json(&sidecar_json)?;
        if sidecar.spec.ffn_kind == FfnKind::SparseMoe {
            validate_slab_header(false)?;
        }
    }

    Ok(hot_len)
}

fn commit_swapped_runtime_slot(
    slot: &mut DaemonRuntimeSlot,
    mut new_slot: DaemonRuntimeSlot,
    new_dir_str: &str,
    vram_leases: &VramLeaseTable,
    sleep_coord: &mut ClosedLoopSleepCoordinator,
    fallback_dir: &Path,
) -> String {
    if vram_leases.active_count() > 0 {
        if let DaemonRuntimeSlot::NativeHetero { ref mut engine, .. } = new_slot {
            let _ = engine.sync_elastic_vq_cache_vram_with_leases(vram_leases, 0);
        }
    }
    let new_model_id = match &new_slot {
        DaemonRuntimeSlot::NativeHetero { model_id, .. }
        | DaemonRuntimeSlot::NativeComposable { model_id, .. } => model_id.clone(),
        _ => "saebyeok-native".to_owned(),
    };
    if let Ok(new_coord) = build_sleep_coordinator_for_slot(&new_slot, fallback_dir) {
        *sleep_coord = new_coord;
    }
    *slot = new_slot;
    format!(
        "{{\"status\":\"ok\",\"swapped\":true,\"loaded\":true,\"model\":{},\"model_dir\":{}}}",
        json_escape_str(&new_model_id),
        json_escape_str(new_dir_str),
    )
}

/// Safe 3-stage `HotSwapModel` transition:
/// 1. Non-destructive preflight validation (`preflight_validate_native_model_dir`) preserves the
///    active model untouched on missing/corrupt files or topology mismatches.
/// 2. Make-before-break atomic load when simulator backend is active, no native GPU model is
///    currently resident, or free VRAM comfortably covers the target hot weights.
/// 3. Break-before-make load with automatic rollback to `prev_dir` if replacement load fails
///    mid-flight under tight single-GPU VRAM budgets.
fn perform_atomic_hot_swap(
    slot: &mut DaemonRuntimeSlot,
    raw_model_dir: &str,
    config: &ResidentDaemonConfig,
    headroom_pct: f64,
    vram_leases: &VramLeaseTable,
    sleep_coord: &mut ClosedLoopSleepCoordinator,
    fallback_dir: &Path,
) -> String {
    let new_dir_str = raw_model_dir.trim();
    if new_dir_str.is_empty() {
        return "ERROR: HotSwapModel requires non-empty model_dir in prompt_utf8".to_owned();
    }
    let new_path = PathBuf::from(new_dir_str);

    // Stage 1: Preflight validation without touching the currently loaded runtime slot.
    let est_hot_bytes = match preflight_validate_native_model_dir(
        &new_path,
        config.max_seq_len,
        config.lm_head_lora_path.as_deref(),
    ) {
        Ok(bytes) => bytes,
        Err(e) => {
            return format!(
                "ERROR: HotSwapModel preflight failed (active model preserved): {e}"
            );
        }
    };

    let est_hot_mib = (est_hot_bytes as f64) / (1024.0 * 1024.0);
    let (can_stage_before_drop, has_resident_cuda_model) = match slot {
        DaemonRuntimeSlot::Unloaded { .. } | DaemonRuntimeSlot::InjectedPort { .. } => {
            (true, false)
        }
        DaemonRuntimeSlot::NativeHetero { engine, .. } => {
            if config.prefer_sim || engine.backend_kind() != CortexBackendKind::CudaDriver {
                (true, false)
            } else {
                let (_, free_mib, floor_mib) = engine.query_effective_free_vram_mib();
                let enough_vram = free_mib >= est_hot_mib + floor_mib + 512.0;
                (enough_vram, true)
            }
        }
        DaemonRuntimeSlot::NativeComposable { engine, .. } => {
            if config.prefer_sim || engine.backend_kind() != CortexBackendKind::CudaDriver {
                (true, false)
            } else {
                let free_mib = engine.query_free_vram_mib();
                let enough_vram = free_mib >= est_hot_mib + 1024.0;
                (enough_vram, true)
            }
        }
    };

    // Stage 2: Make-before-break atomic load (old model stays live until new_slot is ready).
    if can_stage_before_drop {
        match load_native_runtime_slot_with_kv(
            &new_path,
            config.prefer_sim,
            config.max_seq_len,
            headroom_pct,
            config.lm_head_lora_path.as_deref(),
            config.kv_quant_mode,
        ) {
            Ok(new_slot) => {
                release_runtime_slot_gpu(slot);
                return commit_swapped_runtime_slot(
                    slot,
                    new_slot,
                    new_dir_str,
                    vram_leases,
                    sleep_coord,
                    fallback_dir,
                );
            }
            Err(first_err) if !has_resident_cuda_model => {
                return format!(
                    "ERROR: HotSwapModel failed (active model preserved): {first_err}"
                );
            }
            Err(_) => {
                // Fall through to Stage 3 break-before-make with automatic rollback.
            }
        }
    }

    // Stage 3: Tight single-GPU VRAM break-before-make with automatic rollback to `prev_dir`.
    execute_break_before_make_with_rollback(
        slot,
        &new_path,
        new_dir_str,
        config,
        headroom_pct,
        vram_leases,
        sleep_coord,
        fallback_dir,
    )
}

fn execute_break_before_make_with_rollback(
    slot: &mut DaemonRuntimeSlot,
    new_path: &Path,
    new_dir_str: &str,
    config: &ResidentDaemonConfig,
    headroom_pct: f64,
    vram_leases: &VramLeaseTable,
    sleep_coord: &mut ClosedLoopSleepCoordinator,
    fallback_dir: &Path,
) -> String {
    let prev_dir = match &*slot {
        DaemonRuntimeSlot::NativeHetero { model_dir, .. }
        | DaemonRuntimeSlot::NativeComposable { model_dir, .. } => Some(model_dir.clone()),
        DaemonRuntimeSlot::Unloaded { last_model_dir } => last_model_dir.clone(),
        DaemonRuntimeSlot::InjectedPort { .. } => None,
    };
    release_runtime_slot_gpu(slot);
    *slot = DaemonRuntimeSlot::Unloaded {
        last_model_dir: prev_dir.clone(),
    };

    match load_native_runtime_slot_with_kv(
        new_path,
        config.prefer_sim,
        config.max_seq_len,
        headroom_pct,
        config.lm_head_lora_path.as_deref(),
        config.kv_quant_mode,
    ) {
        Ok(new_slot) => commit_swapped_runtime_slot(
            slot,
            new_slot,
            new_dir_str,
            vram_leases,
            sleep_coord,
            fallback_dir,
        ),
        Err(load_err) => {
            if let Some(ref rollback_dir) = prev_dir {
                if let Ok(mut restored_slot) = load_native_runtime_slot_with_kv(
                    rollback_dir,
                    config.prefer_sim,
                    config.max_seq_len,
                    headroom_pct,
                    config.lm_head_lora_path.as_deref(),
                    config.kv_quant_mode,
                ) {
                    if vram_leases.active_count() > 0 {
                        if let DaemonRuntimeSlot::NativeHetero { ref mut engine, .. } =
                            restored_slot
                        {
                            let _ =
                                engine.sync_elastic_vq_cache_vram_with_leases(vram_leases, 0);
                        }
                    }
                    if let Ok(restored_coord) =
                        build_sleep_coordinator_for_slot(&restored_slot, fallback_dir)
                    {
                        *sleep_coord = restored_coord;
                    }
                    *slot = restored_slot;
                    return format!(
                        "ERROR: HotSwapModel failed: {load_err} (rolled back to previous model; state=rolled_back_to_previous)"
                    );
                }
            }
            format!("ERROR: HotSwapModel failed: {load_err} (state=unloaded_after_swap_error)")
        }
    }
}

struct TurnPostProcessResult {
    metadata_lines: Vec<String>,
    first_action_label: Option<String>,
}

/// Canonical single-path post-turn Gate action execution and untainted non-faulting sleep anchor
/// recording shared across streaming `DHFR`, non-streaming `DHFR`, legacy `DHPR`, and multimodal turns.
#[allow(clippy::too_many_arguments)]
fn finalize_turn_gate_and_sleep_anchors(
    slot: &DaemonRuntimeSlot,
    gate_agent_sock: Option<&Path>,
    sleep_coord: &mut ClosedLoopSleepCoordinator,
    gate_actions_dispatched: &mut u64,
    gate_rollbacks_triggered: &mut u64,
    gate_challenges_issued: &mut u64,
    request_id: u64,
    tainted: bool,
    prompt_utf8: &str,
    validated_tools: &[String],
) -> TurnPostProcessResult {
    let mut turn_faulted = false;
    let mut metadata_lines = Vec::new();
    let mut first_action_label = None;

    if let Some(gate_sock) = gate_agent_sock {
        let hidden_opt = match slot {
            DaemonRuntimeSlot::NativeHetero { engine, .. } => Some(engine.last_final_post_norm()),
            DaemonRuntimeSlot::NativeComposable { engine, .. } => Some(engine.last_hidden_single()),
            _ => None,
        };
        let gate_exec = execute_turn_actions_over_gate_with_hidden(
            gate_sock,
            sleep_coord,
            hidden_opt,
            request_id,
            tainted,
            prompt_utf8,
            validated_tools,
        );
        *gate_actions_dispatched += gate_exec.dispatched;
        *gate_rollbacks_triggered += gate_exec.rollbacks;
        *gate_challenges_issued += gate_exec.challenges;
        turn_faulted = gate_exec.any_faulted;
        first_action_label = gate_exec.first_action_label;
        metadata_lines = gate_exec.metadata_lines;
    }

    // Record real non-faulting untainted hidden anchors (native only;
    // remote OpenAI backends skip anchor recording without fake zeros).
    if !tainted && !turn_faulted {
        if let DaemonRuntimeSlot::NativeHetero { engine, .. } = slot {
            let (trace, count, h_dim) = engine.turn_final_post_norms();
            for idx in 0..count {
                let off = idx * h_dim;
                sleep_coord.record_anchor_hidden(&trace[off..off + h_dim]);
            }
        }
    }

    TurnPostProcessResult {
        metadata_lines,
        first_action_label,
    }
}

struct UnifiedTurnOutcome {
    prompt_tokens: u32,
    completion_tokens: u32,
    reflection_turns: u8,
    finish_reason: BackendFinishReason,
    response_text: String,
    validated_tools: Vec<String>,
    structured_tool_calls: Vec<BackendToolCall>,
    timings: Option<TurnTimingsReport>,
    kv_free_pct: f32,
}

fn ensure_slot_loaded(
    slot: &mut DaemonRuntimeSlot,
    config: &ResidentDaemonConfig,
    headroom_pct: f64,
) -> Result<(), String> {
    let reload_dir = match slot {
        DaemonRuntimeSlot::Unloaded { last_model_dir } => last_model_dir.clone(),
        _ => return Ok(()),
    };
    let Some(dir) = reload_dir else {
        return Err("no model loaded (send HotSwapModel control op first)".to_owned());
    };
    *slot = load_native_runtime_slot_with_kv(
        &dir,
        config.prefer_sim,
        config.max_seq_len,
        headroom_pct,
        config.lm_head_lora_path.as_deref(),
        config.kv_quant_mode,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_unified_turn(
    slot: &mut DaemonRuntimeSlot,
    config: &ResidentDaemonConfig,
    headroom_pct: f64,
    system: Option<&str>,
    prompt_utf8: &str,
    images: &[RgbImage],
    max_new_tokens: usize,
    temperature: f32,
    top_p: f32,
    stop_sequences: &[String],
    tools_json: &str,
    tool_choice_utf8: &str,
    seed: Option<u64>,
    enable_thinking: bool,
    tainted: bool,
    hooks: TurnExecutionHooks<'_>,
    mut on_delta: Option<&mut dyn FnMut(Option<u32>, &str, u32, u32) -> bool>,
) -> Result<UnifiedTurnOutcome, String> {
    ensure_slot_loaded(slot, config, headroom_pct)?;
    let tools_defs = parse_tools_json_defs(tools_json);
    let tool_choice = parse_tool_choice_utf8(tool_choice_utf8);
    let sys_with_tools = build_tools_system_prompt(system.map(str::to_owned), &tools_defs, &tool_choice);

    match slot {
        DaemonRuntimeSlot::NativeHetero { engine, .. } => {
            let opts = PromptTurnOptions {
                top_p,
                stop_sequences,
                seed,
                enable_thinking,
            };
            let has_delta_cb = on_delta.is_some();
            let mut adapter = |tok_id: u32, delta: &str, p_toks: usize, g_toks: usize| -> bool {
                if let Some(cb) = on_delta.as_mut() {
                    cb(Some(tok_id), delta, p_toks as u32, g_toks as u32)
                } else {
                    true
                }
            };
            let cb_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> =
                if has_delta_cb {
                    Some(&mut adapter)
                } else {
                    None
                };
            // On-device final prefill LmHead (`capture_first_token_logits = false`, `0 B` logits DtoH)
            // + `< 50 ms` prefill/vision/decode cancellation & watchdog progress reporting!
            let rep = engine.run_prompt_turn_multimodal_with_hooks(
                sys_with_tools.as_deref(),
                prompt_utf8,
                images,
                max_new_tokens,
                temperature,
                tainted,
                &opts,
                false,
                hooks,
                cb_opt,
            )?;
            let (reasoning_part, visible_part) = split_thinking_and_content(&rep.response_text);
            let (cleaned_visible, structured_tool_calls) = parse_structured_tool_calls_with_policy(
                &visible_part,
                &tools_defs,
                &tool_choice,
            );
            let response_text = if structured_tool_calls.is_empty() {
                rep.response_text
            } else if reasoning_part.is_empty() {
                cleaned_visible
            } else {
                format!("<think>{reasoning_part}</think>{cleaned_visible}")
            };
            let has_legacy_validated = matches!(tool_choice, ToolChoicePolicy::Auto)
                && tools_defs.is_empty()
                && !rep.validated_tool_calls.is_empty();
            let finish_reason = if rep.cancelled {
                BackendFinishReason::Cancelled
            } else if !structured_tool_calls.is_empty() || has_legacy_validated {
                BackendFinishReason::ToolCalls
            } else if rep.finish_by_stop || rep.generated_tokens < max_new_tokens {
                BackendFinishReason::Stop
            } else {
                BackendFinishReason::Length
            };
            Ok(UnifiedTurnOutcome {
                prompt_tokens: (rep.prompt_tokens + rep.vision_tokens_injected) as u32,
                completion_tokens: rep.generated_tokens as u32,
                reflection_turns: rep.reflection_turns,
                finish_reason,
                response_text,
                validated_tools: rep.validated_tool_calls,
                structured_tool_calls,
                timings: Some(engine.last_turn_timings()),
                kv_free_pct: engine.last_kv_free_pct(),
            })
        }
        DaemonRuntimeSlot::NativeComposable { engine, .. } => {
            let opts = PromptTurnOptions {
                top_p,
                stop_sequences,
                seed,
                enable_thinking,
            };
            let has_delta_cb = on_delta.is_some();
            let mut adapter = |tok_id: u32, delta: &str, p_toks: usize, g_toks: usize| -> bool {
                if let Some(cb) = on_delta.as_mut() {
                    cb(Some(tok_id), delta, p_toks as u32, g_toks as u32)
                } else {
                    true
                }
            };
            let cb_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> =
                if has_delta_cb {
                    Some(&mut adapter)
                } else {
                    None
                };
            let rep = engine.run_prompt_turn_multimodal_unified_with_hooks(
                sys_with_tools.as_deref(),
                prompt_utf8,
                images,
                max_new_tokens,
                temperature,
                tainted,
                &opts,
                hooks,
                cb_opt,
            )?;
            let (reasoning_part, visible_part) = split_thinking_and_content(&rep.response_text);
            let (cleaned_visible, structured_tool_calls) = parse_structured_tool_calls_with_policy(
                &visible_part,
                &tools_defs,
                &tool_choice,
            );
            let response_text = if structured_tool_calls.is_empty() {
                rep.response_text
            } else if reasoning_part.is_empty() {
                cleaned_visible
            } else {
                format!("<think>{reasoning_part}</think>{cleaned_visible}")
            };
            let has_legacy_validated = matches!(tool_choice, ToolChoicePolicy::Auto)
                && tools_defs.is_empty()
                && !rep.validated_tool_calls.is_empty();
            let finish_reason = if rep.cancelled {
                BackendFinishReason::Cancelled
            } else if !structured_tool_calls.is_empty() || has_legacy_validated {
                BackendFinishReason::ToolCalls
            } else if rep.finish_by_stop || rep.generated_tokens < max_new_tokens {
                BackendFinishReason::Stop
            } else {
                BackendFinishReason::Length
            };
            Ok(UnifiedTurnOutcome {
                prompt_tokens: rep.prompt_tokens as u32,
                completion_tokens: rep.generated_tokens as u32,
                reflection_turns: rep.reflection_turns_used,
                finish_reason,
                response_text,
                validated_tools: rep.validated_tool_calls,
                structured_tool_calls,
                timings: Some(rep.timings),
                kv_free_pct: rep.kv_free_pct,
            })
        }
        DaemonRuntimeSlot::InjectedPort {
            backend,
            default_model_id,
        } => {
            if hooks.poll_cancelled_and_progress() {
                return Ok(UnifiedTurnOutcome {
                    prompt_tokens: 0,
                    completion_tokens: 0,
                    reflection_turns: 0,
                    finish_reason: BackendFinishReason::Cancelled,
                    response_text: String::new(),
                    validated_tools: Vec::new(),
                    structured_tool_calls: Vec::new(),
                    timings: None,
                    kv_free_pct: 100.0,
                });
            }
            let mut messages = Vec::new();
            if let Some(sys) = system {
                if !sys.is_empty() {
                    messages.push(BackendChatMessage::new(BackendChatRole::System, sys));
                }
            }
            let mut user_msg = BackendChatMessage::new(BackendChatRole::User, prompt_utf8);
            if !images.is_empty() {
                user_msg.images = images.to_vec();
            }
            messages.push(user_msg);
            let req = BackendInferRequest {
                model_id: default_model_id.clone(),
                messages,
                max_tokens: (max_new_tokens as u32).max(1),
                temperature,
                top_p,
                stop_sequences: stop_sequences.to_vec(),
                tools: tools_defs,
                tool_choice,
                seed,
                enable_thinking,
            };
            let rep = if let Some(cb) = on_delta.as_mut() {
                let mut stream_cb = |chunk: &saebyeok_core::StreamTokenChunk| -> bool {
                    if hooks.poll_cancelled_and_progress() {
                        return false;
                    }
                    if !chunk.text_delta.is_empty() {
                        let keep = cb(
                            chunk.token_id,
                            &chunk.text_delta,
                            chunk.prompt_tokens,
                            chunk.completion_tokens,
                        );
                        if !keep {
                            return false;
                        }
                    }
                    true
                };
                backend
                    .infer_stream(&req, &mut stream_cb)
                    .map_err(|e| e.to_string())?
            } else {
                backend.infer(&req).map_err(|e| e.to_string())?
            };
            let (validated_tools, _) = validate_tool_calls_in_text(&rep.content, tainted);
            let mut structured = rep.tool_calls;
            let content = if structured.is_empty() {
                let (cleaned, parsed) = parse_structured_tool_calls(&rep.content);
                if !parsed.is_empty() {
                    structured = parsed;
                    cleaned
                } else {
                    rep.content
                }
            } else {
                rep.content
            };
            Ok(UnifiedTurnOutcome {
                prompt_tokens: rep.prompt_tokens,
                completion_tokens: rep.completion_tokens,
                reflection_turns: 0,
                finish_reason: rep.finish_reason,
                response_text: content,
                validated_tools,
                structured_tool_calls: structured,
                timings: None,
                kv_free_pct: 100.0,
            })
        }
        DaemonRuntimeSlot::Unloaded { .. } => {
            Err("model is unloaded and no model_dir is configured".to_owned())
        }
    }
}

/// Run the unified resident `saebyeokd` service loop, loading model weights ONCE and servicing
/// cross-process `MAP_SHARED` `SharedIpcRing` requests (legacy `<= 4 KiB` + framed `<= 4 MiB` +
/// true per-token `DHST` streaming), `10 ms` PSI/endocrine ticks, `500 ms` periodic background
/// `PSI`/VRAM/idle reclamation, 2-Stage GPU power FSM, live model hot-swap/unload, and `L3`
/// `1.58-bit` sensory sentinel until `daemon-stop` (or `max_requests`).
pub fn run_resident_daemon(
    config: &ResidentDaemonConfig,
) -> Result<ResidentDaemonSummary, String> {
    if let Some(parent) = config.ipc_ring_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create IPC ring directory '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }

    let headroom_pct = clamp_headroom_pct(config.vram_headroom_pct);
    // Extend systemd startup timeout before loading multi-GB checkpoints.
    let _ = sd_notify_state("EXTEND_TIMEOUT_USEC=240000000");

    let mut slot = if let Some(ref injected) = config.injected_backend {
        DaemonRuntimeSlot::InjectedPort {
            backend: Arc::clone(&injected.backend),
            default_model_id: injected.default_model_id.clone(),
        }
    } else {
        load_native_runtime_slot_with_kv(
            &config.model_dir,
            config.prefer_sim,
            config.max_seq_len,
            headroom_pct,
            config.lm_head_lora_path.as_deref(),
            config.kv_quant_mode,
        )?
    };

    let mut ipc_ring = SharedIpcRing::create_daemon(&config.ipc_ring_path, config.num_slots)
        .map_err(|e| format!("failed to initialize SharedIpcRing: {e}"))?;
    let sensory_shm = match &config.sensory_ring_path {
        Some(p) => {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| {
                        format!(
                            "failed to create sensory ring directory '{}': {e}",
                            parent.display()
                        )
                    })?;
                }
            }
            Some(SharedSensoryRing::create_or_open(
                p,
                DEFAULT_SENSORY_FRAME_CAPACITY,
            )?)
        }
        None => None,
    };
    let multi_sensory_path = config
        .multi_sensory_ring_path
        .clone()
        .unwrap_or_else(|| derive_multi_sensory_ring_path(&config.ipc_ring_path));
    let multi_sensory_shm = MultiSlotSensoryRing::create_or_open_default(&multi_sensory_path).ok();

    let _ = sd_notify_state("READY=1");

    // Progress-gated `sd_notify("WATCHDOG=1")` supervisor (`4 s` cadence, `60 s` long-op zero-progress
    // stall ceiling; replaces unconditional `wd_in_long_op` exemption).
    let watchdog = ProgressWatchdog::spawn_default();
    let wd_state: Arc<ProgressWatchdogState> = Arc::clone(watchdog.state());

    let fallback_dir = if config.model_dir.as_os_str().is_empty() {
        config
            .ipc_ring_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    } else {
        config.model_dir.clone()
    };
    let mut sleep_coord = build_sleep_coordinator_for_slot(&slot, &fallback_dir)?;
    let mut sentinel = SensorySentinel::new(config.l3_bytes);
    let mut queues = LyapunovDeficitQueues::default();
    let reclaim_policy = BackgroundReclaimPolicy {
        idle_reclaim_after_secs: config.idle_reclaim_secs as f64,
        ..BackgroundReclaimPolicy::default()
    };

    let mut ipc_frame_state = BoundedIpcFrameState::default_bounded();
    let mut vram_leases = VramLeaseTable::new();

    let mut last_sensory_seq = 0u64;
    let mut requests_served = 0u64;
    let mut gate_actions_dispatched = 0u64;
    let mut gate_rollbacks_triggered = 0u64;
    let mut gate_challenges_issued = 0u64;
    let mut reclaim_events = 0u64;
    let mut already_idle_reclaimed = false;
    let mut sensory_killed = false;
    let mut prev_psi = read_live_linux_psi();
    let start_time = Instant::now();
    let mut last_activity = Instant::now();
    let mut last_tick = Instant::now();
    let mut last_reclaim_check = Instant::now();
    let mut stop_requested = false;

    while !stop_requested {
        let now = Instant::now();
        let uptime_ms = now.duration_since(start_time).as_millis() as u64;
        ipc_ring.update_daemon_heartbeat(uptime_ms);
        wd_state.record_loop_beat();

        // 1. 10 ms PSI + 4-Queue Lyapunov endocrine tick + 2-Stage GPU Sleep Power FSM
        if now.duration_since(last_tick) >= Duration::from_millis(10) {
            let dt_us = now.duration_since(last_tick).as_micros().max(1) as u64;
            last_tick = now;

            let cpu_psi_pct = if let Some((cur_cpu, cur_mem)) = read_live_linux_psi() {
                let pct = if let Some((prev_cpu, _)) = prev_psi {
                    let delta = cur_cpu.some_total_us.saturating_sub(prev_cpu.some_total_us) as f64;
                    ((delta / (dt_us as f64)) * 100.0).clamp(0.0, 100.0)
                } else {
                    cur_cpu.some_avg10
                };
                prev_psi = Some((cur_cpu, cur_mem));
                pct
            } else {
                0.0
            };

            let action = endocrine_controller_step(
                1.0,
                queues.q_vram,
                queues.q_bus,
                queues.q_dram,
                queues.q_tbw,
                cpu_psi_pct,
                0.72,
                16.0,
                false,
            );
            queues.update_tick(&action, 0.85, 1.40, 1.60, 0.25, 0.08);
            let tau_ret = action.tau_ret.clamp(0.05, 0.95);

            let idle_sec = now.duration_since(last_activity).as_secs_f64();
            if idle_sec >= 0.05 {
                if let DaemonRuntimeSlot::NativeHetero { ref mut engine, .. } = slot {
                    let _ = engine.evaluate_idle_power_fsm(
                        idle_sec,
                        config.scanout_active,
                        config.idle_deepsleep_sec,
                    );
                    if action.sleep_flush_ok == 1 && sleep_coord.queued_episodes() > 0 {
                        let _ = sleep_coord.consolidate_queued_episodes(
                            engine,
                            Some(&action),
                            false,
                            None,
                        );
                    }
                }
            }
            let _ = ipc_ring.reap_stuck_slots(now.duration_since(start_time).as_nanos() as u64);

            // Poll volatile SharedSensoryRing & DHSENS02 MultiSlotSensoryRing kill-switches
            if let Some(ref ms_ring) = multi_sensory_shm {
                if ms_ring.is_kill_switch_engaged() && !sentinel.is_killed() {
                    sentinel.engage_kill_switch();
                    sensory_killed = true;
                    if let DaemonRuntimeSlot::NativeHetero { ref mut engine, .. } = slot {
                        engine.engage_sensory_kill_switch();
                    }
                    if let Some(ref sring) = sensory_shm {
                        sring.engage_kill_switch();
                    }
                    ipc_ring.set_sensory_killed(true);
                }
            }
            if let Some(ref sring) = sensory_shm {
                if sring.is_killed() && !sentinel.is_killed() {
                    sentinel.engage_kill_switch();
                    sensory_killed = true;
                    if let DaemonRuntimeSlot::NativeHetero { ref mut engine, .. } = slot {
                        engine.engage_sensory_kill_switch();
                    }
                    if let Some(ref ms_ring) = multi_sensory_shm {
                        ms_ring.engage_kill_switch();
                    }
                    ipc_ring.set_sensory_killed(true);
                } else if let Ok(Some((seq, frame))) = sring.read_latest_frame(last_sensory_seq) {
                    last_sensory_seq = seq;
                    if let DaemonRuntimeSlot::NativeHetero { ref mut engine, .. } = slot {
                        let num_layers = engine.header().num_layers as usize;
                        let decision = sentinel.evaluate_frame(
                            &frame.data,
                            frame.width,
                            frame.height,
                            tau_ret,
                            None,
                            engine.lookahead_policy(),
                            num_layers,
                        );
                        if let SentinelDecision::WakeSurprise { .. } = decision {
                            last_activity = Instant::now();
                            already_idle_reclaimed = false;
                            let _ = engine.wake_p0_if_needed();
                            if engine.has_vision_encoder() {
                                let _ = engine.run_multimodal_prompt_turn(
                                    None,
                                    "Describe the salient visual change.",
                                    Some(&frame),
                                    8,
                                    0.0,
                                    true,
                                );
                            }
                        }
                    }
                }
            }
        }

        // 2. Clause 13: Periodic 500 ms background PSI / MemAvailable / VRAM / Idle reclamation
        //    + stale IPC frame state TTL eviction + expired/dead-holder VRAM lease reaping.
        if now.duration_since(last_reclaim_check) >= Duration::from_millis(500) {
            last_reclaim_check = now;
            let _ = ipc_frame_state.evict_expired(now);
            let reaped_lease_chunks =
                vram_leases.reap_expired_and_dead(uptime_ms, is_linux_pid_alive_with_ticks);
            if reaped_lease_chunks > 0 {
                if let DaemonRuntimeSlot::NativeHetero { ref mut engine, .. } = slot {
                    let _ = engine.sync_elastic_vq_cache_vram_with_leases(&vram_leases, 0);
                }
            }
            let idle_secs = now.duration_since(last_activity).as_secs_f64();
            let active_leases = vram_leases.active_count();
            match slot {
                DaemonRuntimeSlot::NativeHetero { ref mut engine, .. } => {
                    if !already_idle_reclaimed || active_leases > 0 {
                        let dec = engine.evaluate_resident_background_reclaim(
                            &reclaim_policy,
                            idle_secs,
                            active_leases,
                        );
                        if dec.release_vram_chunks
                            || dec.madvise_slab_dontneed
                            || dec.ple_target_mib.is_some()
                        {
                            if let Ok(rep) = engine.apply_background_reclaim(&dec) {
                                if rep.triggered {
                                    reclaim_events = reclaim_events.saturating_add(1);
                                    if rep.reason == "idle_ram_pressure_slab_reclaim"
                                        || rep.reason == "idle_background_reclaim"
                                    {
                                        already_idle_reclaimed = true;
                                    }
                                }
                            }
                        }
                    }
                }
                DaemonRuntimeSlot::NativeComposable { ref mut engine, .. } => {
                    if !already_idle_reclaimed || active_leases > 0 {
                        if let Ok(rep) = engine.evaluate_resident_background_reclaim(
                            &reclaim_policy,
                            idle_secs,
                            active_leases,
                        ) {
                            if rep.triggered {
                                reclaim_events = reclaim_events.saturating_add(1);
                                if rep.reason == "idle_ram_pressure_slab_reclaim"
                                    || rep.reason == "idle_background_reclaim"
                                {
                                    already_idle_reclaimed = true;
                                }
                            }
                        }
                    }
                }
                DaemonRuntimeSlot::Unloaded { .. } | DaemonRuntimeSlot::InjectedPort { .. } => {}
            }
        }

        // 3. Service incoming MAP_SHARED IPC request (`DHPR`, `DHCT`, or framed `DHFR`)
        match ipc_ring.daemon_try_consume_next() {
            Ok(Some(msg)) => {
                let _long_op_guard = wd_state.enter_long_op();
                let magic = peek_ipc_magic(&msg.payload).ok();
                // Do not reset idle activity timer on passive ReclaimMemoryNow / Ping / UnloadModel.
                let resets_idle = match magic {
                    Some(m) if m == IPC_PROMPT_MAGIC || m == IPC_FRAME_MAGIC => true,
                    Some(m) if m == IPC_CONTROL_MAGIC => {
                        IpcControlPacket::decode_from(&msg.payload).is_ok_and(|c| {
                            matches!(
                                c.op,
                                IpcControlOp::MultimodalInfer | IpcControlOp::HotSwapModel
                            )
                        })
                    }
                    _ => false,
                };
                if resets_idle {
                    last_activity = Instant::now();
                    already_idle_reclaimed = false;
                }

                // ---- Branch A: Framed Large IPC (`DHFR`, <= 4 MiB) & Streaming (`DHST`) ----
                if magic == Some(IPC_FRAME_MAGIC) {
                    let key_cid = msg.client_id;
                    let mut published_already = false;
                    let resp_wire: Vec<u8> = match IpcFramePacket::decode_from(&msg.payload) {
                        Ok(frame) => match frame.header.kind {
                            IpcFrameKind::Control if frame.payload == b"NEXT" => {
                                let k = (key_cid, frame.header.msg_id);
                                if let Some(next_wire) =
                                    ipc_frame_state.pop_pending_response(k, Instant::now())
                                {
                                    next_wire
                                } else {
                                    encode_response_packet(&IpcResponsePacket {
                                        request_id: frame.header.msg_id,
                                        tokens_generated: 0,
                                        reflection_turns: 0,
                                        tainted: false,
                                        text_utf8: "ERROR: unknown or expired framed response msg_id"
                                            .to_owned(),
                                        tool_call_cmd: None,
                                    })?
                                }
                            }
                            IpcFrameKind::Prompt => {
                                let k = (key_cid, frame.header.msg_id);
                                match ipc_frame_state.push_prompt_frame(k, &frame, Instant::now()) {
                                    Ok(None) => encode_response_packet(&IpcResponsePacket {
                                        request_id: frame.header.msg_id,
                                        tokens_generated: 0,
                                        reflection_turns: 0,
                                        tainted: false,
                                        text_utf8: "FRAME_ACK".to_owned(),
                                        tool_call_cmd: None,
                                    })?,
                                    Ok(Some(raw)) => {
                                        match IpcLargePromptPayload::decode_bytes(&raw) {
                                            Ok(large) => {
                                                let temp = f32::from(large.temperature_milli) / 1000.0;
                                                let top_p = f32::from(large.top_p_milli) / 1000.0;
                                                let sys_opt = if large.system_utf8.is_empty() {
                                                    None
                                                } else {
                                                    Some(large.system_utf8.as_str())
                                                };
                                                let is_sensory_killed_now = sensory_killed
                                                    || sentinel.is_killed()
                                                    || multi_sensory_shm
                                                        .as_ref()
                                                        .is_some_and(MultiSlotSensoryRing::is_kill_switch_engaged)
                                                    || matches!(
                                                        &slot,
                                                        DaemonRuntimeSlot::NativeHetero { engine, .. }
                                                            if engine.sensory_ring().is_killed()
                                                    );
                                                let sensory_imgs_res: Result<Vec<RgbImage>, String> =
                                                    if large.sensory_slots.is_empty() {
                                                        Ok(Vec::new())
                                                    } else if is_sensory_killed_now {
                                                        Err("sensory kill-switch is engaged".to_owned())
                                                    } else if let Some(ref ms_ring) = multi_sensory_shm {
                                                        ms_ring
                                                            .read_rgb_images_for_slots(&large.sensory_slots)
                                                            .map_err(|e| format!("DHSENS02 read failed: {e}"))
                                                    } else {
                                                        Err("DHSENS02 multi-slot sensory ring unavailable".to_owned())
                                                    };

                                                if large.stream {
                                                    // True per-token DHST streaming over paired slot with `< 50 ms`
                                                    // SLOT_OFF_CANCEL_EPOCH & dead-PID abort!
                                                    let mut stream_ep = msg.epoch;
                                                    let mut chunk_seq = 0u32;
                                                    let mut client_cancelled = false;
                                                    let req_id = large.request_id;
                                                    let slot_idx_cur = msg.slot_idx;
                                                    let req_epoch_cur = msg.epoch;
                                                    let client_pid_cur = msg.client_pid;
                                                    let pid_ticks_cur = msg.pid_start_ticks;
                                                    let last_pid_probe = std::cell::Cell::new(Instant::now());
                                                    let ring_ref: &SharedIpcRing = &ipc_ring;
                                                    let wd_ref: &ProgressWatchdogState = &wd_state;

                                                    let is_cancelled_fn = || -> bool {
                                                        if ring_ref
                                                            .is_slot_cancelled(slot_idx_cur, req_epoch_cur)
                                                            .unwrap_or(false)
                                                        {
                                                            return true;
                                                        }
                                                        if client_pid_cur != 0
                                                            && last_pid_probe.get().elapsed() >= Duration::from_millis(10)
                                                        {
                                                            last_pid_probe.set(Instant::now());
                                                            if !is_linux_pid_alive_with_ticks(client_pid_cur, pid_ticks_cur) {
                                                                return true;
                                                            }
                                                        }
                                                        false
                                                    };
                                                    let on_progress_fn = || {
                                                        let _ = wd_ref.record_progress();
                                                    };
                                                    let hooks = TurnExecutionHooks {
                                                        is_cancelled: Some(&is_cancelled_fn),
                                                        on_progress: Some(&on_progress_fn),
                                                    };

                                                    let turn_res = match sensory_imgs_res {
                                                        Ok(ref imgs) => {
                                                            let mut on_delta = |tok_id: Option<u32>,
                                                                                delta: &str,
                                                                                p_toks: u32,
                                                                                g_toks: u32|
                                                             -> bool {
                                                                let _ = wd_ref.record_progress();
                                                                if ring_ref
                                                                    .is_slot_cancelled(slot_idx_cur, req_epoch_cur)
                                                                    .unwrap_or(false)
                                                                {
                                                                    client_cancelled = true;
                                                                    return false;
                                                                }
                                                                if delta.is_empty() {
                                                                    return true;
                                                                }
                                                                let mut start = 0usize;
                                                                while start < delta.len() {
                                                                    let mut end = (start + IPC_STREAM_DELTA_MAX_BYTES)
                                                                        .min(delta.len());
                                                                    while end > start && !delta.is_char_boundary(end) {
                                                                        end -= 1;
                                                                    }
                                                                    let piece = &delta[start..end];
                                                                    let dpkt = IpcStreamDeltaPacket {
                                                                        request_id: req_id,
                                                                        chunk_seq,
                                                                        token_id: tok_id,
                                                                        is_final: false,
                                                                        finish_reason_code: 0,
                                                                        prompt_tokens: p_toks,
                                                                        completion_tokens: g_toks,
                                                                        text_delta: piece.to_owned(),
                                                                    };
                                                                    chunk_seq = chunk_seq.saturating_add(1);
                                                                    let Ok(wire) = encode_stream_delta_packet(&dpkt) else {
                                                                        client_cancelled = true;
                                                                        return false;
                                                                    };
                                                                    match ring_ref.daemon_publish_stream_chunk(
                                                                        slot_idx_cur,
                                                                        &mut stream_ep,
                                                                        &wire,
                                                                        Duration::from_secs(5),
                                                                    ) {
                                                                        Ok(true) => {}
                                                                        _ => {
                                                                            client_cancelled = true;
                                                                            return false;
                                                                        }
                                                                    }
                                                                    start = end;
                                                                }
                                                                true
                                                            };
                                                            run_unified_turn(
                                                                &mut slot,
                                                                config,
                                                                headroom_pct,
                                                                sys_opt,
                                                                &large.prompt_utf8,
                                                                imgs,
                                                                large.max_new_tokens.max(1) as usize,
                                                                temp,
                                                                top_p,
                                                                &large.stop_sequences,
                                                                &large.tools_json,
                                                                &large.tool_choice_utf8,
                                                                large.seed,
                                                                large.enable_thinking,
                                                                large.tainted,
                                                                hooks,
                                                                Some(&mut on_delta),
                                                            )
                                                        }
                                                        Err(e) => Err(e),
                                                    };
                                                    published_already = true;
                                                    let slot_cancelled_now = client_cancelled
                                                        || ipc_ring
                                                            .is_slot_cancelled(msg.slot_idx, msg.epoch)
                                                            .unwrap_or(false);
                                                    match turn_res {
                                                        Ok(out) => {
                                                            requests_served += 1;
                                                            let cancelled = slot_cancelled_now
                                                                || out.finish_reason
                                                                    == BackendFinishReason::Cancelled;
                                                            if !cancelled {
                                                                let post = finalize_turn_gate_and_sleep_anchors(
                                                                    &slot,
                                                                    config.gate_agent_sock.as_deref(),
                                                                    &mut sleep_coord,
                                                                    &mut gate_actions_dispatched,
                                                                    &mut gate_rollbacks_triggered,
                                                                    &mut gate_challenges_issued,
                                                                    large.request_id,
                                                                    large.tainted,
                                                                    &large.prompt_utf8,
                                                                    &out.validated_tools,
                                                                );
                                                                let final_meta = if post.metadata_lines.is_empty() {
                                                                    String::new()
                                                                } else {
                                                                    truncate_utf8_bytes(
                                                                        &format!("\n{}", post.metadata_lines.join("\n")),
                                                                        IPC_STREAM_DELTA_MAX_BYTES,
                                                                    )
                                                                };
                                                                let final_pkt = IpcStreamDeltaPacket {
                                                                    request_id: req_id,
                                                                    chunk_seq,
                                                                    token_id: None,
                                                                    is_final: true,
                                                                    finish_reason_code: finish_reason_to_code(
                                                                        out.finish_reason,
                                                                    ),
                                                                    prompt_tokens: out.prompt_tokens,
                                                                    completion_tokens: out.completion_tokens,
                                                                    text_delta: final_meta,
                                                                };
                                                                let wire = encode_stream_delta_packet(&final_pkt)?;
                                                                ipc_ring
                                                                    .daemon_publish_final_stream_chunk(
                                                                        msg.slot_idx,
                                                                        msg.epoch,
                                                                        stream_ep,
                                                                        &wire,
                                                                    )
                                                                    .map_err(|e| format!("publish final DHST failed: {e}"))?;
                                                            } else {
                                                                let _ = ipc_ring
                                                                    .daemon_recycle_req_slot(msg.slot_idx, msg.epoch);
                                                            }
                                                        }
                                                        Err(err) => {
                                                            if !slot_cancelled_now {
                                                                let err_pkt = IpcStreamDeltaPacket {
                                                                    request_id: req_id,
                                                                    chunk_seq,
                                                                    token_id: None,
                                                                    is_final: true,
                                                                    finish_reason_code: 4,
                                                                    prompt_tokens: 0,
                                                                    completion_tokens: 0,
                                                                    text_delta: truncate_utf8_bytes(
                                                                        &format!("ERROR: {err}"),
                                                                        IPC_STREAM_DELTA_MAX_BYTES,
                                                                    ),
                                                                };
                                                                let wire = encode_stream_delta_packet(&err_pkt)?;
                                                                ipc_ring
                                                                    .daemon_publish_final_stream_chunk(
                                                                        msg.slot_idx,
                                                                        msg.epoch,
                                                                        stream_ep,
                                                                        &wire,
                                                                    )
                                                                    .map_err(|e| format!("publish err DHST failed: {e}"))?;
                                                            } else {
                                                                let _ = ipc_ring
                                                                    .daemon_recycle_req_slot(msg.slot_idx, msg.epoch);
                                                            }
                                                        }
                                                    }
                                                    Vec::new()
                                                } else {
                                                    // Non-streaming framed large prompt -> framed large response!
                                                    let slot_idx_cur = msg.slot_idx;
                                                    let req_epoch_cur = msg.epoch;
                                                    let client_pid_cur = msg.client_pid;
                                                    let pid_ticks_cur = msg.pid_start_ticks;
                                                    let last_pid_probe = std::cell::Cell::new(Instant::now());
                                                    let ring_ref: &SharedIpcRing = &ipc_ring;
                                                    let wd_ref: &ProgressWatchdogState = &wd_state;
                                                    let is_cancelled_fn = || -> bool {
                                                        if ring_ref
                                                            .is_slot_cancelled(slot_idx_cur, req_epoch_cur)
                                                            .unwrap_or(false)
                                                        {
                                                            return true;
                                                        }
                                                        if client_pid_cur != 0
                                                            && last_pid_probe.get().elapsed() >= Duration::from_millis(10)
                                                        {
                                                            last_pid_probe.set(Instant::now());
                                                            if !is_linux_pid_alive_with_ticks(client_pid_cur, pid_ticks_cur) {
                                                                return true;
                                                            }
                                                        }
                                                        false
                                                    };
                                                    let on_progress_fn = || {
                                                        let _ = wd_ref.record_progress();
                                                    };
                                                    let hooks = TurnExecutionHooks {
                                                        is_cancelled: Some(&is_cancelled_fn),
                                                        on_progress: Some(&on_progress_fn),
                                                    };

                                                    let turn_outcome = sensory_imgs_res.and_then(|imgs| {
                                                        run_unified_turn(
                                                            &mut slot,
                                                            config,
                                                            headroom_pct,
                                                            sys_opt,
                                                            &large.prompt_utf8,
                                                            &imgs,
                                                            large.max_new_tokens.max(1) as usize,
                                                            temp,
                                                            top_p,
                                                            &large.stop_sequences,
                                                            &large.tools_json,
                                                            &large.tool_choice_utf8,
                                                            large.seed,
                                                            large.enable_thinking,
                                                            large.tainted,
                                                            hooks,
                                                            None,
                                                        )
                                                    });
                                                    let large_resp = match turn_outcome {
                                                        Ok(out) => {
                                                            requests_served += 1;
                                                            let mut response_text = out.response_text;
                                                            let post = finalize_turn_gate_and_sleep_anchors(
                                                                &slot,
                                                                config.gate_agent_sock.as_deref(),
                                                                &mut sleep_coord,
                                                                &mut gate_actions_dispatched,
                                                                &mut gate_rollbacks_triggered,
                                                                &mut gate_challenges_issued,
                                                                large.request_id,
                                                                large.tainted,
                                                                &large.prompt_utf8,
                                                                &out.validated_tools,
                                                            );
                                                            if !post.metadata_lines.is_empty() {
                                                                if !response_text.is_empty() {
                                                                    response_text.push('\n');
                                                                }
                                                                response_text.push_str(
                                                                    &post.metadata_lines.join("\n"),
                                                                );
                                                            }
                                                            IpcLargeResponsePayload {
                                                                request_id: large.request_id,
                                                                prompt_tokens: out.prompt_tokens,
                                                                completion_tokens: out.completion_tokens,
                                                                finish_reason_code: finish_reason_to_code(
                                                                    out.finish_reason,
                                                                ),
                                                                reflection_turns: out.reflection_turns,
                                                                tainted: large.tainted,
                                                                text_utf8: response_text,
                                                                tool_calls_json: serialize_tool_calls_json(
                                                                    &out.structured_tool_calls,
                                                                ),
                                                                timings: out.timings,
                                                                kv_free_pct: out.kv_free_pct,
                                                            }
                                                        }
                                                        Err(err) => IpcLargeResponsePayload {
                                                            request_id: large.request_id,
                                                            prompt_tokens: 0,
                                                            completion_tokens: 0,
                                                            finish_reason_code: 4,
                                                            reflection_turns: 0,
                                                            tainted: large.tainted,
                                                            text_utf8: format!("ERROR: {err}"),
                                                            tool_calls_json: String::new(),
                                                            timings: None,
                                                            kv_free_pct: 100.0,
                                                        },
                                                    };
                                                    let mut rflags = 0u16;
                                                    if large_resp.tainted {
                                                        rflags |= IPC_FRAME_FLAG_TAINTED;
                                                    }
                                                    if !large_resp.tool_calls_json.is_empty() {
                                                        rflags |= IPC_FRAME_FLAG_HAS_TOOL_CALL;
                                                    }
                                                    if large_resp.finish_reason_code == 4 {
                                                        rflags |= IPC_FRAME_FLAG_CANCELLED;
                                                    }
                                                    let encoded = large_resp
                                                        .encode_bytes()
                                                        .map_err(|e| format!("encode IpcLargeResponsePayload: {e}"))?;
                                                    let frames = encode_message_frames(
                                                        large_resp.request_id,
                                                        IpcFrameKind::Response,
                                                        rflags,
                                                        &encoded,
                                                    )
                                                    .map_err(|e| format!("encode_message_frames: {e}"))?;
                                                    let first = encode_frame_packet(&frames[0])?;
                                                    if frames.len() > 1 {
                                                        let mut q = VecDeque::with_capacity(frames.len() - 1);
                                                        for fr in &frames[1..] {
                                                            q.push_back(encode_frame_packet(fr)?);
                                                        }
                                                        if let Err(e) = ipc_frame_state
                                                            .queue_pending_response(
                                                                (key_cid, large_resp.request_id),
                                                                q,
                                                                Instant::now(),
                                                            )
                                                        {
                                                            encode_response_packet(&IpcResponsePacket {
                                                                request_id: large_resp.request_id,
                                                                tokens_generated: 0,
                                                                reflection_turns: 0,
                                                                tainted: large_resp.tainted,
                                                                text_utf8: format!("ERROR: {e}"),
                                                                tool_call_cmd: None,
                                                            })?
                                                        } else {
                                                            first
                                                        }
                                                    } else {
                                                        first
                                                    }
                                                }
                                            }
                                            Err(e) => encode_response_packet(&IpcResponsePacket {
                                                request_id: frame.header.msg_id,
                                                tokens_generated: 0,
                                                reflection_turns: 0,
                                                tainted: true,
                                                text_utf8: format!("ERROR: invalid DHFR payload: {e}"),
                                                tool_call_cmd: None,
                                            })?,
                                        }
                                    }
                                    Err(e) => encode_response_packet(&IpcResponsePacket {
                                        request_id: frame.header.msg_id,
                                        tokens_generated: 0,
                                        reflection_turns: 0,
                                        tainted: true,
                                        text_utf8: format!("ERROR: {e}"),
                                        tool_call_cmd: None,
                                    })?,
                                }
                            }
                            _ => encode_response_packet(&IpcResponsePacket {
                                request_id: frame.header.msg_id,
                                tokens_generated: 0,
                                reflection_turns: 0,
                                tainted: true,
                                text_utf8: "ERROR: unsupported DHFR frame kind".to_owned(),
                                tool_call_cmd: None,
                            })?,
                        },
                        Err(e) => encode_response_packet(&IpcResponsePacket {
                            request_id: 0,
                            tokens_generated: 0,
                            reflection_turns: 0,
                            tainted: true,
                            text_utf8: format!("ERROR: invalid DHFR frame: {e}"),
                            tool_call_cmd: None,
                        })?,
                    };

                    if !published_already {
                        ipc_ring
                            .daemon_publish_response(msg.slot_idx, msg.epoch, &resp_wire)
                            .map_err(|e| format!("failed to publish framed IPC response: {e}"))?;
                    }
                    drop(_long_op_guard);
                    if stop_requested {
                        ipc_ring.request_shutdown();
                    }
                    if let Some(limit) = config.max_requests {
                        if requests_served >= limit {
                            stop_requested = true;
                            ipc_ring.request_shutdown();
                        }
                    }
                    continue;
                }

                // ---- Branch B: Legacy single-slot DHPR & DHCT packets (100% compatible) ----
                let resp_pkt = if magic == Some(IPC_PROMPT_MAGIC) {
                    match IpcPromptPacket::decode_from(&msg.payload) {
                        Ok(pkt) => {
                            let temp = f32::from(pkt.temperature_milli) / 1000.0;
                            let slot_idx_cur = msg.slot_idx;
                            let req_epoch_cur = msg.epoch;
                            let ring_ref: &SharedIpcRing = &ipc_ring;
                            let wd_ref: &ProgressWatchdogState = &wd_state;
                            let is_cancelled_fn = || {
                                ring_ref
                                    .is_slot_cancelled(slot_idx_cur, req_epoch_cur)
                                    .unwrap_or(false)
                            };
                            let on_progress_fn = || {
                                let _ = wd_ref.record_progress();
                            };
                            let hooks = TurnExecutionHooks {
                                is_cancelled: Some(&is_cancelled_fn),
                                on_progress: Some(&on_progress_fn),
                            };
                            match run_unified_turn(
                                &mut slot,
                                config,
                                headroom_pct,
                                None,
                                &pkt.prompt_utf8,
                                &[],
                                usize::from(pkt.max_new_tokens).max(1),
                                temp,
                                1.0,
                                &[],
                                "",
                                "",
                                None,
                                false,
                                pkt.tainted,
                                hooks,
                                None,
                            ) {
                                Ok(out) => {
                                    requests_served += 1;
                                    let mut response_text = out.response_text;
                                    let mut tool_call_cmd = out.validated_tools.first().cloned();
                                    let post = finalize_turn_gate_and_sleep_anchors(
                                        &slot,
                                        config.gate_agent_sock.as_deref(),
                                        &mut sleep_coord,
                                        &mut gate_actions_dispatched,
                                        &mut gate_rollbacks_triggered,
                                        &mut gate_challenges_issued,
                                        pkt.request_id,
                                        pkt.tainted,
                                        &pkt.prompt_utf8,
                                        &out.validated_tools,
                                    );
                                    if tool_call_cmd.is_none() {
                                        tool_call_cmd = post.first_action_label;
                                    }
                                    if !post.metadata_lines.is_empty() {
                                        if !response_text.is_empty() {
                                            response_text.push('\n');
                                        }
                                        response_text.push_str(&post.metadata_lines.join("\n"));
                                    }

                                    let max_text = IPC_PACKET_MAX_BYTES
                                        .saturating_sub(48)
                                        .saturating_sub(
                                            tool_call_cmd.as_ref().map_or(0, String::len),
                                        );
                                    IpcResponsePacket {
                                        request_id: pkt.request_id,
                                        tokens_generated: u16::try_from(out.completion_tokens)
                                            .unwrap_or(u16::MAX),
                                        reflection_turns: out.reflection_turns,
                                        tainted: pkt.tainted,
                                        text_utf8: truncate_utf8_bytes(&response_text, max_text),
                                        tool_call_cmd,
                                    }
                                }
                                Err(err) => IpcResponsePacket {
                                    request_id: pkt.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: pkt.tainted,
                                    text_utf8: truncate_utf8_bytes(
                                        &format!("ERROR: {err}"),
                                        IPC_PACKET_MAX_BYTES - 48,
                                    ),
                                    tool_call_cmd: None,
                                },
                            }
                        }
                        Err(e) => IpcResponsePacket {
                            request_id: 0,
                            tokens_generated: 0,
                            reflection_turns: 0,
                            tainted: true,
                            text_utf8: format!("ERROR: invalid DHPR packet: {e}"),
                            tool_call_cmd: None,
                        },
                    }
                } else if magic == Some(IPC_CONTROL_MAGIC) {
                    match IpcControlPacket::decode_from(&msg.payload) {
                        Ok(ctrl) => match ctrl.op {
                            IpcControlOp::Ping => {
                                requests_served += 1;
                                let (gate_connected, gate_sock_json) =
                                    probe_live_gate_connection(config.gate_agent_sock.as_deref());
                                let (_, mem_avail_mib) = read_host_meminfo_mib();
                                let json = match &mut slot {
                                    DaemonRuntimeSlot::NativeHetero { engine, model_id, .. } => {
                                        let (_, vram_free_mib, _) =
                                            engine.query_effective_free_vram_mib();
                                        format!(
                                            "{{\"status\":\"ok\",\"daemon_pid\":{},\"uptime_ms\":{},\"backend\":{},\"model\":{},\"loaded\":true,\"lm_head_lora_active\":{},\"vq_active_chunks\":{},\"vram_free_mib\":{:.1},\"mem_available_mib\":{:.1},\"vram_headroom_pct\":{:.1},\"idle_reclaim_secs\":{},\"reclaim_events\":{},\"vision_loaded\":{},\"vision_vram_bytes\":{},\"resident_vram_bytes\":{},\"power_state\":{},\"requests_served\":{},\"hot_expert_evals\":{},\"cold_expert_evals\":{},\"sentinel_suppressed\":{},\"sentinel_wakeups\":{},\"sensory_killed\":{},\"gate_connected\":{},\"gate_agent_sock\":{}}}",
                                            std::process::id(),
                                            uptime_ms,
                                            json_escape_str(&format!("{:?}", engine.backend_kind())),
                                            json_escape_str(model_id),
                                            engine.has_lm_head_lora(),
                                            engine.vq_cache_active_chunks(),
                                            vram_free_mib,
                                            mem_avail_mib,
                                            engine.vram_headroom_pct(),
                                            config.idle_reclaim_secs,
                                            reclaim_events,
                                            engine.has_vision_encoder(),
                                            engine.vision_gpu_upload_bytes(),
                                            engine.resident_vram_bytes(),
                                            json_escape_str(power_state_label(engine.power_state())),
                                            requests_served,
                                            engine.total_hot_expert_evals(),
                                            engine.total_cold_expert_evals(),
                                            sentinel.static_suppressed_frames(),
                                            sentinel.surprise_wakeup_frames(),
                                            sensory_killed
                                                || sentinel.is_killed()
                                                || engine.sensory_ring().is_killed(),
                                            gate_connected,
                                            gate_sock_json,
                                        )
                                    }
                                    DaemonRuntimeSlot::NativeComposable {
                                        engine, model_id, ..
                                    } => {
                                        format!(
                                            "{{\"status\":\"ok\",\"daemon_pid\":{},\"uptime_ms\":{},\"backend\":\"NativeComposableV3\",\"model\":{},\"loaded\":true,\"lm_head_lora_active\":{},\"vq_active_chunks\":0,\"mem_available_mib\":{:.1},\"vram_headroom_pct\":{:.1},\"idle_reclaim_secs\":{},\"reclaim_events\":{},\"requests_served\":{},\"sensory_killed\":{},\"gate_connected\":{},\"gate_agent_sock\":{}}}",
                                            std::process::id(),
                                            uptime_ms,
                                            json_escape_str(model_id),
                                            engine.has_lm_head_lora(),
                                            mem_avail_mib,
                                            headroom_pct,
                                            config.idle_reclaim_secs,
                                            reclaim_events,
                                            requests_served,
                                            sensory_killed || sentinel.is_killed(),
                                            gate_connected,
                                            gate_sock_json,
                                        )
                                    }
                                    DaemonRuntimeSlot::Unloaded { .. } => {
                                        format!(
                                            "{{\"status\":\"ok\",\"daemon_pid\":{},\"uptime_ms\":{},\"backend\":\"Unloaded\",\"model\":\"none\",\"loaded\":false,\"vq_active_chunks\":0,\"mem_available_mib\":{:.1},\"vram_headroom_pct\":{:.1},\"idle_reclaim_secs\":{},\"reclaim_events\":{},\"requests_served\":{},\"sensory_killed\":{},\"gate_connected\":{},\"gate_agent_sock\":{}}}",
                                            std::process::id(),
                                            uptime_ms,
                                            mem_avail_mib,
                                            headroom_pct,
                                            config.idle_reclaim_secs,
                                            reclaim_events,
                                            requests_served,
                                            sensory_killed || sentinel.is_killed(),
                                            gate_connected,
                                            gate_sock_json,
                                        )
                                    }
                                    DaemonRuntimeSlot::InjectedPort {
                                        backend,
                                        default_model_id,
                                    } => {
                                        format!(
                                            "{{\"status\":\"ok\",\"daemon_pid\":{},\"uptime_ms\":{},\"backend\":{},\"model\":{},\"loaded\":true,\"mem_available_mib\":{:.1},\"requests_served\":{},\"sensory_killed\":{},\"gate_connected\":{},\"gate_agent_sock\":{}}}",
                                            std::process::id(),
                                            uptime_ms,
                                            json_escape_str(&format!("{:?}", backend.backend_kind())),
                                            json_escape_str(default_model_id),
                                            mem_avail_mib,
                                            requests_served,
                                            sensory_killed || sentinel.is_killed(),
                                            gate_connected,
                                            gate_sock_json,
                                        )
                                    }
                                };
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: truncate_utf8_bytes(&json, IPC_PACKET_MAX_BYTES - 48),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::SensoryOff => {
                                requests_served += 1;
                                sensory_killed = true;
                                sentinel.engage_kill_switch();
                                if let DaemonRuntimeSlot::NativeHetero { ref mut engine, .. } = slot {
                                    engine.engage_sensory_kill_switch();
                                }
                                if let Some(ref sring) = sensory_shm {
                                    sring.engage_kill_switch();
                                }
                                if let Some(ref ms_ring) = multi_sensory_shm {
                                    ms_ring.engage_kill_switch();
                                }
                                ipc_ring.set_sensory_killed(true);
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: "{\"sensory_killed\":true,\"disk_writes\":0}"
                                        .to_owned(),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::DaemonStop => {
                                requests_served += 1;
                                stop_requested = true;
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: "{\"stopping\":true}".to_owned(),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::HotSwapModel => {
                                requests_served += 1;
                                let wd_guard = wd_state.enter_long_op();
                                let hs_done = Arc::new(std::sync::atomic::AtomicBool::new(false));
                                let hs_done_bg = Arc::clone(&hs_done);
                                let wd_bg = Arc::clone(&wd_state);
                                let hs_ticker = std::thread::spawn(move || {
                                    // Bounded 240 s hot-swap load heartbeat (at most 16 ticks × 15 s)
                                    for _ in 0..16 {
                                        for _ in 0..150 {
                                            if hs_done_bg.load(Ordering::Acquire) {
                                                return;
                                            }
                                            std::thread::sleep(Duration::from_millis(100));
                                        }
                                        let _ = wd_bg.record_progress();
                                    }
                                });
                                let resp_json = perform_atomic_hot_swap(
                                    &mut slot,
                                    &ctrl.prompt_utf8,
                                    &config,
                                    headroom_pct,
                                    &vram_leases,
                                    &mut sleep_coord,
                                    &fallback_dir,
                                );
                                hs_done.store(true, Ordering::Release);
                                let _ = hs_ticker.join();
                                wd_guard.record_progress();
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: truncate_utf8_bytes(
                                        &resp_json,
                                        IPC_PACKET_MAX_BYTES - 48,
                                    ),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::UnloadModel => {
                                requests_served += 1;
                                let last_dir = match &slot {
                                    DaemonRuntimeSlot::NativeHetero { model_dir, .. }
                                    | DaemonRuntimeSlot::NativeComposable { model_dir, .. } => {
                                        Some(model_dir.clone())
                                    }
                                    DaemonRuntimeSlot::Unloaded { last_model_dir } => {
                                        last_model_dir.clone()
                                    }
                                    DaemonRuntimeSlot::InjectedPort { .. } => None,
                                };
                                release_runtime_slot_gpu(&mut slot);
                                slot = DaemonRuntimeSlot::Unloaded {
                                    last_model_dir: last_dir,
                                };
                                let (_, mem_avail_mib) = read_host_meminfo_mib();
                                let json = format!(
                                    "{{\"status\":\"ok\",\"unloaded\":true,\"loaded\":false,\"mem_available_mib\":{:.1}}}",
                                    mem_avail_mib,
                                );
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: json,
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::ReclaimMemoryNow => {
                                requests_served += 1;
                                let rep_res: Result<BackgroundReclaimReport, String> = match &mut slot {
                                    DaemonRuntimeSlot::NativeHetero { engine, .. } => {
                                        engine.reclaim_memory_now()
                                    }
                                    DaemonRuntimeSlot::NativeComposable { engine, .. } => {
                                        engine.reclaim_memory_now()
                                    }
                                    DaemonRuntimeSlot::Unloaded { .. }
                                    | DaemonRuntimeSlot::InjectedPort { .. } => {
                                        let (_, mem_avail_mib) = read_host_meminfo_mib();
                                        Ok(BackgroundReclaimReport {
                                            triggered: false,
                                            reason: "no_resident_native_model",
                                            mem_available_mib: mem_avail_mib,
                                            ..BackgroundReclaimReport::default()
                                        })
                                    }
                                };
                                let json = match rep_res {
                                    Ok(rep) => {
                                        if rep.triggered {
                                            reclaim_events = reclaim_events.saturating_add(1);
                                            already_idle_reclaimed = true;
                                        }
                                        format!(
                                            "{{\"status\":\"ok\",\"reclaimed\":{},\"reason\":{},\"vq_chunks_before\":{},\"vq_chunks_after\":{},\"mtp_vq_chunks_after\":{},\"slab_reclaimed\":{},\"ple_slots_after\":{},\"ple_bytes_after\":{},\"vram_free_mib\":{:.1},\"mem_available_mib\":{:.1}}}",
                                            rep.triggered,
                                            json_escape_str(rep.reason),
                                            rep.vq_chunks_before,
                                            rep.vq_chunks_after,
                                            rep.mtp_vq_chunks_after,
                                            rep.slab_reclaimed,
                                            rep.ple_slots_after,
                                            rep.ple_bytes_after,
                                            rep.vram_free_mib,
                                            rep.mem_available_mib,
                                        )
                                    }
                                    Err(err) => format!("ERROR: ReclaimMemoryNow failed: {err}"),
                                };
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: truncate_utf8_bytes(&json, IPC_PACKET_MAX_BYTES - 48),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::StreamCancel => {
                                requests_served += 1;
                                let cancelled_slots = ipc_ring.cancel_active_request_slots();
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: format!(
                                        "{{\"status\":\"ok\",\"cancelled\":true,\"cancelled_slots\":{},\"request_id\":{}}}",
                                        cancelled_slots, ctrl.request_id
                                    ),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::RuntimeStatus => {
                                requests_served += 1;
                                let _ = vram_leases
                                    .reap_expired_and_dead(uptime_ms, is_linux_pid_alive_with_ticks);
                                let (vram_total_mib, vram_free_mib, vq_chunks, vision_mib, runtime_state) =
                                    match &mut slot {
                                        DaemonRuntimeSlot::NativeHetero { engine, .. } => {
                                            let _ = engine.sync_elastic_vq_cache_vram_with_leases(
                                                &vram_leases,
                                                0,
                                            );
                                            let (tot, free, _) =
                                                engine.query_effective_free_vram_mib();
                                            let vis = (engine.vision_gpu_upload_bytes() as f64)
                                                / (1024.0 * 1024.0);
                                            let st = if vram_leases.active_count() > 0 {
                                                "PARTIAL_YIELDED"
                                            } else {
                                                "READY_SERVING"
                                            };
                                            (tot, free, engine.vq_cache_active_chunks(), vis, st)
                                        }
                                        DaemonRuntimeSlot::NativeComposable { engine, .. } => {
                                            let free = engine.query_free_vram_mib();
                                            let alloc = (engine.allocated_device_bytes() as f64)
                                                / (1024.0 * 1024.0);
                                            (
                                                free + alloc,
                                                free,
                                                0,
                                                0.0,
                                                if vram_leases.active_count() > 0 {
                                                    "PARTIAL_YIELDED"
                                                } else {
                                                    "READY_SERVING"
                                                },
                                            )
                                        }
                                        DaemonRuntimeSlot::Unloaded { .. } => (
                                            0.0,
                                            0.0,
                                            0,
                                            0.0,
                                            if vram_leases.active_count() > 0 {
                                                "LEASED_OFFLOADED"
                                            } else {
                                                "COLD_EMPTY"
                                            },
                                        ),
                                        DaemonRuntimeSlot::InjectedPort { .. } => {
                                            (0.0, 0.0, 0, 0.0, "READY_SERVING")
                                        }
                                    };
                                let leases_json: Vec<String> = vram_leases
                                    .active_leases()
                                    .map(|e| {
                                        format!(
                                            "{{\"lease_id\":{},\"holder\":{},\"pid\":{},\"granted_mib\":{},\"granted_chunks\":{},\"ttl_remaining_ms\":{}}}",
                                            e.lease_id,
                                            json_escape_str(&e.holder),
                                            e.holder_pid,
                                            e.granted_mib,
                                            e.granted_chunks,
                                            e.expires_at_mono_ms.saturating_sub(uptime_ms),
                                        )
                                    })
                                    .collect();
                                let json = format!(
                                    "{{\"status\":\"ok\",\"schema_version\":\"saebyeok.runtime.status.v1\",\"runtime_state\":{},\"chunk_size_mib\":{},\"vram_total_mib\":{:.1},\"vram_free_mib\":{:.1},\"vision_pinned_mib\":{:.1},\"vq_active_chunks\":{},\"active_leases_count\":{},\"leased_mib\":{:.1},\"leased_chunks\":{},\"leases\":[{}]}}",
                                    json_escape_str(runtime_state),
                                    CHUNK_MIB,
                                    vram_total_mib,
                                    vram_free_mib,
                                    vision_mib,
                                    vq_chunks,
                                    vram_leases.active_count(),
                                    vram_leases.active_leased_mib(),
                                    vram_leases.active_leased_chunks(),
                                    leases_json.join(","),
                                );
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: truncate_utf8_bytes(&json, IPC_PACKET_MAX_BYTES - 48),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::RuntimeVramLease => {
                                requests_served += 1;
                                let parsed_req = parse_json(&ctrl.prompt_utf8);
                                let json = match parsed_req {
                                    Ok(val) => {
                                        let ttl_ms = val
                                            .get("ttl_ms")
                                            .and_then(JsonValue::as_u64)
                                            .or_else(|| {
                                                val.get("ttl_secs")
                                                    .and_then(JsonValue::as_u64)
                                                    .map(|s| s.saturating_mul(1000))
                                            })
                                            .unwrap_or(900_000);
                                        if let Some(renew_id) =
                                            val.get("renew_lease_id").and_then(JsonValue::as_u64)
                                        {
                                            match vram_leases.renew_lease(renew_id, ttl_ms, uptime_ms)
                                            {
                                                Ok(entry) => format!(
                                                    "{{\"status\":\"ok\",\"state\":\"ACTIVE\",\"lease_id\":{},\"holder\":{},\"granted_mib\":{},\"granted_chunks\":{},\"expires_at_mono_ms\":{}}}",
                                                    entry.lease_id,
                                                    json_escape_str(&entry.holder),
                                                    entry.granted_mib,
                                                    entry.granted_chunks,
                                                    entry.expires_at_mono_ms,
                                                ),
                                                Err(e) => format!("ERROR: {e}"),
                                            }
                                        } else {
                                            let holder = val
                                                .get("holder")
                                                .and_then(JsonValue::as_str)
                                                .unwrap_or("");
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
                                            let pid_ticks = if pid > 0 {
                                                read_live_linux_pid_ticks_strict(pid).unwrap_or(0)
                                            } else {
                                                0
                                            };
                                            let (vram_total_mib, vision_mib) = match &mut slot {
                                                DaemonRuntimeSlot::NativeHetero {
                                                    engine, ..
                                                } => {
                                                    let (tot, _, _) =
                                                        engine.query_effective_free_vram_mib();
                                                    let vis = (engine.vision_gpu_upload_bytes()
                                                        as f64)
                                                        / (1024.0 * 1024.0);
                                                    (tot, vis)
                                                }
                                                _ => (12_288.0, 0.0),
                                            };
                                            if pid > 0 && pid_ticks == 0 && cfg!(target_os = "linux")
                                            {
                                                format!(
                                                    "ERROR: bound holder pid {pid} does not exist"
                                                )
                                            } else {
                                                match vram_leases.acquire_lease(
                                                    holder,
                                                    pid,
                                                    pid_ticks,
                                                    need_mib,
                                                    ttl_ms,
                                                    vram_total_mib,
                                                    headroom_pct,
                                                    vision_mib,
                                                    uptime_ms,
                                                ) {
                                                    Ok(entry) => {
                                                        let mut evicted_vq_chunks = 0isize;
                                                        if let DaemonRuntimeSlot::NativeHetero {
                                                            ref mut engine,
                                                            ..
                                                        } = slot
                                                        {
                                                            if let Ok((_, delta)) = engine
                                                                .sync_elastic_vq_cache_vram_with_leases(
                                                                    &vram_leases,
                                                                    0,
                                                                )
                                                            {
                                                                evicted_vq_chunks = (-delta).max(0);
                                                            }
                                                        }
                                                        format!(
                                                            "{{\"status\":\"ok\",\"state\":\"ACTIVE\",\"lease_id\":{},\"holder\":{},\"bound_pid\":{},\"requested_mib\":{},\"granted_mib\":{},\"granted_chunks\":{},\"evicted_vq_chunks\":{},\"expires_at_mono_ms\":{}}}",
                                                            entry.lease_id,
                                                            json_escape_str(&entry.holder),
                                                            entry.holder_pid,
                                                            entry.requested_mib,
                                                            entry.granted_mib,
                                                            entry.granted_chunks,
                                                            evicted_vq_chunks,
                                                            entry.expires_at_mono_ms,
                                                        )
                                                    }
                                                    Err(e) => format!("ERROR: {e}"),
                                                }
                                            }
                                        }
                                    }
                                    Err(e) => format!("ERROR: invalid RuntimeVramLease JSON: {e}"),
                                };
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: truncate_utf8_bytes(&json, IPC_PACKET_MAX_BYTES - 48),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::RuntimeVramRelease => {
                                requests_served += 1;
                                let json = match parse_json(&ctrl.prompt_utf8) {
                                    Ok(val) => {
                                        if let Some(lease_id) =
                                            val.get("lease_id").and_then(JsonValue::as_u64)
                                        {
                                            let released = vram_leases.release_lease(lease_id);
                                            if let DaemonRuntimeSlot::NativeHetero {
                                                ref mut engine,
                                                ..
                                            } = slot
                                            {
                                                let _ = engine
                                                    .sync_elastic_vq_cache_vram_with_leases(
                                                        &vram_leases,
                                                        0,
                                                    );
                                            }
                                            let (prev_state, rel_mib, rel_chunks) = match released {
                                                Some(e) => ("ACTIVE", e.granted_mib, e.granted_chunks),
                                                None => ("RELEASED", 0, 0),
                                            };
                                            format!(
                                                "{{\"status\":\"ok\",\"lease_id\":{lease_id},\"previous_state\":\"{prev_state}\",\"state\":\"RELEASED\",\"released_mib\":{rel_mib},\"released_chunks\":{rel_chunks},\"active_leases_count\":{}}}",
                                                vram_leases.active_count(),
                                            )
                                        } else {
                                            "ERROR: RuntimeVramRelease requires integer 'lease_id'"
                                                .to_owned()
                                        }
                                    }
                                    Err(e) => {
                                        format!("ERROR: invalid RuntimeVramRelease JSON: {e}")
                                    }
                                };
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: truncate_utf8_bytes(&json, IPC_PACKET_MAX_BYTES - 48),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::SleepDistill => {
                                requests_served += 1;
                                let seed_label = if ctrl.prompt_utf8.is_empty() {
                                    None
                                } else {
                                    Some(ctrl.prompt_utf8.as_str())
                                };
                                let json = match &mut slot {
                                    DaemonRuntimeSlot::NativeHetero { engine, .. } => {
                                        match sleep_coord.consolidate_queued_episodes(
                                            engine,
                                            None,
                                            true,
                                            seed_label,
                                        ) {
                                            Ok(Some(rep)) => format!(
                                                "{{\"status\":\"ok\",\"generation_epoch\":{},\"active_gen\":{},\"active_slots\":{},\"target_layer_idx\":{},\"model_num_layers\":{},\"committed_bytes\":{},\"tbw_used_bytes\":{},\"kv_drift\":{:.1},\"anchor_interference\":{:.6}}}",
                                                rep.generation_epoch,
                                                json_escape_str(rep.active_gen.label()),
                                                rep.active_slots,
                                                rep.target_layer_idx,
                                                rep.model_num_layers,
                                                rep.committed_bytes,
                                                rep.tbw_used_bytes,
                                                rep.kv_drift,
                                                rep.anchor_interference,
                                            ),
                                            Ok(None) => {
                                                let st = engine.sleep_bank_telemetry();
                                                format!(
                                                    "{{\"status\":\"idle\",\"generation_epoch\":{},\"active_gen\":{},\"active_slots\":{},\"target_layer_idx\":{},\"model_num_layers\":{},\"committed_bytes\":0,\"tbw_used_bytes\":{},\"kv_drift\":0.0,\"anchor_interference\":0.0}}",
                                                    st.generation_epoch,
                                                    json_escape_str(
                                                        st.active_gen.map_or("None", |g| g.label())
                                                    ),
                                                    st.active_slots,
                                                    st.target_layer_idx,
                                                    st.model_num_layers,
                                                    sleep_coord.tbw_guard().bytes_written_today(),
                                                )
                                            }
                                            Err(err) => format!(
                                                "{{\"status\":\"error\",\"error\":{},\"kv_drift\":0.0,\"anchor_interference\":0.0}}",
                                                json_escape_str(&err)
                                            ),
                                        }
                                    }
                                    _ => "{\"status\":\"idle\",\"kv_drift\":0.0,\"anchor_interference\":0.0}".to_owned(),
                                };
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: truncate_utf8_bytes(&json, IPC_PACKET_MAX_BYTES - 48),
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::MotorReflexStatus => {
                                requests_served += 1;
                                let (gate_connected, gate_sock_json) =
                                    probe_live_gate_connection(config.gate_agent_sock.as_deref());
                                let reflex = evaluate_motor_reflex_step(
                                    MotorSurfaceMode::SharedPrimary,
                                    false,
                                    1.5,
                                    1200.0,
                                    2,
                                    120.0,
                                );
                                let (sleep_epoch, sleep_slots, sleep_hits) = match &slot {
                                    DaemonRuntimeSlot::NativeHetero { engine, .. } => {
                                        let st = engine.sleep_bank_telemetry();
                                        (
                                            st.generation_epoch,
                                            st.active_slots,
                                            st.total_sleep_micro_expert_hits,
                                        )
                                    }
                                    _ => (0, 0, 0),
                                };
                                let vid_pid = format!(
                                    "0x{:04X}:0x{:04X}",
                                    SAEBYEOK_VIRTUAL_INPUT_VID, SAEBYEOK_VIRTUAL_INPUT_PID
                                );
                                let json = format!(
                                    "{{\"status\":\"ok\",\"default_surface\":\"VirtWayland\",\"virtual_seat\":\"seat_saebyeok\",\"virtual_input_id\":{},\"preempt_ms\":{:.4},\"within_10ms_sla\":{},\"rollback_sla_ms\":{:.1},\"queued_episodes\":{},\"sleep_epoch\":{},\"sleep_active_slots\":{},\"sleep_hits\":{},\"kv_drift\":0.0,\"gate_connected\":{},\"gate_agent_sock\":{},\"gate_actions_dispatched\":{},\"gate_rollbacks_triggered\":{},\"gate_challenges_issued\":{}}}",
                                    json_escape_str(&vid_pid),
                                    reflex.preempt_total_ms,
                                    reflex.within_10ms_sla,
                                    ROLLBACK_SLA_MS,
                                    sleep_coord.queued_episodes(),
                                    sleep_epoch,
                                    sleep_slots,
                                    sleep_hits,
                                    gate_connected,
                                    gate_sock_json,
                                    gate_actions_dispatched,
                                    gate_rollbacks_triggered,
                                    gate_challenges_issued,
                                );
                                IpcResponsePacket {
                                    request_id: ctrl.request_id,
                                    tokens_generated: 0,
                                    reflection_turns: 0,
                                    tainted: false,
                                    text_utf8: json,
                                    tool_call_cmd: None,
                                }
                            }
                            IpcControlOp::MultimodalInfer => {
                                let is_sensory_killed_now = sensory_killed
                                    || sentinel.is_killed()
                                    || matches!(
                                        &slot,
                                        DaemonRuntimeSlot::NativeHetero { engine, .. }
                                            if engine.sensory_ring().is_killed()
                                    );
                                let img_res: Result<Option<RgbImage>, String> =
                                    if ctrl.use_sensory_ring {
                                        if is_sensory_killed_now {
                                            Err("sensory kill-switch is engaged".to_owned())
                                        } else if let Some(ref sring) = sensory_shm {
                                            match sring.read_latest_frame(0) {
                                                Ok(Some((_, frame))) => Ok(Some(frame)),
                                                Ok(None) => Err(
                                                    "no volatile sensory frame available".to_owned(),
                                                ),
                                                Err(e) => Err(format!(
                                                    "transient volatile sensory read skipped: {e}"
                                                )),
                                            }
                                        } else {
                                            Err("saebyeokd started without --sensory-ring".to_owned())
                                        }
                                    } else if !ctrl.image_path_utf8.is_empty() {
                                        load_rgb_image_file(Path::new(&ctrl.image_path_utf8))
                                            .map(Some)
                                    } else {
                                        Ok(None)
                                    };
                                let temp = f32::from(ctrl.temperature_milli) / 1000.0;
                                let slot_idx_cur = msg.slot_idx;
                                let req_epoch_cur = msg.epoch;
                                let ring_ref: &SharedIpcRing = &ipc_ring;
                                let wd_ref: &ProgressWatchdogState = &wd_state;
                                let is_cancelled_fn = || {
                                    ring_ref
                                        .is_slot_cancelled(slot_idx_cur, req_epoch_cur)
                                        .unwrap_or(false)
                                };
                                let on_progress_fn = || {
                                    let _ = wd_ref.record_progress();
                                };
                                let hooks = TurnExecutionHooks {
                                    is_cancelled: Some(&is_cancelled_fn),
                                    on_progress: Some(&on_progress_fn),
                                };
                                match img_res.and_then(|opt_img| {
                                    let img_slice: &[RgbImage] = match opt_img.as_ref() {
                                        Some(img) => std::slice::from_ref(img),
                                        None => &[],
                                    };
                                    run_unified_turn(
                                        &mut slot,
                                        config,
                                        headroom_pct,
                                        None,
                                        &ctrl.prompt_utf8,
                                        img_slice,
                                        usize::from(ctrl.max_new_tokens).max(1),
                                        temp,
                                        1.0,
                                        &[],
                                        "",
                                        "",
                                        None,
                                        false,
                                        ctrl.tainted,
                                        hooks,
                                        None,
                                    )
                                }) {
                                    Ok(out) => {
                                        requests_served += 1;
                                        let mut response_text = out.response_text;
                                        let mut tool_call_cmd = out.validated_tools.first().cloned();
                                        let post = finalize_turn_gate_and_sleep_anchors(
                                            &slot,
                                            config.gate_agent_sock.as_deref(),
                                            &mut sleep_coord,
                                            &mut gate_actions_dispatched,
                                            &mut gate_rollbacks_triggered,
                                            &mut gate_challenges_issued,
                                            ctrl.request_id,
                                            ctrl.tainted,
                                            &ctrl.prompt_utf8,
                                            &out.validated_tools,
                                        );
                                        if tool_call_cmd.is_none() {
                                            tool_call_cmd = post.first_action_label;
                                        }
                                        if !post.metadata_lines.is_empty() {
                                            if !response_text.is_empty() {
                                                response_text.push('\n');
                                            }
                                            response_text
                                                .push_str(&post.metadata_lines.join("\n"));
                                        }
                                        let max_text = IPC_PACKET_MAX_BYTES
                                            .saturating_sub(48)
                                            .saturating_sub(
                                                tool_call_cmd.as_ref().map_or(0, String::len),
                                            );
                                        IpcResponsePacket {
                                            request_id: ctrl.request_id,
                                            tokens_generated: u16::try_from(out.completion_tokens)
                                                .unwrap_or(u16::MAX),
                                            reflection_turns: out.reflection_turns,
                                            tainted: ctrl.tainted,
                                            text_utf8: truncate_utf8_bytes(
                                                &response_text,
                                                max_text,
                                            ),
                                            tool_call_cmd,
                                        }
                                    }
                                    Err(err) => IpcResponsePacket {
                                        request_id: ctrl.request_id,
                                        tokens_generated: 0,
                                        reflection_turns: 0,
                                        tainted: ctrl.tainted,
                                        text_utf8: truncate_utf8_bytes(
                                            &format!("ERROR: {err}"),
                                            IPC_PACKET_MAX_BYTES - 48,
                                        ),
                                        tool_call_cmd: None,
                                    },
                                }
                            }
                        },
                        Err(e) => IpcResponsePacket {
                            request_id: 0,
                            tokens_generated: 0,
                            reflection_turns: 0,
                            tainted: true,
                            text_utf8: format!("ERROR: invalid DHCT control packet: {e}"),
                            tool_call_cmd: None,
                        },
                    }
                } else {
                    IpcResponsePacket {
                        request_id: 0,
                        tokens_generated: 0,
                        reflection_turns: 0,
                        tainted: true,
                        text_utf8: "ERROR: unrecognized IPC packet magic".to_owned(),
                        tool_call_cmd: None,
                    }
                };

                let resp_wire = encode_response_packet(&resp_pkt)?;
                ipc_ring
                    .daemon_publish_response(msg.slot_idx, msg.epoch, &resp_wire)
                    .map_err(|e| format!("failed to publish IPC response: {e}"))?;
                drop(_long_op_guard);

                if stop_requested {
                    ipc_ring.request_shutdown();
                }

                if let Some(limit) = config.max_requests {
                    if requests_served >= limit {
                        stop_requested = true;
                        ipc_ring.request_shutdown();
                    }
                }
            }
            Ok(None) => {
                if ipc_ring.shutdown_requested() {
                    stop_requested = true;
                } else {
                    std::thread::sleep(Duration::from_micros(200));
                }
            }
            Err(_) => {}
        }
    }

    drop(watchdog);
    let _ = sd_notify_state("STOPPING=1");

    let (hot_evals, cold_evals, vision_loaded, ring_killed, sleep_epoch, sleep_slots, sleep_hits) =
        match &slot {
            DaemonRuntimeSlot::NativeHetero { engine, .. } => {
                let st = engine.sleep_bank_telemetry();
                (
                    engine.total_hot_expert_evals(),
                    engine.total_cold_expert_evals(),
                    engine.has_vision_encoder(),
                    engine.sensory_ring().is_killed(),
                    st.generation_epoch,
                    st.active_slots,
                    st.total_sleep_micro_expert_hits,
                )
            }
            _ => (0, 0, false, false, 0, 0, 0),
        };
    Ok(ResidentDaemonSummary {
        uptime_ms: start_time.elapsed().as_millis() as u64,
        requests_served,
        hot_expert_evals: hot_evals,
        cold_expert_evals: cold_evals,
        sentinel_suppressed_frames: sentinel.static_suppressed_frames(),
        sentinel_wakeup_frames: sentinel.surprise_wakeup_frames(),
        sensory_killed: sensory_killed || sentinel.is_killed() || ring_killed,
        vision_loaded,
        sleep_epoch,
        sleep_active_slots: sleep_slots,
        sleep_hits,
        gate_actions_dispatched,
        gate_rollbacks_triggered,
        gate_challenges_issued,
        sleep_anchors_recorded: sleep_coord.total_anchors_recorded(),
    })
}

/// Client helper: send an [`IpcControlPacket`] over `MAP_SHARED` `SharedIpcRing` and decode
/// the verified [`IpcResponsePacket`].
pub fn send_control_over_shared_ipc(
    ipc_ring_path: &Path,
    pkt: &IpcControlPacket,
    timeout: Duration,
) -> Result<(IpcResponsePacket, f64), String> {
    let t0 = Instant::now();
    let ring = SharedIpcRing::open_client(ipc_ring_path, DEFAULT_SHARED_RING_SLOTS)
        .map_err(|e| format!("failed to attach to SharedIpcRing '{}': {e}", ipc_ring_path.display()))?;
    let mut wire = [0u8; IPC_PACKET_MAX_BYTES];
    let n = pkt
        .encode_into(&mut wire)
        .map_err(|e| format!("IpcControlPacket encode failed: {e}"))?;
    let cid = next_logical_ipc_client_id();
    let resp_bytes = ring
        .client_round_trip(&wire[..n], cid, timeout)
        .map_err(|e| format!("SharedIpcRing round-trip failed: {e}"))?;
    let resp = IpcResponsePacket::decode_from(&resp_bytes)
        .map_err(|e| format!("IpcResponsePacket decode failed: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((resp, elapsed_ms))
}

/// Client helper: send an [`IpcPromptPacket`] (`<= 4 KiB`) over `MAP_SHARED` `SharedIpcRing`.
pub fn send_prompt_over_shared_ipc(
    ipc_ring_path: &Path,
    pkt: &IpcPromptPacket,
    timeout: Duration,
) -> Result<(IpcResponsePacket, f64), String> {
    let t0 = Instant::now();
    let ring = SharedIpcRing::open_client(ipc_ring_path, DEFAULT_SHARED_RING_SLOTS)
        .map_err(|e| format!("failed to attach to SharedIpcRing '{}': {e}", ipc_ring_path.display()))?;
    let mut wire = [0u8; IPC_PACKET_MAX_BYTES];
    let n = pkt
        .encode_into(&mut wire)
        .map_err(|e| format!("IpcPromptPacket encode failed: {e}"))?;
    let cid = next_logical_ipc_client_id();
    let resp_bytes = ring
        .client_round_trip(&wire[..n], cid, timeout)
        .map_err(|e| format!("SharedIpcRing round-trip failed: {e}"))?;
    let resp = IpcResponsePacket::decode_from(&resp_bytes)
        .map_err(|e| format!("IpcResponsePacket decode failed: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((resp, elapsed_ms))
}

/// Client helper: send a high-capacity framed [`IpcLargePromptPayload`] (`<= 4 MiB`) over
/// `MAP_SHARED` `SharedIpcRing` using `DHFR` frames and reassemble [`IpcLargeResponsePayload`].
pub fn send_large_prompt_over_shared_ipc(
    ipc_ring_path: &Path,
    payload: &IpcLargePromptPayload,
    timeout: Duration,
) -> Result<(IpcLargeResponsePayload, f64), String> {
    let t0 = Instant::now();
    let ring = SharedIpcRing::open_client(ipc_ring_path, DEFAULT_SHARED_RING_SLOTS)
        .map_err(|e| format!("failed to attach to SharedIpcRing '{}': {e}", ipc_ring_path.display()))?;
    let mut non_stream = payload.clone();
    non_stream.stream = false;
    let raw = non_stream
        .encode_bytes()
        .map_err(|e| format!("IpcLargePromptPayload encode failed: {e}"))?;
    let flags = if non_stream.tainted {
        IPC_FRAME_FLAG_TAINTED
    } else {
        0
    };
    let frames = encode_message_frames(non_stream.request_id, IpcFrameKind::Prompt, flags, &raw)
        .map_err(|e| format!("encode_message_frames failed: {e}"))?;

    // Per-request logical client_id prevents same-gateway self-quota Busy429 while sharing `cid`
    // across all frames of this request so DHFR reassembly keys `(cid, msg_id)` match 100%!
    let cid = next_logical_ipc_client_id();
    let mut final_resp_bytes = Vec::new();
    for (idx, frame) in frames.iter().enumerate() {
        let wire = encode_frame_packet(frame)?;
        let resp_bytes = ring
            .client_round_trip(&wire, cid, timeout)
            .map_err(|e| format!("SharedIpcRing DHFR frame {idx} failed: {e}"))?;
        if idx + 1 < frames.len() {
            let ack = IpcResponsePacket::decode_from(&resp_bytes)
                .map_err(|e| format!("DHFR frame {idx} ACK decode failed: {e}"))?;
            if ack.text_utf8.starts_with("ERROR:") {
                return Err(ack.text_utf8);
            }
        } else {
            final_resp_bytes = resp_bytes;
        }
    }

    if peek_ipc_magic(&final_resp_bytes).ok() != Some(IPC_FRAME_MAGIC) {
        if let Ok(err_pkt) = IpcResponsePacket::decode_from(&final_resp_bytes) {
            return Err(err_pkt.text_utf8);
        }
        return Err("expected DHFR framed response from saebyeokd".to_owned());
    }

    let first_frame = IpcFramePacket::decode_from(&final_resp_bytes)
        .map_err(|e| format!("decode response DHFR frame 0 failed: {e}"))?;
    let mut assembler = IpcFrameAssembler::new(non_stream.request_id, IpcFrameKind::Response);
    let mut complete = assembler
        .push_frame(&first_frame)
        .map_err(|e| format!("response frame 0 reassembly failed: {e}"))?;

    while !complete {
        let pull_frames = encode_message_frames(
            non_stream.request_id,
            IpcFrameKind::Control,
            0,
            b"NEXT",
        )
        .map_err(|e| format!("encode NEXT control frame failed: {e}"))?;
        let first_pull = pull_frames
            .first()
            .ok_or_else(|| "encode_message_frames(NEXT) returned 0 frames".to_owned())?;
        let pull_wire = encode_frame_packet(first_pull)?;
        let next_bytes = ring
            .client_round_trip(&pull_wire, cid, timeout)
            .map_err(|e| format!("SharedIpcRing DHFR pull NEXT failed: {e}"))?;
        let next_frame = IpcFramePacket::decode_from(&next_bytes)
            .map_err(|e| format!("decode response DHFR frame failed: {e}"))?;
        complete = assembler
            .push_frame(&next_frame)
            .map_err(|e| format!("response frame reassembly failed: {e}"))?;
    }

    let (_, assembled) = assembler
        .finish()
        .map_err(|e| format!("response assembler finish failed: {e}"))?;
    let resp = IpcLargeResponsePayload::decode_bytes(&assembled)
        .map_err(|e| format!("IpcLargeResponsePayload decode failed: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((resp, elapsed_ms))
}

/// Client helper: send a streaming framed [`IpcLargePromptPayload`] (`<= 4 MiB`, `stream: true`)
/// over `MAP_SHARED` `SharedIpcRing`, invoking `on_delta` on each live `DHST` token delta packet.
/// Returning `false` from `on_delta` immediately signals `SLOT_OFF_CANCEL_EPOCH` to `saebyeokd`.
pub fn send_large_prompt_stream_over_shared_ipc<F>(
    ipc_ring_path: &Path,
    payload: &IpcLargePromptPayload,
    timeout: Duration,
    on_delta: F,
) -> Result<(), String>
where
    F: FnMut(&IpcStreamDeltaPacket) -> bool,
{
    send_large_prompt_stream_over_shared_ipc_cancellable(
        ipc_ring_path,
        payload,
        timeout,
        None,
        on_delta,
    )
}

/// Client helper with asynchronous `< 50 ms` out-of-band cancellation (`cancel_flag`):
/// when `cancel_flag` becomes `true` (e.g. HTTP client disconnect during a long prefill or decode),
/// immediately writes `req_epoch` into `SLOT_OFF_CANCEL_EPOCH` on the active shared slot and exits.
pub fn send_large_prompt_stream_over_shared_ipc_cancellable<F>(
    ipc_ring_path: &std::path::Path,
    payload: &saebyeok_contract::IpcLargePromptPayload,
    timeout: std::time::Duration,
    cancel_flag: Option<&std::sync::atomic::AtomicBool>,
    mut on_delta: F,
) -> Result<(), String>
where
    F: FnMut(&saebyeok_contract::IpcStreamDeltaPacket) -> bool,
{
    if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
        return Ok(());
    }
    let ring = SharedIpcRing::open_client(ipc_ring_path, DEFAULT_SHARED_RING_SLOTS)
        .map_err(|e| format!("failed to attach to SharedIpcRing '{}': {e}", ipc_ring_path.display()))?;
    let mut stream_payload = payload.clone();
    stream_payload.stream = true;
    let raw = stream_payload
        .encode_bytes()
        .map_err(|e| format!("IpcLargePromptPayload encode failed: {e}"))?;
    let flags = if stream_payload.tainted {
        IPC_FRAME_FLAG_TAINTED
    } else {
        0
    };
    let frames = encode_message_frames(stream_payload.request_id, IpcFrameKind::Prompt, flags, &raw)
        .map_err(|e| format!("encode_message_frames failed: {e}"))?;

    let cid = next_logical_ipc_client_id();
    for (idx, frame) in frames[..frames.len().saturating_sub(1)].iter().enumerate() {
        if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
            return Ok(());
        }
        let wire = encode_frame_packet(frame)?;
        let resp_bytes = ring
            .client_round_trip(&wire, cid, timeout)
            .map_err(|e| format!("SharedIpcRing DHFR stream frame {idx} failed: {e}"))?;
        let ack = IpcResponsePacket::decode_from(&resp_bytes)
            .map_err(|e| format!("DHFR stream frame {idx} ACK decode failed: {e}"))?;
        if ack.text_utf8.starts_with("ERROR:") {
            return Err(ack.text_utf8);
        }
    }

    let last_frame = frames
        .last()
        .ok_or_else(|| "encode_message_frames produced 0 frames".to_owned())?;
    let last_wire = encode_frame_packet(last_frame)?;
    ring.client_stream_round_trip_cancellable(
        &last_wire,
        cid,
        timeout,
        cancel_flag,
        |pkt_bytes| {
            if peek_ipc_magic(pkt_bytes).ok() != Some(IPC_STREAM_CHUNK_MAGIC) {
                return Err(IpcError::IntegrityFailure(
                    "expected DHST stream packet from saebyeokd".to_owned(),
                ));
            }
            let delta = IpcStreamDeltaPacket::decode_from(pkt_bytes)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
            let keep = on_delta(&delta);
            if delta.is_final {
                Ok(StreamClientAction::Done)
            } else if !keep {
                Ok(StreamClientAction::Cancel)
            } else {
                Ok(StreamClientAction::Continue)
            }
        },
    )
    .map_err(|e| format!("SharedIpcRing streaming round-trip failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_ipc_frame_state_enforces_entry_cap_byte_cap_and_30s_ttl() {
        let t0 = Instant::now();
        let mut st = BoundedIpcFrameState::default_bounded();

        // 1. Entry cap (<= 8 concurrent incomplete frame assemblers): 9th fails closed!
        let two_frame_payload = vec![b'A'; 5000];
        for id in 1..=8u64 {
            let frames = encode_message_frames(id, IpcFrameKind::Prompt, 0, &two_frame_payload)
                .expect("encode 2-frame msg");
            assert!(frames.len() >= 2);
            let res = st
                .push_prompt_frame((100, id), &frames[0], t0)
                .expect("first 8 incomplete assemblers must be accepted");
            assert!(res.is_none());
        }
        assert_eq!(st.frame_assemblers.len(), 8);
        let overflow_frames =
            encode_message_frames(9, IpcFrameKind::Prompt, 0, &two_frame_payload)
                .expect("encode 9th");
        let err = st
            .push_prompt_frame((100, 9), &overflow_frames[0], t0)
            .expect_err("9th concurrent assembler must fail closed");
        assert!(err.contains("capacity saturated"), "got: {err}");
        assert_eq!(st.frame_assemblers.len(), 8);

        // 2. TTL eviction (30 s): at t0 + 29s entries remain; at t0 + 30s all stale entries evict!
        assert_eq!(st.evict_expired(t0 + Duration::from_secs(29)), 0);
        assert_eq!(st.frame_assemblers.len(), 8);
        let evicted = st.evict_expired(t0 + Duration::from_secs(30));
        assert_eq!(evicted, 8);
        assert_eq!(st.frame_assemblers.len(), 0);
        assert_eq!(st.total_buffered_bytes(), 0);

        // 3. Total byte cap (<= 16 MiB): test with tight 8 KiB byte cap to keep test instant.
        let mut st_small = BoundedIpcFrameState::new(8, 8192, Duration::from_secs(30));
        let f1 = encode_message_frames(1, IpcFrameKind::Prompt, 0, &vec![b'X'; 6000]).unwrap();
        let f2 = encode_message_frames(2, IpcFrameKind::Prompt, 0, &vec![b'Y'; 6000]).unwrap();
        let f3 = encode_message_frames(3, IpcFrameKind::Prompt, 0, &vec![b'Z'; 6000]).unwrap();
        assert!(st_small.push_prompt_frame((1, 1), &f1[0], t0).unwrap().is_none());
        assert!(st_small.push_prompt_frame((1, 2), &f2[0], t0).unwrap().is_none());
        // 2 * ~4064 B = 8128 B <= 8192 B; 3rd pushes > 8192 B and must fail closed!
        let byte_err = st_small
            .push_prompt_frame((1, 3), &f3[0], t0)
            .expect_err("byte cap overflow must fail closed");
        assert!(byte_err.contains("byte limit exceeded"), "got: {byte_err}");
        assert!(st_small.total_buffered_bytes() <= 8192);

        // 4. Pending response frames: max <= 8 entries (oldest evicted), byte cap enforced, 30 s TTL.
        let mut st_resp = BoundedIpcFrameState::default_bounded();
        for id in 1..=10u64 {
            let mut q = VecDeque::new();
            q.push_back(vec![id as u8; 1024]);
            st_resp
                .queue_pending_response((200, id), q, t0 + Duration::from_millis(id * 10))
                .expect("queue pending response");
        }
        assert_eq!(st_resp.pending_resp_frames.len(), 8);
        // Oldest 2 (id 1, 2) must have been evicted; id 3..=10 remain.
        assert!(st_resp.pop_pending_response((200, 1), t0 + Duration::from_secs(1)).is_none());
        assert!(st_resp.pop_pending_response((200, 2), t0 + Duration::from_secs(1)).is_none());
        assert!(st_resp.pop_pending_response((200, 10), t0 + Duration::from_secs(1)).is_some());
        // At t0 + 31 s, all remaining stale pending response queues expire cleanly.
        let evicted_resp = st_resp.evict_expired(t0 + Duration::from_secs(31));
        assert_eq!(evicted_resp, 7);
        assert_eq!(st_resp.pending_resp_frames.len(), 0);
        assert_eq!(st_resp.total_buffered_bytes(), 0);
    }

    #[test]
    fn atomic_hot_swap_preserves_loaded_slot_on_preflight_and_payload_failures() {
        use saebyeok_slab::{
            emit_synthetic_dense_hf_fixture, import_huggingface_model, UniversalImportOptions,
            DEFAULT_HOT_FILENAME,
        };

        let base_tmp = std::env::temp_dir().join(format!(
            "saebyeokd_atomic_hotswap_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let hf_src = base_tmp.join("hf_dense_src");
        let model_a = base_tmp.join("model_a_good");
        let model_bad_crc = base_tmp.join("model_bad_header_crc");
        let model_bad_payload = base_tmp.join("model_bad_payload_crc");
        let model_b = base_tmp.join("model_b_good");

        emit_synthetic_dense_hf_fixture(&hf_src, false).expect("emit dense fixture");
        import_huggingface_model(&hf_src, &model_a, UniversalImportOptions::default())
            .expect("import model_a");
        import_huggingface_model(&hf_src, &model_bad_crc, UniversalImportOptions::default())
            .expect("import model_bad_crc");
        import_huggingface_model(
            &hf_src,
            &model_bad_payload,
            UniversalImportOptions::default(),
        )
        .expect("import model_bad_payload");
        import_huggingface_model(&hf_src, &model_b, UniversalImportOptions::default())
            .expect("import model_b");

        // Corrupt header byte in `model_bad_crc/model.saebyeok-hot` (fails Stage 1 preflight).
        let bad_hot_hdr = model_bad_crc.join(DEFAULT_HOT_FILENAME);
        let mut raw_hdr = fs::read(&bad_hot_hdr).expect("read bad_crc hot");
        raw_hdr[16] ^= 0xFF;
        fs::write(&bad_hot_hdr, &raw_hdr).expect("write bad_crc hot");

        // Corrupt last payload byte in `model_bad_payload/model.saebyeok-hot` (passes header
        // preflight, fails tensor payload CRC during Stage 2 make-before-break load).
        let bad_hot_pay = model_bad_payload.join(DEFAULT_HOT_FILENAME);
        let mut raw_pay = fs::read(&bad_hot_pay).expect("read bad_payload hot");
        let last_idx = raw_pay.len() - 1;
        raw_pay[last_idx] ^= 0xFF;
        fs::write(&bad_hot_pay, &raw_pay).expect("write bad_payload hot");

        let cfg = ResidentDaemonConfig {
            model_dir: model_a.clone(),
            ipc_ring_path: base_tmp.join("ipc.ring"),
            num_slots: 4,
            prefer_sim: true,
            max_seq_len: 32,
            vram_headroom_pct: 12.0,
            ..ResidentDaemonConfig::default()
        };

        let mut slot =
            load_native_runtime_slot(&model_a, true, 32, 12.0, None).expect("load model_a");
        let mut sleep_coord =
            build_sleep_coordinator_for_slot(&slot, &model_a).expect("sleep_coord");
        let leases = VramLeaseTable::new();

        // 1. Missing directory must NOT drop `model_a` to `Unloaded`.
        let err_missing = perform_atomic_hot_swap(
            &mut slot,
            &base_tmp.join("nonexistent_dir").to_string_lossy(),
            &cfg,
            12.0,
            &leases,
            &mut sleep_coord,
            &model_a,
        );
        assert!(err_missing.starts_with("ERROR:"), "got: {err_missing}");
        assert!(
            matches!(&slot, DaemonRuntimeSlot::NativeComposable { model_id, .. } if model_id == "model_a_good"),
            "active model must stay loaded on missing dir"
        );

        // 2. Corrupted DHHOT002 header CRC32C must fail preflight and preserve `model_a`.
        let err_crc = perform_atomic_hot_swap(
            &mut slot,
            &model_bad_crc.to_string_lossy(),
            &cfg,
            12.0,
            &leases,
            &mut sleep_coord,
            &model_a,
        );
        assert!(err_crc.starts_with("ERROR:"), "got: {err_crc}");
        assert!(
            matches!(&slot, DaemonRuntimeSlot::NativeComposable { model_id, .. } if model_id == "model_a_good"),
            "active model must stay loaded on header CRC failure"
        );

        // 3. Corrupted tensor payload CRC32C must fail Stage 2 make-before-break and preserve `model_a`.
        let err_payload = perform_atomic_hot_swap(
            &mut slot,
            &model_bad_payload.to_string_lossy(),
            &cfg,
            12.0,
            &leases,
            &mut sleep_coord,
            &model_a,
        );
        assert!(err_payload.starts_with("ERROR:"), "got: {err_payload}");
        assert!(
            matches!(&slot, DaemonRuntimeSlot::NativeComposable { model_id, .. } if model_id == "model_a_good"),
            "active model must stay loaded on payload CRC failure"
        );

        // 4. Stage 3 tight-VRAM break-before-make fallback automatically rolls back to `model_a`
        //    if the replacement model fails mid-load, keeping the daemon loaded!
        let err_stage3_rb = execute_break_before_make_with_rollback(
            &mut slot,
            &model_bad_payload,
            &model_bad_payload.to_string_lossy(),
            &cfg,
            12.0,
            &leases,
            &mut sleep_coord,
            &model_a,
        );
        assert!(
            err_stage3_rb.starts_with("ERROR:")
                && err_stage3_rb.contains("state=rolled_back_to_previous"),
            "got: {err_stage3_rb}"
        );
        assert!(
            matches!(&slot, DaemonRuntimeSlot::NativeComposable { model_id, .. } if model_id == "model_a_good"),
            "Stage 3 auto-rollback must restore model_a_good"
        );

        // 5. Valid `model_b_good` swaps atomically!
        let ok_swap = perform_atomic_hot_swap(
            &mut slot,
            &model_b.to_string_lossy(),
            &cfg,
            12.0,
            &leases,
            &mut sleep_coord,
            &model_a,
        );
        assert!(
            ok_swap.contains("\"swapped\":true") && ok_swap.contains("model_b_good"),
            "got: {ok_swap}"
        );
        assert!(
            matches!(&slot, DaemonRuntimeSlot::NativeComposable { model_id, .. } if model_id == "model_b_good"),
            "slot must now hold model_b_good"
        );

        drop(slot);
        let _ = fs::remove_dir_all(&base_tmp);
    }
}
