// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Air-gapped native `InferenceBackendPort` adapter (`docs/INVARIANTS.md` Clause 19;
//! `#![forbid(unsafe_code)]`, zero network sockets):
//! - [`NativeSaebyeokBackend`]: wraps `HeterogeneousInferenceEngine` (`DHHOT002` v2 `Qwen3.6` fast
//!   path, zero regression) AND `ComposableV3Engine` (`DHHOT002` v3 `GQA Dense` & `Qwen4` `HC4` +
//!   `QSA` + `DHPLE001` `PleDirectStore` + `1L MTP` + `HybridSamMtpGate`).

use std::env;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant};

use saebyeok_contract::{ChatTemplateKind, KvQuantMode, ModelArchSpec, TurnTimingsReport};
use saebyeok_core::{
    format_multiturn_chatml_messages, parse_structured_tool_calls_with_policy,
    split_thinking_and_content, BackendCapabilities, BackendChatMessage, BackendChatRole,
    BackendError, BackendFinishReason, BackendInferRequest, BackendInferResponse, BackendKind,
    BackendToolDef, ExtendedSamplingParams, InferenceBackendPort, ModelDescriptor, RgbImage,
    StreamTokenChunk, ToolChoicePolicy, MIN_VRAM_HEADROOM_PCT,
};
use saebyeok_slab::with_scoped_ple_budget_cap_mib;

use crate::composable_engine::{ComposableV3Telemetry, UnifiedComposableEngine};
use crate::inference::{
    read_host_meminfo_mib, BackgroundReclaimReport, HeterogeneousInferenceEngine, PromptTurnOptions,
};
use crate::lm_head_lora::LmHeadLoraAdapter;

/// Primary environment variable for optional `lm_head` LoRA adapter auto-attach on native load.
pub const DEFAULT_LM_HEAD_LORA_ENV: &str = "SAEBYEOK_LM_HEAD_LORA";

/// Legacy environment variable fallback for optional `lm_head` LoRA adapter auto-attach.
pub const LEGACY_LM_HEAD_LORA_ENV: &str = "DAEHAN_LM_HEAD_LORA";

fn resolve_env_lm_head_lora_path() -> Option<PathBuf> {
    env::var(DEFAULT_LM_HEAD_LORA_ENV)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| {
            env::var(LEGACY_LM_HEAD_LORA_ENV)
                .ok()
                .filter(|v| !v.trim().is_empty())
        })
        .map(|v| PathBuf::from(v.trim()))
}

fn sanitize_backend_internal_err(raw: String) -> String {
    let low = raw.to_ascii_lowercase();
    let has_path = low.contains(".saebyeok-slab")
        || low.contains(".saebyeok-hot")
        || low.contains(".daehan-slab")
        || low.contains(".daehan-hot")
        || raw.contains("\\\\")
        || raw.as_bytes().windows(3).any(|w| {
            w[0].is_ascii_alphabetic() && w[1] == b':' && matches!(w[2], b'\\' | b'/')
        })
        || [
            "/home/", "/root/", "/var/", "/tmp/", "/etc/", "/mnt/", "/opt/", "/usr/", "/users/",
            "/data/",
        ]
        .iter()
        .any(|p| low.contains(p));
    if has_path {
        eprintln!("[saebyeokd backend masked error] {raw}");
        "internal backend error; check daemon logs for details".to_owned()
    } else {
        raw
    }
}

/// Format multi-turn chat messages according to the model's [`ChatTemplateKind`].
#[must_use]
pub fn format_messages_for_template(
    template: ChatTemplateKind,
    messages: &[BackendChatMessage],
) -> (Option<String>, String) {
    match template {
        ChatTemplateKind::Qwen | ChatTemplateKind::ChatMl => {
            format_multiturn_chatml_messages(messages)
        }
        ChatTemplateKind::Llama3 => {
            let mut out = String::new();
            for m in messages {
                out.push_str("<|start_header_id|>");
                out.push_str(m.role.as_str());
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&m.content);
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            (None, out)
        }
        ChatTemplateKind::Gemma => {
            let mut out = String::new();
            for m in messages {
                let role_lbl = match m.role {
                    BackendChatRole::Assistant => "model",
                    _ => "user",
                };
                out.push_str("<start_of_turn>");
                out.push_str(role_lbl);
                out.push('\n');
                out.push_str(&m.content);
                out.push_str("<end_of_turn>\n");
            }
            out.push_str("<start_of_turn>model\n");
            (None, out)
        }
        ChatTemplateKind::Raw => {
            let joined = messages
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            (None, joined)
        }
    }
}

#[must_use]
pub fn build_tools_system_prompt(
    existing_sys: Option<String>,
    tools: &[BackendToolDef],
    tool_choice: &ToolChoicePolicy,
) -> Option<String> {
    if matches!(tool_choice, ToolChoicePolicy::None) || tools.is_empty() {
        return existing_sys;
    }
    let mut block = String::from(
        "You have access to the following tools. To invoke a tool, emit <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>:\n",
    );
    for t in tools {
        block.push_str("- ");
        block.push_str(&t.name);
        if !t.description.trim().is_empty() {
            block.push_str(": ");
            block.push_str(t.description.trim());
        }
        let params = if t.parameters_json.trim().is_empty() {
            "{}"
        } else {
            t.parameters_json.trim()
        };
        block.push_str(" | parameters=");
        block.push_str(params);
        block.push('\n');
    }
    match tool_choice {
        ToolChoicePolicy::Required => {
            block.push_str("You MUST invoke at least one of the declared tools above via <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>.\n");
        }
        ToolChoicePolicy::Named(name) => {
            let trimmed = name.trim();
            block.push_str("You MUST invoke the tool \"");
            block.push_str(trimmed);
            block.push_str("\" via <tool_call>{\"name\":\"");
            block.push_str(trimmed);
            block.push_str("\",\"arguments\":{...}}</tool_call>.\n");
        }
        ToolChoicePolicy::Auto | ToolChoicePolicy::None => {}
    }
    match existing_sys {
        Some(mut sys) => {
            if !sys.is_empty() {
                sys.push('\n');
            }
            sys.push_str(&block);
            Some(sys)
        }
        None => Some(block),
    }
}

/// Native SAEBYEOK adapter implementing [`InferenceBackendPort`] through the single converged
/// [`UnifiedComposableEngine`] (`DHHOT002` v2 `Qwen3.6`, `DHHOT002` v3 `Qwen4` MoE with GPU fused
/// `LmHead` LoRA + `HC4` `M=2..4`, and `DHHOT002` v3 `GQA Dense`).
///
/// Metadata (`list_models`, `capabilities`, `health_check`) is served lock-free / `RwLock`-only so
/// concurrent `/v1/models` and `/v1/health` requests NEVER block behind an active generation.
pub struct NativeSaebyeokBackend {
    model_id: RwLock<String>,
    descriptor: RwLock<Option<ModelDescriptor>>,
    last_model_dir: RwLock<Option<PathBuf>>,
    configured_lora_path: RwLock<Option<PathBuf>>,
    is_loaded: AtomicBool,
    prefer_sim: bool,
    max_seq_len: usize,
    vram_headroom_pct: f64,
    ple_cache_mib: Option<f64>,
    kv_quant_mode: RwLock<KvQuantMode>,
    last_turn_timings: RwLock<TurnTimingsReport>,
    last_kv_free_pct: RwLock<f32>,
    boot_instant: Instant,
    active_turns: AtomicUsize,
    turn_epoch: AtomicU64,
    last_activity_mono_ms: AtomicU64,
    idle_reclaim_events: AtomicU64,
    inner: Mutex<Option<UnifiedComposableEngine>>,
}

struct ActiveTurnActivityGuard<'a> {
    backend: &'a NativeSaebyeokBackend,
}

impl Drop for ActiveTurnActivityGuard<'_> {
    fn drop(&mut self) {
        self.backend.record_activity_now();
        self.backend.turn_epoch.fetch_add(1, Ordering::AcqRel);
        self.backend.active_turns.fetch_sub(1, Ordering::AcqRel);
    }
}

impl NativeSaebyeokBackend {
    /// Wrap an already-loaded [`HeterogeneousInferenceEngine`] inside [`UnifiedComposableEngine`].
    #[must_use]
    pub fn from_qwen36_engine(
        model_id: impl Into<String>,
        engine: HeterogeneousInferenceEngine,
        max_context_tokens: u32,
    ) -> Self {
        let id = model_id.into();
        let headroom = engine.vram_headroom_pct();
        let ple_cap = engine.ple_cache_mib_cap();
        let mut unified = UnifiedComposableEngine::from_heterogeneous(
            id.clone(),
            PathBuf::new(),
            engine,
            max_context_tokens as usize,
        );
        let env_lora = resolve_env_lm_head_lora_path();
        if !unified.has_lm_head_lora() {
            if let Some(ref lp) = env_lora {
                let _ = unified.load_lm_head_lora(lp);
            }
        }
        let desc = unified.descriptor().clone();
        Self {
            model_id: RwLock::new(id),
            descriptor: RwLock::new(Some(desc)),
            last_model_dir: RwLock::new(None),
            configured_lora_path: RwLock::new(env_lora),
            is_loaded: AtomicBool::new(true),
            prefer_sim: false,
            max_seq_len: max_context_tokens as usize,
            vram_headroom_pct: headroom,
            ple_cache_mib: ple_cap,
            kv_quant_mode: RwLock::new(KvQuantMode::RhtInt8),
            last_turn_timings: RwLock::new(TurnTimingsReport::default()),
            last_kv_free_pct: RwLock::new(100.0),
            boot_instant: Instant::now(),
            active_turns: AtomicUsize::new(0),
            turn_epoch: AtomicU64::new(1),
            last_activity_mono_ms: AtomicU64::new(0),
            idle_reclaim_events: AtomicU64::new(0),
            inner: Mutex::new(Some(unified)),
        }
    }

    /// Auto-detect `DHHOT002` ABI version (`2` vs `3`) in `model_dir` and load
    /// [`UnifiedComposableEngine`] cleanly with default `>= 12%` free-VRAM headroom.
    pub fn load(model_dir: &Path, prefer_sim: bool, max_seq_len: usize) -> Result<Self, String> {
        Self::load_with_headroom(model_dir, prefer_sim, max_seq_len, MIN_VRAM_HEADROOM_PCT)
    }

    /// Load with explicit `--vram-headroom-pct` floor (`>= 12.0`).
    pub fn load_with_headroom(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
    ) -> Result<Self, String> {
        Self::load_with_options(
            model_dir,
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            KvQuantMode::RhtInt8,
        )
    }

    /// Load with explicit proportional VRAM headroom floor and [`KvQuantMode`] (`rht_int8` | `f32`).
    pub fn load_with_options(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
        kv_quant_mode: KvQuantMode,
    ) -> Result<Self, String> {
        Self::load_with_runtime_options(
            model_dir,
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            kv_quant_mode,
            None,
        )
    }

    /// Load with explicit VRAM headroom floor, [`KvQuantMode`], and optional `--ple-cache-mib` cap.
    /// Automatically attaches `SAEBYEOK_LM_HEAD_LORA` (falling back to `DAEHAN_LM_HEAD_LORA`) if set.
    pub fn load_with_runtime_options(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
        kv_quant_mode: KvQuantMode,
        ple_cache_mib: Option<f64>,
    ) -> Result<Self, String> {
        if let Some(cap) = ple_cache_mib {
            if !cap.is_finite() || cap < 0.0 {
                return Err(format!("invalid ple_cache_mib '{cap}': must be finite and >= 0"));
            }
        }
        let _ple_cap_guard = ple_cache_mib.map(|c| with_scoped_ple_budget_cap_mib(Some(c)));
        let mut unified = UnifiedComposableEngine::load_with_headroom_kv_quant_and_ple_cap(
            model_dir,
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            kv_quant_mode,
            ple_cache_mib,
        )?;
        let env_lora = resolve_env_lm_head_lora_path();
        if let Some(ref lora_path) = env_lora {
            unified.load_lm_head_lora(lora_path)?;
        }
        let active_kv = unified.kv_quant_mode();
        let dir_id = unified.model_id().to_owned();
        let descriptor = unified.descriptor().clone();
        Ok(Self {
            model_id: RwLock::new(dir_id),
            descriptor: RwLock::new(Some(descriptor)),
            last_model_dir: RwLock::new(Some(model_dir.to_path_buf())),
            configured_lora_path: RwLock::new(env_lora),
            is_loaded: AtomicBool::new(true),
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            ple_cache_mib,
            kv_quant_mode: RwLock::new(active_kv),
            last_turn_timings: RwLock::new(TurnTimingsReport::default()),
            last_kv_free_pct: RwLock::new(100.0),
            boot_instant: Instant::now(),
            active_turns: AtomicUsize::new(0),
            turn_epoch: AtomicU64::new(1),
            last_activity_mono_ms: AtomicU64::new(0),
            idle_reclaim_events: AtomicU64::new(0),
            inner: Mutex::new(Some(unified)),
        })
    }

    #[inline]
    fn record_activity_now(&self) {
        let ms = self
            .boot_instant
            .elapsed()
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        self.last_activity_mono_ms.store(ms, Ordering::Release);
    }

    #[must_use]
    pub const fn ple_cache_mib(&self) -> Option<f64> {
        self.ple_cache_mib
    }

    #[must_use]
    pub fn ple_cache_allocated_bytes(&self) -> usize {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(UnifiedComposableEngine::ple_cache_allocated_bytes))
            .unwrap_or(0)
    }

    #[must_use]
    pub fn active_turns(&self) -> usize {
        self.active_turns.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn turn_epoch(&self) -> u64 {
        self.turn_epoch.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn elapsed_since_last_activity(&self) -> Duration {
        let now_ms = self
            .boot_instant
            .elapsed()
            .as_millis()
            .min(u128::from(u64::MAX)) as u64;
        let last_ms = self.last_activity_mono_ms.load(Ordering::Acquire);
        Duration::from_millis(now_ms.saturating_sub(last_ms))
    }

    #[must_use]
    pub fn idle_reclaim_events(&self) -> u64 {
        self.idle_reclaim_events.load(Ordering::Acquire)
    }

    pub fn record_idle_reclaim_event(&self) -> u64 {
        self.idle_reclaim_events.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Explicitly reclaim dynamic VRAM VQ chunks, cold `DHSLAB02` mmap page cache (`MADV_DONTNEED`),
    /// prefix cache, and `DHPLE001` RAM cache (`POST /v1/reclaim`).
    pub fn reclaim_memory(&self) -> Result<BackgroundReclaimReport, BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        match guard.as_mut() {
            Some(eng) => eng
                .reclaim_memory_now()
                .map_err(|e| BackendError::InferenceFailed(sanitize_backend_internal_err(e))),
            None => Ok(BackgroundReclaimReport {
                triggered: false,
                reason: "unloaded",
                mem_available_mib: read_host_meminfo_mib().1,
                ..BackgroundReclaimReport::default()
            }),
        }
    }

    /// Lightweight idle page-cache drop: reclaims ONLY cold `DHSLAB02` file-backed mmap pages via
    /// `MADV_DONTNEED` without evicting warm GPU VQ/MTP chunks, prefix snapshots, or `DHPLE001` RAM slots.
    pub fn reclaim_cold_slab_pages(&self) -> Result<BackgroundReclaimReport, BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        match guard.as_mut() {
            Some(eng) => eng
                .reclaim_cold_slab_pages()
                .map_err(|e| BackendError::InferenceFailed(sanitize_backend_internal_err(e))),
            None => Ok(BackgroundReclaimReport {
                triggered: false,
                reason: "unloaded",
                mem_available_mib: read_host_meminfo_mib().1,
                ..BackgroundReclaimReport::default()
            }),
        }
    }

    /// Load and attach a PEFT `lm_head` LoRA adapter (file or PEFT directory) onto the active engine.
    pub fn load_lm_head_lora(&self, path: &Path) -> Result<(), BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        let eng = guard.as_mut().ok_or_else(|| {
            BackendError::BackendUnavailable("native model is currently unloaded".to_owned())
        })?;
        eng.load_lm_head_lora(path)
            .map_err(BackendError::InvalidRequest)?;
        if let Ok(mut lp) = self.configured_lora_path.write() {
            *lp = Some(path.to_path_buf());
        }
        Ok(())
    }

    /// Attach or detach an in-memory `LmHeadLoraAdapter` on the active engine.
    pub fn set_lm_head_lora(
        &self,
        adapter: Option<LmHeadLoraAdapter>,
    ) -> Result<(), BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        let eng = guard.as_mut().ok_or_else(|| {
            BackendError::BackendUnavailable("native model is currently unloaded".to_owned())
        })?;
        if adapter.is_none() {
            if let Ok(mut lp) = self.configured_lora_path.write() {
                *lp = None;
            }
        }
        eng.set_lm_head_lora(adapter)
            .map_err(BackendError::InvalidRequest)
    }

    #[must_use]
    pub fn has_lm_head_lora(&self) -> bool {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(UnifiedComposableEngine::has_lm_head_lora))
            .unwrap_or(false)
    }

    #[must_use]
    pub fn kv_quant_mode(&self) -> KvQuantMode {
        self.kv_quant_mode
            .read()
            .map(|g| *g)
            .unwrap_or(KvQuantMode::RhtInt8)
    }

    pub fn set_kv_quant_mode(&self, mode: KvQuantMode) -> Result<(), BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        if let Some(eng) = guard.as_mut() {
            eng.set_kv_quant_mode(mode)
                .map_err(BackendError::InferenceFailed)?;
        }
        if let Ok(mut g) = self.kv_quant_mode.write() {
            *g = mode;
        }
        Ok(())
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

    pub fn infer_with_extended_sampling(
        &self,
        req: &BackendInferRequest,
        extended_sampling: Option<ExtendedSamplingParams>,
        on_chunk: Option<&mut dyn FnMut(&StreamTokenChunk) -> bool>,
    ) -> Result<BackendInferResponse, BackendError> {
        self.infer_impl_with_ext(req, extended_sampling, on_chunk)
    }

    #[must_use]
    pub fn model_id(&self) -> String {
        self.model_id
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "saebyeok-native".to_owned())
    }

    #[must_use]
    pub fn descriptor(&self) -> Option<ModelDescriptor> {
        self.descriptor.read().ok().and_then(|g| g.clone())
    }

    #[must_use]
    pub fn is_model_loaded(&self) -> bool {
        self.is_loaded.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn arch_spec(&self) -> Option<ModelArchSpec> {
        self.descriptor
            .read()
            .ok()
            .and_then(|g| g.as_ref().and_then(|d| d.arch_spec.clone()))
    }

    #[must_use]
    pub fn allocated_device_bytes(&self) -> u64 {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(UnifiedComposableEngine::allocated_device_bytes))
            .unwrap_or(0)
    }

    #[must_use]
    pub fn last_midpoint_swap_vram_bytes(&self) -> u64 {
        self.inner
            .lock()
            .ok()
            .and_then(|g| {
                g.as_ref()
                    .map(UnifiedComposableEngine::last_midpoint_swap_vram_bytes)
            })
            .unwrap_or(0)
    }

    /// Enable or disable speculative decoding on the underlying native engine.
    pub fn set_speculative_enabled(&self, enabled: bool) -> Result<(), BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        match guard.as_mut() {
            Some(eng) => eng.set_speculative_enabled(enabled),
            None => {
                return Err(BackendError::BackendUnavailable(
                    "native model is currently unloaded".to_owned(),
                ))
            }
        }
        Ok(())
    }

    /// Snapshot composable v3 telemetry (`None` when running the `HeterogeneousGpu` fast path or unloaded).
    #[must_use]
    pub fn composable_v3_telemetry(&self) -> Option<ComposableV3Telemetry> {
        let guard = self.inner.lock().ok()?;
        let eng = guard.as_ref()?;
        if eng.is_heterogeneous_gpu() {
            None
        } else {
            Some(eng.telemetry().clone())
        }
    }

    fn accepts_model_id(&self, req_id: &str) -> bool {
        let cur_id = self.model_id();
        req_id == cur_id
            || req_id == "daehan-saebyeok"
            || req_id == "saebyeok/daehan-saebyeok"
            || req_id == "default"
            || req_id == "saebyeok"
            || req_id == "daehan"
            || req_id == "saebyeok-resident"
            || req_id == "daehan-resident"
            || self
                .descriptor
                .read()
                .ok()
                .and_then(|g| {
                    g.as_ref().and_then(|d| {
                        d.arch_spec
                            .as_ref()
                            .map(|s| s.arch_name.eq_ignore_ascii_case(req_id))
                    })
                })
                .unwrap_or(false)
    }

    fn infer_impl(
        &self,
        req: &BackendInferRequest,
        on_chunk: Option<&mut dyn FnMut(&StreamTokenChunk) -> bool>,
    ) -> Result<BackendInferResponse, BackendError> {
        self.infer_impl_with_ext(req, None, on_chunk)
    }

    fn infer_impl_with_ext(
        &self,
        req: &BackendInferRequest,
        extended_sampling: Option<ExtendedSamplingParams>,
        mut on_chunk: Option<&mut dyn FnMut(&StreamTokenChunk) -> bool>,
    ) -> Result<BackendInferResponse, BackendError> {
        req.validate()?;
        if !self.accepts_model_id(&req.model_id) {
            return Err(BackendError::ModelNotFound(req.model_id.clone()));
        }

        self.active_turns.fetch_add(1, Ordering::AcqRel);
        self.record_activity_now();
        let _turn_guard = ActiveTurnActivityGuard { backend: self };

        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;

        // Lazy reload if previously unloaded via `unload_model()`.
        if guard.is_none() {
            let reload_dir = self
                .last_model_dir
                .read()
                .ok()
                .and_then(|g| g.clone())
                .ok_or_else(|| {
                    BackendError::BackendUnavailable(
                        "no model loaded (call POST /v1/models/load)".to_owned(),
                    )
                })?;
            let desired_kv = self.kv_quant_mode();
            let _ple_cap_guard = self
                .ple_cache_mib
                .map(|c| with_scoped_ple_budget_cap_mib(Some(c)));
            let mut unified = UnifiedComposableEngine::load_with_headroom_kv_quant_and_ple_cap(
                &reload_dir,
                self.prefer_sim,
                self.max_seq_len,
                self.vram_headroom_pct,
                desired_kv,
                self.ple_cache_mib,
            )
            .map_err(|e| BackendError::BackendUnavailable(sanitize_backend_internal_err(e)))?;
            let lora_opt = self
                .configured_lora_path
                .read()
                .ok()
                .and_then(|g| g.clone())
                .or_else(resolve_env_lm_head_lora_path);
            if let Some(ref lp) = lora_opt {
                unified
                    .load_lm_head_lora(lp)
                    .map_err(|e| BackendError::BackendUnavailable(sanitize_backend_internal_err(e)))?;
            }
            let desc = unified.descriptor().clone();
            let id = unified.model_id().to_owned();
            if let Ok(mut d) = self.descriptor.write() {
                *d = Some(desc);
            }
            if let Ok(mut mid) = self.model_id.write() {
                *mid = id;
            }
            self.is_loaded.store(true, Ordering::Release);
            *guard = Some(unified);
        }

        let cur_model_id = self.model_id();
        let template = self
            .descriptor
            .read()
            .ok()
            .and_then(|g| g.as_ref().and_then(|d| d.arch_spec.as_ref().map(|s| s.chat_template)))
            .unwrap_or(ChatTemplateKind::Qwen);
        let (sys_opt, prompt_body) = format_messages_for_template(template, &req.messages);
        let sys_opt = build_tools_system_prompt(sys_opt, &req.tools, &req.tool_choice);
        let all_images: Vec<RgbImage> = req
            .messages
            .iter()
            .flat_map(|m| m.images.iter().cloned())
            .collect();
        if !all_images.is_empty() && !self.capabilities().supports_vision {
            return Err(BackendError::InvalidRequest(
                "active model does not support vision inputs".to_owned(),
            ));
        }

        let engine = guard.as_mut().ok_or_else(|| {
            BackendError::BackendUnavailable("native engine failed to initialize".to_owned())
        })?;
        engine.set_pending_extended_sampling(extended_sampling);
        let opts = PromptTurnOptions {
            top_p: req.top_p,
            stop_sequences: &req.stop_sequences,
            seed: req.seed,
            enable_thinking: req.enable_thinking,
        };
        let has_stream_cb = on_chunk.is_some();
        let mut stream_adapter =
            |tok_id: u32, delta: &str, p_toks: usize, g_toks: usize| -> bool {
                if let Some(cb) = on_chunk.as_mut() {
                    let chunk = StreamTokenChunk {
                        token_id: Some(tok_id),
                        text_delta: delta.to_owned(),
                        is_final: false,
                        finish_reason: None,
                        prompt_tokens: p_toks as u32,
                        completion_tokens: g_toks as u32,
                    };
                    cb(&chunk)
                } else {
                    true
                }
            };
        let cb_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> = if has_stream_cb {
            Some(&mut stream_adapter)
        } else {
            None
        };

        let rep = engine
            .run_prompt_turn_multimodal_unified(
                sys_opt.as_deref(),
                &prompt_body,
                &all_images,
                req.max_tokens as usize,
                req.temperature,
                false,
                &opts,
                cb_opt,
            )
            .map_err(|e| BackendError::InferenceFailed(sanitize_backend_internal_err(e)))?;

        let (reasoning_part, visible_part) = split_thinking_and_content(&rep.response_text);
        let (cleaned_visible, tool_calls) = parse_structured_tool_calls_with_policy(
            &visible_part,
            &req.tools,
            &req.tool_choice,
        );
        let content = if tool_calls.is_empty() {
            rep.response_text
        } else if reasoning_part.is_empty() {
            cleaned_visible
        } else {
            format!("<think>{reasoning_part}</think>{cleaned_visible}")
        };
        let has_legacy_validated = matches!(req.tool_choice, ToolChoicePolicy::Auto)
            && req.tools.is_empty()
            && !rep.validated_tool_calls.is_empty();
        let finish_reason = if rep.cancelled {
            BackendFinishReason::Cancelled
        } else if !tool_calls.is_empty() || has_legacy_validated {
            BackendFinishReason::ToolCalls
        } else if rep.finish_by_stop || rep.generated_tokens < (req.max_tokens as usize) {
            BackendFinishReason::Stop
        } else {
            BackendFinishReason::Length
        };

        if !rep.cancelled {
            if let Some(cb) = on_chunk.as_mut() {
                let final_chunk = StreamTokenChunk {
                    token_id: None,
                    text_delta: String::new(),
                    is_final: true,
                    finish_reason: Some(finish_reason.as_str().to_owned()),
                    prompt_tokens: rep.prompt_tokens as u32,
                    completion_tokens: rep.generated_tokens as u32,
                };
                let _ = cb(&final_chunk);
            }
        }

        let elapsed_ms = rep.elapsed_ms.max(0.001);
        let tps = if rep.decode_ms > 0.0 {
            (rep.generated_tokens as f64) * 1000.0 / rep.decode_ms
        } else {
            (rep.generated_tokens as f64) * 1000.0 / elapsed_ms
        };
        if let Ok(mut g) = self.last_turn_timings.write() {
            *g = rep.timings;
        }
        if let Ok(mut g) = self.last_kv_free_pct.write() {
            *g = rep.kv_free_pct;
        }
        Ok(BackendInferResponse {
            model_id: cur_model_id,
            content,
            tool_calls,
            finish_reason,
            prompt_tokens: rep.prompt_tokens as u32,
            completion_tokens: rep.generated_tokens as u32,
            elapsed_ms,
            tokens_per_sec: tps,
        })
    }
}

impl InferenceBackendPort for NativeSaebyeokBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::NativeSaebyeok
    }

    fn list_models(&self) -> Result<Vec<ModelDescriptor>, BackendError> {
        let guard = self
            .descriptor
            .read()
            .map_err(|_| BackendError::BackendUnavailable("descriptor lock poisoned".to_owned()))?;
        Ok(guard.iter().cloned().collect())
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.descriptor
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(|d| d.capabilities))
            .unwrap_or_default()
    }

    fn infer(&self, req: &BackendInferRequest) -> Result<BackendInferResponse, BackendError> {
        self.infer_impl(req, None)
    }

    fn infer_stream(
        &self,
        req: &BackendInferRequest,
        on_chunk: &mut dyn FnMut(&StreamTokenChunk) -> bool,
    ) -> Result<BackendInferResponse, BackendError> {
        self.infer_impl(req, Some(on_chunk))
    }

    fn hot_swap_model(&self, model_dir: &str) -> Result<ModelDescriptor, BackendError> {
        let trimmed = model_dir.trim();
        if trimmed.is_empty() {
            return Err(BackendError::InvalidRequest("model_dir cannot be empty".to_owned()));
        }
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        let path = PathBuf::from(trimmed);
        let desired_kv = self.kv_quant_mode();
        let _ple_cap_guard = self
            .ple_cache_mib
            .map(|c| with_scoped_ple_budget_cap_mib(Some(c)));
        let lora_opt = self
            .configured_lora_path
            .read()
            .ok()
            .and_then(|g| g.clone())
            .or_else(resolve_env_lm_head_lora_path);

        let swap_res: Result<(ModelDescriptor, String), String> = if let Some(ref mut eng) = *guard {
            match eng.hot_swap_model(&path) {
                Ok(_) => {
                    if let Some(ref lp) = lora_opt {
                        let _ = eng.load_lm_head_lora(lp);
                    }
                    let _ = eng.set_kv_quant_mode(desired_kv);
                    let desc = eng.descriptor().clone();
                    let id = eng.model_id().to_owned();
                    Ok((desc, id))
                }
                Err(e) => Err(e),
            }
        } else {
            UnifiedComposableEngine::load_with_headroom_kv_quant_and_ple_cap(
                &path,
                self.prefer_sim,
                self.max_seq_len,
                self.vram_headroom_pct,
                desired_kv,
                self.ple_cache_mib,
            )
            .and_then(|mut eng| {
                if let Some(ref lp) = lora_opt {
                    eng.load_lm_head_lora(lp)?;
                }
                let desc = eng.descriptor().clone();
                let id = eng.model_id().to_owned();
                *guard = Some(eng);
                Ok((desc, id))
            })
        };

        let (new_desc, new_id) = swap_res.map_err(|e| {
            self.is_loaded.store(false, Ordering::Release);
            *guard = None;
            if let Ok(mut d) = self.descriptor.write() {
                *d = None;
            }
            BackendError::InferenceFailed(sanitize_backend_internal_err(e))
        })?;

        if let Ok(mut d) = self.descriptor.write() {
            *d = Some(new_desc.clone());
        }
        if let Ok(mut mid) = self.model_id.write() {
            *mid = new_id;
        }
        if let Ok(mut ldir) = self.last_model_dir.write() {
            *ldir = Some(path);
        }
        self.is_loaded.store(true, Ordering::Release);
        self.record_activity_now();
        self.turn_epoch.fetch_add(1, Ordering::AcqRel);
        Ok(new_desc)
    }

    fn unload_model(&self) -> Result<(), BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::BackendUnavailable("native engine lock poisoned".to_owned()))?;
        if let Some(mut eng) = guard.take() {
            let rem = eng
                .release_gpu_resources()
                .map_err(|e| BackendError::InferenceFailed(sanitize_backend_internal_err(e)))?;
            if rem != 0 {
                return Err(BackendError::InferenceFailed(format!(
                    "unload_model VRAM leak detected: {rem} B remaining"
                )));
            }
        }
        self.is_loaded.store(false, Ordering::Release);
        Ok(())
    }

    fn health_check(&self) -> Result<(), BackendError> {
        if self.inner.is_poisoned() {
            return Err(BackendError::BackendUnavailable(
                "native engine mutex poisoned".to_owned(),
            ));
        }
        Ok(())
    }
}
