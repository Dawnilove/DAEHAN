// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Converged single-path native inference engine (`UnifiedComposableEngine`) uniting `DHHOT002` v2
//! (`Qwen3.6`), `DHHOT002` v3 GPU+CPU `Qwen4` MoE, and `DHHOT002` v3 `GQA Dense` (`Llama`,
//! `Qwen2.5/3`, `Gemma`, `Mistral`) behind ONE unified lifecycle with unload-before-load `0 B` VRAM
//! leak live cross-family hot-swap, `< 50 ms` prefill/vision/decode cancellation hooks, and
//! warm-cache-preserving resident background reclamation (`0` `unsafe`, `0` external crates).

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use saebyeok_contract::{
    AttentionKind, ChatTemplateKind, GpuPowerState, HotWeightsHeader, KvQuantMode, ModelArchSpec,
    TurnTimingsReport, WeightQuantKind, HOT_WEIGHTS_HEADER_SIZE, SAEBYEOK_HOT_ABI_VERSION,
    SAEBYEOK_HOT_ABI_VERSION_V3, SAEBYEOK_HOT_MAGIC,
};
use saebyeok_core::{
    format_chatml_prompt_with_thinking, BackendCapabilities, BackendKind, BackgroundReclaimPolicy,
    ExtendedSamplingParams, ModelDescriptor, ReclaimDecision, ReclaimSignals, RgbImage,
    MIN_VRAM_HEADROOM_PCT,
};
use saebyeok_cortex_gpu::{CortexBackendKind, PowerTransitionReport};
use saebyeok_slab::{
    resolve_model_file, with_scoped_ple_budget_cap_mib, LoadedSleepGeneration,
    DEFAULT_HOT_FILENAME, DEFAULT_SLAB_FILENAME, DEFAULT_VIS_FILENAME, LEGACY_HOT_FILENAME,
    LEGACY_SLAB_FILENAME, LEGACY_VIS_FILENAME, MODEL_ARCH_SIDECAR_FILENAME,
};

use crate::composable_engine::{
    CompactComposableBackend, ComposableTurnResult, ComposableV3Telemetry,
};
use crate::inference::{
    read_host_meminfo_mib, validate_tool_calls_in_text, BackgroundReclaimReport,
    HeterogeneousInferenceEngine, InferenceTurnReport, PromptTurnOptions,
};
use crate::lm_head_lora::LmHeadLoraAdapter;
use crate::psi::read_live_linux_psi;
use crate::turn_helpers::{evaluate_resident_idle_reclaim, TurnExecutionHooks};

fn infer_qwen36_arch_spec_for_unified(hdr: &HotWeightsHeader) -> ModelArchSpec {
    let mut spec = ModelArchSpec::qwen36_35b_a3b();
    spec.num_layers = hdr.num_layers;
    spec.hidden_dim = hdr.hidden_dim;
    spec.intermediate_dim = hdr.intermediate_dim;
    spec.vocab_size = hdr.vocab_size;
    spec.experts_per_layer = hdr.experts_per_layer;
    spec.active_top_k = hdr.active_top_k;
    spec.layer_attention = (0..hdr.num_layers)
        .map(|l| {
            if hdr.is_deltanet_layer(l) {
                AttentionKind::GatedDeltaNet
            } else {
                AttentionKind::Gqa
            }
        })
        .collect();
    spec
}

enum UnifiedEngineCore {
    HeterogeneousGpu(Box<HeterogeneousInferenceEngine>),
    CompactComposable(Box<CompactComposableBackend>),
    Unloaded,
}

/// Converged single-path native inference engine uniting `DHHOT002` v2 (`Qwen3.6`),
/// `DHHOT002` v3 GPU+CPU `Qwen4` MoE, and `DHHOT002` v3 `GQA Dense` (`Llama`, `Qwen2.5/3`,
/// `Gemma`, `Mistral`) behind ONE unified lifecycle.
pub struct UnifiedComposableEngine {
    core: UnifiedEngineCore,
    cached_header: HotWeightsHeader,
    arch_spec: ModelArchSpec,
    descriptor: ModelDescriptor,
    model_id: String,
    model_dir: PathBuf,
    prefer_sim: bool,
    max_seq_len: usize,
    vram_headroom_pct: f64,
    ple_cache_mib: Option<f64>,
    default_telemetry: ComposableV3Telemetry,
    last_midpoint_swap_vram_bytes: u64,
}

/// Backwards-compatible type alias pointing all `ComposableV3Engine` callers directly to
/// [`UnifiedComposableEngine`].
pub type ComposableV3Engine = UnifiedComposableEngine;

impl UnifiedComposableEngine {
    fn load_core_and_meta(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
        ple_cache_mib: Option<f64>,
    ) -> Result<
        (
            UnifiedEngineCore,
            HotWeightsHeader,
            ModelArchSpec,
            ModelDescriptor,
            String,
        ),
        String,
    > {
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
        let dir_id = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("saebyeok-native")
            .to_owned();

        match hdr.abi_version {
            SAEBYEOK_HOT_ABI_VERSION => {
                let eng = HeterogeneousInferenceEngine::load_with_headroom_and_ple_cap(
                    model_dir,
                    prefer_sim,
                    max_seq_len,
                    vram_headroom_pct,
                    ple_cache_mib,
                )?;
                let loaded_hdr = *eng.header();
                let arch = infer_qwen36_arch_spec_for_unified(&loaded_hdr);
                let caps = BackendCapabilities {
                    supports_streaming: true,
                    supports_tools: true,
                    supports_vision: eng.has_vision_encoder(),
                    supports_speculative: true,
                    supports_ple: false,
                    max_context_tokens: max_seq_len as u32,
                };
                let desc = ModelDescriptor {
                    id: dir_id.clone(),
                    display_name: format!("{} (Native DHHOT002 v2)", arch.arch_name),
                    backend: BackendKind::NativeSaebyeok,
                    arch_spec: Some(arch.clone()),
                    capabilities: caps,
                    quantization_label: "I8RowScale+Q4/VQ".to_owned(),
                };
                Ok((
                    UnifiedEngineCore::HeterogeneousGpu(Box::new(eng)),
                    loaded_hdr,
                    arch,
                    desc,
                    dir_id,
                ))
            }
            SAEBYEOK_HOT_ABI_VERSION_V3 => {
                let has_arch_sidecar = model_dir.join(MODEL_ARCH_SIDECAR_FILENAME).is_file();
                let slab_path =
                    resolve_model_file(model_dir, DEFAULT_SLAB_FILENAME, LEGACY_SLAB_FILENAME);
                let is_large_moe_v3 = hdr.experts_per_layer > 0
                    && slab_path.is_file()
                    && (hdr.hidden_dim >= 1024 || !has_arch_sidecar);
                if is_large_moe_v3 {
                    let eng = HeterogeneousInferenceEngine::load_with_headroom_and_ple_cap(
                        model_dir,
                        prefer_sim,
                        max_seq_len,
                        vram_headroom_pct,
                        ple_cache_mib,
                    )?;
                    let loaded_hdr = *eng.header();
                    let mut arch = infer_qwen36_arch_spec_for_unified(&loaded_hdr);
                    if eng.is_hc4() {
                        arch.arch_name =
                            format!("Qwen4-{}L-{}E", hdr.num_layers, hdr.experts_per_layer);
                        arch.gemma_rms_norm_offset = true;
                        arch.deltanet_output_gate_sigmoid = true;
                    }
                    arch.has_ple = eng.has_ple();
                    arch.mtp_num_layers = u16::from(eng.has_mtp());
                    let caps = BackendCapabilities {
                        supports_streaming: true,
                        supports_tools: true,
                        supports_vision: eng.has_vision_encoder(),
                        supports_speculative: true,
                        supports_ple: eng.has_ple(),
                        max_context_tokens: max_seq_len as u32,
                    };
                    let quant_label = match eng.slab_q4_quant() {
                        Some(WeightQuantKind::Iq4Xs) => "W4+IQ4_XS",
                        Some(WeightQuantKind::Q4K) => "W4+Q4_K",
                        _ => "W4+VQ165",
                    }
                    .to_owned();
                    let desc = ModelDescriptor {
                        id: dir_id.clone(),
                        display_name: format!("{} (Native DHHOT002 v3 GPU)", arch.arch_name),
                        backend: BackendKind::NativeSaebyeok,
                        arch_spec: Some(arch.clone()),
                        capabilities: caps,
                        quantization_label: quant_label,
                    };
                    Ok((
                        UnifiedEngineCore::HeterogeneousGpu(Box::new(eng)),
                        loaded_hdr,
                        arch,
                        desc,
                        dir_id,
                    ))
                } else {
                    let _scoped_cap = if ple_cache_mib.is_some() {
                        Some(with_scoped_ple_budget_cap_mib(ple_cache_mib))
                    } else {
                        None
                    };
                    let eng = CompactComposableBackend::load_with_headroom(
                        model_dir,
                        prefer_sim,
                        max_seq_len,
                        vram_headroom_pct,
                    )?;
                    let loaded_hdr = *eng.header();
                    let arch = eng.arch_spec().clone();
                    let vis_path =
                        resolve_model_file(model_dir, DEFAULT_VIS_FILENAME, LEGACY_VIS_FILENAME);
                    let caps = BackendCapabilities {
                        supports_streaming: true,
                        supports_tools: true,
                        supports_vision: vis_path.is_file(),
                        supports_speculative: arch.mtp_num_layers > 0,
                        supports_ple: arch.has_ple,
                        max_context_tokens: max_seq_len as u32,
                    };
                    let quant_label = if arch.has_ple {
                        "W4+IQ4_XS+NF4_G32".to_owned()
                    } else {
                        "I8RowScale".to_owned()
                    };
                    let desc = ModelDescriptor {
                        id: dir_id.clone(),
                        display_name: format!("{} (Native DHHOT002 v3)", arch.arch_name),
                        backend: BackendKind::NativeSaebyeok,
                        arch_spec: Some(arch.clone()),
                        capabilities: caps,
                        quantization_label: quant_label,
                    };
                    Ok((
                        UnifiedEngineCore::CompactComposable(Box::new(eng)),
                        loaded_hdr,
                        arch,
                        desc,
                        dir_id,
                    ))
                }
            }
            other => Err(format!(
                "unsupported DHHOT002 abi_version {other} in '{}'",
                hot_path.display()
            )),
        }
    }

    /// Auto-detect `DHHOT002` v2 / v3 (Dense or MoE) and load with default `>= 12%` headroom.
    pub fn load(model_dir: &Path, prefer_sim: bool, max_seq_len: usize) -> Result<Self, String> {
        Self::load_with_headroom(model_dir, prefer_sim, max_seq_len, MIN_VRAM_HEADROOM_PCT)
    }

    /// Load with explicit proportional `--vram-headroom-pct` floor (`>= 12.0`).
    pub fn load_with_headroom(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
    ) -> Result<Self, String> {
        Self::load_with_headroom_and_kv_quant(
            model_dir,
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            KvQuantMode::RhtInt8,
        )
    }

    /// Load with explicit proportional VRAM headroom floor and `KvQuantMode` (`rht_int8` | `f32`).
    pub fn load_with_headroom_and_kv_quant(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
        kv_quant_mode: KvQuantMode,
    ) -> Result<Self, String> {
        Self::load_with_headroom_kv_quant_and_ple_cap(
            model_dir,
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            kv_quant_mode,
            None,
        )
    }

    /// Load with explicit proportional VRAM headroom floor, `KvQuantMode`, and optional
    /// `--ple-cache-mib` budget cap.
    pub fn load_with_headroom_kv_quant_and_ple_cap(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
        kv_quant_mode: KvQuantMode,
        ple_cache_mib: Option<f64>,
    ) -> Result<Self, String> {
        let (mut core, cached_header, arch_spec, descriptor, model_id) =
            Self::load_core_and_meta(
                model_dir,
                prefer_sim,
                max_seq_len,
                vram_headroom_pct,
                ple_cache_mib,
            )?;
        match &mut core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                if eng.kv_quant_mode() != kv_quant_mode {
                    let _ = eng.set_kv_quant_mode(kv_quant_mode);
                }
            }
            UnifiedEngineCore::CompactComposable(eng) => {
                eng.set_kv_quant_mode(kv_quant_mode)?;
            }
            UnifiedEngineCore::Unloaded => {}
        }
        Ok(Self {
            core,
            cached_header,
            arch_spec,
            descriptor,
            model_id,
            model_dir: model_dir.to_path_buf(),
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            ple_cache_mib,
            default_telemetry: ComposableV3Telemetry::default(),
            last_midpoint_swap_vram_bytes: 0,
        })
    }

    /// Wrap an already-constructed [`HeterogeneousInferenceEngine`] inside [`UnifiedComposableEngine`].
    #[must_use]
    pub fn from_heterogeneous(
        model_id: impl Into<String>,
        model_dir: PathBuf,
        engine: HeterogeneousInferenceEngine,
        max_seq_len: usize,
    ) -> Self {
        let id = model_id.into();
        let cached_header = *engine.header();
        let arch_spec = infer_qwen36_arch_spec_for_unified(&cached_header);
        let vram_headroom_pct = engine.vram_headroom_pct();
        let caps = BackendCapabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: engine.has_vision_encoder(),
            supports_speculative: true,
            supports_ple: engine.has_ple(),
            max_context_tokens: max_seq_len as u32,
        };
        let descriptor = ModelDescriptor {
            id: id.clone(),
            display_name: format!("{} (Native DHHOT002)", arch_spec.arch_name),
            backend: BackendKind::NativeSaebyeok,
            arch_spec: Some(arch_spec.clone()),
            capabilities: caps,
            quantization_label: "I8RowScale+Q4/VQ".to_owned(),
        };
        Self {
            core: UnifiedEngineCore::HeterogeneousGpu(Box::new(engine)),
            cached_header,
            arch_spec,
            descriptor,
            model_id: id,
            model_dir,
            prefer_sim: false,
            max_seq_len,
            vram_headroom_pct,
            ple_cache_mib: None,
            default_telemetry: ComposableV3Telemetry::default(),
            last_midpoint_swap_vram_bytes: 0,
        }
    }

    /// Explicitly release ALL GPU allocations of the active model before unloading or hot-swapping,
    /// returning remaining allocated device bytes (`0` expected for `0 B` VRAM leak invariant).
    pub fn release_gpu_resources(&mut self) -> Result<u64, String> {
        let rem = match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.release_gpu_resources()?,
            UnifiedEngineCore::CompactComposable(eng) => eng.release_gpu_resources()?,
            UnifiedEngineCore::Unloaded => 0,
        };
        self.core = UnifiedEngineCore::Unloaded;
        Ok(rem)
    }

    /// Atomic unload-before-load cross-family hot-swap:
    /// 1. Explicitly releases ALL GPU allocations of the current model BEFORE loading the next.
    /// 2. Asserts `midpoint_vram_bytes == 0` (`0 B` VRAM leak invariant, `0` transient `2x` OOM).
    /// 3. Loads `next_model_dir` (Dense <-> MoE / `v2` <-> `v3`) and returns the new [`ModelDescriptor`].
    pub fn hot_swap_model(&mut self, next_model_dir: &Path) -> Result<ModelDescriptor, String> {
        let prev_kv = self.kv_quant_mode();
        let midpoint_bytes = self.release_gpu_resources()?;
        self.last_midpoint_swap_vram_bytes = midpoint_bytes;
        if midpoint_bytes != 0 {
            return Err(format!(
                "unload-before-load hot-swap midpoint VRAM leak detected: {midpoint_bytes} B != 0 B"
            ));
        }
        let (mut core, cached_header, arch_spec, descriptor, model_id) =
            Self::load_core_and_meta(
                next_model_dir,
                self.prefer_sim,
                self.max_seq_len,
                self.vram_headroom_pct,
                self.ple_cache_mib,
            )?;
        match &mut core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                if eng.kv_quant_mode() != prev_kv {
                    let _ = eng.set_kv_quant_mode(prev_kv);
                }
            }
            UnifiedEngineCore::CompactComposable(eng) => {
                let _ = eng.set_kv_quant_mode(prev_kv);
            }
            UnifiedEngineCore::Unloaded => {}
        }
        self.core = core;
        self.cached_header = cached_header;
        self.arch_spec = arch_spec;
        self.descriptor = descriptor.clone();
        self.model_id = model_id;
        self.model_dir = next_model_dir.to_path_buf();
        Ok(descriptor)
    }

    #[must_use]
    pub fn allocated_device_bytes(&self) -> u64 {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.allocated_device_bytes(),
            UnifiedEngineCore::CompactComposable(eng) => eng.allocated_device_bytes(),
            UnifiedEngineCore::Unloaded => 0,
        }
    }

    #[must_use]
    pub const fn last_midpoint_swap_vram_bytes(&self) -> u64 {
        self.last_midpoint_swap_vram_bytes
    }

    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        !matches!(self.core, UnifiedEngineCore::Unloaded)
    }

    #[must_use]
    pub fn is_heterogeneous_gpu(&self) -> bool {
        matches!(self.core, UnifiedEngineCore::HeterogeneousGpu(_))
    }

    #[must_use]
    pub fn as_heterogeneous(&self) -> Option<&HeterogeneousInferenceEngine> {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => Some(eng),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_heterogeneous_mut(&mut self) -> Option<&mut HeterogeneousInferenceEngine> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => Some(eng),
            _ => None,
        }
    }

    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    #[must_use]
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    #[must_use]
    pub fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    #[must_use]
    pub fn arch_spec(&self) -> &ModelArchSpec {
        &self.arch_spec
    }

    #[must_use]
    pub fn header(&self) -> &HotWeightsHeader {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.header(),
            UnifiedEngineCore::CompactComposable(eng) => eng.header(),
            UnifiedEngineCore::Unloaded => &self.cached_header,
        }
    }

    #[must_use]
    pub fn backend_kind(&self) -> CortexBackendKind {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.backend_kind(),
            UnifiedEngineCore::CompactComposable(eng) => eng.backend_kind(),
            UnifiedEngineCore::Unloaded => CortexBackendKind::SimFallback,
        }
    }

    #[must_use]
    pub fn query_free_vram_mib(&mut self) -> f64 {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.query_effective_free_vram_mib().1,
            UnifiedEngineCore::CompactComposable(eng) => eng.query_free_vram_mib(),
            UnifiedEngineCore::Unloaded => 0.0,
        }
    }

    #[must_use]
    pub fn telemetry(&self) -> &ComposableV3Telemetry {
        match &self.core {
            UnifiedEngineCore::CompactComposable(eng) => eng.telemetry(),
            _ => &self.default_telemetry,
        }
    }

    #[must_use]
    pub fn last_hidden_single(&self) -> &[f32] {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.last_final_post_norm(),
            UnifiedEngineCore::CompactComposable(eng) => eng.last_hidden_single(),
            UnifiedEngineCore::Unloaded => &[],
        }
    }

    #[must_use]
    pub fn is_slab_file_backed(&self) -> bool {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.is_slab_file_backed(),
            UnifiedEngineCore::CompactComposable(eng) => eng.is_slab_file_backed(),
            UnifiedEngineCore::Unloaded => false,
        }
    }

    #[must_use]
    pub fn has_vision_encoder(&self) -> bool {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.has_vision_encoder(),
            UnifiedEngineCore::CompactComposable(eng) => eng.has_vision_encoder(),
            UnifiedEngineCore::Unloaded => false,
        }
    }

    #[must_use]
    pub fn ple_cache_allocated_bytes(&self) -> usize {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.ple_cache_allocated_bytes(),
            UnifiedEngineCore::CompactComposable(eng) => eng.ple_cache_allocated_bytes(),
            UnifiedEngineCore::Unloaded => 0,
        }
    }

    #[must_use]
    pub fn total_hot_expert_evals(&self) -> u64 {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.total_hot_expert_evals(),
            _ => 0,
        }
    }

    #[must_use]
    pub fn total_cold_expert_evals(&self) -> u64 {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.total_cold_expert_evals(),
            _ => 0,
        }
    }

    #[must_use]
    pub fn sleep_generation(&self) -> Option<Arc<LoadedSleepGeneration>> {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.sleep_generation(),
            _ => None,
        }
    }

    #[must_use]
    pub fn turn_final_post_norms(&self) -> (&[f32], usize, usize) {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.turn_final_post_norms(),
            _ => (&[], 0, 0),
        }
    }

    #[must_use]
    pub fn vram_headroom_pct(&self) -> f64 {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.vram_headroom_pct(),
            _ => self.vram_headroom_pct,
        }
    }

    pub fn set_speculative_enabled(&mut self, enabled: bool) {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                eng.set_speculative_decoding_enabled(enabled);
            }
            UnifiedEngineCore::CompactComposable(eng) => eng.set_speculative_enabled(enabled),
            UnifiedEngineCore::Unloaded => {}
        }
    }

    #[must_use]
    pub fn kv_quant_mode(&self) -> KvQuantMode {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.kv_quant_mode(),
            UnifiedEngineCore::CompactComposable(eng) => eng.kv_quant_mode(),
            UnifiedEngineCore::Unloaded => KvQuantMode::RhtInt8,
        }
    }

    pub fn set_kv_quant_mode(&mut self, mode: KvQuantMode) -> Result<(), String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.set_kv_quant_mode(mode),
            UnifiedEngineCore::CompactComposable(eng) => eng.set_kv_quant_mode(mode),
            UnifiedEngineCore::Unloaded => Ok(()),
        }
    }

    pub fn set_pending_extended_sampling(&mut self, params: Option<ExtendedSamplingParams>) {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.set_pending_extended_sampling(params),
            UnifiedEngineCore::CompactComposable(eng) => eng.set_pending_extended_sampling(params),
            UnifiedEngineCore::Unloaded => {}
        }
    }

    #[must_use]
    pub fn last_turn_timings(&self) -> TurnTimingsReport {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.last_turn_timings(),
            UnifiedEngineCore::CompactComposable(eng) => eng.last_turn_timings(),
            UnifiedEngineCore::Unloaded => TurnTimingsReport::default(),
        }
    }

    #[must_use]
    pub fn last_kv_free_pct(&self) -> f32 {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.last_kv_free_pct(),
            UnifiedEngineCore::CompactComposable(eng) => eng.last_kv_free_pct(),
            UnifiedEngineCore::Unloaded => 100.0,
        }
    }

    pub fn set_lm_head_lora(&mut self, adapter: Option<LmHeadLoraAdapter>) -> Result<(), String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.set_lm_head_lora(adapter),
            UnifiedEngineCore::CompactComposable(eng) => eng.set_lm_head_lora(adapter),
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }

    pub fn load_lm_head_lora(&mut self, path: &Path) -> Result<(), String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.load_lm_head_lora(path),
            UnifiedEngineCore::CompactComposable(eng) => eng.load_lm_head_lora(path),
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }

    #[must_use]
    pub fn has_lm_head_lora(&self) -> bool {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.has_lm_head_lora(),
            UnifiedEngineCore::CompactComposable(eng) => eng.has_lm_head_lora(),
            UnifiedEngineCore::Unloaded => false,
        }
    }

    #[must_use]
    pub fn lm_head_lora(&self) -> Option<&LmHeadLoraAdapter> {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.lm_head_lora(),
            UnifiedEngineCore::CompactComposable(eng) => eng.lm_head_lora(),
            UnifiedEngineCore::Unloaded => None,
        }
    }

    pub fn clear_prefix_cache(&mut self) {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.clear_prefix_cache(),
            UnifiedEngineCore::CompactComposable(eng) => eng.clear_prefix_cache(),
            UnifiedEngineCore::Unloaded => {}
        }
    }

    pub fn reset_kv_and_state(&mut self) {
        match &mut self.core {
            UnifiedEngineCore::CompactComposable(eng) => eng.reset_kv_and_state(),
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.clear_prefix_cache(),
            UnifiedEngineCore::Unloaded => {}
        }
    }

    pub fn apply_background_reclaim(
        &mut self,
        dec: &ReclaimDecision,
    ) -> Result<BackgroundReclaimReport, String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.apply_background_reclaim(dec),
            UnifiedEngineCore::CompactComposable(eng) => eng.apply_background_reclaim(dec),
            UnifiedEngineCore::Unloaded => Ok(BackgroundReclaimReport {
                triggered: false,
                reason: dec.reason,
                vq_chunks_before: 0,
                vq_chunks_after: 0,
                mtp_vq_chunks_after: 0,
                slab_reclaimed: false,
                ple_slots_after: 0,
                ple_bytes_after: 0,
                vram_free_mib: 0.0,
                mem_available_mib: read_host_meminfo_mib().1,
            }),
        }
    }

    /// Warm-cache-preserving resident idle background reclamation:
    /// preserves `100%` of GPU VQ/MTP expert cache and PLE cache across `180 s` idle windows when
    /// host RAM and GPU VRAM are healthy and no external VRAM lease is active.
    pub fn evaluate_resident_background_reclaim(
        &mut self,
        policy: &BackgroundReclaimPolicy,
        idle_secs: f64,
        active_vram_leases: usize,
    ) -> Result<BackgroundReclaimReport, String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                let dec = eng.evaluate_resident_background_reclaim(
                    policy,
                    idle_secs,
                    active_vram_leases,
                );
                if dec.release_vram_chunks
                    || dec.madvise_slab_dontneed
                    || dec.ple_target_mib.is_some()
                {
                    eng.apply_background_reclaim(&dec)
                } else {
                    let (_, vram_free_mib, _) = eng.query_effective_free_vram_mib();
                    let (_, mem_available_mib) = read_host_meminfo_mib();
                    Ok(BackgroundReclaimReport {
                        triggered: false,
                        reason: dec.reason,
                        vq_chunks_before: eng.vq_cache_active_chunks(),
                        vq_chunks_after: eng.vq_cache_active_chunks(),
                        ple_bytes_after: eng.ple_cache_allocated_bytes(),
                        vram_free_mib,
                        mem_available_mib,
                        ..BackgroundReclaimReport::default()
                    })
                }
            }
            UnifiedEngineCore::CompactComposable(eng) => {
                let psi_mem = read_live_linux_psi().map_or(0.0, |(_, m)| m.some_avg10);
                let (mem_total_mib, mem_avail_mib) = read_host_meminfo_mib();
                let vram_free_mib = eng.query_free_vram_mib();
                let vram_total_mib = eng.total_vram_mib();
                let dec = evaluate_resident_idle_reclaim(
                    policy,
                    &ReclaimSignals {
                        psi_mem_some_avg10: psi_mem,
                        mem_available_mib: mem_avail_mib,
                        mem_total_mib,
                        vram_free_mib,
                        vram_total_mib,
                        idle_secs,
                        headroom_pct: self.vram_headroom_pct,
                    },
                    0,
                    active_vram_leases,
                );
                if dec.release_vram_chunks
                    || dec.madvise_slab_dontneed
                    || dec.ple_target_mib.is_some()
                {
                    eng.apply_background_reclaim(&dec)
                } else {
                    Ok(BackgroundReclaimReport {
                        triggered: false,
                        reason: dec.reason,
                        ple_bytes_after: eng.ple_cache_allocated_bytes(),
                        vram_free_mib,
                        mem_available_mib: mem_avail_mib,
                        ..BackgroundReclaimReport::default()
                    })
                }
            }
            UnifiedEngineCore::Unloaded => Ok(BackgroundReclaimReport::default()),
        }
    }

    /// Reclaim only cold file-backed `DHSLAB02` pages (`MADV_DONTNEED`) while preserving `100%` of
    /// GPU VQ/MTP expert cache, Prefix KV cache, and PLE cache.
    pub fn reclaim_cold_slab_pages(&mut self) -> Result<BackgroundReclaimReport, String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.reclaim_cold_slab_pages(),
            UnifiedEngineCore::CompactComposable(eng) => {
                let slab_reclaimed = eng.reclaim_cold_slab_pages()?;
                let vram_free_mib = eng.query_free_vram_mib();
                let (_, mem_available_mib) = read_host_meminfo_mib();
                Ok(BackgroundReclaimReport {
                    triggered: slab_reclaimed,
                    reason: "cold_slab_tail_reclaim",
                    slab_reclaimed,
                    ple_bytes_after: eng.ple_cache_allocated_bytes(),
                    vram_free_mib,
                    mem_available_mib,
                    ..BackgroundReclaimReport::default()
                })
            }
            UnifiedEngineCore::Unloaded => Ok(BackgroundReclaimReport::default()),
        }
    }

    pub fn reclaim_memory_now(&mut self) -> Result<BackgroundReclaimReport, String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.reclaim_memory_now(),
            UnifiedEngineCore::CompactComposable(eng) => eng.reclaim_memory_now(),
            UnifiedEngineCore::Unloaded => self.apply_background_reclaim(&ReclaimDecision {
                release_vram_chunks: false,
                madvise_slab_dontneed: false,
                ple_target_mib: None,
                reason: "unloaded",
            }),
        }
    }

    pub fn evaluate_power_transition(
        &mut self,
        idle_secs: f64,
        scanout_active: bool,
        deep_sleep_threshold_secs: f64,
    ) -> Result<Option<PowerTransitionReport>, String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng
                .evaluate_idle_power_fsm(idle_secs, scanout_active, deep_sleep_threshold_secs)
                .map(Some),
            _ => Ok(None),
        }
    }

    #[must_use]
    pub fn power_state(&self) -> GpuPowerState {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => eng.power_state(),
            _ => GpuPowerState::P0Active,
        }
    }

    /// Encode `text` using the loaded model's canonical tokenizer.
    pub fn encode_text_tokens(&self, text: &str) -> Result<Vec<u32>, String> {
        match &self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => Ok(eng.tokenizer().encode(text)),
            UnifiedEngineCore::CompactComposable(eng) => Ok(eng.encode_text_tokens(text)),
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }

    /// Run exact `M = 1` teacher-forced negative log-likelihood evaluation over `token_ids`.
    pub fn eval_teacher_forced_tokens(
        &mut self,
        token_ids: &[u32],
        capture_log_probs: bool,
    ) -> Result<(f64, usize, Vec<Vec<f32>>), String> {
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                eng.eval_teacher_forced_tokens(token_ids, capture_log_probs)
            }
            UnifiedEngineCore::CompactComposable(eng) => {
                eng.eval_teacher_forced_tokens(token_ids, capture_log_probs)
            }
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }

    /// Execute a standard turn (compatible with `ComposableV3Engine::generate_turn`).
    pub fn generate_turn(
        &mut self,
        prompt_text: &str,
        max_new_tokens: usize,
        temperature: f32,
    ) -> Result<ComposableTurnResult, String> {
        self.generate_turn_with_options(
            prompt_text,
            max_new_tokens,
            temperature,
            1.0,
            &[],
            None,
            false,
            None,
        )
    }

    /// Execute a turn with full options across BOTH `HeterogeneousGpu` and `CompactComposable` cores.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_turn_with_options(
        &mut self,
        prompt_text: &str,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        stop_sequences: &[String],
        seed: Option<u64>,
        tainted: bool,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<ComposableTurnResult, String> {
        self.generate_multimodal_turn_with_options(
            prompt_text,
            &[],
            max_new_tokens,
            temperature,
            top_p,
            stop_sequences,
            seed,
            tainted,
            on_token,
        )
    }

    /// Execute a multimodal or text turn with full options across BOTH `HeterogeneousGpu` and
    /// `CompactComposable` cores.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_multimodal_turn_with_options(
        &mut self,
        prompt_text: &str,
        images: &[RgbImage],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        stop_sequences: &[String],
        seed: Option<u64>,
        tainted: bool,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<ComposableTurnResult, String> {
        match &mut self.core {
            UnifiedEngineCore::CompactComposable(eng) => eng.generate_multimodal_turn_with_options(
                prompt_text,
                images,
                max_new_tokens,
                temperature,
                top_p,
                stop_sequences,
                seed,
                tainted,
                on_token,
            ),
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                let opts = PromptTurnOptions {
                    top_p,
                    stop_sequences,
                    seed,
                    enable_thinking: false,
                };
                let rep = eng.run_prompt_turn_multimodal_with_hooks(
                    None,
                    prompt_text,
                    images,
                    max_new_tokens,
                    temperature,
                    tainted,
                    &opts,
                    false,
                    TurnExecutionHooks::none(),
                    on_token,
                )?;
                Ok(ComposableTurnResult {
                    prompt_tokens: rep.prompt_tokens + rep.vision_tokens_injected,
                    generated_ids: rep.generated_ids,
                    response_text: rep.response_text,
                    elapsed_ms: rep.prefill_ms + rep.decode_ms,
                    finish_by_stop: rep.finish_by_stop,
                    telemetry: ComposableV3Telemetry::default(),
                })
            }
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }

    /// Unified rich prompt-turn entrypoint for `NativeSaebyeokBackend` and `daemon.rs`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prompt_turn_unified(
        &mut self,
        system_prompt: Option<&str>,
        user_prompt: &str,
        image: Option<&RgbImage>,
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
        opts: &PromptTurnOptions<'_>,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<UnifiedTurnReport, String> {
        let imgs: &[RgbImage] = match image {
            Some(img) => std::slice::from_ref(img),
            None => &[],
        };
        self.run_prompt_turn_multimodal_unified(
            system_prompt,
            user_prompt,
            imgs,
            max_new_tokens,
            temperature,
            tainted,
            opts,
            on_token,
        )
    }

    /// Multi-image unified prompt-turn entrypoint.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prompt_turn_multimodal_unified(
        &mut self,
        system_prompt: Option<&str>,
        user_prompt: &str,
        images: &[RgbImage],
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
        opts: &PromptTurnOptions<'_>,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<UnifiedTurnReport, String> {
        self.run_prompt_turn_multimodal_unified_with_hooks(
            system_prompt,
            user_prompt,
            images,
            max_new_tokens,
            temperature,
            tainted,
            opts,
            TurnExecutionHooks::none(),
            on_token,
        )
    }

    /// Multi-image unified prompt-turn entrypoint wired to `< 50 ms` IPC cancellation
    /// (`SLOT_OFF_CANCEL_EPOCH`) and progress-gated `sd_notify` watchdog hooks, executing on-device
    /// final prefill `LmHead` (`0 B` logits DtoH) on `HeterogeneousGpu`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prompt_turn_multimodal_unified_with_hooks(
        &mut self,
        system_prompt: Option<&str>,
        user_prompt: &str,
        images: &[RgbImage],
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
        opts: &PromptTurnOptions<'_>,
        hooks: TurnExecutionHooks<'_>,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<UnifiedTurnReport, String> {
        let chat_template = self.arch_spec.chat_template;
        match &mut self.core {
            UnifiedEngineCore::HeterogeneousGpu(eng) => {
                let rep = eng.run_prompt_turn_multimodal_with_hooks(
                    system_prompt,
                    user_prompt,
                    images,
                    max_new_tokens,
                    temperature,
                    tainted,
                    opts,
                    false,
                    hooks,
                    on_token,
                )?;
                let timings = eng.last_turn_timings();
                let kv_free_pct = eng.last_kv_free_pct();
                Ok(UnifiedTurnReport::from_heterogeneous(rep, timings, kv_free_pct))
            }
            UnifiedEngineCore::CompactComposable(eng) => {
                let full_prompt = match chat_template {
                    ChatTemplateKind::Qwen | ChatTemplateKind::ChatMl => {
                        format_chatml_prompt_with_thinking(
                            system_prompt,
                            user_prompt,
                            opts.enable_thinking,
                        )
                    }
                    _ => match system_prompt {
                        Some(sys) if !sys.is_empty() => format!("{sys}\n{user_prompt}"),
                        _ => user_prompt.to_owned(),
                    },
                };
                let (res, was_cancelled) = eng.generate_multimodal_turn_with_hooks(
                    &full_prompt,
                    images,
                    max_new_tokens,
                    temperature,
                    opts.top_p,
                    opts.stop_sequences,
                    opts.seed,
                    tainted,
                    hooks,
                    on_token,
                )?;
                let (validated_tool_calls, _blocked) =
                    validate_tool_calls_in_text(&res.response_text, tainted);
                Ok(UnifiedTurnReport {
                    prompt_tokens: res.prompt_tokens,
                    generated_tokens: res.generated_ids.len(),
                    generated_token_ids: res.generated_ids,
                    response_text: res.response_text,
                    elapsed_ms: res.elapsed_ms,
                    decode_ms: res.elapsed_ms,
                    reflection_turns_used: 0,
                    finish_by_stop: res.finish_by_stop,
                    cancelled: was_cancelled,
                    validated_tool_calls,
                    timings: eng.last_turn_timings(),
                    kv_free_pct: eng.last_kv_free_pct(),
                })
            }
            UnifiedEngineCore::Unloaded => Err("UnifiedComposableEngine is unloaded".to_owned()),
        }
    }
}

/// Unified turn summary returned by [`UnifiedComposableEngine::run_prompt_turn_unified`].
#[derive(Debug, Clone)]
pub struct UnifiedTurnReport {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub generated_token_ids: Vec<u32>,
    pub response_text: String,
    pub elapsed_ms: f64,
    pub decode_ms: f64,
    pub reflection_turns_used: u8,
    pub finish_by_stop: bool,
    pub cancelled: bool,
    pub validated_tool_calls: Vec<String>,
    pub timings: TurnTimingsReport,
    pub kv_free_pct: f32,
}

impl UnifiedTurnReport {
    fn from_heterogeneous(
        rep: InferenceTurnReport,
        timings: TurnTimingsReport,
        kv_free_pct: f32,
    ) -> Self {
        Self {
            prompt_tokens: rep.prompt_tokens + rep.vision_tokens_injected,
            generated_tokens: rep.generated_tokens,
            generated_token_ids: rep.generated_ids,
            response_text: rep.response_text,
            elapsed_ms: (rep.prefill_ms + rep.decode_ms).max(0.001),
            decode_ms: rep.decode_ms,
            reflection_turns_used: rep.reflection_turns,
            finish_by_stop: rep.finish_by_stop,
            cancelled: rep.cancelled,
            validated_tool_calls: rep.validated_tool_calls,
            timings,
            kv_free_pct,
        }
    }
}
