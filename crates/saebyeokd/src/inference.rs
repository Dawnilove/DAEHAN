// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Layer-4 heterogeneous GPU+CPU inference engine (`HeterogeneousInferenceEngine`, `0` `unsafe`,
//! `0` external crates, `0` hot-loop heap allocations during `forward_token_logits`).
//!
//! Coordinates:
//! - GPU Hot-Cortex (`HotGpuModelRuntime` VRAM-resident `i8` `v4` `dp4a` PTX 7.0 pipeline over
//!   `CudaDriverCortex` / `SimHotCortex`, decoupled `run_layer_attn_and_router_on_device` +
//!   async `enqueue_shared_expert_on_device`, dynamic LFU `GpuVqExpertCache` with zero-bank-conflict
//!   `u32+dp4a` `VQ165` PTX, masked GPU `saebyeok_logits_argmax_stats_f32`, intermediate prefill
//!   `LmHead` skip, `4 MiB` Pinned I/O, and conditional delta-only Pinned-DMA)
//! - CPU Cold-Cortex (`DHSLAB02` `2 MiB` `MADV_HUGEPAGE` `EpochSlabStore` + persistent zero-alloc
//!   8-core row-striped `ColdExpertWorkerPool` active-turn zero-futex spin barrier + `AVX-512`
//!   prefetch `1.65-bit` VQ-LUT overlapped asynchronously with GPU Shared+Hot+VQ-Cached experts)
//! - `10 ms` 4-Queue Lyapunov endocrine control + `AdaptiveLookaheadPolicy`
//! - `VolatileSensoryRing` `3`-turn reflection cap + `CoalescingWriteStagingRing` (`0` eager disk)
//! - Fail-closed `<tool_call>` and `<|tool_call|>` validation via
//!   `saebyeok_gate::parse_safe_exec_request` + `TaintTag`
//! - Lock-free `IpcRing` wire round-trip (`IpcPromptPacket` <-> `IpcResponsePacket`).

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use saebyeok_contract::{
    compute_hot_tensor_payload_crc32c, compute_sol_pct, validate_hot_weights_metadata,
    ColdExpertQ4FfnHeader, ColdExpertVqFfnHeader, GpuPowerState, HotTensorDescriptor,
    HotTensorDtype, HotTensorRole, HotTensorRoleExt, HotTensorRoleV3, HotWeightsHeader,
    IpcPromptPacket, IpcResponsePacket, KvQuantMode, SpecWidthBucket, TurnTimingsReport,
    VisionWeightsHeader, WeightQuantKind, DEFAULT_SLEEP_MICRO_RANK, HOT_LAYER_GLOBAL,
    HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE, IPC_PACKET_MAX_BYTES, PLE_HEAD_DIM,
    PLE_TOTAL_HEADS, QWEN36_IMAGE_TOKEN_ID, SAEBYEOK_HOT_ABI_VERSION, SAEBYEOK_HOT_ABI_VERSION_V3,
    SAEBYEOK_HOT_MAGIC, SAEBYEOK_VIS_ABI_VERSION, SAEBYEOK_VIS_MAGIC, VISION_WEIGHTS_HEADER_SIZE,
};
use saebyeok_core::{
    build_universal_shortlist_for_tokenizer, check_stop_sequences, chunks_to_global_vq_slots_dynamic,
    compute_effective_vram_floor_mib_with_leases, compute_free_vram_floor_mib_pct,
    endocrine_controller_step, eval_sleep_micro_expert_into_f32, extract_tool_calls, f32_to_q24_40,
    format_chatml_prompt, format_chatml_prompt_with_thinking, has_unclosed_tool_call,
    plan_elastic_chunks_dynamic, plan_elastic_chunks_with_leases, quantize_row_symmetric_i8,
    round_robin_start_layer, sam_peak_prob_allows_draft, sample_logits_extended_f32,
    sample_token_f32, sample_token_top_p_f32, softmax_probs_top_p_f64,
    speculative_verify_sam_point_mass_exact, static_hot_experts_dynamic, wtinylfu_should_admit,
    BackgroundReclaimPolicy, CausalOnlineRidgeGate, CausalSuffixAutomatonDrafter,
    ExtendedSamplingParams, GlobalWTinyLfuTracker, HybridSamMtpGate, LyapunovDeficitQueues,
    OnlineCostRatioSpecGate, PleRamCachePolicy, PromptLookupRing, ReclaimDecision, ReclaimSignals,
    RgbImage, SessionShortlistRing, ShortlistCap, StopMatchOutcome, TokenizerCodec,
    VramLeaseTable, CHATML_IM_END, CHATML_IM_START, CHUNK_BYTES, DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
    MAX_VRAM_HEADROOM_PCT, MIN_VRAM_HEADROOM_PCT, MTP_1L_SHORTLIST_16K_DRAFT_MS, THINK_CLOSE,
    THINK_OPEN,
};
use saebyeok_cortex_gpu::{
    open_hot_cortex_with_config, xorshift64star_step, CortexBackendKind, CortexPipelineConfig,
    GpuParallelSampler, GpuSamplerParams, HotCortexPort, HotGpuModelRuntime, MtpPrefixCompanion,
    PowerTransitionReport, PrefixStateSnapshot, VisionGpuModelRuntime, DEFAULT_HC4_COUNT,
    DEFAULT_VQ_CACHE_CHUNK_BYTES, MAX_BATCH_M, MAX_LAYER_ACTIVATION_DMA_BYTES, MAX_ROUTER_TOP_K,
    MIN_LAYER_ACTIVATION_DMA_BYTES,
};
use saebyeok_gate::{parse_safe_exec_request, ActionPacket, ActionTier, TaintTag};
use saebyeok_slab::{
    is_cold_expert_q4_ffn_slice, resolve_model_file, with_scoped_ple_budget_cap_mib,
    ColdExpertWorkerPool, ColdI8ExpertMmapStore, EpochSlabStore, EpochSleepBankStore,
    LoadedSleepGeneration, LoadedSuperSlabGeneration, PleDirectStore, SimdLutBackend,
    SleepBankAbFile, SleepGenerationSlot, Vq165LutDispatcher, DEFAULT_HOT_FILENAME,
    DEFAULT_MTP_HOT_FILENAME, DEFAULT_MTP_SLAB_FILENAME, DEFAULT_PLE_FILENAME,
    DEFAULT_SLAB_FILENAME, DEFAULT_SLEEP_BANK_FILENAME, DEFAULT_VIS_FILENAME, LEGACY_HOT_FILENAME,
    LEGACY_MTP_HOT_FILENAME, LEGACY_MTP_SLAB_FILENAME, LEGACY_PLE_FILENAME, LEGACY_SLAB_FILENAME,
    LEGACY_SLEEP_BANK_FILENAME, LEGACY_VIS_FILENAME,
};

use crate::hippocampus::{
    AdaptiveLookaheadPolicy, CoalescingWriteStagingRing, VolatileSensoryRing, MAX_REFLECTION_TURNS,
};
use crate::ipc_ring::{IpcRing, SlotTicket};
use crate::lm_head_lora::LmHeadLoraAdapter;
pub use crate::ple_overlap::active_ple_overlap_worker_count;
use crate::ple_overlap::PleOverlapWorker;
use crate::psi::read_live_linux_psi;
pub use crate::turn_helpers::{
    evaluate_resident_idle_reclaim, IncrementalUtf8StreamDecoder, TurnExecutionHooks,
};
use crate::turn_helpers::{plan_multimodal_chatml_segments, safe_utf8_slice};

/// Maximum per-turn final-layer `post_norm` vectors captured in the pre-allocated trace buffer
/// (`0 B` hot-loop heap allocations during prefill + decode).
pub const MAX_TURN_ANCHOR_TRACE: usize = 128;

/// Optional per-phase timing breakdown (`ms`) captured when `engine.set_profiling_enabled(true)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct TurnPhaseTimings {
    pub attn_router_ms: f64,
    pub post_norm_dtoh_ms: f64,
    pub gpu_enqueue_ms: f64,
    pub cpu_cold_ms: f64,
    pub commit_ms: f64,
    pub lm_head_ms: f64,
    pub promo_ms: f64,
    pub steps: u64,
}

/// Snapshot of `DHSLEEP1` `Post-Attn(N) MoE(N)` micro-expert bank telemetry on the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SleepBankTelemetry {
    pub generation_epoch: u64,
    pub active_slots: u16,
    pub active_gen: Option<SleepGenerationSlot>,
    pub target_layer_idx: u32,
    pub model_num_layers: u32,
    pub total_sleep_micro_expert_hits: u64,
    pub turn_sleep_micro_expert_hits: u64,
}

/// Telemetry emitted by background `PSI`/VRAM/idle or explicit `ReclaimMemoryNow` reclamation.
#[derive(Debug, Clone, Copy, Default)]
pub struct BackgroundReclaimReport {
    pub triggered: bool,
    pub reason: &'static str,
    pub vq_chunks_before: usize,
    pub vq_chunks_after: usize,
    pub mtp_vq_chunks_after: usize,
    pub slab_reclaimed: bool,
    pub ple_slots_after: usize,
    pub ple_bytes_after: usize,
    pub vram_free_mib: f64,
    pub mem_available_mib: f64,
}

/// Optional sampling, stop-sequence, and per-token streaming parameters for
/// [`HeterogeneousInferenceEngine::run_prompt_turn_with_options`].
pub struct PromptTurnOptions<'a> {
    pub top_p: f32,
    pub stop_sequences: &'a [String],
    pub seed: Option<u64>,
    pub enable_thinking: bool,
}

impl Default for PromptTurnOptions<'_> {
    fn default() -> Self {
        Self {
            top_p: 1.0,
            stop_sequences: &[],
            seed: None,
            enable_thinking: false,
        }
    }
}

const MAX_PREFIX_CACHE_ENTRIES: usize = 3;

#[derive(Debug, Clone)]
struct CachedPrefixEntry {
    tainted: bool,
    last_batch_len: usize,
    snapshot: PrefixStateSnapshot,
}

/// Telemetry and decoded output returned by [`HeterogeneousInferenceEngine::run_prompt_turn`].
#[derive(Debug, Clone)]
pub struct InferenceTurnReport {
    pub backend_kind: CortexBackendKind,
    pub cold_simd_backend: SimdLutBackend,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub generated_ids: Vec<u32>,
    pub response_text: String,
    pub validated_tool_calls: Vec<String>,
    pub blocked_tool_calls: Vec<String>,
    pub reflection_turns: u8,
    pub adaptive_lead_layers: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub hot_expert_evals: u64,
    pub cold_expert_evals: u64,
    pub vision_tokens_injected: usize,
    pub first_token_logits: Vec<f32>,
    pub vq_cache_active_chunks: usize,
    pub vq_cache_global_capacity: usize,
    pub vram_free_mib: f64,
    pub vram_floor_mib: f64,
    pub vram_shrink_chunks: usize,
    pub vram_grow_chunks: usize,
    pub spec_steps_m1: u64,
    pub spec_steps_m2: u64,
    pub spec_steps_m4: u64,
    pub spec_proposed_drafts: u64,
    pub spec_accepted_drafts: u64,
    pub prefix_cache_hit_tokens: usize,
    pub finish_by_stop: bool,
    pub cancelled: bool,
}

/// Plan ChatML prefill token slices `(prefix_ids, suffix_ids)` around visual grid injection.
///
/// Matches Qwen3.6 `chat_template.jinja`:
/// - When `user_prompt` explicitly contains `<|image_pad|>` and the tokenizer encodes `image_pad_id`,
///   inject the visual grid at that exact position inside the user turn.
/// - Otherwise, inject `<|vision_start|>[VISUAL_GRID]<|vision_end|>` strictly inside
///   `<|im_start|>user\n` **before** `{user_prompt}` (and strictly before `<|im_start|>assistant\n`).
#[allow(dead_code)]
fn plan_multimodal_chatml_tokens(
    tokenizer: &TokenizerCodec,
    system: Option<&str>,
    user_prompt: &str,
    vis_start_id: u32,
    vis_end_id: u32,
    image_pad_id: u32,
    vocab_size: usize,
) -> (Vec<u32>, Vec<u32>) {
    if user_prompt.contains("<|image_pad|>") {
        let formatted = format_chatml_prompt(system, user_prompt);
        let ids = tokenizer.encode(&formatted);
        if let Some(pos) = ids.iter().position(|&id| id == image_pad_id) {
            return (ids[..pos].to_vec(), ids[pos + 1..].to_vec());
        }
    }

    let user_header = match system {
        Some(sys) => format!(
            "{CHATML_IM_START}system\n{sys}{CHATML_IM_END}\n{CHATML_IM_START}user\n"
        ),
        None => format!("{CHATML_IM_START}user\n"),
    };
    let user_tail = format!(
        "{user_prompt}{CHATML_IM_END}\n{CHATML_IM_START}assistant\n{THINK_OPEN}\n\n{THINK_CLOSE}\n\n"
    );

    let mut prefix_ids = tokenizer.encode(&user_header);
    if (vis_start_id as usize) < vocab_size {
        prefix_ids.push(vis_start_id);
    }

    let mut suffix_ids = Vec::new();
    if (vis_end_id as usize) < vocab_size {
        suffix_ids.push(vis_end_id);
    }
    suffix_ids.extend(tokenizer.encode(&user_tail));
    (prefix_ids, suffix_ids)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FinalHeadMode {
    SkipLmHead,
    DeviceLogitsOnly,
    FullLogits,
    BatchLogits,
    GreedyStats,
}

#[derive(Debug, Clone, Copy)]
struct BatchForwardOutcome {
    argmax_ids: [u32; MAX_BATCH_M],
    top1_probs: [f32; MAX_BATCH_M],
    entropies: [f32; MAX_BATCH_M],
    mean_dispersions: [f32; MAX_BATCH_M],
    sleep_hits_per_tok: [u64; MAX_BATCH_M],
}

enum LinearMirror {
    F32 {
        weights: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    I8RowScale {
        weights: Vec<i8>,
        scales: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

impl LinearMirror {
    fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::I8RowScale { rows, .. } => *rows,
        }
    }

    fn matvec_into(&self, x: &[f32], out: &mut [f32], q_i8_scratch: &mut [i8]) {
        match self {
            Self::F32 {
                weights,
                rows,
                cols,
            } => {
                for r in 0..*rows {
                    let row = &weights[r * *cols..(r + 1) * *cols];
                    let mut acc = 0.0f32;
                    for c in 0..*cols {
                        acc += row[c] * x[c];
                    }
                    out[r] = acc;
                }
            }
            Self::I8RowScale {
                weights,
                scales,
                rows,
                cols,
            } => {
                let act_scale = quantize_row_symmetric_i8(&x[..*cols], &mut q_i8_scratch[..*cols]);
                for r in 0..*rows {
                    let row = &weights[r * *cols..(r + 1) * *cols];
                    let mut acc: i32 = 0;
                    for c in 0..*cols {
                        acc += i32::from(row[c]) * i32::from(q_i8_scratch[c]);
                    }
                    out[r] = (acc as f32) * scales[r] * act_scale;
                }
            }
        }
    }
}

/// Host mirror of `FinalNorm` (or `HC4` final collapse) loaded lazily from `model.saebyeok-hot`
/// ONLY when an orthogonal `lm_head` LoRA adapter is attached (`0 B` overhead when absent).
enum FinalNormMirror {
    RmsNorm {
        weight: Vec<f32>,
        eps: f32,
    },
    Hc4Final {
        norm_weight: Vec<f32>,
        mix_down: LinearMirror,
        mix_up: LinearMirror,
        hc_count: usize,
        hc_lowrank: usize,
        eps: f32,
        zero_centered: bool,
    },
}

impl FinalNormMirror {
    fn load_from_hot_file(hot_path: &Path, is_hc4: bool) -> Result<Self, String> {
        let mut f = File::open(hot_path)
            .map_err(|e| format!("failed to open '{}' for FinalNormMirror: {e}", hot_path.display()))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("failed to stat '{}': {e}", hot_path.display()))?
            .len();
        let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        f.read_exact(&mut hdr_buf)
            .map_err(|e| format!("read DHHOT002 header '{}': {e}", hot_path.display()))?;
        let preview = HotWeightsHeader::from_le_bytes(&hdr_buf);
        let desc_len = (preview.tensor_count as usize)
            .checked_mul(HOT_TENSOR_DESCRIPTOR_SIZE)
            .ok_or_else(|| "DHHOT002 descriptor table length overflow".to_owned())?;
        let mut desc_bytes = vec![0u8; desc_len];
        f.read_exact(&mut desc_bytes)
            .map_err(|e| format!("read DHHOT002 descriptors '{}': {e}", hot_path.display()))?;
        let (hdr, descriptors) = validate_hot_weights_metadata(file_len, &hdr_buf, &desc_bytes)
            .map_err(|e| format!("validate DHHOT002 metadata '{}': {e}", hot_path.display()))?;

        let read_payload = |file: &mut File, d: &HotTensorDescriptor| -> Result<(Vec<u8>, Vec<u8>), String> {
            let mut data = vec![0u8; d.data_len as usize];
            file.seek(SeekFrom::Start(d.data_offset))
                .map_err(|e| format!("seek tensor payload: {e}"))?;
            file.read_exact(&mut data)
                .map_err(|e| format!("read tensor payload: {e}"))?;
            let mut scales = vec![0u8; d.scale_len as usize];
            if d.scale_len > 0 {
                file.seek(SeekFrom::Start(d.scale_offset))
                    .map_err(|e| format!("seek tensor scales: {e}"))?;
                file.read_exact(&mut scales)
                    .map_err(|e| format!("read tensor scales: {e}"))?;
            }
            if compute_hot_tensor_payload_crc32c(&data, &scales) != d.payload_crc32c {
                return Err(format!(
                    "DHHOT002 CRC32C mismatch on global role={} in '{}'",
                    d.role,
                    hot_path.display()
                ));
            }
            Ok((data, scales))
        };

        let bytes_to_f32 = |raw: &[u8]| -> Vec<f32> {
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        let parse_linear = |d: &HotTensorDescriptor, data: Vec<u8>, scales: Vec<u8>| -> Result<LinearMirror, String> {
            let rows = d.rows as usize;
            let cols = d.cols as usize;
            match d.dtype_enum() {
                Some(HotTensorDtype::F32) => {
                    let weights = bytes_to_f32(&data);
                    if weights.len() != rows * cols {
                        return Err(format!("F32 linear length {} != {rows}*{cols}", weights.len()));
                    }
                    Ok(LinearMirror::F32 { weights, rows, cols })
                }
                Some(HotTensorDtype::I8RowScale) => {
                    if data.len() != rows * cols {
                        return Err(format!("I8RowScale linear length {} != {rows}*{cols}", data.len()));
                    }
                    let weights: Vec<i8> = data.into_iter().map(|b| b as i8).collect();
                    let scales_f32 = bytes_to_f32(&scales);
                    if scales_f32.len() != rows {
                        return Err(format!("I8RowScale scales length {} != {rows}", scales_f32.len()));
                    }
                    Ok(LinearMirror::I8RowScale {
                        weights,
                        scales: scales_f32,
                        rows,
                        cols,
                    })
                }
                other => Err(format!("unsupported HcFinal linear dtype {other:?}")),
            }
        };

        let mut final_norm: Option<Vec<f32>> = None;
        let mut hc_norm: Option<Vec<f32>> = None;
        let mut hc_mix_down: Option<LinearMirror> = None;
        let mut hc_mix_up: Option<LinearMirror> = None;

        for d in &descriptors {
            if d.layer_idx != HOT_LAYER_GLOBAL {
                continue;
            }
            let Some(role) = d.role_v3_enum() else {
                continue;
            };
            match role {
                HotTensorRoleV3::Base(HotTensorRole::FinalNorm) => {
                    let (data, _) = read_payload(&mut f, d)?;
                    final_norm = Some(bytes_to_f32(&data));
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalNorm) => {
                    let (data, _) = read_payload(&mut f, d)?;
                    hc_norm = Some(bytes_to_f32(&data));
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixDown) => {
                    let (data, scales) = read_payload(&mut f, d)?;
                    hc_mix_down = Some(parse_linear(d, data, scales)?);
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixUp) => {
                    let (data, scales) = read_payload(&mut f, d)?;
                    hc_mix_up = Some(parse_linear(d, data, scales)?);
                }
                _ => {}
            }
        }

        let h_dim = hdr.hidden_dim as usize;
        let eps = hdr.rms_eps_f32();
        if is_hc4 {
            let norm_weight = hc_norm.ok_or_else(|| "HC4 model missing HcFinalNorm".to_owned())?;
            let mix_down = hc_mix_down.ok_or_else(|| "HC4 model missing HcFinalMixDown".to_owned())?;
            let mix_up = hc_mix_up.ok_or_else(|| "HC4 model missing HcFinalMixUp".to_owned())?;
            if h_dim == 0 || norm_weight.len() % h_dim != 0 {
                return Err("HcFinalNorm length not divisible by hidden_dim".to_owned());
            }
            let hc_count = norm_weight.len() / h_dim;
            let hc_lowrank = mix_down.rows();
            let zero_centered = hdr.abi_version == SAEBYEOK_HOT_ABI_VERSION_V3 && is_hc4;
            Ok(Self::Hc4Final {
                norm_weight,
                mix_down,
                mix_up,
                hc_count,
                hc_lowrank,
                eps,
                zero_centered,
            })
        } else {
            let weight = final_norm.ok_or_else(|| "model missing FinalNorm".to_owned())?;
            if weight.len() != h_dim {
                return Err(format!(
                    "FinalNorm length {} != hidden_dim {h_dim}",
                    weight.len()
                ));
            }
            Ok(Self::RmsNorm { weight, eps })
        }
    }

    fn compute_rms_norm_into(&self, hidden: &[f32], out: &mut [f32]) -> Result<(), String> {
        let Self::RmsNorm { weight, eps } = self else {
            return Err("compute_rms_norm_into called on HC4 mirror".to_owned());
        };
        let h_dim = weight.len();
        let mut sq = 0.0f32;
        for &v in &hidden[..h_dim] {
            sq += v * v;
        }
        let inv = 1.0f32 / (sq / (h_dim as f32) + *eps).sqrt();
        for i in 0..h_dim {
            out[i] = hidden[i] * inv * weight[i];
        }
        Ok(())
    }

    fn compute_hc4_final_into(
        &self,
        hc_streams: &[f32],
        hc_norm: &mut [f32],
        hc_u: &mut [f32],
        hc_g: &mut [f32],
        hc_q_i8: &mut [i8],
        out: &mut [f32],
    ) -> Result<(), String> {
        let Self::Hc4Final {
            norm_weight,
            mix_down,
            mix_up,
            hc_count,
            hc_lowrank,
            eps,
            zero_centered,
        } = self
        else {
            return Err("compute_hc4_final_into called on non-HC4 mirror".to_owned());
        };
        let h_dim = out.len();
        let hc_c = *hc_count;
        let inv_c = 1.0f32 / (hc_c as f32);
        for c in 0..hc_c {
            let x_row = &hc_streams[c * h_dim..(c + 1) * h_dim];
            let w_row = &norm_weight[c * h_dim..(c + 1) * h_dim];
            let mut sq = 0.0f32;
            for &v in x_row {
                sq += v * v;
            }
            let inv = 1.0f32 / (sq / (h_dim as f32) + *eps).sqrt();
            let dst = &mut hc_norm[c * h_dim..(c + 1) * h_dim];
            for i in 0..h_dim {
                let sc = if *zero_centered {
                    1.0 + w_row[i]
                } else {
                    w_row[i]
                };
                dst[i] = x_row[i] * inv * sc;
            }
        }
        mix_down.matvec_into(&hc_norm[..hc_c * h_dim], &mut hc_u[..*hc_lowrank], hc_q_i8);
        for v in &mut hc_u[..*hc_lowrank] {
            let scaled = *v * inv_c;
            *v = scaled / (1.0f32 + (-scaled).exp());
        }
        mix_up.matvec_into(&hc_u[..*hc_lowrank], &mut hc_g[..hc_c * h_dim], hc_q_i8);
        for i in 0..h_dim {
            let mut acc = 0.0f32;
            for c in 0..hc_c {
                let pos = c * h_dim + i;
                let sig = 1.0f32 / (1.0f32 + (-hc_g[pos]).exp());
                acc += sig * hc_norm[pos];
            }
            out[i] = acc * inv_c;
        }
        Ok(())
    }
}

/// Single-pass masked greedy `(argmax_id, top1_prob, normalized_entropy)` (`0 B` heap alloc).
fn masked_logits_argmax_stats_f32(logits: &[f32], valid_mask: &[bool]) -> (u32, f32, f32) {
    let mut best_idx = 0u32;
    let mut max_v = f32::NEG_INFINITY;
    let mut finite_count = 0usize;
    for (idx, (&v, &ok)) in logits.iter().zip(valid_mask.iter()).enumerate() {
        if ok && v.is_finite() {
            finite_count += 1;
            if v > max_v {
                max_v = v;
                best_idx = idx as u32;
            }
        }
    }
    if !max_v.is_finite() || finite_count <= 1 {
        return (best_idx, 1.0, 0.0);
    }
    let mut sum_exp = 0.0f64;
    let mut sum_e_d = 0.0f64;
    for (&v, &ok) in logits.iter().zip(valid_mask.iter()) {
        if ok && v.is_finite() {
            let d = f64::from(v - max_v);
            if d > -30.0 {
                let e = d.exp();
                sum_exp += e;
                sum_e_d += e * d;
            }
        }
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return (best_idx, 0.0, 1.0);
    }
    let top1 = (1.0 / sum_exp) as f32;
    let entropy = (sum_exp.ln() - (sum_e_d / sum_exp)).max(0.0);
    let max_ent = (finite_count as f64).ln().max(1e-9);
    let norm_ent = (entropy / max_ent).clamp(0.0, 1.0) as f32;
    (best_idx, top1, norm_ent)
}

#[allow(dead_code)]
const PLE_VEC_LEN: usize = PLE_TOTAL_HEADS * PLE_HEAD_DIM;

/// `O(1)` per-token incremental UTF-8 & `stop_sequences` streaming decoder eliminating `O(N²)`
/// full-sequence `decode_with_specials(&gen_ids, true)` re-decoding while preserving `100%`
/// byte-exact parity across multi-byte UTF-8 splits (Korean 3-byte / emoji 4-byte), special
/// tokens, and partial stop-sequence holdback boundaries.
#[allow(dead_code)]
pub(crate) struct IncrementalStopStreamDecoder {
    unicode_to_byte: [Option<u8>; 512],
    tail_raw_bytes: Vec<u8>,
    buf: String,
    committed_byte_len: usize,
    committed_token_len: usize,
    emitted_bytes: usize,
    stop_truncated_text: Option<String>,
}

#[allow(dead_code)]
impl IncrementalStopStreamDecoder {
    #[must_use]
    pub(crate) fn with_token_capacity(expected_tokens: usize) -> Self {
        let b2u = saebyeok_core::tokenizer::build_byte_to_unicode();
        let unicode_to_byte = saebyeok_core::tokenizer::build_unicode_to_byte(&b2u);
        Self {
            unicode_to_byte,
            tail_raw_bytes: Vec::with_capacity(16),
            buf: String::with_capacity(expected_tokens.saturating_mul(4).min(65_536)),
            committed_byte_len: 0,
            committed_token_len: 0,
            emitted_bytes: 0,
            stop_truncated_text: None,
        }
    }

    /// Returns `true` iff `tail_ids` ends with a genuinely incomplete 1..=3 byte UTF-8 prefix
    /// (`core::str::from_utf8` reports `err.error_len().is_none()`), distinguishing incomplete
    /// multi-byte codepoints from permanently invalid bytes (`0x80`, `0xFF`) or literal `U+FFFD`.
    fn tail_has_incomplete_utf8_prefix(
        &mut self,
        tokenizer: &TokenizerCodec,
        tail_ids: &[u32],
    ) -> bool {
        self.tail_raw_bytes.clear();
        for &id in tail_ids {
            if tokenizer.is_special_id(id) {
                self.tail_raw_bytes.clear();
                continue;
            }
            let Some(tok) = tokenizer.id_to_token(id) else {
                self.tail_raw_bytes.clear();
                continue;
            };
            for ch in tok.chars() {
                let code = ch as usize;
                if code < self.unicode_to_byte.len() {
                    if let Some(b) = self.unicode_to_byte[code] {
                        self.tail_raw_bytes.push(b);
                        continue;
                    }
                }
                self.tail_raw_bytes.clear();
            }
        }
        let mut slice = self.tail_raw_bytes.as_slice();
        while !slice.is_empty() {
            match core::str::from_utf8(slice) {
                Ok(_) => return false,
                Err(err) => {
                    let after = &slice[err.valid_up_to()..];
                    match err.error_len() {
                        Some(bad_len) => slice = &after[bad_len..],
                        None => return true,
                    }
                }
            }
        }
        false
    }

    /// Advance the incremental buffer to cover `gen_ids` in `O(1)` tail-only work and return
    /// `stable_len` (`committed_byte_len <= stable_len <= self.buf.len()`), the byte offset up to
    /// which UTF-8 codepoints are permanently settled and safe for streaming / stop checks.
    fn advance_decode(
        &mut self,
        tokenizer: &TokenizerCodec,
        gen_ids: &[u32],
    ) -> Result<usize, String> {
        if gen_ids.len() <= self.committed_token_len {
            return Ok(self.committed_byte_len);
        }

        self.buf.truncate(self.committed_byte_len);
        let tail_ids = &gen_ids[self.committed_token_len..];
        let tail_str = tokenizer
            .decode_with_specials(tail_ids, true)
            .map_err(|e| format!("failed to decode response text: {e}"))?;
        self.buf.push_str(&tail_str);

        if !tail_str.ends_with('\u{FFFD}')
            || !self.tail_has_incomplete_utf8_prefix(tokenizer, tail_ids)
        {
            self.committed_byte_len = self.buf.len();
            self.committed_token_len = gen_ids.len();
            return Ok(self.buf.len());
        }

        // Only the single trailing U+FFFD comes from the 1..=3 byte incomplete UTF-8 prefix;
        // everything preceding it in `self.buf` is already permanently settled UTF-8.
        let stable_len = self
            .buf
            .len()
            .saturating_sub('\u{FFFD}'.len_utf8())
            .max(self.committed_byte_len);
        Ok(stable_len)
    }

    /// Incrementally decode newly appended token(s), check `stop_sequences` over only the bounded
    /// unemitted tail window, and emit settled UTF-8 deltas.
    ///
    /// Returns `(hit_user_stop, was_cancelled)`.
    pub(crate) fn step_check_and_emit(
        &mut self,
        tokenizer: &TokenizerCodec,
        gen_ids: &[u32],
        last_tok: u32,
        prompt_tokens: usize,
        stop_sequences: &[String],
        cb: &mut Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> (bool, bool) {
        let Ok(stable_len) = self.advance_decode(tokenizer, gen_ids) else {
            return (false, false);
        };
        let window_base = self.emitted_bytes.min(stable_len);
        let tail_window = &self.buf[window_base..stable_len];
        match check_stop_sequences(tail_window, stop_sequences) {
            StopMatchOutcome::Continue {
                safe_emit_len: rel_safe,
            } => {
                let safe_emit_len = window_base + rel_safe;
                if safe_emit_len > self.emitted_bytes {
                    if let Some(f) = cb.as_mut() {
                        let delta = &self.buf[self.emitted_bytes..safe_emit_len];
                        if !f(last_tok, delta, prompt_tokens, gen_ids.len()) {
                            self.emitted_bytes = safe_emit_len;
                            return (false, true);
                        }
                    }
                    self.emitted_bytes = safe_emit_len;
                }
                (false, false)
            }
            StopMatchOutcome::Matched {
                prefix_len: rel_prefix,
                ..
            } => {
                let prefix_len = window_base + rel_prefix;
                if prefix_len > self.emitted_bytes {
                    if let Some(f) = cb.as_mut() {
                        let delta = &self.buf[self.emitted_bytes..prefix_len];
                        let _ = f(last_tok, delta, prompt_tokens, gen_ids.len());
                    }
                    self.emitted_bytes = prefix_len;
                }
                self.stop_truncated_text = Some(self.buf[..prefix_len].to_owned());
                (true, false)
            }
        }
    }

    /// Finalize turn decoding without redundant full re-decode when already incrementally decoded,
    /// flushing any held-back tail bytes or matching trailing stop sequences cleanly.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finalize(
        mut self,
        tokenizer: &TokenizerCodec,
        gen_ids: &[u32],
        prompt_tokens: usize,
        stop_sequences: &[String],
        cancelled: bool,
        finish_by_stop: &mut bool,
        cb: &mut Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<String, String> {
        if let Some(trunc) = self.stop_truncated_text {
            return Ok(trunc);
        }
        let _ = self.advance_decode(tokenizer, gen_ids)?;
        if !stop_sequences.is_empty() && self.buf.len() > self.emitted_bytes {
            let window_base = self.emitted_bytes;
            if let StopMatchOutcome::Matched {
                prefix_len: rel_prefix,
                ..
            } = check_stop_sequences(&self.buf[window_base..], stop_sequences)
            {
                *finish_by_stop = true;
                let prefix_len = window_base + rel_prefix;
                if !cancelled && prefix_len > self.emitted_bytes {
                    if let Some(f) = cb.as_mut() {
                        let last_tok = gen_ids.last().copied().unwrap_or(0);
                        let _ = f(
                            last_tok,
                            &self.buf[self.emitted_bytes..prefix_len],
                            prompt_tokens,
                            gen_ids.len(),
                        );
                    }
                }
                self.buf.truncate(prefix_len);
                return Ok(self.buf);
            }
        }
        if !cancelled && self.buf.len() > self.emitted_bytes {
            if let Some(f) = cb.as_mut() {
                let last_tok = gen_ids.last().copied().unwrap_or(0);
                let _ = f(
                    last_tok,
                    &self.buf[self.emitted_bytes..],
                    prompt_tokens,
                    gen_ids.len(),
                );
            }
        }
        Ok(self.buf)
    }
}

/// Unified GPU Hot-Cortex + CPU Cold-Cortex heterogeneous autoregressive inference engine.
pub struct HeterogeneousInferenceEngine {
    tokenizer: TokenizerCodec,
    cortex: Box<dyn HotCortexPort + Send>,
    gpu: HotGpuModelRuntime,
    vision: Option<VisionGpuModelRuntime>,
    vision_path: Option<PathBuf>,
    vision_file_bytes: u64,
    slab_store: Arc<EpochSlabStore>,
    i8_hot_store: Option<Arc<ColdI8ExpertMmapStore>>,
    cold_pool: Arc<ColdExpertWorkerPool>,
    sleep_store: EpochSleepBankStore,
    lut_disp: Vq165LutDispatcher,
    queues: LyapunovDeficitQueues,
    lookahead_policy: AdaptiveLookaheadPolicy,
    sensory_ring: VolatileSensoryRing,
    staging_ring: CoalescingWriteStagingRing,
    // Clause 8–10 & Clause 13–14 pre-allocated runtime state (`0 B` hot-loop heap allocations).
    vq_max_chunks_cap: usize,
    vram_headroom_pct: f64,
    vq_slot_bytes: usize,
    vq_plan_bytes_per_expert: usize,
    was_idle_reclaimed: bool,
    ple_needs_wake_expand: bool,
    prefix_cache: Vec<CachedPrefixEntry>,
    simulated_external_vram_bytes: u64,
    vram_leases: VramLeaseTable,
    last_vram_free_mib: f64,
    last_vram_floor_mib: f64,
    vram_pressure: bool,
    turn_vram_shrink_chunks: usize,
    turn_vram_grow_chunks: usize,
    wtinylfu: GlobalWTinyLfuTracker,
    token_step_idx: u64,
    sam: CausalSuffixAutomatonDrafter,
    ridge_gate: CausalOnlineRidgeGate,
    online_spec_gate: OnlineCostRatioSpecGate,
    prompt_lookup_ring: PromptLookupRing,
    gpu_sampler: Option<GpuParallelSampler>,
    pending_extended_sampling: Option<ExtendedSamplingParams>,
    last_turn_timings: TurnTimingsReport,
    last_kv_free_pct: f32,
    speculative_enabled: bool,
    turn_spec_steps_m1: u64,
    turn_spec_steps_m2: u64,
    turn_spec_steps_m4: u64,
    turn_spec_proposed_drafts: u64,
    turn_spec_accepted_drafts: u64,
    profiling_enabled: bool,
    turn_phase_timings: TurnPhaseTimings,
    pos: usize,
    mrope_next_pos: u32,
    turn_counter: u32,
    last_cold_simd_backend: Option<SimdLutBackend>,
    last_pipeline_ms: f64,
    turn_hot_expert_evals: u64,
    turn_cold_expert_evals: u64,
    total_hot_expert_evals: u64,
    total_cold_expert_evals: u64,
    h_gpu_ema: f32,
    turn_sleep_micro_expert_hits: u64,
    total_sleep_micro_expert_hits: u64,
    last_routing_dispersion: f32,
    // Pre-allocated batched (`M = 1..4`) decode scratch buffers (`0 B` hot-loop heap allocations).
    hidden_batch: [Vec<f32>; MAX_BATCH_M],
    post_norm_batch: [Vec<f32>; MAX_BATCH_M],
    last_step_final_post_norms: [Vec<f32>; MAX_BATCH_M],
    last_final_post_norm: Vec<f32>,
    turn_post_norm_trace: Vec<f32>,
    turn_post_norm_count: usize,
    sleep_scratch_inter: Vec<f32>,
    sleep_delta: Vec<f32>,
    cold_q24_batch: [Vec<i64>; MAX_BATCH_M],
    act_i8_batch: [Vec<i8>; MAX_BATCH_M],
    act_scales_batch: [f32; MAX_BATCH_M],
    topk_ids_batch: [[u32; MAX_ROUTER_TOP_K]; MAX_BATCH_M],
    topk_weights_batch: [[f32; MAX_ROUTER_TOP_K]; MAX_BATCH_M],
    dispersions_batch: [f32; MAX_BATCH_M],
    gpu_experts_batch: [Vec<(u32, f32)>; MAX_BATCH_M],
    cold_experts_batch: [Vec<(u32, f32)>; MAX_BATCH_M],
    logits: Vec<f32>,
    masked_logits: Vec<f32>,
    valid_vocab_mask: Vec<bool>,
    promo_candidates: Vec<(usize, u32, u16)>,
    i8_promo_scratch: Vec<u8>,
    // Qwen4 `DHPLE001` (`O_DIRECT` + `<= 2 GiB` RAM cache) & `1L MTP` (`16K` shortlist) state.
    ple_worker: Option<PleOverlapWorker>,
    ple_eos_id: u32,
    ple_prev_tok1: u32,
    ple_prev_tok2: u32,
    ple_seg_pos: usize,
    ple_batch_tokens: [u32; MAX_BATCH_M],
    ple_emb_batch: [[f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM]; MAX_BATCH_M],
    ple_hits: u64,
    ple_misses: u64,
    mtp_gpu: Option<HotGpuModelRuntime>,
    _mtp_slab_store: Option<Arc<EpochSlabStore>>,
    mtp_cold_pool: Option<Arc<ColdExpertWorkerPool>>,
    mtp_enabled: bool,
    mtp_batched_kv_prefill_enabled: bool,
    mtp_total_cold_experts: usize,
    mtp_pos: usize,
    mtp_kv_only_batches: u64,
    mtp_full_router_batches: u64,
    hybrid_gate: HybridSamMtpGate,
    turn_mtp_draft_steps: u64,
    turn_mtp_proposed_drafts: u64,
    turn_mtp_accepted_drafts: u64,
    mtp_hidden_scratch: Vec<f32>,
    mtp_hidden_batch_scratch: [Vec<f32>; MAX_BATCH_M],
    mtp_post_norm_scratch: Vec<f32>,
    mtp_cold_q24_scratch: Vec<i64>,
    mtp_act_i8_scratch: Vec<i8>,
    slab_q4_quant: Option<WeightQuantKind>,
    mtp_slab_q4_quant: Option<WeightQuantKind>,
    // Orthogonal PEFT `lm_head` LoRA adapter + preallocated final-norm mirror scratch (`0 B` when None).
    hot_path: PathBuf,
    lm_head_lora: Option<LmHeadLoraAdapter>,
    final_norm_mirror: Option<FinalNormMirror>,
    final_h_norm_scratch: Vec<f32>,
    hc_streams_scratch: Vec<f32>,
    hc_norm_scratch: Vec<f32>,
    hc_u_scratch: Vec<f32>,
    hc_g_scratch: Vec<f32>,
    hc_q_i8_scratch: Vec<i8>,
    batch_logits: Vec<f32>,
    session_shortlist_ring: SessionShortlistRing,
}

/// Query host `(MemTotal_MiB, MemAvailable_MiB)` from Linux `/proc/meminfo` (safe fallback on non-Linux).
#[must_use]
pub fn read_host_meminfo_mib() -> (f64, f64) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = fs::read_to_string("/proc/meminfo") {
            let mut total_kib = 0u64;
            let mut avail_kib = 0u64;
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    total_kib = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(0);
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    avail_kib = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                        .unwrap_or(0);
                }
            }
            if total_kib > 0 {
                return (total_kib as f64 / 1024.0, avail_kib as f64 / 1024.0);
            }
        }
    }
    (31_744.0, 10_000.0)
}

impl Drop for HeterogeneousInferenceEngine {
    fn drop(&mut self) {
        if let Some(mut sampler) = self.gpu_sampler.take() {
            let _ = sampler.release(&mut *self.cortex);
        }
        if let Some(mtp) = self.mtp_gpu.as_mut() {
            let _ = mtp.release(&mut *self.cortex);
        }
        if let Some(vis) = self.vision.as_mut() {
            let _ = vis.release(&mut *self.cortex);
        }
        let _ = self.gpu.clear_lm_head_lora(&mut *self.cortex);
        let _ = self.gpu.release(&mut *self.cortex);
    }
}

#[inline]
fn weakest_simd_backend(a: SimdLutBackend, b: SimdLutBackend) -> SimdLutBackend {
    match (a, b) {
        (SimdLutBackend::ScalarFallback, _) | (_, SimdLutBackend::ScalarFallback) => {
            SimdLutBackend::ScalarFallback
        }
        (SimdLutBackend::Avx2, _) | (_, SimdLutBackend::Avx2) => SimdLutBackend::Avx2,
        (SimdLutBackend::Avx512VbmiVnni, SimdLutBackend::Avx512VbmiVnni) => {
            SimdLutBackend::Avx512VbmiVnni
        }
    }
}

/// Zero-allocation top-`k` MoE router selection with bit-identical parity to
/// `saebyeok_core::moe_top_k_weights_f32` (full-expert `f32` softmax -> top-`k` -> renormalize,
/// reusing `out` capacity).
#[cfg(test)]
#[inline]
fn compute_moe_top_k_into(router_logits: &[f32], top_k: usize, out: &mut Vec<(usize, f32)>) {
    saebyeok_core::moe_top_k_weights_into_f32(router_logits, top_k, out);
}

/// Compute `(top1_prob, normalized_shannon_entropy)` without heap allocation for
/// metacognitive reflection gating.
fn logit_uncertainty_metrics(logits: &[f32]) -> (f32, f32) {
    if logits.is_empty() {
        return (1.0, 0.0);
    }
    let mut max_v = f32::NEG_INFINITY;
    let mut finite_count = 0usize;
    for &v in logits {
        if v.is_finite() {
            finite_count += 1;
            if v > max_v {
                max_v = v;
            }
        }
    }
    if !max_v.is_finite() || finite_count <= 1 {
        return (1.0, 0.0);
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum_exp += f64::from((v - max_v).exp());
        }
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return (0.0, 1.0);
    }
    let top1 = (1.0 / sum_exp) as f32;
    let mut entropy = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            let p = f64::from((v - max_v).exp()) / sum_exp;
            if p > 1e-12 {
                entropy -= p * p.ln();
            }
        }
    }
    let max_ent = (finite_count as f64).ln().max(1e-9);
    let norm_ent = (entropy / max_ent).clamp(0.0, 1.0) as f32;
    (top1, norm_ent)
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

/// Validate every `<tool_call>...</tool_call>` and `<|tool_call|>...</tool_call>` (or
/// `<|tool_call|>...</|tool_call|>`) block in `assistant_text` through
/// `saebyeok_gate::parse_safe_exec_request` and monotonic `TaintTag` rules.
///
/// Returns `(validated_tool_calls, blocked_tool_calls)`. Every unrecognized, shell, Bidi/control,
/// unclosed, or tainted mutating tool call is rejected fail-closed into `blocked_tool_calls`.
#[must_use]
pub fn validate_tool_calls_in_text(
    assistant_text: &str,
    tainted: bool,
) -> (Vec<String>, Vec<String>) {
    let taint_tag = if tainted {
        TaintTag::Tainted
    } else {
        TaintTag::Clean
    };
    let mut validated = Vec::new();
    let mut blocked = Vec::new();

    for raw_call in extract_tool_calls(assistant_text) {
        let lower = raw_call.to_ascii_lowercase();
        let requests_mutate = lower.starts_with("mutate")
            || lower.contains("write")
            || lower.contains("delete")
            || lower.contains("rm ");
        match parse_safe_exec_request(raw_call) {
            Ok(spec) => {
                let packet = ActionPacket::ExecDirectSpec { spec };
                let tier = packet.tier();
                let taint_blocked = taint_tag.is_tainted()
                    && (requests_mutate
                        || matches!(
                            tier,
                            ActionTier::Tier2SystemMutate | ActionTier::Tier3ExternalSensitive
                        ));
                if taint_blocked {
                    blocked.push(raw_call.to_owned());
                } else {
                    validated.push(raw_call.to_owned());
                }
            }
            Err(_) => {
                blocked.push(raw_call.to_owned());
            }
        }
    }

    if has_unclosed_tool_call(assistant_text) {
        blocked.push("unclosed tool_call tag rejected".to_owned());
    }

    (validated, blocked)
}

fn clamp_vram_headroom_pct(pct: f64) -> f64 {
    if !pct.is_finite() || pct < MIN_VRAM_HEADROOM_PCT {
        MIN_VRAM_HEADROOM_PCT
    } else if pct > MAX_VRAM_HEADROOM_PCT {
        MAX_VRAM_HEADROOM_PCT
    } else {
        pct
    }
}

impl HeterogeneousInferenceEngine {
    /// Load `tokenizer.json`, `model.saebyeok-hot` (`DHHOT002`, streamed in `<= 16 MiB` chunks with
    /// Host-Tail `BF16` `TokenEmbed` excluded from GPU VRAM), and `model.saebyeok-slab` (`DHSLAB02`,
    /// single-path kernel-reclaimable file-backed `ReadOnlyFileMmap` with `0` anonymous full-file
    /// copy) using the default Clause 8 `12.0%` free-VRAM floor.
    pub fn load(model_dir: &Path, prefer_sim: bool, max_seq_len: usize) -> Result<Self, String> {
        Self::load_with_headroom(model_dir, prefer_sim, max_seq_len, MIN_VRAM_HEADROOM_PCT)
    }

    /// Load model artifacts with a custom runtime `--vram-headroom-pct` floor (clamped `>= 12.0%`).
    pub fn load_with_headroom(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
    ) -> Result<Self, String> {
        Self::load_with_headroom_and_ple_cap(
            model_dir,
            prefer_sim,
            max_seq_len,
            vram_headroom_pct,
            None,
        )
    }

    /// Load model artifacts with custom `--vram-headroom-pct` and optional `--ple-cache-mib` cap.
    pub fn load_with_headroom_and_ple_cap(
        model_dir: &Path,
        prefer_sim: bool,
        max_seq_len: usize,
        vram_headroom_pct: f64,
        ple_cache_mib: Option<f64>,
    ) -> Result<Self, String> {
        if max_seq_len == 0 {
            return Err("max_seq_len must be >= 1".to_owned());
        }
        let vram_headroom_pct = clamp_vram_headroom_pct(vram_headroom_pct);

        let tok_path = model_dir.join("tokenizer.json");
        let tok_json = fs::read_to_string(&tok_path)
            .map_err(|e| format!("failed to read '{}': {e}", tok_path.display()))?;
        let tokenizer = TokenizerCodec::from_tokenizer_json(&tok_json)
            .map_err(|e| format!("failed to parse '{}': {e}", tok_path.display()))?;

        // Read ONLY the 64 B `DHHOT002` header to configure `CortexPipelineConfig`; the payload is
        // streamed directly to GPU VRAM in `<= 16 MiB` chunks inside `HotGpuModelRuntime::load_from_file`.
        let hot_path = resolve_model_file(model_dir, DEFAULT_HOT_FILENAME, LEGACY_HOT_FILENAME);
        let hdr = {
            let mut f = File::open(&hot_path)
                .map_err(|e| format!("failed to open '{}': {e}", hot_path.display()))?;
            let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
            f.read_exact(&mut hdr_buf)
                .map_err(|e| format!("failed to read DHHOT002 header '{}': {e}", hot_path.display()))?;
            let hdr = HotWeightsHeader::from_le_bytes(&hdr_buf);
            if hdr.magic != SAEBYEOK_HOT_MAGIC
                || (hdr.abi_version != SAEBYEOK_HOT_ABI_VERSION
                    && hdr.abi_version != SAEBYEOK_HOT_ABI_VERSION_V3)
            {
                return Err(format!(
                    "invalid DHHOT002 header magic/abi in '{}'",
                    hot_path.display()
                ));
            }
            if !hdr.verify_crc32c() {
                return Err(format!(
                    "corrupted DHHOT002 header CRC32C in '{}'",
                    hot_path.display()
                ));
            }
            if hdr.num_layers == 0 || hdr.hidden_dim == 0 || hdr.intermediate_dim == 0 {
                return Err(format!(
                    "invalid zero topology in DHHOT002 header '{}'",
                    hot_path.display()
                ));
            }
            hdr
        };

        let num_layers = hdr.num_layers as usize;
        let h_dim = hdr.hidden_dim as usize;
        let i_dim = hdr.intermediate_dim as usize;
        let experts_per_layer = hdr.experts_per_layer as usize;
        let vocab_size = hdr.vocab_size as usize;

        // Size per-layer Pinned-DMA transfer to `hidden_dim * 4 B` (aligned up to 64 B, clamped to
        // `64..=262_144 B`) so `f32` cold-expert vectors fit directly in 1 Pinned-DMA per layer.
        let raw_act_bytes = h_dim
            .checked_mul(4)
            .ok_or_else(|| "hidden_dim * 4 overflow".to_owned())?;
        let aligned_act_bytes = raw_act_bytes
            .div_ceil(MIN_LAYER_ACTIVATION_DMA_BYTES)
            .saturating_mul(MIN_LAYER_ACTIVATION_DMA_BYTES)
            .clamp(MIN_LAYER_ACTIVATION_DMA_BYTES, MAX_LAYER_ACTIVATION_DMA_BYTES);

        let cfg = CortexPipelineConfig::new(num_layers, aligned_act_bytes)
            .map_err(|e| format!("invalid CortexPipelineConfig: {e}"))?;
        let mut cortex = open_hot_cortex_with_config(prefer_sim, cfg)
            .map_err(|e| format!("failed to open HotCortexPort: {e}"))?;
        let _ = cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("initial P0 wake failed: {e}"))?;

        let i8_hot_store: Option<Arc<ColdI8ExpertMmapStore>> =
            if cortex.backend_kind() == CortexBackendKind::CudaDriver {
                ColdI8ExpertMmapStore::open(&hot_path)
                    .map_err(|e| format!("ColdI8ExpertMmapStore::open failed: {e}"))?
                    .map(Arc::new)
            } else {
                None
            };

        let mut gpu = if i8_hot_store.is_some() {
            HotGpuModelRuntime::load_from_file_elastic_spine(&mut *cortex, &hot_path, max_seq_len)
                .map_err(|e| format!("HotGpuModelRuntime::load_from_file_elastic_spine failed: {e}"))?
        } else {
            HotGpuModelRuntime::load_from_file(&mut *cortex, &hot_path, max_seq_len)
                .map_err(|e| format!("HotGpuModelRuntime::load_from_file failed: {e}"))?
        };

        // Validate optional `model.saebyeok-vis` (`DHVIS001`) 64 B header at boot but defer
        // `436 MiB` GPU upload lazily until the first multimodal image turn so text-only
        // inference reclaims `+7` `64 MiB` elastic VQ cache chunks (`+196` global slots) while
        // preserving the `>= 12%` free-VRAM safety floor.
        let vis_path = resolve_model_file(model_dir, DEFAULT_VIS_FILENAME, LEGACY_VIS_FILENAME);
        let (vision_path, vision_file_bytes) = if vis_path.is_file() {
            let mut vf = File::open(&vis_path)
                .map_err(|e| format!("failed to open '{}': {e}", vis_path.display()))?;
            let vlen = vf
                .metadata()
                .map_err(|e| format!("failed to stat '{}': {e}", vis_path.display()))?
                .len();
            let mut vbuf = [0u8; VISION_WEIGHTS_HEADER_SIZE];
            vf.read_exact(&mut vbuf)
                .map_err(|e| format!("failed to read DHVIS001 header '{}': {e}", vis_path.display()))?;
            let vhdr = VisionWeightsHeader::from_le_bytes(&vbuf);
            if vhdr.magic != SAEBYEOK_VIS_MAGIC
                || vhdr.abi_version != SAEBYEOK_VIS_ABI_VERSION
                || !vhdr.verify_crc32c()
            {
                return Err(format!("invalid DHVIS001 header in '{}'", vis_path.display()));
            }
            if vhdr.out_hidden_size != hdr.hidden_dim {
                return Err(format!(
                    "vision out_hidden_size ({}) != text hidden_dim ({})",
                    vhdr.out_hidden_size, hdr.hidden_dim
                ));
            }
            (Some(vis_path), vlen)
        } else {
            (None, 0)
        };
        let vision: Option<VisionGpuModelRuntime> = None;

        // Clause 13 single-path kernel-reclaimable file-backed `DHSLAB02` (`MAP_SHARED` +
        // `MADV_HUGEPAGE`, `0` anonymous full-file RAM copy; keeps up to `MemAvailable - 6 GiB`
        // hot in page cache when `!prefer_sim` instead of indiscriminately dropping on boot!).
        let slab_path = resolve_model_file(model_dir, DEFAULT_SLAB_FILENAME, LEGACY_SLAB_FILENAME);
        let warm_slab_budget_bytes: usize = if prefer_sim {
            0
        } else {
            let (_tot_mib, avail_mib) = read_host_meminfo_mib();
            let keep_mib = (avail_mib - 6144.0).max(0.0) as u64;
            usize::try_from(keep_mib.saturating_mul(1024 * 1024)).unwrap_or(0)
        };
        let slab_gen = LoadedSuperSlabGeneration::from_file_with_warm_budget(
            &slab_path,
            warm_slab_budget_bytes,
        )
        .map_err(|e| format!("invalid DHSLAB02 image '{}': {e}", slab_path.display()))?;
        let slab_hdr = slab_gen.header();
        let slab_topo = slab_gen.topology();
        if slab_gen.layers().len() != num_layers
            || slab_hdr.layer_count != u32::from(hdr.num_layers)
            || slab_hdr.experts_per_layer != u32::from(hdr.experts_per_layer)
            || slab_topo.hidden_dim != hdr.hidden_dim
            || slab_topo.intermediate_dim != hdr.intermediate_dim
        {
            return Err(format!(
                "topology mismatch between model.saebyeok-hot (layers={}, experts={}, H={}, I={}) and model.saebyeok-slab (layers={}, desc_layers={}, experts={}, H={}, I={})",
                hdr.num_layers,
                hdr.experts_per_layer,
                hdr.hidden_dim,
                hdr.intermediate_dim,
                slab_hdr.layer_count,
                slab_gen.layers().len(),
                slab_hdr.experts_per_layer,
                slab_topo.hidden_dim,
                slab_topo.intermediate_dim,
            ));
        }

        let slab_q4_quant = slab_gen.detected_q4_quant_kind();
        let slab_store = Arc::new(EpochSlabStore::new(slab_gen, 16));
        let cold_pool = Arc::new(
            ColdExpertWorkerPool::with_i8_hot_store(
                Arc::clone(&slab_store),
                i8_hot_store.clone(),
                h_dim,
                i_dim,
                0,
            )
            .map_err(|e| format!("ColdExpertWorkerPool::with_i8_hot_store failed: {e}"))?,
        );

        // Load optional orthogonal `DHSLEEP1` `Gen A/B` companion bank (`model.saebyeok-sleep`),
        // strictly enforcing `model_num_layers`, `hidden_dim`, and `target_layer_idx + 1 == num_layers`.
        let sleep_path = resolve_model_file(
            model_dir,
            DEFAULT_SLEEP_BANK_FILENAME,
            LEGACY_SLEEP_BANK_FILENAME,
        );
        let (sleep_store, sleep_init_rank) = if sleep_path.is_file() {
            let loaded_sleep = SleepBankAbFile::open_or_recover(
                &sleep_path,
                Some(u32::from(hdr.num_layers)),
                Some(hdr.hidden_dim),
            )
            .map_err(|e| format!("invalid DHSLEEP1 bank '{}': {e}", sleep_path.display()))?;
            let r = loaded_sleep.header().rank as usize;
            (EpochSleepBankStore::with_generation(Arc::new(loaded_sleep)), r)
        } else {
            (EpochSleepBankStore::empty(), DEFAULT_SLEEP_MICRO_RANK as usize)
        };
        let sleep_scratch_len = sleep_init_rank.max(DEFAULT_SLEEP_MICRO_RANK as usize);

        let lut_disp = Vq165LutDispatcher::new();
        let queues = LyapunovDeficitQueues::default();
        let lookahead_policy = AdaptiveLookaheadPolicy::default();
        let sensory_ring = VolatileSensoryRing::new(4096);
        let staging_ring = CoalescingWriteStagingRing::new()
            .map_err(|e| format!("failed to initialize CoalescingWriteStagingRing: {e:?}"))?;

        let valid_vocab_mask: Vec<bool> = (0..vocab_size)
            .map(|id| tokenizer.id_to_token(id as u32).is_some())
            .collect();
        if !valid_vocab_mask.iter().any(|&ok| ok) {
            return Err("tokenizer has no valid token IDs within model vocab_size".to_owned());
        }
        gpu.reset_state(&mut *cortex)
            .map_err(|e| format!("HotGpuModelRuntime::reset_state failed: {e}"))?;
        gpu.upload_valid_vocab_mask(&mut *cortex, &valid_vocab_mask)
            .map_err(|e| format!("HotGpuModelRuntime::upload_valid_vocab_mask failed: {e}"))?;

        let session_shortlist_ring = SessionShortlistRing::for_cap(ShortlistCap::Cap16K);
        {
            let universal = build_universal_shortlist_for_tokenizer(
                &tokenizer,
                vocab_size,
                ShortlistCap::Cap16K,
                Some(&session_shortlist_ring),
            );
            if !universal.token_ids.is_empty() {
                gpu.upload_shortlist_ids(&mut *cortex, &universal.token_ids)
                    .map_err(|e| format!("HotGpuModelRuntime::upload_shortlist_ids failed: {e}"))?;
            }
        }

        let expert_slice_bytes = if let Some(q4_q) = slab_q4_quant {
            let q4_layout =
                ColdExpertQ4FfnHeader::canonical_layout(h_dim as u32, i_dim as u32, q4_q)
                    .map_err(|e| format!("ColdExpertQ4FfnHeader::canonical_layout failed: {e}"))?;
            q4_layout.total_payload_bytes as usize
        } else {
            let vq_layout =
                ColdExpertVqFfnHeader::canonical_layout(h_dim as u32, i_dim as u32).map_err(|e| {
                    format!("ColdExpertVqFfnHeader::canonical_layout failed: {e}")
                })?;
            vq_layout.total_payload_bytes as usize
        };
        let i8_packed_bytes = if i8_hot_store.is_some() {
            ColdI8ExpertMmapStore::packed_slot_bytes(h_dim, i_dim)
        } else {
            0
        };
        let slot_stride = expert_slice_bytes.div_ceil(64).saturating_mul(64);
        let chunk_bytes = match cortex.backend_kind() {
            CortexBackendKind::CudaDriver => DEFAULT_VQ_CACHE_CHUNK_BYTES,
            CortexBackendKind::SimFallback => slot_stride
                .saturating_mul(2)
                .min(16 * 1024 * 1024)
                .max(slot_stride),
        };
        let slots_per_chunk = (chunk_bytes / slot_stride.max(1)).max(1);
        let vq_plan_bytes_per_expert = match cortex.backend_kind() {
            CortexBackendKind::CudaDriver => slot_stride,
            CortexBackendKind::SimFallback => (CHUNK_BYTES / slots_per_chunk).max(slot_stride),
        };
        let static_hot_per_layer = (0..num_layers)
            .map(|l| gpu.hot_experts_in_layer(l))
            .min()
            .unwrap_or(0);
        let max_non_hot_experts: usize = (0..num_layers)
            .map(|l| experts_per_layer.saturating_sub(gpu.hot_experts_in_layer(l)))
            .sum();
        let vq_max_chunks_cap = max_non_hot_experts.div_ceil(slots_per_chunk);

        let vram_total_mib = cortex.device_caps().total_vram_bytes as f64 / (1024.0 * 1024.0);
        let vram_floor_mib = compute_free_vram_floor_mib_pct(vram_total_mib, vram_headroom_pct);

        let mtp_hot_path = resolve_model_file(
            model_dir,
            DEFAULT_MTP_HOT_FILENAME,
            LEGACY_MTP_HOT_FILENAME,
        );
        let mtp_slab_path = resolve_model_file(
            model_dir,
            DEFAULT_MTP_SLAB_FILENAME,
            LEGACY_MTP_SLAB_FILENAME,
        );
        let (mtp_gpu, mtp_slab_store, mtp_cold_pool, mtp_slab_q4_quant, mtp_total_cold_experts) =
            if gpu.is_hc4() && mtp_hot_path.is_file() && mtp_slab_path.is_file() {
                match HotGpuModelRuntime::load_mtp_from_file(&mut *cortex, &mtp_hot_path, max_seq_len)
                {
                    Ok(mut m_gpu) => {
                        let m_warm_budget: usize = if prefer_sim { 0 } else { 1024 * 1024 * 1024 };
                        let m_gen = LoadedSuperSlabGeneration::from_file_with_warm_budget(
                            &mtp_slab_path,
                            m_warm_budget,
                        )
                        .map_err(|e| format!("invalid MTP DHSLAB02: {e}"))?;
                        let m_cold_count = m_gen
                            .layers()
                            .first()
                            .map_or(0, |l| l.cold_expert_count as usize);
                        let m_q4_quant = m_gen.detected_q4_quant_kind();
                        let m_store = Arc::new(EpochSlabStore::new(m_gen, 8));
                        let m_pool = Arc::new(
                            ColdExpertWorkerPool::with_i8_hot_store(
                                Arc::clone(&m_store),
                                None,
                                h_dim,
                                i_dim,
                                0,
                            )
                            .map_err(|e| format!("MTP ColdExpertWorkerPool failed: {e}"))?,
                        );
                        let free_after_mtp_mib =
                            cortex.query_free_vram_bytes() as f64 / (1024.0 * 1024.0);
                        if m_cold_count > 0 && free_after_mtp_mib > vram_floor_mib + 128.0 {
                            if let Some(mq) = m_q4_quant {
                                let _ = m_gpu.init_elastic_q4_expert_cache(
                                    &mut *cortex,
                                    mq,
                                    chunk_bytes,
                                    1,
                                );
                            } else {
                                let _ = m_gpu.init_elastic_mixed_expert_cache(
                                    &mut *cortex,
                                    expert_slice_bytes,
                                    0,
                                    chunk_bytes,
                                    1,
                                );
                            }
                        }
                        (
                            Some(m_gpu),
                            Some(m_store),
                            Some(m_pool),
                            m_q4_quant,
                            m_cold_count,
                        )
                    }
                    Err(_) => (None, None, None, None, 0),
                }
            } else {
                (None, None, None, None, 0)
            };

        let vram_free_mib = cortex.query_free_vram_bytes() as f64 / (1024.0 * 1024.0);
        let (init_chunks, _) = plan_elastic_chunks_dynamic(
            vram_total_mib,
            vram_free_mib,
            vram_headroom_pct,
            0,
            vq_max_chunks_cap,
            num_layers,
            experts_per_layer,
            static_hot_per_layer,
            vq_plan_bytes_per_expert,
        );
        let init_chunks = init_chunks.min(vq_max_chunks_cap);

        let global_slots = if let Some(q4_q) = slab_q4_quant {
            gpu.init_elastic_q4_expert_cache(&mut *cortex, q4_q, chunk_bytes, init_chunks)
                .map_err(|e| {
                    format!("HotGpuModelRuntime::init_elastic_q4_expert_cache failed: {e}")
                })?
        } else {
            gpu.init_elastic_mixed_expert_cache(
                &mut *cortex,
                expert_slice_bytes,
                i8_packed_bytes,
                chunk_bytes,
                init_chunks,
            )
            .map_err(|e| {
                format!("HotGpuModelRuntime::init_elastic_mixed_expert_cache failed: {e}")
            })?
        };

        let mut wtinylfu = GlobalWTinyLfuTracker::new(num_layers, experts_per_layer);
        if global_slots > 0 && i8_hot_store.is_none() && gpu.hot_experts_in_layer(0) > 0 {
            let reader = slab_store
                .acquire_reader()
                .map_err(|e| format!("slab_store.acquire_reader for VQ cache init failed: {e}"))?;
            if let Some(gen) = reader.generation() {
                let mut populated = 0usize;
                'boot_fill: for eid in 0..experts_per_layer {
                    let eid_u32 = eid as u32;
                    for l in 0..num_layers {
                        if populated >= global_slots {
                            break 'boot_fill;
                        }
                        if gpu.has_hot_expert(l, eid_u32) {
                            continue;
                        }
                        if let Some((_sub, cold_slice)) = gen.layer_expert_slice(l, eid_u32) {
                            let uploaded = if is_cold_expert_q4_ffn_slice(cold_slice) {
                                gpu.evict_or_upload_q4_expert_global(
                                    &mut *cortex,
                                    l,
                                    eid_u32,
                                    cold_slice,
                                    1,
                                    None,
                                )
                                .map_err(|e| {
                                    format!(
                                        "initial evict_or_upload_q4_expert_global(l={l}, e={eid_u32}) failed: {e}"
                                    )
                                })?
                            } else {
                                gpu.evict_or_upload_vq_expert_global(
                                    &mut *cortex,
                                    l,
                                    eid_u32,
                                    cold_slice,
                                    1,
                                    None,
                                )
                                .map_err(|e| {
                                    format!(
                                        "initial evict_or_upload_vq_expert_global(l={l}, e={eid_u32}) failed: {e}"
                                    )
                                })?
                            };
                            if uploaded {
                                wtinylfu.mark_boot_resident(l, eid);
                                populated += 1;
                            }
                        }
                    }
                }
            }
        }
        let post_init_free_mib = cortex.query_free_vram_bytes() as f64 / (1024.0 * 1024.0);
        let vram_pressure = post_init_free_mib < vram_floor_mib;

        let ple_path = resolve_model_file(model_dir, DEFAULT_PLE_FILENAME, LEGACY_PLE_FILENAME);
        let (ple_worker, ple_eos_id) = if gpu.ple_layer_idx().is_some() && ple_path.is_file() {
            let (ram_total_mib, ram_avail_mib) = read_host_meminfo_mib();
            let fixed_rss_mib = 1024.0;
            let used_other_mib = (ram_total_mib - ram_avail_mib - fixed_rss_mib).max(0.0);
            let _scoped_cap = if ple_cache_mib.is_some() {
                Some(with_scoped_ple_budget_cap_mib(ple_cache_mib))
            } else {
                None
            };
            let store = PleDirectStore::open_read_only(
                &ple_path,
                cfg!(target_os = "linux"),
                ram_total_mib,
                fixed_rss_mib,
                used_other_mib,
                None,
            )
            .map_err(|e| format!("PleDirectStore::open_read_only('{}') failed: {e}", ple_path.display()))?;
            let eos = store.header().eos_token_id;
            let worker = PleOverlapWorker::spawn(store)?;
            (Some(worker), eos)
        } else {
            (None, tokenizer.endoftext_id().unwrap_or(248_044))
        };

        let mtp_available = mtp_gpu.is_some();
        let hybrid_gate = HybridSamMtpGate::new(mtp_available, MTP_1L_SHORTLIST_16K_DRAFT_MS);

        let turn_trace_len = MAX_TURN_ANCHOR_TRACE
            .checked_mul(h_dim)
            .ok_or_else(|| "MAX_TURN_ANCHOR_TRACE * hidden_dim overflow".to_owned())?;
        let promo_cap = num_layers.saturating_mul(8 * MAX_BATCH_M).max(16);
        let gpu_sampler = GpuParallelSampler::init(&mut *cortex, vocab_size).ok();

        Ok(Self {
            tokenizer,
            cortex,
            gpu,
            vision,
            vision_path,
            vision_file_bytes,
            slab_store,
            i8_hot_store,
            cold_pool,
            sleep_store,
            lut_disp,
            queues,
            lookahead_policy,
            sensory_ring,
            staging_ring,
            vq_max_chunks_cap,
            vram_headroom_pct,
            vq_slot_bytes: slot_stride,
            vq_plan_bytes_per_expert,
            was_idle_reclaimed: false,
            ple_needs_wake_expand: false,
            prefix_cache: Vec::new(),
            simulated_external_vram_bytes: 0,
            vram_leases: VramLeaseTable::new(),
            last_vram_free_mib: post_init_free_mib,
            last_vram_floor_mib: vram_floor_mib,
            vram_pressure,
            turn_vram_shrink_chunks: 0,
            turn_vram_grow_chunks: 0,
            wtinylfu,
            token_step_idx: 0,
            sam: CausalSuffixAutomatonDrafter::new(),
            ridge_gate: CausalOnlineRidgeGate::default(),
            online_spec_gate: OnlineCostRatioSpecGate::new(),
            prompt_lookup_ring: PromptLookupRing::new(),
            gpu_sampler,
            pending_extended_sampling: None,
            last_turn_timings: TurnTimingsReport::default(),
            last_kv_free_pct: 100.0,
            speculative_enabled: true,
            turn_spec_steps_m1: 0,
            turn_spec_steps_m2: 0,
            turn_spec_steps_m4: 0,
            turn_spec_proposed_drafts: 0,
            turn_spec_accepted_drafts: 0,
            profiling_enabled: false,
            turn_phase_timings: TurnPhaseTimings::default(),
            pos: 0,
            mrope_next_pos: 0,
            turn_counter: 0,
            last_cold_simd_backend: None,
            last_pipeline_ms: 0.0,
            turn_hot_expert_evals: 0,
            turn_cold_expert_evals: 0,
            total_hot_expert_evals: 0,
            total_cold_expert_evals: 0,
            h_gpu_ema: 0.75,
            turn_sleep_micro_expert_hits: 0,
            total_sleep_micro_expert_hits: 0,
            last_routing_dispersion: 0.0,
            hidden_batch: core::array::from_fn(|_| vec![0.0f32; h_dim]),
            post_norm_batch: core::array::from_fn(|_| vec![0.0f32; h_dim]),
            last_step_final_post_norms: core::array::from_fn(|_| vec![0.0f32; h_dim]),
            last_final_post_norm: vec![0.0f32; h_dim],
            turn_post_norm_trace: vec![0.0f32; turn_trace_len],
            turn_post_norm_count: 0,
            sleep_scratch_inter: vec![0.0f32; sleep_scratch_len],
            sleep_delta: vec![0.0f32; h_dim],
            cold_q24_batch: core::array::from_fn(|_| vec![0i64; h_dim]),
            act_i8_batch: core::array::from_fn(|_| vec![0i8; h_dim]),
            act_scales_batch: [0.0f32; MAX_BATCH_M],
            topk_ids_batch: [[0u32; MAX_ROUTER_TOP_K]; MAX_BATCH_M],
            topk_weights_batch: [[0.0f32; MAX_ROUTER_TOP_K]; MAX_BATCH_M],
            dispersions_batch: [0.0f32; MAX_BATCH_M],
            gpu_experts_batch: core::array::from_fn(|_| Vec::with_capacity(MAX_ROUTER_TOP_K)),
            cold_experts_batch: core::array::from_fn(|_| Vec::with_capacity(MAX_ROUTER_TOP_K)),
            logits: vec![0.0f32; vocab_size],
            masked_logits: vec![f32::NEG_INFINITY; vocab_size],
            valid_vocab_mask,
            promo_candidates: Vec::with_capacity(promo_cap),
            i8_promo_scratch: vec![0u8; i8_packed_bytes],
            ple_worker,
            ple_eos_id,
            ple_prev_tok1: ple_eos_id,
            ple_prev_tok2: ple_eos_id,
            ple_seg_pos: 0,
            ple_batch_tokens: [ple_eos_id; MAX_BATCH_M],
            ple_emb_batch: [[0.0f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM]; MAX_BATCH_M],
            ple_hits: 0,
            ple_misses: 0,
            mtp_gpu,
            _mtp_slab_store: mtp_slab_store,
            mtp_cold_pool,
            mtp_enabled: mtp_available,
            mtp_batched_kv_prefill_enabled: true,
            mtp_total_cold_experts,
            mtp_pos: 0,
            mtp_kv_only_batches: 0,
            mtp_full_router_batches: 0,
            hybrid_gate,
            turn_mtp_draft_steps: 0,
            turn_mtp_proposed_drafts: 0,
            turn_mtp_accepted_drafts: 0,
            mtp_hidden_scratch: vec![0.0f32; h_dim],
            mtp_hidden_batch_scratch: core::array::from_fn(|_| vec![0.0f32; h_dim]),
            mtp_post_norm_scratch: vec![0.0f32; h_dim],
            mtp_cold_q24_scratch: vec![0i64; h_dim],
            mtp_act_i8_scratch: vec![0i8; h_dim],
            slab_q4_quant,
            mtp_slab_q4_quant,
            hot_path,
            lm_head_lora: None,
            final_norm_mirror: None,
            final_h_norm_scratch: Vec::new(),
            hc_streams_scratch: Vec::new(),
            hc_norm_scratch: Vec::new(),
            hc_u_scratch: Vec::new(),
            hc_g_scratch: Vec::new(),
            hc_q_i8_scratch: Vec::new(),
            batch_logits: Vec::new(),
            session_shortlist_ring,
        })
    }

    /// Total live GPU device bytes allocated by this engine (`0` after [`Self::release_gpu_resources`]).
    #[must_use]
    pub fn allocated_device_bytes(&self) -> u64 {
        self.cortex.allocated_device_bytes()
    }

    /// Detected 4-bit cold-expert quantization kind (`Iq4Xs` / `Q4K`) when running a `Q4FF` slab.
    #[must_use]
    pub const fn slab_q4_quant(&self) -> Option<WeightQuantKind> {
        self.slab_q4_quant
    }

    /// Current KV sequence position (forwarded tokens in the active turn).
    #[must_use]
    pub const fn seq_pos(&self) -> usize {
        self.pos
    }

    /// Current `1L MTP` KV sequence position.
    #[must_use]
    pub const fn mtp_pos(&self) -> usize {
        self.mtp_pos
    }

    /// Current `DHPLE001` segment position counter.
    #[must_use]
    pub const fn ple_seg_pos(&self) -> usize {
        self.ple_seg_pos
    }

    /// Explicitly release ALL GPU device allocations (`gpu_sampler`, `mtp_gpu`, `vision`, GPU LoRA,
    /// `gpu`) before cross-family hot-swap, returning remaining allocated bytes (`0` expected).
    pub fn release_gpu_resources(&mut self) -> Result<u64, String> {
        if let Some(mut sampler) = self.gpu_sampler.take() {
            let _ = sampler.release(&mut *self.cortex);
        }
        if let Some(mut mtp) = self.mtp_gpu.take() {
            let _ = mtp.release(&mut *self.cortex);
        }
        if let Some(mut vis) = self.vision.take() {
            let _ = vis.release(&mut *self.cortex);
        }
        let _ = self.gpu.clear_lm_head_lora(&mut *self.cortex);
        self.gpu
            .release(&mut *self.cortex)
            .map_err(|e| format!("HotGpuModelRuntime::release failed: {e}"))?;
        Ok(self.cortex.allocated_device_bytes())
    }

    #[must_use]
    pub fn backend_kind(&self) -> CortexBackendKind {
        self.cortex.backend_kind()
    }

    #[must_use]
    pub fn header(&self) -> &HotWeightsHeader {
        self.gpu.header()
    }

    #[must_use]
    pub fn gpu_upload_bytes(&self) -> usize {
        self.gpu.gpu_upload_bytes()
    }

    #[must_use]
    pub fn host_tail_embed_bytes(&self) -> u64 {
        self.gpu.host_tail_embed_bytes()
    }

    #[must_use]
    pub fn hot_experts_in_layer(&self, layer_idx: usize) -> usize {
        self.gpu.hot_experts_in_layer(layer_idx)
    }

    #[must_use]
    pub fn slab_store(&self) -> &EpochSlabStore {
        &self.slab_store
    }

    #[must_use]
    pub fn cold_pool_workers(&self) -> usize {
        self.cold_pool.num_workers()
    }

    #[must_use]
    pub fn vq_cache_slots_per_layer(&self) -> usize {
        self.gpu.vq_cache_slots_per_layer()
    }

    #[must_use]
    pub fn vq_cache_active_chunks(&self) -> usize {
        self.gpu.vq_cache_active_chunks()
    }

    #[must_use]
    pub fn vq_cache_global_capacity(&self) -> usize {
        self.gpu.vq_cache_global_capacity()
    }

    #[must_use]
    pub fn vq_cache_slots_per_chunk(&self) -> usize {
        self.gpu.vq_cache_slots_per_chunk()
    }

    #[must_use]
    pub const fn vram_pressure(&self) -> bool {
        self.vram_pressure
    }

    #[must_use]
    pub const fn kv_quant_mode(&self) -> KvQuantMode {
        self.gpu.kv_quant_mode()
    }

    /// Switch active KV cache quantization mode cleanly and invalidate incompatible prefix cache entries.
    pub fn set_kv_quant_mode(&mut self, mode: KvQuantMode) -> Result<(), String> {
        self.gpu
            .set_kv_quant_mode(&mut *self.cortex, mode)
            .map_err(|e| format!("HotGpuModelRuntime::set_kv_quant_mode({mode:?}) failed: {e}"))?;
        if let Some(ref mut mtp) = self.mtp_gpu {
            mtp.set_kv_quant_mode(&mut *self.cortex, mode)
                .map_err(|e| format!("MTP set_kv_quant_mode({mode:?}) failed: {e}"))?;
        }
        self.prefix_cache.clear();
        self.pos = 0;
        self.mtp_pos = 0;
        self.mrope_next_pos = 0;
        Ok(())
    }

    /// Stage optional OpenAI/v3.5 extended sampling parameters for the next turn (consumed once).
    pub fn set_pending_extended_sampling(&mut self, params: Option<ExtendedSamplingParams>) {
        self.pending_extended_sampling = params;
    }

    /// Live per-turn timing/speculation/`SOL%`/cache telemetry snapshot from the last completed turn.
    #[must_use]
    pub const fn last_turn_timings(&self) -> TurnTimingsReport {
        self.last_turn_timings
    }

    /// Live remaining KV cache slot capacity percentage (`0.0..=100.0`).
    #[must_use]
    pub const fn last_kv_free_pct(&self) -> f32 {
        self.last_kv_free_pct
    }

    #[must_use]
    pub const fn online_spec_gate(&self) -> &OnlineCostRatioSpecGate {
        &self.online_spec_gate
    }

    #[must_use]
    pub const fn prompt_lookup_ring(&self) -> &PromptLookupRing {
        &self.prompt_lookup_ring
    }

    #[must_use]
    pub const fn speculative_decoding_enabled(&self) -> bool {
        self.speculative_enabled
    }

    /// Enable or disable Clause 10 adaptive `M = 1..4` speculative verification (default `true`).
    /// Disabling forces strict `M = 1` execution and skips unused `1L MTP` prefill steps.
    pub fn set_speculative_decoding_enabled(&mut self, enabled: bool) {
        self.speculative_enabled = enabled;
    }

    pub fn set_mtp_enabled(&mut self, enabled: bool) {
        self.mtp_enabled = enabled && self.mtp_gpu.is_some();
        self.hybrid_gate.mtp_available = self.mtp_enabled;
    }

    #[inline]
    const fn should_advance_mtp_kv(&self) -> bool {
        self.speculative_enabled && self.mtp_enabled && self.mtp_gpu.is_some()
    }

    #[must_use]
    pub const fn is_hc4(&self) -> bool {
        self.gpu.is_hc4()
    }

    #[must_use]
    pub const fn has_ple(&self) -> bool {
        self.ple_worker.is_some()
    }

    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp_gpu.is_some()
    }

    #[must_use]
    pub const fn mtp_batched_kv_prefill_enabled(&self) -> bool {
        self.mtp_batched_kv_prefill_enabled
    }

    pub fn set_mtp_batched_kv_prefill_enabled(&mut self, enabled: bool) {
        self.mtp_batched_kv_prefill_enabled = enabled;
    }

    /// Cumulative `(kv_only_zero_sync_batches, full_router_warmfill_batches)` executed by MTP KV advance.
    #[must_use]
    pub const fn mtp_prefill_batch_stats(&self) -> (u64, u64) {
        (self.mtp_kv_only_batches, self.mtp_full_router_batches)
    }

    /// Lookup a single token's `2048`-dim `DHPLE001` embedding directly through the engine's
    /// persistent `PleOverlapWorker` store (for exact parity testing).
    pub fn debug_lookup_ple_token(
        &mut self,
        w_curr: u32,
        w_prev1: u32,
        w_prev2: u32,
        pos_in_segment: usize,
        out_2048: &mut [f32; PLE_TOTAL_HEADS * PLE_HEAD_DIM],
    ) -> Result<bool, String> {
        let Some(ref mut worker) = self.ple_worker else {
            return Ok(false);
        };
        match worker.with_store_mut(|ple| {
            ple.lookup_token_ple_into(
                u64::from(w_curr),
                u64::from(w_prev1),
                u64::from(w_prev2),
                pos_in_segment,
                out_2048,
            )
            .map_err(|e| format!("PleDirectStore::lookup_token_ple_into failed: {e}"))
        }) {
            Some(Ok(_)) => Ok(true),
            Some(Err(e)) => Err(e),
            None => Err("PleOverlapWorker store lock unavailable".to_owned()),
        }
    }

    /// Attach or detach an orthogonal PEFT `lm_head` LoRA adapter (`0 B` base weight mutation,
    /// `0.0` drift on all `L1..L_N` KV / `DeltaNet` caches).
    ///
    /// Uploads compact `<= 18.4 MB` `lm_head` LoRA (`A` F32 + `B` BF16/F32) directly onto GPU VRAM
    /// (`B0`), unlocking on-device `GreedyStats` (`16 B` DtoH), `GpuParallelSampler` (`4 B` DtoH),
    /// and `M = 2..4` `HC4` (`PromptLookup` + `1L MTP` + `SAM`) speculative verification!
    pub fn set_lm_head_lora(&mut self, adapter: Option<LmHeadLoraAdapter>) -> Result<(), String> {
        let h_dim = self.gpu.header().hidden_dim as usize;
        let vocab_size = self.gpu.header().vocab_size as usize;
        if let Some(ref lora) = adapter {
            if lora.hidden_dim() != h_dim || lora.vocab_size() != vocab_size {
                return Err(format!(
                    "lm_head LoRA shape mismatch: adapter is ({}, {}), model is ({}, {})",
                    lora.hidden_dim(),
                    lora.vocab_size(),
                    h_dim,
                    vocab_size
                ));
            }
            self.gpu
                .upload_lm_head_lora(
                    &mut *self.cortex,
                    lora.rank(),
                    lora.scale(),
                    lora.a_f32(),
                    lora.b_gpu_bytes(),
                    lora.b_gpu_is_bf16(),
                )
                .map_err(|e| format!("HotGpuModelRuntime::upload_lm_head_lora failed: {e}"))?;
            if self.final_norm_mirror.is_none() {
                let mirror =
                    FinalNormMirror::load_from_hot_file(&self.hot_path, self.gpu.is_hc4())?;
                if self.final_h_norm_scratch.len() != h_dim {
                    self.final_h_norm_scratch.resize(h_dim, 0.0);
                }
                if let FinalNormMirror::Hc4Final {
                    hc_count,
                    hc_lowrank,
                    ..
                } = &mirror
                {
                    let hc_flat = (*hc_count) * h_dim;
                    self.hc_streams_scratch.resize(hc_flat, 0.0);
                    self.hc_norm_scratch.resize(hc_flat, 0.0);
                    self.hc_u_scratch.resize(*hc_lowrank, 0.0);
                    self.hc_g_scratch.resize(hc_flat, 0.0);
                    self.hc_q_i8_scratch.resize(hc_flat.max(*hc_lowrank), 0);
                }
                self.final_norm_mirror = Some(mirror);
            }
        } else {
            self.gpu
                .clear_lm_head_lora(&mut *self.cortex)
                .map_err(|e| format!("HotGpuModelRuntime::clear_lm_head_lora failed: {e}"))?;
        }
        self.lm_head_lora = adapter;
        Ok(())
    }

    /// Load and attach a PEFT `lm_head` LoRA adapter from a PEFT directory or `.safetensors` file.
    pub fn load_lm_head_lora(&mut self, path: &Path) -> Result<(), String> {
        let h_dim = self.gpu.header().hidden_dim as usize;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let adapter = LmHeadLoraAdapter::load_from_path(path, h_dim, vocab_size)?;
        self.set_lm_head_lora(Some(adapter))
    }

    #[must_use]
    pub const fn has_lm_head_lora(&self) -> bool {
        self.lm_head_lora.is_some()
    }

    #[must_use]
    pub const fn has_gpu_lm_head_lora(&self) -> bool {
        self.gpu.has_gpu_lm_head_lora()
    }

    #[must_use]
    pub const fn lm_head_lora(&self) -> Option<&LmHeadLoraAdapter> {
        self.lm_head_lora.as_ref()
    }

    fn apply_lm_head_lora_for_current_m0(&mut self) -> Result<(), String> {
        let h_dim = self.gpu.header().hidden_dim as usize;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let Some(ref mirror) = self.final_norm_mirror else {
            return Err("lm_head_lora active without initialized FinalNormMirror".to_owned());
        };
        match mirror {
            FinalNormMirror::Hc4Final { .. } => {
                self.gpu
                    .download_hc_streams_row_f32(&mut *self.cortex, 0, &mut self.hc_streams_scratch)
                    .map_err(|e| format!("download_hc_streams_row_f32(lora m=0) failed: {e}"))?;
                mirror.compute_hc4_final_into(
                    &self.hc_streams_scratch,
                    &mut self.hc_norm_scratch,
                    &mut self.hc_u_scratch,
                    &mut self.hc_g_scratch,
                    &mut self.hc_q_i8_scratch,
                    &mut self.final_h_norm_scratch[..h_dim],
                )?;
            }
            FinalNormMirror::RmsNorm { .. } => {
                let mut h_refs: [&mut [f32]; 1] = [&mut self.hidden_batch[0][..h_dim]];
                self.gpu
                    .download_hidden_batch_on_device(&mut *self.cortex, 1, &mut h_refs)
                    .map_err(|e| format!("download_hidden_batch_on_device(lora m=0) failed: {e}"))?;
                mirror.compute_rms_norm_into(
                    &self.hidden_batch[0][..h_dim],
                    &mut self.final_h_norm_scratch[..h_dim],
                )?;
            }
        }
        if let Some(ref mut lora) = self.lm_head_lora {
            lora.try_apply_to_logits(
                &self.final_h_norm_scratch[..h_dim],
                &mut self.logits[..vocab_size],
            )?;
        }
        Ok(())
    }

    fn apply_lm_head_lora_from_downloaded_hidden(&mut self, m: usize) -> Result<(), String> {
        let h_dim = self.gpu.header().hidden_dim as usize;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let Some(ref mirror) = self.final_norm_mirror else {
            return Err("lm_head_lora active without initialized FinalNormMirror".to_owned());
        };
        mirror.compute_rms_norm_into(
            &self.hidden_batch[m][..h_dim],
            &mut self.final_h_norm_scratch[..h_dim],
        )?;
        if let Some(ref mut lora) = self.lm_head_lora {
            lora.try_apply_to_logits(
                &self.final_h_norm_scratch[..h_dim],
                &mut self.logits[..vocab_size],
            )?;
        }
        Ok(())
    }

    #[must_use]
    pub fn ple_cache_allocated_bytes(&self) -> usize {
        self.ple_worker
            .as_ref()
            .and_then(|w| w.with_store(PleDirectStore::allocated_cache_bytes))
            .unwrap_or(0)
    }

    #[must_use]
    pub fn ple_cache_mib_cap(&self) -> Option<f64> {
        self.ple_worker
            .as_ref()
            .and_then(|w| w.with_store(PleDirectStore::max_budget_mib_cap))
            .flatten()
    }

    pub fn set_ple_cache_mib_cap(&mut self, cap_mib: Option<f64>) -> Result<(), String> {
        if let Some(ref mut worker) = self.ple_worker {
            if let Some(res) = worker.with_store_mut(|ple| {
                ple.set_max_budget_mib_cap(cap_mib)
                    .map_err(|e| format!("PleDirectStore::set_max_budget_mib_cap failed: {e}"))
            }) {
                let _ = res?;
            }
        }
        Ok(())
    }

    #[must_use]
    pub const fn turn_mtp_stats(&self) -> (u64, u64, u64) {
        (
            self.turn_mtp_draft_steps,
            self.turn_mtp_proposed_drafts,
            self.turn_mtp_accepted_drafts,
        )
    }

    #[inline]
    fn advance_ple_context(&mut self, tokens: &[u32]) {
        let eos = self.ple_eos_id;
        for &tok in tokens {
            if tok == eos {
                self.ple_prev_tok1 = eos;
                self.ple_prev_tok2 = eos;
                self.ple_seg_pos = 0;
            } else {
                self.ple_prev_tok2 = self.ple_prev_tok1;
                self.ple_prev_tok1 = tok;
                self.ple_seg_pos = self.ple_seg_pos.saturating_add(1);
            }
        }
    }

    /// Advance `mtp.layers.0` KV cache by `1..=MAX_BATCH_M` tokens in a single batched GPU pass:
    /// runs `populate_mtp_layer0_kv_only_batch_on_device` with **`0` `cuMemcpyDtoH` host stalls**
    /// once MTP's elastic cache is warm (`!vq_cache_has_empty_slot()`) and Layer 0 is causal `GQA`.
    pub fn advance_mtp_kv_batch(
        &mut self,
        next_toks: &[u32],
        src_ms: &[usize],
    ) -> Result<(), String> {
        if next_toks.is_empty() {
            return Ok(());
        }
        if next_toks.len() != src_ms.len() || next_toks.len() > MAX_BATCH_M {
            return Err(format!(
                "advance_mtp_kv_batch invalid slice lengths (toks={}, src_ms={})",
                next_toks.len(),
                src_ms.len()
            ));
        }
        let Some(mut mtp_gpu) = self.mtp_gpu.take() else {
            return Ok(());
        };
        let res = (|| -> Result<(), String> {
            let Some(_mtp_pool) = self.mtp_cold_pool.as_ref() else {
                return Ok(());
            };
            let max_seq = mtp_gpu.max_seq_len();
            if self.mtp_pos >= max_seq {
                return Ok(());
            }
            let batch_m = next_toks.len().min(max_seq - self.mtp_pos);
            if batch_m == 0 {
                return Ok(());
            }
            self.gpu
                .copy_hc_streams_rows_to_mtp(&mut mtp_gpu, &mut *self.cortex, &src_ms[..batch_m])
                .map_err(|e| format!("copy_hc_streams_rows_to_mtp(m={batch_m}) failed: {e}"))?;
            let mut pos_thws = [[0u32; 3]; MAX_BATCH_M];
            for m in 0..batch_m {
                self.gpu
                    .begin_token_hidden(next_toks[m], &mut self.mtp_hidden_batch_scratch[m])
                    .map_err(|e| format!("MTP begin_token_hidden(batch m={m}) failed: {e}"))?;
                let p_m = (self.mtp_pos + m) as u32;
                pos_thws[m] = [p_m, p_m, p_m];
            }
            let embed_refs: [&[f32]; MAX_BATCH_M] = [
                &self.mtp_hidden_batch_scratch[0],
                &self.mtp_hidden_batch_scratch[1],
                &self.mtp_hidden_batch_scratch[2],
                &self.mtp_hidden_batch_scratch[3],
            ];
            mtp_gpu
                .begin_mtp_draft_batch_on_device(
                    &mut *self.cortex,
                    &embed_refs[..batch_m],
                    &pos_thws[..batch_m],
                    batch_m,
                )
                .map_err(|e| format!("begin_mtp_draft_batch_on_device(m={batch_m}) failed: {e}"))?;

            let mtp_needs_warm_fill = mtp_gpu.vq_cache_has_empty_slot()
                && self.mtp_total_cold_experts > mtp_gpu.vq_cache_occupied_slots();
            if !mtp_gpu.header().is_deltanet_layer(0) && !mtp_needs_warm_fill {
                mtp_gpu
                    .populate_mtp_layer0_kv_only_batch_on_device(
                        &mut *self.cortex,
                        self.mtp_pos,
                        batch_m,
                    )
                    .map_err(|e| {
                        format!("populate_mtp_layer0_kv_only_batch_on_device(m={batch_m}) failed: {e}")
                    })?;
                self.mtp_kv_only_batches = self.mtp_kv_only_batches.saturating_add(1);
            } else {
                let experts_per_layer = mtp_gpu.header().experts_per_layer as usize;
                let active_top_k = (mtp_gpu.header().active_top_k as usize)
                    .clamp(1, experts_per_layer.min(MAX_ROUTER_TOP_K));
                let mut topk_ids = [[0u32; MAX_ROUTER_TOP_K]; MAX_BATCH_M];
                let mut topk_weights = [[0.0f32; MAX_ROUTER_TOP_K]; MAX_BATCH_M];
                let mut disps = [0.0f32; MAX_BATCH_M];
                mtp_gpu
                    .run_layer_attn_and_router_topk_batch_on_device(
                        &mut *self.cortex,
                        0,
                        self.mtp_pos,
                        batch_m,
                        active_top_k,
                        &mut topk_ids,
                        &mut topk_weights,
                        &mut disps,
                    )
                    .map_err(|e| format!("MTP batched prefill attn+router failed: {e}"))?;
                if mtp_gpu.header().is_deltanet_layer(0) && batch_m > 1 {
                    mtp_gpu
                        .commit_speculative_deltanet_step_on_device(
                            &mut *self.cortex,
                            batch_m,
                            batch_m,
                        )
                        .map_err(|e| {
                            format!("MTP commit_speculative_deltanet_step_on_device failed: {e}")
                        })?;
                }
                if mtp_gpu.vq_cache_has_empty_slot() {
                    if let Some(m_store) = self._mtp_slab_store.as_ref() {
                        if let Ok(reader) = m_store.acquire_reader() {
                            if let Some(gen) = reader.generation() {
                                'warm: for row_topk in topk_ids.iter().take(batch_m) {
                                    for &eid in row_topk.iter().take(active_top_k) {
                                        if !mtp_gpu.vq_cache_has_empty_slot() {
                                            break 'warm;
                                        }
                                        if (eid as usize) < experts_per_layer
                                            && !mtp_gpu.has_cached_vq_expert(0, eid)
                                        {
                                            if let Some((_sub, sl)) = gen.layer_expert_slice(0, eid)
                                            {
                                                if is_cold_expert_q4_ffn_slice(sl) {
                                                    let _ = mtp_gpu.evict_or_upload_q4_expert_global(
                                                        &mut *self.cortex,
                                                        0,
                                                        eid,
                                                        sl,
                                                        1,
                                                        None,
                                                    );
                                                } else {
                                                    let _ = mtp_gpu.evict_or_upload_vq_expert_global(
                                                        &mut *self.cortex,
                                                        0,
                                                        eid,
                                                        sl,
                                                        1,
                                                        None,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                self.mtp_full_router_batches = self.mtp_full_router_batches.saturating_add(1);
            }
            self.mtp_pos += batch_m;
            Ok(())
        })();
        self.mtp_gpu = Some(mtp_gpu);
        res
    }

    /// Advance `mtp.layers.0` KV cache by 1 prompt token (no final collapse / no `lm_head`).
    fn advance_mtp_kv_step(&mut self, next_tok: u32, src_m: usize) -> Result<(), String> {
        if self.mtp_batched_kv_prefill_enabled {
            return self.advance_mtp_kv_batch(&[next_tok], &[src_m]);
        }
        let Some(mut mtp_gpu) = self.mtp_gpu.take() else {
            return Ok(());
        };
        let res = (|| -> Result<(), String> {
            let Some(mtp_pool) = self.mtp_cold_pool.as_ref() else {
                return Ok(());
            };
            let experts_per_layer = mtp_gpu.header().experts_per_layer as usize;
            let active_top_k = (mtp_gpu.header().active_top_k as usize)
                .clamp(1, experts_per_layer.min(MAX_ROUTER_TOP_K));
            if self.mtp_pos >= mtp_gpu.max_seq_len() {
                return Ok(());
            }
            self.gpu
                .copy_hc_streams_row_to_mtp(&mut mtp_gpu, &mut *self.cortex, src_m)
                .map_err(|e| format!("copy_hc_streams_row_to_mtp(prefill) failed: {e}"))?;
            self.gpu
                .begin_token_hidden(next_tok, &mut self.mtp_hidden_scratch)
                .map_err(|e| format!("MTP begin_token_hidden(prefill) failed: {e}"))?;
            let p_k = self.mtp_pos as u32;
            mtp_gpu
                .begin_mtp_draft_step_on_device(
                    &mut *self.cortex,
                    &self.mtp_hidden_scratch,
                    [p_k, p_k, p_k],
                )
                .map_err(|e| format!("begin_mtp_draft_step_on_device(prefill) failed: {e}"))?;
            let mut topk_ids = [[0u32; MAX_ROUTER_TOP_K]; MAX_BATCH_M];
            let mut topk_weights = [[0.0f32; MAX_ROUTER_TOP_K]; MAX_BATCH_M];
            let mut disps = [0.0f32; MAX_BATCH_M];
            mtp_gpu
                .run_layer_attn_and_router_topk_batch_on_device(
                    &mut *self.cortex,
                    0,
                    self.mtp_pos,
                    1,
                    active_top_k,
                    &mut topk_ids,
                    &mut topk_weights,
                    &mut disps,
                )
                .map_err(|e| format!("MTP prefill attn+router failed: {e}"))?;
            if mtp_gpu.vq_cache_has_empty_slot() {
                if let Some(m_store) = self._mtp_slab_store.as_ref() {
                    if let Ok(reader) = m_store.acquire_reader() {
                        if let Some(gen) = reader.generation() {
                            for j in 0..active_top_k {
                                if !mtp_gpu.vq_cache_has_empty_slot() {
                                    break;
                                }
                                let eid = topk_ids[0][j];
                                if (eid as usize) < experts_per_layer
                                    && !mtp_gpu.has_cached_vq_expert(0, eid)
                                {
                                    if let Some((_sub, sl)) = gen.layer_expert_slice(0, eid) {
                                        if is_cold_expert_q4_ffn_slice(sl) {
                                            let _ = mtp_gpu.evict_or_upload_q4_expert_global(
                                                &mut *self.cortex,
                                                0,
                                                eid,
                                                sl,
                                                1,
                                                None,
                                            );
                                        } else {
                                            let _ = mtp_gpu.evict_or_upload_vq_expert_global(
                                                &mut *self.cortex,
                                                0,
                                                eid,
                                                sl,
                                                1,
                                                None,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let _ = mtp_pool;
            self.mtp_pos += 1;
            Ok(())
        })();
        self.mtp_gpu = Some(mtp_gpu);
        res
    }

    /// Run `draft_count` (`1..=2`) chained `1L MTP` (`16K` shortlist) draft steps on GPU+CPU.
    fn run_mtp_draft_chain(
        &mut self,
        anchor_tok: u32,
        last_committed_m: usize,
        draft_count: usize,
        out_drafts: &mut [u32; MAX_BATCH_M - 1],
    ) -> Result<usize, String> {
        let Some(mut mtp_gpu) = self.mtp_gpu.take() else {
            return Ok(0);
        };
        let res = (|| -> Result<usize, String> {
            let Some(mtp_pool) = self.mtp_cold_pool.as_ref() else {
                return Ok(0);
            };
            let h_dim = mtp_gpu.header().hidden_dim as usize;
            let experts_per_layer = mtp_gpu.header().experts_per_layer as usize;
            let active_top_k = (mtp_gpu.header().active_top_k as usize)
                .clamp(1, experts_per_layer.min(MAX_ROUTER_TOP_K));
            let max_mtp_seq = mtp_gpu.max_seq_len();
            if self.mtp_pos.saturating_add(draft_count) >= max_mtp_seq {
                return Ok(0);
            }
            self.gpu
                .copy_hc_streams_row_to_mtp(&mut mtp_gpu, &mut *self.cortex, last_committed_m)
                .map_err(|e| format!("copy_hc_streams_row_to_mtp failed: {e}"))?;

            let mut cur_in_tok = anchor_tok;
            let mut produced = 0usize;
            for k in 0..draft_count.min(MAX_BATCH_M - 1) {
                self.gpu
                    .begin_token_hidden(cur_in_tok, &mut self.mtp_hidden_scratch)
                    .map_err(|e| format!("MTP begin_token_hidden failed: {e}"))?;
                let p_k = (self.mtp_pos + k) as u32;
                mtp_gpu
                    .begin_mtp_draft_step_on_device(
                        &mut *self.cortex,
                        &self.mtp_hidden_scratch,
                        [p_k, p_k, p_k],
                    )
                    .map_err(|e| format!("begin_mtp_draft_step_on_device failed: {e}"))?;
                let mut topk_ids = [[0u32; MAX_ROUTER_TOP_K]; MAX_BATCH_M];
                let mut topk_weights = [[0.0f32; MAX_ROUTER_TOP_K]; MAX_BATCH_M];
                let mut disps = [0.0f32; MAX_BATCH_M];
                mtp_gpu
                    .run_layer_attn_and_router_topk_batch_on_device(
                        &mut *self.cortex,
                        0,
                        self.mtp_pos + k,
                        1,
                        active_top_k,
                        &mut topk_ids,
                        &mut topk_weights,
                        &mut disps,
                    )
                    .map_err(|e| format!("MTP layer0 attn+router failed: {e}"))?;

                let mut gpu_pairs: Vec<(u32, f32)> = Vec::with_capacity(active_top_k);
                let mut cold_pairs: Vec<(u32, f32)> = Vec::with_capacity(active_top_k);
                for j in 0..active_top_k {
                    let eid = topk_ids[0][j];
                    let w = topk_weights[0][j];
                    if (eid as usize) >= experts_per_layer {
                        continue;
                    }
                    if mtp_gpu.has_hot_expert(0, eid) || mtp_gpu.has_cached_vq_expert(0, eid) {
                        gpu_pairs.push((eid, w));
                    } else {
                        cold_pairs.push((eid, w));
                    }
                }
                let has_cold = !cold_pairs.is_empty();
                if has_cold {
                    let mut pn_slices: [&mut [f32]; 1] = [&mut self.mtp_post_norm_scratch[..h_dim]];
                    mtp_gpu
                        .download_layer_post_norm_batch_on_demand(&mut *self.cortex, 1u8, &mut pn_slices)
                        .map_err(|e| format!("MTP post_norm download failed: {e}"))?;
                }
                let gpu_ref: [&[(u32, f32)]; 1] = [&gpu_pairs];
                mtp_gpu
                    .enqueue_layer_gpu_experts_2d_q24_40_on_device(
                        &mut *self.cortex,
                        0,
                        1,
                        &gpu_ref,
                        true,
                    )
                    .map_err(|e| format!("MTP gpu experts failed: {e}"))?;
                if has_cold {
                    self.mtp_cold_q24_scratch[..h_dim].fill(0);
                    let cold_refs: [&[(u32, f32)]; 1] = [&cold_pairs];
                    let mut q24_refs: [&mut [i64]; 1] = [&mut self.mtp_cold_q24_scratch[..h_dim]];
                    if self.mtp_slab_q4_quant.is_some() {
                        let pn_f32_refs: [&[f32]; 1] = [&self.mtp_post_norm_scratch[..h_dim]];
                        let _ = mtp_pool
                            .eval_layer_cold_experts_union_batch_q24_40_f32_into(
                                0,
                                1,
                                &cold_refs,
                                &pn_f32_refs,
                                &mut q24_refs,
                            )
                            .map_err(|e| format!("MTP cold Q4 experts failed: {e}"))?;
                    } else {
                        let act_s = quantize_row_symmetric_i8(
                            &self.mtp_post_norm_scratch[..h_dim],
                            &mut self.mtp_act_i8_scratch[..h_dim],
                        );
                        let act_i8_refs: [&[i8]; 1] = [&self.mtp_act_i8_scratch[..h_dim]];
                        let act_scales = [act_s];
                        let _ = mtp_pool
                            .eval_layer_cold_experts_union_batch_q24_40_into(
                                0,
                                1,
                                &cold_refs,
                                &act_i8_refs,
                                &act_scales,
                                &mut q24_refs,
                            )
                            .map_err(|e| format!("MTP cold experts failed: {e}"))?;
                    }
                    let cold_commit: [&[i64]; 1] = [&self.mtp_cold_q24_scratch[..h_dim]];
                    mtp_gpu
                        .enqueue_commit_layer_q24_40_on_device(
                            &mut *self.cortex,
                            0,
                            1,
                            Some(&cold_commit),
                            1u8,
                        )
                        .map_err(|e| format!("MTP commit failed: {e}"))?;
                } else {
                    mtp_gpu
                        .enqueue_commit_layer_q24_40_on_device(&mut *self.cortex, 0, 1, None, 0u8)
                        .map_err(|e| format!("MTP commit failed: {e}"))?;
                }

                let draft_tok = mtp_gpu
                    .run_mtp_final_hc4_collapse_and_shortlist_argmax(&mut self.gpu, &mut *self.cortex)
                    .map_err(|e| format!("MTP 16K shortlist argmax failed: {e}"))?;
                out_drafts[k] = draft_tok;
                cur_in_tok = draft_tok;
                produced += 1;
            }
            Ok(produced)
        })();
        self.mtp_gpu = Some(mtp_gpu);
        res
    }

    pub fn set_profiling_enabled(&mut self, enabled: bool) {
        self.profiling_enabled = enabled;
    }

    #[must_use]
    pub const fn last_turn_phase_timings(&self) -> TurnPhaseTimings {
        self.turn_phase_timings
    }

    /// Inject simulated external desktop VRAM consumption (in bytes) on `SimFallback` for
    /// deterministic Clause 8 `12%`-floor elastic shrink/grow tests.
    pub fn set_simulated_external_vram_bytes(&mut self, bytes: u64) {
        self.simulated_external_vram_bytes = bytes;
    }

    /// Explicitly resize the elastic GPU `VQFF` sub-arena to `target_chunks` (`0..=cap`) via
    /// `HotGpuModelRuntime::resize_vq_expert_cache_chunks` (useful for `0`-chunk vs full-chunk
    /// `Q24.40` determinism verification).
    pub fn resize_vq_cache_chunks(&mut self, target_chunks: usize) -> Result<usize, String> {
        let clamped = target_chunks.min(self.vq_max_chunks_cap);
        self.gpu
            .resize_vq_expert_cache_chunks(&mut *self.cortex, clamped)
            .map_err(|e| format!("resize_vq_expert_cache_chunks({clamped}) failed: {e}"))
    }

    /// Active runtime `--vram-headroom-pct` free-VRAM safety floor percentage (`>= 12.0`).
    #[must_use]
    pub const fn vram_headroom_pct(&self) -> f64 {
        self.vram_headroom_pct
    }

    /// Update runtime `--vram-headroom-pct` floor (clamped fail-closed to `[12.0, 90.0]`).
    pub fn set_vram_headroom_pct(&mut self, pct: f64) {
        self.vram_headroom_pct = clamp_vram_headroom_pct(pct);
    }

    /// Whether the active `DHSLAB02` generation is served via file-backed `ReadOnlyFileMmap`.
    #[must_use]
    pub fn is_slab_file_backed(&self) -> bool {
        self.slab_store
            .acquire_reader()
            .ok()
            .and_then(|r| r.generation().map(|g| g.is_file_backed()))
            .unwrap_or(false)
    }

    /// Dynamic global VQ slot capacity for `active_chunks` computed from `ModelArchSpec` dimensions
    /// (`0` hardcoded `40L`/`256E`/`28`-slot constants).
    #[must_use]
    pub fn planned_global_vq_slots(&self, active_chunks: usize) -> usize {
        let num_layers = self.gpu.header().num_layers as usize;
        let experts_per_layer = self.gpu.header().experts_per_layer as usize;
        let static_hot = (0..num_layers)
            .map(|l| self.gpu.hot_experts_in_layer(l))
            .min()
            .unwrap_or(0);
        chunks_to_global_vq_slots_dynamic(
            active_chunks,
            num_layers,
            experts_per_layer,
            static_hot,
            self.vq_slot_bytes,
        )
    }

    /// Dynamic static-hot expert count per layer computed from live free VRAM & topology.
    #[must_use]
    pub fn recommended_static_hot_experts(&mut self) -> usize {
        let (total_mib, free_mib, _) = self.query_effective_free_vram_mib();
        static_hot_experts_dynamic(
            total_mib,
            free_mib,
            self.vram_headroom_pct,
            self.vq_slot_bytes,
            self.gpu.header().num_layers as usize,
            self.gpu.header().experts_per_layer as usize,
        )
    }

    /// Clear cached multi-turn [`PrefixStateSnapshot`] entries.
    pub fn clear_prefix_cache(&mut self) {
        self.prefix_cache.clear();
    }

    /// Number of currently cached multi-turn [`PrefixStateSnapshot`] entries.
    #[must_use]
    pub fn prefix_cache_len(&self) -> usize {
        self.prefix_cache.len()
    }

    /// Sample live host PSI, `/proc/meminfo`, GPU `cuMemGetInfo`, and `idle_secs` into [`ReclaimSignals`].
    #[must_use]
    pub fn read_reclaim_signals(&mut self, idle_secs: f64) -> ReclaimSignals {
        let psi_mem_some_avg10 = read_live_linux_psi()
            .map(|(_cpu, mem)| mem.some_avg10)
            .unwrap_or(0.0);
        let (mem_total_mib, mem_available_mib) = read_host_meminfo_mib();
        let (vram_total_mib, vram_free_mib, _) = self.query_effective_free_vram_mib();
        ReclaimSignals {
            psi_mem_some_avg10,
            mem_available_mib,
            mem_total_mib,
            vram_free_mib,
            vram_total_mib,
            idle_secs,
            headroom_pct: self.vram_headroom_pct,
        }
    }

    /// Evaluate pure [`BackgroundReclaimPolicy`] against live host/GPU telemetry.
    #[must_use]
    pub fn evaluate_background_reclaim(
        &mut self,
        policy: &BackgroundReclaimPolicy,
        idle_secs: f64,
    ) -> ReclaimDecision {
        let sig = self.read_reclaim_signals(idle_secs);
        policy.evaluate(&sig, self.gpu.vq_cache_active_chunks())
    }

    /// Resident daemon warm-cache-preserving background evaluation (`[P0-2 / B3]`):
    /// preserves 100% of warm GPU VQ/Q4 expert chunks and warm PLE slots across `180 s+` idle
    /// pauses unless real VRAM deficit, active external VRAM lease, or host PSI/RAM pressure exists.
    #[must_use]
    pub fn evaluate_resident_background_reclaim(
        &mut self,
        policy: &BackgroundReclaimPolicy,
        idle_secs: f64,
        active_vram_leases: usize,
    ) -> ReclaimDecision {
        let sig = self.read_reclaim_signals(idle_secs);
        evaluate_resident_idle_reclaim(
            policy,
            &sig,
            self.gpu.vq_cache_active_chunks(),
            active_vram_leases,
        )
    }

    /// Lightweight idle page-cache drop: reclaims cold `DHSLAB02` file-backed mmap pages via
    /// `MADV_DONTNEED` without evicting warm GPU VQ chunks, MTP VQ chunks, prefix snapshots, or
    /// warm `DHPLE001` RAM slots.
    pub fn reclaim_cold_slab_pages(&mut self) -> Result<BackgroundReclaimReport, String> {
        let dec = ReclaimDecision {
            release_vram_chunks: false,
            madvise_slab_dontneed: true,
            ple_target_mib: None,
            reason: "idle_slab_reclaim",
        };
        self.apply_background_reclaim(&dec)
    }

    /// Execute a [`ReclaimDecision`]: (1) `cuMemFree` dynamic GPU VQ chunks to `0`, (2) `MADV_DONTNEED`
    /// + `POSIX_FADV_DONTNEED` on active `DHSLAB02` mappings, and (3) shrink `DHPLE001` RAM cache.
    pub fn apply_background_reclaim(
        &mut self,
        dec: &ReclaimDecision,
    ) -> Result<BackgroundReclaimReport, String> {
        let vq_before = self.gpu.vq_cache_active_chunks();
        let mut slab_reclaimed = false;

        if dec.release_vram_chunks {
            if vq_before > 0 {
                self.gpu
                    .resize_vq_expert_cache_chunks(&mut *self.cortex, 0)
                    .map_err(|e| format!("background resize_vq_expert_cache_chunks(0) failed: {e}"))?;
                self.h_gpu_ema = 0.50;
            }
            if let Some(mtp) = self.mtp_gpu.as_mut() {
                if mtp.vq_cache_active_chunks() > 0 {
                    let _ = mtp.resize_vq_expert_cache_chunks(&mut *self.cortex, 0);
                }
            }
            if dec.reason == "idle_background_reclaim" || dec.reason == "explicit_ipc_reclaim" {
                self.was_idle_reclaimed = true;
            }
        }

        if dec.madvise_slab_dontneed {
            slab_reclaimed = self
                .slab_store
                .reclaim_active_cold_pages()
                .map_err(|e| format!("reclaim_active_cold_pages failed: {e}"))?;
            if let Some(ref m_store) = self._mtp_slab_store {
                let _ = m_store.reclaim_active_cold_pages();
            }
            if dec.reason == "explicit_ipc_reclaim"
                || dec.reason == "psi_critical_clamp"
                || dec.reason.contains("ram")
            {
                self.prefix_cache.clear();
            }
        }

        if let Some(target_mib) = dec.ple_target_mib {
            if let Some(ref mut worker) = self.ple_worker {
                if let Some(res) = worker.with_store_mut(|ple| {
                    ple.resize_to_budget_mib(target_mib).map_err(|e| {
                        format!("PleDirectStore::resize_to_budget_mib({target_mib}) failed: {e}")
                    })
                }) {
                    let _ = res?;
                }
                self.ple_needs_wake_expand = true;
            }
        }

        let (_, vram_free_mib, floor_mib) = self.query_effective_free_vram_mib();
        self.last_vram_free_mib = vram_free_mib;
        self.last_vram_floor_mib = floor_mib;
        let (_, mem_available_mib) = read_host_meminfo_mib();
        let (ple_slots_after, ple_bytes_after) = self
            .ple_worker
            .as_ref()
            .and_then(|w| w.with_store(|p| (p.active_cache_slots(), p.allocated_cache_bytes())))
            .unwrap_or((0, 0));
        let mtp_vq_chunks_after = self
            .mtp_gpu
            .as_ref()
            .map_or(0, HotGpuModelRuntime::vq_cache_active_chunks);

        Ok(BackgroundReclaimReport {
            triggered: dec.release_vram_chunks
                || dec.madvise_slab_dontneed
                || dec.ple_target_mib.is_some(),
            reason: dec.reason,
            vq_chunks_before: vq_before,
            vq_chunks_after: self.gpu.vq_cache_active_chunks(),
            mtp_vq_chunks_after,
            slab_reclaimed,
            ple_slots_after,
            ple_bytes_after,
            vram_free_mib,
            mem_available_mib,
        })
    }

    /// Immediately reclaim dynamic VRAM VQ chunks, cold slab page cache, prefix cache, and PLE RAM.
    pub fn reclaim_memory_now(&mut self) -> Result<BackgroundReclaimReport, String> {
        let dec = ReclaimDecision {
            release_vram_chunks: true,
            madvise_slab_dontneed: true,
            ple_target_mib: Some(0.0),
            reason: "explicit_ipc_reclaim",
        };
        self.apply_background_reclaim(&dec)
    }

    /// Wake recovery executed at turn entry BEFORE entering the zero-alloc token hot loop:
    /// re-expands `PleDirectStore` to its active RAM budget and restores idle-reclaimed GPU VQ chunks
    /// so `Qwen3.6` and `Qwen4` recover full `90+ tok/s` throughput cleanly (`0` OOM).
    pub fn prepare_for_turn_wake(&mut self) -> Result<(), String> {
        if self.ple_needs_wake_expand {
            if let Some(ref mut worker) = self.ple_worker {
                let (ram_total_mib, ram_avail_mib) = read_host_meminfo_mib();
                let fixed_rss_mib = 1024.0;
                let used_other_mib = (ram_total_mib - ram_avail_mib - fixed_rss_mib).max(0.0);
                let dec = PleRamCachePolicy::compute_budget(
                    ram_total_mib,
                    fixed_rss_mib,
                    used_other_mib,
                );
                if let Some(res) = worker.with_store_mut(|ple| {
                    ple.resize_to_budget_mib(dec.budget_mib).map_err(|e| {
                        format!(
                            "PleDirectStore wake resize_to_budget_mib({:.1}) failed: {e}",
                            dec.budget_mib
                        )
                    })
                }) {
                    let _ = res?;
                }
            }
            self.ple_needs_wake_expand = false;
        }
        if self.mtp_total_cold_experts > 0
            && self.mtp_gpu.as_ref().is_some_and(|m| m.vq_cache_active_chunks() == 0)
        {
            let (_, free_mib, floor_mib) = self.query_effective_free_vram_mib();
            if free_mib > floor_mib + 128.0 {
                if let Some(mtp) = self.mtp_gpu.as_mut() {
                    let _ = mtp.resize_vq_expert_cache_chunks(&mut *self.cortex, 1);
                }
            }
        }
        if self.was_idle_reclaimed {
            let cap = self.vq_max_chunks_cap;
            let _ = self.sync_elastic_vq_cache_vram(cap)?;
            self.was_idle_reclaimed = false;
        }
        Ok(())
    }

    /// Query live `(vram_total_mib, effective_free_mib, floor_mib)` accounting for any simulated
    /// external VRAM offset on `SimFallback` and runtime `--vram-headroom-pct`.
    #[must_use]
    pub fn query_effective_free_vram_mib(&mut self) -> (f64, f64, f64) {
        let total_mib = self.cortex.device_caps().total_vram_bytes as f64 / (1024.0 * 1024.0);
        let raw_free = self.cortex.query_free_vram_bytes();
        let eff_free = raw_free.saturating_sub(self.simulated_external_vram_bytes);
        let free_mib = eff_free as f64 / (1024.0 * 1024.0);
        let floor_mib = compute_free_vram_floor_mib_pct(total_mib, self.vram_headroom_pct);
        (total_mib, free_mib, floor_mib)
    }

    /// Clause 8/13 dynamic elastic VRAM monitor: query live free VRAM, run
    /// `plan_elastic_chunks_with_leases` against active external VRAM leases, and immediately
    /// release `64 MiB` chunks via `cuMemFree` / `free_device_buffer` in `1` turn on pressure or
    /// smoothly re-expand by up to `max_expand_per_turn` chunks on slack (`0` OOM, `0` lease
    /// re-encroachment).
    pub fn sync_elastic_vq_cache_vram(
        &mut self,
        max_expand_per_turn: usize,
    ) -> Result<(usize, isize), String> {
        let (total_mib, free_mib, _) = self.query_effective_free_vram_mib();
        let floor_mib = compute_effective_vram_floor_mib_with_leases(
            total_mib,
            self.vram_headroom_pct,
            &self.vram_leases,
        );
        let cur_chunks = self.gpu.vq_cache_active_chunks();
        let num_layers = self.gpu.header().num_layers as usize;
        let experts_per_layer = self.gpu.header().experts_per_layer as usize;
        let static_hot = (0..num_layers)
            .map(|l| self.gpu.hot_experts_in_layer(l))
            .min()
            .unwrap_or(0);
        let (target_chunks, _planned_delta) = plan_elastic_chunks_with_leases(
            total_mib,
            free_mib,
            self.vram_headroom_pct,
            &self.vram_leases,
            cur_chunks,
            max_expand_per_turn,
            num_layers,
            experts_per_layer,
            static_hot,
            self.vq_plan_bytes_per_expert,
        );
        let target_chunks = target_chunks.min(self.vq_max_chunks_cap);
        if target_chunks != cur_chunks {
            self.gpu
                .resize_vq_expert_cache_chunks(&mut *self.cortex, target_chunks)
                .map_err(|e| {
                    format!("resize_vq_expert_cache_chunks({target_chunks}) failed: {e}")
                })?;
        }
        let actual_chunks = self.gpu.vq_cache_active_chunks();
        let actual_delta = (actual_chunks as isize) - (cur_chunks as isize);
        if actual_delta < 0 {
            self.turn_vram_shrink_chunks =
                self.turn_vram_shrink_chunks.saturating_add((-actual_delta) as usize);
        } else if actual_delta > 0 {
            self.turn_vram_grow_chunks =
                self.turn_vram_grow_chunks.saturating_add(actual_delta as usize);
        }
        let (_, post_free_mib, _) = self.query_effective_free_vram_mib();
        self.last_vram_free_mib = post_free_mib;
        self.last_vram_floor_mib = floor_mib;
        self.vram_pressure = (post_free_mib < floor_mib) || (actual_delta < 0);
        Ok((actual_chunks, actual_delta))
    }

    /// Snapshot currently active external VRAM leases bound to this engine.
    #[must_use]
    pub fn vram_leases(&self) -> &VramLeaseTable {
        &self.vram_leases
    }

    /// Synchronize the engine's [`VramLeaseTable`] and immediately apply elastic VQ chunk eviction.
    pub fn sync_elastic_vq_cache_vram_with_leases(
        &mut self,
        leases: &VramLeaseTable,
        max_expand_per_turn: usize,
    ) -> Result<(usize, isize), String> {
        self.vram_leases = leases.clone();
        self.sync_elastic_vq_cache_vram(max_expand_per_turn)
    }

    /// Download the last single-token hidden vector `[hidden_dim]` from VRAM (for `0`-ULP
    /// determinism verification).
    pub fn download_last_hidden(&mut self, out_hidden: &mut [f32]) -> Result<(), String> {
        let mut refs: [&mut [f32]; 1] = [out_hidden];
        self.gpu
            .download_hidden_batch_on_device(&mut *self.cortex, 1, &mut refs)
            .map_err(|e| format!("download_hidden_batch_on_device failed: {e}"))
    }

    #[must_use]
    pub fn tokenizer(&self) -> &TokenizerCodec {
        &self.tokenizer
    }

    #[must_use]
    pub fn staging_ring(&self) -> &CoalescingWriteStagingRing {
        &self.staging_ring
    }

    #[must_use]
    pub fn sensory_ring(&self) -> &VolatileSensoryRing {
        &self.sensory_ring
    }

    #[must_use]
    pub const fn position(&self) -> usize {
        self.pos
    }

    #[must_use]
    pub const fn has_vision_encoder(&self) -> bool {
        self.vision.is_some() || self.vision_path.is_some()
    }

    #[must_use]
    pub fn vision_gpu_upload_bytes(&self) -> usize {
        self.vision.as_ref().map_or(0, VisionGpuModelRuntime::gpu_upload_bytes)
    }

    fn ensure_vision_loaded(&mut self) -> Result<(), String> {
        if self.vision.is_some() {
            return Ok(());
        }
        let Some(vis_path) = self.vision_path.clone() else {
            return Err(
                "image provided but model.saebyeok-vis was not found in model directory".to_owned(),
            );
        };
        // Pre-shrink elastic VQ chunks if needed so `VisionGpuModelRuntime` loads with `0` OOM
        // while respecting the Clause 8 `12%` free-VRAM safety floor.
        let vis_mib = (self.vision_file_bytes as f64) / (1024.0 * 1024.0);
        let (total_mib, free_mib, _) = self.query_effective_free_vram_mib();
        let cur_chunks = self.gpu.vq_cache_active_chunks();
        let num_layers = self.gpu.header().num_layers as usize;
        let experts_per_layer = self.gpu.header().experts_per_layer as usize;
        let static_hot = (0..num_layers)
            .map(|l| self.gpu.hot_experts_in_layer(l))
            .min()
            .unwrap_or(0);
        let (safe_chunks, _) = plan_elastic_chunks_with_leases(
            total_mib,
            (free_mib - vis_mib - 64.0).max(0.0),
            self.vram_headroom_pct,
            &self.vram_leases,
            cur_chunks,
            0,
            num_layers,
            experts_per_layer,
            static_hot,
            self.vq_plan_bytes_per_expert,
        );
        let safe_chunks = safe_chunks.min(self.vq_max_chunks_cap);
        if safe_chunks < cur_chunks {
            let _ = self
                .gpu
                .resize_vq_expert_cache_chunks(&mut *self.cortex, safe_chunks)
                .map_err(|e| format!("pre-vision VQ cache shrink failed: {e}"))?;
        }
        let v = VisionGpuModelRuntime::load_from_file(&mut *self.cortex, &vis_path)
            .map_err(|e| format!("VisionGpuModelRuntime::load_from_file failed: {e}"))?;
        if v.header().out_hidden_size != self.gpu.header().hidden_dim {
            return Err(format!(
                "vision out_hidden_size ({}) != text hidden_dim ({})",
                v.header().out_hidden_size,
                self.gpu.header().hidden_dim
            ));
        }
        self.vision = Some(v);
        let _ = self.sync_elastic_vq_cache_vram(0)?;
        Ok(())
    }

    #[must_use]
    pub fn power_state(&self) -> GpuPowerState {
        self.cortex.power_state()
    }

    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        self.cortex.resident_vram_bytes()
    }

    #[must_use]
    pub const fn total_hot_expert_evals(&self) -> u64 {
        self.total_hot_expert_evals
    }

    #[must_use]
    pub const fn total_cold_expert_evals(&self) -> u64 {
        self.total_cold_expert_evals
    }

    #[must_use]
    pub const fn last_pipeline_ms(&self) -> f64 {
        self.last_pipeline_ms
    }

    #[must_use]
    pub const fn lookahead_policy(&self) -> &AdaptiveLookaheadPolicy {
        &self.lookahead_policy
    }

    /// Atomically hot-swap a verified `DHSLEEP1` generation (`target_layer_idx + 1 == num_layers`)
    /// into the engine without mutating any base `DHHOT002`/`DHSLAB02`/`DHVIS001` weights or KV state.
    pub fn hot_swap_sleep_generation(
        &mut self,
        gen: Arc<LoadedSleepGeneration>,
    ) -> Result<u64, String> {
        let model_layers = u32::from(self.gpu.header().num_layers);
        let model_hidden = self.gpu.header().hidden_dim;
        let hdr = gen.header();
        if hdr.model_num_layers != model_layers
            || hdr.target_layer_idx.checked_add(1) != Some(model_layers)
        {
            return Err(format!(
                "DHSLEEP1 zero-drift layer mismatch: bank targets layer {}/{} but model has {} layers",
                hdr.target_layer_idx, hdr.model_num_layers, model_layers
            ));
        }
        if hdr.hidden_dim != model_hidden {
            return Err(format!(
                "DHSLEEP1 hidden_dim mismatch: bank has {} but model has {}",
                hdr.hidden_dim, model_hidden
            ));
        }
        let needed_rank = hdr.rank as usize;
        if self.sleep_scratch_inter.len() < needed_rank {
            self.sleep_scratch_inter.resize(needed_rank, 0.0);
        }
        self.prefix_cache.clear();
        Ok(self.sleep_store.hot_swap(gen))
    }

    #[must_use]
    pub fn sleep_generation(&self) -> Option<Arc<LoadedSleepGeneration>> {
        self.sleep_store.load_generation()
    }

    #[must_use]
    pub fn sleep_bank_telemetry(&self) -> SleepBankTelemetry {
        let model_num_layers = u32::from(self.gpu.header().num_layers);
        let snap = self.sleep_store.load_generation();
        SleepBankTelemetry {
            generation_epoch: snap.as_ref().map_or(0, |g| g.generation_epoch()),
            active_slots: snap.as_ref().map_or(0, |g| g.active_slots()),
            active_gen: snap.as_ref().map(|g| g.active_gen()),
            target_layer_idx: model_num_layers.saturating_sub(1),
            model_num_layers,
            total_sleep_micro_expert_hits: self.total_sleep_micro_expert_hits,
            turn_sleep_micro_expert_hits: self.turn_sleep_micro_expert_hits,
        }
    }

    #[must_use]
    pub fn last_final_post_norm(&self) -> &[f32] {
        &self.last_final_post_norm
    }

    /// Return the pre-allocated trace of all final-layer `post_norm` vectors captured across the
    /// current turn's prefill and decode steps: `(flat_slice, count, hidden_dim)`.
    #[must_use]
    pub fn turn_final_post_norms(&self) -> (&[f32], usize, usize) {
        let h_dim = self.gpu.header().hidden_dim as usize;
        let count = self.turn_post_norm_count;
        (&self.turn_post_norm_trace[..count * h_dim], count, h_dim)
    }

    #[must_use]
    pub const fn total_sleep_micro_expert_hits(&self) -> u64 {
        self.total_sleep_micro_expert_hits
    }

    #[must_use]
    pub const fn turn_sleep_micro_expert_hits(&self) -> u64 {
        self.turn_sleep_micro_expert_hits
    }

    /// Evaluate the 2-Stage Desktop GPU Sleep Power FSM (`P0` -> `P8` -> `DPMS-Off DeepSleep`,
    /// enforcing `0` `D3cold` while `scanout_active == true`).
    pub fn evaluate_idle_power_fsm(
        &mut self,
        idle_sec: f64,
        scanout_active: bool,
        deep_sleep_thresh_sec: f64,
    ) -> Result<PowerTransitionReport, String> {
        self.cortex
            .evaluate_power_transition(idle_sec, scanout_active, deep_sleep_thresh_sec)
            .map_err(|e| format!("evaluate_power_transition failed: {e}"))
    }

    /// Wake the GPU back into `P0` via 1-block PTX kick when needed (e.g., on `L3` sentinel surprise).
    pub fn wake_p0_if_needed(&mut self) -> Result<bool, String> {
        let rep = self
            .cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
        Ok(rep.p0_ptx_kick_fired)
    }

    /// Immediately zero volatile sensory buffer and block future sensory ingestion (`sensory-off`).
    pub fn engage_sensory_kill_switch(&mut self) {
        self.sensory_ring.engage_kill_switch();
    }

    /// Reset recurrent `DeltaNet` states, `GQA` KV caches, causal SAM drafter, and sequence position to `0`.
    pub fn reset_turn_state(&mut self) -> Result<(), String> {
        self.gpu
            .reset_state(&mut *self.cortex)
            .map_err(|e| format!("HotGpuModelRuntime::reset_state failed: {e}"))?;
        if let Some(mtp) = self.mtp_gpu.as_mut() {
            mtp.reset_state(&mut *self.cortex)
                .map_err(|e| format!("MTP reset_state failed: {e}"))?;
        }
        self.pos = 0;
        self.mrope_next_pos = 0;
        self.mtp_pos = 0;
        self.ple_prev_tok1 = self.ple_eos_id;
        self.ple_prev_tok2 = self.ple_eos_id;
        self.ple_seg_pos = 0;
        self.ple_hits = 0;
        self.ple_misses = 0;
        self.turn_mtp_draft_steps = 0;
        self.turn_mtp_proposed_drafts = 0;
        self.turn_mtp_accepted_drafts = 0;
        self.hybrid_gate.sam_rls.consec_zero = 0;
        self.hybrid_gate.mtp_rls.consec_zero = 0;
        self.last_cold_simd_backend = None;
        self.turn_hot_expert_evals = 0;
        self.turn_cold_expert_evals = 0;
        self.turn_sleep_micro_expert_hits = 0;
        self.turn_vram_shrink_chunks = 0;
        self.turn_vram_grow_chunks = 0;
        self.turn_spec_steps_m1 = 0;
        self.turn_spec_steps_m2 = 0;
        self.turn_spec_steps_m4 = 0;
        self.turn_spec_proposed_drafts = 0;
        self.turn_spec_accepted_drafts = 0;
        self.turn_phase_timings = TurnPhaseTimings::default();
        self.last_routing_dispersion = 0.0;
        self.last_final_post_norm.fill(0.0);
        self.turn_post_norm_count = 0;
        self.sam.clear();
        self.ridge_gate.consec_zero_accept = 0;
        self.sensory_ring.reset_episode_reflection();
        Ok(())
    }

    /// Execute one autoregressive heterogeneous token forward pass (`0` hot-loop heap allocations).
    pub fn forward_token_logits(&mut self, token_id: u32) -> Result<&[f32], String> {
        let p = self.mrope_next_pos;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let _ = self.forward_token_with_head_mode(
            token_id,
            [p, p, p],
            None,
            FinalHeadMode::FullLogits,
        )?;
        Ok(&self.logits[..vocab_size])
    }

    /// Execute a batched (`1..=4` tokens) heterogeneous forward pass returning `[m_width * vocab_size]`
    /// logits (used to verify exact `M = 1` vs `M = 2..4` `W4` trunk + `Q4FF` MoE parity).
    pub fn forward_token_batch_logits(&mut self, token_ids: &[u32]) -> Result<&[f32], String> {
        let m_width = token_ids.len();
        if m_width == 0 || m_width > MAX_BATCH_M {
            return Err(format!(
                "forward_token_batch_logits expects 1..={MAX_BATCH_M} tokens, got {m_width}"
            ));
        }
        if self.pos.saturating_add(m_width) > self.gpu.max_seq_len() {
            return Err(format!(
                "sequence position {} + {m_width} exceeds max_seq_len {}",
                self.pos,
                self.gpu.max_seq_len()
            ));
        }
        let _ = self
            .cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
        let mut pos_thw = [[0u32; 3]; MAX_BATCH_M];
        for (m, &tok) in token_ids.iter().enumerate() {
            self.gpu
                .begin_token_hidden(tok, &mut self.hidden_batch[m])
                .map_err(|e| format!("begin_token_hidden(m={m}) failed: {e}"))?;
            self.ple_batch_tokens[m] = tok;
            let p = self.mrope_next_pos.saturating_add(m as u32);
            pos_thw[m] = [p, p, p];
        }
        let out = self.forward_current_batch_with_head_mode(
            m_width,
            &pos_thw[..m_width],
            None,
            FinalHeadMode::BatchLogits,
        )?;
        if m_width > 1 {
            self.gpu
                .commit_speculative_deltanet_step_on_device(&mut *self.cortex, m_width, m_width)
                .map_err(|e| {
                    format!("commit_speculative_deltanet_step_on_device(m={m_width}) failed: {e}")
                })?;
        }
        self.advance_ple_context(token_ids);
        self.commit_final_layer_telemetry(m_width, &out.sleep_hits_per_tok);
        self.last_routing_dispersion = out.mean_dispersions[m_width - 1];
        self.pos += m_width;
        self.mrope_next_pos = self.mrope_next_pos.saturating_add(m_width as u32);
        let vocab_size = self.gpu.header().vocab_size as usize;
        Ok(&self.batch_logits[..m_width * vocab_size])
    }

    /// Evaluate teacher-forced negative log-likelihood (and optional per-position `f32`
    /// log-probabilities over `valid_vocab_mask`) for an exact `token_ids` sequence (`M = 1`).
    pub fn eval_teacher_forced_tokens(
        &mut self,
        token_ids: &[u32],
        capture_log_probs: bool,
    ) -> Result<(f64, usize, Vec<Vec<f32>>), String> {
        if token_ids.len() < 2 {
            return Err("teacher-forced PPL eval requires at least 2 tokens".to_owned());
        }
        let max_len = self.gpu.max_seq_len();
        let eval_len = token_ids.len().min(max_len);
        if eval_len < 2 {
            return Err(format!(
                "max_seq_len ({max_len}) < 2 for teacher-forced eval"
            ));
        }
        self.prepare_for_turn_wake()?;
        self.reset_turn_state()?;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let mut nll_sum = 0.0f64;
        let mut count = 0usize;
        let mut captured = if capture_log_probs {
            Vec::with_capacity(eval_len - 1)
        } else {
            Vec::new()
        };
        for t in 0..(eval_len - 1) {
            let p = self.mrope_next_pos;
            let _ = self.forward_token_with_head_mode(
                token_ids[t],
                [p, p, p],
                None,
                FinalHeadMode::FullLogits,
            )?;
            let mut lp_buf = if capture_log_probs {
                Vec::with_capacity(vocab_size)
            } else {
                Vec::new()
            };
            let nll = crate::ppl_eval::masked_log_softmax_f64_to_f32(
                &self.logits[..vocab_size],
                &self.valid_vocab_mask[..vocab_size],
                token_ids[t + 1],
                if capture_log_probs {
                    Some(&mut lp_buf)
                } else {
                    None
                },
            )?;
            nll_sum += nll;
            count += 1;
            if capture_log_probs {
                captured.push(lp_buf);
            }
        }
        Ok((nll_sum, count, captured))
    }

    fn commit_final_layer_telemetry(&mut self, accepted_tau: usize, sleep_hits_per_tok: &[u64; MAX_BATCH_M]) {
        let h_dim = self.gpu.header().hidden_dim as usize;
        for m in 0..accepted_tau {
            self.last_final_post_norm[..h_dim]
                .copy_from_slice(&self.last_step_final_post_norms[m][..h_dim]);
            if self.turn_post_norm_count < MAX_TURN_ANCHOR_TRACE {
                let trace_off = self.turn_post_norm_count * h_dim;
                self.turn_post_norm_trace[trace_off..trace_off + h_dim]
                    .copy_from_slice(&self.last_step_final_post_norms[m][..h_dim]);
                self.turn_post_norm_count += 1;
            }
            let sh = sleep_hits_per_tok[m];
            if sh > 0 {
                self.turn_sleep_micro_expert_hits += sh;
                self.total_sleep_micro_expert_hits += sh;
            }
        }
    }

    fn forward_token_with_head_mode(
        &mut self,
        token_id: u32,
        pos_thw: [u32; 3],
        active_top_k_override: Option<usize>,
        head_mode: FinalHeadMode,
    ) -> Result<BatchForwardOutcome, String> {
        if self.pos >= self.gpu.max_seq_len() {
            return Err(format!(
                "sequence position {} reached max_seq_len {}",
                self.pos,
                self.gpu.max_seq_len()
            ));
        }
        let _ = self
            .cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
        self.gpu
            .begin_token_hidden(token_id, &mut self.hidden_batch[0])
            .map_err(|e| format!("begin_token_hidden failed: {e}"))?;
        self.ple_batch_tokens[0] = token_id;
        let out = self.forward_current_batch_with_head_mode(
            1,
            &[pos_thw],
            active_top_k_override,
            head_mode,
        )?;
        self.advance_ple_context(&[token_id]);
        self.commit_final_layer_telemetry(1, &out.sleep_hits_per_tok);
        self.last_routing_dispersion = out.mean_dispersions[0];
        self.pos += 1;
        let max_axis = pos_thw[0].max(pos_thw[1]).max(pos_thw[2]);
        if max_axis >= self.mrope_next_pos {
            self.mrope_next_pos = max_axis.saturating_add(1);
        }
        Ok(out)
    }

    /// Execute one heterogeneous forward step from a caller-provided hidden vector (e.g., visual
    /// patch embedding `[hidden_dim]`) at 3D interleaved `M-RoPE [11, 11, 10]` coordinate `pos_thw`.
    pub fn forward_hidden_logits(
        &mut self,
        hidden_in: &[f32],
        pos_thw: [u32; 3],
    ) -> Result<&[f32], String> {
        let vocab_size = self.gpu.header().vocab_size as usize;
        let _ = self.forward_hidden_with_head_mode(
            hidden_in,
            pos_thw,
            None,
            FinalHeadMode::FullLogits,
        )?;
        Ok(&self.logits[..vocab_size])
    }

    fn forward_hidden_with_head_mode(
        &mut self,
        hidden_in: &[f32],
        pos_thw: [u32; 3],
        active_top_k_override: Option<usize>,
        head_mode: FinalHeadMode,
    ) -> Result<BatchForwardOutcome, String> {
        let h_dim = self.gpu.header().hidden_dim as usize;
        if hidden_in.len() != h_dim {
            return Err(format!(
                "forward_hidden_logits hidden length {} != model hidden_dim {h_dim}",
                hidden_in.len()
            ));
        }
        if self.pos >= self.gpu.max_seq_len() {
            return Err(format!(
                "sequence position {} reached max_seq_len {}",
                self.pos,
                self.gpu.max_seq_len()
            ));
        }
        let _ = self
            .cortex
            .wake_p0_if_needed()
            .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
        self.hidden_batch[0][..h_dim].copy_from_slice(hidden_in);
        let eos_tok = self.ple_eos_id;
        self.ple_batch_tokens[0] = eos_tok;
        let out = self.forward_current_batch_with_head_mode(
            1,
            &[pos_thw],
            active_top_k_override,
            head_mode,
        )?;
        self.advance_ple_context(&[eos_tok]);
        self.commit_final_layer_telemetry(1, &out.sleep_hits_per_tok);
        self.last_routing_dispersion = out.mean_dispersions[0];
        self.pos += 1;
        let max_axis = pos_thw[0].max(pos_thw[1]).max(pos_thw[2]);
        if max_axis >= self.mrope_next_pos {
            self.mrope_next_pos = max_axis.saturating_add(1);
        }
        Ok(out)
    }

    /// Execute a batched (`m_width in 1..=4`) heterogeneous 40-layer forward pass through the
    /// Clause 9 2D fused `Q24.40` (`i64`) cross-tier pipeline (`0 B` hot-loop heap allocation).
    ///
    /// Caller populates `self.hidden_batch[0..m_width]` before calling, and commits
    /// `commit_speculative_deltanet_step_on_device` + `pos` + `commit_final_layer_telemetry` after
    /// determining `accepted_tau in 1..=m_width`.
    fn forward_current_batch_with_head_mode(
        &mut self,
        m_width: usize,
        pos_thw_batch: &[[u32; 3]],
        active_top_k_override: Option<usize>,
        head_mode: FinalHeadMode,
    ) -> Result<BatchForwardOutcome, String> {
        if m_width == 0 || m_width > MAX_BATCH_M {
            return Err(format!("invalid batch m_width={m_width}"));
        }
        if self.pos.saturating_add(m_width) > self.gpu.max_seq_len() {
            return Err(format!(
                "sequence position {} + {m_width} exceeds max_seq_len {}",
                self.pos,
                self.gpu.max_seq_len()
            ));
        }

        let num_layers = self.gpu.header().num_layers as usize;
        let h_dim = self.gpu.header().hidden_dim as usize;
        let experts_per_layer = self.gpu.header().experts_per_layer as usize;
        let active_top_k = active_top_k_override
            .unwrap_or(self.gpu.header().active_top_k as usize)
            .clamp(1, experts_per_layer.min(MAX_ROUTER_TOP_K));

        // Step A: Upload batched initial hidden states and M-RoPE tables onto VRAM (`0 B` alloc).
        {
            let h_refs: [&[f32]; MAX_BATCH_M] = [
                &self.hidden_batch[0][..h_dim],
                &self.hidden_batch[1][..h_dim],
                &self.hidden_batch[2][..h_dim],
                &self.hidden_batch[3][..h_dim],
            ];
            self.gpu
                .begin_token_batch_on_device(
                    &mut *self.cortex,
                    &h_refs[..m_width],
                    &pos_thw_batch[..m_width],
                    m_width,
                )
                .map_err(|e| format!("begin_token_batch_on_device(m={m_width}) failed: {e}"))?;
        }

        // Step B: 40-layer single-path 2D fused `Q24.40` (`i64`) cross-tier pipeline (`0 B` alloc).
        self.promo_candidates.clear();
        let step_hot_before = self.turn_hot_expert_evals;
        let step_cold_before = self.turn_cold_expert_evals;
        let mut dispersion_sum = [0.0f32; MAX_BATCH_M];
        let mut sleep_hits_per_tok = [0u64; MAX_BATCH_M];
        let cap_global = self.gpu.vq_cache_global_capacity();
        let all_tokens_mask = (1u8 << m_width) - 1;
        let prof = self.profiling_enabled && head_mode != FinalHeadMode::SkipLmHead;
        if prof {
            self.turn_phase_timings.steps += 1;
        }

        let overlap_ple_l0 = self.gpu.ple_layer_idx() == Some(1) && self.ple_worker.is_some();
        let ple_tokens_copy = self.ple_batch_tokens;
        let ple_eos_copy = self.ple_eos_id;
        let ple_p1_copy = self.ple_prev_tok1;
        let ple_p2_copy = self.ple_prev_tok2;
        let ple_sp_copy = self.ple_seg_pos;

        for l in 0..num_layers {
            if self.gpu.ple_layer_idx() == Some(l) {
                if self.ple_worker.is_some() {
                    if !overlap_ple_l0 {
                        let eos = ple_eos_copy;
                        let mut p1 = ple_p1_copy;
                        let mut p2 = ple_p2_copy;
                        let mut sp = ple_sp_copy;
                        let mut hits = 0u64;
                        let mut misses = 0u64;
                        let emb_batch = &mut self.ple_emb_batch;
                        let worker = self.ple_worker.as_mut().expect("checked");
                        if let Some(res) = worker.with_store_mut(|ple_store| -> Result<(), String> {
                            for (m, dst) in emb_batch.iter_mut().take(m_width).enumerate() {
                                let tok = ple_tokens_copy[m];
                                let st = ple_store
                                    .lookup_token_ple_into(
                                        u64::from(tok),
                                        u64::from(p1),
                                        u64::from(p2),
                                        sp,
                                        dst,
                                    )
                                    .map_err(|e| {
                                        format!("PleDirectStore::lookup_token_ple_into failed: {e}")
                                    })?;
                                hits = hits.saturating_add(st.cache_hits as u64);
                                misses = misses.saturating_add(st.cache_misses as u64);
                                if tok == eos {
                                    p1 = eos;
                                    p2 = eos;
                                    sp = 0;
                                } else {
                                    p2 = p1;
                                    p1 = tok;
                                    sp = sp.saturating_add(1);
                                }
                            }
                            Ok(())
                        }) {
                            res?;
                        }
                        self.ple_hits = self.ple_hits.saturating_add(hits);
                        self.ple_misses = self.ple_misses.saturating_add(misses);
                    }
                    let ple_refs: [&[f32]; MAX_BATCH_M] = [
                        &self.ple_emb_batch[0][..h_dim],
                        &self.ple_emb_batch[1][..h_dim],
                        &self.ple_emb_batch[2][..h_dim],
                        &self.ple_emb_batch[3][..h_dim],
                    ];
                    self.gpu
                        .enqueue_ple_inject_batch_on_device(
                            &mut *self.cortex,
                            l,
                            &ple_refs[..m_width],
                            m_width,
                        )
                        .map_err(|e| format!("enqueue_ple_inject_batch_on_device failed: {e}"))?;
                }
            }
            let t0 = if prof { Some(Instant::now()) } else { None };
            if l == 0 && overlap_ple_l0 {
                let job_gen = self
                    .ple_worker
                    .as_mut()
                    .expect("overlap_ple_l0 checked")
                    .submit_batch(
                        m_width,
                        ple_tokens_copy,
                        ple_eos_copy,
                        ple_p1_copy,
                        ple_p2_copy,
                        ple_sp_copy,
                    )?;
                let attn_res = self
                    .gpu
                    .run_layer_attn_and_router_topk_batch_on_device(
                        &mut *self.cortex,
                        l,
                        self.pos,
                        m_width,
                        active_top_k,
                        &mut self.topk_ids_batch,
                        &mut self.topk_weights_batch,
                        &mut self.dispersions_batch,
                    )
                    .map_err(|e| {
                        format!(
                            "run_layer_attn_and_router_topk_batch_on_device(l={l}, m={m_width}) failed: {e}"
                        )
                    });
                let ple_res = self
                    .ple_worker
                    .as_ref()
                    .expect("overlap_ple_l0 checked")
                    .wait_batch(job_gen, m_width, &mut self.ple_emb_batch);
                let (h_add, m_add) = ple_res?;
                self.ple_hits = self.ple_hits.saturating_add(h_add);
                self.ple_misses = self.ple_misses.saturating_add(m_add);
                attn_res?;
            } else {
                self.gpu
                    .run_layer_attn_and_router_topk_batch_on_device(
                        &mut *self.cortex,
                        l,
                        self.pos,
                        m_width,
                        active_top_k,
                        &mut self.topk_ids_batch,
                        &mut self.topk_weights_batch,
                        &mut self.dispersions_batch,
                    )
                    .map_err(|e| {
                        format!("run_layer_attn_and_router_topk_batch_on_device(l={l}, m={m_width}) failed: {e}")
                    })?;
            }
            if let Some(s) = t0 {
                self.turn_phase_timings.attn_router_ms += s.elapsed().as_secs_f64() * 1000.0;
            }

            // 2. Partition GPU-resident (Hot + Elastic VQ cache) vs CPU Cold misses and update
            //    global `W-TinyLFU` (`W = max(512, 8 * cap_global)`).
            let mut cold_mask = 0u8;
            for m in 0..m_width {
                dispersion_sum[m] += self.dispersions_batch[m];
                self.gpu_experts_batch[m].clear();
                self.cold_experts_batch[m].clear();
                for k_idx in 0..active_top_k {
                    let eid = self.topk_ids_batch[m][k_idx];
                    let weight = self.topk_weights_batch[m][k_idx];
                    if (eid as usize) >= experts_per_layer {
                        continue;
                    }
                    if self.gpu.has_hot_expert(l, eid) {
                        self.gpu_experts_batch[m].push((eid, weight));
                        self.turn_hot_expert_evals += 1;
                        self.total_hot_expert_evals += 1;
                    } else {
                        let (eff_freq, did_decay) =
                            self.wtinylfu.record_route(l, eid as usize, cap_global);
                        if did_decay {
                            let tracker = &self.wtinylfu;
                            self.gpu.sync_all_vq_cache_slot_freqs(|la, e| {
                                tracker.effective_freq(la, e as usize)
                            });
                        }
                        if self.gpu.has_cached_vq_expert(l, eid) {
                            self.gpu.sync_vq_cache_slot_freq(l, eid, eff_freq);
                            self.gpu_experts_batch[m].push((eid, weight));
                            self.turn_hot_expert_evals += 1;
                            self.total_hot_expert_evals += 1;
                        } else {
                            self.cold_experts_batch[m].push((eid, weight));
                            cold_mask |= 1u8 << m;
                            if cap_global > 0
                                && self.promo_candidates.len() < self.promo_candidates.capacity()
                            {
                                self.promo_candidates.push((l, eid, eff_freq));
                            }
                        }
                    }
                }
            }

            // 3. Download `post_norm_batch[m]` strictly on-demand BEFORE launching GPU experts
            //    (the stream is already idle right after `router_topk_out` DtoH, so this takes
            //    ~5 us and enables 100% concurrent GPU/CPU MoE overlap in Steps 4–5!).
            let t_pn = if prof { Some(Instant::now()) } else { None };
            let is_final_layer = l + 1 == num_layers;
            let need_post_norm_mask = cold_mask | if is_final_layer { all_tokens_mask } else { 0 };
            if need_post_norm_mask != 0 {
                let [ref mut p0, ref mut p1, ref mut p2, ref mut p3] = self.post_norm_batch;
                let mut pn_refs: [&mut [f32]; MAX_BATCH_M] = [
                    &mut p0[..h_dim],
                    &mut p1[..h_dim],
                    &mut p2[..h_dim],
                    &mut p3[..h_dim],
                ];
                self.gpu
                    .download_layer_post_norm_batch_on_demand(
                        &mut *self.cortex,
                        need_post_norm_mask,
                        &mut pn_refs[..m_width],
                    )
                    .map_err(|e| {
                        format!(
                            "download_layer_post_norm_batch_on_demand(l={l}, mask={need_post_norm_mask:#x}) failed: {e}"
                        )
                    })?;
            }
            if let Some(s) = t_pn {
                self.turn_phase_timings.post_norm_dtoh_ms += s.elapsed().as_secs_f64() * 1000.0;
            }

            // 4. Asynchronously enqueue Shared + 2D fused I8 Hot + 2D fused VQ165 GPU experts
            //    accumulating into strictly associative `Q24.40` (`i64`) on device (`0` sync),
            //    overlapping 100% concurrently with CPU ColdExpertWorkerPool below!
            let t_gpu = if prof { Some(Instant::now()) } else { None };
            {
                let gpu_refs: [&[(u32, f32)]; MAX_BATCH_M] = [
                    &self.gpu_experts_batch[0],
                    &self.gpu_experts_batch[1],
                    &self.gpu_experts_batch[2],
                    &self.gpu_experts_batch[3],
                ];
                self.gpu
                    .enqueue_layer_gpu_experts_2d_q24_40_on_device(
                        &mut *self.cortex,
                        l,
                        m_width,
                        &gpu_refs[..m_width],
                        true,
                    )
                    .map_err(|e| {
                        format!(
                            "enqueue_layer_gpu_experts_2d_q24_40_on_device(l={l}, m={m_width}) failed: {e}"
                        )
                    })?;
            }
            if let Some(s) = t_gpu {
                self.turn_phase_timings.gpu_enqueue_ms += s.elapsed().as_secs_f64() * 1000.0;
            }

            // 5. Execute deduplicated union CPU cold misses in parallel into `Q24.40` (`i64`)
            //    concurrently with GPU Shared+Hot+VQ-Cached kernels (`0 B` alloc).
            let t_cold = if prof { Some(Instant::now()) } else { None };
            let mut host_mask = cold_mask;
            if cold_mask != 0 {
                let mut layer_cold_evals = 0u64;
                for m in 0..m_width {
                    if (cold_mask & (1u8 << m)) != 0 {
                        if self.slab_q4_quant.is_none() {
                            self.act_scales_batch[m] = quantize_row_symmetric_i8(
                                &self.post_norm_batch[m][..h_dim],
                                &mut self.act_i8_batch[m][..h_dim],
                            );
                        }
                        layer_cold_evals += self.cold_experts_batch[m].len() as u64;
                    } else {
                        self.act_scales_batch[m] = 1.0;
                    }
                }
                let cold_refs: [&[(u32, f32)]; MAX_BATCH_M] = [
                    &self.cold_experts_batch[0],
                    &self.cold_experts_batch[1],
                    &self.cold_experts_batch[2],
                    &self.cold_experts_batch[3],
                ];
                let [ref mut q0, ref mut q1, ref mut q2, ref mut q3] = self.cold_q24_batch;
                let mut q_refs: [&mut [i64]; MAX_BATCH_M] = [
                    &mut q0[..h_dim],
                    &mut q1[..h_dim],
                    &mut q2[..h_dim],
                    &mut q3[..h_dim],
                ];
                let (simd_opt, _unique_swept, _clamps) = if self.slab_q4_quant.is_some() {
                    let pn_f32_refs: [&[f32]; MAX_BATCH_M] = [
                        &self.post_norm_batch[0][..h_dim],
                        &self.post_norm_batch[1][..h_dim],
                        &self.post_norm_batch[2][..h_dim],
                        &self.post_norm_batch[3][..h_dim],
                    ];
                    self.cold_pool
                        .eval_layer_cold_experts_union_batch_q24_40_f32_into(
                            l,
                            m_width,
                            &cold_refs[..m_width],
                            &pn_f32_refs[..m_width],
                            &mut q_refs[..m_width],
                        )
                        .map_err(|e| {
                            format!(
                                "cold_pool.eval_layer_cold_experts_union_batch_q24_40_f32_into(l={l}, m={m_width}) failed: {e}"
                            )
                        })?
                } else {
                    let act_refs: [&[i8]; MAX_BATCH_M] = [
                        &self.act_i8_batch[0][..h_dim],
                        &self.act_i8_batch[1][..h_dim],
                        &self.act_i8_batch[2][..h_dim],
                        &self.act_i8_batch[3][..h_dim],
                    ];
                    self.cold_pool
                        .eval_layer_cold_experts_union_batch_q24_40_into(
                            l,
                            m_width,
                            &cold_refs[..m_width],
                            &act_refs[..m_width],
                            &self.act_scales_batch[..m_width],
                            &mut q_refs[..m_width],
                        )
                        .map_err(|e| {
                            format!(
                                "cold_pool.eval_layer_cold_experts_union_batch_q24_40_into(l={l}, m={m_width}) failed: {e}"
                            )
                        })?
                };
                if let Some(simd_used) = simd_opt {
                    self.last_cold_simd_backend = Some(match self.last_cold_simd_backend {
                        Some(prev) => weakest_simd_backend(prev, simd_used),
                        None => simd_used,
                    });
                }
                self.turn_cold_expert_evals += layer_cold_evals;
                self.total_cold_expert_evals += layer_cold_evals;
            }
            if let Some(s) = t_cold {
                self.turn_phase_timings.cpu_cold_ms += s.elapsed().as_secs_f64() * 1000.0;
            }

            // 6. Zero-Drift `Post-Attn(N) MoE(N)` `DHSLEEP1` micro-expert injection strictly at
            //    final Layer `num_layers - 1`, folded into `cold_q24_batch[m]` via `f32_to_q24_40`.
            if is_final_layer {
                for m in 0..m_width {
                    self.last_step_final_post_norms[m][..h_dim]
                        .copy_from_slice(&self.post_norm_batch[m][..h_dim]);
                }
                if let Some(sleep_gen) = self.sleep_store.load_generation() {
                    let shdr = sleep_gen.header();
                    if shdr.target_layer_idx as usize == l && shdr.hidden_dim as usize == h_dim {
                        for m in 0..m_width {
                            let mut tok_sleep_ran = false;
                            for slot in sleep_gen.slots() {
                                if eval_sleep_micro_expert_into_f32(
                                    &self.post_norm_batch[m][..h_dim],
                                    slot,
                                    &mut self.sleep_scratch_inter,
                                    &mut self.sleep_delta[..h_dim],
                                    1.5,
                                ) {
                                    if (host_mask & (1u8 << m)) == 0 && !tok_sleep_ran {
                                        self.cold_q24_batch[m][..h_dim].fill(0);
                                    }
                                    for i in 0..h_dim {
                                        let (q, _) = f32_to_q24_40(self.sleep_delta[i]);
                                        self.cold_q24_batch[m][i] =
                                            self.cold_q24_batch[m][i].wrapping_add(q);
                                    }
                                    tok_sleep_ran = true;
                                    sleep_hits_per_tok[m] += 1;
                                }
                            }
                            if tok_sleep_ran {
                                host_mask |= 1u8 << m;
                            }
                        }
                    }
                }
            }

            // 7. Zero-sync async `Q24.40` commit onto `scratch.hidden` (uploads host `i64` delta
            //    strictly for tokens with `host_mask` bit set, then zeroes `q24_40_accum`).
            let t_commit = if prof { Some(Instant::now()) } else { None };
            {
                let q_slices: [&[i64]; MAX_BATCH_M] = [
                    &self.cold_q24_batch[0][..h_dim],
                    &self.cold_q24_batch[1][..h_dim],
                    &self.cold_q24_batch[2][..h_dim],
                    &self.cold_q24_batch[3][..h_dim],
                ];
                self.gpu
                    .enqueue_commit_layer_q24_40_on_device(
                        &mut *self.cortex,
                        l,
                        m_width,
                        if host_mask != 0 {
                            Some(&q_slices[..m_width])
                        } else {
                            None
                        },
                        host_mask,
                    )
                    .map_err(|e| {
                        format!(
                            "enqueue_commit_layer_q24_40_on_device(l={l}, m={m_width}) failed: {e}"
                        )
                    })?;
            }
            if let Some(s) = t_commit {
                self.turn_phase_timings.commit_ms += s.elapsed().as_secs_f64() * 1000.0;
            }
        }

        self.last_pipeline_ms = 0.0;
        let step_hot_delta = self.turn_hot_expert_evals.saturating_sub(step_hot_before);
        let step_cold_delta = self.turn_cold_expert_evals.saturating_sub(step_cold_before);
        let step_total_delta = step_hot_delta + step_cold_delta;
        if step_total_delta > 0 {
            let step_hit = (step_hot_delta as f32) / (step_total_delta as f32);
            self.h_gpu_ema = (0.75 * self.h_gpu_ema + 0.25 * step_hit).clamp(0.0, 1.0);
        }
        let mut mean_dispersions = [0.0f32; MAX_BATCH_M];
        if num_layers > 0 {
            for m in 0..m_width {
                mean_dispersions[m] = dispersion_sum[m] / (num_layers as f32);
            }
        }

        // Step C: Execute selected final head mode BEFORE post-step W-TinyLFU cache uploads.
        let t_head = if prof { Some(Instant::now()) } else { None };
        let mut argmax_ids = [0u32; MAX_BATCH_M];
        let mut top1_probs = [0.0f32; MAX_BATCH_M];
        let mut entropies = [0.0f32; MAX_BATCH_M];
        match head_mode {
            FinalHeadMode::SkipLmHead => {}
            FinalHeadMode::DeviceLogitsOnly => {
                if self.lm_head_lora.is_none() || self.gpu.has_gpu_lm_head_lora() {
                    let _ = self
                        .gpu
                        .enqueue_final_lm_head_on_device_no_download(&mut *self.cortex)
                        .map_err(|e| {
                            format!("enqueue_final_lm_head_on_device_no_download failed: {e}")
                        })?;
                } else {
                    self.gpu
                        .run_final_lm_head_on_device(&mut *self.cortex, &mut self.logits)
                        .map_err(|e| format!("run_final_lm_head_on_device failed: {e}"))?;
                    self.apply_lm_head_lora_for_current_m0()?;
                }
            }
            FinalHeadMode::FullLogits => {
                self.gpu
                    .run_final_lm_head_on_device(&mut *self.cortex, &mut self.logits)
                    .map_err(|e| format!("run_final_lm_head_on_device failed: {e}"))?;
                if self.lm_head_lora.is_some() && !self.gpu.has_gpu_lm_head_lora() {
                    self.apply_lm_head_lora_for_current_m0()?;
                }
            }
            FinalHeadMode::BatchLogits => {
                let vocab_size = self.gpu.header().vocab_size as usize;
                let need = m_width.saturating_mul(vocab_size);
                if self.batch_logits.len() < need {
                    self.batch_logits.resize(need, 0.0);
                }
                self.gpu
                    .run_final_lm_head_batch_logits_on_device(
                        &mut *self.cortex,
                        m_width,
                        &mut self.batch_logits[..need],
                    )
                    .map_err(|e| {
                        format!(
                            "run_final_lm_head_batch_logits_on_device(m={m_width}) failed: {e}"
                        )
                    })?;
                if self.lm_head_lora.is_some() && !self.gpu.has_gpu_lm_head_lora() {
                    let mut h_vecs = vec![vec![0.0f32; h_dim]; m_width];
                    let mut h_refs: Vec<&mut [f32]> =
                        h_vecs.iter_mut().map(Vec::as_mut_slice).collect();
                    self.gpu
                        .download_hidden_batch_on_device(
                            &mut *self.cortex,
                            m_width,
                            &mut h_refs[..m_width],
                        )
                        .map_err(|e| {
                            format!(
                                "download_hidden_batch_on_device(batch_logits m={m_width}) failed: {e}"
                            )
                        })?;
                    for (m, hv) in h_vecs.iter().enumerate().take(m_width) {
                        self.hidden_batch[m][..h_dim].copy_from_slice(hv);
                        self.logits[..vocab_size].copy_from_slice(
                            &self.batch_logits[m * vocab_size..(m + 1) * vocab_size],
                        );
                        self.apply_lm_head_lora_from_downloaded_hidden(m)?;
                        self.batch_logits[m * vocab_size..(m + 1) * vocab_size]
                            .copy_from_slice(&self.logits[..vocab_size]);
                    }
                }
            }
            FinalHeadMode::GreedyStats => {
                if self.lm_head_lora.is_none() || self.gpu.has_gpu_lm_head_lora() {
                    // B0: On-device GPU PTX fused `lm_head` LoRA runs across M=1..=4 (including HC4!)
                    self.gpu
                        .run_final_lm_head_greedy_stats_batch_on_device(
                            &mut *self.cortex,
                            m_width,
                            &mut argmax_ids,
                            &mut top1_probs,
                            &mut entropies,
                        )
                        .map_err(|e| {
                            format!(
                                "run_final_lm_head_greedy_stats_batch_on_device(m={m_width}) failed: {e}"
                            )
                        })?;
                } else if m_width == 1 {
                    let vocab_size = self.gpu.header().vocab_size as usize;
                    self.gpu
                        .run_final_lm_head_on_device(&mut *self.cortex, &mut self.logits)
                        .map_err(|e| format!("run_final_lm_head_on_device(lora) failed: {e}"))?;
                    self.apply_lm_head_lora_for_current_m0()?;
                    let (tok, top1, ent) = masked_logits_argmax_stats_f32(
                        &self.logits[..vocab_size],
                        &self.valid_vocab_mask[..vocab_size],
                    );
                    argmax_ids[0] = tok;
                    top1_probs[0] = top1;
                    entropies[0] = ent;
                } else {
                    let vocab_size = self.gpu.header().vocab_size as usize;
                    {
                        let [ref mut h0, ref mut h1, ref mut h2, ref mut h3] = self.hidden_batch;
                        let mut h_refs: [&mut [f32]; MAX_BATCH_M] = [
                            &mut h0[..h_dim],
                            &mut h1[..h_dim],
                            &mut h2[..h_dim],
                            &mut h3[..h_dim],
                        ];
                        self.gpu
                            .download_hidden_batch_on_device(
                                &mut *self.cortex,
                                m_width,
                                &mut h_refs[..m_width],
                            )
                            .map_err(|e| {
                                format!(
                                    "download_hidden_batch_on_device(lora m={m_width}) failed: {e}"
                                )
                            })?;
                    }
                    for m in 0..m_width {
                        if m == 0 {
                            self.gpu
                                .run_final_lm_head_on_device(&mut *self.cortex, &mut self.logits)
                                .map_err(|e| {
                                    format!("run_final_lm_head_on_device(lora m=0) failed: {e}")
                                })?;
                        } else {
                            self.gpu
                                .run_final_lm_head(
                                    &mut *self.cortex,
                                    &self.hidden_batch[m][..h_dim],
                                    &mut self.logits,
                                )
                                .map_err(|e| {
                                    format!("run_final_lm_head(lora m={m}) failed: {e}")
                                })?;
                        }
                        self.apply_lm_head_lora_from_downloaded_hidden(m)?;
                        let (tok, top1, ent) = masked_logits_argmax_stats_f32(
                            &self.logits[..vocab_size],
                            &self.valid_vocab_mask[..vocab_size],
                        );
                        argmax_ids[m] = tok;
                        top1_probs[m] = top1;
                        entropies[m] = ent;
                    }
                }
            }
        }
        if let Some(s) = t_head {
            self.turn_phase_timings.lm_head_ms += s.elapsed().as_secs_f64() * 1000.0;
        }

        // Step D: Clause 9 bounded post-step global `W-TinyLFU` promotion scanning layers from
        // `round_robin_start_layer(token_step_idx, num_layers)` (`0 B` heap alloc).
        let t_promo = if prof { Some(Instant::now()) } else { None };
        let start_layer = round_robin_start_layer(self.token_step_idx, num_layers);
        self.token_step_idx = self.token_step_idx.wrapping_add(1);
        if self.gpu.vq_cache_global_capacity() > 0 && !self.promo_candidates.is_empty() {
            for cand in &mut self.promo_candidates {
                cand.2 = self.wtinylfu.effective_freq(cand.0, cand.1 as usize);
            }
            self.promo_candidates.sort_unstable_by(|a, b| {
                let da = (a.0 + num_layers - start_layer) % num_layers.max(1);
                let db = (b.0 + num_layers - start_layer) % num_layers.max(1);
                b.2.cmp(&a.2).then_with(|| da.cmp(&db)).then_with(|| a.1.cmp(&b.1))
            });
            let has_any_empty = self.gpu.vq_cache_has_empty_slot();
            let (max_promos, min_cand_freq): (usize, u16) = match head_mode {
                FinalHeadMode::SkipLmHead => {
                    if has_any_empty {
                        (32 * m_width, 1)
                    } else {
                        // Fast W-TinyLFU prefill topic-adaptation: warms the new prompt's hot
                        // expert working set before decode token 1 while rejecting 1-hit noise.
                        (16 * m_width, 2)
                    }
                }
                FinalHeadMode::DeviceLogitsOnly
                | FinalHeadMode::FullLogits
                | FinalHeadMode::BatchLogits
                | FinalHeadMode::GreedyStats => {
                    if has_any_empty {
                        (4 * m_width, 1)
                    } else if self.h_gpu_ema < 0.78 {
                        (4 * m_width, 2)
                    } else if (self.token_step_idx & 1) == 0 {
                        if self.h_gpu_ema < 0.88 {
                            (1, 2)
                        } else {
                            (1, 3)
                        }
                    } else {
                        (0, 3)
                    }
                }
            };
            let reader = self
                .slab_store
                .acquire_reader()
                .map_err(|e| format!("slab_store.acquire_reader for VQ promotion failed: {e}"))?;
            if let Some(gen) = reader.generation() {
                let mut promoted = 0usize;
                for idx in 0..self.promo_candidates.len() {
                    if promoted >= max_promos {
                        break;
                    }
                    let (l, eid, _) = self.promo_candidates[idx];
                    if self.gpu.has_hot_expert(l, eid) || self.gpu.has_cached_vq_expert(l, eid) {
                        continue;
                    }
                    let is_i8_cand = gen.layer_expert_slice(l, eid).is_none()
                        && self
                            .i8_hot_store
                            .as_ref()
                            .is_some_and(|s| s.has_expert(l, eid));
                    let Some((victim_slot, victim_freq)) =
                        self.gpu.vq_cache_find_min_freq_victim_for_kind(is_i8_cand)
                    else {
                        continue;
                    };
                    let has_empty = self.gpu.vq_cache_has_empty_slot_for_kind(is_i8_cand);
                    let cand_freq = self.wtinylfu.effective_freq(l, eid as usize);
                    if !has_empty
                        && (cand_freq < min_cand_freq
                            || !wtinylfu_should_admit(cand_freq, victim_freq))
                    {
                        continue;
                    }
                    if let Some((_sub, cold_slice)) = gen.layer_expert_slice(l, eid) {
                        let uploaded = if is_cold_expert_q4_ffn_slice(cold_slice) {
                            self.gpu
                                .evict_or_upload_q4_expert_global(
                                    &mut *self.cortex,
                                    l,
                                    eid,
                                    cold_slice,
                                    cand_freq,
                                    Some(victim_slot),
                                )
                                .map_err(|e| {
                                    format!(
                                        "evict_or_upload_q4_expert_global(l={l}, e={eid}) failed: {e}"
                                    )
                                })?
                        } else {
                            self.gpu
                                .evict_or_upload_vq_expert_global(
                                    &mut *self.cortex,
                                    l,
                                    eid,
                                    cold_slice,
                                    cand_freq,
                                    Some(victim_slot),
                                )
                                .map_err(|e| {
                                    format!(
                                        "evict_or_upload_vq_expert_global(l={l}, e={eid}) failed: {e}"
                                    )
                                })?
                        };
                        if uploaded {
                            promoted += 1;
                        }
                    } else if let Some(ref i8_store) = self.i8_hot_store {
                        if let Some(packed_len) =
                            i8_store.pack_expert_into(l, eid, &mut self.i8_promo_scratch)
                        {
                            if self
                                .gpu
                                .evict_or_upload_i8_expert_global(
                                    &mut *self.cortex,
                                    l,
                                    eid,
                                    &self.i8_promo_scratch[..packed_len],
                                    cand_freq,
                                    Some(victim_slot),
                                )
                                .map_err(|e| {
                                    format!(
                                        "evict_or_upload_i8_expert_global(l={l}, e={eid}) failed: {e}"
                                    )
                                })?
                            {
                                promoted += 1;
                            }
                        }
                    }
                }
            }
        }
        if let Some(s) = t_promo {
            self.turn_phase_timings.promo_ms += s.elapsed().as_secs_f64() * 1000.0;
        }

        Ok(BatchForwardOutcome {
            argmax_ids,
            top1_probs,
            entropies,
            mean_dispersions,
            sleep_hits_per_tok,
        })
    }

    fn is_pure_gqa_model(&self) -> bool {
        let hdr = self.gpu.header();
        self.gpu.ple_layer_idx().is_none()
            && (0..hdr.num_layers).all(|l| !hdr.is_deltanet_layer(l))
    }

    fn capture_prefix_snapshot(
        &mut self,
        prefix_tokens: &[u32],
        tainted: bool,
        last_batch_len: usize,
    ) -> Result<(), String> {
        if prefix_tokens.is_empty() || prefix_tokens.len() > self.gpu.max_seq_len() {
            return Ok(());
        }
        let h_dim = self.gpu.header().hidden_dim as usize;
        let src_m = last_batch_len.saturating_sub(1).min(MAX_BATCH_M - 1);
        let last_hidden_f32 = if self.gpu.is_hc4() {
            let mut hc_buf = vec![0.0f32; (DEFAULT_HC4_COUNT as usize) * h_dim];
            self.gpu
                .download_hc_streams_row_f32(&mut *self.cortex, src_m, &mut hc_buf)
                .map_err(|e| format!("download_hc_streams_row_f32 failed: {e}"))?;
            hc_buf
        } else {
            Vec::new()
        };

        let mut snap = self
            .gpu
            .snapshot_prefix_state(&mut *self.cortex, prefix_tokens, &[], &last_hidden_f32)
            .map_err(|e| format!("snapshot_prefix_state failed: {e}"))?;

        if self.should_advance_mtp_kv() {
            if let Some(ref mtp_gpu) = self.mtp_gpu {
                let mtp_pos = self.mtp_pos;
                let mtp_snap = if mtp_pos >= 1 && mtp_pos < prefix_tokens.len() {
                    let mtp_toks = &prefix_tokens[1..=mtp_pos];
                    let s = mtp_gpu
                        .snapshot_prefix_state(&mut *self.cortex, mtp_toks, &[], &[])
                        .map_err(|e| format!("MTP snapshot_prefix_state failed: {e}"))?;
                    Some(Box::new(s))
                } else {
                    None
                };
                let effective_pos = if mtp_snap.is_some() { mtp_pos } else { 0 };
                snap = snap.with_mtp_companion(MtpPrefixCompanion {
                    mtp_seq_pos: effective_pos,
                    mtp_snapshot: mtp_snap,
                });
            }
        }

        let saved_batch_len = last_batch_len.max(1);
        // Replace existing entry with identical token_ids or evict oldest beyond cap.
        if let Some(existing) = self
            .prefix_cache
            .iter_mut()
            .find(|e| e.tainted == tainted && e.snapshot.token_ids == prefix_tokens)
        {
            existing.last_batch_len = saved_batch_len;
            existing.snapshot = snap;
            return Ok(());
        }
        if self.prefix_cache.len() >= MAX_PREFIX_CACHE_ENTRIES {
            self.prefix_cache.remove(0);
        }
        self.prefix_cache.push(CachedPrefixEntry {
            tainted,
            last_batch_len: saved_batch_len,
            snapshot: snap,
        });
        Ok(())
    }

    /// Attempt to restore the longest valid cached [`PrefixStateSnapshot`] matching `prompt_ids`.
    /// Returns the number of prefix tokens restored (`0` on cache miss -> caller prefills all).
    fn try_restore_prefix_cache(
        &mut self,
        prompt_ids: &[u32],
        tainted: bool,
    ) -> Result<usize, String> {
        let (lcp, _) = self.try_restore_prefix_cache_inner(prompt_ids, tainted, false)?;
        Ok(lcp)
    }

    /// Restore a cached prefix matching `exact_prefix_ids` at full length (`lcp == exact_prefix_ids.len()`)
    /// without advancing a boundary MTP step yet (caller bridges onto the next multimodal segment).
    /// Returns `(restored_tokens, saved_last_batch_len)`.
    fn try_restore_prefix_cache_exact(
        &mut self,
        exact_prefix_ids: &[u32],
        tainted: bool,
    ) -> Result<(usize, usize), String> {
        self.try_restore_prefix_cache_inner(exact_prefix_ids, tainted, true)
    }

    fn try_restore_prefix_cache_inner(
        &mut self,
        prompt_ids: &[u32],
        tainted: bool,
        allow_full_exact_no_bridge: bool,
    ) -> Result<(usize, usize), String> {
        let min_len = if allow_full_exact_no_bridge { 1 } else { 2 };
        if prompt_ids.len() < min_len || self.prefix_cache.is_empty() {
            return Ok((0, 0));
        }
        let fp = self.gpu.model_fingerprint_crc32c();
        let pure_gqa = self.is_pure_gqa_model();
        let mut best: Option<(usize, usize, bool)> = None; // (entry_idx, lcp, needs_truncate)

        for (idx, entry) in self.prefix_cache.iter().enumerate() {
            if entry.tainted != tainted || entry.snapshot.model_fingerprint_crc32c != fp {
                continue;
            }
            let cached = &entry.snapshot.token_ids;
            let max_cmp = if allow_full_exact_no_bridge {
                cached.len().min(prompt_ids.len())
            } else {
                cached.len().min(prompt_ids.len().saturating_sub(1))
            };
            let mut lcp = 0usize;
            while lcp < max_cmp && cached[lcp] == prompt_ids[lcp] {
                lcp += 1;
            }
            if lcp == 0 {
                continue;
            }
            if allow_full_exact_no_bridge && lcp != prompt_ids.len() {
                continue;
            }
            let exact = lcp == cached.len();
            if !exact && !pure_gqa {
                continue;
            }
            let is_better = best.is_none_or(|(_, best_lcp, _)| lcp > best_lcp);
            if is_better {
                best = Some((idx, lcp, !exact));
            }
        }

        let Some((entry_idx, lcp, needs_truncate)) = best else {
            return Ok((0, 0));
        };
        let entry_last_batch_len = self.prefix_cache[entry_idx].last_batch_len.max(1);
        let snap = self.prefix_cache[entry_idx].snapshot.clone();
        if self
            .gpu
            .restore_prefix_state(&mut *self.cortex, &snap)
            .is_err()
        {
            return Ok((0, 0));
        }
        if needs_truncate {
            if self
                .gpu
                .truncate_to_pos(&mut *self.cortex, lcp, snap.seq_len)
                .is_err()
            {
                let _ = self.reset_turn_state();
                return Ok((0, 0));
            }
        }

        if self.should_advance_mtp_kv() {
            let mut mtp_ok = false;
            let has_hc_hidden = !self.gpu.is_hc4() || !snap.last_hidden_bytes.is_empty();
            if let Some(ref comp) = snap.mtp_companion {
                if !needs_truncate {
                    if lcp == 1 && comp.mtp_seq_pos == 0 && has_hc_hidden {
                        if let Some(mtp_gpu) = self.mtp_gpu.as_mut() {
                            if mtp_gpu.reset_state(&mut *self.cortex).is_ok() {
                                self.mtp_pos = 0;
                                mtp_ok = true;
                            }
                        }
                    } else if lcp >= 2
                        && comp.mtp_seq_pos == lcp - 1
                        && has_hc_hidden
                    {
                        if let Some(ref ms) = comp.mtp_snapshot {
                            if let Some(mtp_gpu) = self.mtp_gpu.as_mut() {
                                if mtp_gpu.restore_prefix_state(&mut *self.cortex, ms).is_ok() {
                                    self.mtp_pos = comp.mtp_seq_pos;
                                    mtp_ok = true;
                                }
                            }
                        }
                    }
                } else if comp.mtp_seq_pos >= lcp && snap.token_ids.get(lcp) == prompt_ids.get(lcp) {
                    if let Some(ref ms) = comp.mtp_snapshot {
                        if let Some(mtp_gpu) = self.mtp_gpu.as_mut() {
                            if mtp_gpu.restore_prefix_state(&mut *self.cortex, ms).is_ok()
                                && mtp_gpu
                                    .truncate_to_pos(&mut *self.cortex, lcp, comp.mtp_seq_pos)
                                    .is_ok()
                            {
                                self.mtp_pos = lcp;
                                mtp_ok = true;
                            }
                        }
                    }
                }
            }
            if !mtp_ok {
                let _ = self.reset_turn_state();
                return Ok((0, 0));
            }
            if !needs_truncate && !allow_full_exact_no_bridge {
                self.advance_mtp_kv_step(prompt_ids[lcp], 0)?;
            }
        }

        self.advance_ple_context(&prompt_ids[..lcp]);
        for &tid in &prompt_ids[..lcp] {
            self.sam.insert_token(tid);
        }
        self.pos = lcp;
        self.mrope_next_pos = lcp as u32;
        Ok((lcp, entry_last_batch_len))
    }

    fn download_device_logits_into_host(&mut self, vocab_size: usize) -> Result<(), String> {
        let (l_buf, l_off) = self.gpu.device_logits_buffer();
        let mut raw_chunk = vec![0u8; 4096 * 4];
        let mut cur = 0usize;
        while cur < vocab_size {
            let take = (vocab_size - cur).min(4096);
            self.cortex
                .download_device_buffer(l_buf, l_off + cur * 4, &mut raw_chunk[..take * 4])
                .map_err(|e| format!("download_device_buffer(logits fallback) failed: {e}"))?;
            for k in 0..take {
                self.logits[cur + k] = f32::from_le_bytes([
                    raw_chunk[k * 4],
                    raw_chunk[k * 4 + 1],
                    raw_chunk[k * 4 + 2],
                    raw_chunk[k * 4 + 3],
                ]);
            }
            cur += take;
        }
        Ok(())
    }

    fn prefill_text_slice(
        &mut self,
        tokens: &[u32],
        prefill_step: &mut usize,
        total_prefill_tokens: usize,
        final_head_mode: FinalHeadMode,
        hooks: &TurnExecutionHooks<'_>,
    ) -> Result<(usize, Option<BatchForwardOutcome>, bool), String> {
        let mut idx = 0usize;
        let mut last_batch_len = 0usize;
        let mut final_out: Option<BatchForwardOutcome> = None;
        while idx < tokens.len() {
            if hooks.poll_cancelled_and_progress() {
                return Ok((last_batch_len, final_out, true));
            }
            let remaining_in_slice = tokens.len() - idx;
            let remaining_total = total_prefill_tokens.saturating_sub(*prefill_step);
            if remaining_total <= 1 {
                let tok_id = tokens[idx];
                self.sam.insert_token(tok_id);
                let p = self.mrope_next_pos;
                let out = self.forward_token_with_head_mode(
                    tok_id,
                    [p, p, p],
                    None,
                    final_head_mode,
                )?;
                final_out = Some(out);
                *prefill_step += 1;
                idx += 1;
                last_batch_len = 1;
            } else {
                // Batch up to `MAX_BATCH_M` intermediate `SkipLmHead` prefill tokens for ~3x faster
                // weight-shared prefill with `0` ULP identical KV & Dual-Slot DeltaNet state!
                let batch_len = remaining_in_slice
                    .min(remaining_total - 1)
                    .min(MAX_BATCH_M);
                let _ = self
                    .cortex
                    .wake_p0_if_needed()
                    .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
                let mut pos_thws = [[0u32; 3]; MAX_BATCH_M];
                for m in 0..batch_len {
                    let tok_id = tokens[idx + m];
                    self.sam.insert_token(tok_id);
                    self.gpu
                        .begin_token_hidden(tok_id, &mut self.hidden_batch[m])
                        .map_err(|e| format!("begin_token_hidden(prefill m={m}) failed: {e}"))?;
                    self.ple_batch_tokens[m] = tok_id;
                    let p = self.mrope_next_pos.saturating_add(m as u32);
                    pos_thws[m] = [p, p, p];
                }
                let out = self.forward_current_batch_with_head_mode(
                    batch_len,
                    &pos_thws[..batch_len],
                    None,
                    FinalHeadMode::SkipLmHead,
                )?;
                if batch_len > 1 {
                    self.gpu
                        .commit_speculative_deltanet_step_on_device(
                            &mut *self.cortex,
                            batch_len,
                            batch_len,
                        )
                        .map_err(|e| {
                            format!(
                                "commit_speculative_deltanet_step_on_device(prefill m={batch_len}) failed: {e}"
                            )
                        })?;
                }
                if self.should_advance_mtp_kv() {
                    let avail_next = tokens.len().saturating_sub(idx + 1).min(batch_len);
                    if avail_next > 0 {
                        if self.mtp_batched_kv_prefill_enabled {
                            let src_ms: [usize; MAX_BATCH_M] = [0, 1, 2, 3];
                            self.advance_mtp_kv_batch(
                                &tokens[idx + 1..idx + 1 + avail_next],
                                &src_ms[..avail_next],
                            )?;
                        } else {
                            for m in 0..avail_next {
                                self.advance_mtp_kv_step(tokens[idx + m + 1], m)?;
                            }
                        }
                    }
                }
                self.advance_ple_context(&tokens[idx..idx + batch_len]);
                self.commit_final_layer_telemetry(batch_len, &out.sleep_hits_per_tok);
                self.last_routing_dispersion = out.mean_dispersions[batch_len - 1];
                self.pos += batch_len;
                self.mrope_next_pos = self.mrope_next_pos.saturating_add(batch_len as u32);
                *prefill_step += batch_len;
                idx += batch_len;
                last_batch_len = batch_len;
            }
        }
        Ok((last_batch_len, final_out, false))
    }

    /// Execute a full ChatML prompt prefill + autoregressive decode turn (text-only convenience wrapper).
    pub fn run_prompt_turn(
        &mut self,
        system: Option<&str>,
        user_prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
    ) -> Result<InferenceTurnReport, String> {
        self.run_multimodal_prompt_turn(system, user_prompt, None, max_new_tokens, temperature, tainted)
    }

    /// Execute a full multimodal ChatML prompt prefill + autoregressive decode turn.
    pub fn run_multimodal_prompt_turn(
        &mut self,
        system: Option<&str>,
        user_prompt: &str,
        image: Option<&RgbImage>,
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
    ) -> Result<InferenceTurnReport, String> {
        self.run_prompt_turn_with_options(
            system,
            user_prompt,
            image,
            max_new_tokens,
            temperature,
            tainted,
            &PromptTurnOptions::default(),
            None,
        )
    }

    /// Execute a full multimodal/text ChatML turn with Prefix KV/`DeltaNet` multi-turn reuse,
    /// wake PLE/VQ recovery, nucleus (`top_p`) + `seed` sampling, UTF-8-safe `stop_sequences`,
    /// and true per-token streaming callback (`on_token(tok_id, text_delta, prompt_tokens, gen_tokens) -> bool`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_prompt_turn_with_options(
        &mut self,
        system: Option<&str>,
        user_prompt: &str,
        image: Option<&RgbImage>,
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
        opts: &PromptTurnOptions<'_>,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<InferenceTurnReport, String> {
        let imgs: &[RgbImage] = match image {
            Some(img) => std::slice::from_ref(img),
            None => &[],
        };
        self.run_prompt_turn_multimodal(
            system,
            user_prompt,
            imgs,
            max_new_tokens,
            temperature,
            tainted,
            opts,
            on_token,
        )
    }

    /// Execute a full multi-image multimodal/text ChatML turn (supporting `0`, `1`, or multiple
    /// interleaved camera frames) with exact 3D `MRoPE`, `DHPLE001` `<|image_pad|>` alignment,
    /// `1L MTP` boundary bridging, and system-prompt-only prefix-cache reuse.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prompt_turn_multimodal(
        &mut self,
        system: Option<&str>,
        user_prompt: &str,
        images: &[RgbImage],
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
        opts: &PromptTurnOptions<'_>,
        on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<InferenceTurnReport, String> {
        self.run_prompt_turn_multimodal_with_hooks(
            system,
            user_prompt,
            images,
            max_new_tokens,
            temperature,
            tainted,
            opts,
            true,
            TurnExecutionHooks::none(),
            on_token,
        )
    }

    /// Production zero-logits-DtoH multimodal/text turn entrypoint wired to `< 50 ms` IPC
    /// cancellation (`SLOT_OFF_CANCEL_EPOCH`) and progress-gated `sd_notify` watchdog hooks.
    ///
    /// When `capture_first_token_logits == false`, the final prefill token routes directly onto
    /// on-device `GreedyStats` (`16 B` DtoH) or `DeviceLogitsOnly` + `GpuParallelSampler` (`4 B` DtoH),
    /// eliminating `993 KiB` host logits transfer on both prefill and decode!
    #[allow(clippy::too_many_arguments)]
    pub fn run_prompt_turn_multimodal_with_hooks(
        &mut self,
        system: Option<&str>,
        user_prompt: &str,
        images: &[RgbImage],
        max_new_tokens: usize,
        temperature: f32,
        tainted: bool,
        opts: &PromptTurnOptions<'_>,
        capture_first_token_logits: bool,
        hooks: TurnExecutionHooks<'_>,
        mut on_token: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
    ) -> Result<InferenceTurnReport, String> {
        // Wake recovery BEFORE entering zero-alloc spin guard so PLE re-expansion and idle VQ
        // chunk restoration occur strictly outside the token hot loop.
        self.prepare_for_turn_wake()?;

        let cold_pool_ref = Arc::clone(&self.cold_pool);
        let _spin_guard = cold_pool_ref.enter_active_turn();
        self.reset_turn_state()?;
        let _ = self.sync_elastic_vq_cache_vram(4)?;

        let num_layers = self.gpu.header().num_layers as usize;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let h_dim = self.gpu.header().hidden_dim as usize;
        let base_top_k = self.gpu.header().active_top_k as usize;
        let max_experts = self.gpu.header().experts_per_layer as usize;

        let cold_simd_backend_now = self.last_cold_simd_backend.unwrap_or_else(|| {
            if self.lut_disp.avx512_available() {
                SimdLutBackend::Avx512VbmiVnni
            } else if self.lut_disp.avx2_available() {
                SimdLutBackend::Avx2
            } else {
                SimdLutBackend::ScalarFallback
            }
        });
        let early_cancelled_report = |this: &Self,
                                      prompt_toks: usize,
                                      vis_toks: usize,
                                      prefill_ms_val: f64,
                                      hit_toks: usize|
         -> InferenceTurnReport {
            InferenceTurnReport {
                backend_kind: this.cortex.backend_kind(),
                cold_simd_backend: cold_simd_backend_now,
                prompt_tokens: prompt_toks,
                generated_tokens: 0,
                generated_ids: Vec::new(),
                response_text: String::new(),
                validated_tool_calls: Vec::new(),
                blocked_tool_calls: Vec::new(),
                reflection_turns: this.sensory_ring.reflection_turns_used(),
                adaptive_lead_layers: this.lookahead_policy.lead_distance(),
                prefill_ms: prefill_ms_val,
                decode_ms: 0.0,
                hot_expert_evals: this.turn_hot_expert_evals,
                cold_expert_evals: this.turn_cold_expert_evals,
                vision_tokens_injected: vis_toks,
                first_token_logits: Vec::new(),
                vq_cache_active_chunks: this.gpu.vq_cache_active_chunks(),
                vq_cache_global_capacity: this.gpu.vq_cache_global_capacity(),
                vram_free_mib: this.last_vram_free_mib,
                vram_floor_mib: this.last_vram_floor_mib,
                vram_shrink_chunks: this.turn_vram_shrink_chunks,
                vram_grow_chunks: this.turn_vram_grow_chunks,
                spec_steps_m1: this.turn_spec_steps_m1,
                spec_steps_m2: this.turn_spec_steps_m2,
                spec_steps_m4: this.turn_spec_steps_m4,
                spec_proposed_drafts: this.turn_spec_proposed_drafts,
                spec_accepted_drafts: this.turn_spec_accepted_drafts,
                prefix_cache_hit_tokens: hit_toks,
                finish_by_stop: false,
                cancelled: true,
            }
        };

        if hooks.poll_cancelled_and_progress() {
            let _ = self.pending_extended_sampling.take();
            return Ok(early_cancelled_report(self, 0, 0, 0.0, 0));
        }

        // Encode optional images via GPU-resident `VisionGpuModelRuntime` (`model.saebyeok-vis`,
        // lazily uploaded on first multimodal image so text-only inference keeps +436 MiB VQ cache).
        let mut encoded_visions: Vec<saebyeok_core::VisionEncodedOutput> =
            Vec::with_capacity(images.len());
        let mut vis_image_pad_id: u32 = QWEN36_IMAGE_TOKEN_ID;
        if !images.is_empty() {
            self.ensure_vision_loaded()?;
            let _ = self
                .cortex
                .wake_p0_if_needed()
                .map_err(|e| format!("vision P0 wake failed: {e}"))?;
            let vis = self
                .vision
                .as_ref()
                .ok_or_else(|| "vision runtime missing after ensure_vision_loaded".to_owned())?;
            vis_image_pad_id = vis.header().image_token_id;
            for img in images {
                if hooks.poll_cancelled_and_progress() {
                    let _ = self.pending_extended_sampling.take();
                    return Ok(early_cancelled_report(self, 0, 0, 0.0, 0));
                }
                let enc = vis
                    .encode_image(&mut *self.cortex, img)
                    .map_err(|e| format!("VisionGpuModelRuntime::encode_image failed: {e}"))?;
                encoded_visions.push(enc);
            }
        }

        let mut sys_boundary_len: Option<usize> = None;
        let mut user_boundary_len: Option<usize> = None;

        let text_segments: Vec<Vec<u32>> = if !encoded_visions.is_empty() {
            let vis_hdr = *self
                .vision
                .as_ref()
                .ok_or_else(|| "vision runtime missing".to_owned())?
                .header();
            let segs = plan_multimodal_chatml_segments(
                &self.tokenizer,
                system,
                user_prompt,
                encoded_visions.len(),
                opts.enable_thinking,
                vis_hdr.vision_start_token_id,
                vis_hdr.vision_end_token_id,
                vis_hdr.image_token_id,
                vocab_size,
            );
            if let Some(sys) = system {
                let sys_str = format!("{CHATML_IM_START}system\n{sys}{CHATML_IM_END}\n");
                let sys_ids = self.tokenizer.encode(&sys_str);
                if sys_ids.len() >= 4
                    && sys_ids.len() < segs[0].len()
                    && segs[0].starts_with(&sys_ids)
                {
                    sys_boundary_len = Some(sys_ids.len());
                }
            }
            segs
        } else {
            let formatted =
                format_chatml_prompt_with_thinking(system, user_prompt, opts.enable_thinking);
            let full_ids = self.tokenizer.encode(&formatted);
            if let Some(sys) = system {
                let sys_str = format!("{CHATML_IM_START}system\n{sys}{CHATML_IM_END}\n");
                let sys_ids = self.tokenizer.encode(&sys_str);
                if sys_ids.len() >= 4
                    && sys_ids.len() < full_ids.len()
                    && full_ids.starts_with(&sys_ids)
                {
                    sys_boundary_len = Some(sys_ids.len());
                }
            }
            let user_prefix_str = match system {
                Some(sys) => format!(
                    "{CHATML_IM_START}system\n{sys}{CHATML_IM_END}\n{CHATML_IM_START}user\n{user_prompt}"
                ),
                None => format!("{CHATML_IM_START}user\n{user_prompt}"),
            };
            let user_ids = self.tokenizer.encode(&user_prefix_str);
            if !user_ids.is_empty()
                && user_ids.len() < full_ids.len()
                && full_ids.starts_with(&user_ids)
            {
                user_boundary_len = Some(user_ids.len());
            }
            vec![full_ids]
        };
        let text_prompt_tokens: usize = text_segments.iter().map(Vec::len).sum();
        if text_prompt_tokens == 0 {
            return Err("encoded ChatML prompt is empty".to_owned());
        }

        let vision_tokens_injected: usize = encoded_visions.iter().map(|v| v.merged_tokens).sum();
        let total_prefill_tokens = text_prompt_tokens + vision_tokens_injected;
        let max_seq = self.gpu.max_seq_len();
        if total_prefill_tokens > max_seq {
            return Err(format!(
                "encoded multimodal prompt length {total_prefill_tokens} exceeds max_seq_len {max_seq}"
            ));
        }

        // 10 ms 4-Queue Lyapunov endocrine step + adaptive lookahead fanout update.
        let action = endocrine_controller_step(
            1.1,
            self.queues.q_vram,
            self.queues.q_bus,
            self.queues.q_dram,
            self.queues.q_tbw,
            2.0,
            0.72,
            20.0,
            false,
        );
        self.queues.update_tick(&action, 0.85, 1.40, 1.60, 0.25, 0.08);
        self.lookahead_policy.set_fanout(action.b_ssd);

        let ext_sampling = self.pending_extended_sampling.take();
        let has_ext_penalties = ext_sampling.is_some_and(|p| {
            p.min_p > 0.0
                || p.presence_penalty != 0.0
                || p.frequency_penalty != 0.0
                || (p.repetition_penalty - 1.0).abs() > 1e-6
        });
        let greedy_gpu = !temperature.is_finite() || temperature <= 1e-5;
        let can_use_on_device_head = self.lm_head_lora.is_none() || self.gpu.has_gpu_lm_head_lora();
        let final_prefill_head_mode = if capture_first_token_logits {
            FinalHeadMode::FullLogits
        } else if greedy_gpu && !has_ext_penalties && can_use_on_device_head {
            FinalHeadMode::GreedyStats
        } else if can_use_on_device_head && self.gpu_sampler.is_some() {
            FinalHeadMode::DeviceLogitsOnly
        } else {
            FinalHeadMode::FullLogits
        };

        // Prefill phase with Prefix KV / `DeltaNet` multi-turn snapshot reuse (`0.0` drift parity).
        let t_prefill = Instant::now();
        let mut prefill_step = 0usize;
        let mut prefix_cache_hit_tokens = 0usize;
        let mut final_prefill_outcome: Option<BatchForwardOutcome> = None;

        self.prompt_lookup_ring.reset();
        for seg in &text_segments {
            self.prompt_lookup_ring.ingest_slice(seg);
        }
        if let Some(ref mut sampler) = self.gpu_sampler {
            let _ = sampler.reset_history(&mut *self.cortex);
        }

        if encoded_visions.is_empty() {
            let prefill_prefix_ids = &text_segments[0];
            let restored = self.try_restore_prefix_cache(prefill_prefix_ids, tainted)?;
            prefix_cache_hit_tokens = restored;
            prefill_step = restored;

            let mut checkpoints: Vec<usize> = Vec::with_capacity(2);
            if let Some(sb) = sys_boundary_len {
                if sb > restored && sb < prefill_prefix_ids.len() {
                    checkpoints.push(sb);
                }
            }
            if let Some(ub) = user_boundary_len {
                if ub > restored
                    && ub < prefill_prefix_ids.len()
                    && !checkpoints.contains(&ub)
                {
                    checkpoints.push(ub);
                }
            }
            checkpoints.sort_unstable();

            let mut cursor = restored;
            for cp in checkpoints {
                let (last_b, fout, aborted) = self.prefill_text_slice(
                    &prefill_prefix_ids[cursor..cp],
                    &mut prefill_step,
                    total_prefill_tokens,
                    final_prefill_head_mode,
                    &hooks,
                )?;
                if let Some(o) = fout {
                    final_prefill_outcome = Some(o);
                }
                if aborted {
                    let _ = self.reset_turn_state();
                    return Ok(early_cancelled_report(
                        self,
                        text_prompt_tokens,
                        vision_tokens_injected,
                        t_prefill.elapsed().as_secs_f64() * 1000.0,
                        prefix_cache_hit_tokens,
                    ));
                }
                let _ = self.capture_prefix_snapshot(&prefill_prefix_ids[..cp], tainted, last_b);
                if self.should_advance_mtp_kv() && cp < prefill_prefix_ids.len() {
                    let src_m = last_b.saturating_sub(1).min(MAX_BATCH_M - 1);
                    self.advance_mtp_kv_step(prefill_prefix_ids[cp], src_m)?;
                }
                cursor = cp;
            }
            let (_last_b, fout, aborted) = self.prefill_text_slice(
                &prefill_prefix_ids[cursor..],
                &mut prefill_step,
                total_prefill_tokens,
                final_prefill_head_mode,
                &hooks,
            )?;
            if let Some(o) = fout {
                final_prefill_outcome = Some(o);
            }
            if aborted {
                let _ = self.reset_turn_state();
                return Ok(early_cancelled_report(
                    self,
                    text_prompt_tokens,
                    vision_tokens_injected,
                    t_prefill.elapsed().as_secs_f64() * 1000.0,
                    prefix_cache_hit_tokens,
                ));
            }
        } else {
            let safe_image_pad_id = if (vis_image_pad_id as usize) < vocab_size {
                vis_image_pad_id
            } else if self.ple_eos_id != 0 {
                0
            } else {
                1u32.min(vocab_size.saturating_sub(1) as u32)
            };

            let mut seg0_cursor = 0usize;
            let mut prev_last_batch_len = 0usize;
            let mut prev_from_snapshot = false;

            if let Some(sb) = sys_boundary_len {
                let (restored, restored_batch_len) =
                    self.try_restore_prefix_cache_exact(&text_segments[0][..sb], tainted)?;
                prefix_cache_hit_tokens = restored;
                prefill_step = restored;
                seg0_cursor = restored;

                if restored < sb {
                    let (last_b, fout, aborted) = self.prefill_text_slice(
                        &text_segments[0][restored..sb],
                        &mut prefill_step,
                        total_prefill_tokens,
                        final_prefill_head_mode,
                        &hooks,
                    )?;
                    if let Some(o) = fout {
                        final_prefill_outcome = Some(o);
                    }
                    if aborted {
                        let _ = self.reset_turn_state();
                        return Ok(early_cancelled_report(
                            self,
                            text_prompt_tokens,
                            vision_tokens_injected,
                            t_prefill.elapsed().as_secs_f64() * 1000.0,
                            prefix_cache_hit_tokens,
                        ));
                    }
                    let _ = self.capture_prefix_snapshot(&text_segments[0][..sb], tainted, last_b);
                    prev_last_batch_len = last_b;
                    prev_from_snapshot = false;
                    seg0_cursor = sb;
                } else if restored > 0 && restored == sb {
                    prev_last_batch_len = restored_batch_len.max(1);
                    prev_from_snapshot = true;
                }
            }

            for (idx_img, vis_out) in encoded_visions.iter().enumerate() {
                let seg_slice = if idx_img == 0 {
                    &text_segments[0][seg0_cursor..]
                } else {
                    &text_segments[idx_img][..]
                };
                if !seg_slice.is_empty() {
                    if prev_last_batch_len > 0
                        && self.should_advance_mtp_kv()
                        && self.mtp_pos < self.pos
                    {
                        let src_m = if prev_from_snapshot {
                            0
                        } else {
                            prev_last_batch_len.saturating_sub(1).min(MAX_BATCH_M - 1)
                        };
                        self.advance_mtp_kv_step(seg_slice[0], src_m)?;
                    }
                    let (lb, fout, aborted) = self.prefill_text_slice(
                        seg_slice,
                        &mut prefill_step,
                        total_prefill_tokens,
                        final_prefill_head_mode,
                        &hooks,
                    )?;
                    if let Some(o) = fout {
                        final_prefill_outcome = Some(o);
                    }
                    if aborted {
                        let _ = self.reset_turn_state();
                        return Ok(early_cancelled_report(
                            self,
                            text_prompt_tokens,
                            vision_tokens_injected,
                            t_prefill.elapsed().as_secs_f64() * 1000.0,
                            prefix_cache_hit_tokens,
                        ));
                    }
                    prev_last_batch_len = lb;
                    prev_from_snapshot = false;
                }
                if vis_out.merged_h.saturating_mul(vis_out.merged_w) > 0 {
                    if prev_last_batch_len > 0
                        && self.should_advance_mtp_kv()
                        && self.mtp_pos < self.pos
                    {
                        let src_m = if prev_from_snapshot {
                            0
                        } else {
                            prev_last_batch_len.saturating_sub(1).min(MAX_BATCH_M - 1)
                        };
                        self.advance_mtp_kv_step(safe_image_pad_id, src_m)?;
                    }
                    let (lb, fout, aborted) = self.inject_visual_grid(
                        vis_out,
                        vis_image_pad_id,
                        h_dim,
                        &mut prefill_step,
                        total_prefill_tokens,
                        final_prefill_head_mode,
                        &hooks,
                    )?;
                    if let Some(o) = fout {
                        final_prefill_outcome = Some(o);
                    }
                    if aborted {
                        let _ = self.reset_turn_state();
                        return Ok(early_cancelled_report(
                            self,
                            text_prompt_tokens,
                            vision_tokens_injected,
                            t_prefill.elapsed().as_secs_f64() * 1000.0,
                            prefix_cache_hit_tokens,
                        ));
                    }
                    prev_last_batch_len = lb;
                    prev_from_snapshot = false;
                }
            }
            if let Some(tail_seg) = text_segments.last() {
                if !tail_seg.is_empty() {
                    if prev_last_batch_len > 0
                        && self.should_advance_mtp_kv()
                        && self.mtp_pos < self.pos
                    {
                        let src_m = if prev_from_snapshot {
                            0
                        } else {
                            prev_last_batch_len.saturating_sub(1).min(MAX_BATCH_M - 1)
                        };
                        self.advance_mtp_kv_step(tail_seg[0], src_m)?;
                    }
                    let (_lb, fout, aborted) = self.prefill_text_slice(
                        tail_seg,
                        &mut prefill_step,
                        total_prefill_tokens,
                        final_prefill_head_mode,
                        &hooks,
                    )?;
                    if let Some(o) = fout {
                        final_prefill_outcome = Some(o);
                    }
                    if aborted {
                        let _ = self.reset_turn_state();
                        return Ok(early_cancelled_report(
                            self,
                            text_prompt_tokens,
                            vision_tokens_injected,
                            t_prefill.elapsed().as_secs_f64() * 1000.0,
                            prefix_cache_hit_tokens,
                        ));
                    }
                }
            }
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let first_token_logits = if capture_first_token_logits {
            self.logits[..vocab_size].to_vec()
        } else {
            Vec::new()
        };

        if num_layers > 0 {
            let executed_prefill = total_prefill_tokens.saturating_sub(prefix_cache_hit_tokens).max(1);
            let prefill_per_layer_ms =
                (prefill_ms / (executed_prefill as f64) / (num_layers as f64)).max(0.05);
            self.lookahead_policy
                .observe_timings(0.7654, prefill_per_layer_ms);
        }

        // Autoregressive decode phase with Clause 8 elastic VRAM monitor, Clause 10 adaptive
        // `M = 1..4` lossless greedy / `T > 0` verification (including GPU fused `LmHead` LoRA + `HC4`),
        // nucleus (`top_p`) sampling, UTF-8-safe `stop_sequences`, and `< 50 ms` cancellation.
        let im_end_id = self.tokenizer.im_end_id();
        let eot_id = self.tokenizer.endoftext_id();
        let is_stop = |tok: u32| Some(tok) == im_end_id || Some(tok) == eot_id;
        let gen_limit = max_new_tokens.min(max_seq.saturating_sub(self.pos));
        let mut generated_ids: Vec<u32> = Vec::with_capacity(gen_limit);
        let mut rng_state: u64 = opts
            .seed
            .unwrap_or_else(|| 0x9E37_79B9_7F4A_7C15u64 ^ (self.turn_counter as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let has_stream_or_stop = on_token.is_some() || !opts.stop_sequences.is_empty();
        let mut stream_decoder = IncrementalUtf8StreamDecoder::new(true);
        let mut emitted_bytes = 0usize;
        let mut finish_by_stop = false;
        let mut cancelled = false;
        let mut stop_truncated_text: Option<String> = None;

        // O(1)-per-token incremental UTF-8 streaming & stop-sequence check (`0` O(N^2) re-decode).
        let check_and_emit = |tokenizer: &TokenizerCodec,
                              decoder: &mut IncrementalUtf8StreamDecoder,
                              gen_count: usize,
                              last_tok: u32,
                              stop_seqs: &[String],
                              emitted: &mut usize,
                              cb: &mut Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool>,
                              trunc_out: &mut Option<String>|
         -> (bool, bool) {
            let Ok(cur_text) = decoder.push_token(tokenizer, last_tok) else {
                return (false, false);
            };
            match check_stop_sequences(cur_text, stop_seqs) {
                StopMatchOutcome::Continue { safe_emit_len } => {
                    if safe_emit_len > *emitted {
                        if let Some(f) = cb.as_mut() {
                            let delta = safe_utf8_slice(cur_text, *emitted, safe_emit_len);
                            if !delta.is_empty()
                                && !f(last_tok, delta, total_prefill_tokens, gen_count)
                            {
                                *emitted = safe_emit_len;
                                return (false, true);
                            }
                        }
                        *emitted = safe_emit_len;
                    }
                    (false, false)
                }
                StopMatchOutcome::Matched { prefix_len, .. } => {
                    if prefix_len > *emitted {
                        if let Some(f) = cb.as_mut() {
                            let delta = safe_utf8_slice(cur_text, *emitted, prefix_len);
                            if !delta.is_empty() {
                                let _ = f(last_tok, delta, total_prefill_tokens, gen_count);
                            }
                        }
                        *emitted = prefix_len;
                    }
                    *trunc_out = Some(safe_utf8_slice(cur_text, 0, prefix_len).to_owned());
                    (true, false)
                }
            }
        };

        let t_decode = Instant::now();
        let mut ttft_ms = prefill_ms;
        if gen_limit > 0 {
            if hooks.poll_cancelled_and_progress() {
                cancelled = true;
            }
        }
        if gen_limit > 0 && !cancelled {
            let (mut cur_tok, mut cur_top1_prob, cur_norm_ent) =
                match (final_prefill_head_mode, final_prefill_outcome) {
                    (FinalHeadMode::GreedyStats, Some(fout)) => {
                        (fout.argmax_ids[0], fout.top1_probs[0], fout.entropies[0])
                    }
                    (FinalHeadMode::DeviceLogitsOnly, _) => {
                        let _ = self.gpu.mask_invalid_device_logits(&mut *self.cortex);
                        let (l_buf, l_off) = self.gpu.device_logits_buffer();
                        let gparams = if let Some(p) = ext_sampling {
                            GpuSamplerParams {
                                temperature: p.temperature,
                                top_p: p.top_p,
                                min_p: p.min_p,
                                presence_penalty: p.presence_penalty,
                                frequency_penalty: p.frequency_penalty,
                                repetition_penalty: p.repetition_penalty,
                                seed: rng_state,
                                auto_record_sampled: false,
                            }
                        } else {
                            GpuSamplerParams::stochastic(temperature, opts.top_p, 0.0, rng_state)
                        };
                        rng_state = xorshift64star_step(rng_state);
                        let gpu_tok = self
                            .gpu_sampler
                            .as_mut()
                            .and_then(|s| {
                                s.sample_from_device_logits(&mut *self.cortex, l_buf, l_off, &gparams, 0)
                                    .ok()
                            })
                            .filter(|&t| (t as usize) < vocab_size && self.valid_vocab_mask[t as usize]);
                        if let Some(tok) = gpu_tok {
                            (tok, 0.65f32, 0.30f32)
                        } else {
                            self.download_device_logits_into_host(vocab_size)?;
                            for idx in 0..vocab_size {
                                self.masked_logits[idx] = if self.valid_vocab_mask[idx] {
                                    self.logits[idx]
                                } else {
                                    f32::NEG_INFINITY
                                };
                            }
                            let (t1, ent) =
                                logit_uncertainty_metrics(&self.masked_logits[..vocab_size]);
                            let tok = if has_ext_penalties {
                                let p = ext_sampling.unwrap_or_default();
                                sample_logits_extended_f32(
                                    &self.masked_logits[..vocab_size],
                                    &generated_ids,
                                    &p,
                                    &mut rng_state,
                                )
                            } else {
                                sample_token_top_p_f32(
                                    &self.masked_logits[..vocab_size],
                                    temperature,
                                    opts.top_p,
                                    &mut rng_state,
                                )
                            };
                            (tok, t1, ent)
                        }
                    }
                    _ => {
                        for idx in 0..vocab_size {
                            self.masked_logits[idx] = if self.valid_vocab_mask[idx] {
                                self.logits[idx]
                            } else {
                                f32::NEG_INFINITY
                            };
                        }
                        let (t1, ent) =
                            logit_uncertainty_metrics(&self.masked_logits[..vocab_size]);
                        let tok = if greedy_gpu && !has_ext_penalties {
                            sample_token_f32(&self.masked_logits[..vocab_size], 0.0)
                        } else {
                            let gpu_tok = if can_use_on_device_head {
                                let _ = self.gpu.mask_invalid_device_logits(&mut *self.cortex);
                                let (l_buf, l_off) = self.gpu.device_logits_buffer();
                                let gparams = if let Some(p) = ext_sampling {
                                    GpuSamplerParams {
                                        temperature: p.temperature,
                                        top_p: p.top_p,
                                        min_p: p.min_p,
                                        presence_penalty: p.presence_penalty,
                                        frequency_penalty: p.frequency_penalty,
                                        repetition_penalty: p.repetition_penalty,
                                        seed: rng_state,
                                        auto_record_sampled: false,
                                    }
                                } else {
                                    GpuSamplerParams::stochastic(
                                        temperature,
                                        opts.top_p,
                                        0.0,
                                        rng_state,
                                    )
                                };
                                rng_state = xorshift64star_step(rng_state);
                                self.gpu_sampler
                                    .as_mut()
                                    .and_then(|s| {
                                        s.sample_from_device_logits(
                                            &mut *self.cortex,
                                            l_buf,
                                            l_off,
                                            &gparams,
                                            0,
                                        )
                                        .ok()
                                    })
                                    .filter(|&t| {
                                        (t as usize) < vocab_size
                                            && self.valid_vocab_mask[t as usize]
                                    })
                            } else {
                                None
                            };
                            if let Some(tok) = gpu_tok {
                                tok
                            } else if has_ext_penalties {
                                let p = ext_sampling.unwrap_or_default();
                                sample_logits_extended_f32(
                                    &self.masked_logits[..vocab_size],
                                    &generated_ids,
                                    &p,
                                    &mut rng_state,
                                )
                            } else {
                                sample_token_top_p_f32(
                                    &self.masked_logits[..vocab_size],
                                    temperature,
                                    opts.top_p,
                                    &mut rng_state,
                                )
                            }
                        };
                        (tok, t1, ent)
                    }
                };
            ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

            let high_uncertainty0 =
                cur_top1_prob < 0.15 || cur_norm_ent > 0.72 || self.last_routing_dispersion > 0.85;
            let mut next_step_top_k: Option<usize> = None;
            if high_uncertainty0 && self.sensory_ring.try_begin_reflection_turn() {
                next_step_top_k = Some((base_top_k + 1).min(max_experts));
            }

            if is_stop(cur_tok) {
                finish_by_stop = true;
            } else {
                generated_ids.push(cur_tok);
                self.sam.insert_token(cur_tok);
                self.prompt_lookup_ring.push_token(cur_tok);
                if let Some(ref mut sampler) = self.gpu_sampler {
                    let _ = sampler.record_token(&mut *self.cortex, cur_tok);
                }
                if has_stream_or_stop {
                    let (hit_u, canc) = check_and_emit(
                        &self.tokenizer,
                        &mut stream_decoder,
                        generated_ids.len(),
                        cur_tok,
                        opts.stop_sequences,
                        &mut emitted_bytes,
                        &mut on_token,
                        &mut stop_truncated_text,
                    );
                    if hit_u {
                        finish_by_stop = true;
                    }
                    if canc {
                        cancelled = true;
                    }
                } else {
                    let _ = stream_decoder.push_token(&self.tokenizer, cur_tok);
                }

                if !finish_by_stop && !cancelled {
                    if greedy_gpu && !has_ext_penalties {
                        let mut decode_iter: usize = 0;
                        let mut draft_buf = [0u32; MAX_BATCH_M - 1];
                        let mut pos_thws = [[0u32; 3]; MAX_BATCH_M];
                        let mut last_committed_m: usize = 0;

                        while generated_ids.len() < gen_limit && self.pos < max_seq {
                            if hooks.poll_cancelled_and_progress() {
                                cancelled = true;
                                break;
                            }
                            if decode_iter == 0 || (decode_iter & 15) == 0 {
                                let _ = self.sync_elastic_vq_cache_vram(4)?;
                            }
                            decode_iter += 1;

                            let remaining = gen_limit - generated_ids.len();
                            let pos_avail = max_seq - self.pos;
                            let max_batch_here = remaining.min(pos_avail).min(MAX_BATCH_M);

                            // GPU PTX fused `lm_head` LoRA unlocks `HC4` `M = 1..4` speculation!
                            let allow_spec_here = self.speculative_enabled;
                            let ema_bucket = self.online_spec_gate.select_bucket();
                            let ema_cap = ema_bucket.as_width().min(max_batch_here);
                            let (_suffix_len, mut raw_drafts) =
                                if allow_spec_here && ema_cap >= 2 {
                                    self.sam.query_draft_into(MAX_BATCH_M - 1, 8, &mut draft_buf)
                                } else {
                                    (0, 0)
                                };
                            if allow_spec_here && ema_cap >= 2 && raw_drafts == 0 {
                                let (pl_cnt, _pl_match) = self
                                    .prompt_lookup_ring
                                    .propose_continuation_with_match_len(
                                        2,
                                        ema_cap.saturating_sub(1),
                                        &mut draft_buf,
                                    );
                                if pl_cnt > 0 {
                                    raw_drafts = pl_cnt;
                                }
                            }
                            let avail_drafts = raw_drafts.min(ema_cap.saturating_sub(1));
                            let round_t0 = Instant::now();
                            let gen_before_round = generated_ids.len();

                            let h_gpu = self.h_gpu_ema;
                            let mut used_mtp = false;
                            let mut mtp_written_count: usize = 0;
                            let old_mtp_pos = self.mtp_pos;
                            let mut mtp_feats_opt: Option<[f64; 5]> = None;

                            let selected_m = if allow_spec_here
                                && next_step_top_k.is_none()
                                && ema_cap >= 2
                                && !self.vram_pressure
                            {
                                if avail_drafts >= 1 {
                                    (avail_drafts + 1).min(ema_cap)
                                } else if self.should_advance_mtp_kv() {
                                    let ple_tot = self.ple_hits + self.ple_misses;
                                    let ple_hit_rate = if ple_tot > 0 {
                                        (self.ple_hits as f64) / (ple_tot as f64)
                                    } else {
                                        0.90
                                    };
                                    let mtp_conf = f64::from(cur_top1_prob).clamp(0.0, 1.0);
                                    let want = (ema_cap - 1).min(max_batch_here - 1);
                                    let got = self.run_mtp_draft_chain(
                                        cur_tok,
                                        last_committed_m,
                                        want,
                                        &mut draft_buf,
                                    )?;
                                    if got >= 1 {
                                        used_mtp = true;
                                        mtp_written_count = got;
                                        mtp_feats_opt = Some([
                                            1.0,
                                            mtp_conf,
                                            mtp_conf,
                                            f64::from(h_gpu),
                                            ple_hit_rate,
                                        ]);
                                        self.turn_mtp_draft_steps += 1;
                                        got + 1
                                    } else {
                                        1
                                    }
                                } else {
                                    1
                                }
                            } else {
                                1
                            };
                            let m_width = selected_m.clamp(1, max_batch_here);

                            let _ = self
                                .cortex
                                .wake_p0_if_needed()
                                .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
                            if !used_mtp && self.should_advance_mtp_kv() {
                                self.advance_mtp_kv_step(cur_tok, last_committed_m)?;
                            }
                            self.gpu
                                .begin_token_hidden(cur_tok, &mut self.hidden_batch[0])
                                .map_err(|e| format!("begin_token_hidden(m=0) failed: {e}"))?;
                            self.ple_batch_tokens[0] = cur_tok;
                            let p0 = self.mrope_next_pos;
                            pos_thws[0] = [p0, p0, p0];
                            for m in 1..m_width {
                                self.gpu
                                    .begin_token_hidden(draft_buf[m - 1], &mut self.hidden_batch[m])
                                    .map_err(|e| format!("begin_token_hidden(m={m}) failed: {e}"))?;
                                self.ple_batch_tokens[m] = draft_buf[m - 1];
                                let pm = p0.saturating_add(m as u32);
                                pos_thws[m] = [pm, pm, pm];
                            }

                            let out = self.forward_current_batch_with_head_mode(
                                m_width,
                                &pos_thws[..m_width],
                                next_step_top_k,
                                FinalHeadMode::GreedyStats,
                            )?;

                            let mut accepted_tau: usize = 1;
                            let mut hit_stop = false;
                            let mut final_next_top_k: Option<usize> = None;

                            for j in 0..m_width {
                                let y_j = out.argmax_ids[j];
                                let top1_j = out.top1_probs[j];
                                let ent_j = out.entropies[j];
                                let disp_j = out.mean_dispersions[j];

                                let high_unc_j = top1_j < 0.15 || ent_j > 0.72 || disp_j > 0.85;
                                let triggers_reflection = high_unc_j
                                    && self.sensory_ring.reflection_turns_used() < MAX_REFLECTION_TURNS
                                    && self.sensory_ring.try_begin_reflection_turn();
                                final_next_top_k = if triggers_reflection {
                                    Some((base_top_k + 1).min(max_experts))
                                } else {
                                    None
                                };

                                cur_top1_prob = top1_j;
                                self.last_routing_dispersion = disp_j;

                                if is_stop(y_j) {
                                    hit_stop = true;
                                    finish_by_stop = true;
                                    accepted_tau = j + 1;
                                    break;
                                }

                                generated_ids.push(y_j);
                                self.sam.insert_token(y_j);
                                cur_tok = y_j;
                                accepted_tau = j + 1;

                                if has_stream_or_stop {
                                    let (hit_u, canc) = check_and_emit(
                                        &self.tokenizer,
                                        &mut stream_decoder,
                                        generated_ids.len(),
                                        y_j,
                                        opts.stop_sequences,
                                        &mut emitted_bytes,
                                        &mut on_token,
                                        &mut stop_truncated_text,
                                    );
                                    if hit_u {
                                        hit_stop = true;
                                        finish_by_stop = true;
                                        break;
                                    }
                                    if canc {
                                        hit_stop = true;
                                        cancelled = true;
                                        break;
                                    }
                                } else {
                                    let _ = stream_decoder.push_token(&self.tokenizer, y_j);
                                }

                                if generated_ids.len() >= gen_limit
                                    || j + 1 >= m_width
                                    || triggers_reflection
                                    || draft_buf[j] != y_j
                                {
                                    break;
                                }
                            }

                            self.gpu
                                .commit_speculative_deltanet_step_on_device(
                                    &mut *self.cortex,
                                    m_width,
                                    accepted_tau,
                                )
                                .map_err(|e| {
                                    format!(
                                        "commit_speculative_deltanet_step_on_device(m={m_width}, tau={accepted_tau}) failed: {e}"
                                    )
                                })?;
                            let committed_ple = self.ple_batch_tokens;
                            self.advance_ple_context(&committed_ple[..accepted_tau]);
                            last_committed_m = accepted_tau.saturating_sub(1);
                            self.commit_final_layer_telemetry(accepted_tau, &out.sleep_hits_per_tok);
                            self.pos += accepted_tau;
                            self.mrope_next_pos =
                                self.mrope_next_pos.saturating_add(accepted_tau as u32);
                            next_step_top_k = final_next_top_k;

                            if used_mtp {
                                let prop_drafts = m_width - 1;
                                let acc_drafts = accepted_tau.saturating_sub(1);
                                let written_end = old_mtp_pos.saturating_add(mtp_written_count);
                                let target_mtp_pos = old_mtp_pos.saturating_add(accepted_tau);
                                if written_end > target_mtp_pos {
                                    if let Some(mtp_gpu) = self.mtp_gpu.as_mut() {
                                        mtp_gpu
                                            .truncate_to_pos(
                                                &mut *self.cortex,
                                                target_mtp_pos,
                                                written_end,
                                            )
                                            .map_err(|e| {
                                                format!(
                                                    "MTP reject truncate_to_pos({target_mtp_pos}, {written_end}) failed: {e}"
                                                )
                                            })?;
                                    }
                                    self.mtp_pos = target_mtp_pos;
                                } else if written_end < target_mtp_pos {
                                    self.mtp_pos = written_end;
                                    let tail_idx = mtp_written_count.saturating_sub(1);
                                    self.advance_mtp_kv_step(draft_buf[tail_idx], tail_idx)?;
                                } else {
                                    self.mtp_pos = target_mtp_pos;
                                }
                                self.turn_mtp_proposed_drafts += prop_drafts as u64;
                                self.turn_mtp_accepted_drafts += acc_drafts as u64;
                                self.turn_spec_proposed_drafts += prop_drafts as u64;
                                self.turn_spec_accepted_drafts += acc_drafts as u64;
                                if m_width == 2 {
                                    self.turn_spec_steps_m2 += 1;
                                } else {
                                    self.turn_spec_steps_m4 += 1;
                                }
                                if let Some(mf) = mtp_feats_opt {
                                    let realized_alpha =
                                        (acc_drafts as f64) / (prop_drafts.max(1) as f64);
                                    self.hybrid_gate.mtp_rls.update(
                                        mf,
                                        realized_alpha,
                                        prop_drafts,
                                        acc_drafts,
                                        false,
                                    );
                                }
                            } else {
                                if self.should_advance_mtp_kv() {
                                    let n_adv = accepted_tau.saturating_sub(1);
                                    if n_adv > 0 {
                                        if self.mtp_batched_kv_prefill_enabled {
                                            let src_ms: [usize; MAX_BATCH_M] = [0, 1, 2, 3];
                                            self.advance_mtp_kv_batch(
                                                &draft_buf[..n_adv],
                                                &src_ms[..n_adv],
                                            )?;
                                        } else {
                                            for m in 0..n_adv {
                                                self.advance_mtp_kv_step(draft_buf[m], m)?;
                                            }
                                        }
                                    }
                                }
                                match m_width {
                                    1 => {
                                        self.turn_spec_steps_m1 += 1;
                                    }
                                    2 => {
                                        self.turn_spec_steps_m2 += 1;
                                        let acc_drafts = accepted_tau.saturating_sub(1);
                                        self.turn_spec_proposed_drafts += 1;
                                        self.turn_spec_accepted_drafts += acc_drafts as u64;
                                    }
                                    _ => {
                                        self.turn_spec_steps_m4 += 1;
                                        let prop_drafts = m_width - 1;
                                        let acc_drafts = accepted_tau.saturating_sub(1);
                                        self.turn_spec_proposed_drafts += prop_drafts as u64;
                                        self.turn_spec_accepted_drafts += acc_drafts as u64;
                                    }
                                }
                            }
                            let obs_bucket = match m_width {
                                1 => SpecWidthBucket::M1,
                                2 => SpecWidthBucket::M2,
                                _ => SpecWidthBucket::M4,
                            };
                            self.online_spec_gate.observe(
                                obs_bucket,
                                accepted_tau,
                                round_t0.elapsed().as_secs_f64() * 1000.0,
                            );
                            if generated_ids.len() > gen_before_round {
                                self.prompt_lookup_ring
                                    .ingest_slice(&generated_ids[gen_before_round..]);
                            }

                            if hit_stop {
                                break;
                            }
                        }
                    } else {
                        // Exact `T > 0` (or extended penalty) Leviathan-Chen speculative sampling
                        // with on-device `GpuParallelSampler` (`4 B` DtoH on `M = 1`).
                        let _ = self.sync_elastic_vq_cache_vram(4)?;
                        let mut decode_iter: usize = 0;
                        let mut draft_buf = [0u32; MAX_BATCH_M - 1];
                        let mut pos_thws = [[0u32; 3]; MAX_BATCH_M];
                        let mut last_committed_m: usize = 0;

                        while generated_ids.len() < gen_limit && self.pos < max_seq {
                            if hooks.poll_cancelled_and_progress() {
                                cancelled = true;
                                break;
                            }
                            if decode_iter > 0 && (decode_iter & 15) == 0 {
                                let _ = self.sync_elastic_vq_cache_vram(4)?;
                            }
                            decode_iter += 1;

                            let remaining = gen_limit - generated_ids.len();
                            let pos_avail = max_seq - self.pos;
                            let max_batch_here = remaining.min(pos_avail).min(MAX_BATCH_M);

                            let allow_spec_here = self.speculative_enabled
                                && !has_ext_penalties
                                && next_step_top_k.is_none()
                                && max_batch_here >= 2;
                            let ema_bucket = self.online_spec_gate.select_bucket();
                            let ema_cap = ema_bucket.as_width().min(max_batch_here);
                            let (_suffix_len, mut raw_drafts) = if allow_spec_here
                                && ema_cap >= 2
                                && sam_peak_prob_allows_draft(
                                    cur_top1_prob,
                                    temperature,
                                    DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
                                )
                            {
                                self.sam.query_draft_into(MAX_BATCH_M - 1, 8, &mut draft_buf)
                            } else {
                                (0, 0)
                            };
                            if allow_spec_here
                                && ema_cap >= 2
                                && raw_drafts == 0
                                && sam_peak_prob_allows_draft(
                                    cur_top1_prob,
                                    temperature,
                                    DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
                                )
                            {
                                let (pl_cnt, _) = self
                                    .prompt_lookup_ring
                                    .propose_continuation_with_match_len(
                                        2,
                                        ema_cap.saturating_sub(1),
                                        &mut draft_buf,
                                    );
                                raw_drafts = pl_cnt;
                            }
                            let avail_drafts = raw_drafts.min(ema_cap.saturating_sub(1));
                            let round_t0 = Instant::now();
                            let gen_before_round = generated_ids.len();

                            let selected_m = if allow_spec_here
                                && ema_cap >= 2
                                && avail_drafts >= 1
                                && !self.vram_pressure
                            {
                                (avail_drafts + 1).min(ema_cap)
                            } else {
                                1
                            };
                            let m_width = selected_m.clamp(1, max_batch_here);

                            if m_width == 1 {
                                if self.should_advance_mtp_kv() {
                                    self.advance_mtp_kv_step(cur_tok, last_committed_m)?;
                                }
                                let p = self.mrope_next_pos;
                                let use_device_only =
                                    can_use_on_device_head && self.gpu_sampler.is_some();
                                let step_head_mode = if use_device_only {
                                    FinalHeadMode::DeviceLogitsOnly
                                } else {
                                    FinalHeadMode::FullLogits
                                };
                                let _ = self.forward_token_with_head_mode(
                                    cur_tok,
                                    [p, p, p],
                                    next_step_top_k,
                                    step_head_mode,
                                )?;
                                last_committed_m = 0;
                                self.turn_spec_steps_m1 += 1;

                                let (next_tok, top1, norm_ent) = if use_device_only {
                                    let _ = self.gpu.mask_invalid_device_logits(&mut *self.cortex);
                                    let (l_buf, l_off) = self.gpu.device_logits_buffer();
                                    let gparams = if let Some(ep) = ext_sampling {
                                        GpuSamplerParams {
                                            temperature: ep.temperature,
                                            top_p: ep.top_p,
                                            min_p: ep.min_p,
                                            presence_penalty: ep.presence_penalty,
                                            frequency_penalty: ep.frequency_penalty,
                                            repetition_penalty: ep.repetition_penalty,
                                            seed: rng_state,
                                            auto_record_sampled: false,
                                        }
                                    } else {
                                        GpuSamplerParams::stochastic(
                                            temperature,
                                            opts.top_p,
                                            0.0,
                                            rng_state,
                                        )
                                    };
                                    rng_state = xorshift64star_step(rng_state);
                                    let gpu_tok = self
                                        .gpu_sampler
                                        .as_mut()
                                        .and_then(|s| {
                                            s.sample_from_device_logits(
                                                &mut *self.cortex,
                                                l_buf,
                                                l_off,
                                                &gparams,
                                                0,
                                            )
                                            .ok()
                                        })
                                        .filter(|&t| {
                                            (t as usize) < vocab_size
                                                && self.valid_vocab_mask[t as usize]
                                        });
                                    if let Some(tok) = gpu_tok {
                                        (tok, 0.65f32, 0.30f32)
                                    } else {
                                        self.download_device_logits_into_host(vocab_size)?;
                                        for idx in 0..vocab_size {
                                            self.masked_logits[idx] = if self.valid_vocab_mask[idx] {
                                                self.logits[idx]
                                            } else {
                                                f32::NEG_INFINITY
                                            };
                                        }
                                        let (t1, ent) = logit_uncertainty_metrics(
                                            &self.masked_logits[..vocab_size],
                                        );
                                        let tok = if has_ext_penalties {
                                            let ep = ext_sampling.unwrap_or_default();
                                            sample_logits_extended_f32(
                                                &self.masked_logits[..vocab_size],
                                                &generated_ids,
                                                &ep,
                                                &mut rng_state,
                                            )
                                        } else {
                                            sample_token_top_p_f32(
                                                &self.masked_logits[..vocab_size],
                                                temperature,
                                                opts.top_p,
                                                &mut rng_state,
                                            )
                                        };
                                        (tok, t1, ent)
                                    }
                                } else {
                                    for idx in 0..vocab_size {
                                        self.masked_logits[idx] = if self.valid_vocab_mask[idx] {
                                            self.logits[idx]
                                        } else {
                                            f32::NEG_INFINITY
                                        };
                                    }
                                    let (t1, ent) = logit_uncertainty_metrics(
                                        &self.masked_logits[..vocab_size],
                                    );
                                    let tok = if has_ext_penalties {
                                        let ep = ext_sampling.unwrap_or_default();
                                        sample_logits_extended_f32(
                                            &self.masked_logits[..vocab_size],
                                            &generated_ids,
                                            &ep,
                                            &mut rng_state,
                                        )
                                    } else {
                                        sample_token_top_p_f32(
                                            &self.masked_logits[..vocab_size],
                                            temperature,
                                            opts.top_p,
                                            &mut rng_state,
                                        )
                                    };
                                    (tok, t1, ent)
                                };
                                cur_top1_prob = top1;

                                let high_unc = top1 < 0.15
                                    || norm_ent > 0.72
                                    || self.last_routing_dispersion > 0.85;
                                next_step_top_k = if high_unc
                                    && self.sensory_ring.reflection_turns_used() < MAX_REFLECTION_TURNS
                                    && self.sensory_ring.try_begin_reflection_turn()
                                {
                                    Some((base_top_k + 1).min(max_experts))
                                } else {
                                    None
                                };

                                self.online_spec_gate.observe(
                                    SpecWidthBucket::M1,
                                    1,
                                    round_t0.elapsed().as_secs_f64() * 1000.0,
                                );
                                if is_stop(next_tok) {
                                    finish_by_stop = true;
                                    break;
                                }
                                generated_ids.push(next_tok);
                                self.sam.insert_token(next_tok);
                                self.prompt_lookup_ring.ingest_slice(&[next_tok]);
                                if let Some(ref mut sampler) = self.gpu_sampler {
                                    let _ = sampler.record_token(&mut *self.cortex, next_tok);
                                }
                                cur_tok = next_tok;

                                if has_stream_or_stop {
                                    let (hit_u, canc) = check_and_emit(
                                        &self.tokenizer,
                                        &mut stream_decoder,
                                        generated_ids.len(),
                                        next_tok,
                                        opts.stop_sequences,
                                        &mut emitted_bytes,
                                        &mut on_token,
                                        &mut stop_truncated_text,
                                    );
                                    if hit_u {
                                        finish_by_stop = true;
                                        break;
                                    }
                                    if canc {
                                        cancelled = true;
                                        break;
                                    }
                                } else {
                                    let _ = stream_decoder.push_token(&self.tokenizer, next_tok);
                                }
                            } else {
                                let _ = self
                                    .cortex
                                    .wake_p0_if_needed()
                                    .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;
                                if self.should_advance_mtp_kv() {
                                    self.advance_mtp_kv_step(cur_tok, last_committed_m)?;
                                }
                                self.gpu
                                    .begin_token_hidden(cur_tok, &mut self.hidden_batch[0])
                                    .map_err(|e| format!("begin_token_hidden(t>0 m=0) failed: {e}"))?;
                                self.ple_batch_tokens[0] = cur_tok;
                                let p0 = self.mrope_next_pos;
                                pos_thws[0] = [p0, p0, p0];
                                for m in 1..m_width {
                                    self.gpu
                                        .begin_token_hidden(draft_buf[m - 1], &mut self.hidden_batch[m])
                                        .map_err(|e| format!("begin_token_hidden(t>0 m={m}) failed: {e}"))?;
                                    self.ple_batch_tokens[m] = draft_buf[m - 1];
                                    let pm = p0.saturating_add(m as u32);
                                    pos_thws[m] = [pm, pm, pm];
                                }

                                let out = self.forward_current_batch_with_head_mode(
                                    m_width,
                                    &pos_thws[..m_width],
                                    None,
                                    FinalHeadMode::BatchLogits,
                                )?;

                                let mut target_probs: Vec<Vec<f64>> = Vec::with_capacity(m_width);
                                let mut top1_per_pos = [0.0f32; MAX_BATCH_M];
                                let mut ent_per_pos = [0.0f32; MAX_BATCH_M];
                                for m in 0..m_width {
                                    let row = &self.batch_logits[m * vocab_size..(m + 1) * vocab_size];
                                    for idx in 0..vocab_size {
                                        self.masked_logits[idx] = if self.valid_vocab_mask[idx] {
                                            row[idx]
                                        } else {
                                            f32::NEG_INFINITY
                                        };
                                    }
                                    let (t1, ent) =
                                        logit_uncertainty_metrics(&self.masked_logits[..vocab_size]);
                                    top1_per_pos[m] = t1;
                                    ent_per_pos[m] = ent;
                                    target_probs.push(softmax_probs_top_p_f64(
                                        &self.masked_logits[..vocab_size],
                                        temperature,
                                        opts.top_p,
                                    ));
                                }
                                let prob_slices: Vec<&[f64]> =
                                    target_probs.iter().map(Vec::as_slice).collect();
                                let spec_out = speculative_verify_sam_point_mass_exact(
                                    &draft_buf[..m_width - 1],
                                    &prob_slices[..m_width],
                                    temperature,
                                    &mut rng_state,
                                )
                                .map_err(|e| {
                                    format!("speculative_verify_sam_point_mass_exact failed: {e}")
                                })?;

                                let mut accepted_tau: usize = 0;
                                let mut hit_stop = false;
                                let mut final_next_top_k: Option<usize> = None;
                                for (j, &y_j) in spec_out.emitted_tokens.iter().enumerate() {
                                    let top1_j = top1_per_pos[j];
                                    let ent_j = ent_per_pos[j];
                                    let disp_j = out.mean_dispersions[j];
                                    cur_top1_prob = top1_j;
                                    self.last_routing_dispersion = disp_j;
                                    let high_unc_j = top1_j < 0.15 || ent_j > 0.72 || disp_j > 0.85;
                                    let triggers_reflection = high_unc_j
                                        && self.sensory_ring.reflection_turns_used() < MAX_REFLECTION_TURNS
                                        && self.sensory_ring.try_begin_reflection_turn();
                                    final_next_top_k = if triggers_reflection {
                                        Some((base_top_k + 1).min(max_experts))
                                    } else {
                                        None
                                    };

                                    accepted_tau = j + 1;
                                    if is_stop(y_j) {
                                        hit_stop = true;
                                        finish_by_stop = true;
                                        break;
                                    }
                                    generated_ids.push(y_j);
                                    self.sam.insert_token(y_j);
                                    cur_tok = y_j;
                                    if has_stream_or_stop {
                                        let (hit_u, canc) = check_and_emit(
                                            &self.tokenizer,
                                            &mut stream_decoder,
                                            generated_ids.len(),
                                            y_j,
                                            opts.stop_sequences,
                                            &mut emitted_bytes,
                                            &mut on_token,
                                            &mut stop_truncated_text,
                                        );
                                        if hit_u {
                                            hit_stop = true;
                                            finish_by_stop = true;
                                            break;
                                        }
                                        if canc {
                                            hit_stop = true;
                                            cancelled = true;
                                            break;
                                        }
                                    } else {
                                        let _ = stream_decoder.push_token(&self.tokenizer, y_j);
                                    }
                                    if generated_ids.len() >= gen_limit || triggers_reflection {
                                        break;
                                    }
                                }
                                let accepted_tau = accepted_tau.max(1);
                                self.gpu
                                    .commit_speculative_deltanet_step_on_device(
                                        &mut *self.cortex,
                                        m_width,
                                        accepted_tau,
                                    )
                                    .map_err(|e| {
                                        format!(
                                            "commit_speculative_deltanet_step_on_device(t>0 m={m_width}, tau={accepted_tau}) failed: {e}"
                                        )
                                    })?;
                                let committed_ple = self.ple_batch_tokens;
                                self.advance_ple_context(&committed_ple[..accepted_tau]);
                                last_committed_m = accepted_tau.saturating_sub(1);
                                self.commit_final_layer_telemetry(accepted_tau, &out.sleep_hits_per_tok);
                                self.pos += accepted_tau;
                                self.mrope_next_pos =
                                    self.mrope_next_pos.saturating_add(accepted_tau as u32);
                                next_step_top_k = final_next_top_k;

                                if self.should_advance_mtp_kv() {
                                    let n_adv = accepted_tau.saturating_sub(1);
                                    if n_adv > 0 {
                                        if self.mtp_batched_kv_prefill_enabled {
                                            let src_ms: [usize; MAX_BATCH_M] = [0, 1, 2, 3];
                                            self.advance_mtp_kv_batch(
                                                &draft_buf[..n_adv],
                                                &src_ms[..n_adv],
                                            )?;
                                        } else {
                                            for m in 0..n_adv {
                                                self.advance_mtp_kv_step(draft_buf[m], m)?;
                                            }
                                        }
                                    }
                                }
                                let prop_drafts = m_width - 1;
                                let acc_drafts = accepted_tau.saturating_sub(1);
                                self.turn_spec_proposed_drafts += prop_drafts as u64;
                                self.turn_spec_accepted_drafts += acc_drafts as u64;
                                if m_width == 2 {
                                    self.turn_spec_steps_m2 += 1;
                                } else {
                                    self.turn_spec_steps_m4 += 1;
                                }
                                let obs_bucket = if m_width == 2 {
                                    SpecWidthBucket::M2
                                } else {
                                    SpecWidthBucket::M4
                                };
                                self.online_spec_gate.observe(
                                    obs_bucket,
                                    accepted_tau,
                                    round_t0.elapsed().as_secs_f64() * 1000.0,
                                );
                                if generated_ids.len() > gen_before_round {
                                    let newly_gen = &generated_ids[gen_before_round..];
                                    self.prompt_lookup_ring.ingest_slice(newly_gen);
                                    if let Some(ref mut sampler) = self.gpu_sampler {
                                        for &tok in newly_gen {
                                            let _ = sampler.record_token(&mut *self.cortex, tok);
                                        }
                                    }
                                }
                                if hit_stop {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

        if !generated_ids.is_empty() {
            self.session_shortlist_ring
                .observe_tokens(&generated_ids, vocab_size);
        }

        if num_layers > 0 && !generated_ids.is_empty() {
            let decode_per_layer_ms =
                (decode_ms / (generated_ids.len() as f64) / (num_layers as f64)).max(0.05);
            self.lookahead_policy
                .observe_timings(0.7654, decode_per_layer_ms);
        }
        let adaptive_lead_layers = self.lookahead_policy.lead_distance();

        let full_decoded = stream_decoder.finish();
        let response_text = if let Some(trunc) = stop_truncated_text {
            trunc
        } else {
            if !cancelled && full_decoded.len() > emitted_bytes {
                if let Some(f) = on_token.as_mut() {
                    let tail = safe_utf8_slice(&full_decoded, emitted_bytes, full_decoded.len());
                    if !tail.is_empty() {
                        let last_tok = generated_ids.last().copied().unwrap_or(0);
                        let _ = f(last_tok, tail, total_prefill_tokens, generated_ids.len());
                    }
                }
            }
            full_decoded
        };
        let raw_with_specials = self
            .tokenizer
            .decode_with_specials(&generated_ids, false)
            .map_err(|e| format!("failed to decode raw response text: {e}"))?;

        let (validated_tool_calls, blocked_tool_calls) =
            validate_tool_calls_in_text(&raw_with_specials, tainted);

        // Stage compact episode summary into 2 MiB RAM CoalescingWriteStagingRing (0 eager disk I/O),
        // skipping tainted turns so untrusted external content never persists to sleep bank.
        let mut episode_summary = [0u8; 32];
        episode_summary[0..4].copy_from_slice(&(total_prefill_tokens as u32).to_le_bytes());
        episode_summary[4..8].copy_from_slice(&(generated_ids.len() as u32).to_le_bytes());
        episode_summary[8..12].copy_from_slice(&(self.pos as u32).to_le_bytes());
        episode_summary[12..16].copy_from_slice(&generated_ids.first().copied().unwrap_or(0).to_le_bytes());
        episode_summary[16..20].copy_from_slice(&(self.turn_hot_expert_evals as u32).to_le_bytes());
        episode_summary[20..24].copy_from_slice(&(self.turn_cold_expert_evals as u32).to_le_bytes());
        episode_summary[24] = self.sensory_ring.reflection_turns_used();
        episode_summary[25] = u8::from(tainted);
        self.turn_counter = self.turn_counter.wrapping_add(1);
        if !tainted && !cancelled {
            let _ = self.staging_ring.stage_persisted_micro_expert(
                (num_layers as u32).saturating_sub(1),
                num_layers as u32,
                self.turn_counter,
                &episode_summary,
            );
        }

        let cold_simd_backend = self.last_cold_simd_backend.unwrap_or(cold_simd_backend_now);

        let total_expert_evals = self.turn_hot_expert_evals + self.turn_cold_expert_evals;
        let gpu_hit_pct = if total_expert_evals > 0 {
            (self.turn_hot_expert_evals as f64) * 100.0 / (total_expert_evals as f64)
        } else {
            100.0
        };
        let executed_prefill = total_prefill_tokens.saturating_sub(prefix_cache_hit_tokens).max(1);
        let prefill_tok_s = if prefill_ms > 0.0 {
            (executed_prefill as f64) * 1000.0 / prefill_ms
        } else {
            0.0
        };
        let decode_tok_s = if decode_ms > 0.0 {
            (generated_ids.len() as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        let caps = self.cortex.device_caps();
        let est_bytes = (self.gpu.kv_cache_allocated_bytes() as u64)
            .saturating_mul(generated_ids.len().max(1) as u64)
            .min(u64::MAX / 4);
        let est_flops = (self.gpu.header().hidden_dim as u64)
            .saturating_mul(num_layers as u64)
            .saturating_mul(generated_ids.len().max(1) as u64)
            .saturating_mul(4);
        let sol_rep = compute_sol_pct(
            est_bytes,
            est_flops,
            decode_ms / 1000.0,
            caps.estimated_vram_bw_gbs.max(1.0) as f64,
            20.0,
        );
        self.last_kv_free_pct = if max_seq > 0 {
            ((max_seq.saturating_sub(self.pos) as f32) * 100.0 / (max_seq as f32)).clamp(0.0, 100.0)
        } else {
            0.0
        };
        self.last_turn_timings = TurnTimingsReport {
            ttft_ms,
            prefill_tok_s,
            decode_tok_s,
            spec_proposed: self.turn_spec_proposed_drafts.min(u32::MAX as u64) as u32,
            spec_accepted: self.turn_spec_accepted_drafts.min(u32::MAX as u64) as u32,
            gpu_hit_pct,
            sol_pct: sol_rep.effective_sol_pct,
            cached_prompt_tokens: prefix_cache_hit_tokens.min(u32::MAX as usize) as u32,
            reasoning_tokens: 0,
        };

        Ok(InferenceTurnReport {
            backend_kind: self.cortex.backend_kind(),
            cold_simd_backend,
            prompt_tokens: text_prompt_tokens,
            generated_tokens: generated_ids.len(),
            generated_ids,
            response_text,
            validated_tool_calls,
            blocked_tool_calls,
            reflection_turns: self.sensory_ring.reflection_turns_used(),
            adaptive_lead_layers,
            prefill_ms,
            decode_ms,
            hot_expert_evals: self.turn_hot_expert_evals,
            cold_expert_evals: self.turn_cold_expert_evals,
            vision_tokens_injected,
            first_token_logits,
            vq_cache_active_chunks: self.gpu.vq_cache_active_chunks(),
            vq_cache_global_capacity: self.gpu.vq_cache_global_capacity(),
            vram_free_mib: self.last_vram_free_mib,
            vram_floor_mib: self.last_vram_floor_mib,
            vram_shrink_chunks: self.turn_vram_shrink_chunks,
            vram_grow_chunks: self.turn_vram_grow_chunks,
            spec_steps_m1: self.turn_spec_steps_m1,
            spec_steps_m2: self.turn_spec_steps_m2,
            spec_steps_m4: self.turn_spec_steps_m4,
            spec_proposed_drafts: self.turn_spec_proposed_drafts,
            spec_accepted_drafts: self.turn_spec_accepted_drafts,
            prefix_cache_hit_tokens,
            finish_by_stop,
            cancelled,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn inject_visual_grid(
        &mut self,
        vis_out: &saebyeok_core::VisionEncodedOutput,
        image_pad_id: u32,
        h_dim: usize,
        prefill_step: &mut usize,
        total_prefill_tokens: usize,
        final_head_mode: FinalHeadMode,
        hooks: &TurnExecutionHooks<'_>,
    ) -> Result<(usize, Option<BatchForwardOutcome>, bool), String> {
        let total_patches = vis_out.merged_h.saturating_mul(vis_out.merged_w);
        if total_patches == 0 {
            return Ok((0, None, false));
        }
        if vis_out.visual_embeds.len() < total_patches.saturating_mul(h_dim) {
            return Err(format!(
                "inject_visual_grid visual_embeds len {} < {} * {h_dim}",
                vis_out.visual_embeds.len(),
                total_patches
            ));
        }
        let start_pos = self.mrope_next_pos;
        let vocab_size = self.gpu.header().vocab_size as usize;
        let safe_image_pad_id = if (image_pad_id as usize) < vocab_size {
            image_pad_id
        } else if self.ple_eos_id != 0 {
            0
        } else {
            1u32.min(vocab_size.saturating_sub(1) as u32)
        };

        let mut idx = 0usize;
        let mut last_batch_len = 0usize;
        let mut final_out: Option<BatchForwardOutcome> = None;
        while idx < total_patches {
            if hooks.poll_cancelled_and_progress() {
                return Ok((last_batch_len, final_out, true));
            }
            let remaining_in_grid = total_patches - idx;
            let remaining_total = total_prefill_tokens.saturating_sub(*prefill_step);
            let (batch_len, head_mode, is_final_patch) = if remaining_total <= 1 {
                (1usize, final_head_mode, true)
            } else {
                let b = remaining_in_grid
                    .min(remaining_total - 1)
                    .min(MAX_BATCH_M);
                (b, FinalHeadMode::SkipLmHead, false)
            };
            if self.pos + batch_len > self.gpu.max_seq_len() {
                return Err(format!(
                    "sequence position {} + {batch_len} exceeds max_seq_len {}",
                    self.pos,
                    self.gpu.max_seq_len()
                ));
            }
            let _ = self
                .cortex
                .wake_p0_if_needed()
                .map_err(|e| format!("wake_p0_if_needed failed: {e}"))?;

            let mut pos_thws = [[0u32; 3]; MAX_BATCH_M];
            let ple_slice = [safe_image_pad_id; MAX_BATCH_M];
            for m in 0..batch_len {
                let p_idx = idx + m;
                let mh = p_idx / vis_out.merged_w;
                let mw = p_idx % vis_out.merged_w;
                let emb = &vis_out.visual_embeds[p_idx * h_dim..(p_idx + 1) * h_dim];
                self.hidden_batch[m][..h_dim].copy_from_slice(emb);
                self.ple_batch_tokens[m] = safe_image_pad_id;
                pos_thws[m] = [start_pos, start_pos + (mh as u32), start_pos + (mw as u32)];
            }
            let out = self.forward_current_batch_with_head_mode(
                batch_len,
                &pos_thws[..batch_len],
                None,
                head_mode,
            )?;
            if is_final_patch {
                final_out = Some(out);
            }
            if batch_len > 1 {
                self.gpu
                    .commit_speculative_deltanet_step_on_device(
                        &mut *self.cortex,
                        batch_len,
                        batch_len,
                    )
                    .map_err(|e| {
                        format!(
                            "commit_speculative_deltanet_step_on_device(visual m={batch_len}) failed: {e}"
                        )
                    })?;
            }
            if self.should_advance_mtp_kv() {
                let avail_next = total_patches.saturating_sub(idx + 1).min(batch_len);
                if avail_next > 0 {
                    if self.mtp_batched_kv_prefill_enabled {
                        let next_toks = [safe_image_pad_id; MAX_BATCH_M];
                        let src_ms: [usize; MAX_BATCH_M] = [0, 1, 2, 3];
                        self.advance_mtp_kv_batch(&next_toks[..avail_next], &src_ms[..avail_next])?;
                    } else {
                        for m in 0..avail_next {
                            self.advance_mtp_kv_step(safe_image_pad_id, m)?;
                        }
                    }
                }
            }
            self.advance_ple_context(&ple_slice[..batch_len]);
            self.commit_final_layer_telemetry(batch_len, &out.sleep_hits_per_tok);
            self.last_routing_dispersion = out.mean_dispersions[batch_len - 1];
            self.pos += batch_len;
            *prefill_step += batch_len;
            idx += batch_len;
            last_batch_len = batch_len;
        }
        let stride = (vis_out.grid_t.max(vis_out.merged_h).max(vis_out.merged_w).max(1)) as u32;
        self.mrope_next_pos = start_pos.saturating_add(stride);
        Ok((last_batch_len, final_out, false))
    }
}

/// Encode `packet` into the `<= 4096 B` CRC32C-guarded wire format, claim a free slot in `ring`,
/// and submit it (`Claimed -> Submitted`).
pub fn submit_prompt_over_ipc_ring(
    ring: &mut IpcRing,
    packet: &IpcPromptPacket,
    client_id: u32,
    client_pid: u32,
    pid_start_ticks: u64,
    now_mono_ns: u64,
) -> Result<SlotTicket, String> {
    let mut wire = [0u8; IPC_PACKET_MAX_BYTES];
    let len = packet
        .encode_into(&mut wire)
        .map_err(|e| format!("IpcPromptPacket encode failed: {e}"))?;
    let ticket = ring
        .claim_slot(client_id, client_pid, pid_start_ticks, now_mono_ns)
        .map_err(|e| format!("IpcRing claim_slot failed: {e}"))?;
    ring.submit_payload(ticket, &wire[..len])
        .map_err(|e| format!("IpcRing submit_payload failed: {e}"))?;
    Ok(ticket)
}

/// Consume a `Submitted` [`IpcPromptPacket`] slot from `ring`, execute
/// [`HeterogeneousInferenceEngine::run_prompt_turn`], and round-trip the [`IpcResponsePacket`]
/// back across `ring` with CRC32C verification.
pub fn serve_ipc_ring_turn(
    engine: &mut HeterogeneousInferenceEngine,
    ring: &mut IpcRing,
    prompt_slot_idx: usize,
    system: Option<&str>,
    now_mono_ns: u64,
) -> Result<(IpcResponsePacket, InferenceTurnReport), String> {
    let consumed = ring
        .consume_submitted(prompt_slot_idx)
        .map_err(|e| format!("IpcRing consume_submitted(prompt) failed: {e}"))?;
    let prompt_pkt = IpcPromptPacket::decode_from(&consumed.payload)
        .map_err(|e| format!("IpcPromptPacket decode failed: {e}"))?;

    let temperature = f32::from(prompt_pkt.temperature_milli) / 1000.0;
    let report = engine.run_prompt_turn(
        system,
        &prompt_pkt.prompt_utf8,
        usize::from(prompt_pkt.max_new_tokens),
        temperature,
        prompt_pkt.tainted,
    )?;

    let tool_call_cmd = report.validated_tool_calls.first().cloned();
    let max_text_bytes = IPC_PACKET_MAX_BYTES
        .saturating_sub(32)
        .saturating_sub(tool_call_cmd.as_ref().map_or(0, String::len));
    let text_utf8 = truncate_utf8_bytes(&report.response_text, max_text_bytes);

    let resp_pkt = IpcResponsePacket {
        request_id: prompt_pkt.request_id,
        tokens_generated: u16::try_from(report.generated_tokens).unwrap_or(u16::MAX),
        reflection_turns: report.reflection_turns,
        tainted: prompt_pkt.tainted,
        text_utf8,
        tool_call_cmd,
    };

    let mut resp_wire = [0u8; IPC_PACKET_MAX_BYTES];
    let resp_len = resp_pkt
        .encode_into(&mut resp_wire)
        .map_err(|e| format!("IpcResponsePacket encode failed: {e}"))?;
    let resp_ticket = ring
        .claim_slot(
            consumed.client_id,
            consumed.client_pid,
            consumed.pid_start_ticks,
            now_mono_ns,
        )
        .map_err(|e| format!("IpcRing claim_slot(response) failed: {e}"))?;
    ring.submit_payload(resp_ticket, &resp_wire[..resp_len])
        .map_err(|e| format!("IpcRing submit_payload(response) failed: {e}"))?;
    let resp_consumed = ring
        .consume_submitted(resp_ticket.slot_idx)
        .map_err(|e| format!("IpcRing consume_submitted(response) failed: {e}"))?;
    let decoded_resp = IpcResponsePacket::decode_from(&resp_consumed.payload)
        .map_err(|e| format!("IpcResponsePacket decode failed: {e}"))?;

    Ok((decoded_resp, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use saebyeok_core::moe_top_k_weights_f32;

    #[test]
    fn zero_alloc_top_k_matches_reference_exact() {
        let logits = [0.25f32, -1.5, 0.9, 0.9, 0.1, f32::NAN, 0.4, -0.3];
        let expected = moe_top_k_weights_f32(&logits, 3);
        let mut scratch = Vec::with_capacity(logits.len());
        compute_moe_top_k_into(&logits, 3, &mut scratch);
        assert_eq!(scratch, expected);
    }

    #[test]
    fn tool_call_validation_blocks_shell_and_allows_closed_safe_spec() {
        let malicious = "요청 처리 <|tool_call|>bash -c id</tool_call> 완료";
        let (ok1, blk1) = validate_tool_calls_in_text(malicious, false);
        assert!(ok1.is_empty());
        assert_eq!(blk1, vec!["bash -c id"]);

        // Qwen3.6 native XML `<tool_call>...</tool_call>` shell attack must ALSO be blocked!
        let xml_malicious = "실행 <tool_call>bash -c id</tool_call> 종료";
        let (ok_xml, blk_xml) = validate_tool_calls_in_text(xml_malicious, false);
        assert!(ok_xml.is_empty());
        assert_eq!(blk_xml, vec!["bash -c id"]);

        let mixed = "<|tool_call|>uname</tool_call> <tool_call>git status .</tool_call> <|tool_call|>rm -rf /</|tool_call|>";
        let (ok2, blk2) = validate_tool_calls_in_text(mixed, true);
        assert_eq!(ok2, vec!["uname", "git status ."]);
        assert_eq!(blk2, vec!["rm -rf /"]);

        let unclosed_only = "응답 <|tool_call|>uname";
        let (ok3, blk3) = validate_tool_calls_in_text(unclosed_only, false);
        assert!(ok3.is_empty());
        assert_eq!(blk3, vec!["unclosed tool_call tag rejected"]);

        let unclosed_xml = "응답 <tool_call>uname";
        let (ok3_xml, blk3_xml) = validate_tool_calls_in_text(unclosed_xml, false);
        assert!(ok3_xml.is_empty());
        assert_eq!(blk3_xml, vec!["unclosed tool_call tag rejected"]);

        let trailing_unclosed = "<|tool_call|>uname</tool_call> <tool_call>git status .";
        let (ok4, blk4) = validate_tool_calls_in_text(trailing_unclosed, false);
        assert_eq!(ok4, vec!["uname"]);
        assert_eq!(blk4, vec!["unclosed tool_call tag rejected"]);
    }

    #[test]
    fn multimodal_chatml_injects_vision_tokens_before_user_prompt_and_assistant() {
        let tok_json = r#"{
            "added_tokens": [
                {"id": 100, "content": "<|im_start|>", "special": true},
                {"id": 101, "content": "<|im_end|>", "special": true},
                {"id": 102, "content": "<|vision_start|>", "special": true},
                {"id": 103, "content": "<|vision_end|>", "special": true},
                {"id": 104, "content": "<|image_pad|>", "special": true},
                {"id": 105, "content": "<think>", "special": true},
                {"id": 106, "content": "</think>", "special": true}
            ],
            "model": {
                "vocab": {
                    "u": 0, "s": 1, "e": 2, "r": 3, "a": 4, "i": 5, "t": 6, "n": 7,
                    "D": 8, "o": 9, "g": 10, "C": 11, "y": 12, "m": 13, "Ċ": 14, "Ġ": 15,
                    "<|im_start|>": 100,
                    "<|im_end|>": 101,
                    "<|vision_start|>": 102,
                    "<|vision_end|>": 103,
                    "<|image_pad|>": 104,
                    "<think>": 105,
                    "</think>": 106
                },
                "merges": []
            }
        }"#;
        let tokenizer = TokenizerCodec::from_tokenizer_json(tok_json).expect("parse tiny tokenizer");

        // Case 1: Implicit image injection (no `<|image_pad|>` in user prompt)
        let (prefix, suffix) =
            plan_multimodal_chatml_tokens(&tokenizer, None, "Dog", 102, 103, 104, 128);
        let decoded_prefix = tokenizer.decode_with_specials(&prefix, false).unwrap();
        let decoded_suffix = tokenizer.decode_with_specials(&suffix, false).unwrap();
        assert_eq!(decoded_prefix, "<|im_start|>user\n<|vision_start|>");
        assert_eq!(
            decoded_suffix,
            "<|vision_end|>Dog<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        // Visual grid lies between `prefix` and `suffix`: strictly before user prompt & assistant!
        assert!(!decoded_prefix.contains("<|im_start|>assistant"));
        assert!(decoded_suffix.starts_with("<|vision_end|>Dog"));
        assert!(decoded_suffix.contains("<|im_start|>assistant\n"));

        // Case 2: Explicit `<|image_pad|>` in user prompt
        let (prefix2, suffix2) = plan_multimodal_chatml_tokens(
            &tokenizer,
            Some("sys"),
            "Cat <|vision_start|><|image_pad|><|vision_end|> Dog",
            102,
            103,
            104,
            128,
        );
        let dp2 = tokenizer.decode_with_specials(&prefix2, false).unwrap();
        let ds2 = tokenizer.decode_with_specials(&suffix2, false).unwrap();
        assert_eq!(
            dp2,
            "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nCat <|vision_start|>"
        );
        assert_eq!(
            ds2,
            "<|vision_end|> Dog<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    fn build_full_byte_bpe_test_tokenizer() -> TokenizerCodec {
        let b2u = saebyeok_core::tokenizer::build_byte_to_unicode();
        let mut vocab_entries = Vec::with_capacity(270);
        for (b, ch) in b2u.iter().enumerate() {
            let mut u8_buf = [0u8; 4];
            let s = ch.encode_utf8(&mut u8_buf);
            vocab_entries.push(format!("{}: {}", saebyeok_core::json_escape_str(s), b));
        }
        // Add multi-byte merged Korean/ASCII tokens alongside raw byte tokens so tests exercise
        // both merged tokens and mid-codepoint byte-split tokens (including mixed ASCII + lead byte).
        let encode_bpe_literal = |bytes: &[u8]| -> String {
            let mut out = String::new();
            for &b in bytes {
                out.push(b2u[usize::from(b)]);
            }
            out
        };
        let hello_plus_han_lead = encode_bpe_literal(&[b'h', b'e', b'l', b'l', b'o', 0xED]);
        let kr_syllable = encode_bpe_literal("새벽".as_bytes());
        vocab_entries.push(format!(
            "{}: 300",
            saebyeok_core::json_escape_str(&hello_plus_han_lead)
        ));
        vocab_entries.push(format!(
            "{}: 301",
            saebyeok_core::json_escape_str(&kr_syllable)
        ));
        vocab_entries.push("\"<|im_start|>\": 1000".to_owned());
        vocab_entries.push("\"<|im_end|>\": 1001".to_owned());
        vocab_entries.push("\"<think>\": 1002".to_owned());
        vocab_entries.push("\"</think>\": 1003".to_owned());

        let json = format!(
            r#"{{
                "added_tokens": [
                    {{"id": 1000, "content": "<|im_start|>", "special": true}},
                    {{"id": 1001, "content": "<|im_end|>", "special": true}},
                    {{"id": 1002, "content": "<think>", "special": true}},
                    {{"id": 1003, "content": "</think>", "special": true}}
                ],
                "model": {{
                    "vocab": {{ {} }},
                    "merges": []
                }}
            }}"#,
            vocab_entries.join(", ")
        );
        TokenizerCodec::from_tokenizer_json(&json).expect("valid byte-level BPE test tokenizer")
    }

    fn reference_full_redecode_turn(
        tokenizer: &TokenizerCodec,
        all_ids: &[u32],
        stop_sequences: &[String],
        cancel_after_chunks: Option<usize>,
    ) -> (String, bool) {
        let mut gen_ids = Vec::with_capacity(all_ids.len());
        let mut emitted = 0usize;
        let mut finish_by_stop = false;
        let mut cancelled = false;
        let mut stop_truncated: Option<String> = None;
        let mut chunk_count = 0usize;
        let has_stream_or_stop = cancel_after_chunks.is_some() || !stop_sequences.is_empty();

        for &tok in all_ids {
            gen_ids.push(tok);
            if has_stream_or_stop {
                let cur_text = tokenizer.decode_with_specials(&gen_ids, true).unwrap();
                match check_stop_sequences(&cur_text, stop_sequences) {
                    StopMatchOutcome::Continue { safe_emit_len } => {
                        if safe_emit_len > emitted {
                            chunk_count += 1;
                            emitted = safe_emit_len;
                            if cancel_after_chunks.is_some_and(|lim| chunk_count >= lim) {
                                cancelled = true;
                                break;
                            }
                        }
                    }
                    StopMatchOutcome::Matched { prefix_len, .. } => {
                        stop_truncated = Some(cur_text[..prefix_len].to_owned());
                        finish_by_stop = true;
                        break;
                    }
                }
            }
        }
        let full = tokenizer.decode_with_specials(&gen_ids, true).unwrap();
        let resp = stop_truncated.unwrap_or(full);
        let _ = cancelled;
        (resp, finish_by_stop)
    }

    #[test]
    fn incremental_decoder_matches_full_redecode_across_korean_utf8_splits_and_stop_sequences() {
        let tokenizer = build_full_byte_bpe_test_tokenizer();

        let cases: &[(&str, &[&str])] = &[
            (
                "안녕하세요 새벽 추론 엔진입니다! 🦀 Rust zero-unsafe 100% 검증.",
                &[],
            ),
            (
                "테스트가 진행 중입니다.\n간단종료 이후 텍스트는 잘려야 합니다.",
                &["간단종료", "\nEND"],
            ),
            (
                "출력안내 후 알림끝 태그에서 정확히 중단!",
                &["알림끝"],
            ),
            (
                "부분 접두사 홀드백 뒤 매칭 안 되고 종료\nEN",
                &["\nEND", "종료태그"],
            ),
            (
                "이모지 경계 🦀🔥 뒤에서 즉시 STOP🦀종료 매칭",
                &["STOP🦀종료"],
            ),
        ];

        for &(sample_text, raw_stops) in cases {
            let stops: Vec<String> = raw_stops.iter().map(|s| (*s).to_owned()).collect();
            // Byte-level encoding (1 byte per token -> every Korean syllable split across 3 tokens,
            // every 4-byte emoji split across 4 tokens) plus interleaved special tokens!
            let mut byte_split_ids: Vec<u32> = Vec::new();
            for (i, &b) in sample_text.as_bytes().iter().enumerate() {
                // Inject special token only on valid UTF-8 char boundaries to test skip_special
                if i == 0 {
                    byte_split_ids.push(1002); // `<think>` special
                }
                byte_split_ids.push(u32::from(b));
            }

            let (ref_text, ref_stopped) =
                reference_full_redecode_turn(&tokenizer, &byte_split_ids, &stops, None);

            // Run incremental decoder with streaming callback verifying:
            // 1) zero U+FFFD corruption across 3-byte Korean / 4-byte emoji splits,
            // 2) concatenated streaming deltas == final response_text == reference full redecode,
            // 3) identical finish_by_stop decision.
            let mut streamed = String::new();
            let mut inc = IncrementalStopStreamDecoder::with_token_capacity(byte_split_ids.len());
            let mut gen_ids = Vec::with_capacity(byte_split_ids.len());
            let mut inc_stopped = false;
            for &tok in &byte_split_ids {
                gen_ids.push(tok);
                let mut cb_fn = |_tok: u32, delta: &str, _p: usize, _c: usize| -> bool {
                    assert!(
                        !delta.contains('\u{FFFD}'),
                        "mid-codepoint UTF-8 split leaked replacement char in delta: {delta:?}"
                    );
                    streamed.push_str(delta);
                    true
                };
                let mut cb_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> =
                    Some(&mut cb_fn);
                let (hit_stop, canc) =
                    inc.step_check_and_emit(&tokenizer, &gen_ids, tok, 8, &stops, &mut cb_opt);
                assert!(!canc);
                if hit_stop {
                    inc_stopped = true;
                    break;
                }
            }
            let mut fin_cb = |_tok: u32, delta: &str, _p: usize, _c: usize| -> bool {
                streamed.push_str(delta);
                true
            };
            let mut fin_cb_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> =
                Some(&mut fin_cb);
            let final_text = inc
                .finalize(
                    &tokenizer,
                    &gen_ids,
                    8,
                    &stops,
                    false,
                    &mut inc_stopped,
                    &mut fin_cb_opt,
                )
                .expect("incremental finalize ok");

            assert_eq!(inc_stopped, ref_stopped, "stop mismatch on case {sample_text:?}");
            assert_eq!(final_text, ref_text, "text mismatch on case {sample_text:?}");
            assert_eq!(
                streamed, final_text,
                "concatenated stream chunks must equal final response_text on {sample_text:?}"
            );
        }

        // Mixed token test: single token `"hello" + [0xED]` (ASCII + incomplete Korean lead byte)
        // followed by `[0x95, 0x9C]` completing `"hello한"` with cross-boundary stop `"lo한"`.
        let mixed_ids = [300u32, 0x95, 0x9C, u32::from(b'!')];
        let cross_stops = vec!["lo한".to_owned()];
        let mut mixed_stream = String::new();
        let mut inc_mixed = IncrementalStopStreamDecoder::with_token_capacity(8);
        let mut acc_ids = Vec::new();
        let mut mixed_stopped = false;
        for &tok in &mixed_ids {
            acc_ids.push(tok);
            let mut cb_fn = |_t: u32, delta: &str, _p: usize, _c: usize| -> bool {
                mixed_stream.push_str(delta);
                true
            };
            let mut cb_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> =
                Some(&mut cb_fn);
            let (hit, _) = inc_mixed.step_check_and_emit(
                &tokenizer,
                &acc_ids,
                tok,
                4,
                &cross_stops,
                &mut cb_opt,
            );
            if hit {
                mixed_stopped = true;
                break;
            }
        }
        let mut noop_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> = None;
        let mixed_final = inc_mixed
            .finalize(
                &tokenizer,
                &acc_ids,
                4,
                &cross_stops,
                false,
                &mut mixed_stopped,
                &mut noop_opt,
            )
            .expect("mixed finalize");
        assert!(mixed_stopped);
        assert_eq!(mixed_final, "hel");
        assert_eq!(mixed_stream, "hel");

        // Pathological invalid UTF-8 stream (`> 4` consecutive invalid 0xFF bytes) must still
        // advance `committed_token_len` in O(1) bounded tail window and match `decode_with_specials`.
        let invalid_ids = vec![0xFFu32; 12];
        let mut inc_inv = IncrementalStopStreamDecoder::with_token_capacity(12);
        let mut inv_acc = Vec::new();
        for &tok in &invalid_ids {
            inv_acc.push(tok);
            let mut none_cb: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> = None;
            let _ = inc_inv.step_check_and_emit(&tokenizer, &inv_acc, tok, 1, &[], &mut none_cb);
            assert!(
                inv_acc.len().saturating_sub(inc_inv.committed_token_len) <= 4,
                "uncommitted tail must stay bounded <= 4 tokens"
            );
        }
        let mut inv_stop = false;
        let mut none_cb: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> = None;
        let inv_final = inc_inv
            .finalize(&tokenizer, &inv_acc, 1, &[], false, &mut inv_stop, &mut none_cb)
            .unwrap();
        assert_eq!(
            inv_final,
            tokenizer.decode_with_specials(&invalid_ids, true).unwrap()
        );

        // Speculative multi-token batch steps (`M = 2..4` tokens appended before check) and
        // mid-stream callback cancellation (`cb` returns `false` -> no further finalize flush).
        let spec_text = "새벽 멀티토큰 한국어 투기 검증 완료 ||STOP|| 뒷부분";
        let spec_ids: Vec<u32> = spec_text.as_bytes().iter().map(|&b| u32::from(b)).collect();
        let spec_stops = vec!["||STOP||".to_owned()];
        let (spec_ref, spec_ref_stopped) =
            reference_full_redecode_turn(&tokenizer, &spec_ids, &spec_stops, None);
        let mut inc_spec = IncrementalStopStreamDecoder::with_token_capacity(spec_ids.len());
        let mut spec_gen = Vec::new();
        let mut spec_stream = String::new();
        let mut spec_stopped = false;
        let mut idx = 0usize;
        while idx < spec_ids.len() {
            let step_m = ((idx % 4) + 1).min(spec_ids.len() - idx);
            spec_gen.extend_from_slice(&spec_ids[idx..idx + step_m]);
            let last_t = *spec_gen.last().unwrap();
            let mut cb_fn = |_t: u32, delta: &str, _p: usize, _c: usize| -> bool {
                assert!(!delta.contains('\u{FFFD}'));
                spec_stream.push_str(delta);
                true
            };
            let mut cb_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> =
                Some(&mut cb_fn);
            let (hit, canc) = inc_spec.step_check_and_emit(
                &tokenizer,
                &spec_gen,
                last_t,
                2,
                &spec_stops,
                &mut cb_opt,
            );
            assert!(!canc);
            if hit {
                spec_stopped = true;
                break;
            }
            idx += step_m;
        }
        let mut fin_cb = |_t: u32, delta: &str, _p: usize, _c: usize| -> bool {
            spec_stream.push_str(delta);
            true
        };
        let mut fin_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> =
            Some(&mut fin_cb);
        let spec_final = inc_spec
            .finalize(
                &tokenizer,
                &spec_gen,
                2,
                &spec_stops,
                false,
                &mut spec_stopped,
                &mut fin_opt,
            )
            .unwrap();
        assert_eq!(spec_stopped, spec_ref_stopped);
        assert_eq!(spec_final, spec_ref);
        assert_eq!(spec_stream, spec_final);

        // Mid-stream cancellation must stop immediately and NOT emit anything during finalize.
        let mut inc_cancel = IncrementalStopStreamDecoder::with_token_capacity(32);
        let mut canc_gen = Vec::new();
        let mut canc_chunks = 0usize;
        let mut was_canc = false;
        for &tok in &spec_ids {
            canc_gen.push(tok);
            let mut cb_fn = |_t: u32, _delta: &str, _p: usize, _c: usize| -> bool {
                canc_chunks += 1;
                canc_chunks < 3
            };
            let mut cb_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> =
                Some(&mut cb_fn);
            let (_, c) =
                inc_cancel.step_check_and_emit(&tokenizer, &canc_gen, tok, 2, &[], &mut cb_opt);
            if c {
                was_canc = true;
                break;
            }
        }
        assert!(was_canc && canc_chunks == 3);
        let mut stop_flag = false;
        let mut post_canc_cb = |_t: u32, _delta: &str, _p: usize, _c: usize| -> bool {
            panic!("cancelled stream must not emit post-cancel chunks during finalize");
        };
        let mut post_canc_opt: Option<&mut dyn FnMut(u32, &str, usize, usize) -> bool> =
            Some(&mut post_canc_cb);
        let _ = inc_cancel
            .finalize(
                &tokenizer,
                &canc_gen,
                2,
                &[],
                true,
                &mut stop_flag,
                &mut post_canc_opt,
            )
            .unwrap();
    }

    #[test]
    fn resident_ple_worker_reuses_single_thread_with_zero_per_token_spawns_and_exact_parity() {
        use saebyeok_contract::{PleQuantKind, PLE_QWEN4_LAYER_MULTIPLIERS};
        use saebyeok_slab::write_dhple001_file;

        let tmp_path = std::env::temp_dir().join(format!(
            "saebyeokd_resident_ple_test_{}_{}.saebyeok-ple",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let head_primes = [31u64; PLE_TOTAL_HEADS];
        let mut head_offsets = [0u64; PLE_TOTAL_HEADS];
        for h in 0..PLE_TOTAL_HEADS {
            head_offsets[h] = (h as u64) * 32;
        }
        let mut rows = vec![[0.0f32; PLE_HEAD_DIM]; 512];
        for (r, row) in rows.iter_mut().enumerate() {
            for (c, val) in row.iter_mut().enumerate() {
                *val = ((r * 17 + c * 3) % 64) as f32 * 0.03125 - 1.0;
            }
        }
        write_dhple001_file(
            &tmp_path,
            PleQuantKind::Nf4G32,
            1,
            4,
            128,
            248_044,
            248_320,
            PLE_QWEN4_LAYER_MULTIPLIERS,
            head_primes,
            head_offsets,
            &rows,
        )
        .expect("write synthetic DHPLE001");

        let store_ref =
            PleDirectStore::open_read_only(&tmp_path, false, 8192.0, 1024.0, 1024.0, Some(64))
                .expect("open ref PLE");
        let store_worker =
            PleDirectStore::open_read_only(&tmp_path, false, 8192.0, 1024.0, 1024.0, Some(64))
                .expect("open worker PLE");
        let _ = fs::remove_file(&tmp_path);

        let mut ref_store = store_ref;
        let before_workers = active_ple_overlap_worker_count();
        let mut worker = PleOverlapWorker::spawn(store_worker).expect("spawn PleOverlapWorker");
        assert_eq!(active_ple_overlap_worker_count(), before_workers + 1);

        let mut out_worker = [[0.0f32; PLE_VEC_LEN]; MAX_BATCH_M];
        let mut out_ref = [[0.0f32; PLE_VEC_LEN]; MAX_BATCH_M];

        for step in 0..32u32 {
            let batch = [step % 16, (step + 3) % 16, (step + 7) % 16, (step + 11) % 16];
            let m_width = ((step as usize) % MAX_BATCH_M) + 1;
            let epoch = worker
                .submit_batch(m_width, batch, 248_044, step + 1, step + 2, step as usize)
                .expect("submit PLE batch");
            let main_tag = step.wrapping_mul(7);
            assert_eq!(main_tag, step.wrapping_mul(7));
            let (hits, misses) = worker
                .wait_batch(epoch, m_width, &mut out_worker)
                .expect("resident PLE batch ok");

            let mut p1 = u64::from(step + 1);
            let mut p2 = u64::from(step + 2);
            let mut sp = step as usize;
            let mut ref_hits = 0u64;
            let mut ref_misses = 0u64;
            for m in 0..m_width {
                let tok = u64::from(batch[m]);
                let st = ref_store
                    .lookup_token_ple_into(tok, p1, p2, sp, &mut out_ref[m])
                    .unwrap();
                ref_hits += st.cache_hits as u64;
                ref_misses += st.cache_misses as u64;
                if tok == 248_044 {
                    p1 = 248_044;
                    p2 = 248_044;
                    sp = 0;
                } else {
                    p2 = p1;
                    p1 = tok;
                    sp += 1;
                }
            }
            assert_eq!(hits, ref_hits);
            assert_eq!(misses, ref_misses);
            for m in 0..m_width {
                assert_eq!(out_worker[m], out_ref[m], "bit-exact PLE vector parity at step {step}");
            }
        }
        drop(worker);
        assert_eq!(active_ple_overlap_worker_count(), before_workers);
    }
}
