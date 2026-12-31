// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Streaming `DHHOT002` [`HotGpuModelRuntime`], scratch/state layout validation, forward/batch/MTP
//! execution, and CRC32C-sealed [`PrefixStateSnapshot`] snapshot/restore/truncate (`0` `unsafe`).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use saebyeok_contract::{
    compute_hot_gpu_upload_end, crc32c_update, validate_cold_expert_vq_ffn_slice,
    validate_hot_weights_image, validate_hot_weights_metadata, ColdExpertQ4FfnHeader,
    ColdExpertVqFfnHeader, HotTensorDescriptor, HotTensorDtypeV3, HotTensorRole, HotTensorRoleExt,
    HotTensorRoleV3, HotWeightsHeader, KvQuantMode, WeightQuantKind, HOT_LAYER_GLOBAL,
    HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE, SAEBYEOK_HOT_ABI_VERSION_V3,
};
use saebyeok_core::forward_oracle::compute_mrope_cos_sin_f32;
use saebyeok_core::safetensors::bf16_le_to_f32;

use crate::composable_kernels::{
    BUILTIN_GEMM_F32_M4_MODULE_ID, BUILTIN_HC4_GATE_REDUCE_F32_MODULE_ID,
    BUILTIN_HC4_GROUPED_RMSNORM_F32_MODULE_ID, BUILTIN_HC4_POST_INJECT_BATCH_F32_MODULE_ID,
    BUILTIN_HC4_REPLICATE_F32_MODULE_ID, BUILTIN_HC4_SCALE_SILU_F32_MODULE_ID,
    BUILTIN_PLE_DILATED_CONV_ADD_F32_MODULE_ID, BUILTIN_PLE_GATE_VFLAT_F32_MODULE_ID,
    BUILTIN_ZERO_F32_MODULE_ID, DEFAULT_LM_HEAD_SHORTLIST_ROWS,
};
use crate::port::{
    CortexBackendKind, CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec,
    MAX_BATCH_M, ROUTER_TOPK_RECORD_BYTES,
};

use super::fused_epilogue::launch_fused_residual_rmsnorm_q8_1_f32;
use super::ptx_src::{
    load_builtin_hot_kernels, BUILTIN_BATCH_QUANTIZE_ROW_I8_F32_MODULE_ID,
    BUILTIN_COPY_F32_MODULE_ID, BUILTIN_DELTANET_CONV1D_SILU_F32_MODULE_ID,
    BUILTIN_DELTANET_STEP_F32_MODULE_ID, BUILTIN_DELTANET_STEP_SIGMOID_F32_MODULE_ID,
    BUILTIN_DP4A_GEMM_M4_DSCALE_MODULE_ID, BUILTIN_DP4A_SHORTLIST_GEMM_M4_DSCALE_MODULE_ID,
    BUILTIN_GEMV_F32_MODULE_ID, BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID,
    BUILTIN_I8_2D_DOWN_Q24_40_ADD_MODULE_ID, BUILTIN_I8_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
    BUILTIN_LOGITS_ARGMAX_STATS_F32_MODULE_ID,
    BUILTIN_Q24_40_COMMIT_HIDDEN_F32_MODULE_ID, BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID,
    BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID, BUILTIN_RESIDUAL_SIGMOID_SCALE_ADD_F32_MODULE_ID,
    BUILTIN_RMSNORM_F32_MODULE_ID, BUILTIN_ROPE_INPLACE_F32_MODULE_ID,
    BUILTIN_SWIGLU_F32_MODULE_ID, BUILTIN_VQ165_2D_DOWN_Q24_40_ADD_MODULE_ID,
    BUILTIN_VQ165_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
};
use super::q4_superblock_dp4a::{
    launch_q4_gemv_q24_40_f32, launch_q4_shortlist_gemm_q24_40_f32, launch_quantize_q8_1_f32,
    Q8_1_BLOCK_BYTES,
};
use super::rht_kv::{
    is_supported_rht_head_dim, launch_rht_kv_write_planar_i8_f32, launch_rht_transform_f32,
    BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID, RHT_RUNTIME_FALLBACK_SLOTS,
};
use super::runtime_q4_kv_lora::{layout_gqa_kv_cache_offsets, GpuLmHeadLoraState};
use super::vq_cache::{
    align_up_64_usize, packed_i8_slot_expert_tensors, packed_i8_slot_layout, GpuVqExpertCache,
    GpuVqExpertSlot,
};
use super::{
    GpuLayerBlockConfig, HOT_STREAM_CHUNK_BYTES, MAX_FUSED_EXPERT_PAIRS,
};

/// Minimum top-1 softmax probability over valid shortlist rows required to certify top-1 without
/// running a full-vocabulary `lm_head` fallback pass.
const SHORTLIST_CERTIFY_MIN_TOP1_PROB: f32 = 0.90;
/// Maximum normalized entropy over valid shortlist rows required to certify top-1 without
/// running a full-vocabulary `lm_head` fallback pass.
const SHORTLIST_CERTIFY_MAX_NORM_ENTROPY: f32 = 0.08;
/// Read-ahead window size (`64 KiB` = `16` contiguous `BF16` rows at `H = 2048`) for file-backed
/// Host-Tail `TokenEmbed` lookups (`[G-OPT-7]`, `0` `unsafe`).
const FILE_EMBED_WINDOW_BYTES: usize = 64 * 1024;

static UNRELEASED_HOT_RUNTIME_DROPS: AtomicU64 = AtomicU64::new(0);

/// Diagnostic counter of [`HotGpuModelRuntime`] instances dropped without calling
/// [`HotGpuModelRuntime::release`].
#[must_use]
pub fn unreleased_hot_runtime_drop_count() -> u64 {
    UNRELEASED_HOT_RUNTIME_DROPS.load(Ordering::Relaxed)
}

#[inline]
pub(super) fn align_up_64(n: usize) -> Result<usize, CortexError> {
    let rem = n & 63;
    if rem == 0 {
        Ok(n)
    } else {
        n.checked_add(64 - rem)
            .ok_or(CortexError::InvalidKernelLaunchConfig)
    }
}

#[inline]
fn set_unique_tensor(slot: &mut Option<TensorRef>, val: TensorRef) -> Result<(), CortexError> {
    if slot.replace(val).is_some() {
        return Err(hot_err("duplicate layer tensor descriptor"));
    }
    Ok(())
}

#[inline]
pub(super) fn write_f32_slice_le(src: &[f32], dst: &mut [u8]) {
    for (&v, chunk) in src.iter().zip(dst.chunks_exact_mut(4)) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
}

#[inline]
pub(super) fn read_f32_slice_le(src: &[u8], dst: &mut [f32]) {
    for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
        *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
}

#[inline]
pub(super) fn hot_err(reason: &'static str) -> CortexError {
    CortexError::ModuleImageInvalid {
        module_id: "saebyeok-hot".to_string(),
        reason,
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct TensorRef {
    pub(super) dtype: HotTensorDtypeV3,
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) data_offset: usize,
    pub(super) scale_offset: usize,
}

impl TensorRef {
    #[inline]
    pub(super) fn q4_quant_kind(&self) -> Option<WeightQuantKind> {
        match self.dtype {
            HotTensorDtypeV3::Iq4Xs => Some(WeightQuantKind::Iq4Xs),
            HotTensorDtypeV3::Q4K => Some(WeightQuantKind::Q4K),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn is_quantized_linear(&self) -> bool {
        matches!(
            self.dtype,
            HotTensorDtypeV3::I8RowScale | HotTensorDtypeV3::Iq4Xs | HotTensorDtypeV3::Q4K
        )
    }

    fn from_desc(desc: &HotTensorDescriptor) -> Result<Self, CortexError> {
        let dtype = desc
            .dtype_v3_enum()
            .ok_or_else(|| hot_err("unknown HotTensorDtypeV3"))?;
        let data_offset = usize::try_from(desc.data_offset)
            .map_err(|_| hot_err("tensor data_offset overflows usize"))?;
        let scale_offset = usize::try_from(desc.scale_offset)
            .map_err(|_| hot_err("tensor scale_offset overflows usize"))?;
        Ok(Self {
            dtype,
            rows: desc.rows,
            cols: desc.cols,
            data_offset,
            scale_offset,
        })
    }

    fn require_f32_vec(&self, expected_len: usize) -> Result<(), CortexError> {
        if self.dtype != HotTensorDtypeV3::F32 {
            return Err(hot_err("vector/norm tensor must have HotTensorDtypeV3::F32"));
        }
        let elems = (self.rows as usize)
            .checked_mul(self.cols as usize)
            .ok_or_else(|| hot_err("tensor dimensions overflow"))?;
        if elems != expected_len {
            return Err(hot_err("vector/norm tensor length mismatch with model header"));
        }
        Ok(())
    }

    fn require_f32_matrix(&self, expected_rows: usize, expected_cols: usize) -> Result<(), CortexError> {
        if self.dtype != HotTensorDtypeV3::F32 {
            return Err(hot_err("expected F32 matrix tensor"));
        }
        if self.rows as usize != expected_rows || self.cols as usize != expected_cols {
            return Err(hot_err("F32 matrix tensor shape mismatch with model header"));
        }
        Ok(())
    }

    fn require_linear(&self, expected_rows: usize, expected_cols: usize) -> Result<(), CortexError> {
        if matches!(self.dtype, HotTensorDtypeV3::BF16 | HotTensorDtypeV3::F16) {
            return Err(hot_err(
                "GPU linear projection does not support BF16/F16 dtype",
            ));
        }
        if self.rows as usize != expected_rows || self.cols as usize != expected_cols {
            return Err(hot_err("linear tensor shape mismatch with model header"));
        }
        if self.dtype == HotTensorDtypeV3::I8RowScale && (self.cols < 4 || self.cols % 4 != 0) {
            return Err(hot_err(
                "I8RowScale linear tensor cols must be >= 4 and a multiple of 4 for DP4A",
            ));
        }
        if self.q4_quant_kind().is_some() && (self.cols < 256 || self.cols % 256 != 0) {
            return Err(hot_err(
                "W4 superblock linear tensor cols must be >= 256 and a multiple of 256",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ExpertTensors {
    pub(super) gate: TensorRef,
    pub(super) up: TensorRef,
    pub(super) down: TensorRef,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum LayerAttentionTensors {
    DeltaNet {
        in_proj_qkv: TensorRef,
        conv1d: TensorRef,
        in_proj_z: TensorRef,
        in_proj_b: TensorRef,
        in_proj_a: TensorRef,
        a_log: TensorRef,
        dt_bias: TensorRef,
        gated_norm: TensorRef,
        out_proj: TensorRef,
        conv_state_offset: usize,
        state_offset: usize,
        slot_b_conv_state_offset: usize,
        slot_b_state_offset: usize,
        deltanet_layer_idx: usize,
    },
    Gqa {
        q_proj: TensorRef,
        q_gate_proj: TensorRef,
        k_proj: TensorRef,
        v_proj: TensorRef,
        q_norm: TensorRef,
        k_norm: TensorRef,
        o_proj: TensorRef,
        k_cache_offset: usize,
        v_cache_offset: usize,
        k_scales_offset: usize,
        v_scales_offset: usize,
        gqa_layer_idx: usize,
    },
}

#[derive(Debug, Clone, Copy)]
pub(super) struct HcBlockTensors {
    pub(super) norm: TensorRef,
    pub(super) mix_down: TensorRef,
    pub(super) mix_up: TensorRef,
    pub(super) block_inject: Option<TensorRef>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PleLayerTensors {
    pub(super) key_proj: TensorRef,
    pub(super) value_proj: TensorRef,
    pub(super) conv1d: TensorRef,
    pub(super) norm_conv: TensorRef,
    pub(super) norm_key: TensorRef,
    pub(super) norm_query: TensorRef,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MtpCombineTensors {
    pub(super) pre_norm_embed: TensorRef,
    pub(super) pre_norm_hidden: TensorRef,
    pub(super) fc_embed: TensorRef,
    pub(super) fc_hidden: TensorRef,
}

#[derive(Debug, Clone)]
pub(super) struct LayerTensors {
    pub(super) attn_norm: Option<TensorRef>,
    pub(super) post_attn_norm: Option<TensorRef>,
    pub(super) attn_hc: Option<HcBlockTensors>,
    pub(super) mlp_hc: Option<HcBlockTensors>,
    pub(super) ple: Option<PleLayerTensors>,
    pub(super) attn: LayerAttentionTensors,
    pub(super) router_gate: TensorRef,
    pub(super) shared_expert: Option<ExpertTensors>,
    pub(super) shared_expert_scalar_gate: Option<TensorRef>,
    pub(super) hot_experts: BTreeMap<u32, ExpertTensors>,
    pub(super) need_post_norm_i8: bool,
    pub(super) need_post_norm_q8_1: bool,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ScratchOffsets {
    /// `[4, h_dim]` `f32` batched hidden state (`m = 0` at offset 0 for legacy `M=1` parity).
    pub(super) hidden: usize,
    /// `[4, h_dim]` `f32` batched pre-attention / final RMSNorm output.
    pub(super) norm: usize,
    /// `[4, max(gqa_attn_dim, delta_conv_dim)]` `f32` batched `Q` or `QKV` projection output.
    pub(super) q_or_qkv_raw: usize,
    pub(super) q_or_qkv_stride_elems: usize,
    /// `[4, max(gqa_attn_dim, delta_conv_dim)]` `f32` batched `Q_gate` or `Conv1D+SiLU` output.
    pub(super) q_gate_or_conv_out: usize,
    /// `[4, delta_v_dim]` `f32` batched `DeltaNet` gate `z`.
    pub(super) z: usize,
    /// `[4, delta_v_heads]` `f32` batched `DeltaNet` `b_raw`.
    pub(super) b_raw: usize,
    /// `[4, delta_v_heads]` `f32` batched `DeltaNet` `a_raw`.
    pub(super) a_raw: usize,
    /// `[4, max(gqa_attn_dim, delta_v_dim)]` `f32` batched attention inner output.
    pub(super) attn_inner: usize,
    pub(super) attn_inner_stride_elems: usize,
    /// `[4, h_dim]` `f32` batched attention output projection.
    pub(super) attn_out: usize,
    /// Legacy `M=1` contiguous `[post_norm | router]` span (`router == post_norm + h_dim * 4`).
    pub(super) post_norm: usize,
    pub(super) router: usize,
    /// `[4, h_dim]` `f32` batched post-attention RMSNorm output (on-demand DtoH).
    pub(super) post_norm_batch: usize,
    /// `[4, experts_per_layer]` `f32` batched MoE router logits.
    pub(super) router_batch: usize,
    /// `[4]` × `144 B` compact GPU router Top-K output records.
    pub(super) router_topk_out: usize,
    /// `[4]` `f32` shared expert scalar gate outputs.
    pub(super) scalar_gate: usize,
    pub(super) gate: usize,
    pub(super) up: usize,
    pub(super) act: usize,
    pub(super) ffn_out: usize,
    /// `[4, vocab_size]` `f32` batched `LmHead` logits.
    pub(super) logits: usize,
    /// `[4]` × `rope_pair_stride` contiguous `[cos | sin]` blocks (`m = 0`: `rope_sin == rope_cos + half * 4`).
    pub(super) rope_cos: usize,
    pub(super) rope_sin: usize,
    pub(super) rope_pair_stride: usize,
    pub(super) scores: usize,
    /// `[4, post_norm_i8_stride]` `i8` + `[4]` `f32` scales for batched post-attention norm.
    pub(super) post_norm_i8: usize,
    pub(super) post_norm_i8_stride: usize,
    pub(super) post_norm_scale: usize,
    /// `[4, quant_i8_stride]` `i8` + `[4]` `f32` scales for general batched `dp4a` inputs.
    pub(super) quant_i8: usize,
    pub(super) quant_i8_stride: usize,
    pub(super) quant_scale: usize,
    /// `[MAX_FUSED_EXPERT_PAIRS, i_dim]` `f32` fused 2D SwiGLU intermediate outputs.
    pub(super) fused_act_f32: usize,
    /// `[MAX_FUSED_EXPERT_PAIRS, fused_act_i8_stride]` `i8` + `[MAX_FUSED_EXPERT_PAIRS]` `f32` scales.
    pub(super) fused_act_i8: usize,
    pub(super) fused_act_i8_stride: usize,
    pub(super) fused_act_scale: usize,
    /// `[4, h_dim]` `i64` GPU `Q24.40` associative MoE accumulator (zeroed after commit).
    pub(super) q24_40_accum: usize,
    /// `[4, h_dim]` `i64` host cold-expert `Q24.40` delta upload slot.
    pub(super) host_cold_q24_40: usize,
    /// Async-staged pointer & metadata tables for 2D fused `VQ165` and `I8` launches (`0` clobber).
    pub(super) vq_gate_up_ptr_table: usize,
    pub(super) vq_down_ptr_table: usize,
    pub(super) vq_down_meta: usize,
    pub(super) i8_gate_up_ptr_table: usize,
    pub(super) i8_down_ptr_table: usize,
    pub(super) i8_down_meta: usize,
    /// Per-draft (`m = 1..3`) `DeltaNet` step factor cache across all `num_deltanet_layers`:
    /// each slot stores `[qkv_raw (delta_conv_dim f32) | b_raw (vh f32) | a_raw (vh f32)]`.
    pub(super) deltanet_draft_factors: usize,
    pub(super) deltanet_draft_slot_stride: usize,
    pub(super) deltanet_draft_b_offset: usize,
    pub(super) deltanet_draft_a_offset: usize,
    /// `u8` valid vocab mask (`vocab_size` bytes, initialized to `1u8` all-valid by default).
    pub(super) valid_vocab_mask: usize,
    /// `[4]` × `16 B` (`64 B`) GPU greedy argmax + softmax uncertainty stats output slots.
    pub(super) argmax_stats: usize,
    /// `Qwen4` `HC4` multi-stream scratch (`[4, hc_flat]` `f32`, `0` overhead on `Qwen3.6`).
    pub(super) hc_streams: usize,
    pub(super) hc_norm: usize,
    pub(super) hc_u: usize,
    pub(super) hc_g: usize,
    pub(super) hc_alpha: usize,
    /// `Qwen4` `PLE` layer-1 scratch (`[4, ple_in/hc_flat]` `f32`).
    pub(super) ple_in: usize,
    pub(super) ple_k: usize,
    pub(super) ple_v: usize,
    pub(super) ple_vflat: usize,
    pub(super) ple_vtilde: usize,
    pub(super) ple_draft_vtilde: usize,
    /// Universal `16K` shortlist `lm_head` buffers (`ids [16384]`, `valid_mask [16384]`,
    /// `logits [MAX_BATCH_M * 16384]`, `partials [64*4]`).
    pub(super) shortlist_ids: usize,
    pub(super) shortlist_valid_mask: usize,
    pub(super) shortlist_logits: usize,
    pub(super) shortlist_partials: usize,
    /// Unified `4-bit` (`IQ4_XS` / `Q4_K`) `Q8_1` activation & 2D pointer staging scratch (`C1`).
    pub(super) q8_1_quant: usize,
    pub(super) q8_1_quant_stride: usize,
    pub(super) q8_1_post_norm: usize,
    pub(super) q8_1_post_norm_stride: usize,
    pub(super) q8_1_fused_act: usize,
    pub(super) q8_1_fused_act_stride: usize,
    pub(super) q4_gate_ptrs: usize,
    pub(super) q4_up_ptrs: usize,
    pub(super) q4_down_ptrs: usize,
    pub(super) q4_tok_m: usize,
    pub(super) q4_router_w: usize,
    /// Planar `RHT_INT8` temporary `K`/`V` projection scratch (`[MAX_BATCH_M, gqa_kv_dim]` `f32`)
    /// and compact atomic `F32` fallback pool (`[num_gqa_layers, RHT_RUNTIME_FALLBACK_SLOTS, gqa_kv_dim]`).
    pub(super) kv_tmp_k: usize,
    pub(super) kv_tmp_v: usize,
    pub(super) rht_k_fallback: usize,
    pub(super) rht_v_fallback: usize,
    pub(super) rht_fallback_layer_stride: usize,
    pub(super) total_bytes: usize,
}

impl ScratchOffsets {
    fn compute(
        header: &HotWeightsHeader,
        max_seq_len: usize,
        num_deltanet_layers: usize,
        num_gqa_layers: usize,
        hc_count: usize,
        hc_lowrank: usize,
        has_ple: bool,
    ) -> Result<Self, CortexError> {
        let h = header.hidden_dim as usize;
        let i_dim = header.intermediate_dim as usize;
        let num_heads = header.num_heads as usize;
        let gqa_attn_dim = header.gqa_attn_dim();
        let rotary_half = (header.rotary_dim as usize) / 2;
        let delta_v_heads = header.delta_num_v_heads as usize;
        let delta_v_dim = header.delta_value_dim();
        let delta_conv_dim = header.delta_conv_dim();
        let experts = header.experts_per_layer as usize;
        let vocab = header.vocab_size as usize;

        let mut cursor = 0usize;
        let mut alloc = |bytes: usize| -> Result<usize, CortexError> {
            let off = cursor;
            let span = align_up_64(bytes.max(64))?;
            cursor = cursor
                .checked_add(span)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            Ok(off)
        };

        let h_bytes = h
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let h_batch_bytes = h_bytes
            .checked_mul(MAX_BATCH_M)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let q_or_qkv_stride_elems = gqa_attn_dim.max(delta_conv_dim).max(1);
        let q_or_qkv_batch_bytes = q_or_qkv_stride_elems
            .checked_mul(4)
            .and_then(|n| n.checked_mul(MAX_BATCH_M))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let z_batch_bytes = delta_v_dim
            .checked_mul(4)
            .and_then(|n| n.checked_mul(MAX_BATCH_M))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let vh_batch_bytes = delta_v_heads
            .checked_mul(4)
            .and_then(|n| n.checked_mul(MAX_BATCH_M))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let attn_inner_stride_elems = gqa_attn_dim.max(delta_v_dim).max(1);
        let attn_inner_batch_bytes = attn_inner_stride_elems
            .checked_mul(4)
            .and_then(|n| n.checked_mul(MAX_BATCH_M))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let router_bytes = experts
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let router_batch_bytes = router_bytes
            .checked_mul(MAX_BATCH_M)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let i_bytes = i_dim
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let logits_batch_bytes = vocab
            .checked_mul(4)
            .and_then(|n| n.checked_mul(MAX_BATCH_M))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let rope_bytes = rotary_half
            .max(1)
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let rope_pair_stride = align_up_64(
            rope_bytes
                .checked_mul(2)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?,
        )?;
        let scores_bytes = num_heads
            .checked_mul(max_seq_len)
            .and_then(|n| n.checked_mul(4))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let post_norm_i8_stride = align_up_64(h.max(4))?;
        let hc_flat = if hc_count > 1 { hc_count * h } else { 0 };
        let quant_i8_stride = align_up_64(
            h.max(i_dim)
                .max(gqa_attn_dim)
                .max(delta_v_dim)
                .max(hc_flat)
                .max(hc_lowrank)
                .max(4),
        )?;
        let fused_act_i8_stride = align_up_64(i_dim.max(4))?;

        let hidden = alloc(h_batch_bytes)?;
        let norm = alloc(h_batch_bytes)?;
        let q_or_qkv_raw = alloc(q_or_qkv_batch_bytes)?;
        let q_gate_or_conv_out = alloc(q_or_qkv_batch_bytes)?;
        let z = alloc(z_batch_bytes)?;
        let b_raw = alloc(vh_batch_bytes)?;
        let a_raw = alloc(vh_batch_bytes)?;
        let attn_inner = alloc(attn_inner_batch_bytes)?;
        let attn_out = alloc(h_batch_bytes)?;

        // Contiguous legacy M=1 `[post_norm | router]` span (`router == post_norm + h_dim * 4`).
        let post_norm_router_bytes = h_bytes
            .checked_add(router_bytes)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let post_norm = alloc(post_norm_router_bytes)?;
        let router = post_norm
            .checked_add(h_bytes)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        let post_norm_batch = alloc(h_batch_bytes)?;
        let router_batch = alloc(router_batch_bytes)?;
        let router_topk_out = alloc(MAX_BATCH_M * ROUTER_TOPK_RECORD_BYTES)?;

        let scalar_gate = alloc(MAX_BATCH_M * 4)?;
        let gate = alloc(i_bytes)?;
        let up = alloc(i_bytes)?;
        let act = alloc(i_bytes)?;
        let ffn_out = alloc(h_bytes)?;
        let logits = alloc(logits_batch_bytes)?;

        // `[4]` × `rope_pair_stride` (`m = 0`: `rope_sin == rope_cos + rotary_half.max(1) * 4`).
        let rope_cos = alloc(
            rope_pair_stride
                .checked_mul(MAX_BATCH_M)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?,
        )?;
        let rope_sin = rope_cos
            .checked_add(rope_bytes)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        let scores = alloc(scores_bytes)?;
        let post_norm_i8 = alloc(post_norm_i8_stride * MAX_BATCH_M)?;
        let post_norm_scale = alloc(64)?;
        let quant_i8 = alloc(quant_i8_stride * MAX_BATCH_M)?;
        let quant_scale = alloc(64)?;

        let fused_act_f32 = alloc(
            MAX_FUSED_EXPERT_PAIRS
                .checked_mul(i_bytes)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?,
        )?;
        let fused_act_i8 = alloc(
            MAX_FUSED_EXPERT_PAIRS
                .checked_mul(fused_act_i8_stride)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?,
        )?;
        let fused_act_scale = alloc(MAX_FUSED_EXPERT_PAIRS * 4)?;

        let q24_40_bytes = h
            .checked_mul(8)
            .and_then(|n| n.checked_mul(MAX_BATCH_M))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let q24_40_accum = alloc(q24_40_bytes)?;
        let host_cold_q24_40 = alloc(q24_40_bytes)?;

        let vq_gate_up_ptr_table = alloc(MAX_FUSED_EXPERT_PAIRS * 8 * 8)?;
        let vq_down_ptr_table = alloc(MAX_FUSED_EXPERT_PAIRS * 5 * 8)?;
        let vq_down_meta = alloc(MAX_FUSED_EXPERT_PAIRS * 8)?;
        let i8_gate_up_ptr_table = alloc(MAX_FUSED_EXPERT_PAIRS * 6 * 8)?;
        let i8_down_ptr_table = alloc(MAX_FUSED_EXPERT_PAIRS * 4 * 8)?;
        let i8_down_meta = alloc(MAX_FUSED_EXPERT_PAIRS * 8)?;

        // Contiguous per-DeltaNet-layer `[qkv[1..M] | b[1..M] | a[1..M]]` blocks so all
        // `m = 1..M-1` draft factors copy in 3 coalesced launches instead of `3*(M-1)` launches.
        let draft_qkv_block = align_up_64(
            (MAX_BATCH_M - 1)
                .checked_mul(q_or_qkv_stride_elems)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?
                .max(64),
        )?;
        let draft_vh_block = align_up_64(
            (MAX_BATCH_M - 1)
                .checked_mul(delta_v_heads)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?
                .max(64),
        )?;
        let deltanet_draft_b_offset = draft_qkv_block;
        let deltanet_draft_a_offset = draft_qkv_block
            .checked_add(draft_vh_block)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let deltanet_draft_slot_stride = deltanet_draft_a_offset
            .checked_add(draft_vh_block)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let draft_total_bytes = num_deltanet_layers
            .max(1)
            .checked_mul(deltanet_draft_slot_stride)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let deltanet_draft_factors = alloc(draft_total_bytes)?;

        let valid_vocab_mask = alloc(align_up_64(vocab.max(64))?)?;
        let argmax_stats = alloc(MAX_BATCH_M * 16)?;

        let hc_batch_bytes = if hc_count > 1 {
            hc_flat
                .checked_mul(4)
                .and_then(|n| n.checked_mul(MAX_BATCH_M))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?
        } else {
            64
        };
        let hc_u_bytes = if hc_count > 1 {
            hc_lowrank
                .max(1)
                .checked_mul(4)
                .and_then(|n| n.checked_mul(MAX_BATCH_M))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?
        } else {
            64
        };
        let hc_streams = alloc(hc_batch_bytes)?;
        let hc_norm = alloc(hc_batch_bytes)?;
        let hc_u = alloc(hc_u_bytes)?;
        let hc_g = alloc(hc_batch_bytes)?;
        let hc_alpha = alloc((MAX_BATCH_M * hc_count.max(1) * 4).max(64))?;

        let ple_batch_bytes = if has_ple && hc_count > 1 {
            hc_batch_bytes
        } else {
            64
        };
        let ple_draft_bytes = if has_ple && hc_count > 1 {
            hc_flat
                .checked_mul(4)
                .and_then(|n| n.checked_mul(MAX_BATCH_M - 1))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?
        } else {
            64
        };
        let ple_in = alloc(if has_ple { h_batch_bytes } else { 64 })?;
        let ple_k = alloc(ple_batch_bytes)?;
        let ple_v = alloc(if has_ple { h_batch_bytes } else { 64 })?;
        let ple_vflat = alloc(ple_batch_bytes)?;
        let ple_vtilde = alloc(ple_batch_bytes)?;
        let ple_draft_vtilde = alloc(ple_draft_bytes)?;

        let sl_len = (DEFAULT_LM_HEAD_SHORTLIST_ROWS as usize).min(vocab.max(1));
        let shortlist_ids = alloc(align_up_64(sl_len * 4)?)?;
        let shortlist_valid_mask = alloc(align_up_64(sl_len)?)?;
        let shortlist_logits = alloc(align_up_64(MAX_BATCH_M * sl_len * 4)?)?;
        let shortlist_partials = alloc(64 * 16)?;

        let max_q4_linear_cols = h
            .max(i_dim)
            .max(gqa_attn_dim)
            .max(delta_v_dim)
            .max(hc_flat)
            .max(hc_lowrank);
        let q8_1_quant_stride = align_up_64(max_q4_linear_cols.div_ceil(256) * Q8_1_BLOCK_BYTES)?;
        let q8_1_quant = alloc(q8_1_quant_stride * MAX_BATCH_M)?;
        let q4_h_eligible = h >= 256 && h % 256 == 0;
        let q4_i_eligible = i_dim >= 256 && i_dim % 256 == 0;
        let q8_1_post_norm_stride = if q4_h_eligible {
            align_up_64((h / 256) * Q8_1_BLOCK_BYTES)?
        } else {
            64
        };
        let q8_1_fused_act_stride = if q4_i_eligible {
            align_up_64((i_dim / 256) * Q8_1_BLOCK_BYTES)?
        } else {
            64
        };
        let q8_1_post_norm = alloc(if q4_h_eligible {
            q8_1_post_norm_stride * MAX_BATCH_M
        } else {
            64
        })?;
        let q8_1_fused_act = alloc(if q4_i_eligible {
            q8_1_fused_act_stride * MAX_FUSED_EXPERT_PAIRS
        } else {
            64
        })?;
        let q4_gate_ptrs = alloc(MAX_FUSED_EXPERT_PAIRS * 8)?;
        let q4_up_ptrs = alloc(MAX_FUSED_EXPERT_PAIRS * 8)?;
        let q4_down_ptrs = alloc(MAX_FUSED_EXPERT_PAIRS * 8)?;
        let q4_tok_m = alloc(MAX_FUSED_EXPERT_PAIRS * 4)?;
        let q4_router_w = alloc(MAX_FUSED_EXPERT_PAIRS * 4)?;
        let gqa_kv_dim = header.gqa_kv_dim().max(1);
        let kv_tmp_bytes = gqa_kv_dim
            .checked_mul(4)
            .and_then(|n| n.checked_mul(MAX_BATCH_M))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let kv_tmp_k = alloc(kv_tmp_bytes)?;
        let kv_tmp_v = alloc(kv_tmp_bytes)?;
        let rht_fallback_layer_stride = align_up_64(
            RHT_RUNTIME_FALLBACK_SLOTS
                .checked_mul(gqa_kv_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?
                .max(64),
        )?;
        let rht_fb_total = num_gqa_layers
            .max(1)
            .checked_mul(rht_fallback_layer_stride)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let rht_k_fallback = alloc(rht_fb_total)?;
        let rht_v_fallback = alloc(rht_fb_total)?;

        Ok(Self {
            hidden,
            norm,
            q_or_qkv_raw,
            q_or_qkv_stride_elems,
            q_gate_or_conv_out,
            z,
            b_raw,
            a_raw,
            attn_inner,
            attn_inner_stride_elems,
            attn_out,
            post_norm,
            router,
            post_norm_batch,
            router_batch,
            router_topk_out,
            scalar_gate,
            gate,
            up,
            act,
            ffn_out,
            logits,
            rope_cos,
            rope_sin,
            rope_pair_stride,
            scores,
            post_norm_i8,
            post_norm_i8_stride,
            post_norm_scale,
            quant_i8,
            quant_i8_stride,
            quant_scale,
            fused_act_f32,
            fused_act_i8,
            fused_act_i8_stride,
            fused_act_scale,
            q24_40_accum,
            host_cold_q24_40,
            vq_gate_up_ptr_table,
            vq_down_ptr_table,
            vq_down_meta,
            i8_gate_up_ptr_table,
            i8_down_ptr_table,
            i8_down_meta,
            deltanet_draft_factors,
            deltanet_draft_slot_stride,
            deltanet_draft_b_offset,
            deltanet_draft_a_offset,
            valid_vocab_mask,
            argmax_stats,
            hc_streams,
            hc_norm,
            hc_u,
            hc_g,
            hc_alpha,
            ple_in,
            ple_k,
            ple_v,
            ple_vflat,
            ple_vtilde,
            ple_draft_vtilde,
            shortlist_ids,
            shortlist_valid_mask,
            shortlist_logits,
            shortlist_partials,
            q8_1_quant,
            q8_1_quant_stride,
            q8_1_post_norm,
            q8_1_post_norm_stride,
            q8_1_fused_act,
            q8_1_fused_act_stride,
            q4_gate_ptrs,
            q4_up_ptrs,
            q4_down_ptrs,
            q4_tok_m,
            q4_router_w,
            kv_tmp_k,
            kv_tmp_v,
            rht_k_fallback,
            rht_v_fallback,
            rht_fallback_layer_stride,
            total_bytes: cursor,
        })
    }
}

#[derive(Debug)]
enum HostTokenEmbed {
    InMemoryBf16(Vec<u8>),
    InMemoryF32(Vec<f32>),
    InMemoryI8RowScale {
        data: Vec<i8>,
        scales: Vec<f32>,
    },
    /// Streamed from disk with a safe `64 KiB` read-ahead window (`[G-OPT-7]`, `0` `unsafe`,
    /// `0` multi-hundred-MiB host RAM or GPU VRAM residency).
    FileBacked {
        file: File,
        dtype: HotTensorDtypeV3,
        data_offset: u64,
        data_len: u64,
        scale_offset: u64,
        scale_len: u64,
        window_buf: Vec<u8>,
        window_file_off: u64,
        window_valid_len: usize,
        i8_scales_cache: Vec<f32>,
    },
}

/// GPU-resident `.saebyeok-hot` (`DHHOT002`) runtime supporting Qwen3.6 `3:1 Gated DeltaNet +
/// 1:3 GQA + SwiGLU MoE` and Qwen4 `HC4 + PLE + 1L MTP` hot execution across both
/// `CudaDriverCortex` (PTX 7.0) and `SimHotCortex` (`0` unsafe, Host-Tail `TokenEmbed` excluded
/// from GPU VRAM).
#[derive(Debug)]
pub struct HotGpuModelRuntime {
    pub(super) header: HotWeightsHeader,
    pub(super) max_seq_len: usize,
    pub(super) rope_theta: f32,
    pub(super) gpu_upload_bytes: usize,
    pub(super) host_tail_embed_bytes: u64,
    pub(super) weights_buf: DeviceBufferId,
    pub(super) state_buf: DeviceBufferId,
    pub(super) state_buf_bytes: usize,
    /// Dedicated GQA/QSA KV cache VRAM buffer (`RhtInt8` planar `int8 + f32 scale` by default,
    /// cutting allocated KV VRAM by `~74.6%` at `D=256`, or opt-out `F32`).
    pub(super) kv_cache_buf: DeviceBufferId,
    pub(super) kv_cache_buf_bytes: usize,
    pub(super) kv_quant_mode: KvQuantMode,
    pub(super) num_gqa_layers: usize,
    /// Second compact `DeltaNet`-only (+ `PLE` conv) state buffer (`~63 MiB`, `0` duplication of GQA KV cache)
    /// enabling Dual-Slot zero-copy speculative rollback (`tau=1` no-op, `tau=M` `^= 1` swap).
    pub(super) deltanet_slot_b_buf: DeviceBufferId,
    pub(super) deltanet_slot_b_bytes: usize,
    pub(super) active_deltanet_slot: u8,
    pub(super) num_deltanet_layers: usize,
    pub(super) scratch_buf: DeviceBufferId,
    pub(super) scratch: ScratchOffsets,
    pub(super) vq_cache: Option<GpuVqExpertCache>,
    pub(super) gpu_lm_head_lora: Option<GpuLmHeadLoraState>,
    pub(super) released: bool,
    token_embed: Option<HostTokenEmbed>,
    pub(super) final_norm: Option<TensorRef>,
    pub(super) lm_head: Option<TensorRef>,
    pub(super) hc_final: Option<HcBlockTensors>,
    pub(super) mtp_combine: Option<MtpCombineTensors>,
    pub(super) hc_count: usize,
    pub(super) hc_lowrank: usize,
    pub(super) is_hc4: bool,
    pub(super) zero_centered_rms_norm: bool,
    pub(super) deltanet_output_gate_sigmoid: bool,
    pub(super) ple_layer_idx: Option<usize>,
    pub(super) ple_conv_state_a_offset: usize,
    pub(super) ple_conv_state_b_offset: usize,
    pub(super) shortlist_len: usize,
    pub(super) host_shortlist_ids: Vec<u32>,
    pub(super) host_valid_vocab_mask: Vec<u8>,
    pub(super) lm_head_shortlist_hits: u64,
    pub(super) lm_head_shortlist_fallbacks: u64,
    pub(super) post_norm_i8_ready: bool,
    pub(super) post_norm_q8_1_ready: bool,
    pub(super) shared_expert_prelaunched_layer: Option<usize>,
    pub(super) layers: Vec<LayerTensors>,
    layer_block_configs: Vec<GpuLayerBlockConfig>,
    // Pre-allocated host staging scratch (`0 B` steady-state per-token heap allocation).
    pub(super) host_byte_scratch: Vec<u8>,
    pub(super) host_rope_cos: Vec<f32>,
    pub(super) host_rope_sin: Vec<f32>,
    pub(super) zero_chunk: Vec<u8>,
    pub(super) ptr_stage_scratch: Vec<(DeviceBufferId, usize, usize)>,
    pub(super) meta_stage_scratch: Vec<u8>,
}

impl Drop for HotGpuModelRuntime {
    fn drop(&mut self) {
        if !self.released {
            UNRELEASED_HOT_RUNTIME_DROPS.fetch_add(1, Ordering::Relaxed);
            #[cfg(not(test))]
            eprintln!(
                "saebyeok-cortex-gpu warning: HotGpuModelRuntime dropped without release() ({} B GPU spine retained until cortex drop)",
                self.gpu_upload_bytes
            );
        }
    }
}

#[derive(Default)]
struct PartialExpert {
    gate: Option<TensorRef>,
    up: Option<TensorRef>,
    down: Option<TensorRef>,
}

impl PartialExpert {
    fn finish(self, hidden_dim: usize, intermediate_dim: usize) -> Result<ExpertTensors, CortexError> {
        let gate = self
            .gate
            .ok_or_else(|| hot_err("incomplete expert FFN: missing gate projection"))?;
        let up = self
            .up
            .ok_or_else(|| hot_err("incomplete expert FFN: missing up projection"))?;
        let down = self
            .down
            .ok_or_else(|| hot_err("incomplete expert FFN: missing down projection"))?;
        gate.require_linear(intermediate_dim, hidden_dim)?;
        up.require_linear(intermediate_dim, hidden_dim)?;
        down.require_linear(hidden_dim, intermediate_dim)?;
        Ok(ExpertTensors { gate, up, down })
    }
}

#[derive(Default)]
struct PartialHcBlock {
    norm: Option<TensorRef>,
    mix_down: Option<TensorRef>,
    mix_up: Option<TensorRef>,
    block_inject: Option<TensorRef>,
}

impl PartialHcBlock {
    fn is_empty(&self) -> bool {
        self.norm.is_none()
            && self.mix_down.is_none()
            && self.mix_up.is_none()
            && self.block_inject.is_none()
    }

    fn finish(self, require_inject: bool) -> Result<HcBlockTensors, CortexError> {
        let norm = self.norm.ok_or_else(|| hot_err("incomplete HC4 block: missing norm"))?;
        let mix_down = self
            .mix_down
            .ok_or_else(|| hot_err("incomplete HC4 block: missing mix_down"))?;
        let mix_up = self
            .mix_up
            .ok_or_else(|| hot_err("incomplete HC4 block: missing mix_up"))?;
        if require_inject && self.block_inject.is_none() {
            return Err(hot_err("incomplete HC4 block: missing block_inject"));
        }
        Ok(HcBlockTensors {
            norm,
            mix_down,
            mix_up,
            block_inject: self.block_inject,
        })
    }
}

#[derive(Default)]
struct PartialPleLayer {
    key_proj: Option<TensorRef>,
    value_proj: Option<TensorRef>,
    conv1d: Option<TensorRef>,
    norm_conv: Option<TensorRef>,
    norm_key: Option<TensorRef>,
    norm_query: Option<TensorRef>,
}

impl PartialPleLayer {
    fn is_empty(&self) -> bool {
        self.key_proj.is_none()
            && self.value_proj.is_none()
            && self.conv1d.is_none()
            && self.norm_conv.is_none()
            && self.norm_key.is_none()
            && self.norm_query.is_none()
    }

    fn finish(self, h_dim: usize, hc_flat: usize) -> Result<PleLayerTensors, CortexError> {
        let key_proj = self
            .key_proj
            .ok_or_else(|| hot_err("incomplete PLE layer: missing key_proj"))?;
        let value_proj = self
            .value_proj
            .ok_or_else(|| hot_err("incomplete PLE layer: missing value_proj"))?;
        let conv1d = self
            .conv1d
            .ok_or_else(|| hot_err("incomplete PLE layer: missing conv1d"))?;
        let norm_conv = self
            .norm_conv
            .ok_or_else(|| hot_err("incomplete PLE layer: missing norm_conv"))?;
        let norm_key = self
            .norm_key
            .ok_or_else(|| hot_err("incomplete PLE layer: missing norm_key"))?;
        let norm_query = self
            .norm_query
            .ok_or_else(|| hot_err("incomplete PLE layer: missing norm_query"))?;
        key_proj.require_linear(hc_flat, h_dim)?;
        value_proj.require_linear(h_dim, h_dim)?;
        conv1d.require_f32_matrix(hc_flat, 4)?;
        norm_conv.require_f32_vec(hc_flat)?;
        norm_key.require_f32_vec(hc_flat)?;
        norm_query.require_f32_vec(hc_flat)?;
        Ok(PleLayerTensors {
            key_proj,
            value_proj,
            conv1d,
            norm_conv,
            norm_key,
            norm_query,
        })
    }
}

#[derive(Default)]
struct PartialLayer {
    attn_norm: Option<TensorRef>,
    post_attn_norm: Option<TensorRef>,
    attn_hc: PartialHcBlock,
    mlp_hc: PartialHcBlock,
    ple: PartialPleLayer,
    gqa_q: Option<TensorRef>,
    gqa_q_gate: Option<TensorRef>,
    gqa_k: Option<TensorRef>,
    gqa_v: Option<TensorRef>,
    gqa_q_norm: Option<TensorRef>,
    gqa_k_norm: Option<TensorRef>,
    gqa_o: Option<TensorRef>,
    delta_in_proj_qkv: Option<TensorRef>,
    delta_conv1d: Option<TensorRef>,
    delta_in_proj_z: Option<TensorRef>,
    delta_in_proj_b: Option<TensorRef>,
    delta_in_proj_a: Option<TensorRef>,
    delta_a_log: Option<TensorRef>,
    delta_dt_bias: Option<TensorRef>,
    delta_gated_norm: Option<TensorRef>,
    delta_out: Option<TensorRef>,
    router_gate: Option<TensorRef>,
    shared: PartialExpert,
    shared_any: bool,
    shared_scalar_gate: Option<TensorRef>,
    hot_experts: BTreeMap<u32, PartialExpert>,
}

struct ParsedHotModelLayout {
    token_embed_desc: Option<HotTensorDescriptor>,
    final_norm: Option<TensorRef>,
    lm_head: Option<TensorRef>,
    hc_final: Option<HcBlockTensors>,
    mtp_combine: Option<MtpCombineTensors>,
    hc_count: usize,
    hc_lowrank: usize,
    ple_layer_idx: Option<usize>,
    ple_conv_state_a_offset: usize,
    ple_conv_state_b_offset: usize,
    layers: Vec<LayerTensors>,
    state_buf_bytes: usize,
    kv_cache_buf_bytes: usize,
    kv_quant_mode: KvQuantMode,
    num_gqa_layers: usize,
    deltanet_slot_b_bytes: usize,
    num_deltanet_layers: usize,
    gpu_upload_end: usize,
    host_tail_embed_bytes: u64,
}

fn parse_hot_descriptors_layout(
    header: &HotWeightsHeader,
    descriptors: &[HotTensorDescriptor],
    max_seq_len: usize,
    is_mtp_standalone: bool,
) -> Result<ParsedHotModelLayout, CortexError> {
    let h_dim = header.hidden_dim as usize;
    let i_dim = header.intermediate_dim as usize;
    let num_layers = header.num_layers as usize;
    let gqa_attn_dim = header.gqa_attn_dim();
    let gqa_kv_dim = header.gqa_kv_dim();
    let head_dim = header.head_dim as usize;
    let delta_v_heads = header.delta_num_v_heads as usize;
    let delta_head_dim = header.delta_head_dim as usize;
    let delta_v_dim = header.delta_value_dim();
    let delta_conv_dim = header.delta_conv_dim();
    let conv_kernel_dim = header.conv_kernel_dim as usize;
    let experts_per_layer = header.experts_per_layer as usize;
    let vocab_size = header.vocab_size as usize;

    let meta_end = (HOT_WEIGHTS_HEADER_SIZE
        + descriptors.len().saturating_mul(HOT_TENSOR_DESCRIPTOR_SIZE)) as u64;
    let gpu_upload_end_u64 = compute_hot_gpu_upload_end(meta_end, descriptors);
    let gpu_upload_end = usize::try_from(gpu_upload_end_u64)
        .map_err(|_| hot_err("gpu_upload_end overflows usize"))?;

    let mut token_embed_desc: Option<HotTensorDescriptor> = None;
    let mut final_norm_ref: Option<TensorRef> = None;
    let mut lm_head_ref: Option<TensorRef> = None;
    let mut hc_final_partial = PartialHcBlock::default();
    let mut mtp_pre_norm_embed: Option<TensorRef> = None;
    let mut mtp_pre_norm_hidden: Option<TensorRef> = None;
    let mut mtp_fc_embed: Option<TensorRef> = None;
    let mut mtp_fc_hidden: Option<TensorRef> = None;
    let mut partial_layers: Vec<PartialLayer> =
        (0..num_layers).map(|_| PartialLayer::default()).collect();

    for desc in descriptors {
        let role_v3 = desc
            .role_v3_enum()
            .ok_or_else(|| hot_err("unknown HotTensorRoleV3"))?;
        let tref = TensorRef::from_desc(desc)?;

        if role_v3 != HotTensorRoleV3::Base(HotTensorRole::TokenEmbed) {
            let d_end = desc.data_offset.saturating_add(desc.data_len);
            let s_end = desc.scale_offset.saturating_add(desc.scale_len);
            if d_end > gpu_upload_end_u64 || (desc.scale_len > 0 && s_end > gpu_upload_end_u64) {
                return Err(hot_err("GPU-resident tensor exceeds gpu_upload_end"));
            }
        }

        if desc.layer_idx == HOT_LAYER_GLOBAL {
            match role_v3 {
                HotTensorRoleV3::Base(HotTensorRole::TokenEmbed) => {
                    if token_embed_desc.replace(*desc).is_some() {
                        return Err(hot_err("duplicate TokenEmbed tensor"));
                    }
                }
                HotTensorRoleV3::Base(HotTensorRole::FinalNorm) => {
                    if final_norm_ref.replace(tref).is_some() {
                        return Err(hot_err("duplicate FinalNorm tensor"));
                    }
                }
                HotTensorRoleV3::Base(HotTensorRole::LmHead) => {
                    if lm_head_ref.replace(tref).is_some() {
                        return Err(hot_err("duplicate LmHead tensor"));
                    }
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalNorm) => {
                    set_unique_tensor(&mut hc_final_partial.norm, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixDown) => {
                    set_unique_tensor(&mut hc_final_partial.mix_down, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcFinalMixUp) => {
                    set_unique_tensor(&mut hc_final_partial.mix_up, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::MtpPreNormEmbed) => {
                    set_unique_tensor(&mut mtp_pre_norm_embed, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::MtpPreNormHidden) => {
                    set_unique_tensor(&mut mtp_pre_norm_hidden, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::MtpFcEmbed) => {
                    set_unique_tensor(&mut mtp_fc_embed, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::MtpFcHidden) => {
                    set_unique_tensor(&mut mtp_fc_hidden, tref)?;
                }
                _ => return Err(hot_err("layer-scoped tensor marked with HOT_LAYER_GLOBAL")),
            }
        } else {
            let l_idx = desc.layer_idx as usize;
            if l_idx >= num_layers {
                return Err(hot_err("tensor layer_idx exceeds num_layers"));
            }
            let pl = &mut partial_layers[l_idx];
            match role_v3 {
                HotTensorRoleV3::Base(HotTensorRole::LayerAttnNorm) => {
                    set_unique_tensor(&mut pl.attn_norm, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::LayerPostAttnNorm) => {
                    set_unique_tensor(&mut pl.post_attn_norm, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::GqaQProj) => {
                    set_unique_tensor(&mut pl.gqa_q, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::GqaQGateProj) => {
                    set_unique_tensor(&mut pl.gqa_q_gate, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::GqaKProj) => {
                    set_unique_tensor(&mut pl.gqa_k, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::GqaVProj) => {
                    set_unique_tensor(&mut pl.gqa_v, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::GqaQNorm) => {
                    set_unique_tensor(&mut pl.gqa_q_norm, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::GqaKNorm) => {
                    set_unique_tensor(&mut pl.gqa_k_norm, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::GqaOProj) => {
                    set_unique_tensor(&mut pl.gqa_o, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::DeltaInProjQkv) => {
                    set_unique_tensor(&mut pl.delta_in_proj_qkv, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::DeltaConv1d) => {
                    set_unique_tensor(&mut pl.delta_conv1d, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::DeltaInProjZ) => {
                    set_unique_tensor(&mut pl.delta_in_proj_z, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::DeltaInProjB) => {
                    set_unique_tensor(&mut pl.delta_in_proj_b, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::DeltaInProjA) => {
                    set_unique_tensor(&mut pl.delta_in_proj_a, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::DeltaALog) => {
                    set_unique_tensor(&mut pl.delta_a_log, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::DeltaDtBias) => {
                    set_unique_tensor(&mut pl.delta_dt_bias, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::DeltaGatedNorm) => {
                    set_unique_tensor(&mut pl.delta_gated_norm, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::DeltaOutProj) => {
                    set_unique_tensor(&mut pl.delta_out, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::MoeRouterGate) => {
                    set_unique_tensor(&mut pl.router_gate, tref)?
                }
                HotTensorRoleV3::Base(HotTensorRole::SharedExpertGate) => {
                    pl.shared_any = true;
                    set_unique_tensor(&mut pl.shared.gate, tref)?;
                }
                HotTensorRoleV3::Base(HotTensorRole::SharedExpertUp) => {
                    pl.shared_any = true;
                    set_unique_tensor(&mut pl.shared.up, tref)?;
                }
                HotTensorRoleV3::Base(HotTensorRole::SharedExpertDown) => {
                    pl.shared_any = true;
                    set_unique_tensor(&mut pl.shared.down, tref)?;
                }
                HotTensorRoleV3::Base(HotTensorRole::SharedExpertScalarGate) => {
                    set_unique_tensor(&mut pl.shared_scalar_gate, tref)?;
                }
                HotTensorRoleV3::Base(HotTensorRole::HotExpertGate) => {
                    set_unique_tensor(
                        &mut pl.hot_experts.entry(desc.expert_id).or_default().gate,
                        tref,
                    )?;
                }
                HotTensorRoleV3::Base(HotTensorRole::HotExpertUp) => {
                    set_unique_tensor(
                        &mut pl.hot_experts.entry(desc.expert_id).or_default().up,
                        tref,
                    )?;
                }
                HotTensorRoleV3::Base(HotTensorRole::HotExpertDown) => {
                    set_unique_tensor(
                        &mut pl.hot_experts.entry(desc.expert_id).or_default().down,
                        tref,
                    )?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcNorm) => {
                    let dst = if desc.expert_id == 0 { &mut pl.attn_hc.norm } else { &mut pl.mlp_hc.norm };
                    set_unique_tensor(dst, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcMixDown) => {
                    let dst = if desc.expert_id == 0 { &mut pl.attn_hc.mix_down } else { &mut pl.mlp_hc.mix_down };
                    set_unique_tensor(dst, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcMixUp) => {
                    let dst = if desc.expert_id == 0 { &mut pl.attn_hc.mix_up } else { &mut pl.mlp_hc.mix_up };
                    set_unique_tensor(dst, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::HcBlockInject) => {
                    let dst = if desc.expert_id == 0 { &mut pl.attn_hc.block_inject } else { &mut pl.mlp_hc.block_inject };
                    set_unique_tensor(dst, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::PleKeyProj) => {
                    set_unique_tensor(&mut pl.ple.key_proj, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::PleValueProj) => {
                    set_unique_tensor(&mut pl.ple.value_proj, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::PleConv1d) => {
                    set_unique_tensor(&mut pl.ple.conv1d, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::PleNormConv) => {
                    set_unique_tensor(&mut pl.ple.norm_conv, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::PleNormKey) => {
                    set_unique_tensor(&mut pl.ple.norm_key, tref)?;
                }
                HotTensorRoleV3::Ext(HotTensorRoleExt::PleNormQuery) => {
                    set_unique_tensor(&mut pl.ple.norm_query, tref)?;
                }
                HotTensorRoleV3::Ext(
                    HotTensorRoleExt::QsaIndexQkProj
                    | HotTensorRoleExt::QsaQLayerNorm
                    | HotTensorRoleExt::QsaKLayerNorm
                    | HotTensorRoleExt::PleLayerMultipliers,
                ) => {
                    // Valid v3 descriptors (`QSA` exactness theorem for L<=2051; PLE multipliers in DHPLE001).
                }
                HotTensorRoleV3::Base(
                    HotTensorRole::TokenEmbed | HotTensorRole::FinalNorm | HotTensorRole::LmHead,
                )
                | HotTensorRoleV3::Ext(
                    HotTensorRoleExt::HcFinalNorm
                    | HotTensorRoleExt::HcFinalMixDown
                    | HotTensorRoleExt::HcFinalMixUp
                    | HotTensorRoleExt::MtpPreNormEmbed
                    | HotTensorRoleExt::MtpPreNormHidden
                    | HotTensorRoleExt::MtpFcEmbed
                    | HotTensorRoleExt::MtpFcHidden,
                ) => {
                    return Err(hot_err("global tensor must use HOT_LAYER_GLOBAL"));
                }
                HotTensorRoleV3::Ext(
                    HotTensorRoleExt::DenseGateProj
                    | HotTensorRoleExt::DenseUpProj
                    | HotTensorRoleExt::DenseDownProj,
                ) => {
                    return Err(hot_err("DenseFFN roles belong to ComposableV3Engine"));
                }
            }
        }
    }

    let hc_final = if !hc_final_partial.is_empty() {
        Some(hc_final_partial.finish(false)?)
    } else {
        None
    };
    let (hc_count, hc_lowrank) = if let Some(hcf) = hc_final {
        let flat = (hcf.norm.rows as usize).saturating_mul(hcf.norm.cols as usize);
        let c = if h_dim > 0 && flat % h_dim == 0 {
            flat / h_dim
        } else {
            return Err(hot_err("HcFinalNorm length not divisible by hidden_dim"));
        };
        let lr = hcf.mix_down.rows as usize;
        hcf.norm.require_f32_vec(c * h_dim)?;
        hcf.mix_down.require_linear(lr, c * h_dim)?;
        hcf.mix_up.require_linear(c * h_dim, lr)?;
        (c, lr)
    } else {
        (1usize, 0usize)
    };
    let hc_flat = hc_count * h_dim;

    let mtp_combine = if mtp_pre_norm_embed.is_some()
        || mtp_pre_norm_hidden.is_some()
        || mtp_fc_embed.is_some()
        || mtp_fc_hidden.is_some()
    {
        let pre_norm_embed = mtp_pre_norm_embed
            .ok_or_else(|| hot_err("incomplete MTP combine: missing pre_norm_embed"))?;
        let pre_norm_hidden = mtp_pre_norm_hidden
            .ok_or_else(|| hot_err("incomplete MTP combine: missing pre_norm_hidden"))?;
        let fc_embed = mtp_fc_embed
            .ok_or_else(|| hot_err("incomplete MTP combine: missing fc_embed"))?;
        let fc_hidden = mtp_fc_hidden
            .ok_or_else(|| hot_err("incomplete MTP combine: missing fc_hidden"))?;
        pre_norm_embed.require_f32_vec(h_dim)?;
        pre_norm_hidden.require_f32_vec(hc_flat)?;
        fc_embed.require_linear(h_dim, h_dim)?;
        fc_hidden.require_linear(h_dim, h_dim)?;
        Some(MtpCombineTensors {
            pre_norm_embed,
            pre_norm_hidden,
            fc_embed,
            fc_hidden,
        })
    } else {
        None
    };

    if !is_mtp_standalone {
        let te = token_embed_desc.ok_or_else(|| hot_err("missing TokenEmbed"))?;
        if te.rows as usize != vocab_size || te.cols as usize != h_dim {
            return Err(hot_err("TokenEmbed shape mismatch with [vocab_size, hidden_dim]"));
        }
        let lm = lm_head_ref.ok_or_else(|| hot_err("missing LmHead"))?;
        lm.require_linear(vocab_size, h_dim)?;
    } else if let Some(lm) = lm_head_ref {
        lm.require_linear(vocab_size, h_dim)?;
    }
    if hc_final.is_none() {
        let fn_ref = final_norm_ref.ok_or_else(|| hot_err("missing FinalNorm"))?;
        fn_ref.require_f32_vec(h_dim)?;
    } else if let Some(fn_ref) = final_norm_ref {
        fn_ref.require_f32_vec(h_dim)?;
    }

    let mut state_cursor = 0usize;
    let mut deltanet_b_cursor = 0usize;
    let mut deltanet_layer_count = 0usize;
    let mut gqa_layer_count = 0usize;
    let mut ple_layer_idx: Option<usize> = None;
    let mut ple_conv_state_a_offset = 0usize;
    let mut ple_conv_state_b_offset = 0usize;
    let conv_state_bytes = conv_kernel_dim
        .saturating_sub(1)
        .checked_mul(delta_conv_dim)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| hot_err("DeltaNet conv state size overflow"))?;
    let deltanet_state_bytes = delta_v_heads
        .checked_mul(delta_head_dim)
        .and_then(|n| n.checked_mul(delta_head_dim))
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| hot_err("DeltaNet state size overflow"))?;
    let default_kv_quant_mode = if is_supported_rht_head_dim(head_dim) {
        KvQuantMode::RhtInt8
    } else {
        KvQuantMode::F32
    };

    let mut layers = Vec::with_capacity(num_layers);
    for (l_idx, pl) in partial_layers.into_iter().enumerate() {
        let attn_hc = if !pl.attn_hc.is_empty() {
            let blk = pl.attn_hc.finish(true)?;
            blk.norm.require_f32_vec(hc_flat)?;
            blk.mix_down.require_linear(hc_lowrank, hc_flat)?;
            blk.mix_up.require_linear(hc_flat, hc_lowrank)?;
            if let Some(inj) = blk.block_inject {
                inj.require_linear(hc_count, hc_flat)?;
            }
            Some(blk)
        } else {
            None
        };
        let mlp_hc = if !pl.mlp_hc.is_empty() {
            let blk = pl.mlp_hc.finish(true)?;
            blk.norm.require_f32_vec(hc_flat)?;
            blk.mix_down.require_linear(hc_lowrank, hc_flat)?;
            blk.mix_up.require_linear(hc_flat, hc_lowrank)?;
            if let Some(inj) = blk.block_inject {
                inj.require_linear(hc_count, hc_flat)?;
            }
            Some(blk)
        } else {
            None
        };
        let ple = if !pl.ple.is_empty() {
            let p = pl.ple.finish(h_dim, hc_flat)?;
            if ple_layer_idx.replace(l_idx).is_some() {
                return Err(hot_err("duplicate PLE layer"));
            }
            let ple_state_span = align_up_64(9 * hc_flat * 4)?;
            ple_conv_state_a_offset = state_cursor;
            state_cursor = state_cursor
                .checked_add(ple_state_span)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            ple_conv_state_b_offset = deltanet_b_cursor;
            deltanet_b_cursor = deltanet_b_cursor
                .checked_add(ple_state_span)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            Some(p)
        } else {
            None
        };

        let attn_norm = if attn_hc.is_none() {
            let an = pl.attn_norm.ok_or_else(|| hot_err("missing LayerAttnNorm"))?;
            an.require_f32_vec(h_dim)?;
            Some(an)
        } else {
            if let Some(an) = pl.attn_norm {
                an.require_f32_vec(h_dim)?;
            }
            pl.attn_norm
        };
        let post_attn_norm = if mlp_hc.is_none() {
            let pn = pl
                .post_attn_norm
                .ok_or_else(|| hot_err("missing LayerPostAttnNorm"))?;
            pn.require_f32_vec(h_dim)?;
            Some(pn)
        } else {
            if let Some(pn) = pl.post_attn_norm {
                pn.require_f32_vec(h_dim)?;
            }
            pl.post_attn_norm
        };
        let router_gate = pl
            .router_gate
            .ok_or_else(|| hot_err("missing MoeRouterGate"))?;
        router_gate.require_linear(experts_per_layer, h_dim)?;

        let attn = if header.is_deltanet_layer(l_idx as u16) {
            let in_proj_qkv = pl
                .delta_in_proj_qkv
                .ok_or_else(|| hot_err("missing DeltaInProjQkv"))?;
            let conv1d = pl
                .delta_conv1d
                .ok_or_else(|| hot_err("missing DeltaConv1d"))?;
            let in_proj_z = pl
                .delta_in_proj_z
                .ok_or_else(|| hot_err("missing DeltaInProjZ"))?;
            let in_proj_b = pl
                .delta_in_proj_b
                .ok_or_else(|| hot_err("missing DeltaInProjB"))?;
            let in_proj_a = pl
                .delta_in_proj_a
                .ok_or_else(|| hot_err("missing DeltaInProjA"))?;
            let a_log = pl
                .delta_a_log
                .ok_or_else(|| hot_err("missing DeltaALog"))?;
            let dt_bias = pl
                .delta_dt_bias
                .ok_or_else(|| hot_err("missing DeltaDtBias"))?;
            let gated_norm = pl
                .delta_gated_norm
                .ok_or_else(|| hot_err("missing DeltaGatedNorm"))?;
            let out_proj = pl
                .delta_out
                .ok_or_else(|| hot_err("missing DeltaOutProj"))?;

            in_proj_qkv.require_linear(delta_conv_dim, h_dim)?;
            conv1d.require_f32_matrix(delta_conv_dim, conv_kernel_dim)?;
            in_proj_z.require_linear(delta_v_dim, h_dim)?;
            in_proj_b.require_linear(delta_v_heads, h_dim)?;
            in_proj_a.require_linear(delta_v_heads, h_dim)?;
            a_log.require_f32_vec(delta_v_heads)?;
            dt_bias.require_f32_vec(delta_v_heads)?;
            gated_norm.require_f32_vec(delta_head_dim)?;
            out_proj.require_linear(h_dim, delta_v_dim)?;

            let conv_state_offset = state_cursor;
            let conv_span = align_up_64(conv_state_bytes.max(64))?;
            state_cursor = state_cursor
                .checked_add(conv_span)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;

            let state_offset = state_cursor;
            let state_span = align_up_64(deltanet_state_bytes.max(64))?;
            state_cursor = state_cursor
                .checked_add(state_span)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;

            let slot_b_conv_state_offset = deltanet_b_cursor;
            deltanet_b_cursor = deltanet_b_cursor
                .checked_add(conv_span)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let slot_b_state_offset = deltanet_b_cursor;
            deltanet_b_cursor = deltanet_b_cursor
                .checked_add(state_span)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let deltanet_layer_idx = deltanet_layer_count;
            deltanet_layer_count += 1;

            LayerAttentionTensors::DeltaNet {
                in_proj_qkv,
                conv1d,
                in_proj_z,
                in_proj_b,
                in_proj_a,
                a_log,
                dt_bias,
                gated_norm,
                out_proj,
                conv_state_offset,
                state_offset,
                slot_b_conv_state_offset,
                slot_b_state_offset,
                deltanet_layer_idx,
            }
        } else {
            let q_proj = pl.gqa_q.ok_or_else(|| hot_err("missing GqaQProj"))?;
            let q_gate_proj = pl
                .gqa_q_gate
                .ok_or_else(|| hot_err("missing GqaQGateProj"))?;
            let k_proj = pl.gqa_k.ok_or_else(|| hot_err("missing GqaKProj"))?;
            let v_proj = pl.gqa_v.ok_or_else(|| hot_err("missing GqaVProj"))?;
            let q_norm = pl.gqa_q_norm.ok_or_else(|| hot_err("missing GqaQNorm"))?;
            let k_norm = pl.gqa_k_norm.ok_or_else(|| hot_err("missing GqaKNorm"))?;
            let o_proj = pl.gqa_o.ok_or_else(|| hot_err("missing GqaOProj"))?;

            q_proj.require_linear(gqa_attn_dim, h_dim)?;
            q_gate_proj.require_linear(gqa_attn_dim, h_dim)?;
            k_proj.require_linear(gqa_kv_dim, h_dim)?;
            v_proj.require_linear(gqa_kv_dim, h_dim)?;
            q_norm.require_f32_vec(head_dim)?;
            k_norm.require_f32_vec(head_dim)?;
            o_proj.require_linear(h_dim, gqa_attn_dim)?;

            let gqa_layer_idx = gqa_layer_count;
            gqa_layer_count += 1;

            LayerAttentionTensors::Gqa {
                q_proj,
                q_gate_proj,
                k_proj,
                v_proj,
                q_norm,
                k_norm,
                o_proj,
                k_cache_offset: 0,
                v_cache_offset: 0,
                k_scales_offset: 0,
                v_scales_offset: 0,
                gqa_layer_idx,
            }
        };

        let shared_expert = if pl.shared_any {
            Some(pl.shared.finish(h_dim, i_dim)?)
        } else {
            None
        };
        let shared_expert_scalar_gate = match pl.shared_scalar_gate {
            Some(sg) => {
                if shared_expert.is_none() {
                    return Err(hot_err("SharedExpertScalarGate present without shared_expert"));
                }
                sg.require_linear(1, h_dim)?;
                Some(sg)
            }
            None => None,
        };

        let mut hot_experts = BTreeMap::new();
        for (expert_id, p_exp) in pl.hot_experts {
            if expert_id as usize >= experts_per_layer {
                return Err(hot_err("HotExpert expert_id exceeds experts_per_layer"));
            }
            if hot_experts
                .insert(expert_id, p_exp.finish(h_dim, i_dim)?)
                .is_some()
            {
                return Err(hot_err("duplicate HotExpert entry"));
            }
        }

        let need_post_norm_i8 = router_gate.dtype == HotTensorDtypeV3::I8RowScale
            || shared_expert_scalar_gate.is_some_and(|sg| sg.dtype == HotTensorDtypeV3::I8RowScale)
            || shared_expert.is_some_and(|s| {
                s.gate.dtype == HotTensorDtypeV3::I8RowScale
                    || s.up.dtype == HotTensorDtypeV3::I8RowScale
            })
            || hot_experts.values().any(|e| {
                e.gate.dtype == HotTensorDtypeV3::I8RowScale
                    || e.up.dtype == HotTensorDtypeV3::I8RowScale
            });
        let need_post_norm_q8_1 = router_gate.q4_quant_kind().is_some()
            || shared_expert_scalar_gate.is_some_and(|sg| sg.q4_quant_kind().is_some())
            || shared_expert
                .is_some_and(|s| s.gate.q4_quant_kind().is_some() || s.up.q4_quant_kind().is_some())
            || hot_experts
                .values()
                .any(|e| e.gate.q4_quant_kind().is_some() || e.up.q4_quant_kind().is_some());

        layers.push(LayerTensors {
            attn_norm,
            post_attn_norm,
            attn_hc,
            mlp_hc,
            ple,
            attn,
            router_gate,
            shared_expert,
            shared_expert_scalar_gate,
            hot_experts,
            need_post_norm_i8,
            need_post_norm_q8_1,
        });
    }

    let kv_cache_buf_bytes =
        layout_gqa_kv_cache_offsets(&mut layers, header, max_seq_len, default_kv_quant_mode)?;
    let host_tail_embed_bytes = token_embed_desc.map_or(0, |te| {
        te.data_len.saturating_add(te.scale_len)
    });
    Ok(ParsedHotModelLayout {
        token_embed_desc,
        final_norm: final_norm_ref,
        lm_head: lm_head_ref,
        hc_final,
        mtp_combine,
        hc_count,
        hc_lowrank,
        ple_layer_idx,
        ple_conv_state_a_offset,
        ple_conv_state_b_offset,
        layers,
        state_buf_bytes: state_cursor.max(64),
        kv_cache_buf_bytes,
        kv_quant_mode: default_kv_quant_mode,
        num_gqa_layers: gqa_layer_count,
        deltanet_slot_b_bytes: deltanet_b_cursor.max(64),
        num_deltanet_layers: deltanet_layer_count,
        gpu_upload_end,
        host_tail_embed_bytes,
    })
}

fn stream_file_crc32c_chunked(
    file: &mut File,
    offset: u64,
    len: u64,
    initial_crc: u32,
    buf: &mut [u8],
) -> Result<u32, CortexError> {
    if len == 0 {
        return Ok(initial_crc);
    }
    file.seek(SeekFrom::Start(offset))
        .map_err(|_| hot_err("failed to seek DHHOT002 file during CRC verification"))?;
    let mut crc = initial_crc;
    let mut rem = len;
    while rem > 0 {
        let take = (rem as usize).min(buf.len());
        file.read_exact(&mut buf[..take])
            .map_err(|_| hot_err("failed to read DHHOT002 payload during CRC verification"))?;
        crc = crc32c_update(crc, &buf[..take]);
        rem -= take as u64;
    }
    Ok(crc)
}

impl HotGpuModelRuntime {
    fn finish_runtime_init(
        cortex: &mut dyn HotCortexPort,
        header: HotWeightsHeader,
        layout: ParsedHotModelLayout,
        weights_buf: DeviceBufferId,
        token_embed: Option<HostTokenEmbed>,
        max_seq_len: usize,
    ) -> Result<Self, CortexError> {
        let is_hc4 = layout.hc_count > 1 && layout.hc_final.is_some();
        let has_ple = layout.ple_layer_idx.is_some();
        let zero_centered_rms_norm = header.abi_version == SAEBYEOK_HOT_ABI_VERSION_V3 && is_hc4;
        let deltanet_output_gate_sigmoid =
            header.abi_version == SAEBYEOK_HOT_ABI_VERSION_V3 && is_hc4;

        let scratch = match ScratchOffsets::compute(
            &header,
            max_seq_len,
            layout.num_deltanet_layers,
            layout.num_gqa_layers,
            layout.hc_count,
            layout.hc_lowrank,
            has_ple,
        ) {
            Ok(s) => s,
            Err(e) => {
                let _ = cortex.free_device_buffer(weights_buf);
                return Err(e);
            }
        };

        let h_dim = header.hidden_dim as usize;
        let i_dim = header.intermediate_dim as usize;
        let gqa_attn_dim = header.gqa_attn_dim();
        let delta_v_dim = header.delta_value_dim();
        let delta_conv_dim = header.delta_conv_dim();
        let delta_v_heads = header.delta_num_v_heads as usize;
        let rotary_half = (header.rotary_dim as usize) / 2;
        let vocab_size = header.vocab_size as usize;
        let experts_per_layer = header.experts_per_layer as usize;

        let max_vec_elems = h_dim
            .max(i_dim)
            .max(gqa_attn_dim)
            .max(delta_v_dim)
            .max(delta_conv_dim)
            .max(vocab_size)
            .max(experts_per_layer)
            .max(delta_v_heads)
            .max(rotary_half)
            .max(4);
        let max_host_bytes_res = (|| -> Result<(usize, usize), CortexError> {
            let post_norm_router_elems = h_dim
                .checked_add(experts_per_layer)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let rope_pair_elems = rotary_half
                .max(1)
                .checked_mul(2)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let q24_40_host_bytes = h_dim
                .checked_mul(8)
                .and_then(|n| n.checked_mul(MAX_BATCH_M))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let max_host_bytes = max_vec_elems
                .max(post_norm_router_elems)
                .max(rope_pair_elems)
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?
                .max(q24_40_host_bytes)
                .max(scratch.rope_pair_stride * MAX_BATCH_M)
                .max(scratch.post_norm_i8_stride * MAX_BATCH_M)
                .max(scratch.q8_1_post_norm_stride * MAX_BATCH_M)
                .max(MAX_BATCH_M * ROUTER_TOPK_RECORD_BYTES)
                .max(MAX_FUSED_EXPERT_PAIRS * 8);
            Ok((q24_40_host_bytes, max_host_bytes))
        })();
        let (q24_40_host_bytes, max_host_bytes) = match max_host_bytes_res {
            Ok(v) => v,
            Err(e) => {
                let _ = cortex.free_device_buffer(weights_buf);
                return Err(e);
            }
        };

        if let Err(e) = load_builtin_hot_kernels(cortex) {
            let _ = cortex.free_device_buffer(weights_buf);
            return Err(e);
        }

        let state_buf = match cortex.alloc_device_buffer(layout.state_buf_bytes) {
            Ok(id) => id,
            Err(e) => {
                let _ = cortex.free_device_buffer(weights_buf);
                return Err(e);
            }
        };
        let kv_cache_buf = match cortex.alloc_device_buffer(layout.kv_cache_buf_bytes.max(64)) {
            Ok(id) => id,
            Err(e) => {
                let _ = cortex.free_device_buffer(state_buf);
                let _ = cortex.free_device_buffer(weights_buf);
                return Err(e);
            }
        };
        let deltanet_slot_b_buf = match cortex.alloc_device_buffer(layout.deltanet_slot_b_bytes) {
            Ok(id) => id,
            Err(e) => {
                let _ = cortex.free_device_buffer(kv_cache_buf);
                let _ = cortex.free_device_buffer(state_buf);
                let _ = cortex.free_device_buffer(weights_buf);
                return Err(e);
            }
        };
        let scratch_buf = match cortex.alloc_device_buffer(scratch.total_bytes) {
            Ok(id) => id,
            Err(e) => {
                let _ = cortex.free_device_buffer(deltanet_slot_b_buf);
                let _ = cortex.free_device_buffer(kv_cache_buf);
                let _ = cortex.free_device_buffer(state_buf);
                let _ = cortex.free_device_buffer(weights_buf);
                return Err(e);
            }
        };
        let zero_chunk = vec![
            0u8;
            layout
                .state_buf_bytes
                .max(layout.kv_cache_buf_bytes)
                .max(layout.deltanet_slot_b_bytes)
                .max(q24_40_host_bytes)
                .min(64 * 1024)
                .max(64)
        ];

        let layer_block_configs: Vec<GpuLayerBlockConfig> = (0..layout.layers.len())
            .map(|l| {
                if is_hc4 {
                    GpuLayerBlockConfig::qwen4_layer(l, header.deltanet_stride as usize)
                } else {
                    GpuLayerBlockConfig::qwen36_layer(l, header.deltanet_stride as usize)
                }
            })
            .collect();
        let default_shortlist_len = if is_hc4 {
            (DEFAULT_LM_HEAD_SHORTLIST_ROWS as usize).min(vocab_size)
        } else {
            0
        };
        let default_shortlist_ids: Vec<u32> = (0..default_shortlist_len as u32).collect();
        let mut rt = Self {
            header,
            max_seq_len,
            rope_theta: header.rope_theta_f32(),
            gpu_upload_bytes: layout.gpu_upload_end,
            host_tail_embed_bytes: layout.host_tail_embed_bytes,
            weights_buf,
            state_buf,
            state_buf_bytes: layout.state_buf_bytes,
            kv_cache_buf,
            kv_cache_buf_bytes: layout.kv_cache_buf_bytes,
            kv_quant_mode: layout.kv_quant_mode,
            num_gqa_layers: layout.num_gqa_layers,
            deltanet_slot_b_buf,
            deltanet_slot_b_bytes: layout.deltanet_slot_b_bytes,
            active_deltanet_slot: 0,
            num_deltanet_layers: layout.num_deltanet_layers,
            scratch_buf,
            scratch,
            vq_cache: None,
            gpu_lm_head_lora: None,
            released: false,
            token_embed,
            final_norm: layout.final_norm,
            lm_head: layout.lm_head,
            hc_final: layout.hc_final,
            mtp_combine: layout.mtp_combine,
            hc_count: layout.hc_count,
            hc_lowrank: layout.hc_lowrank,
            is_hc4,
            zero_centered_rms_norm,
            deltanet_output_gate_sigmoid,
            ple_layer_idx: layout.ple_layer_idx,
            ple_conv_state_a_offset: layout.ple_conv_state_a_offset,
            ple_conv_state_b_offset: layout.ple_conv_state_b_offset,
            shortlist_len: default_shortlist_len,
            host_shortlist_ids: default_shortlist_ids,
            host_valid_vocab_mask: vec![1u8; vocab_size],
            lm_head_shortlist_hits: 0,
            lm_head_shortlist_fallbacks: 0,
            post_norm_i8_ready: false,
            post_norm_q8_1_ready: false,
            shared_expert_prelaunched_layer: None,
            layers: layout.layers,
            layer_block_configs,
            host_byte_scratch: vec![0u8; max_host_bytes],
            host_rope_cos: vec![0.0f32; rotary_half.max(1)],
            host_rope_sin: vec![0.0f32; rotary_half.max(1)],
            zero_chunk,
            ptr_stage_scratch: Vec::with_capacity(MAX_FUSED_EXPERT_PAIRS * 8),
            meta_stage_scratch: Vec::with_capacity(MAX_FUSED_EXPERT_PAIRS * 8),
        };
        // Pre-fold `1.0 + w` into `GqaQNorm`/`GqaKNorm` on GPU for Qwen4 v3 (`zero_centered_rms_norm`)
        // so existing `launch_rmsnorm_multihead` executes exact GemmaRMSNorm with 0 extra kernel overhead.
        if rt.zero_centered_rms_norm {
            let head_dim = rt.header.head_dim as usize;
            let bytes = head_dim * 4;
            let mut tmp_f32 = vec![0.0f32; head_dim];
            for layer in &rt.layers {
                if let LayerAttentionTensors::Gqa { q_norm, k_norm, .. } = layer.attn {
                    for norm_ref in [q_norm, k_norm] {
                        if let Err(e) = cortex.download_device_buffer(
                            rt.weights_buf,
                            norm_ref.data_offset,
                            &mut rt.host_byte_scratch[..bytes],
                        ) {
                            let _ = rt.release(cortex);
                            return Err(e);
                        }
                        read_f32_slice_le(&rt.host_byte_scratch[..bytes], &mut tmp_f32);
                        for v in &mut tmp_f32 {
                            *v += 1.0;
                        }
                        write_f32_slice_le(&tmp_f32, &mut rt.host_byte_scratch[..bytes]);
                        if let Err(e) = cortex.upload_device_buffer(
                            rt.weights_buf,
                            norm_ref.data_offset,
                            &rt.host_byte_scratch[..bytes],
                        ) {
                            let _ = rt.release(cortex);
                            return Err(e);
                        }
                    }
                }
            }
        }
        // Initialize `valid_vocab_mask` to all-valid (`1u8`) so greedy argmax works out of the box.
        rt.host_byte_scratch[..vocab_size].fill(1u8);
        if let Err(e) = cortex.upload_device_buffer(
            rt.scratch_buf,
            rt.scratch.valid_vocab_mask,
            &rt.host_byte_scratch[..vocab_size],
        ) {
            let _ = rt.release(cortex);
            return Err(e);
        }
        // Initialize default `16K` shortlist IDs & valid mask for `HC4`/`1L MTP` runtimes.
        if rt.shortlist_len > 0 {
            let sl_bytes = rt.shortlist_len * 4;
            for i in 0..rt.shortlist_len {
                rt.host_byte_scratch[i * 4..(i + 1) * 4]
                    .copy_from_slice(&(i as u32).to_le_bytes());
            }
            if let Err(e) = cortex.upload_device_buffer(
                rt.scratch_buf,
                rt.scratch.shortlist_ids,
                &rt.host_byte_scratch[..sl_bytes],
            ) {
                let _ = rt.release(cortex);
                return Err(e);
            }
            if let Err(e) = rt.sync_shortlist_valid_mask(cortex) {
                let _ = rt.release(cortex);
                return Err(e);
            }
        }
        if let Err(e) = rt.set_kv_quant_mode(cortex, layout.kv_quant_mode) {
            let _ = rt.release(cortex);
            return Err(e);
        }
        if let Err(e) = rt.reset_state(cortex) {
            let _ = rt.release(cortex);
            return Err(e);
        }
        Ok(rt)
    }

    /// Returns `true` when this runtime executes Qwen4 `HC4` 4-stream multi-residual topology.
    #[inline]
    #[must_use]
    pub const fn is_hc4(&self) -> bool {
        self.is_hc4
    }

    /// Returns the 0-indexed `PLE` injection layer index (`Some(1)` for `Qwen4-35B-A3B`).
    #[inline]
    #[must_use]
    pub const fn ple_layer_idx(&self) -> Option<usize> {
        self.ple_layer_idx
    }

    /// Upload a language-neutral hot-vocab shortlist (`<= 16,384` `u32` token IDs) for `1L MTP`
    /// drafting and main-trunk lossless greedy `lm_head` acceleration (`I8` & `Q4`, `M=1..=4`).
    pub fn upload_shortlist_ids(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        ids: &[u32],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let max_len = (DEFAULT_LM_HEAD_SHORTLIST_ROWS as usize).min(self.header.vocab_size as usize);
        let len = ids.len().min(max_len);
        if len == 0 {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        self.host_shortlist_ids.clear();
        self.host_shortlist_ids.extend_from_slice(&ids[..len]);
        for (i, &id) in ids.iter().take(len).enumerate() {
            self.host_byte_scratch[i * 4..(i + 1) * 4].copy_from_slice(&id.to_le_bytes());
        }
        cortex.upload_device_buffer(
            self.scratch_buf,
            self.scratch.shortlist_ids,
            &self.host_byte_scratch[..len * 4],
        )?;
        self.shortlist_len = len;
        self.sync_shortlist_valid_mask(cortex)
    }

    fn sync_shortlist_valid_mask(
        &mut self,
        cortex: &mut dyn HotCortexPort,
    ) -> Result<(), CortexError> {
        let len = self.shortlist_len;
        if len == 0 {
            return Ok(());
        }
        let vocab_len = self.host_valid_vocab_mask.len();
        for i in 0..len {
            let vid = self.host_shortlist_ids[i] as usize;
            self.host_byte_scratch[i] = if vid < vocab_len {
                self.host_valid_vocab_mask[vid]
            } else {
                0
            };
        }
        cortex.upload_device_buffer(
            self.scratch_buf,
            self.scratch.shortlist_valid_mask,
            &self.host_byte_scratch[..len],
        )
    }

    /// Number of greedy `lm_head` token steps certified via the `16K` shortlist fast-path.
    #[inline]
    #[must_use]
    pub const fn lm_head_shortlist_hits(&self) -> u64 {
        self.lm_head_shortlist_hits
    }

    /// Number of greedy `lm_head` token steps that triggered lossless full-vocab fallback.
    #[inline]
    #[must_use]
    pub const fn lm_head_shortlist_fallbacks(&self) -> u64 {
        self.lm_head_shortlist_fallbacks
    }

    /// Per-layer composable block dispatch configurations (defaults to `Qwen3.6` fast path).
    #[inline]
    #[must_use]
    pub fn layer_block_configs(&self) -> &[GpuLayerBlockConfig] {
        &self.layer_block_configs
    }

    /// Stream-validate and load a `.saebyeok-hot` (`DHHOT002`) file directly from disk in bounded
    /// `<= 16 MiB` chunks (`0` multi-GB `Vec<u8>` allocations, excluding Host-Tail `TokenEmbed`
    /// from GPU VRAM upload!).
    pub fn load_from_file(
        cortex: &mut dyn HotCortexPort,
        hot_path: &Path,
        max_seq_len: usize,
    ) -> Result<Self, CortexError> {
        if max_seq_len == 0 || u32::try_from(max_seq_len).is_err() {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        let mut file =
            File::open(hot_path).map_err(|_| hot_err("failed to open DHHOT002 file"))?;
        let file_len = file
            .metadata()
            .map_err(|_| hot_err("failed to stat DHHOT002 file"))?
            .len();
        if file_len < HOT_WEIGHTS_HEADER_SIZE as u64 {
            return Err(hot_err("DHHOT002 file shorter than 64B header"));
        }

        let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        file.read_exact(&mut hdr_buf)
            .map_err(|_| hot_err("failed to read DHHOT002 header"))?;
        let preview = HotWeightsHeader::from_le_bytes(&hdr_buf);
        let desc_bytes_u64 = u64::from(preview.tensor_count)
            .checked_mul(HOT_TENSOR_DESCRIPTOR_SIZE as u64)
            .ok_or_else(|| hot_err("DHHOT002 descriptor table size overflow"))?;
        let desc_bytes_usize = usize::try_from(desc_bytes_u64)
            .map_err(|_| hot_err("DHHOT002 descriptor table overflows usize"))?;
        if desc_bytes_u64 > file_len.saturating_sub(HOT_WEIGHTS_HEADER_SIZE as u64) {
            return Err(hot_err("DHHOT002 descriptor table exceeds file length"));
        }
        let mut desc_table_bytes = vec![0u8; desc_bytes_usize];
        file.read_exact(&mut desc_table_bytes)
            .map_err(|_| hot_err("failed to read DHHOT002 descriptor table"))?;

        let (header, descriptors) =
            validate_hot_weights_metadata(file_len, &hdr_buf, &desc_table_bytes)
                .map_err(|_| hot_err("DHHOT002 metadata validation failed"))?;

        let chunk_cap = (file_len as usize).clamp(4096, HOT_STREAM_CHUNK_BYTES);
        let mut chunk_buf = vec![0u8; chunk_cap];

        // Fail-closed streaming CRC32C verification over EVERY descriptor before GPU upload.
        for desc in &descriptors {
            let mut crc = stream_file_crc32c_chunked(
                &mut file,
                desc.data_offset,
                desc.data_len,
                0,
                &mut chunk_buf,
            )?;
            if desc.scale_len > 0 {
                crc = stream_file_crc32c_chunked(
                    &mut file,
                    desc.scale_offset,
                    desc.scale_len,
                    crc,
                    &mut chunk_buf,
                )?;
            }
            if crc != desc.payload_crc32c {
                return Err(hot_err("DHHOT002 payload CRC32C mismatch"));
            }
        }

        let layout = parse_hot_descriptors_layout(&header, &descriptors, max_seq_len, false)?;
        let gpu_upload_end = layout.gpu_upload_end;

        // Allocate GPU weights buffer ONLY up to `gpu_upload_end` (excluding Host-Tail TokenEmbed!).
        let weights_buf = cortex.alloc_device_buffer(gpu_upload_end)?;
        file.seek(SeekFrom::Start(0)).map_err(|_| {
            let _ = cortex.free_device_buffer(weights_buf);
            hot_err("failed to rewind DHHOT002 file for GPU streaming upload")
        })?;
        let mut off = 0usize;
        while off < gpu_upload_end {
            let take = (gpu_upload_end - off).min(chunk_buf.len());
            if file.read_exact(&mut chunk_buf[..take]).is_err() {
                let _ = cortex.free_device_buffer(weights_buf);
                return Err(hot_err("failed to read DHHOT002 chunk during GPU upload"));
            }
            if let Err(e) = cortex.upload_device_buffer(weights_buf, off, &chunk_buf[..take]) {
                let _ = cortex.free_device_buffer(weights_buf);
                return Err(e);
            }
            off += take;
        }
        drop(chunk_buf);

        let te_desc = layout
            .token_embed_desc
            .ok_or_else(|| hot_err("missing TokenEmbed"))?;
        let te_dtype = te_desc
            .dtype_v3_enum()
            .ok_or_else(|| hot_err("unknown TokenEmbed dtype"))?;
        if matches!(
            te_dtype,
            HotTensorDtypeV3::F16 | HotTensorDtypeV3::Iq4Xs | HotTensorDtypeV3::Q4K
        ) {
            let _ = cortex.free_device_buffer(weights_buf);
            return Err(hot_err("unsupported TokenEmbed dtype"));
        }
        let token_embed = Some(HostTokenEmbed::FileBacked {
            file,
            dtype: te_dtype,
            data_offset: te_desc.data_offset,
            data_len: te_desc.data_len,
            scale_offset: te_desc.scale_offset,
            scale_len: te_desc.scale_len,
            window_buf: vec![0u8; FILE_EMBED_WINDOW_BYTES],
            window_file_off: 0,
            window_valid_len: 0,
            i8_scales_cache: Vec::new(),
        });

        Self::finish_runtime_init(cortex, header, layout, weights_buf, token_embed, max_seq_len)
    }

    /// Stream-validate and load a standalone `1L MTP` `.saebyeok-mtp-hot` (`DHHOT002` v3,
    /// `0` duplicated `TokenEmbed`/`LmHead`) directly onto GPU VRAM.
    pub fn load_mtp_from_file(
        cortex: &mut dyn HotCortexPort,
        mtp_hot_path: &Path,
        max_seq_len: usize,
    ) -> Result<Self, CortexError> {
        if max_seq_len == 0 || u32::try_from(max_seq_len).is_err() {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let mut file =
            File::open(mtp_hot_path).map_err(|_| hot_err("failed to open DHHOT002 MTP file"))?;
        let file_len = file
            .metadata()
            .map_err(|_| hot_err("failed to stat DHHOT002 MTP file"))?
            .len();
        if file_len < HOT_WEIGHTS_HEADER_SIZE as u64 {
            return Err(hot_err("DHHOT002 MTP file shorter than 64B header"));
        }
        let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        file.read_exact(&mut hdr_buf)
            .map_err(|_| hot_err("failed to read DHHOT002 MTP header"))?;
        let preview = HotWeightsHeader::from_le_bytes(&hdr_buf);
        let desc_bytes_u64 = u64::from(preview.tensor_count)
            .checked_mul(HOT_TENSOR_DESCRIPTOR_SIZE as u64)
            .ok_or_else(|| hot_err("DHHOT002 MTP descriptor table overflow"))?;
        if desc_bytes_u64 > file_len.saturating_sub(HOT_WEIGHTS_HEADER_SIZE as u64) {
            return Err(hot_err("DHHOT002 MTP descriptor table exceeds file length"));
        }
        let desc_bytes_usize = usize::try_from(desc_bytes_u64)
            .map_err(|_| hot_err("DHHOT002 MTP descriptor table overflows usize"))?;
        let mut desc_table_bytes = vec![0u8; desc_bytes_usize];
        file.read_exact(&mut desc_table_bytes)
            .map_err(|_| hot_err("failed to read DHHOT002 MTP descriptor table"))?;
        let (header, descriptors) =
            validate_hot_weights_metadata(file_len, &hdr_buf, &desc_table_bytes)
                .map_err(|_| hot_err("DHHOT002 MTP metadata validation failed"))?;

        let chunk_cap = (file_len as usize).clamp(4096, HOT_STREAM_CHUNK_BYTES);
        let mut chunk_buf = vec![0u8; chunk_cap];
        for desc in &descriptors {
            let mut crc = stream_file_crc32c_chunked(
                &mut file,
                desc.data_offset,
                desc.data_len,
                0,
                &mut chunk_buf,
            )?;
            if desc.scale_len > 0 {
                crc = stream_file_crc32c_chunked(
                    &mut file,
                    desc.scale_offset,
                    desc.scale_len,
                    crc,
                    &mut chunk_buf,
                )?;
            }
            if crc != desc.payload_crc32c {
                return Err(hot_err("DHHOT002 MTP payload CRC32C mismatch"));
            }
        }
        let layout = parse_hot_descriptors_layout(&header, &descriptors, max_seq_len, true)?;
        let gpu_upload_end = layout.gpu_upload_end;
        let weights_buf = cortex.alloc_device_buffer(gpu_upload_end)?;
        file.seek(SeekFrom::Start(0)).map_err(|_| {
            let _ = cortex.free_device_buffer(weights_buf);
            hot_err("failed to rewind DHHOT002 MTP file")
        })?;
        let mut off = 0usize;
        while off < gpu_upload_end {
            let take = (gpu_upload_end - off).min(chunk_buf.len());
            if file.read_exact(&mut chunk_buf[..take]).is_err() {
                let _ = cortex.free_device_buffer(weights_buf);
                return Err(hot_err("failed to read DHHOT002 MTP chunk"));
            }
            if let Err(e) = cortex.upload_device_buffer(weights_buf, off, &chunk_buf[..take]) {
                let _ = cortex.free_device_buffer(weights_buf);
                return Err(e);
            }
            off += take;
        }
        drop(chunk_buf);
        Self::finish_runtime_init(cortex, header, layout, weights_buf, None, max_seq_len)
    }

    /// Stream-validate an immutable `.saebyeok-hot` (`DHHOT002`) file (including full CRC32C over
    /// ALL descriptors) and compact-upload ONLY the non-expert spine (`FinalNorm`, `LmHead`,
    /// `40L` Attention, Router, Shared Expert) into GPU VRAM — offloading legacy static
    /// `I8RowScale` `HotExpertGate/Up/Down` tensors to host `ColdI8ExpertMmapStore` so `~5.8 GiB`
    /// of VRAM is reclaimed into the unified `64 MiB` elastic `W-TinyLFU` arena (`0 B / 0 s`
    /// disk mutation).
    pub fn load_from_file_elastic_spine(
        cortex: &mut dyn HotCortexPort,
        hot_path: &Path,
        max_seq_len: usize,
    ) -> Result<Self, CortexError> {
        if max_seq_len == 0 || u32::try_from(max_seq_len).is_err() {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        let mut file =
            File::open(hot_path).map_err(|_| hot_err("failed to open DHHOT002 file"))?;
        let file_len = file
            .metadata()
            .map_err(|_| hot_err("failed to stat DHHOT002 file"))?
            .len();
        if file_len < HOT_WEIGHTS_HEADER_SIZE as u64 {
            return Err(hot_err("DHHOT002 file shorter than 64B header"));
        }

        let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        file.read_exact(&mut hdr_buf)
            .map_err(|_| hot_err("failed to read DHHOT002 header"))?;
        let preview = HotWeightsHeader::from_le_bytes(&hdr_buf);
        let desc_bytes_u64 = u64::from(preview.tensor_count)
            .checked_mul(HOT_TENSOR_DESCRIPTOR_SIZE as u64)
            .ok_or_else(|| hot_err("DHHOT002 descriptor table size overflow"))?;
        let desc_bytes_usize = usize::try_from(desc_bytes_u64)
            .map_err(|_| hot_err("DHHOT002 descriptor table overflows usize"))?;
        if desc_bytes_u64 > file_len.saturating_sub(HOT_WEIGHTS_HEADER_SIZE as u64) {
            return Err(hot_err("DHHOT002 descriptor table exceeds file length"));
        }
        let mut desc_table_bytes = vec![0u8; desc_bytes_usize];
        file.read_exact(&mut desc_table_bytes)
            .map_err(|_| hot_err("failed to read DHHOT002 descriptor table"))?;

        let (header, descriptors) =
            validate_hot_weights_metadata(file_len, &hdr_buf, &desc_table_bytes)
                .map_err(|_| hot_err("DHHOT002 metadata validation failed"))?;

        let chunk_cap = (file_len as usize).clamp(4096, HOT_STREAM_CHUNK_BYTES);
        let mut chunk_buf = vec![0u8; chunk_cap];

        // Fail-closed streaming CRC32C verification over EVERY descriptor before GPU upload.
        for desc in &descriptors {
            let mut crc = stream_file_crc32c_chunked(
                &mut file,
                desc.data_offset,
                desc.data_len,
                0,
                &mut chunk_buf,
            )?;
            if desc.scale_len > 0 {
                crc = stream_file_crc32c_chunked(
                    &mut file,
                    desc.scale_offset,
                    desc.scale_len,
                    crc,
                    &mut chunk_buf,
                )?;
            }
            if crc != desc.payload_crc32c {
                return Err(hot_err("DHHOT002 payload CRC32C mismatch"));
            }
        }

        // Partition descriptors: retain TokenEmbed (host-backed) + all non-I8-static-hot spine
        // tensors; compact spine tensors contiguously at 64B alignment into `weights_buf`.
        let mut spine_descs: Vec<HotTensorDescriptor> = Vec::with_capacity(descriptors.len());
        let mut copy_spans: Vec<(u64, usize, usize)> = Vec::with_capacity(descriptors.len() * 2);

        // Validate every offloaded I8RowScale HotExpertGate/Up/Down descriptor before filtering
        // them out of the GPU spine (`ColdI8ExpertMmapStore` requires exact shape & byte lengths).
        for desc in &descriptors {
            if desc.dtype_v3_enum() != Some(HotTensorDtypeV3::I8RowScale) {
                continue;
            }
            let Some(role) = desc.role_enum() else {
                continue;
            };
            let (exp_rows, exp_cols) = match role {
                HotTensorRole::HotExpertGate | HotTensorRole::HotExpertUp => {
                    (header.intermediate_dim, header.hidden_dim)
                }
                HotTensorRole::HotExpertDown => (header.hidden_dim, header.intermediate_dim),
                _ => continue,
            };
            if desc.layer_idx >= header.num_layers {
                return Err(hot_err("offloaded I8 expert layer_idx out of bounds"));
            }
            if desc.expert_id >= u32::from(header.experts_per_layer) {
                return Err(hot_err("offloaded I8 expert expert_id out of bounds"));
            }
            if desc.rows != exp_rows || desc.cols != exp_cols {
                return Err(hot_err("offloaded I8 expert descriptor shape mismatch"));
            }
            let exp_data_len = u64::from(exp_rows)
                .checked_mul(u64::from(exp_cols))
                .ok_or_else(|| hot_err("offloaded I8 expert data_len overflow"))?;
            let exp_scale_len = u64::from(exp_rows)
                .checked_mul(4)
                .ok_or_else(|| hot_err("offloaded I8 expert scale_len overflow"))?;
            if desc.data_len != exp_data_len || desc.scale_len != exp_scale_len {
                return Err(hot_err(
                    "offloaded I8 expert descriptor byte length mismatch",
                ));
            }
        }

        let retained_count = descriptors
            .iter()
            .filter(|d| {
                let is_offloaded_i8 = d.dtype_v3_enum() == Some(HotTensorDtypeV3::I8RowScale)
                    && matches!(
                        d.role_enum(),
                        Some(
                            HotTensorRole::HotExpertGate
                                | HotTensorRole::HotExpertUp
                                | HotTensorRole::HotExpertDown
                        )
                    );
                !is_offloaded_i8
            })
            .count();
        let meta_end = align_up_64_usize(
            HOT_WEIGHTS_HEADER_SIZE + retained_count.saturating_mul(HOT_TENSOR_DESCRIPTOR_SIZE),
        );
        let mut cursor = meta_end;

        for desc in &descriptors {
            let role_v3 = desc
                .role_v3_enum()
                .ok_or_else(|| hot_err("unknown HotTensorRoleV3"))?;
            let is_offloaded_i8 = desc.dtype_v3_enum() == Some(HotTensorDtypeV3::I8RowScale)
                && matches!(
                    role_v3,
                    HotTensorRoleV3::Base(
                        HotTensorRole::HotExpertGate
                            | HotTensorRole::HotExpertUp
                            | HotTensorRole::HotExpertDown
                    )
                );
            if is_offloaded_i8 {
                continue;
            }
            if role_v3 == HotTensorRoleV3::Base(HotTensorRole::TokenEmbed) {
                spine_descs.push(*desc);
                continue;
            }

            let mut remapped = *desc;
            let d_len = usize::try_from(desc.data_len)
                .map_err(|_| hot_err("spine descriptor data_len overflows usize"))?;
            cursor = align_up_64_usize(cursor);
            remapped.data_offset = cursor as u64;
            copy_spans.push((desc.data_offset, cursor, d_len));
            cursor = cursor
                .checked_add(d_len)
                .ok_or_else(|| hot_err("compacted spine cursor overflow"))?;

            if desc.scale_len > 0 {
                let s_len = usize::try_from(desc.scale_len)
                    .map_err(|_| hot_err("spine descriptor scale_len overflows usize"))?;
                cursor = align_up_64_usize(cursor);
                remapped.scale_offset = cursor as u64;
                copy_spans.push((desc.scale_offset, cursor, s_len));
                cursor = cursor
                    .checked_add(s_len)
                    .ok_or_else(|| hot_err("compacted spine scale cursor overflow"))?;
            }
            spine_descs.push(remapped);
        }

        let layout = parse_hot_descriptors_layout(&header, &spine_descs, max_seq_len, false)?;
        let gpu_upload_end = layout.gpu_upload_end.max(cursor);

        let weights_buf = cortex.alloc_device_buffer(gpu_upload_end)?;
        for &(src_off, dst_off, total_len) in &copy_spans {
            if file.seek(SeekFrom::Start(src_off)).is_err() {
                let _ = cortex.free_device_buffer(weights_buf);
                return Err(hot_err("failed to seek DHHOT002 spine span"));
            }
            let mut copied = 0usize;
            while copied < total_len {
                let take = (total_len - copied).min(chunk_buf.len());
                if file.read_exact(&mut chunk_buf[..take]).is_err() {
                    let _ = cortex.free_device_buffer(weights_buf);
                    return Err(hot_err("failed to read DHHOT002 spine chunk"));
                }
                if let Err(e) =
                    cortex.upload_device_buffer(weights_buf, dst_off + copied, &chunk_buf[..take])
                {
                    let _ = cortex.free_device_buffer(weights_buf);
                    return Err(e);
                }
                copied += take;
            }
        }
        drop(chunk_buf);

        let te_desc = layout
            .token_embed_desc
            .ok_or_else(|| hot_err("missing TokenEmbed"))?;
        let te_dtype = te_desc
            .dtype_v3_enum()
            .ok_or_else(|| hot_err("unknown TokenEmbed dtype"))?;
        if matches!(
            te_dtype,
            HotTensorDtypeV3::F16 | HotTensorDtypeV3::Iq4Xs | HotTensorDtypeV3::Q4K
        ) {
            let _ = cortex.free_device_buffer(weights_buf);
            return Err(hot_err("unsupported TokenEmbed dtype"));
        }
        let token_embed = Some(HostTokenEmbed::FileBacked {
            file,
            dtype: te_dtype,
            data_offset: te_desc.data_offset,
            data_len: te_desc.data_len,
            scale_offset: te_desc.scale_offset,
            scale_len: te_desc.scale_len,
            window_buf: vec![0u8; FILE_EMBED_WINDOW_BYTES],
            window_file_off: 0,
            window_valid_len: 0,
            i8_scales_cache: Vec::new(),
        });

        Self::finish_runtime_init(cortex, header, layout, weights_buf, token_embed, max_seq_len)
    }

    /// Validate an in-memory `.saebyeok-hot` (`DHHOT002`) image (used by unit tests), upload only
    /// `[0..gpu_upload_end)` to GPU VRAM (excluding Host-Tail `TokenEmbed`), load all built-in
    /// PTX 7.0 kernels onto `cortex`, and pre-allocate recurrent/KV state and scratch buffers.
    pub fn load_from_bytes(
        cortex: &mut dyn HotCortexPort,
        hot_bytes: &[u8],
        max_seq_len: usize,
    ) -> Result<Self, CortexError> {
        if max_seq_len == 0 || u32::try_from(max_seq_len).is_err() {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        let (header, descriptors) = validate_hot_weights_image(hot_bytes)
            .map_err(|_| hot_err("DHHOT002 validation failed"))?;
        let layout = parse_hot_descriptors_layout(&header, &descriptors, max_seq_len, false)?;

        let vocab_size = header.vocab_size as usize;
        let h_dim = header.hidden_dim as usize;
        let te = layout
            .token_embed_desc
            .ok_or_else(|| hot_err("missing TokenEmbed"))?;
        let te_off = te.data_offset as usize;
        let te_len = te.data_len as usize;
        let token_embed = Some(match te
            .dtype_v3_enum()
            .ok_or_else(|| hot_err("unknown TokenEmbed dtype"))?
        {
            HotTensorDtypeV3::BF16 => {
                HostTokenEmbed::InMemoryBf16(hot_bytes[te_off..te_off + te_len].to_vec())
            }
            HotTensorDtypeV3::F32 => {
                let mut vals = vec![0.0f32; vocab_size * h_dim];
                read_f32_slice_le(&hot_bytes[te_off..te_off + te_len], &mut vals);
                HostTokenEmbed::InMemoryF32(vals)
            }
            HotTensorDtypeV3::I8RowScale => {
                let raw = &hot_bytes[te_off..te_off + te_len];
                let data: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
                let mut scales = vec![0.0f32; vocab_size];
                let s_off = te.scale_offset as usize;
                let s_len = te.scale_len as usize;
                read_f32_slice_le(&hot_bytes[s_off..s_off + s_len], &mut scales);
                HostTokenEmbed::InMemoryI8RowScale { data, scales }
            }
            HotTensorDtypeV3::F16 | HotTensorDtypeV3::Iq4Xs | HotTensorDtypeV3::Q4K => {
                return Err(hot_err("unsupported TokenEmbed dtype"));
            }
        });

        let gpu_upload_end = layout.gpu_upload_end;
        let weights_buf = cortex.alloc_device_buffer(gpu_upload_end)?;
        if let Err(e) = cortex.upload_device_buffer(weights_buf, 0, &hot_bytes[..gpu_upload_end]) {
            let _ = cortex.free_device_buffer(weights_buf);
            return Err(e);
        }

        Self::finish_runtime_init(cortex, header, layout, weights_buf, token_embed, max_seq_len)
    }

    #[must_use]
    pub const fn header(&self) -> &HotWeightsHeader {
        &self.header
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[must_use]
    pub const fn rope_theta(&self) -> f32 {
        self.rope_theta
    }

    /// Bytes uploaded into GPU VRAM `weights_buf` (excludes Host-Tail `TokenEmbed`).
    #[must_use]
    pub const fn gpu_upload_bytes(&self) -> usize {
        self.gpu_upload_bytes
    }

    /// Host-Tail `TokenEmbed` payload bytes kept on host CPU (never uploaded to GPU VRAM).
    #[must_use]
    pub const fn host_tail_embed_bytes(&self) -> u64 {
        self.host_tail_embed_bytes
    }

    /// Override the RoPE frequency base.
    pub fn set_rope_theta(&mut self, rope_theta: f32) {
        if rope_theta.is_finite() && rope_theta > 0.0 {
            self.rope_theta = rope_theta;
        }
    }

    #[must_use]
    pub const fn is_released(&self) -> bool {
        self.released
    }

    #[must_use]
    pub fn has_shared_expert(&self, layer_idx: usize) -> bool {
        self.layers
            .get(layer_idx)
            .is_some_and(|l| l.shared_expert.is_some())
    }

    #[must_use]
    pub fn has_hot_expert(&self, layer_idx: usize, expert_id: u32) -> bool {
        self.layers
            .get(layer_idx)
            .is_some_and(|l| l.hot_experts.contains_key(&expert_id))
    }

    #[must_use]
    pub fn hot_experts_in_layer(&self, layer_idx: usize) -> usize {
        self.layers.get(layer_idx).map_or(0, |l| l.hot_experts.len())
    }

    /// Active Dual-Slot `DeltaNet` state bank (`0` = `state_buf`, `1` = `deltanet_slot_b_buf`).
    #[must_use]
    pub const fn active_deltanet_slot(&self) -> u8 {
        self.active_deltanet_slot
    }

    /// Release all GPU VRAM buffers owned by this runtime (`gpu_lm_head_lora`, `vq_cache.chunks`,
    /// `deltanet_slot_b_buf`, `kv_cache_buf`, `weights_buf`, `state_buf`, `scratch_buf`).
    pub fn release(&mut self, cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
        if self.released {
            return Ok(());
        }
        self.released = true;
        let mut r0 = Ok(());
        if let Some(lora) = self.gpu_lm_head_lora.take() {
            for buf in [lora.u_buf, lora.b_buf, lora.a_buf] {
                if let Err(e) = cortex.free_device_buffer(buf) {
                    if r0.is_ok() {
                        r0 = Err(e);
                    }
                }
            }
        }
        if let Some(cache) = self.vq_cache.take() {
            for chunk_buf in cache.chunks {
                if let Err(e) = cortex.free_device_buffer(chunk_buf) {
                    if r0.is_ok() {
                        r0 = Err(e);
                    }
                }
            }
        }
        let r1 = cortex.free_device_buffer(self.scratch_buf);
        let r2 = cortex.free_device_buffer(self.deltanet_slot_b_buf);
        let r_kv = cortex.free_device_buffer(self.kv_cache_buf);
        let r3 = cortex.free_device_buffer(self.state_buf);
        let r4 = cortex.free_device_buffer(self.weights_buf);
        r0.and(r1).and(r2).and(r_kv).and(r3).and(r4)
    }

    /// Initialize zero-alloc global `64 MiB`-chunked elastic GPU `VQFF` (`6-bit` VQ-LUT)
    /// cold-expert cache pool (`28` global `(layer_idx, expert_id)` slots per `64 MiB` chunk for
    /// `2,371,840 B` `VQFF`; configurable smaller `chunk_bytes` on `SimFallback`).
    ///
    /// Returns the total global slot capacity allocated (`0` when `hidden_dim % 256 != 0 ||
    /// intermediate_dim % 256 != 0`, or when `initial_chunks == 0` / OOM).
    pub fn init_elastic_vq_expert_cache(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        expert_slice_bytes: usize,
        chunk_bytes: usize,
        initial_chunks: usize,
    ) -> Result<usize, CortexError> {
        self.init_elastic_mixed_expert_cache(cortex, expert_slice_bytes, 0, chunk_bytes, initial_chunks)
    }

    /// Initialize dual-density elastic `64 MiB` sub-arena chunks: `28` `VQ165` slots/chunk for
    /// `DHSLAB02` experts (`80%` of chunks) and `21` `I8RowScale` slots/chunk for offloaded
    /// `DHHOT002` experts (`20%` of chunks when `i8_expert_bytes > 0`), recovering `+679` global
    /// slots on `RTX 4070 SUPER` while keeping `1`-turn `64 MiB` `cuMemFree` elasticity.
    pub fn init_elastic_mixed_expert_cache(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        vq_slice_bytes: usize,
        i8_expert_bytes: usize,
        chunk_bytes: usize,
        initial_chunks: usize,
    ) -> Result<usize, CortexError> {
        self.ensure_live()?;
        if let Some(prev) = self.vq_cache.as_mut() {
            while let Some(&chunk_buf) = prev.chunks.last() {
                cortex.free_device_buffer(chunk_buf)?;
                let _ = prev.chunks.pop();
            }
            self.vq_cache = None;
        }
        if (self.header.hidden_dim as usize) % 256 != 0
            || (self.header.intermediate_dim as usize) % 256 != 0
        {
            return Ok(0);
        }
        if vq_slice_bytes == 0 || chunk_bytes == 0 {
            return Ok(0);
        }
        let slot_stride = align_up_64(vq_slice_bytes)?;
        let slots_per_chunk = chunk_bytes / slot_stride;
        if slots_per_chunk == 0 {
            return Ok(0);
        }
        let (i8_slot_stride, i8_slots_per_chunk) = if i8_expert_bytes > 0 {
            let s = align_up_64(i8_expert_bytes)?;
            let n = chunk_bytes / s;
            (s, n)
        } else {
            (0, 0)
        };
        let num_layers = self.header.num_layers as usize;
        let experts_per_layer = self.header.experts_per_layer as usize;
        let total_keys = num_layers
            .checked_mul(experts_per_layer)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        self.vq_cache = Some(GpuVqExpertCache {
            chunk_bytes,
            slot_stride,
            slots_per_chunk,
            i8_slot_stride,
            i8_slots_per_chunk,
            q4_quant_kind: None,
            legacy_slots_per_layer: 0,
            num_layers,
            experts_per_layer,
            chunks: Vec::with_capacity(initial_chunks),
            chunk_slot_bases: Vec::with_capacity(initial_chunks),
            global_slots: Vec::with_capacity(initial_chunks.saturating_mul(slots_per_chunk)),
            lookup_slot: vec![u32::MAX; total_keys],
            route_hits: vec![0u32; total_keys],
        });
        if initial_chunks > 0 {
            self.resize_vq_expert_cache_chunks(cortex, initial_chunks)
        } else {
            Ok(0)
        }
    }

    /// Dynamically shrink (`free_device_buffer` / `cuMemFree` in `1` turn) or grow
    /// (`alloc_device_buffer` / `cuMemAlloc`, stopping gracefully on OOM without panicking or
    /// corrupting existing chunks) the active chunk count of the global elastic `VQFF` cache.
    ///
    /// Returns the resulting global slot capacity across all active chunks.
    pub fn resize_vq_expert_cache_chunks(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        target_chunks: usize,
    ) -> Result<usize, CortexError> {
        self.ensure_live()?;
        let Some(cache) = self.vq_cache.as_mut() else {
            return Ok(0);
        };
        if cache.slots_per_chunk == 0 || cache.legacy_slots_per_layer > 0 {
            return Ok(cache.global_slots.len());
        }
        // Shrink: release physical VRAM via `free_device_buffer` FIRST, then pop tail chunk handle,
        // clear every lookup_slot pointing into freed global slots, and truncate global_slots so a
        // transient driver error never orphans/leaks the `DeviceBufferId`.
        while cache.chunks.len() > target_chunks {
            let chunk_buf = *cache.chunks.last().expect("chunk present");
            cortex.free_device_buffer(chunk_buf)?;
            let _ = cache.chunks.pop();
            let new_slot_len = cache.chunk_slot_bases.pop().expect("chunk base present");
            for slot_idx in new_slot_len..cache.global_slots.len() {
                cache.clear_slot_metadata(slot_idx);
            }
            cache.global_slots.truncate(new_slot_len);
        }
        // Grow: allocate additional `chunk_bytes` sub-arena chunks; stop gracefully strictly on OOM
        // (`CUDA_ERROR_OUT_OF_MEMORY`) and propagate all other driver/state errors immediately!
        while cache.chunks.len() < target_chunks {
            let c_idx_u16 = u16::try_from(cache.chunks.len())
                .map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
            let c_idx = usize::from(c_idx_u16);
            // Allocate 25% of elastic chunks (`c_idx % 4 == 1`) to 3.16 MiB I8 slots
            // (`32.8%` coverage of 1,920 I8 experts) and 75% to 2.39 MiB VQ165 slots
            // (`30.6%` coverage of 8,320 VQ165 experts), balancing DDR4 miss bandwidth.
            let is_i8_chunk = cache.i8_slots_per_chunk > 0 && (c_idx % 4 == 1);
            let (n_slots, stride) = if is_i8_chunk {
                (cache.i8_slots_per_chunk, cache.i8_slot_stride)
            } else {
                (cache.slots_per_chunk, cache.slot_stride)
            };
            if n_slots > 0 {
                let _ = (n_slots - 1)
                    .checked_mul(stride)
                    .and_then(|off| u32::try_from(off).ok())
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            }
            match cortex.alloc_device_buffer(cache.chunk_bytes) {
                Ok(buf) => {
                    cache.chunk_slot_bases.push(cache.global_slots.len());
                    cache.chunks.push(buf);
                    for k in 0..n_slots {
                        cache.global_slots.push(GpuVqExpertSlot::empty_at(
                            c_idx_u16,
                            (k * stride) as u32,
                            is_i8_chunk,
                        ));
                    }
                }
                Err(e) if e.is_out_of_memory() => break,
                Err(e) => return Err(e),
            }
        }
        Ok(cache.global_slots.len())
    }

    /// Validate and upload a cold `VQFF` expert slice into an empty, hinted, or min-frequency
    /// global slot in the chunked elastic GPU `VQFF` cache (`0 B` heap alloc).
    ///
    /// Clears the victim's `lookup_slot` and metadata (`layer_idx = None, expert_id = None`)
    /// **BEFORE** calling `cortex.upload_device_buffer(...)` so a failed upload never leaves a
    /// stale or partially overwritten cache entry.
    pub fn evict_or_upload_vq_expert_global(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        expert_id: u32,
        cold_vqff_slice: &[u8],
        cand_freq: u16,
        victim_slot_hint: Option<usize>,
    ) -> Result<bool, CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        if (expert_id as usize) >= (self.header.experts_per_layer as usize) {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let Some(cache) = self.vq_cache.as_mut() else {
            return Ok(false);
        };
        if cache.global_slots.is_empty() || cache.slots_per_chunk == 0 {
            return Ok(false);
        }
        let hdr = validate_cold_expert_vq_ffn_slice(cold_vqff_slice)
            .map_err(|_| hot_err("invalid cold VQFF slice for GPU VQ cache"))?;
        if hdr.hidden_dim != self.header.hidden_dim
            || hdr.intermediate_dim != self.header.intermediate_dim
        {
            return Err(hot_err("cold VQFF dimensions mismatch HotWeightsHeader"));
        }
        let upload_len = hdr.total_payload_bytes as usize;
        if upload_len > cache.slot_stride {
            return Err(CortexError::OutputBufferTooSmall {
                got: cache.slot_stride,
                min: upload_len,
            });
        }

        let target_slot = if let Some(existing) = cache.find_slot_index(layer_idx, expert_id) {
            existing
        } else if let Some(hint) = victim_slot_hint {
            if hint < cache.global_slots.len() && !cache.global_slots[hint].slot_is_i8_pool {
                hint
            } else if let Some((v, _)) = cache.find_min_freq_victim_for_pool(false) {
                v
            } else {
                return Ok(false);
            }
        } else if let Some((v, _)) = cache.find_min_freq_victim_for_pool(false) {
            v
        } else {
            return Ok(false);
        };

        let (chunk_buf, slot_byte_off) = cache
            .slot_location(target_slot)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        // Invalidate victim metadata and O(1) lookup table BEFORE overwriting VRAM!
        cache.clear_slot_metadata(target_slot);
        cortex.upload_device_buffer(chunk_buf, slot_byte_off, &cold_vqff_slice[..upload_len])?;

        let slot = &mut cache.global_slots[target_slot];
        slot.layer_idx = Some(layer_idx as u16);
        slot.expert_id = Some(expert_id);
        slot.is_i8 = false;
        slot.hdr = hdr;
        slot.freq = cand_freq;
        slot.hits = u32::from(cand_freq);
        if let Some(key) = cache.lookup_key(layer_idx, expert_id) {
            cache.lookup_slot[key] = target_slot as u32;
        }
        Ok(true)
    }

    /// Promote a packed `I8RowScale` (`[gate_w | gate_s | up_w | up_s | down_w | down_s]`)
    /// offloaded expert into the unified global `64 MiB` elastic arena (`0 B` heap alloc).
    pub fn evict_or_upload_i8_expert_global(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        expert_id: u32,
        packed_i8_slice: &[u8],
        cand_freq: u16,
        victim_slot_hint: Option<usize>,
    ) -> Result<bool, CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        if (expert_id as usize) >= (self.header.experts_per_layer as usize) {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        let expected_len = packed_i8_slot_layout(h_dim, i_dim)[6];
        if packed_i8_slice.len() < expected_len {
            return Err(CortexError::OutputBufferTooSmall {
                got: packed_i8_slice.len(),
                min: expected_len,
            });
        }
        let Some(cache) = self.vq_cache.as_mut() else {
            return Ok(false);
        };
        if cache.global_slots.is_empty() || cache.slots_per_chunk == 0 {
            return Ok(false);
        }
        let i8_stride = if cache.i8_slot_stride > 0 {
            cache.i8_slot_stride
        } else {
            cache.slot_stride
        };
        if expected_len > i8_stride {
            return Err(CortexError::OutputBufferTooSmall {
                got: i8_stride,
                min: expected_len,
            });
        }

        let want_i8_pool = cache.i8_slots_per_chunk > 0;
        let existing_in_pool = if let Some(existing) = cache.find_slot_index(layer_idx, expert_id) {
            if cache.global_slots[existing].slot_is_i8_pool == want_i8_pool {
                Some(existing)
            } else {
                cache.clear_slot_metadata(existing);
                None
            }
        } else {
            None
        };
        let target_slot = if let Some(existing) = existing_in_pool {
            existing
        } else if let Some(hint) = victim_slot_hint {
            if hint < cache.global_slots.len()
                && cache.global_slots[hint].slot_is_i8_pool == want_i8_pool
            {
                hint
            } else if let Some((v, _)) = cache.find_min_freq_victim_for_pool(true) {
                v
            } else {
                return Ok(false);
            }
        } else if let Some((v, _)) = cache.find_min_freq_victim_for_pool(true) {
            v
        } else {
            return Ok(false);
        };

        let (chunk_buf, slot_byte_off) = cache
            .slot_location(target_slot)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        cache.clear_slot_metadata(target_slot);
        cortex.upload_device_buffer(chunk_buf, slot_byte_off, &packed_i8_slice[..expected_len])?;

        let slot = &mut cache.global_slots[target_slot];
        slot.layer_idx = Some(layer_idx as u16);
        slot.expert_id = Some(expert_id);
        slot.is_i8 = true;
        slot.freq = cand_freq;
        slot.hits = u32::from(cand_freq);
        if let Some(key) = cache.lookup_key(layer_idx, expert_id) {
            cache.lookup_slot[key] = target_slot as u32;
        }
        Ok(true)
    }

    #[must_use]
    pub fn vq_cache_active_chunks(&self) -> usize {
        self.vq_cache.as_ref().map_or(0, |c| c.chunks.len())
    }

    #[must_use]
    pub fn vq_cache_global_capacity(&self) -> usize {
        self.vq_cache.as_ref().map_or(0, |c| c.global_slots.len())
    }

    #[must_use]
    pub fn vq_cache_slots_per_chunk(&self) -> usize {
        self.vq_cache.as_ref().map_or(0, |c| c.slots_per_chunk)
    }

    /// Find an empty global slot first (`(slot_idx, 0)`), or else the lowest-frequency victim slot
    /// `(slot_idx, min_freq)` across all active chunks (`None` when cache is empty/uninitialized).
    #[must_use]
    pub fn vq_cache_find_min_freq_victim(&self) -> Option<(usize, u16)> {
        self.vq_cache.as_ref()?.find_min_freq_victim()
    }

    /// Pool-aware variant finding an empty or lowest-frequency victim slot in the `I8` (`is_i8=true`)
    /// or `VQ165` (`is_i8=false`) chunk pool.
    #[must_use]
    pub fn vq_cache_find_min_freq_victim_for_kind(&self, is_i8: bool) -> Option<(usize, u16)> {
        self.vq_cache.as_ref()?.find_min_freq_victim_for_pool(is_i8)
    }

    /// Return `true` iff the elastic global `VQFF` cache currently contains at least one unoccupied slot.
    #[must_use]
    pub fn vq_cache_has_empty_slot(&self) -> bool {
        self.vq_cache
            .as_ref()
            .is_some_and(|c| c.global_slots.iter().any(|s| s.expert_id.is_none()))
    }

    /// Return `true` iff the requested pool (`I8` or `VQ165`) has at least one unoccupied slot.
    #[must_use]
    pub fn vq_cache_has_empty_slot_for_kind(&self, is_i8: bool) -> bool {
        self.vq_cache.as_ref().is_some_and(|c| {
            let want = is_i8 && c.i8_slots_per_chunk > 0;
            c.global_slots
                .iter()
                .any(|s| s.slot_is_i8_pool == want && s.expert_id.is_none())
        })
    }

    /// Synchronize a resident cached `(layer_idx, expert_id)` slot's frequency with `GlobalWTinyLfuTracker`
    /// (`O(1)`, `0 B` heap alloc).
    pub fn sync_vq_cache_slot_freq(&mut self, layer_idx: usize, expert_id: u32, eff_freq: u16) {
        if let Some(cache) = self.vq_cache.as_mut() {
            if let Some(slot_idx) = cache.find_slot_index(layer_idx, expert_id) {
                let slot = &mut cache.global_slots[slot_idx];
                slot.freq = eff_freq;
                slot.hits = u32::from(eff_freq);
            }
        }
    }

    /// Synchronize every resident slot's frequency directly from `GlobalWTinyLfuTracker`
    /// (`0 B` heap alloc, eliminates any post-decay Doorkeeper offset drift).
    pub fn sync_all_vq_cache_slot_freqs<F>(&mut self, mut freq_fn: F)
    where
        F: FnMut(usize, u32) -> u16,
    {
        if let Some(cache) = self.vq_cache.as_mut() {
            for slot in &mut cache.global_slots {
                if let (Some(l), Some(eid)) = (slot.layer_idx, slot.expert_id) {
                    let f = freq_fn(l as usize, eid);
                    slot.freq = f;
                    slot.hits = u32::from(f);
                } else {
                    slot.freq = 0;
                    slot.hits = 0;
                }
            }
        }
    }

    /// Initialize zero-alloc dynamic GPU `VQFF` (`6-bit` VQ-LUT) cold-expert cache in free VRAM.
    ///
    /// Returns the number of cached expert slots allocated per layer (`0` if VRAM budget is
    /// insufficient to hold at least 1 slot per layer).
    pub fn init_vq_expert_cache(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        expert_slice_bytes: usize,
        max_total_cache_bytes: usize,
        min_free_vram_headroom_bytes: u64,
    ) -> Result<usize, CortexError> {
        self.ensure_live()?;
        if let Some(prev) = self.vq_cache.as_mut() {
            while let Some(&chunk_buf) = prev.chunks.last() {
                cortex.free_device_buffer(chunk_buf)?;
                let _ = prev.chunks.pop();
            }
            self.vq_cache = None;
        }
        if (self.header.hidden_dim as usize) % 256 != 0
            || (self.header.intermediate_dim as usize) % 256 != 0
        {
            return Ok(0);
        }
        if expert_slice_bytes == 0 || max_total_cache_bytes == 0 {
            return Ok(0);
        }
        let slot_stride = align_up_64(expert_slice_bytes)?;
        let budget: usize = match cortex.backend_kind() {
            CortexBackendKind::CudaDriver => {
                let vram_free_bytes = cortex.query_free_vram_bytes();
                let avail = vram_free_bytes.saturating_sub(min_free_vram_headroom_bytes);
                let avail_usize = usize::try_from(avail).unwrap_or(usize::MAX);
                avail_usize.min(max_total_cache_bytes)
            }
            CortexBackendKind::SimFallback => max_total_cache_bytes.saturating_sub(
                usize::try_from(min_free_vram_headroom_bytes).unwrap_or(usize::MAX),
            ),
        };
        let num_layers = self.header.num_layers as usize;
        let experts_per_layer = self.header.experts_per_layer as usize;
        let per_slot_all_layers = num_layers
            .checked_mul(slot_stride)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if per_slot_all_layers == 0 {
            return Ok(0);
        }
        let slots_per_layer = (budget / per_slot_all_layers).min(experts_per_layer);
        if slots_per_layer == 0 {
            return Ok(0);
        }
        let total_cache_bytes = per_slot_all_layers
            .checked_mul(slots_per_layer)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let total_slots = num_layers
            .checked_mul(slots_per_layer)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let total_route_counters = num_layers
            .checked_mul(experts_per_layer)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let buf = cortex.alloc_device_buffer(total_cache_bytes)?;
        self.vq_cache = Some(GpuVqExpertCache {
            chunk_bytes: total_cache_bytes,
            slot_stride,
            slots_per_chunk: total_slots,
            i8_slot_stride: 0,
            i8_slots_per_chunk: 0,
            q4_quant_kind: None,
            legacy_slots_per_layer: slots_per_layer,
            num_layers,
            experts_per_layer,
            chunks: vec![buf],
            chunk_slot_bases: vec![0],
            global_slots: (0..total_slots)
                .map(|k| GpuVqExpertSlot::empty_at(0, (k * slot_stride) as u32, false))
                .collect(),
            lookup_slot: vec![u32::MAX; total_route_counters],
            route_hits: vec![0u32; total_route_counters],
        });
        Ok(slots_per_layer)
    }

    #[must_use]
    pub fn vq_cache_slots_per_layer(&self) -> usize {
        let Some(c) = self.vq_cache.as_ref() else {
            return 0;
        };
        if c.legacy_slots_per_layer > 0 {
            c.legacy_slots_per_layer
        } else if c.num_layers > 0 {
            c.global_slots.len() / c.num_layers
        } else {
            0
        }
    }

    #[must_use]
    pub fn has_cached_vq_expert(&self, layer_idx: usize, expert_id: u32) -> bool {
        let Some(cache) = self.vq_cache.as_ref() else {
            return false;
        };
        cache.find_slot_index(layer_idx, expert_id).is_some()
    }

    /// Increment the per-layer routing hit counter for `(layer_idx, expert_id)` (`0 B` alloc)
    /// and synchronize cached slot hit count if present.
    pub fn record_expert_route_hit(&mut self, layer_idx: usize, expert_id: u32) -> u32 {
        let Some(cache) = self.vq_cache.as_mut() else {
            return 0;
        };
        let Some(counter_idx) = cache.lookup_key(layer_idx, expert_id) else {
            return 0;
        };
        let next_hits = cache.route_hits[counter_idx].saturating_add(1);
        cache.route_hits[counter_idx] = next_hits;
        if let Some(slot_idx) = cache.find_slot_index(layer_idx, expert_id) {
            let slot = &mut cache.global_slots[slot_idx];
            slot.hits = slot.hits.saturating_add(1).max(next_hits);
            slot.freq = slot.freq.saturating_add(1);
        }
        next_hits
    }

    /// Return `true` if `(layer_idx, expert_id)` should be promoted into the dynamic GPU `VQFF`
    /// cache: cache enabled, not already hot or cached, and layer (or global pool) has an empty
    /// slot OR `candidate_hits > min_slot_hits + 1` (LFU hysteresis preventing thrashing).
    #[must_use]
    pub fn should_promote_vq_expert(
        &self,
        layer_idx: usize,
        expert_id: u32,
        candidate_hits: u32,
    ) -> bool {
        let Some(cache) = self.vq_cache.as_ref() else {
            return false;
        };
        if cache.global_slots.is_empty()
            || layer_idx >= cache.num_layers
            || (expert_id as usize) >= cache.experts_per_layer
        {
            return false;
        }
        if self.has_hot_expert(layer_idx, expert_id)
            || self.has_cached_vq_expert(layer_idx, expert_id)
        {
            return false;
        }
        if cache.legacy_slots_per_layer > 0 {
            let mut min_hits = u32::MAX;
            for slot in cache.legacy_layer_slots(layer_idx) {
                if slot.expert_id.is_none() {
                    return true;
                }
                if slot.hits < min_hits {
                    min_hits = slot.hits;
                }
            }
            candidate_hits > min_hits.saturating_add(1)
        } else if let Some((_, min_freq)) = cache.find_min_freq_victim() {
            min_freq == 0 || candidate_hits > u32::from(min_freq).saturating_add(1)
        } else {
            false
        }
    }

    /// Validate and upload a cold `VQFF` expert slice into an empty or LFU-victim slot of
    /// `layer_idx` in the dynamic GPU `VQFF` cache (`0 B` heap alloc).
    pub fn upload_vq_expert_to_cache(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        expert_id: u32,
        cold_vqff_slice: &[u8],
        initial_hits: u32,
    ) -> Result<bool, CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        if (expert_id as usize) >= (self.header.experts_per_layer as usize) {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let is_legacy = self
            .vq_cache
            .as_ref()
            .is_some_and(|c| c.legacy_slots_per_layer > 0);
        if !is_legacy {
            return self.evict_or_upload_vq_expert_global(
                cortex,
                layer_idx,
                expert_id,
                cold_vqff_slice,
                initial_hits.min(u32::from(u16::MAX)) as u16,
                None,
            );
        }
        let Some(cache) = self.vq_cache.as_mut() else {
            return Ok(false);
        };
        let hdr = validate_cold_expert_vq_ffn_slice(cold_vqff_slice)
            .map_err(|_| hot_err("invalid cold VQFF slice for GPU VQ cache"))?;
        if hdr.hidden_dim != self.header.hidden_dim
            || hdr.intermediate_dim != self.header.intermediate_dim
        {
            return Err(hot_err("cold VQFF dimensions mismatch HotWeightsHeader"));
        }
        let upload_len = hdr.total_payload_bytes as usize;
        if upload_len > cache.slot_stride {
            return Err(CortexError::OutputBufferTooSmall {
                got: cache.slot_stride,
                min: upload_len,
            });
        }

        let layer_base = layer_idx * cache.legacy_slots_per_layer;
        let layer_slots = cache.legacy_layer_slots(layer_idx);
        let local_slot_idx = if let Some(pos) = layer_slots
            .iter()
            .position(|s| s.expert_id == Some(expert_id))
        {
            pos
        } else if let Some(pos) = layer_slots.iter().position(|s| s.expert_id.is_none()) {
            pos
        } else {
            let mut victim = 0usize;
            let mut min_hits = layer_slots[0].hits;
            for (idx, slot) in layer_slots.iter().enumerate().skip(1) {
                if slot.hits < min_hits {
                    min_hits = slot.hits;
                    victim = idx;
                }
            }
            victim
        };
        let global_slot_idx = layer_base + local_slot_idx;
        let (chunk_buf, slot_byte_off) = cache
            .slot_location(global_slot_idx)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        cache.clear_slot_metadata(global_slot_idx);
        cortex.upload_device_buffer(chunk_buf, slot_byte_off, &cold_vqff_slice[..upload_len])?;

        let slot_mut = &mut cache.global_slots[global_slot_idx];
        slot_mut.layer_idx = Some(layer_idx as u16);
        slot_mut.expert_id = Some(expert_id);
        slot_mut.hdr = hdr;
        slot_mut.hits = initial_hits;
        slot_mut.freq = initial_hits.min(u32::from(u16::MAX)) as u16;
        if let Some(key) = cache.lookup_key(layer_idx, expert_id) {
            cache.lookup_slot[key] = global_slot_idx as u32;
        }
        Ok(true)
    }

    /// Asynchronously enqueue one GPU-cached `VQFF` (`6-bit` 64-entry VQ-LUT) expert SwiGLU FFN
    /// and weighted residual accumulation (`scratch.hidden += weight * vq_expert_ffn`) onto
    /// `self.stream` (`0` HtoD, `0` DtoH, `0` sync, `0 B` heap alloc).
    pub fn enqueue_cached_vq_expert_ffn_accum_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        expert_id: u32,
        weight: f32,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        let (cache_buf, slot_byte_off, hdr) = {
            let cache = self
                .vq_cache
                .as_ref()
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let global_slot_idx = cache
                .find_slot_index(layer_idx, expert_id)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let (buf, off) = cache
                .slot_location(global_slot_idx)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            (buf, off, cache.global_slots[global_slot_idx].hdr)
        };

        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        let target_layer = self.clamped_target_layer(cortex, layer_idx);

        // 1. gate: [i_dim, h_dim] reading `scratch.post_norm_i8` + `post_norm_scale`
        self.launch_vq165_gemv_dscale(
            cortex,
            cache_buf,
            slot_byte_off + hdr.gate_packed_offset as usize,
            slot_byte_off + hdr.gate_codebook_offset as usize,
            slot_byte_off + hdr.gate_scales_offset as usize,
            self.scratch.post_norm_i8,
            self.scratch.post_norm_scale,
            self.scratch.gate,
            i_dim as u32,
            h_dim as u32,
            target_layer,
        )?;
        // 2. up: [i_dim, h_dim] reading `scratch.post_norm_i8` + `post_norm_scale`
        self.launch_vq165_gemv_dscale(
            cortex,
            cache_buf,
            slot_byte_off + hdr.up_packed_offset as usize,
            slot_byte_off + hdr.up_codebook_offset as usize,
            slot_byte_off + hdr.up_scales_offset as usize,
            self.scratch.post_norm_i8,
            self.scratch.post_norm_scale,
            self.scratch.up,
            i_dim as u32,
            h_dim as u32,
            target_layer,
        )?;
        // 3. SwiGLU -> `scratch.act`
        self.launch_swiglu(
            cortex,
            self.scratch.gate,
            self.scratch.up,
            self.scratch.act,
            i_dim as u32,
            target_layer,
        )?;
        // 4. Quantize `scratch.act` -> `scratch.quant_i8` + `scratch.quant_scale`
        self.launch_quantize_row_i8(
            cortex,
            self.scratch.act,
            self.scratch.quant_i8,
            self.scratch.quant_scale,
            i_dim as u32,
            target_layer,
        )?;
        // 5. down: [h_dim, i_dim] reading `scratch.quant_i8` + `quant_scale` -> `scratch.ffn_out`
        self.launch_vq165_gemv_dscale(
            cortex,
            cache_buf,
            slot_byte_off + hdr.down_packed_offset as usize,
            slot_byte_off + hdr.down_codebook_offset as usize,
            slot_byte_off + hdr.down_scales_offset as usize,
            self.scratch.quant_i8,
            self.scratch.quant_scale,
            self.scratch.ffn_out,
            h_dim as u32,
            i_dim as u32,
            target_layer,
        )?;
        // 6. Weighted residual accumulate onto `scratch.hidden` (0 sync)
        self.launch_residual_scale_add(
            cortex,
            self.scratch.hidden,
            self.scratch.ffn_out,
            h_dim as u32,
            weight,
            target_layer,
        )
    }

    /// Upload a per-token valid vocabulary mask (`valid_mask[..vocab_size]`) to GPU scratch for
    /// masked greedy decoding via [`Self::run_final_lm_head_greedy_stats_on_device`] (`0 B` alloc).
    pub fn upload_valid_vocab_mask(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        valid_mask: &[bool],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let vocab_size = self.header.vocab_size as usize;
        if valid_mask.len() < vocab_size {
            return Err(CortexError::OutputBufferTooSmall {
                got: valid_mask.len(),
                min: vocab_size,
            });
        }
        for (i, &flag) in valid_mask[..vocab_size].iter().enumerate() {
            let b = u8::from(flag);
            self.host_byte_scratch[i] = b;
            self.host_valid_vocab_mask[i] = b;
        }
        cortex.upload_device_buffer(
            self.scratch_buf,
            self.scratch.valid_vocab_mask,
            &self.host_byte_scratch[..vocab_size],
        )?;
        if self.shortlist_len > 0 {
            self.sync_shortlist_valid_mask(cortex)?;
        }
        Ok(())
    }

    /// **`[G-OPT-7]`** Zero all recurrent Dual-Slot `DeltaNet` `Conv1D` + state buffers, `GQA` KV
    /// caches, and `Q24.40` accumulators directly on GPU VRAM via `saebyeok_zero_f32` (`< 0.5 ms`
    /// vs `~50 ms` PCIe HtoD chunk loops, `0 B` heap allocation).
    pub fn reset_state(&mut self, cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
        self.ensure_live()?;
        self.active_deltanet_slot = 0;
        self.post_norm_i8_ready = false;
        self.post_norm_q8_1_ready = false;
        self.shared_expert_prelaunched_layer = None;
        self.zero_device_span_fast(cortex, self.state_buf, 0, self.state_buf_bytes)?;
        self.zero_device_span_fast(
            cortex,
            self.deltanet_slot_b_buf,
            0,
            self.deltanet_slot_b_bytes,
        )?;
        self.zero_kv_cache_buffer(cortex)?;
        let q24_bytes = (self.header.hidden_dim as usize) * 8 * MAX_BATCH_M;
        self.zero_device_span_fast(
            cortex,
            self.scratch_buf,
            self.scratch.q24_40_accum,
            q24_bytes,
        )
    }

    /// Look up the initial token embedding vector (`hidden_dim` floats) into `out_hidden`
    /// (`0 B` steady-state heap allocation; file-backed lookups use a safe `64 KiB` read-ahead
    /// window `[G-OPT-7]` eliminating per-token `seek + read` syscall overhead on window hits).
    pub fn begin_token_hidden(
        &mut self,
        token_id: u32,
        out_hidden: &mut [f32],
    ) -> Result<(), CortexError> {
        let h_dim = self.header.hidden_dim as usize;
        if out_hidden.len() < h_dim {
            return Err(CortexError::OutputBufferTooSmall {
                got: out_hidden.len(),
                min: h_dim,
            });
        }
        let vocab = self.header.vocab_size as usize;
        let tok = (token_id as usize).min(vocab.saturating_sub(1));
        let token_embed = self
            .token_embed
            .as_mut()
            .ok_or_else(|| hot_err("TokenEmbed unavailable on standalone MTP runtime"))?;
        match token_embed {
            HostTokenEmbed::InMemoryBf16(raw) => {
                let row_bytes = h_dim * 2;
                let base = tok * row_bytes;
                for (dst, chunk) in out_hidden[..h_dim]
                    .iter_mut()
                    .zip(raw[base..base + row_bytes].chunks_exact(2))
                {
                    *dst = bf16_le_to_f32([chunk[0], chunk[1]]);
                }
            }
            HostTokenEmbed::InMemoryF32(vals) => {
                let base = tok * h_dim;
                out_hidden[..h_dim].copy_from_slice(&vals[base..base + h_dim]);
            }
            HostTokenEmbed::InMemoryI8RowScale { data, scales } => {
                let base = tok * h_dim;
                let s = scales[tok];
                for (dst, &q) in out_hidden[..h_dim]
                    .iter_mut()
                    .zip(data[base..base + h_dim].iter())
                {
                    *dst = f32::from(q) * s;
                }
            }
            HostTokenEmbed::FileBacked {
                file,
                dtype,
                data_offset,
                data_len,
                scale_offset,
                scale_len,
                window_buf,
                window_file_off,
                window_valid_len,
                i8_scales_cache,
            } => {
                let elem_bytes = match *dtype {
                    HotTensorDtypeV3::BF16 => 2usize,
                    HotTensorDtypeV3::F32 => 4usize,
                    HotTensorDtypeV3::I8RowScale => 1usize,
                    HotTensorDtypeV3::F16 | HotTensorDtypeV3::Iq4Xs | HotTensorDtypeV3::Q4K => {
                        return Err(hot_err("unsupported TokenEmbed dtype"));
                    }
                };
                let row_bytes = h_dim * elem_bytes;
                let off = data_offset.saturating_add((tok as u64) * (row_bytes as u64));
                let data_end = data_offset.saturating_add(*data_len);
                let row_end = off.saturating_add(row_bytes as u64);

                let row_slice: &[u8] = if row_bytes <= window_buf.len() {
                    let win_end = window_file_off.saturating_add(*window_valid_len as u64);
                    if *window_valid_len == 0 || off < *window_file_off || row_end > win_end {
                        let read_cap = (data_end.saturating_sub(off) as usize)
                            .min(window_buf.len())
                            .max(row_bytes.min(window_buf.len()));
                        file.seek(SeekFrom::Start(off))
                            .map_err(|_| hot_err("failed to seek TokenEmbed window"))?;
                        file.read_exact(&mut window_buf[..read_cap])
                            .map_err(|_| hot_err("failed to read TokenEmbed window"))?;
                        *window_file_off = off;
                        *window_valid_len = read_cap;
                    }
                    let rel = (off - *window_file_off) as usize;
                    &window_buf[rel..rel + row_bytes]
                } else {
                    file.seek(SeekFrom::Start(off))
                        .map_err(|_| hot_err("failed to seek TokenEmbed row"))?;
                    file.read_exact(&mut self.host_byte_scratch[..row_bytes])
                        .map_err(|_| hot_err("failed to read TokenEmbed row"))?;
                    &self.host_byte_scratch[..row_bytes]
                };

                match *dtype {
                    HotTensorDtypeV3::BF16 => {
                        for (dst, chunk) in out_hidden[..h_dim]
                            .iter_mut()
                            .zip(row_slice.chunks_exact(2))
                        {
                            *dst = bf16_le_to_f32([chunk[0], chunk[1]]);
                        }
                    }
                    HotTensorDtypeV3::F32 => {
                        read_f32_slice_le(row_slice, &mut out_hidden[..h_dim]);
                    }
                    HotTensorDtypeV3::I8RowScale => {
                        let scale = if i8_scales_cache.len() == vocab {
                            i8_scales_cache[tok]
                        } else if (*scale_len as usize) == vocab * 4 {
                            let mut raw_scales = vec![0u8; vocab * 4];
                            file.seek(SeekFrom::Start(*scale_offset))
                                .map_err(|_| hot_err("failed to seek TokenEmbed scales"))?;
                            file.read_exact(&mut raw_scales)
                                .map_err(|_| hot_err("failed to read TokenEmbed scales"))?;
                            i8_scales_cache.resize(vocab, 0.0);
                            read_f32_slice_le(&raw_scales, i8_scales_cache);
                            i8_scales_cache[tok]
                        } else {
                            let s_off = scale_offset.saturating_add((tok as u64) * 4);
                            let mut s_buf = [0u8; 4];
                            file.seek(SeekFrom::Start(s_off))
                                .map_err(|_| hot_err("failed to seek TokenEmbed scale"))?;
                            file.read_exact(&mut s_buf)
                                .map_err(|_| hot_err("failed to read TokenEmbed scale"))?;
                            f32::from_le_bytes(s_buf)
                        };
                        for (dst, &b) in out_hidden[..h_dim].iter_mut().zip(row_slice.iter()) {
                            *dst = f32::from(b as i8) * scale;
                        }
                    }
                    HotTensorDtypeV3::F16 | HotTensorDtypeV3::Iq4Xs | HotTensorDtypeV3::Q4K => {}
                }
            }
        }
        Ok(())
    }

    /// Upload initial token hidden state and contiguous `[rope_cos | rope_sin]` tables for
    /// `pos_thw` once per token so all subsequent layers execute VRAM-resident (`0 B` heap alloc).
    pub fn begin_token_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        hidden_in: &[f32],
        pos_thw: [u32; 3],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let h_dim = self.header.hidden_dim as usize;
        if hidden_in.len() < h_dim {
            return Err(CortexError::OutputBufferTooSmall {
                got: hidden_in.len(),
                min: h_dim,
            });
        }
        self.post_norm_i8_ready = false;
        self.post_norm_q8_1_ready = false;
        self.shared_expert_prelaunched_layer = None;
        self.upload_f32_to_scratch(cortex, self.scratch.hidden, &hidden_in[..h_dim])?;
        self.upload_rope_tables_thw(cortex, pos_thw)
    }

    /// Upload batched initial hidden states (`m_width in 1..=4`) and per-token `[rope_cos | rope_sin]`
    /// tables onto device scratch (`0 B` heap alloc).
    pub fn begin_token_batch_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        hidden_batch: &[&[f32]],
        pos_thw_batch: &[[u32; 3]],
        m_width: usize,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if m_width == 0 || m_width > MAX_BATCH_M {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if hidden_batch.len() < m_width || pos_thw_batch.len() < m_width {
            return Err(CortexError::OutputBufferTooSmall {
                got: hidden_batch.len().min(pos_thw_batch.len()),
                min: m_width,
            });
        }
        let h_dim = self.header.hidden_dim as usize;
        let h_bytes = h_dim * 4;
        for (m, h_vec) in hidden_batch.iter().take(m_width).enumerate() {
            if h_vec.len() < h_dim {
                return Err(CortexError::OutputBufferTooSmall {
                    got: h_vec.len(),
                    min: h_dim,
                });
            }
            write_f32_slice_le(
                &h_vec[..h_dim],
                &mut self.host_byte_scratch[m * h_bytes..(m + 1) * h_bytes],
            );
        }
        cortex.upload_device_buffer(
            self.scratch_buf,
            self.scratch.hidden,
            &self.host_byte_scratch[..m_width * h_bytes],
        )?;
        if self.is_hc4 {
            let total_elems = (m_width * self.hc_count * h_dim) as u32;
            let threads = 256u32;
            let blocks = total_elems.max(1).div_ceil(threads);
            let target_layer = self.clamped_target_layer(cortex, 0);
            let rep_spec = KernelLaunchSpec::single_layer_1d(
                BUILTIN_HC4_REPLICATE_F32_MODULE_ID,
                blocks,
                threads,
                target_layer,
            );
            let rep_args = [
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hidden,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_streams,
                },
                KernelArg::U32(m_width as u32),
                KernelArg::U32(self.hc_count as u32),
                KernelArg::U32(h_dim as u32),
            ];
            cortex.launch_kernel_with_args(&rep_spec, &rep_args)?;
        }

        let rotary_dim = self.header.rotary_dim as usize;
        let half = rotary_dim / 2;
        if half > 0 {
            let half_bytes = half * 4;
            let stride = self.scratch.rope_pair_stride;
            let total_bytes = m_width * stride;
            self.host_byte_scratch[..total_bytes].fill(0);
            for (m, &pos_thw) in pos_thw_batch.iter().take(m_width).enumerate() {
                compute_mrope_cos_sin_f32(
                    rotary_dim,
                    pos_thw,
                    self.rope_theta,
                    &mut self.host_rope_cos[..half],
                    &mut self.host_rope_sin[..half],
                );
                let base = m * stride;
                write_f32_slice_le(
                    &self.host_rope_cos[..half],
                    &mut self.host_byte_scratch[base..base + half_bytes],
                );
                write_f32_slice_le(
                    &self.host_rope_sin[..half],
                    &mut self.host_byte_scratch[base + half_bytes..base + half_bytes * 2],
                );
            }
            self.upload_bytes_chunked_async(
                cortex,
                self.scratch_buf,
                self.scratch.rope_cos,
                total_bytes,
            )?;
        }
        self.post_norm_i8_ready = false;
        self.post_norm_q8_1_ready = false;
        self.shared_expert_prelaunched_layer = None;
        Ok(())
    }

    /// Execute batched (`m_width in 1..=4`) attention + residual + post-attention RMSNorm +
    /// batched `i8` quantization + batched MoE router + GPU Router Top-K (`saebyeok_moe_router_topk_f32`),
    /// downloading ONLY compact Top-K records (`<= 144 B/token`) without copying `8 KiB` `post_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_layer_attn_and_router_topk_batch_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        base_pos: usize,
        m_width: usize,
        top_k: usize,
        out_topk_ids: &mut [[u32; 16]; 4],
        out_topk_weights: &mut [[f32; 16]; 4],
        out_dispersions: &mut [f32; 4],
    ) -> Result<(), CortexError> {
        self.enqueue_layer_attn_and_router_topk_no_download(
            cortex, layer_idx, base_pos, m_width, top_k,
        )?;
        self.download_router_topk_records(
            cortex,
            m_width,
            out_topk_ids,
            out_topk_weights,
            out_dispersions,
        )
    }

    pub(super) fn enqueue_layer_attn_post_norm_and_router_batch_inner(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        base_pos: usize,
        m_width: usize,
    ) -> Result<(), CortexError> {
        let experts_per_layer = self.header.experts_per_layer as usize;
        let h_dim = self.header.hidden_dim as usize;
        let num_heads = self.header.num_heads as usize;
        let num_kv_heads = self.header.num_kv_heads as usize;
        let head_dim = self.header.head_dim as usize;
        let rotary_dim = self.header.rotary_dim as usize;
        let gqa_attn_dim = self.header.gqa_attn_dim();
        let gqa_kv_dim = self.header.gqa_kv_dim();
        let delta_k_heads = self.header.delta_num_k_heads as usize;
        let delta_v_heads = self.header.delta_num_v_heads as usize;
        let delta_head_dim = self.header.delta_head_dim as usize;
        let delta_v_dim = self.header.delta_value_dim();
        let delta_conv_dim = self.header.delta_conv_dim();
        let conv_kernel_dim = self.header.conv_kernel_dim as usize;

        let target_layer = self.clamped_target_layer(cortex, layer_idx);
        let rms_eps = self.header.rms_eps_f32();
        let attn_norm = self.layers[layer_idx].attn_norm;
        let post_attn_norm = self.layers[layer_idx].post_attn_norm;
        let attn_hc = self.layers[layer_idx].attn_hc;
        let mlp_hc = self.layers[layer_idx].mlp_hc;
        let router_gate = self.layers[layer_idx].router_gate;
        let attn_kind = self.layers[layer_idx].attn;
        let cache_needs_i8 = self
            .vq_cache
            .as_ref()
            .is_some_and(|c| !c.chunks.is_empty() && c.q4_quant_kind.is_none());
        let cache_needs_q8_1 = self
            .vq_cache
            .as_ref()
            .is_some_and(|c| !c.chunks.is_empty() && c.q4_quant_kind.is_some());
        let need_post_norm_i8 = self.layers[layer_idx].need_post_norm_i8 || cache_needs_i8;
        let need_post_norm_q8_1 = self.layers[layer_idx].need_post_norm_q8_1 || cache_needs_q8_1;
        self.post_norm_i8_ready = false;
        self.post_norm_q8_1_ready = false;
        self.shared_expert_prelaunched_layer = None;

        // 1. Batched pre-attention norm (`HC4` pre-mix on Qwen4, `RMSNorm` on Qwen3.6).
        if let Some(hc) = attn_hc {
            self.enqueue_hc4_pre_mix_batch(cortex, hc, m_width, self.scratch.norm, target_layer)?;
        } else {
            let an = attn_norm.ok_or_else(|| hot_err("missing LayerAttnNorm"))?;
            self.launch_rmsnorm_multihead(
                cortex,
                self.scratch_buf,
                self.scratch.hidden,
                an.data_offset,
                self.scratch_buf,
                self.scratch.norm,
                m_width as u32,
                h_dim as u32,
                rms_eps,
                target_layer,
            )?;
        }

        // 2. Batched Attention (`DeltaNet` with Dual-Slot staging or causal `GQA`).
        match attn_kind {
            LayerAttentionTensors::DeltaNet {
                in_proj_qkv,
                conv1d,
                in_proj_z,
                in_proj_b,
                in_proj_a,
                a_log,
                dt_bias,
                gated_norm,
                out_proj,
                conv_state_offset,
                state_offset,
                slot_b_conv_state_offset,
                slot_b_state_offset,
                deltanet_layer_idx,
            } => {
                let any_i8 = in_proj_qkv.dtype == HotTensorDtypeV3::I8RowScale
                    || in_proj_z.dtype == HotTensorDtypeV3::I8RowScale
                    || in_proj_b.dtype == HotTensorDtypeV3::I8RowScale
                    || in_proj_a.dtype == HotTensorDtypeV3::I8RowScale;
                let any_q4 = in_proj_qkv.q4_quant_kind().is_some()
                    || in_proj_z.q4_quant_kind().is_some()
                    || in_proj_b.q4_quant_kind().is_some()
                    || in_proj_a.q4_quant_kind().is_some();
                if any_i8 {
                    self.launch_batch_quantize_row_i8(
                        cortex,
                        self.scratch.norm,
                        self.scratch.quant_i8,
                        self.scratch.quant_scale,
                        h_dim as u32,
                        m_width as u32,
                        h_dim as u32,
                        self.scratch.quant_i8_stride as u32,
                        target_layer,
                    )?;
                }
                let norm_q8_1 = if any_q4 {
                    launch_quantize_q8_1_f32(
                        cortex,
                        self.scratch_buf,
                        self.scratch.norm,
                        self.scratch_buf,
                        self.scratch.q8_1_quant,
                        h_dim,
                        m_width,
                        h_dim,
                        self.scratch.q8_1_quant_stride,
                        target_layer,
                    )?;
                    Some((self.scratch.q8_1_quant, self.scratch.q8_1_quant_stride))
                } else {
                    None
                };
                self.launch_linear_batch_m4_with_q8_1(
                    cortex,
                    in_proj_qkv,
                    self.scratch.norm,
                    h_dim,
                    self.scratch.quant_i8,
                    self.scratch.quant_i8_stride,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.q_or_qkv_raw,
                    self.scratch.q_or_qkv_stride_elems,
                    m_width,
                    target_layer,
                )?;
                self.launch_linear_batch_m4_with_q8_1(
                    cortex,
                    in_proj_z,
                    self.scratch.norm,
                    h_dim,
                    self.scratch.quant_i8,
                    self.scratch.quant_i8_stride,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.z,
                    delta_v_dim,
                    m_width,
                    target_layer,
                )?;
                self.launch_linear_batch_m4_with_q8_1(
                    cortex,
                    in_proj_b,
                    self.scratch.norm,
                    h_dim,
                    self.scratch.quant_i8,
                    self.scratch.quant_i8_stride,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.b_raw,
                    delta_v_heads,
                    m_width,
                    target_layer,
                )?;
                self.launch_linear_batch_m4_with_q8_1(
                    cortex,
                    in_proj_a,
                    self.scratch.norm,
                    h_dim,
                    self.scratch.quant_i8,
                    self.scratch.quant_i8_stride,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.a_raw,
                    delta_v_heads,
                    m_width,
                    target_layer,
                )?;

                let (active_buf, active_conv_off, active_state_off) =
                    if self.active_deltanet_slot == 0 {
                        (self.state_buf, conv_state_offset, state_offset)
                    } else {
                        (
                            self.deltanet_slot_b_buf,
                            slot_b_conv_state_offset,
                            slot_b_state_offset,
                        )
                    };
                let (staging_buf, staging_conv_off, staging_state_off) =
                    if self.active_deltanet_slot == 0 {
                        (
                            self.deltanet_slot_b_buf,
                            slot_b_conv_state_offset,
                            slot_b_state_offset,
                        )
                    } else {
                        (self.state_buf, conv_state_offset, state_offset)
                    };

                // Anchor m = 0 updates `active_deltanet_slot` in-place (exact tau=1 state).
                self.launch_deltanet_conv_and_step(
                    cortex,
                    conv1d.data_offset,
                    a_log.data_offset,
                    dt_bias.data_offset,
                    gated_norm.data_offset,
                    self.scratch.q_or_qkv_raw,
                    self.scratch.q_gate_or_conv_out,
                    self.scratch.z,
                    self.scratch.b_raw,
                    self.scratch.a_raw,
                    active_buf,
                    active_conv_off,
                    active_state_off,
                    self.scratch.attn_inner,
                    delta_conv_dim,
                    conv_kernel_dim,
                    delta_k_heads,
                    delta_v_heads,
                    delta_head_dim,
                    rms_eps,
                    target_layer,
                )?;

                if m_width > 1 {
                    let conv_state_elems = conv_kernel_dim
                        .saturating_sub(1)
                        .saturating_mul(delta_conv_dim);
                    if conv_state_elems > 0 {
                        self.launch_copy_f32(
                            cortex,
                            staging_buf,
                            staging_conv_off,
                            active_buf,
                            active_conv_off,
                            conv_state_elems as u32,
                            target_layer,
                        )?;
                    }
                    let state_elems = delta_v_heads * delta_head_dim * delta_head_dim;
                    self.launch_copy_f32(
                        cortex,
                        staging_buf,
                        staging_state_off,
                        active_buf,
                        active_state_off,
                        state_elems as u32,
                        target_layer,
                    )?;

                    // Cache all draft `m = 1..M` step factors for exact partial `1 < tau < M` replay
                    // in 3 coalesced device copies (eliminates `6 * 30 = 180` launches per M=4 step).
                    let draft_m = m_width - 1;
                    let f_layer_base = self.scratch.deltanet_draft_factors
                        + deltanet_layer_idx * self.scratch.deltanet_draft_slot_stride;
                    self.launch_copy_f32(
                        cortex,
                        self.scratch_buf,
                        f_layer_base,
                        self.scratch_buf,
                        self.scratch.q_or_qkv_raw + self.scratch.q_or_qkv_stride_elems * 4,
                        (draft_m * self.scratch.q_or_qkv_stride_elems) as u32,
                        target_layer,
                    )?;
                    self.launch_copy_f32(
                        cortex,
                        self.scratch_buf,
                        f_layer_base + self.scratch.deltanet_draft_b_offset,
                        self.scratch_buf,
                        self.scratch.b_raw + delta_v_heads * 4,
                        (draft_m * delta_v_heads) as u32,
                        target_layer,
                    )?;
                    self.launch_copy_f32(
                        cortex,
                        self.scratch_buf,
                        f_layer_base + self.scratch.deltanet_draft_a_offset,
                        self.scratch_buf,
                        self.scratch.a_raw + delta_v_heads * 4,
                        (draft_m * delta_v_heads) as u32,
                        target_layer,
                    )?;

                    for m in 1..m_width {
                        let qkv_off =
                            self.scratch.q_or_qkv_raw + m * self.scratch.q_or_qkv_stride_elems * 4;
                        let conv_out_off = self.scratch.q_gate_or_conv_out
                            + m * self.scratch.q_or_qkv_stride_elems * 4;
                        let z_off = self.scratch.z + m * delta_v_dim * 4;
                        let b_off = self.scratch.b_raw + m * delta_v_heads * 4;
                        let a_off = self.scratch.a_raw + m * delta_v_heads * 4;
                        let inner_off = self.scratch.attn_inner
                            + m * self.scratch.attn_inner_stride_elems * 4;

                        // Drafts `m = 1..M-1` advance ONLY `staging_slot` (leaving `active_slot` untouched!).
                        self.launch_deltanet_conv_and_step(
                            cortex,
                            conv1d.data_offset,
                            a_log.data_offset,
                            dt_bias.data_offset,
                            gated_norm.data_offset,
                            qkv_off,
                            conv_out_off,
                            z_off,
                            b_off,
                            a_off,
                            staging_buf,
                            staging_conv_off,
                            staging_state_off,
                            inner_off,
                            delta_conv_dim,
                            conv_kernel_dim,
                            delta_k_heads,
                            delta_v_heads,
                            delta_head_dim,
                            rms_eps,
                            target_layer,
                        )?;
                    }
                }

                if out_proj.dtype == HotTensorDtypeV3::I8RowScale {
                    self.launch_batch_quantize_row_i8(
                        cortex,
                        self.scratch.attn_inner,
                        self.scratch.quant_i8,
                        self.scratch.quant_scale,
                        delta_v_dim as u32,
                        m_width as u32,
                        self.scratch.attn_inner_stride_elems as u32,
                        self.scratch.quant_i8_stride as u32,
                        target_layer,
                    )?;
                }
                self.launch_linear_batch_m4(
                    cortex,
                    out_proj,
                    self.scratch.attn_inner,
                    self.scratch.attn_inner_stride_elems,
                    self.scratch.quant_i8,
                    self.scratch.quant_i8_stride,
                    self.scratch.quant_scale,
                    self.scratch_buf,
                    self.scratch.attn_out,
                    h_dim,
                    m_width,
                    target_layer,
                )?;
            }
            LayerAttentionTensors::Gqa {
                q_proj,
                q_gate_proj,
                k_proj,
                v_proj,
                q_norm,
                k_norm,
                o_proj,
                k_cache_offset,
                v_cache_offset,
                k_scales_offset,
                v_scales_offset,
                gqa_layer_idx,
            } => {
                let any_i8 = q_proj.dtype == HotTensorDtypeV3::I8RowScale
                    || q_gate_proj.dtype == HotTensorDtypeV3::I8RowScale
                    || k_proj.dtype == HotTensorDtypeV3::I8RowScale
                    || v_proj.dtype == HotTensorDtypeV3::I8RowScale;
                let any_q4 = q_proj.q4_quant_kind().is_some()
                    || q_gate_proj.q4_quant_kind().is_some()
                    || k_proj.q4_quant_kind().is_some()
                    || v_proj.q4_quant_kind().is_some();
                if any_i8 {
                    self.launch_batch_quantize_row_i8(
                        cortex,
                        self.scratch.norm,
                        self.scratch.quant_i8,
                        self.scratch.quant_scale,
                        h_dim as u32,
                        m_width as u32,
                        h_dim as u32,
                        self.scratch.quant_i8_stride as u32,
                        target_layer,
                    )?;
                }
                let norm_q8_1 = if any_q4 {
                    launch_quantize_q8_1_f32(
                        cortex,
                        self.scratch_buf,
                        self.scratch.norm,
                        self.scratch_buf,
                        self.scratch.q8_1_quant,
                        h_dim,
                        m_width,
                        h_dim,
                        self.scratch.q8_1_quant_stride,
                        target_layer,
                    )?;
                    Some((self.scratch.q8_1_quant, self.scratch.q8_1_quant_stride))
                } else {
                    None
                };

                self.launch_linear_batch_m4_with_q8_1(
                    cortex,
                    q_proj,
                    self.scratch.norm,
                    h_dim,
                    self.scratch.quant_i8,
                    self.scratch.quant_i8_stride,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.q_or_qkv_raw,
                    self.scratch.q_or_qkv_stride_elems,
                    m_width,
                    target_layer,
                )?;
                self.launch_linear_batch_m4_with_q8_1(
                    cortex,
                    q_gate_proj,
                    self.scratch.norm,
                    h_dim,
                    self.scratch.quant_i8,
                    self.scratch.quant_i8_stride,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.q_gate_or_conv_out,
                    self.scratch.q_or_qkv_stride_elems,
                    m_width,
                    target_layer,
                )?;

                match self.kv_quant_mode {
                    KvQuantMode::F32 => {
                        let kv_base_bytes = base_pos
                            .checked_mul(gqa_kv_dim)
                            .and_then(|n| n.checked_mul(4))
                            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                        let k_base_off = k_cache_offset
                            .checked_add(kv_base_bytes)
                            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                        let v_base_off = v_cache_offset
                            .checked_add(kv_base_bytes)
                            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

                        self.launch_linear_batch_m4_with_q8_1(
                            cortex,
                            k_proj,
                            self.scratch.norm,
                            h_dim,
                            self.scratch.quant_i8,
                            self.scratch.quant_i8_stride,
                            self.scratch.quant_scale,
                            norm_q8_1,
                            self.kv_cache_buf,
                            k_base_off,
                            gqa_kv_dim,
                            m_width,
                            target_layer,
                        )?;
                        self.launch_linear_batch_m4_with_q8_1(
                            cortex,
                            v_proj,
                            self.scratch.norm,
                            h_dim,
                            self.scratch.quant_i8,
                            self.scratch.quant_i8_stride,
                            self.scratch.quant_scale,
                            norm_q8_1,
                            self.kv_cache_buf,
                            v_base_off,
                            gqa_kv_dim,
                            m_width,
                            target_layer,
                        )?;

                        self.launch_rmsnorm_multihead(
                            cortex,
                            self.kv_cache_buf,
                            k_base_off,
                            k_norm.data_offset,
                            self.kv_cache_buf,
                            k_base_off,
                            (m_width * num_kv_heads) as u32,
                            head_dim as u32,
                            rms_eps,
                            target_layer,
                        )?;

                        for m in 0..m_width {
                            let q_off = self.scratch.q_or_qkv_raw
                                + m * self.scratch.q_or_qkv_stride_elems * 4;
                            let qg_off = self.scratch.q_gate_or_conv_out
                                + m * self.scratch.q_or_qkv_stride_elems * 4;
                            let k_slot_off = k_base_off + m * gqa_kv_dim * 4;
                            let inner_off = self.scratch.attn_inner
                                + m * self.scratch.attn_inner_stride_elems * 4;
                            let cos_off = self.scratch.rope_cos + m * self.scratch.rope_pair_stride;
                            let sin_off = self.scratch.rope_sin + m * self.scratch.rope_pair_stride;

                            self.launch_rmsnorm_multihead(
                                cortex,
                                self.scratch_buf,
                                q_off,
                                q_norm.data_offset,
                                self.scratch_buf,
                                q_off,
                                num_heads as u32,
                                head_dim as u32,
                                rms_eps,
                                target_layer,
                            )?;
                            self.launch_rope_inplace_at(
                                cortex,
                                self.scratch_buf,
                                q_off,
                                cos_off,
                                sin_off,
                                num_heads as u32,
                                head_dim as u32,
                                rotary_dim as u32,
                                target_layer,
                            )?;
                            self.launch_rope_inplace_at(
                                cortex,
                                self.kv_cache_buf,
                                k_slot_off,
                                cos_off,
                                sin_off,
                                num_kv_heads as u32,
                                head_dim as u32,
                                rotary_dim as u32,
                                target_layer,
                            )?;

                            let gqa_threads = if head_dim == 256 { 256u32 } else { 32u32 };
                            let gqa_spec = KernelLaunchSpec::single_layer_1d(
                                BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID,
                                num_heads as u32,
                                gqa_threads,
                                target_layer,
                            );
                            let seq_len_u32 = u32::try_from(base_pos + m + 1)
                                .map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
                            let gqa_args = [
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.scratch_buf,
                                    byte_offset: q_off,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.scratch_buf,
                                    byte_offset: qg_off,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.kv_cache_buf,
                                    byte_offset: k_cache_offset,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.kv_cache_buf,
                                    byte_offset: v_cache_offset,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.scratch_buf,
                                    byte_offset: inner_off,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.scratch_buf,
                                    byte_offset: self.scratch.scores,
                                },
                                KernelArg::U32(seq_len_u32),
                                KernelArg::U32(num_heads as u32),
                                KernelArg::U32(num_kv_heads as u32),
                                KernelArg::U32(head_dim as u32),
                                KernelArg::U32(gqa_kv_dim as u32),
                            ];
                            cortex.launch_kernel_with_args(&gqa_spec, &gqa_args)?;
                        }
                    }
                    KvQuantMode::RhtInt8 => {
                        self.launch_linear_batch_m4_with_q8_1(
                            cortex,
                            k_proj,
                            self.scratch.norm,
                            h_dim,
                            self.scratch.quant_i8,
                            self.scratch.quant_i8_stride,
                            self.scratch.quant_scale,
                            norm_q8_1,
                            self.scratch_buf,
                            self.scratch.kv_tmp_k,
                            gqa_kv_dim,
                            m_width,
                            target_layer,
                        )?;
                        self.launch_linear_batch_m4_with_q8_1(
                            cortex,
                            v_proj,
                            self.scratch.norm,
                            h_dim,
                            self.scratch.quant_i8,
                            self.scratch.quant_i8_stride,
                            self.scratch.quant_scale,
                            norm_q8_1,
                            self.scratch_buf,
                            self.scratch.kv_tmp_v,
                            gqa_kv_dim,
                            m_width,
                            target_layer,
                        )?;
                        self.launch_rmsnorm_multihead(
                            cortex,
                            self.scratch_buf,
                            self.scratch.kv_tmp_k,
                            k_norm.data_offset,
                            self.scratch_buf,
                            self.scratch.kv_tmp_k,
                            (m_width * num_kv_heads) as u32,
                            head_dim as u32,
                            rms_eps,
                            target_layer,
                        )?;

                        let k_fb_off = self.scratch.rht_k_fallback
                            + gqa_layer_idx * self.scratch.rht_fallback_layer_stride;
                        let v_fb_off = self.scratch.rht_v_fallback
                            + gqa_layer_idx * self.scratch.rht_fallback_layer_stride;

                        for m in 0..m_width {
                            let q_off = self.scratch.q_or_qkv_raw
                                + m * self.scratch.q_or_qkv_stride_elems * 4;
                            let qg_off = self.scratch.q_gate_or_conv_out
                                + m * self.scratch.q_or_qkv_stride_elems * 4;
                            let k_tmp_off = self.scratch.kv_tmp_k + m * gqa_kv_dim * 4;
                            let v_tmp_off = self.scratch.kv_tmp_v + m * gqa_kv_dim * 4;
                            let inner_off = self.scratch.attn_inner
                                + m * self.scratch.attn_inner_stride_elems * 4;
                            let cos_off = self.scratch.rope_cos + m * self.scratch.rope_pair_stride;
                            let sin_off = self.scratch.rope_sin + m * self.scratch.rope_pair_stride;

                            self.launch_rmsnorm_multihead(
                                cortex,
                                self.scratch_buf,
                                q_off,
                                q_norm.data_offset,
                                self.scratch_buf,
                                q_off,
                                num_heads as u32,
                                head_dim as u32,
                                rms_eps,
                                target_layer,
                            )?;
                            self.launch_rope_inplace_at(
                                cortex,
                                self.scratch_buf,
                                q_off,
                                cos_off,
                                sin_off,
                                num_heads as u32,
                                head_dim as u32,
                                rotary_dim as u32,
                                target_layer,
                            )?;
                            self.launch_rope_inplace_at(
                                cortex,
                                self.scratch_buf,
                                k_tmp_off,
                                cos_off,
                                sin_off,
                                num_kv_heads as u32,
                                head_dim as u32,
                                rotary_dim as u32,
                                target_layer,
                            )?;
                            launch_rht_transform_f32(
                                cortex,
                                self.scratch_buf,
                                q_off,
                                self.scratch_buf,
                                q_off,
                                num_heads,
                                head_dim,
                                false,
                                target_layer,
                            )?;
                            launch_rht_kv_write_planar_i8_f32(
                                cortex,
                                self.scratch_buf,
                                k_tmp_off,
                                self.kv_cache_buf,
                                k_cache_offset,
                                self.kv_cache_buf,
                                k_scales_offset,
                                self.scratch_buf,
                                k_fb_off,
                                base_pos + m,
                                num_kv_heads,
                                head_dim,
                                RHT_RUNTIME_FALLBACK_SLOTS,
                                target_layer,
                            )?;
                            launch_rht_kv_write_planar_i8_f32(
                                cortex,
                                self.scratch_buf,
                                v_tmp_off,
                                self.kv_cache_buf,
                                v_cache_offset,
                                self.kv_cache_buf,
                                v_scales_offset,
                                self.scratch_buf,
                                v_fb_off,
                                base_pos + m,
                                num_kv_heads,
                                head_dim,
                                RHT_RUNTIME_FALLBACK_SLOTS,
                                target_layer,
                            )?;

                            let seq_len_u32 = u32::try_from(base_pos + m + 1)
                                .map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
                            let rht_spec = KernelLaunchSpec::single_layer_1d(
                                BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID,
                                num_heads as u32,
                                32,
                                target_layer,
                            );
                            let rht_args = [
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.scratch_buf,
                                    byte_offset: q_off,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.scratch_buf,
                                    byte_offset: qg_off,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.kv_cache_buf,
                                    byte_offset: k_cache_offset,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.kv_cache_buf,
                                    byte_offset: k_scales_offset,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.scratch_buf,
                                    byte_offset: k_fb_off,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.kv_cache_buf,
                                    byte_offset: v_cache_offset,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.kv_cache_buf,
                                    byte_offset: v_scales_offset,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.scratch_buf,
                                    byte_offset: v_fb_off,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.scratch_buf,
                                    byte_offset: inner_off,
                                },
                                KernelArg::DeviceBuffer {
                                    buffer_id: self.scratch_buf,
                                    byte_offset: self.scratch.scores,
                                },
                                KernelArg::U32(seq_len_u32),
                                KernelArg::U32(num_heads as u32),
                                KernelArg::U32(num_kv_heads as u32),
                                KernelArg::U32(head_dim as u32),
                                KernelArg::U32((1u32 << 16) | (RHT_RUNTIME_FALLBACK_SLOTS as u32)),
                            ];
                            cortex.launch_kernel_with_args(&rht_spec, &rht_args)?;
                        }
                    }
                }

                if o_proj.dtype == HotTensorDtypeV3::I8RowScale {
                    self.launch_batch_quantize_row_i8(
                        cortex,
                        self.scratch.attn_inner,
                        self.scratch.quant_i8,
                        self.scratch.quant_scale,
                        gqa_attn_dim as u32,
                        m_width as u32,
                        self.scratch.attn_inner_stride_elems as u32,
                        self.scratch.quant_i8_stride as u32,
                        target_layer,
                    )?;
                }
                self.launch_linear_batch_m4(
                    cortex,
                    o_proj,
                    self.scratch.attn_inner,
                    self.scratch.attn_inner_stride_elems,
                    self.scratch.quant_i8,
                    self.scratch.quant_i8_stride,
                    self.scratch.quant_scale,
                    self.scratch_buf,
                    self.scratch.attn_out,
                    h_dim,
                    m_width,
                    target_layer,
                )?;
            }
        }

        // 3 + 4 + 5. Residual injection + post-attention RMSNorm + `Q8_1` activation quantization:
        // When standard residual + Q4 MoE (`h_dim % 256 == 0`), fuse all 3 into ONE PTX launch!
        let pn_q8_1 = if attn_hc.is_none()
            && mlp_hc.is_none()
            && need_post_norm_q8_1
            && h_dim >= 256
            && h_dim % 256 == 0
        {
            let pn = post_attn_norm.ok_or_else(|| hot_err("missing LayerPostAttnNorm"))?;
            launch_fused_residual_rmsnorm_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.hidden,
                self.scratch_buf,
                self.scratch.attn_out,
                self.weights_buf,
                pn.data_offset,
                self.scratch_buf,
                self.scratch.post_norm_batch,
                self.scratch_buf,
                self.scratch.q8_1_post_norm,
                h_dim,
                m_width,
                self.scratch.q8_1_post_norm_stride,
                rms_eps,
                self.zero_centered_rms_norm,
                1.0,
                target_layer,
            )?;
            if need_post_norm_i8 {
                self.launch_batch_quantize_row_i8(
                    cortex,
                    self.scratch.post_norm_batch,
                    self.scratch.post_norm_i8,
                    self.scratch.post_norm_scale,
                    h_dim as u32,
                    m_width as u32,
                    h_dim as u32,
                    self.scratch.post_norm_i8_stride as u32,
                    target_layer,
                )?;
                self.post_norm_i8_ready = true;
            }
            self.post_norm_q8_1_ready = true;
            Some((
                self.scratch.q8_1_post_norm,
                self.scratch.q8_1_post_norm_stride,
            ))
        } else {
            if attn_hc.is_some() {
                self.launch_hc4_post_inject_batch(
                    cortex,
                    self.scratch.attn_out,
                    m_width,
                    target_layer,
                )?;
            } else {
                self.launch_residual_scale_add(
                    cortex,
                    self.scratch.hidden,
                    self.scratch.attn_out,
                    (m_width * h_dim) as u32,
                    1.0,
                    target_layer,
                )?;
            }

            if let Some(hc) = mlp_hc {
                self.enqueue_hc4_pre_mix_batch(
                    cortex,
                    hc,
                    m_width,
                    self.scratch.post_norm_batch,
                    target_layer,
                )?;
                self.launch_zero_f32(
                    cortex,
                    self.scratch.hidden,
                    (m_width * h_dim) as u32,
                    target_layer,
                )?;
            } else {
                let pn = post_attn_norm.ok_or_else(|| hot_err("missing LayerPostAttnNorm"))?;
                self.launch_rmsnorm_multihead(
                    cortex,
                    self.scratch_buf,
                    self.scratch.hidden,
                    pn.data_offset,
                    self.scratch_buf,
                    self.scratch.post_norm_batch,
                    m_width as u32,
                    h_dim as u32,
                    rms_eps,
                    target_layer,
                )?;
            }

            if need_post_norm_i8 {
                self.launch_batch_quantize_row_i8(
                    cortex,
                    self.scratch.post_norm_batch,
                    self.scratch.post_norm_i8,
                    self.scratch.post_norm_scale,
                    h_dim as u32,
                    m_width as u32,
                    h_dim as u32,
                    self.scratch.post_norm_i8_stride as u32,
                    target_layer,
                )?;
                self.post_norm_i8_ready = true;
            }
            if need_post_norm_q8_1 && h_dim >= 256 && h_dim % 256 == 0 {
                launch_quantize_q8_1_f32(
                    cortex,
                    self.scratch_buf,
                    self.scratch.post_norm_batch,
                    self.scratch_buf,
                    self.scratch.q8_1_post_norm,
                    h_dim,
                    m_width,
                    h_dim,
                    self.scratch.q8_1_post_norm_stride,
                    target_layer,
                )?;
                self.post_norm_q8_1_ready = true;
                Some((
                    self.scratch.q8_1_post_norm,
                    self.scratch.q8_1_post_norm_stride,
                ))
            } else {
                None
            }
        };

        // 6. Batched MoE router gate logits (`[m_width, E]` -> `router_batch`).
        self.launch_linear_batch_m4_with_q8_1(
            cortex,
            router_gate,
            self.scratch.post_norm_batch,
            h_dim,
            self.scratch.post_norm_i8,
            self.scratch.post_norm_i8_stride,
            self.scratch.post_norm_scale,
            pn_q8_1,
            self.scratch_buf,
            self.scratch.router_batch,
            experts_per_layer,
            m_width,
            target_layer,
        )
    }

    /// Download `post_norm_batch[m]` on-demand ONLY for tokens whose bit `(m_mask & (1 << m))` is
    /// set (e.g. cold CPU misses or final-layer sleep), avoiding `8 KiB` DtoH on all-GPU layers.
    pub fn download_layer_post_norm_batch_on_demand(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        m_mask: u8,
        out_post_norm: &mut [&mut [f32]],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if m_mask == 0 {
            return Ok(());
        }
        let h_dim = self.header.hidden_dim as usize;
        let h_bytes = h_dim * 4;
        let mut first_m = MAX_BATCH_M;
        let mut last_m = 0usize;
        for m in 0..MAX_BATCH_M {
            if (m_mask & (1u8 << m)) == 0 {
                continue;
            }
            if m >= out_post_norm.len() {
                return Err(CortexError::OutputBufferTooSmall {
                    got: out_post_norm.len(),
                    min: m + 1,
                });
            }
            if out_post_norm[m].len() < h_dim {
                return Err(CortexError::OutputBufferTooSmall {
                    got: out_post_norm[m].len(),
                    min: h_dim,
                });
            }
            if first_m == MAX_BATCH_M {
                first_m = m;
            }
            last_m = m;
        }
        if first_m == MAX_BATCH_M {
            return Ok(());
        }
        let span_count = last_m - first_m + 1;
        let span_bytes = span_count * h_bytes;
        cortex.download_device_buffer(
            self.scratch_buf,
            self.scratch.post_norm_batch + first_m * h_bytes,
            &mut self.host_byte_scratch[..span_bytes],
        )?;
        for m in first_m..=last_m {
            if (m_mask & (1u8 << m)) == 0 {
                continue;
            }
            let rel = (m - first_m) * h_bytes;
            read_f32_slice_le(
                &self.host_byte_scratch[rel..rel + h_bytes],
                &mut out_post_norm[m][..h_dim],
            );
        }
        Ok(())
    }

    /// Download device-resident batched hidden states `[m_width, hidden_dim]` (for diagnostics,
    /// final-layer sleep, or bit-exact verification).
    pub fn download_hidden_batch_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        m_width: usize,
        out_hidden: &mut [&mut [f32]],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if m_width == 0 || m_width > MAX_BATCH_M {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if out_hidden.len() < m_width {
            return Err(CortexError::OutputBufferTooSmall {
                got: out_hidden.len(),
                min: m_width,
            });
        }
        let h_dim = self.header.hidden_dim as usize;
        let h_bytes = h_dim * 4;
        cortex.download_device_buffer(
            self.scratch_buf,
            self.scratch.hidden,
            &mut self.host_byte_scratch[..m_width * h_bytes],
        )?;
        for (m, dst) in out_hidden.iter_mut().take(m_width).enumerate() {
            if dst.len() < h_dim {
                return Err(CortexError::OutputBufferTooSmall {
                    got: dst.len(),
                    min: h_dim,
                });
            }
            read_f32_slice_le(
                &self.host_byte_scratch[m * h_bytes..(m + 1) * h_bytes],
                &mut dst[..h_dim],
            );
        }
        Ok(())
    }

    /// Asynchronously enqueue all GPU-resident experts (`VQ165` elastic cache + `I8RowScale` hot
    /// experts + optional shared expert) across `m_width in 1..=4` tokens using 2D fused PTX
    /// launches and strictly associative `Q24.40` `i64` atomic accumulation (`0` stream syncs,
    /// `0 B` steady-state heap allocation).
    pub fn enqueue_layer_gpu_experts_2d_q24_40_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        m_width: usize,
        per_token_gpu_experts: &[&[(u32, f32)]],
        include_shared: bool,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        if m_width == 0 || m_width > MAX_BATCH_M {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if per_token_gpu_experts.len() < m_width {
            return Err(CortexError::OutputBufferTooSmall {
                got: per_token_gpu_experts.len(),
                min: m_width,
            });
        }

        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        let target_layer = self.clamped_target_layer(cortex, layer_idx);

        // Fixed stack buffers (`0 B` heap alloc): up to `MAX_FUSED_EXPERT_PAIRS` per pass.
        let mut vq_pairs: [(usize, DeviceBufferId, usize, ColdExpertVqFfnHeader, f32);
            MAX_FUSED_EXPERT_PAIRS] = [(
            0,
            DeviceBufferId(0),
            0,
            ColdExpertVqFfnHeader::from_le_bytes(&[0u8; 64]),
            0.0,
        ); MAX_FUSED_EXPERT_PAIRS];
        let mut vq_count = 0usize;
        let mut q4_pairs: [(usize, DeviceBufferId, usize, ColdExpertQ4FfnHeader, f32);
            MAX_FUSED_EXPERT_PAIRS] = [(
            0,
            DeviceBufferId(0),
            0,
            ColdExpertQ4FfnHeader::from_le_bytes(&[0u8; 64]),
            0.0,
        ); MAX_FUSED_EXPERT_PAIRS];
        let mut q4_count = 0usize;

        let dummy_tref = self.layers[layer_idx].router_gate;
        let dummy_exp = ExpertTensors {
            gate: dummy_tref,
            up: dummy_tref,
            down: dummy_tref,
        };
        let mut i8_pairs: [(usize, DeviceBufferId, ExpertTensors, f32); MAX_FUSED_EXPERT_PAIRS] =
            [(0, DeviceBufferId(0), dummy_exp, 0.0); MAX_FUSED_EXPERT_PAIRS];
        let mut i8_count = 0usize;
        let mut f32_pairs: [(usize, ExpertTensors, f32); MAX_FUSED_EXPERT_PAIRS] =
            [(0, dummy_exp, 0.0); MAX_FUSED_EXPERT_PAIRS];
        let mut f32_count = 0usize;

        let ensure_pn_i8 = |this: &mut Self, cortex: &mut dyn HotCortexPort| -> Result<(), CortexError> {
            if !this.post_norm_i8_ready {
                this.launch_batch_quantize_row_i8(
                    cortex,
                    this.scratch.post_norm_batch,
                    this.scratch.post_norm_i8,
                    this.scratch.post_norm_scale,
                    h_dim as u32,
                    m_width as u32,
                    h_dim as u32,
                    this.scratch.post_norm_i8_stride as u32,
                    target_layer,
                )?;
                this.post_norm_i8_ready = true;
            }
            Ok(())
        };

        for (m, pairs) in per_token_gpu_experts.iter().take(m_width).enumerate() {
            for &(expert_id, weight) in *pairs {
                if let Some(&hot_exp) = self.layers[layer_idx].hot_experts.get(&expert_id) {
                    if hot_exp.gate.dtype == HotTensorDtypeV3::I8RowScale
                        && hot_exp.up.dtype == HotTensorDtypeV3::I8RowScale
                        && hot_exp.down.dtype == HotTensorDtypeV3::I8RowScale
                    {
                        if i8_count >= MAX_FUSED_EXPERT_PAIRS {
                            ensure_pn_i8(self, cortex)?;
                            self.flush_i8_2d_q24_40_batch(
                                cortex,
                                &i8_pairs[..i8_count],
                                m_width,
                                target_layer,
                            )?;
                            i8_count = 0;
                        }
                        i8_pairs[i8_count] = (m, self.weights_buf, hot_exp, weight);
                        i8_count += 1;
                    } else {
                        if f32_count >= MAX_FUSED_EXPERT_PAIRS {
                            return Err(CortexError::InvalidKernelLaunchConfig);
                        }
                        f32_pairs[f32_count] = (m, hot_exp, weight);
                        f32_count += 1;
                    }
                } else if let Some(cache) = self.vq_cache.as_ref() {
                    let gslot = cache
                        .find_slot_index(layer_idx, expert_id)
                        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                    let (cbuf, coff) = cache
                        .slot_location(gslot)
                        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                    let slot = cache.global_slots[gslot];
                    if slot.is_i8 {
                        if i8_count >= MAX_FUSED_EXPERT_PAIRS {
                            ensure_pn_i8(self, cortex)?;
                            self.flush_i8_2d_q24_40_batch(
                                cortex,
                                &i8_pairs[..i8_count],
                                m_width,
                                target_layer,
                            )?;
                            i8_count = 0;
                        }
                        let i8_exp = packed_i8_slot_expert_tensors(coff, h_dim, i_dim);
                        i8_pairs[i8_count] = (m, cbuf, i8_exp, weight);
                        i8_count += 1;
                    } else if let Some(q4_hdr) = slot.q4_hdr {
                        if q4_count >= MAX_FUSED_EXPERT_PAIRS {
                            self.flush_q4_2d_q24_40_batch(
                                cortex,
                                &q4_pairs[..q4_count],
                                m_width,
                                target_layer,
                            )?;
                            q4_count = 0;
                        }
                        q4_pairs[q4_count] = (m, cbuf, coff, q4_hdr, weight);
                        q4_count += 1;
                    } else {
                        if vq_count >= MAX_FUSED_EXPERT_PAIRS {
                            ensure_pn_i8(self, cortex)?;
                            self.flush_vq165_2d_q24_40_batch(
                                cortex,
                                &vq_pairs[..vq_count],
                                m_width,
                                target_layer,
                            )?;
                            vq_count = 0;
                        }
                        vq_pairs[vq_count] = (m, cbuf, coff, slot.hdr, weight);
                        vq_count += 1;
                    }
                } else {
                    return Err(CortexError::InvalidKernelLaunchConfig);
                }
            }
        }

        // Optional shared expert: fuse straight into the 2D I8 batch when ungated & I8RowScale
        // (unless `[G-OPT-5]` already pre-launched it ahead of `router_topk_out` DtoH!).
        let effective_include_shared =
            include_shared && self.shared_expert_prelaunched_layer != Some(layer_idx);
        let mut run_shared_fallback = false;
        if effective_include_shared {
            if let Some(shared) = self.layers[layer_idx].shared_expert {
                let sg = self.layers[layer_idx].shared_expert_scalar_gate;
                if sg.is_none()
                    && shared.gate.dtype == HotTensorDtypeV3::I8RowScale
                    && shared.up.dtype == HotTensorDtypeV3::I8RowScale
                    && shared.down.dtype == HotTensorDtypeV3::I8RowScale
                {
                    for m in 0..m_width {
                        if i8_count >= MAX_FUSED_EXPERT_PAIRS {
                            ensure_pn_i8(self, cortex)?;
                            self.flush_i8_2d_q24_40_batch(
                                cortex,
                                &i8_pairs[..i8_count],
                                m_width,
                                target_layer,
                            )?;
                            i8_count = 0;
                        }
                        i8_pairs[i8_count] = (m, self.weights_buf, shared, 1.0f32);
                        i8_count += 1;
                    }
                } else {
                    run_shared_fallback = true;
                }
            }
        }

        if vq_count > 0 || i8_count > 0 {
            ensure_pn_i8(self, cortex)?;
        }
        if vq_count > 0 {
            // Sort `(m, cbuf, coff, ...)` by expert address so tokens sharing an expert execute
            // on adjacent `blockIdx.y` slices and hit L2 cache (`Q24.40` `i64` sum is associative).
            vq_pairs[..vq_count].sort_unstable_by_key(|p| (p.1.0, p.2, p.0));
            self.flush_vq165_2d_q24_40_batch(cortex, &vq_pairs[..vq_count], m_width, target_layer)?;
        }
        if q4_count > 0 {
            q4_pairs[..q4_count].sort_unstable_by_key(|p| (p.3.quant_kind, p.1.0, p.2, p.0));
            self.flush_q4_2d_q24_40_batch(cortex, &q4_pairs[..q4_count], m_width, target_layer)?;
        }
        if i8_count > 0 {
            i8_pairs[..i8_count].sort_unstable_by_key(|p| (p.1.0, p.2.gate.data_offset, p.0));
            self.flush_i8_2d_q24_40_batch(cortex, &i8_pairs[..i8_count], m_width, target_layer)?;
        }

        // Fallback for sigmoid-scalar-gated shared expert or synthetic F32/Q4 hot experts.
        // Enqueue `SharedExpert` before `f32_pairs` so residual addition order `(hidden + shared) + hot`
        // is 0-ULP bit-identical to `[G-OPT-5]` `run_layer_attn_shared_and_router_topk_batch_on_device`.
        if run_shared_fallback {
            if let Some(shared) = self.layers[layer_idx].shared_expert {
                let sg = self.layers[layer_idx].shared_expert_scalar_gate;
                let shared_needs_i8 = sg.is_some_and(|t| t.dtype == HotTensorDtypeV3::I8RowScale)
                    || shared.gate.dtype == HotTensorDtypeV3::I8RowScale
                    || shared.up.dtype == HotTensorDtypeV3::I8RowScale;
                if shared_needs_i8 {
                    ensure_pn_i8(self, cortex)?;
                }
                self.enqueue_shared_expert_fallback_batch_inner(
                    cortex,
                    shared,
                    sg,
                    m_width,
                    h_dim,
                    i_dim,
                    target_layer,
                )?;
            }
        }
        for &(m, exp, weight) in &f32_pairs[..f32_count] {
            self.enqueue_single_expert_fallback_to_hidden(
                cortex,
                exp,
                m,
                weight,
                None,
                h_dim,
                i_dim,
                target_layer,
            )?;
        }
        Ok(())
    }

    /// Upload optional per-token host cold-expert `Q24.40` `i64` deltas (for tokens indicated by
    /// `host_mask`) via the zero-sync async staging ring and launch
    /// `saebyeok_q24_40_commit_hidden_f32` to commit `(q24_40_accum + host_cold_q24_40) * 2^-40`
    /// onto `scratch.hidden` and zero `q24_40_accum` for the next layer (`0` host syncs!).
    pub fn enqueue_commit_layer_q24_40_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        m_width: usize,
        host_cold_q24_40_opt: Option<&[&[i64]]>,
        host_mask: u8,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        if m_width == 0 || m_width > MAX_BATCH_M {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let h_dim = self.header.hidden_dim as usize;
        let target_layer = self.clamped_target_layer(cortex, layer_idx);

        let effective_mask = if let Some(host_slices) = host_cold_q24_40_opt {
            let masked = host_mask & ((1u8 << m_width) - 1);
            if masked != 0 {
                let row_bytes = h_dim * 8;
                for m in 0..m_width {
                    if (masked & (1u8 << m)) == 0 {
                        continue;
                    }
                    if m >= host_slices.len() {
                        return Err(CortexError::OutputBufferTooSmall {
                            got: host_slices.len(),
                            min: m + 1,
                        });
                    }
                    if host_slices[m].len() < h_dim {
                        return Err(CortexError::OutputBufferTooSmall {
                            got: host_slices[m].len(),
                            min: h_dim,
                        });
                    }
                    for (i, &val) in host_slices[m][..h_dim].iter().enumerate() {
                        self.host_byte_scratch[i * 8..(i + 1) * 8]
                            .copy_from_slice(&val.to_le_bytes());
                    }
                    self.upload_bytes_chunked_async(
                        cortex,
                        self.scratch_buf,
                        self.scratch.host_cold_q24_40 + m * row_bytes,
                        row_bytes,
                    )?;
                }
            }
            masked
        } else {
            0u8
        };

        let threads = 128u32;
        let grid_x = (h_dim as u32).max(1).div_ceil(threads);
        let spec = KernelLaunchSpec::single_layer_2d(
            BUILTIN_Q24_40_COMMIT_HIDDEN_F32_MODULE_ID,
            grid_x,
            m_width as u32,
            threads,
            target_layer,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.hidden,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.q24_40_accum,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.host_cold_q24_40,
            },
            KernelArg::U32(h_dim as u32),
            KernelArg::U32(m_width as u32),
            KernelArg::U32(h_dim as u32),
            KernelArg::U32(h_dim as u32),
            KernelArg::U32(u32::from(effective_mask)),
        ];
        cortex.launch_kernel_with_args(&spec, &args)?;
        self.post_norm_i8_ready = false;
        self.post_norm_q8_1_ready = false;
        self.shared_expert_prelaunched_layer = None;
        if self.layers[layer_idx].mlp_hc.is_some() {
            self.launch_hc4_post_inject_batch(
                cortex,
                self.scratch.hidden,
                m_width,
                target_layer,
            )?;
        }
        Ok(())
    }

    /// Execute Qwen4 Layer-1 `PLE` injection (`qwen4_reference_math.md` §2.3) directly onto
    /// device-resident `scratch.hc_streams` prior to `attn_hyper_connection`, with Dual-Slot
    /// `ple_conv_state` rollback matching `DeltaNet` for `100%` bit-exact `M = 1..4` parity.
    pub fn enqueue_ple_inject_batch_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        ple_emb_batch: &[&[f32]],
        m_width: usize,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if layer_idx >= self.layers.len() || m_width == 0 || m_width > MAX_BATCH_M {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let Some(ple) = self.layers[layer_idx].ple else {
            return Ok(());
        };
        if ple_emb_batch.len() < m_width {
            return Err(CortexError::OutputBufferTooSmall {
                got: ple_emb_batch.len(),
                min: m_width,
            });
        }
        let h_dim = self.header.hidden_dim as usize;
        let hc_count = self.hc_count;
        let hc_flat = hc_count * h_dim;
        let h_bytes = h_dim * 4;
        for (m, emb) in ple_emb_batch.iter().take(m_width).enumerate() {
            if emb.len() < h_dim {
                return Err(CortexError::OutputBufferTooSmall {
                    got: emb.len(),
                    min: h_dim,
                });
            }
            write_f32_slice_le(
                &emb[..h_dim],
                &mut self.host_byte_scratch[m * h_bytes..(m + 1) * h_bytes],
            );
        }
        self.upload_bytes_chunked_async(
            cortex,
            self.scratch_buf,
            self.scratch.ple_in,
            m_width * h_bytes,
        )?;

        let target_layer = self.clamped_target_layer(cortex, layer_idx);
        let rms_eps = self.header.rms_eps_f32();
        let any_i8 = ple.key_proj.dtype == HotTensorDtypeV3::I8RowScale
            || ple.value_proj.dtype == HotTensorDtypeV3::I8RowScale;
        let any_q4 = ple.key_proj.q4_quant_kind().is_some()
            || ple.value_proj.q4_quant_kind().is_some();
        if any_i8 {
            self.launch_batch_quantize_row_i8(
                cortex,
                self.scratch.ple_in,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                h_dim as u32,
                m_width as u32,
                h_dim as u32,
                self.scratch.quant_i8_stride as u32,
                target_layer,
            )?;
        }
        let ple_q8_1 = if any_q4 {
            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.ple_in,
                self.scratch_buf,
                self.scratch.q8_1_quant,
                h_dim,
                m_width,
                h_dim,
                self.scratch.q8_1_quant_stride,
                target_layer,
            )?;
            Some((self.scratch.q8_1_quant, self.scratch.q8_1_quant_stride))
        } else {
            None
        };
        self.launch_linear_batch_m4_with_q8_1(
            cortex,
            ple.key_proj,
            self.scratch.ple_in,
            h_dim,
            self.scratch.quant_i8,
            self.scratch.quant_i8_stride,
            self.scratch.quant_scale,
            ple_q8_1,
            self.scratch_buf,
            self.scratch.ple_k,
            hc_flat,
            m_width,
            target_layer,
        )?;
        self.launch_linear_batch_m4_with_q8_1(
            cortex,
            ple.value_proj,
            self.scratch.ple_in,
            h_dim,
            self.scratch.quant_i8,
            self.scratch.quant_i8_stride,
            self.scratch.quant_scale,
            ple_q8_1,
            self.scratch_buf,
            self.scratch.ple_v,
            h_dim,
            m_width,
            target_layer,
        )?;

        let zc = u32::from(self.zero_centered_rms_norm);
        let gnorm_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_HC4_GROUPED_RMSNORM_F32_MODULE_ID,
            (m_width * hc_count) as u32,
            256,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &gnorm_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.ple_k,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.weights_buf,
                    byte_offset: ple.norm_key.data_offset,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.ple_k,
                },
                KernelArg::U32(m_width as u32),
                KernelArg::U32(hc_count as u32),
                KernelArg::U32(h_dim as u32),
                KernelArg::F32(rms_eps),
                KernelArg::U32(zc),
            ],
        )?;
        cortex.launch_kernel_with_args(
            &gnorm_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_streams,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.weights_buf,
                    byte_offset: ple.norm_query.data_offset,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_norm,
                },
                KernelArg::U32(m_width as u32),
                KernelArg::U32(hc_count as u32),
                KernelArg::U32(h_dim as u32),
                KernelArg::F32(rms_eps),
                KernelArg::U32(zc),
            ],
        )?;

        let gate_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_PLE_GATE_VFLAT_F32_MODULE_ID,
            (m_width * hc_count) as u32,
            256,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &gate_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.ple_k,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_norm,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.ple_v,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.ple_vflat,
                },
                KernelArg::U32(m_width as u32),
                KernelArg::U32(hc_count as u32),
                KernelArg::U32(h_dim as u32),
            ],
        )?;

        cortex.launch_kernel_with_args(
            &gnorm_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.ple_vflat,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.weights_buf,
                    byte_offset: ple.norm_conv.data_offset,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.ple_vtilde,
                },
                KernelArg::U32(m_width as u32),
                KernelArg::U32(hc_count as u32),
                KernelArg::U32(h_dim as u32),
                KernelArg::F32(rms_eps),
                KernelArg::U32(zc),
            ],
        )?;

        let (active_buf, active_off, staging_buf, staging_off) = if self.active_deltanet_slot == 0
        {
            (
                self.state_buf,
                self.ple_conv_state_a_offset,
                self.deltanet_slot_b_buf,
                self.ple_conv_state_b_offset,
            )
        } else {
            (
                self.deltanet_slot_b_buf,
                self.ple_conv_state_b_offset,
                self.state_buf,
                self.ple_conv_state_a_offset,
            )
        };
        let conv_threads = 256u32;
        let conv_blocks = (hc_flat as u32).max(1).div_ceil(conv_threads);
        let conv_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_PLE_DILATED_CONV_ADD_F32_MODULE_ID,
            conv_blocks,
            conv_threads,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &conv_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_streams,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.ple_vflat,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.ple_vtilde,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.weights_buf,
                    byte_offset: ple.conv1d.data_offset,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: active_buf,
                    byte_offset: active_off,
                },
                KernelArg::U32(hc_flat as u32),
            ],
        )?;
        if m_width > 1 {
            self.launch_copy_f32(
                cortex,
                staging_buf,
                staging_off,
                active_buf,
                active_off,
                (9 * hc_flat) as u32,
                target_layer,
            )?;
            self.launch_copy_f32(
                cortex,
                self.scratch_buf,
                self.scratch.ple_draft_vtilde,
                self.scratch_buf,
                self.scratch.ple_vtilde + hc_flat * 4,
                ((m_width - 1) * hc_flat) as u32,
                target_layer,
            )?;
            for m in 1..m_width {
                let row_off = m * hc_flat * 4;
                cortex.launch_kernel_with_args(
                    &conv_spec,
                    &[
                        KernelArg::DeviceBuffer {
                            buffer_id: self.scratch_buf,
                            byte_offset: self.scratch.hc_streams + row_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.scratch_buf,
                            byte_offset: self.scratch.ple_vflat + row_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.scratch_buf,
                            byte_offset: self.scratch.ple_vtilde + row_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.weights_buf,
                            byte_offset: ple.conv1d.data_offset,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: staging_buf,
                            byte_offset: staging_off,
                        },
                        KernelArg::U32(hc_flat as u32),
                    ],
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn enqueue_hc4_pre_mix_batch(
        &self,
        cortex: &mut dyn HotCortexPort,
        hc: HcBlockTensors,
        m_width: usize,
        out_x_offset: usize,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let h_dim = self.header.hidden_dim as usize;
        let hc_count = self.hc_count;
        let hc_lowrank = self.hc_lowrank;
        let hc_flat = hc_count * h_dim;
        let rms_eps = self.header.rms_eps_f32();
        let zc = u32::from(self.zero_centered_rms_norm);

        let gnorm_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_HC4_GROUPED_RMSNORM_F32_MODULE_ID,
            (m_width * hc_count) as u32,
            256,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &gnorm_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_streams,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.weights_buf,
                    byte_offset: hc.norm.data_offset,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_norm,
                },
                KernelArg::U32(m_width as u32),
                KernelArg::U32(hc_count as u32),
                KernelArg::U32(h_dim as u32),
                KernelArg::F32(rms_eps),
                KernelArg::U32(zc),
            ],
        )?;

        let need_q_norm = hc.mix_down.dtype == HotTensorDtypeV3::I8RowScale
            || hc
                .block_inject
                .is_some_and(|inj| inj.dtype == HotTensorDtypeV3::I8RowScale);
        let need_q4_norm = hc.mix_down.q4_quant_kind().is_some()
            || hc
                .block_inject
                .is_some_and(|inj| inj.q4_quant_kind().is_some());
        if need_q_norm {
            self.launch_batch_quantize_row_i8(
                cortex,
                self.scratch.hc_norm,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                hc_flat as u32,
                m_width as u32,
                hc_flat as u32,
                self.scratch.quant_i8_stride as u32,
                target_layer,
            )?;
        }
        let hc_q8_1 = if need_q4_norm {
            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.hc_norm,
                self.scratch_buf,
                self.scratch.q8_1_quant,
                hc_flat,
                m_width,
                hc_flat,
                self.scratch.q8_1_quant_stride,
                target_layer,
            )?;
            Some((self.scratch.q8_1_quant, self.scratch.q8_1_quant_stride))
        } else {
            None
        };
        self.launch_linear_batch_m4_with_q8_1(
            cortex,
            hc.mix_down,
            self.scratch.hc_norm,
            hc_flat,
            self.scratch.quant_i8,
            self.scratch.quant_i8_stride,
            self.scratch.quant_scale,
            hc_q8_1,
            self.scratch_buf,
            self.scratch.hc_u,
            hc_lowrank,
            m_width,
            target_layer,
        )?;
        if let Some(inj) = hc.block_inject {
            self.launch_linear_batch_m4_with_q8_1(
                cortex,
                inj,
                self.scratch.hc_norm,
                hc_flat,
                self.scratch.quant_i8,
                self.scratch.quant_i8_stride,
                self.scratch.quant_scale,
                hc_q8_1,
                self.scratch_buf,
                self.scratch.hc_alpha,
                hc_count,
                m_width,
                target_layer,
            )?;
        }

        let u_elems = (m_width * hc_lowrank) as u32;
        let silu_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_HC4_SCALE_SILU_F32_MODULE_ID,
            u_elems.max(1).div_ceil(256),
            256,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &silu_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_u,
                },
                KernelArg::U32(u_elems),
                KernelArg::F32(1.0 / (hc_count as f32)),
            ],
        )?;

        if hc.mix_up.dtype == HotTensorDtypeV3::I8RowScale {
            self.launch_batch_quantize_row_i8(
                cortex,
                self.scratch.hc_u,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                hc_lowrank as u32,
                m_width as u32,
                hc_lowrank as u32,
                self.scratch.quant_i8_stride as u32,
                target_layer,
            )?;
        }
        self.launch_linear_batch_m4(
            cortex,
            hc.mix_up,
            self.scratch.hc_u,
            hc_lowrank,
            self.scratch.quant_i8,
            self.scratch.quant_i8_stride,
            self.scratch.quant_scale,
            self.scratch_buf,
            self.scratch.hc_g,
            hc_flat,
            m_width,
            target_layer,
        )?;

        let out_elems = (m_width * h_dim) as u32;
        let red_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_HC4_GATE_REDUCE_F32_MODULE_ID,
            out_elems.max(1).div_ceil(256),
            256,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &red_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_g,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_norm,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: out_x_offset,
                },
                KernelArg::U32(m_width as u32),
                KernelArg::U32(hc_count as u32),
                KernelArg::U32(h_dim as u32),
            ],
        )
    }

    pub(super) fn launch_hc4_post_inject_batch(
        &self,
        cortex: &mut dyn HotCortexPort,
        y_sub_offset: usize,
        m_width: usize,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let h_dim = self.header.hidden_dim as usize;
        let total_elems = (m_width * self.hc_count * h_dim) as u32;
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_HC4_POST_INJECT_BATCH_F32_MODULE_ID,
            total_elems.max(1).div_ceil(256),
            256,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_streams,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: y_sub_offset,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_alpha,
                },
                KernelArg::U32(m_width as u32),
                KernelArg::U32(self.hc_count as u32),
                KernelArg::U32(h_dim as u32),
            ],
        )
    }

    pub(super) fn launch_zero_f32(
        &self,
        cortex: &mut dyn HotCortexPort,
        dst_offset: usize,
        len: u32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_ZERO_F32_MODULE_ID,
            len.max(1).div_ceil(256),
            256,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: dst_offset,
                },
                KernelArg::U32(len),
            ],
        )
    }

    /// Execute batched (`m_width in 1..=4`) final `RMSNorm` + `LmHead` using the language-neutral
    /// `16K` universal shortlist fast-path (for BOTH `I8RowScale` and `Q4` trunks, 1x weight read
    /// across all `M` tokens) with per-token confidence certification and lossless full-vocabulary
    /// fallback whenever any token is not certified, downloading only `<= 64 B` (`16 B/token`)!
    pub fn run_final_lm_head_greedy_stats_batch_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        m_width: usize,
        out_argmax_ids: &mut [u32; 4],
        out_top1_probs: &mut [f32; 4],
        out_entropies: &mut [f32; 4],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if m_width == 0 || m_width > MAX_BATCH_M {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let h_dim = self.header.hidden_dim as usize;
        let vocab_size = self.header.vocab_size as usize;
        let target_layer = self.clamped_target_layer(cortex, 0);
        let rms_eps = self.header.rms_eps_f32();
        let lm_head = self.lm_head.ok_or_else(|| hot_err("missing LmHead"))?;

        if let Some(hc_final) = self.hc_final {
            self.enqueue_hc4_pre_mix_batch(cortex, hc_final, m_width, self.scratch.norm, target_layer)?;
        } else {
            let fn_ref = self.final_norm.ok_or_else(|| hot_err("missing FinalNorm"))?;
            self.launch_rmsnorm_multihead(
                cortex,
                self.scratch_buf,
                self.scratch.hidden,
                fn_ref.data_offset,
                self.scratch_buf,
                self.scratch.norm,
                m_width as u32,
                h_dim as u32,
                rms_eps,
                target_layer,
            )?;
        }
        let pre_q8_1 = if lm_head.dtype == HotTensorDtypeV3::I8RowScale {
            self.launch_batch_quantize_row_i8(
                cortex,
                self.scratch.norm,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                h_dim as u32,
                m_width as u32,
                h_dim as u32,
                self.scratch.quant_i8_stride as u32,
                target_layer,
            )?;
            None
        } else if lm_head.q4_quant_kind().is_some() {
            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.norm,
                self.scratch_buf,
                self.scratch.q8_1_quant,
                h_dim,
                m_width,
                h_dim,
                self.scratch.q8_1_quant_stride,
                target_layer,
            )?;
            Some((self.scratch.q8_1_quant, self.scratch.q8_1_quant_stride))
        } else {
            None
        };

        let shortlist_eligible = self.shortlist_len > 0
            && self.shortlist_len < vocab_size
            && self.gpu_lm_head_lora.is_none()
            && matches!(
                lm_head.dtype,
                HotTensorDtypeV3::I8RowScale | HotTensorDtypeV3::Iq4Xs | HotTensorDtypeV3::Q4K
            );

        let mut certified = [false; MAX_BATCH_M];
        if shortlist_eligible {
            let sl_len = self.shortlist_len;
            match lm_head.dtype {
                HotTensorDtypeV3::I8RowScale => {
                    let warps_per_block = if sl_len <= 512 { 2u32 } else { 4u32 };
                    let grid_x = (sl_len as u32).div_ceil(warps_per_block);
                    let sl_spec = KernelLaunchSpec::single_layer_1d(
                        BUILTIN_DP4A_SHORTLIST_GEMM_M4_DSCALE_MODULE_ID,
                        grid_x,
                        warps_per_block * 32,
                        target_layer,
                    );
                    let sl_args = [
                        KernelArg::DeviceBuffer {
                            buffer_id: self.weights_buf,
                            byte_offset: lm_head.data_offset,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.weights_buf,
                            byte_offset: lm_head.scale_offset,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.scratch_buf,
                            byte_offset: self.scratch.quant_i8,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.scratch_buf,
                            byte_offset: self.scratch.quant_scale,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.scratch_buf,
                            byte_offset: self.scratch.shortlist_ids,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.scratch_buf,
                            byte_offset: self.scratch.shortlist_logits,
                        },
                        KernelArg::U32(vocab_size as u32),
                        KernelArg::U32(sl_len as u32),
                        KernelArg::U32(h_dim as u32),
                        KernelArg::U32(m_width as u32),
                        KernelArg::U32(self.scratch.quant_i8_stride as u32),
                        KernelArg::U32(sl_len as u32),
                    ];
                    cortex.launch_kernel_with_args(&sl_spec, &sl_args)?;
                }
                HotTensorDtypeV3::Iq4Xs | HotTensorDtypeV3::Q4K => {
                    let quant = lm_head
                        .q4_quant_kind()
                        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                    let (q8_off, q8_stride) =
                        pre_q8_1.ok_or(CortexError::InvalidKernelLaunchConfig)?;
                    launch_q4_shortlist_gemm_q24_40_f32(
                        cortex,
                        quant,
                        self.weights_buf,
                        lm_head.data_offset,
                        self.scratch_buf,
                        q8_off,
                        self.scratch_buf,
                        self.scratch.shortlist_ids,
                        self.scratch_buf,
                        self.scratch.shortlist_logits,
                        vocab_size,
                        sl_len,
                        h_dim,
                        m_width,
                        q8_stride,
                        sl_len,
                        target_layer,
                    )?;
                }
                _ => {}
            }

            let arg_spec = KernelLaunchSpec::single_layer_1d(
                BUILTIN_LOGITS_ARGMAX_STATS_F32_MODULE_ID,
                m_width as u32,
                256,
                target_layer,
            );
            let arg_args = [
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.shortlist_logits,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.shortlist_valid_mask,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.argmax_stats,
                },
                KernelArg::U32(sl_len as u32),
            ];
            cortex.launch_kernel_with_args(&arg_spec, &arg_args)?;

            let mut sl_stats_bytes = [0u8; MAX_BATCH_M * 16];
            cortex.download_device_buffer(
                self.scratch_buf,
                self.scratch.argmax_stats,
                &mut sl_stats_bytes[..m_width * 16],
            )?;
            let mut all_certified = true;
            for m in 0..m_width {
                let base = m * 16;
                let sl_idx = u32::from_le_bytes([
                    sl_stats_bytes[base],
                    sl_stats_bytes[base + 1],
                    sl_stats_bytes[base + 2],
                    sl_stats_bytes[base + 3],
                ]);
                let sl_prob = f32::from_le_bytes([
                    sl_stats_bytes[base + 4],
                    sl_stats_bytes[base + 5],
                    sl_stats_bytes[base + 6],
                    sl_stats_bytes[base + 7],
                ]);
                let sl_ent = f32::from_le_bytes([
                    sl_stats_bytes[base + 8],
                    sl_stats_bytes[base + 9],
                    sl_stats_bytes[base + 10],
                    sl_stats_bytes[base + 11],
                ]);
                let sl_valid_cnt = u32::from_le_bytes([
                    sl_stats_bytes[base + 12],
                    sl_stats_bytes[base + 13],
                    sl_stats_bytes[base + 14],
                    sl_stats_bytes[base + 15],
                ]);
                let is_cert = sl_valid_cnt > 0
                    && (sl_idx as usize) < sl_len
                    && sl_prob.is_finite()
                    && sl_ent.is_finite()
                    && sl_prob >= SHORTLIST_CERTIFY_MIN_TOP1_PROB
                    && sl_ent <= SHORTLIST_CERTIFY_MAX_NORM_ENTROPY;
                if is_cert {
                    let mapped_id = self.host_shortlist_ids[sl_idx as usize];
                    if (mapped_id as usize) < vocab_size {
                        out_argmax_ids[m] = mapped_id;
                        out_top1_probs[m] = sl_prob;
                        out_entropies[m] = sl_ent;
                        certified[m] = true;
                        self.lm_head_shortlist_hits = self.lm_head_shortlist_hits.saturating_add(1);
                        continue;
                    }
                }
                all_certified = false;
                self.lm_head_shortlist_fallbacks =
                    self.lm_head_shortlist_fallbacks.saturating_add(1);
            }
            if all_certified {
                return Ok(());
            }
        }

        // Lossless full-vocabulary lm_head (reusing already-quantized `quant_i8` / `pre_q8_1`).
        self.launch_linear_batch_m4_with_q8_1(
            cortex,
            lm_head,
            self.scratch.norm,
            h_dim,
            self.scratch.quant_i8,
            self.scratch.quant_i8_stride,
            self.scratch.quant_scale,
            pre_q8_1,
            self.scratch_buf,
            self.scratch.logits,
            vocab_size,
            m_width,
            target_layer,
        )?;
        self.enqueue_gpu_lm_head_lora_add_batch(cortex, m_width, target_layer)?;

        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_LOGITS_ARGMAX_STATS_F32_MODULE_ID,
            m_width as u32,
            256,
            target_layer,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.logits,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.valid_vocab_mask,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.argmax_stats,
            },
            KernelArg::U32(vocab_size as u32),
        ];
        cortex.launch_kernel_with_args(&spec, &args)?;

        let mut stats_bytes = [0u8; MAX_BATCH_M * 16];
        cortex.download_device_buffer(
            self.scratch_buf,
            self.scratch.argmax_stats,
            &mut stats_bytes[..m_width * 16],
        )?;
        for m in 0..m_width {
            if certified[m] {
                continue;
            }
            let base = m * 16;
            out_argmax_ids[m] = u32::from_le_bytes([
                stats_bytes[base],
                stats_bytes[base + 1],
                stats_bytes[base + 2],
                stats_bytes[base + 3],
            ]);
            out_top1_probs[m] = f32::from_le_bytes([
                stats_bytes[base + 4],
                stats_bytes[base + 5],
                stats_bytes[base + 6],
                stats_bytes[base + 7],
            ]);
            out_entropies[m] = f32::from_le_bytes([
                stats_bytes[base + 8],
                stats_bytes[base + 9],
                stats_bytes[base + 10],
                stats_bytes[base + 11],
            ]);
        }
        Ok(())
    }

    /// Execute batched (`m_width in 1..=4`) final `RMSNorm`/`HC4` + `LmHead` + optional GPU PTX
    /// `lm_head` LoRA (`B0`) and download `[m_width * vocab_size]` logits for exact `T > 0`
    /// Leviathan-Chen speculative sampling verification (`C3 / U2-3`).
    pub fn run_final_lm_head_batch_logits_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        m_width: usize,
        out_logits_batch: &mut [f32],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if m_width == 0 || m_width > MAX_BATCH_M {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let h_dim = self.header.hidden_dim as usize;
        let vocab_size = self.header.vocab_size as usize;
        let total = m_width
            .checked_mul(vocab_size)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if out_logits_batch.len() < total {
            return Err(CortexError::OutputBufferTooSmall {
                got: out_logits_batch.len(),
                min: total,
            });
        }
        let target_layer = self.clamped_target_layer(cortex, 0);
        let rms_eps = self.header.rms_eps_f32();
        let lm_head = self.lm_head.ok_or_else(|| hot_err("missing LmHead"))?;

        if let Some(hc_final) = self.hc_final {
            self.enqueue_hc4_pre_mix_batch(cortex, hc_final, m_width, self.scratch.norm, target_layer)?;
        } else {
            let fn_ref = self.final_norm.ok_or_else(|| hot_err("missing FinalNorm"))?;
            self.launch_rmsnorm_multihead(
                cortex,
                self.scratch_buf,
                self.scratch.hidden,
                fn_ref.data_offset,
                self.scratch_buf,
                self.scratch.norm,
                m_width as u32,
                h_dim as u32,
                rms_eps,
                target_layer,
            )?;
        }
        if lm_head.dtype == HotTensorDtypeV3::I8RowScale {
            self.launch_batch_quantize_row_i8(
                cortex,
                self.scratch.norm,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                h_dim as u32,
                m_width as u32,
                h_dim as u32,
                self.scratch.quant_i8_stride as u32,
                target_layer,
            )?;
        }
        self.launch_linear_batch_m4(
            cortex,
            lm_head,
            self.scratch.norm,
            h_dim,
            self.scratch.quant_i8,
            self.scratch.quant_i8_stride,
            self.scratch.quant_scale,
            self.scratch_buf,
            self.scratch.logits,
            vocab_size,
            m_width,
            target_layer,
        )?;
        self.enqueue_gpu_lm_head_lora_add_batch(cortex, m_width, target_layer)?;

        for m in 0..m_width {
            let off = self.scratch.logits + m * vocab_size * 4;
            self.download_f32_from_scratch(
                cortex,
                off,
                &mut out_logits_batch[m * vocab_size..(m + 1) * vocab_size],
            )?;
        }
        Ok(())
    }

    /// Dual-Slot Zero-Copy `DeltaNet` state commit after speculative verification (`accepted_tau in 1..=m_width`):
    /// - `m_width == 1 || accepted_tau == 1`: **`0 B` zero-copy No-op** (anchor `m = 0` already
    ///   updated `active_deltanet_slot` in-place; drafts `m = 1..M-1` touched only staging slot!).
    /// - `accepted_tau == m_width` (`m_width > 1`): **`O(1)` `self.active_deltanet_slot ^= 1`**
    ///   zero-copy slot swap!
    /// - `1 < accepted_tau < m_width`: replay cached rank-1 `DeltaNet` `Conv1D + Step` kernels for
    ///   `m = 1..accepted_tau` onto `active_deltanet_slot` (`0.0` drift vs sequential `M = 1` steps!).
    pub fn commit_speculative_deltanet_step_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        m_width: usize,
        accepted_tau: usize,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if m_width == 0 || m_width > MAX_BATCH_M || accepted_tau == 0 || accepted_tau > m_width {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if m_width == 1 || accepted_tau == 1 {
            return Ok(());
        }
        if accepted_tau == m_width {
            self.active_deltanet_slot ^= 1;
            return Ok(());
        }
        if self.num_deltanet_layers == 0 && self.ple_layer_idx.is_none() {
            return Ok(());
        }

        // Exact partial replay for PLE dilated Conv1d (`1 < accepted_tau < m_width`).
        if let Some(ple_l) = self.ple_layer_idx {
            if let Some(ple) = self.layers[ple_l].ple {
                let hc_flat = self.hc_count * (self.header.hidden_dim as usize);
                let target_layer = self.clamped_target_layer(cortex, ple_l);
                let (active_buf, active_ple_off) = if self.active_deltanet_slot == 0 {
                    (self.state_buf, self.ple_conv_state_a_offset)
                } else {
                    (self.deltanet_slot_b_buf, self.ple_conv_state_b_offset)
                };
                let threads = 256u32;
                let blocks = (hc_flat as u32).max(1).div_ceil(threads);
                let conv_spec = KernelLaunchSpec::single_layer_1d(
                    BUILTIN_PLE_DILATED_CONV_ADD_F32_MODULE_ID,
                    blocks,
                    threads,
                    target_layer,
                );
                for m in 1..accepted_tau {
                    let vtilde_off = self.scratch.ple_draft_vtilde + (m - 1) * hc_flat * 4;
                    let conv_args = [
                        KernelArg::DeviceBuffer {
                            buffer_id: self.scratch_buf,
                            byte_offset: self.scratch.ple_vflat,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.scratch_buf,
                            byte_offset: self.scratch.ple_vflat,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.scratch_buf,
                            byte_offset: vtilde_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.weights_buf,
                            byte_offset: ple.conv1d.data_offset,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: active_buf,
                            byte_offset: active_ple_off,
                        },
                        KernelArg::U32(hc_flat as u32),
                    ];
                    cortex.launch_kernel_with_args(&conv_spec, &conv_args)?;
                }
            }
        }

        let delta_k_heads = self.header.delta_num_k_heads as usize;
        let delta_v_heads = self.header.delta_num_v_heads as usize;
        let delta_head_dim = self.header.delta_head_dim as usize;
        let delta_conv_dim = self.header.delta_conv_dim();
        let conv_kernel_dim = self.header.conv_kernel_dim as usize;
        let rms_eps = self.header.rms_eps_f32();
        let num_layers = self.layers.len();

        for layer_idx in 0..num_layers {
            let LayerAttentionTensors::DeltaNet {
                conv1d,
                a_log,
                dt_bias,
                gated_norm,
                conv_state_offset,
                state_offset,
                slot_b_conv_state_offset,
                slot_b_state_offset,
                deltanet_layer_idx,
                ..
            } = self.layers[layer_idx].attn
            else {
                continue;
            };
            let target_layer = self.clamped_target_layer(cortex, layer_idx);
            let (active_buf, active_conv_off, active_state_off) = if self.active_deltanet_slot == 0
            {
                (self.state_buf, conv_state_offset, state_offset)
            } else {
                (
                    self.deltanet_slot_b_buf,
                    slot_b_conv_state_offset,
                    slot_b_state_offset,
                )
            };
            let f_layer_base = self.scratch.deltanet_draft_factors
                + deltanet_layer_idx * self.scratch.deltanet_draft_slot_stride;
            for m in 1..accepted_tau {
                let qkv_off = f_layer_base + (m - 1) * self.scratch.q_or_qkv_stride_elems * 4;
                let b_off =
                    f_layer_base + self.scratch.deltanet_draft_b_offset + (m - 1) * delta_v_heads * 4;
                let a_off =
                    f_layer_base + self.scratch.deltanet_draft_a_offset + (m - 1) * delta_v_heads * 4;
                self.launch_deltanet_conv_and_step(
                    cortex,
                    conv1d.data_offset,
                    a_log.data_offset,
                    dt_bias.data_offset,
                    gated_norm.data_offset,
                    qkv_off,
                    self.scratch.q_gate_or_conv_out,
                    self.scratch.z,
                    b_off,
                    a_off,
                    active_buf,
                    active_conv_off,
                    active_state_off,
                    self.scratch.attn_inner,
                    delta_conv_dim,
                    conv_kernel_dim,
                    delta_k_heads,
                    delta_v_heads,
                    delta_head_dim,
                    rms_eps,
                    target_layer,
                )?;
            }
        }
        Ok(())
    }

    /// Execute ONLY attention + residual + post-attention RMSNorm + GPU `i8` quantization +
    /// MoE router gate logits on GPU and immediately download `[out_post_norm | out_router_logits]`
    /// (`9 KiB` pinned DtoH) WITHOUT waiting for the shared expert, enabling true GPU/CPU overlap
    /// when paired with [`Self::enqueue_shared_expert_on_device`].
    pub fn run_layer_attn_and_router_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        pos: usize,
        out_post_norm: &mut [f32],
        out_router_logits: &mut [f32],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        if pos >= self.max_seq_len {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        let h_dim = self.header.hidden_dim as usize;
        let experts_per_layer = self.header.experts_per_layer as usize;
        if out_post_norm.len() < h_dim {
            return Err(CortexError::OutputBufferTooSmall {
                got: out_post_norm.len(),
                min: h_dim,
            });
        }
        if out_router_logits.len() < experts_per_layer {
            return Err(CortexError::OutputBufferTooSmall {
                got: out_router_logits.len(),
                min: experts_per_layer,
            });
        }

        let target_layer = self.clamped_target_layer(cortex, layer_idx);
        let rms_eps = self.header.rms_eps_f32();
        let post_attn_norm = self.layers[layer_idx]
            .post_attn_norm
            .ok_or_else(|| hot_err("missing LayerPostAttnNorm on legacy M=1 path"))?;
        let router_gate = self.layers[layer_idx].router_gate;
        let cache_needs_i8 = self
            .vq_cache
            .as_ref()
            .is_some_and(|c| !c.chunks.is_empty() && c.q4_quant_kind.is_none());
        let cache_needs_q8_1 = self
            .vq_cache
            .as_ref()
            .is_some_and(|c| !c.chunks.is_empty() && c.q4_quant_kind.is_some());
        let need_post_norm_i8 = self.layers[layer_idx].need_post_norm_i8 || cache_needs_i8;
        let need_post_norm_q8_1 = self.layers[layer_idx].need_post_norm_q8_1 || cache_needs_q8_1;
        self.post_norm_i8_ready = false;
        self.post_norm_q8_1_ready = false;

        // 1. Attention + residual add directly onto device-resident `scratch.hidden`.
        self.enqueue_layer_attention_and_residual(cortex, layer_idx, pos, None)?;

        // 2. Post-attention RMSNorm (`scratch.post_norm`, adjacent to `scratch.router`).
        self.launch_rmsnorm_multihead(
            cortex,
            self.scratch_buf,
            self.scratch.hidden,
            post_attn_norm.data_offset,
            self.scratch_buf,
            self.scratch.post_norm,
            1,
            h_dim as u32,
            rms_eps,
            target_layer,
        )?;

        // 3. Single GPU `i8` / `Q8_1` quantization into dedicated `post_norm_i8` / `q8_1_post_norm`
        //    reused by router, scalar gate, shared gate/up, all hot experts, and GPU cache.
        if need_post_norm_i8 {
            self.launch_quantize_row_i8(
                cortex,
                self.scratch.post_norm,
                self.scratch.post_norm_i8,
                self.scratch.post_norm_scale,
                h_dim as u32,
                target_layer,
            )?;
            self.post_norm_i8_ready = true;
        }
        let pn_q8_1 = if need_post_norm_q8_1 && h_dim >= 256 && h_dim % 256 == 0 {
            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.post_norm,
                self.scratch_buf,
                self.scratch.q8_1_post_norm,
                h_dim,
                1,
                h_dim,
                self.scratch.q8_1_post_norm_stride,
                target_layer,
            )?;
            self.post_norm_q8_1_ready = true;
            Some((self.scratch.q8_1_post_norm, self.scratch.q8_1_post_norm_stride))
        } else {
            None
        };

        // 4. MoE router gate logits (`scratch.router`).
        self.launch_linear_dscale_to_buf_with_q8_1(
            cortex,
            router_gate,
            self.scratch.post_norm,
            self.scratch.post_norm_i8,
            self.scratch.post_norm_scale,
            pn_q8_1,
            self.scratch_buf,
            self.scratch.router,
            target_layer,
        )?;

        // 5. Immediate contiguous DtoH readback of `[post_norm | router]` without waiting for
        //    shared expert FFN.
        self.download_post_norm_and_router(
            cortex,
            &mut out_post_norm[..h_dim],
            &mut out_router_logits[..experts_per_layer],
        )
    }

    /// Asynchronously enqueue optional sigmoid-gated shared expert SwiGLU FFN + residual add
    /// onto `scratch.hidden` (`0` host sync, `0 B` heap alloc), overlapping GPU shared-expert
    /// compute with CPU cold-expert execution.
    pub fn enqueue_shared_expert_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        let Some(shared) = self.layers[layer_idx].shared_expert else {
            return Ok(());
        };
        let shared_scalar_gate = self.layers[layer_idx].shared_expert_scalar_gate;
        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        let target_layer = self.clamped_target_layer(cortex, layer_idx);

        let shared_needs_pn_q8_1 = shared_scalar_gate.is_some_and(|t| t.q4_quant_kind().is_some())
            || shared.gate.q4_quant_kind().is_some()
            || shared.up.q4_quant_kind().is_some();
        if shared_needs_pn_q8_1 && !self.post_norm_q8_1_ready && h_dim >= 256 && h_dim % 256 == 0 {
            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.post_norm,
                self.scratch_buf,
                self.scratch.q8_1_post_norm,
                h_dim,
                1,
                h_dim,
                self.scratch.q8_1_post_norm_stride,
                target_layer,
            )?;
            self.post_norm_q8_1_ready = true;
        }
        let pn_q8_1 = if self.post_norm_q8_1_ready {
            Some((self.scratch.q8_1_post_norm, self.scratch.q8_1_post_norm_stride))
        } else {
            None
        };

        if let Some(sg) = shared_scalar_gate {
            self.launch_linear_dscale_to_buf_with_q8_1(
                cortex,
                sg,
                self.scratch.post_norm,
                self.scratch.post_norm_i8,
                self.scratch.post_norm_scale,
                pn_q8_1,
                self.scratch_buf,
                self.scratch.scalar_gate,
                target_layer,
            )?;
        }
        self.launch_linear_dscale_to_buf_with_q8_1(
            cortex,
            shared.gate,
            self.scratch.post_norm,
            self.scratch.post_norm_i8,
            self.scratch.post_norm_scale,
            pn_q8_1,
            self.scratch_buf,
            self.scratch.gate,
            target_layer,
        )?;
        self.launch_linear_dscale_to_buf_with_q8_1(
            cortex,
            shared.up,
            self.scratch.post_norm,
            self.scratch.post_norm_i8,
            self.scratch.post_norm_scale,
            pn_q8_1,
            self.scratch_buf,
            self.scratch.up,
            target_layer,
        )?;
        self.launch_swiglu(
            cortex,
            self.scratch.gate,
            self.scratch.up,
            self.scratch.act,
            i_dim as u32,
            target_layer,
        )?;
        if shared.down.dtype == HotTensorDtypeV3::I8RowScale {
            self.launch_quantize_row_i8(
                cortex,
                self.scratch.act,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                i_dim as u32,
                target_layer,
            )?;
        }
        self.launch_linear_dscale_to_buf(
            cortex,
            shared.down,
            self.scratch.act,
            self.scratch.quant_i8,
            self.scratch.quant_scale,
            self.scratch_buf,
            self.scratch.ffn_out,
            target_layer,
        )?;
        if shared_scalar_gate.is_some() {
            self.launch_residual_sigmoid_scale_add(
                cortex,
                self.scratch.hidden,
                self.scratch.ffn_out,
                self.scratch.scalar_gate,
                h_dim as u32,
                target_layer,
            )
        } else {
            self.launch_residual_scale_add(
                cortex,
                self.scratch.hidden,
                self.scratch.ffn_out,
                h_dim as u32,
                1.0,
                target_layer,
            )
        }
    }

    /// Execute one layer's attention + residual + post-attention RMSNorm + GPU `i8` quantization +
    /// MoE router + optional sigmoid-gated shared expert accumulation directly onto device-resident
    /// `scratch.hidden`, downloading `[out_post_norm | out_router_logits]` (`0` HtoD, `0 B` heap alloc).
    pub fn run_layer_pre_moe_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        pos: usize,
        out_post_norm: &mut [f32],
        out_router_logits: &mut [f32],
    ) -> Result<(), CortexError> {
        self.run_layer_attn_and_router_on_device(
            cortex,
            layer_idx,
            pos,
            out_post_norm,
            out_router_logits,
        )?;
        self.enqueue_shared_expert_on_device(cortex, layer_idx)
    }

    /// Asynchronously enqueue one GPU-resident hot MoE expert SwiGLU FFN and weighted residual
    /// accumulation (`scratch.hidden += weight * expert_ffn`) reading already-resident
    /// `scratch.post_norm` / `scratch.post_norm_i8` + `scratch.post_norm_scale`
    /// (`0` HtoD, `0` DtoH, `0` host sync, `0 B` heap alloc).
    pub fn enqueue_hot_expert_ffn_accum_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        expert_id: u32,
        weight: f32,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        let expert = *self.layers[layer_idx]
            .hot_experts
            .get(&expert_id)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let target_layer = self.clamped_target_layer(cortex, layer_idx);

        let expert_needs_pn_q8_1 =
            expert.gate.q4_quant_kind().is_some() || expert.up.q4_quant_kind().is_some();
        if expert_needs_pn_q8_1 && !self.post_norm_q8_1_ready && h_dim >= 256 && h_dim % 256 == 0 {
            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.post_norm,
                self.scratch_buf,
                self.scratch.q8_1_post_norm,
                h_dim,
                1,
                h_dim,
                self.scratch.q8_1_post_norm_stride,
                target_layer,
            )?;
            self.post_norm_q8_1_ready = true;
        }
        let pn_q8_1 = if self.post_norm_q8_1_ready {
            Some((self.scratch.q8_1_post_norm, self.scratch.q8_1_post_norm_stride))
        } else {
            None
        };

        self.launch_linear_dscale_to_buf_with_q8_1(
            cortex,
            expert.gate,
            self.scratch.post_norm,
            self.scratch.post_norm_i8,
            self.scratch.post_norm_scale,
            pn_q8_1,
            self.scratch_buf,
            self.scratch.gate,
            target_layer,
        )?;
        self.launch_linear_dscale_to_buf_with_q8_1(
            cortex,
            expert.up,
            self.scratch.post_norm,
            self.scratch.post_norm_i8,
            self.scratch.post_norm_scale,
            pn_q8_1,
            self.scratch_buf,
            self.scratch.up,
            target_layer,
        )?;
        self.launch_swiglu(
            cortex,
            self.scratch.gate,
            self.scratch.up,
            self.scratch.act,
            i_dim as u32,
            target_layer,
        )?;
        if expert.down.dtype == HotTensorDtypeV3::I8RowScale {
            self.launch_quantize_row_i8(
                cortex,
                self.scratch.act,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                i_dim as u32,
                target_layer,
            )?;
        }
        self.launch_linear_dscale_to_buf(
            cortex,
            expert.down,
            self.scratch.act,
            self.scratch.quant_i8,
            self.scratch.quant_scale,
            self.scratch_buf,
            self.scratch.ffn_out,
            target_layer,
        )?;
        self.launch_residual_scale_add(
            cortex,
            self.scratch.hidden,
            self.scratch.ffn_out,
            h_dim as u32,
            weight,
            target_layer,
        )
    }

    /// Asynchronously accumulate a pinned-DMA `KernelArg::LayerActIn { layer_idx }` delta directly
    /// onto device-resident `scratch.hidden` (`scratch.hidden += scale * d_act_in[layer_idx]`,
    /// `0` host sync, `0 B` heap alloc).
    pub fn enqueue_add_layer_act_in_to_hidden(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        scale: f32,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let h_dim = self.header.hidden_dim as usize;
        let h_bytes = h_dim
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if layer_idx >= cortex.num_layers() || cortex.layer_activation_bytes() < h_bytes {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let len = u32::try_from(h_dim).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let threads = 128u32;
        let blocks = len.max(1).div_ceil(threads);
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID,
            blocks,
            threads,
            layer_idx,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.hidden,
            },
            KernelArg::LayerActIn { layer_idx },
            KernelArg::U32(len),
            KernelArg::F32(scale),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    /// Upload a host-computed delta vector (`delta[..hidden_dim]`) into `scratch.ffn_out` and
    /// accumulate `scratch.hidden += scale * delta` on device (`0 B` heap alloc).
    pub fn add_host_delta_to_hidden_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        delta: &[f32],
        scale: f32,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        let h_dim = self.header.hidden_dim as usize;
        if delta.len() < h_dim {
            return Err(CortexError::OutputBufferTooSmall {
                got: delta.len(),
                min: h_dim,
            });
        }
        let target_layer = self.clamped_target_layer(cortex, layer_idx);
        self.upload_f32_to_scratch(cortex, self.scratch.ffn_out, &delta[..h_dim])?;
        self.launch_residual_scale_add(
            cortex,
            self.scratch.hidden,
            self.scratch.ffn_out,
            h_dim as u32,
            scale,
            target_layer,
        )
    }

    pub(super) fn enqueue_final_lm_head_logits_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
    ) -> Result<usize, CortexError> {
        let h_dim = self.header.hidden_dim as usize;
        let target_layer = self.clamped_target_layer(cortex, 0);
        let rms_eps = self.header.rms_eps_f32();
        let lm_head = self.lm_head.ok_or_else(|| hot_err("missing LmHead"))?;

        if let Some(hc_final) = self.hc_final {
            self.enqueue_hc4_pre_mix_batch(cortex, hc_final, 1, self.scratch.norm, target_layer)?;
        } else {
            let fn_ref = self.final_norm.ok_or_else(|| hot_err("missing FinalNorm"))?;
            self.launch_rmsnorm_multihead(
                cortex,
                self.scratch_buf,
                self.scratch.hidden,
                fn_ref.data_offset,
                self.scratch_buf,
                self.scratch.norm,
                1,
                h_dim as u32,
                rms_eps,
                target_layer,
            )?;
        }
        if lm_head.dtype == HotTensorDtypeV3::I8RowScale {
            self.launch_quantize_row_i8(
                cortex,
                self.scratch.norm,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                h_dim as u32,
                target_layer,
            )?;
        }
        self.launch_linear_dscale_to_buf(
            cortex,
            lm_head,
            self.scratch.norm,
            self.scratch.quant_i8,
            self.scratch.quant_scale,
            self.scratch_buf,
            self.scratch.logits,
            target_layer,
        )?;
        self.enqueue_gpu_lm_head_lora_add_batch(cortex, 1, target_layer)?;
        Ok(target_layer)
    }

    /// Execute final `RMSNorm` + GPU `i8` quantization + `LmHead` directly from device-resident
    /// `scratch.hidden` and download `out_logits[..vocab_size]` (`0 B` heap alloc).
    pub fn run_final_lm_head_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        out_logits: &mut [f32],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let vocab_size = self.header.vocab_size as usize;
        if out_logits.len() < vocab_size {
            return Err(CortexError::OutputBufferTooSmall {
                got: out_logits.len(),
                min: vocab_size,
            });
        }
        let _ = self.enqueue_final_lm_head_logits_on_device(cortex)?;
        self.download_f32_from_scratch(cortex, self.scratch.logits, &mut out_logits[..vocab_size])
    }

    /// Execute final `RMSNorm` + `16K` universal shortlist (with lossless full-vocab fallback) +
    /// masked GPU greedy `saebyeok_logits_argmax_stats_f32` directly on VRAM and download only `16 B`.
    pub fn run_final_lm_head_greedy_stats_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
    ) -> Result<(u32, f32, f32), CortexError> {
        let mut ids = [0u32; 4];
        let mut probs = [0.0f32; 4];
        let mut ents = [0.0f32; 4];
        self.run_final_lm_head_greedy_stats_batch_on_device(
            cortex, 1, &mut ids, &mut probs, &mut ents,
        )?;
        Ok((ids[0], probs[0], ents[0]))
    }

    /// Execute one layer's hot Qwen3.6 attention + residual + post-attention RMSNorm + MoE router
    /// + optional sigmoid-gated shared expert FFN using 1D position `pos` (`pos_thw = [pos; 3]`,
    /// 100% bit-identical to Phase 3A; `0 B` steady-state heap allocation).
    #[allow(clippy::too_many_arguments)]
    pub fn run_layer_attention_and_router(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        pos: usize,
        hidden: &mut [f32],
        out_post_norm: &mut [f32],
        out_router_logits: &mut [f32],
        out_shared_ffn: &mut [f32],
    ) -> Result<(), CortexError> {
        let p = u32::try_from(pos).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        self.run_layer_attention_and_router_with_pos_thw(
            cortex,
            layer_idx,
            pos,
            [p, p, p],
            hidden,
            out_post_norm,
            out_router_logits,
            out_shared_ffn,
        )
    }

    /// Execute one layer's hot Qwen3.6 attention + residual + post-attention RMSNorm + MoE router
    /// + optional sigmoid-gated shared expert FFN with explicit sequential KV slot `pos` and
    /// 3D interleaved `M-RoPE [11, 11, 10]` coordinate `pos_thw = [pos_t, pos_h, pos_w]`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_layer_attention_and_router_with_pos_thw(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        pos: usize,
        pos_thw: [u32; 3],
        hidden: &mut [f32],
        out_post_norm: &mut [f32],
        out_router_logits: &mut [f32],
        out_shared_ffn: &mut [f32],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        if pos >= self.max_seq_len {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        let experts_per_layer = self.header.experts_per_layer as usize;

        if hidden.len() < h_dim {
            return Err(CortexError::OutputBufferTooSmall {
                got: hidden.len(),
                min: h_dim,
            });
        }
        if out_post_norm.len() < h_dim {
            return Err(CortexError::OutputBufferTooSmall {
                got: out_post_norm.len(),
                min: h_dim,
            });
        }
        if out_router_logits.len() < experts_per_layer {
            return Err(CortexError::OutputBufferTooSmall {
                got: out_router_logits.len(),
                min: experts_per_layer,
            });
        }
        if out_shared_ffn.len() < h_dim {
            return Err(CortexError::OutputBufferTooSmall {
                got: out_shared_ffn.len(),
                min: h_dim,
            });
        }

        let target_layer = self.clamped_target_layer(cortex, layer_idx);
        let rms_eps = self.header.rms_eps_f32();
        let post_attn_norm = self.layers[layer_idx]
            .post_attn_norm
            .ok_or_else(|| hot_err("missing LayerPostAttnNorm on legacy M=1 path"))?;
        let router_gate = self.layers[layer_idx].router_gate;
        let shared_expert = self.layers[layer_idx].shared_expert;
        let shared_scalar_gate = self.layers[layer_idx].shared_expert_scalar_gate;
        let need_post_norm_i8 = self.layers[layer_idx].need_post_norm_i8;
        let need_post_norm_q8_1 = self.layers[layer_idx].need_post_norm_q8_1;
        self.post_norm_i8_ready = false;
        self.post_norm_q8_1_ready = false;

        // 1. Upload hidden -> attention + residual add, then download updated `hidden` (pre-MoE).
        self.upload_f32_to_scratch(cortex, self.scratch.hidden, &hidden[..h_dim])?;
        self.enqueue_layer_attention_and_residual(cortex, layer_idx, pos, Some(pos_thw))?;
        self.download_f32_from_scratch(cortex, self.scratch.hidden, &mut hidden[..h_dim])?;

        // 2. Post-attention RMSNorm (`scratch.post_norm`) + single GPU `i8` / `Q8_1` quantize.
        self.launch_rmsnorm_multihead(
            cortex,
            self.scratch_buf,
            self.scratch.hidden,
            post_attn_norm.data_offset,
            self.scratch_buf,
            self.scratch.post_norm,
            1,
            h_dim as u32,
            rms_eps,
            target_layer,
        )?;
        if need_post_norm_i8 {
            self.launch_quantize_row_i8(
                cortex,
                self.scratch.post_norm,
                self.scratch.post_norm_i8,
                self.scratch.post_norm_scale,
                h_dim as u32,
                target_layer,
            )?;
            self.post_norm_i8_ready = true;
        }
        let pn_q8_1 = if need_post_norm_q8_1 && h_dim >= 256 && h_dim % 256 == 0 {
            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.post_norm,
                self.scratch_buf,
                self.scratch.q8_1_post_norm,
                h_dim,
                1,
                h_dim,
                self.scratch.q8_1_post_norm_stride,
                target_layer,
            )?;
            self.post_norm_q8_1_ready = true;
            Some((self.scratch.q8_1_post_norm, self.scratch.q8_1_post_norm_stride))
        } else {
            None
        };

        // 3. MoE router gate logits (`scratch.router`).
        self.launch_linear_dscale_to_buf_with_q8_1(
            cortex,
            router_gate,
            self.scratch.post_norm,
            self.scratch.post_norm_i8,
            self.scratch.post_norm_scale,
            pn_q8_1,
            self.scratch_buf,
            self.scratch.router,
            target_layer,
        )?;

        // 4. Optional shared expert SwiGLU FFN (+ optional sigmoid scalar gate).
        if let Some(shared) = shared_expert {
            if let Some(sg) = shared_scalar_gate {
                self.launch_linear_dscale_to_buf_with_q8_1(
                    cortex,
                    sg,
                    self.scratch.post_norm,
                    self.scratch.post_norm_i8,
                    self.scratch.post_norm_scale,
                    pn_q8_1,
                    self.scratch_buf,
                    self.scratch.scalar_gate,
                    target_layer,
                )?;
            }
            self.launch_linear_dscale_to_buf_with_q8_1(
                cortex,
                shared.gate,
                self.scratch.post_norm,
                self.scratch.post_norm_i8,
                self.scratch.post_norm_scale,
                pn_q8_1,
                self.scratch_buf,
                self.scratch.gate,
                target_layer,
            )?;
            self.launch_linear_dscale_to_buf_with_q8_1(
                cortex,
                shared.up,
                self.scratch.post_norm,
                self.scratch.post_norm_i8,
                self.scratch.post_norm_scale,
                pn_q8_1,
                self.scratch_buf,
                self.scratch.up,
                target_layer,
            )?;
            self.launch_swiglu(
                cortex,
                self.scratch.gate,
                self.scratch.up,
                self.scratch.act,
                i_dim as u32,
                target_layer,
            )?;
            if shared.down.dtype == HotTensorDtypeV3::I8RowScale {
                self.launch_quantize_row_i8(
                    cortex,
                    self.scratch.act,
                    self.scratch.quant_i8,
                    self.scratch.quant_scale,
                    i_dim as u32,
                    target_layer,
                )?;
            }
            self.launch_linear_dscale_to_buf(
                cortex,
                shared.down,
                self.scratch.act,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                self.scratch_buf,
                self.scratch.ffn_out,
                target_layer,
            )?;
        }

        // 5. Contiguous download of `[out_post_norm | out_router_logits]`.
        self.download_post_norm_and_router(
            cortex,
            &mut out_post_norm[..h_dim],
            &mut out_router_logits[..experts_per_layer],
        )?;

        if shared_expert.is_some() {
            self.download_f32_from_scratch(
                cortex,
                self.scratch.ffn_out,
                &mut out_shared_ffn[..h_dim],
            )?;
            if shared_scalar_gate.is_some() {
                let mut sg_val = [0.0f32; 1];
                self.download_f32_from_scratch(cortex, self.scratch.scalar_gate, &mut sg_val)?;
                let scale = 1.0 / (1.0 + (-sg_val[0]).exp());
                for v in &mut out_shared_ffn[..h_dim] {
                    *v *= scale;
                }
            }
        } else {
            out_shared_ffn[..h_dim].fill(0.0);
        }

        Ok(())
    }

    /// Execute one GPU-resident hot MoE expert SwiGLU FFN (`gate`, `up`, `SwiGLU`, `down`).
    pub fn run_hot_expert_ffn(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        expert_id: u32,
        norm_hidden: &[f32],
        out_ffn: &mut [f32],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        if norm_hidden.len() < h_dim {
            return Err(CortexError::OutputBufferTooSmall {
                got: norm_hidden.len(),
                min: h_dim,
            });
        }
        if out_ffn.len() < h_dim {
            return Err(CortexError::OutputBufferTooSmall {
                got: out_ffn.len(),
                min: h_dim,
            });
        }
        let expert = *self.layers[layer_idx]
            .hot_experts
            .get(&expert_id)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let target_layer = self.clamped_target_layer(cortex, layer_idx);

        self.upload_f32_to_scratch(cortex, self.scratch.norm, &norm_hidden[..h_dim])?;
        let need_i8_in = expert.gate.dtype == HotTensorDtypeV3::I8RowScale
            || expert.up.dtype == HotTensorDtypeV3::I8RowScale;
        if need_i8_in {
            self.launch_quantize_row_i8(
                cortex,
                self.scratch.norm,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                h_dim as u32,
                target_layer,
            )?;
        }
        let need_q4_in =
            expert.gate.q4_quant_kind().is_some() || expert.up.q4_quant_kind().is_some();
        let norm_q8_1 = if need_q4_in {
            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.norm,
                self.scratch_buf,
                self.scratch.q8_1_quant,
                h_dim,
                1,
                h_dim,
                self.scratch.q8_1_quant_stride,
                target_layer,
            )?;
            Some((self.scratch.q8_1_quant, self.scratch.q8_1_quant_stride))
        } else {
            None
        };

        self.launch_linear_dscale_to_buf_with_q8_1(
            cortex,
            expert.gate,
            self.scratch.norm,
            self.scratch.quant_i8,
            self.scratch.quant_scale,
            norm_q8_1,
            self.scratch_buf,
            self.scratch.gate,
            target_layer,
        )?;
        self.launch_linear_dscale_to_buf_with_q8_1(
            cortex,
            expert.up,
            self.scratch.norm,
            self.scratch.quant_i8,
            self.scratch.quant_scale,
            norm_q8_1,
            self.scratch_buf,
            self.scratch.up,
            target_layer,
        )?;
        self.launch_swiglu(
            cortex,
            self.scratch.gate,
            self.scratch.up,
            self.scratch.act,
            i_dim as u32,
            target_layer,
        )?;
        if expert.down.dtype == HotTensorDtypeV3::I8RowScale {
            self.launch_quantize_row_i8(
                cortex,
                self.scratch.act,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                i_dim as u32,
                target_layer,
            )?;
        }
        self.launch_linear_dscale_to_buf(
            cortex,
            expert.down,
            self.scratch.act,
            self.scratch.quant_i8,
            self.scratch.quant_scale,
            self.scratch_buf,
            self.scratch.ffn_out,
            target_layer,
        )?;
        self.download_f32_from_scratch(cortex, self.scratch.ffn_out, &mut out_ffn[..h_dim])
    }

    /// Execute final `RMSNorm` + `LmHead` projection to produce `[vocab_size]` output logits.
    pub fn run_final_lm_head(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        hidden: &[f32],
        out_logits: &mut [f32],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let h_dim = self.header.hidden_dim as usize;
        if hidden.len() < h_dim {
            return Err(CortexError::OutputBufferTooSmall {
                got: hidden.len(),
                min: h_dim,
            });
        }
        self.upload_f32_to_scratch(cortex, self.scratch.hidden, &hidden[..h_dim])?;
        self.run_final_lm_head_on_device(cortex, out_logits)
    }

    /// Enqueue `attn_norm` -> `GatedDeltaNet`/`GQA` -> `residual_scale_add(hidden += attn_out)`
    /// onto `cortex` using 100% GPU-resident quantization and device-scale DP4A.
    fn enqueue_layer_attention_and_residual(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        pos: usize,
        upload_rope_thw: Option<[u32; 3]>,
    ) -> Result<(), CortexError> {
        let h_dim = self.header.hidden_dim as usize;
        let num_heads = self.header.num_heads as usize;
        let num_kv_heads = self.header.num_kv_heads as usize;
        let head_dim = self.header.head_dim as usize;
        let rotary_dim = self.header.rotary_dim as usize;
        let gqa_attn_dim = self.header.gqa_attn_dim();
        let gqa_kv_dim = self.header.gqa_kv_dim();
        let delta_k_heads = self.header.delta_num_k_heads as usize;
        let delta_v_heads = self.header.delta_num_v_heads as usize;
        let delta_head_dim = self.header.delta_head_dim as usize;
        let delta_v_dim = self.header.delta_value_dim();
        let delta_conv_dim = self.header.delta_conv_dim();
        let conv_kernel_dim = self.header.conv_kernel_dim as usize;

        let target_layer = self.clamped_target_layer(cortex, layer_idx);
        let rms_eps = self.header.rms_eps_f32();
        let attn_norm = self.layers[layer_idx]
            .attn_norm
            .ok_or_else(|| hot_err("missing LayerAttnNorm on legacy M=1 path"))?;
        let attn_kind = self.layers[layer_idx].attn;

        self.launch_rmsnorm_multihead(
            cortex,
            self.scratch_buf,
            self.scratch.hidden,
            attn_norm.data_offset,
            self.scratch_buf,
            self.scratch.norm,
            1,
            h_dim as u32,
            rms_eps,
            target_layer,
        )?;

        match attn_kind {
            LayerAttentionTensors::DeltaNet {
                in_proj_qkv,
                conv1d,
                in_proj_z,
                in_proj_b,
                in_proj_a,
                a_log,
                dt_bias,
                gated_norm,
                out_proj,
                conv_state_offset,
                state_offset,
                slot_b_conv_state_offset,
                slot_b_state_offset,
                deltanet_layer_idx: _,
            } => {
                let (dn_buf, dn_conv_off, dn_state_off) = if self.active_deltanet_slot == 0 {
                    (self.state_buf, conv_state_offset, state_offset)
                } else {
                    (
                        self.deltanet_slot_b_buf,
                        slot_b_conv_state_offset,
                        slot_b_state_offset,
                    )
                };
                let any_i8 = in_proj_qkv.dtype == HotTensorDtypeV3::I8RowScale
                    || in_proj_z.dtype == HotTensorDtypeV3::I8RowScale
                    || in_proj_b.dtype == HotTensorDtypeV3::I8RowScale
                    || in_proj_a.dtype == HotTensorDtypeV3::I8RowScale;
                if any_i8 {
                    self.launch_quantize_row_i8(
                        cortex,
                        self.scratch.norm,
                        self.scratch.quant_i8,
                        self.scratch.quant_scale,
                        h_dim as u32,
                        target_layer,
                    )?;
                }
                let any_q4 = in_proj_qkv.q4_quant_kind().is_some()
                    || in_proj_z.q4_quant_kind().is_some()
                    || in_proj_b.q4_quant_kind().is_some()
                    || in_proj_a.q4_quant_kind().is_some();
                let norm_q8_1 = if any_q4 {
                    launch_quantize_q8_1_f32(
                        cortex,
                        self.scratch_buf,
                        self.scratch.norm,
                        self.scratch_buf,
                        self.scratch.q8_1_quant,
                        h_dim,
                        1,
                        h_dim,
                        self.scratch.q8_1_quant_stride,
                        target_layer,
                    )?;
                    Some((self.scratch.q8_1_quant, self.scratch.q8_1_quant_stride))
                } else {
                    None
                };

                self.launch_linear_dscale_to_buf_with_q8_1(
                    cortex,
                    in_proj_qkv,
                    self.scratch.norm,
                    self.scratch.quant_i8,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.q_or_qkv_raw,
                    target_layer,
                )?;
                self.launch_linear_dscale_to_buf_with_q8_1(
                    cortex,
                    in_proj_z,
                    self.scratch.norm,
                    self.scratch.quant_i8,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.z,
                    target_layer,
                )?;
                self.launch_linear_dscale_to_buf_with_q8_1(
                    cortex,
                    in_proj_b,
                    self.scratch.norm,
                    self.scratch.quant_i8,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.b_raw,
                    target_layer,
                )?;
                self.launch_linear_dscale_to_buf_with_q8_1(
                    cortex,
                    in_proj_a,
                    self.scratch.norm,
                    self.scratch.quant_i8,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.a_raw,
                    target_layer,
                )?;

                let conv_threads = 128u32;
                let conv_blocks = (delta_conv_dim as u32).max(1).div_ceil(conv_threads);
                let conv_spec = KernelLaunchSpec::single_layer_1d(
                    BUILTIN_DELTANET_CONV1D_SILU_F32_MODULE_ID,
                    conv_blocks,
                    conv_threads,
                    target_layer,
                );
                let conv_args = [
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.q_or_qkv_raw,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.weights_buf,
                        byte_offset: conv1d.data_offset,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: dn_buf,
                        byte_offset: dn_conv_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.q_gate_or_conv_out,
                    },
                    KernelArg::U32(delta_conv_dim as u32),
                    KernelArg::U32(conv_kernel_dim as u32),
                ];
                cortex.launch_kernel_with_args(&conv_spec, &conv_args)?;

                let rec_spec = KernelLaunchSpec::single_layer_1d(
                    BUILTIN_DELTANET_STEP_F32_MODULE_ID,
                    delta_v_heads as u32,
                    32,
                    target_layer,
                );
                let rec_args = [
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.q_gate_or_conv_out,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.z,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.b_raw,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.a_raw,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.weights_buf,
                        byte_offset: a_log.data_offset,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.weights_buf,
                        byte_offset: dt_bias.data_offset,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.weights_buf,
                        byte_offset: gated_norm.data_offset,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: dn_buf,
                        byte_offset: dn_state_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.attn_inner,
                    },
                    KernelArg::U32(delta_k_heads as u32),
                    KernelArg::U32(delta_v_heads as u32),
                    KernelArg::U32(delta_head_dim as u32),
                    KernelArg::F32(rms_eps),
                ];
                cortex.launch_kernel_with_args(&rec_spec, &rec_args)?;

                if out_proj.dtype == HotTensorDtypeV3::I8RowScale {
                    self.launch_quantize_row_i8(
                        cortex,
                        self.scratch.attn_inner,
                        self.scratch.quant_i8,
                        self.scratch.quant_scale,
                        delta_v_dim as u32,
                        target_layer,
                    )?;
                }
                self.launch_linear_dscale_to_buf(
                    cortex,
                    out_proj,
                    self.scratch.attn_inner,
                    self.scratch.quant_i8,
                    self.scratch.quant_scale,
                    self.scratch_buf,
                    self.scratch.attn_out,
                    target_layer,
                )?;
            }
            LayerAttentionTensors::Gqa {
                q_proj,
                q_gate_proj,
                k_proj,
                v_proj,
                q_norm,
                k_norm,
                o_proj,
                k_cache_offset,
                v_cache_offset,
                k_scales_offset,
                v_scales_offset,
                gqa_layer_idx,
            } => {
                let any_i8 = q_proj.dtype == HotTensorDtypeV3::I8RowScale
                    || q_gate_proj.dtype == HotTensorDtypeV3::I8RowScale
                    || k_proj.dtype == HotTensorDtypeV3::I8RowScale
                    || v_proj.dtype == HotTensorDtypeV3::I8RowScale;
                if any_i8 {
                    self.launch_quantize_row_i8(
                        cortex,
                        self.scratch.norm,
                        self.scratch.quant_i8,
                        self.scratch.quant_scale,
                        h_dim as u32,
                        target_layer,
                    )?;
                }
                let any_q4 = q_proj.q4_quant_kind().is_some()
                    || q_gate_proj.q4_quant_kind().is_some()
                    || k_proj.q4_quant_kind().is_some()
                    || v_proj.q4_quant_kind().is_some();
                let norm_q8_1 = if any_q4 {
                    launch_quantize_q8_1_f32(
                        cortex,
                        self.scratch_buf,
                        self.scratch.norm,
                        self.scratch_buf,
                        self.scratch.q8_1_quant,
                        h_dim,
                        1,
                        h_dim,
                        self.scratch.q8_1_quant_stride,
                        target_layer,
                    )?;
                    Some((self.scratch.q8_1_quant, self.scratch.q8_1_quant_stride))
                } else {
                    None
                };

                self.launch_linear_dscale_to_buf_with_q8_1(
                    cortex,
                    q_proj,
                    self.scratch.norm,
                    self.scratch.quant_i8,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.q_or_qkv_raw,
                    target_layer,
                )?;
                self.launch_linear_dscale_to_buf_with_q8_1(
                    cortex,
                    q_gate_proj,
                    self.scratch.norm,
                    self.scratch.quant_i8,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.q_gate_or_conv_out,
                    target_layer,
                )?;

                if let Some(pos_thw) = upload_rope_thw {
                    self.upload_rope_tables_thw(cortex, pos_thw)?;
                }

                match self.kv_quant_mode {
                    KvQuantMode::F32 => {
                        let kv_pos_bytes = pos
                            .checked_mul(gqa_kv_dim)
                            .and_then(|n| n.checked_mul(4))
                            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                        let k_slot_off = k_cache_offset
                            .checked_add(kv_pos_bytes)
                            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                        let v_slot_off = v_cache_offset
                            .checked_add(kv_pos_bytes)
                            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

                        self.launch_linear_dscale_to_buf_with_q8_1(
                            cortex,
                            k_proj,
                            self.scratch.norm,
                            self.scratch.quant_i8,
                            self.scratch.quant_scale,
                            norm_q8_1,
                            self.kv_cache_buf,
                            k_slot_off,
                            target_layer,
                        )?;
                        self.launch_linear_dscale_to_buf_with_q8_1(
                            cortex,
                            v_proj,
                            self.scratch.norm,
                            self.scratch.quant_i8,
                            self.scratch.quant_scale,
                            norm_q8_1,
                            self.kv_cache_buf,
                            v_slot_off,
                            target_layer,
                        )?;

                        self.launch_rmsnorm_multihead(
                            cortex,
                            self.scratch_buf,
                            self.scratch.q_or_qkv_raw,
                            q_norm.data_offset,
                            self.scratch_buf,
                            self.scratch.q_or_qkv_raw,
                            num_heads as u32,
                            head_dim as u32,
                            rms_eps,
                            target_layer,
                        )?;
                        self.launch_rmsnorm_multihead(
                            cortex,
                            self.kv_cache_buf,
                            k_slot_off,
                            k_norm.data_offset,
                            self.kv_cache_buf,
                            k_slot_off,
                            num_kv_heads as u32,
                            head_dim as u32,
                            rms_eps,
                            target_layer,
                        )?;
                        self.launch_rope_inplace(
                            cortex,
                            self.scratch_buf,
                            self.scratch.q_or_qkv_raw,
                            num_heads as u32,
                            head_dim as u32,
                            rotary_dim as u32,
                            target_layer,
                        )?;
                        self.launch_rope_inplace(
                            cortex,
                            self.kv_cache_buf,
                            k_slot_off,
                            num_kv_heads as u32,
                            head_dim as u32,
                            rotary_dim as u32,
                            target_layer,
                        )?;

                        let gqa_threads = if head_dim == 256 { 256u32 } else { 32u32 };
                        let gqa_spec = KernelLaunchSpec::single_layer_1d(
                            BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID,
                            num_heads as u32,
                            gqa_threads,
                            target_layer,
                        );
                        let seq_len_u32 = pos
                            .checked_add(1)
                            .and_then(|n| u32::try_from(n).ok())
                            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                        let gqa_args = [
                            KernelArg::DeviceBuffer {
                                buffer_id: self.scratch_buf,
                                byte_offset: self.scratch.q_or_qkv_raw,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.scratch_buf,
                                byte_offset: self.scratch.q_gate_or_conv_out,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.kv_cache_buf,
                                byte_offset: k_cache_offset,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.kv_cache_buf,
                                byte_offset: v_cache_offset,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.scratch_buf,
                                byte_offset: self.scratch.attn_inner,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.scratch_buf,
                                byte_offset: self.scratch.scores,
                            },
                            KernelArg::U32(seq_len_u32),
                            KernelArg::U32(num_heads as u32),
                            KernelArg::U32(num_kv_heads as u32),
                            KernelArg::U32(head_dim as u32),
                            KernelArg::U32(gqa_kv_dim as u32),
                        ];
                        cortex.launch_kernel_with_args(&gqa_spec, &gqa_args)?;
                    }
                    KvQuantMode::RhtInt8 => {
                        self.launch_linear_dscale_to_buf_with_q8_1(
                            cortex,
                            k_proj,
                            self.scratch.norm,
                            self.scratch.quant_i8,
                            self.scratch.quant_scale,
                            norm_q8_1,
                            self.scratch_buf,
                            self.scratch.kv_tmp_k,
                            target_layer,
                        )?;
                        self.launch_linear_dscale_to_buf_with_q8_1(
                            cortex,
                            v_proj,
                            self.scratch.norm,
                            self.scratch.quant_i8,
                            self.scratch.quant_scale,
                            norm_q8_1,
                            self.scratch_buf,
                            self.scratch.kv_tmp_v,
                            target_layer,
                        )?;
                        self.launch_rmsnorm_multihead(
                            cortex,
                            self.scratch_buf,
                            self.scratch.q_or_qkv_raw,
                            q_norm.data_offset,
                            self.scratch_buf,
                            self.scratch.q_or_qkv_raw,
                            num_heads as u32,
                            head_dim as u32,
                            rms_eps,
                            target_layer,
                        )?;
                        self.launch_rmsnorm_multihead(
                            cortex,
                            self.scratch_buf,
                            self.scratch.kv_tmp_k,
                            k_norm.data_offset,
                            self.scratch_buf,
                            self.scratch.kv_tmp_k,
                            num_kv_heads as u32,
                            head_dim as u32,
                            rms_eps,
                            target_layer,
                        )?;
                        self.launch_rope_inplace(
                            cortex,
                            self.scratch_buf,
                            self.scratch.q_or_qkv_raw,
                            num_heads as u32,
                            head_dim as u32,
                            rotary_dim as u32,
                            target_layer,
                        )?;
                        self.launch_rope_inplace(
                            cortex,
                            self.scratch_buf,
                            self.scratch.kv_tmp_k,
                            num_kv_heads as u32,
                            head_dim as u32,
                            rotary_dim as u32,
                            target_layer,
                        )?;
                        launch_rht_transform_f32(
                            cortex,
                            self.scratch_buf,
                            self.scratch.q_or_qkv_raw,
                            self.scratch_buf,
                            self.scratch.q_or_qkv_raw,
                            num_heads,
                            head_dim,
                            false,
                            target_layer,
                        )?;
                        let k_fb_off = self.scratch.rht_k_fallback
                            + gqa_layer_idx * self.scratch.rht_fallback_layer_stride;
                        let v_fb_off = self.scratch.rht_v_fallback
                            + gqa_layer_idx * self.scratch.rht_fallback_layer_stride;
                        launch_rht_kv_write_planar_i8_f32(
                            cortex,
                            self.scratch_buf,
                            self.scratch.kv_tmp_k,
                            self.kv_cache_buf,
                            k_cache_offset,
                            self.kv_cache_buf,
                            k_scales_offset,
                            self.scratch_buf,
                            k_fb_off,
                            pos,
                            num_kv_heads,
                            head_dim,
                            RHT_RUNTIME_FALLBACK_SLOTS,
                            target_layer,
                        )?;
                        launch_rht_kv_write_planar_i8_f32(
                            cortex,
                            self.scratch_buf,
                            self.scratch.kv_tmp_v,
                            self.kv_cache_buf,
                            v_cache_offset,
                            self.kv_cache_buf,
                            v_scales_offset,
                            self.scratch_buf,
                            v_fb_off,
                            pos,
                            num_kv_heads,
                            head_dim,
                            RHT_RUNTIME_FALLBACK_SLOTS,
                            target_layer,
                        )?;
                        let seq_len_u32 = pos
                            .checked_add(1)
                            .and_then(|n| u32::try_from(n).ok())
                            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                        let rht_spec = KernelLaunchSpec::single_layer_1d(
                            BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID,
                            num_heads as u32,
                            32,
                            target_layer,
                        );
                        let rht_args = [
                            KernelArg::DeviceBuffer {
                                buffer_id: self.scratch_buf,
                                byte_offset: self.scratch.q_or_qkv_raw,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.scratch_buf,
                                byte_offset: self.scratch.q_gate_or_conv_out,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.kv_cache_buf,
                                byte_offset: k_cache_offset,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.kv_cache_buf,
                                byte_offset: k_scales_offset,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.scratch_buf,
                                byte_offset: k_fb_off,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.kv_cache_buf,
                                byte_offset: v_cache_offset,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.kv_cache_buf,
                                byte_offset: v_scales_offset,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.scratch_buf,
                                byte_offset: v_fb_off,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.scratch_buf,
                                byte_offset: self.scratch.attn_inner,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: self.scratch_buf,
                                byte_offset: self.scratch.scores,
                            },
                            KernelArg::U32(seq_len_u32),
                            KernelArg::U32(num_heads as u32),
                            KernelArg::U32(num_kv_heads as u32),
                            KernelArg::U32(head_dim as u32),
                            KernelArg::U32((1u32 << 16) | (RHT_RUNTIME_FALLBACK_SLOTS as u32)),
                        ];
                        cortex.launch_kernel_with_args(&rht_spec, &rht_args)?;
                    }
                }

                if o_proj.dtype == HotTensorDtypeV3::I8RowScale {
                    self.launch_quantize_row_i8(
                        cortex,
                        self.scratch.attn_inner,
                        self.scratch.quant_i8,
                        self.scratch.quant_scale,
                        gqa_attn_dim as u32,
                        target_layer,
                    )?;
                }
                self.launch_linear_dscale_to_buf(
                    cortex,
                    o_proj,
                    self.scratch.attn_inner,
                    self.scratch.quant_i8,
                    self.scratch.quant_scale,
                    self.scratch_buf,
                    self.scratch.attn_out,
                    target_layer,
                )?;
            }
        }

        self.launch_residual_scale_add(
            cortex,
            self.scratch.hidden,
            self.scratch.attn_out,
            h_dim as u32,
            1.0,
            target_layer,
        )
    }

    #[inline]
    pub(super) fn ensure_live(&self) -> Result<(), CortexError> {
        if self.released {
            Err(CortexError::InvalidDeviceBuffer(self.weights_buf))
        } else {
            Ok(())
        }
    }

    #[inline]
    pub(super) fn clamped_target_layer(&self, cortex: &dyn HotCortexPort, layer_idx: usize) -> usize {
        layer_idx.min(cortex.num_layers().saturating_sub(1))
    }

    fn upload_f32_to_scratch(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        scratch_offset: usize,
        vals: &[f32],
    ) -> Result<(), CortexError> {
        let byte_len = vals.len() * 4;
        write_f32_slice_le(vals, &mut self.host_byte_scratch[..byte_len]);
        cortex.upload_device_buffer(
            self.scratch_buf,
            scratch_offset,
            &self.host_byte_scratch[..byte_len],
        )
    }

    fn download_f32_from_scratch(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        scratch_offset: usize,
        out: &mut [f32],
    ) -> Result<(), CortexError> {
        let byte_len = out.len() * 4;
        cortex.download_device_buffer(
            self.scratch_buf,
            scratch_offset,
            &mut self.host_byte_scratch[..byte_len],
        )?;
        read_f32_slice_le(&self.host_byte_scratch[..byte_len], out);
        Ok(())
    }

    fn download_post_norm_and_router(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        out_post_norm: &mut [f32],
        out_router_logits: &mut [f32],
    ) -> Result<(), CortexError> {
        let post_norm_bytes = out_post_norm.len() * 4;
        let router_bytes = out_router_logits.len() * 4;
        let total_bytes = post_norm_bytes + router_bytes;
        debug_assert_eq!(self.scratch.router, self.scratch.post_norm + post_norm_bytes);
        cortex.download_device_buffer(
            self.scratch_buf,
            self.scratch.post_norm,
            &mut self.host_byte_scratch[..total_bytes],
        )?;
        read_f32_slice_le(&self.host_byte_scratch[..post_norm_bytes], out_post_norm);
        read_f32_slice_le(
            &self.host_byte_scratch[post_norm_bytes..total_bytes],
            out_router_logits,
        );
        Ok(())
    }

    fn upload_rope_tables_thw(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        pos_thw: [u32; 3],
    ) -> Result<(), CortexError> {
        let rotary_dim = self.header.rotary_dim as usize;
        let half = rotary_dim / 2;
        if half == 0 {
            return Ok(());
        }
        compute_mrope_cos_sin_f32(
            rotary_dim,
            pos_thw,
            self.rope_theta,
            &mut self.host_rope_cos[..half],
            &mut self.host_rope_sin[..half],
        );
        let half_bytes = half * 4;
        let total_bytes = half_bytes * 2;
        debug_assert_eq!(self.scratch.rope_sin, self.scratch.rope_cos + half_bytes);
        write_f32_slice_le(
            &self.host_rope_cos[..half],
            &mut self.host_byte_scratch[..half_bytes],
        );
        write_f32_slice_le(
            &self.host_rope_sin[..half],
            &mut self.host_byte_scratch[half_bytes..total_bytes],
        );
        cortex.upload_device_buffer(
            self.scratch_buf,
            self.scratch.rope_cos,
            &self.host_byte_scratch[..total_bytes],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_quantize_row_i8(
        &self,
        cortex: &mut dyn HotCortexPort,
        src_f32_off: usize,
        dst_i8_off: usize,
        out_scale_off: usize,
        len: u32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID,
            1,
            32,
            target_layer,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: src_f32_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: dst_i8_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: out_scale_off,
            },
            KernelArg::U32(len),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_rmsnorm_multihead(
        &self,
        cortex: &mut dyn HotCortexPort,
        x_buf: DeviceBufferId,
        x_off: usize,
        weight_off: usize,
        out_buf: DeviceBufferId,
        out_off: usize,
        num_heads: u32,
        head_dim: u32,
        eps: f32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_RMSNORM_F32_MODULE_ID,
            num_heads,
            32,
            target_layer,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: x_buf,
                byte_offset: x_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.weights_buf,
                byte_offset: weight_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: out_buf,
                byte_offset: out_off,
            },
            KernelArg::U32(num_heads),
            KernelArg::U32(head_dim),
            KernelArg::F32(eps),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rope_inplace(
        &self,
        cortex: &mut dyn HotCortexPort,
        vec_buf: DeviceBufferId,
        vec_off: usize,
        num_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let pairs = num_heads.saturating_mul(rotary_dim / 2).max(1);
        let threads = 64u32;
        let blocks = pairs.div_ceil(threads);
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_ROPE_INPLACE_F32_MODULE_ID,
            blocks,
            threads,
            target_layer,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: vec_buf,
                byte_offset: vec_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.rope_cos,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.rope_sin,
            },
            KernelArg::U32(num_heads),
            KernelArg::U32(head_dim),
            KernelArg::U32(rotary_dim),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    pub(super) fn launch_swiglu(
        &self,
        cortex: &mut dyn HotCortexPort,
        gate_off: usize,
        up_off: usize,
        out_off: usize,
        len: u32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let threads = 128u32;
        let blocks = len.max(1).div_ceil(threads);
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_SWIGLU_F32_MODULE_ID,
            blocks,
            threads,
            target_layer,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: gate_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: up_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: out_off,
            },
            KernelArg::U32(len),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    pub(super) fn launch_residual_scale_add(
        &self,
        cortex: &mut dyn HotCortexPort,
        dst_off: usize,
        src_off: usize,
        len: u32,
        scale: f32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let threads = 128u32;
        let blocks = len.max(1).div_ceil(threads);
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID,
            blocks,
            threads,
            target_layer,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: dst_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: src_off,
            },
            KernelArg::U32(len),
            KernelArg::F32(scale),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    pub(super) fn launch_residual_sigmoid_scale_add(
        &self,
        cortex: &mut dyn HotCortexPort,
        dst_off: usize,
        src_off: usize,
        gate_scalar_off: usize,
        len: u32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let threads = 128u32;
        let blocks = len.max(1).div_ceil(threads);
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_RESIDUAL_SIGMOID_SCALE_ADD_F32_MODULE_ID,
            blocks,
            threads,
            target_layer,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: dst_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: src_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: gate_scalar_off,
            },
            KernelArg::U32(len),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_vq165_gemv_dscale(
        &self,
        cortex: &mut dyn HotCortexPort,
        cache_buf: DeviceBufferId,
        packed_off: usize,
        codebook_off: usize,
        row_scales_off: usize,
        act_i8_off: usize,
        act_scale_off: usize,
        out_off: usize,
        rows: u32,
        cols: u32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let spec = KernelLaunchSpec::for_vq165_gemv_dscale(rows, target_layer);
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: cache_buf,
                byte_offset: packed_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: cache_buf,
                byte_offset: codebook_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: cache_buf,
                byte_offset: row_scales_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: act_i8_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: out_off,
            },
            KernelArg::U32(rows),
            KernelArg::U32(cols),
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: act_scale_off,
            },
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_linear_dscale_to_buf(
        &self,
        cortex: &mut dyn HotCortexPort,
        tensor: TensorRef,
        act_f32_scratch_off: usize,
        act_i8_scratch_off: usize,
        act_scale_scratch_off: usize,
        out_buf: DeviceBufferId,
        out_off: usize,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        self.launch_linear_dscale_to_buf_with_q8_1(
            cortex,
            tensor,
            act_f32_scratch_off,
            act_i8_scratch_off,
            act_scale_scratch_off,
            None,
            out_buf,
            out_off,
            target_layer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_linear_dscale_to_buf_with_q8_1(
        &self,
        cortex: &mut dyn HotCortexPort,
        tensor: TensorRef,
        act_f32_scratch_off: usize,
        act_i8_scratch_off: usize,
        act_scale_scratch_off: usize,
        pre_q8_1: Option<(usize, usize)>,
        out_buf: DeviceBufferId,
        out_off: usize,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        match tensor.dtype {
            HotTensorDtypeV3::I8RowScale => {
                let spec =
                    KernelLaunchSpec::for_dp4a_gemv_dscale_wave_split(tensor.rows, target_layer);
                let args = [
                    KernelArg::DeviceBuffer {
                        buffer_id: self.weights_buf,
                        byte_offset: tensor.data_offset,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.weights_buf,
                        byte_offset: tensor.scale_offset,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: act_i8_scratch_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: out_buf,
                        byte_offset: out_off,
                    },
                    KernelArg::U32(tensor.rows),
                    KernelArg::U32(tensor.cols),
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: act_scale_scratch_off,
                    },
                ];
                cortex.launch_kernel_with_args(&spec, &args)
            }
            HotTensorDtypeV3::Iq4Xs | HotTensorDtypeV3::Q4K => {
                let quant = tensor
                    .q4_quant_kind()
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                let (q8_off, q8_stride) = if let Some(pre) = pre_q8_1 {
                    pre
                } else {
                    launch_quantize_q8_1_f32(
                        cortex,
                        self.scratch_buf,
                        act_f32_scratch_off,
                        self.scratch_buf,
                        self.scratch.q8_1_quant,
                        tensor.cols as usize,
                        1,
                        tensor.cols as usize,
                        self.scratch.q8_1_quant_stride,
                        target_layer,
                    )?;
                    (self.scratch.q8_1_quant, self.scratch.q8_1_quant_stride)
                };
                launch_q4_gemv_q24_40_f32(
                    cortex,
                    quant,
                    self.weights_buf,
                    tensor.data_offset,
                    self.scratch_buf,
                    q8_off,
                    out_buf,
                    out_off,
                    tensor.rows as usize,
                    tensor.cols as usize,
                    1,
                    q8_stride,
                    tensor.rows as usize,
                    target_layer,
                )
            }
            HotTensorDtypeV3::F32 => {
                let warps_per_block = 4u32;
                let blocks = tensor.rows.max(1).div_ceil(warps_per_block);
                let spec = KernelLaunchSpec::single_layer_1d(
                    BUILTIN_GEMV_F32_MODULE_ID,
                    blocks,
                    warps_per_block * 32,
                    target_layer,
                );
                let args = [
                    KernelArg::DeviceBuffer {
                        buffer_id: self.weights_buf,
                        byte_offset: tensor.data_offset,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: act_f32_scratch_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: out_buf,
                        byte_offset: out_off,
                    },
                    KernelArg::U32(tensor.rows),
                    KernelArg::U32(tensor.cols),
                ];
                cortex.launch_kernel_with_args(&spec, &args)
            }
            HotTensorDtypeV3::BF16 | HotTensorDtypeV3::F16 => {
                Err(CortexError::InvalidKernelLaunchConfig)
            }
        }
    }

    /// Upload `self.host_byte_scratch[..total_bytes]` in `<= ASYNC_STAGING_SLOT_BYTES` (`16 KiB`)
    /// async chunks; `HotCortexPort` owns the monotonic staging ring cursor & per-slot `CUevent`
    /// synchronization internally (`ENG-08`).
    pub(super) fn upload_bytes_chunked_async(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        dst_buf: DeviceBufferId,
        dst_offset: usize,
        total_bytes: usize,
    ) -> Result<(), CortexError> {
        let mut off = 0usize;
        while off < total_bytes {
            let take = (total_bytes - off).min(crate::port::ASYNC_STAGING_SLOT_BYTES);
            cortex.upload_device_buffer_async(
                dst_buf,
                dst_offset + off,
                &self.host_byte_scratch[off..off + take],
                0,
            )?;
            off += take;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_batch_quantize_row_i8(
        &self,
        cortex: &mut dyn HotCortexPort,
        src_f32_off: usize,
        dst_i8_off: usize,
        out_scales_off: usize,
        len: u32,
        num_rows: u32,
        src_stride_elems: u32,
        dst_stride_bytes: u32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_BATCH_QUANTIZE_ROW_I8_F32_MODULE_ID,
            num_rows,
            256,
            target_layer,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: src_f32_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: dst_i8_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: out_scales_off,
            },
            KernelArg::U32(len),
            KernelArg::U32(num_rows),
            KernelArg::U32(src_stride_elems),
            KernelArg::U32(dst_stride_bytes),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_linear_batch_m4(
        &self,
        cortex: &mut dyn HotCortexPort,
        tensor: TensorRef,
        act_f32_off: usize,
        act_f32_stride_elems: usize,
        act_i8_off: usize,
        act_i8_stride_bytes: usize,
        act_scales_off: usize,
        out_buf: DeviceBufferId,
        out_off: usize,
        out_stride_elems: usize,
        m_width: usize,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        self.launch_linear_batch_m4_with_q8_1(
            cortex,
            tensor,
            act_f32_off,
            act_f32_stride_elems,
            act_i8_off,
            act_i8_stride_bytes,
            act_scales_off,
            None,
            out_buf,
            out_off,
            out_stride_elems,
            m_width,
            target_layer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_linear_batch_m4_with_q8_1(
        &self,
        cortex: &mut dyn HotCortexPort,
        tensor: TensorRef,
        act_f32_off: usize,
        act_f32_stride_elems: usize,
        act_i8_off: usize,
        act_i8_stride_bytes: usize,
        act_scales_off: usize,
        pre_q8_1: Option<(usize, usize)>,
        out_buf: DeviceBufferId,
        out_off: usize,
        out_stride_elems: usize,
        m_width: usize,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        match tensor.dtype {
            HotTensorDtypeV3::I8RowScale => {
                if m_width == 1 {
                    let spec =
                        KernelLaunchSpec::for_dp4a_gemv_dscale_wave_split(tensor.rows, target_layer);
                    let args = [
                        KernelArg::DeviceBuffer {
                            buffer_id: self.weights_buf,
                            byte_offset: tensor.data_offset,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.weights_buf,
                            byte_offset: tensor.scale_offset,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: self.scratch_buf,
                            byte_offset: act_i8_off,
                        },
                        KernelArg::DeviceBuffer {
                            buffer_id: out_buf,
                            byte_offset: out_off,
                        },
                        KernelArg::U32(tensor.rows),
                        KernelArg::U32(tensor.cols),
                        KernelArg::DeviceBuffer {
                            buffer_id: self.scratch_buf,
                            byte_offset: act_scales_off,
                        },
                    ];
                    return cortex.launch_kernel_with_args(&spec, &args);
                }
                let warps_per_block = if tensor.rows <= 512 { 2u32 } else { 8u32 };
                let blocks = tensor.rows.max(1).div_ceil(warps_per_block);
                let spec = KernelLaunchSpec::single_layer_1d(
                    BUILTIN_DP4A_GEMM_M4_DSCALE_MODULE_ID,
                    blocks,
                    warps_per_block * 32,
                    target_layer,
                );
                let args = [
                    KernelArg::DeviceBuffer {
                        buffer_id: self.weights_buf,
                        byte_offset: tensor.data_offset,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.weights_buf,
                        byte_offset: tensor.scale_offset,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: act_i8_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: act_scales_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: out_buf,
                        byte_offset: out_off,
                    },
                    KernelArg::U32(tensor.rows),
                    KernelArg::U32(tensor.cols),
                    KernelArg::U32(m_width as u32),
                    KernelArg::U32(act_i8_stride_bytes as u32),
                    KernelArg::U32(out_stride_elems as u32),
                ];
                cortex.launch_kernel_with_args(&spec, &args)
            }
            HotTensorDtypeV3::Iq4Xs | HotTensorDtypeV3::Q4K => {
                let quant = tensor
                    .q4_quant_kind()
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                let (q8_off, q8_stride) = if let Some(pre) = pre_q8_1 {
                    pre
                } else {
                    launch_quantize_q8_1_f32(
                        cortex,
                        self.scratch_buf,
                        act_f32_off,
                        self.scratch_buf,
                        self.scratch.q8_1_quant,
                        tensor.cols as usize,
                        m_width,
                        act_f32_stride_elems,
                        self.scratch.q8_1_quant_stride,
                        target_layer,
                    )?;
                    (self.scratch.q8_1_quant, self.scratch.q8_1_quant_stride)
                };
                launch_q4_gemv_q24_40_f32(
                    cortex,
                    quant,
                    self.weights_buf,
                    tensor.data_offset,
                    self.scratch_buf,
                    q8_off,
                    out_buf,
                    out_off,
                    tensor.rows as usize,
                    tensor.cols as usize,
                    m_width,
                    q8_stride,
                    out_stride_elems,
                    target_layer,
                )
            }
            HotTensorDtypeV3::F32 => {
                let (blocks, threads) = if tensor.rows <= 32 && tensor.cols >= 512 {
                    (tensor.rows.max(1) * (m_width as u32), 256u32)
                } else {
                    let warps_per_block = if tensor.rows > 256 {
                        8u32
                    } else if tensor.rows >= 64 {
                        4u32
                    } else {
                        1u32
                    };
                    (tensor.rows.max(1).div_ceil(warps_per_block), warps_per_block * 32)
                };
                let spec = KernelLaunchSpec::single_layer_1d(
                    BUILTIN_GEMM_F32_M4_MODULE_ID,
                    blocks,
                    threads,
                    target_layer,
                );
                let args = [
                    KernelArg::DeviceBuffer {
                        buffer_id: self.weights_buf,
                        byte_offset: tensor.data_offset,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: act_f32_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: out_buf,
                        byte_offset: out_off,
                    },
                    KernelArg::U32(tensor.rows),
                    KernelArg::U32(tensor.cols),
                    KernelArg::U32(m_width as u32),
                    KernelArg::U32(act_f32_stride_elems as u32),
                    KernelArg::U32(out_stride_elems as u32),
                ];
                cortex.launch_kernel_with_args(&spec, &args)
            }
            HotTensorDtypeV3::BF16 | HotTensorDtypeV3::F16 => {
                Err(CortexError::InvalidKernelLaunchConfig)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_copy_f32(
        &self,
        cortex: &mut dyn HotCortexPort,
        dst_buf: DeviceBufferId,
        dst_off: usize,
        src_buf: DeviceBufferId,
        src_off: usize,
        len: u32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let threads = 256u32;
        let blocks = if len >= 1024 && (len & 3) == 0 && ((dst_off | src_off) & 15) == 0 {
            (len / 4).div_ceil(threads)
        } else {
            len.max(1).div_ceil(threads)
        };
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_COPY_F32_MODULE_ID,
            blocks,
            threads,
            target_layer,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: dst_buf,
                byte_offset: dst_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: src_buf,
                byte_offset: src_off,
            },
            KernelArg::U32(len),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_deltanet_conv_and_step(
        &self,
        cortex: &mut dyn HotCortexPort,
        conv1d_weight_off: usize,
        a_log_off: usize,
        dt_bias_off: usize,
        gated_norm_off: usize,
        qkv_raw_off: usize,
        conv_out_off: usize,
        z_off: usize,
        b_raw_off: usize,
        a_raw_off: usize,
        dn_buf: DeviceBufferId,
        dn_conv_off: usize,
        dn_state_off: usize,
        attn_inner_off: usize,
        delta_conv_dim: usize,
        conv_kernel_dim: usize,
        delta_k_heads: usize,
        delta_v_heads: usize,
        delta_head_dim: usize,
        rms_eps: f32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let conv_threads = 128u32;
        let conv_blocks = (delta_conv_dim as u32).max(1).div_ceil(conv_threads);
        let conv_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_DELTANET_CONV1D_SILU_F32_MODULE_ID,
            conv_blocks,
            conv_threads,
            target_layer,
        );
        let conv_args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: qkv_raw_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.weights_buf,
                byte_offset: conv1d_weight_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: dn_buf,
                byte_offset: dn_conv_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: conv_out_off,
            },
            KernelArg::U32(delta_conv_dim as u32),
            KernelArg::U32(conv_kernel_dim as u32),
        ];
        cortex.launch_kernel_with_args(&conv_spec, &conv_args)?;

        let rec_module = if self.deltanet_output_gate_sigmoid {
            BUILTIN_DELTANET_STEP_SIGMOID_F32_MODULE_ID
        } else {
            BUILTIN_DELTANET_STEP_F32_MODULE_ID
        };
        let rec_threads = if delta_head_dim == 128 { 128u32 } else { 32u32 };
        let rec_spec = KernelLaunchSpec::single_layer_1d(
            rec_module,
            delta_v_heads as u32,
            rec_threads,
            target_layer,
        );
        let rec_args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: conv_out_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: z_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: b_raw_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: a_raw_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.weights_buf,
                byte_offset: a_log_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.weights_buf,
                byte_offset: dt_bias_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.weights_buf,
                byte_offset: gated_norm_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: dn_buf,
                byte_offset: dn_state_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: attn_inner_off,
            },
            KernelArg::U32(delta_k_heads as u32),
            KernelArg::U32(delta_v_heads as u32),
            KernelArg::U32(delta_head_dim as u32),
            KernelArg::F32(rms_eps),
        ];
        cortex.launch_kernel_with_args(&rec_spec, &rec_args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_rope_inplace_at(
        &self,
        cortex: &mut dyn HotCortexPort,
        vec_buf: DeviceBufferId,
        vec_off: usize,
        cos_off: usize,
        sin_off: usize,
        num_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let pairs = num_heads.saturating_mul(rotary_dim / 2).max(1);
        let threads = 64u32;
        let blocks = pairs.div_ceil(threads);
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_ROPE_INPLACE_F32_MODULE_ID,
            blocks,
            threads,
            target_layer,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: vec_buf,
                byte_offset: vec_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: cos_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: sin_off,
            },
            KernelArg::U32(num_heads),
            KernelArg::U32(head_dim),
            KernelArg::U32(rotary_dim),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    fn flush_vq165_2d_q24_40_batch(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        pairs: &[(usize, DeviceBufferId, usize, ColdExpertVqFfnHeader, f32)],
        m_width: usize,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let n_pairs = pairs.len();
        if n_pairs == 0 {
            return Ok(());
        }
        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        let gate_up_w_bytes = i_dim * (h_dim / 256) * 192;
        let down_w_bytes = h_dim * (i_dim / 256) * 192;
        let i_s_bytes = i_dim * 4;
        let h_s_bytes = h_dim * 4;

        // 1. Stage 8-ptr/pair table for 2D fused VQ165 gate+up+SwiGLU.
        self.ptr_stage_scratch.clear();
        for &(m, cbuf, coff, hdr, _) in pairs {
            self.ptr_stage_scratch
                .push((cbuf, coff + hdr.gate_packed_offset as usize, gate_up_w_bytes));
            self.ptr_stage_scratch
                .push((cbuf, coff + hdr.gate_codebook_offset as usize, 64));
            self.ptr_stage_scratch
                .push((cbuf, coff + hdr.gate_scales_offset as usize, i_s_bytes));
            self.ptr_stage_scratch
                .push((cbuf, coff + hdr.up_packed_offset as usize, gate_up_w_bytes));
            self.ptr_stage_scratch
                .push((cbuf, coff + hdr.up_codebook_offset as usize, 64));
            self.ptr_stage_scratch
                .push((cbuf, coff + hdr.up_scales_offset as usize, i_s_bytes));
            self.ptr_stage_scratch.push((
                self.scratch_buf,
                self.scratch.post_norm_i8 + m * self.scratch.post_norm_i8_stride,
                h_dim,
            ));
            self.ptr_stage_scratch
                .push((self.scratch_buf, self.scratch.post_norm_scale + m * 4, 4));
        }
        cortex.stage_typed_ptr_table_async(
            self.scratch_buf,
            self.scratch.vq_gate_up_ptr_table,
            &self.ptr_stage_scratch,
            0,
        )?;

        let warps_per_block = 8u32;
        let gu_spec = KernelLaunchSpec::single_layer_2d(
            BUILTIN_VQ165_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
            (i_dim as u32).max(1).div_ceil(warps_per_block),
            n_pairs as u32,
            warps_per_block * 32,
            target_layer,
        );
        let gu_args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.vq_gate_up_ptr_table,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.fused_act_f32,
            },
            KernelArg::U32(i_dim as u32),
            KernelArg::U32(h_dim as u32),
            KernelArg::U32(n_pairs as u32),
            KernelArg::U32(i_dim as u32),
        ];
        cortex.launch_kernel_with_args(&gu_spec, &gu_args)?;

        // 2. Quantize all `n_pairs` intermediate `[i_dim]` SwiGLU rows in 1 launch.
        self.launch_batch_quantize_row_i8(
            cortex,
            self.scratch.fused_act_f32,
            self.scratch.fused_act_i8,
            self.scratch.fused_act_scale,
            i_dim as u32,
            n_pairs as u32,
            i_dim as u32,
            self.scratch.fused_act_i8_stride as u32,
            target_layer,
        )?;

        // 3. Stage 5-ptr/pair table + 8B/pair metadata for 2D fused VQ165 down + Q24.40 atomic add.
        self.ptr_stage_scratch.clear();
        self.meta_stage_scratch.clear();
        for (p, &(m, cbuf, coff, hdr, weight)) in pairs.iter().enumerate() {
            self.ptr_stage_scratch
                .push((cbuf, coff + hdr.down_packed_offset as usize, down_w_bytes));
            self.ptr_stage_scratch
                .push((cbuf, coff + hdr.down_codebook_offset as usize, 64));
            self.ptr_stage_scratch
                .push((cbuf, coff + hdr.down_scales_offset as usize, h_s_bytes));
            self.ptr_stage_scratch.push((
                self.scratch_buf,
                self.scratch.fused_act_i8 + p * self.scratch.fused_act_i8_stride,
                i_dim,
            ));
            self.ptr_stage_scratch
                .push((self.scratch_buf, self.scratch.fused_act_scale + p * 4, 4));
            self.meta_stage_scratch
                .extend_from_slice(&weight.to_bits().to_le_bytes());
            self.meta_stage_scratch
                .extend_from_slice(&(m as u32).to_le_bytes());
        }
        cortex.stage_typed_ptr_table_async(
            self.scratch_buf,
            self.scratch.vq_down_ptr_table,
            &self.ptr_stage_scratch,
            0,
        )?;
        cortex.upload_device_buffer_async(
            self.scratch_buf,
            self.scratch.vq_down_meta,
            &self.meta_stage_scratch,
            0,
        )?;

        let down_spec = KernelLaunchSpec::single_layer_2d(
            BUILTIN_VQ165_2D_DOWN_Q24_40_ADD_MODULE_ID,
            (h_dim as u32).max(1).div_ceil(warps_per_block),
            n_pairs as u32,
            warps_per_block * 32,
            target_layer,
        );
        let down_args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.vq_down_ptr_table,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.vq_down_meta,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.q24_40_accum,
            },
            KernelArg::U32(h_dim as u32),
            KernelArg::U32(i_dim as u32),
            KernelArg::U32(n_pairs as u32),
            KernelArg::U32(m_width as u32),
            KernelArg::U32(h_dim as u32),
        ];
        cortex.launch_kernel_with_args(&down_spec, &down_args)
    }

    pub(super) fn flush_i8_2d_q24_40_batch(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        pairs: &[(usize, DeviceBufferId, ExpertTensors, f32)],
        m_width: usize,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let n_pairs = pairs.len();
        if n_pairs == 0 {
            return Ok(());
        }
        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        let gu_w_bytes = i_dim * h_dim;
        let down_w_bytes = h_dim * i_dim;
        let i_s_bytes = i_dim * 4;
        let h_s_bytes = h_dim * 4;

        // 1. Stage 6-ptr/pair table for 2D fused I8 gate+up+SwiGLU.
        self.ptr_stage_scratch.clear();
        for &(m, wbuf, exp, _) in pairs {
            self.ptr_stage_scratch
                .push((wbuf, exp.gate.data_offset, gu_w_bytes));
            self.ptr_stage_scratch
                .push((wbuf, exp.gate.scale_offset, i_s_bytes));
            self.ptr_stage_scratch
                .push((wbuf, exp.up.data_offset, gu_w_bytes));
            self.ptr_stage_scratch
                .push((wbuf, exp.up.scale_offset, i_s_bytes));
            self.ptr_stage_scratch.push((
                self.scratch_buf,
                self.scratch.post_norm_i8 + m * self.scratch.post_norm_i8_stride,
                h_dim,
            ));
            self.ptr_stage_scratch
                .push((self.scratch_buf, self.scratch.post_norm_scale + m * 4, 4));
        }
        cortex.stage_typed_ptr_table_async(
            self.scratch_buf,
            self.scratch.i8_gate_up_ptr_table,
            &self.ptr_stage_scratch,
            0,
        )?;

        let warps_per_block = 8u32;
        let gu_spec = KernelLaunchSpec::single_layer_2d(
            BUILTIN_I8_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
            (i_dim as u32).max(1).div_ceil(warps_per_block),
            n_pairs as u32,
            warps_per_block * 32,
            target_layer,
        );
        let gu_args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.i8_gate_up_ptr_table,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.fused_act_f32,
            },
            KernelArg::U32(i_dim as u32),
            KernelArg::U32(h_dim as u32),
            KernelArg::U32(n_pairs as u32),
            KernelArg::U32(i_dim as u32),
        ];
        cortex.launch_kernel_with_args(&gu_spec, &gu_args)?;

        // 2. Quantize all `n_pairs` intermediate `[i_dim]` SwiGLU rows in 1 launch.
        self.launch_batch_quantize_row_i8(
            cortex,
            self.scratch.fused_act_f32,
            self.scratch.fused_act_i8,
            self.scratch.fused_act_scale,
            i_dim as u32,
            n_pairs as u32,
            i_dim as u32,
            self.scratch.fused_act_i8_stride as u32,
            target_layer,
        )?;

        // 3. Stage 4-ptr/pair table + 8B/pair metadata for 2D fused I8 down + Q24.40 atomic add.
        self.ptr_stage_scratch.clear();
        self.meta_stage_scratch.clear();
        for (p, &(m, wbuf, exp, weight)) in pairs.iter().enumerate() {
            self.ptr_stage_scratch
                .push((wbuf, exp.down.data_offset, down_w_bytes));
            self.ptr_stage_scratch
                .push((wbuf, exp.down.scale_offset, h_s_bytes));
            self.ptr_stage_scratch.push((
                self.scratch_buf,
                self.scratch.fused_act_i8 + p * self.scratch.fused_act_i8_stride,
                i_dim,
            ));
            self.ptr_stage_scratch
                .push((self.scratch_buf, self.scratch.fused_act_scale + p * 4, 4));
            self.meta_stage_scratch
                .extend_from_slice(&weight.to_bits().to_le_bytes());
            self.meta_stage_scratch
                .extend_from_slice(&(m as u32).to_le_bytes());
        }
        cortex.stage_typed_ptr_table_async(
            self.scratch_buf,
            self.scratch.i8_down_ptr_table,
            &self.ptr_stage_scratch,
            0,
        )?;
        cortex.upload_device_buffer_async(
            self.scratch_buf,
            self.scratch.i8_down_meta,
            &self.meta_stage_scratch,
            0,
        )?;

        let down_spec = KernelLaunchSpec::single_layer_2d(
            BUILTIN_I8_2D_DOWN_Q24_40_ADD_MODULE_ID,
            (h_dim as u32).max(1).div_ceil(warps_per_block),
            n_pairs as u32,
            warps_per_block * 32,
            target_layer,
        );
        let down_args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.i8_down_ptr_table,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.i8_down_meta,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.q24_40_accum,
            },
            KernelArg::U32(h_dim as u32),
            KernelArg::U32(i_dim as u32),
            KernelArg::U32(n_pairs as u32),
            KernelArg::U32(m_width as u32),
            KernelArg::U32(h_dim as u32),
        ];
        cortex.launch_kernel_with_args(&down_spec, &down_args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_single_expert_fallback_to_hidden(
        &self,
        cortex: &mut dyn HotCortexPort,
        expert: ExpertTensors,
        token_m: usize,
        weight: f32,
        scalar_gate_off: Option<usize>,
        h_dim: usize,
        i_dim: usize,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let pn_f32_off = self.scratch.post_norm_batch + token_m * h_dim * 4;
        let pn_i8_off = self.scratch.post_norm_i8 + token_m * self.scratch.post_norm_i8_stride;
        let pn_scale_off = self.scratch.post_norm_scale + token_m * 4;
        let hidden_off = self.scratch.hidden + token_m * h_dim * 4;

        let pn_q8_1 = if self.post_norm_q8_1_ready {
            Some((
                self.scratch.q8_1_post_norm + token_m * self.scratch.q8_1_post_norm_stride,
                self.scratch.q8_1_post_norm_stride,
            ))
        } else if expert.gate.q4_quant_kind().is_some() || expert.up.q4_quant_kind().is_some() {
            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                pn_f32_off,
                self.scratch_buf,
                self.scratch.q8_1_quant,
                h_dim,
                1,
                h_dim,
                self.scratch.q8_1_quant_stride,
                target_layer,
            )?;
            Some((self.scratch.q8_1_quant, self.scratch.q8_1_quant_stride))
        } else {
            None
        };

        self.launch_linear_dscale_to_buf_with_q8_1(
            cortex,
            expert.gate,
            pn_f32_off,
            pn_i8_off,
            pn_scale_off,
            pn_q8_1,
            self.scratch_buf,
            self.scratch.gate,
            target_layer,
        )?;
        self.launch_linear_dscale_to_buf_with_q8_1(
            cortex,
            expert.up,
            pn_f32_off,
            pn_i8_off,
            pn_scale_off,
            pn_q8_1,
            self.scratch_buf,
            self.scratch.up,
            target_layer,
        )?;
        self.launch_swiglu(
            cortex,
            self.scratch.gate,
            self.scratch.up,
            self.scratch.act,
            i_dim as u32,
            target_layer,
        )?;
        if expert.down.dtype == HotTensorDtypeV3::I8RowScale {
            self.launch_quantize_row_i8(
                cortex,
                self.scratch.act,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                i_dim as u32,
                target_layer,
            )?;
        }
        self.launch_linear_dscale_to_buf(
            cortex,
            expert.down,
            self.scratch.act,
            self.scratch.quant_i8,
            self.scratch.quant_scale,
            self.scratch_buf,
            self.scratch.ffn_out,
            target_layer,
        )?;
        if let Some(sg_off) = scalar_gate_off {
            self.launch_residual_sigmoid_scale_add(
                cortex,
                hidden_off,
                self.scratch.ffn_out,
                sg_off,
                h_dim as u32,
                target_layer,
            )
        } else {
            self.launch_residual_scale_add(
                cortex,
                hidden_off,
                self.scratch.ffn_out,
                h_dim as u32,
                weight,
                target_layer,
            )
        }
    }
}
