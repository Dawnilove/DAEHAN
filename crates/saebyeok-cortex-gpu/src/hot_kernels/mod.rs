// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Built-in PTX 7.0 (`sm_80+`) Qwen3.6 / Qwen4 hot-path runtime kernels (`RMSNorm` multi-head,
//! Partial `RoPE`, `GatedDeltaNet` causal `Conv1D + SiLU`, `2:1` Grouped-Value `GatedDeltaNet` +
//! `RMSNormGated`, gated `GQA`, `SwiGLU`, `ResidualScaleAdd`, `FP32 GEMV`) and streaming
//! `DHHOT002` [`HotGpuModelRuntime`] with Host-Tail `BF16` `TokenEmbed` isolation and CRC32C-sealed
//! [`PrefixStateSnapshot`] (`100%` safe Rust, `0` `unsafe`, `0 B` steady-state per-token allocation).

pub mod fused_epilogue;
pub mod gpu_sampler;
mod ptx_src;
mod ptx_v36_ext;
pub mod q4_superblock_dp4a;
pub mod rht_kv;
mod runtime;
mod runtime_mtp_batch;
mod runtime_q4_kv_lora;
mod vq_cache;

#[cfg(test)]
mod tests;

use saebyeok_contract::{crc32c_update, KvQuantMode};

use crate::composable_kernels::{
    DEFAULT_HC4_COUNT, DEFAULT_HC4_LOWRANK, DEFAULT_QSA_COMPRESS_RATIO, DEFAULT_QSA_INDEXER_BUDGET,
};

pub use fused_epilogue::{
    fused_residual_rmsnorm_q8_1_reference_f32, fused_swiglu_q8_1_reference_f32,
    launch_fused_residual_rmsnorm_q8_1_f32, launch_fused_swiglu_q8_1_f32,
    BUILTIN_FUSED_RESIDUAL_RMSNORM_Q8_1_F32_MODULE_ID, BUILTIN_FUSED_SWIGLU_Q8_1_F32_MODULE_ID,
    FUSED_RESIDUAL_RMSNORM_Q8_1_F32_ENTRY_SYMBOL, FUSED_RESIDUAL_RMSNORM_Q8_1_F32_PTX,
    FUSED_SWIGLU_Q8_1_F32_ENTRY_SYMBOL, FUSED_SWIGLU_Q8_1_F32_PTX,
};
pub use gpu_sampler::{
    apply_token_penalties_f32, gpu_sample_token_reference_f32, unreleased_sampler_drop_count,
    xorshift64star_step, xorshift64star_uniform_f32, GpuParallelSampler, GpuSamplerParams,
    BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID, GPU_SAMPLER_GREEDY_TEMP_THRESHOLD,
    GPU_SAMPLER_TOP_P_BISECT_ITERS, GPU_SAMPLE_TOKEN_F32_ENTRY_SYMBOL, GPU_SAMPLE_TOKEN_F32_PTX,
};
pub(crate) use ptx_src::BUILTIN_HOT_GEMM_F32_M4_MODULE_ID;
pub use ptx_src::{
    build_gated_deltanet_step_sigmoid_ptx, load_builtin_hot_kernels,
    BATCH_QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL, BATCH_QUANTIZE_ROW_I8_F32_PTX,
    BUILTIN_BATCH_QUANTIZE_ROW_I8_F32_MODULE_ID, BUILTIN_COPY_F32_MODULE_ID,
    BUILTIN_DELTANET_CHUNK_M4_F32_MODULE_ID, BUILTIN_DELTANET_CONV1D_SILU_F32_MODULE_ID,
    BUILTIN_DELTANET_RMSNORM_GATED_BATCH_F32_MODULE_ID, BUILTIN_DELTANET_STEP_F32_MODULE_ID,
    BUILTIN_DELTANET_STEP_SIGMOID_F32_MODULE_ID, BUILTIN_DP4A_GEMM_M4_DSCALE_MODULE_ID,
    BUILTIN_DP4A_GEMV_DSCALE_MODULE_ID, BUILTIN_DP4A_SHORTLIST_GEMM_M4_DSCALE_MODULE_ID,
    BUILTIN_F32_TO_F16_PACK_MODULE_ID, BUILTIN_GEMV_F32_MODULE_ID,
    BUILTIN_GQA_ATTN_STEP_F16_KV_F32_MODULE_ID, BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID,
    BUILTIN_HOT_PTX_MODULES, BUILTIN_I8_2D_DOWN_Q24_40_ADD_MODULE_ID,
    BUILTIN_I8_2D_GATE_UP_SWIGLU_F32_MODULE_ID, BUILTIN_LM_HEAD_LORA_A_BATCH_F32_MODULE_ID,
    BUILTIN_LM_HEAD_LORA_B_ADD_BATCH_F32_MODULE_ID, BUILTIN_LOGITS_ARGMAX_STATS_F32_MODULE_ID,
    BUILTIN_MOE_ROUTER_TOPK_F32_MODULE_ID, BUILTIN_Q24_40_COMMIT_HIDDEN_F32_MODULE_ID,
    BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID, BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID,
    BUILTIN_RESIDUAL_SIGMOID_SCALE_ADD_F32_MODULE_ID, BUILTIN_RMSNORM_F32_MODULE_ID,
    BUILTIN_RMSNORM_ZERO_CENTERED_F32_MODULE_ID, BUILTIN_ROPE_INPLACE_F32_MODULE_ID,
    BUILTIN_SWIGLU_F32_MODULE_ID, BUILTIN_VQ165_2D_DOWN_Q24_40_ADD_MODULE_ID,
    BUILTIN_VQ165_2D_GATE_UP_SWIGLU_F32_MODULE_ID, BUILTIN_VQ165_GEMV_DSCALE_MODULE_ID,
    COPY_F32_ENTRY_SYMBOL, COPY_F32_PTX, DELTANET_CHUNK_M4_F32_ENTRY_SYMBOL,
    DELTANET_CONV1D_SILU_F32_ENTRY_SYMBOL, DELTANET_CONV1D_SILU_F32_PTX,
    DELTANET_RMSNORM_GATED_BATCH_F32_ENTRY_SYMBOL, DELTANET_RMSNORM_GATED_BATCH_F32_PTX,
    DELTANET_STEP_F32_ENTRY_SYMBOL, DELTANET_STEP_SIGMOID_F32_ENTRY_SYMBOL,
    DP4A_GEMM_M4_DSCALE_ENTRY_SYMBOL, DP4A_GEMM_M4_DSCALE_PTX, DP4A_GEMV_DSCALE_ENTRY_SYMBOL,
    DP4A_GEMV_DSCALE_PTX, DP4A_SHORTLIST_GEMM_M4_DSCALE_ENTRY_SYMBOL,
    DP4A_SHORTLIST_GEMM_M4_DSCALE_PTX, F32_TO_F16_PACK_ENTRY_SYMBOL, F32_TO_F16_PACK_PTX,
    GATED_DELTANET_CHUNK_M4_F32_PTX, GATED_DELTANET_STEP_F32_PTX, GEMV_F32_ENTRY_SYMBOL,
    GEMV_F32_PTX, GQA_ATTN_STEP_F16_KV_F32_ENTRY_SYMBOL, GQA_ATTN_STEP_F16_KV_F32_PTX,
    GQA_ATTN_STEP_F32_ENTRY_SYMBOL, GQA_ATTN_STEP_F32_PTX, I8_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL,
    I8_2D_DOWN_Q24_40_ADD_PTX, I8_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL,
    I8_2D_GATE_UP_SWIGLU_F32_PTX, LM_HEAD_LORA_A_BATCH_F32_ENTRY_SYMBOL,
    LM_HEAD_LORA_A_BATCH_F32_PTX, LM_HEAD_LORA_B_ADD_BATCH_F32_ENTRY_SYMBOL,
    LM_HEAD_LORA_B_ADD_BATCH_F32_PTX, LOGITS_ARGMAX_STATS_F32_ENTRY_SYMBOL,
    LOGITS_ARGMAX_STATS_F32_PTX, MOE_ROUTER_TOPK_F32_ENTRY_SYMBOL, MOE_ROUTER_TOPK_F32_PTX,
    Q24_40_COMMIT_HIDDEN_F32_ENTRY_SYMBOL, Q24_40_COMMIT_HIDDEN_F32_PTX,
    QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL, QUANTIZE_ROW_I8_F32_PTX, RESIDUAL_SCALE_ADD_F32_ENTRY_SYMBOL,
    RESIDUAL_SCALE_ADD_F32_PTX, RESIDUAL_SIGMOID_SCALE_ADD_F32_ENTRY_SYMBOL,
    RESIDUAL_SIGMOID_SCALE_ADD_F32_PTX, RMSNORM_F32_ENTRY_SYMBOL, RMSNORM_F32_PTX,
    RMSNORM_ZERO_CENTERED_F32_ENTRY_SYMBOL, RMSNORM_ZERO_CENTERED_F32_PTX,
    ROPE_INPLACE_F32_ENTRY_SYMBOL, ROPE_INPLACE_F32_PTX, SWIGLU_F32_ENTRY_SYMBOL, SWIGLU_F32_PTX,
    VQ165_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL, VQ165_2D_DOWN_Q24_40_ADD_PTX,
    VQ165_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL, VQ165_2D_GATE_UP_SWIGLU_F32_PTX,
    VQ165_GEMV_DSCALE_ENTRY_SYMBOL, VQ165_GEMV_DSCALE_PTX,
};
pub use q4_superblock_dp4a::{
    BUILTIN_IQ4_XS_GEMV_Q24_40_F32_MODULE_ID, BUILTIN_Q4_2D_DOWN_Q24_40_ADD_MODULE_ID,
    BUILTIN_Q4_2D_GATE_UP_SWIGLU_F32_MODULE_ID, BUILTIN_Q4_K_GEMV_Q24_40_F32_MODULE_ID,
    BUILTIN_Q4_SHORTLIST_GEMM_Q24_40_F32_MODULE_ID, BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID,
    IQ4_XS_GEMV_Q24_40_F32_ENTRY_SYMBOL, IQ4_XS_GEMV_Q24_40_F32_PTX,
    Q4_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL, Q4_2D_DOWN_Q24_40_ADD_PTX,
    Q4_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL, Q4_2D_GATE_UP_SWIGLU_F32_PTX,
    Q4_K_GEMV_Q24_40_F32_ENTRY_SYMBOL, Q4_K_GEMV_Q24_40_F32_PTX,
    Q4_SHORTLIST_GEMM_Q24_40_F32_ENTRY_SYMBOL, Q4_SHORTLIST_GEMM_Q24_40_F32_PTX, Q8_1_BLOCK_BYTES,
    QUANTIZE_Q8_1_F32_ENTRY_SYMBOL, QUANTIZE_Q8_1_F32_PTX,
};
pub use rht_kv::{
    f32_kv_token_bytes, gqa_attn_step_rht_i8_kv_reference_f32, is_supported_rht_head_dim,
    kv_mode_byte_savings_fraction, launch_rht_kv_write_planar_i8_f32, launch_rht_transform_f32,
    planar_rht_kv_token_bytes, rht_kv_write_head_planar_i8_f32, rht_transform_head_f32,
    BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID, BUILTIN_RHT_KV_WRITE_PLANAR_I8_F32_MODULE_ID,
    BUILTIN_RHT_TRANSFORM_F32_MODULE_ID, GQA_ATTN_STEP_RHT_I8_KV_F32_ENTRY_SYMBOL,
    GQA_ATTN_STEP_RHT_I8_KV_F32_PTX, RHT_FALLBACK_SCALE_SENTINEL,
    RHT_KV_WRITE_PLANAR_I8_F32_ENTRY_SYMBOL, RHT_KV_WRITE_PLANAR_I8_F32_PTX,
    RHT_RUNTIME_FALLBACK_SLOTS, RHT_TRANSFORM_F32_ENTRY_SYMBOL, RHT_TRANSFORM_F32_PTX,
};
pub use runtime::{unreleased_hot_runtime_drop_count, HotGpuModelRuntime};
pub use vq_cache::plan_q4_elastic_cache_chunks;

/// Composable per-layer attention operator supported by the GPU hot cortex.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuAttentionOp {
    /// Standard Grouped-Query Attention (with optional output sigmoid gate).
    Gqa,
    /// Recurrent Gated DeltaNet linear attention (`3:1` Qwen3.6 / Qwen4 hybrid layers).
    GatedDeltaNet,
    /// Qwen Sparse Attention (block-compressed Top-`budget` indexer + bounded GQA up to `1M` ctx).
    Qsa,
}

/// Composable per-layer residual topology supported by the GPU hot cortex.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuResidualOp {
    /// Standard single-stream residual (`h = h + sublayer(rmsnorm(h))`).
    Standard,
    /// 4-stream Hyper-Connections (`C=4, R=256, H=2048 -> 8192`) fused on GPU PTX (`0` CPU round-trip).
    HyperConnection4,
}

/// Composable per-layer Feed-Forward Network operator supported by the GPU hot cortex.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuFfnOp {
    /// Top-K Sparse Mixture-of-Experts (`SwiGLU` experts + optional shared expert).
    SparseMoe,
    /// Dense `SwiGLU` FFN (`silu(gate) * up -> down`) for Llama, Qwen2.5/3, Mistral.
    DenseSwiGlu,
    /// Dense `GeGLU` FFN (`gelu_tanh(gate) * up -> down`) for Gemma 2/3/4.
    DenseGeGlu,
}

/// Composable per-layer GPU block dispatch configuration (`0` overhead on default `Qwen3.6` fast path).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpuLayerBlockConfig {
    pub attention: GpuAttentionOp,
    pub residual: GpuResidualOp,
    pub ffn: GpuFfnOp,
    /// When `true`, `RMSNorm` scales by `(1.0 + weight)` (`Qwen4` / `Gemma` zero-centered law);
    /// when `false`, scales by `weight` directly (`Qwen3.6` / `Llama` standard law).
    pub zero_centered_rms_norm: bool,
    /// `HC4` stream count (`4` for `HyperConnection4`, `1` for `Standard`).
    pub hc_count: u16,
    /// `HC4` low-rank bottleneck dimension (`256` for `Qwen4`, `0` for `Standard`).
    pub hc_lowrank: u16,
    /// `QSA` indexer active KV token budget (`2048` for `Qwen4`, `0` when `attention != Qsa`).
    pub qsa_indexer_budget: u32,
    /// `QSA` indexer block compression ratio (`4` for `Qwen4`, `1` when `attention != Qsa`).
    pub qsa_compress_ratio: u16,
}

impl Default for GpuLayerBlockConfig {
    fn default() -> Self {
        Self::qwen36_layer(0, 4)
    }
}

impl GpuLayerBlockConfig {
    /// Default `Qwen3.6-35B-A3B` fast-path layer config (`3:1 GatedDeltaNet + GQA`, `Standard`, `SparseMoe`).
    #[inline]
    #[must_use]
    pub const fn qwen36_layer(layer_idx: usize, deltanet_stride: usize) -> Self {
        let is_gqa = deltanet_stride > 0 && ((layer_idx + 1) % deltanet_stride == 0);
        Self {
            attention: if is_gqa {
                GpuAttentionOp::Gqa
            } else {
                GpuAttentionOp::GatedDeltaNet
            },
            residual: GpuResidualOp::Standard,
            ffn: GpuFfnOp::SparseMoe,
            zero_centered_rms_norm: false,
            hc_count: 1,
            hc_lowrank: 0,
            qsa_indexer_budget: 0,
            qsa_compress_ratio: 1,
        }
    }

    /// `Qwen4-35B-A3B` trunk layer config (`3:1 GatedDeltaNet + QSA`, `HC4`, `SparseMoe`, `(1+w)` RMSNorm).
    #[inline]
    #[must_use]
    pub const fn qwen4_layer(layer_idx: usize, deltanet_stride: usize) -> Self {
        let is_qsa = deltanet_stride > 0 && ((layer_idx + 1) % deltanet_stride == 0);
        Self {
            attention: if is_qsa {
                GpuAttentionOp::Qsa
            } else {
                GpuAttentionOp::GatedDeltaNet
            },
            residual: GpuResidualOp::HyperConnection4,
            ffn: GpuFfnOp::SparseMoe,
            zero_centered_rms_norm: true,
            hc_count: DEFAULT_HC4_COUNT as u16,
            hc_lowrank: DEFAULT_HC4_LOWRANK as u16,
            qsa_indexer_budget: if is_qsa {
                DEFAULT_QSA_INDEXER_BUDGET
            } else {
                0
            },
            qsa_compress_ratio: if is_qsa {
                DEFAULT_QSA_COMPRESS_RATIO as u16
            } else {
                1
            },
        }
    }

    /// `Qwen4-35B-A3B` `1L MTP` draft decoder layer config (`QSA` + `HC4` + `256E SparseMoe`).
    #[inline]
    #[must_use]
    pub const fn qwen4_mtp_layer() -> Self {
        Self::qwen4_layer(3, 4)
    }

    /// Universal dense GQA + `SwiGLU` layer config (`Llama`, `Qwen2.5/3`, `Mistral`).
    #[inline]
    #[must_use]
    pub const fn dense_gqa_swiglu() -> Self {
        Self {
            attention: GpuAttentionOp::Gqa,
            residual: GpuResidualOp::Standard,
            ffn: GpuFfnOp::DenseSwiGlu,
            zero_centered_rms_norm: false,
            hc_count: 1,
            hc_lowrank: 0,
            qsa_indexer_budget: 0,
            qsa_compress_ratio: 1,
        }
    }

    /// Universal dense GQA + `GeGLU` layer config (`Gemma 2/3/4` with `(1+w)` `GemmaRMSNorm`).
    #[inline]
    #[must_use]
    pub const fn dense_gqa_geglu_gemma() -> Self {
        Self {
            attention: GpuAttentionOp::Gqa,
            residual: GpuResidualOp::Standard,
            ffn: GpuFfnOp::DenseGeGlu,
            zero_centered_rms_norm: true,
            hc_count: 1,
            hc_lowrank: 0,
            qsa_indexer_budget: 0,
            qsa_compress_ratio: 1,
        }
    }

    /// Returns `true` when this layer matches the default zero-overhead `Qwen3.6` fast path.
    #[inline]
    #[must_use]
    pub const fn is_qwen36_fast_path(&self) -> bool {
        matches!(
            self.attention,
            GpuAttentionOp::Gqa | GpuAttentionOp::GatedDeltaNet
        ) && matches!(self.residual, GpuResidualOp::Standard)
            && matches!(self.ffn, GpuFfnOp::SparseMoe)
            && !self.zero_centered_rms_norm
    }
}

/// Companion `1L MTP` prefix state attached to a trunk [`PrefixStateSnapshot`] via
/// [`PrefixStateSnapshot::with_mtp_companion`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpPrefixCompanion {
    /// Synchronized `1L MTP` causal position (`0` when `trunk.seq_len == 1`; `trunk.seq_len - 1`
    /// for Scheme-A `1L MTP` prefill where `mtp_gpu` trails trunk by 1 lookahead token).
    pub mtp_seq_pos: usize,
    /// Snapshot of `mtp_gpu` covering `[0..mtp_seq_pos]` (`None` when `mtp_seq_pos == 0`;
    /// `Some(snap)` with `snap.seq_len == mtp_seq_pos` when `mtp_seq_pos >= 1`).
    pub mtp_snapshot: Option<Box<PrefixStateSnapshot>>,
}

/// CRC32C-sealed host snapshot of all causal GPU recurrent & KV state at token position `seq_len`
/// (`docs/INVARIANTS.md` Clause 14; bit-exact `0.0` float drift parity vs full-sequence prefill).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixStateSnapshot {
    /// Fingerprint of `HotWeightsHeader` (`crc32c(&header.to_le_bytes())`) preventing cross-model restore.
    pub model_fingerprint_crc32c: u32,
    /// Exact committed prefix token IDs `[0..seq_len]` (MUST be non-empty, `1 <= seq_len <= max_seq_len`).
    pub token_ids: Vec<u32>,
    /// Committed causal token count (`seq_len == token_ids.len()`, `1..=max_seq_len`).
    pub seq_len: usize,
    /// Active KV cache storage mode (`RhtInt8` planar `int8 + f32 scale` or `F32` unquantized).
    pub kv_quant_mode: KvQuantMode,
    /// Per-GQA/QSA-layer `(layer_idx, k_prefix_bytes, v_prefix_bytes)` covering `[0..seq_len]`
    /// (`F32` bytes when `kv_quant_mode == F32`, or planar `int8` codes when `RhtInt8`).
    pub gqa_kv_layers: Vec<(u16, Vec<u8>, Vec<u8>)>,
    /// Per-GQA/QSA-layer `(layer_idx, k_scales_bytes, v_scales_bytes)` covering `[0..seq_len]`
    /// (`f32[seq_len * num_kv_heads]` in `RhtInt8` mode; empty in `F32` mode).
    pub gqa_kv_scales: Vec<(u16, Vec<u8>, Vec<u8>)>,
    /// Per-GQA/QSA-layer `(layer_idx, k_fallback_bytes, v_fallback_bytes)` (`RhtInt8` atomic `F32`
    /// fallback slots; empty in `F32` mode).
    pub gqa_kv_fallback: Vec<(u16, Vec<u8>, Vec<u8>)>,
    /// Per-DeltaNet-layer `(layer_idx, conv1d_state_bytes, recurrent_state_bytes)` read from active slot.
    pub deltanet_layers: Vec<(u16, Vec<u8>, Vec<u8>)>,
    /// Optional `Qwen4` `PLE` dilated Conv1D state (`9 * hc_flat * 4` aligned bytes; empty when `has_ple == false`).
    pub ple_conv_state: Vec<u8>,
    /// Optional `Qwen4` `QSA` compressed K-block indexer cache (`[0..seq_len / compress_ratio]`).
    pub qsa_k_blocks: Vec<u8>,
    /// Final-layer hidden/post-norm or `Qwen4` `HC4` 4-stream `hc_streams` `f32` LE bytes at `seq_len - 1`
    /// (`len` in `{0, hidden_dim * 4, hc_count * hidden_dim * 4}`, supporting `4 * H = 8192` floats = `32 KiB`).
    pub last_hidden_bytes: Vec<u8>,
    /// Synchronized `1L MTP` sequence position (`0` when unattached or `seq_len == 1`) and optional companion.
    pub mtp_seq_pos: usize,
    pub mtp_companion: Option<MtpPrefixCompanion>,
    /// Fail-closed CRC32C chained over `model_fingerprint_crc32c`, `seq_len`, `token_ids`, all state byte
    /// buffers (`gqa_kv_layers`, `deltanet_layers`, `ple_conv_state`, `qsa_k_blocks`, `last_hidden_bytes`),
    /// `mtp_seq_pos`, and `mtp_companion` (`mtp.mtp_seq_pos` + inner `mtp_snapshot.snapshot_crc32c`).
    pub snapshot_crc32c: u32,
}

impl PrefixStateSnapshot {
    /// Deterministically compute the chained CRC32C seal over all trunk fields and `mtp_companion`.
    #[must_use]
    pub fn compute_crc32c(&self) -> u32 {
        let mut crc = crc32c_update(0, b"DHPFX001");
        crc = crc32c_update(crc, &self.model_fingerprint_crc32c.to_le_bytes());
        crc = crc32c_update(crc, &(self.seq_len as u64).to_le_bytes());
        crc = crc32c_update(crc, &(self.token_ids.len() as u64).to_le_bytes());
        for &tok in &self.token_ids {
            crc = crc32c_update(crc, &tok.to_le_bytes());
        }
        crc = crc32c_update(crc, &[self.kv_quant_mode as u8]);
        crc = crc32c_update(crc, &(self.gqa_kv_layers.len() as u64).to_le_bytes());
        for (layer_idx, k_bytes, v_bytes) in &self.gqa_kv_layers {
            crc = crc32c_update(crc, &layer_idx.to_le_bytes());
            crc = crc32c_update(crc, &(k_bytes.len() as u64).to_le_bytes());
            crc = crc32c_update(crc, k_bytes);
            crc = crc32c_update(crc, &(v_bytes.len() as u64).to_le_bytes());
            crc = crc32c_update(crc, v_bytes);
        }
        crc = crc32c_update(crc, &(self.gqa_kv_scales.len() as u64).to_le_bytes());
        for (layer_idx, ks_bytes, vs_bytes) in &self.gqa_kv_scales {
            crc = crc32c_update(crc, &layer_idx.to_le_bytes());
            crc = crc32c_update(crc, &(ks_bytes.len() as u64).to_le_bytes());
            crc = crc32c_update(crc, ks_bytes);
            crc = crc32c_update(crc, &(vs_bytes.len() as u64).to_le_bytes());
            crc = crc32c_update(crc, vs_bytes);
        }
        crc = crc32c_update(crc, &(self.gqa_kv_fallback.len() as u64).to_le_bytes());
        for (layer_idx, kf_bytes, vf_bytes) in &self.gqa_kv_fallback {
            crc = crc32c_update(crc, &layer_idx.to_le_bytes());
            crc = crc32c_update(crc, &(kf_bytes.len() as u64).to_le_bytes());
            crc = crc32c_update(crc, kf_bytes);
            crc = crc32c_update(crc, &(vf_bytes.len() as u64).to_le_bytes());
            crc = crc32c_update(crc, vf_bytes);
        }
        crc = crc32c_update(crc, &(self.deltanet_layers.len() as u64).to_le_bytes());
        for (layer_idx, conv_bytes, state_bytes) in &self.deltanet_layers {
            crc = crc32c_update(crc, &layer_idx.to_le_bytes());
            crc = crc32c_update(crc, &(conv_bytes.len() as u64).to_le_bytes());
            crc = crc32c_update(crc, conv_bytes);
            crc = crc32c_update(crc, &(state_bytes.len() as u64).to_le_bytes());
            crc = crc32c_update(crc, state_bytes);
        }
        crc = crc32c_update(crc, &(self.ple_conv_state.len() as u64).to_le_bytes());
        crc = crc32c_update(crc, &self.ple_conv_state);
        crc = crc32c_update(crc, &(self.qsa_k_blocks.len() as u64).to_le_bytes());
        crc = crc32c_update(crc, &self.qsa_k_blocks);
        crc = crc32c_update(crc, &(self.last_hidden_bytes.len() as u64).to_le_bytes());
        crc = crc32c_update(crc, &self.last_hidden_bytes);
        crc = crc32c_update(crc, &(self.mtp_seq_pos as u64).to_le_bytes());
        match &self.mtp_companion {
            None => {
                crc = crc32c_update(crc, &[0u8]);
            }
            Some(mtp) => {
                crc = crc32c_update(crc, &[1u8]);
                crc = crc32c_update(crc, &(mtp.mtp_seq_pos as u64).to_le_bytes());
                match &mtp.mtp_snapshot {
                    None => {
                        crc = crc32c_update(crc, &[0u8]);
                    }
                    Some(inner) => {
                        crc = crc32c_update(crc, &[1u8]);
                        crc = crc32c_update(crc, &inner.snapshot_crc32c.to_le_bytes());
                    }
                }
            }
        }
        crc
    }

    /// Verify `self.snapshot_crc32c == self.compute_crc32c()` AND recursively verify any attached
    /// `mtp_companion` (`mtp_seq_pos == 0` when `mtp_snapshot.is_none()`, else `snap.seq_len == mtp_seq_pos`
    /// and `snap.verify_crc32c()`).
    #[must_use]
    pub fn verify_crc32c(&self) -> bool {
        if self.snapshot_crc32c != self.compute_crc32c() {
            return false;
        }
        match &self.mtp_companion {
            None => self.mtp_seq_pos == 0,
            Some(mtp) => {
                if self.mtp_seq_pos != mtp.mtp_seq_pos {
                    return false;
                }
                match &mtp.mtp_snapshot {
                    None => mtp.mtp_seq_pos == 0,
                    Some(snap) => {
                        mtp.mtp_seq_pos > 0
                            && snap.seq_len == mtp.mtp_seq_pos
                            && snap.token_ids.len() == snap.seq_len
                            && snap.verify_crc32c()
                    }
                }
            }
        }
    }

    /// Attach `mtp` companion state (`self.mtp_seq_pos = mtp.mtp_seq_pos`, `self.mtp_companion = Some(mtp)`),
    /// recompute `self.snapshot_crc32c = self.compute_crc32c()`, and return the resealed snapshot.
    #[must_use]
    pub fn with_mtp_companion(mut self, mtp: MtpPrefixCompanion) -> Self {
        self.mtp_seq_pos = mtp.mtp_seq_pos;
        self.mtp_companion = Some(mtp);
        self.snapshot_crc32c = self.compute_crc32c();
        self
    }
}

/// Default Rotary Position Embedding base frequency (`10_000.0`).
pub const DEFAULT_ROPE_THETA: f32 = 10_000.0;
/// Default `64 MiB` global elastic `VQFF` sub-arena chunk size (`28` global slots/chunk for `2,371,840 B` `VQFF`).
pub const DEFAULT_VQ_CACHE_CHUNK_BYTES: usize = 64 * 1024 * 1024;
/// Fractional bits for strictly associative `Q24.40` fixed-point MoE accumulation (`2^40`).
pub const GPU_Q24_40_FRAC_BITS: u32 = 40;
/// Per-term magnitude clamp in `f32` (`±2^19 = ±524,288.0`) preventing `i64` overflow across `<= 15` experts.
pub const GPU_Q24_40_TERM_MAX_F32: f32 = 524_288.0;
/// Per-term magnitude clamp in `Q24.40` `i64` (`±(1i64 << 59)`).
pub const GPU_Q24_40_TERM_MAX_I64: i64 = 1i64 << 59;
/// Maximum fused `(token_m, expert)` pairs handled in a single 2D launch (`64 * 8 * 8 = 4,096 B` async ring).
pub const MAX_FUSED_EXPERT_PAIRS: usize = 64;
/// Maximum streaming chunk size (`16 MiB`) used by [`HotGpuModelRuntime::load_from_file`] for
/// fail-closed CRC32C verification and GPU VRAM upload (`0` multi-GB `Vec<u8>` host buffers).
pub(super) const HOT_STREAM_CHUNK_BYTES: usize = 16 * 1024 * 1024;

/// Convert a single expert residual term `f32` into clamped `Q24.40` `i64` (`0` on `NaN`/`Inf`,
/// clamped to `±524,288.0` -> `±(1i64 << 59)`, round-to-nearest-even matching PTX `cvt.rni.s64.f64`).
#[inline]
#[must_use]
pub fn f32_to_q24_40_clamped(val: f32) -> i64 {
    if !val.is_finite() {
        return 0;
    }
    let clamped = val.clamp(-GPU_Q24_40_TERM_MAX_F32, GPU_Q24_40_TERM_MAX_F32);
    let scaled = f64::from(clamped) * ((1u64 << GPU_Q24_40_FRAC_BITS) as f64);
    (scaled.round_ties_even() as i64).clamp(-GPU_Q24_40_TERM_MAX_I64, GPU_Q24_40_TERM_MAX_I64)
}

/// Convert an accumulated `Q24.40` `i64` fixed-point sum back to `f32` (`f32(f64(acc) * 2^-40)`).
#[inline]
#[must_use]
pub fn q24_40_to_f32(acc: i64) -> f32 {
    ((acc as f64) * (1.0f64 / ((1u64 << GPU_Q24_40_FRAC_BITS) as f64))) as f32
}
