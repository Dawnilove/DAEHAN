// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Composable model architecture specification (`ModelArchSpec`, `AttentionKind`, `ResidualKind`,
//! `FfnKind`, `ChatTemplateKind`) split cleanly out of `hot_format.rs` (`#![forbid(unsafe_code)]`).

use super::HotFormatError;

/// Per-layer attention block architecture for composable native engines.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttentionKind {
    /// Dense grouped-query attention (GQA).
    Gqa = 1,
    /// Linear recurrent `GatedDeltaNet` attention.
    GatedDeltaNet = 2,
    /// Bounded `Qwen Sparse Attention` (`QSA` indexer + sparse GQA).
    Qsa = 3,
    /// Multi-head Latent Attention (`MLA` low-rank KV compression + decoupled RoPE, e.g., `DeepSeek2`).
    Mla = 4,
}

/// Residual stream topology for composable decoder blocks.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidualKind {
    /// Standard single-stream `H = H + Sublayer(Norm(H))`.
    Standard = 1,
    /// 4-stream `HyperConnection` (`hc_count = 4`, `hc_lowrank = 256`, `Qwen4`).
    HyperConnection4 = 2,
}

/// Feed-forward network topology for composable decoder blocks.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FfnKind {
    /// Dense SwiGLU (`silu(gate) * up -> down`).
    DenseSwiGlu = 1,
    /// Dense GeGLU (`gelu_tanh(gate) * up -> down`, e.g., Gemma).
    DenseGeGlu = 2,
    /// Sparse Mixture-of-Experts (`Top-K` routed + optional shared expert).
    SparseMoe = 3,
}

/// Prompt formatting convention for native and external chat backends.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChatTemplateKind {
    Qwen = 1,
    Llama3 = 2,
    Gemma = 3,
    ChatMl = 4,
    Raw = 5,
}

/// Declarative composable architecture specification covering `Qwen3.6-35B-A3B`,
/// `Qwen4-35B-A3B`, dense Llama3/Gemma backbones, `DeepSeek2` MLA, and future native models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelArchSpec {
    pub arch_name: String,
    pub num_layers: u16,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub vocab_size: u32,
    pub layer_attention: Vec<AttentionKind>,
    pub residual_kind: ResidualKind,
    pub hc_count: u16,
    pub hc_lowrank: u16,
    pub ffn_kind: FfnKind,
    pub experts_per_layer: u16,
    pub active_top_k: u16,
    pub has_ple: bool,
    pub ple_layer_indices: Vec<u16>,
    pub qsa_indexer_budget: u32,
    pub qsa_compress_ratio: u16,
    pub mtp_num_layers: u16,
    pub chat_template: ChatTemplateKind,
    /// `true` for zero-centered `(1 + weight)` Gemma/Qwen4 RMSNorm; `false` for unshifted `weight`.
    pub gemma_rms_norm_offset: bool,
    /// `true` for `sigmoid(z)` DeltaNet gated norm (`Qwen4`); `false` for `silu(z)` (`Qwen3.6`).
    pub deltanet_output_gate_sigmoid: bool,
}

impl ModelArchSpec {
    /// Canonical `Qwen/Qwen3.6-35B-A3B` (`40L x 256E`, `3:1` `GatedDeltaNet`/`Gqa`, standard residual).
    #[must_use]
    pub fn qwen36_35b_a3b() -> Self {
        let layer_attention = (0..40u16)
            .map(|l| {
                if l % 4 == 3 {
                    AttentionKind::Gqa
                } else {
                    AttentionKind::GatedDeltaNet
                }
            })
            .collect();
        Self {
            arch_name: "Qwen3.6-35B-A3B".to_string(),
            num_layers: 40,
            hidden_dim: 2048,
            intermediate_dim: 512,
            vocab_size: 248_320,
            layer_attention,
            residual_kind: ResidualKind::Standard,
            hc_count: 1,
            hc_lowrank: 0,
            ffn_kind: FfnKind::SparseMoe,
            experts_per_layer: 256,
            active_top_k: 8,
            has_ple: false,
            ple_layer_indices: Vec::new(),
            qsa_indexer_budget: 0,
            qsa_compress_ratio: 0,
            mtp_num_layers: 0,
            chat_template: ChatTemplateKind::Qwen,
            gemma_rms_norm_offset: false,
            deltanet_output_gate_sigmoid: false,
        }
    }

    /// Canonical `Qwen/Qwen4-35B-A3B` (`40L x 256E`, `3:1` `GatedDeltaNet`/`Qsa`, `HC4`,
    /// `layers.1.ple`, `QSA` `budget=2048`/`compress=4`, native `1L MTP`).
    #[must_use]
    pub fn qwen4_35b_a3b() -> Self {
        let layer_attention = (0..40u16)
            .map(|l| {
                if l % 4 == 3 {
                    AttentionKind::Qsa
                } else {
                    AttentionKind::GatedDeltaNet
                }
            })
            .collect();
        Self {
            arch_name: "Qwen4-35B-A3B".to_string(),
            num_layers: 40,
            hidden_dim: 2048,
            intermediate_dim: 512,
            vocab_size: 248_320,
            layer_attention,
            residual_kind: ResidualKind::HyperConnection4,
            hc_count: 4,
            hc_lowrank: 256,
            ffn_kind: FfnKind::SparseMoe,
            experts_per_layer: 256,
            active_top_k: 8,
            has_ple: true,
            ple_layer_indices: vec![1],
            qsa_indexer_budget: 2048,
            qsa_compress_ratio: 4,
            mtp_num_layers: 1,
            chat_template: ChatTemplateKind::Qwen,
            gemma_rms_norm_offset: true,
            deltanet_output_gate_sigmoid: true,
        }
    }

    /// Construct a composable dense SwiGLU (`Llama3`-style) architecture spec.
    #[must_use]
    pub fn dense_llama3_like(
        arch_name: impl Into<String>,
        num_layers: u16,
        hidden_dim: u32,
        intermediate_dim: u32,
        vocab_size: u32,
    ) -> Self {
        Self {
            arch_name: arch_name.into(),
            num_layers,
            hidden_dim,
            intermediate_dim,
            vocab_size,
            layer_attention: vec![AttentionKind::Gqa; usize::from(num_layers)],
            residual_kind: ResidualKind::Standard,
            hc_count: 1,
            hc_lowrank: 0,
            ffn_kind: FfnKind::DenseSwiGlu,
            experts_per_layer: 0,
            active_top_k: 0,
            has_ple: false,
            ple_layer_indices: Vec::new(),
            qsa_indexer_budget: 0,
            qsa_compress_ratio: 0,
            mtp_num_layers: 0,
            chat_template: ChatTemplateKind::Llama3,
            gemma_rms_norm_offset: false,
            deltanet_output_gate_sigmoid: false,
        }
    }

    /// Construct a composable dense GeGLU (`Gemma`-style) architecture spec.
    #[must_use]
    pub fn dense_gemma_like(
        arch_name: impl Into<String>,
        num_layers: u16,
        hidden_dim: u32,
        intermediate_dim: u32,
        vocab_size: u32,
    ) -> Self {
        Self {
            arch_name: arch_name.into(),
            num_layers,
            hidden_dim,
            intermediate_dim,
            vocab_size,
            layer_attention: vec![AttentionKind::Gqa; usize::from(num_layers)],
            residual_kind: ResidualKind::Standard,
            hc_count: 1,
            hc_lowrank: 0,
            ffn_kind: FfnKind::DenseGeGlu,
            experts_per_layer: 0,
            active_top_k: 0,
            has_ple: false,
            ple_layer_indices: Vec::new(),
            qsa_indexer_budget: 0,
            qsa_compress_ratio: 0,
            mtp_num_layers: 0,
            chat_template: ChatTemplateKind::Gemma,
            gemma_rms_norm_offset: true,
            deltanet_output_gate_sigmoid: false,
        }
    }

    /// Return the configured [`AttentionKind`] for 0-indexed `layer_idx`.
    #[must_use]
    pub fn attention_kind_for_layer(&self, layer_idx: u16) -> Option<AttentionKind> {
        self.layer_attention.get(usize::from(layer_idx)).copied()
    }

    /// Fail-closed structural validation of [`ModelArchSpec`].
    pub fn validate(&self) -> Result<(), HotFormatError> {
        if self.num_layers == 0
            || self.hidden_dim == 0
            || self.intermediate_dim == 0
            || self.vocab_size == 0
        {
            return Err(HotFormatError::InvalidTopology {
                reason: "ModelArchSpec core dimensions must be non-zero",
            });
        }
        if self.layer_attention.len() != usize::from(self.num_layers) {
            return Err(HotFormatError::InvalidTopology {
                reason: "layer_attention length must equal num_layers",
            });
        }
        match self.residual_kind {
            ResidualKind::Standard => {
                if self.hc_count != 1 {
                    return Err(HotFormatError::InvalidTopology {
                        reason: "Standard residual requires hc_count == 1",
                    });
                }
            }
            ResidualKind::HyperConnection4 => {
                if self.hc_count != 4 || self.hc_lowrank == 0 {
                    return Err(HotFormatError::InvalidTopology {
                        reason: "HyperConnection4 requires hc_count == 4 and hc_lowrank > 0",
                    });
                }
            }
        }
        match self.ffn_kind {
            FfnKind::SparseMoe => {
                if self.experts_per_layer == 0
                    || self.active_top_k == 0
                    || self.active_top_k > self.experts_per_layer
                {
                    return Err(HotFormatError::InvalidTopology {
                        reason: "SparseMoe requires 1 <= active_top_k <= experts_per_layer",
                    });
                }
            }
            FfnKind::DenseSwiGlu | FfnKind::DenseGeGlu => {
                if self.experts_per_layer != 0 || self.active_top_k != 0 {
                    return Err(HotFormatError::InvalidTopology {
                        reason: "Dense FFN requires experts_per_layer == 0 and active_top_k == 0",
                    });
                }
            }
        }
        if self.has_ple {
            if self.ple_layer_indices.is_empty()
                || self.ple_layer_indices.iter().any(|&l| l >= self.num_layers)
            {
                return Err(HotFormatError::InvalidTopology {
                    reason: "PLE requires non-empty ple_layer_indices within 0..num_layers",
                });
            }
        }
        if self.layer_attention.contains(&AttentionKind::Qsa)
            && (self.qsa_indexer_budget == 0 || self.qsa_compress_ratio == 0)
        {
            return Err(HotFormatError::InvalidTopology {
                reason: "QSA layers require non-zero qsa_indexer_budget and qsa_compress_ratio",
            });
        }
        Ok(())
    }
}
