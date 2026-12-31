// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Multi-layer decoupled Qwen3.6 `3:1 Gated DeltaNet + 1:3 GQA + SwiGLU MoE` `FP32` reference
//! forward oracle (`0` unsafe, `0` OS I/O, `0` external crates).

use crate::math::SplitMix64;

use super::attention_primitives::{
    deltanet_conv1d_silu_step_f32, gated_deltanet_step_f32, gqa_attention_step_f32, matvec_f32,
    partial_mrope_inplace_f32, rmsnorm_f32, rmsnorm_multihead_inplace_f32, sigmoid_f32, swiglu_f32,
};
use super::sampler::moe_top_k_weights_into_f32;

/// Pure `FP32` SwiGLU expert FFN weights (`gate: [I, H]`, `up: [I, H]`, `down: [H, I]`).
#[derive(Debug, Clone)]
pub struct ReferenceExpertWeights {
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

/// Per-layer attention weights for Qwen3.6 `GatedDeltaNet` or decoupled `GQA`.
#[derive(Debug, Clone)]
pub enum ReferenceAttentionWeights {
    GatedDeltaNet {
        in_proj_qkv: Vec<f32>,
        conv1d_weight: Vec<f32>,
        in_proj_z: Vec<f32>,
        in_proj_b: Vec<f32>,
        in_proj_a: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        gated_norm: Vec<f32>,
        out_proj: Vec<f32>,
    },
    Gqa {
        q_proj: Vec<f32>,
        q_gate_proj: Vec<f32>,
        k_proj: Vec<f32>,
        v_proj: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        o_proj: Vec<f32>,
    },
}

/// One layer of a pure `FP32` Qwen3.6 `3:1 Gated DeltaNet + 1:3 GQA + SwiGLU MoE` reference model.
#[derive(Debug, Clone)]
pub struct ReferenceLayerWeights4L {
    pub attn_norm: Vec<f32>,
    pub attn: ReferenceAttentionWeights,
    pub post_attn_norm: Vec<f32>,
    pub moe_router_gate: Vec<f32>,
    pub shared_expert: Option<ReferenceExpertWeights>,
    pub shared_expert_scalar_gate: Option<Vec<f32>>,
    pub experts: Vec<ReferenceExpertWeights>,
}

/// Decoupled Qwen3.6 topology configuration for [`ReferenceModelWeights4L`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferenceModelConfig {
    pub vocab_size: usize,
    pub num_layers: usize,
    pub deltanet_stride: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub delta_num_k_heads: usize,
    pub delta_num_v_heads: usize,
    pub delta_head_dim: usize,
    pub conv_kernel_dim: usize,
    pub experts_per_layer: usize,
    pub active_top_k: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
}

impl ReferenceModelConfig {
    #[must_use]
    pub const fn is_deltanet_layer(&self, layer_idx: usize) -> bool {
        if self.deltanet_stride <= 1 {
            return false;
        }
        (layer_idx % self.deltanet_stride) != (self.deltanet_stride - 1)
    }

    #[must_use]
    pub const fn gqa_attn_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    #[must_use]
    pub const fn gqa_kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    #[must_use]
    pub const fn delta_key_dim(&self) -> usize {
        self.delta_num_k_heads * self.delta_head_dim
    }

    #[must_use]
    pub const fn delta_value_dim(&self) -> usize {
        self.delta_num_v_heads * self.delta_head_dim
    }

    #[must_use]
    pub const fn delta_conv_dim(&self) -> usize {
        2 * self.delta_key_dim() + self.delta_value_dim()
    }
}

/// Complete pure `FP32` reference weights for multi-layer Qwen3.6 verification.
#[derive(Debug, Clone)]
pub struct ReferenceModelWeights4L {
    pub config: ReferenceModelConfig,
    pub token_embed: Vec<f32>,
    pub layers: Vec<ReferenceLayerWeights4L>,
    pub final_norm: Vec<f32>,
    pub lm_head: Vec<f32>,
}

/// Mutable recurrent `DeltaNet` `Conv1D` + state buffers and `GQA` KV caches.
#[derive(Debug, Clone)]
pub struct ReferenceModelState4L {
    pub position: usize,
    pub deltanet_conv_states: Vec<Vec<f32>>,
    pub deltanet_states: Vec<Vec<f32>>,
    pub k_caches: Vec<Vec<f32>>,
    pub v_caches: Vec<Vec<f32>>,
}

impl ReferenceModelState4L {
    #[must_use]
    pub fn new(config: &ReferenceModelConfig) -> Self {
        let mut deltanet_conv_states = Vec::with_capacity(config.num_layers);
        let mut deltanet_states = Vec::with_capacity(config.num_layers);
        let mut k_caches = Vec::with_capacity(config.num_layers);
        let mut v_caches = Vec::with_capacity(config.num_layers);
        let conv_hist = config.conv_kernel_dim.saturating_sub(1) * config.delta_conv_dim();
        let rec_len = config.delta_num_v_heads * config.delta_head_dim * config.delta_head_dim;
        for l in 0..config.num_layers {
            if config.is_deltanet_layer(l) {
                deltanet_conv_states.push(vec![0.0f32; conv_hist]);
                deltanet_states.push(vec![0.0f32; rec_len]);
                k_caches.push(Vec::new());
                v_caches.push(Vec::new());
            } else {
                deltanet_conv_states.push(Vec::new());
                deltanet_states.push(Vec::new());
                k_caches.push(Vec::new());
                v_caches.push(Vec::new());
            }
        }
        Self {
            position: 0,
            deltanet_conv_states,
            deltanet_states,
            k_caches,
            v_caches,
        }
    }
}

impl ReferenceModelWeights4L {
    /// Deterministically synthesize a well-conditioned decoupled Qwen3.6 `FP32` reference model.
    #[must_use]
    pub fn new_synthetic(config: ReferenceModelConfig, seed: u64) -> Self {
        assert!(config.head_dim >= 4 && config.head_dim % 4 == 0);
        assert!(
            config.rotary_dim >= 2
                && config.rotary_dim <= config.head_dim
                && config.rotary_dim % 2 == 0
        );
        assert!(config.num_heads % config.num_kv_heads == 0);
        assert!(config.delta_num_v_heads % config.delta_num_k_heads == 0);
        assert!(config.delta_head_dim >= 4 && config.delta_head_dim % 4 == 0);
        assert!(config.conv_kernel_dim >= 1 && config.conv_kernel_dim <= 16);

        let mut rng = SplitMix64::new(seed);
        let h = config.hidden_dim;
        let i_dim = config.intermediate_dim;
        let gqa_attn_dim = config.gqa_attn_dim();
        let gqa_kv_dim = config.gqa_kv_dim();
        let delta_v_dim = config.delta_value_dim();
        let delta_conv_dim = config.delta_conv_dim();
        let delta_v_heads = config.delta_num_v_heads;
        let k_conv = config.conv_kernel_dim;

        let w_scale = 1.0 / (h as f32).sqrt();
        let down_scale = 1.0 / (i_dim as f32).sqrt();
        let gqa_o_scale = 1.0 / (gqa_attn_dim as f32).sqrt();
        let delta_o_scale = 1.0 / (delta_v_dim as f32).sqrt();
        let conv_scale = 1.0 / (k_conv as f32).sqrt();

        let token_embed = rng.fill_matrix(config.vocab_size * h, 0.5);
        let mut layers = Vec::with_capacity(config.num_layers);

        for l in 0..config.num_layers {
            let attn_norm = rng.fill_around(h, 1.0, 0.15);
            let post_attn_norm = rng.fill_around(h, 1.0, 0.15);
            let attn = if config.is_deltanet_layer(l) {
                ReferenceAttentionWeights::GatedDeltaNet {
                    in_proj_qkv: rng.fill_matrix(delta_conv_dim * h, w_scale),
                    conv1d_weight: rng.fill_matrix(delta_conv_dim * k_conv, conv_scale),
                    in_proj_z: rng.fill_matrix(delta_v_dim * h, w_scale),
                    in_proj_b: rng.fill_matrix(delta_v_heads * h, w_scale),
                    in_proj_a: rng.fill_matrix(delta_v_heads * h, w_scale),
                    a_log: rng.fill_around(delta_v_heads, -0.5, 0.4),
                    dt_bias: rng.fill_around(delta_v_heads, -0.2, 0.3),
                    gated_norm: rng.fill_around(config.delta_head_dim, 0.9, 0.2),
                    out_proj: rng.fill_matrix(h * delta_v_dim, delta_o_scale),
                }
            } else {
                ReferenceAttentionWeights::Gqa {
                    q_proj: rng.fill_matrix(gqa_attn_dim * h, w_scale),
                    q_gate_proj: rng.fill_matrix(gqa_attn_dim * h, w_scale),
                    k_proj: rng.fill_matrix(gqa_kv_dim * h, w_scale),
                    v_proj: rng.fill_matrix(gqa_kv_dim * h, w_scale),
                    q_norm: rng.fill_around(config.head_dim, 1.0, 0.15),
                    k_norm: rng.fill_around(config.head_dim, 1.0, 0.15),
                    o_proj: rng.fill_matrix(h * gqa_attn_dim, gqa_o_scale),
                }
            };

            let moe_router_gate = rng.fill_matrix(config.experts_per_layer * h, w_scale);
            let shared_expert = Some(ReferenceExpertWeights {
                gate_proj: rng.fill_matrix(i_dim * h, w_scale),
                up_proj: rng.fill_matrix(i_dim * h, w_scale),
                down_proj: rng.fill_matrix(h * i_dim, down_scale),
            });
            let shared_expert_scalar_gate = Some(rng.fill_matrix(h, w_scale));
            let mut experts = Vec::with_capacity(config.experts_per_layer);
            for _ in 0..config.experts_per_layer {
                experts.push(ReferenceExpertWeights {
                    gate_proj: rng.fill_matrix(i_dim * h, w_scale),
                    up_proj: rng.fill_matrix(i_dim * h, w_scale),
                    down_proj: rng.fill_matrix(h * i_dim, down_scale),
                });
            }

            layers.push(ReferenceLayerWeights4L {
                attn_norm,
                attn,
                post_attn_norm,
                moe_router_gate,
                shared_expert,
                shared_expert_scalar_gate,
                experts,
            });
        }

        let final_norm = rng.fill_around(h, 1.0, 0.15);
        let lm_head = rng.fill_matrix(config.vocab_size * h, w_scale);

        Self {
            config,
            token_embed,
            layers,
            final_norm,
            lm_head,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_expert_ffn_f32(
    expert: &ReferenceExpertWeights,
    x: &[f32],
    hidden_dim: usize,
    intermediate_dim: usize,
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    act_buf: &mut [f32],
    out_buf: &mut [f32],
) {
    matvec_f32(&expert.gate_proj, x, intermediate_dim, hidden_dim, gate_buf);
    matvec_f32(&expert.up_proj, x, intermediate_dim, hidden_dim, up_buf);
    swiglu_f32(gate_buf, up_buf, act_buf);
    matvec_f32(
        &expert.down_proj,
        act_buf,
        hidden_dim,
        intermediate_dim,
        out_buf,
    );
}

/// Execute one pure `FP32` autoregressive Qwen3.6 forward step from an explicit input hidden
/// vector (`[hidden_dim]`) and 3D `M-RoPE` coordinate `pos_thw = [pos_t, pos_h, pos_w]`.
#[must_use]
pub fn forward_reference_hidden_f32(
    model: &ReferenceModelWeights4L,
    state: &mut ReferenceModelState4L,
    input_hidden: &[f32],
    pos_thw: [u32; 3],
) -> Vec<f32> {
    let cfg = &model.config;
    let h_dim = cfg.hidden_dim;
    assert_eq!(
        input_hidden.len(),
        h_dim,
        "forward_reference_hidden_f32: input_hidden length mismatch"
    );
    let i_dim = cfg.intermediate_dim;
    let gqa_attn_dim = cfg.gqa_attn_dim();
    let gqa_kv_dim = cfg.gqa_kv_dim();
    let delta_v_dim = cfg.delta_value_dim();
    let delta_conv_dim = cfg.delta_conv_dim();
    let delta_v_heads = cfg.delta_num_v_heads;

    let mut hidden = input_hidden.to_vec();
    let mut norm_h = vec![0.0f32; h_dim];
    let mut gqa_q_buf = vec![0.0f32; gqa_attn_dim];
    let mut gqa_q_gate_buf = vec![0.0f32; gqa_attn_dim];
    let mut gqa_k_buf = vec![0.0f32; gqa_kv_dim];
    let mut gqa_v_buf = vec![0.0f32; gqa_kv_dim];
    let mut gqa_attn_inner = vec![0.0f32; gqa_attn_dim];

    let mut delta_qkv_raw = vec![0.0f32; delta_conv_dim];
    let mut delta_conv_out = vec![0.0f32; delta_conv_dim];
    let mut delta_z_buf = vec![0.0f32; delta_v_dim];
    let mut delta_b_buf = vec![0.0f32; delta_v_heads];
    let mut delta_a_buf = vec![0.0f32; delta_v_heads];
    let mut delta_inner = vec![0.0f32; delta_v_dim];

    let mut attn_out = vec![0.0f32; h_dim];
    let mut router_logits = vec![0.0f32; cfg.experts_per_layer];
    let mut selected_scratch = Vec::with_capacity(cfg.experts_per_layer);
    let mut gate_buf = vec![0.0f32; i_dim];
    let mut up_buf = vec![0.0f32; i_dim];
    let mut act_buf = vec![0.0f32; i_dim];
    let mut exp_out = vec![0.0f32; h_dim];
    let mut moe_out = vec![0.0f32; h_dim];

    for (l, layer) in model.layers.iter().enumerate() {
        rmsnorm_f32(&hidden, &layer.attn_norm, cfg.rms_eps, &mut norm_h);

        match &layer.attn {
            ReferenceAttentionWeights::GatedDeltaNet {
                in_proj_qkv,
                conv1d_weight,
                in_proj_z,
                in_proj_b,
                in_proj_a,
                a_log,
                dt_bias,
                gated_norm,
                out_proj,
            } => {
                matvec_f32(in_proj_qkv, &norm_h, delta_conv_dim, h_dim, &mut delta_qkv_raw);
                deltanet_conv1d_silu_step_f32(
                    &delta_qkv_raw,
                    conv1d_weight,
                    &mut state.deltanet_conv_states[l],
                    delta_conv_dim,
                    cfg.conv_kernel_dim,
                    &mut delta_conv_out,
                );
                matvec_f32(in_proj_z, &norm_h, delta_v_dim, h_dim, &mut delta_z_buf);
                matvec_f32(in_proj_b, &norm_h, delta_v_heads, h_dim, &mut delta_b_buf);
                matvec_f32(in_proj_a, &norm_h, delta_v_heads, h_dim, &mut delta_a_buf);
                gated_deltanet_step_f32(
                    &delta_conv_out,
                    &delta_z_buf,
                    &delta_b_buf,
                    &delta_a_buf,
                    a_log,
                    dt_bias,
                    gated_norm,
                    &mut state.deltanet_states[l],
                    cfg.delta_num_k_heads,
                    cfg.delta_num_v_heads,
                    cfg.delta_head_dim,
                    cfg.rms_eps,
                    &mut delta_inner,
                );
                matvec_f32(out_proj, &delta_inner, h_dim, delta_v_dim, &mut attn_out);
            }
            ReferenceAttentionWeights::Gqa {
                q_proj,
                q_gate_proj,
                k_proj,
                v_proj,
                q_norm,
                k_norm,
                o_proj,
            } => {
                matvec_f32(q_proj, &norm_h, gqa_attn_dim, h_dim, &mut gqa_q_buf);
                matvec_f32(q_gate_proj, &norm_h, gqa_attn_dim, h_dim, &mut gqa_q_gate_buf);
                matvec_f32(k_proj, &norm_h, gqa_kv_dim, h_dim, &mut gqa_k_buf);
                matvec_f32(v_proj, &norm_h, gqa_kv_dim, h_dim, &mut gqa_v_buf);

                rmsnorm_multihead_inplace_f32(
                    &mut gqa_q_buf,
                    q_norm,
                    cfg.num_heads,
                    cfg.head_dim,
                    cfg.rms_eps,
                );
                rmsnorm_multihead_inplace_f32(
                    &mut gqa_k_buf,
                    k_norm,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    cfg.rms_eps,
                );

                partial_mrope_inplace_f32(
                    &mut gqa_q_buf,
                    cfg.num_heads,
                    cfg.head_dim,
                    cfg.rotary_dim,
                    pos_thw,
                    cfg.rope_theta,
                );
                partial_mrope_inplace_f32(
                    &mut gqa_k_buf,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    cfg.rotary_dim,
                    pos_thw,
                    cfg.rope_theta,
                );

                state.k_caches[l].extend_from_slice(&gqa_k_buf);
                state.v_caches[l].extend_from_slice(&gqa_v_buf);
                gqa_attention_step_f32(
                    &gqa_q_buf,
                    Some(&gqa_q_gate_buf),
                    &state.k_caches[l],
                    &state.v_caches[l],
                    state.position + 1,
                    cfg.num_heads,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    &mut gqa_attn_inner,
                );
                matvec_f32(o_proj, &gqa_attn_inner, h_dim, gqa_attn_dim, &mut attn_out);
            }
        }

        for i in 0..h_dim {
            hidden[i] += attn_out[i];
        }

        rmsnorm_f32(&hidden, &layer.post_attn_norm, cfg.rms_eps, &mut norm_h);
        moe_out.fill(0.0);

        if let Some(shared) = &layer.shared_expert {
            eval_expert_ffn_f32(
                shared,
                &norm_h,
                h_dim,
                i_dim,
                &mut gate_buf,
                &mut up_buf,
                &mut act_buf,
                &mut exp_out,
            );
            let shared_scale = if let Some(g_vec) = &layer.shared_expert_scalar_gate {
                let mut dot = 0.0f64;
                for i in 0..h_dim {
                    dot += f64::from(g_vec[i]) * f64::from(norm_h[i]);
                }
                sigmoid_f32(dot as f32)
            } else {
                1.0
            };
            for i in 0..h_dim {
                moe_out[i] += shared_scale * exp_out[i];
            }
        }

        matvec_f32(
            &layer.moe_router_gate,
            &norm_h,
            cfg.experts_per_layer,
            h_dim,
            &mut router_logits,
        );
        moe_top_k_weights_into_f32(&router_logits, cfg.active_top_k, &mut selected_scratch);
        for &(expert_id, weight) in &selected_scratch {
            eval_expert_ffn_f32(
                &layer.experts[expert_id],
                &norm_h,
                h_dim,
                i_dim,
                &mut gate_buf,
                &mut up_buf,
                &mut act_buf,
                &mut exp_out,
            );
            for i in 0..h_dim {
                moe_out[i] += weight * exp_out[i];
            }
        }

        for i in 0..h_dim {
            hidden[i] += moe_out[i];
        }
    }

    state.position += 1;
    rmsnorm_f32(&hidden, &model.final_norm, cfg.rms_eps, &mut norm_h);
    let mut logits = vec![0.0f32; cfg.vocab_size];
    matvec_f32(&model.lm_head, &norm_h, cfg.vocab_size, h_dim, &mut logits);
    logits
}

/// Execute one pure `FP32` autoregressive Qwen3.6 forward token step across all layers.
#[must_use]
pub fn forward_reference_token_f32(
    model: &ReferenceModelWeights4L,
    state: &mut ReferenceModelState4L,
    token_id: u32,
) -> Vec<f32> {
    let h_dim = model.config.hidden_dim;
    let tok = (token_id as usize).min(model.config.vocab_size.saturating_sub(1));
    let pos = state.position as u32;
    let embed = &model.token_embed[tok * h_dim..(tok + 1) * h_dim];
    forward_reference_hidden_f32(model, state, embed, [pos, pos, pos])
}
