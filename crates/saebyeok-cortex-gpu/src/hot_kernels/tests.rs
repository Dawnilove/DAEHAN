// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unit tests for `hot_kernels` PTX kernels, `GpuVqExpertCache`, `HotGpuModelRuntime`, and
//! `PrefixStateSnapshot` (`0` `unsafe`).

use super::runtime::{align_up_64, read_f32_slice_le, write_f32_slice_le};
use super::*;
use saebyeok_contract::{
    validate_cold_expert_vq_ffn_slice, ColdExpertVqFfnHeader, HotTensorDescriptor, HotTensorDtype,
    HotTensorRole, HotTensorRoleExt, HotWeightsHeader, HOT_LAYER_GLOBAL,
};
use crate::composable_kernels::*;
use crate::vision_ptx::{
    BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID, BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
    BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID, BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
    BUILTIN_VIS_GELU_TANH_F32_MODULE_ID, BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
    BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID, VIS_BIAS_ADD_2D_F32_ENTRY_SYMBOL,
    VIS_BIAS_ADD_2D_F32_PTX, VIS_DP4A_GEMM_BATCHED_DSCALE_F32_ENTRY_SYMBOL,
    VIS_DP4A_GEMM_BATCHED_DSCALE_F32_PTX, VIS_F32_GEMM_BATCHED_F32_ENTRY_SYMBOL,
    VIS_F32_GEMM_BATCHED_F32_PTX, VIS_GELU_ERF_F32_ENTRY_SYMBOL, VIS_GELU_ERF_F32_PTX,
    VIS_GELU_TANH_F32_ENTRY_SYMBOL, VIS_GELU_TANH_F32_PTX, VIS_MHA_BATCHED_F32_ENTRY_SYMBOL,
    VIS_MHA_BATCHED_F32_PTX, VIS_QKV_SPLIT_ROPE_2D_F32_ENTRY_SYMBOL,
    VIS_QKV_SPLIT_ROPE_2D_F32_PTX,
};
use crate::port::{
    CortexBackendKind, CortexError, HotCortexPort, KernelArg, KernelLaunchSpec,
    BUILTIN_DP4A_GEMV_MODULE_ID, DP4A_GEMV_ENTRY_SYMBOL, DP4A_GEMV_PTX, ROUTER_TOPK_RECORD_BYTES,
};
use std::collections::{BTreeMap, BTreeSet};

use saebyeok_contract::{
    compute_hot_tensor_payload_crc32c, HOT_TENSOR_DESCRIPTOR_SIZE, HOT_WEIGHTS_HEADER_SIZE,
};
use saebyeok_core::forward_oracle::{
    cosine_similarity_f32, forward_reference_token_f32, moe_top_k_weights_f32,
    quantize_matrix_symmetric_i8, quantize_row_symmetric_i8, ReferenceAttentionWeights,
    ReferenceModelConfig, ReferenceModelState4L, ReferenceModelWeights4L,
};
use saebyeok_core::safetensors::{bf16_le_to_f32, f32_to_bf16_le};

use crate::open_hot_cortex_auto;
use crate::port::{CortexPipelineConfig, PtxParamSignature};
use crate::sim::SimHotCortex;

struct HotImageBuilder {
    entries: Vec<(u16, HotTensorRole, HotTensorDtype, u32, u32, u32, Vec<u8>, Vec<u8>)>,
}

impl HotImageBuilder {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn push_f32(
        &mut self,
        layer_idx: u16,
        role: HotTensorRole,
        expert_id: u32,
        rows: usize,
        cols: usize,
        vals: &[f32],
    ) {
        let mut data = vec![0u8; vals.len() * 4];
        write_f32_slice_le(vals, &mut data);
        self.entries.push((
            layer_idx,
            role,
            HotTensorDtype::F32,
            expert_id,
            rows as u32,
            cols as u32,
            data,
            Vec::new(),
        ));
    }

    fn push_bf16(
        &mut self,
        layer_idx: u16,
        role: HotTensorRole,
        expert_id: u32,
        rows: usize,
        cols: usize,
        vals: &[f32],
    ) {
        let mut data = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            data.extend_from_slice(&f32_to_bf16_le(v));
        }
        self.entries.push((
            layer_idx,
            role,
            HotTensorDtype::BF16,
            expert_id,
            rows as u32,
            cols as u32,
            data,
            Vec::new(),
        ));
    }

    fn push_i8(
        &mut self,
        layer_idx: u16,
        role: HotTensorRole,
        expert_id: u32,
        rows: usize,
        cols: usize,
        vals: &[f32],
    ) {
        let (q, scales) = quantize_matrix_symmetric_i8(vals, rows, cols);
        let data: Vec<u8> = q.into_iter().map(|v| v as u8).collect();
        let mut s_bytes = vec![0u8; scales.len() * 4];
        write_f32_slice_le(&scales, &mut s_bytes);
        self.entries.push((
            layer_idx,
            role,
            HotTensorDtype::I8RowScale,
            expert_id,
            rows as u32,
            cols as u32,
            data,
            s_bytes,
        ));
    }

    fn build(self, cfg: &ReferenceModelConfig) -> Vec<u8> {
        let tensor_count = self.entries.len();
        let header = HotWeightsHeader::new(
            cfg.vocab_size as u32,
            cfg.num_layers as u16,
            cfg.deltanet_stride as u16,
            cfg.hidden_dim as u32,
            cfg.intermediate_dim as u32,
            cfg.num_heads as u16,
            cfg.num_kv_heads as u16,
            cfg.head_dim as u16,
            cfg.rotary_dim as u16,
            cfg.delta_num_k_heads as u16,
            cfg.delta_num_v_heads as u16,
            cfg.delta_head_dim as u16,
            cfg.conv_kernel_dim as u16,
            cfg.experts_per_layer as u16,
            cfg.active_top_k as u16,
            cfg.rope_theta,
            ((cfg.rms_eps * 1e6).round() as u32).max(1),
            tensor_count as u32,
        );

        let meta_end = HOT_WEIGHTS_HEADER_SIZE + tensor_count * HOT_TENSOR_DESCRIPTOR_SIZE;
        let mut cursor = align_up_64(meta_end).expect("align meta_end");
        let mut descs = Vec::with_capacity(tensor_count);
        let mut spans: Vec<(usize, Vec<u8>, usize, Vec<u8>)> = Vec::with_capacity(tensor_count);

        for (layer_idx, role, dtype, expert_id, rows, cols, data, scales) in self.entries {
            let data_off = cursor;
            cursor = align_up_64(cursor + data.len()).expect("align data");
            let (scale_off, scale_len) = if scales.is_empty() {
                (0usize, 0u64)
            } else {
                let s_off = cursor;
                cursor = align_up_64(cursor + scales.len()).expect("align scales");
                (s_off, scales.len() as u64)
            };
            let crc = compute_hot_tensor_payload_crc32c(&data, &scales);
            descs.push(HotTensorDescriptor::new(
                layer_idx,
                role,
                dtype,
                expert_id,
                rows,
                cols,
                data_off as u64,
                data.len() as u64,
                scale_off as u64,
                scale_len,
                crc,
            ));
            spans.push((data_off, data, scale_off, scales));
        }

        let mut img = vec![0u8; cursor];
        img[0..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&header.to_le_bytes());
        for (idx, desc) in descs.iter().enumerate() {
            let off = HOT_WEIGHTS_HEADER_SIZE + idx * HOT_TENSOR_DESCRIPTOR_SIZE;
            img[off..off + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&desc.to_le_bytes());
        }
        for (data_off, data, scale_off, scales) in spans {
            img[data_off..data_off + data.len()].copy_from_slice(&data);
            if !scales.is_empty() {
                img[scale_off..scale_off + scales.len()].copy_from_slice(&scales);
            }
        }
        img
    }
}

fn build_hot_image_from_reference(
    model: &ReferenceModelWeights4L,
    use_i8_projections: bool,
    bf16_tail_embed: bool,
) -> Vec<u8> {
    build_hot_image_with_hot_expert_cap(
        model,
        use_i8_projections,
        bf16_tail_embed,
        model.config.experts_per_layer,
    )
}

fn build_hot_image_with_hot_expert_cap(
    model: &ReferenceModelWeights4L,
    use_i8_projections: bool,
    bf16_tail_embed: bool,
    max_hot_experts_per_layer: usize,
) -> Vec<u8> {
    let cfg = &model.config;
    let h = cfg.hidden_dim;
    let i_dim = cfg.intermediate_dim;
    let gqa_attn_dim = cfg.gqa_attn_dim();
    let gqa_kv_dim = cfg.gqa_kv_dim();
    let delta_v_dim = cfg.delta_value_dim();
    let delta_conv_dim = cfg.delta_conv_dim();
    let delta_v_heads = cfg.delta_num_v_heads;
    let mut b = HotImageBuilder::new();

    b.push_f32(
        HOT_LAYER_GLOBAL,
        HotTensorRole::FinalNorm,
        0,
        1,
        h,
        &model.final_norm,
    );
    if use_i8_projections {
        b.push_i8(
            HOT_LAYER_GLOBAL,
            HotTensorRole::LmHead,
            0,
            cfg.vocab_size,
            h,
            &model.lm_head,
        );
    } else {
        b.push_f32(
            HOT_LAYER_GLOBAL,
            HotTensorRole::LmHead,
            0,
            cfg.vocab_size,
            h,
            &model.lm_head,
        );
    }

    let push_lin = |b: &mut HotImageBuilder,
                    layer: u16,
                    role: HotTensorRole,
                    eid: u32,
                    rows: usize,
                    cols: usize,
                    vals: &[f32]| {
        if use_i8_projections {
            b.push_i8(layer, role, eid, rows, cols, vals);
        } else {
            b.push_f32(layer, role, eid, rows, cols, vals);
        }
    };

    for (l_idx, layer) in model.layers.iter().enumerate() {
        let l = l_idx as u16;
        b.push_f32(l, HotTensorRole::LayerAttnNorm, 0, 1, h, &layer.attn_norm);
        b.push_f32(
            l,
            HotTensorRole::LayerPostAttnNorm,
            0,
            1,
            h,
            &layer.post_attn_norm,
        );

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
                push_lin(
                    &mut b,
                    l,
                    HotTensorRole::DeltaInProjQkv,
                    0,
                    delta_conv_dim,
                    h,
                    in_proj_qkv,
                );
                b.push_f32(
                    l,
                    HotTensorRole::DeltaConv1d,
                    0,
                    delta_conv_dim,
                    cfg.conv_kernel_dim,
                    conv1d_weight,
                );
                push_lin(
                    &mut b,
                    l,
                    HotTensorRole::DeltaInProjZ,
                    0,
                    delta_v_dim,
                    h,
                    in_proj_z,
                );
                b.push_f32(
                    l,
                    HotTensorRole::DeltaInProjB,
                    0,
                    delta_v_heads,
                    h,
                    in_proj_b,
                );
                b.push_f32(
                    l,
                    HotTensorRole::DeltaInProjA,
                    0,
                    delta_v_heads,
                    h,
                    in_proj_a,
                );
                b.push_f32(l, HotTensorRole::DeltaALog, 0, 1, delta_v_heads, a_log);
                b.push_f32(l, HotTensorRole::DeltaDtBias, 0, 1, delta_v_heads, dt_bias);
                b.push_f32(
                    l,
                    HotTensorRole::DeltaGatedNorm,
                    0,
                    1,
                    cfg.delta_head_dim,
                    gated_norm,
                );
                push_lin(
                    &mut b,
                    l,
                    HotTensorRole::DeltaOutProj,
                    0,
                    h,
                    delta_v_dim,
                    out_proj,
                );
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
                push_lin(&mut b, l, HotTensorRole::GqaQProj, 0, gqa_attn_dim, h, q_proj);
                push_lin(
                    &mut b,
                    l,
                    HotTensorRole::GqaQGateProj,
                    0,
                    gqa_attn_dim,
                    h,
                    q_gate_proj,
                );
                push_lin(&mut b, l, HotTensorRole::GqaKProj, 0, gqa_kv_dim, h, k_proj);
                push_lin(&mut b, l, HotTensorRole::GqaVProj, 0, gqa_kv_dim, h, v_proj);
                b.push_f32(l, HotTensorRole::GqaQNorm, 0, 1, cfg.head_dim, q_norm);
                b.push_f32(l, HotTensorRole::GqaKNorm, 0, 1, cfg.head_dim, k_norm);
                push_lin(&mut b, l, HotTensorRole::GqaOProj, 0, h, gqa_attn_dim, o_proj);
            }
        }

        b.push_f32(
            l,
            HotTensorRole::MoeRouterGate,
            0,
            cfg.experts_per_layer,
            h,
            &layer.moe_router_gate,
        );

        if let Some(shared) = &layer.shared_expert {
            push_lin(
                &mut b,
                l,
                HotTensorRole::SharedExpertGate,
                0,
                i_dim,
                h,
                &shared.gate_proj,
            );
            push_lin(
                &mut b,
                l,
                HotTensorRole::SharedExpertUp,
                0,
                i_dim,
                h,
                &shared.up_proj,
            );
            push_lin(
                &mut b,
                l,
                HotTensorRole::SharedExpertDown,
                0,
                h,
                i_dim,
                &shared.down_proj,
            );
        }
        if let Some(sg) = &layer.shared_expert_scalar_gate {
            b.push_f32(l, HotTensorRole::SharedExpertScalarGate, 0, 1, h, sg);
        }

        for (eid, exp) in layer.experts.iter().enumerate().take(max_hot_experts_per_layer) {
            push_lin(
                &mut b,
                l,
                HotTensorRole::HotExpertGate,
                eid as u32,
                i_dim,
                h,
                &exp.gate_proj,
            );
            push_lin(
                &mut b,
                l,
                HotTensorRole::HotExpertUp,
                eid as u32,
                i_dim,
                h,
                &exp.up_proj,
            );
            push_lin(
                &mut b,
                l,
                HotTensorRole::HotExpertDown,
                eid as u32,
                h,
                i_dim,
                &exp.down_proj,
            );
        }
    }

    // Host-Tail TokenEmbed placed LAST so compute_hot_gpu_upload_end excludes it!
    if bf16_tail_embed {
        b.push_bf16(
            HOT_LAYER_GLOBAL,
            HotTensorRole::TokenEmbed,
            0,
            cfg.vocab_size,
            h,
            &model.token_embed,
        );
    } else {
        b.push_f32(
            HOT_LAYER_GLOBAL,
            HotTensorRole::TokenEmbed,
            0,
            cfg.vocab_size,
            h,
            &model.token_embed,
        );
    }

    b.build(cfg)
}

#[test]
fn test_all_builtin_ptx70_kernels_syntax_signatures_and_registers() {
    // Verify exact IEEE-754 hex float literals used in PTX strings.
    assert_eq!(0.0f32.to_bits(), 0x0000_0000);
    assert_eq!(0.5f32.to_bits(), 0x3F00_0000);
    assert_eq!(1.0f32.to_bits(), 0x3F80_0000);
    assert_eq!(20.0f32.to_bits(), 0x41A0_0000);
    assert_eq!(127.0f32.to_bits(), 0x42FE_0000);
    assert_eq!((1e-6f32).to_bits(), 0x3586_37BD);
    assert_eq!((1e-9f32).to_bits(), 0x3089_705F);
    assert_eq!((1e-12f32).to_bits(), 0x2B8C_BCCC);
    assert_eq!(core::f32::consts::LOG2_E.to_bits(), 0x3FB8_AA3B);
    assert_eq!(core::f32::consts::LN_2.to_bits(), 0x3F31_7218);
    assert_eq!((87.336_55f32).to_bits(), 0x42AE_AC50);
    assert_eq!((-126.0f32).to_bits(), 0xC2FC_0000);
    assert_eq!((126.0f32).to_bits(), 0x42FC_0000);
    assert_eq!(f32::NEG_INFINITY.to_bits(), 0xFF80_0000);
    assert_eq!((524_288.0f32).to_bits(), 0x4900_0000);
    assert_eq!((-524_288.0f32).to_bits(), 0xC900_0000);
    assert_eq!(((1u64 << 40) as f64).to_bits(), 0x4270_0000_0000_0000);
    assert_eq!((1.0f64 / ((1u64 << 40) as f64)).to_bits(), 0x3D70_0000_0000_0000);

    let expected_sigs: &[(&str, &[u8], &str, &[u8])] = &[
        (
            BUILTIN_DP4A_GEMV_MODULE_ID,
            DP4A_GEMV_PTX,
            DP4A_GEMV_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_DP4A_GEMV_DSCALE_MODULE_ID,
            DP4A_GEMV_DSCALE_PTX,
            DP4A_GEMV_DSCALE_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 4, 4, 8],
        ),
        (
            BUILTIN_VQ165_GEMV_DSCALE_MODULE_ID,
            VQ165_GEMV_DSCALE_PTX,
            VQ165_GEMV_DSCALE_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 4, 4, 8],
        ),
        (
            BUILTIN_LOGITS_ARGMAX_STATS_F32_MODULE_ID,
            LOGITS_ARGMAX_STATS_F32_PTX,
            LOGITS_ARGMAX_STATS_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4],
        ),
        (
            BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID,
            QUANTIZE_ROW_I8_F32_PTX,
            QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4],
        ),
        (
            BUILTIN_RMSNORM_F32_MODULE_ID,
            RMSNORM_F32_PTX,
            RMSNORM_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_ROPE_INPLACE_F32_MODULE_ID,
            ROPE_INPLACE_F32_PTX,
            ROPE_INPLACE_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_DELTANET_CONV1D_SILU_F32_MODULE_ID,
            DELTANET_CONV1D_SILU_F32_PTX,
            DELTANET_CONV1D_SILU_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 4, 4],
        ),
        (
            BUILTIN_DELTANET_STEP_F32_MODULE_ID,
            GATED_DELTANET_STEP_F32_PTX,
            DELTANET_STEP_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4],
        ),
        (
            BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID,
            GQA_ATTN_STEP_F32_PTX,
            GQA_ATTN_STEP_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_SWIGLU_F32_MODULE_ID,
            SWIGLU_F32_PTX,
            SWIGLU_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4],
        ),
        (
            BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID,
            RESIDUAL_SCALE_ADD_F32_PTX,
            RESIDUAL_SCALE_ADD_F32_ENTRY_SYMBOL,
            &[8, 8, 4, 4],
        ),
        (
            BUILTIN_RESIDUAL_SIGMOID_SCALE_ADD_F32_MODULE_ID,
            RESIDUAL_SIGMOID_SCALE_ADD_F32_PTX,
            RESIDUAL_SIGMOID_SCALE_ADD_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4],
        ),
        (
            BUILTIN_GEMV_F32_MODULE_ID,
            GEMV_F32_PTX,
            GEMV_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4],
        ),
        (
            BUILTIN_MOE_ROUTER_TOPK_F32_MODULE_ID,
            MOE_ROUTER_TOPK_F32_PTX,
            MOE_ROUTER_TOPK_F32_ENTRY_SYMBOL,
            &[8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_DP4A_GEMM_M4_DSCALE_MODULE_ID,
            DP4A_GEMM_M4_DSCALE_PTX,
            DP4A_GEMM_M4_DSCALE_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_BATCH_QUANTIZE_ROW_I8_F32_MODULE_ID,
            BATCH_QUANTIZE_ROW_I8_F32_PTX,
            BATCH_QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4, 4],
        ),
        (
            BUILTIN_VQ165_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
            VQ165_2D_GATE_UP_SWIGLU_F32_PTX,
            VQ165_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL,
            &[8, 8, 4, 4, 4, 4],
        ),
        (
            BUILTIN_I8_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
            I8_2D_GATE_UP_SWIGLU_F32_PTX,
            I8_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL,
            &[8, 8, 4, 4, 4, 4],
        ),
        (
            BUILTIN_VQ165_2D_DOWN_Q24_40_ADD_MODULE_ID,
            VQ165_2D_DOWN_Q24_40_ADD_PTX,
            VQ165_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_I8_2D_DOWN_Q24_40_ADD_MODULE_ID,
            I8_2D_DOWN_Q24_40_ADD_PTX,
            I8_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_Q24_40_COMMIT_HIDDEN_F32_MODULE_ID,
            Q24_40_COMMIT_HIDDEN_F32_PTX,
            Q24_40_COMMIT_HIDDEN_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_COPY_F32_MODULE_ID,
            COPY_F32_PTX,
            COPY_F32_ENTRY_SYMBOL,
            &[8, 8, 4],
        ),
        (
            BUILTIN_GEGLU_F32_MODULE_ID,
            GEGLU_F32_PTX,
            GEGLU_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4],
        ),
        (
            BUILTIN_DENSE_FFN_GATE_UP_ACT_F32_MODULE_ID,
            DENSE_FFN_GATE_UP_ACT_F32_PTX,
            DENSE_FFN_GATE_UP_ACT_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_HC4_PRE_MIX_F32_MODULE_ID,
            HC4_PRE_MIX_F32_PTX,
            HC4_PRE_MIX_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_HC4_POST_INJECT_F32_MODULE_ID,
            HC4_POST_INJECT_F32_PTX,
            HC4_POST_INJECT_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 4, 4],
        ),
        (
            BUILTIN_QSA_INDEXER_TOPK_F32_MODULE_ID,
            QSA_INDEXER_TOPK_F32_PTX,
            QSA_INDEXER_TOPK_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_MODULE_ID,
            DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_PTX,
            DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_MTP_COMBINE_HIDDEN_EMBED_F32_MODULE_ID,
            MTP_COMBINE_HIDDEN_EMBED_F32_PTX,
            MTP_COMBINE_HIDDEN_EMBED_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4],
        ),
        (
            BUILTIN_HC4_GROUPED_RMSNORM_F32_MODULE_ID,
            HC4_GROUPED_RMSNORM_F32_PTX,
            HC4_GROUPED_RMSNORM_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_HC4_REPLICATE_F32_MODULE_ID,
            HC4_REPLICATE_F32_PTX,
            HC4_REPLICATE_F32_ENTRY_SYMBOL,
            &[8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_HC4_SCALE_SILU_F32_MODULE_ID,
            HC4_SCALE_SILU_F32_PTX,
            HC4_SCALE_SILU_F32_ENTRY_SYMBOL,
            &[8, 4, 4],
        ),
        (
            BUILTIN_HC4_GATE_REDUCE_F32_MODULE_ID,
            HC4_GATE_REDUCE_F32_PTX,
            HC4_GATE_REDUCE_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_HC4_POST_INJECT_BATCH_F32_MODULE_ID,
            HC4_POST_INJECT_BATCH_F32_PTX,
            HC4_POST_INJECT_BATCH_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_PLE_GATE_VFLAT_F32_MODULE_ID,
            PLE_GATE_VFLAT_F32_PTX,
            PLE_GATE_VFLAT_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_PLE_DILATED_CONV_ADD_F32_MODULE_ID,
            PLE_DILATED_CONV_ADD_F32_PTX,
            PLE_DILATED_CONV_ADD_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 4],
        ),
        (
            BUILTIN_ZERO_F32_MODULE_ID,
            ZERO_F32_PTX,
            ZERO_F32_ENTRY_SYMBOL,
            &[8, 4],
        ),
        (
            BUILTIN_GEMM_F32_M4_MODULE_ID,
            GEMM_F32_M4_PTX,
            GEMM_F32_M4_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID,
            QUANTIZE_Q8_1_F32_PTX,
            QUANTIZE_Q8_1_F32_ENTRY_SYMBOL,
            &[8, 8, 4, 4, 4, 4],
        ),
        (
            BUILTIN_IQ4_XS_GEMV_Q24_40_F32_MODULE_ID,
            IQ4_XS_GEMV_Q24_40_F32_PTX,
            IQ4_XS_GEMV_Q24_40_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_Q4_K_GEMV_Q24_40_F32_MODULE_ID,
            Q4_K_GEMV_Q24_40_F32_PTX,
            Q4_K_GEMV_Q24_40_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_Q4_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
            Q4_2D_GATE_UP_SWIGLU_F32_PTX,
            Q4_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_Q4_2D_DOWN_Q24_40_ADD_MODULE_ID,
            Q4_2D_DOWN_Q24_40_ADD_PTX,
            Q4_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_RMSNORM_ZERO_CENTERED_F32_MODULE_ID,
            RMSNORM_ZERO_CENTERED_F32_PTX,
            RMSNORM_ZERO_CENTERED_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_F32_TO_F16_PACK_MODULE_ID,
            F32_TO_F16_PACK_PTX,
            F32_TO_F16_PACK_ENTRY_SYMBOL,
            &[8, 8, 4],
        ),
        (
            BUILTIN_GQA_ATTN_STEP_F16_KV_F32_MODULE_ID,
            GQA_ATTN_STEP_F16_KV_F32_PTX,
            GQA_ATTN_STEP_F16_KV_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_DELTANET_CHUNK_M4_F32_MODULE_ID,
            GATED_DELTANET_CHUNK_M4_F32_PTX,
            DELTANET_CHUNK_M4_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_DELTANET_RMSNORM_GATED_BATCH_F32_MODULE_ID,
            DELTANET_RMSNORM_GATED_BATCH_F32_PTX,
            DELTANET_RMSNORM_GATED_BATCH_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_LM_HEAD_LORA_A_BATCH_F32_MODULE_ID,
            LM_HEAD_LORA_A_BATCH_F32_PTX,
            LM_HEAD_LORA_A_BATCH_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_LM_HEAD_LORA_B_ADD_BATCH_F32_MODULE_ID,
            LM_HEAD_LORA_B_ADD_BATCH_F32_PTX,
            LM_HEAD_LORA_B_ADD_BATCH_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_DP4A_SHORTLIST_GEMM_M4_DSCALE_MODULE_ID,
            DP4A_SHORTLIST_GEMM_M4_DSCALE_PTX,
            DP4A_SHORTLIST_GEMM_M4_DSCALE_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_Q4_SHORTLIST_GEMM_Q24_40_F32_MODULE_ID,
            Q4_SHORTLIST_GEMM_Q24_40_F32_PTX,
            Q4_SHORTLIST_GEMM_Q24_40_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_RHT_TRANSFORM_F32_MODULE_ID,
            RHT_TRANSFORM_F32_PTX,
            RHT_TRANSFORM_F32_ENTRY_SYMBOL,
            &[8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_RHT_KV_WRITE_PLANAR_I8_F32_MODULE_ID,
            RHT_KV_WRITE_PLANAR_I8_F32_PTX,
            RHT_KV_WRITE_PLANAR_I8_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 4, 4, 4, 4],
        ),
        (
            BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID,
            GQA_ATTN_STEP_RHT_I8_KV_F32_PTX,
            GQA_ATTN_STEP_RHT_I8_KV_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_FUSED_RESIDUAL_RMSNORM_Q8_1_F32_MODULE_ID,
            FUSED_RESIDUAL_RMSNORM_Q8_1_F32_PTX,
            FUSED_RESIDUAL_RMSNORM_Q8_1_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_FUSED_SWIGLU_Q8_1_F32_MODULE_ID,
            FUSED_SWIGLU_Q8_1_F32_PTX,
            FUSED_SWIGLU_Q8_1_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID,
            GPU_SAMPLE_TOKEN_F32_PTX,
            GPU_SAMPLE_TOKEN_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 8],
        ),
        (
            BUILTIN_VIS_GELU_TANH_F32_MODULE_ID,
            VIS_GELU_TANH_F32_PTX,
            VIS_GELU_TANH_F32_ENTRY_SYMBOL,
            &[8, 4],
        ),
        (
            BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
            VIS_GELU_ERF_F32_PTX,
            VIS_GELU_ERF_F32_ENTRY_SYMBOL,
            &[8, 4],
        ),
        (
            BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID,
            VIS_BIAS_ADD_2D_F32_PTX,
            VIS_BIAS_ADD_2D_F32_ENTRY_SYMBOL,
            &[8, 8, 4, 4],
        ),
        (
            BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID,
            VIS_QKV_SPLIT_ROPE_2D_F32_PTX,
            VIS_QKV_SPLIT_ROPE_2D_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
            VIS_MHA_BATCHED_F32_PTX,
            VIS_MHA_BATCHED_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 4, 4, 4],
        ),
        (
            BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
            VIS_DP4A_GEMM_BATCHED_DSCALE_F32_PTX,
            VIS_DP4A_GEMM_BATCHED_DSCALE_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 8, 8, 4, 4, 4, 4, 4],
        ),
        (
            BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID,
            VIS_F32_GEMM_BATCHED_F32_PTX,
            VIS_F32_GEMM_BATCHED_F32_ENTRY_SYMBOL,
            &[8, 8, 8, 4, 4, 4, 4, 4],
        ),
    ];

    assert_eq!(expected_sigs.len(), BUILTIN_HOT_PTX_MODULES.len());

    for &(mod_id, ptx_bytes, entry_sym, expected_widths) in expected_sigs {
        assert!(expected_widths.len() <= 15, "{mod_id} exceeds 15 kernel params");
        assert!(
            ptx_bytes.ends_with(b"\0"),
            "{mod_id} PTX must be null-terminated"
        );
        let text = core::str::from_utf8(&ptx_bytes[..ptx_bytes.len() - 1])
            .expect("PTX must be valid UTF-8");
        assert!(text.contains(".version 7.0"), "{mod_id} missing .version 7.0");
        assert!(text.contains(".target sm_80"), "{mod_id} missing .target sm_80");
        assert!(
            text.contains(".address_size 64"),
            "{mod_id} missing .address_size 64"
        );
        assert!(
            text.contains("cvta.to.global.u64"),
            "{mod_id} missing cvta.to.global.u64"
        );

        let sig = PtxParamSignature::parse_from_ptx(mod_id, text, entry_sym)
            .expect("PTX param signature parses")
            .expect("PTX param signature present");
        assert_eq!(sig.arity, expected_widths.len(), "{mod_id} arity mismatch");
        assert_eq!(
            &sig.widths[..sig.arity],
            expected_widths,
            "{mod_id} param widths mismatch"
        );

        let mut declared_params = BTreeSet::new();
        let mut reg_limits: BTreeMap<&str, usize> = BTreeMap::new();
        let mut defined_labels = BTreeSet::new();
        let mut branch_targets = Vec::new();
        let mut loaded_params = Vec::new();

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.starts_with(".param") {
                let name = line
                    .split_whitespace()
                    .last()
                    .unwrap()
                    .trim_end_matches(',');
                declared_params.insert(name.to_string());
            } else if line.starts_with(".reg") {
                let decl = line.trim_end_matches(';');
                let last = decl.split_whitespace().last().unwrap();
                let lt = last.find('<').expect("parameterized reg decl");
                let gt = last.find('>').expect("closing '>' in reg decl");
                let prefix = &last[..lt];
                let count: usize = last[lt + 1..gt].parse().expect("reg count");
                reg_limits.insert(prefix, count);
            } else if line.ends_with(':') {
                defined_labels.insert(line.trim_end_matches(':').to_string());
            }
            if let Some(pos) = line.find("bra ") {
                let target = line[pos + 4..]
                    .split_whitespace()
                    .next()
                    .unwrap()
                    .trim_end_matches(';');
                branch_targets.push(target.to_string());
            }
            if line.starts_with("ld.param.") {
                let lb = line.find('[').unwrap();
                let rb = line.find(']').unwrap();
                loaded_params.push(line[lb + 1..rb].to_string());
            }
            if line.contains("shfl.sync.bfly.b32") {
                assert!(
                    line.contains("0xffffffff"),
                    "{mod_id} shfl.sync missing 0xffffffff mask: {line}"
                );
                assert!(
                    !line.contains("%f"),
                    "{mod_id} shfl.sync must use .b32 regs, not %f: {line}"
                );
            }
            if !line.starts_with(".reg") {
                let bytes = line.as_bytes();
                let mut idx = 0usize;
                while idx < bytes.len() {
                    if bytes[idx] == b'%' {
                        let start = idx;
                        idx += 1;
                        while idx < bytes.len()
                            && (bytes[idx].is_ascii_alphanumeric() || bytes[idx] == b'.')
                        {
                            idx += 1;
                        }
                        let tok = &line[start..idx];
                        for prefix in ["%rd", "%fd", "%r", "%f", "%p"] {
                            if let Some(rest) = tok.strip_prefix(prefix) {
                                if !rest.is_empty()
                                    && rest.bytes().all(|b| b.is_ascii_digit())
                                {
                                    let reg_num: usize = rest.parse().unwrap();
                                    let limit = *reg_limits
                                        .get(prefix)
                                        .unwrap_or_else(|| {
                                            panic!("{mod_id} undeclared reg family {prefix}")
                                        });
                                    assert!(
                                        reg_num < limit,
                                        "{mod_id} reg {tok} out of bounds (< {limit})"
                                    );
                                }
                                break;
                            }
                        }
                    } else {
                        idx += 1;
                    }
                }
            }
        }

        for target in branch_targets {
            assert!(
                defined_labels.contains(&target),
                "{mod_id} branches to undefined label '{target}'"
            );
        }
        for param in loaded_params {
            assert!(
                declared_params.contains(&param),
                "{mod_id} loads undeclared param '{param}'"
            );
        }
    }
}

#[test]
fn test_hot_gpu_runtime_2l_decoupled_qwen36_parity_and_host_tail_bf16() {
    let cfg = ReferenceModelConfig {
        vocab_size: 32,
        num_layers: 2,
        deltanet_stride: 2, // layer 0 = GatedDeltaNet, layer 1 = GQA
        hidden_dim: 64,
        intermediate_dim: 64,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 64,  // decoupled: attn_dim = 128 != hidden_dim = 64
        rotary_dim: 16, // partial_rotary_factor = 0.25
        delta_num_k_heads: 2,
        delta_num_v_heads: 4, // 2:1 grouped-value DeltaNet
        delta_head_dim: 32,
        conv_kernel_dim: 4,
        experts_per_layer: 4,
        active_top_k: 2,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
    };
    let mut model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_03A2);
    // Round-trip token_embed through BF16 so BF16 host-tail exact match holds in pure F32 mode!
    for w in &mut model.token_embed {
        *w = bf16_le_to_f32(f32_to_bf16_le(*w));
    }

    for (use_i8, min_cosine) in [(true, 0.990f32), (false, 0.99999f32)] {
        let hot_bytes = build_hot_image_from_reference(&model, use_i8, true);
        let mut cortex = SimHotCortex::new(cfg.num_layers).expect("open SimHotCortex");
        cortex.wake_p0_if_needed().expect("wake P0");

        let mut runtime = HotGpuModelRuntime::load_from_bytes(&mut cortex, &hot_bytes, 16)
            .expect("load HotGpuModelRuntime");
        assert_eq!(runtime.header().num_layers, 2);
        assert!(
            runtime.gpu_upload_bytes() < hot_bytes.len(),
            "Host-Tail BF16 TokenEmbed must be excluded from GPU VRAM upload"
        );
        assert_eq!(
            runtime.host_tail_embed_bytes(),
            (cfg.vocab_size * cfg.hidden_dim * 2) as u64
        );
        assert!(runtime.has_shared_expert(0));
        assert!(runtime.has_hot_expert(0, 0));
        assert!(runtime.has_hot_expert(1, 3));
        assert!(!runtime.has_hot_expert(0, 99));

        let mut ref_state = ReferenceModelState4L::new(&cfg);
        let mut hidden = vec![0.0f32; cfg.hidden_dim];
        let mut post_norm = vec![0.0f32; cfg.hidden_dim];
        let mut router_logits = vec![0.0f32; cfg.experts_per_layer];
        let mut shared_ffn = vec![0.0f32; cfg.hidden_dim];
        let mut exp_ffn = vec![0.0f32; cfg.hidden_dim];
        let mut gpu_logits = vec![0.0f32; cfg.vocab_size];

        for (pos, &tok) in [1u32, 7, 19].iter().enumerate() {
            let ref_logits = forward_reference_token_f32(&model, &mut ref_state, tok);

            runtime
                .begin_token_hidden(tok, &mut hidden)
                .expect("begin_token_hidden");
            for l in 0..cfg.num_layers {
                runtime
                    .run_layer_attention_and_router(
                        &mut cortex,
                        l,
                        pos,
                        &mut hidden,
                        &mut post_norm,
                        &mut router_logits,
                        &mut shared_ffn,
                    )
                    .expect("run_layer_attention_and_router");

                let mut moe_accum = shared_ffn.clone();
                let top_k = moe_top_k_weights_f32(&router_logits, cfg.active_top_k);
                for (expert_id, weight) in top_k {
                    assert!(runtime.has_hot_expert(l, expert_id as u32));
                    runtime
                        .run_hot_expert_ffn(
                            &mut cortex,
                            l,
                            expert_id as u32,
                            &post_norm,
                            &mut exp_ffn,
                        )
                        .expect("run_hot_expert_ffn");
                    for i in 0..cfg.hidden_dim {
                        moe_accum[i] += weight * exp_ffn[i];
                    }
                }
                for i in 0..cfg.hidden_dim {
                    hidden[i] += moe_accum[i];
                }
            }
            runtime
                .run_final_lm_head(&mut cortex, &hidden, &mut gpu_logits)
                .expect("run_final_lm_head");

            let cos = cosine_similarity_f32(&ref_logits, &gpu_logits);
            assert!(
                cos >= min_cosine,
                "use_i8={use_i8} pos={pos}: cosine_similarity {cos} < {min_cosine}"
            );
        }

        // Verify reset_state reproduces identical pos=0 logits cleanly!
        runtime.reset_state(&mut cortex).expect("reset_state");
        let mut ref_state_reset = ReferenceModelState4L::new(&cfg);
        let ref_logits_0 = forward_reference_token_f32(&model, &mut ref_state_reset, 1);

        runtime
            .begin_token_hidden(1, &mut hidden)
            .expect("begin_token_hidden after reset");
        for l in 0..cfg.num_layers {
            runtime
                .run_layer_attention_and_router(
                    &mut cortex,
                    l,
                    0,
                    &mut hidden,
                    &mut post_norm,
                    &mut router_logits,
                    &mut shared_ffn,
                )
                .expect("layer after reset");
            let mut moe_accum = shared_ffn.clone();
            for (eid, w) in moe_top_k_weights_f32(&router_logits, cfg.active_top_k) {
                runtime
                    .run_hot_expert_ffn(&mut cortex, l, eid as u32, &post_norm, &mut exp_ffn)
                    .expect("hot expert after reset");
                for i in 0..cfg.hidden_dim {
                    moe_accum[i] += w * exp_ffn[i];
                }
            }
            for i in 0..cfg.hidden_dim {
                hidden[i] += moe_accum[i];
            }
        }
        runtime
            .run_final_lm_head(&mut cortex, &hidden, &mut gpu_logits)
            .expect("lm_head after reset");
        let cos_reset = cosine_similarity_f32(&ref_logits_0, &gpu_logits);
        assert!(
            cos_reset >= min_cosine,
            "use_i8={use_i8} post-reset cosine_similarity {cos_reset} < {min_cosine}"
        );

        runtime.release(&mut cortex).expect("release VRAM");
        assert!(runtime.is_released());
        assert!(runtime
            .run_final_lm_head(&mut cortex, &hidden, &mut gpu_logits)
            .is_err());
    }
}

#[test]
fn test_hot_gpu_runtime_4l_load_from_file_head_dim_256_and_guards() {
    // Exercises 3:1 DeltaNet+GQA with GQA head_dim=256 and DeltaNet delta_head_dim=128
    // streamed directly via `HotGpuModelRuntime::load_from_file`!
    let cfg = ReferenceModelConfig {
        vocab_size: 24,
        num_layers: 4,
        deltanet_stride: 4,
        hidden_dim: 128,
        intermediate_dim: 128,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 256,
        rotary_dim: 64,
        delta_num_k_heads: 2,
        delta_num_v_heads: 4,
        delta_head_dim: 128,
        conv_kernel_dim: 4,
        experts_per_layer: 4,
        active_top_k: 2,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
    };
    let mut model = ReferenceModelWeights4L::new_synthetic(cfg, 0x4070_5001);
    for w in &mut model.token_embed {
        *w = bf16_le_to_f32(f32_to_bf16_le(*w));
    }
    let hot_bytes = build_hot_image_from_reference(&model, true, true);

    let tmp_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../.tmp")
        .join(format!("test-dhhot002-stream-{}.saebyeok-hot", std::process::id()));
    if let Some(p) = tmp_path.parent() {
        let _ = std::fs::create_dir_all(p);
    }
    std::fs::write(&tmp_path, &hot_bytes).expect("write temp dhhot002");

    let mut cortex = SimHotCortex::new(cfg.num_layers).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");

    // Corrupt a byte -> DHHOT002 CRC validation MUST fail closed before VRAM allocation.
    let mut corrupt = hot_bytes.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0x55;
    assert!(HotGpuModelRuntime::load_from_bytes(&mut cortex, &corrupt, 8).is_err());
    assert!(HotGpuModelRuntime::load_from_file(&mut cortex, &tmp_path, 0).is_err());

    let mut runtime = HotGpuModelRuntime::load_from_file(&mut cortex, &tmp_path, 8)
        .expect("load_from_file 4L DHHOT002");
    assert_eq!(runtime.max_seq_len(), 8);
    assert!(runtime.gpu_upload_bytes() < hot_bytes.len());

    let mut ref_state = ReferenceModelState4L::new(&cfg);
    let mut hidden = vec![0.0f32; cfg.hidden_dim];
    let mut post_norm = vec![0.0f32; cfg.hidden_dim];
    let mut router_logits = vec![0.0f32; cfg.experts_per_layer];
    let mut shared_ffn = vec![0.0f32; cfg.hidden_dim];
    let mut exp_ffn = vec![0.0f32; cfg.hidden_dim];
    let mut gpu_logits = vec![0.0f32; cfg.vocab_size];

    assert!(matches!(
        runtime.run_layer_attention_and_router(
            &mut cortex,
            cfg.num_layers,
            0,
            &mut hidden,
            &mut post_norm,
            &mut router_logits,
            &mut shared_ffn,
        ),
        Err(CortexError::LayerOutOfRange { .. })
    ));
    assert!(runtime
        .run_layer_attention_and_router(
            &mut cortex,
            0,
            8,
            &mut hidden,
            &mut post_norm,
            &mut router_logits,
            &mut shared_ffn,
        )
        .is_err());

    for (pos, &tok) in [3u32, 11].iter().enumerate() {
        let ref_logits = forward_reference_token_f32(&model, &mut ref_state, tok);
        runtime.begin_token_hidden(tok, &mut hidden).unwrap();
        for l in 0..cfg.num_layers {
            runtime
                .run_layer_attention_and_router(
                    &mut cortex,
                    l,
                    pos,
                    &mut hidden,
                    &mut post_norm,
                    &mut router_logits,
                    &mut shared_ffn,
                )
                .unwrap();
            let mut moe_accum = shared_ffn.clone();
            for (eid, w) in moe_top_k_weights_f32(&router_logits, cfg.active_top_k) {
                runtime
                    .run_hot_expert_ffn(&mut cortex, l, eid as u32, &post_norm, &mut exp_ffn)
                    .unwrap();
                for i in 0..cfg.hidden_dim {
                    moe_accum[i] += w * exp_ffn[i];
                }
            }
            for i in 0..cfg.hidden_dim {
                hidden[i] += moe_accum[i];
            }
        }
        runtime
            .run_final_lm_head(&mut cortex, &hidden, &mut gpu_logits)
            .unwrap();
        let cos = cosine_similarity_f32(&ref_logits, &gpu_logits);
        assert!(
            cos >= 0.990,
            "4L head_dim=256 delta_head_dim=128 pos={pos}: cosine_similarity {cos} < 0.990"
        );
    }

    runtime.release(&mut cortex).expect("release 4L runtime");
    drop(runtime);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_builtin_hot_kernels_oob_forged_ptr_and_ptx_guards() {
    let rms_ptx = core::str::from_utf8(&RMSNORM_F32_PTX[..RMSNORM_F32_PTX.len() - 1]).unwrap();
    assert!(rms_ptx.contains("%ctaid.x"));
    assert!(rms_ptx.contains("%ntid.x"));
    let delta_ptx =
        core::str::from_utf8(&GATED_DELTANET_STEP_F32_PTX[..GATED_DELTANET_STEP_F32_PTX.len() - 1])
            .unwrap();
    assert!(delta_ptx.contains("%ntid.x"));
    let gqa_ptx =
        core::str::from_utf8(&GQA_ATTN_STEP_F32_PTX[..GQA_ATTN_STEP_F32_PTX.len() - 1]).unwrap();
    assert!(gqa_ptx.contains("%ntid.x"));
    assert!(gqa_ptx.contains("rem.u32"));
    assert!(gqa_ptx.contains("membar.cta;"));
    assert!(gqa_ptx.contains("bar.sync 0;"));

    let mut cortex = SimHotCortex::new(4).expect("open SimHotCortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(&mut cortex).expect("load builtin hot kernels");

    let tiny = cortex.alloc_device_buffer(16).expect("alloc 16B");

    // 1. OOB DeviceBuffer span on saebyeok_rmsnorm_f32 MUST fail closed!
    let rms_spec = KernelLaunchSpec::single_layer_1d(BUILTIN_RMSNORM_F32_MODULE_ID, 1, 32, 0);
    let rms_oob = [
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::U32(1),
        KernelArg::U32(16),
        KernelArg::F32(1e-6),
    ];
    assert!(matches!(
        cortex.launch_kernel_with_args(&rms_spec, &rms_oob),
        Err(CortexError::DeviceBufferOutOfBounds { .. })
    ));

    // 2. RMSNorm grid_dim[0] < num_heads MUST fail closed!
    let rms_too_few_blocks =
        KernelLaunchSpec::single_layer_1d(BUILTIN_RMSNORM_F32_MODULE_ID, 1, 32, 0);
    let rms_two_heads = [
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::U32(2),
        KernelArg::U32(2),
        KernelArg::F32(1e-6),
    ];
    assert_eq!(
        cortex.launch_kernel_with_args(&rms_too_few_blocks, &rms_two_heads),
        Err(CortexError::InvalidKernelLaunchConfig)
    );

    // 3. Forged KernelArg::U64 pointer on saebyeok_rmsnorm_f32 MUST fail closed!
    let rms_forged = [
        KernelArg::U64(0xDEAD_BEEF),
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::F32(1e-6),
    ];
    assert_eq!(
        cortex.launch_kernel_with_args(&rms_spec, &rms_forged),
        Err(CortexError::InvalidKernelLaunchConfig)
    );

    // 4. OOB DeviceBuffer span on saebyeok_gemv_f32 MUST fail closed!
    let gemv_spec = KernelLaunchSpec::single_layer_1d(BUILTIN_GEMV_F32_MODULE_ID, 1, 32, 0);
    let gemv_oob = [
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::U32(8),
        KernelArg::U32(8),
    ];
    assert!(matches!(
        cortex.launch_kernel_with_args(&gemv_spec, &gemv_oob),
        Err(CortexError::DeviceBufferOutOfBounds { .. })
    ));

    // 5. GQA invalid num_heads % num_kv_heads != 0 & block_dim != 32 MUST fail closed!
    let gqa_bad_block =
        KernelLaunchSpec::single_layer_1d(BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID, 3, 64, 0);
    let gqa_args = [
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::U32(1),
        KernelArg::U32(3),
        KernelArg::U32(2),
        KernelArg::U32(1),
        KernelArg::U32(2),
    ];
    assert_eq!(
        cortex.launch_kernel_with_args(&gqa_bad_block, &gqa_args),
        Err(CortexError::InvalidKernelLaunchConfig)
    );

    // 6. Partial RoPE odd rotary_dim or rotary_dim > head_dim MUST fail closed!
    let rope_spec =
        KernelLaunchSpec::single_layer_1d(BUILTIN_ROPE_INPLACE_F32_MODULE_ID, 1, 32, 0);
    let rope_odd = [
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::DeviceBuffer {
            buffer_id: tiny,
            byte_offset: 0,
        },
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::U32(3),
    ];
    assert_eq!(
        cortex.launch_kernel_with_args(&rope_spec, &rope_odd),
        Err(CortexError::InvalidKernelLaunchConfig)
    );

    // 7. Strict 1D grid/block and u32 grid*block overflow rejection across ALL 12 built-in kernels.
    let buf = cortex.alloc_device_buffer(256).expect("alloc 256B");
    let buf_arg = KernelArg::DeviceBuffer {
        buffer_id: buf,
        byte_offset: 0,
    };
    let rope_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::U32(2),
    ];
    let conv_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(4),
        KernelArg::U32(4),
    ];
    let swiglu_valid_args = [buf_arg, buf_arg, buf_arg, KernelArg::U32(4)];
    let res_valid_args = [buf_arg, buf_arg, KernelArg::U32(4), KernelArg::F32(1.0)];
    let res_sig_valid_args = [buf_arg, buf_arg, buf_arg, KernelArg::U32(4)];
    let quant_valid_args = [buf_arg, buf_arg, buf_arg, KernelArg::U32(4)];
    let gemv_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(1),
        KernelArg::U32(4),
    ];
    let dp4a_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::F32(1.0),
    ];
    let dp4a_dscale_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(1),
        KernelArg::U32(4),
        buf_arg,
    ];
    let vq165_dscale_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(1),
        KernelArg::U32(256),
        buf_arg,
    ];
    let argmax_valid_args = [buf_arg, buf_arg, buf_arg, KernelArg::U32(16)];
    let delta_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(1),
        KernelArg::U32(2),
        KernelArg::U32(2),
        KernelArg::F32(1e-6),
    ];
    let gqa_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(1),
        KernelArg::U32(1),
        KernelArg::U32(1),
        KernelArg::U32(2),
        KernelArg::U32(2),
    ];
    let rms_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::F32(1e-6),
    ];

    let router_topk_valid_args = [
        buf_arg,
        buf_arg,
        KernelArg::U32(8),
        KernelArg::U32(2),
        KernelArg::U32(1),
    ];
    let dp4a_m4_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(4),
        KernelArg::U32(8),
        KernelArg::U32(2),
        KernelArg::U32(8),
        KernelArg::U32(4),
    ];
    let batch_quant_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(8),
        KernelArg::U32(2),
        KernelArg::U32(8),
        KernelArg::U32(8),
    ];
    let copy_valid_args = [buf_arg, buf_arg, KernelArg::U32(16)];
    let vq_2d_gu_valid_args = [
        buf_arg,
        buf_arg,
        KernelArg::U32(8),
        KernelArg::U32(256),
        KernelArg::U32(1),
        KernelArg::U32(8),
    ];
    let i8_2d_gu_valid_args = [
        buf_arg,
        buf_arg,
        KernelArg::U32(8),
        KernelArg::U32(8),
        KernelArg::U32(1),
        KernelArg::U32(8),
    ];
    let vq_2d_down_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(8),
        KernelArg::U32(256),
        KernelArg::U32(1),
        KernelArg::U32(1),
        KernelArg::U32(8),
    ];
    let i8_2d_down_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(8),
        KernelArg::U32(8),
        KernelArg::U32(1),
        KernelArg::U32(1),
        KernelArg::U32(8),
    ];
    let q24_commit_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(8),
        KernelArg::U32(1),
        KernelArg::U32(8),
        KernelArg::U32(8),
        KernelArg::U32(0),
    ];
    let geglu_valid_args = [buf_arg, buf_arg, buf_arg, KernelArg::U32(8)];
    let dense_ffn_gu_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(4),
        KernelArg::U32(4),
        KernelArg::U32(0),
    ];
    let hc4_pre_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(4),
        KernelArg::U32(4),
        KernelArg::U32(2),
        KernelArg::F32(1e-6),
        KernelArg::U32(3),
    ];
    let hc4_post_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(4),
        KernelArg::U32(4),
    ];
    let qsa_topk_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(4),
        KernelArg::U32(4),
        KernelArg::U32(4),
        KernelArg::U32(4),
        KernelArg::U32(4),
    ];
    let shortlist_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(4),
        KernelArg::U32(4),
        KernelArg::U32(4),
    ];
    let mtp_combine_valid_args = [
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        buf_arg,
        KernelArg::U32(4),
        KernelArg::U32(4),
        KernelArg::F32(1e-6),
        KernelArg::U32(1),
    ];

    let hc4_gnorm_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::U32(4),
        KernelArg::F32(1e-6),
        KernelArg::U32(1),
    ];
    let hc4_rep_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::U32(4),
    ];
    let hc4_silu_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(4),
        KernelArg::F32(0.25),
    ];
    let hc4_gred_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::U32(4),
    ];
    let hc4_pinj_b_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::U32(4),
    ];
    let ple_gate_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::U32(4),
    ];
    let ple_conv_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(4),
    ];
    let zero_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(4),
    ];
    let gemm_f32_m4_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(4),
        KernelArg::U32(4),
        KernelArg::U32(2),
        KernelArg::U32(4),
        KernelArg::U32(4),
    ];
    let q8_1_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(256),
        KernelArg::U32(1),
        KernelArg::U32(256),
        KernelArg::U32(Q8_1_BLOCK_BYTES as u32),
    ];
    let q4_gemv_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(4),
        KernelArg::U32(256),
        KernelArg::U32(1),
        KernelArg::U32(Q8_1_BLOCK_BYTES as u32),
        KernelArg::U32(4),
    ];
    let q4_2d_gu_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(4),
        KernelArg::U32(256),
        KernelArg::U32(1),
        KernelArg::U32(Q8_1_BLOCK_BYTES as u32),
        KernelArg::U32(1),
        KernelArg::U32(4),
    ];
    let q4_2d_down_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(4),
        KernelArg::U32(256),
        KernelArg::U32(1),
        KernelArg::U32(Q8_1_BLOCK_BYTES as u32),
        KernelArg::U32(1),
        KernelArg::U32(4),
    ];
    let f32_to_f16_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(4),
    ];
    let gqa_f16_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(1),
        KernelArg::U32(1),
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::U32(4),
    ];
    let deltanet_chunk_m4_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(1),
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::U32(2),
        KernelArg::U32(12),
        KernelArg::U32(4),
    ];
    let deltanet_rmsnorm_batch_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::U32(2),
        KernelArg::U32(4),
        KernelArg::U32(4),
        KernelArg::F32(1e-6),
        KernelArg::U32(0),
    ];
    let lora_a_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(4),
        KernelArg::U32(2),
        KernelArg::U32(2),
        KernelArg::U32(4),
        KernelArg::F32(1.0),
    ];
    let lora_b_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(4),
        KernelArg::U32(2),
        KernelArg::U32(2),
        KernelArg::U32(4),
        KernelArg::U32(0),
    ];
    let dp4a_shortlist_m4_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(8),
        KernelArg::U32(4),
        KernelArg::U32(16),
        KernelArg::U32(2),
        KernelArg::U32(16),
        KernelArg::U32(4),
    ];
    let q4_shortlist_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(8),
        KernelArg::U32(4),
        KernelArg::U32(256),
        KernelArg::U32(2),
        KernelArg::U32(292),
        KernelArg::U32(4),
        KernelArg::U32(1),
    ];
    let rht_transform_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(2),
        KernelArg::U32(64),
        KernelArg::U32(0),
    ];
    let rht_kv_write_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(0),
        KernelArg::U32(2),
        KernelArg::U32(64),
        KernelArg::U32(2),
    ];
    let gqa_rht_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(1),
        KernelArg::U32(2),
        KernelArg::U32(2),
        KernelArg::U32(64),
        KernelArg::U32((1u32 << 16) | 2),
    ];
    let fused_res_rms_q8_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(256),
        KernelArg::U32(2),
        KernelArg::U32(292),
        KernelArg::F32(1e-6),
        KernelArg::U32(0),
        KernelArg::F32(1.0),
    ];
    let fused_swiglu_q8_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(256),
        KernelArg::U32(2),
        KernelArg::U32(256),
        KernelArg::U32(292),
        KernelArg::U32(0),
    ];
    let gpu_sample_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(64),
        KernelArg::F32(0.0),
        KernelArg::F32(1.0),
        KernelArg::F32(0.0),
        KernelArg::F32(0.0),
        KernelArg::F32(0.0),
        KernelArg::F32(1.0),
        KernelArg::U64(42),
    ];
    let vis_gelu_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(16),
    ];
    let vis_bias_add_2d_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(4),
        KernelArg::U32(16),
    ];
    let vis_qkv_split_rope_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(1),
        KernelArg::U32(1),
        KernelArg::U32(2),
    ];
    let vis_mha_batched_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(1),
        KernelArg::U32(2),
        KernelArg::U32(4),
    ];
    let vis_dp4a_gemm_batched_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::U32(2),
        KernelArg::U32(4),
        KernelArg::U32(1),
    ];
    let vis_f32_gemm_batched_valid_args = [
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::DeviceBuffer { buffer_id: buf, byte_offset: 0 },
        KernelArg::U32(1),
        KernelArg::U32(4),
        KernelArg::U32(2),
        KernelArg::U32(4),
        KernelArg::U32(1),
    ];

    let cases_1d: &[(&str, &[KernelArg])] = &[
        (BUILTIN_RMSNORM_F32_MODULE_ID, &rms_valid_args),
        (BUILTIN_RMSNORM_ZERO_CENTERED_F32_MODULE_ID, &rms_valid_args),
        (BUILTIN_F32_TO_F16_PACK_MODULE_ID, &f32_to_f16_valid_args),
        (BUILTIN_GQA_ATTN_STEP_F16_KV_F32_MODULE_ID, &gqa_f16_valid_args),
        (BUILTIN_ROPE_INPLACE_F32_MODULE_ID, &rope_valid_args),
        (BUILTIN_DELTANET_CONV1D_SILU_F32_MODULE_ID, &conv_valid_args),
        (BUILTIN_DELTANET_STEP_F32_MODULE_ID, &delta_valid_args),
        (BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID, &gqa_valid_args),
        (BUILTIN_SWIGLU_F32_MODULE_ID, &swiglu_valid_args),
        (BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID, &res_valid_args),
        (
            BUILTIN_RESIDUAL_SIGMOID_SCALE_ADD_F32_MODULE_ID,
            &res_sig_valid_args,
        ),
        (BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID, &quant_valid_args),
        (BUILTIN_GEMV_F32_MODULE_ID, &gemv_valid_args),
        (BUILTIN_DP4A_GEMV_MODULE_ID, &dp4a_valid_args),
        (BUILTIN_DP4A_GEMV_DSCALE_MODULE_ID, &dp4a_dscale_valid_args),
        (BUILTIN_VQ165_GEMV_DSCALE_MODULE_ID, &vq165_dscale_valid_args),
        (BUILTIN_LOGITS_ARGMAX_STATS_F32_MODULE_ID, &argmax_valid_args),
        (BUILTIN_MOE_ROUTER_TOPK_F32_MODULE_ID, &router_topk_valid_args),
        (BUILTIN_DP4A_GEMM_M4_DSCALE_MODULE_ID, &dp4a_m4_valid_args),
        (
            BUILTIN_BATCH_QUANTIZE_ROW_I8_F32_MODULE_ID,
            &batch_quant_valid_args,
        ),
        (BUILTIN_COPY_F32_MODULE_ID, &copy_valid_args),
        (BUILTIN_GEGLU_F32_MODULE_ID, &geglu_valid_args),
        (
            BUILTIN_DENSE_FFN_GATE_UP_ACT_F32_MODULE_ID,
            &dense_ffn_gu_valid_args,
        ),
        (BUILTIN_HC4_PRE_MIX_F32_MODULE_ID, &hc4_pre_valid_args),
        (BUILTIN_HC4_POST_INJECT_F32_MODULE_ID, &hc4_post_valid_args),
        (BUILTIN_QSA_INDEXER_TOPK_F32_MODULE_ID, &qsa_topk_valid_args),
        (
            BUILTIN_DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_MODULE_ID,
            &shortlist_valid_args,
        ),
        (
            BUILTIN_MTP_COMBINE_HIDDEN_EMBED_F32_MODULE_ID,
            &mtp_combine_valid_args,
        ),
        (
            BUILTIN_HC4_GROUPED_RMSNORM_F32_MODULE_ID,
            &hc4_gnorm_valid_args,
        ),
        (BUILTIN_HC4_REPLICATE_F32_MODULE_ID, &hc4_rep_valid_args),
        (BUILTIN_HC4_SCALE_SILU_F32_MODULE_ID, &hc4_silu_valid_args),
        (BUILTIN_HC4_GATE_REDUCE_F32_MODULE_ID, &hc4_gred_valid_args),
        (
            BUILTIN_HC4_POST_INJECT_BATCH_F32_MODULE_ID,
            &hc4_pinj_b_valid_args,
        ),
        (BUILTIN_PLE_GATE_VFLAT_F32_MODULE_ID, &ple_gate_valid_args),
        (
            BUILTIN_PLE_DILATED_CONV_ADD_F32_MODULE_ID,
            &ple_conv_valid_args,
        ),
        (BUILTIN_ZERO_F32_MODULE_ID, &zero_valid_args),
        (BUILTIN_GEMM_F32_M4_MODULE_ID, &gemm_f32_m4_valid_args),
        (
            BUILTIN_IQ4_XS_GEMV_Q24_40_F32_MODULE_ID,
            &q4_gemv_valid_args,
        ),
        (
            BUILTIN_Q4_K_GEMV_Q24_40_F32_MODULE_ID,
            &q4_gemv_valid_args,
        ),
        (
            BUILTIN_DP4A_SHORTLIST_GEMM_M4_DSCALE_MODULE_ID,
            &dp4a_shortlist_m4_valid_args,
        ),
        (
            BUILTIN_Q4_SHORTLIST_GEMM_Q24_40_F32_MODULE_ID,
            &q4_shortlist_valid_args,
        ),
        (
            BUILTIN_RHT_TRANSFORM_F32_MODULE_ID,
            &rht_transform_valid_args,
        ),
        (
            BUILTIN_RHT_KV_WRITE_PLANAR_I8_F32_MODULE_ID,
            &rht_kv_write_valid_args,
        ),
        (
            BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID,
            &gqa_rht_valid_args,
        ),
        (
            BUILTIN_FUSED_RESIDUAL_RMSNORM_Q8_1_F32_MODULE_ID,
            &fused_res_rms_q8_valid_args,
        ),
        (
            BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID,
            &gpu_sample_valid_args,
        ),
        (BUILTIN_VIS_GELU_TANH_F32_MODULE_ID, &vis_gelu_valid_args),
        (BUILTIN_VIS_GELU_ERF_F32_MODULE_ID, &vis_gelu_valid_args),
        (
            BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID,
            &vis_bias_add_2d_valid_args,
        ),
        (
            BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID,
            &vis_qkv_split_rope_valid_args,
        ),
        (
            BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
            &vis_mha_batched_valid_args,
        ),
        (
            BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
            &vis_dp4a_gemm_batched_valid_args,
        ),
        (
            BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID,
            &vis_f32_gemm_batched_valid_args,
        ),
    ];
    let cases_2d: &[(&str, &[KernelArg])] = &[
        (
            BUILTIN_VQ165_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
            &vq_2d_gu_valid_args,
        ),
        (
            BUILTIN_I8_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
            &i8_2d_gu_valid_args,
        ),
        (
            BUILTIN_VQ165_2D_DOWN_Q24_40_ADD_MODULE_ID,
            &vq_2d_down_valid_args,
        ),
        (
            BUILTIN_I8_2D_DOWN_Q24_40_ADD_MODULE_ID,
            &i8_2d_down_valid_args,
        ),
        (
            BUILTIN_Q24_40_COMMIT_HIDDEN_F32_MODULE_ID,
            &q24_commit_valid_args,
        ),
        (BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID, &q8_1_valid_args),
        (
            BUILTIN_Q4_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
            &q4_2d_gu_valid_args,
        ),
        (
            BUILTIN_Q4_2D_DOWN_Q24_40_ADD_MODULE_ID,
            &q4_2d_down_valid_args,
        ),
        (
            BUILTIN_DELTANET_CHUNK_M4_F32_MODULE_ID,
            &deltanet_chunk_m4_valid_args,
        ),
        (
            BUILTIN_DELTANET_RMSNORM_GATED_BATCH_F32_MODULE_ID,
            &deltanet_rmsnorm_batch_valid_args,
        ),
        (
            BUILTIN_LM_HEAD_LORA_A_BATCH_F32_MODULE_ID,
            &lora_a_valid_args,
        ),
        (
            BUILTIN_LM_HEAD_LORA_B_ADD_BATCH_F32_MODULE_ID,
            &lora_b_valid_args,
        ),
        (
            BUILTIN_FUSED_SWIGLU_Q8_1_F32_MODULE_ID,
            &fused_swiglu_q8_valid_args,
        ),
    ];
    assert_eq!(cases_1d.len() + cases_2d.len(), BUILTIN_HOT_PTX_MODULES.len());
    for &(module_id, args) in cases_1d {
        let mut spec_2d_grid = KernelLaunchSpec::single_layer_1d(module_id, 2, 32, 0);
        spec_2d_grid.grid_dim = [2, 2, 1];
        assert_eq!(
            cortex.launch_kernel_with_args(&spec_2d_grid, args),
            Err(CortexError::InvalidKernelLaunchConfig),
            "{module_id} must reject 2D grid_dim"
        );

        let mut spec_2d_block = KernelLaunchSpec::single_layer_1d(module_id, 2, 32, 0);
        spec_2d_block.block_dim = [32, 2, 1];
        assert_eq!(
            cortex.launch_kernel_with_args(&spec_2d_block, args),
            Err(CortexError::InvalidKernelLaunchConfig),
            "{module_id} must reject 2D block_dim"
        );

        let spec_overflow = KernelLaunchSpec::single_layer_1d(module_id, 0x1000_0000, 32, 0);
        assert_eq!(
            cortex.launch_kernel_with_args(&spec_overflow, args),
            Err(CortexError::InvalidKernelLaunchConfig),
            "{module_id} must reject grid_dim[0] * block_dim[0] u32 overflow"
        );
    }
    for &(module_id, args) in cases_2d {
        let mut spec_3d_grid = KernelLaunchSpec::single_layer_2d(module_id, 2, 2, 32, 0);
        spec_3d_grid.grid_dim = [2, 2, 2];
        assert_eq!(
            cortex.launch_kernel_with_args(&spec_3d_grid, args),
            Err(CortexError::InvalidKernelLaunchConfig),
            "{module_id} must reject 3D grid_dim"
        );

        let mut spec_2d_block = KernelLaunchSpec::single_layer_2d(module_id, 2, 2, 32, 0);
        spec_2d_block.block_dim = [32, 2, 1];
        assert_eq!(
            cortex.launch_kernel_with_args(&spec_2d_block, args),
            Err(CortexError::InvalidKernelLaunchConfig),
            "{module_id} must reject 2D block_dim"
        );

        let spec_xy_overflow =
            KernelLaunchSpec::single_layer_2d(module_id, 0x1_0000, 0x1_0000, 32, 0);
        assert_eq!(
            cortex.launch_kernel_with_args(&spec_xy_overflow, args),
            Err(CortexError::InvalidKernelLaunchConfig),
            "{module_id} must reject grid_dim[0] * grid_dim[1] u32 overflow"
        );
    }
    cortex.free_device_buffer(buf).expect("free 256B");

    assert_eq!(
        align_up_64(usize::MAX - 10),
        Err(CortexError::InvalidKernelLaunchConfig)
    );

    cortex.free_device_buffer(tiny).expect("free tiny");
}

fn build_hot_image_with_opts(
    model: &ReferenceModelWeights4L,
    use_i8: bool,
    bf16_tail_embed: bool,
    scalar_gate_i8: bool,
) -> Vec<u8> {
    let cfg = &model.config;
    let h = cfg.hidden_dim;
    let i_dim = cfg.intermediate_dim;
    let gqa_attn_dim = cfg.num_heads * cfg.head_dim;
    let gqa_kv_dim = cfg.num_kv_heads * cfg.head_dim;
    let delta_k_dim = cfg.delta_num_k_heads * cfg.delta_head_dim;
    let delta_v_dim = cfg.delta_num_v_heads * cfg.delta_head_dim;
    let delta_qkv_dim = 2 * delta_k_dim + delta_v_dim;
    let delta_v_heads = cfg.delta_num_v_heads;

    let mut b = HotImageBuilder::new();
    let push_lin = |b: &mut HotImageBuilder,
                    l: u16,
                    role: HotTensorRole,
                    eid: u32,
                    r: usize,
                    c: usize,
                    vals: &[f32]| {
        if use_i8 {
            b.push_i8(l, role, eid, r, c, vals);
        } else {
            b.push_f32(l, role, eid, r, c, vals);
        }
    };

    b.push_f32(HOT_LAYER_GLOBAL, HotTensorRole::FinalNorm, 0, 1, h, &model.final_norm);
    push_lin(&mut b, HOT_LAYER_GLOBAL, HotTensorRole::LmHead, 0, cfg.vocab_size, h, &model.lm_head);

    for (l_idx, layer) in model.layers.iter().enumerate() {
        let l = l_idx as u16;
        b.push_f32(l, HotTensorRole::LayerAttnNorm, 0, 1, h, &layer.attn_norm);
        b.push_f32(l, HotTensorRole::LayerPostAttnNorm, 0, 1, h, &layer.post_attn_norm);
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
                push_lin(&mut b, l, HotTensorRole::DeltaInProjQkv, 0, delta_qkv_dim, h, in_proj_qkv);
                b.push_f32(l, HotTensorRole::DeltaConv1d, 0, delta_qkv_dim, cfg.conv_kernel_dim, conv1d_weight);
                push_lin(&mut b, l, HotTensorRole::DeltaInProjZ, 0, delta_v_dim, h, in_proj_z);
                b.push_f32(l, HotTensorRole::DeltaInProjB, 0, delta_v_heads, h, in_proj_b);
                b.push_f32(l, HotTensorRole::DeltaInProjA, 0, delta_v_heads, h, in_proj_a);
                b.push_f32(l, HotTensorRole::DeltaALog, 0, 1, delta_v_heads, a_log);
                b.push_f32(l, HotTensorRole::DeltaDtBias, 0, 1, delta_v_heads, dt_bias);
                b.push_f32(l, HotTensorRole::DeltaGatedNorm, 0, 1, cfg.delta_head_dim, gated_norm);
                push_lin(&mut b, l, HotTensorRole::DeltaOutProj, 0, h, delta_v_dim, out_proj);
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
                push_lin(&mut b, l, HotTensorRole::GqaQProj, 0, gqa_attn_dim, h, q_proj);
                push_lin(&mut b, l, HotTensorRole::GqaQGateProj, 0, gqa_attn_dim, h, q_gate_proj);
                push_lin(&mut b, l, HotTensorRole::GqaKProj, 0, gqa_kv_dim, h, k_proj);
                push_lin(&mut b, l, HotTensorRole::GqaVProj, 0, gqa_kv_dim, h, v_proj);
                b.push_f32(l, HotTensorRole::GqaQNorm, 0, 1, cfg.head_dim, q_norm);
                b.push_f32(l, HotTensorRole::GqaKNorm, 0, 1, cfg.head_dim, k_norm);
                push_lin(&mut b, l, HotTensorRole::GqaOProj, 0, h, gqa_attn_dim, o_proj);
            }
        }
        b.push_f32(l, HotTensorRole::MoeRouterGate, 0, cfg.experts_per_layer, h, &layer.moe_router_gate);
        if let Some(shared) = &layer.shared_expert {
            push_lin(&mut b, l, HotTensorRole::SharedExpertGate, 0, i_dim, h, &shared.gate_proj);
            push_lin(&mut b, l, HotTensorRole::SharedExpertUp, 0, i_dim, h, &shared.up_proj);
            push_lin(&mut b, l, HotTensorRole::SharedExpertDown, 0, h, i_dim, &shared.down_proj);
        }
        if let Some(sg) = &layer.shared_expert_scalar_gate {
            if scalar_gate_i8 {
                b.push_i8(l, HotTensorRole::SharedExpertScalarGate, 0, 1, h, sg);
            } else {
                b.push_f32(l, HotTensorRole::SharedExpertScalarGate, 0, 1, h, sg);
            }
        }
        for (eid, exp) in layer.experts.iter().enumerate() {
            push_lin(&mut b, l, HotTensorRole::HotExpertGate, eid as u32, i_dim, h, &exp.gate_proj);
            push_lin(&mut b, l, HotTensorRole::HotExpertUp, eid as u32, i_dim, h, &exp.up_proj);
            push_lin(&mut b, l, HotTensorRole::HotExpertDown, eid as u32, h, i_dim, &exp.down_proj);
        }
    }
    if bf16_tail_embed {
        b.push_bf16(HOT_LAYER_GLOBAL, HotTensorRole::TokenEmbed, 0, cfg.vocab_size, h, &model.token_embed);
    } else {
        b.push_f32(HOT_LAYER_GLOBAL, HotTensorRole::TokenEmbed, 0, cfg.vocab_size, h, &model.token_embed);
    }
    b.build(cfg)
}

#[test]
fn test_gqa_multi_token_seq10_cuda_and_sim_parity() {
    // Exercises multi-token (seq_len=1..=10 >= 8) causal GQA + GatedDeltaNet on both
    // `open_hot_cortex_auto` (real `CudaDriver` PTX 7.0 on sm_89 when available) and
    // `SimHotCortex`, verifying CTA global memory fences (`membar.cta; bar.sync 0;`)
    // across cross-lane `scores_scratch` writes/reads.
    let cfg = ReferenceModelConfig {
        vocab_size: 32,
        num_layers: 2,
        deltanet_stride: 2, // layer 0 = GatedDeltaNet, layer 1 = GQA
        hidden_dim: 64,
        intermediate_dim: 64,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        rotary_dim: 16,
        delta_num_k_heads: 2,
        delta_num_v_heads: 4,
        delta_head_dim: 32,
        conv_kernel_dim: 4,
        experts_per_layer: 4,
        active_top_k: 2,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
    };
    let mut model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_6CA0);
    for w in &mut model.token_embed {
        *w = bf16_le_to_f32(f32_to_bf16_le(*w));
    }

    let hot_bytes = build_hot_image_from_reference(&model, true, true);
    let mut auto_cortex = open_hot_cortex_auto(false, cfg.num_layers).expect("open auto cortex");
    auto_cortex.wake_p0_if_needed().expect("wake auto P0");
    let mut sim_cortex = SimHotCortex::new(cfg.num_layers).expect("open SimHotCortex");
    sim_cortex.wake_p0_if_needed().expect("wake sim P0");

    let mut rt_auto = HotGpuModelRuntime::load_from_bytes(auto_cortex.as_mut(), &hot_bytes, 16)
        .expect("load auto runtime");
    let mut rt_sim = HotGpuModelRuntime::load_from_bytes(&mut sim_cortex, &hot_bytes, 16)
        .expect("load sim runtime");

    let mut ref_state = ReferenceModelState4L::new(&cfg);
    let tokens = [1u32, 5, 13, 2, 27, 9, 18, 4, 30, 11];
    assert!(tokens.len() >= 8);

    let mut h_auto = vec![0.0f32; cfg.hidden_dim];
    let mut pn_auto = vec![0.0f32; cfg.hidden_dim];
    let mut r_auto = vec![0.0f32; cfg.experts_per_layer];
    let mut sf_auto = vec![0.0f32; cfg.hidden_dim];
    let mut ef_auto = vec![0.0f32; cfg.hidden_dim];
    let mut logits_auto = vec![0.0f32; cfg.vocab_size];

    let mut h_sim = vec![0.0f32; cfg.hidden_dim];
    let mut pn_sim = vec![0.0f32; cfg.hidden_dim];
    let mut r_sim = vec![0.0f32; cfg.experts_per_layer];
    let mut sf_sim = vec![0.0f32; cfg.hidden_dim];
    let mut ef_sim = vec![0.0f32; cfg.hidden_dim];
    let mut logits_sim = vec![0.0f32; cfg.vocab_size];

    for (pos, &tok) in tokens.iter().enumerate() {
        let ref_logits = forward_reference_token_f32(&model, &mut ref_state, tok);

        rt_auto.begin_token_hidden(tok, &mut h_auto).unwrap();
        rt_sim.begin_token_hidden(tok, &mut h_sim).unwrap();

        for l in 0..cfg.num_layers {
            rt_auto
                .run_layer_attention_and_router(
                    auto_cortex.as_mut(),
                    l,
                    pos,
                    &mut h_auto,
                    &mut pn_auto,
                    &mut r_auto,
                    &mut sf_auto,
                )
                .unwrap();
            rt_sim
                .run_layer_attention_and_router(
                    &mut sim_cortex,
                    l,
                    pos,
                    &mut h_sim,
                    &mut pn_sim,
                    &mut r_sim,
                    &mut sf_sim,
                )
                .unwrap();

            let mut moe_auto = sf_auto.clone();
            for (eid, w) in moe_top_k_weights_f32(&r_auto, cfg.active_top_k) {
                rt_auto
                    .run_hot_expert_ffn(auto_cortex.as_mut(), l, eid as u32, &pn_auto, &mut ef_auto)
                    .unwrap();
                for i in 0..cfg.hidden_dim {
                    moe_auto[i] += w * ef_auto[i];
                }
            }
            for i in 0..cfg.hidden_dim {
                h_auto[i] += moe_auto[i];
            }

            let mut moe_sim = sf_sim.clone();
            for (eid, w) in moe_top_k_weights_f32(&r_sim, cfg.active_top_k) {
                rt_sim
                    .run_hot_expert_ffn(&mut sim_cortex, l, eid as u32, &pn_sim, &mut ef_sim)
                    .unwrap();
                for i in 0..cfg.hidden_dim {
                    moe_sim[i] += w * ef_sim[i];
                }
            }
            for i in 0..cfg.hidden_dim {
                h_sim[i] += moe_sim[i];
            }
        }

        rt_auto
            .run_final_lm_head(auto_cortex.as_mut(), &h_auto, &mut logits_auto)
            .unwrap();
        rt_sim
            .run_final_lm_head(&mut sim_cortex, &h_sim, &mut logits_sim)
            .unwrap();

        let max_abs_err = logits_auto
            .iter()
            .zip(logits_sim.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos_hw_sim = cosine_similarity_f32(&logits_auto, &logits_sim);
        let cos_ref = cosine_similarity_f32(&ref_logits, &logits_auto);
        assert!(
            max_abs_err <= 1e-4,
            "pos={pos} backend={:?} max_abs_err {max_abs_err} > 1e-4",
            auto_cortex.backend_kind()
        );
        assert!(
            cos_hw_sim >= 0.999,
            "pos={pos} backend={:?} cosine_sim vs Sim {cos_hw_sim} < 0.999",
            auto_cortex.backend_kind()
        );
        assert!(
            cos_ref >= 0.990,
            "pos={pos} backend={:?} cosine_sim vs FP32 oracle {cos_ref} < 0.990",
            auto_cortex.backend_kind()
        );
    }

    rt_auto.release(auto_cortex.as_mut()).unwrap();
    rt_sim.release(&mut sim_cortex).unwrap();
}

#[test]
fn test_shared_expert_scalar_gate_i8_row_scale_no_scratch_clobber() {
    // Uses `I8RowScale` for `SharedExpertScalarGate` AND `SharedExpert*` with `I != H`
    // (`H = 64`, `I = 32`) so `shared.down` quantizing `act[I]` into `scratch.quant_i8`
    // would corrupt `shared_scalar_gate` if executed before `shared_scalar_gate`.
    let cfg = ReferenceModelConfig {
        vocab_size: 24,
        num_layers: 2,
        deltanet_stride: 2,
        hidden_dim: 64,
        intermediate_dim: 32,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 64,
        rotary_dim: 16,
        delta_num_k_heads: 2,
        delta_num_v_heads: 4,
        delta_head_dim: 32,
        conv_kernel_dim: 4,
        experts_per_layer: 4,
        active_top_k: 2,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
    };
    let mut model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_5C18);
    for w in &mut model.token_embed {
        *w = bf16_le_to_f32(f32_to_bf16_le(*w));
    }
    // Amplify shared_expert_scalar_gate weights so sigmoid(dot(sg, post_norm)) is strongly
    // sensitive to any `quant_i8` corruption (not hovering near 0.5).
    for layer in &mut model.layers {
        if let Some(sg) = layer.shared_expert_scalar_gate.as_mut() {
            for v in sg.iter_mut() {
                *v *= 6.0;
            }
        }
    }

    let hot_bytes = build_hot_image_with_opts(&model, true, true, true);
    let mut auto_cortex = open_hot_cortex_auto(false, cfg.num_layers).expect("open auto cortex");
    auto_cortex.wake_p0_if_needed().expect("wake auto P0");
    let mut sim_cortex = SimHotCortex::new(cfg.num_layers).expect("open SimHotCortex");
    sim_cortex.wake_p0_if_needed().expect("wake sim P0");

    let mut rt_auto = HotGpuModelRuntime::load_from_bytes(auto_cortex.as_mut(), &hot_bytes, 8)
        .expect("load auto runtime");
    let mut rt_sim = HotGpuModelRuntime::load_from_bytes(&mut sim_cortex, &hot_bytes, 8)
        .expect("load sim runtime");

    let mut ref_state = ReferenceModelState4L::new(&cfg);
    let mut h_auto = vec![0.0f32; cfg.hidden_dim];
    let mut pn_auto = vec![0.0f32; cfg.hidden_dim];
    let mut r_auto = vec![0.0f32; cfg.experts_per_layer];
    let mut sf_auto = vec![0.0f32; cfg.hidden_dim];
    let mut ef_auto = vec![0.0f32; cfg.hidden_dim];
    let mut logits_auto = vec![0.0f32; cfg.vocab_size];

    let mut h_sim = vec![0.0f32; cfg.hidden_dim];
    let mut pn_sim = vec![0.0f32; cfg.hidden_dim];
    let mut r_sim = vec![0.0f32; cfg.experts_per_layer];
    let mut sf_sim = vec![0.0f32; cfg.hidden_dim];
    let mut ef_sim = vec![0.0f32; cfg.hidden_dim];
    let mut logits_sim = vec![0.0f32; cfg.vocab_size];

    for (pos, &tok) in [3u32, 14, 7].iter().enumerate() {
        let ref_logits = forward_reference_token_f32(&model, &mut ref_state, tok);
        rt_auto.begin_token_hidden(tok, &mut h_auto).unwrap();
        rt_sim.begin_token_hidden(tok, &mut h_sim).unwrap();

        for l in 0..cfg.num_layers {
            rt_auto
                .run_layer_attention_and_router(
                    auto_cortex.as_mut(),
                    l,
                    pos,
                    &mut h_auto,
                    &mut pn_auto,
                    &mut r_auto,
                    &mut sf_auto,
                )
                .unwrap();
            rt_sim
                .run_layer_attention_and_router(
                    &mut sim_cortex,
                    l,
                    pos,
                    &mut h_sim,
                    &mut pn_sim,
                    &mut r_sim,
                    &mut sf_sim,
                )
                .unwrap();

            // Verify direct FP32 oracle match for `out_shared_ffn` (including scalar gate!)
            let shared = model.layers[l].shared_expert.as_ref().unwrap();
            let sg = model.layers[l].shared_expert_scalar_gate.as_ref().unwrap();
            let sg_dot: f32 = sg.iter().zip(pn_auto.iter()).map(|(a, b)| a * b).sum();
            let sg_scale = 1.0 / (1.0 + (-sg_dot).exp());
            let mut act = vec![0.0f32; cfg.intermediate_dim];
            for r in 0..cfg.intermediate_dim {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..cfg.hidden_dim {
                    g += shared.gate_proj[r * cfg.hidden_dim + c] * pn_auto[c];
                    u += shared.up_proj[r * cfg.hidden_dim + c] * pn_auto[c];
                }
                act[r] = (g / (1.0 + (-g).exp())) * u;
            }
            let mut expected_sf = vec![0.0f32; cfg.hidden_dim];
            for r in 0..cfg.hidden_dim {
                let mut acc = 0.0f32;
                for c in 0..cfg.intermediate_dim {
                    acc += shared.down_proj[r * cfg.intermediate_dim + c] * act[c];
                }
                expected_sf[r] = acc * sg_scale;
            }
            let sf_norm_ref: f32 = expected_sf.iter().map(|v| v * v).sum::<f32>().sqrt();
            let sf_norm_got: f32 = sf_auto.iter().map(|v| v * v).sum::<f32>().sqrt();
            let sf_cos = cosine_similarity_f32(&expected_sf, &sf_auto);
            assert!(sf_cos >= 0.995, "layer={l} pos={pos} shared_ffn cos {sf_cos} < 0.995");
            let rel_norm_err = (sf_norm_got - sf_norm_ref).abs() / sf_norm_ref.max(1e-6);
            assert!(
                rel_norm_err < 0.05,
                "layer={l} pos={pos} I8RowScale scalar gate norm mismatch {rel_norm_err} (got={sf_norm_got}, ref={sf_norm_ref})"
            );

            let sf_hw_sim_err = sf_auto
                .iter()
                .zip(sf_sim.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sf_hw_sim_err <= 1e-4,
                "layer={l} pos={pos} shared_ffn hw vs sim err {sf_hw_sim_err} > 1e-4"
            );

            let mut moe_auto = sf_auto.clone();
            for (eid, w) in moe_top_k_weights_f32(&r_auto, cfg.active_top_k) {
                rt_auto
                    .run_hot_expert_ffn(auto_cortex.as_mut(), l, eid as u32, &pn_auto, &mut ef_auto)
                    .unwrap();
                for i in 0..cfg.hidden_dim {
                    moe_auto[i] += w * ef_auto[i];
                }
            }
            for i in 0..cfg.hidden_dim {
                h_auto[i] += moe_auto[i];
            }

            let mut moe_sim = sf_sim.clone();
            for (eid, w) in moe_top_k_weights_f32(&r_sim, cfg.active_top_k) {
                rt_sim
                    .run_hot_expert_ffn(&mut sim_cortex, l, eid as u32, &pn_sim, &mut ef_sim)
                    .unwrap();
                for i in 0..cfg.hidden_dim {
                    moe_sim[i] += w * ef_sim[i];
                }
            }
            for i in 0..cfg.hidden_dim {
                h_sim[i] += moe_sim[i];
            }
        }

        rt_auto
            .run_final_lm_head(auto_cortex.as_mut(), &h_auto, &mut logits_auto)
            .unwrap();
        rt_sim
            .run_final_lm_head(&mut sim_cortex, &h_sim, &mut logits_sim)
            .unwrap();

        let max_abs_err = logits_auto
            .iter()
            .zip(logits_sim.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let cos_hw_sim = cosine_similarity_f32(&logits_auto, &logits_sim);
        let cos_ref = cosine_similarity_f32(&ref_logits, &logits_auto);
        assert!(max_abs_err <= 1e-4, "pos={pos} max_abs_err {max_abs_err} > 1e-4");
        assert!(cos_hw_sim >= 0.999, "pos={pos} cos_hw_sim {cos_hw_sim} < 0.999");
        assert!(cos_ref >= 0.990, "pos={pos} cos_ref {cos_ref} < 0.990");
    }

    rt_auto.release(auto_cortex.as_mut()).unwrap();
    rt_sim.release(&mut sim_cortex).unwrap();
}

#[test]
fn test_quantize_row_i8_f32_bit_exact_edge_cases() {
    let mut cortex = open_hot_cortex_auto(false, 4).expect("open hot cortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(cortex.as_mut()).expect("load builtin hot kernels");

    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("empty", vec![]),
        ("all_zeros_1", vec![0.0]),
        ("all_zeros_37", vec![0.0; 37]),
        (
            "sub_threshold_le_1e12",
            vec![0.0, 1e-12, -1e-12, 1e-13, -5e-20, -0.0, 9.99e-13],
        ),
        (
            "all_non_finite",
            vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -f32::NAN],
        ),
        (
            "mixed_nan_inf_finite",
            vec![
                f32::NAN,
                127.0,
                f32::INFINITY,
                -63.5,
                f32::NEG_INFINITY,
                0.5,
                -0.5,
                0.49999997,
                -0.49999997,
            ],
        ),
        (
            "exact_half_ties_unit_scale",
            vec![
                127.0,
                -127.0,
                0.5,
                -0.5,
                0.49999997,
                -0.49999997,
                1.5,
                -1.5,
                2.5,
                -2.5,
                126.5,
                -126.5,
                126.49999,
                -126.49999,
                0.0,
                -0.0,
            ],
        ),
        (
            "len_31_nontrivial",
            (0..31)
                .map(|i| ((i as f32) - 15.0) * 0.37125 + 0.013)
                .collect(),
        ),
        (
            "len_32_nontrivial",
            (0..32)
                .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.0625)
                .collect(),
        ),
        (
            "len_33_nontrivial",
            (0..33)
                .map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.125)
                .collect(),
        ),
        (
            "len_517_multi_pass",
            (0..517)
                .map(|i| {
                    if i == 17 {
                        f32::NAN
                    } else if i == 251 {
                        f32::INFINITY
                    } else if i == 409 {
                        f32::NEG_INFINITY
                    } else {
                        (((i * 37 + 11) % 257) as f32 - 128.0) * 0.01953125
                    }
                })
                .collect(),
        ),
    ];

    for (name, input) in cases {
        let len = input.len();
        let mut expected_i8 = vec![0i8; len];
        let expected_scale = quantize_row_symmetric_i8(&input, &mut expected_i8);

        let src_bytes_len = (len * 4).max(64);
        let dst_bytes_len = len.max(64);
        let buf_src = cortex.alloc_device_buffer(src_bytes_len).unwrap();
        let buf_dst = cortex.alloc_device_buffer(dst_bytes_len).unwrap();
        let buf_scale = cortex.alloc_device_buffer(64).unwrap();

        // Pre-poison dst_i8 and scale so fallback zeroing and scale writes are genuinely proven!
        cortex
            .upload_device_buffer(buf_dst, 0, &vec![0xAAu8; dst_bytes_len])
            .unwrap();
        cortex
            .upload_device_buffer(buf_scale, 0, &0xDEAD_BEEFu32.to_le_bytes())
            .unwrap();

        if len > 0 {
            let mut raw_src = vec![0u8; len * 4];
            write_f32_slice_le(&input, &mut raw_src);
            cortex.upload_device_buffer(buf_src, 0, &raw_src).unwrap();
        }

        let spec =
            KernelLaunchSpec::single_layer_1d(BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID, 1, 32, 0);
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: buf_src,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_dst,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_scale,
                byte_offset: 0,
            },
            KernelArg::U32(len as u32),
        ];
        cortex
            .launch_kernel_with_args(&spec, &args)
            .unwrap_or_else(|e| panic!("quantize_row_i8_f32({name}) launch failed: {e}"));

        let mut got_scale_raw = [0u8; 4];
        cortex
            .download_device_buffer(buf_scale, 0, &mut got_scale_raw)
            .unwrap();
        let got_scale = f32::from_le_bytes(got_scale_raw);
        assert_eq!(
            got_scale.to_bits(),
            expected_scale.to_bits(),
            "case={name} backend={:?}: scale bits 0x{:08x} ({got_scale}) != 0x{:08x} ({expected_scale})",
            cortex.backend_kind(),
            got_scale.to_bits(),
            expected_scale.to_bits()
        );

        if len > 0 {
            let mut got_u8 = vec![0u8; len];
            cortex
                .download_device_buffer(buf_dst, 0, &mut got_u8)
                .unwrap();
            let got_i8: Vec<i8> = got_u8.into_iter().map(|b| b as i8).collect();
            assert_eq!(
                got_i8,
                expected_i8,
                "case={name} backend={:?}: quantized i8 mismatch",
                cortex.backend_kind()
            );
        }

        cortex.free_device_buffer(buf_src).unwrap();
        cortex.free_device_buffer(buf_dst).unwrap();
        cortex.free_device_buffer(buf_scale).unwrap();
    }

    // Geometry & bounds guards for `saebyeok_quantize_row_i8_f32`
    let tiny = cortex.alloc_device_buffer(16).unwrap();
    let tiny_arg = KernelArg::DeviceBuffer {
        buffer_id: tiny,
        byte_offset: 0,
    };
    assert_eq!(
        cortex.launch_kernel_with_args(
            &KernelLaunchSpec::single_layer_1d(BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID, 2, 32, 0),
            &[tiny_arg, tiny_arg, tiny_arg, KernelArg::U32(4)],
        ),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert_eq!(
        cortex.launch_kernel_with_args(
            &KernelLaunchSpec::single_layer_1d(BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID, 1, 64, 0),
            &[tiny_arg, tiny_arg, tiny_arg, KernelArg::U32(4)],
        ),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert!(matches!(
        cortex.launch_kernel_with_args(
            &KernelLaunchSpec::single_layer_1d(BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID, 1, 32, 0),
            &[tiny_arg, tiny_arg, tiny_arg, KernelArg::U32(8)],
        ),
        Err(CortexError::DeviceBufferOutOfBounds { .. })
    ));
    assert_eq!(
        cortex.launch_kernel_with_args(
            &KernelLaunchSpec::single_layer_1d(BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID, 1, 32, 0),
            &[
                tiny_arg,
                KernelArg::LayerActIn { layer_idx: 0 },
                tiny_arg,
                KernelArg::U32(4),
            ],
        ),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert_eq!(
        cortex.launch_kernel_with_args(
            &KernelLaunchSpec::single_layer_1d(BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID, 1, 32, 0),
            &[
                tiny_arg,
                tiny_arg,
                KernelArg::U64(0x1000),
                KernelArg::U32(4),
            ],
        ),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    cortex.free_device_buffer(tiny).unwrap();
}

#[test]
fn test_dp4a_gemv_dscale_and_residual_sigmoid_scale_add_parity_and_guards() {
    let mut cortex = open_hot_cortex_auto(false, 4).expect("open hot cortex");
    cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(cortex.as_mut()).expect("load builtin hot kernels");

    // 1. Chained GPU `saebyeok_quantize_row_i8_f32` -> `saebyeok_dp4a_gemv_dscale_f32` (0 host scale readback!)
    let rows = 48usize;
    let cols = 192usize;
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 31 + 17) % 199) as f32 - 99.0) * 0.015625)
        .collect();
    let x_f32: Vec<f32> = (0..cols)
        .map(|c| (((c * 23 + 5) % 151) as f32 - 75.0) * 0.03125)
        .collect();

    let (w_i8, w_scales) = quantize_matrix_symmetric_i8(&w_f32, rows, cols);
    let mut x_i8_ref = vec![0i8; cols];
    let x_scale_ref = quantize_row_symmetric_i8(&x_f32, &mut x_i8_ref);
    let mut expected_gemv = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc: i32 = 0;
        for c in 0..cols {
            acc += i32::from(w_i8[r * cols + c]) * i32::from(x_i8_ref[c]);
        }
        expected_gemv[r] = (acc as f32) * (w_scales[r] * x_scale_ref);
    }

    let buf_w = cortex.alloc_device_buffer(rows * cols).unwrap();
    let buf_ws = cortex.alloc_device_buffer(rows * 4).unwrap();
    let buf_x_f32 = cortex.alloc_device_buffer(cols * 4).unwrap();
    let buf_x_i8 = cortex.alloc_device_buffer(cols).unwrap();
    let buf_x_scale = cortex.alloc_device_buffer(64).unwrap();
    let buf_out = cortex.alloc_device_buffer(rows * 4).unwrap();

    let w_u8: Vec<u8> = w_i8.iter().map(|&v| v as u8).collect();
    let mut ws_raw = vec![0u8; rows * 4];
    write_f32_slice_le(&w_scales, &mut ws_raw);
    let mut x_raw = vec![0u8; cols * 4];
    write_f32_slice_le(&x_f32, &mut x_raw);
    cortex.upload_device_buffer(buf_w, 0, &w_u8).unwrap();
    cortex.upload_device_buffer(buf_ws, 0, &ws_raw).unwrap();
    cortex.upload_device_buffer(buf_x_f32, 0, &x_raw).unwrap();

    cortex
        .launch_kernel_with_args(
            &KernelLaunchSpec::single_layer_1d(BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID, 1, 32, 0),
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: buf_x_f32,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_x_i8,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_x_scale,
                    byte_offset: 0,
                },
                KernelArg::U32(cols as u32),
            ],
        )
        .expect("quantize x");
    cortex
        .launch_kernel_with_args(
            &KernelLaunchSpec::for_dp4a_gemv_dscale(rows as u32, 0),
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: buf_w,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_ws,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_x_i8,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_out,
                    byte_offset: 0,
                },
                KernelArg::U32(rows as u32),
                KernelArg::U32(cols as u32),
                KernelArg::DeviceBuffer {
                    buffer_id: buf_x_scale,
                    byte_offset: 0,
                },
            ],
        )
        .expect("dp4a_gemv_dscale");

    let mut out_raw = vec![0u8; rows * 4];
    cortex.download_device_buffer(buf_out, 0, &mut out_raw).unwrap();
    let mut got_gemv = vec![0.0f32; rows];
    read_f32_slice_le(&out_raw, &mut got_gemv);
    let max_gemv_err = got_gemv
        .iter()
        .zip(expected_gemv.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_gemv_err <= 1e-4,
        "dp4a_gemv_dscale max_abs_err {max_gemv_err} > 1e-4"
    );

    // Bounds & forged-pointer rejection for `saebyeok_dp4a_gemv_dscale_f32`
    assert_eq!(
        cortex.launch_kernel_with_args(
            &KernelLaunchSpec::for_dp4a_gemv_dscale(rows as u32, 0),
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: buf_w,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_ws,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_x_i8,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_out,
                    byte_offset: 0,
                },
                KernelArg::U32(rows as u32),
                KernelArg::U32(cols as u32),
                KernelArg::U64(0xCAFE_BABE),
            ],
        ),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert!(matches!(
        cortex.launch_kernel_with_args(
            &KernelLaunchSpec::for_dp4a_gemv_dscale((rows + 1) as u32, 0),
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: buf_w,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_ws,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_x_i8,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_out,
                    byte_offset: 0,
                },
                KernelArg::U32((rows + 1) as u32),
                KernelArg::U32(cols as u32),
                KernelArg::DeviceBuffer {
                    buffer_id: buf_x_scale,
                    byte_offset: 0,
                },
            ],
        ),
        Err(CortexError::DeviceBufferOutOfBounds { .. })
    ));

    // 2. `saebyeok_residual_sigmoid_scale_add_f32` numerical parity across gate regimes + guards
    let vec_len = 137usize;
    let dst_init: Vec<f32> = (0..vec_len).map(|i| (i as f32) * 0.125 - 4.0).collect();
    let src_vals: Vec<f32> = (0..vec_len).map(|i| ((i % 19) as f32 - 9.0) * 0.25).collect();
    let buf_dst = cortex.alloc_device_buffer(vec_len * 4).unwrap();
    let buf_src = cortex.alloc_device_buffer(vec_len * 4).unwrap();
    let buf_gate = cortex.alloc_device_buffer(64).unwrap();

    let mut dst_raw = vec![0u8; vec_len * 4];
    let mut src_raw = vec![0u8; vec_len * 4];
    write_f32_slice_le(&src_vals, &mut src_raw);
    cortex.upload_device_buffer(buf_src, 0, &src_raw).unwrap();

    for &g in &[-50.0f32, -3.75, 0.0, 2.25, 50.0] {
        write_f32_slice_le(&dst_init, &mut dst_raw);
        cortex.upload_device_buffer(buf_dst, 0, &dst_raw).unwrap();
        cortex
            .upload_device_buffer(buf_gate, 0, &g.to_le_bytes())
            .unwrap();

        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_RESIDUAL_SIGMOID_SCALE_ADD_F32_MODULE_ID,
            (vec_len as u32).div_ceil(128),
            128,
            0,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: buf_dst,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_src,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_gate,
                byte_offset: 0,
            },
            KernelArg::U32(vec_len as u32),
        ];
        cortex
            .launch_kernel_with_args(&spec, &args)
            .expect("residual_sigmoid_scale_add");

        let mut got_raw = vec![0u8; vec_len * 4];
        cortex.download_device_buffer(buf_dst, 0, &mut got_raw).unwrap();
        let mut got_vec = vec![0.0f32; vec_len];
        read_f32_slice_le(&got_raw, &mut got_vec);

        let scale = 1.0 / (1.0 + (-g).exp());
        let max_err = got_vec
            .iter()
            .enumerate()
            .map(|(i, &v)| (v - (dst_init[i] + scale * src_vals[i])).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err <= 1e-5,
            "residual_sigmoid_scale_add g={g} max_err {max_err} > 1e-5"
        );
    }

    // Reject writing dst into read-only LayerActIn and OOB len
    let bad_sig_spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_RESIDUAL_SIGMOID_SCALE_ADD_F32_MODULE_ID,
        2,
        128,
        0,
    );
    assert_eq!(
        cortex.launch_kernel_with_args(
            &bad_sig_spec,
            &[
                KernelArg::LayerActIn { layer_idx: 0 },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_src,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_gate,
                    byte_offset: 0,
                },
                KernelArg::U32(vec_len as u32),
            ],
        ),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert!(matches!(
        cortex.launch_kernel_with_args(
            &bad_sig_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: buf_dst,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_src,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_gate,
                    byte_offset: 0,
                },
                KernelArg::U32((vec_len + 1) as u32),
            ],
        ),
        Err(CortexError::DeviceBufferOutOfBounds { .. })
    ));

    cortex.free_device_buffer(buf_w).unwrap();
    cortex.free_device_buffer(buf_ws).unwrap();
    cortex.free_device_buffer(buf_x_f32).unwrap();
    cortex.free_device_buffer(buf_x_i8).unwrap();
    cortex.free_device_buffer(buf_x_scale).unwrap();
    cortex.free_device_buffer(buf_out).unwrap();
    cortex.free_device_buffer(buf_dst).unwrap();
    cortex.free_device_buffer(buf_src).unwrap();
    cortex.free_device_buffer(buf_gate).unwrap();
}

#[test]
fn test_vram_resident_pipeline_multi_layer_legacy_parity() {
    let cfg = ReferenceModelConfig {
        vocab_size: 32,
        num_layers: 4,
        deltanet_stride: 4, // layers 0..2 DeltaNet, layer 3 GQA
        hidden_dim: 64,
        intermediate_dim: 48, // I != H to stress separate post_norm_i8 vs quant_i8
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 64,
        rotary_dim: 16,
        delta_num_k_heads: 2,
        delta_num_v_heads: 4,
        delta_head_dim: 32,
        conv_kernel_dim: 4,
        experts_per_layer: 4,
        active_top_k: 2,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
    };
    let mut model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_F107);
    for w in &mut model.token_embed {
        *w = bf16_le_to_f32(f32_to_bf16_le(*w));
    }
    for layer in &mut model.layers {
        if let Some(sg) = layer.shared_expert_scalar_gate.as_mut() {
            for v in sg.iter_mut() {
                *v *= 5.0;
            }
        }
    }

    let hot_bytes = build_hot_image_with_opts(&model, true, true, true);
    let mut legacy_cortex = open_hot_cortex_auto(false, cfg.num_layers).unwrap();
    legacy_cortex.wake_p0_if_needed().unwrap();
    let mut res_cortex = open_hot_cortex_auto(false, cfg.num_layers).unwrap();
    res_cortex.wake_p0_if_needed().unwrap();

    let mut rt_legacy =
        HotGpuModelRuntime::load_from_bytes(legacy_cortex.as_mut(), &hot_bytes, 16).unwrap();
    let mut rt_res =
        HotGpuModelRuntime::load_from_bytes(res_cortex.as_mut(), &hot_bytes, 16).unwrap();

    // Verify ScratchOffsets contiguity & non-aliasing invariants!
    assert_eq!(rt_res.scratch.post_norm % 64, 0);
    assert_eq!(
        rt_res.scratch.router,
        rt_res.scratch.post_norm + cfg.hidden_dim * 4
    );
    assert_eq!(
        rt_res.scratch.rope_sin,
        rt_res.scratch.rope_cos + (cfg.rotary_dim / 2) * 4
    );
    assert_ne!(rt_res.scratch.post_norm_i8, rt_res.scratch.quant_i8);
    assert_ne!(rt_res.scratch.post_norm_scale, rt_res.scratch.quant_scale);
    assert!(
        rt_res.host_byte_scratch.len() >= (cfg.hidden_dim + cfg.experts_per_layer) * 4
    );

    let mut h_leg = vec![0.0f32; cfg.hidden_dim];
    let mut pn_leg = vec![0.0f32; cfg.hidden_dim];
    let mut r_leg = vec![0.0f32; cfg.experts_per_layer];
    let mut sf_leg = vec![0.0f32; cfg.hidden_dim];
    let mut ef_leg = vec![0.0f32; cfg.hidden_dim];
    let mut logits_leg = vec![0.0f32; cfg.vocab_size];

    let mut h_res_in = vec![0.0f32; cfg.hidden_dim];
    let mut pn_res = vec![0.0f32; cfg.hidden_dim];
    let mut r_res = vec![0.0f32; cfg.experts_per_layer];
    let mut logits_res = vec![0.0f32; cfg.vocab_size];

    let act_bytes = res_cortex.layer_activation_bytes();
    let mut dma_slot = vec![0u8; act_bytes];

    for (pos, &(tok, pos_thw)) in [
        (2u32, [0u32, 0, 0]),
        (9u32, [1u32, 2, 3]),
        (17u32, [2u32, 4, 1]),
    ]
    .iter()
    .enumerate()
    {
        rt_legacy.begin_token_hidden(tok, &mut h_leg).unwrap();
        rt_res.begin_token_hidden(tok, &mut h_res_in).unwrap();
        rt_res
            .begin_token_on_device(res_cortex.as_mut(), &h_res_in, pos_thw)
            .unwrap();

        for l in 0..cfg.num_layers {
            // Legacy path
            rt_legacy
                .run_layer_attention_and_router_with_pos_thw(
                    legacy_cortex.as_mut(),
                    l,
                    pos,
                    pos_thw,
                    &mut h_leg,
                    &mut pn_leg,
                    &mut r_leg,
                    &mut sf_leg,
                )
                .unwrap();
            let top_k_leg = moe_top_k_weights_f32(&r_leg, cfg.active_top_k);
            let mut moe_leg = sf_leg.clone();
            for &(eid, w) in &top_k_leg {
                rt_legacy
                    .run_hot_expert_ffn(
                        legacy_cortex.as_mut(),
                        l,
                        eid as u32,
                        &pn_leg,
                        &mut ef_leg,
                    )
                    .unwrap();
                for i in 0..cfg.hidden_dim {
                    moe_leg[i] += w * ef_leg[i];
                }
            }

            // Synthetic cold-expert delta added via LayerActIn (even layers) or host delta (odd layers)
            let cold_delta: Vec<f32> = (0..cfg.hidden_dim)
                .map(|i| (((l * 13 + pos * 7 + i * 5) % 41) as f32 - 20.0) * 0.004)
                .collect();
            let cold_scale = 0.35f32;
            for i in 0..cfg.hidden_dim {
                h_leg[i] += moe_leg[i] + cold_scale * cold_delta[i];
            }

            // New VRAM-resident pipeline
            rt_res
                .run_layer_pre_moe_on_device(
                    res_cortex.as_mut(),
                    l,
                    pos,
                    &mut pn_res,
                    &mut r_res,
                )
                .unwrap();
            let top_k_res = moe_top_k_weights_f32(&r_res, cfg.active_top_k);
            assert_eq!(top_k_res.len(), top_k_leg.len());
            for &(eid, w) in &top_k_res {
                rt_res
                    .enqueue_hot_expert_ffn_accum_on_device(
                        res_cortex.as_mut(),
                        l,
                        eid as u32,
                        w,
                    )
                    .unwrap();
            }

            if l % 2 == 0 {
                dma_slot.fill(0);
                write_f32_slice_le(&cold_delta, &mut dma_slot[..cfg.hidden_dim * 4]);
                res_cortex
                    .submit_layer_activation_dma(l, &dma_slot)
                    .unwrap();
                rt_res
                    .enqueue_add_layer_act_in_to_hidden(res_cortex.as_mut(), l, cold_scale)
                    .unwrap();
            } else {
                rt_res
                    .add_host_delta_to_hidden_on_device(
                        res_cortex.as_mut(),
                        l,
                        &cold_delta,
                        cold_scale,
                    )
                    .unwrap();
            }
        }

        rt_legacy
            .run_final_lm_head(legacy_cortex.as_mut(), &h_leg, &mut logits_leg)
            .unwrap();
        rt_res
            .run_final_lm_head_on_device(res_cortex.as_mut(), &mut logits_res)
            .unwrap();

        let max_abs_diff = logits_leg
            .iter()
            .zip(logits_res.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_diff <= 1e-5,
            "pos={pos} backend={:?} VRAM-resident vs legacy max_abs_diff {max_abs_diff} > 1e-5",
            res_cortex.backend_kind()
        );
    }

    // Fail-closed guard for `enqueue_add_layer_act_in_to_hidden` on out-of-range layer & small act_bytes
    assert_eq!(
        rt_res.enqueue_add_layer_act_in_to_hidden(res_cortex.as_mut(), cfg.num_layers, 1.0),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    let mut small_cortex =
        SimHotCortex::with_config(CortexPipelineConfig::new(cfg.num_layers, 128).unwrap())
            .unwrap();
    small_cortex.wake_p0_if_needed().unwrap();
    let mut rt_small =
        HotGpuModelRuntime::load_from_bytes(&mut small_cortex, &hot_bytes, 8).unwrap();
    // hidden_dim * 4 = 256 B > layer_activation_bytes (128 B) -> MUST fail closed!
    assert_eq!(
        rt_small.enqueue_add_layer_act_in_to_hidden(&mut small_cortex, 0, 1.0),
        Err(CortexError::InvalidKernelLaunchConfig)
    );

    rt_small.release(&mut small_cortex).unwrap();
    rt_legacy.release(legacy_cortex.as_mut()).unwrap();
    rt_res.release(res_cortex.as_mut()).unwrap();
}

#[test]
fn test_dp4a_gemv_dscale_v4_128bit_fast_path_and_non16_fallback_parity() {
    let mut cortex = open_hot_cortex_auto(false, 4).expect("open hot cortex");
    let _ = cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(cortex.as_mut()).expect("load builtin hot kernels");

    // Verify 8-warp/block (`256` threads) launch spec for RTX 4070 SUPER SM occupancy.
    let spec_check = KernelLaunchSpec::for_dp4a_gemv_dscale(17, 0);
    assert_eq!(spec_check.block_dim, [256, 1, 1]);
    assert_eq!(spec_check.grid_dim, [3, 1, 1]);
    let ptx_text = core::str::from_utf8(&DP4A_GEMV_DSCALE_PTX[..DP4A_GEMV_DSCALE_PTX.len() - 1])
        .expect("UTF-8 PTX");
    assert!(ptx_text.contains("ld.global.v4.u32"));
    assert!(ptx_text.contains("ld.global.nc.v4.u32"));
    assert!(ptx_text.contains("L_col_v4_loop:"));
    assert!(ptx_text.contains("L_scalar4_entry:"));

    // Exercise BOTH 128-bit `v4.u32` aligned fast path (`cols = 256, 2048`), non-16-multiple
    // fallback (`cols = 12, 20`), and non-16B-aligned pointer fallback (`act_byte_off = 4`).
    for &(rows, cols, act_byte_off) in &[
        (19usize, 256usize, 0usize),
        (17usize, 2048usize, 0usize),
        (13usize, 12usize, 0usize),
        (15usize, 20usize, 0usize),
        (9usize, 256usize, 4usize),
    ] {
        let mut weights_i8 = vec![0i8; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                weights_i8[r * cols + c] =
                    (((r * 37 + c * 19 + 7) % 251) as i32 - 125) as i8;
            }
        }
        let mut x_i8 = vec![0i8; cols];
        for (c, slot) in x_i8.iter_mut().enumerate() {
            *slot = (((c * 29 + 13) % 241) as i32 - 120) as i8;
        }
        let row_scales: Vec<f32> = (0..rows)
            .map(|r| 0.0078125 * (1.0 + (r % 11) as f32 * 0.0625))
            .collect();
        let act_scale = 0.0234375f32;

        let mut expected = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc: i32 = 0;
            for c in 0..cols {
                acc = acc.wrapping_add(
                    i32::from(weights_i8[r * cols + c]) * i32::from(x_i8[c]),
                );
            }
            expected[r] = (acc as f32) * (row_scales[r] * act_scale);
        }

        let w_bytes: Vec<u8> = weights_i8.iter().map(|&v| v as u8).collect();
        let mut x_bytes = vec![0u8; act_byte_off + cols];
        for (dst, &v) in x_bytes[act_byte_off..].iter_mut().zip(x_i8.iter()) {
            *dst = v as u8;
        }
        let mut s_bytes = vec![0u8; rows * 4];
        write_f32_slice_le(&row_scales, &mut s_bytes);

        let buf_w = cortex.alloc_device_buffer(w_bytes.len()).unwrap();
        let buf_s = cortex.alloc_device_buffer(s_bytes.len()).unwrap();
        let buf_x = cortex.alloc_device_buffer(x_bytes.len()).unwrap();
        let buf_out = cortex.alloc_device_buffer(rows * 4).unwrap();
        let buf_as = cortex.alloc_device_buffer(4).unwrap();
        cortex.upload_device_buffer(buf_w, 0, &w_bytes).unwrap();
        cortex.upload_device_buffer(buf_s, 0, &s_bytes).unwrap();
        cortex.upload_device_buffer(buf_x, 0, &x_bytes).unwrap();
        cortex
            .upload_device_buffer(buf_as, 0, &act_scale.to_le_bytes())
            .unwrap();

        let spec = KernelLaunchSpec::for_dp4a_gemv_dscale(rows as u32, 0);
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: buf_w,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_s,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_x,
                byte_offset: act_byte_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_out,
                byte_offset: 0,
            },
            KernelArg::U32(rows as u32),
            KernelArg::U32(cols as u32),
            KernelArg::DeviceBuffer {
                buffer_id: buf_as,
                byte_offset: 0,
            },
        ];
        cortex
            .launch_kernel_with_args(&spec, &args)
            .expect("launch saebyeok_dp4a_gemv_dscale_f32");

        let mut out_raw = vec![0u8; rows * 4];
        cortex.download_device_buffer(buf_out, 0, &mut out_raw).unwrap();
        let mut got = vec![0.0f32; rows];
        read_f32_slice_le(&out_raw, &mut got);

        let max_abs_diff = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_diff <= 1e-4,
            "rows={rows} cols={cols} act_off={act_byte_off} backend={:?} max_abs_diff={max_abs_diff}",
            cortex.backend_kind()
        );

        cortex.free_device_buffer(buf_w).unwrap();
        cortex.free_device_buffer(buf_s).unwrap();
        cortex.free_device_buffer(buf_x).unwrap();
        cortex.free_device_buffer(buf_out).unwrap();
        cortex.free_device_buffer(buf_as).unwrap();
    }
}

fn build_synthetic_vqff_slice(
    hidden_dim: usize,
    intermediate_dim: usize,
    seed: u64,
) -> (Vec<u8>, ColdExpertVqFfnHeader) {
    use saebyeok_core::{vq165_pack_row_into, vq165_packed_row_bytes};

    let hdr = ColdExpertVqFfnHeader::canonical_layout(
        hidden_dim as u32,
        intermediate_dim as u32,
    )
    .expect("canonical VQFF layout");
    let mut buf = vec![0u8; hdr.total_payload_bytes as usize];
    buf[0..64].copy_from_slice(&hdr.to_le_bytes());

    let fill_matrix = |buf: &mut [u8],
                       packed_off: usize,
                       cb_off: usize,
                       scales_off: usize,
                       rows: usize,
                       cols: usize,
                       salt: u64| {
        let row_b = vq165_packed_row_bytes(cols);
        let mut idx_row = vec![0u8; cols];
        for r in 0..rows {
            for c in 0..cols {
                let h = ((r as u64)
                    .wrapping_mul(131)
                    .wrapping_add((c as u64).wrapping_mul(17))
                    .wrapping_add(seed)
                    .wrapping_add(salt))
                    & 0x3F;
                idx_row[c] = h as u8;
            }
            let start = packed_off + r * row_b;
            vq165_pack_row_into(&idx_row, cols, &mut buf[start..start + row_b]);
        }
        for k in 0..64 {
            let centroid = (((k as i32 * 5 + (salt as i32) * 3) % 241) - 120) as i8;
            buf[cb_off + k] = centroid as u8;
        }
        for r in 0..rows {
            let s = 0.0005f32 * (1.0 + ((r + salt as usize) % 9) as f32 * 0.125);
            let off = scales_off + r * 4;
            buf[off..off + 4].copy_from_slice(&s.to_le_bytes());
        }
    };

    fill_matrix(
        &mut buf,
        hdr.gate_packed_offset as usize,
        hdr.gate_codebook_offset as usize,
        hdr.gate_scales_offset as usize,
        intermediate_dim,
        hidden_dim,
        1,
    );
    fill_matrix(
        &mut buf,
        hdr.up_packed_offset as usize,
        hdr.up_codebook_offset as usize,
        hdr.up_scales_offset as usize,
        intermediate_dim,
        hidden_dim,
        2,
    );
    fill_matrix(
        &mut buf,
        hdr.down_packed_offset as usize,
        hdr.down_codebook_offset as usize,
        hdr.down_scales_offset as usize,
        hidden_dim,
        intermediate_dim,
        3,
    );
    let validated = validate_cold_expert_vq_ffn_slice(&buf).expect("valid synthetic VQFF");
    assert_eq!(validated, hdr);
    (buf, hdr)
}

fn eval_cpu_vqff_swiglu_reference(
    vqff: &[u8],
    hdr: &ColdExpertVqFfnHeader,
    post_norm: &[f32],
) -> Vec<f32> {
    use saebyeok_core::{vq165_dot_packed_scalar_i32, vq165_packed_row_bytes};

    let h = hdr.hidden_dim as usize;
    let i_dim = hdr.intermediate_dim as usize;
    let mut x_i8 = vec![0i8; h];
    let act_scale = quantize_row_symmetric_i8(&post_norm[..h], &mut x_i8);

    let run_gemv = |packed_off: usize,
                    cb_off: usize,
                    scales_off: usize,
                    rows: usize,
                    cols: usize,
                    in_i8: &[i8],
                    in_scale: f32|
     -> Vec<f32> {
        let row_b = vq165_packed_row_bytes(cols);
        let mut cb = [0i8; 64];
        for k in 0..64 {
            cb[k] = vqff[cb_off + k] as i8;
        }
        let mut out = vec![0.0f32; rows];
        for r in 0..rows {
            let row_w = &vqff[packed_off + r * row_b..packed_off + (r + 1) * row_b];
            let dot = vq165_dot_packed_scalar_i32(row_w, &cb, in_i8);
            let s_off = scales_off + r * 4;
            let rs = f32::from_le_bytes([
                vqff[s_off],
                vqff[s_off + 1],
                vqff[s_off + 2],
                vqff[s_off + 3],
            ]);
            out[r] = ((dot as f32) * rs) * in_scale;
        }
        out
    };

    let gate = run_gemv(
        hdr.gate_packed_offset as usize,
        hdr.gate_codebook_offset as usize,
        hdr.gate_scales_offset as usize,
        i_dim,
        h,
        &x_i8,
        act_scale,
    );
    let up = run_gemv(
        hdr.up_packed_offset as usize,
        hdr.up_codebook_offset as usize,
        hdr.up_scales_offset as usize,
        i_dim,
        h,
        &x_i8,
        act_scale,
    );
    let mut act = vec![0.0f32; i_dim];
    for k in 0..i_dim {
        act[k] = saebyeok_core::vq165_swiglu_elem_f32(gate[k], up[k]);
    }
    let mut act_q = vec![0i8; i_dim];
    let act_q_scale = quantize_row_symmetric_i8(&act, &mut act_q);
    run_gemv(
        hdr.down_packed_offset as usize,
        hdr.down_codebook_offset as usize,
        hdr.down_scales_offset as usize,
        h,
        i_dim,
        &act_q,
        act_q_scale,
    )
}

#[test]
fn test_vq165_gemv_dscale_ptx_parity_and_gpu_vq_expert_cache_lfu() {
    use saebyeok_core::{
        vq165_dot_packed_scalar_i32, vq165_pack_row_into, vq165_packed_row_bytes,
    };

    // Part 1: Direct `saebyeok_vq165_gemv_dscale_f32` parity across cols=256, 512, 2048.
    let mut cortex = open_hot_cortex_auto(false, 4).expect("open hot cortex");
    let _ = cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(cortex.as_mut()).expect("load builtin hot kernels");

    let vq_ptx = core::str::from_utf8(&VQ165_GEMV_DSCALE_PTX[..VQ165_GEMV_DSCALE_PTX.len() - 1])
        .expect("UTF-8 VQ PTX");
    assert_eq!(*VQ165_GEMV_DSCALE_PTX.last().unwrap(), 0u8);
    assert!(
        vq_ptx.contains(".shared .align 4 .u32 s_cb[2048];"),
        "VQ165 PTX must declare 8 KiB zero-bank-conflict s_cb[2048]"
    );
    assert!(
        vq_ptx.contains("ld.global.u32")
            && vq_ptx.contains("ld.global.nc.u32")
            && vq_ptx.contains("dp4a.s32.s32"),
        "VQ165 PTX must use coalesced u32 loads + dp4a.s32.s32"
    );
    let bar_pos = vq_ptx.find("bar.sync 0;").expect("bar.sync 0 in VQ165 PTX");
    let oob_pos = vq_ptx
        .find("setp.ge.u32 %p1, %r9, %r1;")
        .expect("row OOB guard in VQ165 PTX");
    assert!(
        bar_pos < oob_pos,
        "VQ165 bar.sync 0 MUST occur before any per-warp row-bounds early exit"
    );

    let dp4a_s32 = |a: u32, b: u32, acc: i32| -> i32 {
        let mut sum = acc;
        for k in 0..4u32 {
            let ab = ((a >> (k * 8)) & 0xFF) as u8 as i8;
            let bb = ((b >> (k * 8)) & 0xFF) as u8 as i8;
            sum = sum.wrapping_add(i32::from(ab) * i32::from(bb));
        }
        sum
    };
    let sim_u32_dp4a_warp_row = |row_packed: &[u8], cb_u8: &[u8], acts_u8: &[u8], cols: usize| -> i32 {
        let mut s_cb = [0u32; 2048];
        for k in 0..2048usize {
            s_cb[k] = u32::from(cb_u8[k >> 5]);
        }
        let num_blocks = cols >> 8;
        let mut warp_sum = 0i32;
        for lane_id in 0..32usize {
            let sub = lane_id & 15;
            let g = sub * 4;
            let half = lane_id >> 4;
            let mut acc = 0i32;
            let mut my_blk = half;
            while my_blk < num_blocks {
                let w_off = my_blk * 192 + g;
                let x_off = my_blk * 256 + g;
                let read_u32 = |buf: &[u8], off: usize| -> u32 {
                    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
                };
                let b0 = read_u32(row_packed, w_off);
                let b1 = read_u32(row_packed, w_off + 64);
                let b2 = read_u32(row_packed, w_off + 128);
                let x0 = read_u32(acts_u8, x_off);
                let x1 = read_u32(acts_u8, x_off + 64);
                let x2 = read_u32(acts_u8, x_off + 128);
                let x3 = read_u32(acts_u8, x_off + 192);

                let lookup = |code: u32| -> u32 {
                    let idx = ((code as usize) << 5) | lane_id;
                    // Verify bank index == lane_id (zero bank conflicts across warp).
                    assert_eq!(idx & 31, lane_id);
                    s_cb[idx]
                };

                let mut w0 = 0u32;
                let mut w1 = 0u32;
                let mut w2 = 0u32;
                let mut w3 = 0u32;
                for k in 0..4u32 {
                    let sh = k * 8;
                    let c0 = (b0 >> sh) & 63;
                    let c1 = ((b0 >> (sh + 6)) & 3) | (((b1 >> sh) & 15) << 2);
                    let c2 = ((b1 >> (sh + 4)) & 15) | (((b2 >> sh) & 3) << 4);
                    let c3 = (b2 >> (sh + 2)) & 63;
                    w0 |= lookup(c0) << sh;
                    w1 |= lookup(c1) << sh;
                    w2 |= lookup(c2) << sh;
                    w3 |= lookup(c3) << sh;
                }
                acc = dp4a_s32(w0, x0, acc);
                acc = dp4a_s32(w1, x1, acc);
                acc = dp4a_s32(w2, x2, acc);
                acc = dp4a_s32(w3, x3, acc);
                my_blk += 2;
            }
            warp_sum = warp_sum.wrapping_add(acc);
        }
        warp_sum
    };

    for &(rows, cols) in &[
        (13usize, 256usize),
        (19usize, 512usize),
        (9usize, 768usize),
        (11usize, 2048usize),
    ] {
        let row_b = vq165_packed_row_bytes(cols);
        let mut packed = vec![0u8; rows * row_b];
        let mut idx_row = vec![0u8; cols];
        for r in 0..rows {
            for c in 0..cols {
                idx_row[c] = ((r * 29 + c * 13 + 7) & 0x3F) as u8;
            }
            vq165_pack_row_into(&idx_row, cols, &mut packed[r * row_b..(r + 1) * row_b]);
        }
        let mut cb = [0i8; 64];
        for (k, slot) in cb.iter_mut().enumerate() {
            *slot = (((k as i32 * 7 + 11) % 241) - 120) as i8;
        }
        let cb_u8: Vec<u8> = cb.iter().map(|&v| v as u8).collect();
        let row_scales: Vec<f32> = (0..rows)
            .map(|r| 0.00390625 * (1.0 + (r % 7) as f32 * 0.125))
            .collect();
        let mut s_bytes = vec![0u8; rows * 4];
        write_f32_slice_le(&row_scales, &mut s_bytes);
        let acts_i8: Vec<i8> = (0..cols)
            .map(|c| (((c * 17 + 5) % 239) as i32 - 119) as i8)
            .collect();
        let acts_u8: Vec<u8> = acts_i8.iter().map(|&v| v as u8).collect();
        let act_scale = 0.015625f32;

        let mut expected = vec![0.0f32; rows];
        for r in 0..rows {
            let row_slice = &packed[r * row_b..(r + 1) * row_b];
            let dot = vq165_dot_packed_scalar_i32(row_slice, &cb, &acts_i8);
            let dot_dp4a = sim_u32_dp4a_warp_row(row_slice, &cb_u8, &acts_u8, cols);
            assert_eq!(
                dot_dp4a, dot,
                "u32+dp4a warp mirror mismatch at rows={rows} cols={cols} r={r}"
            );
            expected[r] = (dot as f32) * (row_scales[r] * act_scale);
        }

        let buf_w = cortex.alloc_device_buffer(packed.len()).unwrap();
        let buf_cb = cortex.alloc_device_buffer(64).unwrap();
        let buf_s = cortex.alloc_device_buffer(s_bytes.len()).unwrap();
        let buf_x = cortex.alloc_device_buffer(acts_u8.len()).unwrap();
        let buf_out = cortex.alloc_device_buffer(rows * 4).unwrap();
        let buf_as = cortex.alloc_device_buffer(4).unwrap();

        cortex.upload_device_buffer(buf_w, 0, &packed).unwrap();
        cortex.upload_device_buffer(buf_cb, 0, &cb_u8).unwrap();
        cortex.upload_device_buffer(buf_s, 0, &s_bytes).unwrap();
        cortex.upload_device_buffer(buf_x, 0, &acts_u8).unwrap();
        cortex
            .upload_device_buffer(buf_as, 0, &act_scale.to_le_bytes())
            .unwrap();

        let spec = KernelLaunchSpec::for_vq165_gemv_dscale(rows as u32, 0);
        assert_eq!(spec.block_dim, [256, 1, 1]);
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: buf_w,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_cb,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_s,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_x,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_out,
                byte_offset: 0,
            },
            KernelArg::U32(rows as u32),
            KernelArg::U32(cols as u32),
            KernelArg::DeviceBuffer {
                buffer_id: buf_as,
                byte_offset: 0,
            },
        ];
        cortex
            .launch_kernel_with_args(&spec, &args)
            .expect("launch saebyeok_vq165_gemv_dscale_f32");

        let mut out_raw = vec![0u8; rows * 4];
        cortex.download_device_buffer(buf_out, 0, &mut out_raw).unwrap();
        let mut got = vec![0.0f32; rows];
        read_f32_slice_le(&out_raw, &mut got);

        let max_abs_diff = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_abs_diff, 0.0,
            "VQ165 GEMV rows={rows} cols={cols} backend={:?} max_abs_diff={max_abs_diff} != 0.0",
            cortex.backend_kind()
        );

        // Non-256-multiple cols MUST fail closed!
        let mut bad_args = args;
        bad_args[6] = KernelArg::U32(128);
        assert_eq!(
            cortex.launch_kernel_with_args(&spec, &bad_args),
            Err(CortexError::InvalidKernelLaunchConfig)
        );

        cortex.free_device_buffer(buf_w).unwrap();
        cortex.free_device_buffer(buf_cb).unwrap();
        cortex.free_device_buffer(buf_s).unwrap();
        cortex.free_device_buffer(buf_x).unwrap();
        cortex.free_device_buffer(buf_out).unwrap();
        cortex.free_device_buffer(buf_as).unwrap();
    }

    // Part 2: `GpuVqExpertCache` LFU promotion/eviction + deferred shared expert + end-to-end
    // VQFF SwiGLU FFN parity (`hidden_dim = 256, intermediate_dim = 256`).
    let cfg = ReferenceModelConfig {
        vocab_size: 32,
        num_layers: 2,
        deltanet_stride: 2,
        hidden_dim: 256,
        intermediate_dim: 256,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        rotary_dim: 16,
        delta_num_k_heads: 2,
        delta_num_v_heads: 4,
        delta_head_dim: 64,
        conv_kernel_dim: 4,
        experts_per_layer: 6,
        active_top_k: 2,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
    };
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_B204);
    // Build DHHOT002 image with ONLY expert 0 hot (experts 1..5 are cold candidates).
    let mut b = HotImageBuilder::new();
    b.push_f32(HOT_LAYER_GLOBAL, HotTensorRole::FinalNorm, 0, 1, cfg.hidden_dim, &model.final_norm);
    b.push_i8(HOT_LAYER_GLOBAL, HotTensorRole::LmHead, 0, cfg.vocab_size, cfg.hidden_dim, &model.lm_head);
    for (l_idx, layer) in model.layers.iter().enumerate() {
        let l = l_idx as u16;
        b.push_f32(l, HotTensorRole::LayerAttnNorm, 0, 1, cfg.hidden_dim, &layer.attn_norm);
        b.push_f32(l, HotTensorRole::LayerPostAttnNorm, 0, 1, cfg.hidden_dim, &layer.post_attn_norm);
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
                b.push_i8(l, HotTensorRole::DeltaInProjQkv, 0, cfg.delta_conv_dim(), cfg.hidden_dim, in_proj_qkv);
                b.push_f32(l, HotTensorRole::DeltaConv1d, 0, cfg.delta_conv_dim(), cfg.conv_kernel_dim, conv1d_weight);
                b.push_i8(l, HotTensorRole::DeltaInProjZ, 0, cfg.delta_value_dim(), cfg.hidden_dim, in_proj_z);
                b.push_f32(l, HotTensorRole::DeltaInProjB, 0, cfg.delta_num_v_heads, cfg.hidden_dim, in_proj_b);
                b.push_f32(l, HotTensorRole::DeltaInProjA, 0, cfg.delta_num_v_heads, cfg.hidden_dim, in_proj_a);
                b.push_f32(l, HotTensorRole::DeltaALog, 0, 1, cfg.delta_num_v_heads, a_log);
                b.push_f32(l, HotTensorRole::DeltaDtBias, 0, 1, cfg.delta_num_v_heads, dt_bias);
                b.push_f32(l, HotTensorRole::DeltaGatedNorm, 0, 1, cfg.delta_head_dim, gated_norm);
                b.push_i8(l, HotTensorRole::DeltaOutProj, 0, cfg.hidden_dim, cfg.delta_value_dim(), out_proj);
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
                b.push_i8(l, HotTensorRole::GqaQProj, 0, cfg.gqa_attn_dim(), cfg.hidden_dim, q_proj);
                b.push_i8(l, HotTensorRole::GqaQGateProj, 0, cfg.gqa_attn_dim(), cfg.hidden_dim, q_gate_proj);
                b.push_i8(l, HotTensorRole::GqaKProj, 0, cfg.gqa_kv_dim(), cfg.hidden_dim, k_proj);
                b.push_i8(l, HotTensorRole::GqaVProj, 0, cfg.gqa_kv_dim(), cfg.hidden_dim, v_proj);
                b.push_f32(l, HotTensorRole::GqaQNorm, 0, 1, cfg.head_dim, q_norm);
                b.push_f32(l, HotTensorRole::GqaKNorm, 0, 1, cfg.head_dim, k_norm);
                b.push_i8(l, HotTensorRole::GqaOProj, 0, cfg.hidden_dim, cfg.gqa_attn_dim(), o_proj);
            }
        }
        // Keep router F32 and shared F32 so `layers[l].need_post_norm_i8` is ONLY triggered by
        // `vq_cache_slots_per_layer() > 0` on layer 1 (no hot experts on layer 1)!
        b.push_f32(l, HotTensorRole::MoeRouterGate, 0, cfg.experts_per_layer, cfg.hidden_dim, &layer.moe_router_gate);
        if let Some(shared) = &layer.shared_expert {
            b.push_f32(l, HotTensorRole::SharedExpertGate, 0, cfg.intermediate_dim, cfg.hidden_dim, &shared.gate_proj);
            b.push_f32(l, HotTensorRole::SharedExpertUp, 0, cfg.intermediate_dim, cfg.hidden_dim, &shared.up_proj);
            b.push_f32(l, HotTensorRole::SharedExpertDown, 0, cfg.hidden_dim, cfg.intermediate_dim, &shared.down_proj);
        }
        if let Some(sg) = &layer.shared_expert_scalar_gate {
            b.push_f32(l, HotTensorRole::SharedExpertScalarGate, 0, 1, cfg.hidden_dim, sg);
        }
        if l_idx == 0 {
            let exp0 = &layer.experts[0];
            b.push_i8(l, HotTensorRole::HotExpertGate, 0, cfg.intermediate_dim, cfg.hidden_dim, &exp0.gate_proj);
            b.push_i8(l, HotTensorRole::HotExpertUp, 0, cfg.intermediate_dim, cfg.hidden_dim, &exp0.up_proj);
            b.push_i8(l, HotTensorRole::HotExpertDown, 0, cfg.hidden_dim, cfg.intermediate_dim, &exp0.down_proj);
        }
    }
    b.push_bf16(HOT_LAYER_GLOBAL, HotTensorRole::TokenEmbed, 0, cfg.vocab_size, cfg.hidden_dim, &model.token_embed);
    let hot_bytes = b.build(&cfg);

    let (vq1, hdr1) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 101);
    let (vq2, _hdr2) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 202);
    let (vq3, hdr3) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 303);
    let slice_bytes = vq1.len();

    let mut rt = HotGpuModelRuntime::load_from_bytes(cortex.as_mut(), &hot_bytes, 8).unwrap();
    // Tiny budget (< 1 slot/layer) disables cache cleanly (`Ok(0)`).
    assert_eq!(
        rt.init_vq_expert_cache(cortex.as_mut(), slice_bytes, slice_bytes, 0)
            .unwrap(),
        0
    );
    assert_eq!(rt.vq_cache_slots_per_layer(), 0);
    assert!(!rt.should_promote_vq_expert(0, 1, 10));

    // Allocate exactly 2 slots per layer (`2 layers * 2 slots * aligned_slice`).
    let stride = align_up_64(slice_bytes).unwrap();
    let slots = rt
        .init_vq_expert_cache(cortex.as_mut(), slice_bytes, cfg.num_layers * 2 * stride, 0)
        .unwrap();
    assert_eq!(slots, 2);
    assert_eq!(rt.vq_cache_slots_per_layer(), 2);

    // Hot expert 0 in layer 0 MUST NOT be promoted into VQ cache.
    assert!(rt.has_hot_expert(0, 0));
    assert!(!rt.should_promote_vq_expert(0, 0, 999));

    // Fill both slots of layer 0: expert 1 (hits=2) and expert 2 (hits=5).
    assert!(rt.should_promote_vq_expert(0, 1, 2));
    assert!(rt
        .upload_vq_expert_to_cache(cortex.as_mut(), 0, 1, &vq1, 2)
        .unwrap());
    assert!(rt.has_cached_vq_expert(0, 1));
    assert!(!rt.should_promote_vq_expert(0, 1, 100));

    assert!(rt.should_promote_vq_expert(0, 2, 5));
    assert!(rt
        .upload_vq_expert_to_cache(cortex.as_mut(), 0, 2, &vq2, 5)
        .unwrap());
    assert!(rt.has_cached_vq_expert(0, 2));

    // Cache full (min_slot_hits = 2): hysteresis rejects candidate_hits <= 3, accepts >= 4!
    assert!(!rt.should_promote_vq_expert(0, 3, 2));
    assert!(!rt.should_promote_vq_expert(0, 3, 3));
    assert!(rt.should_promote_vq_expert(0, 3, 4));
    // Record 4 route hits for expert 3 and promote -> MUST evict expert 1 (hits=2 < hits=5)!
    for expected_hit in 1..=4u32 {
        assert_eq!(rt.record_expert_route_hit(0, 3), expected_hit);
    }
    assert!(rt
        .upload_vq_expert_to_cache(cortex.as_mut(), 0, 3, &vq3, 4)
        .unwrap());
    assert!(!rt.has_cached_vq_expert(0, 1), "LFU victim expert 1 must be evicted");
    assert!(rt.has_cached_vq_expert(0, 2));
    assert!(rt.has_cached_vq_expert(0, 3));

    // Also upload expert 1 into layer 1 (where `layers[1].need_post_norm_i8` was false!)
    assert!(rt
        .upload_vq_expert_to_cache(cortex.as_mut(), 1, 1, &vq1, 1)
        .unwrap());

    // Compare two identical runtimes:
    // - `rt` runs `run_layer_attn_and_router_on_device` + `enqueue_shared_expert_on_device` +
    //   `enqueue_cached_vq_expert_ffn_accum_on_device`
    // - `rt_ref` runs `run_layer_pre_moe_on_device` + CPU `VQFF` reference via `add_host_delta_to_hidden_on_device`
    let mut cortex_ref = open_hot_cortex_auto(false, 4).unwrap();
    let _ = cortex_ref.wake_p0_if_needed().unwrap();
    let mut rt_ref =
        HotGpuModelRuntime::load_from_bytes(cortex_ref.as_mut(), &hot_bytes, 8).unwrap();

    let mut h_in = vec![0.0f32; cfg.hidden_dim];
    rt.begin_token_hidden(3, &mut h_in).unwrap();
    rt.begin_token_on_device(cortex.as_mut(), &h_in, [0, 0, 0])
        .unwrap();
    rt_ref
        .begin_token_on_device(cortex_ref.as_mut(), &h_in, [0, 0, 0])
        .unwrap();

    let mut pn_gpu = vec![0.0f32; cfg.hidden_dim];
    let mut r_gpu = vec![0.0f32; cfg.experts_per_layer];
    let mut pn_ref = vec![0.0f32; cfg.hidden_dim];
    let mut r_ref = vec![0.0f32; cfg.experts_per_layer];

    for (l, &(eid, ref vq_bytes, ref vq_hdr, weight)) in [
        (3u32, vq3, hdr3, 0.625f32),
        (1u32, vq1, hdr1, 0.375f32),
    ]
    .iter()
    .enumerate()
    {
        rt.run_layer_attn_and_router_on_device(
            cortex.as_mut(),
            l,
            0,
            &mut pn_gpu,
            &mut r_gpu,
        )
        .unwrap();
        rt.enqueue_shared_expert_on_device(cortex.as_mut(), l)
            .unwrap();
        rt.enqueue_cached_vq_expert_ffn_accum_on_device(cortex.as_mut(), l, eid, weight)
            .unwrap();

        rt_ref
            .run_layer_pre_moe_on_device(cortex_ref.as_mut(), l, 0, &mut pn_ref, &mut r_ref)
            .unwrap();
        let cpu_vq_ffn = eval_cpu_vqff_swiglu_reference(vq_bytes, vq_hdr, &pn_ref);
        rt_ref
            .add_host_delta_to_hidden_on_device(cortex_ref.as_mut(), l, &cpu_vq_ffn, weight)
            .unwrap();
    }

    let mut logits_gpu = vec![0.0f32; cfg.vocab_size];
    let mut logits_ref = vec![0.0f32; cfg.vocab_size];
    rt.run_final_lm_head_on_device(cortex.as_mut(), &mut logits_gpu)
        .unwrap();
    rt_ref
        .run_final_lm_head_on_device(cortex_ref.as_mut(), &mut logits_ref)
        .unwrap();

    let max_abs_diff = logits_gpu
        .iter()
        .zip(logits_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs_diff <= 1e-5,
        "GpuVqExpertCache + decoupled shared expert vs CPU VQFF max_abs_diff={max_abs_diff} > 1e-5"
    );

    rt.release(cortex.as_mut()).unwrap();
    rt_ref.release(cortex_ref.as_mut()).unwrap();
}

#[test]
fn test_logits_argmax_stats_f32_ties_mask_edge_cases_and_runtime_greedy() {
    let mut cortex = open_hot_cortex_auto(false, 4).expect("open hot cortex");
    let _ = cortex.wake_p0_if_needed().expect("wake P0");
    load_builtin_hot_kernels(cortex.as_mut()).expect("load builtin hot kernels");

    let run_kernel = |cortex: &mut dyn HotCortexPort,
                      logits: &[f32],
                      mask: &[u8]|
     -> (u32, f32, f32, u32) {
        let vocab = logits.len();
        let mut logits_raw = vec![0u8; vocab * 4];
        write_f32_slice_le(logits, &mut logits_raw);
        let buf_l = cortex.alloc_device_buffer(logits_raw.len()).unwrap();
        let buf_m = cortex.alloc_device_buffer(mask.len()).unwrap();
        let buf_o = cortex.alloc_device_buffer(16).unwrap();
        cortex.upload_device_buffer(buf_l, 0, &logits_raw).unwrap();
        cortex.upload_device_buffer(buf_m, 0, mask).unwrap();

        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_LOGITS_ARGMAX_STATS_F32_MODULE_ID,
            1,
            256,
            0,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: buf_l,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_m,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_o,
                byte_offset: 0,
            },
            KernelArg::U32(vocab as u32),
        ];
        cortex.launch_kernel_with_args(&spec, &args).unwrap();
        let mut out_raw = [0u8; 16];
        cortex.download_device_buffer(buf_o, 0, &mut out_raw).unwrap();
        cortex.free_device_buffer(buf_l).unwrap();
        cortex.free_device_buffer(buf_m).unwrap();
        cortex.free_device_buffer(buf_o).unwrap();
        (
            u32::from_le_bytes([out_raw[0], out_raw[1], out_raw[2], out_raw[3]]),
            f32::from_le_bytes([out_raw[4], out_raw[5], out_raw[6], out_raw[7]]),
            f32::from_le_bytes([out_raw[8], out_raw[9], out_raw[10], out_raw[11]]),
            u32::from_le_bytes([out_raw[12], out_raw[13], out_raw[14], out_raw[15]]),
        )
    };

    // 1. Multi-stride vocab (`517 > 256`) with masked higher logit, exact tie across different
    //    warps (`idx 73` vs `idx 401`), non-finite NaN/+Inf/-Inf entries, and extreme negative.
    let vocab = 517usize;
    let mut logits: Vec<f32> = (0..vocab)
        .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) * 0.08)
        .collect();
    let mut mask = vec![1u8; vocab];
    logits[10] = 99.0; // masked out!
    mask[10] = 0;
    logits[20] = f32::NAN;
    logits[21] = f32::INFINITY;
    logits[22] = f32::NEG_INFINITY;
    logits[30] = -1.0e30; // extreme negative finite logit (must not corrupt sum_diff_exp!)
    logits[73] = 7.25; // exact tie winner (lowest index!)
    logits[401] = 7.25; // exact tie loser (higher index in different stride/warp)

    let (got_idx, got_prob, got_ent, got_cnt) = run_kernel(cortex.as_mut(), &logits, &mask);

    // Exact f64 CPU golden reference
    let mut ref_max = f64::NEG_INFINITY;
    let mut ref_idx = u32::MAX;
    let mut ref_cnt = 0u32;
    for (i, (&m, &v)) in mask.iter().zip(logits.iter()).enumerate() {
        if m != 0 && v.is_finite() {
            ref_cnt += 1;
            let vf = f64::from(v);
            if vf > ref_max || (vf == ref_max && (i as u32) < ref_idx) {
                ref_max = vf;
                ref_idx = i as u32;
            }
        }
    }
    let mut sum_exp = 0.0f64;
    let mut sum_dexp = 0.0f64;
    for (&m, &v) in mask.iter().zip(logits.iter()) {
        if m != 0 && v.is_finite() {
            let d = ref_max - f64::from(v);
            let e = (-d).exp();
            sum_exp += e;
            sum_dexp += d * e;
        }
    }
    let ref_prob = (1.0 / sum_exp) as f32;
    let ref_h = sum_exp.ln() + sum_dexp / sum_exp;
    let ref_ent = (ref_h / f64::from(ref_cnt).ln().max(1e-9)).clamp(0.0, 1.0) as f32;

    assert_eq!(got_idx, 73, "lowest-index tie-break failed");
    assert_eq!(got_idx, ref_idx);
    assert_eq!(got_cnt, ref_cnt);
    assert!(
        (got_prob - ref_prob).abs() <= 1e-4,
        "top1_prob mismatch: got={got_prob} ref={ref_prob}"
    );
    assert!(
        (got_ent - ref_ent).abs() <= 1e-4,
        "norm_entropy mismatch: got={got_ent} ref={ref_ent}"
    );

    // 2. Edge case: finite_count == 0 -> [0, 1.0, 0.0, 0]
    let (idx0, prob0, ent0, cnt0) = run_kernel(
        cortex.as_mut(),
        &[f32::NAN, 5.0, f32::INFINITY, -2.0],
        &[1, 0, 1, 0],
    );
    assert_eq!((idx0, prob0, ent0, cnt0), (0, 1.0, 0.0, 0));

    // 3. Edge case: finite_count == 1 -> [idx, 1.0, 0.0, 1]
    let (idx1, prob1, ent1, cnt1) = run_kernel(
        cortex.as_mut(),
        &[10.0, f32::NAN, -4.5, 20.0],
        &[0, 1, 1, 0],
    );
    assert_eq!((idx1, prob1, ent1, cnt1), (2, 1.0, 0.0, 1));

    // 4. End-to-end `HotGpuModelRuntime::upload_valid_vocab_mask` +
    //    `run_final_lm_head_greedy_stats_on_device` vs `run_final_lm_head_on_device`.
    let cfg = ReferenceModelConfig {
        vocab_size: 48,
        num_layers: 2,
        deltanet_stride: 2,
        hidden_dim: 64,
        intermediate_dim: 64,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 64,
        rotary_dim: 16,
        delta_num_k_heads: 2,
        delta_num_v_heads: 4,
        delta_head_dim: 32,
        conv_kernel_dim: 4,
        experts_per_layer: 4,
        active_top_k: 2,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
    };
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_A865);
    let hot_bytes = build_hot_image_from_reference(&model, true, true);
    let mut rt = HotGpuModelRuntime::load_from_bytes(cortex.as_mut(), &hot_bytes, 8).unwrap();

    let mut h = vec![0.0f32; cfg.hidden_dim];
    rt.begin_token_hidden(5, &mut h).unwrap();
    rt.begin_token_on_device(cortex.as_mut(), &h, [0, 0, 0])
        .unwrap();
    let mut full_logits = vec![0.0f32; cfg.vocab_size];
    rt.run_final_lm_head_on_device(cortex.as_mut(), &mut full_logits)
        .unwrap();

    // Default all-valid mask (before calling `upload_valid_vocab_mask`)
    let (unmasked_idx, unmasked_prob, unmasked_ent) = rt
        .run_final_lm_head_greedy_stats_on_device(cortex.as_mut())
        .unwrap();
    let expected_unmasked_idx = full_logits
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| {
            a.total_cmp(b).then_with(|| ib.cmp(ia))
        })
        .unwrap()
        .0 as u32;
    assert_eq!(unmasked_idx, expected_unmasked_idx);
    assert!(unmasked_prob > 0.0 && unmasked_prob <= 1.0);
    assert!((0.0..=1.0).contains(&unmasked_ent));

    // Mask out the unmasked argmax token and verify greedy stats pick the next-best valid token!
    let mut valid_mask = vec![true; cfg.vocab_size];
    valid_mask[expected_unmasked_idx as usize] = false;
    rt.upload_valid_vocab_mask(cortex.as_mut(), &valid_mask)
        .unwrap();
    let (masked_idx, _, _) = rt
        .run_final_lm_head_greedy_stats_on_device(cortex.as_mut())
        .unwrap();
    assert_ne!(masked_idx, expected_unmasked_idx);
    let expected_masked_idx = full_logits
        .iter()
        .enumerate()
        .filter(|(i, _)| valid_mask[*i])
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .unwrap()
        .0 as u32;
    assert_eq!(masked_idx, expected_masked_idx);

    rt.release(cortex.as_mut()).unwrap();
}

#[test]
fn test_vq_expert_cache_non_256_bypass_headroom_clamping_and_failed_upload_clear() {
    // 1. Non-256-multiple model (`hidden_dim = 64, intermediate_dim = 128`) MUST cleanly
    //    bypass GPU VQ cache (`Ok(0)`) and complete full forward inference without error.
    let mut cortex_small = open_hot_cortex_auto(true, 4).expect("open SimHotCortex");
    let _ = cortex_small.wake_p0_if_needed().expect("wake P0");
    let cfg_small = ReferenceModelConfig {
        vocab_size: 32,
        num_layers: 2,
        deltanet_stride: 2,
        hidden_dim: 64,
        intermediate_dim: 128,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 32,
        rotary_dim: 8,
        delta_num_k_heads: 2,
        delta_num_v_heads: 4,
        delta_head_dim: 16,
        conv_kernel_dim: 4,
        experts_per_layer: 4,
        active_top_k: 2,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
    };
    let model_small = ReferenceModelWeights4L::new_synthetic(cfg_small, 0x2026_B301);
    let hot_small = build_hot_image_from_reference(&model_small, true, true);
    let mut rt_small =
        HotGpuModelRuntime::load_from_bytes(cortex_small.as_mut(), &hot_small, 8).unwrap();

    let slots_small = rt_small
        .init_vq_expert_cache(cortex_small.as_mut(), 4096, 64 * 1024 * 1024, 0)
        .expect("non-256-multiple init_vq_expert_cache returns Ok(0)");
    assert_eq!(slots_small, 0);
    assert_eq!(rt_small.vq_cache_slots_per_layer(), 0);
    assert!(!rt_small.should_promote_vq_expert(0, 1, 10));

    let mut h_in = vec![0.0f32; cfg_small.hidden_dim];
    rt_small.begin_token_hidden(2, &mut h_in).unwrap();
    rt_small
        .begin_token_on_device(cortex_small.as_mut(), &h_in, [0, 0, 0])
        .unwrap();
    let mut pn = vec![0.0f32; cfg_small.hidden_dim];
    let mut router = vec![0.0f32; cfg_small.experts_per_layer];
    for l in 0..cfg_small.num_layers {
        rt_small
            .run_layer_attn_and_router_on_device(
                cortex_small.as_mut(),
                l,
                0,
                &mut pn,
                &mut router,
            )
            .unwrap();
        rt_small
            .enqueue_shared_expert_on_device(cortex_small.as_mut(), l)
            .unwrap();
    }
    let mut logits = vec![0.0f32; cfg_small.vocab_size];
    rt_small
        .run_final_lm_head_on_device(cortex_small.as_mut(), &mut logits)
        .unwrap();
    assert!(logits.iter().all(|v| v.is_finite()));
    rt_small.release(cortex_small.as_mut()).unwrap();

    // 2. Headroom clamping on `SimFallback` + Nit Fix 1 (victim metadata cleared BEFORE upload).
    let mut sim = open_hot_cortex_auto(true, 4).expect("open SimHotCortex");
    assert_eq!(sim.backend_kind(), CortexBackendKind::SimFallback);
    let _ = sim.wake_p0_if_needed().expect("wake P0");
    let cfg_256 = ReferenceModelConfig {
        vocab_size: 32,
        num_layers: 2,
        deltanet_stride: 2,
        hidden_dim: 256,
        intermediate_dim: 256,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        rotary_dim: 16,
        delta_num_k_heads: 2,
        delta_num_v_heads: 4,
        delta_head_dim: 64,
        conv_kernel_dim: 4,
        experts_per_layer: 6,
        active_top_k: 2,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
    };
    let model_256 = ReferenceModelWeights4L::new_synthetic(cfg_256, 0x2026_B302);
    let hot_256 = build_hot_image_from_reference(&model_256, true, true);
    let mut rt_256 =
        HotGpuModelRuntime::load_from_bytes(sim.as_mut(), &hot_256, 8).unwrap();

    let (vq1, _) = build_synthetic_vqff_slice(cfg_256.hidden_dim, cfg_256.intermediate_dim, 11);
    let (vq2, _) = build_synthetic_vqff_slice(cfg_256.hidden_dim, cfg_256.intermediate_dim, 22);
    let slice_bytes = vq1.len();
    let stride = align_up_64(slice_bytes).unwrap();
    let max_3_slots = cfg_256.num_layers * 3 * stride;

    // No headroom subtraction -> 3 slots/layer.
    assert_eq!(
        rt_256
            .init_vq_expert_cache(sim.as_mut(), slice_bytes, max_3_slots, 0)
            .unwrap(),
        3
    );
    // Subtracting 2 slots' worth of headroom -> clamped to 1 slot/layer.
    assert_eq!(
        rt_256
            .init_vq_expert_cache(
                sim.as_mut(),
                slice_bytes,
                max_3_slots,
                (cfg_256.num_layers * 2 * stride) as u64,
            )
            .unwrap(),
        1
    );
    // Subtracting full budget (or u64::MAX) -> saturates cleanly to 0 slots/layer.
    assert_eq!(
        rt_256
            .init_vq_expert_cache(sim.as_mut(), slice_bytes, max_3_slots, max_3_slots as u64)
            .unwrap(),
        0
    );
    assert_eq!(
        rt_256
            .init_vq_expert_cache(sim.as_mut(), slice_bytes, max_3_slots, u64::MAX)
            .unwrap(),
        0
    );

    // Allocate 1 slot/layer, populate expert 1, then force upload failure via DeepSleep:
    // stale victim metadata (expert 1) MUST be cleared before upload fails!
    assert_eq!(
        rt_256
            .init_vq_expert_cache(sim.as_mut(), slice_bytes, cfg_256.num_layers * stride, 0)
            .unwrap(),
        1
    );
    assert!(rt_256
        .upload_vq_expert_to_cache(sim.as_mut(), 0, 1, &vq1, 3)
        .unwrap());
    assert!(rt_256.has_cached_vq_expert(0, 1));

    let _ = sim.evaluate_power_transition(2400.0, false, 1800.0).unwrap();
    assert_eq!(
        rt_256.upload_vq_expert_to_cache(sim.as_mut(), 0, 2, &vq2, 9),
        Err(CortexError::P0WakeKickRequiredBeforeDma)
    );
    assert!(
        !rt_256.has_cached_vq_expert(0, 1),
        "victim metadata must be invalidated before upload_device_buffer so failed upload leaves no stale slot"
    );
    assert!(!rt_256.has_cached_vq_expert(0, 2));

    let _ = sim.wake_p0_if_needed().unwrap();
    assert!(rt_256
        .upload_vq_expert_to_cache(sim.as_mut(), 0, 2, &vq2, 9)
        .unwrap());
    assert!(rt_256.has_cached_vq_expert(0, 2));
    rt_256.release(sim.as_mut()).unwrap();
}

fn make_256_test_config(num_layers: usize, deltanet_stride: usize) -> ReferenceModelConfig {
    ReferenceModelConfig {
        vocab_size: 48,
        num_layers,
        deltanet_stride,
        hidden_dim: 256,
        intermediate_dim: 256,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        rotary_dim: 16,
        delta_num_k_heads: 2,
        delta_num_v_heads: 4,
        delta_head_dim: 64,
        conv_kernel_dim: 4,
        experts_per_layer: 8,
        active_top_k: 4,
        rms_eps: 1e-6,
        rope_theta: 10_000_000.0,
    }
}

#[test]
fn test_elastic_chunked_vq_cache_shrink_grow_oom_and_victim_preclear() {
    let mut sim = SimHotCortex::new(4).expect("open SimHotCortex");
    let _ = sim.wake_p0_if_needed().expect("wake P0");
    let cfg = make_256_test_config(2, 2);
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_E101);
    let hot = build_hot_image_from_reference(&model, true, true);
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot, 16).unwrap();

    let (vq0, _) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 10);
    let (vq1, _) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 20);
    let (vq2, _) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 30);
    let (vq3, _) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 40);
    let (vq4, _) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 50);
    let slice_bytes = vq0.len();
    let stride = align_up_64(slice_bytes).unwrap();
    let chunk_bytes = stride * 2; // 2 global slots per chunk on SimFallback

    let base_alloc_bytes = sim.live_allocated_bytes();
    // Initialize with 2 chunks -> 4 global slots.
    let cap = rt
        .init_elastic_vq_expert_cache(&mut sim, slice_bytes, chunk_bytes, 2)
        .unwrap();
    assert_eq!(cap, 4);
    assert_eq!(rt.vq_cache_active_chunks(), 2);
    assert_eq!(rt.vq_cache_slots_per_chunk(), 2);
    assert_eq!(rt.vq_cache_global_capacity(), 4);
    assert_eq!(sim.live_allocated_bytes(), base_alloc_bytes + 2 * chunk_bytes);

    // Fill all 4 global slots across both layers (slot 0,1 in chunk 0; slot 2,3 in chunk 1).
    assert_eq!(rt.vq_cache_find_min_freq_victim(), Some((0, 0)));
    assert!(rt
        .evict_or_upload_vq_expert_global(&mut sim, 0, 1, &vq0, 10, None)
        .unwrap());
    assert!(rt
        .evict_or_upload_vq_expert_global(&mut sim, 0, 2, &vq1, 4, None)
        .unwrap());
    assert!(rt
        .evict_or_upload_vq_expert_global(&mut sim, 1, 3, &vq2, 7, None)
        .unwrap());
    assert!(rt
        .evict_or_upload_vq_expert_global(&mut sim, 1, 4, &vq3, 2, None)
        .unwrap());
    assert!(rt.has_cached_vq_expert(0, 1));
    assert!(rt.has_cached_vq_expert(0, 2));
    assert!(rt.has_cached_vq_expert(1, 3));
    assert!(rt.has_cached_vq_expert(1, 4));
    // Lowest frequency across all 4 slots is slot 3 (freq = 2).
    assert_eq!(rt.vq_cache_find_min_freq_victim(), Some((3, 2)));

    // 1-turn shrink from 2 chunks -> 1 chunk MUST release physical VRAM immediately
    // (`free_device_buffer`) and clear `lookup_slot` for slots 2 and 3!
    let shrunk_cap = rt.resize_vq_expert_cache_chunks(&mut sim, 1).unwrap();
    assert_eq!(shrunk_cap, 2);
    assert_eq!(rt.vq_cache_active_chunks(), 1);
    assert_eq!(rt.vq_cache_global_capacity(), 2);
    assert_eq!(sim.live_allocated_bytes(), base_alloc_bytes + chunk_bytes);
    assert!(rt.has_cached_vq_expert(0, 1));
    assert!(rt.has_cached_vq_expert(0, 2));
    assert!(!rt.has_cached_vq_expert(1, 3));
    assert!(!rt.has_cached_vq_expert(1, 4));
    assert_eq!(rt.vq_cache_find_min_freq_victim(), Some((1, 4)));

    // Simulate tight OOM limit allowing ONLY 1 additional chunk (total 2 chunks), then ask to grow to 5:
    // MUST gracefully clamp at 2 chunks without panicking or corrupting chunk 0!
    sim.set_simulated_alloc_limit_bytes(Some(base_alloc_bytes + 2 * chunk_bytes));
    let clamped_cap = rt.resize_vq_expert_cache_chunks(&mut sim, 5).unwrap();
    assert_eq!(clamped_cap, 4);
    assert_eq!(rt.vq_cache_active_chunks(), 2);
    assert_eq!(sim.live_allocated_bytes(), base_alloc_bytes + 2 * chunk_bytes);
    assert!(rt.has_cached_vq_expert(0, 1));
    assert!(rt.has_cached_vq_expert(0, 2));
    // Empty slot 2 is found first by `vq_cache_find_min_freq_victim`.
    assert_eq!(rt.vq_cache_find_min_freq_victim(), Some((2, 0)));
    sim.set_simulated_alloc_limit_bytes(None);

    // Victim metadata pre-clear guard: force upload failure in DeepSleep targeting victim slot 1;
    // old occupant (0, 2) MUST be invalidated BEFORE upload fails!
    let _ = sim.evaluate_power_transition(2400.0, false, 1800.0).unwrap();
    assert_eq!(
        rt.evict_or_upload_vq_expert_global(&mut sim, 1, 5, &vq4, 9, Some(1)),
        Err(CortexError::P0WakeKickRequiredBeforeDma)
    );
    assert!(
        !rt.has_cached_vq_expert(0, 2),
        "victim lookup_slot and metadata must be cleared BEFORE upload_device_buffer"
    );
    assert!(!rt.has_cached_vq_expert(1, 5));

    let _ = sim.wake_p0_if_needed().unwrap();
    assert!(rt
        .evict_or_upload_vq_expert_global(&mut sim, 1, 5, &vq4, 9, Some(1))
        .unwrap());
    assert!(rt.has_cached_vq_expert(1, 5));

    // Shrink all the way to 0 chunks -> full physical VRAM release back to base_alloc_bytes!
    assert_eq!(rt.resize_vq_expert_cache_chunks(&mut sim, 0).unwrap(), 0);
    assert_eq!(rt.vq_cache_active_chunks(), 0);
    assert_eq!(sim.live_allocated_bytes(), base_alloc_bytes);
    assert!(!rt.has_cached_vq_expert(0, 1));
    assert!(!rt.has_cached_vq_expert(1, 5));

    rt.release(&mut sim).unwrap();
    assert_eq!(sim.live_allocated_bytes(), 0);
}

#[test]
fn test_q24_40_zero_chunk_vs_full_chunk_bit_exact_zero_ulp_parity() {
    // 1. Verify Q24.40 clamped outlier golden vector exactness (`±1e9`, `±1e7`, `NaN`, `Inf`).
    let split_a_gpu = [10_000_000.0f32, 10_000_000.0, -10_000_000.0];
    let split_a_cpu = [
        1_000_000_000.0f32,
        -1_000_000_000.0,
        25.0,
        f32::NAN,
        f32::INFINITY,
    ];
    let split_b_gpu = [-1_000_000_000.0f32, 25.0, 10_000_000.0, -10_000_000.0];
    let split_b_cpu = [1_000_000_000.0f32, 10_000_000.0, f32::NEG_INFINITY];
    let sum_a: i64 = split_a_gpu
        .iter()
        .chain(split_a_cpu.iter())
        .map(|&v| f32_to_q24_40_clamped(v))
        .fold(0i64, i64::wrapping_add);
    let sum_b: i64 = split_b_gpu
        .iter()
        .chain(split_b_cpu.iter())
        .map(|&v| f32_to_q24_40_clamped(v))
        .fold(0i64, i64::wrapping_add);
    assert_eq!(sum_a, 576_488_240_094_117_888i64);
    assert_eq!(sum_a, sum_b);
    assert_eq!(q24_40_to_f32(sum_a), 524_313.0f32);

    // 2. End-to-end 0-chunk (all host Q24.40) vs full-chunk (all GPU 2D VQ165 Q24.40) vs
    //    reversed-order mixed split -> MUST produce 0 ULP BIT-EXACT identical hidden vectors!
    let cfg = make_256_test_config(2, 2);
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_E202);
    // Only experts 0..2 are static hot experts; experts 2..8 are true cold VQFF experts.
    let hot = build_hot_image_with_hot_expert_cap(&model, true, true, 2);

    let mut vqs = Vec::new();
    for eid in 0..4u32 {
        vqs.push(build_synthetic_vqff_slice(
            cfg.hidden_dim,
            cfg.intermediate_dim,
            300 + eid as u64 * 17,
        ));
    }
    let slice_bytes = vqs[0].0.len();
    let chunk_bytes = align_up_64(slice_bytes).unwrap() * 8;

    let run_variant = |mode: usize| -> Vec<f32> {
        let mut sim = SimHotCortex::new(4).unwrap();
        let _ = sim.wake_p0_if_needed().unwrap();
        let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot, 8).unwrap();
        let init_chunks = if mode == 0 { 0 } else { 1 };
        rt.init_elastic_vq_expert_cache(&mut sim, slice_bytes, chunk_bytes, init_chunks)
            .unwrap();
        if mode != 0 {
            for l in 0..cfg.num_layers {
                for (idx, (vq_bytes, _)) in vqs.iter().enumerate() {
                    rt.evict_or_upload_vq_expert_global(
                        &mut sim,
                        l,
                        (idx + 2) as u32,
                        vq_bytes,
                        5,
                        None,
                    )
                    .unwrap();
                }
            }
        }

        let mut h_in = vec![0.0f32; cfg.hidden_dim];
        rt.begin_token_hidden(7, &mut h_in).unwrap();
        rt.begin_token_batch_on_device(&mut sim, &[&h_in], &[[0, 0, 0]], 1)
            .unwrap();

        let mut topk_ids = [[0u32; 16]; 4];
        let mut topk_w = [[0.0f32; 16]; 4];
        let mut disp = [0.0f32; 4];
        let mut pn_storage = vec![0.0f32; cfg.hidden_dim];

        let routed_vq: [(u32, f32); 4] = [(2, 0.31), (3, 0.27), (4, 0.23), (5, 0.19)];
        for l in 0..cfg.num_layers {
            rt.run_layer_attn_and_router_topk_batch_on_device(
                &mut sim,
                l,
                0,
                1,
                cfg.active_top_k,
                &mut topk_ids,
                &mut topk_w,
                &mut disp,
            )
            .unwrap();
            {
                let mut pn_refs: [&mut [f32]; 1] = [&mut pn_storage];
                rt.download_layer_post_norm_batch_on_demand(&mut sim, 0b0001, &mut pn_refs)
                    .unwrap();
            }

            let mut host_q24 = vec![0i64; cfg.hidden_dim];
            let mut host_mask = 0u8;
            let mut gpu_list: Vec<(u32, f32)> = Vec::new();
            gpu_list.push((0, 0.15));

            match mode {
                0 => {
                    host_mask = 0b0001;
                    for &(eid, w) in &routed_vq {
                        let (ref vqb, ref vqh) = vqs[(eid - 2) as usize];
                        let ffn = eval_cpu_vqff_swiglu_reference(vqb, vqh, &pn_storage);
                        for r in 0..cfg.hidden_dim {
                            host_q24[r] = host_q24[r]
                                .wrapping_add(f32_to_q24_40_clamped(ffn[r] * w));
                        }
                    }
                }
                1 => {
                    for &(eid, w) in &routed_vq {
                        gpu_list.push((eid, w));
                    }
                }
                _ => {
                    gpu_list.push((5, 0.19));
                    gpu_list.push((2, 0.31));
                    host_mask = 0b0001;
                    for &(eid, w) in &[(4u32, 0.23f32), (3u32, 0.27f32)] {
                        let (ref vqb, ref vqh) = vqs[(eid - 2) as usize];
                        let ffn = eval_cpu_vqff_swiglu_reference(vqb, vqh, &pn_storage);
                        for r in 0..cfg.hidden_dim {
                            host_q24[r] = host_q24[r]
                                .wrapping_add(f32_to_q24_40_clamped(ffn[r] * w));
                        }
                    }
                }
            }

            rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(
                &mut sim,
                l,
                1,
                &[&gpu_list],
                true,
            )
            .unwrap();
            let host_slices: [&[i64]; 1] = [&host_q24];
            rt.enqueue_commit_layer_q24_40_on_device(
                &mut sim,
                l,
                1,
                if host_mask != 0 {
                    Some(&host_slices)
                } else {
                    None
                },
                host_mask,
            )
            .unwrap();
        }

        let mut out_h = vec![0.0f32; cfg.hidden_dim];
        {
            let mut refs: [&mut [f32]; 1] = [&mut out_h];
            rt.download_hidden_batch_on_device(&mut sim, 1, &mut refs)
                .unwrap();
        }
        rt.release(&mut sim).unwrap();
        out_h
    };

    let h_zero = run_variant(0);
    let h_full = run_variant(1);
    let h_mixed = run_variant(2);

    for r in 0..cfg.hidden_dim {
        assert_eq!(
            h_zero[r].to_bits(),
            h_full[r].to_bits(),
            "0-chunk vs full-chunk hidden[{r}] drifted: {} vs {}",
            h_zero[r],
            h_full[r]
        );
        assert_eq!(
            h_zero[r].to_bits(),
            h_mixed[r].to_bits(),
            "0-chunk vs reversed mixed-split hidden[{r}] drifted: {} vs {}",
            h_zero[r],
            h_mixed[r]
        );
    }
}

#[test]
fn test_2d_fused_vq165_i8_gpu_router_topk_and_batched_dp4a_gemm_parity() {
    let mut sim = SimHotCortex::new(4).unwrap();
    let _ = sim.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut sim).unwrap();

    // 1. GPU Router Top-K kernel parity (including ties & non-finite logits) vs saebyeok-core oracle.
    let num_experts = 16usize;
    let top_k = 4usize;
    let m_width = 3usize;
    let mut router_logits = vec![0.0f32; m_width * num_experts];
    for m in 0..m_width {
        for e in 0..num_experts {
            router_logits[m * num_experts + e] =
                (((m * 37 + e * 13) % 19) as f32 - 9.0) * 0.25;
        }
    }
    router_logits[num_experts + 2] = 3.5;
    router_logits[num_experts + 7] = 3.5;
    router_logits[2 * num_experts + 1] = f32::NAN;
    router_logits[2 * num_experts + 5] = f32::INFINITY;

    let logits_buf = sim.alloc_device_buffer(router_logits.len() * 4).unwrap();
    let out_rec_buf = sim
        .alloc_device_buffer(m_width * ROUTER_TOPK_RECORD_BYTES)
        .unwrap();
    let mut logits_raw = vec![0u8; router_logits.len() * 4];
    write_f32_slice_le(&router_logits, &mut logits_raw);
    sim.upload_device_buffer(logits_buf, 0, &logits_raw).unwrap();

    let topk_spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_MOE_ROUTER_TOPK_F32_MODULE_ID,
        m_width as u32,
        256,
        0,
    );
    sim.launch_kernel_with_args(
        &topk_spec,
        &[
            KernelArg::DeviceBuffer {
                buffer_id: logits_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: out_rec_buf,
                byte_offset: 0,
            },
            KernelArg::U32(num_experts as u32),
            KernelArg::U32(top_k as u32),
            KernelArg::U32(m_width as u32),
        ],
    )
    .unwrap();

    let mut rec_raw = vec![0u8; m_width * ROUTER_TOPK_RECORD_BYTES];
    sim.download_device_buffer(out_rec_buf, 0, &mut rec_raw)
        .unwrap();
    for m in 0..m_width {
        let expected = moe_top_k_weights_f32(
            &router_logits[m * num_experts..(m + 1) * num_experts],
            top_k,
        );
        let base = m * ROUTER_TOPK_RECORD_BYTES;
        let mut sum_sq = 0.0f32;
        for j in 0..top_k {
            let got_id = u32::from_le_bytes(
                rec_raw[base + j * 4..base + j * 4 + 4].try_into().unwrap(),
            );
            let got_w = f32::from_le_bytes(
                rec_raw[base + 64 + j * 4..base + 64 + j * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(got_id as usize, expected[j].0);
            assert!((got_w - expected[j].1).abs() <= 1e-6);
            sum_sq += expected[j].1 * expected[j].1;
        }
        let got_disp = f32::from_le_bytes(rec_raw[base + 128..base + 132].try_into().unwrap());
        let exp_disp = ((1.0 - sum_sq) / (1.0 - 1.0 / (top_k as f32))).clamp(0.0, 1.0);
        assert!((got_disp - exp_disp).abs() <= 1e-6);
    }
    sim.free_device_buffer(logits_buf).unwrap();
    sim.free_device_buffer(out_rec_buf).unwrap();

    // 2. Batched `saebyeok_dp4a_gemm_m4_dscale_f32` vs legacy 1D `saebyeok_dp4a_gemv_dscale_f32`
    //    across `m_width = 1..=4` (0 ULP exact!).
    let rows = 32usize;
    let cols = 64usize;
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 19 + 7) % 97) as f32 - 48.0) * 0.02)
        .collect();
    let (w_i8, w_scales) = quantize_matrix_symmetric_i8(&w_f32, rows, cols);
    let x_f32: Vec<f32> = (0..4 * cols)
        .map(|i| (((i * 23 + 11) % 83) as f32 - 41.0) * 0.03)
        .collect();
    let mut x_i8 = vec![0i8; 4 * cols];
    let mut x_scales = [0.0f32; 4];
    for m in 0..4 {
        x_scales[m] = quantize_row_symmetric_i8(
            &x_f32[m * cols..(m + 1) * cols],
            &mut x_i8[m * cols..(m + 1) * cols],
        );
    }

    let buf_w = sim.alloc_device_buffer(w_i8.len()).unwrap();
    let buf_ws = sim.alloc_device_buffer(rows * 4).unwrap();
    let buf_x = sim.alloc_device_buffer(x_i8.len()).unwrap();
    let buf_xs = sim.alloc_device_buffer(16).unwrap();
    let buf_out_m4 = sim.alloc_device_buffer(4 * rows * 4).unwrap();
    let buf_out_1d = sim.alloc_device_buffer(4 * rows * 4).unwrap();

    let w_u8: Vec<u8> = w_i8.iter().map(|&v| v as u8).collect();
    let x_u8: Vec<u8> = x_i8.iter().map(|&v| v as u8).collect();
    let mut ws_raw = vec![0u8; rows * 4];
    write_f32_slice_le(&w_scales, &mut ws_raw);
    let mut xs_raw = vec![0u8; 16];
    write_f32_slice_le(&x_scales, &mut xs_raw);
    sim.upload_device_buffer(buf_w, 0, &w_u8).unwrap();
    sim.upload_device_buffer(buf_ws, 0, &ws_raw).unwrap();
    sim.upload_device_buffer(buf_x, 0, &x_u8).unwrap();
    sim.upload_device_buffer(buf_xs, 0, &xs_raw).unwrap();

    // Verify `stage_typed_ptr_table_async` rejects OOB / unaligned / freed buffer!
    let bad_tbl = sim.alloc_device_buffer(64).unwrap();
    assert!(matches!(
        sim.stage_typed_ptr_table_async(bad_tbl, 0, &[(buf_xs, 12, 8)], 0),
        Err(CortexError::DeviceBufferOutOfBounds { .. })
    ));
    assert!(matches!(
        sim.stage_typed_ptr_table_async(bad_tbl, 0, &[(buf_xs, 2, 4)], 0),
        Err(CortexError::DeviceBufferOutOfBounds { .. })
    ));
    sim.free_device_buffer(bad_tbl).unwrap();
    assert!(matches!(
        sim.stage_typed_ptr_table_async(bad_tbl, 0, &[(buf_xs, 0, 4)], 0),
        Err(CortexError::InvalidDeviceBuffer(_))
    ));

    for m_w in 1..=4usize {
        let m4_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_DP4A_GEMM_M4_DSCALE_MODULE_ID,
            (rows as u32).div_ceil(8),
            256,
            0,
        );
        sim.launch_kernel_with_args(
            &m4_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: buf_w,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_ws,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_x,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_xs,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: buf_out_m4,
                    byte_offset: 0,
                },
                KernelArg::U32(rows as u32),
                KernelArg::U32(cols as u32),
                KernelArg::U32(m_w as u32),
                KernelArg::U32(cols as u32),
                KernelArg::U32(rows as u32),
            ],
        )
        .unwrap();
        for m in 0..m_w {
            let d1_spec = KernelLaunchSpec::for_dp4a_gemv_dscale(rows as u32, 0);
            sim.launch_kernel_with_args(
                &d1_spec,
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_w,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_ws,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_x,
                        byte_offset: m * cols,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_out_1d,
                        byte_offset: m * rows * 4,
                    },
                    KernelArg::U32(rows as u32),
                    KernelArg::U32(cols as u32),
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_xs,
                        byte_offset: m * 4,
                    },
                ],
            )
            .unwrap();
        }
        let mut raw_m4 = vec![0u8; m_w * rows * 4];
        let mut raw_1d = vec![0u8; m_w * rows * 4];
        sim.download_device_buffer(buf_out_m4, 0, &mut raw_m4)
            .unwrap();
        sim.download_device_buffer(buf_out_1d, 0, &mut raw_1d)
            .unwrap();
        assert_eq!(
            raw_m4, raw_1d,
            "dp4a_gemm_m4 (M={m_w}) must match 1D dp4a_gemv bit-exact"
        );
    }
    sim.free_device_buffer(buf_w).unwrap();
    sim.free_device_buffer(buf_ws).unwrap();
    sim.free_device_buffer(buf_x).unwrap();
    sim.free_device_buffer(buf_xs).unwrap();
    sim.free_device_buffer(buf_out_m4).unwrap();
    sim.free_device_buffer(buf_out_1d).unwrap();

    // 3. 2D fused VQ165 + I8 path vs legacy 1D `enqueue_hot_expert_ffn_accum_on_device` +
    //    `enqueue_cached_vq_expert_ffn_accum_on_device` parity!
    let cfg = make_256_test_config(2, 2);
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_E303);
    // Only experts 0..2 are static hot experts; expert 2 is a true cold VQFF expert.
    let hot = build_hot_image_with_hot_expert_cap(&model, true, true, 2);
    let (vq_a, _) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 777);
    let slice_bytes = vq_a.len();
    let chunk_bytes = align_up_64(slice_bytes).unwrap() * 4;

    let mut sim_1d = SimHotCortex::new(4).unwrap();
    let mut sim_2d = SimHotCortex::new(4).unwrap();
    sim_1d.wake_p0_if_needed().unwrap();
    sim_2d.wake_p0_if_needed().unwrap();
    let mut rt_1d = HotGpuModelRuntime::load_from_bytes(&mut sim_1d, &hot, 8).unwrap();
    let mut rt_2d = HotGpuModelRuntime::load_from_bytes(&mut sim_2d, &hot, 8).unwrap();
    rt_1d
        .init_elastic_vq_expert_cache(&mut sim_1d, slice_bytes, chunk_bytes, 1)
        .unwrap();
    rt_2d
        .init_elastic_vq_expert_cache(&mut sim_2d, slice_bytes, chunk_bytes, 1)
        .unwrap();
    rt_1d
        .evict_or_upload_vq_expert_global(&mut sim_1d, 0, 2, &vq_a, 5, None)
        .unwrap();
    rt_2d
        .evict_or_upload_vq_expert_global(&mut sim_2d, 0, 2, &vq_a, 5, None)
        .unwrap();

    let mut h_in = vec![0.0f32; cfg.hidden_dim];
    rt_1d.begin_token_hidden(5, &mut h_in).unwrap();
    rt_1d
        .begin_token_on_device(&mut sim_1d, &h_in, [0, 0, 0])
        .unwrap();
    rt_2d
        .begin_token_batch_on_device(&mut sim_2d, &[&h_in], &[[0, 0, 0]], 1)
        .unwrap();

    let mut pn_1d = vec![0.0f32; cfg.hidden_dim];
    let mut router_1d = vec![0.0f32; cfg.experts_per_layer];
    rt_1d
        .run_layer_attn_and_router_on_device(&mut sim_1d, 0, 0, &mut pn_1d, &mut router_1d)
        .unwrap();
    rt_1d.enqueue_shared_expert_on_device(&mut sim_1d, 0).unwrap();
    rt_1d
        .enqueue_hot_expert_ffn_accum_on_device(&mut sim_1d, 0, 0, 0.6)
        .unwrap();
    rt_1d
        .enqueue_cached_vq_expert_ffn_accum_on_device(&mut sim_1d, 0, 2, 0.4)
        .unwrap();

    let mut topk_ids = [[0u32; 16]; 4];
    let mut topk_w = [[0.0f32; 16]; 4];
    let mut disp = [0.0f32; 4];
    rt_2d
        .run_layer_attn_and_router_topk_batch_on_device(
            &mut sim_2d,
            0,
            0,
            1,
            cfg.active_top_k,
            &mut topk_ids,
            &mut topk_w,
            &mut disp,
        )
        .unwrap();
    rt_2d
        .enqueue_layer_gpu_experts_2d_q24_40_on_device(
            &mut sim_2d,
            0,
            1,
            &[&[(0, 0.6), (2, 0.4)]],
            true,
        )
        .unwrap();
    rt_2d
        .enqueue_commit_layer_q24_40_on_device(&mut sim_2d, 0, 1, None, 0)
        .unwrap();

    let mut h_out_1d = vec![0.0f32; cfg.hidden_dim];
    let mut h_out_2d = vec![0.0f32; cfg.hidden_dim];
    {
        let mut r1: [&mut [f32]; 1] = [&mut h_out_1d];
        let mut r2: [&mut [f32]; 1] = [&mut h_out_2d];
        rt_1d
            .download_hidden_batch_on_device(&mut sim_1d, 1, &mut r1)
            .unwrap();
        rt_2d
            .download_hidden_batch_on_device(&mut sim_2d, 1, &mut r2)
            .unwrap();
    }
    let max_err = h_out_1d
        .iter()
        .zip(h_out_2d.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err <= 1e-5,
        "2D fused VQ165+I8+Q24.40 vs legacy 1D max_abs_err={max_err} > 1e-5"
    );
    rt_1d.release(&mut sim_1d).unwrap();
    rt_2d.release(&mut sim_2d).unwrap();
}

#[test]
fn test_batched_m1_m2_m4_and_dual_slot_deltanet_rollback_zero_drift_parity() {
    let cfg = make_256_test_config(4, 4);
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_E404);
    let hot = build_hot_image_from_reference(&model, true, true);

    let token_seq: [u32; 6] = [3, 11, 19, 27, 5, 31];
    let bogus_tokens: [u32; 3] = [40, 41, 42];

    let run_batch_step = |sim: &mut SimHotCortex,
                          rt: &mut HotGpuModelRuntime,
                          base_pos: usize,
                          toks: &[u32],
                          accepted_tau: usize|
     -> ([u32; 4], [f32; 4], Vec<Vec<f32>>) {
        let m_w = toks.len();
        let mut h_vecs = vec![vec![0.0f32; cfg.hidden_dim]; m_w];
        let mut pos_thws = vec![[0u32; 3]; m_w];
        for (m, &tid) in toks.iter().enumerate() {
            rt.begin_token_hidden(tid, &mut h_vecs[m]).unwrap();
            let p = (base_pos + m) as u32;
            pos_thws[m] = [p, p, p];
        }
        let h_refs: Vec<&[f32]> = h_vecs.iter().map(Vec::as_slice).collect();
        rt.begin_token_batch_on_device(sim, &h_refs, &pos_thws, m_w)
            .unwrap();

        let mut topk_ids = [[0u32; 16]; 4];
        let mut topk_w = [[0.0f32; 16]; 4];
        let mut disp = [0.0f32; 4];

        for l in 0..cfg.num_layers {
            rt.run_layer_attn_and_router_topk_batch_on_device(
                sim,
                l,
                base_pos,
                m_w,
                cfg.active_top_k,
                &mut topk_ids,
                &mut topk_w,
                &mut disp,
            )
            .unwrap();

            if l == 0 && m_w >= 2 {
                let mut pn0 = vec![0.0f32; cfg.hidden_dim];
                let mut pn1 = vec![0.0f32; cfg.hidden_dim];
                let mut refs: [&mut [f32]; 2] = [&mut pn0, &mut pn1];
                rt.download_layer_post_norm_batch_on_demand(sim, 0b0010, &mut refs)
                    .unwrap();
                assert!(pn0.iter().all(|&v| v == 0.0));
                assert!(pn1.iter().any(|&v| v != 0.0));
            }

            let per_tok_fixed: [(u32, f32); 2] = [(0, 0.55), (1, 0.45)];
            let per_tok_slices: Vec<&[(u32, f32)]> = vec![&per_tok_fixed; m_w];
            rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(
                sim,
                l,
                m_w,
                &per_tok_slices,
                true,
            )
            .unwrap();
            rt.enqueue_commit_layer_q24_40_on_device(sim, l, m_w, None, 0)
                .unwrap();
        }

        let mut out_hidden = vec![vec![0.0f32; cfg.hidden_dim]; m_w];
        {
            let mut h_mut_refs: Vec<&mut [f32]> =
                out_hidden.iter_mut().map(Vec::as_mut_slice).collect();
            rt.download_hidden_batch_on_device(sim, m_w, &mut h_mut_refs)
                .unwrap();
        }

        let mut argmax = [0u32; 4];
        let mut top1 = [0.0f32; 4];
        let mut ent = [0.0f32; 4];
        rt.run_final_lm_head_greedy_stats_batch_on_device(
            sim,
            m_w,
            &mut argmax,
            &mut top1,
            &mut ent,
        )
        .unwrap();
        rt.commit_speculative_deltanet_step_on_device(sim, m_w, accepted_tau)
            .unwrap();
        (argmax, top1, out_hidden)
    };

    // 1. Reference sequential M = 1 across all 6 tokens.
    let mut sim_ref = SimHotCortex::new(4).unwrap();
    sim_ref.wake_p0_if_needed().unwrap();
    let mut rt_ref = HotGpuModelRuntime::load_from_bytes(&mut sim_ref, &hot, 16).unwrap();
    let mut ref_argmax = Vec::new();
    let mut ref_hidden = Vec::new();
    for (pos, &tok) in token_seq.iter().enumerate() {
        let (am, _, hs) = run_batch_step(&mut sim_ref, &mut rt_ref, pos, &[tok], 1);
        assert_eq!(rt_ref.active_deltanet_slot(), 0);
        ref_argmax.push(am[0]);
        ref_hidden.push(hs[0].clone());
    }

    // 2. Arm A (`tau = 1` zero-copy no-op rollback).
    let mut sim_a = SimHotCortex::new(4).unwrap();
    sim_a.wake_p0_if_needed().unwrap();
    let mut rt_a = HotGpuModelRuntime::load_from_bytes(&mut sim_a, &hot, 16).unwrap();
    let (am_a0, _, hs_a0) = run_batch_step(
        &mut sim_a,
        &mut rt_a,
        0,
        &[
            token_seq[0],
            bogus_tokens[0],
            bogus_tokens[1],
            bogus_tokens[2],
        ],
        1,
    );
    assert_eq!(rt_a.active_deltanet_slot(), 0);
    assert_eq!(am_a0[0], ref_argmax[0]);
    assert_eq!(hs_a0[0], ref_hidden[0]);

    let (am_a1, _, hs_a1) = run_batch_step(&mut sim_a, &mut rt_a, 1, &[token_seq[1]], 1);
    assert_eq!(am_a1[0], ref_argmax[1]);
    assert_eq!(
        hs_a1[0], ref_hidden[1],
        "tau=1 zero-copy no-op rollback must yield 0.0 state drift"
    );

    // 3. Arm B (`tau = 2` partial factor commit, followed by `M = 2, tau = 2` slot swap).
    let mut sim_b = SimHotCortex::new(4).unwrap();
    sim_b.wake_p0_if_needed().unwrap();
    let mut rt_b = HotGpuModelRuntime::load_from_bytes(&mut sim_b, &hot, 16).unwrap();
    let (am_b0, _, hs_b0) = run_batch_step(
        &mut sim_b,
        &mut rt_b,
        0,
        &[
            token_seq[0],
            token_seq[1],
            bogus_tokens[0],
            bogus_tokens[1],
        ],
        2,
    );
    assert_eq!(rt_b.active_deltanet_slot(), 0);
    assert_eq!(am_b0[0], ref_argmax[0]);
    assert_eq!(am_b0[1], ref_argmax[1]);
    assert_eq!(hs_b0[0], ref_hidden[0]);
    assert_eq!(hs_b0[1], ref_hidden[1]);

    let (am_b2, _, hs_b2) =
        run_batch_step(&mut sim_b, &mut rt_b, 2, &[token_seq[2], token_seq[3]], 2);
    assert_eq!(rt_b.active_deltanet_slot(), 1);
    assert_eq!(am_b2[0], ref_argmax[2]);
    assert_eq!(am_b2[1], ref_argmax[3]);
    assert_eq!(
        hs_b2[0], ref_hidden[2],
        "tau=2 partial factor commit must yield 0.0 state drift on next token"
    );
    assert_eq!(hs_b2[1], ref_hidden[3]);

    let (am_b4, _, hs_b4) = run_batch_step(&mut sim_b, &mut rt_b, 4, &[token_seq[4]], 1);
    assert_eq!(rt_b.active_deltanet_slot(), 1);
    assert_eq!(am_b4[0], ref_argmax[4]);
    assert_eq!(hs_b4[0], ref_hidden[4]);

    // 4. Arm C (`tau = 4` zero-copy swap 0 -> 1, then `M = 2, tau = 2` swap 1 -> 0).
    let mut sim_c = SimHotCortex::new(4).unwrap();
    sim_c.wake_p0_if_needed().unwrap();
    let mut rt_c = HotGpuModelRuntime::load_from_bytes(&mut sim_c, &hot, 16).unwrap();
    let (am_c0, _, hs_c0) = run_batch_step(&mut sim_c, &mut rt_c, 0, &token_seq[0..4], 4);
    assert_eq!(rt_c.active_deltanet_slot(), 1);
    for i in 0..4 {
        assert_eq!(am_c0[i], ref_argmax[i]);
        assert_eq!(hs_c0[i], ref_hidden[i]);
    }
    let (am_c4, _, hs_c4) = run_batch_step(&mut sim_c, &mut rt_c, 4, &token_seq[4..6], 2);
    assert_eq!(rt_c.active_deltanet_slot(), 0);
    for i in 0..2 {
        assert_eq!(am_c4[i], ref_argmax[4 + i]);
        assert_eq!(
            hs_c4[i],
            ref_hidden[4 + i],
            "tau=4 zero-copy slot swap must yield 0.0 state drift across subsequent tokens"
        );
    }

    rt_ref.release(&mut sim_ref).unwrap();
    rt_a.release(&mut sim_a).unwrap();
    rt_b.release(&mut sim_b).unwrap();
    rt_c.release(&mut sim_c).unwrap();
}

#[test]
fn test_prefix_state_snapshot_bit_exact_zero_drift_gqa_deltanet_and_dual_slot() {
    let cfg = make_256_test_config(4, 4); // 3 DeltaNet + 1 GQA (`3:1` hybrid)
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_F101);
    let hot = build_hot_image_from_reference(&model, true, true);

    let prefix_a: [u32; 3] = [3, 11, 19];
    let branch_b: [u32; 4] = [40, 41, 42, 43];
    let suffix_c: [u32; 3] = [27, 5, 31];

    let run_single_token = |sim: &mut SimHotCortex,
                            rt: &mut HotGpuModelRuntime,
                            pos: usize,
                            tok: u32|
     -> (Vec<f32>, Vec<f32>) {
        let mut h_in = vec![0.0f32; cfg.hidden_dim];
        rt.begin_token_hidden(tok, &mut h_in).unwrap();
        let pos_thw = [pos as u32; 3];
        rt.begin_token_batch_on_device(sim, &[&h_in[..]], &[pos_thw], 1)
            .unwrap();
        let mut topk_ids = [[0u32; 16]; 4];
        let mut topk_w = [[0.0f32; 16]; 4];
        let mut disp = [0.0f32; 4];
        for l in 0..cfg.num_layers {
            rt.run_layer_attn_and_router_topk_batch_on_device(
                sim,
                l,
                pos,
                1,
                cfg.active_top_k,
                &mut topk_ids,
                &mut topk_w,
                &mut disp,
            )
            .unwrap();
            let pairs: [(u32, f32); 2] = [(0, 0.6), (1, 0.4)];
            rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(sim, l, 1, &[&pairs[..]], true)
                .unwrap();
            rt.enqueue_commit_layer_q24_40_on_device(sim, l, 1, None, 0)
                .unwrap();
        }
        let mut out_hidden = vec![0.0f32; cfg.hidden_dim];
        rt.download_hidden_batch_on_device(sim, 1, &mut [&mut out_hidden[..]])
            .unwrap();
        let mut out_logits = vec![0.0f32; cfg.vocab_size];
        rt.run_final_lm_head_on_device(sim, &mut out_logits)
            .unwrap();
        rt.commit_speculative_deltanet_step_on_device(sim, 1, 1)
            .unwrap();
        (out_hidden, out_logits)
    };

    // 1. Fresh reference prefill of `[A, C]`.
    let mut sim_ref = SimHotCortex::new(4).unwrap();
    sim_ref.wake_p0_if_needed().unwrap();
    let mut rt_ref = HotGpuModelRuntime::load_from_bytes(&mut sim_ref, &hot, 16).unwrap();
    rt_ref.reset_state(&mut sim_ref).unwrap();

    let mut ref_c_hidden = Vec::new();
    let mut ref_c_logits = Vec::new();
    let mut last_ref_hidden = vec![0.0f32; cfg.hidden_dim];
    for (idx, &tok) in prefix_a.iter().chain(suffix_c.iter()).enumerate() {
        let (h, logits) = run_single_token(&mut sim_ref, &mut rt_ref, idx, tok);
        if idx >= prefix_a.len() {
            ref_c_hidden.push(h.clone());
            ref_c_logits.push(logits);
        }
        last_ref_hidden = h;
    }
    let ac_tokens: Vec<u32> = prefix_a.iter().chain(suffix_c.iter()).copied().collect();
    let ref_snap_ac = rt_ref
        .snapshot_prefix_state(&mut sim_ref, &ac_tokens, &[], &last_ref_hidden)
        .unwrap();
    assert!(ref_snap_ac.verify_crc32c());

    // 2. Branching run (Slot 0): prefill `A` -> snapshot -> advance `B` -> restore -> advance `C`.
    let mut sim = SimHotCortex::new(4).unwrap();
    sim.wake_p0_if_needed().unwrap();
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot, 16).unwrap();
    rt.reset_state(&mut sim).unwrap();

    let mut h_after_a = vec![0.0f32; cfg.hidden_dim];
    for (idx, &tok) in prefix_a.iter().enumerate() {
        let (h, _) = run_single_token(&mut sim, &mut rt, idx, tok);
        h_after_a = h;
    }
    let qsa_meta = [0x11u8, 0x22, 0x33, 0x44];
    let snap_a = rt
        .snapshot_prefix_state(&mut sim, &prefix_a, &qsa_meta, &h_after_a)
        .unwrap();
    assert!(snap_a.verify_crc32c());
    assert_eq!(snap_a.seq_len, prefix_a.len());
    assert_eq!(snap_a.token_ids, prefix_a);
    assert_eq!(snap_a.gqa_kv_layers.len(), 1);
    assert_eq!(snap_a.deltanet_layers.len(), 3);
    assert!(snap_a.ple_conv_state.is_empty());
    assert_eq!(snap_a.qsa_k_blocks, qsa_meta);
    assert_eq!(snap_a.last_hidden_bytes.len(), cfg.hidden_dim * 4);
    assert_eq!(snap_a.mtp_seq_pos, 0);
    assert!(snap_a.mtp_companion.is_none());

    // Mutate state with unrelated branch `B`.
    for (idx, &tok) in branch_b.iter().enumerate() {
        let _ = run_single_token(&mut sim, &mut rt, prefix_a.len() + idx, tok);
    }

    // Restore `snap_a` and advance `C` -> MUST match `[A, C]` with 0.0 max abs diff (0 ULP)!
    rt.restore_prefix_state(&mut sim, &snap_a).unwrap();
    assert_eq!(rt.active_deltanet_slot(), 0);
    let mut last_restored_hidden = vec![0.0f32; cfg.hidden_dim];
    for (idx, &tok) in suffix_c.iter().enumerate() {
        let (h, logits) = run_single_token(&mut sim, &mut rt, prefix_a.len() + idx, tok);
        let max_h_diff = h
            .iter()
            .zip(ref_c_hidden[idx].iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_l_diff = logits
            .iter()
            .zip(ref_c_logits[idx].iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(max_h_diff, 0.0, "hidden drift on C[{idx}] must be 0.0");
        assert_eq!(max_l_diff, 0.0, "logit drift on C[{idx}] must be 0.0");
        for (a, b) in logits.iter().zip(ref_c_logits[idx].iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "bit-exact logit mismatch");
        }
        last_restored_hidden = h;
    }
    let restored_snap_ac = rt
        .snapshot_prefix_state(&mut sim, &ac_tokens, &[], &last_restored_hidden)
        .unwrap();
    assert_eq!(restored_snap_ac.gqa_kv_layers, ref_snap_ac.gqa_kv_layers);
    assert_eq!(restored_snap_ac.deltanet_layers, ref_snap_ac.deltanet_layers);
    assert_eq!(restored_snap_ac.snapshot_crc32c, ref_snap_ac.snapshot_crc32c);

    // 3. Dual-Slot (`active_deltanet_slot == 1`) snapshot -> restore parity!
    rt.reset_state(&mut sim).unwrap();
    let m_w = prefix_a.len();
    let mut h_vecs = vec![vec![0.0f32; cfg.hidden_dim]; m_w];
    let mut pos_thws = vec![[0u32; 3]; m_w];
    for (m, &tid) in prefix_a.iter().enumerate() {
        rt.begin_token_hidden(tid, &mut h_vecs[m]).unwrap();
        pos_thws[m] = [m as u32; 3];
    }
    let h_refs: Vec<&[f32]> = h_vecs.iter().map(Vec::as_slice).collect();
    rt.begin_token_batch_on_device(&mut sim, &h_refs, &pos_thws, m_w)
        .unwrap();
    let mut topk_ids = [[0u32; 16]; 4];
    let mut topk_w = [[0.0f32; 16]; 4];
    let mut disp = [0.0f32; 4];
    for l in 0..cfg.num_layers {
        rt.run_layer_attn_and_router_topk_batch_on_device(
            &mut sim,
            l,
            0,
            m_w,
            cfg.active_top_k,
            &mut topk_ids,
            &mut topk_w,
            &mut disp,
        )
        .unwrap();
        let pairs: [(u32, f32); 2] = [(0, 0.6), (1, 0.4)];
        let slices: Vec<&[(u32, f32)]> = vec![&pairs[..]; m_w];
        rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(&mut sim, l, m_w, &slices, true)
            .unwrap();
        rt.enqueue_commit_layer_q24_40_on_device(&mut sim, l, m_w, None, 0)
            .unwrap();
    }
    rt.commit_speculative_deltanet_step_on_device(&mut sim, m_w, m_w)
        .unwrap();
    assert_eq!(rt.active_deltanet_slot(), 1);

    let snap_slot1 = rt
        .snapshot_prefix_state(&mut sim, &prefix_a, &[], &[])
        .unwrap();
    assert_eq!(snap_slot1.gqa_kv_layers, snap_a.gqa_kv_layers);
    assert_eq!(snap_slot1.deltanet_layers, snap_a.deltanet_layers);

    for (idx, &tok) in branch_b.iter().enumerate() {
        let _ = run_single_token(&mut sim, &mut rt, prefix_a.len() + idx, tok);
    }
    rt.restore_prefix_state(&mut sim, &snap_slot1).unwrap();
    assert_eq!(rt.active_deltanet_slot(), 0);
    for (idx, &tok) in suffix_c.iter().enumerate() {
        let (h, logits) = run_single_token(&mut sim, &mut rt, prefix_a.len() + idx, tok);
        assert_eq!(h, ref_c_hidden[idx]);
        assert_eq!(logits, ref_c_logits[idx]);
    }

    rt_ref.release(&mut sim_ref).unwrap();
    rt.release(&mut sim).unwrap();
}

#[test]
fn test_prefix_state_snapshot_mtp_companion_tamper_guards_and_hc4_ple() {
    let cfg = make_256_test_config(2, 2);
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_F202);
    let hot = build_hot_image_from_reference(&model, true, true);

    let mut sim = SimHotCortex::new(4).unwrap();
    sim.wake_p0_if_needed().unwrap();
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot, 8).unwrap();
    rt.reset_state(&mut sim).unwrap();

    // 1. Audit guards: empty token_ids, > max_seq_len, invalid last_hidden_f32 length, non-HC4 download.
    assert_eq!(
        rt.snapshot_prefix_state(&mut sim, &[], &[], &[]),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    let too_long = vec![1u32; 9];
    assert_eq!(
        rt.snapshot_prefix_state(&mut sim, &too_long, &[], &[]),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    let bad_hidden = vec![0.0f32; cfg.hidden_dim - 1];
    assert_eq!(
        rt.snapshot_prefix_state(&mut sim, &[1, 2], &[], &bad_hidden),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    let mut hc_buf = vec![0.0f32; cfg.hidden_dim * 4];
    assert_eq!(
        rt.download_hc_streams_row_f32(&mut sim, 0, &mut hc_buf),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    // Hybrid DeltaNet model MUST reject `truncate_to_pos` (must use `PrefixStateSnapshot`).
    assert_eq!(
        rt.truncate_to_pos(&mut sim, 1, 2),
        Err(CortexError::InvalidKernelLaunchConfig)
    );

    // 2. `with_mtp_companion` CRC32C reseal + recursive tamper detection.
    let base_snap = rt
        .snapshot_prefix_state(&mut sim, &[7, 8, 9], &[1, 2, 3], &[])
        .unwrap();
    assert!(base_snap.verify_crc32c());

    let inner_mtp = rt
        .snapshot_prefix_state(&mut sim, &[7, 8], &[], &[])
        .unwrap();
    assert!(inner_mtp.verify_crc32c());

    let sealed_with_mtp = base_snap.clone().with_mtp_companion(MtpPrefixCompanion {
        mtp_seq_pos: 2,
        mtp_snapshot: Some(Box::new(inner_mtp.clone())),
    });
    assert_eq!(sealed_with_mtp.mtp_seq_pos, 2);
    assert_ne!(sealed_with_mtp.snapshot_crc32c, base_snap.snapshot_crc32c);
    assert!(sealed_with_mtp.verify_crc32c());
    rt.restore_prefix_state(&mut sim, &sealed_with_mtp).unwrap();

    // `mtp_seq_pos == 0` with `mtp_snapshot: None` is valid (`seq_len == 1` case).
    let zero_mtp = base_snap.clone().with_mtp_companion(MtpPrefixCompanion {
        mtp_seq_pos: 0,
        mtp_snapshot: None,
    });
    assert!(zero_mtp.verify_crc32c());

    // Non-zero `mtp_seq_pos` without `mtp_snapshot` MUST fail `verify_crc32c()`.
    let missing_inner = base_snap.clone().with_mtp_companion(MtpPrefixCompanion {
        mtp_seq_pos: 2,
        mtp_snapshot: None,
    });
    assert!(!missing_inner.verify_crc32c());
    assert_eq!(
        rt.restore_prefix_state(&mut sim, &missing_inner),
        Err(CortexError::InvalidKernelLaunchConfig)
    );

    // Mismatched `mtp_seq_pos != inner.seq_len` MUST fail `verify_crc32c()`.
    let bad_pos_mtp = base_snap.clone().with_mtp_companion(MtpPrefixCompanion {
        mtp_seq_pos: 3,
        mtp_snapshot: Some(Box::new(inner_mtp.clone())),
    });
    assert!(!bad_pos_mtp.verify_crc32c());

    // Tampering with trunk payload OR inner MTP snapshot payload MUST fail closed.
    let mut tampered_trunk = sealed_with_mtp.clone();
    tampered_trunk.token_ids[0] ^= 1;
    assert!(!tampered_trunk.verify_crc32c());
    assert_eq!(
        rt.restore_prefix_state(&mut sim, &tampered_trunk),
        Err(CortexError::InvalidKernelLaunchConfig)
    );

    let mut tampered_inner = sealed_with_mtp.clone();
    tampered_inner
        .mtp_companion
        .as_mut()
        .unwrap()
        .mtp_snapshot
        .as_mut()
        .unwrap()
        .token_ids[0] ^= 1;
    assert!(!tampered_inner.verify_crc32c());
    assert_eq!(
        rt.restore_prefix_state(&mut sim, &tampered_inner),
        Err(CortexError::InvalidKernelLaunchConfig)
    );

    // Cross-model fingerprint mismatch (even with valid CRC32C) MUST fail closed.
    let mut wrong_fp = base_snap.clone();
    wrong_fp.model_fingerprint_crc32c ^= 0xDEAD_BEEF;
    wrong_fp.snapshot_crc32c = wrong_fp.compute_crc32c();
    assert!(wrong_fp.verify_crc32c());
    assert_eq!(
        rt.restore_prefix_state(&mut sim, &wrong_fp),
        Err(CortexError::InvalidKernelLaunchConfig)
    );

    // Geometry mismatch (truncated layer bytes, even with recomputed CRC32C) MUST fail closed.
    let mut bad_geom = base_snap.clone();
    bad_geom.gqa_kv_layers[0].1.pop();
    bad_geom.snapshot_crc32c = bad_geom.compute_crc32c();
    assert!(bad_geom.verify_crc32c());
    assert_eq!(
        rt.restore_prefix_state(&mut sim, &bad_geom),
        Err(CortexError::InvalidKernelLaunchConfig)
    );

    // `ensure_live()` guard after `release()`.
    rt.release(&mut sim).unwrap();
    assert!(rt.snapshot_prefix_state(&mut sim, &[1], &[], &[]).is_err());
    assert!(rt.restore_prefix_state(&mut sim, &base_snap).is_err());
    assert!(rt.truncate_to_pos(&mut sim, 0, 1).is_err());

    // 3. Synthetic `HC4` (`hc_count = 4`) + `PLE` `DHHOT002` v3 runtime:
    //    test `download_hc_streams_row_f32`, `4 * H` `last_hidden_f32`, and `ple_conv_state`.
    let h_dim = 32usize;
    let hc_count = 4usize;
    let hc_flat = hc_count * h_dim;
    let hc_lowrank = 16usize;
    let i_dim = 32usize;
    let vocab_size = 16usize;
    let num_heads = 2usize;
    let num_kv_heads = 1usize;
    let head_dim = 16usize;
    let rotary_dim = 8usize;
    let gqa_attn_dim = num_heads * head_dim;
    let gqa_kv_dim = num_kv_heads * head_dim;
    let experts_per_layer = 2usize;

    let mut v3_entries: Vec<(u16, Option<HotTensorRole>, Option<HotTensorRoleExt>, u32, usize, usize, Vec<u8>)> =
        Vec::new();
    let push_v3_f32 = |entries: &mut Vec<_>,
                       layer_idx: u16,
                       base_role: Option<HotTensorRole>,
                       ext_role: Option<HotTensorRoleExt>,
                       expert_id: u32,
                       rows: usize,
                       cols: usize,
                       seed: usize| {
        let n = rows * cols;
        let vals: Vec<f32> = (0..n)
            .map(|i| (((i * 13 + seed * 7 + 3) % 29) as f32 - 14.0) * 0.015625)
            .collect();
        let mut raw = vec![0u8; n * 4];
        write_f32_slice_le(&vals, &mut raw);
        entries.push((layer_idx, base_role, ext_role, expert_id, rows, cols, raw));
    };

    push_v3_f32(&mut v3_entries, HOT_LAYER_GLOBAL, Some(HotTensorRole::LmHead), None, 0, vocab_size, h_dim, 2);
    push_v3_f32(&mut v3_entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalNorm), 0, hc_flat, 1, 3);
    push_v3_f32(&mut v3_entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixDown), 0, hc_lowrank, hc_flat, 4);
    push_v3_f32(&mut v3_entries, HOT_LAYER_GLOBAL, None, Some(HotTensorRoleExt::HcFinalMixUp), 0, hc_flat, hc_lowrank, 5);

    // 2 pure-GQA layers (`deltanet_stride = 1`), HC4 on both layers, PLE on layer 1.
    for l in 0..2u16 {
        let s = (l as usize + 1) * 10;
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcNorm), 0, hc_flat, 1, s);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcMixDown), 0, hc_lowrank, hc_flat, s + 1);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcMixUp), 0, hc_flat, hc_lowrank, s + 2);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcBlockInject), 0, hc_count, hc_flat, s + 3);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcNorm), 1, hc_flat, 1, s + 4);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcMixDown), 1, hc_lowrank, hc_flat, s + 5);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcMixUp), 1, hc_flat, hc_lowrank, s + 6);
        push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::HcBlockInject), 1, hc_count, hc_flat, s + 7);
        if l == 1 {
            push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::PleKeyProj), 0, hc_flat, h_dim, s + 8);
            push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::PleValueProj), 0, h_dim, h_dim, s + 9);
            push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::PleConv1d), 0, hc_flat, 4, s + 10);
            push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::PleNormConv), 0, hc_flat, 1, s + 11);
            push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::PleNormKey), 0, hc_flat, 1, s + 12);
            push_v3_f32(&mut v3_entries, l, None, Some(HotTensorRoleExt::PleNormQuery), 0, hc_flat, 1, s + 13);
        }
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaQProj), None, 0, gqa_attn_dim, h_dim, s + 14);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaQGateProj), None, 0, gqa_attn_dim, h_dim, s + 15);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaKProj), None, 0, gqa_kv_dim, h_dim, s + 16);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaVProj), None, 0, gqa_kv_dim, h_dim, s + 17);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaQNorm), None, 0, head_dim, 1, s + 18);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaKNorm), None, 0, head_dim, 1, s + 19);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::GqaOProj), None, 0, h_dim, gqa_attn_dim, s + 20);
        push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::MoeRouterGate), None, 0, experts_per_layer, h_dim, s + 21);
        for eid in 0..experts_per_layer as u32 {
            push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::HotExpertGate), None, eid, i_dim, h_dim, s + 30 + eid as usize);
            push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::HotExpertUp), None, eid, i_dim, h_dim, s + 40 + eid as usize);
            push_v3_f32(&mut v3_entries, l, Some(HotTensorRole::HotExpertDown), None, eid, h_dim, i_dim, s + 50 + eid as usize);
        }
    }
    // Host-Tail TokenEmbed MUST be placed after all GPU-uploaded tensors!
    push_v3_f32(&mut v3_entries, HOT_LAYER_GLOBAL, Some(HotTensorRole::TokenEmbed), None, 0, vocab_size, h_dim, 1);

    let tensor_count = v3_entries.len();
    let v3_hdr = HotWeightsHeader::new(
        vocab_size as u32,
        2,
        1, // pure GQA + HC4 + PLE
        h_dim as u32,
        i_dim as u32,
        num_heads as u16,
        num_kv_heads as u16,
        head_dim as u16,
        rotary_dim as u16,
        1,
        2,
        16,
        4,
        experts_per_layer as u16,
        2,
        10_000.0,
        1,
        tensor_count as u32,
    )
    .with_abi_version_v3();

    let meta_end = HOT_WEIGHTS_HEADER_SIZE + tensor_count * HOT_TENSOR_DESCRIPTOR_SIZE;
    let mut cursor = align_up_64(meta_end).unwrap();
    let mut descs = Vec::with_capacity(tensor_count);
    let mut spans = Vec::with_capacity(tensor_count);
    for (layer_idx, base_role, ext_role, expert_id, rows, cols, data) in v3_entries {
        let data_off = cursor;
        cursor = align_up_64(cursor + data.len()).unwrap();
        let crc = compute_hot_tensor_payload_crc32c(&data, &[]);
        let desc = match (base_role, ext_role) {
            (Some(r), None) => HotTensorDescriptor::new(
                layer_idx,
                r,
                HotTensorDtype::F32,
                expert_id,
                rows as u32,
                cols as u32,
                data_off as u64,
                data.len() as u64,
                0,
                0,
                crc,
            ),
            (None, Some(r)) => HotTensorDescriptor::new_ext(
                layer_idx,
                r,
                HotTensorDtype::F32,
                expert_id,
                rows as u32,
                cols as u32,
                data_off as u64,
                data.len() as u64,
                0,
                0,
                crc,
            ),
            _ => unreachable!(),
        };
        descs.push(desc);
        spans.push((data_off, data));
    }
    let mut v3_img = vec![0u8; cursor];
    v3_img[0..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&v3_hdr.to_le_bytes());
    for (idx, desc) in descs.iter().enumerate() {
        let off = HOT_WEIGHTS_HEADER_SIZE + idx * HOT_TENSOR_DESCRIPTOR_SIZE;
        v3_img[off..off + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&desc.to_le_bytes());
    }
    for (off, data) in spans {
        v3_img[off..off + data.len()].copy_from_slice(&data);
    }

    let mut sim_hc4 = SimHotCortex::new(4).unwrap();
    sim_hc4.wake_p0_if_needed().unwrap();
    let mut rt_hc4 = HotGpuModelRuntime::load_from_bytes(&mut sim_hc4, &v3_img, 8).unwrap();
    rt_hc4.reset_state(&mut sim_hc4).unwrap();

    // Even with 0 DeltaNet layers, PLE layer present MUST cause `truncate_to_pos` to fail closed!
    assert_eq!(
        rt_hc4.truncate_to_pos(&mut sim_hc4, 1, 2),
        Err(CortexError::InvalidKernelLaunchConfig)
    );

    // Run 1 token with PLE injection so `hc_streams[0]` and `ple_conv_state` are both non-zero.
    let mut h_in = vec![0.0f32; h_dim];
    rt_hc4.begin_token_hidden(3, &mut h_in).unwrap();
    rt_hc4
        .begin_token_batch_on_device(&mut sim_hc4, &[&h_in[..]], &[[0, 0, 0]], 1)
        .unwrap();
    let ple_emb: Vec<f32> = (0..h_dim).map(|i| (i as f32 + 1.0) * 0.05).collect();
    rt_hc4
        .enqueue_ple_inject_batch_on_device(&mut sim_hc4, 1, &[&ple_emb[..]], 1)
        .unwrap();

    // `download_hc_streams_row_f32` guards & exact `4 * H` capture.
    assert_eq!(
        rt_hc4.download_hc_streams_row_f32(&mut sim_hc4, 4, &mut vec![0.0f32; hc_flat]),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert!(matches!(
        rt_hc4.download_hc_streams_row_f32(&mut sim_hc4, 0, &mut vec![0.0f32; hc_flat - 1]),
        Err(CortexError::OutputBufferTooSmall { .. })
    ));
    let mut hc4_row = vec![0.0f32; hc_flat];
    rt_hc4
        .download_hc_streams_row_f32(&mut sim_hc4, 0, &mut hc4_row)
        .unwrap();
    assert!(hc4_row.iter().any(|&v| v != 0.0));

    // Reject `2 * H` hidden width, accept `{0, H, 4 * H}`.
    assert_eq!(
        rt_hc4.snapshot_prefix_state(&mut sim_hc4, &[3], &[], &vec![0.0f32; 2 * h_dim]),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    let snap_hc4 = rt_hc4
        .snapshot_prefix_state(&mut sim_hc4, &[3], &[], &hc4_row)
        .unwrap();
    assert!(snap_hc4.verify_crc32c());
    assert_eq!(snap_hc4.last_hidden_bytes.len(), hc_flat * 4);
    assert_eq!(
        snap_hc4.ple_conv_state.len(),
        align_up_64(9 * hc_flat * 4).unwrap()
    );
    assert!(snap_hc4.ple_conv_state.iter().any(|&b| b != 0));

    // Wipe state + hc_streams, restore `snap_hc4`, verify bit-exact recovery of `4 * H` & `ple_conv_state`.
    rt_hc4.reset_state(&mut sim_hc4).unwrap();
    let zero_h = vec![0.0f32; h_dim];
    rt_hc4
        .begin_token_batch_on_device(&mut sim_hc4, &[&zero_h[..]], &[[0, 0, 0]], 1)
        .unwrap();
    rt_hc4.restore_prefix_state(&mut sim_hc4, &snap_hc4).unwrap();

    let mut hc4_restored = vec![0.0f32; hc_flat];
    rt_hc4
        .download_hc_streams_row_f32(&mut sim_hc4, 0, &mut hc4_restored)
        .unwrap();
    assert_eq!(hc4_restored, hc4_row);
    let snap_hc4_after = rt_hc4
        .snapshot_prefix_state(&mut sim_hc4, &[3], &[], &hc4_restored)
        .unwrap();
    assert_eq!(snap_hc4_after.ple_conv_state, snap_hc4.ple_conv_state);
    assert_eq!(snap_hc4_after.snapshot_crc32c, snap_hc4.snapshot_crc32c);

    rt_hc4.release(&mut sim_hc4).unwrap();
}

#[test]
fn test_truncate_to_pos_pure_gqa_zero_drift_and_bounds_guards() {
    let mut cfg = make_256_test_config(2, 1); // `deltanet_stride = 1` -> pure GQA (`num_deltanet_layers == 0`)
    cfg.deltanet_stride = 1;
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_F303);
    let hot = build_hot_image_from_reference(&model, true, true);

    let prefix_a: [u32; 2] = [4, 13];
    let branch_b: [u32; 3] = [21, 22, 23];
    let suffix_c: [u32; 2] = [9, 15];

    let run_tok = |sim: &mut SimHotCortex, rt: &mut HotGpuModelRuntime, pos: usize, tok: u32| {
        let mut h_in = vec![0.0f32; cfg.hidden_dim];
        rt.begin_token_hidden(tok, &mut h_in).unwrap();
        rt.begin_token_batch_on_device(sim, &[&h_in[..]], &[[pos as u32; 3]], 1)
            .unwrap();
        let mut topk_ids = [[0u32; 16]; 4];
        let mut topk_w = [[0.0f32; 16]; 4];
        let mut disp = [0.0f32; 4];
        for l in 0..cfg.num_layers {
            rt.run_layer_attn_and_router_topk_batch_on_device(
                sim,
                l,
                pos,
                1,
                cfg.active_top_k,
                &mut topk_ids,
                &mut topk_w,
                &mut disp,
            )
            .unwrap();
            let pairs: [(u32, f32); 2] = [(0, 0.5), (1, 0.5)];
            rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(sim, l, 1, &[&pairs[..]], true)
                .unwrap();
            rt.enqueue_commit_layer_q24_40_on_device(sim, l, 1, None, 0)
                .unwrap();
        }
        let mut logits = vec![0.0f32; cfg.vocab_size];
        rt.run_final_lm_head_on_device(sim, &mut logits).unwrap();
        logits
    };

    // Reference `[A, C]`
    let mut sim_ref = SimHotCortex::new(4).unwrap();
    sim_ref.wake_p0_if_needed().unwrap();
    let mut rt_ref = HotGpuModelRuntime::load_from_bytes(&mut sim_ref, &hot, 8).unwrap();
    rt_ref.reset_state(&mut sim_ref).unwrap();
    let mut ref_logits = Vec::new();
    for (pos, &tok) in prefix_a.iter().chain(suffix_c.iter()).enumerate() {
        let l = run_tok(&mut sim_ref, &mut rt_ref, pos, tok);
        if pos >= prefix_a.len() {
            ref_logits.push(l);
        }
    }

    // Prefill `[A, B]` -> `truncate_to_pos(len(A), len(A) + len(B))` -> prefill `C`
    let mut sim = SimHotCortex::new(4).unwrap();
    sim.wake_p0_if_needed().unwrap();
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot, 8).unwrap();
    rt.reset_state(&mut sim).unwrap();

    // Bounds guards: `new_pos > prev_len` and `prev_len > max_seq_len` MUST fail closed.
    assert_eq!(
        rt.truncate_to_pos(&mut sim, 4, 3),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    assert_eq!(
        rt.truncate_to_pos(&mut sim, 2, 9),
        Err(CortexError::InvalidKernelLaunchConfig)
    );
    rt.truncate_to_pos(&mut sim, 2, 2).unwrap(); // exact no-op

    for (pos, &tok) in prefix_a.iter().chain(branch_b.iter()).enumerate() {
        let _ = run_tok(&mut sim, &mut rt, pos, tok);
    }
    let full_len = prefix_a.len() + branch_b.len();
    rt.truncate_to_pos(&mut sim, prefix_a.len(), full_len)
        .unwrap();

    // Verify tail `[len(A)..full_len]` KV bytes were physically zeroed in VRAM.
    let snap_after_trunc = rt
        .snapshot_prefix_state(&mut sim, &vec![1u32; full_len], &[], &[])
        .unwrap();
    let row_bytes = match rt.kv_quant_mode() {
        saebyeok_contract::KvQuantMode::F32 => cfg.gqa_kv_dim() * 4,
        saebyeok_contract::KvQuantMode::RhtInt8 => cfg.gqa_kv_dim(),
    };
    let tail_start = prefix_a.len() * row_bytes;
    for (_, k_bytes, v_bytes) in &snap_after_trunc.gqa_kv_layers {
        assert!(k_bytes[tail_start..].iter().all(|&b| b == 0));
        assert!(v_bytes[tail_start..].iter().all(|&b| b == 0));
    }
    if rt.kv_quant_mode() == saebyeok_contract::KvQuantMode::RhtInt8 {
        let scale_tail_start = prefix_a.len() * cfg.num_kv_heads * 4;
        for (_, ks_bytes, vs_bytes) in &snap_after_trunc.gqa_kv_scales {
            assert!(ks_bytes[scale_tail_start..].iter().all(|&b| b == 0));
            assert!(vs_bytes[scale_tail_start..].iter().all(|&b| b == 0));
        }
    }

    for (idx, &tok) in suffix_c.iter().enumerate() {
        let logits = run_tok(&mut sim, &mut rt, prefix_a.len() + idx, tok);
        assert_eq!(
            logits, ref_logits[idx],
            "pure GQA truncate_to_pos must yield 0.0 logit drift"
        );
    }

    rt_ref.release(&mut sim_ref).unwrap();
    rt.release(&mut sim).unwrap();
}

#[test]
fn test_vq_cache_resize_zero_full_release_reexpand_zero_leak_and_zero_drift() {
    let mut sim = SimHotCortex::new(4).unwrap();
    sim.wake_p0_if_needed().unwrap();
    let cfg = make_256_test_config(2, 2);
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_F404);
    let hot = build_hot_image_with_hot_expert_cap(&model, true, true, 2);
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot, 8).unwrap();

    let (vq0, _) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 101);
    let (vq1, _) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 202);
    let (vq2, _) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 303);
    let (vq3, _) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 404);
    let slice_bytes = vq0.len();
    let stride = align_up_64(slice_bytes).unwrap();
    let chunk_bytes = stride * 2;

    let base_alloc_bytes = sim.live_allocated_bytes();
    assert_eq!(
        rt.init_elastic_vq_expert_cache(&mut sim, slice_bytes, chunk_bytes, 2)
            .unwrap(),
        4
    );
    assert_eq!(sim.live_allocated_bytes(), base_alloc_bytes + 2 * chunk_bytes);

    let populate_experts = |sim: &mut SimHotCortex, rt: &mut HotGpuModelRuntime| {
        assert!(rt
            .evict_or_upload_vq_expert_global(sim, 0, 2, &vq0, 5, None)
            .unwrap());
        assert!(rt
            .evict_or_upload_vq_expert_global(sim, 0, 3, &vq1, 6, None)
            .unwrap());
        assert!(rt
            .evict_or_upload_vq_expert_global(sim, 1, 2, &vq2, 7, None)
            .unwrap());
        assert!(rt
            .evict_or_upload_vq_expert_global(sim, 1, 3, &vq3, 8, None)
            .unwrap());
    };

    let run_cached_forward = |sim: &mut SimHotCortex, rt: &mut HotGpuModelRuntime| -> (Vec<f32>, Vec<f32>) {
        rt.reset_state(sim).unwrap();
        let mut h_in = vec![0.0f32; cfg.hidden_dim];
        rt.begin_token_hidden(5, &mut h_in).unwrap();
        rt.begin_token_batch_on_device(sim, &[&h_in[..]], &[[0, 0, 0]], 1)
            .unwrap();
        let mut topk_ids = [[0u32; 16]; 4];
        let mut topk_w = [[0.0f32; 16]; 4];
        let mut disp = [0.0f32; 4];
        for l in 0..cfg.num_layers {
            rt.run_layer_attn_and_router_topk_batch_on_device(
                sim,
                l,
                0,
                1,
                cfg.active_top_k,
                &mut topk_ids,
                &mut topk_w,
                &mut disp,
            )
            .unwrap();
            // Mix static hot expert 0 with dynamically cached VQFF cold experts 2 and 3!
            assert!(rt.has_cached_vq_expert(l, 2));
            assert!(rt.has_cached_vq_expert(l, 3));
            let pairs: [(u32, f32); 3] = [(0, 0.25), (2, 0.45), (3, 0.30)];
            rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(sim, l, 1, &[&pairs[..]], true)
                .unwrap();
            rt.enqueue_commit_layer_q24_40_on_device(sim, l, 1, None, 0)
                .unwrap();
        }
        let mut out_h = vec![0.0f32; cfg.hidden_dim];
        rt.download_hidden_batch_on_device(sim, 1, &mut [&mut out_h[..]])
            .unwrap();
        let mut out_logits = vec![0.0f32; cfg.vocab_size];
        rt.run_final_lm_head_on_device(sim, &mut out_logits)
            .unwrap();
        (out_h, out_logits)
    };

    populate_experts(&mut sim, &mut rt);
    let (ref_hidden, ref_logits) = run_cached_forward(&mut sim, &mut rt);

    // Execute 3 full `resize(0)` release -> re-expand -> repopulate -> forward cycles:
    // MUST show `0` leaked bytes on every shrink and `0.0` drift on every re-expanded forward!
    for cycle in 0..3usize {
        assert_eq!(rt.resize_vq_expert_cache_chunks(&mut sim, 0).unwrap(), 0);
        assert_eq!(rt.vq_cache_active_chunks(), 0);
        assert_eq!(rt.vq_cache_global_capacity(), 0);
        assert_eq!(
            sim.live_allocated_bytes(),
            base_alloc_bytes,
            "cycle {cycle}: resize(0) leaked device buffer bytes"
        );
        assert!(!rt.has_cached_vq_expert(0, 2));
        assert!(!rt.has_cached_vq_expert(1, 3));

        assert_eq!(rt.resize_vq_expert_cache_chunks(&mut sim, 2).unwrap(), 4);
        assert_eq!(rt.vq_cache_active_chunks(), 2);
        assert_eq!(
            sim.live_allocated_bytes(),
            base_alloc_bytes + 2 * chunk_bytes
        );

        populate_experts(&mut sim, &mut rt);
        let (got_hidden, got_logits) = run_cached_forward(&mut sim, &mut rt);
        assert_eq!(
            got_hidden, ref_hidden,
            "cycle {cycle}: re-expanded VQ cache produced hidden drift"
        );
        assert_eq!(
            got_logits, ref_logits,
            "cycle {cycle}: re-expanded VQ cache produced logit drift"
        );
    }

    assert_eq!(rt.resize_vq_expert_cache_chunks(&mut sim, 0).unwrap(), 0);
    assert_eq!(sim.live_allocated_bytes(), base_alloc_bytes);
    rt.release(&mut sim).unwrap();
    assert_eq!(sim.live_allocated_bytes(), 0);
}

struct FaultInjectCortex {
    inner: SimHotCortex,
    fail_next_alloc: Option<CortexError>,
    fail_next_free: Option<CortexError>,
}

impl FaultInjectCortex {
    fn new(inner: SimHotCortex) -> Self {
        Self {
            inner,
            fail_next_alloc: None,
            fail_next_free: None,
        }
    }
}

impl HotCortexPort for FaultInjectCortex {
    fn backend_kind(&self) -> CortexBackendKind {
        self.inner.backend_kind()
    }
    fn device_caps(&self) -> &saebyeok_contract::GpuDeviceCaps {
        self.inner.device_caps()
    }
    fn pipeline_config(&self) -> crate::port::CortexPipelineConfig {
        self.inner.pipeline_config()
    }
    fn query_free_vram_bytes(&mut self) -> u64 {
        self.inner.query_free_vram_bytes()
    }
    fn power_state(&self) -> saebyeok_contract::GpuPowerState {
        self.inner.power_state()
    }
    fn resident_vram_bytes(&self) -> u64 {
        self.inner.resident_vram_bytes()
    }
    fn p0_kick_count(&self) -> u64 {
        self.inner.p0_kick_count()
    }
    fn evaluate_power_transition(
        &mut self,
        idle_sec: f64,
        scanout_active: bool,
        deep_sleep_thresh_sec: f64,
    ) -> Result<crate::port::PowerTransitionReport, CortexError> {
        self.inner
            .evaluate_power_transition(idle_sec, scanout_active, deep_sleep_thresh_sec)
    }
    fn wake_p0_if_needed(&mut self) -> Result<crate::port::WakeP0Report, CortexError> {
        self.inner.wake_p0_if_needed()
    }
    fn submit_layer_activation_dma(
        &mut self,
        layer_idx: usize,
        host_act: &[u8],
    ) -> Result<(), CortexError> {
        self.inner.submit_layer_activation_dma(layer_idx, host_act)
    }
    fn alloc_device_buffer(
        &mut self,
        byte_len: usize,
    ) -> Result<crate::port::DeviceBufferId, CortexError> {
        if let Some(err) = self.fail_next_alloc.take() {
            return Err(err);
        }
        self.inner.alloc_device_buffer(byte_len)
    }
    fn upload_device_buffer(
        &mut self,
        buffer_id: crate::port::DeviceBufferId,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CortexError> {
        self.inner.upload_device_buffer(buffer_id, byte_offset, src)
    }
    fn upload_device_buffer_async(
        &mut self,
        buffer_id: crate::port::DeviceBufferId,
        byte_offset: usize,
        src: &[u8],
        ring_slot: usize,
    ) -> Result<(), CortexError> {
        self.inner
            .upload_device_buffer_async(buffer_id, byte_offset, src, ring_slot)
    }
    fn stage_typed_ptr_table_async(
        &mut self,
        dst_buf: crate::port::DeviceBufferId,
        dst_offset: usize,
        entries: &[(crate::port::DeviceBufferId, usize, usize)],
        ring_slot: usize,
    ) -> Result<(), CortexError> {
        self.inner
            .stage_typed_ptr_table_async(dst_buf, dst_offset, entries, ring_slot)
    }
    fn download_device_buffer(
        &mut self,
        buffer_id: crate::port::DeviceBufferId,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), CortexError> {
        self.inner
            .download_device_buffer(buffer_id, byte_offset, dst)
    }
    fn free_device_buffer(
        &mut self,
        buffer_id: crate::port::DeviceBufferId,
    ) -> Result<(), CortexError> {
        if let Some(err) = self.fail_next_free.take() {
            return Err(err);
        }
        self.inner.free_device_buffer(buffer_id)
    }
    fn load_module_image(
        &mut self,
        module_id: &str,
        ptx_or_cubin: &[u8],
        entry_symbol: &str,
    ) -> Result<(), CortexError> {
        self.inner
            .load_module_image(module_id, ptx_or_cubin, entry_symbol)
    }
    fn launch_kernel_with_args(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        self.inner.launch_kernel_with_args(spec, args)
    }
    fn sync_token_pipeline(
        &mut self,
        out_all_layers: &mut [u8],
    ) -> Result<crate::port::PipelineSyncTelemetry, CortexError> {
        self.inner.sync_token_pipeline(out_all_layers)
    }
    fn stitch_cacheblend_boundary(
        &mut self,
        req: &crate::port::CacheBlendStitchRequest,
    ) -> Result<crate::port::CacheBlendStitchReport, CortexError> {
        self.inner.stitch_cacheblend_boundary(req)
    }
    fn query_kernel_jit_attr(
        &self,
        module_id: &str,
    ) -> Result<saebyeok_contract::PtxKernelJitAttr, CortexError> {
        self.inner.query_kernel_jit_attr(module_id)
    }
    fn audit_hot_kernels_zero_spill(
        &self,
    ) -> Result<Vec<saebyeok_contract::PtxKernelJitAttr>, CortexError> {
        self.inner.audit_hot_kernels_zero_spill()
    }
}

#[test]
fn test_p0_4_5_resize_vq_cache_free_before_pop_and_non_oom_propagation() {
    let mut sim = SimHotCortex::new(4).expect("open SimHotCortex");
    let _ = sim.wake_p0_if_needed().expect("wake P0");
    let cfg = make_256_test_config(2, 2);
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_E505);
    let hot = build_hot_image_from_reference(&model, true, true);
    let mut cortex = FaultInjectCortex::new(sim);
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut cortex, &hot, 16).unwrap();

    let (vq0, _) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 11);
    let (vq1, _) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 22);
    let (vq2, _) = build_synthetic_vqff_slice(cfg.hidden_dim, cfg.intermediate_dim, 33);
    let slice_bytes = vq0.len();
    let stride = align_up_64(slice_bytes).unwrap();
    let chunk_bytes = stride * 2;
    let base_alloc_bytes = cortex.inner.live_allocated_bytes();

    assert_eq!(
        rt.init_elastic_vq_expert_cache(&mut cortex, slice_bytes, chunk_bytes, 2)
            .unwrap(),
        4
    );
    assert!(rt
        .evict_or_upload_vq_expert_global(&mut cortex, 0, 1, &vq0, 10, None)
        .unwrap());
    assert!(rt
        .evict_or_upload_vq_expert_global(&mut cortex, 0, 2, &vq1, 8, None)
        .unwrap());
    assert!(rt
        .evict_or_upload_vq_expert_global(&mut cortex, 1, 3, &vq2, 6, None)
        .unwrap());
    assert!(rt.has_cached_vq_expert(1, 3));

    // P0-4: If `free_device_buffer` fails during shrink, chunk handle and slot metadata MUST NOT
    // be popped/orphaned prior to the driver release succeeding.
    cortex.fail_next_free = Some(CortexError::CudaCallFailed {
        api: "cuMemFree(injected)",
        code: 700,
    });
    assert_eq!(
        rt.resize_vq_expert_cache_chunks(&mut cortex, 1),
        Err(CortexError::CudaCallFailed {
            api: "cuMemFree(injected)",
            code: 700,
        })
    );
    assert_eq!(
        rt.vq_cache_active_chunks(),
        2,
        "failed free_device_buffer must not pop or leak the chunk handle"
    );
    assert_eq!(rt.vq_cache_global_capacity(), 4);
    assert!(rt.has_cached_vq_expert(1, 3));

    // Retrying shrink once transient failure clears MUST cleanly release chunk 1 (`0` leaked bytes!).
    assert_eq!(rt.resize_vq_expert_cache_chunks(&mut cortex, 1).unwrap(), 2);
    assert_eq!(rt.vq_cache_active_chunks(), 1);
    assert_eq!(
        cortex.inner.live_allocated_bytes(),
        base_alloc_bytes + chunk_bytes
    );
    assert!(!rt.has_cached_vq_expert(1, 3));

    // P0-5: Non-OOM errors during grow MUST propagate instead of being silently swallowed as OOM!
    cortex.fail_next_alloc = Some(CortexError::P0WakeKickRequiredBeforeDma);
    assert_eq!(
        rt.resize_vq_expert_cache_chunks(&mut cortex, 3),
        Err(CortexError::P0WakeKickRequiredBeforeDma)
    );
    assert_eq!(rt.vq_cache_active_chunks(), 1);

    cortex.fail_next_alloc = Some(CortexError::CudaCallFailed {
        api: "cuMemAlloc(illegal_address)",
        code: 700,
    });
    assert_eq!(
        rt.resize_vq_expert_cache_chunks(&mut cortex, 3),
        Err(CortexError::CudaCallFailed {
            api: "cuMemAlloc(illegal_address)",
            code: 700,
        })
    );
    assert_eq!(rt.vq_cache_active_chunks(), 1);

    // True OOM (`CUresult == 2`) MUST still clamp gracefully.
    cortex.fail_next_alloc = Some(CortexError::CudaCallFailed {
        api: "cuMemAlloc(oom)",
        code: 2,
    });
    assert_eq!(rt.resize_vq_expert_cache_chunks(&mut cortex, 3).unwrap(), 2);
    assert_eq!(rt.vq_cache_active_chunks(), 1);

    rt.release(&mut cortex).unwrap();
    assert_eq!(cortex.inner.live_allocated_bytes(), 0);
}

#[test]
fn test_eng05_and_eng12_mtp_huge_tensor_count_oom_and_zero_vram_leak_on_init_err() {
    // ENG-05: 64-byte crafted hot image file claiming `tensor_count = u32::MAX` (256 GiB descriptor
    // table) MUST fail closed BEFORE allocating `desc_table_bytes`.
    let tmp_dir = std::env::temp_dir();
    let crafted_path = tmp_dir.join(format!(
        "eng05_mtp_oom_{}.saebyeok-mtp-hot",
        std::process::id()
    ));
    let hdr = HotWeightsHeader::new(
        16,
        1,
        1,
        16,
        32,
        2,
        1,
        8,
        8,
        1,
        1,
        8,
        4,
        2,
        1,
        10_000.0,
        1,
        u32::MAX,
    )
    .with_abi_version_v3();
    std::fs::write(&crafted_path, hdr.to_le_bytes()).expect("write crafted 64B header");

    let mut sim = SimHotCortex::new(4).unwrap();
    assert!(HotGpuModelRuntime::load_mtp_from_file(&mut sim, &crafted_path, 32).is_err());
    assert_eq!(
        sim.live_allocated_bytes(),
        0,
        "failed load_mtp_from_file must leak 0 GPU bytes"
    );
    let _ = std::fs::remove_file(&crafted_path);

    // ENG-12: `finish_runtime_init` and `load_from_bytes` error exits MUST free all previously
    // allocated GPU buffers (`weights_buf`, `state_buf`, `deltanet_slot_b_buf`, `scratch_buf`).
    let cfg = make_256_test_config(2, 2);
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0xE012_CAFE);
    let hot_bytes = build_hot_image_with_hot_expert_cap(&model, true, true, 2);
    sim.wake_p0_if_needed().unwrap();
    sim.set_simulated_alloc_limit_bytes(Some(hot_bytes.len()));
    let err = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot_bytes, 16);
    assert!(
        err.is_err(),
        "expected simulated VRAM OOM during finish_runtime_init"
    );
    assert_eq!(
        sim.live_allocated_bytes(),
        0,
        "ENG-12: failed finish_runtime_init leaked GPU VRAM"
    );
    sim.set_simulated_alloc_limit_bytes(None);
}

#[test]
fn test_v34_q4_elastic_cache_q24_40_zero_lsb_drift_and_10x_shrink_grow_zero_leak() {
    use super::q4_superblock_dp4a::{
        eval_q4_expert_into_q24_40_exact, pack_cold_expert_q4_ffn_payload,
        quantize_f32_slice_to_q8_1,
    };
    use saebyeok_contract::{
        WeightQuantKind, IQ4_XS_SLOTS_PER_64MIB_CHUNK, Q4_K_SLOTS_PER_64MIB_CHUNK,
    };

    // Proportional headroom: F_t >= max(0.12 * V_total, 768 MiB)
    let (chunks_12g, _, floor_12g, slots_iq4) = plan_q4_elastic_cache_chunks(
        WeightQuantKind::Iq4Xs,
        12288.0,
        5000.0,
        0.12,
        0,
        64,
        40,
        256,
        0,
        2048,
        512,
    );
    assert_eq!(slots_iq4, IQ4_XS_SLOTS_PER_64MIB_CHUNK);
    assert!((floor_12g - 1474.56).abs() < 1e-6);
    assert!(chunks_12g > 0 && (5000.0 - (chunks_12g as f64) * 64.0) >= floor_12g);

    let (_, _, floor_4g, slots_q4k) = plan_q4_elastic_cache_chunks(
        WeightQuantKind::Q4K,
        4096.0,
        2000.0,
        0.12,
        0,
        64,
        40,
        256,
        0,
        2048,
        512,
    );
    assert_eq!(slots_q4k, Q4_K_SLOTS_PER_64MIB_CHUNK);
    assert!((floor_4g - 768.0).abs() < 1e-6);

    // 256x256 synthetic 2L model with 4 cold experts per layer -> verify SimHotCortex GPU Q4 2D
    // Q24.40 accumulation == CPU exact integer Q24.40 (`0 LSB` drift) AND 10x shrink/grow 0 B leak.
    let cfg = make_256_test_config(2, 4);
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x34_04_99);
    let hot_bytes = build_hot_image_with_hot_expert_cap(&model, true, true, 0);
    let mut sim = SimHotCortex::new(2).unwrap();
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot_bytes, 16).unwrap();
    let base_alloc = sim.live_allocated_bytes();

    for quant in [WeightQuantKind::Iq4Xs, WeightQuantKind::Q4K] {
        let mut experts_q4 = Vec::new();
        for e in 0..4usize {
            let ef = (e + 1) as f32;
            let gate: Vec<f32> = (0..256 * 256)
                .map(|k| ((k as f32) * 0.021 + ef).sin() * 0.30)
                .collect();
            let up: Vec<f32> = (0..256 * 256)
                .map(|k| ((k as f32) * 0.017 - ef).cos() * 0.30)
                .collect();
            let down: Vec<f32> = (0..256 * 256)
                .map(|k| ((k as f32) * 0.013 + ef * 0.5).sin() * 0.30)
                .collect();
            let (hdr, buf) = pack_cold_expert_q4_ffn_payload(quant, 256, 256, &gate, &up, &down)
                .expect("pack Q4FF");
            experts_q4.push((hdr, buf));
        }
        let slot_stride = (experts_q4[0].0.total_payload_bytes as usize + 63) & !63;
        let chunk_bytes = slot_stride * 4;
        rt.init_elastic_q4_expert_cache(&mut sim, quant, chunk_bytes, 1)
            .expect("init elastic Q4 cache");

        // 10x shrink/grow cycles + full release check
        for cycle in 0..10usize {
            let target = if cycle % 2 == 0 { 0 } else { 1 };
            let got_slots = rt.resize_vq_expert_cache_chunks(&mut sim, target).unwrap();
            assert_eq!(got_slots, target * 4);
            if target == 0 {
                assert_eq!(sim.live_allocated_bytes(), base_alloc);
            }
        }
        assert_eq!(rt.resize_vq_expert_cache_chunks(&mut sim, 1).unwrap(), 4);
        for (e, (_, buf)) in experts_q4.iter().enumerate() {
            assert!(rt
                .evict_or_upload_q4_expert_global(&mut sim, 0, e as u32, buf, 10, None)
                .expect("upload Q4 expert"));
        }

        // Verify mismatched quant fails closed
        let other_q = if quant == WeightQuantKind::Iq4Xs {
            WeightQuantKind::Q4K
        } else {
            WeightQuantKind::Iq4Xs
        };
        let (_, bad_buf) = pack_cold_expert_q4_ffn_payload(
            other_q,
            256,
            256,
            &vec![0.1f32; 256 * 256],
            &vec![0.1f32; 256 * 256],
            &vec![0.1f32; 256 * 256],
        )
        .unwrap();
        assert!(rt
            .evict_or_upload_q4_expert_global(&mut sim, 0, 0, &bad_buf, 10, None)
            .is_err());

        // Compare GPU Q4 2D Q24.40 accumulation against CPU exact Q24.40 across 0%/50%/100% splits
        let mut h_init = vec![0.0f32; 256];
        rt.begin_token_hidden(3, &mut h_init).unwrap();
        let h_refs: [&[f32]; 1] = [&h_init];
        let pos_thws = [[0u32, 0u32, 0u32]];
        let router_ws = [0.4f32, 0.3f32, 0.2f32, 0.1f32];

        // Evaluate 0%, 50%, 100% GPU split and verify bit-exact 0-ULP hidden state parity!
        let mut outputs_by_split: Vec<Vec<f32>> = Vec::new();
        for &gpu_count in &[0usize, 2usize, 4usize] {
            rt.reset_state(&mut sim).unwrap();
            rt.begin_token_batch_on_device(&mut sim, &h_refs, &pos_thws, 1)
                .unwrap();
            let mut topk_ids = [[0u32; 16]; 4];
            let mut topk_w = [[0.0f32; 16]; 4];
            let mut disp = [0.0f32; 4];
            rt.run_layer_attn_and_router_topk_batch_on_device(
                &mut sim,
                0,
                0,
                1,
                2,
                &mut topk_ids,
                &mut topk_w,
                &mut disp,
            )
            .unwrap();
            let mut pn = vec![0.0f32; 256];
            {
                let mut pn_refs: [&mut [f32]; 1] = [&mut pn];
                rt.download_layer_post_norm_batch_on_demand(&mut sim, 0b0001, &mut pn_refs)
                    .unwrap();
            }
            let mut x_q8 = vec![0u8; Q8_1_BLOCK_BYTES];
            quantize_f32_slice_to_q8_1(&pn, &mut x_q8).unwrap();

            let gpu_pairs: Vec<(u32, f32)> = (0..gpu_count)
                .map(|e| (e as u32, router_ws[e]))
                .collect();
            let per_tok: [&[(u32, f32)]; 1] = [&gpu_pairs];
            rt.enqueue_layer_gpu_experts_2d_q24_40_on_device(&mut sim, 0, 1, &per_tok, false)
                .expect("Q4 2D GPU Q24.40");

            let mut cpu_acc = vec![0i64; 256];
            for e in gpu_count..4 {
                eval_q4_expert_into_q24_40_exact(
                    &experts_q4[e].0,
                    &experts_q4[e].1,
                    &x_q8,
                    router_ws[e],
                    &mut cpu_acc,
                )
                .expect("cpu Q4 exact");
            }
            let cpu_slice: [&[i64]; 1] = [&cpu_acc];
            let cpu_mask = if gpu_count < 4 { 0b0001 } else { 0 };
            rt.enqueue_commit_layer_q24_40_on_device(
                &mut sim,
                0,
                1,
                if cpu_mask != 0 { Some(&cpu_slice) } else { None },
                cpu_mask,
            )
            .unwrap();
            let mut h_out = vec![0.0f32; 256];
            {
                let mut r: [&mut [f32]; 1] = [&mut h_out];
                rt.download_hidden_batch_on_device(&mut sim, 1, &mut r)
                    .unwrap();
            }
            outputs_by_split.push(h_out);
        }
        assert_eq!(
            outputs_by_split[1], outputs_by_split[0],
            "quant={quant:?} 50% GPU vs 0% GPU split produced non-zero ULP Q24.40 drift!"
        );
        assert_eq!(
            outputs_by_split[2], outputs_by_split[0],
            "quant={quant:?} 100% GPU vs 0% GPU split produced non-zero ULP Q24.40 drift!"
        );
        assert_eq!(rt.resize_vq_expert_cache_chunks(&mut sim, 0).unwrap(), 0);
        assert_eq!(sim.live_allocated_bytes(), base_alloc);
    }

    rt.release(&mut sim).unwrap();
    assert_eq!(
        sim.live_allocated_bytes(),
        0,
        "0 B VRAM leak after full release"
    );
}

#[test]
fn test_v34_b0_gpu_ptx_lm_head_lora_m1_to_m4_parity_and_zero_leak() {
    let cfg = make_256_test_config(2, 2);
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0xB0_10EA);
    let hot_bytes = build_hot_image_with_hot_expert_cap(&model, true, true, 2);
    let mut sim = SimHotCortex::new(2).unwrap();
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot_bytes, 16).unwrap();
    let base_alloc = sim.live_allocated_bytes();

    let h_dim = rt.header().hidden_dim as usize;
    let vocab = rt.header().vocab_size as usize;
    let rank = 16usize;
    let scale = 0.25f32;
    let a_f32: Vec<f32> = (0..rank * h_dim)
        .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.01)
        .collect();
    let b_f32: Vec<f32> = (0..vocab * rank)
        .map(|i| (((i * 31 + 7) % 89) as f32 - 44.0) * 0.01)
        .collect();
    let b_bf16_bytes: Vec<u8> = b_f32
        .iter()
        .flat_map(|&v| {
            let bits = (v.to_bits() >> 16) as u16;
            bits.to_le_bytes()
        })
        .collect();
    let b_f32_bytes: Vec<u8> = b_f32.iter().flat_map(|v| v.to_le_bytes()).collect();

    let h_vecs: Vec<Vec<f32>> = (0..4usize)
        .map(|m| {
            (0..h_dim)
                .map(|i| (((m * h_dim + i) as f32) * 0.07).sin() * 0.6)
                .collect()
        })
        .collect();
    let h_refs: Vec<&[f32]> = h_vecs.iter().map(Vec::as_slice).collect();
    let pos_thws = [[0u32; 3], [1, 1, 1], [2, 2, 2], [3, 3, 3]];

    // Test both BF16 and F32 LoRA B paths across M = 1..=4
    for (b_is_bf16, b_bytes) in [(true, &b_bf16_bytes[..]), (false, &b_f32_bytes[..])] {
        rt.begin_token_batch_on_device(&mut sim, &h_refs, &pos_thws, 4)
            .unwrap();
        let mut base_logits = vec![0.0f32; 4 * vocab];
        rt.run_final_lm_head_batch_logits_on_device(&mut sim, 4, &mut base_logits)
            .expect("baseline batch logits");

        rt.upload_lm_head_lora(&mut sim, rank, scale, &a_f32, b_bytes, b_is_bf16)
            .expect("upload GPU lm_head LoRA");
        assert!(rt.has_gpu_lm_head_lora());
        assert!(sim.live_allocated_bytes() > base_alloc);

        for m_width in 1..=4usize {
            rt.begin_token_batch_on_device(
                &mut sim,
                &h_refs[..m_width],
                &pos_thws[..m_width],
                m_width,
            )
            .unwrap();
            let mut got_logits = vec![0.0f32; m_width * vocab];
            rt.run_final_lm_head_batch_logits_on_device(&mut sim, m_width, &mut got_logits)
                .expect("LoRA batch logits");

            let mut argmax_ids = [0u32; 4];
            let mut top1_probs = [0.0f32; 4];
            let mut entropies = [0.0f32; 4];
            rt.run_final_lm_head_greedy_stats_batch_on_device(
                &mut sim,
                m_width,
                &mut argmax_ids,
                &mut top1_probs,
                &mut entropies,
            )
            .expect("LoRA greedy stats batch");

            for m in 0..m_width {
                let mut best_id = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for v in 0..vocab {
                    let val = got_logits[m * vocab + v];
                    if val > best_v {
                        best_v = val;
                        best_id = v;
                    }
                }
                assert_eq!(argmax_ids[m] as usize, best_id);
                assert!(top1_probs[m] > 0.0 && top1_probs[m] <= 1.0001);
                let diff_norm: f32 = (0..vocab)
                    .map(|v| (got_logits[m * vocab + v] - base_logits[m * vocab + v]).abs())
                    .sum();
                assert!(diff_norm > 1e-3, "GPU LoRA produced zero logit delta");
            }
        }

        rt.clear_lm_head_lora(&mut sim).expect("clear LoRA");
        assert!(!rt.has_gpu_lm_head_lora());
        assert_eq!(
            sim.live_allocated_bytes(),
            base_alloc,
            "LoRA clear leaked VRAM"
        );
    }

    rt.release(&mut sim).unwrap();
    assert_eq!(sim.live_allocated_bytes(), 0);
}

#[test]
fn test_v34_c2_deltanet_chunk_m4_f16_kv_zero_centered_norm_and_wave_split_parity() {
    let mut sim = SimHotCortex::new(4).unwrap();
    sim.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut sim).unwrap();

    // 1) Wave split spec (rows <= 512 -> 2 warps/block = 64 threads)
    let small_spec = KernelLaunchSpec::for_dp4a_gemv_dscale_wave_split(256, 0);
    assert_eq!(small_spec.block_dim, [64, 1, 1]);
    assert_eq!(small_spec.grid_dim, [128, 1, 1]);
    let big_spec = KernelLaunchSpec::for_dp4a_gemv_dscale_wave_split(2048, 0);
    assert_eq!(big_spec.block_dim, [256, 1, 1]);
    assert_eq!(big_spec.grid_dim, [256, 1, 1]);

    // 2) Zero-centered RMSNorm `(1 + w)` parity
    let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.21).sin() * 0.9).collect();
    let w: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.13).cos() * 0.25).collect();
    let bx = sim.alloc_device_buffer(64 * 4).unwrap();
    let bw = sim.alloc_device_buffer(32 * 4).unwrap();
    let bo = sim.alloc_device_buffer(64 * 4).unwrap();
    sim.upload_device_buffer(
        bx,
        0,
        &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();
    sim.upload_device_buffer(
        bw,
        0,
        &w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();
    sim.launch_kernel_with_args(
        &KernelLaunchSpec::single_layer_1d(BUILTIN_RMSNORM_ZERO_CENTERED_F32_MODULE_ID, 2, 32, 0),
        &[
            KernelArg::DeviceBuffer {
                buffer_id: bx,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: bw,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: bo,
                byte_offset: 0,
            },
            KernelArg::U32(2),
            KernelArg::U32(32),
            KernelArg::F32(1e-6),
        ],
    )
    .unwrap();
    let mut out_raw = vec![0u8; 64 * 4];
    sim.download_device_buffer(bo, 0, &mut out_raw).unwrap();
    for h in 0..2 {
        let sq: f32 = x[h * 32..(h + 1) * 32].iter().map(|v| v * v).sum();
        let rrms = 1.0f32 / (sq / 32.0 + 1e-6).sqrt();
        for i in 0..32 {
            let exp = x[h * 32 + i] * rrms * (1.0 + w[i]);
            let off = (h * 32 + i) * 4;
            let got = f32::from_le_bytes([
                out_raw[off],
                out_raw[off + 1],
                out_raw[off + 2],
                out_raw[off + 3],
            ]);
            assert!((got - exp).abs() < 1e-5);
        }
    }
    sim.free_device_buffer(bx).unwrap();
    sim.free_device_buffer(bw).unwrap();
    sim.free_device_buffer(bo).unwrap();

    // 3) F32 -> F16 KV pack + GQA F16 KV attention step parity vs F32 GQA
    let seq_len = 4usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 16usize;
    let kv_dim = num_kv_heads * head_dim;
    let q_f32: Vec<f32> = (0..num_heads * head_dim)
        .map(|i| ((i as f32) * 0.17).sin() * 0.5)
        .collect();
    let qg_f32: Vec<f32> = (0..num_heads * head_dim)
        .map(|i| ((i as f32) * 0.11).cos() * 0.4)
        .collect();
    let k_f32: Vec<f32> = (0..seq_len * kv_dim)
        .map(|i| ((i as f32) * 0.23).cos() * 0.5)
        .collect();
    let v_f32: Vec<f32> = (0..seq_len * kv_dim)
        .map(|i| ((i as f32) * 0.19).sin() * 0.5)
        .collect();

    let b_q = sim.alloc_device_buffer(q_f32.len() * 4).unwrap();
    let b_qg = sim.alloc_device_buffer(qg_f32.len() * 4).unwrap();
    let b_kf32 = sim.alloc_device_buffer(k_f32.len() * 4).unwrap();
    let b_vf32 = sim.alloc_device_buffer(v_f32.len() * 4).unwrap();
    let b_kf16 = sim.alloc_device_buffer(k_f32.len() * 2).unwrap();
    let b_vf16 = sim.alloc_device_buffer(v_f32.len() * 2).unwrap();
    let b_out = sim.alloc_device_buffer(q_f32.len() * 4).unwrap();
    let b_sc = sim.alloc_device_buffer(num_heads * seq_len * 4).unwrap();
    sim.upload_device_buffer(
        b_q,
        0,
        &q_f32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();
    sim.upload_device_buffer(
        b_qg,
        0,
        &qg_f32
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    sim.upload_device_buffer(
        b_kf32,
        0,
        &k_f32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();
    sim.upload_device_buffer(
        b_vf32,
        0,
        &v_f32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();

    sim.launch_kernel_with_args(
        &KernelLaunchSpec::single_layer_1d(BUILTIN_F32_TO_F16_PACK_MODULE_ID, 2, 128, 0),
        &[
            KernelArg::DeviceBuffer {
                buffer_id: b_kf32,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_kf16,
                byte_offset: 0,
            },
            KernelArg::U32(k_f32.len() as u32),
        ],
    )
    .unwrap();
    sim.launch_kernel_with_args(
        &KernelLaunchSpec::single_layer_1d(BUILTIN_F32_TO_F16_PACK_MODULE_ID, 2, 128, 0),
        &[
            KernelArg::DeviceBuffer {
                buffer_id: b_vf32,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_vf16,
                byte_offset: 0,
            },
            KernelArg::U32(v_f32.len() as u32),
        ],
    )
    .unwrap();
    sim.launch_kernel_with_args(
        &KernelLaunchSpec::single_layer_1d(
            BUILTIN_GQA_ATTN_STEP_F16_KV_F32_MODULE_ID,
            num_heads as u32,
            32,
            0,
        ),
        &[
            KernelArg::DeviceBuffer {
                buffer_id: b_q,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_qg,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_kf16,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_vf16,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_out,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_sc,
                byte_offset: 0,
            },
            KernelArg::U32(seq_len as u32),
            KernelArg::U32(num_heads as u32),
            KernelArg::U32(num_kv_heads as u32),
            KernelArg::U32(head_dim as u32),
            KernelArg::U32(kv_dim as u32),
        ],
    )
    .unwrap();
    let mut gqa_out_raw = vec![0u8; q_f32.len() * 4];
    sim.download_device_buffer(b_out, 0, &mut gqa_out_raw)
        .unwrap();
    let mut ref_out = vec![0.0f32; q_f32.len()];
    let mut ref_sc = vec![0.0f32; seq_len];
    saebyeok_core::forward_oracle::gqa_attention_step_f32_with_scratch(
        &q_f32,
        Some(&qg_f32),
        &k_f32,
        &v_f32,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_dim,
        &mut ref_out,
        &mut ref_sc,
    );
    for (i, &exp) in ref_out.iter().enumerate() {
        let got = f32::from_le_bytes([
            gqa_out_raw[i * 4],
            gqa_out_raw[i * 4 + 1],
            gqa_out_raw[i * 4 + 2],
            gqa_out_raw[i * 4 + 3],
        ]);
        assert!(
            (got - exp).abs() < 2e-3,
            "GQA F16 KV err at {i}: got {got} vs ref {exp}"
        );
    }
    for id in [b_q, b_qg, b_kf32, b_vf32, b_kf16, b_vf16, b_out, b_sc] {
        sim.free_device_buffer(id).unwrap();
    }

    // 4) C2 DeltaNet grid=[nv, 4, 1] chunkwise M=4 + DELTANET_RMSNORM_GATED_BATCH_F32 parity
    let nk = 2usize;
    let nv = 4usize;
    let hd = 32usize;
    let m_w = 4usize;
    let qkv_dim = (2 * nk + nv) * hd;
    let v_dim = nv * hd;
    let qkv_batch: Vec<f32> = (0..m_w * qkv_dim)
        .map(|i| ((i as f32) * 0.09).sin() * 0.4)
        .collect();
    let b_raw: Vec<f32> = (0..m_w * nv).map(|i| ((i as f32) * 0.3).cos() * 0.5).collect();
    let a_raw: Vec<f32> = (0..m_w * nv).map(|i| ((i as f32) * 0.2).sin() * 0.5).collect();
    let a_log: Vec<f32> = (0..nv).map(|i| -1.0 - 0.1 * (i as f32)).collect();
    let dt_bias: Vec<f32> = (0..nv).map(|i| 0.05 * (i as f32)).collect();
    let z_batch: Vec<f32> = (0..m_w * v_dim)
        .map(|i| ((i as f32) * 0.13).cos() * 0.5)
        .collect();
    let g_norm: Vec<f32> = (0..hd).map(|i| 0.8 + 0.01 * (i as f32)).collect();
    let init_s: Vec<f32> = (0..nv * hd * hd)
        .map(|i| ((i as f32) * 0.017).sin() * 0.1)
        .collect();

    let b_qkv = sim.alloc_device_buffer(qkv_batch.len() * 4).unwrap();
    let b_br = sim.alloc_device_buffer(b_raw.len() * 4).unwrap();
    let b_ar = sim.alloc_device_buffer(a_raw.len() * 4).unwrap();
    let b_al = sim.alloc_device_buffer(a_log.len() * 4).unwrap();
    let b_dt = sim.alloc_device_buffer(dt_bias.len() * 4).unwrap();
    let b_sa = sim.alloc_device_buffer(init_s.len() * 4).unwrap();
    let b_sb = sim.alloc_device_buffer(init_s.len() * 4).unwrap();
    let b_dn_out = sim.alloc_device_buffer(m_w * v_dim * 4).unwrap();
    let b_z = sim.alloc_device_buffer(z_batch.len() * 4).unwrap();
    let b_gn = sim.alloc_device_buffer(g_norm.len() * 4).unwrap();
    let to_le = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    sim.upload_device_buffer(b_qkv, 0, &to_le(&qkv_batch))
        .unwrap();
    sim.upload_device_buffer(b_br, 0, &to_le(&b_raw)).unwrap();
    sim.upload_device_buffer(b_ar, 0, &to_le(&a_raw)).unwrap();
    sim.upload_device_buffer(b_al, 0, &to_le(&a_log)).unwrap();
    sim.upload_device_buffer(b_dt, 0, &to_le(&dt_bias)).unwrap();
    sim.upload_device_buffer(b_sa, 0, &to_le(&init_s)).unwrap();
    sim.upload_device_buffer(b_sb, 0, &to_le(&init_s)).unwrap();
    sim.upload_device_buffer(b_z, 0, &to_le(&z_batch)).unwrap();
    sim.upload_device_buffer(b_gn, 0, &to_le(&g_norm)).unwrap();

    sim.launch_kernel_with_args(
        &KernelLaunchSpec::single_layer_2d(
            BUILTIN_DELTANET_CHUNK_M4_F32_MODULE_ID,
            nv as u32,
            4,
            32,
            0,
        ),
        &[
            KernelArg::DeviceBuffer {
                buffer_id: b_qkv,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_br,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_ar,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_al,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_dt,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_sa,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_sb,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_dn_out,
                byte_offset: 0,
            },
            KernelArg::U32(nk as u32),
            KernelArg::U32(nv as u32),
            KernelArg::U32(hd as u32),
            KernelArg::U32(m_w as u32),
            KernelArg::U32(qkv_dim as u32),
            KernelArg::U32(v_dim as u32),
        ],
    )
    .unwrap();
    sim.launch_kernel_with_args(
        &KernelLaunchSpec::single_layer_2d(
            BUILTIN_DELTANET_RMSNORM_GATED_BATCH_F32_MODULE_ID,
            nv as u32,
            m_w as u32,
            32,
            0,
        ),
        &[
            KernelArg::DeviceBuffer {
                buffer_id: b_dn_out,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_z,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: b_gn,
                byte_offset: 0,
            },
            KernelArg::U32(nv as u32),
            KernelArg::U32(hd as u32),
            KernelArg::U32(m_w as u32),
            KernelArg::U32(v_dim as u32),
            KernelArg::U32(v_dim as u32),
            KernelArg::F32(1e-6),
            KernelArg::U32(0),
        ],
    )
    .unwrap();
    let mut dn_raw = vec![0u8; m_w * v_dim * 4];
    sim.download_device_buffer(b_dn_out, 0, &mut dn_raw)
        .unwrap();
    let mut ref_state = init_s.clone();
    let mut ref_step = vec![0.0f32; v_dim];
    for m in 0..m_w {
        saebyeok_core::forward_oracle::gated_deltanet_step_f32(
            &qkv_batch[m * qkv_dim..(m + 1) * qkv_dim],
            &z_batch[m * v_dim..(m + 1) * v_dim],
            &b_raw[m * nv..(m + 1) * nv],
            &a_raw[m * nv..(m + 1) * nv],
            &a_log,
            &dt_bias,
            &g_norm,
            &mut ref_state,
            nk,
            nv,
            hd,
            1e-6,
            &mut ref_step,
        );
        for i in 0..v_dim {
            let off = (m * v_dim + i) * 4;
            let got = f32::from_le_bytes([
                dn_raw[off],
                dn_raw[off + 1],
                dn_raw[off + 2],
                dn_raw[off + 3],
            ]);
            assert!(
                (got - ref_step[i]).abs() < 1e-4,
                "DeltaNet chunk M4 err at m={m} i={i}: {got} vs {}",
                ref_step[i]
            );
        }
    }
    for id in [
        b_qkv, b_br, b_ar, b_al, b_dt, b_sa, b_sb, b_dn_out, b_z, b_gn,
    ] {
        sim.free_device_buffer(id).unwrap();
    }
    assert_eq!(sim.live_allocated_bytes(), 0);
}

#[test]
fn test_v34_fix2_q4_1d_batched_m1_to_m4_1x_weight_read_parity() {
    use crate::hot_kernels::q4_superblock_dp4a::{
        launch_q4_gemv_q24_40_f32, launch_quantize_q8_1_f32, q4_row_dot_q24_40_exact,
        quantize_f32_block_to_q8_1, quantize_f32_matrix_q4, IQ4_XS_GEMV_Q24_40_F32_PTX,
        Q4_K_GEMV_Q24_40_F32_PTX,
    };
    use saebyeok_contract::{WeightQuantKind, Q4_SUPERBLOCK_WEIGHTS};

    // Structural proof: both Q4 GEMV kernels are strictly 1D (grid.y = 1, 0 `%ctaid.y`),
    // accumulating all M=1..4 tokens in `%rd30..%rd33` on a single weight read pass.
    for (name, ptx_bytes) in [
        ("IQ4_XS", IQ4_XS_GEMV_Q24_40_F32_PTX),
        ("Q4_K", Q4_K_GEMV_Q24_40_F32_PTX),
    ] {
        let ptx = std::str::from_utf8(ptx_bytes).expect("utf8 PTX");
        assert!(
            !ptx.contains("%ctaid.y"),
            "{name} PTX must be strictly 1D (no %ctaid.y 2D weight re-reads)"
        );
        assert!(
            ptx.contains("L_m_loop:"),
            "{name} PTX must contain fused multi-token loop"
        );
        assert!(
            ptx.contains("%rd30") && ptx.contains("%rd33"),
            "{name} PTX must hold M=4 Q24.40 accumulators"
        );
    }

    let rows = 24usize;
    let cols = 512usize;
    let num_blocks = cols / Q4_SUPERBLOCK_WEIGHTS;
    let q8_stride = num_blocks * Q8_1_BLOCK_BYTES;

    let mut weights = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let i = (r * cols + c) as f32;
            weights[r * cols + c] = (i * 0.061 + (r as f32) * 0.31).sin() * 0.8
                - (i * 0.023 + (r as f32) * 0.17).cos() * 0.25;
        }
    }
    let mut x_all = vec![0.0f32; 4 * cols];
    for m in 0..4usize {
        for c in 0..cols {
            let f = (m * cols + c) as f32;
            x_all[m * cols + c] =
                (f * 0.11 + (m as f32) * 1.3).sin() * 1.1 + (f * 0.037).cos() * 0.4;
        }
    }

    let mut sim = SimHotCortex::new(4).unwrap();
    sim.wake_p0_if_needed().unwrap();
    load_builtin_hot_kernels(&mut sim).unwrap();

    let d_x_f32 = sim.alloc_device_buffer(4 * cols * 4).unwrap();
    let d_x_q8 = sim.alloc_device_buffer(4 * q8_stride).unwrap();
    let d_out = sim.alloc_device_buffer(4 * rows * 4).unwrap();
    let x_bytes: Vec<u8> = x_all.iter().flat_map(|v| v.to_le_bytes()).collect();
    sim.upload_device_buffer(d_x_f32, 0, &x_bytes).unwrap();
    launch_quantize_q8_1_f32(
        &mut sim, d_x_f32, 0, d_x_q8, 0, cols, 4, cols, q8_stride, 0,
    )
    .unwrap();

    let mut host_q8 = vec![0u8; 4 * q8_stride];
    for m in 0..4usize {
        for b in 0..num_blocks {
            let src = &x_all[m * cols + b * 256..m * cols + (b + 1) * 256];
            let dst = &mut host_q8[m * q8_stride + b * Q8_1_BLOCK_BYTES
                ..m * q8_stride + (b + 1) * Q8_1_BLOCK_BYTES];
            quantize_f32_block_to_q8_1(src, dst).unwrap();
        }
    }

    for (quant, mod_id, row_bytes) in [
        (
            WeightQuantKind::Iq4Xs,
            BUILTIN_IQ4_XS_GEMV_Q24_40_F32_MODULE_ID,
            num_blocks * 136,
        ),
        (
            WeightQuantKind::Q4K,
            BUILTIN_Q4_K_GEMV_Q24_40_F32_MODULE_ID,
            num_blocks * 144,
        ),
    ] {
        let packed = quantize_f32_matrix_q4(quant, &weights, rows, cols).unwrap();
        let d_w = sim.alloc_device_buffer(packed.len()).unwrap();
        sim.upload_device_buffer(d_w, 0, &packed).unwrap();

        for m_width in 1..=4usize {
            let before = sim.module_launch_count(mod_id);
            launch_q4_gemv_q24_40_f32(
                &mut sim,
                quant,
                d_w,
                0,
                d_x_q8,
                0,
                d_out,
                0,
                rows,
                cols,
                m_width,
                q8_stride,
                rows,
                0,
            )
            .unwrap();
            assert_eq!(
                sim.module_launch_count(mod_id) - before,
                1,
                "{quant:?} M={m_width} must execute in 1 single 1D launch"
            );

            let mut out_raw = vec![0u8; m_width * rows * 4];
            sim.download_device_buffer(d_out, 0, &mut out_raw).unwrap();
            for m in 0..m_width {
                let x_tok = &host_q8[m * q8_stride..(m + 1) * q8_stride];
                for r in 0..rows {
                    let row_w = &packed[r * row_bytes..(r + 1) * row_bytes];
                    let expected =
                        q24_40_to_f32(q4_row_dot_q24_40_exact(quant, row_w, x_tok, num_blocks));
                    let off = (m * rows + r) * 4;
                    let got = f32::from_le_bytes(out_raw[off..off + 4].try_into().unwrap());
                    assert_eq!(
                        got.to_bits(),
                        expected.to_bits(),
                        "{quant:?} M={m_width} m={m} row={r} 0-ULP drift: got={got} expected={expected}"
                    );
                }
            }
        }
        sim.free_device_buffer(d_w).unwrap();
    }

    sim.free_device_buffer(d_x_f32).unwrap();
    sim.free_device_buffer(d_x_q8).unwrap();
    sim.free_device_buffer(d_out).unwrap();
    assert_eq!(sim.live_allocated_bytes(), 0);
}

fn build_w4_hot_image_from_reference(
    model: &ReferenceModelWeights4L,
    quant: saebyeok_contract::WeightQuantKind,
    lm_head_w4: bool,
) -> Vec<u8> {
    use crate::hot_kernels::q4_superblock_dp4a::quantize_f32_matrix_q4;
    use saebyeok_contract::{compute_hot_tensor_payload_crc32c, HotTensorDtypeV3};

    let cfg = &model.config;
    let h = cfg.hidden_dim;
    let i_dim = cfg.intermediate_dim;
    let gqa_attn_dim = cfg.gqa_attn_dim();
    let gqa_kv_dim = cfg.gqa_kv_dim();
    let delta_v_dim = cfg.delta_value_dim();
    let delta_conv_dim = cfg.delta_conv_dim();
    let delta_v_heads = cfg.delta_num_v_heads;
    let dtype_v3 = match quant {
        saebyeok_contract::WeightQuantKind::Iq4Xs => HotTensorDtypeV3::Iq4Xs,
        saebyeok_contract::WeightQuantKind::Q4K => HotTensorDtypeV3::Q4K,
        _ => HotTensorDtypeV3::I8RowScale,
    };

    struct Entry {
        layer: u16,
        role: HotTensorRole,
        dtype: HotTensorDtypeV3,
        expert_id: u32,
        rows: u32,
        cols: u32,
        data: Vec<u8>,
        scales: Vec<u8>,
    }
    let mut entries: Vec<Entry> = Vec::new();
    let push_f32 = |entries: &mut Vec<Entry>,
                    layer: u16,
                    role: HotTensorRole,
                    rows: usize,
                    cols: usize,
                    vals: &[f32]| {
        let mut data = vec![0u8; vals.len() * 4];
        write_f32_slice_le(vals, &mut data);
        entries.push(Entry {
            layer,
            role,
            dtype: HotTensorDtypeV3::F32,
            expert_id: 0,
            rows: rows as u32,
            cols: cols as u32,
            data,
            scales: Vec::new(),
        });
    };
    let push_i8 = |entries: &mut Vec<Entry>,
                   layer: u16,
                   role: HotTensorRole,
                   rows: usize,
                   cols: usize,
                   vals: &[f32]| {
        let (q, scales) = quantize_matrix_symmetric_i8(vals, rows, cols);
        let data: Vec<u8> = q.into_iter().map(|v| v as u8).collect();
        let mut s_bytes = vec![0u8; scales.len() * 4];
        write_f32_slice_le(&scales, &mut s_bytes);
        entries.push(Entry {
            layer,
            role,
            dtype: HotTensorDtypeV3::I8RowScale,
            expert_id: 0,
            rows: rows as u32,
            cols: cols as u32,
            data,
            scales: s_bytes,
        });
    };
    let push_q4 = |entries: &mut Vec<Entry>,
                   layer: u16,
                   role: HotTensorRole,
                   rows: usize,
                   cols: usize,
                   vals: &[f32]| {
        if cols >= 256 && cols % 256 == 0 && quant.is_unified_4bit() {
            let data = quantize_f32_matrix_q4(quant, vals, rows, cols).expect("quantize W4");
            entries.push(Entry {
                layer,
                role,
                dtype: dtype_v3,
                expert_id: 0,
                rows: rows as u32,
                cols: cols as u32,
                data,
                scales: Vec::new(),
            });
        } else {
            push_i8(entries, layer, role, rows, cols, vals);
        }
    };

    push_f32(
        &mut entries,
        HOT_LAYER_GLOBAL,
        HotTensorRole::FinalNorm,
        1,
        h,
        &model.final_norm,
    );
    if lm_head_w4 {
        push_q4(
            &mut entries,
            HOT_LAYER_GLOBAL,
            HotTensorRole::LmHead,
            cfg.vocab_size,
            h,
            &model.lm_head,
        );
    } else {
        push_i8(
            &mut entries,
            HOT_LAYER_GLOBAL,
            HotTensorRole::LmHead,
            cfg.vocab_size,
            h,
            &model.lm_head,
        );
    }
    for (l_idx, layer) in model.layers.iter().enumerate() {
        let l = l_idx as u16;
        push_f32(
            &mut entries,
            l,
            HotTensorRole::LayerAttnNorm,
            1,
            h,
            &layer.attn_norm,
        );
        push_f32(
            &mut entries,
            l,
            HotTensorRole::LayerPostAttnNorm,
            1,
            h,
            &layer.post_attn_norm,
        );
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
                push_q4(
                    &mut entries,
                    l,
                    HotTensorRole::DeltaInProjQkv,
                    delta_conv_dim,
                    h,
                    in_proj_qkv,
                );
                push_f32(
                    &mut entries,
                    l,
                    HotTensorRole::DeltaConv1d,
                    delta_conv_dim,
                    cfg.conv_kernel_dim,
                    conv1d_weight,
                );
                push_q4(
                    &mut entries,
                    l,
                    HotTensorRole::DeltaInProjZ,
                    delta_v_dim,
                    h,
                    in_proj_z,
                );
                push_f32(
                    &mut entries,
                    l,
                    HotTensorRole::DeltaInProjB,
                    delta_v_heads,
                    h,
                    in_proj_b,
                );
                push_f32(
                    &mut entries,
                    l,
                    HotTensorRole::DeltaInProjA,
                    delta_v_heads,
                    h,
                    in_proj_a,
                );
                push_f32(
                    &mut entries,
                    l,
                    HotTensorRole::DeltaALog,
                    1,
                    delta_v_heads,
                    a_log,
                );
                push_f32(
                    &mut entries,
                    l,
                    HotTensorRole::DeltaDtBias,
                    1,
                    delta_v_heads,
                    dt_bias,
                );
                push_f32(
                    &mut entries,
                    l,
                    HotTensorRole::DeltaGatedNorm,
                    1,
                    cfg.delta_head_dim,
                    gated_norm,
                );
                push_q4(
                    &mut entries,
                    l,
                    HotTensorRole::DeltaOutProj,
                    h,
                    delta_v_dim,
                    out_proj,
                );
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
                push_q4(
                    &mut entries,
                    l,
                    HotTensorRole::GqaQProj,
                    gqa_attn_dim,
                    h,
                    q_proj,
                );
                push_q4(
                    &mut entries,
                    l,
                    HotTensorRole::GqaQGateProj,
                    gqa_attn_dim,
                    h,
                    q_gate_proj,
                );
                push_q4(
                    &mut entries,
                    l,
                    HotTensorRole::GqaKProj,
                    gqa_kv_dim,
                    h,
                    k_proj,
                );
                push_q4(
                    &mut entries,
                    l,
                    HotTensorRole::GqaVProj,
                    gqa_kv_dim,
                    h,
                    v_proj,
                );
                push_f32(
                    &mut entries,
                    l,
                    HotTensorRole::GqaQNorm,
                    1,
                    cfg.head_dim,
                    q_norm,
                );
                push_f32(
                    &mut entries,
                    l,
                    HotTensorRole::GqaKNorm,
                    1,
                    cfg.head_dim,
                    k_norm,
                );
                push_q4(
                    &mut entries,
                    l,
                    HotTensorRole::GqaOProj,
                    h,
                    gqa_attn_dim,
                    o_proj,
                );
            }
        }
        push_f32(
            &mut entries,
            l,
            HotTensorRole::MoeRouterGate,
            cfg.experts_per_layer,
            h,
            &layer.moe_router_gate,
        );
        if let Some(ref sh) = layer.shared_expert {
            push_q4(
                &mut entries,
                l,
                HotTensorRole::SharedExpertGate,
                i_dim,
                h,
                &sh.gate_proj,
            );
            push_q4(
                &mut entries,
                l,
                HotTensorRole::SharedExpertUp,
                i_dim,
                h,
                &sh.up_proj,
            );
            push_q4(
                &mut entries,
                l,
                HotTensorRole::SharedExpertDown,
                h,
                i_dim,
                &sh.down_proj,
            );
        }
        if let Some(ref sg) = layer.shared_expert_scalar_gate {
            push_f32(
                &mut entries,
                l,
                HotTensorRole::SharedExpertScalarGate,
                1,
                h,
                sg,
            );
        }
    }
    let mut embed_bf16 = Vec::with_capacity(model.token_embed.len() * 2);
    for &v in &model.token_embed {
        embed_bf16.extend_from_slice(&f32_to_bf16_le(v));
    }
    entries.push(Entry {
        layer: HOT_LAYER_GLOBAL,
        role: HotTensorRole::TokenEmbed,
        dtype: HotTensorDtypeV3::BF16,
        expert_id: 0,
        rows: cfg.vocab_size as u32,
        cols: h as u32,
        data: embed_bf16,
        scales: Vec::new(),
    });

    let tensor_count = entries.len();
    let header = HotWeightsHeader::new(
        cfg.vocab_size as u32,
        cfg.num_layers as u16,
        cfg.deltanet_stride as u16,
        cfg.hidden_dim as u32,
        cfg.intermediate_dim as u32,
        cfg.num_heads as u16,
        cfg.num_kv_heads as u16,
        cfg.head_dim as u16,
        cfg.rotary_dim as u16,
        cfg.delta_num_k_heads as u16,
        cfg.delta_num_v_heads as u16,
        cfg.delta_head_dim as u16,
        cfg.conv_kernel_dim as u16,
        cfg.experts_per_layer as u16,
        cfg.active_top_k as u16,
        cfg.rope_theta,
        ((cfg.rms_eps * 1e6).round() as u32).max(1),
        tensor_count as u32,
    )
    .with_abi_version_v3();

    let meta_end = HOT_WEIGHTS_HEADER_SIZE + tensor_count * HOT_TENSOR_DESCRIPTOR_SIZE;
    let mut cursor = align_up_64(meta_end).unwrap();
    let mut descs = Vec::with_capacity(tensor_count);
    let mut spans = Vec::with_capacity(tensor_count);
    for e in entries {
        let data_off = cursor;
        cursor = align_up_64(cursor + e.data.len()).unwrap();
        let (scale_off, scale_len) = if e.scales.is_empty() {
            (0usize, 0u64)
        } else {
            let s_off = cursor;
            cursor = align_up_64(cursor + e.scales.len()).unwrap();
            (s_off, e.scales.len() as u64)
        };
        let crc = compute_hot_tensor_payload_crc32c(&e.data, &e.scales);
        descs.push(HotTensorDescriptor::new_v3_w4(
            e.layer,
            e.role as u16,
            e.dtype,
            e.expert_id,
            e.rows,
            e.cols,
            data_off as u64,
            e.data.len() as u64,
            scale_off as u64,
            scale_len,
            crc,
        ));
        spans.push((data_off, e.data, scale_off, e.scales));
    }
    let mut img = vec![0u8; cursor];
    img[..HOT_WEIGHTS_HEADER_SIZE].copy_from_slice(&header.to_le_bytes());
    for (idx, d) in descs.iter().enumerate() {
        let off = HOT_WEIGHTS_HEADER_SIZE + idx * HOT_TENSOR_DESCRIPTOR_SIZE;
        img[off..off + HOT_TENSOR_DESCRIPTOR_SIZE].copy_from_slice(&d.to_le_bytes());
    }
    for (data_off, data, scale_off, scales) in spans {
        img[data_off..data_off + data.len()].copy_from_slice(&data);
        if !scales.is_empty() {
            img[scale_off..scale_off + scales.len()].copy_from_slice(&scales);
        }
    }
    img
}

#[test]
fn test_v34_fix3a_shared_q8_1_quantize_deduplication_on_w4_layers() {
    use saebyeok_contract::WeightQuantKind;

    let cfg = make_256_test_config(2, 2); // L0 = DeltaNet, L1 = GQA, both with SharedExpert
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0xF3A0_1234);
    let hot_bytes = build_w4_hot_image_from_reference(&model, WeightQuantKind::Q4K, true);
    let mut sim = SimHotCortex::new(2).unwrap();
    let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot_bytes, 16).unwrap();

    let h_dim = rt.header().hidden_dim as usize;
    let num_experts = rt.header().experts_per_layer as usize;
    let x_vec: Vec<f32> = (0..h_dim).map(|i| ((i as f32) * 0.13).sin() * 0.7).collect();
    rt.begin_token_on_device(&mut sim, &x_vec, [0, 0, 0])
        .unwrap();

    // Layer 0 (DeltaNet): in_proj_qkv + in_proj_z share 1 quantize, out_proj = 1,
    // post_norm (shared.gate + shared.up) = 1, shared.down = 1 -> total 4 quantizes for 6 Q4 projections!
    let q_before_l0 = sim.module_launch_count(BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID);
    let mut post_norm = vec![0.0f32; h_dim];
    let mut router_logits = vec![0.0f32; num_experts];
    rt.run_layer_attn_and_router_on_device(&mut sim, 0, 0, &mut post_norm, &mut router_logits)
        .unwrap();
    rt.enqueue_shared_expert_on_device(&mut sim, 0).unwrap();
    let q_l0 = sim.module_launch_count(BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID) - q_before_l0;
    assert_eq!(
        q_l0, 4,
        "DeltaNet W4 layer with 6 Q4 projections must share q8_1 and issue only 4 quantize launches (got {q_l0})"
    );

    // Layer 1 (GQA): q + q_gate + k + v share 1 quantize (4 projections -> 1 launch!),
    // o_proj = 1, post_norm (shared.gate + shared.up) = 1, shared.down = 1 -> total 4 quantizes for 8 Q4 projections!
    let q_before_l1 = sim.module_launch_count(BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID);
    rt.run_layer_attn_and_router_on_device(&mut sim, 1, 0, &mut post_norm, &mut router_logits)
        .unwrap();
    rt.enqueue_shared_expert_on_device(&mut sim, 1).unwrap();
    let q_l1 = sim.module_launch_count(BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID) - q_before_l1;
    assert_eq!(
        q_l1, 4,
        "GQA W4 layer with 8 Q4 projections must share q8_1 and issue only 4 quantize launches (got {q_l1})"
    );

    rt.release(&mut sim).unwrap();
    assert_eq!(sim.live_allocated_bytes(), 0);
}

#[test]
fn test_v34_fix3b_shortlist_lm_head_hit_fallback_mask_and_m1_to_m4_parity_i8_and_q4() {
    use saebyeok_contract::WeightQuantKind;

    let mut cfg = make_256_test_config(2, 2);
    cfg.vocab_size = 256;
    let mut model = ReferenceModelWeights4L::new_synthetic(cfg, 0xF3B0_5678);
    let h = model.config.hidden_dim;
    let vocab = model.config.vocab_size;

    model.final_norm.fill(1.0);
    model.lm_head.fill(0.0);
    let pat_a: Vec<f32> = (0..h).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let pat_b: Vec<f32> = (0..h)
        .map(|i| if (i / 2) % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    for c in 0..h {
        model.lm_head[7 * h + c] = pat_a[c] * 2.0;
        model.lm_head[19 * h + c] = pat_a[c] * 0.4;
        model.lm_head[211 * h + c] = pat_b[c] * 2.0;
    }

    let shortlist_ids: Vec<u32> = (0u32..32u32).collect(); // includes 7 & 19; excludes 211!
    for (label, lm_head_w4) in [("I8RowScale", false), ("Q4K", true)] {
        let hot_bytes = if lm_head_w4 {
            build_w4_hot_image_from_reference(&model, WeightQuantKind::Q4K, true)
        } else {
            build_hot_image_with_hot_expert_cap(&model, true, true, 0)
        };
        let mut sim = SimHotCortex::new(2).unwrap();
        let mut rt = HotGpuModelRuntime::load_from_bytes(&mut sim, &hot_bytes, 16).unwrap();
        rt.upload_shortlist_ids(&mut sim, &shortlist_ids).unwrap();

        let pos_thws = [[0u32; 3], [1, 1, 1], [2, 2, 2], [3, 3, 3]];

        // 1. All-certified shortlist hits across M = 1..=4
        for m_width in 1..=4usize {
            let h_refs: Vec<&[f32]> = vec![&pat_a[..]; m_width];
            rt.begin_token_batch_on_device(&mut sim, &h_refs, &pos_thws[..m_width], m_width)
                .unwrap();
            let hits_before = rt.lm_head_shortlist_hits();
            let fb_before = rt.lm_head_shortlist_fallbacks();
            let mut argmax_ids = [0u32; 4];
            let mut top1_probs = [0.0f32; 4];
            let mut entropies = [0.0f32; 4];
            rt.run_final_lm_head_greedy_stats_batch_on_device(
                &mut sim,
                m_width,
                &mut argmax_ids,
                &mut top1_probs,
                &mut entropies,
            )
            .unwrap();
            assert_eq!(
                rt.lm_head_shortlist_hits() - hits_before,
                m_width as u64,
                "{label} M={m_width}: expected all {m_width} tokens certified on shortlist"
            );
            assert_eq!(
                rt.lm_head_shortlist_fallbacks() - fb_before,
                0,
                "{label} M={m_width}: certified tokens must NOT trigger full-vocab fallback"
            );
            for m in 0..m_width {
                assert_eq!(
                    argmax_ids[m], 7,
                    "{label} M={m_width} m={m} shortlist argmax"
                );
                assert!(
                    top1_probs[m] >= 0.90,
                    "{label} M={m_width} m={m} top1_prob={}",
                    top1_probs[m]
                );
            }
        }

        // 2. Mixed M=4 batch: tokens 0,2 -> pat_a (shortlist hit = 7); tokens 1,3 -> pat_b (fallback = 211)
        let mixed_refs: [&[f32]; 4] = [&pat_a, &pat_b, &pat_a, &pat_b];
        rt.begin_token_batch_on_device(&mut sim, &mixed_refs, &pos_thws, 4)
            .unwrap();
        let mut full_logits = vec![0.0f32; 4 * vocab];
        rt.run_final_lm_head_batch_logits_on_device(&mut sim, 4, &mut full_logits)
            .unwrap();

        rt.begin_token_batch_on_device(&mut sim, &mixed_refs, &pos_thws, 4)
            .unwrap();
        let hits_before = rt.lm_head_shortlist_hits();
        let fb_before = rt.lm_head_shortlist_fallbacks();
        let mut argmax_ids = [0u32; 4];
        let mut top1_probs = [0.0f32; 4];
        let mut entropies = [0.0f32; 4];
        rt.run_final_lm_head_greedy_stats_batch_on_device(
            &mut sim,
            4,
            &mut argmax_ids,
            &mut top1_probs,
            &mut entropies,
        )
        .unwrap();
        assert_eq!(
            rt.lm_head_shortlist_hits() - hits_before,
            2,
            "{label}: 2 shortlist hits"
        );
        assert_eq!(
            rt.lm_head_shortlist_fallbacks() - fb_before,
            2,
            "{label}: 2 lossless fallbacks"
        );
        assert_eq!(
            argmax_ids,
            [7, 211, 7, 211],
            "{label}: mixed batch argmax mismatch"
        );
        for m in 0..4usize {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_id = 0usize;
            for v in 0..vocab {
                let lv = full_logits[m * vocab + v];
                if lv > best_v {
                    best_v = lv;
                    best_id = v;
                }
            }
            assert_eq!(
                argmax_ids[m] as usize, best_id,
                "{label} m={m} must match full-vocab argmax"
            );
        }

        // 3. Single-token greedy stats wrapper (`run_final_lm_head_greedy_stats_on_device`)
        rt.begin_token_on_device(&mut sim, &pat_a, [0, 0, 0])
            .unwrap();
        let (tok_hit, p_hit, _) = rt.run_final_lm_head_greedy_stats_on_device(&mut sim).unwrap();
        assert_eq!(tok_hit, 7, "{label} single-token shortlist hit");
        assert!(p_hit >= 0.90);
        rt.begin_token_on_device(&mut sim, &pat_b, [0, 0, 0])
            .unwrap();
        let (tok_fb, _, _) = rt.run_final_lm_head_greedy_stats_on_device(&mut sim).unwrap();
        assert_eq!(tok_fb, 211, "{label} single-token lossless fallback");

        // 4. `valid_vocab_mask` excludes masked shortlist token 7 -> picks runner-up 19!
        let mut mask = vec![true; vocab];
        mask[7] = false;
        rt.upload_valid_vocab_mask(&mut sim, &mask).unwrap();
        rt.begin_token_on_device(&mut sim, &pat_a, [0, 0, 0])
            .unwrap();
        let (tok_masked, _, _) = rt.run_final_lm_head_greedy_stats_on_device(&mut sim).unwrap();
        assert_eq!(
            tok_masked, 19,
            "{label} masked shortlist token 7 must select runner-up 19"
        );

        rt.release(&mut sim).unwrap();
        assert_eq!(sim.live_allocated_bytes(), 0);
    }
}

#[test]
fn test_g_opt_4_5_7_i8_2d_v4_parity_shared_expert_prelaunch_and_fast_reset_state() {
    // 1. [G-OPT-4] Structural verification of 16-byte aligned `ld.global.v4.u32` 128-bit fast path
    // + `L_u32_fallback` unaligned fallback in `I8_2D_GATE_UP_SWIGLU_F32_PTX` & `I8_2D_DOWN_Q24_40_ADD_PTX`,
    // and single-pass `L_gate_up_loop` in `VQ165_2D_GATE_UP_SWIGLU_F32_PTX`.
    for (name, ptx_bytes) in [
        ("I8_2D_GATE_UP_SWIGLU_F32", I8_2D_GATE_UP_SWIGLU_F32_PTX),
        ("I8_2D_DOWN_Q24_40_ADD", I8_2D_DOWN_Q24_40_ADD_PTX),
    ] {
        let ptx = core::str::from_utf8(ptx_bytes).expect("valid utf8 PTX");
        assert!(
            ptx.contains("ld.global.v4.u32"),
            "{name} must contain 128-bit ld.global.v4.u32 fast path"
        );
        assert!(
            ptx.contains("L_scalar4_entry"),
            "{name} must preserve unaligned u32 fallback label"
        );
    }
    let vq_gu_ptx = core::str::from_utf8(VQ165_2D_GATE_UP_SWIGLU_F32_PTX).unwrap();
    assert!(
        vq_gu_ptx.contains("L_gate_up_loop"),
        "VQ165_2D_GATE_UP_SWIGLU_F32_PTX must reuse act_i8 in single fused L_gate_up_loop"
    );

    // 2. [G-OPT-5] `run_layer_attn_shared_and_router_topk_batch_on_device` leading SharedExpert
    // stream launch (`0-ULP` parity vs baseline `run_layer_attn_and_router_topk_batch_on_device`)
    // + `download_layer_post_norm_i8_batch_on_demand` (`2 KiB + 4 B` pre-quantized DtoH parity).
    let cfg = make_256_test_config(2, 2);
    let model = ReferenceModelWeights4L::new_synthetic(cfg, 0x2026_0507);
    let hot_bytes = build_hot_image_from_reference(&model, true, true);

    let mut sim_base = SimHotCortex::new(4).unwrap();
    let mut sim_opt = SimHotCortex::new(4).unwrap();
    sim_base.wake_p0_if_needed().unwrap();
    sim_opt.wake_p0_if_needed().unwrap();
    let mut rt_base = HotGpuModelRuntime::load_from_bytes(&mut sim_base, &hot_bytes, 16).unwrap();
    let mut rt_opt = HotGpuModelRuntime::load_from_bytes(&mut sim_opt, &hot_bytes, 16).unwrap();

    let h_dim = cfg.hidden_dim;
    let mut h0 = vec![0.0f32; h_dim];
    let mut h1 = vec![0.0f32; h_dim];
    rt_base.begin_token_hidden(3, &mut h0).unwrap();
    rt_base.begin_token_hidden(9, &mut h1).unwrap();
    let h_refs: [&[f32]; 2] = [&h0, &h1];
    let pos_thws = [[0u32, 0, 0], [1, 1, 1]];

    rt_base
        .begin_token_batch_on_device(&mut sim_base, &h_refs, &pos_thws, 2)
        .unwrap();
    rt_opt
        .begin_token_batch_on_device(&mut sim_opt, &h_refs, &pos_thws, 2)
        .unwrap();

    for l in 0..cfg.num_layers {
        let mut ids_base = [[0u32; 16]; 4];
        let mut w_base = [[0.0f32; 16]; 4];
        let mut d_base = [0.0f32; 4];
        rt_base
            .run_layer_attn_and_router_topk_batch_on_device(
                &mut sim_base,
                l,
                0,
                2,
                cfg.active_top_k,
                &mut ids_base,
                &mut w_base,
                &mut d_base,
            )
            .unwrap();

        let mut ids_opt = [[0u32; 16]; 4];
        let mut w_opt = [[0.0f32; 16]; 4];
        let mut d_opt = [0.0f32; 4];
        rt_opt
            .run_layer_attn_shared_and_router_topk_batch_on_device(
                &mut sim_opt,
                l,
                0,
                2,
                cfg.active_top_k,
                &mut ids_opt,
                &mut w_opt,
                &mut d_opt,
            )
            .unwrap();
        assert_eq!(ids_opt, ids_base, "layer {l} router topk ids parity");
        assert_eq!(w_opt, w_base, "layer {l} router topk weights parity");
        assert_eq!(d_opt, d_base, "layer {l} router dispersion parity");

        // Verify `download_layer_post_norm_i8_batch_on_demand` matches CPU symmetric i8 of f32 post_norm!
        let mut pn_f32_0 = vec![0.0f32; h_dim];
        let mut pn_f32_1 = vec![0.0f32; h_dim];
        {
            let mut pn_refs: [&mut [f32]; 2] = [&mut pn_f32_0, &mut pn_f32_1];
            rt_opt
                .download_layer_post_norm_batch_on_demand(&mut sim_opt, 0b0011, &mut pn_refs)
                .unwrap();
        }
        let mut pn_i8_0 = vec![0i8; h_dim];
        let mut pn_i8_1 = vec![0i8; h_dim];
        let mut pn_scales = [0.0f32; 4];
        {
            let mut i8_refs: [&mut [i8]; 2] = [&mut pn_i8_0, &mut pn_i8_1];
            rt_opt
                .download_layer_post_norm_i8_batch_on_demand(
                    &mut sim_opt,
                    l,
                    2,
                    0b0011,
                    &mut i8_refs,
                    &mut pn_scales,
                )
                .unwrap();
        }
        for (tok_idx, (f32_row, i8_row)) in [(&pn_f32_0, &pn_i8_0), (&pn_f32_1, &pn_i8_1)]
            .into_iter()
            .enumerate()
        {
            let mut ref_i8 = vec![0i8; h_dim];
            let ref_scale = quantize_row_symmetric_i8(f32_row, &mut ref_i8);
            assert!(
                (pn_scales[tok_idx] - ref_scale).abs() <= 1e-6,
                "layer {l} tok {tok_idx} post_norm_i8 scale mismatch: {} vs {}",
                pn_scales[tok_idx],
                ref_scale
            );
            for c in 0..h_dim {
                assert!(
                    (i8_row[c] as i32 - ref_i8[c] as i32).abs() <= 1,
                    "layer {l} tok {tok_idx} col {c} post_norm_i8 mismatch: {} vs {}",
                    i8_row[c],
                    ref_i8[c]
                );
            }
        }

        let pairs0: Vec<(u32, f32)> = (0..cfg.active_top_k)
            .map(|k| (ids_base[0][k], w_base[0][k]))
            .collect();
        let pairs1: Vec<(u32, f32)> = (0..cfg.active_top_k)
            .map(|k| (ids_base[1][k], w_base[1][k]))
            .collect();
        let pair_refs: [&[(u32, f32)]; 2] = [&pairs0, &pairs1];

        rt_base
            .enqueue_layer_gpu_experts_2d_q24_40_on_device(&mut sim_base, l, 2, &pair_refs, true)
            .unwrap();
        rt_base
            .enqueue_commit_layer_q24_40_on_device(&mut sim_base, l, 2, None, 0)
            .unwrap();

        // Even with `include_shared_expert = true`, `rt_opt` MUST skip re-running SharedExpert!
        rt_opt
            .enqueue_layer_gpu_experts_2d_q24_40_on_device(&mut sim_opt, l, 2, &pair_refs, true)
            .unwrap();
        rt_opt
            .enqueue_commit_layer_q24_40_on_device(&mut sim_opt, l, 2, None, 0)
            .unwrap();
    }

    let mut logits_base = vec![0.0f32; 2 * cfg.vocab_size];
    let mut logits_opt = vec![0.0f32; 2 * cfg.vocab_size];
    rt_base
        .run_final_lm_head_batch_logits_on_device(&mut sim_base, 2, &mut logits_base)
        .unwrap();
    rt_opt
        .run_final_lm_head_batch_logits_on_device(&mut sim_opt, 2, &mut logits_opt)
        .unwrap();
    for (idx, (&b, &o)) in logits_base.iter().zip(logits_opt.iter()).enumerate() {
        assert_eq!(
            o.to_bits(),
            b.to_bits(),
            "[G-OPT-5] leading SharedExpert stream launch drifted at logit {idx}: {o} vs {b}"
        );
    }

    // 3. [G-OPT-7] On-device `ZERO_F32` kernel state zeroing in `reset_state` (`0` HtoD upload chunks!)
    let zero_launches_before = sim_opt.module_launch_count(BUILTIN_ZERO_F32_MODULE_ID);
    rt_opt.reset_state(&mut sim_opt).unwrap();
    let zero_launches_after = sim_opt.module_launch_count(BUILTIN_ZERO_F32_MODULE_ID);
    assert!(
        zero_launches_after >= zero_launches_before + 2,
        "[G-OPT-7] reset_state must zero state_buf + kv_cache_buf on-device via ZERO_F32 kernel"
    );
    let snap_zero = rt_opt
        .snapshot_prefix_state(&mut sim_opt, &[1, 2], &[], &[])
        .unwrap();
    for (_, conv_bytes, state_bytes) in &snap_zero.deltanet_layers {
        assert!(conv_bytes.iter().all(|&b| b == 0));
        assert!(state_bytes.iter().all(|&b| b == 0));
    }
    for (_, k_bytes, v_bytes) in &snap_zero.gqa_kv_layers {
        assert!(k_bytes.iter().all(|&b| b == 0));
        assert!(v_bytes.iter().all(|&b| b == 0));
    }

    // 4. [G-OPT-7] File-backed `64 KiB` read-ahead window + cached I8 scales parity & [S-1] Drop guard
    let tmp_hot_path = std::env::temp_dir().join(format!(
        "g_opt_7_embed_window_{}.saebyeok-hot",
        std::process::id()
    ));
    std::fs::write(&tmp_hot_path, &hot_bytes).unwrap();
    let mut rt_file =
        HotGpuModelRuntime::load_from_file(&mut sim_opt, &tmp_hot_path, 16).unwrap();
    for tok_id in [0u32, 1, 2, 3, 15, 31, 3, 2, 1, 0] {
        let mut h_mem = vec![0.0f32; h_dim];
        let mut h_file = vec![0.0f32; h_dim];
        rt_base.begin_token_hidden(tok_id, &mut h_mem).unwrap();
        rt_file.begin_token_hidden(tok_id, &mut h_file).unwrap();
        assert_eq!(
            h_file, h_mem,
            "64 KiB file-backed TokenEmbed window mismatch at tok_id={tok_id}"
        );
    }
    let _ = std::fs::remove_file(&tmp_hot_path);

    let drops_before = unreleased_hot_runtime_drop_count();
    rt_file.release(&mut sim_opt).unwrap();
    rt_base.release(&mut sim_base).unwrap();
    rt_opt.release(&mut sim_opt).unwrap();
    assert_eq!(
        unreleased_hot_runtime_drop_count(),
        drops_before,
        "properly released HotGpuModelRuntime must not increment unreleased_hot_runtime_drop_count"
    );
    assert_eq!(sim_base.live_allocated_bytes(), 0);
    assert_eq!(sim_opt.live_allocated_bytes(), 0);
}
