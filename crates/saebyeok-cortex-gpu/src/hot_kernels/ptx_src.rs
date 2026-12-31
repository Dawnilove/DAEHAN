// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Built-in PTX 7.0 (`sm_80+`) kernel assembly sources, module IDs, entry symbols, and
//! [`load_builtin_hot_kernels`] loader (`0` `unsafe`).

use crate::composable_kernels::{
    BUILTIN_DENSE_FFN_GATE_UP_ACT_F32_MODULE_ID,
    BUILTIN_DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_MODULE_ID, BUILTIN_GEGLU_F32_MODULE_ID,
    BUILTIN_GEMM_F32_M4_MODULE_ID, BUILTIN_HC4_GATE_REDUCE_F32_MODULE_ID,
    BUILTIN_HC4_GROUPED_RMSNORM_F32_MODULE_ID, BUILTIN_HC4_POST_INJECT_BATCH_F32_MODULE_ID,
    BUILTIN_HC4_POST_INJECT_F32_MODULE_ID, BUILTIN_HC4_PRE_MIX_F32_MODULE_ID,
    BUILTIN_HC4_REPLICATE_F32_MODULE_ID, BUILTIN_HC4_SCALE_SILU_F32_MODULE_ID,
    BUILTIN_MTP_COMBINE_HIDDEN_EMBED_F32_MODULE_ID, BUILTIN_PLE_DILATED_CONV_ADD_F32_MODULE_ID,
    BUILTIN_PLE_GATE_VFLAT_F32_MODULE_ID, BUILTIN_QSA_INDEXER_TOPK_F32_MODULE_ID,
    BUILTIN_ZERO_F32_MODULE_ID, DENSE_FFN_GATE_UP_ACT_F32_ENTRY_SYMBOL,
    DENSE_FFN_GATE_UP_ACT_F32_PTX, DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_ENTRY_SYMBOL,
    DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_PTX, GEGLU_F32_ENTRY_SYMBOL, GEGLU_F32_PTX,
    GEMM_F32_M4_ENTRY_SYMBOL, GEMM_F32_M4_PTX, HC4_GATE_REDUCE_F32_ENTRY_SYMBOL,
    HC4_GATE_REDUCE_F32_PTX, HC4_GROUPED_RMSNORM_F32_ENTRY_SYMBOL, HC4_GROUPED_RMSNORM_F32_PTX,
    HC4_POST_INJECT_BATCH_F32_ENTRY_SYMBOL, HC4_POST_INJECT_BATCH_F32_PTX,
    HC4_POST_INJECT_F32_ENTRY_SYMBOL, HC4_POST_INJECT_F32_PTX, HC4_PRE_MIX_F32_ENTRY_SYMBOL,
    HC4_PRE_MIX_F32_PTX, HC4_REPLICATE_F32_ENTRY_SYMBOL, HC4_REPLICATE_F32_PTX,
    HC4_SCALE_SILU_F32_ENTRY_SYMBOL, HC4_SCALE_SILU_F32_PTX,
    MTP_COMBINE_HIDDEN_EMBED_F32_ENTRY_SYMBOL, MTP_COMBINE_HIDDEN_EMBED_F32_PTX,
    PLE_DILATED_CONV_ADD_F32_ENTRY_SYMBOL, PLE_DILATED_CONV_ADD_F32_PTX,
    PLE_GATE_VFLAT_F32_ENTRY_SYMBOL, PLE_GATE_VFLAT_F32_PTX, QSA_INDEXER_TOPK_F32_ENTRY_SYMBOL,
    QSA_INDEXER_TOPK_F32_PTX, ZERO_F32_ENTRY_SYMBOL, ZERO_F32_PTX,
};
use crate::port::{
    CortexError, HotCortexPort, BUILTIN_DP4A_GEMV_MODULE_ID, DP4A_GEMV_ENTRY_SYMBOL, DP4A_GEMV_PTX,
};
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

use super::fused_epilogue::{
    BUILTIN_FUSED_RESIDUAL_RMSNORM_Q8_1_F32_MODULE_ID, BUILTIN_FUSED_SWIGLU_Q8_1_F32_MODULE_ID,
    FUSED_RESIDUAL_RMSNORM_Q8_1_F32_ENTRY_SYMBOL, FUSED_RESIDUAL_RMSNORM_Q8_1_F32_PTX,
    FUSED_SWIGLU_Q8_1_F32_ENTRY_SYMBOL, FUSED_SWIGLU_Q8_1_F32_PTX,
};
use super::gpu_sampler::{
    BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID, GPU_SAMPLE_TOKEN_F32_ENTRY_SYMBOL,
    GPU_SAMPLE_TOKEN_F32_PTX,
};
pub use super::ptx_v36_ext::*;
use super::q4_superblock_dp4a::{
    BUILTIN_IQ4_XS_GEMV_Q24_40_F32_MODULE_ID, BUILTIN_Q4_2D_DOWN_Q24_40_ADD_MODULE_ID,
    BUILTIN_Q4_2D_GATE_UP_SWIGLU_F32_MODULE_ID, BUILTIN_Q4_K_GEMV_Q24_40_F32_MODULE_ID,
    BUILTIN_Q4_SHORTLIST_GEMM_Q24_40_F32_MODULE_ID, BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID,
    IQ4_XS_GEMV_Q24_40_F32_ENTRY_SYMBOL, IQ4_XS_GEMV_Q24_40_F32_PTX,
    Q4_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL, Q4_2D_DOWN_Q24_40_ADD_PTX,
    Q4_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL, Q4_2D_GATE_UP_SWIGLU_F32_PTX,
    Q4_K_GEMV_Q24_40_F32_ENTRY_SYMBOL, Q4_K_GEMV_Q24_40_F32_PTX,
    Q4_SHORTLIST_GEMM_Q24_40_F32_ENTRY_SYMBOL, Q4_SHORTLIST_GEMM_Q24_40_F32_PTX,
    QUANTIZE_Q8_1_F32_ENTRY_SYMBOL, QUANTIZE_Q8_1_F32_PTX,
};
use super::rht_kv::{
    BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID, BUILTIN_RHT_KV_WRITE_PLANAR_I8_F32_MODULE_ID,
    BUILTIN_RHT_TRANSFORM_F32_MODULE_ID, GQA_ATTN_STEP_RHT_I8_KV_F32_ENTRY_SYMBOL,
    GQA_ATTN_STEP_RHT_I8_KV_F32_PTX, RHT_KV_WRITE_PLANAR_I8_F32_ENTRY_SYMBOL,
    RHT_KV_WRITE_PLANAR_I8_F32_PTX, RHT_TRANSFORM_F32_ENTRY_SYMBOL, RHT_TRANSFORM_F32_PTX,
};

/// Re-exported module ID for batched FP32 `M<=4` GEMM kernel (`saebyeok_gemm_f32_m4`).
pub(crate) const BUILTIN_HOT_GEMM_F32_M4_MODULE_ID: &str = BUILTIN_GEMM_F32_M4_MODULE_ID;

/// Built-in module ID for [`RMSNORM_F32_PTX`].
pub const BUILTIN_RMSNORM_F32_MODULE_ID: &str = "__builtin_rmsnorm_f32";
/// Entry symbol inside [`RMSNORM_F32_PTX`].
pub const RMSNORM_F32_ENTRY_SYMBOL: &str = "saebyeok_rmsnorm_f32";

/// Built-in module ID for [`ROPE_INPLACE_F32_PTX`].
pub const BUILTIN_ROPE_INPLACE_F32_MODULE_ID: &str = "__builtin_rope_inplace_f32";
/// Entry symbol inside [`ROPE_INPLACE_F32_PTX`].
pub const ROPE_INPLACE_F32_ENTRY_SYMBOL: &str = "saebyeok_rope_inplace_f32";

/// Built-in module ID for [`DELTANET_CONV1D_SILU_F32_PTX`].
pub const BUILTIN_DELTANET_CONV1D_SILU_F32_MODULE_ID: &str = "__builtin_deltanet_conv1d_silu_f32";
/// Entry symbol inside [`DELTANET_CONV1D_SILU_F32_PTX`].
pub const DELTANET_CONV1D_SILU_F32_ENTRY_SYMBOL: &str = "saebyeok_deltanet_conv1d_silu_f32";

/// Built-in module ID for [`GATED_DELTANET_STEP_F32_PTX`].
pub const BUILTIN_DELTANET_STEP_F32_MODULE_ID: &str = "__builtin_deltanet_step_f32";
/// Entry symbol inside [`GATED_DELTANET_STEP_F32_PTX`].
pub const DELTANET_STEP_F32_ENTRY_SYMBOL: &str = "saebyeok_gated_deltanet_step_f32";

/// Built-in module ID for Qwen4 `sigmoid(z)` `GatedDeltaNet` step PTX.
pub const BUILTIN_DELTANET_STEP_SIGMOID_F32_MODULE_ID: &str =
    "__builtin_deltanet_step_sigmoid_f32";
/// Entry symbol for Qwen4 `sigmoid(z)` `GatedDeltaNet` step PTX.
pub const DELTANET_STEP_SIGMOID_F32_ENTRY_SYMBOL: &str = "saebyeok_gated_deltanet_step_sigmoid_f32";

/// Build null-terminated PTX 7.0 image for `Qwen4` `GatedDeltaNet` using `sigmoid(z)` output
/// gating (`Qwen4MoeTextRMSNormGated`) instead of `Qwen3.6` `silu(z)`.
#[must_use]
pub fn build_gated_deltanet_step_sigmoid_ptx() -> Vec<u8> {
    let base = core::str::from_utf8(
        GATED_DELTANET_STEP_F32_PTX
            .strip_suffix(b"\0")
            .unwrap_or(GATED_DELTANET_STEP_F32_PTX),
    )
    .expect("GATED_DELTANET_STEP_F32_PTX is valid UTF-8");
    let mut out = base.replace(
        ".visible .entry saebyeok_gated_deltanet_step_f32(",
        ".visible .entry saebyeok_gated_deltanet_step_sigmoid_f32(",
    );
    assert!(
        out.contains(".visible .entry saebyeok_gated_deltanet_step_sigmoid_f32("),
        "failed to rename deltanet sigmoid PTX entry symbol"
    );
    for reg in ["%f8", "%f34", "%f35", "%f36", "%f37"] {
        // Note: Rust `\` line continuations strip leading indentation inside `GATED_DELTANET_STEP_F32_PTX`.
        let needle = format!(
            "mul.rn.f32 %f14, %f14, %f15;\nmul.rn.f32 {reg}, {reg}, %f14;\n"
        );
        let repl = format!("mul.rn.f32 {reg}, {reg}, %f15;\n");
        assert!(
            out.contains(&needle),
            "missing silu gate pattern for {reg} in GATED_DELTANET_STEP_F32_PTX"
        );
        out = out.replace(&needle, &repl);
    }
    assert!(
        !out.contains("mul.rn.f32 %f14, %f14, %f15;"),
        "residual silu multiplication remained in sigmoid deltanet PTX"
    );
    let mut bytes = out.into_bytes();
    bytes.push(0);
    bytes
}

/// Built-in module ID for [`GQA_ATTN_STEP_F32_PTX`].
pub const BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID: &str = "__builtin_gqa_attn_step_f32";
/// Entry symbol inside [`GQA_ATTN_STEP_F32_PTX`].
pub const GQA_ATTN_STEP_F32_ENTRY_SYMBOL: &str = "saebyeok_gqa_attn_step_f32";

/// Built-in module ID for [`SWIGLU_F32_PTX`].
pub const BUILTIN_SWIGLU_F32_MODULE_ID: &str = "__builtin_swiglu_f32";
/// Entry symbol inside [`SWIGLU_F32_PTX`].
pub const SWIGLU_F32_ENTRY_SYMBOL: &str = "saebyeok_swiglu_f32";

/// Built-in module ID for [`RESIDUAL_SCALE_ADD_F32_PTX`].
pub const BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID: &str = "__builtin_residual_scale_add_f32";
/// Entry symbol inside [`RESIDUAL_SCALE_ADD_F32_PTX`].
pub const RESIDUAL_SCALE_ADD_F32_ENTRY_SYMBOL: &str = "saebyeok_residual_scale_add_f32";

/// Built-in module ID for [`GEMV_F32_PTX`].
pub const BUILTIN_GEMV_F32_MODULE_ID: &str = "__builtin_gemv_f32";
/// Entry symbol inside [`GEMV_F32_PTX`].
pub const GEMV_F32_ENTRY_SYMBOL: &str = "saebyeok_gemv_f32";

/// Built-in module ID for [`QUANTIZE_ROW_I8_F32_PTX`].
pub const BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID: &str = "__builtin_quantize_row_i8_f32";
/// Entry symbol inside [`QUANTIZE_ROW_I8_F32_PTX`].
pub const QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL: &str = "saebyeok_quantize_row_i8_f32";

/// Built-in module ID for [`DP4A_GEMV_DSCALE_PTX`].
pub const BUILTIN_DP4A_GEMV_DSCALE_MODULE_ID: &str = "__builtin_dp4a_gemv_dscale";
/// Entry symbol inside [`DP4A_GEMV_DSCALE_PTX`].
pub const DP4A_GEMV_DSCALE_ENTRY_SYMBOL: &str = "saebyeok_dp4a_gemv_dscale_f32";

/// Built-in module ID for [`RESIDUAL_SIGMOID_SCALE_ADD_F32_PTX`].
pub const BUILTIN_RESIDUAL_SIGMOID_SCALE_ADD_F32_MODULE_ID: &str =
    "__builtin_residual_sigmoid_scale_add_f32";
/// Entry symbol inside [`RESIDUAL_SIGMOID_SCALE_ADD_F32_PTX`].
pub const RESIDUAL_SIGMOID_SCALE_ADD_F32_ENTRY_SYMBOL: &str =
    "saebyeok_residual_sigmoid_scale_add_f32";

/// Built-in module ID for [`VQ165_GEMV_DSCALE_PTX`].
pub const BUILTIN_VQ165_GEMV_DSCALE_MODULE_ID: &str = "__builtin_vq165_gemv_dscale";
/// Entry symbol inside [`VQ165_GEMV_DSCALE_PTX`].
pub const VQ165_GEMV_DSCALE_ENTRY_SYMBOL: &str = "saebyeok_vq165_gemv_dscale_f32";

/// Built-in module ID for [`LOGITS_ARGMAX_STATS_F32_PTX`].
pub const BUILTIN_LOGITS_ARGMAX_STATS_F32_MODULE_ID: &str = "__builtin_logits_argmax_stats_f32";
/// Entry symbol inside [`LOGITS_ARGMAX_STATS_F32_PTX`].
pub const LOGITS_ARGMAX_STATS_F32_ENTRY_SYMBOL: &str = "saebyeok_logits_argmax_stats_f32";

/// Built-in module ID for [`MOE_ROUTER_TOPK_F32_PTX`].
pub const BUILTIN_MOE_ROUTER_TOPK_F32_MODULE_ID: &str = "__builtin_moe_router_topk_f32";
/// Entry symbol inside [`MOE_ROUTER_TOPK_F32_PTX`].
pub const MOE_ROUTER_TOPK_F32_ENTRY_SYMBOL: &str = "saebyeok_moe_router_topk_f32";

/// Built-in module ID for [`DP4A_GEMM_M4_DSCALE_PTX`].
pub const BUILTIN_DP4A_GEMM_M4_DSCALE_MODULE_ID: &str = "__builtin_dp4a_gemm_m4_dscale";
/// Entry symbol inside [`DP4A_GEMM_M4_DSCALE_PTX`].
pub const DP4A_GEMM_M4_DSCALE_ENTRY_SYMBOL: &str = "saebyeok_dp4a_gemm_m4_dscale_f32";

/// Built-in module ID for [`BATCH_QUANTIZE_ROW_I8_F32_PTX`].
pub const BUILTIN_BATCH_QUANTIZE_ROW_I8_F32_MODULE_ID: &str = "__builtin_batch_quantize_row_i8_f32";
/// Entry symbol inside [`BATCH_QUANTIZE_ROW_I8_F32_PTX`].
pub const BATCH_QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL: &str = "saebyeok_batch_quantize_row_i8_f32";

/// Built-in module ID for [`VQ165_2D_GATE_UP_SWIGLU_F32_PTX`].
pub const BUILTIN_VQ165_2D_GATE_UP_SWIGLU_F32_MODULE_ID: &str =
    "__builtin_vq165_2d_gate_up_swiglu_f32";
/// Entry symbol inside [`VQ165_2D_GATE_UP_SWIGLU_F32_PTX`].
pub const VQ165_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL: &str = "saebyeok_vq165_2d_gate_up_swiglu_f32";

/// Built-in module ID for [`I8_2D_GATE_UP_SWIGLU_F32_PTX`].
pub const BUILTIN_I8_2D_GATE_UP_SWIGLU_F32_MODULE_ID: &str = "__builtin_i8_2d_gate_up_swiglu_f32";
/// Entry symbol inside [`I8_2D_GATE_UP_SWIGLU_F32_PTX`].
pub const I8_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL: &str = "saebyeok_i8_2d_gate_up_swiglu_f32";

/// Built-in module ID for [`VQ165_2D_DOWN_Q24_40_ADD_PTX`].
pub const BUILTIN_VQ165_2D_DOWN_Q24_40_ADD_MODULE_ID: &str = "__builtin_vq165_2d_down_q24_40_add";
/// Entry symbol inside [`VQ165_2D_DOWN_Q24_40_ADD_PTX`].
pub const VQ165_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL: &str = "saebyeok_vq165_2d_down_q24_40_add";

/// Built-in module ID for [`I8_2D_DOWN_Q24_40_ADD_PTX`].
pub const BUILTIN_I8_2D_DOWN_Q24_40_ADD_MODULE_ID: &str = "__builtin_i8_2d_down_q24_40_add";
/// Entry symbol inside [`I8_2D_DOWN_Q24_40_ADD_PTX`].
pub const I8_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL: &str = "saebyeok_i8_2d_down_q24_40_add";

/// Built-in module ID for [`Q24_40_COMMIT_HIDDEN_F32_PTX`].
pub const BUILTIN_Q24_40_COMMIT_HIDDEN_F32_MODULE_ID: &str = "__builtin_q24_40_commit_hidden_f32";
/// Entry symbol inside [`Q24_40_COMMIT_HIDDEN_F32_PTX`].
pub const Q24_40_COMMIT_HIDDEN_F32_ENTRY_SYMBOL: &str = "saebyeok_q24_40_commit_hidden_f32";

/// Built-in module ID for [`COPY_F32_PTX`].
pub const BUILTIN_COPY_F32_MODULE_ID: &str = "__builtin_copy_f32";
/// Entry symbol inside [`COPY_F32_PTX`].
pub const COPY_F32_ENTRY_SYMBOL: &str = "saebyeok_copy_f32";

/// Null-terminated PTX 7.0 (`sm_80+`) multi-head `RMSNorm` kernel (`1` warp per head).
///
/// Computes `out[h, i] = x[h, i] / sqrt(mean(x[h]^2) + eps) * weight[i]` for `h in 0..num_heads`
/// with `grid_dim = [num_heads, 1, 1]` and `block_dim = [32, 1, 1]` (safe in-place when `out == x`).
pub const RMSNORM_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_rmsnorm_f32(\n\
    .param .u64 param_x,\n\
    .param .u64 param_weight,\n\
    .param .u64 param_out,\n\
    .param .u32 param_num_heads,\n\
    .param .u32 param_head_dim,\n\
    .param .f32 param_eps\n\
)\n\
{\n\
    .reg .pred %p<4>;\n\
    .reg .b32 %r<9>;\n\
    .reg .b64 %rd<10>;\n\
    .reg .f32 %f<11>;\n\
\n\
    ld.param.u32 %r0, [param_num_heads];\n\
    ld.param.u32 %r1, [param_head_dim];\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    mov.u32 %r6, %ntid.x;\n\
    setp.ne.u32 %p0, %r6, 32;\n\
    @%p0 bra L_done;\n\
    mov.u32 %r7, %ctaid.x;\n\
    setp.ge.u32 %p0, %r7, %r0;\n\
    @%p0 bra L_done;\n\
\n\
    mov.u32 %r2, %tid.x;\n\
    ld.param.u64 %rd1, [param_x];\n\
    ld.param.u64 %rd2, [param_weight];\n\
    ld.param.u64 %rd3, [param_out];\n\
    ld.param.f32 %f1, [param_eps];\n\
\n\
    cvta.to.global.u64 %rd4, %rd1;\n\
    cvta.to.global.u64 %rd5, %rd2;\n\
    cvta.to.global.u64 %rd6, %rd3;\n\
\n\
    mul.wide.u32 %rd7, %r7, %r1;\n\
    shl.b64 %rd7, %rd7, 2;\n\
    add.u64 %rd4, %rd4, %rd7;\n\
    add.u64 %rd6, %rd6, %rd7;\n\
\n\
    mov.u32 %r3, %r2;\n\
    mov.f32 %f2, 0f00000000;\n\
\n\
L_sum_loop:\n\
    setp.ge.u32 %p1, %r3, %r1;\n\
    @%p1 bra L_reduce;\n\
    mul.wide.u32 %rd7, %r3, 4;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
    ld.global.f32 %f3, [%rd8];\n\
    fma.rn.f32 %f2, %f3, %f3, %f2;\n\
    add.u32 %r3, %r3, 32;\n\
    bra L_sum_loop;\n\
\n\
L_reduce:\n\
    mov.b32 %r4, %f2;\n\
    shfl.sync.bfly.b32 %r5, %r4, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    mov.b32 %r4, %f2;\n\
    shfl.sync.bfly.b32 %r5, %r4, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    mov.b32 %r4, %f2;\n\
    shfl.sync.bfly.b32 %r5, %r4, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    mov.b32 %r4, %f2;\n\
    shfl.sync.bfly.b32 %r5, %r4, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    mov.b32 %r4, %f2;\n\
    shfl.sync.bfly.b32 %r5, %r4, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    cvt.rn.f32.u32 %f5, %r1;\n\
    div.rn.f32 %f6, %f2, %f5;\n\
    add.rn.f32 %f6, %f6, %f1;\n\
    sqrt.rn.f32 %f7, %f6;\n\
    mov.f32 %f10, 0f3F800000;\n\
    div.rn.f32 %f8, %f10, %f7;\n\
    bar.warp.sync 0xffffffff;\n\
\n\
    mov.u32 %r3, %r2;\n\
L_norm_loop:\n\
    setp.ge.u32 %p2, %r3, %r1;\n\
    @%p2 bra L_done;\n\
    mul.wide.u32 %rd7, %r3, 4;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
    ld.global.f32 %f3, [%rd8];\n\
    add.u64 %rd9, %rd5, %rd7;\n\
    ld.global.f32 %f9, [%rd9];\n\
    mul.rn.f32 %f3, %f3, %f8;\n\
    mul.rn.f32 %f3, %f3, %f9;\n\
    add.u64 %rd8, %rd6, %rd7;\n\
    st.global.f32 [%rd8], %f3;\n\
    add.u32 %r3, %r3, 32;\n\
    bra L_norm_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) in-place half-split Partial Rotary Position Embedding kernel.
///
/// Rotates ONLY `(vec[h * head_dim + i], vec[h * head_dim + i + rotary_dim / 2])` for
/// `i in 0..(rotary_dim / 2)` using precomputed `cos[i]` and `sin[i]`, leaving `rotary_dim..head_dim`
/// unchanged for exact parity with `saebyeok_core::forward_oracle::partial_rope_inplace_f32`.
pub const ROPE_INPLACE_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_rope_inplace_f32(\n\
    .param .u64 param_vec,\n\
    .param .u64 param_cos,\n\
    .param .u64 param_sin,\n\
    .param .u32 param_num_heads,\n\
    .param .u32 param_head_dim,\n\
    .param .u32 param_rotary_dim\n\
)\n\
{\n\
    .reg .pred %p<3>;\n\
    .reg .b32 %r<13>;\n\
    .reg .b64 %rd<12>;\n\
    .reg .f32 %f<10>;\n\
\n\
    ld.param.u32 %r1, [param_num_heads];\n\
    ld.param.u32 %r2, [param_head_dim];\n\
    ld.param.u32 %r12, [param_rotary_dim];\n\
    setp.gt.u32 %p0, %r12, %r2;\n\
    @%p0 bra L_done;\n\
    shr.u32 %r3, %r12, 1;\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mul.lo.u32 %r4, %r1, %r3;\n\
    mov.u32 %r5, %ctaid.x;\n\
    mov.u32 %r6, %ntid.x;\n\
    mov.u32 %r7, %tid.x;\n\
    mad.lo.u32 %r8, %r5, %r6, %r7;\n\
    setp.ge.u32 %p1, %r8, %r4;\n\
    @%p1 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_vec];\n\
    ld.param.u64 %rd2, [param_cos];\n\
    ld.param.u64 %rd3, [param_sin];\n\
    cvta.to.global.u64 %rd4, %rd1;\n\
    cvta.to.global.u64 %rd5, %rd2;\n\
    cvta.to.global.u64 %rd6, %rd3;\n\
\n\
    div.u32 %r9, %r8, %r3;\n\
    mul.lo.u32 %r10, %r9, %r3;\n\
    sub.u32 %r10, %r8, %r10;\n\
\n\
    mul.wide.u32 %rd7, %r10, 4;\n\
    add.u64 %rd8, %rd5, %rd7;\n\
    ld.global.f32 %f1, [%rd8];\n\
    add.u64 %rd8, %rd6, %rd7;\n\
    ld.global.f32 %f2, [%rd8];\n\
\n\
    mad.lo.u32 %r11, %r9, %r2, %r10;\n\
    mul.wide.u32 %rd9, %r11, 4;\n\
    add.u64 %rd10, %rd4, %rd9;\n\
    mul.wide.u32 %rd7, %r3, 4;\n\
    add.u64 %rd11, %rd10, %rd7;\n\
\n\
    ld.global.f32 %f3, [%rd10];\n\
    ld.global.f32 %f4, [%rd11];\n\
    mul.rn.f32 %f5, %f3, %f1;\n\
    mul.rn.f32 %f6, %f4, %f2;\n\
    sub.rn.f32 %f7, %f5, %f6;\n\
    mul.rn.f32 %f5, %f3, %f2;\n\
    mul.rn.f32 %f6, %f4, %f1;\n\
    add.rn.f32 %f8, %f5, %f6;\n\
    st.global.f32 [%rd10], %f7;\n\
    st.global.f32 [%rd11], %f8;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) stateful depthwise causal `Conv1D` + `SiLU` kernel for
/// Qwen3.6 `GatedDeltaNet` (`1` thread per channel `c in 0..conv_dim`).
pub const DELTANET_CONV1D_SILU_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_deltanet_conv1d_silu_f32(\n\
    .param .u64 param_qkv_raw,\n\
    .param .u64 param_conv_weight,\n\
    .param .u64 param_conv_state,\n\
    .param .u64 param_out,\n\
    .param .u32 param_conv_dim,\n\
    .param .u32 param_kernel_dim\n\
)\n\
{\n\
    .reg .pred %p<5>;\n\
    .reg .b32 %r<12>;\n\
    .reg .b64 %rd<14>;\n\
    .reg .f32 %f<11>;\n\
\n\
    ld.param.u32 %r1, [param_conv_dim];\n\
    ld.param.u32 %r2, [param_kernel_dim];\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    mov.u32 %r3, %ctaid.x;\n\
    mov.u32 %r4, %ntid.x;\n\
    mov.u32 %r5, %tid.x;\n\
    mad.lo.u32 %r6, %r3, %r4, %r5;\n\
    setp.ge.u32 %p1, %r6, %r1;\n\
    @%p1 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_qkv_raw];\n\
    ld.param.u64 %rd2, [param_conv_weight];\n\
    ld.param.u64 %rd3, [param_conv_state];\n\
    ld.param.u64 %rd4, [param_out];\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
\n\
    sub.u32 %r7, %r2, 1;\n\
    mul.wide.u32 %rd5, %r6, %r2;\n\
    shl.b64 %rd5, %rd5, 2;\n\
    add.u64 %rd6, %rd2, %rd5;\n\
    mul.wide.u32 %rd7, %r6, 4;\n\
\n\
    mov.f32 %f1, 0f00000000;\n\
    mov.u32 %r8, 0;\n\
L_conv_loop:\n\
    setp.ge.u32 %p2, %r8, %r7;\n\
    @%p2 bra L_conv_cur;\n\
    mul.wide.u32 %rd8, %r8, %r1;\n\
    cvt.u64.u32 %rd9, %r6;\n\
    add.u64 %rd8, %rd8, %rd9;\n\
    shl.b64 %rd8, %rd8, 2;\n\
    add.u64 %rd10, %rd3, %rd8;\n\
    ld.global.f32 %f2, [%rd10];\n\
    mul.wide.u32 %rd11, %r8, 4;\n\
    add.u64 %rd12, %rd6, %rd11;\n\
    ld.global.f32 %f3, [%rd12];\n\
    fma.rn.f32 %f1, %f2, %f3, %f1;\n\
    add.u32 %r8, %r8, 1;\n\
    bra L_conv_loop;\n\
\n\
L_conv_cur:\n\
    add.u64 %rd10, %rd1, %rd7;\n\
    ld.global.f32 %f4, [%rd10];\n\
    mul.wide.u32 %rd11, %r7, 4;\n\
    add.u64 %rd12, %rd6, %rd11;\n\
    ld.global.f32 %f3, [%rd12];\n\
    fma.rn.f32 %f1, %f4, %f3, %f1;\n\
\n\
    mov.f32 %f5, 0f3F800000;\n\
    mov.f32 %f6, 0f3FB8AA3B;\n\
    mov.f32 %f7, 0fC2FC0000;\n\
    mov.f32 %f8, 0f42FC0000;\n\
    neg.f32 %f9, %f1;\n\
    mul.rn.f32 %f9, %f9, %f6;\n\
    max.f32 %f9, %f9, %f7;\n\
    min.f32 %f9, %f9, %f8;\n\
    ex2.approx.f32 %f9, %f9;\n\
    add.rn.f32 %f9, %f5, %f9;\n\
    div.rn.f32 %f9, %f5, %f9;\n\
    mul.rn.f32 %f10, %f1, %f9;\n\
    add.u64 %rd13, %rd4, %rd7;\n\
    st.global.f32 [%rd13], %f10;\n\
\n\
    setp.eq.u32 %p3, %r7, 0;\n\
    @%p3 bra L_done;\n\
    sub.u32 %r9, %r7, 1;\n\
    mov.u32 %r8, 0;\n\
L_shift_loop:\n\
    setp.ge.u32 %p4, %r8, %r9;\n\
    @%p4 bra L_store_cur;\n\
    add.u32 %r10, %r8, 1;\n\
    mul.wide.u32 %rd8, %r10, %r1;\n\
    cvt.u64.u32 %rd9, %r6;\n\
    add.u64 %rd8, %rd8, %rd9;\n\
    shl.b64 %rd8, %rd8, 2;\n\
    add.u64 %rd10, %rd3, %rd8;\n\
    ld.global.f32 %f2, [%rd10];\n\
    mul.wide.u32 %rd11, %r8, %r1;\n\
    add.u64 %rd11, %rd11, %rd9;\n\
    shl.b64 %rd11, %rd11, 2;\n\
    add.u64 %rd12, %rd3, %rd11;\n\
    st.global.f32 [%rd12], %f2;\n\
    add.u32 %r8, %r8, 1;\n\
    bra L_shift_loop;\n\
\n\
L_store_cur:\n\
    mul.wide.u32 %rd11, %r9, %r1;\n\
    cvt.u64.u32 %rd9, %r6;\n\
    add.u64 %rd11, %rd11, %rd9;\n\
    shl.b64 %rd11, %rd11, 2;\n\
    add.u64 %rd12, %rd3, %rd11;\n\
    st.global.f32 [%rd12], %f4;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) Qwen3.6 `2:1` Grouped-Value recurrent `Gated DeltaNet` +
/// per-V-head `RMSNormGated` kernel (`13` params <= 15, `1` warp per V-head, `[dk * D + dv]`
/// coalesced state layout, zero shared memory, arbitrary `delta_head_dim`).
pub const GATED_DELTANET_STEP_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_gated_deltanet_step_f32(\n\
    .param .u64 param_qkv,\n\
    .param .u64 param_z,\n\
    .param .u64 param_b_raw,\n\
    .param .u64 param_a_raw,\n\
    .param .u64 param_a_log,\n\
    .param .u64 param_dt_bias,\n\
    .param .u64 param_gated_norm,\n\
    .param .u64 param_state,\n\
    .param .u64 param_out,\n\
    .param .u32 param_num_k_heads,\n\
    .param .u32 param_num_v_heads,\n\
    .param .u32 param_head_dim,\n\
    .param .f32 param_rms_eps\n\
)\n\
{\n\
    .shared .align 4 .f32 s_q[128];\n\
    .shared .align 4 .f32 s_k[128];\n\
    .shared .align 4 .f32 s_red[8];\n\
    .reg .pred %p<10>;\n\
    .reg .b32 %r<16>;\n\
    .reg .b64 %rd<26>;\n\
    .reg .f32 %f<48>;\n\
\n\
    mov.u32 %r10, %ntid.x;\n\
    ld.param.u32 %r0, [param_num_k_heads];\n\
    ld.param.u32 %r1, [param_num_v_heads];\n\
    ld.param.u32 %r2, [param_head_dim];\n\
    setp.eq.u32 %p9, %r10, 128;\n\
    setp.eq.and.u32 %p9, %r2, 128, %p9;\n\
    setp.eq.u32 %p0, %r10, 32;\n\
    or.pred %p0, %p0, %p9;\n\
    @!%p0 bra L_done;\n\
    mov.u32 %r3, %ctaid.x;\n\
    mov.u32 %r4, %tid.x;\n\
    setp.ge.u32 %p0, %r3, %r1;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r0, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    rem.u32 %r11, %r1, %r0;\n\
    setp.ne.u32 %p0, %r11, 0;\n\
    @%p0 bra L_done;\n\
\n\
    div.u32 %r11, %r1, %r0;\n\
    div.u32 %r12, %r3, %r11;\n\
\n\
    ld.param.u64 %rd0, [param_qkv];\n\
    ld.param.u64 %rd4, [param_z];\n\
    ld.param.u64 %rd5, [param_gated_norm];\n\
    ld.param.u64 %rd6, [param_state];\n\
    ld.param.u64 %rd7, [param_out];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6;\n\
    cvta.to.global.u64 %rd7, %rd7;\n\
\n\
    mul.wide.u32 %rd8, %r0, %r2;\n\
    mul.wide.u32 %rd9, %r12, %r2;\n\
    shl.b64 %rd10, %rd9, 2;\n\
    add.u64 %rd1, %rd0, %rd10;\n\
    add.u64 %rd11, %rd8, %rd9;\n\
    shl.b64 %rd11, %rd11, 2;\n\
    add.u64 %rd2, %rd0, %rd11;\n\
    shl.b64 %rd12, %rd8, 1;\n\
    mul.wide.u32 %rd13, %r3, %r2;\n\
    add.u64 %rd12, %rd12, %rd13;\n\
    shl.b64 %rd12, %rd12, 2;\n\
    add.u64 %rd3, %rd0, %rd12;\n\
\n\
    shl.b64 %rd14, %rd13, 2;\n\
    add.u64 %rd4, %rd4, %rd14;\n\
    add.u64 %rd7, %rd7, %rd14;\n\
\n\
    mul.wide.u32 %rd15, %r2, %r2;\n\
    cvt.u64.u32 %rd16, %r3;\n\
    mul.lo.u64 %rd15, %rd15, %rd16;\n\
    shl.b64 %rd15, %rd15, 2;\n\
    add.u64 %rd6, %rd6, %rd15;\n\
\n\
    mov.f32 %f16, 0f3F800000;\n\
    mov.f32 %f17, 0f358637BD;\n\
    mov.f32 %f18, 0f3FB8AA3B;\n\
    mov.f32 %f19, 0fC2FC0000;\n\
    mov.f32 %f20, 0f42FC0000;\n\
    mov.f32 %f21, 0f3F317218;\n\
    mov.f32 %f22, 0f41A00000;\n\
    ld.param.f32 %f23, [param_rms_eps];\n\
\n\
    @%p9 bra L_hd128_128t_entry;\n\
\n\
    mov.f32 %f1, 0f00000000;\n\
    mov.f32 %f2, 0f00000000;\n\
    mov.u32 %r5, %r4;\n\
L_norm_loop:\n\
    setp.ge.u32 %p1, %r5, %r2;\n\
    @%p1 bra L_norm_reduce;\n\
    mul.wide.u32 %rd10, %r5, 4;\n\
    add.u64 %rd11, %rd1, %rd10;\n\
    ld.global.f32 %f8, [%rd11];\n\
    fma.rn.f32 %f1, %f8, %f8, %f1;\n\
    add.u64 %rd11, %rd2, %rd10;\n\
    ld.global.f32 %f9, [%rd11];\n\
    fma.rn.f32 %f2, %f9, %f9, %f2;\n\
    add.u32 %r5, %r5, 32;\n\
    bra L_norm_loop;\n\
\n\
L_norm_reduce:\n\
    mov.b32 %r7, %f1;\n\
    shfl.sync.bfly.b32 %r8, %r7, 16, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f1, %f1, %f8;\n\
    mov.b32 %r7, %f1;\n\
    shfl.sync.bfly.b32 %r8, %r7, 8, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f1, %f1, %f8;\n\
    mov.b32 %r7, %f1;\n\
    shfl.sync.bfly.b32 %r8, %r7, 4, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f1, %f1, %f8;\n\
    mov.b32 %r7, %f1;\n\
    shfl.sync.bfly.b32 %r8, %r7, 2, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f1, %f1, %f8;\n\
    mov.b32 %r7, %f1;\n\
    shfl.sync.bfly.b32 %r8, %r7, 1, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f1, %f1, %f8;\n\
\n\
    mov.b32 %r7, %f2;\n\
    shfl.sync.bfly.b32 %r8, %r7, 16, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f2, %f2, %f8;\n\
    mov.b32 %r7, %f2;\n\
    shfl.sync.bfly.b32 %r8, %r7, 8, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f2, %f2, %f8;\n\
    mov.b32 %r7, %f2;\n\
    shfl.sync.bfly.b32 %r8, %r7, 4, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f2, %f2, %f8;\n\
    mov.b32 %r7, %f2;\n\
    shfl.sync.bfly.b32 %r8, %r7, 2, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f2, %f2, %f8;\n\
    mov.b32 %r7, %f2;\n\
    shfl.sync.bfly.b32 %r8, %r7, 1, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f2, %f2, %f8;\n\
\n\
    cvt.rn.f32.u32 %f24, %r2;\n\
    sqrt.rn.f32 %f24, %f24;\n\
    add.rn.f32 %f1, %f1, %f17;\n\
    sqrt.rn.f32 %f1, %f1;\n\
    mul.rn.f32 %f1, %f1, %f24;\n\
    div.rn.f32 %f1, %f16, %f1;\n\
    add.rn.f32 %f2, %f2, %f17;\n\
    sqrt.rn.f32 %f2, %f2;\n\
    div.rn.f32 %f2, %f16, %f2;\n\
\n\
    mul.wide.u32 %rd17, %r3, 4;\n\
    ld.param.u64 %rd18, [param_b_raw];\n\
    cvta.to.global.u64 %rd18, %rd18;\n\
    add.u64 %rd18, %rd18, %rd17;\n\
    ld.global.f32 %f8, [%rd18];\n\
    neg.f32 %f9, %f8;\n\
    mul.rn.f32 %f9, %f9, %f18;\n\
    max.f32 %f9, %f9, %f19;\n\
    min.f32 %f9, %f9, %f20;\n\
    ex2.approx.f32 %f9, %f9;\n\
    add.rn.f32 %f9, %f16, %f9;\n\
    div.rn.f32 %f3, %f16, %f9;\n\
\n\
    ld.param.u64 %rd18, [param_a_raw];\n\
    cvta.to.global.u64 %rd18, %rd18;\n\
    add.u64 %rd18, %rd18, %rd17;\n\
    ld.global.f32 %f8, [%rd18];\n\
    ld.param.u64 %rd18, [param_dt_bias];\n\
    cvta.to.global.u64 %rd18, %rd18;\n\
    add.u64 %rd18, %rd18, %rd17;\n\
    ld.global.f32 %f9, [%rd18];\n\
    add.rn.f32 %f10, %f8, %f9;\n\
    mul.rn.f32 %f11, %f10, %f18;\n\
    max.f32 %f11, %f11, %f19;\n\
    min.f32 %f11, %f11, %f20;\n\
    ex2.approx.f32 %f11, %f11;\n\
    add.rn.f32 %f11, %f16, %f11;\n\
    lg2.approx.f32 %f11, %f11;\n\
    mul.rn.f32 %f11, %f11, %f21;\n\
    setp.gt.f32 %p7, %f10, %f22;\n\
    selp.f32 %f10, %f10, %f11, %p7;\n\
\n\
    ld.param.u64 %rd18, [param_a_log];\n\
    cvta.to.global.u64 %rd18, %rd18;\n\
    add.u64 %rd18, %rd18, %rd17;\n\
    ld.global.f32 %f12, [%rd18];\n\
    mul.rn.f32 %f12, %f12, %f18;\n\
    max.f32 %f12, %f12, %f19;\n\
    min.f32 %f12, %f12, %f20;\n\
    ex2.approx.f32 %f12, %f12;\n\
    mul.rn.f32 %f13, %f12, %f10;\n\
    neg.f32 %f13, %f13;\n\
    mul.rn.f32 %f13, %f13, %f18;\n\
    max.f32 %f13, %f13, %f19;\n\
    min.f32 %f13, %f13, %f20;\n\
    ex2.approx.f32 %f4, %f13;\n\
\n\
    cvt.u64.u32 %rd19, %r2;\n\
    shl.b64 %rd19, %rd19, 2;\n\
\n\
    setp.eq.u32 %p8, %r2, 128;\n\
    @%p8 bra L_hd128_entry;\n\
\n\
    mov.u32 %r5, %r4;\n\
L_dv_loop:\n\
    setp.ge.u32 %p2, %r5, %r2;\n\
    @%p2 bra L_rms_prep;\n\
    mul.wide.u32 %rd10, %r5, 4;\n\
    add.u64 %rd11, %rd6, %rd10;\n\
\n\
    mov.f32 %f5, 0f00000000;\n\
    mov.u32 %r6, 0;\n\
    mov.u64 %rd12, %rd11;\n\
L_kvmem_loop:\n\
    setp.ge.u32 %p3, %r6, %r2;\n\
    @%p3 bra L_delta_calc;\n\
    ld.global.f32 %f8, [%rd12];\n\
    mul.rn.f32 %f8, %f8, %f4;\n\
    mul.wide.u32 %rd13, %r6, 4;\n\
    add.u64 %rd14, %rd2, %rd13;\n\
    ld.global.f32 %f9, [%rd14];\n\
    mul.rn.f32 %f9, %f9, %f2;\n\
    fma.rn.f32 %f5, %f8, %f9, %f5;\n\
    add.u64 %rd12, %rd12, %rd19;\n\
    add.u32 %r6, %r6, 1;\n\
    bra L_kvmem_loop;\n\
\n\
L_delta_calc:\n\
    add.u64 %rd14, %rd3, %rd10;\n\
    ld.global.f32 %f10, [%rd14];\n\
    sub.rn.f32 %f11, %f10, %f5;\n\
    mul.rn.f32 %f7, %f11, %f3;\n\
\n\
    mov.f32 %f6, 0f00000000;\n\
    mov.u32 %r6, 0;\n\
    mov.u64 %rd12, %rd11;\n\
L_upd_loop:\n\
    setp.ge.u32 %p4, %r6, %r2;\n\
    @%p4 bra L_store_dv;\n\
    ld.global.f32 %f8, [%rd12];\n\
    mul.rn.f32 %f8, %f8, %f4;\n\
    mul.wide.u32 %rd13, %r6, 4;\n\
    add.u64 %rd14, %rd2, %rd13;\n\
    ld.global.f32 %f9, [%rd14];\n\
    mul.rn.f32 %f9, %f9, %f2;\n\
    fma.rn.f32 %f12, %f9, %f7, %f8;\n\
    st.global.f32 [%rd12], %f12;\n\
    add.u64 %rd15, %rd1, %rd13;\n\
    ld.global.f32 %f13, [%rd15];\n\
    mul.rn.f32 %f13, %f13, %f1;\n\
    fma.rn.f32 %f6, %f12, %f13, %f6;\n\
    add.u64 %rd12, %rd12, %rd19;\n\
    add.u32 %r6, %r6, 1;\n\
    bra L_upd_loop;\n\
\n\
L_store_dv:\n\
    add.u64 %rd14, %rd7, %rd10;\n\
    st.global.f32 [%rd14], %f6;\n\
    add.u32 %r5, %r5, 32;\n\
    bra L_dv_loop;\n\
\n\
L_rms_prep:\n\
    bar.warp.sync 0xffffffff;\n\
    mov.f32 %f5, 0f00000000;\n\
    mov.u32 %r5, %r4;\n\
L_rms_sum_loop:\n\
    setp.ge.u32 %p5, %r5, %r2;\n\
    @%p5 bra L_rms_reduce;\n\
    mul.wide.u32 %rd10, %r5, 4;\n\
    add.u64 %rd11, %rd7, %rd10;\n\
    ld.global.f32 %f8, [%rd11];\n\
    fma.rn.f32 %f5, %f8, %f8, %f5;\n\
    add.u32 %r5, %r5, 32;\n\
    bra L_rms_sum_loop;\n\
\n\
L_rms_reduce:\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r8, %r7, 16, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r8, %r7, 8, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r8, %r7, 4, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r8, %r7, 2, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r8, %r7, 1, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
\n\
    cvt.rn.f32.u32 %f25, %r2;\n\
    div.rn.f32 %f26, %f5, %f25;\n\
    add.rn.f32 %f26, %f26, %f23;\n\
    sqrt.rn.f32 %f26, %f26;\n\
    div.rn.f32 %f27, %f16, %f26;\n\
    bar.warp.sync 0xffffffff;\n\
\n\
    mov.u32 %r5, %r4;\n\
L_gate_loop:\n\
    setp.ge.u32 %p6, %r5, %r2;\n\
    @%p6 bra L_done;\n\
    mul.wide.u32 %rd10, %r5, 4;\n\
    add.u64 %rd11, %rd7, %rd10;\n\
    ld.global.f32 %f8, [%rd11];\n\
    add.u64 %rd12, %rd5, %rd10;\n\
    ld.global.f32 %f9, [%rd12];\n\
    mul.rn.f32 %f8, %f8, %f27;\n\
    mul.rn.f32 %f8, %f8, %f9;\n\
    add.u64 %rd13, %rd4, %rd10;\n\
    ld.global.f32 %f14, [%rd13];\n\
    neg.f32 %f15, %f14;\n\
    mul.rn.f32 %f15, %f15, %f18;\n\
    max.f32 %f15, %f15, %f19;\n\
    min.f32 %f15, %f15, %f20;\n\
    ex2.approx.f32 %f15, %f15;\n\
    add.rn.f32 %f15, %f16, %f15;\n\
    div.rn.f32 %f15, %f16, %f15;\n\
    mul.rn.f32 %f14, %f14, %f15;\n\
    mul.rn.f32 %f8, %f8, %f14;\n\
    st.global.f32 [%rd11], %f8;\n\
    add.u32 %r5, %r5, 32;\n\
    bra L_gate_loop;\n\
\n\
L_hd128_entry:\n\
    mul.wide.u32 %rd10, %r4, 4;\n\
    mov.u64 %rd20, s_q;\n\
    mov.u64 %rd21, s_k;\n\
    add.u64 %rd22, %rd1, %rd10;\n\
    add.u64 %rd23, %rd20, %rd10;\n\
    ld.global.f32 %f8, [%rd22];\n\
    ld.global.f32 %f9, [%rd22+128];\n\
    ld.global.f32 %f10, [%rd22+256];\n\
    ld.global.f32 %f11, [%rd22+384];\n\
    mul.rn.f32 %f8, %f8, %f1;\n\
    mul.rn.f32 %f9, %f9, %f1;\n\
    mul.rn.f32 %f10, %f10, %f1;\n\
    mul.rn.f32 %f11, %f11, %f1;\n\
    st.shared.f32 [%rd23], %f8;\n\
    st.shared.f32 [%rd23+128], %f9;\n\
    st.shared.f32 [%rd23+256], %f10;\n\
    st.shared.f32 [%rd23+384], %f11;\n\
\n\
    add.u64 %rd22, %rd2, %rd10;\n\
    add.u64 %rd23, %rd21, %rd10;\n\
    ld.global.f32 %f8, [%rd22];\n\
    ld.global.f32 %f9, [%rd22+128];\n\
    ld.global.f32 %f10, [%rd22+256];\n\
    ld.global.f32 %f11, [%rd22+384];\n\
    mul.rn.f32 %f8, %f8, %f2;\n\
    mul.rn.f32 %f9, %f9, %f2;\n\
    mul.rn.f32 %f10, %f10, %f2;\n\
    mul.rn.f32 %f11, %f11, %f2;\n\
    st.shared.f32 [%rd23], %f8;\n\
    st.shared.f32 [%rd23+128], %f9;\n\
    st.shared.f32 [%rd23+256], %f10;\n\
    st.shared.f32 [%rd23+384], %f11;\n\
    bar.warp.sync 0xffffffff;\n\
\n\
    add.u64 %rd11, %rd6, %rd10;\n\
    mov.f32 %f30, 0f00000000;\n\
    mov.f32 %f31, 0f00000000;\n\
    mov.f32 %f32, 0f00000000;\n\
    mov.f32 %f33, 0f00000000;\n\
    mov.u64 %rd12, %rd11;\n\
    mov.u64 %rd22, %rd21;\n\
    mov.u32 %r6, 0;\n\
L_hd128_kvmem:\n\
    .pragma \"nounroll\";\n\
    setp.ge.u32 %p3, %r6, 128;\n\
    @%p3 bra L_hd128_delta;\n\
    ld.shared.f32 %f9, [%rd22];\n\
    ld.shared.f32 %f10, [%rd22+4];\n\
    ld.global.f32 %f38, [%rd12];\n\
    ld.global.f32 %f39, [%rd12+128];\n\
    ld.global.f32 %f40, [%rd12+256];\n\
    ld.global.f32 %f41, [%rd12+384];\n\
    ld.global.f32 %f42, [%rd12+512];\n\
    ld.global.f32 %f43, [%rd12+640];\n\
    ld.global.f32 %f44, [%rd12+768];\n\
    ld.global.f32 %f45, [%rd12+896];\n\
    mul.rn.f32 %f38, %f38, %f4;\n\
    mul.rn.f32 %f39, %f39, %f4;\n\
    mul.rn.f32 %f40, %f40, %f4;\n\
    mul.rn.f32 %f41, %f41, %f4;\n\
    fma.rn.f32 %f30, %f38, %f9, %f30;\n\
    fma.rn.f32 %f31, %f39, %f9, %f31;\n\
    fma.rn.f32 %f32, %f40, %f9, %f32;\n\
    fma.rn.f32 %f33, %f41, %f9, %f33;\n\
    mul.rn.f32 %f42, %f42, %f4;\n\
    mul.rn.f32 %f43, %f43, %f4;\n\
    mul.rn.f32 %f44, %f44, %f4;\n\
    mul.rn.f32 %f45, %f45, %f4;\n\
    fma.rn.f32 %f30, %f42, %f10, %f30;\n\
    fma.rn.f32 %f31, %f43, %f10, %f31;\n\
    fma.rn.f32 %f32, %f44, %f10, %f32;\n\
    fma.rn.f32 %f33, %f45, %f10, %f33;\n\
    add.u64 %rd12, %rd12, 1024;\n\
    add.u64 %rd22, %rd22, 8;\n\
    add.u32 %r6, %r6, 2;\n\
    bra L_hd128_kvmem;\n\
\n\
L_hd128_delta:\n\
    add.u64 %rd14, %rd3, %rd10;\n\
    ld.global.f32 %f38, [%rd14];\n\
    ld.global.f32 %f39, [%rd14+128];\n\
    ld.global.f32 %f40, [%rd14+256];\n\
    ld.global.f32 %f41, [%rd14+384];\n\
    sub.rn.f32 %f30, %f38, %f30;\n\
    sub.rn.f32 %f31, %f39, %f31;\n\
    sub.rn.f32 %f32, %f40, %f32;\n\
    sub.rn.f32 %f33, %f41, %f33;\n\
    mul.rn.f32 %f30, %f30, %f3;\n\
    mul.rn.f32 %f31, %f31, %f3;\n\
    mul.rn.f32 %f32, %f32, %f3;\n\
    mul.rn.f32 %f33, %f33, %f3;\n\
\n\
    mov.f32 %f34, 0f00000000;\n\
    mov.f32 %f35, 0f00000000;\n\
    mov.f32 %f36, 0f00000000;\n\
    mov.f32 %f37, 0f00000000;\n\
    mov.u64 %rd12, %rd11;\n\
    mov.u64 %rd22, %rd21;\n\
    mov.u64 %rd23, %rd20;\n\
    mov.u32 %r6, 0;\n\
L_hd128_upd:\n\
    .pragma \"nounroll\";\n\
    setp.ge.u32 %p4, %r6, 128;\n\
    @%p4 bra L_hd128_rms;\n\
    ld.shared.f32 %f9, [%rd22];\n\
    ld.shared.f32 %f10, [%rd22+4];\n\
    ld.shared.f32 %f13, [%rd23];\n\
    ld.shared.f32 %f14, [%rd23+4];\n\
    ld.global.f32 %f38, [%rd12];\n\
    ld.global.f32 %f39, [%rd12+128];\n\
    ld.global.f32 %f40, [%rd12+256];\n\
    ld.global.f32 %f41, [%rd12+384];\n\
    ld.global.f32 %f42, [%rd12+512];\n\
    ld.global.f32 %f43, [%rd12+640];\n\
    ld.global.f32 %f44, [%rd12+768];\n\
    ld.global.f32 %f45, [%rd12+896];\n\
    mul.rn.f32 %f38, %f38, %f4;\n\
    mul.rn.f32 %f39, %f39, %f4;\n\
    mul.rn.f32 %f40, %f40, %f4;\n\
    mul.rn.f32 %f41, %f41, %f4;\n\
    fma.rn.f32 %f38, %f9, %f30, %f38;\n\
    fma.rn.f32 %f39, %f9, %f31, %f39;\n\
    fma.rn.f32 %f40, %f9, %f32, %f40;\n\
    fma.rn.f32 %f41, %f9, %f33, %f41;\n\
    st.global.f32 [%rd12], %f38;\n\
    st.global.f32 [%rd12+128], %f39;\n\
    st.global.f32 [%rd12+256], %f40;\n\
    st.global.f32 [%rd12+384], %f41;\n\
    fma.rn.f32 %f34, %f38, %f13, %f34;\n\
    fma.rn.f32 %f35, %f39, %f13, %f35;\n\
    fma.rn.f32 %f36, %f40, %f13, %f36;\n\
    fma.rn.f32 %f37, %f41, %f13, %f37;\n\
    mul.rn.f32 %f42, %f42, %f4;\n\
    mul.rn.f32 %f43, %f43, %f4;\n\
    mul.rn.f32 %f44, %f44, %f4;\n\
    mul.rn.f32 %f45, %f45, %f4;\n\
    fma.rn.f32 %f42, %f10, %f30, %f42;\n\
    fma.rn.f32 %f43, %f10, %f31, %f43;\n\
    fma.rn.f32 %f44, %f10, %f32, %f44;\n\
    fma.rn.f32 %f45, %f10, %f33, %f45;\n\
    st.global.f32 [%rd12+512], %f42;\n\
    st.global.f32 [%rd12+640], %f43;\n\
    st.global.f32 [%rd12+768], %f44;\n\
    st.global.f32 [%rd12+896], %f45;\n\
    fma.rn.f32 %f34, %f42, %f14, %f34;\n\
    fma.rn.f32 %f35, %f43, %f14, %f35;\n\
    fma.rn.f32 %f36, %f44, %f14, %f36;\n\
    fma.rn.f32 %f37, %f45, %f14, %f37;\n\
    add.u64 %rd12, %rd12, 1024;\n\
    add.u64 %rd22, %rd22, 8;\n\
    add.u64 %rd23, %rd23, 8;\n\
    add.u32 %r6, %r6, 2;\n\
    bra L_hd128_upd;\n\
\n\
L_hd128_rms:\n\
    mov.f32 %f5, 0f00000000;\n\
    fma.rn.f32 %f5, %f34, %f34, %f5;\n\
    fma.rn.f32 %f5, %f35, %f35, %f5;\n\
    fma.rn.f32 %f5, %f36, %f36, %f5;\n\
    fma.rn.f32 %f5, %f37, %f37, %f5;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r8, %r7, 16, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r8, %r7, 8, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r8, %r7, 4, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r8, %r7, 2, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r8, %r7, 1, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
    mov.f32 %f25, 0f43000000;\n\
    div.rn.f32 %f26, %f5, %f25;\n\
    add.rn.f32 %f26, %f26, %f23;\n\
    sqrt.rn.f32 %f26, %f26;\n\
    div.rn.f32 %f27, %f16, %f26;\n\
\n\
    add.u64 %rd11, %rd7, %rd10;\n\
    add.u64 %rd12, %rd5, %rd10;\n\
    add.u64 %rd13, %rd4, %rd10;\n\
\n\
    ld.global.f32 %f9, [%rd12];\n\
    mul.rn.f32 %f34, %f34, %f27;\n\
    mul.rn.f32 %f34, %f34, %f9;\n\
    ld.global.f32 %f14, [%rd13];\n\
    neg.f32 %f15, %f14;\n\
    mul.rn.f32 %f15, %f15, %f18;\n\
    max.f32 %f15, %f15, %f19;\n\
    min.f32 %f15, %f15, %f20;\n\
    ex2.approx.f32 %f15, %f15;\n\
    add.rn.f32 %f15, %f16, %f15;\n\
    div.rn.f32 %f15, %f16, %f15;\n\
    mul.rn.f32 %f14, %f14, %f15;\n\
    mul.rn.f32 %f34, %f34, %f14;\n\
    st.global.f32 [%rd11], %f34;\n\
\n\
    ld.global.f32 %f9, [%rd12+128];\n\
    mul.rn.f32 %f35, %f35, %f27;\n\
    mul.rn.f32 %f35, %f35, %f9;\n\
    ld.global.f32 %f14, [%rd13+128];\n\
    neg.f32 %f15, %f14;\n\
    mul.rn.f32 %f15, %f15, %f18;\n\
    max.f32 %f15, %f15, %f19;\n\
    min.f32 %f15, %f15, %f20;\n\
    ex2.approx.f32 %f15, %f15;\n\
    add.rn.f32 %f15, %f16, %f15;\n\
    div.rn.f32 %f15, %f16, %f15;\n\
    mul.rn.f32 %f14, %f14, %f15;\n\
    mul.rn.f32 %f35, %f35, %f14;\n\
    st.global.f32 [%rd11+128], %f35;\n\
\n\
    ld.global.f32 %f9, [%rd12+256];\n\
    mul.rn.f32 %f36, %f36, %f27;\n\
    mul.rn.f32 %f36, %f36, %f9;\n\
    ld.global.f32 %f14, [%rd13+256];\n\
    neg.f32 %f15, %f14;\n\
    mul.rn.f32 %f15, %f15, %f18;\n\
    max.f32 %f15, %f15, %f19;\n\
    min.f32 %f15, %f15, %f20;\n\
    ex2.approx.f32 %f15, %f15;\n\
    add.rn.f32 %f15, %f16, %f15;\n\
    div.rn.f32 %f15, %f16, %f15;\n\
    mul.rn.f32 %f14, %f14, %f15;\n\
    mul.rn.f32 %f36, %f36, %f14;\n\
    st.global.f32 [%rd11+256], %f36;\n\
\n\
    ld.global.f32 %f9, [%rd12+384];\n\
    mul.rn.f32 %f37, %f37, %f27;\n\
    mul.rn.f32 %f37, %f37, %f9;\n\
    ld.global.f32 %f14, [%rd13+384];\n\
    neg.f32 %f15, %f14;\n\
    mul.rn.f32 %f15, %f15, %f18;\n\
    max.f32 %f15, %f15, %f19;\n\
    min.f32 %f15, %f15, %f20;\n\
    ex2.approx.f32 %f15, %f15;\n\
    add.rn.f32 %f15, %f16, %f15;\n\
    div.rn.f32 %f15, %f16, %f15;\n\
    mul.rn.f32 %f14, %f14, %f15;\n\
    mul.rn.f32 %f37, %f37, %f14;\n\
    st.global.f32 [%rd11+384], %f37;\n\
    bra L_done;\n\
\n\
L_hd128_128t_entry:\n\
    mul.wide.u32 %rd10, %r4, 4;\n\
    add.u64 %rd11, %rd1, %rd10;\n\
    ld.global.f32 %f30, [%rd11];\n\
    mul.rn.f32 %f1, %f30, %f30;\n\
    add.u64 %rd11, %rd2, %rd10;\n\
    ld.global.f32 %f31, [%rd11];\n\
    mul.rn.f32 %f2, %f31, %f31;\n\
    mov.b32 %r7, %f1;\n\
    shfl.sync.bfly.b32 %r8, %r7, 16, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f1, %f1, %f8;\n\
    mov.b32 %r7, %f1;\n\
    shfl.sync.bfly.b32 %r8, %r7, 8, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f1, %f1, %f8;\n\
    mov.b32 %r7, %f1;\n\
    shfl.sync.bfly.b32 %r8, %r7, 4, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f1, %f1, %f8;\n\
    mov.b32 %r7, %f1;\n\
    shfl.sync.bfly.b32 %r8, %r7, 2, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f1, %f1, %f8;\n\
    mov.b32 %r7, %f1;\n\
    shfl.sync.bfly.b32 %r8, %r7, 1, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f1, %f1, %f8;\n\
    mov.b32 %r7, %f2;\n\
    shfl.sync.bfly.b32 %r8, %r7, 16, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f2, %f2, %f8;\n\
    mov.b32 %r7, %f2;\n\
    shfl.sync.bfly.b32 %r8, %r7, 8, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f2, %f2, %f8;\n\
    mov.b32 %r7, %f2;\n\
    shfl.sync.bfly.b32 %r8, %r7, 4, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f2, %f2, %f8;\n\
    mov.b32 %r7, %f2;\n\
    shfl.sync.bfly.b32 %r8, %r7, 2, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f2, %f2, %f8;\n\
    mov.b32 %r7, %f2;\n\
    shfl.sync.bfly.b32 %r8, %r7, 1, 31, 0xffffffff;\n\
    mov.b32 %f8, %r8;\n\
    add.rn.f32 %f2, %f2, %f8;\n\
    shr.u32 %r13, %r4, 5;\n\
    and.b32 %r14, %r4, 31;\n\
    mov.u64 %rd24, s_red;\n\
    setp.eq.u32 %p1, %r14, 0;\n\
    @!%p1 bra L_t128_nsync;\n\
    mul.wide.u32 %rd25, %r13, 4;\n\
    add.u64 %rd25, %rd24, %rd25;\n\
    st.shared.f32 [%rd25], %f1;\n\
    st.shared.f32 [%rd25+16], %f2;\n\
L_t128_nsync:\n\
    bar.sync 0;\n\
    ld.shared.f32 %f1, [%rd24];\n\
    ld.shared.f32 %f8, [%rd24+4];\n\
    add.rn.f32 %f1, %f1, %f8;\n\
    ld.shared.f32 %f8, [%rd24+8];\n\
    ld.shared.f32 %f9, [%rd24+12];\n\
    add.rn.f32 %f8, %f8, %f9;\n\
    add.rn.f32 %f1, %f1, %f8;\n\
    ld.shared.f32 %f2, [%rd24+16];\n\
    ld.shared.f32 %f8, [%rd24+20];\n\
    add.rn.f32 %f2, %f2, %f8;\n\
    ld.shared.f32 %f8, [%rd24+24];\n\
    ld.shared.f32 %f9, [%rd24+28];\n\
    add.rn.f32 %f8, %f8, %f9;\n\
    add.rn.f32 %f2, %f2, %f8;\n\
    mov.f32 %f24, 0f43000000;\n\
    sqrt.rn.f32 %f24, %f24;\n\
    add.rn.f32 %f1, %f1, %f17;\n\
    sqrt.rn.f32 %f1, %f1;\n\
    mul.rn.f32 %f1, %f1, %f24;\n\
    div.rn.f32 %f1, %f16, %f1;\n\
    add.rn.f32 %f2, %f2, %f17;\n\
    sqrt.rn.f32 %f2, %f2;\n\
    div.rn.f32 %f2, %f16, %f2;\n\
    mul.rn.f32 %f30, %f30, %f1;\n\
    mul.rn.f32 %f31, %f31, %f2;\n\
    mov.u64 %rd20, s_q;\n\
    mov.u64 %rd21, s_k;\n\
    add.u64 %rd22, %rd20, %rd10;\n\
    st.shared.f32 [%rd22], %f30;\n\
    add.u64 %rd22, %rd21, %rd10;\n\
    st.shared.f32 [%rd22], %f31;\n\
    mul.wide.u32 %rd17, %r3, 4;\n\
    ld.param.u64 %rd18, [param_b_raw];\n\
    cvta.to.global.u64 %rd18, %rd18;\n\
    add.u64 %rd18, %rd18, %rd17;\n\
    ld.global.f32 %f8, [%rd18];\n\
    neg.f32 %f9, %f8;\n\
    mul.rn.f32 %f9, %f9, %f18;\n\
    max.f32 %f9, %f9, %f19;\n\
    min.f32 %f9, %f9, %f20;\n\
    ex2.approx.f32 %f9, %f9;\n\
    add.rn.f32 %f9, %f16, %f9;\n\
    div.rn.f32 %f3, %f16, %f9;\n\
    ld.param.u64 %rd18, [param_a_raw];\n\
    cvta.to.global.u64 %rd18, %rd18;\n\
    add.u64 %rd18, %rd18, %rd17;\n\
    ld.global.f32 %f8, [%rd18];\n\
    ld.param.u64 %rd18, [param_dt_bias];\n\
    cvta.to.global.u64 %rd18, %rd18;\n\
    add.u64 %rd18, %rd18, %rd17;\n\
    ld.global.f32 %f9, [%rd18];\n\
    add.rn.f32 %f10, %f8, %f9;\n\
    mul.rn.f32 %f11, %f10, %f18;\n\
    max.f32 %f11, %f11, %f19;\n\
    min.f32 %f11, %f11, %f20;\n\
    ex2.approx.f32 %f11, %f11;\n\
    add.rn.f32 %f11, %f16, %f11;\n\
    lg2.approx.f32 %f11, %f11;\n\
    mul.rn.f32 %f11, %f11, %f21;\n\
    setp.gt.f32 %p7, %f10, %f22;\n\
    selp.f32 %f10, %f10, %f11, %p7;\n\
    ld.param.u64 %rd18, [param_a_log];\n\
    cvta.to.global.u64 %rd18, %rd18;\n\
    add.u64 %rd18, %rd18, %rd17;\n\
    ld.global.f32 %f12, [%rd18];\n\
    mul.rn.f32 %f12, %f12, %f18;\n\
    max.f32 %f12, %f12, %f19;\n\
    min.f32 %f12, %f12, %f20;\n\
    ex2.approx.f32 %f12, %f12;\n\
    mul.rn.f32 %f13, %f12, %f10;\n\
    neg.f32 %f13, %f13;\n\
    mul.rn.f32 %f13, %f13, %f18;\n\
    max.f32 %f13, %f13, %f19;\n\
    min.f32 %f13, %f13, %f20;\n\
    ex2.approx.f32 %f4, %f13;\n\
    bar.sync 0;\n\
\n\
    add.u64 %rd11, %rd6, %rd10;\n\
    mov.f32 %f5, 0f00000000;\n\
    mov.u64 %rd12, %rd11;\n\
    mov.u64 %rd22, %rd21;\n\
    mov.u32 %r6, 0;\n\
L_t128_kvmem:\n\
    .pragma \"nounroll\";\n\
    setp.ge.u32 %p3, %r6, 128;\n\
    @%p3 bra L_t128_delta;\n\
    ld.shared.f32 %f9, [%rd22];\n\
    ld.shared.f32 %f10, [%rd22+4];\n\
    ld.shared.f32 %f11, [%rd22+8];\n\
    ld.shared.f32 %f12, [%rd22+12];\n\
    ld.global.f32 %f38, [%rd12];\n\
    ld.global.f32 %f39, [%rd12+512];\n\
    ld.global.f32 %f40, [%rd12+1024];\n\
    ld.global.f32 %f41, [%rd12+1536];\n\
    mul.rn.f32 %f38, %f38, %f4;\n\
    mul.rn.f32 %f39, %f39, %f4;\n\
    mul.rn.f32 %f40, %f40, %f4;\n\
    mul.rn.f32 %f41, %f41, %f4;\n\
    fma.rn.f32 %f5, %f38, %f9, %f5;\n\
    fma.rn.f32 %f5, %f39, %f10, %f5;\n\
    fma.rn.f32 %f5, %f40, %f11, %f5;\n\
    fma.rn.f32 %f5, %f41, %f12, %f5;\n\
    add.u64 %rd12, %rd12, 2048;\n\
    add.u64 %rd22, %rd22, 16;\n\
    add.u32 %r6, %r6, 4;\n\
    bra L_t128_kvmem;\n\
\n\
L_t128_delta:\n\
    add.u64 %rd14, %rd3, %rd10;\n\
    ld.global.f32 %f38, [%rd14];\n\
    sub.rn.f32 %f7, %f38, %f5;\n\
    mul.rn.f32 %f7, %f7, %f3;\n\
    mov.f32 %f8, 0f00000000;\n\
    mov.u64 %rd12, %rd11;\n\
    mov.u64 %rd22, %rd21;\n\
    mov.u64 %rd23, %rd20;\n\
    mov.u32 %r6, 0;\n\
L_t128_upd:\n\
    .pragma \"nounroll\";\n\
    setp.ge.u32 %p4, %r6, 128;\n\
    @%p4 bra L_t128_rms;\n\
    ld.shared.f32 %f9, [%rd22];\n\
    ld.shared.f32 %f10, [%rd22+4];\n\
    ld.shared.f32 %f11, [%rd22+8];\n\
    ld.shared.f32 %f12, [%rd22+12];\n\
    ld.shared.f32 %f30, [%rd23];\n\
    ld.shared.f32 %f31, [%rd23+4];\n\
    ld.shared.f32 %f32, [%rd23+8];\n\
    ld.shared.f32 %f33, [%rd23+12];\n\
    ld.global.f32 %f38, [%rd12];\n\
    ld.global.f32 %f39, [%rd12+512];\n\
    ld.global.f32 %f40, [%rd12+1024];\n\
    ld.global.f32 %f41, [%rd12+1536];\n\
    mul.rn.f32 %f38, %f38, %f4;\n\
    mul.rn.f32 %f39, %f39, %f4;\n\
    mul.rn.f32 %f40, %f40, %f4;\n\
    mul.rn.f32 %f41, %f41, %f4;\n\
    fma.rn.f32 %f38, %f9, %f7, %f38;\n\
    fma.rn.f32 %f39, %f10, %f7, %f39;\n\
    fma.rn.f32 %f40, %f11, %f7, %f40;\n\
    fma.rn.f32 %f41, %f12, %f7, %f41;\n\
    st.global.f32 [%rd12], %f38;\n\
    st.global.f32 [%rd12+512], %f39;\n\
    st.global.f32 [%rd12+1024], %f40;\n\
    st.global.f32 [%rd12+1536], %f41;\n\
    fma.rn.f32 %f8, %f38, %f30, %f8;\n\
    fma.rn.f32 %f8, %f39, %f31, %f8;\n\
    fma.rn.f32 %f8, %f40, %f32, %f8;\n\
    fma.rn.f32 %f8, %f41, %f33, %f8;\n\
    add.u64 %rd12, %rd12, 2048;\n\
    add.u64 %rd22, %rd22, 16;\n\
    add.u64 %rd23, %rd23, 16;\n\
    add.u32 %r6, %r6, 4;\n\
    bra L_t128_upd;\n\
\n\
L_t128_rms:\n\
    mul.rn.f32 %f5, %f8, %f8;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r9, %r7, 16, 31, 0xffffffff;\n\
    mov.b32 %f9, %r9;\n\
    add.rn.f32 %f5, %f5, %f9;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r9, %r7, 8, 31, 0xffffffff;\n\
    mov.b32 %f9, %r9;\n\
    add.rn.f32 %f5, %f5, %f9;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r9, %r7, 4, 31, 0xffffffff;\n\
    mov.b32 %f9, %r9;\n\
    add.rn.f32 %f5, %f5, %f9;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r9, %r7, 2, 31, 0xffffffff;\n\
    mov.b32 %f9, %r9;\n\
    add.rn.f32 %f5, %f5, %f9;\n\
    mov.b32 %r7, %f5;\n\
    shfl.sync.bfly.b32 %r9, %r7, 1, 31, 0xffffffff;\n\
    mov.b32 %f9, %r9;\n\
    add.rn.f32 %f5, %f5, %f9;\n\
    setp.eq.u32 %p1, %r14, 0;\n\
    @!%p1 bra L_t128_rsync;\n\
    mul.wide.u32 %rd25, %r13, 4;\n\
    add.u64 %rd25, %rd24, %rd25;\n\
    st.shared.f32 [%rd25], %f5;\n\
L_t128_rsync:\n\
    bar.sync 0;\n\
    ld.shared.f32 %f5, [%rd24];\n\
    ld.shared.f32 %f9, [%rd24+4];\n\
    add.rn.f32 %f5, %f5, %f9;\n\
    ld.shared.f32 %f9, [%rd24+8];\n\
    ld.shared.f32 %f10, [%rd24+12];\n\
    add.rn.f32 %f9, %f9, %f10;\n\
    add.rn.f32 %f5, %f5, %f9;\n\
    mov.f32 %f25, 0f43000000;\n\
    div.rn.f32 %f26, %f5, %f25;\n\
    add.rn.f32 %f26, %f26, %f23;\n\
    sqrt.rn.f32 %f26, %f26;\n\
    div.rn.f32 %f27, %f16, %f26;\n\
    add.u64 %rd11, %rd7, %rd10;\n\
    add.u64 %rd12, %rd5, %rd10;\n\
    add.u64 %rd13, %rd4, %rd10;\n\
    ld.global.f32 %f9, [%rd12];\n\
    mul.rn.f32 %f8, %f8, %f27;\n\
    mul.rn.f32 %f8, %f8, %f9;\n\
    ld.global.f32 %f14, [%rd13];\n\
    neg.f32 %f15, %f14;\n\
    mul.rn.f32 %f15, %f15, %f18;\n\
    max.f32 %f15, %f15, %f19;\n\
    min.f32 %f15, %f15, %f20;\n\
    ex2.approx.f32 %f15, %f15;\n\
    add.rn.f32 %f15, %f16, %f15;\n\
    div.rn.f32 %f15, %f16, %f15;\n\
    mul.rn.f32 %f14, %f14, %f15;\n\
    mul.rn.f32 %f8, %f8, %f14;\n\
    st.global.f32 [%rd11], %f8;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) single-token sigmoid-gated Grouped-Query Attention step
/// kernel (`11` params <= 15, `1` warp per query head, zero shared memory, supports `head_dim=256`).
pub const GQA_ATTN_STEP_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_gqa_attn_step_f32(\n\
    .param .u64 param_q,\n\
    .param .u64 param_q_gate,\n\
    .param .u64 param_k_cache,\n\
    .param .u64 param_v_cache,\n\
    .param .u64 param_out,\n\
    .param .u64 param_scores_scratch,\n\
    .param .u32 param_seq_len,\n\
    .param .u32 param_num_heads,\n\
    .param .u32 param_num_kv_heads,\n\
    .param .u32 param_head_dim,\n\
    .param .u32 param_kv_stride\n\
)\n\
{\n\
    .shared .align 4 .f32 s_red[8];\n\
    .reg .pred %p<10>;\n\
    .reg .b32 %r<20>;\n\
    .reg .b64 %rd<26>;\n\
    .reg .f32 %f<36>;\n\
\n\
    mov.u32 %r14, %ntid.x;\n\
    ld.param.u32 %r1, [param_seq_len];\n\
    ld.param.u32 %r2, [param_num_heads];\n\
    ld.param.u32 %r3, [param_num_kv_heads];\n\
    ld.param.u32 %r4, [param_head_dim];\n\
    ld.param.u32 %r5, [param_kv_stride];\n\
    setp.eq.u32 %p9, %r14, 256;\n\
    setp.eq.and.u32 %p9, %r4, 256, %p9;\n\
    setp.eq.u32 %p0, %r14, 32;\n\
    or.pred %p0, %p0, %p9;\n\
    @!%p0 bra L_done;\n\
\n\
    mov.u32 %r6, %ctaid.x;\n\
    mov.u32 %r7, %tid.x;\n\
    setp.ge.u32 %p0, %r6, %r2;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r4, 0;\n\
    @%p0 bra L_done;\n\
    rem.u32 %r14, %r2, %r3;\n\
    setp.ne.u32 %p0, %r14, 0;\n\
    @%p0 bra L_done;\n\
    mul.wide.u32 %rd6, %r3, %r4;\n\
    cvt.u64.u32 %rd7, %r5;\n\
    setp.lt.u64 %p0, %rd7, %rd6;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_q];\n\
    ld.param.u64 %rd16, [param_q_gate];\n\
    ld.param.u64 %rd2, [param_k_cache];\n\
    ld.param.u64 %rd3, [param_v_cache];\n\
    ld.param.u64 %rd4, [param_out];\n\
    ld.param.u64 %rd5, [param_scores_scratch];\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd16, %rd16;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
\n\
    div.u32 %r8, %r2, %r3;\n\
    setp.eq.u32 %p0, %r8, 0;\n\
    @%p0 bra L_done;\n\
    div.u32 %r9, %r6, %r8;\n\
\n\
    mul.wide.u32 %rd6, %r6, %r4;\n\
    shl.b64 %rd6, %rd6, 2;\n\
    add.u64 %rd1, %rd1, %rd6;\n\
    add.u64 %rd16, %rd16, %rd6;\n\
    add.u64 %rd4, %rd4, %rd6;\n\
\n\
    mul.wide.u32 %rd6, %r6, %r1;\n\
    shl.b64 %rd6, %rd6, 2;\n\
    add.u64 %rd5, %rd5, %rd6;\n\
\n\
    mul.wide.u32 %rd6, %r9, %r4;\n\
    shl.b64 %rd6, %rd6, 2;\n\
    add.u64 %rd2, %rd2, %rd6;\n\
    add.u64 %rd3, %rd3, %rd6;\n\
\n\
    cvt.u64.u32 %rd7, %r5;\n\
    shl.b64 %rd7, %rd7, 2;\n\
\n\
    mov.f32 %f11, 0f3F800000;\n\
    mov.f32 %f12, 0f3FB8AA3B;\n\
    mov.f32 %f13, 0fC2FC0000;\n\
    mov.f32 %f14, 0f00000000;\n\
    mov.f32 %f17, 0f42FC0000;\n\
    cvt.rn.f32.u32 %f1, %r4;\n\
    sqrt.rn.f32 %f1, %f1;\n\
    div.rn.f32 %f1, %f11, %f1;\n\
\n\
    mov.f32 %f2, 0fFF800000;\n\
    mov.u32 %r10, 0;\n\
    @%p9 bra L_hd256_256t_entry;\n\
    setp.eq.u32 %p8, %r4, 256;\n\
    @%p8 bra L_hd256_score_prep;\n\
L_score_t_loop:\n\
    setp.ge.u32 %p1, %r10, %r1;\n\
    @%p1 bra L_softmax_prep;\n\
\n\
    cvt.u64.u32 %rd8, %r10;\n\
    mul.lo.u64 %rd8, %rd8, %rd7;\n\
    add.u64 %rd9, %rd2, %rd8;\n\
\n\
    mov.f32 %f3, 0f00000000;\n\
    mov.u32 %r11, %r7;\n\
L_dot_d_loop:\n\
    setp.ge.u32 %p2, %r11, %r4;\n\
    @%p2 bra L_dot_reduce;\n\
    mul.wide.u32 %rd10, %r11, 4;\n\
    add.u64 %rd11, %rd1, %rd10;\n\
    ld.global.f32 %f4, [%rd11];\n\
    add.u64 %rd11, %rd9, %rd10;\n\
    ld.global.f32 %f5, [%rd11];\n\
    fma.rn.f32 %f3, %f4, %f5, %f3;\n\
    add.u32 %r11, %r11, 32;\n\
    bra L_dot_d_loop;\n\
\n\
L_dot_reduce:\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
\n\
    mul.rn.f32 %f3, %f3, %f1;\n\
    max.f32 %f2, %f2, %f3;\n\
    setp.ne.u32 %p3, %r7, 0;\n\
    @%p3 bra L_score_next;\n\
    mul.wide.u32 %rd10, %r10, 4;\n\
    add.u64 %rd11, %rd5, %rd10;\n\
    st.global.f32 [%rd11], %f3;\n\
\n\
L_score_next:\n\
    add.u32 %r10, %r10, 1;\n\
    bra L_score_t_loop;\n\
\n\
L_hd256_score_prep:\n\
    mul.wide.u32 %rd18, %r7, 4;\n\
    add.u64 %rd19, %rd1, %rd18;\n\
    ld.global.f32 %f20, [%rd19];\n\
    ld.global.f32 %f21, [%rd19+128];\n\
    ld.global.f32 %f22, [%rd19+256];\n\
    ld.global.f32 %f23, [%rd19+384];\n\
    ld.global.f32 %f24, [%rd19+512];\n\
    ld.global.f32 %f25, [%rd19+640];\n\
    ld.global.f32 %f26, [%rd19+768];\n\
    ld.global.f32 %f27, [%rd19+896];\n\
    add.u64 %rd9, %rd2, %rd18;\n\
    mov.u64 %rd11, %rd5;\n\
L_hd256_score_loop:\n\
    setp.ge.u32 %p1, %r10, %r1;\n\
    @%p1 bra L_softmax_prep;\n\
    ld.global.f32 %f28, [%rd9];\n\
    ld.global.f32 %f29, [%rd9+128];\n\
    ld.global.f32 %f30, [%rd9+256];\n\
    ld.global.f32 %f31, [%rd9+384];\n\
    ld.global.f32 %f32, [%rd9+512];\n\
    ld.global.f32 %f33, [%rd9+640];\n\
    ld.global.f32 %f34, [%rd9+768];\n\
    ld.global.f32 %f35, [%rd9+896];\n\
    mul.rn.f32 %f3, %f20, %f28;\n\
    fma.rn.f32 %f3, %f21, %f29, %f3;\n\
    fma.rn.f32 %f3, %f22, %f30, %f3;\n\
    fma.rn.f32 %f3, %f23, %f31, %f3;\n\
    fma.rn.f32 %f3, %f24, %f32, %f3;\n\
    fma.rn.f32 %f3, %f25, %f33, %f3;\n\
    fma.rn.f32 %f3, %f26, %f34, %f3;\n\
    fma.rn.f32 %f3, %f27, %f35, %f3;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mul.rn.f32 %f3, %f3, %f1;\n\
    max.f32 %f2, %f2, %f3;\n\
    setp.eq.u32 %p3, %r7, 0;\n\
    @%p3 st.global.f32 [%rd11], %f3;\n\
    add.u64 %rd11, %rd11, 4;\n\
    add.u64 %rd9, %rd9, %rd7;\n\
    add.u32 %r10, %r10, 1;\n\
    bra L_hd256_score_loop;\n\
\n\
L_softmax_prep:\n\
    membar.cta;\n\
    bar.sync 0;\n\
    mov.f32 %f6, 0f00000000;\n\
    mov.u32 %r10, %r7;\n\
L_exp_loop:\n\
    setp.ge.u32 %p4, %r10, %r1;\n\
    @%p4 bra L_denom_reduce;\n\
    mul.wide.u32 %rd10, %r10, 4;\n\
    add.u64 %rd11, %rd5, %rd10;\n\
    ld.global.f32 %f4, [%rd11];\n\
    sub.rn.f32 %f4, %f4, %f2;\n\
    mul.rn.f32 %f4, %f4, %f12;\n\
    max.f32 %f4, %f4, %f13;\n\
    ex2.approx.f32 %f4, %f4;\n\
    st.global.f32 [%rd11], %f4;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    add.u32 %r10, %r10, 32;\n\
    bra L_exp_loop;\n\
\n\
L_denom_reduce:\n\
    mov.b32 %r12, %f6;\n\
    shfl.sync.bfly.b32 %r13, %r12, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    mov.b32 %r12, %f6;\n\
    shfl.sync.bfly.b32 %r13, %r12, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    mov.b32 %r12, %f6;\n\
    shfl.sync.bfly.b32 %r13, %r12, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    mov.b32 %r12, %f6;\n\
    shfl.sync.bfly.b32 %r13, %r12, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    mov.b32 %r12, %f6;\n\
    shfl.sync.bfly.b32 %r13, %r12, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
\n\
    membar.cta;\n\
    bar.sync 0;\n\
    setp.gt.f32 %p5, %f6, %f14;\n\
    mov.f32 %f7, 0f00000000;\n\
    @%p5 div.rn.f32 %f7, %f11, %f6;\n\
\n\
    @%p8 bra L_hd256_out_prep;\n\
\n\
    mov.u32 %r11, %r7;\n\
L_out_d_loop:\n\
    setp.ge.u32 %p6, %r11, %r4;\n\
    @%p6 bra L_done;\n\
    mul.wide.u32 %rd12, %r11, 4;\n\
    mov.f32 %f8, 0f00000000;\n\
    mov.u32 %r10, 0;\n\
L_v_t_loop:\n\
    setp.ge.u32 %p7, %r10, %r1;\n\
    @%p7 bra L_store_out;\n\
    mul.wide.u32 %rd10, %r10, 4;\n\
    add.u64 %rd11, %rd5, %rd10;\n\
    ld.global.f32 %f9, [%rd11];\n\
    mul.rn.f32 %f9, %f9, %f7;\n\
    cvt.u64.u32 %rd13, %r10;\n\
    mul.lo.u64 %rd13, %rd13, %rd7;\n\
    add.u64 %rd14, %rd3, %rd13;\n\
    add.u64 %rd14, %rd14, %rd12;\n\
    ld.global.f32 %f10, [%rd14];\n\
    fma.rn.f32 %f8, %f9, %f10, %f8;\n\
    add.u32 %r10, %r10, 1;\n\
    bra L_v_t_loop;\n\
\n\
L_store_out:\n\
    add.u64 %rd17, %rd16, %rd12;\n\
    ld.global.f32 %f15, [%rd17];\n\
    neg.f32 %f16, %f15;\n\
    mul.rn.f32 %f16, %f16, %f12;\n\
    max.f32 %f16, %f16, %f13;\n\
    min.f32 %f16, %f16, %f17;\n\
    ex2.approx.f32 %f16, %f16;\n\
    add.rn.f32 %f16, %f11, %f16;\n\
    div.rn.f32 %f16, %f11, %f16;\n\
    mul.rn.f32 %f8, %f8, %f16;\n\
    add.u64 %rd15, %rd4, %rd12;\n\
    st.global.f32 [%rd15], %f8;\n\
    add.u32 %r11, %r11, 32;\n\
    bra L_out_d_loop;\n\
\n\
L_hd256_out_prep:\n\
    mov.f32 %f20, 0f00000000;\n\
    mov.f32 %f21, 0f00000000;\n\
    mov.f32 %f22, 0f00000000;\n\
    mov.f32 %f23, 0f00000000;\n\
    mov.f32 %f24, 0f00000000;\n\
    mov.f32 %f25, 0f00000000;\n\
    mov.f32 %f26, 0f00000000;\n\
    mov.f32 %f27, 0f00000000;\n\
    add.u64 %rd14, %rd3, %rd18;\n\
    mov.u64 %rd11, %rd5;\n\
    mov.u32 %r10, 0;\n\
L_hd256_vt_loop:\n\
    setp.ge.u32 %p7, %r10, %r1;\n\
    @%p7 bra L_hd256_store;\n\
    ld.global.f32 %f9, [%rd11];\n\
    mul.rn.f32 %f9, %f9, %f7;\n\
    ld.global.f32 %f28, [%rd14];\n\
    ld.global.f32 %f29, [%rd14+128];\n\
    ld.global.f32 %f30, [%rd14+256];\n\
    ld.global.f32 %f31, [%rd14+384];\n\
    ld.global.f32 %f32, [%rd14+512];\n\
    ld.global.f32 %f33, [%rd14+640];\n\
    ld.global.f32 %f34, [%rd14+768];\n\
    ld.global.f32 %f35, [%rd14+896];\n\
    fma.rn.f32 %f20, %f9, %f28, %f20;\n\
    fma.rn.f32 %f21, %f9, %f29, %f21;\n\
    fma.rn.f32 %f22, %f9, %f30, %f22;\n\
    fma.rn.f32 %f23, %f9, %f31, %f23;\n\
    fma.rn.f32 %f24, %f9, %f32, %f24;\n\
    fma.rn.f32 %f25, %f9, %f33, %f25;\n\
    fma.rn.f32 %f26, %f9, %f34, %f26;\n\
    fma.rn.f32 %f27, %f9, %f35, %f27;\n\
    add.u64 %rd11, %rd11, 4;\n\
    add.u64 %rd14, %rd14, %rd7;\n\
    add.u32 %r10, %r10, 1;\n\
    bra L_hd256_vt_loop;\n\
\n\
L_hd256_store:\n\
    add.u64 %rd17, %rd16, %rd18;\n\
    add.u64 %rd15, %rd4, %rd18;\n\
    ld.global.f32 %f15, [%rd17];\n\
    neg.f32 %f16, %f15;\n\
    mul.rn.f32 %f16, %f16, %f12;\n\
    max.f32 %f16, %f16, %f13;\n\
    min.f32 %f16, %f16, %f17;\n\
    ex2.approx.f32 %f16, %f16;\n\
    add.rn.f32 %f16, %f11, %f16;\n\
    div.rn.f32 %f16, %f11, %f16;\n\
    mul.rn.f32 %f20, %f20, %f16;\n\
    st.global.f32 [%rd15], %f20;\n\
    ld.global.f32 %f15, [%rd17+128];\n\
    neg.f32 %f16, %f15;\n\
    mul.rn.f32 %f16, %f16, %f12;\n\
    max.f32 %f16, %f16, %f13;\n\
    min.f32 %f16, %f16, %f17;\n\
    ex2.approx.f32 %f16, %f16;\n\
    add.rn.f32 %f16, %f11, %f16;\n\
    div.rn.f32 %f16, %f11, %f16;\n\
    mul.rn.f32 %f21, %f21, %f16;\n\
    st.global.f32 [%rd15+128], %f21;\n\
    ld.global.f32 %f15, [%rd17+256];\n\
    neg.f32 %f16, %f15;\n\
    mul.rn.f32 %f16, %f16, %f12;\n\
    max.f32 %f16, %f16, %f13;\n\
    min.f32 %f16, %f16, %f17;\n\
    ex2.approx.f32 %f16, %f16;\n\
    add.rn.f32 %f16, %f11, %f16;\n\
    div.rn.f32 %f16, %f11, %f16;\n\
    mul.rn.f32 %f22, %f22, %f16;\n\
    st.global.f32 [%rd15+256], %f22;\n\
    ld.global.f32 %f15, [%rd17+384];\n\
    neg.f32 %f16, %f15;\n\
    mul.rn.f32 %f16, %f16, %f12;\n\
    max.f32 %f16, %f16, %f13;\n\
    min.f32 %f16, %f16, %f17;\n\
    ex2.approx.f32 %f16, %f16;\n\
    add.rn.f32 %f16, %f11, %f16;\n\
    div.rn.f32 %f16, %f11, %f16;\n\
    mul.rn.f32 %f23, %f23, %f16;\n\
    st.global.f32 [%rd15+384], %f23;\n\
    ld.global.f32 %f15, [%rd17+512];\n\
    neg.f32 %f16, %f15;\n\
    mul.rn.f32 %f16, %f16, %f12;\n\
    max.f32 %f16, %f16, %f13;\n\
    min.f32 %f16, %f16, %f17;\n\
    ex2.approx.f32 %f16, %f16;\n\
    add.rn.f32 %f16, %f11, %f16;\n\
    div.rn.f32 %f16, %f11, %f16;\n\
    mul.rn.f32 %f24, %f24, %f16;\n\
    st.global.f32 [%rd15+512], %f24;\n\
    ld.global.f32 %f15, [%rd17+640];\n\
    neg.f32 %f16, %f15;\n\
    mul.rn.f32 %f16, %f16, %f12;\n\
    max.f32 %f16, %f16, %f13;\n\
    min.f32 %f16, %f16, %f17;\n\
    ex2.approx.f32 %f16, %f16;\n\
    add.rn.f32 %f16, %f11, %f16;\n\
    div.rn.f32 %f16, %f11, %f16;\n\
    mul.rn.f32 %f25, %f25, %f16;\n\
    st.global.f32 [%rd15+640], %f25;\n\
    ld.global.f32 %f15, [%rd17+768];\n\
    neg.f32 %f16, %f15;\n\
    mul.rn.f32 %f16, %f16, %f12;\n\
    max.f32 %f16, %f16, %f13;\n\
    min.f32 %f16, %f16, %f17;\n\
    ex2.approx.f32 %f16, %f16;\n\
    add.rn.f32 %f16, %f11, %f16;\n\
    div.rn.f32 %f16, %f11, %f16;\n\
    mul.rn.f32 %f26, %f26, %f16;\n\
    st.global.f32 [%rd15+768], %f26;\n\
    ld.global.f32 %f15, [%rd17+896];\n\
    neg.f32 %f16, %f15;\n\
    mul.rn.f32 %f16, %f16, %f12;\n\
    max.f32 %f16, %f16, %f13;\n\
    min.f32 %f16, %f16, %f17;\n\
    ex2.approx.f32 %f16, %f16;\n\
    add.rn.f32 %f16, %f11, %f16;\n\
    div.rn.f32 %f16, %f11, %f16;\n\
    mul.rn.f32 %f27, %f27, %f16;\n\
    st.global.f32 [%rd15+896], %f27;\n\
    bra L_done;\n\
\n\
L_hd256_256t_entry:\n\
    shr.u32 %r15, %r7, 5;\n\
    and.b32 %r16, %r7, 31;\n\
    mul.wide.u32 %rd18, %r16, 4;\n\
    add.u64 %rd19, %rd1, %rd18;\n\
    ld.global.f32 %f20, [%rd19];\n\
    ld.global.f32 %f21, [%rd19+128];\n\
    ld.global.f32 %f22, [%rd19+256];\n\
    ld.global.f32 %f23, [%rd19+384];\n\
    ld.global.f32 %f24, [%rd19+512];\n\
    ld.global.f32 %f25, [%rd19+640];\n\
    ld.global.f32 %f26, [%rd19+768];\n\
    ld.global.f32 %f27, [%rd19+896];\n\
    shl.b64 %rd20, %rd7, 3;\n\
    cvt.u64.u32 %rd21, %r15;\n\
    mul.lo.u64 %rd21, %rd21, %rd7;\n\
    add.u64 %rd9, %rd2, %rd21;\n\
    add.u64 %rd9, %rd9, %rd18;\n\
    mul.wide.u32 %rd22, %r15, 4;\n\
    add.u64 %rd11, %rd5, %rd22;\n\
    mov.u32 %r10, %r15;\n\
L_t256_score:\n\
    setp.ge.u32 %p1, %r10, %r1;\n\
    @%p1 bra L_t256_max_red;\n\
    ld.global.f32 %f28, [%rd9];\n\
    ld.global.f32 %f29, [%rd9+128];\n\
    ld.global.f32 %f30, [%rd9+256];\n\
    ld.global.f32 %f31, [%rd9+384];\n\
    ld.global.f32 %f32, [%rd9+512];\n\
    ld.global.f32 %f33, [%rd9+640];\n\
    ld.global.f32 %f34, [%rd9+768];\n\
    ld.global.f32 %f35, [%rd9+896];\n\
    mul.rn.f32 %f3, %f20, %f28;\n\
    fma.rn.f32 %f3, %f21, %f29, %f3;\n\
    fma.rn.f32 %f3, %f22, %f30, %f3;\n\
    fma.rn.f32 %f3, %f23, %f31, %f3;\n\
    fma.rn.f32 %f3, %f24, %f32, %f3;\n\
    fma.rn.f32 %f3, %f25, %f33, %f3;\n\
    fma.rn.f32 %f3, %f26, %f34, %f3;\n\
    fma.rn.f32 %f3, %f27, %f35, %f3;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mov.b32 %r12, %f3;\n\
    shfl.sync.bfly.b32 %r13, %r12, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    mul.rn.f32 %f3, %f3, %f1;\n\
    max.f32 %f2, %f2, %f3;\n\
    setp.eq.u32 %p3, %r16, 0;\n\
    @%p3 st.global.f32 [%rd11], %f3;\n\
    add.u64 %rd11, %rd11, 32;\n\
    add.u64 %rd9, %rd9, %rd20;\n\
    add.u32 %r10, %r10, 8;\n\
    bra L_t256_score;\n\
\n\
L_t256_max_red:\n\
    mov.u64 %rd23, s_red;\n\
    setp.eq.u32 %p3, %r16, 0;\n\
    @!%p3 bra L_t256_msync;\n\
    mul.wide.u32 %rd24, %r15, 4;\n\
    add.u64 %rd25, %rd23, %rd24;\n\
    st.shared.f32 [%rd25], %f2;\n\
L_t256_msync:\n\
    membar.cta;\n\
    bar.sync 0;\n\
    ld.shared.f32 %f2, [%rd23];\n\
    ld.shared.f32 %f4, [%rd23+4];\n\
    max.f32 %f2, %f2, %f4;\n\
    ld.shared.f32 %f4, [%rd23+8];\n\
    max.f32 %f2, %f2, %f4;\n\
    ld.shared.f32 %f4, [%rd23+12];\n\
    max.f32 %f2, %f2, %f4;\n\
    ld.shared.f32 %f4, [%rd23+16];\n\
    max.f32 %f2, %f2, %f4;\n\
    ld.shared.f32 %f4, [%rd23+20];\n\
    max.f32 %f2, %f2, %f4;\n\
    ld.shared.f32 %f4, [%rd23+24];\n\
    max.f32 %f2, %f2, %f4;\n\
    ld.shared.f32 %f4, [%rd23+28];\n\
    max.f32 %f2, %f2, %f4;\n\
\n\
    mov.f32 %f6, 0f00000000;\n\
    mov.u32 %r10, %r7;\n\
L_t256_exp:\n\
    setp.ge.u32 %p4, %r10, %r1;\n\
    @%p4 bra L_t256_dred;\n\
    mul.wide.u32 %rd10, %r10, 4;\n\
    add.u64 %rd11, %rd5, %rd10;\n\
    ld.global.f32 %f4, [%rd11];\n\
    sub.rn.f32 %f4, %f4, %f2;\n\
    mul.rn.f32 %f4, %f4, %f12;\n\
    max.f32 %f4, %f4, %f13;\n\
    ex2.approx.f32 %f4, %f4;\n\
    st.global.f32 [%rd11], %f4;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    add.u32 %r10, %r10, 256;\n\
    bra L_t256_exp;\n\
\n\
L_t256_dred:\n\
    mov.b32 %r12, %f6;\n\
    shfl.sync.bfly.b32 %r13, %r12, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    mov.b32 %r12, %f6;\n\
    shfl.sync.bfly.b32 %r13, %r12, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    mov.b32 %r12, %f6;\n\
    shfl.sync.bfly.b32 %r13, %r12, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    mov.b32 %r12, %f6;\n\
    shfl.sync.bfly.b32 %r13, %r12, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    mov.b32 %r12, %f6;\n\
    shfl.sync.bfly.b32 %r13, %r12, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    bar.sync 0;\n\
    setp.eq.u32 %p3, %r16, 0;\n\
    @!%p3 bra L_t256_dsync;\n\
    mul.wide.u32 %rd24, %r15, 4;\n\
    add.u64 %rd25, %rd23, %rd24;\n\
    st.shared.f32 [%rd25], %f6;\n\
L_t256_dsync:\n\
    membar.cta;\n\
    bar.sync 0;\n\
    ld.shared.f32 %f6, [%rd23];\n\
    ld.shared.f32 %f4, [%rd23+4];\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    ld.shared.f32 %f4, [%rd23+8];\n\
    ld.shared.f32 %f5, [%rd23+12];\n\
    add.rn.f32 %f4, %f4, %f5;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    ld.shared.f32 %f4, [%rd23+16];\n\
    ld.shared.f32 %f5, [%rd23+20];\n\
    add.rn.f32 %f4, %f4, %f5;\n\
    ld.shared.f32 %f8, [%rd23+24];\n\
    ld.shared.f32 %f9, [%rd23+28];\n\
    add.rn.f32 %f8, %f8, %f9;\n\
    add.rn.f32 %f4, %f4, %f8;\n\
    add.rn.f32 %f6, %f6, %f4;\n\
    setp.gt.f32 %p5, %f6, %f14;\n\
    mov.f32 %f7, 0f00000000;\n\
    @%p5 div.rn.f32 %f7, %f11, %f6;\n\
\n\
    mul.wide.u32 %rd12, %r7, 4;\n\
    add.u64 %rd14, %rd3, %rd12;\n\
    mov.u64 %rd11, %rd5;\n\
    mov.f32 %f8, 0f00000000;\n\
    shl.b64 %rd20, %rd7, 2;\n\
    add.u64 %rd21, %rd7, %rd7;\n\
    add.u64 %rd22, %rd21, %rd7;\n\
    mov.u32 %r10, 0;\n\
    and.b32 %r17, %r1, 0xfffffffc;\n\
L_t256_v4:\n\
    setp.ge.u32 %p7, %r10, %r17;\n\
    @%p7 bra L_t256_v1;\n\
    ld.global.f32 %f20, [%rd11];\n\
    ld.global.f32 %f21, [%rd11+4];\n\
    ld.global.f32 %f22, [%rd11+8];\n\
    ld.global.f32 %f23, [%rd11+12];\n\
    ld.global.f32 %f28, [%rd14];\n\
    add.u64 %rd24, %rd14, %rd7;\n\
    ld.global.f32 %f29, [%rd24];\n\
    add.u64 %rd24, %rd14, %rd21;\n\
    ld.global.f32 %f30, [%rd24];\n\
    add.u64 %rd24, %rd14, %rd22;\n\
    ld.global.f32 %f31, [%rd24];\n\
    fma.rn.f32 %f8, %f20, %f28, %f8;\n\
    fma.rn.f32 %f8, %f21, %f29, %f8;\n\
    fma.rn.f32 %f8, %f22, %f30, %f8;\n\
    fma.rn.f32 %f8, %f23, %f31, %f8;\n\
    add.u64 %rd11, %rd11, 16;\n\
    add.u64 %rd14, %rd14, %rd20;\n\
    add.u32 %r10, %r10, 4;\n\
    bra L_t256_v4;\n\
L_t256_v1:\n\
    setp.ge.u32 %p7, %r10, %r1;\n\
    @%p7 bra L_t256_store;\n\
    ld.global.f32 %f20, [%rd11];\n\
    ld.global.f32 %f28, [%rd14];\n\
    fma.rn.f32 %f8, %f20, %f28, %f8;\n\
    add.u64 %rd11, %rd11, 4;\n\
    add.u64 %rd14, %rd14, %rd7;\n\
    add.u32 %r10, %r10, 1;\n\
    bra L_t256_v1;\n\
L_t256_store:\n\
    mul.rn.f32 %f8, %f8, %f7;\n\
    add.u64 %rd17, %rd16, %rd12;\n\
    ld.global.f32 %f15, [%rd17];\n\
    neg.f32 %f16, %f15;\n\
    mul.rn.f32 %f16, %f16, %f12;\n\
    max.f32 %f16, %f16, %f13;\n\
    min.f32 %f16, %f16, %f17;\n\
    ex2.approx.f32 %f16, %f16;\n\
    add.rn.f32 %f16, %f11, %f16;\n\
    div.rn.f32 %f16, %f11, %f16;\n\
    mul.rn.f32 %f8, %f8, %f16;\n\
    add.u64 %rd15, %rd4, %rd12;\n\
    st.global.f32 [%rd15], %f8;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) elementwise SwiGLU kernel (`out[i] = silu(gate[i]) * up[i]`).
pub const SWIGLU_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_swiglu_f32(\n\
    .param .u64 param_gate,\n\
    .param .u64 param_up,\n\
    .param .u64 param_out,\n\
    .param .u32 param_len\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<6>;\n\
    .reg .b64 %rd<9>;\n\
    .reg .f32 %f<10>;\n\
\n\
    ld.param.u32 %r1, [param_len];\n\
    mov.u32 %r2, %ctaid.x;\n\
    mov.u32 %r3, %ntid.x;\n\
    mov.u32 %r4, %tid.x;\n\
    mad.lo.u32 %r5, %r2, %r3, %r4;\n\
    setp.ge.u32 %p0, %r5, %r1;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_gate];\n\
    ld.param.u64 %rd2, [param_up];\n\
    ld.param.u64 %rd3, [param_out];\n\
    cvta.to.global.u64 %rd4, %rd1;\n\
    cvta.to.global.u64 %rd5, %rd2;\n\
    cvta.to.global.u64 %rd6, %rd3;\n\
\n\
    mul.wide.u32 %rd7, %r5, 4;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
    ld.global.f32 %f1, [%rd8];\n\
    add.u64 %rd8, %rd5, %rd7;\n\
    ld.global.f32 %f2, [%rd8];\n\
\n\
    mov.f32 %f5, 0f3F800000;\n\
    mov.f32 %f6, 0f3FB8AA3B;\n\
    mov.f32 %f7, 0fC2FC0000;\n\
    mov.f32 %f8, 0f42FC0000;\n\
\n\
    neg.f32 %f3, %f1;\n\
    mul.rn.f32 %f3, %f3, %f6;\n\
    max.f32 %f3, %f3, %f7;\n\
    min.f32 %f3, %f3, %f8;\n\
    ex2.approx.f32 %f3, %f3;\n\
    add.rn.f32 %f3, %f5, %f3;\n\
    div.rn.f32 %f3, %f5, %f3;\n\
    mul.rn.f32 %f4, %f1, %f3;\n\
    mul.rn.f32 %f9, %f4, %f2;\n\
\n\
    add.u64 %rd8, %rd6, %rd7;\n\
    st.global.f32 [%rd8], %f9;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) scaled residual add kernel (`dst[i] += scale * src[i]`).
pub const RESIDUAL_SCALE_ADD_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_residual_scale_add_f32(\n\
    .param .u64 param_dst,\n\
    .param .u64 param_src,\n\
    .param .u32 param_len,\n\
    .param .f32 param_scale\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<6>;\n\
    .reg .b64 %rd<7>;\n\
    .reg .f32 %f<5>;\n\
\n\
    ld.param.u32 %r1, [param_len];\n\
    mov.u32 %r2, %ctaid.x;\n\
    mov.u32 %r3, %ntid.x;\n\
    mov.u32 %r4, %tid.x;\n\
    mad.lo.u32 %r5, %r2, %r3, %r4;\n\
    setp.ge.u32 %p0, %r5, %r1;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_dst];\n\
    ld.param.u64 %rd2, [param_src];\n\
    ld.param.f32 %f1, [param_scale];\n\
    cvta.to.global.u64 %rd3, %rd1;\n\
    cvta.to.global.u64 %rd4, %rd2;\n\
\n\
    mul.wide.u32 %rd5, %r5, 4;\n\
    add.u64 %rd6, %rd3, %rd5;\n\
    ld.global.f32 %f2, [%rd6];\n\
    add.u64 %rd4, %rd4, %rd5;\n\
    ld.global.f32 %f3, [%rd4];\n\
    fma.rn.f32 %f4, %f1, %f3, %f2;\n\
    st.global.f32 [%rd6], %f4;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) warp-per-row dense `FP32` GEMV kernel
/// (`out[r] = sum_{c=0..cols-1} weights[r * cols + c] * x[c]`).
pub const GEMV_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_gemv_f32(\n\
    .param .u64 param_weights,\n\
    .param .u64 param_x,\n\
    .param .u64 param_out,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols\n\
)\n\
{\n\
    .reg .pred %p<6>;\n\
    .reg .b32 %r<18>;\n\
    .reg .b64 %rd<15>;\n\
    .reg .f32 %f<16>;\n\
\n\
    mov.u32 %r4, %ntid.x;\n\
    shr.u32 %r8, %r4, 5;\n\
    and.b32 %r14, %r4, 31;\n\
    setp.eq.u32 %p0, %r8, 0;\n\
    @%p0 bra L_done;\n\
    setp.ne.u32 %p0, %r14, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_weights];\n\
    ld.param.u64 %rd2, [param_x];\n\
    ld.param.u64 %rd3, [param_out];\n\
    ld.param.u32 %r1, [param_rows];\n\
    ld.param.u32 %r2, [param_cols];\n\
\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u32 %r5, %ctaid.x;\n\
    shr.u32 %r6, %r3, 5;\n\
    and.b32 %r7, %r3, 31;\n\
    mad.lo.u32 %r9, %r5, %r8, %r6;\n\
    setp.ge.u32 %p1, %r9, %r1;\n\
    @%p1 bra L_done;\n\
\n\
    cvta.to.global.u64 %rd4, %rd1;\n\
    cvta.to.global.u64 %rd5, %rd2;\n\
    cvta.to.global.u64 %rd6, %rd3;\n\
\n\
    mul.wide.u32 %rd7, %r9, %r2;\n\
    shl.b64 %rd7, %rd7, 2;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
\n\
    mov.f32 %f1, 0f00000000;\n\
    or.b64 %rd13, %rd8, %rd5;\n\
    cvt.u32.u64 %r15, %rd13;\n\
    and.b32 %r16, %r2, 3;\n\
    or.b32 %r15, %r15, %r16;\n\
    and.b32 %r15, %r15, 15;\n\
    setp.ne.u32 %p5, %r15, 0;\n\
    @%p5 bra L_scalar_entry;\n\
\n\
    shr.u32 %r17, %r2, 2;\n\
    mov.u32 %r10, %r7;\n\
L_v4_loop:\n\
    setp.ge.u32 %p2, %r10, %r17;\n\
    @%p2 bra L_reduce;\n\
    mul.wide.u32 %rd9, %r10, 16;\n\
    add.u64 %rd10, %rd8, %rd9;\n\
    add.u64 %rd11, %rd5, %rd9;\n\
    ld.global.v4.f32 {%f6, %f7, %f8, %f9}, [%rd10];\n\
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd11];\n\
    fma.rn.f32 %f1, %f6, %f10, %f1;\n\
    fma.rn.f32 %f1, %f7, %f11, %f1;\n\
    fma.rn.f32 %f1, %f8, %f12, %f1;\n\
    fma.rn.f32 %f1, %f9, %f13, %f1;\n\
    add.u32 %r10, %r10, 32;\n\
    bra L_v4_loop;\n\
\n\
L_scalar_entry:\n\
    mov.u32 %r10, %r7;\n\
L_col_loop:\n\
    setp.ge.u32 %p2, %r10, %r2;\n\
    @%p2 bra L_reduce;\n\
    mul.wide.u32 %rd9, %r10, 4;\n\
    add.u64 %rd10, %rd8, %rd9;\n\
    add.u64 %rd11, %rd5, %rd9;\n\
    ld.global.f32 %f2, [%rd10];\n\
    ld.global.f32 %f3, [%rd11];\n\
    fma.rn.f32 %f1, %f2, %f3, %f1;\n\
    add.u32 %r10, %r10, 32;\n\
    bra L_col_loop;\n\
\n\
L_reduce:\n\
    mov.b32 %r11, %f1;\n\
    shfl.sync.bfly.b32 %r12, %r11, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r12;\n\
    add.rn.f32 %f1, %f1, %f4;\n\
    mov.b32 %r11, %f1;\n\
    shfl.sync.bfly.b32 %r12, %r11, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r12;\n\
    add.rn.f32 %f1, %f1, %f4;\n\
    mov.b32 %r11, %f1;\n\
    shfl.sync.bfly.b32 %r12, %r11, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r12;\n\
    add.rn.f32 %f1, %f1, %f4;\n\
    mov.b32 %r11, %f1;\n\
    shfl.sync.bfly.b32 %r12, %r11, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r12;\n\
    add.rn.f32 %f1, %f1, %f4;\n\
    mov.b32 %r11, %f1;\n\
    shfl.sync.bfly.b32 %r12, %r11, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r12;\n\
    add.rn.f32 %f1, %f1, %f4;\n\
\n\
    setp.ne.u32 %p3, %r7, 0;\n\
    @%p3 bra L_done;\n\
    mul.wide.u32 %rd12, %r9, 4;\n\
    add.u64 %rd12, %rd6, %rd12;\n\
    st.global.f32 [%rd12], %f1;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) single-warp symmetric per-row `FP32 -> INT8` quantization
/// kernel (`grid_dim = [1, 1, 1]`, `block_dim = [32, 1, 1]`, `0` shared memory).
///
/// Matches `saebyeok_core::forward_oracle::quantize_row_symmetric_i8` bit-for-bit across all finite,
/// zero/`<= 1e-12`, `NaN`/`Inf`, and exact `.5` tie-away-from-zero inputs.
pub const QUANTIZE_ROW_I8_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_quantize_row_i8_f32(\n\
    .param .u64 param_src_f32,\n\
    .param .u64 param_dst_i8,\n\
    .param .u64 param_out_scale_f32,\n\
    .param .u32 param_len\n\
)\n\
{\n\
    .reg .pred %p<7>;\n\
    .reg .b32 %r<10>;\n\
    .reg .b64 %rd<7>;\n\
    .reg .f32 %f<16>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 32;\n\
    @%p0 bra L_done;\n\
    mov.u32 %r0, %ctaid.x;\n\
    setp.ne.u32 %p0, %r0, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_src_f32];\n\
    ld.param.u64 %rd1, [param_dst_i8];\n\
    ld.param.u64 %rd2, [param_out_scale_f32];\n\
    ld.param.u32 %r1, [param_len];\n\
\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
\n\
    mov.u32 %r2, %tid.x;\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.u32 %r3, %r2;\n\
\n\
L_max_loop:\n\
    setp.ge.u32 %p1, %r3, %r1;\n\
    @%p1 bra L_max_reduce;\n\
    mul.wide.u32 %rd3, %r3, 4;\n\
    add.u64 %rd4, %rd0, %rd3;\n\
    ld.global.f32 %f1, [%rd4];\n\
    abs.f32 %f2, %f1;\n\
    mov.b32 %r4, %f2;\n\
    setp.lt.u32 %p2, %r4, 0x7f800000;\n\
    @%p2 max.f32 %f0, %f0, %f2;\n\
    add.u32 %r3, %r3, 32;\n\
    bra L_max_loop;\n\
\n\
L_max_reduce:\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 16, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    max.f32 %f0, %f0, %f2;\n\
\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 8, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    max.f32 %f0, %f0, %f2;\n\
\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 4, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    max.f32 %f0, %f0, %f2;\n\
\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 2, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    max.f32 %f0, %f0, %f2;\n\
\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 1, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    max.f32 %f0, %f0, %f2;\n\
\n\
    bar.warp.sync 0xffffffff;\n\
\n\
    mov.f32 %f3, 0f42FE0000;\n\
    mov.f32 %f15, 0f2B8CBCCC;\n\
    setp.le.f32 %p3, %f0, %f15;\n\
    @!%p3 bra L_normal;\n\
\n\
    setp.eq.u32 %p4, %r2, 0;\n\
    @!%p4 bra L_zero_init;\n\
    mov.f32 %f4, 0f3F800000;\n\
    div.rn.f32 %f4, %f4, %f3;\n\
    st.global.f32 [%rd2], %f4;\n\
\n\
L_zero_init:\n\
    mov.u32 %r3, %r2;\n\
    mov.b32 %r7, 0;\n\
\n\
L_zero_loop:\n\
    setp.ge.u32 %p1, %r3, %r1;\n\
    @%p1 bra L_done;\n\
    cvt.u64.u32 %rd3, %r3;\n\
    add.u64 %rd4, %rd1, %rd3;\n\
    st.global.u8 [%rd4], %r7;\n\
    add.u32 %r3, %r3, 32;\n\
    bra L_zero_loop;\n\
\n\
L_normal:\n\
    div.rn.f32 %f4, %f0, %f3;\n\
    setp.eq.u32 %p4, %r2, 0;\n\
    @%p4 st.global.f32 [%rd2], %f4;\n\
    div.rn.f32 %f5, %f3, %f0;\n\
    mov.f32 %f6, 0f3F000000;\n\
    mov.f32 %f7, 0f3F800000;\n\
    mov.f32 %f8, 0f00000000;\n\
\n\
    mov.u32 %r3, %r2;\n\
\n\
L_quant_loop:\n\
    setp.ge.u32 %p1, %r3, %r1;\n\
    @%p1 bra L_done;\n\
    mul.wide.u32 %rd3, %r3, 4;\n\
    add.u64 %rd4, %rd0, %rd3;\n\
    ld.global.f32 %f1, [%rd4];\n\
    abs.f32 %f2, %f1;\n\
    mov.b32 %r4, %f2;\n\
    setp.lt.u32 %p2, %r4, 0x7f800000;\n\
    mov.b32 %r7, 0;\n\
    @!%p2 bra L_store_byte;\n\
\n\
    mul.rn.f32 %f9, %f1, %f5;\n\
    abs.f32 %f10, %f9;\n\
    cvt.rmi.f32.f32 %f11, %f10;\n\
    sub.rn.f32 %f12, %f10, %f11;\n\
    setp.ge.f32 %p5, %f12, %f6;\n\
    add.rn.f32 %f13, %f11, %f7;\n\
    selp.f32 %f14, %f13, %f11, %p5;\n\
    min.f32 %f14, %f14, %f3;\n\
    cvt.rzi.s32.f32 %r8, %f14;\n\
    setp.lt.f32 %p6, %f9, %f8;\n\
    neg.s32 %r9, %r8;\n\
    selp.s32 %r7, %r9, %r8, %p6;\n\
\n\
L_store_byte:\n\
    cvt.u64.u32 %rd5, %r3;\n\
    add.u64 %rd6, %rd1, %rd5;\n\
    st.global.u8 [%rd6], %r7;\n\
    add.u32 %r3, %r3, 32;\n\
    bra L_quant_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) device-scale `dp4a.s32.s32` quantized GEMV kernel (`0` host
/// DtoH scale readback: reads `act_scale` directly from global device pointer `param_act_scale_ptr`).
///
/// Uses a `128-bit` vectorized `ld.global.v4.u32` + `ld.global.nc.v4.u32` fast path (`512` INT8
/// weights per warp step) whenever `(((row_weights | act_in) as u32) | cols) & 15 == 0`, with an
/// automatic `32-bit` `ld.global.u32` fallback for non-16-byte-aligned shapes.
pub const DP4A_GEMV_DSCALE_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_dp4a_gemv_dscale_f32(\n\
    .param .u64 param_weights,\n\
    .param .u64 param_row_scales,\n\
    .param .u64 param_act_in,\n\
    .param .u64 param_out_f32,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols,\n\
    .param .u64 param_act_scale_ptr\n\
)\n\
{\n\
    .reg .pred %p<6>;\n\
    .reg .b32 %r<28>;\n\
    .reg .b64 %rd<18>;\n\
    .reg .f32 %f<6>;\n\
\n\
    mov.u32 %r4, %ntid.x;\n\
    shr.u32 %r8, %r4, 5;\n\
    and.b32 %r16, %r4, 31;\n\
    setp.eq.u32 %p0, %r8, 0;\n\
    @%p0 bra L_done;\n\
    setp.ne.u32 %p0, %r16, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_weights];\n\
    ld.param.u64 %rd2, [param_row_scales];\n\
    ld.param.u64 %rd3, [param_act_in];\n\
    ld.param.u64 %rd4, [param_out_f32];\n\
    ld.param.u32 %r1, [param_rows];\n\
    ld.param.u32 %r2, [param_cols];\n\
    ld.param.u64 %rd16, [param_act_scale_ptr];\n\
\n\
    and.b32 %r17, %r2, 3;\n\
    setp.ne.u32 %p4, %r17, 0;\n\
    @%p4 bra L_done;\n\
\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u32 %r5, %ctaid.x;\n\
    shr.u32 %r6, %r3, 5;\n\
    and.b32 %r7, %r3, 31;\n\
    mad.lo.u32 %r9, %r5, %r8, %r6;\n\
\n\
    setp.ge.u32 %p1, %r9, %r1;\n\
    @%p1 bra L_done;\n\
\n\
    cvta.to.global.u64 %rd5, %rd1;\n\
    cvta.to.global.u64 %rd6, %rd2;\n\
    cvta.to.global.u64 %rd7, %rd3;\n\
    cvta.to.global.u64 %rd8, %rd4;\n\
    cvta.to.global.u64 %rd16, %rd16;\n\
\n\
    mul.wide.u32 %rd9, %r9, %r2;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
\n\
    setp.eq.u32 %p5, %r2, 256;\n\
    @!%p5 bra L_check_v4;\n\
    or.b64 %rd17, %rd10, %rd7;\n\
    cvt.u32.u64 %r18, %rd17;\n\
    and.b32 %r18, %r18, 7;\n\
    setp.eq.u32 %p5, %r18, 0;\n\
    @%p5 bra L_c256_entry;\n\
\n\
L_check_v4:\n\
    or.b64 %rd17, %rd10, %rd7;\n\
    cvt.u32.u64 %r18, %rd17;\n\
    or.b32 %r18, %r18, %r2;\n\
    and.b32 %r18, %r18, 15;\n\
    setp.ne.u32 %p5, %r18, 0;\n\
    @%p5 bra L_scalar4_entry;\n\
\n\
    shr.u32 %r10, %r2, 4;\n\
    mov.u32 %r11, %r7;\n\
    mov.b32 %r12, 0;\n\
\n\
L_col_v4_loop:\n\
    setp.ge.u32 %p2, %r11, %r10;\n\
    @%p2 bra L_reduce;\n\
\n\
    mul.wide.u32 %rd11, %r11, 16;\n\
    add.u64 %rd12, %rd10, %rd11;\n\
    add.u64 %rd13, %rd7, %rd11;\n\
    ld.global.v4.u32 {%r20, %r21, %r22, %r23}, [%rd12];\n\
    ld.global.nc.v4.u32 {%r24, %r25, %r26, %r27}, [%rd13];\n\
    dp4a.s32.s32 %r12, %r20, %r24, %r12;\n\
    dp4a.s32.s32 %r12, %r21, %r25, %r12;\n\
    dp4a.s32.s32 %r12, %r22, %r26, %r12;\n\
    dp4a.s32.s32 %r12, %r23, %r27, %r12;\n\
\n\
    add.u32 %r11, %r11, 32;\n\
    bra L_col_v4_loop;\n\
\n\
L_c256_entry:\n\
    mul.wide.u32 %rd11, %r7, 8;\n\
    add.u64 %rd12, %rd10, %rd11;\n\
    add.u64 %rd13, %rd7, %rd11;\n\
    ld.global.v2.u32 {%r20, %r21}, [%rd12];\n\
    ld.global.nc.v2.u32 {%r24, %r25}, [%rd13];\n\
    mov.b32 %r12, 0;\n\
    dp4a.s32.s32 %r12, %r20, %r24, %r12;\n\
    dp4a.s32.s32 %r12, %r21, %r25, %r12;\n\
    bra L_reduce;\n\
\n\
L_scalar4_entry:\n\
    shr.u32 %r10, %r2, 2;\n\
    mov.u32 %r11, %r7;\n\
    mov.b32 %r12, 0;\n\
\n\
L_col_loop:\n\
    setp.ge.u32 %p2, %r11, %r10;\n\
    @%p2 bra L_reduce;\n\
\n\
    mul.wide.u32 %rd11, %r11, 4;\n\
    add.u64 %rd12, %rd10, %rd11;\n\
    add.u64 %rd13, %rd7, %rd11;\n\
    ld.global.u32 %r13, [%rd12];\n\
    ld.global.u32 %r14, [%rd13];\n\
    dp4a.s32.s32 %r12, %r13, %r14, %r12;\n\
\n\
    add.u32 %r11, %r11, 32;\n\
    bra L_col_loop;\n\
\n\
L_reduce:\n\
    shfl.sync.bfly.b32 %r15, %r12, 16, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 8, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 4, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 2, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 1, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
\n\
    setp.ne.u32 %p3, %r7, 0;\n\
    @%p3 bra L_done;\n\
\n\
    cvt.rn.f32.s32 %f2, %r12;\n\
    ld.global.f32 %f1, [%rd16];\n\
    mul.wide.u32 %rd14, %r9, 4;\n\
    add.u64 %rd15, %rd6, %rd14;\n\
    ld.global.f32 %f3, [%rd15];\n\
    mul.rn.f32 %f4, %f3, %f1;\n\
    mul.rn.f32 %f5, %f2, %f4;\n\
    add.u64 %rd15, %rd8, %rd14;\n\
    st.global.f32 [%rd15], %f5;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) device-scalar sigmoid-gated residual add kernel
/// (`dst[i] += sigmoid(*gate_scalar_ptr) * src[i]`, `0` host readback).
pub const RESIDUAL_SIGMOID_SCALE_ADD_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_residual_sigmoid_scale_add_f32(\n\
    .param .u64 param_dst,\n\
    .param .u64 param_src,\n\
    .param .u64 param_gate_scalar_ptr,\n\
    .param .u32 param_len\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<6>;\n\
    .reg .b64 %rd<9>;\n\
    .reg .f32 %f<10>;\n\
\n\
    ld.param.u32 %r1, [param_len];\n\
    mov.u32 %r2, %ctaid.x;\n\
    mov.u32 %r3, %ntid.x;\n\
    mov.u32 %r4, %tid.x;\n\
    mad.lo.u32 %r5, %r2, %r3, %r4;\n\
    setp.ge.u32 %p0, %r5, %r1;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_dst];\n\
    ld.param.u64 %rd2, [param_src];\n\
    ld.param.u64 %rd3, [param_gate_scalar_ptr];\n\
    cvta.to.global.u64 %rd4, %rd1;\n\
    cvta.to.global.u64 %rd5, %rd2;\n\
    cvta.to.global.u64 %rd6, %rd3;\n\
\n\
    ld.global.f32 %f1, [%rd6];\n\
    mov.f32 %f5, 0f3F800000;\n\
    mov.f32 %f6, 0f3FB8AA3B;\n\
    mov.f32 %f7, 0fC2FC0000;\n\
    mov.f32 %f8, 0f42FC0000;\n\
    neg.f32 %f4, %f1;\n\
    mul.rn.f32 %f4, %f4, %f6;\n\
    max.f32 %f4, %f4, %f7;\n\
    min.f32 %f4, %f4, %f8;\n\
    ex2.approx.f32 %f4, %f4;\n\
    add.rn.f32 %f4, %f5, %f4;\n\
    div.rn.f32 %f4, %f5, %f4;\n\
\n\
    mul.wide.u32 %rd7, %r5, 4;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
    ld.global.f32 %f2, [%rd8];\n\
    add.u64 %rd5, %rd5, %rd7;\n\
    ld.global.f32 %f3, [%rd5];\n\
    fma.rn.f32 %f9, %f3, %f4, %f2;\n\
    st.global.f32 [%rd8], %f9;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) device-scale `6-bit` 64-entry VQ-LUT (`192 B` = `256` weights)
/// GEMV kernel matching `saebyeok_core::vq165_pack_row_into` bit-for-bit (`8` warps/block = `256`
/// threads, `1` warp per output row, `8 KiB` zero-bank-conflict replicated shared-memory codebook
/// `s_cb[2048]` loaded before any row-bounds early exit so all threads reach `bar.sync 0`,
/// coalesced `32-bit` `ld.global.u32` / `ld.global.nc.u32` loads across `2` blocks = `512` weights
/// per warp step, and `dp4a.s32.s32` dot accumulation).
pub const VQ165_GEMV_DSCALE_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_vq165_gemv_dscale_f32(\n\
    .param .u64 param_packed_weights,\n\
    .param .u64 param_codebook64,\n\
    .param .u64 param_row_scales,\n\
    .param .u64 param_act_in,\n\
    .param .u64 param_out_f32,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols,\n\
    .param .u64 param_act_scale_ptr\n\
)\n\
{\n\
    .shared .align 4 .u32 s_cb[2048];\n\
    .reg .pred %p<6>;\n\
    .reg .b32 %r<32>;\n\
    .reg .b64 %rd<22>;\n\
    .reg .f32 %f<6>;\n\
\n\
    mov.u32 %r4, %ntid.x;\n\
    shr.u32 %r8, %r4, 5;\n\
    and.b32 %r16, %r4, 31;\n\
    setp.eq.u32 %p0, %r8, 0;\n\
    @%p0 bra L_done;\n\
    setp.ne.u32 %p0, %r16, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r1, [param_rows];\n\
    ld.param.u32 %r2, [param_cols];\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    and.b32 %r17, %r2, 255;\n\
    setp.ne.u32 %p0, %r17, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u64 %rd17, s_cb;\n\
    ld.param.u64 %rd18, [param_codebook64];\n\
    cvta.to.global.u64 %rd18, %rd18;\n\
\n\
    mov.u32 %r18, %r3;\n\
L_cb_loop:\n\
    setp.ge.u32 %p5, %r18, 2048;\n\
    @%p5 bra L_cb_sync;\n\
    shr.u32 %r19, %r18, 5;\n\
    cvt.u64.u32 %rd19, %r19;\n\
    add.u64 %rd20, %rd18, %rd19;\n\
    ld.global.u8 %r20, [%rd20];\n\
    mul.wide.u32 %rd21, %r18, 4;\n\
    add.u64 %rd21, %rd17, %rd21;\n\
    st.shared.u32 [%rd21], %r20;\n\
    add.u32 %r18, %r18, %r4;\n\
    bra L_cb_loop;\n\
\n\
L_cb_sync:\n\
    bar.sync 0;\n\
\n\
    mov.u32 %r5, %ctaid.x;\n\
    shr.u32 %r6, %r3, 5;\n\
    and.b32 %r7, %r3, 31;\n\
    mad.lo.u32 %r9, %r5, %r8, %r6;\n\
    setp.ge.u32 %p1, %r9, %r1;\n\
    @%p1 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_packed_weights];\n\
    ld.param.u64 %rd2, [param_row_scales];\n\
    ld.param.u64 %rd3, [param_act_in];\n\
    ld.param.u64 %rd4, [param_out_f32];\n\
    ld.param.u64 %rd16, [param_act_scale_ptr];\n\
\n\
    cvta.to.global.u64 %rd5, %rd1;\n\
    cvta.to.global.u64 %rd6, %rd2;\n\
    cvta.to.global.u64 %rd7, %rd3;\n\
    cvta.to.global.u64 %rd8, %rd4;\n\
    cvta.to.global.u64 %rd16, %rd16;\n\
\n\
    mul.wide.u32 %rd18, %r7, 4;\n\
    add.u64 %rd17, %rd17, %rd18;\n\
\n\
    shr.u32 %r10, %r2, 8;\n\
    mul.lo.u32 %r19, %r10, 192;\n\
    mul.wide.u32 %rd9, %r9, %r19;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
\n\
    and.b32 %r13, %r7, 15;\n\
    shl.b32 %r13, %r13, 2;\n\
    cvt.u64.u32 %rd11, %r13;\n\
    shr.u32 %r14, %r7, 4;\n\
    add.u64 %rd10, %rd10, %rd11;\n\
    add.u64 %rd7, %rd7, %rd11;\n\
\n\
    mov.b32 %r12, 0;\n\
    mov.u32 %r11, %r14;\n\
\n\
L_blk_loop:\n\
    setp.ge.u32 %p2, %r11, %r10;\n\
    @%p2 bra L_reduce;\n\
\n\
    mul.wide.u32 %rd12, %r11, 192;\n\
    add.u64 %rd12, %rd10, %rd12;\n\
\n\
    mul.wide.u32 %rd13, %r11, 256;\n\
    add.u64 %rd13, %rd7, %rd13;\n\
\n\
    ld.global.u32 %r20, [%rd12];\n\
    ld.global.u32 %r21, [%rd12+64];\n\
    ld.global.u32 %r22, [%rd12+128];\n\
    ld.global.nc.u32 %r27, [%rd13];\n\
    ld.global.nc.u32 %r28, [%rd13+64];\n\
    ld.global.nc.u32 %r29, [%rd13+128];\n\
    ld.global.nc.u32 %r30, [%rd13+192];\n\
\n\
    and.b32 %r23, %r20, 63;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
\n\
    bfe.u32 %r23, %r20, 8, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
\n\
    bfe.u32 %r23, %r20, 16, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
\n\
    bfe.u32 %r23, %r20, 24, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
\n\
    dp4a.s32.s32 %r12, %r26, %r27, %r12;\n\
\n\
    bfe.u32 %r23, %r20, 6, 2;\n\
    and.b32 %r24, %r21, 15;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
\n\
    bfe.u32 %r23, %r20, 14, 2;\n\
    bfe.u32 %r24, %r21, 8, 4;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
\n\
    bfe.u32 %r23, %r20, 22, 2;\n\
    bfe.u32 %r24, %r21, 16, 4;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
\n\
    bfe.u32 %r23, %r20, 30, 2;\n\
    bfe.u32 %r24, %r21, 24, 4;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
\n\
    dp4a.s32.s32 %r12, %r26, %r28, %r12;\n\
\n\
    bfe.u32 %r23, %r21, 4, 4;\n\
    and.b32 %r24, %r22, 3;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
\n\
    bfe.u32 %r23, %r21, 12, 4;\n\
    bfe.u32 %r24, %r22, 8, 2;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
\n\
    bfe.u32 %r23, %r21, 20, 4;\n\
    bfe.u32 %r24, %r22, 16, 2;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
\n\
    bfe.u32 %r23, %r21, 28, 4;\n\
    bfe.u32 %r24, %r22, 24, 2;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
\n\
    dp4a.s32.s32 %r12, %r26, %r29, %r12;\n\
\n\
    bfe.u32 %r23, %r22, 2, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
\n\
    bfe.u32 %r23, %r22, 10, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
\n\
    bfe.u32 %r23, %r22, 18, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
\n\
    bfe.u32 %r23, %r22, 26, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
\n\
    dp4a.s32.s32 %r12, %r26, %r30, %r12;\n\
\n\
    add.u32 %r11, %r11, 2;\n\
    bra L_blk_loop;\n\
\n\
L_reduce:\n\
    shfl.sync.bfly.b32 %r15, %r12, 16, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 8, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 4, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 2, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 1, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
\n\
    setp.ne.u32 %p3, %r7, 0;\n\
    @%p3 bra L_done;\n\
\n\
    cvt.rn.f32.s32 %f2, %r12;\n\
    ld.global.f32 %f1, [%rd16];\n\
    mul.wide.u32 %rd14, %r9, 4;\n\
    add.u64 %rd15, %rd6, %rd14;\n\
    ld.global.f32 %f3, [%rd15];\n\
    mul.rn.f32 %f4, %f3, %f1;\n\
    mul.rn.f32 %f5, %f2, %f4;\n\
    add.u64 %rd15, %rd8, %rd14;\n\
    st.global.f32 [%rd15], %f5;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) single-block (`grid=[1,1,1]`, `block=[256,1,1]`) masked
/// greedy `Argmax + Softmax Uncertainty Stats` kernel (`16 B` output `[argmax_idx, top1_prob,
/// norm_entropy, finite_count]`, strict lowest-index tie-breaking, eliminating `~1 MiB` full
/// vocab logits DtoH on greedy decoding).
pub const LOGITS_ARGMAX_STATS_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_logits_argmax_stats_f32(\n\
    .param .u64 param_logits_f32,\n\
    .param .u64 param_valid_mask_u8,\n\
    .param .u64 param_out_stats_u32,\n\
    .param .u32 param_vocab_size\n\
)\n\
{\n\
    .shared .align 4 .b8 s_red[192];\n\
    .reg .pred %p<9>;\n\
    .reg .b32 %r<20>;\n\
    .reg .b64 %rd<10>;\n\
    .reg .f32 %f<18>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 256;\n\
    @%p0 bra L_done;\n\
    mov.u32 %r0, %ctaid.x;\n\
    setp.ge.u32 %p0, %r0, 4;\n\
    @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_vocab_size];\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_logits_f32];\n\
    ld.param.u64 %rd1, [param_valid_mask_u8];\n\
    ld.param.u64 %rd2, [param_out_stats_u32];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    mul.wide.u32 %rd4, %r0, %r1;\n\
    shl.b64 %rd4, %rd4, 2;\n\
    add.u64 %rd0, %rd0, %rd4;\n\
    mul.wide.u32 %rd4, %r0, 16;\n\
    add.u64 %rd2, %rd2, %rd4;\n\
    mov.u64 %rd3, s_red;\n\
\n\
    mov.u32 %r2, %tid.x;\n\
    shr.u32 %r3, %r2, 5;\n\
    and.b32 %r4, %r2, 31;\n\
\n\
    mov.f32 %f0, 0fFF800000;\n\
    mov.b32 %r6, 0xffffffff;\n\
    mov.u32 %r7, 0;\n\
    mov.u32 %r5, %r2;\n\
\n\
L_p1_loop:\n\
    setp.ge.u32 %p0, %r5, %r1;\n\
    @%p0 bra L_p1_wred;\n\
    cvt.u64.u32 %rd4, %r5;\n\
    add.u64 %rd5, %rd1, %rd4;\n\
    ld.global.u8 %r8, [%rd5];\n\
    setp.eq.u32 %p1, %r8, 0;\n\
    @%p1 bra L_p1_next;\n\
    shl.b64 %rd6, %rd4, 2;\n\
    add.u64 %rd7, %rd0, %rd6;\n\
    ld.global.f32 %f1, [%rd7];\n\
    abs.f32 %f2, %f1;\n\
    mov.b32 %r9, %f2;\n\
    setp.lt.u32 %p2, %r9, 0x7f800000;\n\
    @!%p2 bra L_p1_next;\n\
    add.u32 %r7, %r7, 1;\n\
    setp.gt.f32 %p3, %f1, %f0;\n\
    setp.eq.f32 %p4, %f1, %f0;\n\
    setp.lt.u32 %p5, %r5, %r6;\n\
    and.pred %p6, %p4, %p5;\n\
    or.pred %p7, %p3, %p6;\n\
    selp.f32 %f0, %f1, %f0, %p7;\n\
    selp.b32 %r6, %r5, %r6, %p7;\n\
\n\
L_p1_next:\n\
    add.u32 %r5, %r5, 256;\n\
    bra L_p1_loop;\n\
\n\
L_p1_wred:\n\
    mov.b32 %r10, %f0;\n\
    shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    shfl.sync.bfly.b32 %r12, %r6, 16, 31, 0xffffffff;\n\
    shfl.sync.bfly.b32 %r13, %r7, 16, 31, 0xffffffff;\n\
    add.u32 %r7, %r7, %r13;\n\
    setp.gt.f32 %p3, %f3, %f0;\n\
    setp.eq.f32 %p4, %f3, %f0;\n\
    setp.lt.u32 %p5, %r12, %r6;\n\
    and.pred %p6, %p4, %p5;\n\
    or.pred %p7, %p3, %p6;\n\
    selp.f32 %f0, %f3, %f0, %p7;\n\
    selp.b32 %r6, %r12, %r6, %p7;\n\
\n\
    mov.b32 %r10, %f0;\n\
    shfl.sync.bfly.b32 %r11, %r10, 8, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    shfl.sync.bfly.b32 %r12, %r6, 8, 31, 0xffffffff;\n\
    shfl.sync.bfly.b32 %r13, %r7, 8, 31, 0xffffffff;\n\
    add.u32 %r7, %r7, %r13;\n\
    setp.gt.f32 %p3, %f3, %f0;\n\
    setp.eq.f32 %p4, %f3, %f0;\n\
    setp.lt.u32 %p5, %r12, %r6;\n\
    and.pred %p6, %p4, %p5;\n\
    or.pred %p7, %p3, %p6;\n\
    selp.f32 %f0, %f3, %f0, %p7;\n\
    selp.b32 %r6, %r12, %r6, %p7;\n\
\n\
    mov.b32 %r10, %f0;\n\
    shfl.sync.bfly.b32 %r11, %r10, 4, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    shfl.sync.bfly.b32 %r12, %r6, 4, 31, 0xffffffff;\n\
    shfl.sync.bfly.b32 %r13, %r7, 4, 31, 0xffffffff;\n\
    add.u32 %r7, %r7, %r13;\n\
    setp.gt.f32 %p3, %f3, %f0;\n\
    setp.eq.f32 %p4, %f3, %f0;\n\
    setp.lt.u32 %p5, %r12, %r6;\n\
    and.pred %p6, %p4, %p5;\n\
    or.pred %p7, %p3, %p6;\n\
    selp.f32 %f0, %f3, %f0, %p7;\n\
    selp.b32 %r6, %r12, %r6, %p7;\n\
\n\
    mov.b32 %r10, %f0;\n\
    shfl.sync.bfly.b32 %r11, %r10, 2, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    shfl.sync.bfly.b32 %r12, %r6, 2, 31, 0xffffffff;\n\
    shfl.sync.bfly.b32 %r13, %r7, 2, 31, 0xffffffff;\n\
    add.u32 %r7, %r7, %r13;\n\
    setp.gt.f32 %p3, %f3, %f0;\n\
    setp.eq.f32 %p4, %f3, %f0;\n\
    setp.lt.u32 %p5, %r12, %r6;\n\
    and.pred %p6, %p4, %p5;\n\
    or.pred %p7, %p3, %p6;\n\
    selp.f32 %f0, %f3, %f0, %p7;\n\
    selp.b32 %r6, %r12, %r6, %p7;\n\
\n\
    mov.b32 %r10, %f0;\n\
    shfl.sync.bfly.b32 %r11, %r10, 1, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    shfl.sync.bfly.b32 %r12, %r6, 1, 31, 0xffffffff;\n\
    shfl.sync.bfly.b32 %r13, %r7, 1, 31, 0xffffffff;\n\
    add.u32 %r7, %r7, %r13;\n\
    setp.gt.f32 %p3, %f3, %f0;\n\
    setp.eq.f32 %p4, %f3, %f0;\n\
    setp.lt.u32 %p5, %r12, %r6;\n\
    and.pred %p6, %p4, %p5;\n\
    or.pred %p7, %p3, %p6;\n\
    selp.f32 %f0, %f3, %f0, %p7;\n\
    selp.b32 %r6, %r12, %r6, %p7;\n\
\n\
    setp.eq.u32 %p8, %r4, 0;\n\
    @!%p8 bra L_p1_sync1;\n\
    mul.wide.u32 %rd8, %r3, 4;\n\
    add.u64 %rd9, %rd3, %rd8;\n\
    st.shared.f32 [%rd9], %f0;\n\
    st.shared.u32 [%rd9+32], %r6;\n\
    st.shared.u32 [%rd9+64], %r7;\n\
\n\
L_p1_sync1:\n\
    bar.sync 0;\n\
\n\
    setp.eq.u32 %p8, %r2, 0;\n\
    @!%p8 bra L_p1_sync2;\n\
    mov.f32 %f0, 0fFF800000;\n\
    mov.b32 %r14, 0xffffffff;\n\
    mov.u32 %r15, 0;\n\
    mov.u32 %r5, 0;\n\
\n\
L_p1_bred:\n\
    setp.ge.u32 %p0, %r5, 8;\n\
    @%p0 bra L_p1_store_bcast;\n\
    mul.wide.u32 %rd8, %r5, 4;\n\
    add.u64 %rd9, %rd3, %rd8;\n\
    ld.shared.f32 %f3, [%rd9];\n\
    ld.shared.u32 %r16, [%rd9+32];\n\
    ld.shared.u32 %r17, [%rd9+64];\n\
    add.u32 %r15, %r15, %r17;\n\
    setp.gt.f32 %p3, %f3, %f0;\n\
    setp.eq.f32 %p4, %f3, %f0;\n\
    setp.lt.u32 %p5, %r16, %r14;\n\
    and.pred %p6, %p4, %p5;\n\
    or.pred %p7, %p3, %p6;\n\
    selp.f32 %f0, %f3, %f0, %p7;\n\
    selp.b32 %r14, %r16, %r14, %p7;\n\
    add.u32 %r5, %r5, 1;\n\
    bra L_p1_bred;\n\
\n\
L_p1_store_bcast:\n\
    st.shared.f32 [%rd3+160], %f0;\n\
    st.shared.u32 [%rd3+164], %r14;\n\
    st.shared.u32 [%rd3+168], %r15;\n\
\n\
L_p1_sync2:\n\
    bar.sync 0;\n\
\n\
    ld.shared.f32 %f0, [%rd3+160];\n\
    ld.shared.u32 %r14, [%rd3+164];\n\
    ld.shared.u32 %r15, [%rd3+168];\n\
\n\
    mov.f32 %f7, 0f3F800000;\n\
    mov.f32 %f8, 0f00000000;\n\
    setp.lt.u32 %p0, %r15, 2;\n\
    @!%p0 bra L_p2_start;\n\
\n\
    setp.eq.u32 %p8, %r2, 0;\n\
    @!%p8 bra L_done;\n\
    mov.u32 %r18, 0;\n\
    setp.eq.u32 %p1, %r15, 0;\n\
    selp.b32 %r19, %r18, %r14, %p1;\n\
    st.global.u32 [%rd2], %r19;\n\
    st.global.f32 [%rd2+4], %f7;\n\
    st.global.f32 [%rd2+8], %f8;\n\
    st.global.u32 [%rd2+12], %r15;\n\
    bra L_done;\n\
\n\
L_p2_start:\n\
    mov.f32 %f9, 0f3FB8AA3B;\n\
    mov.f32 %f10, 0f3F317218;\n\
    mov.f32 %f11, 0f42AEAC50;\n\
    mov.f32 %f12, 0f3089705F;\n\
    mov.f32 %f4, 0f00000000;\n\
    mov.f32 %f5, 0f00000000;\n\
    mov.u32 %r5, %r2;\n\
\n\
L_p2_loop:\n\
    setp.ge.u32 %p0, %r5, %r1;\n\
    @%p0 bra L_p2_wred;\n\
    cvt.u64.u32 %rd4, %r5;\n\
    add.u64 %rd5, %rd1, %rd4;\n\
    ld.global.u8 %r8, [%rd5];\n\
    setp.eq.u32 %p1, %r8, 0;\n\
    @%p1 bra L_p2_next;\n\
    shl.b64 %rd6, %rd4, 2;\n\
    add.u64 %rd7, %rd0, %rd6;\n\
    ld.global.f32 %f1, [%rd7];\n\
    abs.f32 %f2, %f1;\n\
    mov.b32 %r9, %f2;\n\
    setp.lt.u32 %p2, %r9, 0x7f800000;\n\
    @!%p2 bra L_p2_next;\n\
    sub.rn.f32 %f2, %f0, %f1;\n\
    setp.gt.f32 %p8, %f2, %f11;\n\
    @%p8 bra L_p2_next;\n\
    neg.f32 %f6, %f2;\n\
    mul.rn.f32 %f6, %f6, %f9;\n\
    ex2.approx.f32 %f6, %f6;\n\
    add.rn.f32 %f4, %f4, %f6;\n\
    fma.rn.f32 %f5, %f2, %f6, %f5;\n\
\n\
L_p2_next:\n\
    add.u32 %r5, %r5, 256;\n\
    bra L_p2_loop;\n\
\n\
L_p2_wred:\n\
    mov.b32 %r10, %f4;\n\
    shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    add.rn.f32 %f4, %f4, %f3;\n\
    mov.b32 %r10, %f5;\n\
    shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    add.rn.f32 %f5, %f5, %f3;\n\
\n\
    mov.b32 %r10, %f4;\n\
    shfl.sync.bfly.b32 %r11, %r10, 8, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    add.rn.f32 %f4, %f4, %f3;\n\
    mov.b32 %r10, %f5;\n\
    shfl.sync.bfly.b32 %r11, %r10, 8, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    add.rn.f32 %f5, %f5, %f3;\n\
\n\
    mov.b32 %r10, %f4;\n\
    shfl.sync.bfly.b32 %r11, %r10, 4, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    add.rn.f32 %f4, %f4, %f3;\n\
    mov.b32 %r10, %f5;\n\
    shfl.sync.bfly.b32 %r11, %r10, 4, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    add.rn.f32 %f5, %f5, %f3;\n\
\n\
    mov.b32 %r10, %f4;\n\
    shfl.sync.bfly.b32 %r11, %r10, 2, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    add.rn.f32 %f4, %f4, %f3;\n\
    mov.b32 %r10, %f5;\n\
    shfl.sync.bfly.b32 %r11, %r10, 2, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    add.rn.f32 %f5, %f5, %f3;\n\
\n\
    mov.b32 %r10, %f4;\n\
    shfl.sync.bfly.b32 %r11, %r10, 1, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    add.rn.f32 %f4, %f4, %f3;\n\
    mov.b32 %r10, %f5;\n\
    shfl.sync.bfly.b32 %r11, %r10, 1, 31, 0xffffffff;\n\
    mov.b32 %f3, %r11;\n\
    add.rn.f32 %f5, %f5, %f3;\n\
\n\
    setp.eq.u32 %p8, %r4, 0;\n\
    @!%p8 bra L_p2_sync;\n\
    mul.wide.u32 %rd8, %r3, 4;\n\
    add.u64 %rd9, %rd3, %rd8;\n\
    st.shared.f32 [%rd9+96], %f4;\n\
    st.shared.f32 [%rd9+128], %f5;\n\
\n\
L_p2_sync:\n\
    bar.sync 0;\n\
\n\
    setp.eq.u32 %p8, %r2, 0;\n\
    @!%p8 bra L_done;\n\
    mov.f32 %f4, 0f00000000;\n\
    mov.f32 %f5, 0f00000000;\n\
    mov.u32 %r5, 0;\n\
\n\
L_p2_bred:\n\
    setp.ge.u32 %p0, %r5, 8;\n\
    @%p0 bra L_p2_finish;\n\
    mul.wide.u32 %rd8, %r5, 4;\n\
    add.u64 %rd9, %rd3, %rd8;\n\
    ld.shared.f32 %f3, [%rd9+96];\n\
    add.rn.f32 %f4, %f4, %f3;\n\
    ld.shared.f32 %f3, [%rd9+128];\n\
    add.rn.f32 %f5, %f5, %f3;\n\
    add.u32 %r5, %r5, 1;\n\
    bra L_p2_bred;\n\
\n\
L_p2_finish:\n\
    div.rn.f32 %f13, %f7, %f4;\n\
    lg2.approx.f32 %f14, %f4;\n\
    mul.rn.f32 %f14, %f14, %f10;\n\
    div.rn.f32 %f15, %f5, %f4;\n\
    add.rn.f32 %f14, %f14, %f15;\n\
    cvt.rn.f32.u32 %f16, %r15;\n\
    lg2.approx.f32 %f16, %f16;\n\
    mul.rn.f32 %f16, %f16, %f10;\n\
    max.f32 %f16, %f16, %f12;\n\
    div.rn.f32 %f17, %f14, %f16;\n\
    max.f32 %f17, %f17, %f8;\n\
    min.f32 %f17, %f17, %f7;\n\
\n\
    st.global.u32 [%rd2], %r14;\n\
    st.global.f32 [%rd2+4], %f13;\n\
    st.global.f32 [%rd2+8], %f17;\n\
    st.global.u32 [%rd2+12], %r15;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) GPU MoE Router Top-K kernel (`grid=[m_width, 1, 1]`,
/// `block=[256, 1, 1]`). Selects Top-`k` (`1 <= k <= 16`) experts with lowest-index tie-breaking,
/// computes normalized softmax weights and normalized routing dispersion (`(1 - sum(w^2)) / (1 - 1/k)`),
/// and writes a compact `144 B` record per token (`<= 576 B` total for `M=4`).
pub const MOE_ROUTER_TOPK_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_moe_router_topk_f32(\n\
    .param .u64 param_router_logits,\n\
    .param .u64 param_out_records,\n\
    .param .u32 param_num_experts,\n\
    .param .u32 param_top_k,\n\
    .param .u32 param_m_width\n\
)\n\
{\n\
    .shared .align 4 .b8 s_buf[192];\n\
    .reg .pred %p<10>;\n\
    .reg .b32 %r<22>;\n\
    .reg .b64 %rd<12>;\n\
    .reg .f32 %f<16>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 256;\n\
    @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_num_experts];\n\
    ld.param.u32 %r2, [param_top_k];\n\
    ld.param.u32 %r3, [param_m_width];\n\
    mov.u32 %r4, %ctaid.x;\n\
    setp.ge.u32 %p0, %r4, %r3;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    min.u32 %r2, %r2, %r1;\n\
    min.u32 %r2, %r2, 16;\n\
\n\
    ld.param.u64 %rd0, [param_router_logits];\n\
    ld.param.u64 %rd1, [param_out_records];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    mul.wide.u32 %rd2, %r4, %r1;\n\
    shl.b64 %rd2, %rd2, 2;\n\
    add.u64 %rd0, %rd0, %rd2;\n\
    mul.wide.u32 %rd3, %r4, 144;\n\
    add.u64 %rd1, %rd1, %rd3;\n\
    mov.u64 %rd4, s_buf;\n\
\n\
    mov.u32 %r5, %tid.x;\n\
    shr.u32 %r6, %r5, 5;\n\
    and.b32 %r7, %r5, 31;\n\
    mov.u32 %r8, 0;\n\
\n\
L_k_loop:\n\
    setp.ge.u32 %p0, %r8, %r2;\n\
    @%p0 bra L_finalize;\n\
\n\
    mov.f32 %f0, 0fFF800000;\n\
    mov.b32 %r9, 0xffffffff;\n\
    mov.u32 %r10, %r5;\n\
\n\
L_scan_loop:\n\
    setp.ge.u32 %p1, %r10, %r1;\n\
    @%p1 bra L_wred;\n\
\n\
    mov.u32 %r11, 0;\n\
L_chk_sel:\n\
    setp.ge.u32 %p2, %r11, %r8;\n\
    @%p2 bra L_load_val;\n\
    mul.wide.u32 %rd5, %r11, 4;\n\
    add.u64 %rd6, %rd4, %rd5;\n\
    ld.shared.u32 %r12, [%rd6];\n\
    setp.eq.u32 %p3, %r12, %r10;\n\
    @%p3 bra L_scan_next;\n\
    add.u32 %r11, %r11, 1;\n\
    bra L_chk_sel;\n\
\n\
L_load_val:\n\
    mul.wide.u32 %rd5, %r10, 4;\n\
    add.u64 %rd6, %rd0, %rd5;\n\
    ld.global.f32 %f1, [%rd6];\n\
    abs.f32 %f2, %f1;\n\
    mov.b32 %r13, %f2;\n\
    setp.lt.u32 %p4, %r13, 0x7f800000;\n\
    mov.f32 %f3, 0fFF800000;\n\
    selp.f32 %f1, %f1, %f3, %p4;\n\
    setp.gt.f32 %p5, %f1, %f0;\n\
    setp.eq.f32 %p6, %f1, %f0;\n\
    setp.lt.u32 %p7, %r10, %r9;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f1, %f0, %p9;\n\
    selp.b32 %r9, %r10, %r9, %p9;\n\
\n\
L_scan_next:\n\
    add.u32 %r10, %r10, 256;\n\
    bra L_scan_loop;\n\
\n\
L_wred:\n\
    mov.b32 %r14, %f0;\n\
    shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    shfl.sync.bfly.b32 %r16, %r9, 16, 31, 0xffffffff;\n\
    setp.gt.f32 %p5, %f4, %f0;\n\
    setp.eq.f32 %p6, %f4, %f0;\n\
    setp.lt.u32 %p7, %r16, %r9;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f4, %f0, %p9;\n\
    selp.b32 %r9, %r16, %r9, %p9;\n\
\n\
    mov.b32 %r14, %f0;\n\
    shfl.sync.bfly.b32 %r15, %r14, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    shfl.sync.bfly.b32 %r16, %r9, 8, 31, 0xffffffff;\n\
    setp.gt.f32 %p5, %f4, %f0;\n\
    setp.eq.f32 %p6, %f4, %f0;\n\
    setp.lt.u32 %p7, %r16, %r9;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f4, %f0, %p9;\n\
    selp.b32 %r9, %r16, %r9, %p9;\n\
\n\
    mov.b32 %r14, %f0;\n\
    shfl.sync.bfly.b32 %r15, %r14, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    shfl.sync.bfly.b32 %r16, %r9, 4, 31, 0xffffffff;\n\
    setp.gt.f32 %p5, %f4, %f0;\n\
    setp.eq.f32 %p6, %f4, %f0;\n\
    setp.lt.u32 %p7, %r16, %r9;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f4, %f0, %p9;\n\
    selp.b32 %r9, %r16, %r9, %p9;\n\
\n\
    mov.b32 %r14, %f0;\n\
    shfl.sync.bfly.b32 %r15, %r14, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    shfl.sync.bfly.b32 %r16, %r9, 2, 31, 0xffffffff;\n\
    setp.gt.f32 %p5, %f4, %f0;\n\
    setp.eq.f32 %p6, %f4, %f0;\n\
    setp.lt.u32 %p7, %r16, %r9;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f4, %f0, %p9;\n\
    selp.b32 %r9, %r16, %r9, %p9;\n\
\n\
    mov.b32 %r14, %f0;\n\
    shfl.sync.bfly.b32 %r15, %r14, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    shfl.sync.bfly.b32 %r16, %r9, 1, 31, 0xffffffff;\n\
    setp.gt.f32 %p5, %f4, %f0;\n\
    setp.eq.f32 %p6, %f4, %f0;\n\
    setp.lt.u32 %p7, %r16, %r9;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f4, %f0, %p9;\n\
    selp.b32 %r9, %r16, %r9, %p9;\n\
\n\
    setp.eq.u32 %p1, %r7, 0;\n\
    @!%p1 bra L_sync1;\n\
    mul.wide.u32 %rd7, %r6, 4;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
    st.shared.f32 [%rd8+128], %f0;\n\
    st.shared.u32 [%rd8+160], %r9;\n\
\n\
L_sync1:\n\
    bar.sync 0;\n\
\n\
    setp.eq.u32 %p1, %r5, 0;\n\
    @!%p1 bra L_sync2;\n\
    mov.f32 %f0, 0fFF800000;\n\
    mov.b32 %r17, 0xffffffff;\n\
    mov.u32 %r18, 0;\n\
L_bred:\n\
    setp.ge.u32 %p2, %r18, 8;\n\
    @%p2 bra L_store_win;\n\
    mul.wide.u32 %rd7, %r18, 4;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
    ld.shared.f32 %f4, [%rd8+128];\n\
    ld.shared.u32 %r19, [%rd8+160];\n\
    setp.gt.f32 %p5, %f4, %f0;\n\
    setp.eq.f32 %p6, %f4, %f0;\n\
    setp.lt.u32 %p7, %r19, %r17;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f4, %f0, %p9;\n\
    selp.b32 %r17, %r19, %r17, %p9;\n\
    add.u32 %r18, %r18, 1;\n\
    bra L_bred;\n\
\n\
L_store_win:\n\
    mul.wide.u32 %rd7, %r8, 4;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
    st.shared.u32 [%rd8], %r17;\n\
    st.shared.f32 [%rd8+64], %f0;\n\
\n\
L_sync2:\n\
    bar.sync 0;\n\
    add.u32 %r8, %r8, 1;\n\
    bra L_k_loop;\n\
\n\
L_finalize:\n\
    setp.eq.u32 %p1, %r5, 0;\n\
    @!%p1 bra L_done;\n\
\n\
    ld.shared.f32 %f5, [%rd4+64];\n\
    abs.f32 %f6, %f5;\n\
    mov.b32 %r20, %f6;\n\
    setp.lt.u32 %p2, %r20, 0x7f800000;\n\
    mov.f32 %f7, 0f00000000;\n\
    mov.f32 %f8, 0f3F800000;\n\
    mov.f32 %f9, 0f3FB8AA3B;\n\
    mov.f32 %f10, 0f42AEAC50;\n\
    cvt.rn.f32.u32 %f11, %r2;\n\
    div.rn.f32 %f12, %f8, %f11;\n\
    @!%p2 bra L_uniform;\n\
\n\
    mov.f32 %f13, 0f00000000;\n\
    mov.u32 %r18, 0;\n\
L_exp_loop:\n\
    setp.ge.u32 %p3, %r18, %r2;\n\
    @%p3 bra L_norm_check;\n\
    mul.wide.u32 %rd7, %r18, 4;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
    ld.shared.f32 %f6, [%rd8+64];\n\
    abs.f32 %f14, %f6;\n\
    mov.b32 %r20, %f14;\n\
    setp.lt.u32 %p4, %r20, 0x7f800000;\n\
    mov.f32 %f15, 0f00000000;\n\
    @!%p4 bra L_store_e;\n\
    sub.rn.f32 %f14, %f5, %f6;\n\
    setp.gt.f32 %p5, %f14, %f10;\n\
    @%p5 bra L_store_e;\n\
    neg.f32 %f15, %f14;\n\
    mul.rn.f32 %f15, %f15, %f9;\n\
    ex2.approx.f32 %f15, %f15;\n\
L_store_e:\n\
    st.shared.f32 [%rd8+64], %f15;\n\
    add.rn.f32 %f13, %f13, %f15;\n\
    add.u32 %r18, %r18, 1;\n\
    bra L_exp_loop;\n\
\n\
L_norm_check:\n\
    setp.gt.f32 %p3, %f13, %f7;\n\
    @!%p3 bra L_uniform;\n\
    div.rn.f32 %f14, %f8, %f13;\n\
    mov.f32 %f13, 0f00000000;\n\
    mov.u32 %r18, 0;\n\
L_norm_loop:\n\
    setp.ge.u32 %p3, %r18, %r2;\n\
    @%p3 bra L_write_out;\n\
    mul.wide.u32 %rd7, %r18, 4;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
    ld.shared.f32 %f6, [%rd8+64];\n\
    mul.rn.f32 %f6, %f6, %f14;\n\
    st.shared.f32 [%rd8+64], %f6;\n\
    fma.rn.f32 %f13, %f6, %f6, %f13;\n\
    add.u32 %r18, %r18, 1;\n\
    bra L_norm_loop;\n\
\n\
L_uniform:\n\
    mov.f32 %f13, 0f00000000;\n\
    mov.u32 %r18, 0;\n\
L_uni_loop:\n\
    setp.ge.u32 %p3, %r18, %r2;\n\
    @%p3 bra L_write_out;\n\
    mul.wide.u32 %rd7, %r18, 4;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
    st.shared.f32 [%rd8+64], %f12;\n\
    fma.rn.f32 %f13, %f12, %f12, %f13;\n\
    add.u32 %r18, %r18, 1;\n\
    bra L_uni_loop;\n\
\n\
L_write_out:\n\
    mov.u32 %r18, 0;\n\
    mov.u32 %r21, 0;\n\
L_emit_loop:\n\
    setp.ge.u32 %p3, %r18, 16;\n\
    @%p3 bra L_emit_disp;\n\
    mul.wide.u32 %rd7, %r18, 4;\n\
    add.u64 %rd9, %rd1, %rd7;\n\
    setp.lt.u32 %p4, %r18, %r2;\n\
    @!%p4 bra L_emit_zero;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
    ld.shared.u32 %r19, [%rd8];\n\
    ld.shared.f32 %f6, [%rd8+64];\n\
    st.global.u32 [%rd9], %r19;\n\
    st.global.f32 [%rd9+64], %f6;\n\
    add.u32 %r18, %r18, 1;\n\
    bra L_emit_loop;\n\
L_emit_zero:\n\
    st.global.u32 [%rd9], %r21;\n\
    st.global.f32 [%rd9+64], %f7;\n\
    add.u32 %r18, %r18, 1;\n\
    bra L_emit_loop;\n\
\n\
L_emit_disp:\n\
    mov.f32 %f15, 0f00000000;\n\
    setp.le.u32 %p3, %r2, 1;\n\
    @%p3 bra L_store_disp;\n\
    sub.rn.f32 %f14, %f8, %f12;\n\
    mov.f32 %f6, 0f358637BD;\n\
    setp.le.f32 %p4, %f14, %f6;\n\
    @%p4 bra L_store_disp;\n\
    sub.rn.f32 %f15, %f8, %f13;\n\
    div.rn.f32 %f15, %f15, %f14;\n\
    max.f32 %f15, %f15, %f7;\n\
    min.f32 %f15, %f15, %f8;\n\
L_store_disp:\n\
    st.global.f32 [%rd1+128], %f15;\n\
    st.global.u32 [%rd1+132], %r2;\n\
    st.global.u32 [%rd1+136], %r21;\n\
    st.global.u32 [%rd1+140], %r21;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) batched `M in 1..=4` `I8RowScale` `dp4a.s32.s32` GEMM kernel.
/// Reads each weight row from global memory ONCE across `m = 0..m_width-1`, executing `1..4`
/// `dp4a.s32.s32` accumulations in registers per warp (with `128-bit` `ld.global.v4.u32` fast path).
pub const DP4A_GEMM_M4_DSCALE_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_dp4a_gemm_m4_dscale_f32(\n\
    .param .u64 param_weights,\n\
    .param .u64 param_row_scales,\n\
    .param .u64 param_act_in_batch,\n\
    .param .u64 param_act_scales,\n\
    .param .u64 param_out_batch,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_act_stride_bytes,\n\
    .param .u32 param_out_stride_elems\n\
)\n\
{\n\
    .reg .pred %p<10>;\n\
    .reg .b32 %r<34>;\n\
    .reg .b64 %rd<26>;\n\
    .reg .f32 %f<8>;\n\
\n\
    mov.u32 %r4, %ntid.x;\n\
    shr.u32 %r8, %r4, 5;\n\
    and.b32 %r16, %r4, 31;\n\
    setp.eq.u32 %p0, %r8, 0;\n\
    @%p0 bra L_done;\n\
    setp.ne.u32 %p0, %r16, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r1, [param_rows];\n\
    ld.param.u32 %r2, [param_cols];\n\
    ld.param.u32 %r28, [param_m_width];\n\
    ld.param.u32 %r29, [param_act_stride_bytes];\n\
    ld.param.u32 %r30, [param_out_stride_elems];\n\
    and.b32 %r17, %r2, 3;\n\
    setp.ne.u32 %p0, %r17, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r28, 0;\n\
    @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r28, 4;\n\
    @%p0 bra L_done;\n\
\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u32 %r5, %ctaid.x;\n\
    shr.u32 %r6, %r3, 5;\n\
    and.b32 %r7, %r3, 31;\n\
    mad.lo.u32 %r9, %r5, %r8, %r6;\n\
    setp.ge.u32 %p1, %r9, %r1;\n\
    @%p1 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_weights];\n\
    ld.param.u64 %rd2, [param_row_scales];\n\
    ld.param.u64 %rd3, [param_act_in_batch];\n\
    ld.param.u64 %rd16, [param_act_scales];\n\
    ld.param.u64 %rd4, [param_out_batch];\n\
    cvta.to.global.u64 %rd5, %rd1;\n\
    cvta.to.global.u64 %rd6, %rd2;\n\
    cvta.to.global.u64 %rd7, %rd3;\n\
    cvta.to.global.u64 %rd16, %rd16;\n\
    cvta.to.global.u64 %rd8, %rd4;\n\
\n\
    mul.wide.u32 %rd9, %r9, %r2;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
    cvt.u64.u32 %rd18, %r29;\n\
    add.u64 %rd19, %rd7, %rd18;\n\
    add.u64 %rd20, %rd19, %rd18;\n\
    add.u64 %rd21, %rd20, %rd18;\n\
\n\
    setp.ge.u32 %p6, %r28, 2;\n\
    setp.ge.u32 %p7, %r28, 3;\n\
    setp.ge.u32 %p8, %r28, 4;\n\
\n\
    mov.b32 %r12, 0;\n\
    mov.b32 %r13, 0;\n\
    mov.b32 %r14, 0;\n\
    mov.b32 %r15, 0;\n\
\n\
    or.b64 %rd17, %rd10, %rd7;\n\
    cvt.u32.u64 %r18, %rd17;\n\
    or.b32 %r18, %r18, %r2;\n\
    or.b32 %r18, %r18, %r29;\n\
    and.b32 %r18, %r18, 15;\n\
    setp.ne.u32 %p5, %r18, 0;\n\
    @%p5 bra L_scalar4_entry;\n\
\n\
    setp.eq.u32 %p5, %r2, 256;\n\
    @%p5 bra L_c256_entry;\n\
\n\
    shr.u32 %r10, %r2, 4;\n\
    mov.u32 %r11, %r7;\n\
L_v4_loop:\n\
    setp.ge.u32 %p2, %r11, %r10;\n\
    @%p2 bra L_reduce;\n\
    mul.wide.u32 %rd11, %r11, 16;\n\
    add.u64 %rd12, %rd10, %rd11;\n\
    ld.global.v4.u32 {%r20, %r21, %r22, %r23}, [%rd12];\n\
\n\
    add.u64 %rd13, %rd7, %rd11;\n\
    ld.global.nc.v4.u32 {%r24, %r25, %r26, %r27}, [%rd13];\n\
    dp4a.s32.s32 %r12, %r20, %r24, %r12;\n\
    dp4a.s32.s32 %r12, %r21, %r25, %r12;\n\
    dp4a.s32.s32 %r12, %r22, %r26, %r12;\n\
    dp4a.s32.s32 %r12, %r23, %r27, %r12;\n\
\n\
    @!%p6 bra L_v4_next;\n\
    add.u64 %rd13, %rd19, %rd11;\n\
    ld.global.nc.v4.u32 {%r24, %r25, %r26, %r27}, [%rd13];\n\
    dp4a.s32.s32 %r13, %r20, %r24, %r13;\n\
    dp4a.s32.s32 %r13, %r21, %r25, %r13;\n\
    dp4a.s32.s32 %r13, %r22, %r26, %r13;\n\
    dp4a.s32.s32 %r13, %r23, %r27, %r13;\n\
\n\
    @!%p7 bra L_v4_next;\n\
    add.u64 %rd13, %rd20, %rd11;\n\
    ld.global.nc.v4.u32 {%r24, %r25, %r26, %r27}, [%rd13];\n\
    dp4a.s32.s32 %r14, %r20, %r24, %r14;\n\
    dp4a.s32.s32 %r14, %r21, %r25, %r14;\n\
    dp4a.s32.s32 %r14, %r22, %r26, %r14;\n\
    dp4a.s32.s32 %r14, %r23, %r27, %r14;\n\
\n\
    @!%p8 bra L_v4_next;\n\
    add.u64 %rd13, %rd21, %rd11;\n\
    ld.global.nc.v4.u32 {%r24, %r25, %r26, %r27}, [%rd13];\n\
    dp4a.s32.s32 %r15, %r20, %r24, %r15;\n\
    dp4a.s32.s32 %r15, %r21, %r25, %r15;\n\
    dp4a.s32.s32 %r15, %r22, %r26, %r15;\n\
    dp4a.s32.s32 %r15, %r23, %r27, %r15;\n\
\n\
L_v4_next:\n\
    add.u32 %r11, %r11, 32;\n\
    bra L_v4_loop;\n\
\n\
L_c256_entry:\n\
    mul.wide.u32 %rd11, %r7, 8;\n\
    add.u64 %rd12, %rd10, %rd11;\n\
    ld.global.v2.u32 {%r20, %r21}, [%rd12];\n\
    add.u64 %rd13, %rd7, %rd11;\n\
    ld.global.nc.v2.u32 {%r24, %r25}, [%rd13];\n\
    dp4a.s32.s32 %r12, %r20, %r24, %r12;\n\
    dp4a.s32.s32 %r12, %r21, %r25, %r12;\n\
    @!%p6 bra L_reduce;\n\
    add.u64 %rd13, %rd19, %rd11;\n\
    ld.global.nc.v2.u32 {%r24, %r25}, [%rd13];\n\
    dp4a.s32.s32 %r13, %r20, %r24, %r13;\n\
    dp4a.s32.s32 %r13, %r21, %r25, %r13;\n\
    @!%p7 bra L_reduce;\n\
    add.u64 %rd13, %rd20, %rd11;\n\
    ld.global.nc.v2.u32 {%r24, %r25}, [%rd13];\n\
    dp4a.s32.s32 %r14, %r20, %r24, %r14;\n\
    dp4a.s32.s32 %r14, %r21, %r25, %r14;\n\
    @!%p8 bra L_reduce;\n\
    add.u64 %rd13, %rd21, %rd11;\n\
    ld.global.nc.v2.u32 {%r24, %r25}, [%rd13];\n\
    dp4a.s32.s32 %r15, %r20, %r24, %r15;\n\
    dp4a.s32.s32 %r15, %r21, %r25, %r15;\n\
    bra L_reduce;\n\
\n\
L_scalar4_entry:\n\
    shr.u32 %r10, %r2, 2;\n\
    mov.u32 %r11, %r7;\n\
L_s4_loop:\n\
    setp.ge.u32 %p2, %r11, %r10;\n\
    @%p2 bra L_reduce;\n\
    mul.wide.u32 %rd11, %r11, 4;\n\
    add.u64 %rd12, %rd10, %rd11;\n\
    ld.global.u32 %r20, [%rd12];\n\
\n\
    add.u64 %rd13, %rd7, %rd11;\n\
    ld.global.nc.u32 %r24, [%rd13];\n\
    dp4a.s32.s32 %r12, %r20, %r24, %r12;\n\
\n\
    @!%p6 bra L_s4_next;\n\
    add.u64 %rd13, %rd19, %rd11;\n\
    ld.global.nc.u32 %r24, [%rd13];\n\
    dp4a.s32.s32 %r13, %r20, %r24, %r13;\n\
\n\
    @!%p7 bra L_s4_next;\n\
    add.u64 %rd13, %rd20, %rd11;\n\
    ld.global.nc.u32 %r24, [%rd13];\n\
    dp4a.s32.s32 %r14, %r20, %r24, %r14;\n\
\n\
    @!%p8 bra L_s4_next;\n\
    add.u64 %rd13, %rd21, %rd11;\n\
    ld.global.nc.u32 %r24, [%rd13];\n\
    dp4a.s32.s32 %r15, %r20, %r24, %r15;\n\
\n\
L_s4_next:\n\
    add.u32 %r11, %r11, 32;\n\
    bra L_s4_loop;\n\
\n\
L_reduce:\n\
    shfl.sync.bfly.b32 %r31, %r12, 16, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r12, 8, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r12, 4, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r12, 2, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r12, 1, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r31;\n\
\n\
    @!%p6 bra L_emit;\n\
    shfl.sync.bfly.b32 %r31, %r13, 16, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r13, 8, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r13, 4, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r13, 2, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r13, 1, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r31;\n\
\n\
    @!%p7 bra L_emit;\n\
    shfl.sync.bfly.b32 %r31, %r14, 16, 31, 0xffffffff;\n\
    add.s32 %r14, %r14, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r14, 8, 31, 0xffffffff;\n\
    add.s32 %r14, %r14, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r14, 4, 31, 0xffffffff;\n\
    add.s32 %r14, %r14, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r14, 2, 31, 0xffffffff;\n\
    add.s32 %r14, %r14, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r14, 1, 31, 0xffffffff;\n\
    add.s32 %r14, %r14, %r31;\n\
\n\
    @!%p8 bra L_emit;\n\
    shfl.sync.bfly.b32 %r31, %r15, 16, 31, 0xffffffff;\n\
    add.s32 %r15, %r15, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r15, 8, 31, 0xffffffff;\n\
    add.s32 %r15, %r15, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r15, 4, 31, 0xffffffff;\n\
    add.s32 %r15, %r15, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r15, 2, 31, 0xffffffff;\n\
    add.s32 %r15, %r15, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r15, 1, 31, 0xffffffff;\n\
    add.s32 %r15, %r15, %r31;\n\
\n\
L_emit:\n\
    setp.ne.u32 %p3, %r7, 0;\n\
    @%p3 bra L_done;\n\
\n\
    mul.wide.u32 %rd14, %r9, 4;\n\
    add.u64 %rd15, %rd6, %rd14;\n\
    ld.global.f32 %f3, [%rd15];\n\
    mul.wide.u32 %rd22, %r30, 4;\n\
    add.u64 %rd23, %rd8, %rd14;\n\
\n\
    ld.global.f32 %f1, [%rd16];\n\
    cvt.rn.f32.s32 %f2, %r12;\n\
    mul.rn.f32 %f4, %f3, %f1;\n\
    mul.rn.f32 %f5, %f2, %f4;\n\
    st.global.f32 [%rd23], %f5;\n\
\n\
    @!%p6 bra L_done;\n\
    add.u64 %rd23, %rd23, %rd22;\n\
    ld.global.f32 %f1, [%rd16+4];\n\
    cvt.rn.f32.s32 %f2, %r13;\n\
    mul.rn.f32 %f4, %f3, %f1;\n\
    mul.rn.f32 %f5, %f2, %f4;\n\
    st.global.f32 [%rd23], %f5;\n\
\n\
    @!%p7 bra L_done;\n\
    add.u64 %rd23, %rd23, %rd22;\n\
    ld.global.f32 %f1, [%rd16+8];\n\
    cvt.rn.f32.s32 %f2, %r14;\n\
    mul.rn.f32 %f4, %f3, %f1;\n\
    mul.rn.f32 %f5, %f2, %f4;\n\
    st.global.f32 [%rd23], %f5;\n\
\n\
    @!%p8 bra L_done;\n\
    add.u64 %rd23, %rd23, %rd22;\n\
    ld.global.f32 %f1, [%rd16+12];\n\
    cvt.rn.f32.s32 %f2, %r15;\n\
    mul.rn.f32 %f4, %f3, %f1;\n\
    mul.rn.f32 %f5, %f2, %f4;\n\
    st.global.f32 [%rd23], %f5;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) batched symmetric `INT8` row quantizer (`grid=[num_rows, 1, 1]`,
/// `block=[256, 1, 1]`), quantizing all intermediate `[i_dim]` or batched `[h_dim]` rows in `1` launch
/// bit-identical to `saebyeok_quantize_row_i8_f32`.
pub const BATCH_QUANTIZE_ROW_I8_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_batch_quantize_row_i8_f32(\n\
    .param .u64 param_src_f32,\n\
    .param .u64 param_dst_i8,\n\
    .param .u64 param_out_scales,\n\
    .param .u32 param_len,\n\
    .param .u32 param_num_rows,\n\
    .param .u32 param_src_stride_elems,\n\
    .param .u32 param_dst_stride_bytes\n\
)\n\
{\n\
    .shared .align 4 .f32 s_wmax[8];\n\
    .reg .pred %p<8>;\n\
    .reg .b32 %r<16>;\n\
    .reg .b64 %rd<12>;\n\
    .reg .f32 %f<16>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 256;\n\
    @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_len];\n\
    ld.param.u32 %r10, [param_num_rows];\n\
    mov.u32 %r11, %ctaid.x;\n\
    setp.ge.u32 %p0, %r11, %r10;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_src_f32];\n\
    ld.param.u64 %rd1, [param_dst_i8];\n\
    ld.param.u64 %rd2, [param_out_scales];\n\
    ld.param.u32 %r12, [param_src_stride_elems];\n\
    ld.param.u32 %r13, [param_dst_stride_bytes];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
\n\
    mul.wide.u32 %rd7, %r11, %r12;\n\
    shl.b64 %rd7, %rd7, 2;\n\
    add.u64 %rd0, %rd0, %rd7;\n\
    mul.wide.u32 %rd8, %r11, %r13;\n\
    add.u64 %rd1, %rd1, %rd8;\n\
    mul.wide.u32 %rd9, %r11, 4;\n\
    add.u64 %rd2, %rd2, %rd9;\n\
    mov.u64 %rd10, s_wmax;\n\
\n\
    mov.u32 %r2, %tid.x;\n\
    shr.u32 %r14, %r2, 5;\n\
    and.b32 %r15, %r2, 31;\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.u32 %r3, %r2;\n\
\n\
L_max_loop:\n\
    setp.ge.u32 %p1, %r3, %r1;\n\
    @%p1 bra L_max_wred;\n\
    mul.wide.u32 %rd3, %r3, 4;\n\
    add.u64 %rd4, %rd0, %rd3;\n\
    ld.global.f32 %f1, [%rd4];\n\
    abs.f32 %f2, %f1;\n\
    mov.b32 %r4, %f2;\n\
    setp.lt.u32 %p2, %r4, 0x7f800000;\n\
    @%p2 max.f32 %f0, %f0, %f2;\n\
    add.u32 %r3, %r3, 256;\n\
    bra L_max_loop;\n\
\n\
L_max_wred:\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 16, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    max.f32 %f0, %f0, %f2;\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 8, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    max.f32 %f0, %f0, %f2;\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 4, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    max.f32 %f0, %f0, %f2;\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 2, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    max.f32 %f0, %f0, %f2;\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 1, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    max.f32 %f0, %f0, %f2;\n\
\n\
    setp.eq.u32 %p7, %r15, 0;\n\
    @!%p7 bra L_sync1;\n\
    mul.wide.u32 %rd3, %r14, 4;\n\
    add.u64 %rd11, %rd10, %rd3;\n\
    st.shared.f32 [%rd11], %f0;\n\
L_sync1:\n\
    bar.sync 0;\n\
\n\
    setp.eq.u32 %p7, %r2, 0;\n\
    @!%p7 bra L_sync2;\n\
    ld.shared.f32 %f0, [%rd10];\n\
    ld.shared.f32 %f2, [%rd10+4];\n\
    max.f32 %f0, %f0, %f2;\n\
    ld.shared.f32 %f2, [%rd10+8];\n\
    max.f32 %f0, %f0, %f2;\n\
    ld.shared.f32 %f2, [%rd10+12];\n\
    max.f32 %f0, %f0, %f2;\n\
    ld.shared.f32 %f2, [%rd10+16];\n\
    max.f32 %f0, %f0, %f2;\n\
    ld.shared.f32 %f2, [%rd10+20];\n\
    max.f32 %f0, %f0, %f2;\n\
    ld.shared.f32 %f2, [%rd10+24];\n\
    max.f32 %f0, %f0, %f2;\n\
    ld.shared.f32 %f2, [%rd10+28];\n\
    max.f32 %f0, %f0, %f2;\n\
    st.shared.f32 [%rd10], %f0;\n\
L_sync2:\n\
    bar.sync 0;\n\
    ld.shared.f32 %f0, [%rd10];\n\
\n\
    mov.f32 %f3, 0f42FE0000;\n\
    mov.f32 %f15, 0f2B8CBCCC;\n\
    setp.le.f32 %p3, %f0, %f15;\n\
    @!%p3 bra L_normal;\n\
\n\
    setp.eq.u32 %p4, %r2, 0;\n\
    @!%p4 bra L_zero_init;\n\
    mov.f32 %f4, 0f3F800000;\n\
    div.rn.f32 %f4, %f4, %f3;\n\
    st.global.f32 [%rd2], %f4;\n\
L_zero_init:\n\
    mov.u32 %r3, %r2;\n\
    mov.b32 %r7, 0;\n\
L_zero_loop:\n\
    setp.ge.u32 %p1, %r3, %r1;\n\
    @%p1 bra L_done;\n\
    cvt.u64.u32 %rd3, %r3;\n\
    add.u64 %rd4, %rd1, %rd3;\n\
    st.global.u8 [%rd4], %r7;\n\
    add.u32 %r3, %r3, 256;\n\
    bra L_zero_loop;\n\
\n\
L_normal:\n\
    div.rn.f32 %f4, %f0, %f3;\n\
    setp.eq.u32 %p4, %r2, 0;\n\
    @%p4 st.global.f32 [%rd2], %f4;\n\
    div.rn.f32 %f5, %f3, %f0;\n\
    mov.f32 %f6, 0f3F000000;\n\
    mov.f32 %f7, 0f3F800000;\n\
    mov.f32 %f8, 0f00000000;\n\
    mov.u32 %r3, %r2;\n\
\n\
L_quant_loop:\n\
    setp.ge.u32 %p1, %r3, %r1;\n\
    @%p1 bra L_done;\n\
    mul.wide.u32 %rd3, %r3, 4;\n\
    add.u64 %rd4, %rd0, %rd3;\n\
    ld.global.f32 %f1, [%rd4];\n\
    abs.f32 %f2, %f1;\n\
    mov.b32 %r4, %f2;\n\
    setp.lt.u32 %p2, %r4, 0x7f800000;\n\
    mov.b32 %r7, 0;\n\
    @!%p2 bra L_store_byte;\n\
    mul.rn.f32 %f9, %f1, %f5;\n\
    abs.f32 %f10, %f9;\n\
    cvt.rmi.f32.f32 %f11, %f10;\n\
    sub.rn.f32 %f12, %f10, %f11;\n\
    setp.ge.f32 %p5, %f12, %f6;\n\
    add.rn.f32 %f13, %f11, %f7;\n\
    selp.f32 %f14, %f13, %f11, %p5;\n\
    min.f32 %f14, %f14, %f3;\n\
    cvt.rzi.s32.f32 %r8, %f14;\n\
    setp.lt.f32 %p6, %f9, %f8;\n\
    neg.s32 %r9, %r8;\n\
    selp.s32 %r7, %r9, %r8, %p6;\n\
L_store_byte:\n\
    cvt.u64.u32 %rd5, %r3;\n\
    add.u64 %rd6, %rd1, %rd5;\n\
    st.global.u8 [%rd6], %r7;\n\
    add.u32 %r3, %r3, 256;\n\
    bra L_quant_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) 2D fused multi-expert `VQ165` `gate + up + SwiGLU` kernel
/// (`grid=[ceil(i_dim / warps_per_block), num_pairs, 1]`, `block=[256, 1, 1]`).
/// Uses zero-bank-conflict replicated shared-memory codebooks `s_cb_gate[2048]` and `s_cb_up[2048]`
/// with uniform `bar.sync 0` BEFORE any row-bounds early exit, reading async-staged 8-ptr/pair table.
pub const VQ165_2D_GATE_UP_SWIGLU_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_vq165_2d_gate_up_swiglu_f32(\n\
    .param .u64 param_ptr_table,\n\
    .param .u64 param_out_act,\n\
    .param .u32 param_i_dim,\n\
    .param .u32 param_h_dim,\n\
    .param .u32 param_num_pairs,\n\
    .param .u32 param_out_stride_elems\n\
)\n\
{\n\
    .shared .align 4 .u32 s_cb_gate[2048];\n\
    .shared .align 4 .u32 s_cb_up[2048];\n\
    .reg .pred %p<6>;\n\
    .reg .b32 %r<34>;\n\
    .reg .b64 %rd<28>;\n\
    .reg .f32 %f<16>;\n\
\n\
    mov.u32 %r4, %ntid.x;\n\
    shr.u32 %r8, %r4, 5;\n\
    and.b32 %r16, %r4, 31;\n\
    setp.eq.u32 %p0, %r8, 0;\n\
    @%p0 bra L_done;\n\
    setp.ne.u32 %p0, %r16, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r1, [param_i_dim];\n\
    ld.param.u32 %r2, [param_h_dim];\n\
    ld.param.u32 %r32, [param_num_pairs];\n\
    ld.param.u32 %r33, [param_out_stride_elems];\n\
    mov.u32 %r31, %ctaid.y;\n\
    setp.ge.u32 %p0, %r31, %r32;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    and.b32 %r17, %r2, 255;\n\
    setp.ne.u32 %p0, %r17, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_ptr_table];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    mul.wide.u32 %rd1, %r31, 64;\n\
    add.u64 %rd0, %rd0, %rd1;\n\
    ld.global.u64 %rd18, [%rd0+8];\n\
    ld.global.u64 %rd22, [%rd0+32];\n\
    cvta.to.global.u64 %rd18, %rd18;\n\
    cvta.to.global.u64 %rd22, %rd22;\n\
\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u64 %rd17, s_cb_gate;\n\
    mov.u64 %rd23, s_cb_up;\n\
    mov.u32 %r18, %r3;\n\
L_cb_loop:\n\
    setp.ge.u32 %p5, %r18, 2048;\n\
    @%p5 bra L_cb_sync;\n\
    shr.u32 %r19, %r18, 5;\n\
    cvt.u64.u32 %rd19, %r19;\n\
    add.u64 %rd20, %rd18, %rd19;\n\
    ld.global.u8 %r20, [%rd20];\n\
    add.u64 %rd20, %rd22, %rd19;\n\
    ld.global.u8 %r21, [%rd20];\n\
    mul.wide.u32 %rd21, %r18, 4;\n\
    add.u64 %rd20, %rd17, %rd21;\n\
    st.shared.u32 [%rd20], %r20;\n\
    add.u64 %rd20, %rd23, %rd21;\n\
    st.shared.u32 [%rd20], %r21;\n\
    add.u32 %r18, %r18, %r4;\n\
    bra L_cb_loop;\n\
\n\
L_cb_sync:\n\
    bar.sync 0;\n\
\n\
    mov.u32 %r5, %ctaid.x;\n\
    shr.u32 %r6, %r3, 5;\n\
    and.b32 %r7, %r3, 31;\n\
    mad.lo.u32 %r9, %r5, %r8, %r6;\n\
    setp.ge.u32 %p1, %r9, %r1;\n\
    @%p1 bra L_done;\n\
\n\
    ld.global.u64 %rd5, [%rd0];\n\
    ld.global.u64 %rd6, [%rd0+16];\n\
    ld.global.u64 %rd24, [%rd0+24];\n\
    ld.global.u64 %rd25, [%rd0+40];\n\
    ld.global.u64 %rd7, [%rd0+48];\n\
    ld.global.u64 %rd16, [%rd0+56];\n\
    ld.param.u64 %rd8, [param_out_act];\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6;\n\
    cvta.to.global.u64 %rd24, %rd24;\n\
    cvta.to.global.u64 %rd25, %rd25;\n\
    cvta.to.global.u64 %rd7, %rd7;\n\
    cvta.to.global.u64 %rd16, %rd16;\n\
    cvta.to.global.u64 %rd8, %rd8;\n\
\n\
    mul.wide.u32 %rd18, %r7, 4;\n\
    add.u64 %rd17, %rd17, %rd18;\n\
    add.u64 %rd23, %rd23, %rd18;\n\
\n\
    shr.u32 %r10, %r2, 8;\n\
    mul.lo.u32 %r19, %r10, 192;\n\
    mul.wide.u32 %rd9, %r9, %r19;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
    add.u64 %rd26, %rd24, %rd9;\n\
\n\
    and.b32 %r13, %r7, 15;\n\
    shl.b32 %r13, %r13, 2;\n\
    cvt.u64.u32 %rd11, %r13;\n\
    shr.u32 %r14, %r7, 4;\n\
    add.u64 %rd10, %rd10, %rd11;\n\
    add.u64 %rd26, %rd26, %rd11;\n\
    add.u64 %rd7, %rd7, %rd11;\n\
\n\
    mov.b32 %r18, 0;\n\
    mov.b32 %r12, 0;\n\
    mov.u32 %r11, %r14;\n\
L_gate_up_loop:\n\
    setp.ge.u32 %p2, %r11, %r10;\n\
    @%p2 bra L_gate_up_reduce;\n\
    mul.wide.u32 %rd13, %r11, 256;\n\
    add.u64 %rd13, %rd7, %rd13;\n\
    ld.global.nc.u32 %r27, [%rd13];\n\
    ld.global.nc.u32 %r28, [%rd13+64];\n\
    ld.global.nc.u32 %r29, [%rd13+128];\n\
    ld.global.nc.u32 %r30, [%rd13+192];\n\
\n\
    mul.wide.u32 %rd12, %r11, 192;\n\
    add.u64 %rd14, %rd10, %rd12;\n\
    ld.global.u32 %r20, [%rd14];\n\
    ld.global.u32 %r21, [%rd14+64];\n\
    ld.global.u32 %r22, [%rd14+128];\n\
\n\
    and.b32 %r23, %r20, 63;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
    bfe.u32 %r23, %r20, 8, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r20, 16, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r20, 24, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
    dp4a.s32.s32 %r18, %r26, %r27, %r18;\n\
\n\
    bfe.u32 %r23, %r20, 6, 2;\n\
    and.b32 %r24, %r21, 15;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
    bfe.u32 %r23, %r20, 14, 2;\n\
    bfe.u32 %r24, %r21, 8, 4;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r20, 22, 2;\n\
    bfe.u32 %r24, %r21, 16, 4;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r20, 30, 2;\n\
    bfe.u32 %r24, %r21, 24, 4;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
    dp4a.s32.s32 %r18, %r26, %r28, %r18;\n\
\n\
    bfe.u32 %r23, %r21, 4, 4;\n\
    and.b32 %r24, %r22, 3;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
    bfe.u32 %r23, %r21, 12, 4;\n\
    bfe.u32 %r24, %r22, 8, 2;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r21, 20, 4;\n\
    bfe.u32 %r24, %r22, 16, 2;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r21, 28, 4;\n\
    bfe.u32 %r24, %r22, 24, 2;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
    dp4a.s32.s32 %r18, %r26, %r29, %r18;\n\
\n\
    bfe.u32 %r23, %r22, 2, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
    bfe.u32 %r23, %r22, 10, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r22, 18, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r22, 26, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
    dp4a.s32.s32 %r18, %r26, %r30, %r18;\n\
\n\
    add.u64 %rd12, %rd26, %rd12;\n\
    ld.global.u32 %r20, [%rd12];\n\
    ld.global.u32 %r21, [%rd12+64];\n\
    ld.global.u32 %r22, [%rd12+128];\n\
\n\
    and.b32 %r23, %r20, 63;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
    bfe.u32 %r23, %r20, 8, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r20, 16, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r20, 24, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
    dp4a.s32.s32 %r12, %r26, %r27, %r12;\n\
\n\
    bfe.u32 %r23, %r20, 6, 2;\n\
    and.b32 %r24, %r21, 15;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
    bfe.u32 %r23, %r20, 14, 2;\n\
    bfe.u32 %r24, %r21, 8, 4;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r20, 22, 2;\n\
    bfe.u32 %r24, %r21, 16, 4;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r20, 30, 2;\n\
    bfe.u32 %r24, %r21, 24, 4;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
    dp4a.s32.s32 %r12, %r26, %r28, %r12;\n\
\n\
    bfe.u32 %r23, %r21, 4, 4;\n\
    and.b32 %r24, %r22, 3;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
    bfe.u32 %r23, %r21, 12, 4;\n\
    bfe.u32 %r24, %r22, 8, 2;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r21, 20, 4;\n\
    bfe.u32 %r24, %r22, 16, 2;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r21, 28, 4;\n\
    bfe.u32 %r24, %r22, 24, 2;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
    dp4a.s32.s32 %r12, %r26, %r29, %r12;\n\
\n\
    bfe.u32 %r23, %r22, 2, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
    bfe.u32 %r23, %r22, 10, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r22, 18, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r22, 26, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd23, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
    dp4a.s32.s32 %r12, %r26, %r30, %r12;\n\
\n\
    add.u32 %r11, %r11, 2;\n\
    bra L_gate_up_loop;\n\
\n\
L_gate_up_reduce:\n\
    shfl.sync.bfly.b32 %r15, %r18, 16, 31, 0xffffffff;\n\
    add.s32 %r18, %r18, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r18, 8, 31, 0xffffffff;\n\
    add.s32 %r18, %r18, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r18, 4, 31, 0xffffffff;\n\
    add.s32 %r18, %r18, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r18, 2, 31, 0xffffffff;\n\
    add.s32 %r18, %r18, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r18, 1, 31, 0xffffffff;\n\
    add.s32 %r18, %r18, %r15;\n\
\n\
    shfl.sync.bfly.b32 %r15, %r12, 16, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 8, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 4, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 2, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 1, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
\n\
    setp.ne.u32 %p3, %r7, 0;\n\
    @%p3 bra L_done;\n\
\n\
    ld.global.f32 %f0, [%rd16];\n\
    mul.wide.u32 %rd14, %r9, 4;\n\
    add.u64 %rd15, %rd6, %rd14;\n\
    ld.global.f32 %f1, [%rd15];\n\
    cvt.rn.f32.s32 %f2, %r18;\n\
    mul.rn.f32 %f3, %f2, %f1;\n\
    mul.rn.f32 %f4, %f3, %f0;\n\
\n\
    add.u64 %rd15, %rd25, %rd14;\n\
    ld.global.f32 %f1, [%rd15];\n\
    cvt.rn.f32.s32 %f2, %r12;\n\
    mul.rn.f32 %f3, %f2, %f1;\n\
    mul.rn.f32 %f5, %f3, %f0;\n\
\n\
    neg.f32 %f10, %f4;\n\
    mov.f32 %f8, 0fC2AE0000;\n\
    mov.f32 %f9, 0f42AE0000;\n\
    max.f32 %f10, %f10, %f8;\n\
    min.f32 %f10, %f10, %f9;\n\
    mov.f32 %f7, 0f3FB8AA3B;\n\
    mul.rn.f32 %f12, %f10, %f7;\n\
    cvt.rni.f32.f32 %f12, %f12;\n\
    mov.f32 %f13, 0fBF317200;\n\
    mul.rn.f32 %f14, %f12, %f13;\n\
    add.rn.f32 %f14, %f10, %f14;\n\
    mov.f32 %f13, 0fB5BFBE8E;\n\
    mul.rn.f32 %f15, %f12, %f13;\n\
    add.rn.f32 %f14, %f14, %f15;\n\
    mov.f32 %f15, 0f3C088889;\n\
    mov.f32 %f13, 0f3D2AAAAB;\n\
    mul.rn.f32 %f15, %f15, %f14;\n\
    add.rn.f32 %f15, %f15, %f13;\n\
    mov.f32 %f13, 0f3E2AAAAB;\n\
    mul.rn.f32 %f15, %f15, %f14;\n\
    add.rn.f32 %f15, %f15, %f13;\n\
    mov.f32 %f13, 0f3F000000;\n\
    mul.rn.f32 %f15, %f15, %f14;\n\
    add.rn.f32 %f15, %f15, %f13;\n\
    mov.f32 %f6, 0f3F800000;\n\
    mul.rn.f32 %f15, %f15, %f14;\n\
    add.rn.f32 %f15, %f15, %f6;\n\
    mul.rn.f32 %f15, %f15, %f14;\n\
    add.rn.f32 %f15, %f15, %f6;\n\
    ex2.approx.f32 %f12, %f12;\n\
    mul.rn.f32 %f10, %f12, %f15;\n\
    add.rn.f32 %f10, %f6, %f10;\n\
    div.rn.f32 %f10, %f6, %f10;\n\
    mul.rn.f32 %f11, %f4, %f10;\n\
    mul.rn.f32 %f11, %f11, %f5;\n\
\n\
    mul.wide.u32 %rd27, %r31, %r33;\n\
    shl.b64 %rd27, %rd27, 2;\n\
    add.u64 %rd15, %rd8, %rd27;\n\
    add.u64 %rd15, %rd15, %rd14;\n\
    st.global.f32 [%rd15], %f11;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) 2D fused multi-expert `I8RowScale` `gate + up + SwiGLU` kernel
/// (`grid=[ceil(i_dim / warps_per_block), num_pairs, 1]`, `block=[256, 1, 1]`), reading `act_i8`
/// ONCE per column step across both `gate` and `up` `dp4a.s32.s32` dot products via 16B-aligned
/// `ld.global.v4.u32` 128-bit vector loads (with unaligned `u32` fallback, `0` `.local` spill).
pub const I8_2D_GATE_UP_SWIGLU_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_i8_2d_gate_up_swiglu_f32(\n\
    .param .u64 param_ptr_table,\n\
    .param .u64 param_out_act,\n\
    .param .u32 param_i_dim,\n\
    .param .u32 param_h_dim,\n\
    .param .u32 param_num_pairs,\n\
    .param .u32 param_out_stride_elems\n\
)\n\
{\n\
    .reg .pred %p<6>;\n\
    .reg .b32 %r<32>;\n\
    .reg .b64 %rd<23>;\n\
    .reg .f32 %f<16>;\n\
\n\
    mov.u32 %r4, %ntid.x;\n\
    shr.u32 %r8, %r4, 5;\n\
    and.b32 %r16, %r4, 31;\n\
    setp.eq.u32 %p0, %r8, 0;\n\
    @%p0 bra L_done;\n\
    setp.ne.u32 %p0, %r16, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r1, [param_i_dim];\n\
    ld.param.u32 %r2, [param_h_dim];\n\
    ld.param.u32 %r18, [param_num_pairs];\n\
    ld.param.u32 %r19, [param_out_stride_elems];\n\
    mov.u32 %r20, %ctaid.y;\n\
    setp.ge.u32 %p0, %r20, %r18;\n\
    @%p0 bra L_done;\n\
    and.b32 %r17, %r2, 3;\n\
    setp.ne.u32 %p0, %r17, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u32 %r5, %ctaid.x;\n\
    shr.u32 %r6, %r3, 5;\n\
    and.b32 %r7, %r3, 31;\n\
    mad.lo.u32 %r9, %r5, %r8, %r6;\n\
    setp.ge.u32 %p1, %r9, %r1;\n\
    @%p1 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_ptr_table];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    mul.wide.u32 %rd1, %r20, 48;\n\
    add.u64 %rd0, %rd0, %rd1;\n\
    ld.global.u64 %rd5, [%rd0];\n\
    ld.global.u64 %rd6, [%rd0+8];\n\
    ld.global.u64 %rd17, [%rd0+16];\n\
    ld.global.u64 %rd18, [%rd0+24];\n\
    ld.global.u64 %rd7, [%rd0+32];\n\
    ld.global.u64 %rd16, [%rd0+40];\n\
    ld.param.u64 %rd8, [param_out_act];\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6;\n\
    cvta.to.global.u64 %rd17, %rd17;\n\
    cvta.to.global.u64 %rd18, %rd18;\n\
    cvta.to.global.u64 %rd7, %rd7;\n\
    cvta.to.global.u64 %rd16, %rd16;\n\
    cvta.to.global.u64 %rd8, %rd8;\n\
\n\
    mul.wide.u32 %rd9, %r9, %r2;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
    add.u64 %rd19, %rd17, %rd9;\n\
\n\
    mov.b32 %r12, 0;\n\
    mov.b32 %r13, 0;\n\
    or.b64 %rd22, %rd10, %rd19;\n\
    or.b64 %rd22, %rd22, %rd7;\n\
    cvt.u32.u64 %r14, %rd22;\n\
    or.b32 %r14, %r14, %r2;\n\
    and.b32 %r14, %r14, 15;\n\
    setp.ne.u32 %p5, %r14, 0;\n\
    @%p5 bra L_scalar4_entry;\n\
\n\
    shr.u32 %r10, %r2, 4;\n\
    mov.u32 %r11, %r7;\n\
L_col_v4_loop:\n\
    setp.ge.u32 %p2, %r11, %r10;\n\
    @%p2 bra L_reduce;\n\
    mul.wide.u32 %rd11, %r11, 16;\n\
    add.u64 %rd13, %rd7, %rd11;\n\
    ld.global.nc.v4.u32 {%r24, %r25, %r26, %r27}, [%rd13];\n\
    add.u64 %rd12, %rd10, %rd11;\n\
    ld.global.v4.u32 {%r28, %r29, %r30, %r31}, [%rd12];\n\
    dp4a.s32.s32 %r12, %r28, %r24, %r12;\n\
    dp4a.s32.s32 %r12, %r29, %r25, %r12;\n\
    dp4a.s32.s32 %r12, %r30, %r26, %r12;\n\
    dp4a.s32.s32 %r12, %r31, %r27, %r12;\n\
    add.u64 %rd20, %rd19, %rd11;\n\
    ld.global.v4.u32 {%r28, %r29, %r30, %r31}, [%rd20];\n\
    dp4a.s32.s32 %r13, %r28, %r24, %r13;\n\
    dp4a.s32.s32 %r13, %r29, %r25, %r13;\n\
    dp4a.s32.s32 %r13, %r30, %r26, %r13;\n\
    dp4a.s32.s32 %r13, %r31, %r27, %r13;\n\
    add.u32 %r11, %r11, 32;\n\
    bra L_col_v4_loop;\n\
\n\
L_scalar4_entry:\n\
    shr.u32 %r10, %r2, 2;\n\
    mov.u32 %r11, %r7;\n\
L_col_loop:\n\
    setp.ge.u32 %p2, %r11, %r10;\n\
    @%p2 bra L_reduce;\n\
    mul.wide.u32 %rd11, %r11, 4;\n\
    add.u64 %rd12, %rd10, %rd11;\n\
    add.u64 %rd20, %rd19, %rd11;\n\
    add.u64 %rd13, %rd7, %rd11;\n\
    ld.global.u32 %r21, [%rd12];\n\
    ld.global.u32 %r22, [%rd20];\n\
    ld.global.nc.u32 %r23, [%rd13];\n\
    dp4a.s32.s32 %r12, %r21, %r23, %r12;\n\
    dp4a.s32.s32 %r13, %r22, %r23, %r13;\n\
    add.u32 %r11, %r11, 32;\n\
    bra L_col_loop;\n\
\n\
L_reduce:\n\
    shfl.sync.bfly.b32 %r15, %r12, 16, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 8, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 4, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 2, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 1, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
\n\
    shfl.sync.bfly.b32 %r15, %r13, 16, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r13, 8, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r13, 4, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r13, 2, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r13, 1, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r15;\n\
\n\
    setp.ne.u32 %p3, %r7, 0;\n\
    @%p3 bra L_done;\n\
\n\
    ld.global.f32 %f0, [%rd16];\n\
    mul.wide.u32 %rd14, %r9, 4;\n\
    add.u64 %rd15, %rd6, %rd14;\n\
    ld.global.f32 %f1, [%rd15];\n\
    cvt.rn.f32.s32 %f2, %r12;\n\
    mul.rn.f32 %f3, %f1, %f0;\n\
    mul.rn.f32 %f4, %f2, %f3;\n\
\n\
    add.u64 %rd15, %rd18, %rd14;\n\
    ld.global.f32 %f1, [%rd15];\n\
    cvt.rn.f32.s32 %f2, %r13;\n\
    mul.rn.f32 %f3, %f1, %f0;\n\
    mul.rn.f32 %f5, %f2, %f3;\n\
\n\
    neg.f32 %f10, %f4;\n\
    mov.f32 %f8, 0fC2AE0000;\n\
    mov.f32 %f9, 0f42AE0000;\n\
    max.f32 %f10, %f10, %f8;\n\
    min.f32 %f10, %f10, %f9;\n\
    mov.f32 %f7, 0f3FB8AA3B;\n\
    mul.rn.f32 %f12, %f10, %f7;\n\
    cvt.rni.f32.f32 %f12, %f12;\n\
    mov.f32 %f13, 0fBF317200;\n\
    mul.rn.f32 %f14, %f12, %f13;\n\
    add.rn.f32 %f14, %f10, %f14;\n\
    mov.f32 %f13, 0fB5BFBE8E;\n\
    mul.rn.f32 %f15, %f12, %f13;\n\
    add.rn.f32 %f14, %f14, %f15;\n\
    mov.f32 %f15, 0f3C088889;\n\
    mov.f32 %f13, 0f3D2AAAAB;\n\
    mul.rn.f32 %f15, %f15, %f14;\n\
    add.rn.f32 %f15, %f15, %f13;\n\
    mov.f32 %f13, 0f3E2AAAAB;\n\
    mul.rn.f32 %f15, %f15, %f14;\n\
    add.rn.f32 %f15, %f15, %f13;\n\
    mov.f32 %f13, 0f3F000000;\n\
    mul.rn.f32 %f15, %f15, %f14;\n\
    add.rn.f32 %f15, %f15, %f13;\n\
    mov.f32 %f6, 0f3F800000;\n\
    mul.rn.f32 %f15, %f15, %f14;\n\
    add.rn.f32 %f15, %f15, %f6;\n\
    mul.rn.f32 %f15, %f15, %f14;\n\
    add.rn.f32 %f15, %f15, %f6;\n\
    ex2.approx.f32 %f12, %f12;\n\
    mul.rn.f32 %f10, %f12, %f15;\n\
    add.rn.f32 %f10, %f6, %f10;\n\
    div.rn.f32 %f10, %f6, %f10;\n\
    mul.rn.f32 %f11, %f4, %f10;\n\
    mul.rn.f32 %f11, %f11, %f5;\n\
\n\
    mul.wide.u32 %rd21, %r20, %r19;\n\
    shl.b64 %rd21, %rd21, 2;\n\
    add.u64 %rd15, %rd8, %rd21;\n\
    add.u64 %rd15, %rd15, %rd14;\n\
    st.global.f32 [%rd15], %f11;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) 2D fused multi-expert `VQ165` `down` projection with
/// `±524,288.0` (`±2^19`) clamped `Q24.40` (`i64`) associative `atom.global.add.u64` accumulation
/// (bit-exact two's-complement 64-bit signed atomic add, `0 LSB` order invariance).
pub const VQ165_2D_DOWN_Q24_40_ADD_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_vq165_2d_down_q24_40_add(\n\
    .param .u64 param_ptr_table,\n\
    .param .u64 param_pair_meta,\n\
    .param .u64 param_q24_40_accum,\n\
    .param .u32 param_h_dim,\n\
    .param .u32 param_i_dim,\n\
    .param .u32 param_num_pairs,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_accum_stride_elems\n\
)\n\
{\n\
    .shared .align 4 .u32 s_cb[2048];\n\
    .reg .pred %p<7>;\n\
    .reg .b32 %r<36>;\n\
    .reg .b64 %rd<26>;\n\
    .reg .f32 %f<10>;\n\
    .reg .f64 %fd<3>;\n\
\n\
    mov.u32 %r4, %ntid.x;\n\
    shr.u32 %r8, %r4, 5;\n\
    and.b32 %r16, %r4, 31;\n\
    setp.eq.u32 %p0, %r8, 0;\n\
    @%p0 bra L_done;\n\
    setp.ne.u32 %p0, %r16, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r1, [param_h_dim];\n\
    ld.param.u32 %r2, [param_i_dim];\n\
    ld.param.u32 %r31, [param_num_pairs];\n\
    ld.param.u32 %r32, [param_m_width];\n\
    ld.param.u32 %r33, [param_accum_stride_elems];\n\
    mov.u32 %r34, %ctaid.y;\n\
    setp.ge.u32 %p0, %r34, %r31;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    and.b32 %r17, %r2, 255;\n\
    setp.ne.u32 %p0, %r17, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_ptr_table];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    mul.wide.u32 %rd1, %r34, 40;\n\
    add.u64 %rd0, %rd0, %rd1;\n\
    ld.global.u64 %rd18, [%rd0+8];\n\
    cvta.to.global.u64 %rd18, %rd18;\n\
\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u64 %rd17, s_cb;\n\
    mov.u32 %r18, %r3;\n\
L_cb_loop:\n\
    setp.ge.u32 %p5, %r18, 2048;\n\
    @%p5 bra L_cb_sync;\n\
    shr.u32 %r19, %r18, 5;\n\
    cvt.u64.u32 %rd19, %r19;\n\
    add.u64 %rd20, %rd18, %rd19;\n\
    ld.global.u8 %r20, [%rd20];\n\
    mul.wide.u32 %rd21, %r18, 4;\n\
    add.u64 %rd21, %rd17, %rd21;\n\
    st.shared.u32 [%rd21], %r20;\n\
    add.u32 %r18, %r18, %r4;\n\
    bra L_cb_loop;\n\
\n\
L_cb_sync:\n\
    bar.sync 0;\n\
\n\
    mov.u32 %r5, %ctaid.x;\n\
    shr.u32 %r6, %r3, 5;\n\
    and.b32 %r7, %r3, 31;\n\
    mad.lo.u32 %r9, %r5, %r8, %r6;\n\
    setp.ge.u32 %p1, %r9, %r1;\n\
    @%p1 bra L_done;\n\
\n\
    ld.global.u64 %rd5, [%rd0];\n\
    ld.global.u64 %rd6, [%rd0+16];\n\
    ld.global.u64 %rd7, [%rd0+24];\n\
    ld.global.u64 %rd16, [%rd0+32];\n\
    ld.param.u64 %rd2, [param_pair_meta];\n\
    ld.param.u64 %rd8, [param_q24_40_accum];\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6;\n\
    cvta.to.global.u64 %rd7, %rd7;\n\
    cvta.to.global.u64 %rd16, %rd16;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd8, %rd8;\n\
\n\
    mul.wide.u32 %rd18, %r7, 4;\n\
    add.u64 %rd17, %rd17, %rd18;\n\
\n\
    shr.u32 %r10, %r2, 8;\n\
    mul.lo.u32 %r19, %r10, 192;\n\
    mul.wide.u32 %rd9, %r9, %r19;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
\n\
    and.b32 %r13, %r7, 15;\n\
    shl.b32 %r13, %r13, 2;\n\
    cvt.u64.u32 %rd11, %r13;\n\
    shr.u32 %r14, %r7, 4;\n\
    add.u64 %rd10, %rd10, %rd11;\n\
    add.u64 %rd7, %rd7, %rd11;\n\
\n\
    mov.b32 %r12, 0;\n\
    mov.u32 %r11, %r14;\n\
L_blk_loop:\n\
    setp.ge.u32 %p2, %r11, %r10;\n\
    @%p2 bra L_reduce;\n\
    mul.wide.u32 %rd12, %r11, 192;\n\
    add.u64 %rd12, %rd10, %rd12;\n\
    mul.wide.u32 %rd13, %r11, 256;\n\
    add.u64 %rd13, %rd7, %rd13;\n\
    ld.global.u32 %r20, [%rd12];\n\
    ld.global.u32 %r21, [%rd12+64];\n\
    ld.global.u32 %r22, [%rd12+128];\n\
    ld.global.nc.u32 %r27, [%rd13];\n\
    ld.global.nc.u32 %r28, [%rd13+64];\n\
    ld.global.nc.u32 %r29, [%rd13+128];\n\
    ld.global.nc.u32 %r30, [%rd13+192];\n\
\n\
    and.b32 %r23, %r20, 63;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
    bfe.u32 %r23, %r20, 8, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r20, 16, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r20, 24, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
    dp4a.s32.s32 %r12, %r26, %r27, %r12;\n\
\n\
    bfe.u32 %r23, %r20, 6, 2;\n\
    and.b32 %r24, %r21, 15;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
    bfe.u32 %r23, %r20, 14, 2;\n\
    bfe.u32 %r24, %r21, 8, 4;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r20, 22, 2;\n\
    bfe.u32 %r24, %r21, 16, 4;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r20, 30, 2;\n\
    bfe.u32 %r24, %r21, 24, 4;\n\
    shl.b32 %r24, %r24, 2;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
    dp4a.s32.s32 %r12, %r26, %r28, %r12;\n\
\n\
    bfe.u32 %r23, %r21, 4, 4;\n\
    and.b32 %r24, %r22, 3;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
    bfe.u32 %r23, %r21, 12, 4;\n\
    bfe.u32 %r24, %r22, 8, 2;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r21, 20, 4;\n\
    bfe.u32 %r24, %r22, 16, 2;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r21, 28, 4;\n\
    bfe.u32 %r24, %r22, 24, 2;\n\
    shl.b32 %r24, %r24, 4;\n\
    or.b32 %r23, %r23, %r24;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
    dp4a.s32.s32 %r12, %r26, %r29, %r12;\n\
\n\
    bfe.u32 %r23, %r22, 2, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r26, [%rd14];\n\
    bfe.u32 %r23, %r22, 10, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 8;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r22, 18, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 16;\n\
    or.b32 %r26, %r26, %r25;\n\
    bfe.u32 %r23, %r22, 26, 6;\n\
    shl.b32 %r23, %r23, 7;\n\
    cvt.u64.u32 %rd14, %r23;\n\
    add.u64 %rd14, %rd17, %rd14;\n\
    ld.shared.u32 %r25, [%rd14];\n\
    shl.b32 %r25, %r25, 24;\n\
    or.b32 %r26, %r26, %r25;\n\
    dp4a.s32.s32 %r12, %r26, %r30, %r12;\n\
\n\
    add.u32 %r11, %r11, 2;\n\
    bra L_blk_loop;\n\
\n\
L_reduce:\n\
    shfl.sync.bfly.b32 %r15, %r12, 16, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 8, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 4, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 2, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 1, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
\n\
    setp.ne.u32 %p3, %r7, 0;\n\
    @%p3 bra L_done;\n\
\n\
    mul.wide.u32 %rd22, %r34, 8;\n\
    add.u64 %rd22, %rd2, %rd22;\n\
    ld.global.f32 %f6, [%rd22];\n\
    ld.global.u32 %r35, [%rd22+4];\n\
    setp.ge.u32 %p4, %r35, %r32;\n\
    @%p4 bra L_done;\n\
\n\
    cvt.rn.f32.s32 %f2, %r12;\n\
    ld.global.f32 %f1, [%rd16];\n\
    mul.wide.u32 %rd14, %r9, 4;\n\
    add.u64 %rd15, %rd6, %rd14;\n\
    ld.global.f32 %f3, [%rd15];\n\
    mul.rn.f32 %f4, %f2, %f3;\n\
    mul.rn.f32 %f5, %f4, %f1;\n\
    mul.rn.f32 %f5, %f5, %f6;\n\
\n\
    abs.f32 %f7, %f5;\n\
    mov.b32 %r18, %f7;\n\
    setp.lt.u32 %p6, %r18, 0x7f800000;\n\
    mov.b64 %rd23, 0;\n\
    @!%p6 bra L_atom;\n\
    mov.f32 %f8, 0fC9000000;\n\
    mov.f32 %f9, 0f49000000;\n\
    max.f32 %f5, %f5, %f8;\n\
    min.f32 %f5, %f5, %f9;\n\
    cvt.f64.f32 %fd0, %f5;\n\
    mov.f64 %fd1, 0d4270000000000000;\n\
    mul.rn.f64 %fd2, %fd0, %fd1;\n\
    cvt.rni.s64.f64 %rd23, %fd2;\n\
\n\
L_atom:\n\
    mul.wide.u32 %rd24, %r35, %r33;\n\
    cvt.u64.u32 %rd25, %r9;\n\
    add.u64 %rd24, %rd24, %rd25;\n\
    shl.b64 %rd24, %rd24, 3;\n\
    add.u64 %rd24, %rd8, %rd24;\n\
    atom.global.add.u64 %rd25, [%rd24], %rd23;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) 2D fused multi-expert `I8RowScale` `down` projection with
/// `±524,288.0` (`±2^19`) clamped `Q24.40` (`i64`) associative `atom.global.add.u64` accumulation
/// and 16B-aligned `ld.global.v4.u32` 128-bit vector loads (with unaligned `u32` fallback,
/// `0` `.local` spill, bit-exact two's-complement 64-bit signed atomic add, `0 LSB` order invariance).
pub const I8_2D_DOWN_Q24_40_ADD_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_i8_2d_down_q24_40_add(\n\
    .param .u64 param_ptr_table,\n\
    .param .u64 param_pair_meta,\n\
    .param .u64 param_q24_40_accum,\n\
    .param .u32 param_h_dim,\n\
    .param .u32 param_i_dim,\n\
    .param .u32 param_num_pairs,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_accum_stride_elems\n\
)\n\
{\n\
    .reg .pred %p<8>;\n\
    .reg .b32 %r<32>;\n\
    .reg .b64 %rd<23>;\n\
    .reg .f32 %f<10>;\n\
    .reg .f64 %fd<3>;\n\
\n\
    mov.u32 %r4, %ntid.x;\n\
    shr.u32 %r8, %r4, 5;\n\
    and.b32 %r16, %r4, 31;\n\
    setp.eq.u32 %p0, %r8, 0;\n\
    @%p0 bra L_done;\n\
    setp.ne.u32 %p0, %r16, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r1, [param_h_dim];\n\
    ld.param.u32 %r2, [param_i_dim];\n\
    ld.param.u32 %r18, [param_num_pairs];\n\
    ld.param.u32 %r19, [param_m_width];\n\
    ld.param.u32 %r20, [param_accum_stride_elems];\n\
    mov.u32 %r21, %ctaid.y;\n\
    setp.ge.u32 %p0, %r21, %r18;\n\
    @%p0 bra L_done;\n\
    and.b32 %r17, %r2, 3;\n\
    setp.ne.u32 %p0, %r17, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u32 %r5, %ctaid.x;\n\
    shr.u32 %r6, %r3, 5;\n\
    and.b32 %r7, %r3, 31;\n\
    mad.lo.u32 %r9, %r5, %r8, %r6;\n\
    setp.ge.u32 %p1, %r9, %r1;\n\
    @%p1 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_ptr_table];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    mul.wide.u32 %rd1, %r21, 32;\n\
    add.u64 %rd0, %rd0, %rd1;\n\
    ld.global.u64 %rd5, [%rd0];\n\
    ld.global.u64 %rd6, [%rd0+8];\n\
    ld.global.u64 %rd7, [%rd0+16];\n\
    ld.global.u64 %rd16, [%rd0+24];\n\
    ld.param.u64 %rd2, [param_pair_meta];\n\
    ld.param.u64 %rd8, [param_q24_40_accum];\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6;\n\
    cvta.to.global.u64 %rd7, %rd7;\n\
    cvta.to.global.u64 %rd16, %rd16;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd8, %rd8;\n\
\n\
    mul.wide.u32 %rd9, %r9, %r2;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
\n\
    mov.b32 %r12, 0;\n\
    or.b64 %rd22, %rd10, %rd7;\n\
    cvt.u32.u64 %r13, %rd22;\n\
    or.b32 %r13, %r13, %r2;\n\
    and.b32 %r13, %r13, 15;\n\
    setp.ne.u32 %p7, %r13, 0;\n\
    @%p7 bra L_scalar4_entry;\n\
\n\
    shr.u32 %r10, %r2, 4;\n\
    mov.u32 %r11, %r7;\n\
L_col_v4_loop:\n\
    setp.ge.u32 %p2, %r11, %r10;\n\
    @%p2 bra L_reduce;\n\
    mul.wide.u32 %rd11, %r11, 16;\n\
    add.u64 %rd12, %rd10, %rd11;\n\
    add.u64 %rd13, %rd7, %rd11;\n\
    ld.global.v4.u32 {%r24, %r25, %r26, %r27}, [%rd12];\n\
    ld.global.nc.v4.u32 {%r28, %r29, %r30, %r31}, [%rd13];\n\
    dp4a.s32.s32 %r12, %r24, %r28, %r12;\n\
    dp4a.s32.s32 %r12, %r25, %r29, %r12;\n\
    dp4a.s32.s32 %r12, %r26, %r30, %r12;\n\
    dp4a.s32.s32 %r12, %r27, %r31, %r12;\n\
    add.u32 %r11, %r11, 32;\n\
    bra L_col_v4_loop;\n\
\n\
L_scalar4_entry:\n\
    shr.u32 %r10, %r2, 2;\n\
    mov.u32 %r11, %r7;\n\
L_col_loop:\n\
    setp.ge.u32 %p2, %r11, %r10;\n\
    @%p2 bra L_reduce;\n\
    mul.wide.u32 %rd11, %r11, 4;\n\
    add.u64 %rd12, %rd10, %rd11;\n\
    add.u64 %rd13, %rd7, %rd11;\n\
    ld.global.u32 %r13, [%rd12];\n\
    ld.global.nc.u32 %r14, [%rd13];\n\
    dp4a.s32.s32 %r12, %r13, %r14, %r12;\n\
    add.u32 %r11, %r11, 32;\n\
    bra L_col_loop;\n\
\n\
L_reduce:\n\
    shfl.sync.bfly.b32 %r15, %r12, 16, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 8, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 4, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 2, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
    shfl.sync.bfly.b32 %r15, %r12, 1, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r15;\n\
\n\
    setp.ne.u32 %p3, %r7, 0;\n\
    @%p3 bra L_done;\n\
\n\
    mul.wide.u32 %rd17, %r21, 8;\n\
    add.u64 %rd17, %rd2, %rd17;\n\
    ld.global.f32 %f6, [%rd17];\n\
    ld.global.u32 %r22, [%rd17+4];\n\
    setp.ge.u32 %p4, %r22, %r19;\n\
    @%p4 bra L_done;\n\
\n\
    cvt.rn.f32.s32 %f2, %r12;\n\
    ld.global.f32 %f1, [%rd16];\n\
    mul.wide.u32 %rd14, %r9, 4;\n\
    add.u64 %rd15, %rd6, %rd14;\n\
    ld.global.f32 %f3, [%rd15];\n\
    mul.rn.f32 %f4, %f2, %f3;\n\
    mul.rn.f32 %f5, %f4, %f1;\n\
    mul.rn.f32 %f5, %f5, %f6;\n\
\n\
    abs.f32 %f7, %f5;\n\
    mov.b32 %r23, %f7;\n\
    setp.lt.u32 %p6, %r23, 0x7f800000;\n\
    mov.b64 %rd18, 0;\n\
    @!%p6 bra L_atom;\n\
    mov.f32 %f8, 0fC9000000;\n\
    mov.f32 %f9, 0f49000000;\n\
    max.f32 %f5, %f5, %f8;\n\
    min.f32 %f5, %f5, %f9;\n\
    cvt.f64.f32 %fd0, %f5;\n\
    mov.f64 %fd1, 0d4270000000000000;\n\
    mul.rn.f64 %fd2, %fd0, %fd1;\n\
    cvt.rni.s64.f64 %rd18, %fd2;\n\
\n\
L_atom:\n\
    mul.wide.u32 %rd19, %r22, %r20;\n\
    cvt.u64.u32 %rd20, %r9;\n\
    add.u64 %rd19, %rd19, %rd20;\n\
    shl.b64 %rd19, %rd19, 3;\n\
    add.u64 %rd19, %rd8, %rd19;\n\
    atom.global.add.u64 %rd21, [%rd19], %rd18;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) `Q24.40` -> `f32` hidden commit kernel
/// (`grid=[ceil(h_dim / 128), m_width, 1]`, `block=[128, 1, 1]`):
/// adds `f32(f64(q24_40_accum[m, r] + host_cold_q24_40[m, r]) * 2^-40)` onto `hidden[m, r]`
/// and zeroes `q24_40_accum[m, r]` in-place for the next layer.
pub const Q24_40_COMMIT_HIDDEN_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_q24_40_commit_hidden_f32(\n\
    .param .u64 param_hidden_f32,\n\
    .param .u64 param_q24_40_accum,\n\
    .param .u64 param_host_cold_q24_40,\n\
    .param .u32 param_h_dim,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_hidden_stride_elems,\n\
    .param .u32 param_accum_stride_elems,\n\
    .param .u32 param_host_mask\n\
)\n\
{\n\
    .reg .pred %p<4>;\n\
    .reg .b32 %r<12>;\n\
    .reg .b64 %rd<14>;\n\
    .reg .f32 %f<3>;\n\
    .reg .f64 %fd<3>;\n\
\n\
    ld.param.u32 %r0, [param_h_dim];\n\
    ld.param.u32 %r1, [param_m_width];\n\
    mov.u32 %r2, %ctaid.y;\n\
    setp.ge.u32 %p0, %r2, %r1;\n\
    @%p0 bra L_done;\n\
    mov.u32 %r3, %ctaid.x;\n\
    mov.u32 %r4, %ntid.x;\n\
    mov.u32 %r5, %tid.x;\n\
    mad.lo.u32 %r6, %r3, %r4, %r5;\n\
    setp.ge.u32 %p1, %r6, %r0;\n\
    @%p1 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_hidden_f32];\n\
    ld.param.u64 %rd1, [param_q24_40_accum];\n\
    ld.param.u64 %rd2, [param_host_cold_q24_40];\n\
    ld.param.u32 %r7, [param_hidden_stride_elems];\n\
    ld.param.u32 %r8, [param_accum_stride_elems];\n\
    ld.param.u32 %r9, [param_host_mask];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
\n\
    mul.wide.u32 %rd3, %r2, %r8;\n\
    cvt.u64.u32 %rd4, %r6;\n\
    add.u64 %rd3, %rd3, %rd4;\n\
    shl.b64 %rd3, %rd3, 3;\n\
    add.u64 %rd5, %rd1, %rd3;\n\
    ld.global.s64 %rd6, [%rd5];\n\
    mov.b64 %rd7, 0;\n\
    st.global.u64 [%rd5], %rd7;\n\
\n\
    shr.u32 %r10, %r9, %r2;\n\
    and.b32 %r11, %r10, 1;\n\
    setp.ne.u32 %p2, %r11, 0;\n\
    @!%p2 bra L_convert;\n\
    add.u64 %rd8, %rd2, %rd3;\n\
    ld.global.s64 %rd9, [%rd8];\n\
    add.s64 %rd6, %rd6, %rd9;\n\
\n\
L_convert:\n\
    cvt.rn.f64.s64 %fd0, %rd6;\n\
    mov.f64 %fd1, 0d3D70000000000000;\n\
    mul.rn.f64 %fd2, %fd0, %fd1;\n\
    cvt.rn.f32.f64 %f0, %fd2;\n\
\n\
    mul.wide.u32 %rd10, %r2, %r7;\n\
    add.u64 %rd10, %rd10, %rd4;\n\
    shl.b64 %rd10, %rd10, 2;\n\
    add.u64 %rd11, %rd0, %rd10;\n\
    ld.global.f32 %f1, [%rd11];\n\
    add.rn.f32 %f2, %f1, %f0;\n\
    st.global.f32 [%rd11], %f2;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) on-device `f32` vector copy kernel (`dst[i] = src[i]`),
/// used for async Dual-Slot `DeltaNet` state staging and draft factor caching (`0` host sync).
pub const COPY_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_copy_f32(\n\
    .param .u64 param_dst,\n\
    .param .u64 param_src,\n\
    .param .u32 param_len\n\
)\n\
{\n\
    .reg .pred %p<3>;\n\
    .reg .b32 %r<12>;\n\
    .reg .b64 %rd<9>;\n\
\n\
    ld.param.u32 %r0, [param_len];\n\
    ld.param.u64 %rd0, [param_dst];\n\
    ld.param.u64 %rd1, [param_src];\n\
    cvta.to.global.u64 %rd2, %rd0;\n\
    cvta.to.global.u64 %rd3, %rd1;\n\
    mov.u32 %r1, %ctaid.x;\n\
    mov.u32 %r2, %ntid.x;\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u32 %r10, %nctaid.x;\n\
    mad.lo.u32 %r4, %r1, %r2, %r3;\n\
    mul.lo.u32 %r11, %r10, %r2;\n\
\n\
    or.b64 %rd7, %rd2, %rd3;\n\
    cvt.u32.u64 %r9, %rd7;\n\
    and.b32 %r5, %r0, 3;\n\
    or.b32 %r9, %r9, %r5;\n\
    and.b32 %r9, %r9, 15;\n\
    setp.ne.u32 %p1, %r9, 0;\n\
    @%p1 bra L_sc_loop;\n\
\n\
    shr.u32 %r9, %r0, 2;\n\
L_v4_loop:\n\
    setp.ge.u32 %p0, %r4, %r9;\n\
    @%p0 bra L_done;\n\
    mul.wide.u32 %rd4, %r4, 16;\n\
    add.u64 %rd5, %rd3, %rd4;\n\
    add.u64 %rd6, %rd2, %rd4;\n\
    ld.global.v4.u32 {%r5, %r6, %r7, %r8}, [%rd5];\n\
    st.global.v4.u32 [%rd6], {%r5, %r6, %r7, %r8};\n\
    add.u32 %r4, %r4, %r11;\n\
    bra L_v4_loop;\n\
\n\
L_sc_loop:\n\
    setp.ge.u32 %p0, %r4, %r0;\n\
    @%p0 bra L_done;\n\
    mul.wide.u32 %rd4, %r4, 4;\n\
    add.u64 %rd5, %rd3, %rd4;\n\
    add.u64 %rd6, %rd2, %rd4;\n\
    ld.global.u32 %r5, [%rd5];\n\
    st.global.u32 [%rd6], %r5;\n\
    add.u32 %r4, %r4, %r11;\n\
    bra L_sc_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Table of all 66 static built-in hot-runtime PTX modules (`(module_id, ptx_bytes, entry_symbol)`).
pub const BUILTIN_HOT_PTX_MODULES: &[(&str, &[u8], &str)] = &[
    (
        BUILTIN_DP4A_GEMV_MODULE_ID,
        DP4A_GEMV_PTX,
        DP4A_GEMV_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_DP4A_GEMV_DSCALE_MODULE_ID,
        DP4A_GEMV_DSCALE_PTX,
        DP4A_GEMV_DSCALE_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VQ165_GEMV_DSCALE_MODULE_ID,
        VQ165_GEMV_DSCALE_PTX,
        VQ165_GEMV_DSCALE_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_LOGITS_ARGMAX_STATS_F32_MODULE_ID,
        LOGITS_ARGMAX_STATS_F32_PTX,
        LOGITS_ARGMAX_STATS_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID,
        QUANTIZE_ROW_I8_F32_PTX,
        QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_RMSNORM_F32_MODULE_ID,
        RMSNORM_F32_PTX,
        RMSNORM_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_ROPE_INPLACE_F32_MODULE_ID,
        ROPE_INPLACE_F32_PTX,
        ROPE_INPLACE_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_DELTANET_CONV1D_SILU_F32_MODULE_ID,
        DELTANET_CONV1D_SILU_F32_PTX,
        DELTANET_CONV1D_SILU_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_DELTANET_STEP_F32_MODULE_ID,
        GATED_DELTANET_STEP_F32_PTX,
        DELTANET_STEP_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID,
        GQA_ATTN_STEP_F32_PTX,
        GQA_ATTN_STEP_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_SWIGLU_F32_MODULE_ID,
        SWIGLU_F32_PTX,
        SWIGLU_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID,
        RESIDUAL_SCALE_ADD_F32_PTX,
        RESIDUAL_SCALE_ADD_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_RESIDUAL_SIGMOID_SCALE_ADD_F32_MODULE_ID,
        RESIDUAL_SIGMOID_SCALE_ADD_F32_PTX,
        RESIDUAL_SIGMOID_SCALE_ADD_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_GEMV_F32_MODULE_ID,
        GEMV_F32_PTX,
        GEMV_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_MOE_ROUTER_TOPK_F32_MODULE_ID,
        MOE_ROUTER_TOPK_F32_PTX,
        MOE_ROUTER_TOPK_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_DP4A_GEMM_M4_DSCALE_MODULE_ID,
        DP4A_GEMM_M4_DSCALE_PTX,
        DP4A_GEMM_M4_DSCALE_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_BATCH_QUANTIZE_ROW_I8_F32_MODULE_ID,
        BATCH_QUANTIZE_ROW_I8_F32_PTX,
        BATCH_QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VQ165_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
        VQ165_2D_GATE_UP_SWIGLU_F32_PTX,
        VQ165_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_I8_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
        I8_2D_GATE_UP_SWIGLU_F32_PTX,
        I8_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VQ165_2D_DOWN_Q24_40_ADD_MODULE_ID,
        VQ165_2D_DOWN_Q24_40_ADD_PTX,
        VQ165_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_I8_2D_DOWN_Q24_40_ADD_MODULE_ID,
        I8_2D_DOWN_Q24_40_ADD_PTX,
        I8_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_Q24_40_COMMIT_HIDDEN_F32_MODULE_ID,
        Q24_40_COMMIT_HIDDEN_F32_PTX,
        Q24_40_COMMIT_HIDDEN_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_COPY_F32_MODULE_ID,
        COPY_F32_PTX,
        COPY_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_GEGLU_F32_MODULE_ID,
        GEGLU_F32_PTX,
        GEGLU_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_DENSE_FFN_GATE_UP_ACT_F32_MODULE_ID,
        DENSE_FFN_GATE_UP_ACT_F32_PTX,
        DENSE_FFN_GATE_UP_ACT_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_HC4_PRE_MIX_F32_MODULE_ID,
        HC4_PRE_MIX_F32_PTX,
        HC4_PRE_MIX_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_HC4_POST_INJECT_F32_MODULE_ID,
        HC4_POST_INJECT_F32_PTX,
        HC4_POST_INJECT_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_QSA_INDEXER_TOPK_F32_MODULE_ID,
        QSA_INDEXER_TOPK_F32_PTX,
        QSA_INDEXER_TOPK_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_MODULE_ID,
        DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_PTX,
        DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_MTP_COMBINE_HIDDEN_EMBED_F32_MODULE_ID,
        MTP_COMBINE_HIDDEN_EMBED_F32_PTX,
        MTP_COMBINE_HIDDEN_EMBED_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_HC4_GROUPED_RMSNORM_F32_MODULE_ID,
        HC4_GROUPED_RMSNORM_F32_PTX,
        HC4_GROUPED_RMSNORM_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_HC4_REPLICATE_F32_MODULE_ID,
        HC4_REPLICATE_F32_PTX,
        HC4_REPLICATE_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_HC4_SCALE_SILU_F32_MODULE_ID,
        HC4_SCALE_SILU_F32_PTX,
        HC4_SCALE_SILU_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_HC4_GATE_REDUCE_F32_MODULE_ID,
        HC4_GATE_REDUCE_F32_PTX,
        HC4_GATE_REDUCE_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_HC4_POST_INJECT_BATCH_F32_MODULE_ID,
        HC4_POST_INJECT_BATCH_F32_PTX,
        HC4_POST_INJECT_BATCH_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_PLE_GATE_VFLAT_F32_MODULE_ID,
        PLE_GATE_VFLAT_F32_PTX,
        PLE_GATE_VFLAT_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_PLE_DILATED_CONV_ADD_F32_MODULE_ID,
        PLE_DILATED_CONV_ADD_F32_PTX,
        PLE_DILATED_CONV_ADD_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_ZERO_F32_MODULE_ID,
        ZERO_F32_PTX,
        ZERO_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_GEMM_F32_M4_MODULE_ID,
        GEMM_F32_M4_PTX,
        GEMM_F32_M4_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID,
        QUANTIZE_Q8_1_F32_PTX,
        QUANTIZE_Q8_1_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_IQ4_XS_GEMV_Q24_40_F32_MODULE_ID,
        IQ4_XS_GEMV_Q24_40_F32_PTX,
        IQ4_XS_GEMV_Q24_40_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_Q4_K_GEMV_Q24_40_F32_MODULE_ID,
        Q4_K_GEMV_Q24_40_F32_PTX,
        Q4_K_GEMV_Q24_40_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_Q4_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
        Q4_2D_GATE_UP_SWIGLU_F32_PTX,
        Q4_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_Q4_2D_DOWN_Q24_40_ADD_MODULE_ID,
        Q4_2D_DOWN_Q24_40_ADD_PTX,
        Q4_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_RMSNORM_ZERO_CENTERED_F32_MODULE_ID,
        RMSNORM_ZERO_CENTERED_F32_PTX,
        RMSNORM_ZERO_CENTERED_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_F32_TO_F16_PACK_MODULE_ID,
        F32_TO_F16_PACK_PTX,
        F32_TO_F16_PACK_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_GQA_ATTN_STEP_F16_KV_F32_MODULE_ID,
        GQA_ATTN_STEP_F16_KV_F32_PTX,
        GQA_ATTN_STEP_F16_KV_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_DELTANET_CHUNK_M4_F32_MODULE_ID,
        GATED_DELTANET_CHUNK_M4_F32_PTX,
        DELTANET_CHUNK_M4_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_DELTANET_RMSNORM_GATED_BATCH_F32_MODULE_ID,
        DELTANET_RMSNORM_GATED_BATCH_F32_PTX,
        DELTANET_RMSNORM_GATED_BATCH_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_LM_HEAD_LORA_A_BATCH_F32_MODULE_ID,
        LM_HEAD_LORA_A_BATCH_F32_PTX,
        LM_HEAD_LORA_A_BATCH_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_LM_HEAD_LORA_B_ADD_BATCH_F32_MODULE_ID,
        LM_HEAD_LORA_B_ADD_BATCH_F32_PTX,
        LM_HEAD_LORA_B_ADD_BATCH_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_DP4A_SHORTLIST_GEMM_M4_DSCALE_MODULE_ID,
        DP4A_SHORTLIST_GEMM_M4_DSCALE_PTX,
        DP4A_SHORTLIST_GEMM_M4_DSCALE_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_Q4_SHORTLIST_GEMM_Q24_40_F32_MODULE_ID,
        Q4_SHORTLIST_GEMM_Q24_40_F32_PTX,
        Q4_SHORTLIST_GEMM_Q24_40_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_RHT_TRANSFORM_F32_MODULE_ID,
        RHT_TRANSFORM_F32_PTX,
        RHT_TRANSFORM_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_RHT_KV_WRITE_PLANAR_I8_F32_MODULE_ID,
        RHT_KV_WRITE_PLANAR_I8_F32_PTX,
        RHT_KV_WRITE_PLANAR_I8_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID,
        GQA_ATTN_STEP_RHT_I8_KV_F32_PTX,
        GQA_ATTN_STEP_RHT_I8_KV_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_FUSED_RESIDUAL_RMSNORM_Q8_1_F32_MODULE_ID,
        FUSED_RESIDUAL_RMSNORM_Q8_1_F32_PTX,
        FUSED_RESIDUAL_RMSNORM_Q8_1_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_FUSED_SWIGLU_Q8_1_F32_MODULE_ID,
        FUSED_SWIGLU_Q8_1_F32_PTX,
        FUSED_SWIGLU_Q8_1_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID,
        GPU_SAMPLE_TOKEN_F32_PTX,
        GPU_SAMPLE_TOKEN_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_GELU_TANH_F32_MODULE_ID,
        VIS_GELU_TANH_F32_PTX,
        VIS_GELU_TANH_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
        VIS_GELU_ERF_F32_PTX,
        VIS_GELU_ERF_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID,
        VIS_BIAS_ADD_2D_F32_PTX,
        VIS_BIAS_ADD_2D_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID,
        VIS_QKV_SPLIT_ROPE_2D_F32_PTX,
        VIS_QKV_SPLIT_ROPE_2D_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
        VIS_MHA_BATCHED_F32_PTX,
        VIS_MHA_BATCHED_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
        VIS_DP4A_GEMM_BATCHED_DSCALE_F32_PTX,
        VIS_DP4A_GEMM_BATCHED_DSCALE_F32_ENTRY_SYMBOL,
    ),
    (
        BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID,
        VIS_F32_GEMM_BATCHED_F32_PTX,
        VIS_F32_GEMM_BATCHED_F32_ENTRY_SYMBOL,
    ),
];

/// Register all built-in hot-runtime PTX 7.0 kernels onto `cortex`.
pub fn load_builtin_hot_kernels(cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
    for &(module_id, ptx, entry) in BUILTIN_HOT_PTX_MODULES {
        cortex.load_module_image(module_id, ptx, entry)?;
    }
    let sigmoid_ptx = build_gated_deltanet_step_sigmoid_ptx();
    cortex.load_module_image(
        BUILTIN_DELTANET_STEP_SIGMOID_F32_MODULE_ID,
        &sigmoid_ptx,
        DELTANET_STEP_SIGMOID_F32_ENTRY_SYMBOL,
    )?;
    Ok(())
}
