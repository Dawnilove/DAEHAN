// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Stage 2 (`U-A1`) Composable GPU Cortex PTX 7.0 (`sm_80+`) kernels & safe Rust helpers:
//! - Dense FFN (`SwiGLU` & `GeGLU` tanh-GELU for Llama/Qwen2.5/3/Gemma/Mistral) with `64 MiB`
//!   elastic headroom awareness (`saebyeok_geglu_f32`, `saebyeok_dense_ffn_gate_up_act_f32`).
//! - Fused 4-Stream Hyper-Connections (`HC4`, `C=4, R=256, H=2048 -> 8192`) matching
//!   `qwen4_reference_math.md` (`saebyeok_hc4_pre_mix_f32`, `saebyeok_hc4_post_inject_f32`, plus final
//!   `hyper_connection_mixer` collapse `4xH -> H` before `lm_head`, `0` CPU round-trip).
//! - Qwen Sparse Attention (`QSA`) Block Indexer (`saebyeok_qsa_indexer_topk_f32`: `L <= budget`
//!   exact short-circuit, `L > budget` ReLU-summed block scoring + Top-`budget/compress` + tail).
//! - Lossless `16K` Shortlist `lm_head` Draft Kernel (`saebyeok_dp4a_lm_head_shortlist_argmax_f32`:
//!   `v4` `dp4a` GEMV + argmax strictly over indexed hot-vocab shortlist of resident `lm_head`).
//! - `1L MTP` Pre-FC Norms & Shared-Branch Linear Fusion (`saebyeok_mtp_combine_hidden_embed_f32`).
//!
//! `100%` safe Rust (`0` `unsafe`).

use crate::hot_kernels::{
    GpuFfnOp, BUILTIN_DP4A_GEMV_DSCALE_MODULE_ID, BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID,
    BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID, DEFAULT_VQ_CACHE_CHUNK_BYTES,
};
use crate::port::{CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec};

/// Default `HC4` stream count (`C = 4`, Qwen4-35B-A3B).
pub const DEFAULT_HC4_COUNT: u32 = 4;
/// Default `HC4` low-rank bottleneck dimension (`R = 256`, Qwen4-35B-A3B).
pub const DEFAULT_HC4_LOWRANK: u32 = 256;
/// Maximum `HC4` stream count supported by fused GPU kernels (`1..=8`).
pub const MAX_HC4_COUNT: u32 = 8;
/// Default `QSA` indexer query heads (`4`, Qwen4-35B-A3B).
pub const DEFAULT_QSA_INDEXER_HEADS: u32 = 4;
/// Default `QSA` indexer head dimension (`128`, Qwen4-35B-A3B).
pub const DEFAULT_QSA_INDEXER_HEAD_DIM: u32 = 128;
/// Default `QSA` block compression ratio (`4` tokens/block, Qwen4-35B-A3B).
pub const DEFAULT_QSA_COMPRESS_RATIO: u32 = 4;
/// Default `QSA` active KV token budget (`2048` tokens = `512` 4-token blocks, Qwen4-35B-A3B).
pub const DEFAULT_QSA_INDEXER_BUDGET: u32 = 2048;
/// Default hot-vocab shortlist rows for lossless `1L MTP` `lm_head` drafting (`16,384` rows).
pub const DEFAULT_LM_HEAD_SHORTLIST_ROWS: u32 = 16_384;

/// Built-in module ID for [`GEGLU_F32_PTX`].
pub const BUILTIN_GEGLU_F32_MODULE_ID: &str = "__builtin_geglu_f32";
/// Entry symbol inside [`GEGLU_F32_PTX`].
pub const GEGLU_F32_ENTRY_SYMBOL: &str = "saebyeok_geglu_f32";

/// Built-in module ID for [`DENSE_FFN_GATE_UP_ACT_F32_PTX`].
pub const BUILTIN_DENSE_FFN_GATE_UP_ACT_F32_MODULE_ID: &str = "__builtin_dense_ffn_gate_up_act_f32";
/// Entry symbol inside [`DENSE_FFN_GATE_UP_ACT_F32_PTX`].
pub const DENSE_FFN_GATE_UP_ACT_F32_ENTRY_SYMBOL: &str = "saebyeok_dense_ffn_gate_up_act_f32";

/// Built-in module ID for [`HC4_PRE_MIX_F32_PTX`].
pub const BUILTIN_HC4_PRE_MIX_F32_MODULE_ID: &str = "__builtin_hc4_pre_mix_f32";
/// Entry symbol inside [`HC4_PRE_MIX_F32_PTX`].
pub const HC4_PRE_MIX_F32_ENTRY_SYMBOL: &str = "saebyeok_hc4_pre_mix_f32";

/// Built-in module ID for [`HC4_POST_INJECT_F32_PTX`].
pub const BUILTIN_HC4_POST_INJECT_F32_MODULE_ID: &str = "__builtin_hc4_post_inject_f32";
/// Entry symbol inside [`HC4_POST_INJECT_F32_PTX`].
pub const HC4_POST_INJECT_F32_ENTRY_SYMBOL: &str = "saebyeok_hc4_post_inject_f32";

/// Built-in module ID for [`QSA_INDEXER_TOPK_F32_PTX`].
pub const BUILTIN_QSA_INDEXER_TOPK_F32_MODULE_ID: &str = "__builtin_qsa_indexer_topk_f32";
/// Entry symbol inside [`QSA_INDEXER_TOPK_F32_PTX`].
pub const QSA_INDEXER_TOPK_F32_ENTRY_SYMBOL: &str = "saebyeok_qsa_indexer_topk_f32";

/// Built-in module ID for [`DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_PTX`].
pub const BUILTIN_DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_MODULE_ID: &str =
    "__builtin_dp4a_lm_head_shortlist_argmax_f32";
/// Entry symbol inside [`DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_PTX`].
pub const DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_ENTRY_SYMBOL: &str =
    "saebyeok_dp4a_lm_head_shortlist_argmax_f32";

/// Built-in module ID for [`MTP_COMBINE_HIDDEN_EMBED_F32_PTX`].
pub const BUILTIN_MTP_COMBINE_HIDDEN_EMBED_F32_MODULE_ID: &str =
    "__builtin_mtp_combine_hidden_embed_f32";
/// Entry symbol inside [`MTP_COMBINE_HIDDEN_EMBED_F32_PTX`].
pub const MTP_COMBINE_HIDDEN_EMBED_F32_ENTRY_SYMBOL: &str = "saebyeok_mtp_combine_hidden_embed_f32";

/// Bit flag in `saebyeok_hc4_pre_mix_f32` / `saebyeok_mtp_combine_hidden_embed_f32`:
/// apply `(1.0 + weight)` zero-centered `GemmaRMSNorm` (`Qwen4` / `Gemma` law).
pub const NORM_FLAG_ZERO_CENTERED: u32 = 1 << 0;
/// Bit flag in `saebyeok_hc4_pre_mix_f32`:
/// compute `alpha = 2 * sigmoid((h_norm @ w_inject^T) / hc_count)` for decoder sublayers
/// (`0` for final `hyper_connection_mixer` collapse `4xH -> H`).
pub const HC4_FLAG_USE_COMBINE: u32 = 1 << 1;

/// Activation mode `0` for `saebyeok_dense_ffn_gate_up_act_f32`: `SwiGLU` (`silu(gate) * up`).
pub const DENSE_FFN_ACT_SWIGLU: u32 = 0;
/// Activation mode `1` for `saebyeok_dense_ffn_gate_up_act_f32`: `GeGLU` (`gelu_tanh(gate) * up`).
pub const DENSE_FFN_ACT_GEGLU: u32 = 1;

/// Exact elastic headroom chunk size (`64 MiB`) respected by universal dense GQA + FFN models.
#[inline]
#[must_use]
pub const fn dense_ffn_elastic_headroom_bytes() -> usize {
    DEFAULT_VQ_CACHE_CHUNK_BYTES
}

/// Scalar `SiLU(x) = x / (1 + exp(-x))` matching PTX clamped `ex2.approx.f32` behavior.
#[inline]
#[must_use]
pub fn silu_f32(x: f32) -> f32 {
    let clamped = (-x * core::f32::consts::LOG2_E).clamp(-126.0, 126.0);
    let sig = 1.0 / (1.0 + clamped.exp2());
    x * sig
}

/// Scalar `sigmoid(x) = 1 / (1 + exp(-x))` matching PTX clamped `ex2.approx.f32` behavior.
#[inline]
#[must_use]
pub fn sigmoid_f32(x: f32) -> f32 {
    let clamped = (-x * core::f32::consts::LOG2_E).clamp(-126.0, 126.0);
    1.0 / (1.0 + clamped.exp2())
}

/// Scalar tanh-approximation GELU (`Gemma 2/3/4` GeGLU gate):
/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) == x / (1 + exp(-2z))`.
#[inline]
#[must_use]
pub fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const GELU_CUBIC: f32 = 0.044_715;
    let z = SQRT_2_OVER_PI * (x + GELU_CUBIC * x * x * x);
    let clamped = (-2.0 * core::f32::consts::LOG2_E * z).clamp(-126.0, 126.0);
    x / (1.0 + clamped.exp2())
}

/// Null-terminated PTX 7.0 (`sm_80+`) elementwise tanh-GeGLU kernel:
/// `out[i] = gelu_tanh(gate[i]) * up[i] = (gate[i] / (1 + exp(-2 * z))) * up[i]`,
/// where `z = sqrt(2/pi) * (gate[i] + 0.044715 * gate[i]^3)` (exact `Gemma 2/3/4` GeGLU).
pub const GEGLU_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_geglu_f32(\n\
    .param .u64 param_gate,\n\
    .param .u64 param_up,\n\
    .param .u64 param_out,\n\
    .param .u32 param_len\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<6>;\n\
    .reg .b64 %rd<9>;\n\
    .reg .f32 %f<13>;\n\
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
    mov.f32 %f6, 0f3D372713;\n\
    mov.f32 %f7, 0f3F4C422A;\n\
    mov.f32 %f8, 0fC038AA3B;\n\
    mov.f32 %f9, 0fC2FC0000;\n\
    mov.f32 %f10, 0f42FC0000;\n\
\n\
    mul.rn.f32 %f3, %f1, %f1;\n\
    mul.rn.f32 %f3, %f3, %f1;\n\
    fma.rn.f32 %f3, %f6, %f3, %f1;\n\
    mul.rn.f32 %f3, %f7, %f3;\n\
    mul.rn.f32 %f3, %f3, %f8;\n\
    max.f32 %f3, %f3, %f9;\n\
    min.f32 %f3, %f3, %f10;\n\
    ex2.approx.f32 %f3, %f3;\n\
    add.rn.f32 %f3, %f5, %f3;\n\
    div.rn.f32 %f4, %f1, %f3;\n\
    mul.rn.f32 %f11, %f4, %f2;\n\
\n\
    add.u64 %rd8, %rd6, %rd7;\n\
    st.global.f32 [%rd8], %f11;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) fused Dense FFN `I8RowScale` Gate+Up+Activation kernel
/// (`1` warp per output row, `128-bit` `v4` `dp4a` fast path + `32-bit` fallback).
///
/// Computes `gate[r] = dot(W_gate[r], x_i8) * s_gate[r] * (*act_scale)`,
/// `up[r] = dot(W_up[r], x_i8) * s_up[r] * (*act_scale)`, and writes:
/// - `act_mode == 0` (`DenseSwiGlu`): `act_out[r] = silu(gate[r]) * up[r]`
/// - `act_mode == 1` (`DenseGeGlu`): `act_out[r] = gelu_tanh(gate[r]) * up[r]`
pub const DENSE_FFN_GATE_UP_ACT_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_dense_ffn_gate_up_act_f32(\n\
    .param .u64 param_gate_w,\n\
    .param .u64 param_gate_scales,\n\
    .param .u64 param_up_w,\n\
    .param .u64 param_up_scales,\n\
    .param .u64 param_x_i8,\n\
    .param .u64 param_act_scale_ptr,\n\
    .param .u64 param_act_out,\n\
    .param .u32 param_i_dim,\n\
    .param .u32 param_h_dim,\n\
    .param .u32 param_act_mode\n\
)\n\
{\n\
    .reg .pred %p<7>;\n\
    .reg .b32 %r<36>;\n\
    .reg .b64 %rd<22>;\n\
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
    ld.param.u32 %r19, [param_act_mode];\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    and.b32 %r17, %r2, 3;\n\
    setp.ne.u32 %p0, %r17, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r19, 1;\n\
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
    ld.param.u64 %rd1, [param_gate_w];\n\
    ld.param.u64 %rd2, [param_gate_scales];\n\
    ld.param.u64 %rd3, [param_up_w];\n\
    ld.param.u64 %rd4, [param_up_scales];\n\
    ld.param.u64 %rd5, [param_x_i8];\n\
    ld.param.u64 %rd6, [param_act_scale_ptr];\n\
    ld.param.u64 %rd7, [param_act_out];\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6;\n\
    cvta.to.global.u64 %rd7, %rd7;\n\
\n\
    mul.wide.u32 %rd8, %r9, %r2;\n\
    add.u64 %rd9, %rd1, %rd8;\n\
    add.u64 %rd10, %rd3, %rd8;\n\
\n\
    or.b64 %rd11, %rd9, %rd10;\n\
    or.b64 %rd11, %rd11, %rd5;\n\
    cvt.u32.u64 %r18, %rd11;\n\
    or.b32 %r18, %r18, %r2;\n\
    and.b32 %r18, %r18, 15;\n\
    setp.ne.u32 %p5, %r18, 0;\n\
    @%p5 bra L_scalar4_entry;\n\
\n\
    shr.u32 %r10, %r2, 4;\n\
    mov.u32 %r11, %r7;\n\
    mov.b32 %r12, 0;\n\
    mov.b32 %r13, 0;\n\
\n\
L_v4_loop:\n\
    setp.ge.u32 %p2, %r11, %r10;\n\
    @%p2 bra L_reduce;\n\
    mul.wide.u32 %rd12, %r11, 16;\n\
    add.u64 %rd13, %rd9, %rd12;\n\
    add.u64 %rd14, %rd10, %rd12;\n\
    add.u64 %rd15, %rd5, %rd12;\n\
    ld.global.v4.u32 {%r20, %r21, %r22, %r23}, [%rd13];\n\
    ld.global.v4.u32 {%r24, %r25, %r26, %r27}, [%rd14];\n\
    ld.global.nc.v4.u32 {%r28, %r29, %r30, %r31}, [%rd15];\n\
    dp4a.s32.s32 %r12, %r20, %r28, %r12;\n\
    dp4a.s32.s32 %r12, %r21, %r29, %r12;\n\
    dp4a.s32.s32 %r12, %r22, %r30, %r12;\n\
    dp4a.s32.s32 %r12, %r23, %r31, %r12;\n\
    dp4a.s32.s32 %r13, %r24, %r28, %r13;\n\
    dp4a.s32.s32 %r13, %r25, %r29, %r13;\n\
    dp4a.s32.s32 %r13, %r26, %r30, %r13;\n\
    dp4a.s32.s32 %r13, %r27, %r31, %r13;\n\
    add.u32 %r11, %r11, 32;\n\
    bra L_v4_loop;\n\
\n\
L_scalar4_entry:\n\
    shr.u32 %r10, %r2, 2;\n\
    mov.u32 %r11, %r7;\n\
    mov.b32 %r12, 0;\n\
    mov.b32 %r13, 0;\n\
\n\
L_s4_loop:\n\
    setp.ge.u32 %p2, %r11, %r10;\n\
    @%p2 bra L_reduce;\n\
    mul.wide.u32 %rd12, %r11, 4;\n\
    add.u64 %rd13, %rd9, %rd12;\n\
    add.u64 %rd14, %rd10, %rd12;\n\
    add.u64 %rd15, %rd5, %rd12;\n\
    ld.global.u32 %r20, [%rd13];\n\
    ld.global.u32 %r21, [%rd14];\n\
    ld.global.u32 %r22, [%rd15];\n\
    dp4a.s32.s32 %r12, %r20, %r22, %r12;\n\
    dp4a.s32.s32 %r13, %r21, %r22, %r13;\n\
    add.u32 %r11, %r11, 32;\n\
    bra L_s4_loop;\n\
\n\
L_reduce:\n\
    shfl.sync.bfly.b32 %r14, %r12, 16, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r14;\n\
    shfl.sync.bfly.b32 %r15, %r13, 16, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r15;\n\
\n\
    shfl.sync.bfly.b32 %r14, %r12, 8, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r14;\n\
    shfl.sync.bfly.b32 %r15, %r13, 8, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r15;\n\
\n\
    shfl.sync.bfly.b32 %r14, %r12, 4, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r14;\n\
    shfl.sync.bfly.b32 %r15, %r13, 4, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r15;\n\
\n\
    shfl.sync.bfly.b32 %r14, %r12, 2, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r14;\n\
    shfl.sync.bfly.b32 %r15, %r13, 2, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r15;\n\
\n\
    shfl.sync.bfly.b32 %r14, %r12, 1, 31, 0xffffffff;\n\
    add.s32 %r12, %r12, %r14;\n\
    shfl.sync.bfly.b32 %r15, %r13, 1, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r15;\n\
\n\
    setp.ne.u32 %p3, %r7, 0;\n\
    @%p3 bra L_done;\n\
\n\
    cvt.rn.f32.s32 %f1, %r12;\n\
    cvt.rn.f32.s32 %f2, %r13;\n\
    ld.global.f32 %f3, [%rd6];\n\
    mul.wide.u32 %rd16, %r9, 4;\n\
    add.u64 %rd17, %rd2, %rd16;\n\
    ld.global.f32 %f4, [%rd17];\n\
    add.u64 %rd18, %rd4, %rd16;\n\
    ld.global.f32 %f5, [%rd18];\n\
    mul.rn.f32 %f4, %f4, %f3;\n\
    mul.rn.f32 %f5, %f5, %f3;\n\
    mul.rn.f32 %f1, %f1, %f4;\n\
    mul.rn.f32 %f2, %f2, %f5;\n\
\n\
    mov.f32 %f6, 0f3F800000;\n\
    mov.f32 %f11, 0fC2FC0000;\n\
    mov.f32 %f12, 0f42FC0000;\n\
    setp.eq.u32 %p6, %r19, 1;\n\
    @%p6 bra L_geglu;\n\
\n\
    mov.f32 %f7, 0f3FB8AA3B;\n\
    neg.f32 %f8, %f1;\n\
    mul.rn.f32 %f8, %f8, %f7;\n\
    max.f32 %f8, %f8, %f11;\n\
    min.f32 %f8, %f8, %f12;\n\
    ex2.approx.f32 %f8, %f8;\n\
    add.rn.f32 %f8, %f6, %f8;\n\
    div.rn.f32 %f9, %f1, %f8;\n\
    bra L_store;\n\
\n\
L_geglu:\n\
    mov.f32 %f7, 0f3D372713;\n\
    mov.f32 %f13, 0f3F4C422A;\n\
    mov.f32 %f14, 0fC038AA3B;\n\
    mul.rn.f32 %f8, %f1, %f1;\n\
    mul.rn.f32 %f8, %f8, %f1;\n\
    fma.rn.f32 %f8, %f7, %f8, %f1;\n\
    mul.rn.f32 %f8, %f13, %f8;\n\
    mul.rn.f32 %f8, %f8, %f14;\n\
    max.f32 %f8, %f8, %f11;\n\
    min.f32 %f8, %f8, %f12;\n\
    ex2.approx.f32 %f8, %f8;\n\
    add.rn.f32 %f8, %f6, %f8;\n\
    div.rn.f32 %f9, %f1, %f8;\n\
\n\
L_store:\n\
    mul.rn.f32 %f10, %f9, %f2;\n\
    add.u64 %rd19, %rd7, %rd16;\n\
    st.global.f32 [%rd19], %f10;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) fused 4-stream Hyper-Connection (`HC4`) Pre-Mix kernel
/// (`grid=[1,1,1]`, `block=[256,1,1]`, uniform `bar.sync 0`, `0` CPU round-trip).
///
/// Exact `qwen4_reference_math.md` Section 1.2 equations:
/// 1. Grouped RMSNorm (`group_size = hidden_dim`) over each stream `c in 0..hc_count` with
///    `(1 + w)` when `flags & 1 != 0` or `w` when `flags & 1 == 0`.
/// 2. `u[r] = SiLU((W_down[r] . H_norm) / hc_count)` for `r in 0..lowrank`.
/// 3. `G[c, i] = sigmoid(W_up[c * H + i] . u)` and
///    `x_mixed[i] = (1 / hc_count) * sum_c (G[c, i] * H_norm[c, i])`.
/// 4. When `flags & 2 != 0` (`use_combine = true`):
///    `alpha[c] = 2 * sigmoid((W_inject[c] . H_norm) / hc_count)`.
///    When `flags & 2 == 0` (`use_combine = false`, final `hyper_connection_mixer`):
///    collapses `4xH -> H` before `lm_head` without reading `w_inject` or writing `alpha_out`.
pub const HC4_PRE_MIX_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_hc4_pre_mix_f32(\n\
    .param .u64 param_h_in,\n\
    .param .u64 param_hc_norm_w,\n\
    .param .u64 param_w_down,\n\
    .param .u64 param_w_up,\n\
    .param .u64 param_w_inject,\n\
    .param .u64 param_scratch,\n\
    .param .u64 param_x_mixed_out,\n\
    .param .u64 param_alpha_out,\n\
    .param .u32 param_hc_count,\n\
    .param .u32 param_hidden_dim,\n\
    .param .u32 param_lowrank,\n\
    .param .f32 param_eps,\n\
    .param .u32 param_flags\n\
)\n\
{\n\
    .shared .align 4 .b8 s_red[32];\n\
    .reg .pred %p<6>;\n\
    .reg .b32 %r<20>;\n\
    .reg .b64 %rd<22>;\n\
    .reg .f32 %f<18>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 256;\n\
    @%p0 bra L_done;\n\
    mov.u32 %r0, %ctaid.x;\n\
    setp.ne.u32 %p0, %r0, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r1, [param_hc_count];\n\
    ld.param.u32 %r2, [param_hidden_dim];\n\
    ld.param.u32 %r3, [param_lowrank];\n\
    ld.param.f32 %f1, [param_eps];\n\
    ld.param.u32 %r4, [param_flags];\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r1, 8;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_h_in];\n\
    ld.param.u64 %rd1, [param_hc_norm_w];\n\
    ld.param.u64 %rd2, [param_w_down];\n\
    ld.param.u64 %rd3, [param_w_up];\n\
    ld.param.u64 %rd4, [param_w_inject];\n\
    ld.param.u64 %rd5, [param_scratch];\n\
    ld.param.u64 %rd6, [param_x_mixed_out];\n\
    ld.param.u64 %rd7, [param_alpha_out];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6;\n\
    cvta.to.global.u64 %rd7, %rd7;\n\
    mov.u64 %rd8, s_red;\n\
\n\
    mov.u32 %r5, %tid.x;\n\
    shr.u32 %r6, %r5, 5;\n\
    and.b32 %r7, %r5, 31;\n\
    mul.lo.u32 %r8, %r1, %r2;\n\
    mul.wide.u32 %rd9, %r8, 4;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
\n\
    and.b32 %r9, %r4, 1;\n\
    setp.ne.u32 %p4, %r9, 0;\n\
    mov.f32 %f10, 0f3F800000;\n\
    cvt.rn.f32.u32 %f11, %r1;\n\
    div.rn.f32 %f12, %f10, %f11;\n\
    mov.f32 %f13, 0f3FB8AA3B;\n\
    mov.f32 %f14, 0fC2FC0000;\n\
    mov.f32 %f15, 0f42FC0000;\n\
    mov.f32 %f16, 0f40000000;\n\
\n\
    mov.u32 %r10, 0;\n\
L_norm_c_loop:\n\
    setp.ge.u32 %p0, %r10, %r1;\n\
    @%p0 bra L_phase2;\n\
\n\
    mul.lo.u32 %r11, %r10, %r2;\n\
    mov.u32 %r12, %r5;\n\
    mov.f32 %f2, 0f00000000;\n\
L_norm_sum:\n\
    setp.ge.u32 %p1, %r12, %r2;\n\
    @%p1 bra L_norm_wred;\n\
    add.u32 %r13, %r11, %r12;\n\
    mul.wide.u32 %rd11, %r13, 4;\n\
    add.u64 %rd12, %rd0, %rd11;\n\
    ld.global.f32 %f3, [%rd12];\n\
    fma.rn.f32 %f2, %f3, %f3, %f2;\n\
    add.u32 %r12, %r12, 256;\n\
    bra L_norm_sum;\n\
\n\
L_norm_wred:\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    setp.eq.u32 %p2, %r7, 0;\n\
    @!%p2 bra L_norm_sync1;\n\
    mul.wide.u32 %rd11, %r6, 4;\n\
    add.u64 %rd12, %rd8, %rd11;\n\
    st.shared.f32 [%rd12], %f2;\n\
L_norm_sync1:\n\
    bar.sync 0;\n\
\n\
    setp.eq.u32 %p2, %r5, 0;\n\
    @!%p2 bra L_norm_sync2;\n\
    mov.f32 %f2, 0f00000000;\n\
    mov.u32 %r12, 0;\n\
L_norm_bred:\n\
    setp.ge.u32 %p1, %r12, 8;\n\
    @%p1 bra L_norm_inv;\n\
    mul.wide.u32 %rd11, %r12, 4;\n\
    add.u64 %rd12, %rd8, %rd11;\n\
    ld.shared.f32 %f4, [%rd12];\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    add.u32 %r12, %r12, 1;\n\
    bra L_norm_bred;\n\
L_norm_inv:\n\
    cvt.rn.f32.u32 %f5, %r2;\n\
    div.rn.f32 %f5, %f2, %f5;\n\
    add.rn.f32 %f5, %f5, %f1;\n\
    sqrt.rn.f32 %f5, %f5;\n\
    div.rn.f32 %f5, %f10, %f5;\n\
    st.shared.f32 [%rd8], %f5;\n\
L_norm_sync2:\n\
    bar.sync 0;\n\
\n\
    ld.shared.f32 %f6, [%rd8];\n\
    mov.u32 %r12, %r5;\n\
L_norm_write:\n\
    setp.ge.u32 %p1, %r12, %r2;\n\
    @%p1 bra L_norm_c_next;\n\
    add.u32 %r13, %r11, %r12;\n\
    mul.wide.u32 %rd11, %r13, 4;\n\
    add.u64 %rd12, %rd0, %rd11;\n\
    ld.global.f32 %f3, [%rd12];\n\
    add.u64 %rd13, %rd1, %rd11;\n\
    ld.global.f32 %f4, [%rd13];\n\
    add.rn.f32 %f5, %f4, %f10;\n\
    selp.f32 %f4, %f5, %f4, %p4;\n\
    mul.rn.f32 %f3, %f3, %f6;\n\
    mul.rn.f32 %f3, %f3, %f4;\n\
    add.u64 %rd14, %rd5, %rd11;\n\
    st.global.f32 [%rd14], %f3;\n\
    add.u32 %r12, %r12, 256;\n\
    bra L_norm_write;\n\
\n\
L_norm_c_next:\n\
    bar.sync 0;\n\
    add.u32 %r10, %r10, 1;\n\
    bra L_norm_c_loop;\n\
\n\
L_phase2:\n\
    mov.u32 %r10, %r6;\n\
L_down_row:\n\
    setp.ge.u32 %p0, %r10, %r3;\n\
    @%p0 bra L_phase2_sync;\n\
    mul.wide.u32 %rd11, %r10, %r8;\n\
    shl.b64 %rd11, %rd11, 2;\n\
    add.u64 %rd12, %rd2, %rd11;\n\
    mov.u32 %r12, %r7;\n\
    mov.f32 %f2, 0f00000000;\n\
L_down_col:\n\
    setp.ge.u32 %p1, %r12, %r8;\n\
    @%p1 bra L_down_wred;\n\
    mul.wide.u32 %rd13, %r12, 4;\n\
    add.u64 %rd14, %rd12, %rd13;\n\
    ld.global.f32 %f3, [%rd14];\n\
    add.u64 %rd15, %rd5, %rd13;\n\
    ld.global.f32 %f4, [%rd15];\n\
    fma.rn.f32 %f2, %f3, %f4, %f2;\n\
    add.u32 %r12, %r12, 32;\n\
    bra L_down_col;\n\
\n\
L_down_wred:\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    setp.eq.u32 %p2, %r7, 0;\n\
    @!%p2 bra L_down_next;\n\
    mul.rn.f32 %f2, %f2, %f12;\n\
    neg.f32 %f5, %f2;\n\
    mul.rn.f32 %f5, %f5, %f13;\n\
    max.f32 %f5, %f5, %f14;\n\
    min.f32 %f5, %f5, %f15;\n\
    ex2.approx.f32 %f5, %f5;\n\
    add.rn.f32 %f5, %f10, %f5;\n\
    div.rn.f32 %f6, %f2, %f5;\n\
    mul.wide.u32 %rd13, %r10, 4;\n\
    add.u64 %rd14, %rd10, %rd13;\n\
    st.global.f32 [%rd14], %f6;\n\
L_down_next:\n\
    add.u32 %r10, %r10, 8;\n\
    bra L_down_row;\n\
\n\
L_phase2_sync:\n\
    bar.sync 0;\n\
\n\
    mov.u32 %r10, %r6;\n\
L_up_i_loop:\n\
    setp.ge.u32 %p0, %r10, %r2;\n\
    @%p0 bra L_phase4;\n\
    mov.f32 %f7, 0f00000000;\n\
    mov.u32 %r11, 0;\n\
L_up_c_loop:\n\
    setp.ge.u32 %p1, %r11, %r1;\n\
    @%p1 bra L_up_store;\n\
    mad.lo.u32 %r16, %r11, %r2, %r10;\n\
    mul.wide.u32 %rd11, %r16, %r3;\n\
    shl.b64 %rd11, %rd11, 2;\n\
    add.u64 %rd12, %rd3, %rd11;\n\
    mov.u32 %r12, %r7;\n\
    mov.f32 %f2, 0f00000000;\n\
L_up_r_loop:\n\
    setp.ge.u32 %p2, %r12, %r3;\n\
    @%p2 bra L_up_wred;\n\
    mul.wide.u32 %rd13, %r12, 4;\n\
    add.u64 %rd14, %rd12, %rd13;\n\
    ld.global.f32 %f3, [%rd14];\n\
    add.u64 %rd15, %rd10, %rd13;\n\
    ld.global.f32 %f4, [%rd15];\n\
    fma.rn.f32 %f2, %f3, %f4, %f2;\n\
    add.u32 %r12, %r12, 32;\n\
    bra L_up_r_loop;\n\
\n\
L_up_wred:\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    setp.eq.u32 %p2, %r7, 0;\n\
    @!%p2 bra L_up_c_next;\n\
    neg.f32 %f5, %f2;\n\
    mul.rn.f32 %f5, %f5, %f13;\n\
    max.f32 %f5, %f5, %f14;\n\
    min.f32 %f5, %f5, %f15;\n\
    ex2.approx.f32 %f5, %f5;\n\
    add.rn.f32 %f5, %f10, %f5;\n\
    div.rn.f32 %f6, %f10, %f5;\n\
    mul.wide.u32 %rd13, %r16, 4;\n\
    add.u64 %rd14, %rd5, %rd13;\n\
    ld.global.f32 %f8, [%rd14];\n\
    fma.rn.f32 %f7, %f6, %f8, %f7;\n\
L_up_c_next:\n\
    add.u32 %r11, %r11, 1;\n\
    bra L_up_c_loop;\n\
\n\
L_up_store:\n\
    setp.eq.u32 %p2, %r7, 0;\n\
    @!%p2 bra L_up_i_next;\n\
    mul.rn.f32 %f7, %f7, %f12;\n\
    mul.wide.u32 %rd13, %r10, 4;\n\
    add.u64 %rd14, %rd6, %rd13;\n\
    st.global.f32 [%rd14], %f7;\n\
L_up_i_next:\n\
    add.u32 %r10, %r10, 8;\n\
    bra L_up_i_loop;\n\
\n\
L_phase4:\n\
    and.b32 %r17, %r4, 2;\n\
    setp.eq.u32 %p5, %r17, 0;\n\
    @%p5 bra L_done;\n\
\n\
    mov.u32 %r10, %r6;\n\
L_inj_c_loop:\n\
    setp.ge.u32 %p0, %r10, %r1;\n\
    @%p0 bra L_done;\n\
    mul.wide.u32 %rd11, %r10, %r8;\n\
    shl.b64 %rd11, %rd11, 2;\n\
    add.u64 %rd12, %rd4, %rd11;\n\
    mov.u32 %r12, %r7;\n\
    mov.f32 %f2, 0f00000000;\n\
L_inj_col:\n\
    setp.ge.u32 %p1, %r12, %r8;\n\
    @%p1 bra L_inj_wred;\n\
    mul.wide.u32 %rd13, %r12, 4;\n\
    add.u64 %rd14, %rd12, %rd13;\n\
    ld.global.f32 %f3, [%rd14];\n\
    add.u64 %rd15, %rd5, %rd13;\n\
    ld.global.f32 %f4, [%rd15];\n\
    fma.rn.f32 %f2, %f3, %f4, %f2;\n\
    add.u32 %r12, %r12, 32;\n\
    bra L_inj_col;\n\
\n\
L_inj_wred:\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r14, %f2;\n\
    shfl.sync.bfly.b32 %r15, %r14, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r15;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    setp.eq.u32 %p2, %r7, 0;\n\
    @!%p2 bra L_inj_next;\n\
    mul.rn.f32 %f2, %f2, %f12;\n\
    neg.f32 %f5, %f2;\n\
    mul.rn.f32 %f5, %f5, %f13;\n\
    max.f32 %f5, %f5, %f14;\n\
    min.f32 %f5, %f5, %f15;\n\
    ex2.approx.f32 %f5, %f5;\n\
    add.rn.f32 %f5, %f10, %f5;\n\
    div.rn.f32 %f6, %f16, %f5;\n\
    mul.wide.u32 %rd13, %r10, 4;\n\
    add.u64 %rd14, %rd7, %rd13;\n\
    st.global.f32 [%rd14], %f6;\n\
L_inj_next:\n\
    add.u32 %r10, %r10, 8;\n\
    bra L_inj_c_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) fused `HC4` Post-Sublayer Residual Stream Injection kernel:
/// `h_out[c * H + i] = h_in[c * H + i] + alpha[c] * y_sub[i]` (safe in-place when `h_out == h_in`,
/// `0` CPU round-trip).
pub const HC4_POST_INJECT_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_hc4_post_inject_f32(\n\
    .param .u64 param_h_in,\n\
    .param .u64 param_y_sub,\n\
    .param .u64 param_alpha,\n\
    .param .u64 param_h_out,\n\
    .param .u32 param_hc_count,\n\
    .param .u32 param_hidden_dim\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<10>;\n\
    .reg .b64 %rd<11>;\n\
    .reg .f32 %f<5>;\n\
\n\
    ld.param.u32 %r1, [param_hc_count];\n\
    ld.param.u32 %r2, [param_hidden_dim];\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r1, 8;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mul.lo.u32 %r3, %r1, %r2;\n\
    mov.u32 %r4, %ctaid.x;\n\
    mov.u32 %r5, %ntid.x;\n\
    mov.u32 %r6, %tid.x;\n\
    mad.lo.u32 %r7, %r4, %r5, %r6;\n\
    setp.ge.u32 %p0, %r7, %r3;\n\
    @%p0 bra L_done;\n\
\n\
    div.u32 %r8, %r7, %r2;\n\
    rem.u32 %r9, %r7, %r2;\n\
\n\
    ld.param.u64 %rd1, [param_h_in];\n\
    ld.param.u64 %rd2, [param_y_sub];\n\
    ld.param.u64 %rd3, [param_alpha];\n\
    ld.param.u64 %rd4, [param_h_out];\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
\n\
    mul.wide.u32 %rd5, %r7, 4;\n\
    add.u64 %rd6, %rd1, %rd5;\n\
    ld.global.f32 %f1, [%rd6];\n\
    mul.wide.u32 %rd7, %r9, 4;\n\
    add.u64 %rd8, %rd2, %rd7;\n\
    ld.global.f32 %f2, [%rd8];\n\
    mul.wide.u32 %rd9, %r8, 4;\n\
    add.u64 %rd10, %rd3, %rd9;\n\
    ld.global.f32 %f3, [%rd10];\n\
    fma.rn.f32 %f4, %f3, %f2, %f1;\n\
    add.u64 %rd6, %rd4, %rd5;\n\
    st.global.f32 [%rd6], %f4;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) `QSA` (Qwen Sparse Attention) Block Indexer Top-K kernel
/// (`grid=[1,1,1]`, `block=[256,1,1]`, uniform `bar.sync 0`).
///
/// Exact `qwen4_reference_math.md` Section 3.2 behavior (`n_heads=4, kv=1, hd=128, compress=4, budget=2048`):
/// - When `seq_len <= budget`: short-circuits to exact full causal indices `0..seq_len`
///   (`0` scoring overhead, `0` `k_blocks`/`scores_scratch` traffic, `0` approximation).
/// - When `seq_len > budget`: computes `S(q, b) = (1 / sqrt(head_dim)) * sum_{h} ReLU(dot(Q_h, K_b))`
///   over all `num_blocks = seq_len / compress` complete compressed blocks, selects the Top-`budget / compress`
///   blocks with deterministic lowest-block-index tie-breaking, expands each block `b` into
///   `{b*compress .. (b+1)*compress - 1}`, and appends the `seq_len % compress` unfinished tail tokens.
pub const QSA_INDEXER_TOPK_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_qsa_indexer_topk_f32(\n\
    .param .u64 param_q_idx,\n\
    .param .u64 param_k_blocks,\n\
    .param .u64 param_scores_scratch,\n\
    .param .u64 param_out_indices,\n\
    .param .u64 param_out_count,\n\
    .param .u32 param_seq_len,\n\
    .param .u32 param_n_heads,\n\
    .param .u32 param_head_dim,\n\
    .param .u32 param_compress,\n\
    .param .u32 param_budget\n\
)\n\
{\n\
    .shared .align 4 .b8 s_red[64];\n\
    .reg .pred %p<10>;\n\
    .reg .b32 %r<26>;\n\
    .reg .b64 %rd<16>;\n\
    .reg .f32 %f<12>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 256;\n\
    @%p0 bra L_done;\n\
    mov.u32 %r0, %ctaid.x;\n\
    setp.ne.u32 %p0, %r0, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r1, [param_seq_len];\n\
    ld.param.u32 %r2, [param_n_heads];\n\
    ld.param.u32 %r3, [param_head_dim];\n\
    ld.param.u32 %r4, [param_compress];\n\
    ld.param.u32 %r5, [param_budget];\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r4, 0;\n\
    @%p0 bra L_done;\n\
    setp.lt.u32 %p0, %r5, %r4;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_q_idx];\n\
    ld.param.u64 %rd1, [param_k_blocks];\n\
    ld.param.u64 %rd2, [param_scores_scratch];\n\
    ld.param.u64 %rd3, [param_out_indices];\n\
    ld.param.u64 %rd4, [param_out_count];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
    mov.u64 %rd5, s_red;\n\
\n\
    mov.u32 %r6, %tid.x;\n\
    shr.u32 %r7, %r6, 5;\n\
    and.b32 %r8, %r6, 31;\n\
\n\
    setp.le.u32 %p0, %r1, %r5;\n\
    @!%p0 bra L_sparse_entry;\n\
\n\
    mov.u32 %r9, %r6;\n\
L_exact_loop:\n\
    setp.ge.u32 %p1, %r9, %r1;\n\
    @%p1 bra L_exact_count;\n\
    mul.wide.u32 %rd6, %r9, 4;\n\
    add.u64 %rd7, %rd3, %rd6;\n\
    st.global.u32 [%rd7], %r9;\n\
    add.u32 %r9, %r9, 256;\n\
    bra L_exact_loop;\n\
\n\
L_exact_count:\n\
    setp.eq.u32 %p1, %r6, 0;\n\
    @!%p1 bra L_done;\n\
    st.global.u32 [%rd4], %r1;\n\
    bra L_done;\n\
\n\
L_sparse_entry:\n\
    div.u32 %r9, %r1, %r4;\n\
    div.u32 %r10, %r5, %r4;\n\
    min.u32 %r10, %r10, %r9;\n\
    mul.lo.u32 %r11, %r9, %r4;\n\
    sub.u32 %r12, %r1, %r11;\n\
\n\
    cvt.rn.f32.u32 %f8, %r3;\n\
    sqrt.rn.f32 %f8, %f8;\n\
    mov.f32 %f9, 0f3F800000;\n\
    div.rn.f32 %f8, %f9, %f8;\n\
    mov.f32 %f10, 0f00000000;\n\
    mov.f32 %f11, 0fBF800000;\n\
\n\
    mov.u32 %r13, %r7;\n\
L_score_b_loop:\n\
    setp.ge.u32 %p0, %r13, %r9;\n\
    @%p0 bra L_score_sync;\n\
    mul.wide.u32 %rd6, %r13, %r3;\n\
    shl.b64 %rd6, %rd6, 2;\n\
    add.u64 %rd7, %rd1, %rd6;\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.u32 %r14, 0;\n\
L_score_h_loop:\n\
    setp.ge.u32 %p1, %r14, %r2;\n\
    @%p1 bra L_score_store;\n\
    mul.wide.u32 %rd8, %r14, %r3;\n\
    shl.b64 %rd8, %rd8, 2;\n\
    add.u64 %rd9, %rd0, %rd8;\n\
    mov.u32 %r15, %r8;\n\
    mov.f32 %f1, 0f00000000;\n\
L_score_d_loop:\n\
    setp.ge.u32 %p2, %r15, %r3;\n\
    @%p2 bra L_score_wred;\n\
    mul.wide.u32 %rd10, %r15, 4;\n\
    add.u64 %rd11, %rd9, %rd10;\n\
    ld.global.f32 %f2, [%rd11];\n\
    add.u64 %rd12, %rd7, %rd10;\n\
    ld.global.f32 %f3, [%rd12];\n\
    fma.rn.f32 %f1, %f2, %f3, %f1;\n\
    add.u32 %r15, %r15, 32;\n\
    bra L_score_d_loop;\n\
\n\
L_score_wred:\n\
    mov.b32 %r16, %f1;\n\
    shfl.sync.bfly.b32 %r17, %r16, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r17;\n\
    add.rn.f32 %f1, %f1, %f4;\n\
    mov.b32 %r16, %f1;\n\
    shfl.sync.bfly.b32 %r17, %r16, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r17;\n\
    add.rn.f32 %f1, %f1, %f4;\n\
    mov.b32 %r16, %f1;\n\
    shfl.sync.bfly.b32 %r17, %r16, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r17;\n\
    add.rn.f32 %f1, %f1, %f4;\n\
    mov.b32 %r16, %f1;\n\
    shfl.sync.bfly.b32 %r17, %r16, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r17;\n\
    add.rn.f32 %f1, %f1, %f4;\n\
    mov.b32 %r16, %f1;\n\
    shfl.sync.bfly.b32 %r17, %r16, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r17;\n\
    add.rn.f32 %f1, %f1, %f4;\n\
\n\
    max.f32 %f1, %f1, %f10;\n\
    add.rn.f32 %f0, %f0, %f1;\n\
    add.u32 %r14, %r14, 1;\n\
    bra L_score_h_loop;\n\
\n\
L_score_store:\n\
    setp.eq.u32 %p2, %r8, 0;\n\
    @!%p2 bra L_score_b_next;\n\
    mul.rn.f32 %f0, %f0, %f8;\n\
    abs.f32 %f5, %f0;\n\
    mov.b32 %r18, %f5;\n\
    setp.lt.u32 %p3, %r18, 0x7f800000;\n\
    selp.f32 %f0, %f0, %f11, %p3;\n\
    mul.wide.u32 %rd10, %r13, 4;\n\
    add.u64 %rd11, %rd2, %rd10;\n\
    st.global.f32 [%rd11], %f0;\n\
L_score_b_next:\n\
    add.u32 %r13, %r13, 8;\n\
    bra L_score_b_loop;\n\
\n\
L_score_sync:\n\
    bar.sync 0;\n\
\n\
    mov.u32 %r13, 0;\n\
L_topk_loop:\n\
    setp.ge.u32 %p0, %r13, %r10;\n\
    @%p0 bra L_tail_append;\n\
\n\
    mov.f32 %f0, 0fC0000000;\n\
    mov.b32 %r14, 0xffffffff;\n\
    mov.u32 %r15, %r6;\n\
L_scan_loop:\n\
    setp.ge.u32 %p1, %r15, %r9;\n\
    @%p1 bra L_scan_wred;\n\
    mul.wide.u32 %rd6, %r15, 4;\n\
    add.u64 %rd7, %rd2, %rd6;\n\
    ld.global.f32 %f1, [%rd7];\n\
    mov.f32 %f6, 0fC0000000;\n\
    setp.le.f32 %p2, %f1, %f6;\n\
    @%p2 bra L_scan_next;\n\
    setp.gt.f32 %p5, %f1, %f0;\n\
    setp.eq.f32 %p6, %f1, %f0;\n\
    setp.lt.u32 %p7, %r15, %r14;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f1, %f0, %p9;\n\
    selp.b32 %r14, %r15, %r14, %p9;\n\
L_scan_next:\n\
    add.u32 %r15, %r15, 256;\n\
    bra L_scan_loop;\n\
\n\
L_scan_wred:\n\
    mov.b32 %r16, %f0;\n\
    shfl.sync.bfly.b32 %r17, %r16, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r17;\n\
    shfl.sync.bfly.b32 %r18, %r14, 16, 31, 0xffffffff;\n\
    setp.gt.f32 %p5, %f4, %f0;\n\
    setp.eq.f32 %p6, %f4, %f0;\n\
    setp.lt.u32 %p7, %r18, %r14;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f4, %f0, %p9;\n\
    selp.b32 %r14, %r18, %r14, %p9;\n\
\n\
    mov.b32 %r16, %f0;\n\
    shfl.sync.bfly.b32 %r17, %r16, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r17;\n\
    shfl.sync.bfly.b32 %r18, %r14, 8, 31, 0xffffffff;\n\
    setp.gt.f32 %p5, %f4, %f0;\n\
    setp.eq.f32 %p6, %f4, %f0;\n\
    setp.lt.u32 %p7, %r18, %r14;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f4, %f0, %p9;\n\
    selp.b32 %r14, %r18, %r14, %p9;\n\
\n\
    mov.b32 %r16, %f0;\n\
    shfl.sync.bfly.b32 %r17, %r16, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r17;\n\
    shfl.sync.bfly.b32 %r18, %r14, 4, 31, 0xffffffff;\n\
    setp.gt.f32 %p5, %f4, %f0;\n\
    setp.eq.f32 %p6, %f4, %f0;\n\
    setp.lt.u32 %p7, %r18, %r14;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f4, %f0, %p9;\n\
    selp.b32 %r14, %r18, %r14, %p9;\n\
\n\
    mov.b32 %r16, %f0;\n\
    shfl.sync.bfly.b32 %r17, %r16, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r17;\n\
    shfl.sync.bfly.b32 %r18, %r14, 2, 31, 0xffffffff;\n\
    setp.gt.f32 %p5, %f4, %f0;\n\
    setp.eq.f32 %p6, %f4, %f0;\n\
    setp.lt.u32 %p7, %r18, %r14;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f4, %f0, %p9;\n\
    selp.b32 %r14, %r18, %r14, %p9;\n\
\n\
    mov.b32 %r16, %f0;\n\
    shfl.sync.bfly.b32 %r17, %r16, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r17;\n\
    shfl.sync.bfly.b32 %r18, %r14, 1, 31, 0xffffffff;\n\
    setp.gt.f32 %p5, %f4, %f0;\n\
    setp.eq.f32 %p6, %f4, %f0;\n\
    setp.lt.u32 %p7, %r18, %r14;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f4, %f0, %p9;\n\
    selp.b32 %r14, %r18, %r14, %p9;\n\
\n\
    setp.eq.u32 %p2, %r8, 0;\n\
    @!%p2 bra L_topk_sync1;\n\
    mul.wide.u32 %rd6, %r7, 4;\n\
    add.u64 %rd7, %rd5, %rd6;\n\
    st.shared.f32 [%rd7], %f0;\n\
    st.shared.u32 [%rd7+32], %r14;\n\
L_topk_sync1:\n\
    bar.sync 0;\n\
\n\
    setp.eq.u32 %p2, %r6, 0;\n\
    @!%p2 bra L_topk_sync2;\n\
    mov.f32 %f0, 0fC0000000;\n\
    mov.b32 %r19, 0xffffffff;\n\
    mov.u32 %r20, 0;\n\
L_topk_bred:\n\
    setp.ge.u32 %p1, %r20, 8;\n\
    @%p1 bra L_topk_commit;\n\
    mul.wide.u32 %rd6, %r20, 4;\n\
    add.u64 %rd7, %rd5, %rd6;\n\
    ld.shared.f32 %f4, [%rd7];\n\
    ld.shared.u32 %r21, [%rd7+32];\n\
    setp.gt.f32 %p5, %f4, %f0;\n\
    setp.eq.f32 %p6, %f4, %f0;\n\
    setp.lt.u32 %p7, %r21, %r19;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f4, %f0, %p9;\n\
    selp.b32 %r19, %r21, %r19, %p9;\n\
    add.u32 %r20, %r20, 1;\n\
    bra L_topk_bred;\n\
\n\
L_topk_commit:\n\
    setp.ge.u32 %p1, %r19, %r9;\n\
    @%p1 bra L_topk_sync2;\n\
    mul.wide.u32 %rd6, %r19, 4;\n\
    add.u64 %rd7, %rd2, %rd6;\n\
    mov.f32 %f6, 0fC0000000;\n\
    st.global.f32 [%rd7], %f6;\n\
    mul.lo.u32 %r22, %r13, %r4;\n\
    mul.lo.u32 %r23, %r19, %r4;\n\
    mov.u32 %r24, 0;\n\
L_expand_blk:\n\
    setp.ge.u32 %p1, %r24, %r4;\n\
    @%p1 bra L_topk_sync2;\n\
    add.u32 %r25, %r22, %r24;\n\
    mul.wide.u32 %rd8, %r25, 4;\n\
    add.u64 %rd9, %rd3, %rd8;\n\
    add.u32 %r25, %r23, %r24;\n\
    st.global.u32 [%rd9], %r25;\n\
    add.u32 %r24, %r24, 1;\n\
    bra L_expand_blk;\n\
\n\
L_topk_sync2:\n\
    bar.sync 0;\n\
    add.u32 %r13, %r13, 1;\n\
    bra L_topk_loop;\n\
\n\
L_tail_append:\n\
    mul.lo.u32 %r22, %r10, %r4;\n\
    mov.u32 %r24, %r6;\n\
L_tail_loop:\n\
    setp.ge.u32 %p1, %r24, %r12;\n\
    @%p1 bra L_write_count;\n\
    add.u32 %r25, %r22, %r24;\n\
    mul.wide.u32 %rd8, %r25, 4;\n\
    add.u64 %rd9, %rd3, %rd8;\n\
    add.u32 %r25, %r11, %r24;\n\
    st.global.u32 [%rd9], %r25;\n\
    add.u32 %r24, %r24, 256;\n\
    bra L_tail_loop;\n\
\n\
L_write_count:\n\
    setp.eq.u32 %p1, %r6, 0;\n\
    @!%p1 bra L_done;\n\
    add.u32 %r25, %r22, %r12;\n\
    st.global.u32 [%rd4], %r25;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) Lossless `16K` Shortlist `lm_head` `dp4a` GEMV + Argmax
/// kernel (`grid=[G, 1, 1]`, `block=[256, 1, 1]`, `1 <= G`, uniform `bar.sync 0`).
///
/// Streams ONLY the indexed `shortlist_len` rows (`e.g. 16,384` -> `33.6 MB` GDDR6X = `~0.1 ms`
/// across all SMs) out of the already-resident full `[vocab_size, cols]` `I8RowScale lm_head`
/// buffer (`0` duplicated weight matrix, bounds-checking `tok_id < vocab_size` on every row).
/// Writes shortlist logits to `out_logits[s]` and per-CTA `16 B` argmax partials
/// `[best_vocab_id, best_logit_bits, best_shortlist_pos, valid_count]` to `out_partials[cta * 4..]`.
/// For `G == 1`, `out_partials[0..4]` is the final argmax directly; for `G > 1`, reducing the
/// `G` partials yields bit-identical argmax with strict lowest-`vocab_id` tie-breaking.
pub const DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_dp4a_lm_head_shortlist_argmax_f32(\n\
    .param .u64 param_weights,\n\
    .param .u64 param_row_scales,\n\
    .param .u64 param_act_i8,\n\
    .param .u64 param_act_scale_ptr,\n\
    .param .u64 param_shortlist_ids,\n\
    .param .u64 param_out_logits,\n\
    .param .u64 param_out_partials,\n\
    .param .u32 param_vocab_size,\n\
    .param .u32 param_shortlist_len,\n\
    .param .u32 param_cols\n\
)\n\
{\n\
    .shared .align 4 .b8 s_red[128];\n\
    .reg .pred %p<10>;\n\
    .reg .b32 %r<36>;\n\
    .reg .b64 %rd<20>;\n\
    .reg .f32 %f<10>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 256;\n\
    @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_vocab_size];\n\
    ld.param.u32 %r2, [param_shortlist_len];\n\
    ld.param.u32 %r3, [param_cols];\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
    and.b32 %r4, %r3, 3;\n\
    setp.ne.u32 %p0, %r4, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_weights];\n\
    ld.param.u64 %rd1, [param_row_scales];\n\
    ld.param.u64 %rd2, [param_act_i8];\n\
    ld.param.u64 %rd3, [param_act_scale_ptr];\n\
    ld.param.u64 %rd4, [param_shortlist_ids];\n\
    ld.param.u64 %rd5, [param_out_logits];\n\
    ld.param.u64 %rd6, [param_out_partials];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6;\n\
    mov.u64 %rd7, s_red;\n\
\n\
    mov.u32 %r5, %tid.x;\n\
    shr.u32 %r6, %r5, 5;\n\
    and.b32 %r7, %r5, 31;\n\
    mov.u32 %r8, %ctaid.x;\n\
    mov.u32 %r9, %nctaid.x;\n\
    shl.b32 %r10, %r8, 3;\n\
    add.u32 %r10, %r10, %r6;\n\
    shl.b32 %r11, %r9, 3;\n\
\n\
    ld.global.f32 %f8, [%rd3];\n\
    mov.f32 %f0, 0fFF800000;\n\
    mov.b32 %r12, 0xffffffff;\n\
    mov.b32 %r13, 0xffffffff;\n\
    mov.u32 %r14, 0;\n\
\n\
L_row_loop:\n\
    setp.ge.u32 %p0, %r10, %r2;\n\
    @%p0 bra L_cta_store_warp;\n\
\n\
    mul.wide.u32 %rd8, %r10, 4;\n\
    add.u64 %rd9, %rd4, %rd8;\n\
    ld.global.u32 %r15, [%rd9];\n\
    setp.ge.u32 %p1, %r15, %r1;\n\
    @!%p1 bra L_row_valid;\n\
    setp.eq.u32 %p2, %r7, 0;\n\
    @!%p2 bra L_row_next;\n\
    add.u64 %rd10, %rd5, %rd8;\n\
    mov.f32 %f9, 0fFF800000;\n\
    st.global.f32 [%rd10], %f9;\n\
    bra L_row_next;\n\
\n\
L_row_valid:\n\
    mul.wide.u32 %rd11, %r15, %r3;\n\
    add.u64 %rd12, %rd0, %rd11;\n\
\n\
    or.b64 %rd13, %rd12, %rd2;\n\
    cvt.u32.u64 %r16, %rd13;\n\
    or.b32 %r16, %r16, %r3;\n\
    and.b32 %r16, %r16, 15;\n\
    setp.ne.u32 %p2, %r16, 0;\n\
    @%p2 bra L_s4_entry;\n\
\n\
    shr.u32 %r17, %r3, 4;\n\
    mov.u32 %r18, %r7;\n\
    mov.b32 %r19, 0;\n\
L_v4_loop:\n\
    setp.ge.u32 %p3, %r18, %r17;\n\
    @%p3 bra L_dot_wred;\n\
    mul.wide.u32 %rd14, %r18, 16;\n\
    add.u64 %rd15, %rd12, %rd14;\n\
    add.u64 %rd16, %rd2, %rd14;\n\
    ld.global.v4.u32 {%r20, %r21, %r22, %r23}, [%rd15];\n\
    ld.global.nc.v4.u32 {%r24, %r25, %r26, %r27}, [%rd16];\n\
    dp4a.s32.s32 %r19, %r20, %r24, %r19;\n\
    dp4a.s32.s32 %r19, %r21, %r25, %r19;\n\
    dp4a.s32.s32 %r19, %r22, %r26, %r19;\n\
    dp4a.s32.s32 %r19, %r23, %r27, %r19;\n\
    add.u32 %r18, %r18, 32;\n\
    bra L_v4_loop;\n\
\n\
L_s4_entry:\n\
    shr.u32 %r17, %r3, 2;\n\
    mov.u32 %r18, %r7;\n\
    mov.b32 %r19, 0;\n\
L_s4_loop:\n\
    setp.ge.u32 %p3, %r18, %r17;\n\
    @%p3 bra L_dot_wred;\n\
    mul.wide.u32 %rd14, %r18, 4;\n\
    add.u64 %rd15, %rd12, %rd14;\n\
    add.u64 %rd16, %rd2, %rd14;\n\
    ld.global.u32 %r20, [%rd15];\n\
    ld.global.u32 %r21, [%rd16];\n\
    dp4a.s32.s32 %r19, %r20, %r21, %r19;\n\
    add.u32 %r18, %r18, 32;\n\
    bra L_s4_loop;\n\
\n\
L_dot_wred:\n\
    shfl.sync.bfly.b32 %r28, %r19, 16, 31, 0xffffffff;\n\
    add.s32 %r19, %r19, %r28;\n\
    shfl.sync.bfly.b32 %r28, %r19, 8, 31, 0xffffffff;\n\
    add.s32 %r19, %r19, %r28;\n\
    shfl.sync.bfly.b32 %r28, %r19, 4, 31, 0xffffffff;\n\
    add.s32 %r19, %r19, %r28;\n\
    shfl.sync.bfly.b32 %r28, %r19, 2, 31, 0xffffffff;\n\
    add.s32 %r19, %r19, %r28;\n\
    shfl.sync.bfly.b32 %r28, %r19, 1, 31, 0xffffffff;\n\
    add.s32 %r19, %r19, %r28;\n\
\n\
    setp.ne.u32 %p4, %r7, 0;\n\
    @%p4 bra L_row_next;\n\
\n\
    cvt.rn.f32.s32 %f1, %r19;\n\
    mul.wide.u32 %rd17, %r15, 4;\n\
    add.u64 %rd18, %rd1, %rd17;\n\
    ld.global.f32 %f2, [%rd18];\n\
    mul.rn.f32 %f3, %f2, %f8;\n\
    mul.rn.f32 %f1, %f1, %f3;\n\
    add.u64 %rd10, %rd5, %rd8;\n\
    st.global.f32 [%rd10], %f1;\n\
\n\
    abs.f32 %f4, %f1;\n\
    mov.b32 %r29, %f4;\n\
    setp.lt.u32 %p4, %r29, 0x7f800000;\n\
    @!%p4 bra L_row_next;\n\
    add.u32 %r14, %r14, 1;\n\
    setp.gt.f32 %p5, %f1, %f0;\n\
    setp.eq.f32 %p6, %f1, %f0;\n\
    setp.lt.u32 %p7, %r15, %r12;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f1, %f0, %p9;\n\
    selp.b32 %r12, %r15, %r12, %p9;\n\
    selp.b32 %r13, %r10, %r13, %p9;\n\
\n\
L_row_next:\n\
    add.u32 %r10, %r10, %r11;\n\
    bra L_row_loop;\n\
\n\
L_cta_store_warp:\n\
    setp.eq.u32 %p2, %r7, 0;\n\
    @!%p2 bra L_cta_sync;\n\
    mul.wide.u32 %rd14, %r6, 4;\n\
    add.u64 %rd15, %rd7, %rd14;\n\
    st.shared.f32 [%rd15], %f0;\n\
    st.shared.u32 [%rd15+32], %r12;\n\
    st.shared.u32 [%rd15+64], %r13;\n\
    st.shared.u32 [%rd15+96], %r14;\n\
\n\
L_cta_sync:\n\
    bar.sync 0;\n\
\n\
    setp.eq.u32 %p2, %r5, 0;\n\
    @!%p2 bra L_done;\n\
    mov.f32 %f0, 0fFF800000;\n\
    mov.b32 %r30, 0xffffffff;\n\
    mov.b32 %r31, 0xffffffff;\n\
    mov.u32 %r32, 0;\n\
    mov.u32 %r33, 0;\n\
L_cta_bred:\n\
    setp.ge.u32 %p1, %r33, 8;\n\
    @%p1 bra L_cta_commit;\n\
    mul.wide.u32 %rd14, %r33, 4;\n\
    add.u64 %rd15, %rd7, %rd14;\n\
    ld.shared.f32 %f5, [%rd15];\n\
    ld.shared.u32 %r34, [%rd15+32];\n\
    ld.shared.u32 %r35, [%rd15+64];\n\
    ld.shared.u32 %r28, [%rd15+96];\n\
    add.u32 %r32, %r32, %r28;\n\
    setp.gt.f32 %p5, %f5, %f0;\n\
    setp.eq.f32 %p6, %f5, %f0;\n\
    setp.lt.u32 %p7, %r34, %r30;\n\
    and.pred %p8, %p6, %p7;\n\
    or.pred %p9, %p5, %p8;\n\
    selp.f32 %f0, %f5, %f0, %p9;\n\
    selp.b32 %r30, %r34, %r30, %p9;\n\
    selp.b32 %r31, %r35, %r31, %p9;\n\
    add.u32 %r33, %r33, 1;\n\
    bra L_cta_bred;\n\
\n\
L_cta_commit:\n\
    mul.wide.u32 %rd16, %r8, 16;\n\
    add.u64 %rd17, %rd6, %rd16;\n\
    mov.b32 %r29, %f0;\n\
    st.global.u32 [%rd17], %r30;\n\
    st.global.u32 [%rd17+4], %r29;\n\
    st.global.u32 [%rd17+8], %r31;\n\
    st.global.u32 [%rd17+12], %r32;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) `1L MTP` Pre-FC Norms & Shared-Branch Linear Fusion kernel
/// (`grid=[1,1,1]`, `block=[256,1,1]`, uniform `bar.sync 0`).
///
/// Exact `qwen4_reference_math.md` Section 4.2 (`residual_linear_shared`) equations:
/// 1. `e_norm = RMSNorm(embed_in, norm_embed_w, eps)` over `H` (`(1+w)` when `flags & 1 != 0`).
/// 2. `h_norm = RMSNorm(hidden_multi_in, norm_hidden_w, eps)` over **ungrouped global `C * H`**
///    (`(1+w)` when `flags & 1 != 0`).
/// 3. `z_emb = e_norm @ fc_embed_w^T`, and for each stream `c in 0..C`:
///    `out_multi[c * H + i] = (h_norm[c] @ fc_hidden_w[i]^T) + z_emb[i]`.
pub const MTP_COMBINE_HIDDEN_EMBED_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_mtp_combine_hidden_embed_f32(\n\
    .param .u64 param_embed_in,\n\
    .param .u64 param_hidden_multi_in,\n\
    .param .u64 param_norm_embed_w,\n\
    .param .u64 param_norm_hidden_w,\n\
    .param .u64 param_fc_embed_w,\n\
    .param .u64 param_fc_hidden_w,\n\
    .param .u64 param_scratch,\n\
    .param .u64 param_out_multi,\n\
    .param .u32 param_hc_count,\n\
    .param .u32 param_hidden_dim,\n\
    .param .f32 param_eps,\n\
    .param .u32 param_flags\n\
)\n\
{\n\
    .shared .align 4 .b8 s_red[32];\n\
    .reg .pred %p<6>;\n\
    .reg .b32 %r<18>;\n\
    .reg .b64 %rd<20>;\n\
    .reg .f32 %f<12>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 256;\n\
    @%p0 bra L_done;\n\
    mov.u32 %r0, %ctaid.x;\n\
    setp.ne.u32 %p0, %r0, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r1, [param_hc_count];\n\
    ld.param.u32 %r2, [param_hidden_dim];\n\
    ld.param.f32 %f1, [param_eps];\n\
    ld.param.u32 %r3, [param_flags];\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r1, 8;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_embed_in];\n\
    ld.param.u64 %rd1, [param_hidden_multi_in];\n\
    ld.param.u64 %rd2, [param_norm_embed_w];\n\
    ld.param.u64 %rd3, [param_norm_hidden_w];\n\
    ld.param.u64 %rd4, [param_fc_embed_w];\n\
    ld.param.u64 %rd5, [param_fc_hidden_w];\n\
    ld.param.u64 %rd6, [param_scratch];\n\
    ld.param.u64 %rd7, [param_out_multi];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6;\n\
    cvta.to.global.u64 %rd7, %rd7;\n\
    mov.u64 %rd8, s_red;\n\
\n\
    mov.u32 %r4, %tid.x;\n\
    shr.u32 %r5, %r4, 5;\n\
    and.b32 %r6, %r4, 31;\n\
    mul.lo.u32 %r7, %r1, %r2;\n\
    mul.wide.u32 %rd9, %r2, 4;\n\
    add.u64 %rd10, %rd6, %rd9;\n\
    and.b32 %r8, %r3, 1;\n\
    setp.ne.u32 %p4, %r8, 0;\n\
    mov.f32 %f10, 0f3F800000;\n\
\n\
    mov.u32 %r9, %r4;\n\
    mov.f32 %f2, 0f00000000;\n\
L_emb_sum:\n\
    setp.ge.u32 %p1, %r9, %r2;\n\
    @%p1 bra L_emb_wred;\n\
    mul.wide.u32 %rd11, %r9, 4;\n\
    add.u64 %rd12, %rd0, %rd11;\n\
    ld.global.f32 %f3, [%rd12];\n\
    fma.rn.f32 %f2, %f3, %f3, %f2;\n\
    add.u32 %r9, %r9, 256;\n\
    bra L_emb_sum;\n\
\n\
L_emb_wred:\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    setp.eq.u32 %p2, %r6, 0;\n\
    @!%p2 bra L_emb_sync1;\n\
    mul.wide.u32 %rd11, %r5, 4;\n\
    add.u64 %rd12, %rd8, %rd11;\n\
    st.shared.f32 [%rd12], %f2;\n\
L_emb_sync1:\n\
    bar.sync 0;\n\
\n\
    setp.eq.u32 %p2, %r4, 0;\n\
    @!%p2 bra L_emb_sync2;\n\
    mov.f32 %f2, 0f00000000;\n\
    mov.u32 %r9, 0;\n\
L_emb_bred:\n\
    setp.ge.u32 %p1, %r9, 8;\n\
    @%p1 bra L_emb_inv;\n\
    mul.wide.u32 %rd11, %r9, 4;\n\
    add.u64 %rd12, %rd8, %rd11;\n\
    ld.shared.f32 %f4, [%rd12];\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    add.u32 %r9, %r9, 1;\n\
    bra L_emb_bred;\n\
L_emb_inv:\n\
    cvt.rn.f32.u32 %f5, %r2;\n\
    div.rn.f32 %f5, %f2, %f5;\n\
    add.rn.f32 %f5, %f5, %f1;\n\
    sqrt.rn.f32 %f5, %f5;\n\
    div.rn.f32 %f5, %f10, %f5;\n\
    st.shared.f32 [%rd8], %f5;\n\
L_emb_sync2:\n\
    bar.sync 0;\n\
\n\
    ld.shared.f32 %f6, [%rd8];\n\
    mov.u32 %r9, %r4;\n\
L_emb_write:\n\
    setp.ge.u32 %p1, %r9, %r2;\n\
    @%p1 bra L_hid_norm;\n\
    mul.wide.u32 %rd11, %r9, 4;\n\
    add.u64 %rd12, %rd0, %rd11;\n\
    ld.global.f32 %f3, [%rd12];\n\
    add.u64 %rd13, %rd2, %rd11;\n\
    ld.global.f32 %f4, [%rd13];\n\
    add.rn.f32 %f5, %f4, %f10;\n\
    selp.f32 %f4, %f5, %f4, %p4;\n\
    mul.rn.f32 %f3, %f3, %f6;\n\
    mul.rn.f32 %f3, %f3, %f4;\n\
    add.u64 %rd14, %rd6, %rd11;\n\
    st.global.f32 [%rd14], %f3;\n\
    add.u32 %r9, %r9, 256;\n\
    bra L_emb_write;\n\
\n\
L_hid_norm:\n\
    bar.sync 0;\n\
    mov.u32 %r9, %r4;\n\
    mov.f32 %f2, 0f00000000;\n\
L_hid_sum:\n\
    setp.ge.u32 %p1, %r9, %r7;\n\
    @%p1 bra L_hid_wred;\n\
    mul.wide.u32 %rd11, %r9, 4;\n\
    add.u64 %rd12, %rd1, %rd11;\n\
    ld.global.f32 %f3, [%rd12];\n\
    fma.rn.f32 %f2, %f3, %f3, %f2;\n\
    add.u32 %r9, %r9, 256;\n\
    bra L_hid_sum;\n\
\n\
L_hid_wred:\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    setp.eq.u32 %p2, %r6, 0;\n\
    @!%p2 bra L_hid_sync1;\n\
    mul.wide.u32 %rd11, %r5, 4;\n\
    add.u64 %rd12, %rd8, %rd11;\n\
    st.shared.f32 [%rd12], %f2;\n\
L_hid_sync1:\n\
    bar.sync 0;\n\
\n\
    setp.eq.u32 %p2, %r4, 0;\n\
    @!%p2 bra L_hid_sync2;\n\
    mov.f32 %f2, 0f00000000;\n\
    mov.u32 %r9, 0;\n\
L_hid_bred:\n\
    setp.ge.u32 %p1, %r9, 8;\n\
    @%p1 bra L_hid_inv;\n\
    mul.wide.u32 %rd11, %r9, 4;\n\
    add.u64 %rd12, %rd8, %rd11;\n\
    ld.shared.f32 %f4, [%rd12];\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    add.u32 %r9, %r9, 1;\n\
    bra L_hid_bred;\n\
L_hid_inv:\n\
    cvt.rn.f32.u32 %f5, %r7;\n\
    div.rn.f32 %f5, %f2, %f5;\n\
    add.rn.f32 %f5, %f5, %f1;\n\
    sqrt.rn.f32 %f5, %f5;\n\
    div.rn.f32 %f5, %f10, %f5;\n\
    st.shared.f32 [%rd8], %f5;\n\
L_hid_sync2:\n\
    bar.sync 0;\n\
\n\
    ld.shared.f32 %f6, [%rd8];\n\
    mov.u32 %r9, %r4;\n\
L_hid_write:\n\
    setp.ge.u32 %p1, %r9, %r7;\n\
    @%p1 bra L_proj_sync;\n\
    mul.wide.u32 %rd11, %r9, 4;\n\
    add.u64 %rd12, %rd1, %rd11;\n\
    ld.global.f32 %f3, [%rd12];\n\
    add.u64 %rd13, %rd3, %rd11;\n\
    ld.global.f32 %f4, [%rd13];\n\
    add.rn.f32 %f5, %f4, %f10;\n\
    selp.f32 %f4, %f5, %f4, %p4;\n\
    mul.rn.f32 %f3, %f3, %f6;\n\
    mul.rn.f32 %f3, %f3, %f4;\n\
    add.u64 %rd14, %rd10, %rd11;\n\
    st.global.f32 [%rd14], %f3;\n\
    add.u32 %r9, %r9, 256;\n\
    bra L_hid_write;\n\
\n\
L_proj_sync:\n\
    bar.sync 0;\n\
\n\
    mov.u32 %r12, %r5;\n\
L_proj_i_loop:\n\
    setp.ge.u32 %p0, %r12, %r2;\n\
    @%p0 bra L_done;\n\
\n\
    mul.wide.u32 %rd11, %r12, %r2;\n\
    shl.b64 %rd11, %rd11, 2;\n\
    add.u64 %rd12, %rd4, %rd11;\n\
    add.u64 %rd13, %rd5, %rd11;\n\
\n\
    mov.u32 %r13, %r6;\n\
    mov.f32 %f7, 0f00000000;\n\
L_emb_dot:\n\
    setp.ge.u32 %p1, %r13, %r2;\n\
    @%p1 bra L_emb_dot_wred;\n\
    mul.wide.u32 %rd14, %r13, 4;\n\
    add.u64 %rd15, %rd12, %rd14;\n\
    ld.global.f32 %f3, [%rd15];\n\
    add.u64 %rd16, %rd6, %rd14;\n\
    ld.global.f32 %f4, [%rd16];\n\
    fma.rn.f32 %f7, %f3, %f4, %f7;\n\
    add.u32 %r13, %r13, 32;\n\
    bra L_emb_dot;\n\
\n\
L_emb_dot_wred:\n\
    mov.b32 %r10, %f7;\n\
    shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f7, %f7, %f4;\n\
    mov.b32 %r10, %f7;\n\
    shfl.sync.bfly.b32 %r11, %r10, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f7, %f7, %f4;\n\
    mov.b32 %r10, %f7;\n\
    shfl.sync.bfly.b32 %r11, %r10, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f7, %f7, %f4;\n\
    mov.b32 %r10, %f7;\n\
    shfl.sync.bfly.b32 %r11, %r10, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f7, %f7, %f4;\n\
    mov.b32 %r10, %f7;\n\
    shfl.sync.bfly.b32 %r11, %r10, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f7, %f7, %f4;\n\
\n\
    mov.u32 %r14, 0;\n\
L_branch_c_loop:\n\
    setp.ge.u32 %p1, %r14, %r1;\n\
    @%p1 bra L_proj_i_next;\n\
    mul.wide.u32 %rd14, %r14, %r2;\n\
    shl.b64 %rd14, %rd14, 2;\n\
    add.u64 %rd15, %rd10, %rd14;\n\
    mov.u32 %r13, %r6;\n\
    mov.f32 %f2, 0f00000000;\n\
L_hid_dot:\n\
    setp.ge.u32 %p2, %r13, %r2;\n\
    @%p2 bra L_hid_dot_wred;\n\
    mul.wide.u32 %rd16, %r13, 4;\n\
    add.u64 %rd17, %rd13, %rd16;\n\
    ld.global.f32 %f3, [%rd17];\n\
    add.u64 %rd18, %rd15, %rd16;\n\
    ld.global.f32 %f4, [%rd18];\n\
    fma.rn.f32 %f2, %f3, %f4, %f2;\n\
    add.u32 %r13, %r13, 32;\n\
    bra L_hid_dot;\n\
\n\
L_hid_dot_wred:\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r10, %f2;\n\
    shfl.sync.bfly.b32 %r11, %r10, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r11;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    setp.eq.u32 %p2, %r6, 0;\n\
    @!%p2 bra L_branch_c_next;\n\
    add.rn.f32 %f8, %f2, %f7;\n\
    mad.lo.u32 %r15, %r14, %r2, %r12;\n\
    mul.wide.u32 %rd16, %r15, 4;\n\
    add.u64 %rd17, %rd7, %rd16;\n\
    st.global.f32 [%rd17], %f8;\n\
L_branch_c_next:\n\
    add.u32 %r14, %r14, 1;\n\
    bra L_branch_c_loop;\n\
\n\
L_proj_i_next:\n\
    add.u32 %r12, %r12, 8;\n\
    bra L_proj_i_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Compact deterministic argmax result returned by [`reduce_shortlist_argmax_partials`] and
/// [`launch_dp4a_lm_head_shortlist_argmax_f32`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShortlistArgmaxResult {
    /// Winning global vocabulary token ID (`u32::MAX` if no finite valid shortlist entry existed).
    pub best_vocab_id: u32,
    /// Winning logit value (`f32::NEG_INFINITY` if none valid).
    pub best_logit: f32,
    /// Index in `shortlist_ids` where `best_vocab_id` occurred (`u32::MAX` if none).
    pub best_shortlist_pos: u32,
    /// Total count of finite in-bounds shortlist entries evaluated.
    pub valid_count: u32,
}

/// Reduce per-CTA `[best_vocab_id, best_logit_bits, best_shortlist_pos, valid_count]` `u32`
/// partials emitted by [`DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_PTX`] using strict lowest-`vocab_id`
/// tie-breaking.
#[must_use]
pub fn reduce_shortlist_argmax_partials(partials_u32: &[u32]) -> ShortlistArgmaxResult {
    let mut best_vocab_id = u32::MAX;
    let mut best_logit = f32::NEG_INFINITY;
    let mut best_shortlist_pos = u32::MAX;
    let mut valid_count = 0u32;

    for chunk in partials_u32.chunks_exact(4) {
        let tok_id = chunk[0];
        let logit = f32::from_bits(chunk[1]);
        let pos = chunk[2];
        let cnt = chunk[3];
        valid_count = valid_count.saturating_add(cnt);
        if cnt == 0 || !logit.is_finite() || tok_id == u32::MAX {
            continue;
        }
        let better = logit > best_logit || (logit == best_logit && tok_id < best_vocab_id);
        if better {
            best_logit = logit;
            best_vocab_id = tok_id;
            best_shortlist_pos = pos;
        }
    }

    ShortlistArgmaxResult {
        best_vocab_id,
        best_logit,
        best_shortlist_pos,
        valid_count,
    }
}

/// Reference CPU implementation of `HC4` (`Qwen4MoeTextGatedResidual`) pre-mix matching
/// `qwen4_reference_math.md` Section 1.2 exactly.
#[allow(clippy::too_many_arguments)]
pub fn hc4_pre_mix_reference_f32(
    h_in: &[f32],
    hc_norm_w: &[f32],
    w_down: &[f32],
    w_up: &[f32],
    w_inject: Option<&[f32]>,
    hc_count: usize,
    hidden_dim: usize,
    lowrank: usize,
    eps: f32,
    zero_centered: bool,
) -> (Vec<f32>, Vec<f32>) {
    let total_dim = hc_count * hidden_dim;
    let inv_c = 1.0f32 / (hc_count as f32);

    // 1. Grouped RMSNorm per stream c in 0..hc_count.
    let mut h_norm = vec![0.0f32; total_dim];
    for c in 0..hc_count {
        let base = c * hidden_dim;
        let mut sum_sq = 0.0f32;
        for i in 0..hidden_dim {
            let v = h_in[base + i];
            sum_sq += v * v;
        }
        let inv_rms = 1.0f32 / (sum_sq / (hidden_dim as f32) + eps).sqrt();
        for i in 0..hidden_dim {
            let w = if zero_centered {
                1.0 + hc_norm_w[base + i]
            } else {
                hc_norm_w[base + i]
            };
            h_norm[base + i] = h_in[base + i] * inv_rms * w;
        }
    }

    // 2. Low-rank down projection with mandatory `/ hc_count` before SiLU.
    let mut u = vec![0.0f32; lowrank];
    for r in 0..lowrank {
        let row = &w_down[r * total_dim..(r + 1) * total_dim];
        let mut acc = 0.0f32;
        for j in 0..total_dim {
            acc += row[j] * h_norm[j];
        }
        u[r] = silu_f32(acc * inv_c);
    }

    // 3. Up projection -> sigmoid -> stream mean (`/ hc_count`) gated read.
    let mut x_mixed = vec![0.0f32; hidden_dim];
    for i in 0..hidden_dim {
        let mut sum_mix = 0.0f32;
        for c in 0..hc_count {
            let idx = c * hidden_dim + i;
            let row = &w_up[idx * lowrank..(idx + 1) * lowrank];
            let mut acc = 0.0f32;
            for r in 0..lowrank {
                acc += row[r] * u[r];
            }
            let g = sigmoid_f32(acc);
            sum_mix += g * h_norm[idx];
        }
        x_mixed[i] = sum_mix * inv_c;
    }

    // 4. Optional block inject gate `2 * sigmoid((h_norm @ w_inject^T) / hc_count)`.
    let mut alpha = Vec::new();
    if let Some(w_inj) = w_inject {
        alpha.resize(hc_count, 0.0f32);
        for c in 0..hc_count {
            let row = &w_inj[c * total_dim..(c + 1) * total_dim];
            let mut acc = 0.0f32;
            for j in 0..total_dim {
                acc += row[j] * h_norm[j];
            }
            alpha[c] = 2.0 * sigmoid_f32(acc * inv_c);
        }
    }

    (x_mixed, alpha)
}

/// Reference CPU implementation of `HC4` post-sublayer residual stream update:
/// `h_out[c * H + i] = h_in[c * H + i] + alpha[c] * y_sub[i]`.
pub fn hc4_post_inject_reference_f32(
    h_in: &[f32],
    y_sub: &[f32],
    alpha: &[f32],
    hc_count: usize,
    hidden_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; hc_count * hidden_dim];
    for c in 0..hc_count {
        let a = alpha[c];
        let base = c * hidden_dim;
        for i in 0..hidden_dim {
            out[base + i] = h_in[base + i] + a * y_sub[i];
        }
    }
    out
}

/// Compress a single complete `QSA` key block of `compress` raw tokens (`[compress, head_dim]`)
/// into its mean-pooled, `GemmaRMSNorm`-normalized, block-start `PartialRoPE`-rotated key
/// matching `qwen4_reference_math.md` Section 3.2.
pub fn qsa_compress_k_block_f32(
    k_raw_block: &[f32],
    k_layernorm_w: &[f32],
    cos_block_start: &[f32],
    sin_block_start: &[f32],
    compress: usize,
    head_dim: usize,
    rotary_dim: usize,
    eps: f32,
    zero_centered: bool,
) -> Vec<f32> {
    let inv_c = 1.0f32 / (compress as f32);
    let mut mean_k = vec![0.0f32; head_dim];
    for j in 0..compress {
        let row = &k_raw_block[j * head_dim..(j + 1) * head_dim];
        for d in 0..head_dim {
            mean_k[d] += row[d];
        }
    }
    for v in &mut mean_k {
        *v *= inv_c;
    }

    // RMSNorm with (1 + w) or standard w.
    let mut sum_sq = 0.0f32;
    for &v in &mean_k {
        sum_sq += v * v;
    }
    let inv_rms = 1.0f32 / (sum_sq / (head_dim as f32) + eps).sqrt();
    for d in 0..head_dim {
        let w = if zero_centered {
            1.0 + k_layernorm_w[d]
        } else {
            k_layernorm_w[d]
        };
        mean_k[d] *= inv_rms * w;
    }

    // Half-split Partial RoPE over leading `rotary_dim` dimensions (block-start cos/sin).
    let half = rotary_dim / 2;
    for i in 0..half {
        let x0 = mean_k[i];
        let x1 = mean_k[i + half];
        let c = cos_block_start[i];
        let s = sin_block_start[i];
        mean_k[i] = x0 * c - x1 * s;
        mean_k[i + half] = x1 * c + x0 * s;
    }
    mean_k
}

/// Reference CPU implementation of `QSA` Indexer Top-K matching `qwen4_reference_math.md` Section 3.2.
///
/// - When `seq_len <= budget`: returns `0..seq_len` directly (`0` scoring, `0` approximation).
/// - When `seq_len > budget`: computes ReLU-summed block scores, selects Top-`budget / compress`
///   blocks with lowest-index tie-breaking, expands each selected block, and appends tail tokens.
pub fn qsa_indexer_topk_reference_f32(
    q_idx: &[f32],
    k_blocks: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    compress: usize,
    budget: usize,
) -> Vec<u32> {
    if seq_len <= budget {
        return (0..seq_len as u32).collect();
    }
    let num_blocks = seq_len / compress;
    let k_select = (budget / compress).min(num_blocks);
    let tail_start = num_blocks * compress;
    let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();

    let mut scores = vec![0.0f32; num_blocks];
    for (b, slot) in scores.iter_mut().enumerate() {
        let kb = &k_blocks[b * head_dim..(b + 1) * head_dim];
        let mut s_total = 0.0f32;
        for h in 0..n_heads {
            let qh = &q_idx[h * head_dim..(h + 1) * head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += qh[d] * kb[d];
            }
            if dot > 0.0 {
                s_total += dot;
            }
        }
        let val = s_total * inv_sqrt_hd;
        *slot = if val.is_finite() { val } else { -1.0f32 };
    }

    let mut out = Vec::with_capacity(k_select * compress + (seq_len - tail_start));
    for _ in 0..k_select {
        let mut best_val = -2.0f32;
        let mut best_b = usize::MAX;
        for (b, &v) in scores.iter().enumerate() {
            if v <= -2.0f32 {
                continue;
            }
            if v > best_val || (v == best_val && b < best_b) {
                best_val = v;
                best_b = b;
            }
        }
        if best_b < num_blocks {
            scores[best_b] = -2.0f32;
            let base = (best_b * compress) as u32;
            for j in 0..compress as u32 {
                out.push(base + j);
            }
        }
    }
    for t in tail_start..seq_len {
        out.push(t as u32);
    }
    out
}

/// Reference CPU implementation of `1L MTP` Pre-FC Norms & Shared-Branch Linear Fusion matching
/// `qwen4_reference_math.md` Section 4.2 (`residual_linear_shared`).
#[allow(clippy::too_many_arguments)]
pub fn mtp_combine_hidden_embed_reference_f32(
    embed_in: &[f32],
    hidden_multi_in: &[f32],
    norm_embed_w: &[f32],
    norm_hidden_w: &[f32],
    fc_embed_w: &[f32],
    fc_hidden_w: &[f32],
    hc_count: usize,
    hidden_dim: usize,
    eps: f32,
    zero_centered: bool,
) -> Vec<f32> {
    let total_dim = hc_count * hidden_dim;

    // 1. Pre-FC embed norm (width = hidden_dim).
    let mut sum_sq_e = 0.0f32;
    for &v in &embed_in[..hidden_dim] {
        sum_sq_e += v * v;
    }
    let inv_rms_e = 1.0f32 / (sum_sq_e / (hidden_dim as f32) + eps).sqrt();
    let mut e_norm = vec![0.0f32; hidden_dim];
    for i in 0..hidden_dim {
        let w = if zero_centered {
            1.0 + norm_embed_w[i]
        } else {
            norm_embed_w[i]
        };
        e_norm[i] = embed_in[i] * inv_rms_e * w;
    }

    // 2. Pre-FC hidden norm (UNGROUPED global width = hc_count * hidden_dim).
    let mut sum_sq_h = 0.0f32;
    for &v in &hidden_multi_in[..total_dim] {
        sum_sq_h += v * v;
    }
    let inv_rms_h = 1.0f32 / (sum_sq_h / (total_dim as f32) + eps).sqrt();
    let mut h_norm = vec![0.0f32; total_dim];
    for j in 0..total_dim {
        let w = if zero_centered {
            1.0 + norm_hidden_w[j]
        } else {
            norm_hidden_w[j]
        };
        h_norm[j] = hidden_multi_in[j] * inv_rms_h * w;
    }

    // 3. z_emb = e_norm @ fc_embed_w^T; out[c] = h_norm[c] @ fc_hidden_w^T + z_emb.
    let mut out = vec![0.0f32; total_dim];
    for i in 0..hidden_dim {
        let emb_row = &fc_embed_w[i * hidden_dim..(i + 1) * hidden_dim];
        let hid_row = &fc_hidden_w[i * hidden_dim..(i + 1) * hidden_dim];
        let mut z_i = 0.0f32;
        for k in 0..hidden_dim {
            z_i += emb_row[k] * e_norm[k];
        }
        for c in 0..hc_count {
            let h_branch = &h_norm[c * hidden_dim..(c + 1) * hidden_dim];
            let mut h_ci = 0.0f32;
            for k in 0..hidden_dim {
                h_ci += hid_row[k] * h_branch[k];
            }
            out[c * hidden_dim + i] = h_ci + z_i;
        }
    }
    out
}

/// Launch a complete Dense `I8RowScale` FFN step (`DenseSwiGlu` or `DenseGeGlu`) on `cortex`
/// (`quantize(norm_in) -> fused gate+up+act -> quantize(act) -> down dp4a -> residual add`).
#[allow(clippy::too_many_arguments)]
pub fn launch_dense_ffn_i8_step(
    cortex: &mut dyn HotCortexPort,
    ffn_op: GpuFfnOp,
    hidden_buf: DeviceBufferId,
    norm_in_buf: DeviceBufferId,
    gate_w: DeviceBufferId,
    gate_scales: DeviceBufferId,
    up_w: DeviceBufferId,
    up_scales: DeviceBufferId,
    down_w: DeviceBufferId,
    down_scales: DeviceBufferId,
    x_i8_buf: DeviceBufferId,
    x_scale_buf: DeviceBufferId,
    act_f32_buf: DeviceBufferId,
    act_i8_buf: DeviceBufferId,
    act_scale_buf: DeviceBufferId,
    ffn_out_buf: DeviceBufferId,
    hidden_dim: u32,
    intermediate_dim: u32,
) -> Result<(), CortexError> {
    let act_mode = match ffn_op {
        GpuFfnOp::DenseSwiGlu => DENSE_FFN_ACT_SWIGLU,
        GpuFfnOp::DenseGeGlu => DENSE_FFN_ACT_GEGLU,
        GpuFfnOp::SparseMoe => return Err(CortexError::InvalidKernelLaunchConfig),
    };

    // 1. Quantize norm_in [hidden_dim] -> x_i8 + x_scale (`grid=[1,1,1], block=[32,1,1]`).
    let q_in_spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID,
        1,
        32,
        0,
    );
    cortex.launch_kernel_with_args(
        &q_in_spec,
        &[
            KernelArg::DeviceBuffer {
                buffer_id: norm_in_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: x_i8_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: x_scale_buf,
                byte_offset: 0,
            },
            KernelArg::U32(hidden_dim),
        ],
    )?;

    // 2. Fused Gate + Up + (SwiGLU | GeGLU).
    let warps_per_block = 4u32;
    let gu_blocks = intermediate_dim.div_ceil(warps_per_block);
    let gu_spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_DENSE_FFN_GATE_UP_ACT_F32_MODULE_ID,
        gu_blocks,
        warps_per_block * 32,
        0,
    );
    cortex.launch_kernel_with_args(
        &gu_spec,
        &[
            KernelArg::DeviceBuffer {
                buffer_id: gate_w,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: gate_scales,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: up_w,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: up_scales,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: x_i8_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: x_scale_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: act_f32_buf,
                byte_offset: 0,
            },
            KernelArg::U32(intermediate_dim),
            KernelArg::U32(hidden_dim),
            KernelArg::U32(act_mode),
        ],
    )?;

    // 3. Quantize act_f32 [intermediate_dim] -> act_i8 + act_scale.
    cortex.launch_kernel_with_args(
        &q_in_spec,
        &[
            KernelArg::DeviceBuffer {
                buffer_id: act_f32_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: act_i8_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: act_scale_buf,
                byte_offset: 0,
            },
            KernelArg::U32(intermediate_dim),
        ],
    )?;

    // 4. Down projection `dp4a_gemv_dscale` -> ffn_out [hidden_dim].
    let down_blocks = hidden_dim.div_ceil(warps_per_block);
    let down_spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_DP4A_GEMV_DSCALE_MODULE_ID,
        down_blocks,
        warps_per_block * 32,
        0,
    );
    cortex.launch_kernel_with_args(
        &down_spec,
        &[
            KernelArg::DeviceBuffer {
                buffer_id: down_w,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: down_scales,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: act_i8_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: ffn_out_buf,
                byte_offset: 0,
            },
            KernelArg::U32(hidden_dim),
            KernelArg::U32(intermediate_dim),
            KernelArg::DeviceBuffer {
                buffer_id: act_scale_buf,
                byte_offset: 0,
            },
        ],
    )?;

    // 5. Residual add `hidden += 1.0 * ffn_out`.
    let res_spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID,
        hidden_dim.div_ceil(256),
        256,
        0,
    );
    cortex.launch_kernel_with_args(
        &res_spec,
        &[
            KernelArg::DeviceBuffer {
                buffer_id: hidden_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: ffn_out_buf,
                byte_offset: 0,
            },
            KernelArg::U32(hidden_dim),
            KernelArg::F32(1.0),
        ],
    )
}

/// Launch fused GPU `HC4` pre-mix (`saebyeok_hc4_pre_mix_f32`) for a decoder sublayer (`use_combine = true`).
#[allow(clippy::too_many_arguments)]
pub fn launch_hc4_pre_mix_f32(
    cortex: &mut dyn HotCortexPort,
    h_in: DeviceBufferId,
    hc_norm_w: DeviceBufferId,
    w_down: DeviceBufferId,
    w_up: DeviceBufferId,
    w_inject: DeviceBufferId,
    scratch: DeviceBufferId,
    x_mixed_out: DeviceBufferId,
    alpha_out: DeviceBufferId,
    hc_count: u32,
    hidden_dim: u32,
    lowrank: u32,
    eps: f32,
    zero_centered: bool,
) -> Result<(), CortexError> {
    let flags = HC4_FLAG_USE_COMBINE | if zero_centered { NORM_FLAG_ZERO_CENTERED } else { 0 };
    let spec = KernelLaunchSpec::single_layer_1d(BUILTIN_HC4_PRE_MIX_F32_MODULE_ID, 1, 256, 0);
    cortex.launch_kernel_with_args(
        &spec,
        &[
            KernelArg::DeviceBuffer {
                buffer_id: h_in,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: hc_norm_w,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: w_down,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: w_up,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: w_inject,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scratch,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: x_mixed_out,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: alpha_out,
                byte_offset: 0,
            },
            KernelArg::U32(hc_count),
            KernelArg::U32(hidden_dim),
            KernelArg::U32(lowrank),
            KernelArg::F32(eps),
            KernelArg::U32(flags),
        ],
    )
}

/// Launch fused GPU final `hyper_connection_mixer` collapse (`4xH -> H` before `lm_head`,
/// `use_combine = false`, zero `block_inject` reads).
#[allow(clippy::too_many_arguments)]
pub fn launch_hc4_final_collapse_f32(
    cortex: &mut dyn HotCortexPort,
    h_in: DeviceBufferId,
    hc_norm_w: DeviceBufferId,
    w_down: DeviceBufferId,
    w_up: DeviceBufferId,
    scratch: DeviceBufferId,
    h_out: DeviceBufferId,
    hc_count: u32,
    hidden_dim: u32,
    lowrank: u32,
    eps: f32,
    zero_centered: bool,
) -> Result<(), CortexError> {
    let flags = if zero_centered {
        NORM_FLAG_ZERO_CENTERED
    } else {
        0
    };
    let spec = KernelLaunchSpec::single_layer_1d(BUILTIN_HC4_PRE_MIX_F32_MODULE_ID, 1, 256, 0);
    cortex.launch_kernel_with_args(
        &spec,
        &[
            KernelArg::DeviceBuffer {
                buffer_id: h_in,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: hc_norm_w,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: w_down,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: w_up,
                byte_offset: 0,
            },
            // Unused when `HC4_FLAG_USE_COMBINE` is clear; bind safe valid device buffer.
            KernelArg::DeviceBuffer {
                buffer_id: hc_norm_w,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scratch,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: h_out,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scratch,
                byte_offset: 0,
            },
            KernelArg::U32(hc_count),
            KernelArg::U32(hidden_dim),
            KernelArg::U32(lowrank),
            KernelArg::F32(eps),
            KernelArg::U32(flags),
        ],
    )
}

/// Launch GPU `HC4` post-sublayer residual stream injection (`0` CPU round-trip; safe in-place
/// when `h_out == h_in`).
#[allow(clippy::too_many_arguments)]
pub fn launch_hc4_post_inject_f32(
    cortex: &mut dyn HotCortexPort,
    h_in: DeviceBufferId,
    y_sub: DeviceBufferId,
    alpha: DeviceBufferId,
    h_out: DeviceBufferId,
    hc_count: u32,
    hidden_dim: u32,
) -> Result<(), CortexError> {
    let total = hc_count
        .checked_mul(hidden_dim)
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    if total == 0 {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_HC4_POST_INJECT_F32_MODULE_ID,
        total.div_ceil(256),
        256,
        0,
    );
    cortex.launch_kernel_with_args(
        &spec,
        &[
            KernelArg::DeviceBuffer {
                buffer_id: h_in,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: y_sub,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: alpha,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: h_out,
                byte_offset: 0,
            },
            KernelArg::U32(hc_count),
            KernelArg::U32(hidden_dim),
        ],
    )
}

/// Launch GPU `QSA` Block Indexer Top-K (`saebyeok_qsa_indexer_topk_f32`).
#[allow(clippy::too_many_arguments)]
pub fn launch_qsa_indexer_topk_f32(
    cortex: &mut dyn HotCortexPort,
    q_idx: DeviceBufferId,
    k_blocks: DeviceBufferId,
    scores_scratch: DeviceBufferId,
    out_indices: DeviceBufferId,
    out_count: DeviceBufferId,
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    compress: u32,
    budget: u32,
) -> Result<(), CortexError> {
    let spec = KernelLaunchSpec::single_layer_1d(BUILTIN_QSA_INDEXER_TOPK_F32_MODULE_ID, 1, 256, 0);
    cortex.launch_kernel_with_args(
        &spec,
        &[
            KernelArg::DeviceBuffer {
                buffer_id: q_idx,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: k_blocks,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scores_scratch,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: out_indices,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: out_count,
                byte_offset: 0,
            },
            KernelArg::U32(seq_len),
            KernelArg::U32(n_heads),
            KernelArg::U32(head_dim),
            KernelArg::U32(compress),
            KernelArg::U32(budget),
        ],
    )
}

/// Launch GPU Lossless `16K` Shortlist `lm_head` `dp4a` GEMV + Argmax
/// (`saebyeok_dp4a_lm_head_shortlist_argmax_f32`) with `grid_blocks` CTAs (`1..=128`).
#[allow(clippy::too_many_arguments)]
pub fn launch_dp4a_lm_head_shortlist_argmax_f32(
    cortex: &mut dyn HotCortexPort,
    weights_i8: DeviceBufferId,
    row_scales: DeviceBufferId,
    act_i8: DeviceBufferId,
    act_scale_ptr: DeviceBufferId,
    shortlist_ids: DeviceBufferId,
    out_logits: DeviceBufferId,
    out_partials: DeviceBufferId,
    vocab_size: u32,
    shortlist_len: u32,
    cols: u32,
    grid_blocks: u32,
) -> Result<(), CortexError> {
    if grid_blocks == 0 {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_MODULE_ID,
        grid_blocks,
        256,
        0,
    );
    cortex.launch_kernel_with_args(
        &spec,
        &[
            KernelArg::DeviceBuffer {
                buffer_id: weights_i8,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: row_scales,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: act_i8,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: act_scale_ptr,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: shortlist_ids,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: out_logits,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: out_partials,
                byte_offset: 0,
            },
            KernelArg::U32(vocab_size),
            KernelArg::U32(shortlist_len),
            KernelArg::U32(cols),
        ],
    )
}

/// Launch GPU `1L MTP` Pre-FC Norms + Shared-Branch `fc_hidden`/`fc_embedding` fusion
/// (`saebyeok_mtp_combine_hidden_embed_f32`).
#[allow(clippy::too_many_arguments)]
pub fn launch_mtp_combine_hidden_embed_f32(
    cortex: &mut dyn HotCortexPort,
    embed_in: DeviceBufferId,
    hidden_multi_in: DeviceBufferId,
    norm_embed_w: DeviceBufferId,
    norm_hidden_w: DeviceBufferId,
    fc_embed_w: DeviceBufferId,
    fc_hidden_w: DeviceBufferId,
    scratch: DeviceBufferId,
    out_multi: DeviceBufferId,
    hc_count: u32,
    hidden_dim: u32,
    eps: f32,
    zero_centered: bool,
) -> Result<(), CortexError> {
    let flags = if zero_centered {
        NORM_FLAG_ZERO_CENTERED
    } else {
        0
    };
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_MTP_COMBINE_HIDDEN_EMBED_F32_MODULE_ID,
        1,
        256,
        0,
    );
    cortex.launch_kernel_with_args(
        &spec,
        &[
            KernelArg::DeviceBuffer {
                buffer_id: embed_in,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: hidden_multi_in,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: norm_embed_w,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: norm_hidden_w,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: fc_embed_w,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: fc_hidden_w,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scratch,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: out_multi,
                byte_offset: 0,
            },
            KernelArg::U32(hc_count),
            KernelArg::U32(hidden_dim),
            KernelArg::F32(eps),
            KernelArg::U32(flags),
        ],
    )
}

// ============================================================================
// Stage 3 (`U-A2`) Multi-CTA Batched (`M=1..4`) Qwen4 `HC4` & `PLE` PTX 7.0 Kernels
// ============================================================================

pub const BUILTIN_HC4_GROUPED_RMSNORM_F32_MODULE_ID: &str = "__builtin_hc4_grouped_rmsnorm_f32";
pub const HC4_GROUPED_RMSNORM_F32_ENTRY_SYMBOL: &str = "saebyeok_hc4_grouped_rmsnorm_f32";

pub const BUILTIN_HC4_REPLICATE_F32_MODULE_ID: &str = "__builtin_hc4_replicate_f32";
pub const HC4_REPLICATE_F32_ENTRY_SYMBOL: &str = "saebyeok_hc4_replicate_f32";

pub const BUILTIN_HC4_SCALE_SILU_F32_MODULE_ID: &str = "__builtin_hc4_scale_silu_f32";
pub const HC4_SCALE_SILU_F32_ENTRY_SYMBOL: &str = "saebyeok_hc4_scale_silu_f32";

pub const BUILTIN_HC4_GATE_REDUCE_F32_MODULE_ID: &str = "__builtin_hc4_gate_reduce_f32";
pub const HC4_GATE_REDUCE_F32_ENTRY_SYMBOL: &str = "saebyeok_hc4_gate_reduce_f32";

pub const BUILTIN_HC4_POST_INJECT_BATCH_F32_MODULE_ID: &str = "__builtin_hc4_post_inject_batch_f32";
pub const HC4_POST_INJECT_BATCH_F32_ENTRY_SYMBOL: &str = "saebyeok_hc4_post_inject_batch_f32";

pub const BUILTIN_PLE_GATE_VFLAT_F32_MODULE_ID: &str = "__builtin_ple_gate_vflat_f32";
pub const PLE_GATE_VFLAT_F32_ENTRY_SYMBOL: &str = "saebyeok_ple_gate_vflat_f32";

pub const BUILTIN_PLE_DILATED_CONV_ADD_F32_MODULE_ID: &str = "__builtin_ple_dilated_conv_add_f32";
pub const PLE_DILATED_CONV_ADD_F32_ENTRY_SYMBOL: &str = "saebyeok_ple_dilated_conv_add_f32";

pub const BUILTIN_ZERO_F32_MODULE_ID: &str = "__builtin_zero_f32";
pub const ZERO_F32_ENTRY_SYMBOL: &str = "saebyeok_zero_f32";

pub const BUILTIN_GEMM_F32_M4_MODULE_ID: &str = "__builtin_gemm_f32_m4";
pub const GEMM_F32_M4_ENTRY_SYMBOL: &str = "saebyeok_gemm_f32_m4_f32";

/// Multi-CTA grouped RMSNorm (`grid = [m_width * hc_count, 1, 1]`, `block = [256, 1, 1]`).
/// Normalizes each `[h_dim]` group with `norm_w[(blk % hc_count) * h_dim + i]` using `(1 + w)`
/// when `zero_centered != 0` or `w` otherwise.
pub const HC4_GROUPED_RMSNORM_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_hc4_grouped_rmsnorm_f32(\n\
    .param .u64 param_x_in,\n\
    .param .u64 param_norm_w,\n\
    .param .u64 param_out,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_hc_count,\n\
    .param .u32 param_h_dim,\n\
    .param .f32 param_eps,\n\
    .param .u32 param_zero_centered\n\
)\n\
{\n\
    .shared .align 4 .b8 s_red[32];\n\
    .reg .pred %p<5>;\n\
    .reg .b32 %r<16>;\n\
    .reg .b64 %rd<12>;\n\
    .reg .f32 %f<10>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 256;\n\
    @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_m_width];\n\
    ld.param.u32 %r2, [param_hc_count];\n\
    ld.param.u32 %r3, [param_h_dim];\n\
    ld.param.f32 %f1, [param_eps];\n\
    ld.param.u32 %r4, [param_zero_centered];\n\
    mul.lo.u32 %r5, %r1, %r2;\n\
    mov.u32 %r6, %ctaid.x;\n\
    setp.ge.u32 %p0, %r6, %r5;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_x_in];\n\
    ld.param.u64 %rd1, [param_norm_w];\n\
    ld.param.u64 %rd2, [param_out];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    mov.u64 %rd3, s_red;\n\
\n\
    mov.u32 %r7, %tid.x;\n\
    shr.u32 %r8, %r7, 5;\n\
    and.b32 %r9, %r7, 31;\n\
    rem.u32 %r10, %r6, %r2;\n\
\n\
    mul.wide.u32 %rd4, %r6, %r3;\n\
    shl.b64 %rd4, %rd4, 2;\n\
    add.u64 %rd5, %rd0, %rd4;\n\
    add.u64 %rd6, %rd2, %rd4;\n\
    mul.wide.u32 %rd7, %r10, %r3;\n\
    shl.b64 %rd7, %rd7, 2;\n\
    add.u64 %rd7, %rd1, %rd7;\n\
\n\
    mov.u32 %r11, %r7;\n\
    mov.f32 %f2, 0f00000000;\n\
L_sum:\n\
    setp.ge.u32 %p1, %r11, %r3;\n\
    @%p1 bra L_wred;\n\
    mul.wide.u32 %rd8, %r11, 4;\n\
    add.u64 %rd9, %rd5, %rd8;\n\
    ld.global.f32 %f3, [%rd9];\n\
    fma.rn.f32 %f2, %f3, %f3, %f2;\n\
    add.u32 %r11, %r11, 256;\n\
    bra L_sum;\n\
\n\
L_wred:\n\
    mov.b32 %r12, %f2;\n\
    shfl.sync.bfly.b32 %r13, %r12, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r12, %f2;\n\
    shfl.sync.bfly.b32 %r13, %r12, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r12, %f2;\n\
    shfl.sync.bfly.b32 %r13, %r12, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r12, %f2;\n\
    shfl.sync.bfly.b32 %r13, %r12, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r12, %f2;\n\
    shfl.sync.bfly.b32 %r13, %r12, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r13;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    setp.eq.u32 %p2, %r9, 0;\n\
    @!%p2 bra L_sync1;\n\
    mul.wide.u32 %rd8, %r8, 4;\n\
    add.u64 %rd9, %rd3, %rd8;\n\
    st.shared.f32 [%rd9], %f2;\n\
L_sync1:\n\
    bar.sync 0;\n\
\n\
    setp.eq.u32 %p2, %r7, 0;\n\
    @!%p2 bra L_sync2;\n\
    mov.f32 %f2, 0f00000000;\n\
    mov.u32 %r11, 0;\n\
L_bred:\n\
    setp.ge.u32 %p1, %r11, 8;\n\
    @%p1 bra L_inv;\n\
    mul.wide.u32 %rd8, %r11, 4;\n\
    add.u64 %rd9, %rd3, %rd8;\n\
    ld.shared.f32 %f4, [%rd9];\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    add.u32 %r11, %r11, 1;\n\
    bra L_bred;\n\
L_inv:\n\
    cvt.rn.f32.u32 %f5, %r3;\n\
    div.rn.f32 %f5, %f2, %f5;\n\
    add.rn.f32 %f5, %f5, %f1;\n\
    sqrt.rn.f32 %f5, %f5;\n\
    mov.f32 %f6, 0f3F800000;\n\
    div.rn.f32 %f5, %f6, %f5;\n\
    st.shared.f32 [%rd3], %f5;\n\
L_sync2:\n\
    bar.sync 0;\n\
\n\
    ld.shared.f32 %f6, [%rd3];\n\
    mov.f32 %f7, 0f3F800000;\n\
    setp.ne.u32 %p4, %r4, 0;\n\
    mov.u32 %r11, %r7;\n\
L_write:\n\
    setp.ge.u32 %p1, %r11, %r3;\n\
    @%p1 bra L_done;\n\
    mul.wide.u32 %rd8, %r11, 4;\n\
    add.u64 %rd9, %rd5, %rd8;\n\
    ld.global.f32 %f3, [%rd9];\n\
    add.u64 %rd10, %rd7, %rd8;\n\
    ld.global.f32 %f4, [%rd10];\n\
    add.rn.f32 %f8, %f4, %f7;\n\
    selp.f32 %f4, %f8, %f4, %p4;\n\
    mul.rn.f32 %f3, %f3, %f6;\n\
    mul.rn.f32 %f3, %f3, %f4;\n\
    add.u64 %rd11, %rd6, %rd8;\n\
    st.global.f32 [%rd11], %f3;\n\
    add.u32 %r11, %r11, 256;\n\
    bra L_write;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Replicate `h_in [m_width, h_dim]` across `hc_count` streams -> `hc_out [m_width, hc_count, h_dim]`.
pub const HC4_REPLICATE_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_hc4_replicate_f32(\n\
    .param .u64 param_h_in,\n\
    .param .u64 param_hc_out,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_hc_count,\n\
    .param .u32 param_h_dim\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<12>;\n\
    .reg .b64 %rd<7>;\n\
    .reg .f32 %f<2>;\n\
\n\
    ld.param.u32 %r1, [param_m_width];\n\
    ld.param.u32 %r2, [param_hc_count];\n\
    ld.param.u32 %r3, [param_h_dim];\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
    mul.lo.u32 %r4, %r1, %r2;\n\
    mul.lo.u32 %r4, %r4, %r3;\n\
    mov.u32 %r5, %ctaid.x;\n\
    mov.u32 %r6, %ntid.x;\n\
    mov.u32 %r7, %tid.x;\n\
    mad.lo.u32 %r8, %r5, %r6, %r7;\n\
    setp.ge.u32 %p0, %r8, %r4;\n\
    @%p0 bra L_done;\n\
\n\
    div.u32 %r9, %r8, %r3;\n\
    rem.u32 %r10, %r8, %r3;\n\
    div.u32 %r11, %r9, %r2;\n\
    mad.lo.u32 %r11, %r11, %r3, %r10;\n\
\n\
    ld.param.u64 %rd1, [param_h_in];\n\
    ld.param.u64 %rd2, [param_hc_out];\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    mul.wide.u32 %rd3, %r11, 4;\n\
    add.u64 %rd4, %rd1, %rd3;\n\
    ld.global.f32 %f1, [%rd4];\n\
    mul.wide.u32 %rd5, %r8, 4;\n\
    add.u64 %rd6, %rd2, %rd5;\n\
    st.global.f32 [%rd6], %f1;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// In-place `buf[i] = SiLU(buf[i] * scale)` across `total_elems`.
pub const HC4_SCALE_SILU_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_hc4_scale_silu_f32(\n\
    .param .u64 param_buf,\n\
    .param .u32 param_len,\n\
    .param .f32 param_scale\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<6>;\n\
    .reg .b64 %rd<4>;\n\
    .reg .f32 %f<9>;\n\
\n\
    ld.param.u32 %r1, [param_len];\n\
    mov.u32 %r2, %ctaid.x;\n\
    mov.u32 %r3, %ntid.x;\n\
    mov.u32 %r4, %tid.x;\n\
    mad.lo.u32 %r5, %r2, %r3, %r4;\n\
    setp.ge.u32 %p0, %r5, %r1;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_buf];\n\
    ld.param.f32 %f2, [param_scale];\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    mul.wide.u32 %rd2, %r5, 4;\n\
    add.u64 %rd3, %rd1, %rd2;\n\
    ld.global.f32 %f1, [%rd3];\n\
    mul.rn.f32 %f1, %f1, %f2;\n\
    mov.f32 %f3, 0f3F800000;\n\
    mov.f32 %f4, 0f3FB8AA3B;\n\
    mov.f32 %f5, 0fC2FC0000;\n\
    mov.f32 %f6, 0f42FC0000;\n\
    neg.f32 %f7, %f1;\n\
    mul.rn.f32 %f7, %f7, %f4;\n\
    max.f32 %f7, %f7, %f5;\n\
    min.f32 %f7, %f7, %f6;\n\
    ex2.approx.f32 %f7, %f7;\n\
    add.rn.f32 %f7, %f3, %f7;\n\
    div.rn.f32 %f8, %f1, %f7;\n\
    st.global.f32 [%rd3], %f8;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// `x_mixed_out[m, i] = (1 / hc_count) * sum_c sigmoid(g_logits[m, c, i]) * h_norm[m, c, i]`.
pub const HC4_GATE_REDUCE_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_hc4_gate_reduce_f32(\n\
    .param .u64 param_g_logits,\n\
    .param .u64 param_h_norm,\n\
    .param .u64 param_x_mixed_out,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_hc_count,\n\
    .param .u32 param_h_dim\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<14>;\n\
    .reg .b64 %rd<10>;\n\
    .reg .f32 %f<12>;\n\
\n\
    ld.param.u32 %r1, [param_m_width];\n\
    ld.param.u32 %r2, [param_hc_count];\n\
    ld.param.u32 %r3, [param_h_dim];\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
    mul.lo.u32 %r4, %r1, %r3;\n\
    mov.u32 %r5, %ctaid.x;\n\
    mov.u32 %r6, %ntid.x;\n\
    mov.u32 %r7, %tid.x;\n\
    mad.lo.u32 %r8, %r5, %r6, %r7;\n\
    setp.ge.u32 %p0, %r8, %r4;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_g_logits];\n\
    ld.param.u64 %rd2, [param_h_norm];\n\
    ld.param.u64 %rd3, [param_x_mixed_out];\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
\n\
    div.u32 %r9, %r8, %r3;\n\
    rem.u32 %r10, %r8, %r3;\n\
    mul.lo.u32 %r11, %r9, %r2;\n\
    mad.lo.u32 %r11, %r11, %r3, %r10;\n\
\n\
    mov.f32 %f1, 0f00000000;\n\
    mov.f32 %f5, 0f3F800000;\n\
    mov.f32 %f6, 0f3FB8AA3B;\n\
    mov.f32 %f7, 0fC2FC0000;\n\
    mov.f32 %f8, 0f42FC0000;\n\
    mov.u32 %r12, 0;\n\
L_loop:\n\
    setp.ge.u32 %p1, %r12, %r2;\n\
    @%p1 bra L_store;\n\
    mad.lo.u32 %r13, %r12, %r3, %r11;\n\
    mul.wide.u32 %rd4, %r13, 4;\n\
    add.u64 %rd5, %rd1, %rd4;\n\
    ld.global.f32 %f2, [%rd5];\n\
    add.u64 %rd6, %rd2, %rd4;\n\
    ld.global.f32 %f3, [%rd6];\n\
    neg.f32 %f4, %f2;\n\
    mul.rn.f32 %f4, %f4, %f6;\n\
    max.f32 %f4, %f4, %f7;\n\
    min.f32 %f4, %f4, %f8;\n\
    ex2.approx.f32 %f4, %f4;\n\
    add.rn.f32 %f4, %f5, %f4;\n\
    div.rn.f32 %f4, %f5, %f4;\n\
    fma.rn.f32 %f1, %f4, %f3, %f1;\n\
    add.u32 %r12, %r12, 1;\n\
    bra L_loop;\n\
\n\
L_store:\n\
    cvt.rn.f32.u32 %f9, %r2;\n\
    div.rn.f32 %f1, %f1, %f9;\n\
    mul.wide.u32 %rd7, %r8, 4;\n\
    add.u64 %rd8, %rd3, %rd7;\n\
    st.global.f32 [%rd8], %f1;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Batched in-place `HC4` residual inject:
/// `hc_streams[m, c, i] += (2 * sigmoid(alpha_raw[m, c] / hc_count)) * y_sub[m, i]`.
pub const HC4_POST_INJECT_BATCH_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_hc4_post_inject_batch_f32(\n\
    .param .u64 param_hc_streams,\n\
    .param .u64 param_y_sub,\n\
    .param .u64 param_alpha_raw,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_hc_count,\n\
    .param .u32 param_h_dim\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<13>;\n\
    .reg .b64 %rd<10>;\n\
    .reg .f32 %f<12>;\n\
\n\
    ld.param.u32 %r1, [param_m_width];\n\
    ld.param.u32 %r2, [param_hc_count];\n\
    ld.param.u32 %r3, [param_h_dim];\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
    mul.lo.u32 %r4, %r1, %r2;\n\
    mul.lo.u32 %r4, %r4, %r3;\n\
    mov.u32 %r5, %ctaid.x;\n\
    mov.u32 %r6, %ntid.x;\n\
    mov.u32 %r7, %tid.x;\n\
    mad.lo.u32 %r8, %r5, %r6, %r7;\n\
    setp.ge.u32 %p0, %r8, %r4;\n\
    @%p0 bra L_done;\n\
\n\
    div.u32 %r9, %r8, %r3;\n\
    rem.u32 %r10, %r8, %r3;\n\
    div.u32 %r11, %r9, %r2;\n\
    mad.lo.u32 %r12, %r11, %r3, %r10;\n\
\n\
    ld.param.u64 %rd1, [param_hc_streams];\n\
    ld.param.u64 %rd2, [param_y_sub];\n\
    ld.param.u64 %rd3, [param_alpha_raw];\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
\n\
    mul.wide.u32 %rd4, %r8, 4;\n\
    add.u64 %rd5, %rd1, %rd4;\n\
    ld.global.f32 %f1, [%rd5];\n\
    mul.wide.u32 %rd6, %r12, 4;\n\
    add.u64 %rd7, %rd2, %rd6;\n\
    ld.global.f32 %f2, [%rd7];\n\
    mul.wide.u32 %rd8, %r9, 4;\n\
    add.u64 %rd9, %rd3, %rd8;\n\
    ld.global.f32 %f3, [%rd9];\n\
\n\
    cvt.rn.f32.u32 %f4, %r2;\n\
    div.rn.f32 %f3, %f3, %f4;\n\
    mov.f32 %f5, 0f3F800000;\n\
    mov.f32 %f6, 0f40000000;\n\
    mov.f32 %f7, 0f3FB8AA3B;\n\
    mov.f32 %f8, 0fC2FC0000;\n\
    mov.f32 %f9, 0f42FC0000;\n\
    neg.f32 %f10, %f3;\n\
    mul.rn.f32 %f10, %f10, %f7;\n\
    max.f32 %f10, %f10, %f8;\n\
    min.f32 %f10, %f10, %f9;\n\
    ex2.approx.f32 %f10, %f10;\n\
    add.rn.f32 %f10, %f5, %f10;\n\
    div.rn.f32 %f10, %f6, %f10;\n\
    fma.rn.f32 %f11, %f10, %f2, %f1;\n\
    st.global.f32 [%rd5], %f11;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Exact `qwen4_reference_math.md` Section 2.3 PLE signed-sqrt dot-product stream gate:
/// `grid = [m_width * hc_count, 1, 1]`, `block = [256, 1, 1]`.
pub const PLE_GATE_VFLAT_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_ple_gate_vflat_f32(\n\
    .param .u64 param_k_tilde,\n\
    .param .u64 param_q_tilde,\n\
    .param .u64 param_v_proj,\n\
    .param .u64 param_v_flat_out,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_hc_count,\n\
    .param .u32 param_h_dim\n\
)\n\
{\n\
    .shared .align 4 .b8 s_red[32];\n\
    .reg .pred %p<5>;\n\
    .reg .b32 %r<15>;\n\
    .reg .b64 %rd<13>;\n\
    .reg .f32 %f<15>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 256;\n\
    @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_m_width];\n\
    ld.param.u32 %r2, [param_hc_count];\n\
    ld.param.u32 %r3, [param_h_dim];\n\
    mul.lo.u32 %r4, %r1, %r2;\n\
    mov.u32 %r5, %ctaid.x;\n\
    setp.ge.u32 %p0, %r5, %r4;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_k_tilde];\n\
    ld.param.u64 %rd1, [param_q_tilde];\n\
    ld.param.u64 %rd2, [param_v_proj];\n\
    ld.param.u64 %rd3, [param_v_flat_out];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    mov.u64 %rd4, s_red;\n\
\n\
    mov.u32 %r6, %tid.x;\n\
    shr.u32 %r7, %r6, 5;\n\
    and.b32 %r8, %r6, 31;\n\
    div.u32 %r9, %r5, %r2;\n\
\n\
    mul.wide.u32 %rd5, %r5, %r3;\n\
    shl.b64 %rd5, %rd5, 2;\n\
    add.u64 %rd6, %rd0, %rd5;\n\
    add.u64 %rd7, %rd1, %rd5;\n\
    add.u64 %rd8, %rd3, %rd5;\n\
    mul.wide.u32 %rd9, %r9, %r3;\n\
    shl.b64 %rd9, %rd9, 2;\n\
    add.u64 %rd9, %rd2, %rd9;\n\
\n\
    mov.u32 %r10, %r6;\n\
    mov.f32 %f1, 0f00000000;\n\
L_dot:\n\
    setp.ge.u32 %p1, %r10, %r3;\n\
    @%p1 bra L_wred;\n\
    mul.wide.u32 %rd10, %r10, 4;\n\
    add.u64 %rd11, %rd6, %rd10;\n\
    ld.global.f32 %f2, [%rd11];\n\
    add.u64 %rd12, %rd7, %rd10;\n\
    ld.global.f32 %f3, [%rd12];\n\
    fma.rn.f32 %f1, %f2, %f3, %f1;\n\
    add.u32 %r10, %r10, 256;\n\
    bra L_dot;\n\
\n\
L_wred:\n\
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
    setp.eq.u32 %p2, %r8, 0;\n\
    @!%p2 bra L_sync1;\n\
    mul.wide.u32 %rd10, %r7, 4;\n\
    add.u64 %rd11, %rd4, %rd10;\n\
    st.shared.f32 [%rd11], %f1;\n\
L_sync1:\n\
    bar.sync 0;\n\
\n\
    setp.eq.u32 %p2, %r6, 0;\n\
    @!%p2 bra L_sync2;\n\
    mov.f32 %f1, 0f00000000;\n\
    mov.u32 %r10, 0;\n\
L_bred:\n\
    setp.ge.u32 %p1, %r10, 8;\n\
    @%p1 bra L_gate;\n\
    mul.wide.u32 %rd10, %r10, 4;\n\
    add.u64 %rd11, %rd4, %rd10;\n\
    ld.shared.f32 %f4, [%rd11];\n\
    add.rn.f32 %f1, %f1, %f4;\n\
    add.u32 %r10, %r10, 1;\n\
    bra L_bred;\n\
L_gate:\n\
    cvt.rn.f32.u32 %f5, %r3;\n\
    sqrt.rn.f32 %f5, %f5;\n\
    div.rn.f32 %f1, %f1, %f5;\n\
    abs.f32 %f6, %f1;\n\
    mov.f32 %f7, 0f358637BD;\n\
    max.f32 %f6, %f6, %f7;\n\
    sqrt.rn.f32 %f6, %f6;\n\
    neg.f32 %f8, %f6;\n\
    mov.f32 %f9, 0f00000000;\n\
    setp.lt.f32 %p3, %f1, %f9;\n\
    setp.eq.f32 %p4, %f1, %f9;\n\
    selp.f32 %f6, %f8, %f6, %p3;\n\
    selp.f32 %f6, %f9, %f6, %p4;\n\
    mov.f32 %f10, 0f3F800000;\n\
    mov.f32 %f11, 0f3FB8AA3B;\n\
    mov.f32 %f12, 0fC2FC0000;\n\
    mov.f32 %f13, 0f42FC0000;\n\
    neg.f32 %f14, %f6;\n\
    mul.rn.f32 %f14, %f14, %f11;\n\
    max.f32 %f14, %f14, %f12;\n\
    min.f32 %f14, %f14, %f13;\n\
    ex2.approx.f32 %f14, %f14;\n\
    add.rn.f32 %f14, %f10, %f14;\n\
    div.rn.f32 %f14, %f10, %f14;\n\
    st.shared.f32 [%rd4], %f14;\n\
L_sync2:\n\
    bar.sync 0;\n\
\n\
    ld.shared.f32 %f14, [%rd4];\n\
    mov.u32 %r10, %r6;\n\
L_write:\n\
    setp.ge.u32 %p1, %r10, %r3;\n\
    @%p1 bra L_done;\n\
    mul.wide.u32 %rd10, %r10, 4;\n\
    add.u64 %rd11, %rd9, %rd10;\n\
    ld.global.f32 %f2, [%rd11];\n\
    mul.rn.f32 %f2, %f2, %f14;\n\
    add.u64 %rd12, %rd8, %rd10;\n\
    st.global.f32 [%rd12], %f2;\n\
    add.u32 %r10, %r10, 256;\n\
    bra L_write;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Exact `qwen4_reference_math.md` Section 2.3 PLE dilated causal depthwise Conv1d (`k=4, d=3, state=9`)
/// + SiLU + residual add onto `hc_streams_row`.
pub const PLE_DILATED_CONV_ADD_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_ple_dilated_conv_add_f32(\n\
    .param .u64 param_hc_row,\n\
    .param .u64 param_v_flat_row,\n\
    .param .u64 param_v_tilde_row,\n\
    .param .u64 param_conv_w,\n\
    .param .u64 param_conv_state,\n\
    .param .u32 param_channels\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<6>;\n\
    .reg .b64 %rd<16>;\n\
    .reg .f32 %f<22>;\n\
\n\
    ld.param.u32 %r1, [param_channels];\n\
    mov.u32 %r2, %ctaid.x;\n\
    mov.u32 %r3, %ntid.x;\n\
    mov.u32 %r4, %tid.x;\n\
    mad.lo.u32 %r5, %r2, %r3, %r4;\n\
    setp.ge.u32 %p0, %r5, %r1;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_hc_row];\n\
    ld.param.u64 %rd2, [param_v_flat_row];\n\
    ld.param.u64 %rd3, [param_v_tilde_row];\n\
    ld.param.u64 %rd4, [param_conv_w];\n\
    ld.param.u64 %rd5, [param_conv_state];\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
\n\
    mul.wide.u32 %rd6, %r5, 4;\n\
    mul.wide.u32 %rd7, %r1, 4;\n\
    add.u64 %rd8, %rd5, %rd6;\n\
    ld.global.f32 %f0, [%rd8];\n\
    add.u64 %rd9, %rd8, %rd7;\n\
    ld.global.f32 %f1, [%rd9];\n\
    add.u64 %rd10, %rd9, %rd7;\n\
    ld.global.f32 %f2, [%rd10];\n\
    add.u64 %rd11, %rd10, %rd7;\n\
    ld.global.f32 %f3, [%rd11];\n\
    add.u64 %rd12, %rd11, %rd7;\n\
    ld.global.f32 %f4, [%rd12];\n\
    add.u64 %rd13, %rd12, %rd7;\n\
    ld.global.f32 %f5, [%rd13];\n\
    add.u64 %rd14, %rd13, %rd7;\n\
    ld.global.f32 %f6, [%rd14];\n\
    add.u64 %rd15, %rd14, %rd7;\n\
    ld.global.f32 %f7, [%rd15];\n\
    add.u64 %rd15, %rd15, %rd7;\n\
    ld.global.f32 %f8, [%rd15];\n\
\n\
    add.u64 %rd15, %rd3, %rd6;\n\
    ld.global.f32 %f9, [%rd15];\n\
\n\
    st.global.f32 [%rd8], %f1;\n\
    st.global.f32 [%rd9], %f2;\n\
    st.global.f32 [%rd10], %f3;\n\
    st.global.f32 [%rd11], %f4;\n\
    st.global.f32 [%rd12], %f5;\n\
    st.global.f32 [%rd13], %f6;\n\
    st.global.f32 [%rd14], %f7;\n\
    add.u64 %rd14, %rd14, %rd7;\n\
    st.global.f32 [%rd14], %f8;\n\
    add.u64 %rd14, %rd14, %rd7;\n\
    st.global.f32 [%rd14], %f9;\n\
\n\
    mul.wide.u32 %rd15, %r5, 16;\n\
    add.u64 %rd15, %rd4, %rd15;\n\
    ld.global.f32 %f10, [%rd15];\n\
    ld.global.f32 %f11, [%rd15+4];\n\
    ld.global.f32 %f12, [%rd15+8];\n\
    ld.global.f32 %f13, [%rd15+12];\n\
\n\
    mul.rn.f32 %f14, %f10, %f0;\n\
    fma.rn.f32 %f14, %f11, %f3, %f14;\n\
    fma.rn.f32 %f14, %f12, %f6, %f14;\n\
    fma.rn.f32 %f14, %f13, %f9, %f14;\n\
\n\
    mov.f32 %f15, 0f3F800000;\n\
    mov.f32 %f16, 0f3FB8AA3B;\n\
    mov.f32 %f17, 0fC2FC0000;\n\
    mov.f32 %f18, 0f42FC0000;\n\
    neg.f32 %f19, %f14;\n\
    mul.rn.f32 %f19, %f19, %f16;\n\
    max.f32 %f19, %f19, %f17;\n\
    min.f32 %f19, %f19, %f18;\n\
    ex2.approx.f32 %f19, %f19;\n\
    add.rn.f32 %f19, %f15, %f19;\n\
    div.rn.f32 %f19, %f14, %f19;\n\
\n\
    add.u64 %rd14, %rd2, %rd6;\n\
    ld.global.f32 %f20, [%rd14];\n\
    add.rn.f32 %f20, %f20, %f19;\n\
    add.u64 %rd15, %rd1, %rd6;\n\
    ld.global.f32 %f21, [%rd15];\n\
    add.rn.f32 %f21, %f21, %f20;\n\
    st.global.f32 [%rd15], %f21;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Zero `total_elems` `f32` elements on device (`~1 us` for `32 KiB`).
pub const ZERO_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_zero_f32(\n\
    .param .u64 param_dst,\n\
    .param .u32 param_len\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<6>;\n\
    .reg .b64 %rd<4>;\n\
    .reg .f32 %f<2>;\n\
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
    cvta.to.global.u64 %rd1, %rd1;\n\
    mul.wide.u32 %rd2, %r5, 4;\n\
    add.u64 %rd3, %rd1, %rd2;\n\
    mov.f32 %f1, 0f00000000;\n\
    st.global.f32 [%rd3], %f1;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Batched `M = 1..=4` FP32 GEMM (`out[m, row] = dot(W[row], X[m])`) reading each weight row ONCE
/// across all `M` tokens via 128-bit `ld.global.v4.f32` (`4x` less VRAM traffic & `4x` fewer launches).
pub const GEMM_F32_M4_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_gemm_f32_m4_f32(\n\
    .param .u64 param_weights,\n\
    .param .u64 param_x,\n\
    .param .u64 param_out,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_x_stride_elems,\n\
    .param .u32 param_out_stride_elems\n\
)\n\
{\n\
    .shared .align 4 .f32 s_warp[8];\n\
    .reg .pred %p<9>;\n\
    .reg .b32 %r<24>;\n\
    .reg .b64 %rd<22>;\n\
    .reg .f32 %f<24>;\n\
\n\
    mov.u32 %r4, %ntid.x;\n\
    shr.u32 %r8, %r4, 5;\n\
    and.b32 %r14, %r4, 31;\n\
    setp.eq.u32 %p0, %r8, 0;\n\
    @%p0 bra L_done;\n\
    setp.ne.u32 %p0, %r14, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r1, [param_rows];\n\
    ld.param.u32 %r2, [param_cols];\n\
    ld.param.u32 %r11, [param_m_width];\n\
    ld.param.u32 %r12, [param_x_stride_elems];\n\
    ld.param.u32 %r13, [param_out_stride_elems];\n\
    setp.eq.u32 %p0, %r11, 0;\n\
    @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r11, 4;\n\
    @%p0 bra L_done;\n\
\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u32 %r5, %ctaid.x;\n\
    shr.u32 %r6, %r3, 5;\n\
    and.b32 %r7, %r3, 31;\n\
\n\
    // Fast 256-thread 8-warp-per-(row, m) CTA path when `grid_x == rows * m_width && ntid.x == 256 && rows <= 32`.\n\
    mul.lo.u32 %r21, %r1, %r11;\n\
    mov.u32 %r22, %nctaid.x;\n\
    setp.eq.u32 %p8, %r22, %r21;\n\
    setp.eq.and.u32 %p8, %r4, 256, %p8;\n\
    setp.le.and.u32 %p8, %r1, 32, %p8;\n\
    @%p8 bra L_cta_per_rm;\n\
\n\
    mad.lo.u32 %r9, %r5, %r8, %r6;\n\
    setp.ge.u32 %p1, %r9, %r1;\n\
    @%p1 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_weights];\n\
    ld.param.u64 %rd2, [param_x];\n\
    ld.param.u64 %rd3, [param_out];\n\
    cvta.to.global.u64 %rd4, %rd1;\n\
    cvta.to.global.u64 %rd5, %rd2;\n\
    cvta.to.global.u64 %rd6, %rd3;\n\
\n\
    mul.wide.u32 %rd7, %r9, %r2;\n\
    shl.b64 %rd7, %rd7, 2;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
\n\
    mul.wide.u32 %rd14, %r12, 4;\n\
    add.u64 %rd15, %rd5, %rd14;\n\
    add.u64 %rd16, %rd15, %rd14;\n\
    add.u64 %rd17, %rd16, %rd14;\n\
\n\
    setp.ge.u32 %p2, %r11, 2;\n\
    setp.ge.u32 %p3, %r11, 3;\n\
    setp.ge.u32 %p4, %r11, 4;\n\
\n\
    mov.f32 %f1, 0f00000000;\n\
    mov.f32 %f2, 0f00000000;\n\
    mov.f32 %f3, 0f00000000;\n\
    mov.f32 %f4, 0f00000000;\n\
\n\
    or.b64 %rd13, %rd8, %rd5;\n\
    cvt.u32.u64 %r15, %rd13;\n\
    and.b32 %r16, %r2, 3;\n\
    and.b32 %r18, %r12, 3;\n\
    or.b32 %r15, %r15, %r16;\n\
    or.b32 %r15, %r15, %r18;\n\
    and.b32 %r15, %r15, 15;\n\
    setp.ne.u32 %p5, %r15, 0;\n\
    @%p5 bra L_scalar_entry;\n\
\n\
    shr.u32 %r17, %r2, 2;\n\
    mov.u32 %r10, %r7;\n\
L_v4_loop:\n\
    setp.ge.u32 %p6, %r10, %r17;\n\
    @%p6 bra L_reduce;\n\
    mul.wide.u32 %rd9, %r10, 16;\n\
    add.u64 %rd10, %rd8, %rd9;\n\
    ld.global.v4.f32 {%f6, %f7, %f8, %f9}, [%rd10];\n\
\n\
    add.u64 %rd11, %rd5, %rd9;\n\
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd11];\n\
    fma.rn.f32 %f1, %f6, %f10, %f1;\n\
    fma.rn.f32 %f1, %f7, %f11, %f1;\n\
    fma.rn.f32 %f1, %f8, %f12, %f1;\n\
    fma.rn.f32 %f1, %f9, %f13, %f1;\n\
\n\
    @!%p2 bra L_v4_next;\n\
    add.u64 %rd11, %rd15, %rd9;\n\
    ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd11];\n\
    fma.rn.f32 %f2, %f6, %f14, %f2;\n\
    fma.rn.f32 %f2, %f7, %f15, %f2;\n\
    fma.rn.f32 %f2, %f8, %f16, %f2;\n\
    fma.rn.f32 %f2, %f9, %f17, %f2;\n\
\n\
    @!%p3 bra L_v4_next;\n\
    add.u64 %rd11, %rd16, %rd9;\n\
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd11];\n\
    fma.rn.f32 %f3, %f6, %f10, %f3;\n\
    fma.rn.f32 %f3, %f7, %f11, %f3;\n\
    fma.rn.f32 %f3, %f8, %f12, %f3;\n\
    fma.rn.f32 %f3, %f9, %f13, %f3;\n\
\n\
    @!%p4 bra L_v4_next;\n\
    add.u64 %rd11, %rd17, %rd9;\n\
    ld.global.nc.v4.f32 {%f14, %f15, %f16, %f17}, [%rd11];\n\
    fma.rn.f32 %f4, %f6, %f14, %f4;\n\
    fma.rn.f32 %f4, %f7, %f15, %f4;\n\
    fma.rn.f32 %f4, %f8, %f16, %f4;\n\
    fma.rn.f32 %f4, %f9, %f17, %f4;\n\
\n\
L_v4_next:\n\
    add.u32 %r10, %r10, 32;\n\
    bra L_v4_loop;\n\
\n\
L_scalar_entry:\n\
    mov.u32 %r10, %r7;\n\
L_scalar_loop:\n\
    setp.ge.u32 %p6, %r10, %r2;\n\
    @%p6 bra L_reduce;\n\
    mul.wide.u32 %rd9, %r10, 4;\n\
    add.u64 %rd10, %rd8, %rd9;\n\
    ld.global.f32 %f6, [%rd10];\n\
    add.u64 %rd11, %rd5, %rd9;\n\
    ld.global.f32 %f10, [%rd11];\n\
    fma.rn.f32 %f1, %f6, %f10, %f1;\n\
    @!%p2 bra L_scalar_next;\n\
    add.u64 %rd11, %rd15, %rd9;\n\
    ld.global.f32 %f11, [%rd11];\n\
    fma.rn.f32 %f2, %f6, %f11, %f2;\n\
    @!%p3 bra L_scalar_next;\n\
    add.u64 %rd11, %rd16, %rd9;\n\
    ld.global.f32 %f12, [%rd11];\n\
    fma.rn.f32 %f3, %f6, %f12, %f3;\n\
    @!%p4 bra L_scalar_next;\n\
    add.u64 %rd11, %rd17, %rd9;\n\
    ld.global.f32 %f13, [%rd11];\n\
    fma.rn.f32 %f4, %f6, %f13, %f4;\n\
L_scalar_next:\n\
    add.u32 %r10, %r10, 32;\n\
    bra L_scalar_loop;\n\
\n\
L_reduce:\n\
    mov.b32 %r19, %f1;\n\
    shfl.sync.bfly.b32 %r20, %r19, 16, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f1, %f1, %f18;\n\
    mov.b32 %r19, %f1;\n\
    shfl.sync.bfly.b32 %r20, %r19, 8, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f1, %f1, %f18;\n\
    mov.b32 %r19, %f1;\n\
    shfl.sync.bfly.b32 %r20, %r19, 4, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f1, %f1, %f18;\n\
    mov.b32 %r19, %f1;\n\
    shfl.sync.bfly.b32 %r20, %r19, 2, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f1, %f1, %f18;\n\
    mov.b32 %r19, %f1;\n\
    shfl.sync.bfly.b32 %r20, %r19, 1, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f1, %f1, %f18;\n\
\n\
    @!%p2 bra L_store;\n\
    mov.b32 %r19, %f2;\n\
    shfl.sync.bfly.b32 %r20, %r19, 16, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f2, %f2, %f18;\n\
    mov.b32 %r19, %f2;\n\
    shfl.sync.bfly.b32 %r20, %r19, 8, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f2, %f2, %f18;\n\
    mov.b32 %r19, %f2;\n\
    shfl.sync.bfly.b32 %r20, %r19, 4, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f2, %f2, %f18;\n\
    mov.b32 %r19, %f2;\n\
    shfl.sync.bfly.b32 %r20, %r19, 2, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f2, %f2, %f18;\n\
    mov.b32 %r19, %f2;\n\
    shfl.sync.bfly.b32 %r20, %r19, 1, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f2, %f2, %f18;\n\
\n\
    @!%p3 bra L_store;\n\
    mov.b32 %r19, %f3;\n\
    shfl.sync.bfly.b32 %r20, %r19, 16, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f3, %f3, %f18;\n\
    mov.b32 %r19, %f3;\n\
    shfl.sync.bfly.b32 %r20, %r19, 8, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f3, %f3, %f18;\n\
    mov.b32 %r19, %f3;\n\
    shfl.sync.bfly.b32 %r20, %r19, 4, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f3, %f3, %f18;\n\
    mov.b32 %r19, %f3;\n\
    shfl.sync.bfly.b32 %r20, %r19, 2, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f3, %f3, %f18;\n\
    mov.b32 %r19, %f3;\n\
    shfl.sync.bfly.b32 %r20, %r19, 1, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f3, %f3, %f18;\n\
\n\
    @!%p4 bra L_store;\n\
    mov.b32 %r19, %f4;\n\
    shfl.sync.bfly.b32 %r20, %r19, 16, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f4, %f4, %f18;\n\
    mov.b32 %r19, %f4;\n\
    shfl.sync.bfly.b32 %r20, %r19, 8, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f4, %f4, %f18;\n\
    mov.b32 %r19, %f4;\n\
    shfl.sync.bfly.b32 %r20, %r19, 4, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f4, %f4, %f18;\n\
    mov.b32 %r19, %f4;\n\
    shfl.sync.bfly.b32 %r20, %r19, 2, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f4, %f4, %f18;\n\
    mov.b32 %r19, %f4;\n\
    shfl.sync.bfly.b32 %r20, %r19, 1, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f4, %f4, %f18;\n\
\n\
L_store:\n\
    setp.ne.u32 %p7, %r7, 0;\n\
    @%p7 bra L_done;\n\
    mul.wide.u32 %rd18, %r9, 4;\n\
    mul.wide.u32 %rd19, %r13, 4;\n\
    add.u64 %rd20, %rd6, %rd18;\n\
    st.global.f32 [%rd20], %f1;\n\
    @!%p2 bra L_done;\n\
    add.u64 %rd20, %rd20, %rd19;\n\
    st.global.f32 [%rd20], %f2;\n\
    @!%p3 bra L_done;\n\
    add.u64 %rd20, %rd20, %rd19;\n\
    st.global.f32 [%rd20], %f3;\n\
    @!%p4 bra L_done;\n\
    add.u64 %rd20, %rd20, %rd19;\n\
    st.global.f32 [%rd20], %f4;\n\
    bra L_done;\n\
\n\
L_cta_per_rm:\n\
    setp.ge.u32 %p0, %r5, %r21;\n\
    @%p0 bra L_done;\n\
    div.u32 %r9, %r5, %r11;\n\
    rem.u32 %r23, %r5, %r11;\n\
    ld.param.u64 %rd1, [param_weights];\n\
    ld.param.u64 %rd2, [param_x];\n\
    ld.param.u64 %rd3, [param_out];\n\
    cvta.to.global.u64 %rd4, %rd1;\n\
    cvta.to.global.u64 %rd5, %rd2;\n\
    cvta.to.global.u64 %rd6, %rd3;\n\
    mul.wide.u32 %rd7, %r9, %r2;\n\
    shl.b64 %rd7, %rd7, 2;\n\
    add.u64 %rd8, %rd4, %rd7;\n\
    mul.wide.u32 %rd14, %r23, %r12;\n\
    shl.b64 %rd14, %rd14, 2;\n\
    add.u64 %rd5, %rd5, %rd14;\n\
    mov.f32 %f1, 0f00000000;\n\
    or.b64 %rd13, %rd8, %rd5;\n\
    cvt.u32.u64 %r15, %rd13;\n\
    and.b32 %r16, %r2, 3;\n\
    or.b32 %r15, %r15, %r16;\n\
    and.b32 %r15, %r15, 15;\n\
    setp.ne.u32 %p5, %r15, 0;\n\
    @%p5 bra L_cta_scalar;\n\
    shr.u32 %r17, %r2, 2;\n\
    mov.u32 %r10, %r3;\n\
L_cta_v4:\n\
    setp.ge.u32 %p6, %r10, %r17;\n\
    @%p6 bra L_cta_red;\n\
    mul.wide.u32 %rd9, %r10, 16;\n\
    add.u64 %rd10, %rd8, %rd9;\n\
    ld.global.v4.f32 {%f6, %f7, %f8, %f9}, [%rd10];\n\
    add.u64 %rd11, %rd5, %rd9;\n\
    ld.global.nc.v4.f32 {%f10, %f11, %f12, %f13}, [%rd11];\n\
    fma.rn.f32 %f1, %f6, %f10, %f1;\n\
    fma.rn.f32 %f1, %f7, %f11, %f1;\n\
    fma.rn.f32 %f1, %f8, %f12, %f1;\n\
    fma.rn.f32 %f1, %f9, %f13, %f1;\n\
    add.u32 %r10, %r10, 256;\n\
    bra L_cta_v4;\n\
L_cta_scalar:\n\
    mov.u32 %r10, %r3;\n\
L_cta_sc_loop:\n\
    setp.ge.u32 %p6, %r10, %r2;\n\
    @%p6 bra L_cta_red;\n\
    mul.wide.u32 %rd9, %r10, 4;\n\
    add.u64 %rd10, %rd8, %rd9;\n\
    ld.global.f32 %f6, [%rd10];\n\
    add.u64 %rd11, %rd5, %rd9;\n\
    ld.global.f32 %f10, [%rd11];\n\
    fma.rn.f32 %f1, %f6, %f10, %f1;\n\
    add.u32 %r10, %r10, 256;\n\
    bra L_cta_sc_loop;\n\
L_cta_red:\n\
    mov.b32 %r19, %f1;\n\
    shfl.sync.bfly.b32 %r20, %r19, 16, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f1, %f1, %f18;\n\
    mov.b32 %r19, %f1;\n\
    shfl.sync.bfly.b32 %r20, %r19, 8, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f1, %f1, %f18;\n\
    mov.b32 %r19, %f1;\n\
    shfl.sync.bfly.b32 %r20, %r19, 4, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f1, %f1, %f18;\n\
    mov.b32 %r19, %f1;\n\
    shfl.sync.bfly.b32 %r20, %r19, 2, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f1, %f1, %f18;\n\
    mov.b32 %r19, %f1;\n\
    shfl.sync.bfly.b32 %r20, %r19, 1, 31, 0xffffffff;\n\
    mov.b32 %f18, %r20;\n\
    add.rn.f32 %f1, %f1, %f18;\n\
    mov.u64 %rd18, s_warp;\n\
    setp.eq.u32 %p7, %r7, 0;\n\
    @!%p7 bra L_cta_sync;\n\
    mul.wide.u32 %rd19, %r6, 4;\n\
    add.u64 %rd20, %rd18, %rd19;\n\
    st.shared.f32 [%rd20], %f1;\n\
L_cta_sync:\n\
    bar.sync 0;\n\
    setp.ne.u32 %p7, %r3, 0;\n\
    @%p7 bra L_done;\n\
    ld.shared.f32 %f1, [%rd18];\n\
    ld.shared.f32 %f2, [%rd18+4];\n\
    ld.shared.f32 %f3, [%rd18+8];\n\
    ld.shared.f32 %f4, [%rd18+12];\n\
    add.rn.f32 %f1, %f1, %f2;\n\
    add.rn.f32 %f3, %f3, %f4;\n\
    add.rn.f32 %f1, %f1, %f3;\n\
    ld.shared.f32 %f2, [%rd18+16];\n\
    ld.shared.f32 %f3, [%rd18+20];\n\
    ld.shared.f32 %f4, [%rd18+24];\n\
    ld.shared.f32 %f6, [%rd18+28];\n\
    add.rn.f32 %f2, %f2, %f3;\n\
    add.rn.f32 %f4, %f4, %f6;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    add.rn.f32 %f1, %f1, %f2;\n\
    mad.lo.u32 %r19, %r23, %r13, %r9;\n\
    mul.wide.u32 %rd19, %r19, 4;\n\
    add.u64 %rd20, %rd6, %rd19;\n\
    st.global.f32 [%rd20], %f1;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hot_kernels::{
        load_builtin_hot_kernels, GpuAttentionOp, GpuLayerBlockConfig, GpuResidualOp,
    };
    use crate::sim::SimHotCortex;
    use saebyeok_core::forward_oracle::{
        quantize_matrix_symmetric_i8, quantize_row_symmetric_i8,
    };

    fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn u32_to_le_bytes(vals: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn le_bytes_to_u32(bytes: &[u8]) -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn upload_f32(cortex: &mut dyn HotCortexPort, vals: &[f32]) -> DeviceBufferId {
        let bytes = f32_to_le_bytes(vals);
        let id = cortex.alloc_device_buffer(bytes.len()).expect("alloc f32");
        cortex.upload_device_buffer(id, 0, &bytes).expect("upload f32");
        id
    }

    fn download_f32(cortex: &mut dyn HotCortexPort, id: DeviceBufferId, len: usize) -> Vec<f32> {
        let mut raw = vec![0u8; len * 4];
        cortex.download_device_buffer(id, 0, &mut raw).expect("download f32");
        le_bytes_to_f32(&raw)
    }

    fn upload_u32(cortex: &mut dyn HotCortexPort, vals: &[u32]) -> DeviceBufferId {
        let bytes = u32_to_le_bytes(vals);
        let id = cortex.alloc_device_buffer(bytes.len()).expect("alloc u32");
        cortex.upload_device_buffer(id, 0, &bytes).expect("upload u32");
        id
    }

    fn download_u32(cortex: &mut dyn HotCortexPort, id: DeviceBufferId, len: usize) -> Vec<u32> {
        let mut raw = vec![0u8; len * 4];
        cortex.download_device_buffer(id, 0, &mut raw).expect("download u32");
        le_bytes_to_u32(&raw)
    }

    fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let raw = ((i.wrapping_mul(37).wrapping_add(seed * 101)) % 199) as i32 - 99;
                (raw as f32) * scale
            })
            .collect()
    }

    #[test]
    fn test_composable_ptx_hex_constants_and_block_config_presets() {
        assert_eq!((2.0f32).to_bits(), 0x4000_0000);
        assert_eq!((-1.0f32).to_bits(), 0xBF80_0000);
        assert_eq!((-2.0f32).to_bits(), 0xC000_0000);
        assert_eq!((0.044_715f32).to_bits(), 0x3D37_2713);
        assert_eq!(
            ((2.0f64 / core::f64::consts::PI).sqrt() as f32).to_bits(),
            0x3F4C_422A
        );
        assert_eq!((-2.0f32 * core::f32::consts::LOG2_E).to_bits(), 0xC038_AA3B);
        assert_eq!(dense_ffn_elastic_headroom_bytes(), 64 * 1024 * 1024);

        let q36_dn = GpuLayerBlockConfig::qwen36_layer(0, 4);
        assert_eq!(q36_dn.attention, GpuAttentionOp::GatedDeltaNet);
        assert_eq!(q36_dn.residual, GpuResidualOp::Standard);
        assert_eq!(q36_dn.ffn, GpuFfnOp::SparseMoe);
        assert!(!q36_dn.zero_centered_rms_norm);
        assert!(q36_dn.is_qwen36_fast_path());

        let q36_gqa = GpuLayerBlockConfig::qwen36_layer(3, 4);
        assert_eq!(q36_gqa.attention, GpuAttentionOp::Gqa);
        assert!(q36_gqa.is_qwen36_fast_path());

        let q4_dn = GpuLayerBlockConfig::qwen4_layer(0, 4);
        assert_eq!(q4_dn.attention, GpuAttentionOp::GatedDeltaNet);
        assert_eq!(q4_dn.residual, GpuResidualOp::HyperConnection4);
        assert_eq!(q4_dn.ffn, GpuFfnOp::SparseMoe);
        assert!(q4_dn.zero_centered_rms_norm);
        assert_eq!(q4_dn.hc_count, 4);
        assert_eq!(q4_dn.hc_lowrank, 256);
        assert!(!q4_dn.is_qwen36_fast_path());

        let q4_qsa = GpuLayerBlockConfig::qwen4_layer(3, 4);
        assert_eq!(q4_qsa.attention, GpuAttentionOp::Qsa);
        assert_eq!(q4_qsa.qsa_indexer_budget, 2048);
        assert_eq!(q4_qsa.qsa_compress_ratio, 4);

        let q4_mtp = GpuLayerBlockConfig::qwen4_mtp_layer();
        assert_eq!(q4_mtp.attention, GpuAttentionOp::Qsa);
        assert_eq!(q4_mtp.residual, GpuResidualOp::HyperConnection4);
        assert_eq!(q4_mtp.ffn, GpuFfnOp::SparseMoe);

        let dense_llama = GpuLayerBlockConfig::dense_gqa_swiglu();
        assert_eq!(dense_llama.attention, GpuAttentionOp::Gqa);
        assert_eq!(dense_llama.ffn, GpuFfnOp::DenseSwiGlu);
        assert!(!dense_llama.zero_centered_rms_norm);

        let dense_gemma = GpuLayerBlockConfig::dense_gqa_geglu_gemma();
        assert_eq!(dense_gemma.attention, GpuAttentionOp::Gqa);
        assert_eq!(dense_gemma.ffn, GpuFfnOp::DenseGeGlu);
        assert!(dense_gemma.zero_centered_rms_norm);
    }

    #[test]
    fn test_dense_swiglu_and_geglu_ptx_sim_and_fused_i8_ffn_parity() {
        let mut cortex = SimHotCortex::default();
        load_builtin_hot_kernels(&mut cortex).expect("load builtin kernels");

        // 1. Standalone `saebyeok_geglu_f32` vs exact tanh-GELU definition.
        let gate_vals = [-6.0f32, -2.5, -1.0, -0.25, 0.0, 0.25, 1.0, 2.5, 6.0];
        let up_vals = [1.2f32, -0.8, 0.5, 2.0, -1.5, 0.75, -0.4, 1.1, 0.9];
        let b_gate = upload_f32(&mut cortex, &gate_vals);
        let b_up = upload_f32(&mut cortex, &up_vals);
        let b_out = cortex.alloc_device_buffer(gate_vals.len() * 4).unwrap();
        let geglu_spec = KernelLaunchSpec::single_layer_1d(BUILTIN_GEGLU_F32_MODULE_ID, 1, 32, 0);
        cortex
            .launch_kernel_with_args(
                &geglu_spec,
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: b_gate,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: b_up,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: b_out,
                        byte_offset: 0,
                    },
                    KernelArg::U32(gate_vals.len() as u32),
                ],
            )
            .expect("launch saebyeok_geglu_f32");
        let got_geglu = download_f32(&mut cortex, b_out, gate_vals.len());
        let sqrt_2_over_pi = (2.0f32 / core::f32::consts::PI).sqrt();
        for i in 0..gate_vals.len() {
            let x = gate_vals[i];
            let expected =
                0.5 * x * (1.0 + (sqrt_2_over_pi * (x + 0.044_715 * x * x * x)).tanh()) * up_vals[i];
            assert!(
                (got_geglu[i] - expected).abs() < 1e-5,
                "geglu[{i}] got={} expected={}",
                got_geglu[i],
                expected
            );
        }

        // 2. Full `launch_dense_ffn_i8_step` for BOTH `DenseSwiGlu` and `DenseGeGlu`,
        // testing both 16B-aligned (h_dim=64) and non-16B-aligned (h_dim=20) shapes.
        for &(h_dim, i_dim) in &[(64usize, 96usize), (20usize, 28usize)] {
            let hidden_init = det_vec(h_dim, 1, 0.02);
            let norm_in = det_vec(h_dim, 2, 0.03);
            let gate_f32 = det_vec(i_dim * h_dim, 3, 0.015);
            let up_f32 = det_vec(i_dim * h_dim, 4, 0.015);
            let down_f32 = det_vec(h_dim * i_dim, 5, 0.015);

            let (gate_q, gate_s) = quantize_matrix_symmetric_i8(&gate_f32, i_dim, h_dim);
            let (up_q, up_s) = quantize_matrix_symmetric_i8(&up_f32, i_dim, h_dim);
            let (down_q, down_s) = quantize_matrix_symmetric_i8(&down_f32, h_dim, i_dim);

            let b_gw = cortex.alloc_device_buffer(gate_q.len()).unwrap();
            let b_uw = cortex.alloc_device_buffer(up_q.len()).unwrap();
            let b_dw = cortex.alloc_device_buffer(down_q.len()).unwrap();
            let g_bytes: Vec<u8> = gate_q.iter().map(|&v| v as u8).collect();
            let u_bytes: Vec<u8> = up_q.iter().map(|&v| v as u8).collect();
            let d_bytes: Vec<u8> = down_q.iter().map(|&v| v as u8).collect();
            cortex.upload_device_buffer(b_gw, 0, &g_bytes).unwrap();
            cortex.upload_device_buffer(b_uw, 0, &u_bytes).unwrap();
            cortex.upload_device_buffer(b_dw, 0, &d_bytes).unwrap();
            let b_gs = upload_f32(&mut cortex, &gate_s);
            let b_us = upload_f32(&mut cortex, &up_s);
            let b_ds = upload_f32(&mut cortex, &down_s);
            let b_norm = upload_f32(&mut cortex, &norm_in);
            let b_xi8 = cortex.alloc_device_buffer(h_dim).unwrap();
            let b_xs = cortex.alloc_device_buffer(4).unwrap();
            let b_act = cortex.alloc_device_buffer(i_dim * 4).unwrap();
            let b_ai8 = cortex.alloc_device_buffer(i_dim).unwrap();
            let b_as = cortex.alloc_device_buffer(4).unwrap();
            let b_ffn_out = cortex.alloc_device_buffer(h_dim * 4).unwrap();

            for ffn_op in [GpuFfnOp::DenseSwiGlu, GpuFfnOp::DenseGeGlu] {
                let b_hidden = upload_f32(&mut cortex, &hidden_init);
                launch_dense_ffn_i8_step(
                    &mut cortex,
                    ffn_op,
                    b_hidden,
                    b_norm,
                    b_gw,
                    b_gs,
                    b_uw,
                    b_us,
                    b_dw,
                    b_ds,
                    b_xi8,
                    b_xs,
                    b_act,
                    b_ai8,
                    b_as,
                    b_ffn_out,
                    h_dim as u32,
                    i_dim as u32,
                )
                .expect("dense ffn step");

                let got_hidden = download_f32(&mut cortex, b_hidden, h_dim);

                // Exact CPU quantized golden reference.
                let mut x_q = vec![0i8; h_dim];
                let x_scale = quantize_row_symmetric_i8(&norm_in, &mut x_q);
                let mut act_ref = vec![0.0f32; i_dim];
                for r in 0..i_dim {
                    let mut ag = 0i32;
                    let mut au = 0i32;
                    for c in 0..h_dim {
                        ag += i32::from(gate_q[r * h_dim + c]) * i32::from(x_q[c]);
                        au += i32::from(up_q[r * h_dim + c]) * i32::from(x_q[c]);
                    }
                    let gv = (ag as f32) * (gate_s[r] * x_scale);
                    let uv = (au as f32) * (up_s[r] * x_scale);
                    act_ref[r] = match ffn_op {
                        GpuFfnOp::DenseSwiGlu => silu_f32(gv) * uv,
                        GpuFfnOp::DenseGeGlu => gelu_tanh_f32(gv) * uv,
                        GpuFfnOp::SparseMoe => unreachable!(),
                    };
                }
                let mut act_q = vec![0i8; i_dim];
                let act_scale = quantize_row_symmetric_i8(&act_ref, &mut act_q);
                for r in 0..h_dim {
                    let mut ad = 0i32;
                    for c in 0..i_dim {
                        ad += i32::from(down_q[r * i_dim + c]) * i32::from(act_q[c]);
                    }
                    let expected = hidden_init[r] + (ad as f32) * (down_s[r] * act_scale);
                    assert!(
                        (got_hidden[r] - expected).abs() < 1e-5,
                        "{ffn_op:?} ({h_dim}x{i_dim}) row {r}: got={} expected={}",
                        got_hidden[r],
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn test_hc4_pre_mix_post_inject_and_final_collapse_parity_vs_qwen4_math() {
        let mut cortex = SimHotCortex::default();
        load_builtin_hot_kernels(&mut cortex).expect("load builtin kernels");

        let hc_count = 4usize;
        let hidden_dim = 64usize;
        let lowrank = 16usize;
        let total_dim = hc_count * hidden_dim;
        let eps = 1e-6f32;

        let h_in = det_vec(total_dim, 10, 0.05);
        let hc_norm_w = det_vec(total_dim, 11, 0.02);
        let w_down = det_vec(lowrank * total_dim, 12, 0.01);
        let w_up = det_vec(total_dim * lowrank, 13, 0.01);
        let w_inject = det_vec(hc_count * total_dim, 14, 0.002);
        let y_sub = det_vec(hidden_dim, 15, 0.04);

        let b_norm_w = upload_f32(&mut cortex, &hc_norm_w);
        let b_down = upload_f32(&mut cortex, &w_down);
        let b_up = upload_f32(&mut cortex, &w_up);
        let b_inj = upload_f32(&mut cortex, &w_inject);
        let b_y_sub = upload_f32(&mut cortex, &y_sub);
        let b_scratch = cortex
            .alloc_device_buffer((total_dim + lowrank) * 4)
            .unwrap();
        let b_x_mixed = cortex.alloc_device_buffer(hidden_dim * 4).unwrap();
        let b_alpha = cortex.alloc_device_buffer(hc_count * 4).unwrap();

        for zero_centered in [true, false] {
            let b_h = upload_f32(&mut cortex, &h_in);
            launch_hc4_pre_mix_f32(
                &mut cortex,
                b_h,
                b_norm_w,
                b_down,
                b_up,
                b_inj,
                b_scratch,
                b_x_mixed,
                b_alpha,
                hc_count as u32,
                hidden_dim as u32,
                lowrank as u32,
                eps,
                zero_centered,
            )
            .expect("launch hc4_pre_mix");

            let got_x = download_f32(&mut cortex, b_x_mixed, hidden_dim);
            let got_alpha = download_f32(&mut cortex, b_alpha, hc_count);
            let (ref_x, ref_alpha) = hc4_pre_mix_reference_f32(
                &h_in,
                &hc_norm_w,
                &w_down,
                &w_up,
                Some(&w_inject),
                hc_count,
                hidden_dim,
                lowrank,
                eps,
                zero_centered,
            );

            for i in 0..hidden_dim {
                assert!(
                    (got_x[i] - ref_x[i]).abs() < 1e-5,
                    "hc4 x_mixed[{i}] (zc={zero_centered}) got={} ref={}",
                    got_x[i],
                    ref_x[i]
                );
            }
            for c in 0..hc_count {
                assert!(
                    (got_alpha[c] - ref_alpha[c]).abs() < 1e-5,
                    "hc4 alpha[{c}] (zc={zero_centered}) got={} ref={}",
                    got_alpha[c],
                    ref_alpha[c]
                );
                // Verify alpha lies in (0, 2) due to `2 * sigmoid(...)` law.
                assert!(got_alpha[c] > 0.0 && got_alpha[c] < 2.0);
            }

            // In-place post-sublayer residual stream update (`0` CPU round-trip).
            launch_hc4_post_inject_f32(
                &mut cortex,
                b_h,
                b_y_sub,
                b_alpha,
                b_h,
                hc_count as u32,
                hidden_dim as u32,
            )
            .expect("launch hc4_post_inject in-place");
            let got_h_next = download_f32(&mut cortex, b_h, total_dim);
            let ref_h_next =
                hc4_post_inject_reference_f32(&h_in, &y_sub, &ref_alpha, hc_count, hidden_dim);
            for j in 0..total_dim {
                assert!(
                    (got_h_next[j] - ref_h_next[j]).abs() < 1e-5,
                    "hc4 h_next[{j}] got={} ref={}",
                    got_h_next[j],
                    ref_h_next[j]
                );
            }

            // Final `hyper_connection_mixer` collapse `4xH -> H` before `lm_head` (`use_combine = false`).
            let b_final_h = cortex.alloc_device_buffer(hidden_dim * 4).unwrap();
            launch_hc4_final_collapse_f32(
                &mut cortex,
                b_h,
                b_norm_w,
                b_down,
                b_up,
                b_scratch,
                b_final_h,
                hc_count as u32,
                hidden_dim as u32,
                lowrank as u32,
                eps,
                zero_centered,
            )
            .expect("launch hc4_final_collapse");
            let got_collapsed = download_f32(&mut cortex, b_final_h, hidden_dim);
            let (ref_collapsed, ref_empty_alpha) = hc4_pre_mix_reference_f32(
                &ref_h_next,
                &hc_norm_w,
                &w_down,
                &w_up,
                None,
                hc_count,
                hidden_dim,
                lowrank,
                eps,
                zero_centered,
            );
            assert!(ref_empty_alpha.is_empty());
            for i in 0..hidden_dim {
                assert!(
                    (got_collapsed[i] - ref_collapsed[i]).abs() < 1e-5,
                    "hc4 collapse[{i}] got={} ref={}",
                    got_collapsed[i],
                    ref_collapsed[i]
                );
            }
        }
    }

    #[test]
    fn test_qsa_indexer_topk_exact_le_budget_and_bounded_gt_budget() {
        let mut cortex = SimHotCortex::default();
        load_builtin_hot_kernels(&mut cortex).expect("load builtin kernels");

        let n_heads = DEFAULT_QSA_INDEXER_HEADS as usize;
        let head_dim = DEFAULT_QSA_INDEXER_HEAD_DIM as usize;
        let compress = DEFAULT_QSA_COMPRESS_RATIO as usize;
        let budget = DEFAULT_QSA_INDEXER_BUDGET as usize;

        // 1. Short-circuit exactness for `seq_len <= budget` (`L = 1, 64, 2048`):
        // even with dummy `k_blocks` and `scores_scratch` buffers of 4 bytes, output MUST be
        // exact `0..seq_len` with zero approximation.
        let q_idx = det_vec(n_heads * head_dim, 20, 0.05);
        let b_q = upload_f32(&mut cortex, &q_idx);
        let b_dummy_k = cortex.alloc_device_buffer(4).unwrap();
        let b_dummy_s = cortex.alloc_device_buffer(4).unwrap();
        let b_out_idx = cortex.alloc_device_buffer((budget + compress) * 4).unwrap();
        let b_out_cnt = cortex.alloc_device_buffer(4).unwrap();

        for &seq_len in &[1usize, 64, 2047, 2048] {
            launch_qsa_indexer_topk_f32(
                &mut cortex,
                b_q,
                b_dummy_k,
                b_dummy_s,
                b_out_idx,
                b_out_cnt,
                seq_len as u32,
                n_heads as u32,
                head_dim as u32,
                compress as u32,
                budget as u32,
            )
            .expect("launch qsa exact short-circuit");
            let cnt = download_u32(&mut cortex, b_out_cnt, 1)[0] as usize;
            assert_eq!(cnt, seq_len);
            let idxs = download_u32(&mut cortex, b_out_idx, cnt);
            let expected: Vec<u32> = (0..seq_len as u32).collect();
            assert_eq!(idxs, expected);
        }

        // 2. Sparse bounded path (`seq_len = 2307 > 2048`: `576` complete 4-token blocks + `3` tail tokens).
        // Verify exact Top-`512` blocks (`2048` tokens) + `3` tail tokens = `2051` bounded KV indices.
        let seq_len = 2307usize;
        let num_blocks = seq_len / compress; // 576
        let mut k_blocks = det_vec(num_blocks * head_dim, 21, 0.02);
        // Inject a strong match on block 555 and a tie on blocks 10 and 20, plus NaN in block 7.
        for d in 0..head_dim {
            k_blocks[555 * head_dim + d] = q_idx[d] * 10.0;
            k_blocks[10 * head_dim + d] = q_idx[d] * 5.0;
            k_blocks[20 * head_dim + d] = q_idx[d] * 5.0;
        }
        k_blocks[7 * head_dim] = f32::NAN;

        let b_k_blocks = upload_f32(&mut cortex, &k_blocks);
        let b_scores = cortex.alloc_device_buffer(num_blocks * 4).unwrap();

        launch_qsa_indexer_topk_f32(
            &mut cortex,
            b_q,
            b_k_blocks,
            b_scores,
            b_out_idx,
            b_out_cnt,
            seq_len as u32,
            n_heads as u32,
            head_dim as u32,
            compress as u32,
            budget as u32,
        )
        .expect("launch qsa sparse bounded");

        let cnt = download_u32(&mut cortex, b_out_cnt, 1)[0] as usize;
        assert_eq!(cnt, budget + (seq_len % compress));
        assert!(cnt <= budget + compress - 1);
        let got_idxs = download_u32(&mut cortex, b_out_idx, cnt);
        let ref_idxs = qsa_indexer_topk_reference_f32(
            &q_idx, &k_blocks, seq_len, n_heads, head_dim, compress, budget,
        );
        assert_eq!(got_idxs, ref_idxs);
        // Top-1 block must be block 555 (`2220..2224`), followed by lowest-index tie winner block 10 before block 20.
        assert_eq!(&got_idxs[0..4], &[2220, 2221, 2222, 2223]);
        let pos_blk10 = got_idxs.iter().position(|&t| t == 40).expect("blk 10 selected");
        let pos_blk20 = got_idxs.iter().position(|&t| t == 80).expect("blk 20 selected");
        assert!(pos_blk10 < pos_blk20, "lowest block index must break ties");
        // Tail tokens `[2304, 2305, 2306]` must be appended at the end.
        assert_eq!(&got_idxs[cnt - 3..cnt], &[2304, 2305, 2306]);

        // 3. Verify `qsa_compress_k_block_f32` mean-pool + GemmaRMSNorm + block-start PartialRoPE.
        let k_raw = det_vec(compress * head_dim, 22, 0.05);
        let k_ln_w = vec![0.0f32; head_dim];
        let cos_0 = vec![1.0f32; 32];
        let sin_0 = vec![0.0f32; 32];
        let compressed = qsa_compress_k_block_f32(
            &k_raw, &k_ln_w, &cos_0, &sin_0, compress, head_dim, 64, 1e-6, true,
        );
        assert_eq!(compressed.len(), head_dim);
        let rms_sq: f32 = compressed.iter().map(|v| v * v).sum::<f32>() / (head_dim as f32);
        assert!((rms_sq - 1.0).abs() < 1e-3, "unit RMS expected, got {rms_sq}");
    }

    #[test]
    fn test_dp4a_lm_head_shortlist_argmax_16k_parity_and_lossless_fallback() {
        let mut cortex = SimHotCortex::default();
        load_builtin_hot_kernels(&mut cortex).expect("load builtin kernels");

        // Build a resident `lm_head` with `vocab_size = 20_000`, `shortlist_len = 16_384`, `cols = 64`
        // (exercises exact `16K` shortlist scale cleanly in milliseconds).
        let vocab_size = 20_000usize;
        let shortlist_len = DEFAULT_LM_HEAD_SHORTLIST_ROWS as usize;
        let cols = 64usize;

        let mut weights_i8 = vec![0i8; vocab_size * cols];
        for r in 0..vocab_size {
            for c in 0..cols {
                weights_i8[r * cols + c] =
                    (((r.wrapping_mul(17).wrapping_add(c * 13)) % 121) as i32 - 60) as i8;
            }
        }
        let mut row_scales: Vec<f32> = (0..vocab_size)
            .map(|r| 0.005 * (1.0 + (r % 19) as f32 * 0.05))
            .collect();

        // Force a deterministic winner inside the shortlist (tok_id = 17_777) AND a tie with
        // higher tok_id = 18_888 to verify strict lowest-`vocab_id` tie-breaking.
        let mut act_i8 = vec![0i8; cols];
        for (c, slot) in act_i8.iter_mut().enumerate() {
            *slot = if c % 2 == 0 { 10 } else { -10 };
        }
        for c in 0..cols {
            let v = if c % 2 == 0 { 120i8 } else { -120i8 };
            weights_i8[17_777 * cols + c] = v;
            weights_i8[18_888 * cols + c] = v;
            // Rare token OUTSIDE shortlist with an even higher logit (`19_999`):
            // target verification on full vocab catches this for 100% lossless greedy parity!
            weights_i8[19_999 * cols + c] = if c % 2 == 0 { 127 } else { -127 };
        }
        row_scales[17_777] = 0.05;
        row_scales[18_888] = 0.05;
        row_scales[19_999] = 0.06;
        let act_scale = 0.025f32;

        // Build `16,384`-entry hot-vocab shortlist placing `18_888` BEFORE `17_777` (to prove tie
        // breaks on lowest `vocab_id`, not shortlist position) and appending 1 OOB sentinel to test
        // `0` OOB fail-safe skipping.
        let mut shortlist_ids: Vec<u32> = (0..shortlist_len as u32).collect();
        shortlist_ids[5] = 18_888;
        shortlist_ids[9999] = 17_777;
        shortlist_ids[shortlist_len - 1] = vocab_size as u32 + 42; // OOB sentinel -> must be safely skipped!

        let w_bytes: Vec<u8> = weights_i8.iter().map(|&v| v as u8).collect();
        let x_bytes: Vec<u8> = act_i8.iter().map(|&v| v as u8).collect();
        let b_w = cortex.alloc_device_buffer(w_bytes.len()).unwrap();
        let b_x = cortex.alloc_device_buffer(x_bytes.len()).unwrap();
        cortex.upload_device_buffer(b_w, 0, &w_bytes).unwrap();
        cortex.upload_device_buffer(b_x, 0, &x_bytes).unwrap();
        let b_s = upload_f32(&mut cortex, &row_scales);
        let b_as = upload_f32(&mut cortex, &[act_scale]);
        let b_sl = upload_u32(&mut cortex, &shortlist_ids);
        let b_sl_logits = cortex.alloc_device_buffer(shortlist_len * 4).unwrap();

        // Test BOTH `grid_blocks = 1` (single-CTA) and `grid_blocks = 16` (multi-CTA 56-SM path).
        let mut prev_res: Option<ShortlistArgmaxResult> = None;
        for grid_blocks in [1u32, 16u32] {
            let b_partials = cortex
                .alloc_device_buffer((grid_blocks as usize) * 16)
                .unwrap();
            launch_dp4a_lm_head_shortlist_argmax_f32(
                &mut cortex,
                b_w,
                b_s,
                b_x,
                b_as,
                b_sl,
                b_sl_logits,
                b_partials,
                vocab_size as u32,
                shortlist_len as u32,
                cols as u32,
                grid_blocks,
            )
            .expect("launch shortlist argmax");

            let partials = download_u32(&mut cortex, b_partials, (grid_blocks as usize) * 4);
            let res = reduce_shortlist_argmax_partials(&partials);
            assert_eq!(res.best_vocab_id, 17_777, "lowest vocab_id must break tie");
            assert_eq!(res.best_shortlist_pos, 9999);
            assert_eq!(res.valid_count, (shortlist_len - 1) as u32);
            let expected_logit = ((cols as i32) * 1200) as f32 * (0.05 * act_scale);
            assert!((res.best_logit - expected_logit).abs() < 1e-5);
            if let Some(prev) = prev_res {
                assert_eq!(res, prev, "grid=1 and grid=16 must be bit-identical");
            }
            prev_res = Some(res);
        }

        // Verify every shortlist logit matches full-vocab `saebyeok_dp4a_gemv_dscale_f32` bit-for-bit,
        // and verify full-vocab target verification catches rare token `19_999` outside the 16K shortlist!
        let sl_logits = download_f32(&mut cortex, b_sl_logits, shortlist_len);
        assert!(sl_logits[shortlist_len - 1].is_infinite() && sl_logits[shortlist_len - 1] < 0.0);

        let b_full_logits = cortex.alloc_device_buffer(vocab_size * 4).unwrap();
        let full_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_DP4A_GEMV_DSCALE_MODULE_ID,
            (vocab_size as u32).div_ceil(8),
            256,
            0,
        );
        cortex
            .launch_kernel_with_args(
                &full_spec,
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: b_w,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: b_s,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: b_x,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: b_full_logits,
                        byte_offset: 0,
                    },
                    KernelArg::U32(vocab_size as u32),
                    KernelArg::U32(cols as u32),
                    KernelArg::DeviceBuffer {
                        buffer_id: b_as,
                        byte_offset: 0,
                    },
                ],
            )
            .expect("full vocab dp4a gemv");
        let full_logits = download_f32(&mut cortex, b_full_logits, vocab_size);
        for s in 0..(shortlist_len - 1) {
            let tok = shortlist_ids[s] as usize;
            assert_eq!(
                sl_logits[s].to_bits(),
                full_logits[tok].to_bits(),
                "shortlist logit[{s}] (tok={tok}) must be bit-exact vs full lm_head"
            );
        }
        let (full_best_tok, _) = full_logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            });
        assert_eq!(full_best_tok, 19_999, "full target verification catches out-of-shortlist token");
    }

    #[test]
    fn test_mtp_combine_hidden_embed_pre_fc_norms_and_shared_fc_parity() {
        let mut cortex = SimHotCortex::default();
        load_builtin_hot_kernels(&mut cortex).expect("load builtin kernels");

        let hc_count = 4usize;
        let hidden_dim = 64usize;
        let total_dim = hc_count * hidden_dim;
        let eps = 1e-6f32;

        let embed_in = det_vec(hidden_dim, 30, 0.04);
        // Deliberately give each HC stream a very different amplitude so any bug using per-stream
        // grouped RMSNorm instead of Qwen4's UNGROUPED global 8192 RMSNorm immediately fails!
        let mut hidden_multi = det_vec(total_dim, 31, 0.04);
        for c in 0..hc_count {
            let amp = (c + 1) as f32 * 2.5;
            for i in 0..hidden_dim {
                hidden_multi[c * hidden_dim + i] *= amp;
            }
        }
        let norm_embed_w = det_vec(hidden_dim, 32, 0.02);
        let norm_hidden_w = det_vec(total_dim, 33, 0.02);
        let fc_embed_w = det_vec(hidden_dim * hidden_dim, 34, 0.015);
        let fc_hidden_w = det_vec(hidden_dim * hidden_dim, 35, 0.015);

        let b_emb = upload_f32(&mut cortex, &embed_in);
        let b_hid = upload_f32(&mut cortex, &hidden_multi);
        let b_ne = upload_f32(&mut cortex, &norm_embed_w);
        let b_nh = upload_f32(&mut cortex, &norm_hidden_w);
        let b_fe = upload_f32(&mut cortex, &fc_embed_w);
        let b_fh = upload_f32(&mut cortex, &fc_hidden_w);
        let b_scratch = cortex
            .alloc_device_buffer((hidden_dim + total_dim) * 4)
            .unwrap();
        let b_out = cortex.alloc_device_buffer(total_dim * 4).unwrap();

        for zero_centered in [true, false] {
            launch_mtp_combine_hidden_embed_f32(
                &mut cortex,
                b_emb,
                b_hid,
                b_ne,
                b_nh,
                b_fe,
                b_fh,
                b_scratch,
                b_out,
                hc_count as u32,
                hidden_dim as u32,
                eps,
                zero_centered,
            )
            .expect("launch mtp_combine");

            let got = download_f32(&mut cortex, b_out, total_dim);
            let expected = mtp_combine_hidden_embed_reference_f32(
                &embed_in,
                &hidden_multi,
                &norm_embed_w,
                &norm_hidden_w,
                &fc_embed_w,
                &fc_hidden_w,
                hc_count,
                hidden_dim,
                eps,
                zero_centered,
            );
            for j in 0..total_dim {
                assert!(
                    (got[j] - expected[j]).abs() < 1e-5,
                    "mtp_combine[{j}] (zc={zero_centered}) got={} expected={}",
                    got[j],
                    expected[j]
                );
            }
        }
    }

    #[test]
    fn test_qwen4_multi_cta_hc4_ple_and_deltanet_sigmoid_cuda_vs_sim_parity() {
        use crate::hot_kernels::{
            BUILTIN_DELTANET_STEP_SIGMOID_F32_MODULE_ID,
        };
        use crate::open_hot_cortex_auto;

        let mut sim = SimHotCortex::default();
        load_builtin_hot_kernels(&mut sim).expect("sim kernels");
        let mut live = open_hot_cortex_auto(false, 4).expect("auto cortex");
        load_builtin_hot_kernels(&mut *live).expect("live kernels");

        let m_width = 2usize;
        let hc_count = 4usize;
        let h_dim = 64usize;
        let hc_flat = hc_count * h_dim;
        let eps = 1e-6f32;

        let run_all = |c: &mut dyn HotCortexPort| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let h_in = det_vec(m_width * h_dim, 41, 0.05);
            let norm_w = det_vec(hc_flat, 42, 0.03);
            let g_log = det_vec(m_width * hc_flat, 43, 0.04);
            let y_sub = det_vec(m_width * h_dim, 44, 0.06);
            let alpha = det_vec(m_width * hc_count, 45, 0.2);
            let ple_k = det_vec(m_width * hc_flat, 46, 0.03);
            let ple_v = det_vec(m_width * h_dim, 47, 0.04);
            let conv_w = det_vec(hc_flat * 4, 48, 0.02);

            let b_h = upload_f32(c, &h_in);
            let b_hc = c.alloc_device_buffer(m_width * hc_flat * 4).unwrap();
            let b_nw = upload_f32(c, &norm_w);
            let b_hn = c.alloc_device_buffer(m_width * hc_flat * 4).unwrap();
            let b_g = upload_f32(c, &g_log);
            let b_xm = c.alloc_device_buffer(m_width * h_dim * 4).unwrap();
            let b_ys = upload_f32(c, &y_sub);
            let b_al = upload_f32(c, &alpha);
            let b_pk = upload_f32(c, &ple_k);
            let b_pv = upload_f32(c, &ple_v);
            let b_vf = c.alloc_device_buffer(m_width * hc_flat * 4).unwrap();
            let b_cw = upload_f32(c, &conv_w);
            let b_cs = upload_f32(c, &vec![0.01f32; 9 * hc_flat]);

            // 1. replicate
            let s1 = KernelLaunchSpec::single_layer_1d(
                BUILTIN_HC4_REPLICATE_F32_MODULE_ID,
                ((m_width * hc_flat) as u32).div_ceil(256),
                256,
                0,
            );
            c.launch_kernel_with_args(
                &s1,
                &[
                    KernelArg::DeviceBuffer { buffer_id: b_h, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_hc, byte_offset: 0 },
                    KernelArg::U32(m_width as u32),
                    KernelArg::U32(hc_count as u32),
                    KernelArg::U32(h_dim as u32),
                ],
            )
            .unwrap();
            // 2. grouped rmsnorm (zero_centered=1)
            let s2 = KernelLaunchSpec::single_layer_1d(
                BUILTIN_HC4_GROUPED_RMSNORM_F32_MODULE_ID,
                (m_width * hc_count) as u32,
                256,
                0,
            );
            c.launch_kernel_with_args(
                &s2,
                &[
                    KernelArg::DeviceBuffer { buffer_id: b_hc, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_nw, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_hn, byte_offset: 0 },
                    KernelArg::U32(m_width as u32),
                    KernelArg::U32(hc_count as u32),
                    KernelArg::U32(h_dim as u32),
                    KernelArg::F32(eps),
                    KernelArg::U32(1),
                ],
            )
            .unwrap();
            let out_hn = download_f32(c, b_hn, m_width * hc_flat);
            // 3. gate_reduce
            let s3 = KernelLaunchSpec::single_layer_1d(
                BUILTIN_HC4_GATE_REDUCE_F32_MODULE_ID,
                ((m_width * h_dim) as u32).div_ceil(256),
                256,
                0,
            );
            c.launch_kernel_with_args(
                &s3,
                &[
                    KernelArg::DeviceBuffer { buffer_id: b_g, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_hn, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_xm, byte_offset: 0 },
                    KernelArg::U32(m_width as u32),
                    KernelArg::U32(hc_count as u32),
                    KernelArg::U32(h_dim as u32),
                ],
            )
            .unwrap();
            let out_xm = download_f32(c, b_xm, m_width * h_dim);
            // 4. post_inject_batch
            let s4 = KernelLaunchSpec::single_layer_1d(
                BUILTIN_HC4_POST_INJECT_BATCH_F32_MODULE_ID,
                ((m_width * hc_flat) as u32).div_ceil(256),
                256,
                0,
            );
            c.launch_kernel_with_args(
                &s4,
                &[
                    KernelArg::DeviceBuffer { buffer_id: b_hc, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_ys, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_al, byte_offset: 0 },
                    KernelArg::U32(m_width as u32),
                    KernelArg::U32(hc_count as u32),
                    KernelArg::U32(h_dim as u32),
                ],
            )
            .unwrap();
            let out_hc = download_f32(c, b_hc, m_width * hc_flat);
            // 5. ple_gate_vflat + ple_dilated_conv_add
            let s5 = KernelLaunchSpec::single_layer_1d(
                BUILTIN_PLE_GATE_VFLAT_F32_MODULE_ID,
                (m_width * hc_count) as u32,
                256,
                0,
            );
            c.launch_kernel_with_args(
                &s5,
                &[
                    KernelArg::DeviceBuffer { buffer_id: b_pk, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_hn, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_pv, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_vf, byte_offset: 0 },
                    KernelArg::U32(m_width as u32),
                    KernelArg::U32(hc_count as u32),
                    KernelArg::U32(h_dim as u32),
                ],
            )
            .unwrap();
            let s6 = KernelLaunchSpec::single_layer_1d(
                BUILTIN_PLE_DILATED_CONV_ADD_F32_MODULE_ID,
                (hc_flat as u32).div_ceil(256),
                256,
                0,
            );
            c.launch_kernel_with_args(
                &s6,
                &[
                    KernelArg::DeviceBuffer { buffer_id: b_hc, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_vf, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_hn, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_cw, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_cs, byte_offset: 0 },
                    KernelArg::U32(hc_flat as u32),
                ],
            )
            .unwrap();
            let out_ple_hc = download_f32(c, b_hc, hc_flat);
            // 6. deltanet_step_sigmoid (hd=128 fast path!)
            let (nk, nv, hd) = (2usize, 4usize, 128usize);
            let b_qkv = upload_f32(c, &det_vec((2 * nk + nv) * hd, 51, 0.04));
            let b_z = upload_f32(c, &det_vec(nv * hd, 52, 0.3));
            let b_b = upload_f32(c, &det_vec(nv, 53, 0.2));
            let b_a = upload_f32(c, &det_vec(nv, 54, 0.2));
            let b_al2 = upload_f32(c, &det_vec(nv, 55, 0.1));
            let b_dt = upload_f32(c, &det_vec(nv, 56, 0.1));
            let b_gn = upload_f32(c, &vec![1.0f32; hd]);
            let b_st = upload_f32(c, &det_vec(nv * hd * hd, 57, 0.01));
            let b_do = c.alloc_device_buffer(nv * hd * 4).unwrap();
            let s7 = KernelLaunchSpec::single_layer_1d(
                BUILTIN_DELTANET_STEP_SIGMOID_F32_MODULE_ID,
                nv as u32,
                128,
                0,
            );
            c.launch_kernel_with_args(
                &s7,
                &[
                    KernelArg::DeviceBuffer { buffer_id: b_qkv, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_z, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_b, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_a, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_al2, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_dt, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_gn, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_st, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_do, byte_offset: 0 },
                    KernelArg::U32(nk as u32),
                    KernelArg::U32(nv as u32),
                    KernelArg::U32(hd as u32),
                    KernelArg::F32(eps),
                ],
            )
            .unwrap();
            let out_dn = download_f32(c, b_do, nv * hd);
            // 7. gemm_f32_m4 CTA-per-(row,m) 256-thread path (M=2, rows=4, cols=512)
            let (g_rows, g_cols) = (4usize, 512usize);
            let b_gw = upload_f32(c, &det_vec(g_rows * g_cols, 61, 0.04));
            let b_gx = upload_f32(c, &det_vec(m_width * g_cols, 62, 0.06));
            let b_gy = c.alloc_device_buffer(m_width * g_rows * 4).unwrap();
            let s8 = KernelLaunchSpec::single_layer_1d(
                BUILTIN_GEMM_F32_M4_MODULE_ID,
                (g_rows * m_width) as u32,
                256,
                0,
            );
            c.launch_kernel_with_args(
                &s8,
                &[
                    KernelArg::DeviceBuffer { buffer_id: b_gw, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_gx, byte_offset: 0 },
                    KernelArg::DeviceBuffer { buffer_id: b_gy, byte_offset: 0 },
                    KernelArg::U32(g_rows as u32),
                    KernelArg::U32(g_cols as u32),
                    KernelArg::U32(m_width as u32),
                    KernelArg::U32(g_cols as u32),
                    KernelArg::U32(g_rows as u32),
                ],
            )
            .unwrap();
            let out_gm = download_f32(c, b_gy, m_width * g_rows);
            (out_hn, out_xm, out_hc, out_ple_hc, out_dn, out_gm)
        };

        let (s_hn, s_xm, s_hc, s_ple, s_dn, s_gm) = run_all(&mut sim);
        let (l_hn, l_xm, l_hc, l_ple, l_dn, l_gm) = run_all(&mut *live);
        for (name, a, b) in [
            ("hc4_grouped_rmsnorm", &s_hn, &l_hn),
            ("hc4_gate_reduce", &s_xm, &l_xm),
            ("hc4_post_inject_batch", &s_hc, &l_hc),
            ("ple_gate_conv_add", &s_ple, &l_ple),
            ("deltanet_step_sigmoid", &s_dn, &l_dn),
            ("gemm_f32_m4", &s_gm, &l_gm),
        ] {
            let max_err = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs() / (1.0 + x.abs().max(y.abs())))
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "{name}: CUDA vs Sim max_rel_err={max_err} (sim[0]={} live[0]={})",
                a[0],
                b[0]
            );
        }
    }
}
