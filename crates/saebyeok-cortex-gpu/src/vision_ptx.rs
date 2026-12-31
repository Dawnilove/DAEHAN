// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Dedicated zero-spill (`LOCAL_SIZE_BYTES == 0`, `NUM_REGS <= 128`) PTX 7.0 (`sm_80+`) kernels
//! for GPU-resident batched `27L ViT` + `2x2` `PatchMerger` execution (`0` `unsafe`):
//! - [`BUILTIN_VIS_GELU_TANH_F32_MODULE_ID`] (`saebyeok_vis_gelu_tanh_inplace_f32`): unary PyTorch
//!   tanh-GELU with `|x| > 10` saturation guard (retires `ones_off` + `GeGLU` workaround).
//! - [`BUILTIN_VIS_GELU_ERF_F32_MODULE_ID`] (`saebyeok_vis_gelu_erf_inplace_f32`): unary exact
//!   erf-GELU via Abramowitz-Stegun 7.1.26 (`<= 2.2e-7`, `|x| > 10` saturation guard; retires
//!   `PatchMerger` host download/upload roundtrip).
//! - [`BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID`] (`saebyeok_vis_bias_add_2d_f32`): single-launch
//!   2D row-broadcast bias addition `out[r, c] += bias[c]` (retires per-row residual add loop).
//! - [`BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID`] (`saebyeok_vis_qkv_split_rope_2d_f32`):
//!   single-launch fused batched QKV split + half-split 2D axial RoPE across all `seq_len` patches.
//! - [`BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID`] (`saebyeok_vis_mha_batched_f32`): single-launch
//!   parallel online-softmax bidirectional ViT MHA (`1` warp per `(t, head)`, `0` shared memory,
//!   `0` global `mha_scores` buffer, `head_dim <= 128`).
//! - [`BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID`] (`saebyeok_vis_dp4a_gemm_batched_dscale_f32`):
//!   single-launch `M = 8` row-tiled `I8RowScale` `dp4a` batched vision GEMM across all `num_rows`.
//! - [`BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID`] (`saebyeok_vis_f32_gemm_batched_f32`):
//!   single-launch `M = 8` row-tiled `FP32` batched vision GEMM across all `num_rows`.

use saebyeok_core::vision::{gelu_exact_f32, gelu_pytorch_tanh_f32};

/// Built-in module ID for [`VIS_GELU_TANH_F32_PTX`].
pub const BUILTIN_VIS_GELU_TANH_F32_MODULE_ID: &str = "__builtin_vis_gelu_tanh_f32";
/// Entry symbol inside [`VIS_GELU_TANH_F32_PTX`].
pub const VIS_GELU_TANH_F32_ENTRY_SYMBOL: &str = "saebyeok_vis_gelu_tanh_inplace_f32";

/// Built-in module ID for [`VIS_GELU_ERF_F32_PTX`].
pub const BUILTIN_VIS_GELU_ERF_F32_MODULE_ID: &str = "__builtin_vis_gelu_erf_f32";
/// Entry symbol inside [`VIS_GELU_ERF_F32_PTX`].
pub const VIS_GELU_ERF_F32_ENTRY_SYMBOL: &str = "saebyeok_vis_gelu_erf_inplace_f32";

/// Built-in module ID for [`VIS_BIAS_ADD_2D_F32_PTX`].
pub const BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID: &str = "__builtin_vis_bias_add_2d_f32";
/// Entry symbol inside [`VIS_BIAS_ADD_2D_F32_PTX`].
pub const VIS_BIAS_ADD_2D_F32_ENTRY_SYMBOL: &str = "saebyeok_vis_bias_add_2d_f32";

/// Built-in module ID for [`VIS_QKV_SPLIT_ROPE_2D_F32_PTX`].
pub const BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID: &str =
    "__builtin_vis_qkv_split_rope_2d_f32";
/// Entry symbol inside [`VIS_QKV_SPLIT_ROPE_2D_F32_PTX`].
pub const VIS_QKV_SPLIT_ROPE_2D_F32_ENTRY_SYMBOL: &str = "saebyeok_vis_qkv_split_rope_2d_f32";

/// Built-in module ID for [`VIS_MHA_BATCHED_F32_PTX`].
pub const BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID: &str = "__builtin_vis_mha_batched_f32";
/// Entry symbol inside [`VIS_MHA_BATCHED_F32_PTX`].
pub const VIS_MHA_BATCHED_F32_ENTRY_SYMBOL: &str = "saebyeok_vis_mha_batched_f32";

/// Built-in module ID for [`VIS_DP4A_GEMM_BATCHED_DSCALE_F32_PTX`].
pub const BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID: &str =
    "__builtin_vis_dp4a_gemm_batched_dscale_f32";
/// Entry symbol inside [`VIS_DP4A_GEMM_BATCHED_DSCALE_F32_PTX`].
pub const VIS_DP4A_GEMM_BATCHED_DSCALE_F32_ENTRY_SYMBOL: &str =
    "saebyeok_vis_dp4a_gemm_batched_dscale_f32";

/// Built-in module ID for [`VIS_F32_GEMM_BATCHED_F32_PTX`].
pub const BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID: &str =
    "__builtin_vis_f32_gemm_batched_f32";
/// Entry symbol inside [`VIS_F32_GEMM_BATCHED_F32_PTX`].
pub const VIS_F32_GEMM_BATCHED_F32_ENTRY_SYMBOL: &str = "saebyeok_vis_f32_gemm_batched_f32";

/// Null-terminated PTX 7.0 (`sm_80+`) unary in-place PyTorch tanh-GELU kernel (`0` local spill).
///
/// Computes `data[i] = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))` with explicit
/// saturation guards (`x > 10.0 => x`, `x < -10.0 => 0.0`) so `x^3` never overflows `f32`.
pub const VIS_GELU_TANH_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_vis_gelu_tanh_inplace_f32(\n\
    .param .u64 param_data,\n\
    .param .u32 param_len\n\
)\n\
{\n\
    .reg .pred %p<4>;\n\
    .reg .b32 %r<7>;\n\
    .reg .b64 %rd<7>;\n\
    .reg .f32 %f<12>;\n\
\n\
    ld.param.u32 %r0, [param_len];\n\
    setp.eq.u32 %p0, %r0, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mov.u32 %r1, %ctaid.x;\n\
    mov.u32 %r2, %ntid.x;\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u32 %r4, %nctaid.x;\n\
    mad.lo.u32 %r5, %r1, %r2, %r3;\n\
    mul.lo.u32 %r6, %r4, %r2;\n\
\n\
    ld.param.u64 %rd0, [param_data];\n\
    cvta.to.global.u64 %rd1, %rd0;\n\
    cvt.u64.u32 %rd2, %r0;\n\
    cvt.u64.u32 %rd3, %r5;\n\
    cvt.u64.u32 %rd4, %r6;\n\
\n\
    mov.f32 %f2, 0f3F800000;\n\
    mov.f32 %f3, 0f3D372713;\n\
    mov.f32 %f4, 0f3F4C422A;\n\
    mov.f32 %f5, 0fC038AA3B;\n\
    mov.f32 %f6, 0fC2FC0000;\n\
    mov.f32 %f7, 0f42FC0000;\n\
    mov.f32 %f8, 0f41200000;\n\
    mov.f32 %f9, 0fC1200000;\n\
\n\
L_loop:\n\
    setp.ge.u64 %p0, %rd3, %rd2;\n\
    @%p0 bra L_done;\n\
    shl.b64 %rd5, %rd3, 2;\n\
    add.u64 %rd6, %rd1, %rd5;\n\
    ld.global.f32 %f0, [%rd6];\n\
\n\
    setp.gt.f32 %p1, %f0, %f8;\n\
    @%p1 bra L_sat_pos;\n\
    setp.lt.f32 %p2, %f0, %f9;\n\
    @%p2 bra L_sat_neg;\n\
\n\
    mul.rn.f32 %f10, %f0, %f0;\n\
    mul.rn.f32 %f10, %f10, %f0;\n\
    fma.rn.f32 %f10, %f3, %f10, %f0;\n\
    mul.rn.f32 %f10, %f4, %f10;\n\
    mul.rn.f32 %f10, %f10, %f5;\n\
    max.f32 %f10, %f10, %f6;\n\
    min.f32 %f10, %f10, %f7;\n\
    ex2.approx.f32 %f11, %f10;\n\
    add.rn.f32 %f11, %f2, %f11;\n\
    div.rn.f32 %f1, %f0, %f11;\n\
    bra L_store;\n\
\n\
L_sat_pos:\n\
    mov.f32 %f1, %f0;\n\
    bra L_store;\n\
\n\
L_sat_neg:\n\
    mov.f32 %f1, 0f00000000;\n\
\n\
L_store:\n\
    st.global.f32 [%rd6], %f1;\n\
    add.u64 %rd3, %rd3, %rd4;\n\
    bra L_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) unary in-place exact erf-GELU kernel (`0` local spill).
///
/// Computes `data[i] = 0.5 * x * (1 + erf(x / sqrt(2)))` using Abramowitz-Stegun 7.1.26
/// (`<= 2.2e-7` precision) with cancellation-free tail evaluation and `|x| > 10` saturation guards.
pub const VIS_GELU_ERF_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_vis_gelu_erf_inplace_f32(\n\
    .param .u64 param_data,\n\
    .param .u32 param_len\n\
)\n\
{\n\
    .reg .pred %p<5>;\n\
    .reg .b32 %r<7>;\n\
    .reg .b64 %rd<7>;\n\
    .reg .f32 %f<20>;\n\
\n\
    ld.param.u32 %r0, [param_len];\n\
    setp.eq.u32 %p0, %r0, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mov.u32 %r1, %ctaid.x;\n\
    mov.u32 %r2, %ntid.x;\n\
    mov.u32 %r3, %tid.x;\n\
    mov.u32 %r4, %nctaid.x;\n\
    mad.lo.u32 %r5, %r1, %r2, %r3;\n\
    mul.lo.u32 %r6, %r4, %r2;\n\
\n\
    ld.param.u64 %rd0, [param_data];\n\
    cvta.to.global.u64 %rd1, %rd0;\n\
    cvt.u64.u32 %rd2, %r0;\n\
    cvt.u64.u32 %rd3, %r5;\n\
    cvt.u64.u32 %rd4, %r6;\n\
\n\
    mov.f32 %f2, 0f3F800000;\n\
    mov.f32 %f3, 0f3F000000;\n\
    mov.f32 %f4, 0f40000000;\n\
    mov.f32 %f5, 0f41200000;\n\
    mov.f32 %f6, 0fC1200000;\n\
    mov.f32 %f7, 0f3F3504F3;\n\
    mov.f32 %f8, 0f3EA7BA05;\n\
    mov.f32 %f9, 0fBFB8AA3B;\n\
    mov.f32 %f10, 0fC2FC0000;\n\
    mov.f32 %f11, 0f00000000;\n\
\n\
L_loop:\n\
    setp.ge.u64 %p0, %rd3, %rd2;\n\
    @%p0 bra L_done;\n\
    shl.b64 %rd5, %rd3, 2;\n\
    add.u64 %rd6, %rd1, %rd5;\n\
    ld.global.f32 %f0, [%rd6];\n\
\n\
    setp.gt.f32 %p1, %f0, %f5;\n\
    @%p1 bra L_sat_pos;\n\
    setp.lt.f32 %p2, %f0, %f6;\n\
    @%p2 bra L_sat_neg;\n\
\n\
    mul.rn.f32 %f12, %f0, %f7;\n\
    abs.f32 %f13, %f12;\n\
    fma.rn.f32 %f14, %f8, %f13, %f2;\n\
    div.rn.f32 %f14, %f2, %f14;\n\
\n\
    mov.f32 %f15, 0f3F87DC22;\n\
    mov.f32 %f16, 0fBFBA00E3;\n\
    fma.rn.f32 %f15, %f15, %f14, %f16;\n\
    mov.f32 %f16, 0f3FB5F0E3;\n\
    fma.rn.f32 %f15, %f15, %f14, %f16;\n\
    mov.f32 %f16, 0fBE91A98E;\n\
    fma.rn.f32 %f15, %f15, %f14, %f16;\n\
    mov.f32 %f16, 0f3E827906;\n\
    fma.rn.f32 %f15, %f15, %f14, %f16;\n\
    mul.rn.f32 %f15, %f15, %f14;\n\
\n\
    mul.rn.f32 %f17, %f13, %f13;\n\
    mul.rn.f32 %f17, %f17, %f9;\n\
    max.f32 %f17, %f17, %f10;\n\
    min.f32 %f17, %f17, %f11;\n\
    ex2.approx.f32 %f17, %f17;\n\
    mul.rn.f32 %f18, %f15, %f17;\n\
\n\
    mul.rn.f32 %f19, %f3, %f0;\n\
    setp.lt.f32 %p3, %f0, %f11;\n\
    @%p3 bra L_neg_branch;\n\
    sub.rn.f32 %f18, %f4, %f18;\n\
    mul.rn.f32 %f1, %f19, %f18;\n\
    bra L_store;\n\
\n\
L_neg_branch:\n\
    mul.rn.f32 %f1, %f19, %f18;\n\
    bra L_store;\n\
\n\
L_sat_pos:\n\
    mov.f32 %f1, %f0;\n\
    bra L_store;\n\
\n\
L_sat_neg:\n\
    mov.f32 %f1, 0f00000000;\n\
\n\
L_store:\n\
    st.global.f32 [%rd6], %f1;\n\
    add.u64 %rd3, %rd3, %rd4;\n\
    bra L_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) single-launch 2D row-broadcast bias add kernel (`0` spill).
///
/// Computes `out[row * cols + col] += bias[col]` across all `row in 0..num_rows`, `col in 0..cols`.
pub const VIS_BIAS_ADD_2D_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_vis_bias_add_2d_f32(\n\
    .param .u64 param_out,\n\
    .param .u64 param_bias,\n\
    .param .u32 param_num_rows,\n\
    .param .u32 param_cols\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<8>;\n\
    .reg .b64 %rd<13>;\n\
    .reg .f32 %f<4>;\n\
\n\
    ld.param.u32 %r0, [param_num_rows];\n\
    ld.param.u32 %r1, [param_cols];\n\
    setp.eq.u32 %p0, %r0, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mov.u32 %r2, %ctaid.x;\n\
    mov.u32 %r3, %ntid.x;\n\
    mov.u32 %r4, %tid.x;\n\
    mov.u32 %r5, %nctaid.x;\n\
    mad.lo.u32 %r6, %r2, %r3, %r4;\n\
    mul.lo.u32 %r7, %r5, %r3;\n\
\n\
    ld.param.u64 %rd0, [param_out];\n\
    ld.param.u64 %rd1, [param_bias];\n\
    cvta.to.global.u64 %rd2, %rd0;\n\
    cvta.to.global.u64 %rd3, %rd1;\n\
\n\
    mul.wide.u32 %rd4, %r0, %r1;\n\
    cvt.u64.u32 %rd5, %r1;\n\
    cvt.u64.u32 %rd6, %r6;\n\
    cvt.u64.u32 %rd7, %r7;\n\
\n\
L_loop:\n\
    setp.ge.u64 %p0, %rd6, %rd4;\n\
    @%p0 bra L_done;\n\
    rem.u64 %rd8, %rd6, %rd5;\n\
    shl.b64 %rd9, %rd6, 2;\n\
    add.u64 %rd10, %rd2, %rd9;\n\
    shl.b64 %rd11, %rd8, 2;\n\
    add.u64 %rd12, %rd3, %rd11;\n\
    ld.global.f32 %f0, [%rd10];\n\
    ld.global.f32 %f1, [%rd12];\n\
    add.rn.f32 %f2, %f0, %f1;\n\
    st.global.f32 [%rd10], %f2;\n\
    add.u64 %rd6, %rd6, %rd7;\n\
    bra L_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Table of the 3 dedicated vision PTX modules (`(module_id, ptx_bytes, entry_symbol)`).
pub const BUILTIN_VISION_EXTRA_PTX_MODULES: &[(&str, &[u8], &str)] = &[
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
];

/// Null-terminated PTX 7.0 (`sm_80+`) single-launch fused batched QKV split + half-split 2D axial
/// RoPE kernel (`0` local spill, `0` shared memory).
///
/// Across all `t in 0..seq_len`, `h_idx in 0..num_heads`, `pair in 0..(head_dim / 2)`:
/// - splits `qkv[t, 0..3*H]` (`H = num_heads * head_dim`) into `q_all`, `k_all`, `v_all`,
/// - applies exact NeoX half-split RoPE (`out0 = x0 * cos - x1 * sin`, `out1 = x0 * sin + x1 * cos`)
///   to `Q` and `K` using `rope_cos[t * half + pair]` and `rope_sin[t * half + pair]`.
pub const VIS_QKV_SPLIT_ROPE_2D_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_vis_qkv_split_rope_2d_f32(\n\
    .param .u64 param_qkv,\n\
    .param .u64 param_rope_cos,\n\
    .param .u64 param_rope_sin,\n\
    .param .u64 param_q_all,\n\
    .param .u64 param_k_all,\n\
    .param .u64 param_v_all,\n\
    .param .u32 param_seq_len,\n\
    .param .u32 param_num_heads,\n\
    .param .u32 param_head_dim\n\
)\n\
{\n\
    .reg .pred %p<3>;\n\
    .reg .b32 %r<20>;\n\
    .reg .b64 %rd<17>;\n\
    .reg .f32 %f<10>;\n\
\n\
    ld.param.u32 %r0, [param_seq_len];\n\
    ld.param.u32 %r1, [param_num_heads];\n\
    ld.param.u32 %r2, [param_head_dim];\n\
    setp.eq.u32 %p0, %r0, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.lt.u32 %p0, %r2, 2;\n\
    @%p0 bra L_done;\n\
    and.b32 %r3, %r2, 1;\n\
    setp.ne.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
\n\
    shr.u32 %r3, %r2, 1;\n\
    mul.lo.u32 %r4, %r1, %r2;\n\
    mul.lo.u32 %r5, %r1, %r3;\n\
    mul.lo.u32 %r6, %r0, %r5;\n\
    mul.lo.u32 %r17, %r4, 3;\n\
\n\
    mov.u32 %r7, %ctaid.x;\n\
    mov.u32 %r8, %ntid.x;\n\
    mov.u32 %r9, %tid.x;\n\
    mov.u32 %r10, %nctaid.x;\n\
    mad.lo.u32 %r11, %r7, %r8, %r9;\n\
    mul.lo.u32 %r12, %r10, %r8;\n\
    setp.eq.u32 %p0, %r12, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_qkv];\n\
    ld.param.u64 %rd1, [param_rope_cos];\n\
    ld.param.u64 %rd2, [param_rope_sin];\n\
    ld.param.u64 %rd3, [param_q_all];\n\
    ld.param.u64 %rd4, [param_k_all];\n\
    ld.param.u64 %rd5, [param_v_all];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
\n\
    mul.wide.u32 %rd6, %r3, 4;\n\
    mul.wide.u32 %rd7, %r4, 4;\n\
\n\
L_loop:\n\
    setp.ge.u32 %p1, %r11, %r6;\n\
    @%p1 bra L_done;\n\
\n\
    div.u32 %r13, %r11, %r5;\n\
    mul.lo.u32 %r14, %r13, %r5;\n\
    sub.u32 %r14, %r11, %r14;\n\
    div.u32 %r15, %r14, %r3;\n\
    mul.lo.u32 %r16, %r15, %r3;\n\
    sub.u32 %r16, %r14, %r16;\n\
\n\
    mad.lo.u32 %r18, %r13, %r3, %r16;\n\
    mul.wide.u32 %rd8, %r18, 4;\n\
    add.u64 %rd9, %rd1, %rd8;\n\
    ld.global.f32 %f0, [%rd9];\n\
    add.u64 %rd9, %rd2, %rd8;\n\
    ld.global.f32 %f1, [%rd9];\n\
\n\
    mad.lo.u32 %r19, %r15, %r2, %r16;\n\
    mul.wide.u32 %rd10, %r13, %r17;\n\
    cvt.u64.u32 %rd11, %r19;\n\
    add.u64 %rd10, %rd10, %rd11;\n\
    shl.b64 %rd10, %rd10, 2;\n\
\n\
    mul.wide.u32 %rd12, %r13, %r4;\n\
    add.u64 %rd12, %rd12, %rd11;\n\
    shl.b64 %rd12, %rd12, 2;\n\
\n\
    add.u64 %rd13, %rd0, %rd10;\n\
    add.u64 %rd14, %rd13, %rd6;\n\
    ld.global.f32 %f2, [%rd13];\n\
    ld.global.f32 %f3, [%rd14];\n\
    mul.rn.f32 %f4, %f2, %f0;\n\
    mul.rn.f32 %f5, %f3, %f1;\n\
    sub.rn.f32 %f6, %f4, %f5;\n\
    mul.rn.f32 %f4, %f2, %f1;\n\
    mul.rn.f32 %f5, %f3, %f0;\n\
    add.rn.f32 %f7, %f4, %f5;\n\
    add.u64 %rd15, %rd3, %rd12;\n\
    add.u64 %rd16, %rd15, %rd6;\n\
    st.global.f32 [%rd15], %f6;\n\
    st.global.f32 [%rd16], %f7;\n\
\n\
    add.u64 %rd13, %rd13, %rd7;\n\
    add.u64 %rd14, %rd13, %rd6;\n\
    ld.global.f32 %f2, [%rd13];\n\
    ld.global.f32 %f3, [%rd14];\n\
    mul.rn.f32 %f4, %f2, %f0;\n\
    mul.rn.f32 %f5, %f3, %f1;\n\
    sub.rn.f32 %f6, %f4, %f5;\n\
    mul.rn.f32 %f4, %f2, %f1;\n\
    mul.rn.f32 %f5, %f3, %f0;\n\
    add.rn.f32 %f7, %f4, %f5;\n\
    add.u64 %rd15, %rd4, %rd12;\n\
    add.u64 %rd16, %rd15, %rd6;\n\
    st.global.f32 [%rd15], %f6;\n\
    st.global.f32 [%rd16], %f7;\n\
\n\
    add.u64 %rd13, %rd13, %rd7;\n\
    add.u64 %rd14, %rd13, %rd6;\n\
    ld.global.f32 %f8, [%rd13];\n\
    ld.global.f32 %f9, [%rd14];\n\
    add.u64 %rd15, %rd5, %rd12;\n\
    add.u64 %rd16, %rd15, %rd6;\n\
    st.global.f32 [%rd15], %f8;\n\
    st.global.f32 [%rd16], %f9;\n\
\n\
    add.u32 %r11, %r11, %r12;\n\
    bra L_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) single-launch batched parallel online-softmax bidirectional
/// ViT MHA kernel (`grid_x = seq_len * num_heads`, `block_x = 32`, `0` shared memory, `0` spill,
/// `0` global `mha_scores` buffer, `head_dim <= 128` and `head_dim % 2 == 0`).
pub const VIS_MHA_BATCHED_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_vis_mha_batched_f32(\n\
    .param .u64 param_q_all,\n\
    .param .u64 param_k_all,\n\
    .param .u64 param_v_all,\n\
    .param .u64 param_attn_inner,\n\
    .param .u32 param_seq_len,\n\
    .param .u32 param_num_heads,\n\
    .param .u32 param_head_dim\n\
)\n\
{\n\
    .reg .pred %p<6>;\n\
    .reg .b32 %r<15>;\n\
    .reg .b64 %rd<11>;\n\
    .reg .f32 %f<28>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 32;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r1, [param_seq_len];\n\
    ld.param.u32 %r2, [param_num_heads];\n\
    ld.param.u32 %r3, [param_head_dim];\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r3, 128;\n\
    @%p0 bra L_done;\n\
    and.b32 %r4, %r3, 1;\n\
    setp.ne.u32 %p0, %r4, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mul.lo.u32 %r4, %r1, %r2;\n\
    mov.u32 %r5, %ctaid.x;\n\
    setp.ge.u32 %p0, %r5, %r4;\n\
    @%p0 bra L_done;\n\
\n\
    div.u32 %r6, %r5, %r2;\n\
    mul.lo.u32 %r7, %r6, %r2;\n\
    sub.u32 %r7, %r5, %r7;\n\
    mov.u32 %r8, %tid.x;\n\
\n\
    setp.lt.u32 %p1, %r8, %r3;\n\
    add.u32 %r9, %r8, 32;\n\
    setp.lt.u32 %p2, %r9, %r3;\n\
    add.u32 %r9, %r8, 64;\n\
    setp.lt.u32 %p3, %r9, %r3;\n\
    add.u32 %r9, %r8, 96;\n\
    setp.lt.u32 %p4, %r9, %r3;\n\
\n\
    ld.param.u64 %rd0, [param_q_all];\n\
    ld.param.u64 %rd1, [param_k_all];\n\
    ld.param.u64 %rd2, [param_v_all];\n\
    ld.param.u64 %rd3, [param_attn_inner];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
\n\
    mul.lo.u32 %r10, %r2, %r3;\n\
    mul.wide.u32 %rd4, %r10, 4;\n\
    mad.lo.u32 %r11, %r7, %r3, %r8;\n\
    mul.wide.u32 %rd5, %r11, 4;\n\
\n\
    mul.wide.u32 %rd6, %r6, %r10;\n\
    shl.b64 %rd6, %rd6, 2;\n\
    add.u64 %rd6, %rd6, %rd5;\n\
    add.u64 %rd7, %rd0, %rd6;\n\
    add.u64 %rd8, %rd3, %rd6;\n\
    add.u64 %rd9, %rd1, %rd5;\n\
    add.u64 %rd10, %rd2, %rd5;\n\
\n\
    cvt.rn.f32.u32 %f0, %r3;\n\
    sqrt.rn.f32 %f0, %f0;\n\
    mov.f32 %f1, 0f3F800000;\n\
    div.rn.f32 %f2, %f1, %f0;\n\
\n\
    mov.f32 %f3, 0f00000000;\n\
    mov.f32 %f4, 0f00000000;\n\
    mov.f32 %f5, 0f00000000;\n\
    mov.f32 %f6, 0f00000000;\n\
    @%p1 ld.global.f32 %f3, [%rd7];\n\
    @%p2 ld.global.f32 %f4, [%rd7+128];\n\
    @%p3 ld.global.f32 %f5, [%rd7+256];\n\
    @%p4 ld.global.f32 %f6, [%rd7+384];\n\
\n\
    mov.f32 %f7, 0f00000000;\n\
    mov.f32 %f8, 0f00000000;\n\
    mov.f32 %f9, 0f00000000;\n\
    mov.f32 %f10, 0f00000000;\n\
    mov.f32 %f11, 0f00000000;\n\
    mov.f32 %f12, 0f00000000;\n\
    mov.f32 %f13, 0f00000000;\n\
    mov.f32 %f14, 0f00000000;\n\
\n\
    mov.f32 %f15, 0f00000000;\n\
    mov.f32 %f16, 0f00000000;\n\
    mov.f32 %f17, 0f00000000;\n\
    mov.f32 %f18, 0f00000000;\n\
    mov.f32 %f19, 0fFF800000;\n\
    mov.f32 %f20, 0f00000000;\n\
    mov.f32 %f21, 0f3FB8AA3B;\n\
    mov.f32 %f22, 0fC2FC0000;\n\
    mov.f32 %f23, 0f00000000;\n\
\n\
    mov.u32 %r12, 0;\n\
L_seq_loop:\n\
    setp.ge.u32 %p5, %r12, %r1;\n\
    @%p5 bra L_epilogue;\n\
\n\
    @%p1 ld.global.nc.f32 %f7, [%rd9];\n\
    @%p2 ld.global.nc.f32 %f8, [%rd9+128];\n\
    @%p3 ld.global.nc.f32 %f9, [%rd9+256];\n\
    @%p4 ld.global.nc.f32 %f10, [%rd9+384];\n\
\n\
    mul.rn.f32 %f24, %f3, %f7;\n\
    fma.rn.f32 %f24, %f4, %f8, %f24;\n\
    fma.rn.f32 %f24, %f5, %f9, %f24;\n\
    fma.rn.f32 %f24, %f6, %f10, %f24;\n\
\n\
    mov.b32 %r13, %f24;\n\
    shfl.sync.bfly.b32 %r14, %r13, 16, 31, 0xffffffff;\n\
    mov.b32 %f25, %r14;\n\
    add.rn.f32 %f24, %f24, %f25;\n\
    mov.b32 %r13, %f24;\n\
    shfl.sync.bfly.b32 %r14, %r13, 8, 31, 0xffffffff;\n\
    mov.b32 %f25, %r14;\n\
    add.rn.f32 %f24, %f24, %f25;\n\
    mov.b32 %r13, %f24;\n\
    shfl.sync.bfly.b32 %r14, %r13, 4, 31, 0xffffffff;\n\
    mov.b32 %f25, %r14;\n\
    add.rn.f32 %f24, %f24, %f25;\n\
    mov.b32 %r13, %f24;\n\
    shfl.sync.bfly.b32 %r14, %r13, 2, 31, 0xffffffff;\n\
    mov.b32 %f25, %r14;\n\
    add.rn.f32 %f24, %f24, %f25;\n\
    mov.b32 %r13, %f24;\n\
    shfl.sync.bfly.b32 %r14, %r13, 1, 31, 0xffffffff;\n\
    mov.b32 %f25, %r14;\n\
    add.rn.f32 %f24, %f24, %f25;\n\
\n\
    mul.rn.f32 %f24, %f24, %f2;\n\
    max.f32 %f25, %f19, %f24;\n\
\n\
    sub.rn.f32 %f26, %f19, %f25;\n\
    mul.rn.f32 %f26, %f26, %f21;\n\
    max.f32 %f26, %f26, %f22;\n\
    min.f32 %f26, %f26, %f23;\n\
    ex2.approx.f32 %f26, %f26;\n\
\n\
    sub.rn.f32 %f27, %f24, %f25;\n\
    mul.rn.f32 %f27, %f27, %f21;\n\
    max.f32 %f27, %f27, %f22;\n\
    min.f32 %f27, %f27, %f23;\n\
    ex2.approx.f32 %f27, %f27;\n\
\n\
    fma.rn.f32 %f20, %f20, %f26, %f27;\n\
    mov.f32 %f19, %f25;\n\
\n\
    @%p1 ld.global.nc.f32 %f11, [%rd10];\n\
    @%p2 ld.global.nc.f32 %f12, [%rd10+128];\n\
    @%p3 ld.global.nc.f32 %f13, [%rd10+256];\n\
    @%p4 ld.global.nc.f32 %f14, [%rd10+384];\n\
\n\
    mul.rn.f32 %f15, %f15, %f26;\n\
    fma.rn.f32 %f15, %f27, %f11, %f15;\n\
    mul.rn.f32 %f16, %f16, %f26;\n\
    fma.rn.f32 %f16, %f27, %f12, %f16;\n\
    mul.rn.f32 %f17, %f17, %f26;\n\
    fma.rn.f32 %f17, %f27, %f13, %f17;\n\
    mul.rn.f32 %f18, %f18, %f26;\n\
    fma.rn.f32 %f18, %f27, %f14, %f18;\n\
\n\
    add.u64 %rd9, %rd9, %rd4;\n\
    add.u64 %rd10, %rd10, %rd4;\n\
    add.u32 %r12, %r12, 1;\n\
    bra L_seq_loop;\n\
\n\
L_epilogue:\n\
    setp.gt.f32 %p5, %f20, %f23;\n\
    mov.f32 %f24, 0f00000000;\n\
    @%p5 div.rn.f32 %f24, %f1, %f20;\n\
    mul.rn.f32 %f15, %f15, %f24;\n\
    mul.rn.f32 %f16, %f16, %f24;\n\
    mul.rn.f32 %f17, %f17, %f24;\n\
    mul.rn.f32 %f18, %f18, %f24;\n\
\n\
    @%p1 st.global.f32 [%rd8], %f15;\n\
    @%p2 st.global.f32 [%rd8+128], %f16;\n\
    @%p3 st.global.f32 [%rd8+256], %f17;\n\
    @%p4 st.global.f32 [%rd8+384], %f18;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) single-launch `M = 8` row-tiled batched `I8RowScale`
/// `dp4a.s32.s32` vision GEMM kernel (`0` shared memory, `0` local spill).
///
/// Covers all `num_rows` activation rows in 1 launch (`tile_idx = ctaid.x / row_blocks`,
/// `row_block = ctaid.x % row_blocks`), processing up to `8` activation rows per `128-bit`
/// `ld.global.v4.u32` weight load (`2x` lower weight traffic vs `M = 4` and `1` launch vs `80`).
pub const VIS_DP4A_GEMM_BATCHED_DSCALE_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_vis_dp4a_gemm_batched_dscale_f32(\n\
    .param .u64 param_weights,\n\
    .param .u64 param_row_scales,\n\
    .param .u64 param_act_in_batch,\n\
    .param .u64 param_act_scales,\n\
    .param .u64 param_out_batch,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols,\n\
    .param .u32 param_num_rows,\n\
    .param .u32 param_act_stride_bytes,\n\
    .param .u32 param_out_stride_elems\n\
)\n\
{\n\
    .reg .pred %p<12>;\n\
    .reg .b32 %r<36>;\n\
    .reg .b64 %rd<16>;\n\
    .reg .f32 %f<6>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    shr.u32 %r1, %r0, 5;\n\
    and.b32 %r2, %r0, 31;\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.ne.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r3, [param_rows];\n\
    ld.param.u32 %r4, [param_cols];\n\
    ld.param.u32 %r5, [param_num_rows];\n\
    ld.param.u32 %r6, [param_act_stride_bytes];\n\
    ld.param.u32 %r7, [param_out_stride_elems];\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r4, 0;\n\
    @%p0 bra L_done;\n\
    and.b32 %r8, %r4, 3;\n\
    setp.ne.u32 %p0, %r8, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r5, 0;\n\
    @%p0 bra L_done;\n\
\n\
    sub.u32 %r8, %r3, 1;\n\
    div.u32 %r8, %r8, %r1;\n\
    add.u32 %r8, %r8, 1;\n\
\n\
    mov.u32 %r11, %ctaid.x;\n\
    div.u32 %r9, %r11, %r8;\n\
    mul.lo.u32 %r10, %r9, %r8;\n\
    sub.u32 %r10, %r11, %r10;\n\
\n\
    shl.b32 %r11, %r9, 3;\n\
    setp.ge.u32 %p0, %r11, %r5;\n\
    @%p0 bra L_done;\n\
    sub.u32 %r12, %r5, %r11;\n\
    min.u32 %r12, %r12, 8;\n\
\n\
    mov.u32 %r15, %tid.x;\n\
    shr.u32 %r35, %r15, 5;\n\
    and.b32 %r13, %r15, 31;\n\
    mad.lo.u32 %r14, %r10, %r1, %r35;\n\
    setp.ge.u32 %p0, %r14, %r3;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_weights];\n\
    ld.param.u64 %rd1, [param_row_scales];\n\
    ld.param.u64 %rd2, [param_act_in_batch];\n\
    ld.param.u64 %rd3, [param_act_scales];\n\
    ld.param.u64 %rd4, [param_out_batch];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
\n\
    mul.wide.u32 %rd5, %r14, %r4;\n\
    add.u64 %rd5, %rd0, %rd5;\n\
    cvt.u64.u32 %rd6, %r6;\n\
    mul.wide.u32 %rd7, %r11, %r6;\n\
    add.u64 %rd7, %rd2, %rd7;\n\
    mul.wide.u32 %rd8, %r11, 4;\n\
    add.u64 %rd8, %rd3, %rd8;\n\
    mul.wide.u32 %rd9, %r7, 4;\n\
    mul.wide.u32 %rd10, %r11, %r7;\n\
    cvt.u64.u32 %rd11, %r14;\n\
    add.u64 %rd10, %rd10, %rd11;\n\
    shl.b64 %rd10, %rd10, 2;\n\
    add.u64 %rd10, %rd4, %rd10;\n\
\n\
    setp.ge.u32 %p2, %r12, 2;\n\
    setp.ge.u32 %p3, %r12, 3;\n\
    setp.ge.u32 %p4, %r12, 4;\n\
    setp.ge.u32 %p5, %r12, 5;\n\
    setp.ge.u32 %p6, %r12, 6;\n\
    setp.ge.u32 %p7, %r12, 7;\n\
    setp.ge.u32 %p8, %r12, 8;\n\
\n\
    mov.b32 %r16, 0;\n\
    mov.b32 %r17, 0;\n\
    mov.b32 %r18, 0;\n\
    mov.b32 %r19, 0;\n\
    mov.b32 %r20, 0;\n\
    mov.b32 %r21, 0;\n\
    mov.b32 %r22, 0;\n\
    mov.b32 %r23, 0;\n\
\n\
    or.b64 %rd11, %rd5, %rd7;\n\
    cvt.u32.u64 %r24, %rd11;\n\
    or.b32 %r24, %r24, %r4;\n\
    or.b32 %r24, %r24, %r6;\n\
    and.b32 %r24, %r24, 15;\n\
    setp.ne.u32 %p9, %r24, 0;\n\
    @%p9 bra L_scalar4_entry;\n\
\n\
    shr.u32 %r24, %r4, 4;\n\
    mov.u32 %r25, %r13;\n\
L_v4_loop:\n\
    setp.ge.u32 %p1, %r25, %r24;\n\
    @%p1 bra L_reduce;\n\
    mul.wide.u32 %rd11, %r25, 16;\n\
    add.u64 %rd12, %rd5, %rd11;\n\
    ld.global.v4.u32 {%r26, %r27, %r28, %r29}, [%rd12];\n\
\n\
    add.u64 %rd13, %rd7, %rd11;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r16, %r26, %r30, %r16;\n\
    dp4a.s32.s32 %r16, %r27, %r31, %r16;\n\
    dp4a.s32.s32 %r16, %r28, %r32, %r16;\n\
    dp4a.s32.s32 %r16, %r29, %r33, %r16;\n\
\n\
    @!%p2 bra L_v4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r17, %r26, %r30, %r17;\n\
    dp4a.s32.s32 %r17, %r27, %r31, %r17;\n\
    dp4a.s32.s32 %r17, %r28, %r32, %r17;\n\
    dp4a.s32.s32 %r17, %r29, %r33, %r17;\n\
\n\
    @!%p3 bra L_v4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r18, %r26, %r30, %r18;\n\
    dp4a.s32.s32 %r18, %r27, %r31, %r18;\n\
    dp4a.s32.s32 %r18, %r28, %r32, %r18;\n\
    dp4a.s32.s32 %r18, %r29, %r33, %r18;\n\
\n\
    @!%p4 bra L_v4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r19, %r26, %r30, %r19;\n\
    dp4a.s32.s32 %r19, %r27, %r31, %r19;\n\
    dp4a.s32.s32 %r19, %r28, %r32, %r19;\n\
    dp4a.s32.s32 %r19, %r29, %r33, %r19;\n\
\n\
    @!%p5 bra L_v4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r20, %r26, %r30, %r20;\n\
    dp4a.s32.s32 %r20, %r27, %r31, %r20;\n\
    dp4a.s32.s32 %r20, %r28, %r32, %r20;\n\
    dp4a.s32.s32 %r20, %r29, %r33, %r20;\n\
\n\
    @!%p6 bra L_v4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r21, %r26, %r30, %r21;\n\
    dp4a.s32.s32 %r21, %r27, %r31, %r21;\n\
    dp4a.s32.s32 %r21, %r28, %r32, %r21;\n\
    dp4a.s32.s32 %r21, %r29, %r33, %r21;\n\
\n\
    @!%p7 bra L_v4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r22, %r26, %r30, %r22;\n\
    dp4a.s32.s32 %r22, %r27, %r31, %r22;\n\
    dp4a.s32.s32 %r22, %r28, %r32, %r22;\n\
    dp4a.s32.s32 %r22, %r29, %r33, %r22;\n\
\n\
    @!%p8 bra L_v4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd13];\n\
    dp4a.s32.s32 %r23, %r26, %r30, %r23;\n\
    dp4a.s32.s32 %r23, %r27, %r31, %r23;\n\
    dp4a.s32.s32 %r23, %r28, %r32, %r23;\n\
    dp4a.s32.s32 %r23, %r29, %r33, %r23;\n\
\n\
L_v4_next:\n\
    add.u32 %r25, %r25, 32;\n\
    bra L_v4_loop;\n\
\n\
L_scalar4_entry:\n\
    shr.u32 %r24, %r4, 2;\n\
    mov.u32 %r25, %r13;\n\
L_s4_loop:\n\
    setp.ge.u32 %p1, %r25, %r24;\n\
    @%p1 bra L_reduce;\n\
    mul.wide.u32 %rd11, %r25, 4;\n\
    add.u64 %rd12, %rd5, %rd11;\n\
    ld.global.u32 %r26, [%rd12];\n\
\n\
    add.u64 %rd13, %rd7, %rd11;\n\
    ld.global.nc.u32 %r30, [%rd13];\n\
    dp4a.s32.s32 %r16, %r26, %r30, %r16;\n\
\n\
    @!%p2 bra L_s4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.u32 %r30, [%rd13];\n\
    dp4a.s32.s32 %r17, %r26, %r30, %r17;\n\
\n\
    @!%p3 bra L_s4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.u32 %r30, [%rd13];\n\
    dp4a.s32.s32 %r18, %r26, %r30, %r18;\n\
\n\
    @!%p4 bra L_s4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.u32 %r30, [%rd13];\n\
    dp4a.s32.s32 %r19, %r26, %r30, %r19;\n\
\n\
    @!%p5 bra L_s4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.u32 %r30, [%rd13];\n\
    dp4a.s32.s32 %r20, %r26, %r30, %r20;\n\
\n\
    @!%p6 bra L_s4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.u32 %r30, [%rd13];\n\
    dp4a.s32.s32 %r21, %r26, %r30, %r21;\n\
\n\
    @!%p7 bra L_s4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.u32 %r30, [%rd13];\n\
    dp4a.s32.s32 %r22, %r26, %r30, %r22;\n\
\n\
    @!%p8 bra L_s4_next;\n\
    add.u64 %rd13, %rd13, %rd6;\n\
    ld.global.nc.u32 %r30, [%rd13];\n\
    dp4a.s32.s32 %r23, %r26, %r30, %r23;\n\
\n\
L_s4_next:\n\
    add.u32 %r25, %r25, 32;\n\
    bra L_s4_loop;\n\
\n\
L_reduce:\n\
    shfl.sync.bfly.b32 %r34, %r16, 16, 31, 0xffffffff;\n\
    add.s32 %r16, %r16, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r16, 8, 31, 0xffffffff;\n\
    add.s32 %r16, %r16, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r16, 4, 31, 0xffffffff;\n\
    add.s32 %r16, %r16, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r16, 2, 31, 0xffffffff;\n\
    add.s32 %r16, %r16, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r16, 1, 31, 0xffffffff;\n\
    add.s32 %r16, %r16, %r34;\n\
\n\
    @!%p2 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r17, 16, 31, 0xffffffff;\n\
    add.s32 %r17, %r17, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r17, 8, 31, 0xffffffff;\n\
    add.s32 %r17, %r17, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r17, 4, 31, 0xffffffff;\n\
    add.s32 %r17, %r17, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r17, 2, 31, 0xffffffff;\n\
    add.s32 %r17, %r17, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r17, 1, 31, 0xffffffff;\n\
    add.s32 %r17, %r17, %r34;\n\
\n\
    @!%p3 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r18, 16, 31, 0xffffffff;\n\
    add.s32 %r18, %r18, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r18, 8, 31, 0xffffffff;\n\
    add.s32 %r18, %r18, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r18, 4, 31, 0xffffffff;\n\
    add.s32 %r18, %r18, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r18, 2, 31, 0xffffffff;\n\
    add.s32 %r18, %r18, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r18, 1, 31, 0xffffffff;\n\
    add.s32 %r18, %r18, %r34;\n\
\n\
    @!%p4 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r19, 16, 31, 0xffffffff;\n\
    add.s32 %r19, %r19, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r19, 8, 31, 0xffffffff;\n\
    add.s32 %r19, %r19, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r19, 4, 31, 0xffffffff;\n\
    add.s32 %r19, %r19, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r19, 2, 31, 0xffffffff;\n\
    add.s32 %r19, %r19, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r19, 1, 31, 0xffffffff;\n\
    add.s32 %r19, %r19, %r34;\n\
\n\
    @!%p5 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r20, 16, 31, 0xffffffff;\n\
    add.s32 %r20, %r20, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r20, 8, 31, 0xffffffff;\n\
    add.s32 %r20, %r20, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r20, 4, 31, 0xffffffff;\n\
    add.s32 %r20, %r20, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r20, 2, 31, 0xffffffff;\n\
    add.s32 %r20, %r20, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r20, 1, 31, 0xffffffff;\n\
    add.s32 %r20, %r20, %r34;\n\
\n\
    @!%p6 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r21, 16, 31, 0xffffffff;\n\
    add.s32 %r21, %r21, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r21, 8, 31, 0xffffffff;\n\
    add.s32 %r21, %r21, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r21, 4, 31, 0xffffffff;\n\
    add.s32 %r21, %r21, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r21, 2, 31, 0xffffffff;\n\
    add.s32 %r21, %r21, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r21, 1, 31, 0xffffffff;\n\
    add.s32 %r21, %r21, %r34;\n\
\n\
    @!%p7 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r22, 16, 31, 0xffffffff;\n\
    add.s32 %r22, %r22, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r22, 8, 31, 0xffffffff;\n\
    add.s32 %r22, %r22, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r22, 4, 31, 0xffffffff;\n\
    add.s32 %r22, %r22, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r22, 2, 31, 0xffffffff;\n\
    add.s32 %r22, %r22, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r22, 1, 31, 0xffffffff;\n\
    add.s32 %r22, %r22, %r34;\n\
\n\
    @!%p8 bra L_emit;\n\
    shfl.sync.bfly.b32 %r34, %r23, 16, 31, 0xffffffff;\n\
    add.s32 %r23, %r23, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r23, 8, 31, 0xffffffff;\n\
    add.s32 %r23, %r23, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r23, 4, 31, 0xffffffff;\n\
    add.s32 %r23, %r23, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r23, 2, 31, 0xffffffff;\n\
    add.s32 %r23, %r23, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r23, 1, 31, 0xffffffff;\n\
    add.s32 %r23, %r23, %r34;\n\
\n\
L_emit:\n\
    setp.ne.u32 %p10, %r13, 0;\n\
    @%p10 bra L_done;\n\
\n\
    mul.wide.u32 %rd14, %r14, 4;\n\
    add.u64 %rd15, %rd1, %rd14;\n\
    ld.global.f32 %f0, [%rd15];\n\
\n\
    ld.global.f32 %f1, [%rd8];\n\
    cvt.rn.f32.s32 %f2, %r16;\n\
    mul.rn.f32 %f3, %f0, %f1;\n\
    mul.rn.f32 %f4, %f2, %f3;\n\
    st.global.f32 [%rd10], %f4;\n\
\n\
    @!%p2 bra L_done;\n\
    add.u64 %rd10, %rd10, %rd9;\n\
    ld.global.f32 %f1, [%rd8+4];\n\
    cvt.rn.f32.s32 %f2, %r17;\n\
    mul.rn.f32 %f3, %f0, %f1;\n\
    mul.rn.f32 %f4, %f2, %f3;\n\
    st.global.f32 [%rd10], %f4;\n\
\n\
    @!%p3 bra L_done;\n\
    add.u64 %rd10, %rd10, %rd9;\n\
    ld.global.f32 %f1, [%rd8+8];\n\
    cvt.rn.f32.s32 %f2, %r18;\n\
    mul.rn.f32 %f3, %f0, %f1;\n\
    mul.rn.f32 %f4, %f2, %f3;\n\
    st.global.f32 [%rd10], %f4;\n\
\n\
    @!%p4 bra L_done;\n\
    add.u64 %rd10, %rd10, %rd9;\n\
    ld.global.f32 %f1, [%rd8+12];\n\
    cvt.rn.f32.s32 %f2, %r19;\n\
    mul.rn.f32 %f3, %f0, %f1;\n\
    mul.rn.f32 %f4, %f2, %f3;\n\
    st.global.f32 [%rd10], %f4;\n\
\n\
    @!%p5 bra L_done;\n\
    add.u64 %rd10, %rd10, %rd9;\n\
    ld.global.f32 %f1, [%rd8+16];\n\
    cvt.rn.f32.s32 %f2, %r20;\n\
    mul.rn.f32 %f3, %f0, %f1;\n\
    mul.rn.f32 %f4, %f2, %f3;\n\
    st.global.f32 [%rd10], %f4;\n\
\n\
    @!%p6 bra L_done;\n\
    add.u64 %rd10, %rd10, %rd9;\n\
    ld.global.f32 %f1, [%rd8+20];\n\
    cvt.rn.f32.s32 %f2, %r21;\n\
    mul.rn.f32 %f3, %f0, %f1;\n\
    mul.rn.f32 %f4, %f2, %f3;\n\
    st.global.f32 [%rd10], %f4;\n\
\n\
    @!%p7 bra L_done;\n\
    add.u64 %rd10, %rd10, %rd9;\n\
    ld.global.f32 %f1, [%rd8+24];\n\
    cvt.rn.f32.s32 %f2, %r22;\n\
    mul.rn.f32 %f3, %f0, %f1;\n\
    mul.rn.f32 %f4, %f2, %f3;\n\
    st.global.f32 [%rd10], %f4;\n\
\n\
    @!%p8 bra L_done;\n\
    add.u64 %rd10, %rd10, %rd9;\n\
    ld.global.f32 %f1, [%rd8+28];\n\
    cvt.rn.f32.s32 %f2, %r23;\n\
    mul.rn.f32 %f3, %f0, %f1;\n\
    mul.rn.f32 %f4, %f2, %f3;\n\
    st.global.f32 [%rd10], %f4;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) single-launch `M = 8` row-tiled batched `FP32` vision GEMM
/// kernel (`0` shared memory, `0` local spill).
///
/// Covers all `num_rows` activation rows in 1 launch (`tile_idx = ctaid.x / row_blocks`,
/// `row_block = ctaid.x % row_blocks`), processing up to `8` activation rows per `128-bit`
/// `ld.global.v4.f32` weight load (`2x` lower weight traffic vs `M = 4` and `1` launch vs `80`).
pub const VIS_F32_GEMM_BATCHED_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_vis_f32_gemm_batched_f32(\n\
    .param .u64 param_weights,\n\
    .param .u64 param_x,\n\
    .param .u64 param_out,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols,\n\
    .param .u32 param_num_rows,\n\
    .param .u32 param_x_stride_elems,\n\
    .param .u32 param_out_stride_elems\n\
)\n\
{\n\
    .reg .pred %p<12>;\n\
    .reg .b32 %r<24>;\n\
    .reg .b64 %rd<14>;\n\
    .reg .f32 %f<18>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    shr.u32 %r1, %r0, 5;\n\
    and.b32 %r2, %r0, 31;\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.ne.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u32 %r3, [param_rows];\n\
    ld.param.u32 %r4, [param_cols];\n\
    ld.param.u32 %r5, [param_num_rows];\n\
    ld.param.u32 %r6, [param_x_stride_elems];\n\
    ld.param.u32 %r7, [param_out_stride_elems];\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r4, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r5, 0;\n\
    @%p0 bra L_done;\n\
\n\
    sub.u32 %r8, %r3, 1;\n\
    div.u32 %r8, %r8, %r1;\n\
    add.u32 %r8, %r8, 1;\n\
\n\
    mov.u32 %r11, %ctaid.x;\n\
    div.u32 %r9, %r11, %r8;\n\
    mul.lo.u32 %r10, %r9, %r8;\n\
    sub.u32 %r10, %r11, %r10;\n\
\n\
    shl.b32 %r11, %r9, 3;\n\
    setp.ge.u32 %p0, %r11, %r5;\n\
    @%p0 bra L_done;\n\
    sub.u32 %r12, %r5, %r11;\n\
    min.u32 %r12, %r12, 8;\n\
\n\
    mov.u32 %r15, %tid.x;\n\
    shr.u32 %r16, %r15, 5;\n\
    and.b32 %r13, %r15, 31;\n\
    mad.lo.u32 %r14, %r10, %r1, %r16;\n\
    setp.ge.u32 %p0, %r14, %r3;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_weights];\n\
    ld.param.u64 %rd1, [param_x];\n\
    ld.param.u64 %rd2, [param_out];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
\n\
    mul.wide.u32 %rd3, %r14, %r4;\n\
    shl.b64 %rd3, %rd3, 2;\n\
    add.u64 %rd3, %rd0, %rd3;\n\
\n\
    mul.wide.u32 %rd4, %r6, 4;\n\
    mul.wide.u32 %rd5, %r11, %r6;\n\
    shl.b64 %rd5, %rd5, 2;\n\
    add.u64 %rd5, %rd1, %rd5;\n\
\n\
    mul.wide.u32 %rd6, %r7, 4;\n\
    mul.wide.u32 %rd7, %r11, %r7;\n\
    cvt.u64.u32 %rd8, %r14;\n\
    add.u64 %rd7, %rd7, %rd8;\n\
    shl.b64 %rd7, %rd7, 2;\n\
    add.u64 %rd7, %rd2, %rd7;\n\
\n\
    setp.ge.u32 %p2, %r12, 2;\n\
    setp.ge.u32 %p3, %r12, 3;\n\
    setp.ge.u32 %p4, %r12, 4;\n\
    setp.ge.u32 %p5, %r12, 5;\n\
    setp.ge.u32 %p6, %r12, 6;\n\
    setp.ge.u32 %p7, %r12, 7;\n\
    setp.ge.u32 %p8, %r12, 8;\n\
\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.f32 %f1, 0f00000000;\n\
    mov.f32 %f2, 0f00000000;\n\
    mov.f32 %f3, 0f00000000;\n\
    mov.f32 %f4, 0f00000000;\n\
    mov.f32 %f5, 0f00000000;\n\
    mov.f32 %f6, 0f00000000;\n\
    mov.f32 %f7, 0f00000000;\n\
\n\
    or.b64 %rd8, %rd3, %rd5;\n\
    cvt.u32.u64 %r17, %rd8;\n\
    and.b32 %r18, %r4, 3;\n\
    and.b32 %r19, %r6, 3;\n\
    or.b32 %r17, %r17, %r18;\n\
    or.b32 %r17, %r17, %r19;\n\
    and.b32 %r17, %r17, 15;\n\
    setp.ne.u32 %p9, %r17, 0;\n\
    @%p9 bra L_scalar_entry;\n\
\n\
    shr.u32 %r20, %r4, 2;\n\
    mov.u32 %r21, %r13;\n\
L_v4_loop:\n\
    setp.ge.u32 %p1, %r21, %r20;\n\
    @%p1 bra L_reduce;\n\
    mul.wide.u32 %rd9, %r21, 16;\n\
    add.u64 %rd10, %rd3, %rd9;\n\
    ld.global.v4.f32 {%f8, %f9, %f10, %f11}, [%rd10];\n\
\n\
    add.u64 %rd11, %rd5, %rd9;\n\
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f0, %f8, %f12, %f0;\n\
    fma.rn.f32 %f0, %f9, %f13, %f0;\n\
    fma.rn.f32 %f0, %f10, %f14, %f0;\n\
    fma.rn.f32 %f0, %f11, %f15, %f0;\n\
\n\
    @!%p2 bra L_v4_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f1, %f8, %f12, %f1;\n\
    fma.rn.f32 %f1, %f9, %f13, %f1;\n\
    fma.rn.f32 %f1, %f10, %f14, %f1;\n\
    fma.rn.f32 %f1, %f11, %f15, %f1;\n\
\n\
    @!%p3 bra L_v4_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f2, %f8, %f12, %f2;\n\
    fma.rn.f32 %f2, %f9, %f13, %f2;\n\
    fma.rn.f32 %f2, %f10, %f14, %f2;\n\
    fma.rn.f32 %f2, %f11, %f15, %f2;\n\
\n\
    @!%p4 bra L_v4_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f3, %f8, %f12, %f3;\n\
    fma.rn.f32 %f3, %f9, %f13, %f3;\n\
    fma.rn.f32 %f3, %f10, %f14, %f3;\n\
    fma.rn.f32 %f3, %f11, %f15, %f3;\n\
\n\
    @!%p5 bra L_v4_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f4, %f8, %f12, %f4;\n\
    fma.rn.f32 %f4, %f9, %f13, %f4;\n\
    fma.rn.f32 %f4, %f10, %f14, %f4;\n\
    fma.rn.f32 %f4, %f11, %f15, %f4;\n\
\n\
    @!%p6 bra L_v4_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f5, %f8, %f12, %f5;\n\
    fma.rn.f32 %f5, %f9, %f13, %f5;\n\
    fma.rn.f32 %f5, %f10, %f14, %f5;\n\
    fma.rn.f32 %f5, %f11, %f15, %f5;\n\
\n\
    @!%p7 bra L_v4_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f6, %f8, %f12, %f6;\n\
    fma.rn.f32 %f6, %f9, %f13, %f6;\n\
    fma.rn.f32 %f6, %f10, %f14, %f6;\n\
    fma.rn.f32 %f6, %f11, %f15, %f6;\n\
\n\
    @!%p8 bra L_v4_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd11];\n\
    fma.rn.f32 %f7, %f8, %f12, %f7;\n\
    fma.rn.f32 %f7, %f9, %f13, %f7;\n\
    fma.rn.f32 %f7, %f10, %f14, %f7;\n\
    fma.rn.f32 %f7, %f11, %f15, %f7;\n\
\n\
L_v4_next:\n\
    add.u32 %r21, %r21, 32;\n\
    bra L_v4_loop;\n\
\n\
L_scalar_entry:\n\
    mov.u32 %r21, %r13;\n\
L_scalar_loop:\n\
    setp.ge.u32 %p1, %r21, %r4;\n\
    @%p1 bra L_reduce;\n\
    mul.wide.u32 %rd9, %r21, 4;\n\
    add.u64 %rd10, %rd3, %rd9;\n\
    ld.global.f32 %f8, [%rd10];\n\
\n\
    add.u64 %rd11, %rd5, %rd9;\n\
    ld.global.nc.f32 %f12, [%rd11];\n\
    fma.rn.f32 %f0, %f8, %f12, %f0;\n\
\n\
    @!%p2 bra L_scalar_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.f32 %f12, [%rd11];\n\
    fma.rn.f32 %f1, %f8, %f12, %f1;\n\
\n\
    @!%p3 bra L_scalar_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.f32 %f12, [%rd11];\n\
    fma.rn.f32 %f2, %f8, %f12, %f2;\n\
\n\
    @!%p4 bra L_scalar_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.f32 %f12, [%rd11];\n\
    fma.rn.f32 %f3, %f8, %f12, %f3;\n\
\n\
    @!%p5 bra L_scalar_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.f32 %f12, [%rd11];\n\
    fma.rn.f32 %f4, %f8, %f12, %f4;\n\
\n\
    @!%p6 bra L_scalar_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.f32 %f12, [%rd11];\n\
    fma.rn.f32 %f5, %f8, %f12, %f5;\n\
\n\
    @!%p7 bra L_scalar_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.f32 %f12, [%rd11];\n\
    fma.rn.f32 %f6, %f8, %f12, %f6;\n\
\n\
    @!%p8 bra L_scalar_next;\n\
    add.u64 %rd11, %rd11, %rd4;\n\
    ld.global.nc.f32 %f12, [%rd11];\n\
    fma.rn.f32 %f7, %f8, %f12, %f7;\n\
\n\
L_scalar_next:\n\
    add.u32 %r21, %r21, 32;\n\
    bra L_scalar_loop;\n\
\n\
L_reduce:\n\
    mov.b32 %r22, %f0;\n\
    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f0, %f0, %f16;\n\
    mov.b32 %r22, %f0;\n\
    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f0, %f0, %f16;\n\
    mov.b32 %r22, %f0;\n\
    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f0, %f0, %f16;\n\
    mov.b32 %r22, %f0;\n\
    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f0, %f0, %f16;\n\
    mov.b32 %r22, %f0;\n\
    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f0, %f0, %f16;\n\
\n\
    @!%p2 bra L_store;\n\
    mov.b32 %r22, %f1;\n\
    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f1, %f1, %f16;\n\
    mov.b32 %r22, %f1;\n\
    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f1, %f1, %f16;\n\
    mov.b32 %r22, %f1;\n\
    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f1, %f1, %f16;\n\
    mov.b32 %r22, %f1;\n\
    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f1, %f1, %f16;\n\
    mov.b32 %r22, %f1;\n\
    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f1, %f1, %f16;\n\
\n\
    @!%p3 bra L_store;\n\
    mov.b32 %r22, %f2;\n\
    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f2, %f2, %f16;\n\
    mov.b32 %r22, %f2;\n\
    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f2, %f2, %f16;\n\
    mov.b32 %r22, %f2;\n\
    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f2, %f2, %f16;\n\
    mov.b32 %r22, %f2;\n\
    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f2, %f2, %f16;\n\
    mov.b32 %r22, %f2;\n\
    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f2, %f2, %f16;\n\
\n\
    @!%p4 bra L_store;\n\
    mov.b32 %r22, %f3;\n\
    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f3, %f3, %f16;\n\
    mov.b32 %r22, %f3;\n\
    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f3, %f3, %f16;\n\
    mov.b32 %r22, %f3;\n\
    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f3, %f3, %f16;\n\
    mov.b32 %r22, %f3;\n\
    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f3, %f3, %f16;\n\
    mov.b32 %r22, %f3;\n\
    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f3, %f3, %f16;\n\
\n\
    @!%p5 bra L_store;\n\
    mov.b32 %r22, %f4;\n\
    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f4, %f4, %f16;\n\
    mov.b32 %r22, %f4;\n\
    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f4, %f4, %f16;\n\
    mov.b32 %r22, %f4;\n\
    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f4, %f4, %f16;\n\
    mov.b32 %r22, %f4;\n\
    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f4, %f4, %f16;\n\
    mov.b32 %r22, %f4;\n\
    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f4, %f4, %f16;\n\
\n\
    @!%p6 bra L_store;\n\
    mov.b32 %r22, %f5;\n\
    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f5, %f5, %f16;\n\
    mov.b32 %r22, %f5;\n\
    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f5, %f5, %f16;\n\
    mov.b32 %r22, %f5;\n\
    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f5, %f5, %f16;\n\
    mov.b32 %r22, %f5;\n\
    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f5, %f5, %f16;\n\
    mov.b32 %r22, %f5;\n\
    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f5, %f5, %f16;\n\
\n\
    @!%p7 bra L_store;\n\
    mov.b32 %r22, %f6;\n\
    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f6, %f6, %f16;\n\
    mov.b32 %r22, %f6;\n\
    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f6, %f6, %f16;\n\
    mov.b32 %r22, %f6;\n\
    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f6, %f6, %f16;\n\
    mov.b32 %r22, %f6;\n\
    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f6, %f6, %f16;\n\
    mov.b32 %r22, %f6;\n\
    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f6, %f6, %f16;\n\
\n\
    @!%p8 bra L_store;\n\
    mov.b32 %r22, %f7;\n\
    shfl.sync.bfly.b32 %r23, %r22, 16, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f7, %f7, %f16;\n\
    mov.b32 %r22, %f7;\n\
    shfl.sync.bfly.b32 %r23, %r22, 8, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f7, %f7, %f16;\n\
    mov.b32 %r22, %f7;\n\
    shfl.sync.bfly.b32 %r23, %r22, 4, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f7, %f7, %f16;\n\
    mov.b32 %r22, %f7;\n\
    shfl.sync.bfly.b32 %r23, %r22, 2, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f7, %f7, %f16;\n\
    mov.b32 %r22, %f7;\n\
    shfl.sync.bfly.b32 %r23, %r22, 1, 31, 0xffffffff;\n\
    mov.b32 %f16, %r23;\n\
    add.rn.f32 %f7, %f7, %f16;\n\
\n\
L_store:\n\
    setp.ne.u32 %p10, %r13, 0;\n\
    @%p10 bra L_done;\n\
\n\
    st.global.f32 [%rd7], %f0;\n\
    @!%p2 bra L_done;\n\
    add.u64 %rd7, %rd7, %rd6;\n\
    st.global.f32 [%rd7], %f1;\n\
    @!%p3 bra L_done;\n\
    add.u64 %rd7, %rd7, %rd6;\n\
    st.global.f32 [%rd7], %f2;\n\
    @!%p4 bra L_done;\n\
    add.u64 %rd7, %rd7, %rd6;\n\
    st.global.f32 [%rd7], %f3;\n\
    @!%p5 bra L_done;\n\
    add.u64 %rd7, %rd7, %rd6;\n\
    st.global.f32 [%rd7], %f4;\n\
    @!%p6 bra L_done;\n\
    add.u64 %rd7, %rd7, %rd6;\n\
    st.global.f32 [%rd7], %f5;\n\
    @!%p7 bra L_done;\n\
    add.u64 %rd7, %rd7, %rd6;\n\
    st.global.f32 [%rd7], %f6;\n\
    @!%p8 bra L_done;\n\
    add.u64 %rd7, %rd7, %rd6;\n\
    st.global.f32 [%rd7], %f7;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Table of the 4 batched `27L ViT` acceleration PTX modules (`(module_id, ptx_bytes, entry_symbol)`).
pub const BUILTIN_VISION_BATCHED_PTX_MODULES: &[(&str, &[u8], &str)] = &[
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

/// Bit-accurate `SimHotCortex` reference for [`VIS_GELU_TANH_F32_PTX`] with `|x| > 10` saturation.
#[inline]
#[must_use]
pub fn vis_gelu_tanh_reference_f32(x: f32) -> f32 {
    if x > 10.0 {
        x
    } else if x < -10.0 {
        0.0
    } else {
        gelu_pytorch_tanh_f32(x)
    }
}

/// Bit-accurate `SimHotCortex` reference for [`VIS_GELU_ERF_F32_PTX`] with `|x| > 10` saturation.
#[inline]
#[must_use]
pub fn vis_gelu_erf_reference_f32(x: f32) -> f32 {
    if x > 10.0 {
        x
    } else if x < -10.0 {
        0.0
    } else {
        gelu_exact_f32(x)
    }
}
