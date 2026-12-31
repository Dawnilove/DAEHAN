// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Built-in PTX 7.0 (`sm_80+`) `Qwen3_5MoeVisionModel` (`27L ViT` + `2x2` `PatchMerger`) kernels
//! (`saebyeok_layernorm_f32`, `saebyeok_vit_mha_step_f32`) and streaming `DHVIS001`
//! [`VisionGpuModelRuntime`] executing across both `CudaDriverCortex` and `SimHotCortex`
//! (`100%` safe Rust, `0` `unsafe`).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use saebyeok_contract::{
    crc32c_update, validate_vision_weights_image, validate_vision_weights_metadata, HotTensorDtype,
    VisionTensorDescriptor, VisionTensorRole, VisionWeightsHeader, VISION_LAYER_GLOBAL,
    VISION_TENSOR_DESCRIPTOR_SIZE, VISION_WEIGHTS_HEADER_SIZE,
};
use saebyeok_core::vision::{
    add_bilinear_pos_embed_f32, compute_vision_2d_rope_cos_sin, preprocess_image_to_patches,
    PreprocessedVisionPatches, RgbImage, VisionEncodedOutput, VISION_LAYERNORM_EPS,
    VISION_ROPE_THETA,
};

use crate::hot_kernels::{
    load_builtin_hot_kernels, BUILTIN_BATCH_QUANTIZE_ROW_I8_F32_MODULE_ID,
    BUILTIN_HOT_GEMM_F32_M4_MODULE_ID, BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID,
};
use crate::port::{CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec};
use crate::vision_ptx::{
    BUILTIN_VISION_BATCHED_PTX_MODULES, BUILTIN_VISION_EXTRA_PTX_MODULES,
    BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID, BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
    BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID, BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
    BUILTIN_VIS_GELU_TANH_F32_MODULE_ID, BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
    BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID,
};

static UNRELEASED_VISION_RUNTIME_DROPS: AtomicU64 = AtomicU64::new(0);

/// Diagnostic counter of [`VisionGpuModelRuntime`] instances dropped without calling
/// [`VisionGpuModelRuntime::release`].
#[must_use]
pub fn unreleased_vision_runtime_drop_count() -> u64 {
    UNRELEASED_VISION_RUNTIME_DROPS.load(Ordering::Relaxed)
}

const VIS_STREAM_CHUNK_BYTES: usize = 16 * 1024 * 1024;

/// Built-in module ID for [`LAYERNORM_F32_PTX`].
pub const BUILTIN_LAYERNORM_F32_MODULE_ID: &str = "__builtin_layernorm_f32";
/// Entry symbol inside [`LAYERNORM_F32_PTX`].
pub const LAYERNORM_F32_ENTRY_SYMBOL: &str = "saebyeok_layernorm_f32";

/// Built-in module ID for [`VIT_MHA_STEP_F32_PTX`].
pub const BUILTIN_VIT_MHA_STEP_F32_MODULE_ID: &str = "__builtin_vit_mha_step_f32";
/// Entry symbol inside [`VIT_MHA_STEP_F32_PTX`].
pub const VIT_MHA_STEP_F32_ENTRY_SYMBOL: &str = "saebyeok_vit_mha_step_f32";

/// Null-terminated PTX 7.0 (`sm_80+`) multi-row `LayerNorm` kernel (`1` warp per row, `0` shared mem).
///
/// Computes `out[r, i] = (x[r, i] - mean) / sqrt(var + eps) * weight[i] + bias[i]` for `r in 0..num_rows`
/// with `grid_dim = [num_rows, 1, 1]` and `block_dim = [32, 1, 1]`.
pub const LAYERNORM_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_layernorm_f32(\n\
    .param .u64 param_x,\n\
    .param .u64 param_weight,\n\
    .param .u64 param_bias,\n\
    .param .u64 param_out,\n\
    .param .u32 param_num_rows,\n\
    .param .u32 param_dim,\n\
    .param .f32 param_eps\n\
)\n\
{\n\
    .reg .pred %p<5>;\n\
    .reg .b32 %r<9>;\n\
    .reg .b64 %rd<12>;\n\
    .reg .f32 %f<15>;\n\
\n\
    ld.param.u32 %r0, [param_num_rows];\n\
    ld.param.u32 %r1, [param_dim];\n\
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
    ld.param.u64 %rd3, [param_bias];\n\
    ld.param.u64 %rd4, [param_out];\n\
    ld.param.f32 %f1, [param_eps];\n\
\n\
    cvta.to.global.u64 %rd5, %rd1;\n\
    cvta.to.global.u64 %rd6, %rd2;\n\
    cvta.to.global.u64 %rd7, %rd3;\n\
    cvta.to.global.u64 %rd8, %rd4;\n\
\n\
    mul.wide.u32 %rd9, %r7, %r1;\n\
    shl.b64 %rd9, %rd9, 2;\n\
    add.u64 %rd5, %rd5, %rd9;\n\
    add.u64 %rd8, %rd8, %rd9;\n\
\n\
    mov.u32 %r3, %r2;\n\
    mov.f32 %f2, 0f00000000;\n\
L_mean_loop:\n\
    setp.ge.u32 %p1, %r3, %r1;\n\
    @%p1 bra L_mean_red;\n\
    mul.wide.u32 %rd9, %r3, 4;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
    ld.global.f32 %f3, [%rd10];\n\
    add.rn.f32 %f2, %f2, %f3;\n\
    add.u32 %r3, %r3, 32;\n\
    bra L_mean_loop;\n\
\n\
L_mean_red:\n\
    mov.b32 %r4, %f2;\n\
    shfl.sync.bfly.b32 %r5, %r4, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r4, %f2;\n\
    shfl.sync.bfly.b32 %r5, %r4, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r4, %f2;\n\
    shfl.sync.bfly.b32 %r5, %r4, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r4, %f2;\n\
    shfl.sync.bfly.b32 %r5, %r4, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
    mov.b32 %r4, %f2;\n\
    shfl.sync.bfly.b32 %r5, %r4, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f2, %f2, %f4;\n\
\n\
    cvt.rn.f32.u32 %f5, %r1;\n\
    div.rn.f32 %f6, %f2, %f5;\n\
\n\
    mov.u32 %r3, %r2;\n\
    mov.f32 %f7, 0f00000000;\n\
L_var_loop:\n\
    setp.ge.u32 %p2, %r3, %r1;\n\
    @%p2 bra L_var_red;\n\
    mul.wide.u32 %rd9, %r3, 4;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
    ld.global.f32 %f3, [%rd10];\n\
    sub.rn.f32 %f8, %f3, %f6;\n\
    fma.rn.f32 %f7, %f8, %f8, %f7;\n\
    add.u32 %r3, %r3, 32;\n\
    bra L_var_loop;\n\
\n\
L_var_red:\n\
    mov.b32 %r4, %f7;\n\
    shfl.sync.bfly.b32 %r5, %r4, 16, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f7, %f7, %f4;\n\
    mov.b32 %r4, %f7;\n\
    shfl.sync.bfly.b32 %r5, %r4, 8, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f7, %f7, %f4;\n\
    mov.b32 %r4, %f7;\n\
    shfl.sync.bfly.b32 %r5, %r4, 4, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f7, %f7, %f4;\n\
    mov.b32 %r4, %f7;\n\
    shfl.sync.bfly.b32 %r5, %r4, 2, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f7, %f7, %f4;\n\
    mov.b32 %r4, %f7;\n\
    shfl.sync.bfly.b32 %r5, %r4, 1, 31, 0xffffffff;\n\
    mov.b32 %f4, %r5;\n\
    add.rn.f32 %f7, %f7, %f4;\n\
\n\
    div.rn.f32 %f9, %f7, %f5;\n\
    add.rn.f32 %f9, %f9, %f1;\n\
    sqrt.rn.f32 %f10, %f9;\n\
    mov.f32 %f11, 0f3F800000;\n\
    div.rn.f32 %f12, %f11, %f10;\n\
    bar.warp.sync 0xffffffff;\n\
\n\
    mov.u32 %r3, %r2;\n\
L_norm_loop:\n\
    setp.ge.u32 %p3, %r3, %r1;\n\
    @%p3 bra L_done;\n\
    mul.wide.u32 %rd9, %r3, 4;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
    ld.global.f32 %f3, [%rd10];\n\
    add.u64 %rd11, %rd6, %rd9;\n\
    ld.global.f32 %f13, [%rd11];\n\
    add.u64 %rd11, %rd7, %rd9;\n\
    ld.global.f32 %f14, [%rd11];\n\
    sub.rn.f32 %f3, %f3, %f6;\n\
    mul.rn.f32 %f3, %f3, %f12;\n\
    fma.rn.f32 %f3, %f3, %f13, %f14;\n\
    add.u64 %rd10, %rd8, %rd9;\n\
    st.global.f32 [%rd10], %f3;\n\
    add.u32 %r3, %r3, 32;\n\
    bra L_norm_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) single-token bidirectional ViT MHA kernel (`1` warp per head,
/// `0` shared memory, `num_kv_heads == num_heads`, `is_causal = false`, `scale = head_dim^-0.5`).
pub const VIT_MHA_STEP_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_vit_mha_step_f32(\n\
    .param .u64 param_q,\n\
    .param .u64 param_k_all,\n\
    .param .u64 param_v_all,\n\
    .param .u64 param_out,\n\
    .param .u64 param_scores,\n\
    .param .u32 param_seq_len,\n\
    .param .u32 param_num_heads,\n\
    .param .u32 param_head_dim\n\
)\n\
{\n\
    .reg .pred %p<8>;\n\
    .reg .b32 %r<14>;\n\
    .reg .b64 %rd<18>;\n\
    .reg .f32 %f<18>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    setp.ne.u32 %p0, %r0, 32;\n\
    @%p0 bra L_done;\n\
    ld.param.u32 %r1, [param_seq_len];\n\
    ld.param.u32 %r2, [param_num_heads];\n\
    ld.param.u32 %r3, [param_head_dim];\n\
    setp.eq.u32 %p0, %r1, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 0;\n\
    @%p0 bra L_done;\n\
\n\
    mov.u32 %r4, %ctaid.x;\n\
    mov.u32 %r5, %tid.x;\n\
    setp.ge.u32 %p0, %r4, %r2;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd1, [param_q];\n\
    ld.param.u64 %rd2, [param_k_all];\n\
    ld.param.u64 %rd3, [param_v_all];\n\
    ld.param.u64 %rd4, [param_out];\n\
    ld.param.u64 %rd5, [param_scores];\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
\n\
    mul.lo.u32 %r6, %r2, %r3;\n\
    mul.wide.u32 %rd6, %r4, %r3;\n\
    shl.b64 %rd6, %rd6, 2;\n\
    add.u64 %rd7, %rd1, %rd6;\n\
    add.u64 %rd8, %rd4, %rd6;\n\
    mul.wide.u32 %rd9, %r4, %r1;\n\
    shl.b64 %rd9, %rd9, 2;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
\n\
    cvt.rn.f32.u32 %f1, %r3;\n\
    sqrt.rn.f32 %f1, %f1;\n\
    mov.f32 %f2, 0f3F800000;\n\
    div.rn.f32 %f3, %f2, %f1;\n\
\n\
    mov.f32 %f4, 0fFF800000;\n\
    mov.u32 %r7, 0;\n\
L_score_t:\n\
    setp.ge.u32 %p1, %r7, %r1;\n\
    @%p1 bra L_softmax;\n\
    mul.wide.u32 %rd11, %r7, %r6;\n\
    shl.b64 %rd11, %rd11, 2;\n\
    add.u64 %rd12, %rd2, %rd11;\n\
    add.u64 %rd12, %rd12, %rd6;\n\
\n\
    mov.f32 %f5, 0f00000000;\n\
    mov.u32 %r8, %r5;\n\
L_dot_d:\n\
    setp.ge.u32 %p2, %r8, %r3;\n\
    @%p2 bra L_dot_red;\n\
    mul.wide.u32 %rd13, %r8, 4;\n\
    add.u64 %rd14, %rd7, %rd13;\n\
    add.u64 %rd15, %rd12, %rd13;\n\
    ld.global.f32 %f6, [%rd14];\n\
    ld.global.f32 %f7, [%rd15];\n\
    fma.rn.f32 %f5, %f6, %f7, %f5;\n\
    add.u32 %r8, %r8, 32;\n\
    bra L_dot_d;\n\
\n\
L_dot_red:\n\
    mov.b32 %r9, %f5;\n\
    shfl.sync.bfly.b32 %r10, %r9, 16, 31, 0xffffffff;\n\
    mov.b32 %f8, %r10;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
    mov.b32 %r9, %f5;\n\
    shfl.sync.bfly.b32 %r10, %r9, 8, 31, 0xffffffff;\n\
    mov.b32 %f8, %r10;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
    mov.b32 %r9, %f5;\n\
    shfl.sync.bfly.b32 %r10, %r9, 4, 31, 0xffffffff;\n\
    mov.b32 %f8, %r10;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
    mov.b32 %r9, %f5;\n\
    shfl.sync.bfly.b32 %r10, %r9, 2, 31, 0xffffffff;\n\
    mov.b32 %f8, %r10;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
    mov.b32 %r9, %f5;\n\
    shfl.sync.bfly.b32 %r10, %r9, 1, 31, 0xffffffff;\n\
    mov.b32 %f8, %r10;\n\
    add.rn.f32 %f5, %f5, %f8;\n\
\n\
    mul.rn.f32 %f5, %f5, %f3;\n\
    max.f32 %f4, %f4, %f5;\n\
    setp.eq.u32 %p3, %r5, 0;\n\
    @%p3 bra L_store_s;\n\
    bra L_next_t;\n\
L_store_s:\n\
    mul.wide.u32 %rd13, %r7, 4;\n\
    add.u64 %rd14, %rd10, %rd13;\n\
    st.global.f32 [%rd14], %f5;\n\
L_next_t:\n\
    add.u32 %r7, %r7, 1;\n\
    bra L_score_t;\n\
\n\
L_softmax:\n\
    membar.cta;\n\
    bar.sync 0;\n\
    mov.f32 %f9, 0f00000000;\n\
    mov.f32 %f10, 0f3FB8AA3B;\n\
    mov.f32 %f11, 0fC2FC0000;\n\
    mov.f32 %f12, 0f00000000;\n\
    mov.u32 %r7, %r5;\n\
L_exp_t:\n\
    setp.ge.u32 %p4, %r7, %r1;\n\
    @%p4 bra L_exp_red;\n\
    mul.wide.u32 %rd13, %r7, 4;\n\
    add.u64 %rd14, %rd10, %rd13;\n\
    ld.global.f32 %f13, [%rd14];\n\
    sub.rn.f32 %f13, %f13, %f4;\n\
    mul.rn.f32 %f13, %f13, %f10;\n\
    max.f32 %f13, %f13, %f11;\n\
    min.f32 %f13, %f13, %f12;\n\
    ex2.approx.f32 %f13, %f13;\n\
    st.global.f32 [%rd14], %f13;\n\
    add.rn.f32 %f9, %f9, %f13;\n\
    add.u32 %r7, %r7, 32;\n\
    bra L_exp_t;\n\
\n\
L_exp_red:\n\
    mov.b32 %r9, %f9;\n\
    shfl.sync.bfly.b32 %r10, %r9, 16, 31, 0xffffffff;\n\
    mov.b32 %f8, %r10;\n\
    add.rn.f32 %f9, %f9, %f8;\n\
    mov.b32 %r9, %f9;\n\
    shfl.sync.bfly.b32 %r10, %r9, 8, 31, 0xffffffff;\n\
    mov.b32 %f8, %r10;\n\
    add.rn.f32 %f9, %f9, %f8;\n\
    mov.b32 %r9, %f9;\n\
    shfl.sync.bfly.b32 %r10, %r9, 4, 31, 0xffffffff;\n\
    mov.b32 %f8, %r10;\n\
    add.rn.f32 %f9, %f9, %f8;\n\
    mov.b32 %r9, %f9;\n\
    shfl.sync.bfly.b32 %r10, %r9, 2, 31, 0xffffffff;\n\
    mov.b32 %f8, %r10;\n\
    add.rn.f32 %f9, %f9, %f8;\n\
    mov.b32 %r9, %f9;\n\
    shfl.sync.bfly.b32 %r10, %r9, 1, 31, 0xffffffff;\n\
    mov.b32 %f8, %r10;\n\
    add.rn.f32 %f9, %f9, %f8;\n\
\n\
    membar.cta;\n\
    bar.sync 0;\n\
    setp.gt.f32 %p7, %f9, %f12;\n\
    mov.f32 %f14, 0f00000000;\n\
    @%p7 div.rn.f32 %f14, %f2, %f9;\n\
\n\
    mov.u32 %r8, %r5;\n\
L_out_d:\n\
    setp.ge.u32 %p5, %r8, %r3;\n\
    @%p5 bra L_done;\n\
    mov.f32 %f15, 0f00000000;\n\
    mov.u32 %r7, 0;\n\
L_val_t:\n\
    setp.ge.u32 %p6, %r7, %r1;\n\
    @%p6 bra L_store_out;\n\
    mul.wide.u32 %rd13, %r7, 4;\n\
    add.u64 %rd14, %rd10, %rd13;\n\
    ld.global.f32 %f16, [%rd14];\n\
    mul.rn.f32 %f16, %f16, %f14;\n\
    mul.wide.u32 %rd11, %r7, %r6;\n\
    shl.b64 %rd11, %rd11, 2;\n\
    add.u64 %rd15, %rd3, %rd11;\n\
    add.u64 %rd15, %rd15, %rd6;\n\
    mul.wide.u32 %rd16, %r8, 4;\n\
    add.u64 %rd17, %rd15, %rd16;\n\
    ld.global.f32 %f17, [%rd17];\n\
    fma.rn.f32 %f15, %f16, %f17, %f15;\n\
    add.u32 %r7, %r7, 1;\n\
    bra L_val_t;\n\
\n\
L_store_out:\n\
    mul.wide.u32 %rd16, %r8, 4;\n\
    add.u64 %rd17, %rd8, %rd16;\n\
    st.global.f32 [%rd17], %f15;\n\
    add.u32 %r8, %r8, 32;\n\
    bra L_out_d;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Register built-in vision PTX 7.0 kernels onto `cortex` (also ensures shared text kernels are loaded).
pub fn load_builtin_vision_kernels(cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
    let _ = BUILTIN_HOT_GEMM_F32_M4_MODULE_ID;
    load_builtin_hot_kernels(cortex)?;
    cortex.load_module_image(
        BUILTIN_LAYERNORM_F32_MODULE_ID,
        LAYERNORM_F32_PTX,
        LAYERNORM_F32_ENTRY_SYMBOL,
    )?;
    cortex.load_module_image(
        BUILTIN_VIT_MHA_STEP_F32_MODULE_ID,
        VIT_MHA_STEP_F32_PTX,
        VIT_MHA_STEP_F32_ENTRY_SYMBOL,
    )?;
    for &(module_id, ptx, entry) in BUILTIN_VISION_EXTRA_PTX_MODULES {
        if cortex.query_kernel_jit_attr(module_id).is_err() {
            cortex.load_module_image(module_id, ptx, entry)?;
        }
    }
    for &(module_id, ptx, entry) in BUILTIN_VISION_BATCHED_PTX_MODULES {
        if cortex.query_kernel_jit_attr(module_id).is_err() {
            cortex.load_module_image(module_id, ptx, entry)?;
        }
    }
    Ok(())
}

#[inline]
fn vis_err(reason: &'static str) -> CortexError {
    CortexError::ModuleImageInvalid {
        module_id: "saebyeok-vis".to_string(),
        reason,
    }
}

#[inline]
fn align_up_64(n: usize) -> Result<usize, CortexError> {
    let rem = n & 63;
    if rem == 0 {
        Ok(n)
    } else {
        n.checked_add(64 - rem)
            .ok_or(CortexError::InvalidKernelLaunchConfig)
    }
}

#[inline]
fn write_f32_slice_le(src: &[f32], dst: &mut [u8]) {
    for (&v, chunk) in src.iter().zip(dst.chunks_exact_mut(4)) {
        chunk.copy_from_slice(&v.to_le_bytes());
    }
}

#[inline]
fn read_f32_slice_le(src: &[u8], dst: &mut [f32]) {
    for (chunk, out) in src.chunks_exact(4).zip(dst.iter_mut()) {
        *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
}

#[derive(Debug, Clone, Copy)]
struct VisTensorRef {
    dtype: HotTensorDtype,
    rows: u32,
    cols: u32,
    data_offset: usize,
    scale_offset: usize,
}

impl VisTensorRef {
    fn from_desc(desc: &VisionTensorDescriptor) -> Result<Self, CortexError> {
        let dtype = desc
            .dtype_enum()
            .ok_or_else(|| vis_err("unknown vision tensor dtype"))?;
        let data_offset = usize::try_from(desc.data_offset)
            .map_err(|_| vis_err("vision data_offset overflows usize"))?;
        let scale_offset = usize::try_from(desc.scale_offset)
            .map_err(|_| vis_err("vision scale_offset overflows usize"))?;
        Ok(Self {
            dtype,
            rows: desc.rows,
            cols: desc.cols,
            data_offset,
            scale_offset,
        })
    }

    fn require_f32_vec(&self, expected_len: usize) -> Result<(), CortexError> {
        if self.dtype != HotTensorDtype::F32 {
            return Err(vis_err("vision norm/bias tensor must be F32"));
        }
        let elems = (self.rows as usize)
            .checked_mul(self.cols as usize)
            .ok_or_else(|| vis_err("vision tensor elems overflow"))?;
        if elems != expected_len {
            return Err(vis_err("vision norm/bias tensor length mismatch"));
        }
        Ok(())
    }

    fn require_linear(&self, expected_rows: usize, expected_cols: usize) -> Result<(), CortexError> {
        if self.dtype == HotTensorDtype::BF16 {
            return Err(vis_err("vision linear projection does not support BF16"));
        }
        if self.rows as usize != expected_rows || self.cols as usize != expected_cols {
            return Err(vis_err("vision linear projection shape mismatch"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct VisBlockTensors {
    norm1_w: VisTensorRef,
    norm1_b: VisTensorRef,
    qkv_w: VisTensorRef,
    qkv_b: VisTensorRef,
    proj_w: VisTensorRef,
    proj_b: VisTensorRef,
    norm2_w: VisTensorRef,
    norm2_b: VisTensorRef,
    fc1_w: VisTensorRef,
    fc1_b: VisTensorRef,
    fc2_w: VisTensorRef,
    fc2_b: VisTensorRef,
}

/// GPU-resident `.saebyeok-vis` (`DHVIS001`) runtime for native `Qwen/Qwen3.6-35B-A3B` `27L ViT`
/// + `2x2` `PatchMerger` executing on `HotCortexPort` (`CudaDriverCortex` PTX 7.0 & `SimHotCortex`).
#[derive(Debug)]
pub struct VisionGpuModelRuntime {
    header: VisionWeightsHeader,
    gpu_upload_bytes: usize,
    weights_buf: DeviceBufferId,
    released: bool,
    patch_embed_w: VisTensorRef,
    patch_embed_b: VisTensorRef,
    pos_embed_f32: Vec<f32>,
    blocks: Vec<VisBlockTensors>,
    merger_norm_w: VisTensorRef,
    merger_norm_b: VisTensorRef,
    merger_fc1_w: VisTensorRef,
    merger_fc1_b: VisTensorRef,
    merger_fc2_w: VisTensorRef,
    merger_fc2_b: VisTensorRef,
}

impl Drop for VisionGpuModelRuntime {
    fn drop(&mut self) {
        if !self.released {
            UNRELEASED_VISION_RUNTIME_DROPS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[derive(Default)]
struct PartialVisBlock {
    norm1_w: Option<VisTensorRef>,
    norm1_b: Option<VisTensorRef>,
    qkv_w: Option<VisTensorRef>,
    qkv_b: Option<VisTensorRef>,
    proj_w: Option<VisTensorRef>,
    proj_b: Option<VisTensorRef>,
    norm2_w: Option<VisTensorRef>,
    norm2_b: Option<VisTensorRef>,
    fc1_w: Option<VisTensorRef>,
    fc1_b: Option<VisTensorRef>,
    fc2_w: Option<VisTensorRef>,
    fc2_b: Option<VisTensorRef>,
}

fn stream_vis_crc32c(
    file: &mut File,
    offset: u64,
    len: u64,
    init: u32,
    buf: &mut [u8],
) -> Result<u32, CortexError> {
    if len == 0 {
        return Ok(init);
    }
    file.seek(SeekFrom::Start(offset))
        .map_err(|_| vis_err("failed to seek DHVIS001 during CRC verification"))?;
    let mut crc = init;
    let mut rem = len;
    while rem > 0 {
        let take = (rem as usize).min(buf.len());
        file.read_exact(&mut buf[..take])
            .map_err(|_| vis_err("failed to read DHVIS001 during CRC verification"))?;
        crc = crc32c_update(crc, &buf[..take]);
        rem -= take as u64;
    }
    Ok(crc)
}

fn read_f32_vec_from_file(file: &mut File, tref: VisTensorRef) -> Result<Vec<f32>, CortexError> {
    let elems = (tref.rows as usize) * (tref.cols as usize);
    let mut raw = vec![0u8; elems * 4];
    file.seek(SeekFrom::Start(tref.data_offset as u64))
        .map_err(|_| vis_err("failed to seek DHVIS001 F32 bias/pos tensor"))?;
    file.read_exact(&mut raw)
        .map_err(|_| vis_err("failed to read DHVIS001 F32 bias/pos tensor"))?;
    let mut out = vec![0.0f32; elems];
    read_f32_slice_le(&raw, &mut out);
    Ok(out)
}

fn read_f32_vec_from_slice(img: &[u8], tref: VisTensorRef) -> Vec<f32> {
    let elems = (tref.rows as usize) * (tref.cols as usize);
    let mut out = vec![0.0f32; elems];
    read_f32_slice_le(&img[tref.data_offset..tref.data_offset + elems * 4], &mut out);
    out
}

impl VisionGpuModelRuntime {
    fn parse_and_build<F>(
        cortex: &mut dyn HotCortexPort,
        header: VisionWeightsHeader,
        descriptors: &[VisionTensorDescriptor],
        weights_buf: DeviceBufferId,
        gpu_upload_bytes: usize,
        mut load_f32_vec: F,
    ) -> Result<Self, CortexError>
    where
        F: FnMut(VisTensorRef) -> Result<Vec<f32>, CortexError>,
    {
        let h = header.hidden_size as usize;
        let inter = header.intermediate_size as usize;
        let out_h = header.out_hidden_size as usize;
        let patch_in = header.patch_input_dim();
        let merge_h = header.merger_hidden_dim();
        let pos_n = header.num_position_embeddings as usize;
        let depth = header.depth as usize;

        let mut patch_w = None;
        let mut patch_b = None;
        let mut pos_emb = None;
        let mut m_norm_w = None;
        let mut m_norm_b = None;
        let mut m_fc1_w = None;
        let mut m_fc1_b = None;
        let mut m_fc2_w = None;
        let mut m_fc2_b = None;
        let mut partial_blocks: Vec<PartialVisBlock> =
            (0..depth).map(|_| PartialVisBlock::default()).collect();

        for desc in descriptors {
            let role = desc
                .role_enum()
                .ok_or_else(|| vis_err("unknown VisionTensorRole"))?;
            let tref = VisTensorRef::from_desc(desc)?;
            if desc.layer_idx == VISION_LAYER_GLOBAL {
                match role {
                    VisionTensorRole::PatchEmbedProjWeight => patch_w = Some(tref),
                    VisionTensorRole::PatchEmbedProjBias => patch_b = Some(tref),
                    VisionTensorRole::PosEmbedWeight => pos_emb = Some(tref),
                    VisionTensorRole::MergerNormWeight => m_norm_w = Some(tref),
                    VisionTensorRole::MergerNormBias => m_norm_b = Some(tref),
                    VisionTensorRole::MergerLinearFc1Weight => m_fc1_w = Some(tref),
                    VisionTensorRole::MergerLinearFc1Bias => m_fc1_b = Some(tref),
                    VisionTensorRole::MergerLinearFc2Weight => m_fc2_w = Some(tref),
                    VisionTensorRole::MergerLinearFc2Bias => m_fc2_b = Some(tref),
                    _ => return Err(vis_err("block role marked VISION_LAYER_GLOBAL")),
                }
            } else {
                let b = &mut partial_blocks[desc.layer_idx as usize];
                match role {
                    VisionTensorRole::BlockNorm1Weight => b.norm1_w = Some(tref),
                    VisionTensorRole::BlockNorm1Bias => b.norm1_b = Some(tref),
                    VisionTensorRole::BlockAttnQkvWeight => b.qkv_w = Some(tref),
                    VisionTensorRole::BlockAttnQkvBias => b.qkv_b = Some(tref),
                    VisionTensorRole::BlockAttnProjWeight => b.proj_w = Some(tref),
                    VisionTensorRole::BlockAttnProjBias => b.proj_b = Some(tref),
                    VisionTensorRole::BlockNorm2Weight => b.norm2_w = Some(tref),
                    VisionTensorRole::BlockNorm2Bias => b.norm2_b = Some(tref),
                    VisionTensorRole::BlockMlpFc1Weight => b.fc1_w = Some(tref),
                    VisionTensorRole::BlockMlpFc1Bias => b.fc1_b = Some(tref),
                    VisionTensorRole::BlockMlpFc2Weight => b.fc2_w = Some(tref),
                    VisionTensorRole::BlockMlpFc2Bias => b.fc2_b = Some(tref),
                    _ => return Err(vis_err("global vision role assigned a block layer_idx")),
                }
            }
        }

        let patch_embed_w = patch_w.ok_or_else(|| vis_err("missing PatchEmbedProjWeight"))?;
        patch_embed_w.require_linear(h, patch_in)?;
        let patch_embed_b_ref = patch_b.ok_or_else(|| vis_err("missing PatchEmbedProjBias"))?;
        patch_embed_b_ref.require_f32_vec(h)?;
        let pos_emb_ref = pos_emb.ok_or_else(|| vis_err("missing PosEmbedWeight"))?;
        pos_emb_ref.require_f32_vec(pos_n * h)?;

        let merger_norm_w = m_norm_w.ok_or_else(|| vis_err("missing MergerNormWeight"))?;
        let merger_norm_b = m_norm_b.ok_or_else(|| vis_err("missing MergerNormBias"))?;
        let merger_norm_dim = if header.use_postshuffle_norm() {
            merge_h
        } else {
            h
        };
        merger_norm_w.require_f32_vec(merger_norm_dim)?;
        merger_norm_b.require_f32_vec(merger_norm_dim)?;
        let merger_fc1_w = m_fc1_w.ok_or_else(|| vis_err("missing MergerLinearFc1Weight"))?;
        merger_fc1_w.require_linear(merge_h, merge_h)?;
        let merger_fc1_b_ref = m_fc1_b.ok_or_else(|| vis_err("missing MergerLinearFc1Bias"))?;
        merger_fc1_b_ref.require_f32_vec(merge_h)?;
        let merger_fc2_w = m_fc2_w.ok_or_else(|| vis_err("missing MergerLinearFc2Weight"))?;
        merger_fc2_w.require_linear(out_h, merge_h)?;
        let merger_fc2_b_ref = m_fc2_b.ok_or_else(|| vis_err("missing MergerLinearFc2Bias"))?;
        merger_fc2_b_ref.require_f32_vec(out_h)?;

        let mut blocks = Vec::with_capacity(depth);
        for pb in partial_blocks {
            let norm1_w = pb.norm1_w.ok_or_else(|| vis_err("missing BlockNorm1Weight"))?;
            let norm1_b = pb.norm1_b.ok_or_else(|| vis_err("missing BlockNorm1Bias"))?;
            let qkv_w = pb.qkv_w.ok_or_else(|| vis_err("missing BlockAttnQkvWeight"))?;
            let qkv_b_ref = pb.qkv_b.ok_or_else(|| vis_err("missing BlockAttnQkvBias"))?;
            let proj_w = pb.proj_w.ok_or_else(|| vis_err("missing BlockAttnProjWeight"))?;
            let proj_b_ref = pb.proj_b.ok_or_else(|| vis_err("missing BlockAttnProjBias"))?;
            let norm2_w = pb.norm2_w.ok_or_else(|| vis_err("missing BlockNorm2Weight"))?;
            let norm2_b = pb.norm2_b.ok_or_else(|| vis_err("missing BlockNorm2Bias"))?;
            let fc1_w = pb.fc1_w.ok_or_else(|| vis_err("missing BlockMlpFc1Weight"))?;
            let fc1_b_ref = pb.fc1_b.ok_or_else(|| vis_err("missing BlockMlpFc1Bias"))?;
            let fc2_w = pb.fc2_w.ok_or_else(|| vis_err("missing BlockMlpFc2Weight"))?;
            let fc2_b_ref = pb.fc2_b.ok_or_else(|| vis_err("missing BlockMlpFc2Bias"))?;

            norm1_w.require_f32_vec(h)?;
            norm1_b.require_f32_vec(h)?;
            qkv_w.require_linear(3 * h, h)?;
            qkv_b_ref.require_f32_vec(3 * h)?;
            proj_w.require_linear(h, h)?;
            proj_b_ref.require_f32_vec(h)?;
            norm2_w.require_f32_vec(h)?;
            norm2_b.require_f32_vec(h)?;
            fc1_w.require_linear(inter, h)?;
            fc1_b_ref.require_f32_vec(inter)?;
            fc2_w.require_linear(h, inter)?;
            fc2_b_ref.require_f32_vec(h)?;

            blocks.push(VisBlockTensors {
                norm1_w,
                norm1_b,
                qkv_w,
                qkv_b: qkv_b_ref,
                proj_w,
                proj_b: proj_b_ref,
                norm2_w,
                norm2_b,
                fc1_w,
                fc1_b: fc1_b_ref,
                fc2_w,
                fc2_b: fc2_b_ref,
            });
        }

        let pos_embed_f32 = load_f32_vec(pos_emb_ref)?;

        load_builtin_vision_kernels(cortex)?;

        Ok(Self {
            header,
            gpu_upload_bytes,
            weights_buf,
            released: false,
            patch_embed_w,
            patch_embed_b: patch_embed_b_ref,
            pos_embed_f32,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b: merger_fc1_b_ref,
            merger_fc2_w,
            merger_fc2_b: merger_fc2_b_ref,
        })
    }

    /// Stream-validate and upload `.saebyeok-vis` (`DHVIS001`) into GPU VRAM in bounded `<= 16 MiB` chunks.
    pub fn load_from_file(
        cortex: &mut dyn HotCortexPort,
        vis_path: &Path,
    ) -> Result<Self, CortexError> {
        let mut file =
            File::open(vis_path).map_err(|_| vis_err("failed to open DHVIS001 file"))?;
        let file_len = file
            .metadata()
            .map_err(|_| vis_err("failed to stat DHVIS001 file"))?
            .len();
        if file_len < VISION_WEIGHTS_HEADER_SIZE as u64 {
            return Err(vis_err("DHVIS001 file shorter than 64B header"));
        }
        let mut hdr_buf = [0u8; VISION_WEIGHTS_HEADER_SIZE];
        file.read_exact(&mut hdr_buf)
            .map_err(|_| vis_err("failed to read DHVIS001 header"))?;
        let preview = VisionWeightsHeader::from_le_bytes(&hdr_buf);
        let desc_bytes = (preview.tensor_count as usize)
            .checked_mul(VISION_TENSOR_DESCRIPTOR_SIZE)
            .ok_or_else(|| vis_err("DHVIS001 descriptor table size overflow"))?;
        if (desc_bytes as u64) > file_len.saturating_sub(VISION_WEIGHTS_HEADER_SIZE as u64) {
            return Err(vis_err("DHVIS001 descriptor table exceeds file length"));
        }
        let mut desc_table = vec![0u8; desc_bytes];
        file.read_exact(&mut desc_table)
            .map_err(|_| vis_err("failed to read DHVIS001 descriptor table"))?;

        let (header, descriptors) =
            validate_vision_weights_metadata(file_len, &hdr_buf, &desc_table)
                .map_err(|_| vis_err("DHVIS001 metadata validation failed"))?;

        let chunk_cap = (file_len as usize).clamp(4096, VIS_STREAM_CHUNK_BYTES);
        let mut chunk_buf = vec![0u8; chunk_cap];
        for desc in &descriptors {
            let mut crc =
                stream_vis_crc32c(&mut file, desc.data_offset, desc.data_len, 0, &mut chunk_buf)?;
            if desc.scale_len > 0 {
                crc = stream_vis_crc32c(
                    &mut file,
                    desc.scale_offset,
                    desc.scale_len,
                    crc,
                    &mut chunk_buf,
                )?;
            }
            if crc != desc.payload_crc32c {
                return Err(vis_err("DHVIS001 payload CRC32C mismatch"));
            }
        }

        let upload_len = usize::try_from(file_len)
            .map_err(|_| vis_err("DHVIS001 file length overflows usize"))?;
        let weights_buf = cortex.alloc_device_buffer(upload_len)?;
        file.seek(SeekFrom::Start(0)).map_err(|_| {
            let _ = cortex.free_device_buffer(weights_buf);
            vis_err("failed to rewind DHVIS001 for GPU upload")
        })?;
        let mut off = 0usize;
        while off < upload_len {
            let take = (upload_len - off).min(chunk_buf.len());
            if file.read_exact(&mut chunk_buf[..take]).is_err() {
                let _ = cortex.free_device_buffer(weights_buf);
                return Err(vis_err("failed to read DHVIS001 upload chunk"));
            }
            if let Err(e) = cortex.upload_device_buffer(weights_buf, off, &chunk_buf[..take]) {
                let _ = cortex.free_device_buffer(weights_buf);
                return Err(e);
            }
            off += take;
        }
        drop(chunk_buf);

        match Self::parse_and_build(cortex, header, &descriptors, weights_buf, upload_len, |tref| {
            read_f32_vec_from_file(&mut file, tref)
        }) {
            Ok(rt) => Ok(rt),
            Err(e) => {
                let _ = cortex.free_device_buffer(weights_buf);
                Err(e)
            }
        }
    }

    /// Validate an in-memory `.saebyeok-vis` (`DHVIS001`) image and upload it into GPU VRAM.
    pub fn load_from_bytes(
        cortex: &mut dyn HotCortexPort,
        vis_bytes: &[u8],
    ) -> Result<Self, CortexError> {
        let (header, descriptors) = validate_vision_weights_image(vis_bytes)
            .map_err(|_| vis_err("DHVIS001 image validation failed"))?;
        let weights_buf = cortex.alloc_device_buffer(vis_bytes.len())?;
        if let Err(e) = cortex.upload_device_buffer(weights_buf, 0, vis_bytes) {
            let _ = cortex.free_device_buffer(weights_buf);
            return Err(e);
        }
        match Self::parse_and_build(
            cortex,
            header,
            &descriptors,
            weights_buf,
            vis_bytes.len(),
            |tref| Ok(read_f32_vec_from_slice(vis_bytes, tref)),
        ) {
            Ok(rt) => Ok(rt),
            Err(e) => {
                let _ = cortex.free_device_buffer(weights_buf);
                Err(e)
            }
        }
    }

    #[must_use]
    pub const fn header(&self) -> &VisionWeightsHeader {
        &self.header
    }

    #[must_use]
    pub const fn gpu_upload_bytes(&self) -> usize {
        self.gpu_upload_bytes
    }

    /// Release GPU VRAM owned by this vision runtime.
    pub fn release(&mut self, cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
        if self.released {
            return Ok(());
        }
        self.released = true;
        cortex.free_device_buffer(self.weights_buf)
    }

    fn launch_residual_add_f32(
        cortex: &mut dyn HotCortexPort,
        dst_buf: DeviceBufferId,
        dst_off: usize,
        src_buf: DeviceBufferId,
        src_off: usize,
        len: usize,
    ) -> Result<(), CortexError> {
        let len_u32 = u32::try_from(len).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let threads = 128u32;
        let blocks = len_u32.max(1).div_ceil(threads);
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID,
            blocks,
            threads,
            0,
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
            KernelArg::U32(len_u32),
            KernelArg::F32(1.0),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    fn launch_vis_gelu_tanh_inplace(
        cortex: &mut dyn HotCortexPort,
        scratch_buf: DeviceBufferId,
        data_off: usize,
        len: usize,
    ) -> Result<(), CortexError> {
        let len_u32 = u32::try_from(len).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let threads = 128u32;
        let blocks = len_u32.max(1).div_ceil(threads);
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_VIS_GELU_TANH_F32_MODULE_ID,
            blocks,
            threads,
            0,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: data_off,
            },
            KernelArg::U32(len_u32),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    fn launch_vis_gelu_erf_inplace(
        cortex: &mut dyn HotCortexPort,
        scratch_buf: DeviceBufferId,
        data_off: usize,
        len: usize,
    ) -> Result<(), CortexError> {
        let len_u32 = u32::try_from(len).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let threads = 128u32;
        let blocks = len_u32.max(1).div_ceil(threads);
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_VIS_GELU_ERF_F32_MODULE_ID,
            blocks,
            threads,
            0,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: data_off,
            },
            KernelArg::U32(len_u32),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    fn launch_vis_bias_add_2d(
        cortex: &mut dyn HotCortexPort,
        out_buf: DeviceBufferId,
        out_off: usize,
        bias_buf: DeviceBufferId,
        bias_off: usize,
        num_rows: usize,
        cols: usize,
    ) -> Result<(), CortexError> {
        let num_rows_u32 =
            u32::try_from(num_rows).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let cols_u32 = u32::try_from(cols).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let total = num_rows_u32
            .checked_mul(cols_u32)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let threads = 128u32;
        let blocks = total.max(1).div_ceil(threads);
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID,
            blocks,
            threads,
            0,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: out_buf,
                byte_offset: out_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: bias_buf,
                byte_offset: bias_off,
            },
            KernelArg::U32(num_rows_u32),
            KernelArg::U32(cols_u32),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_vis_layernorm_batched(
        &self,
        cortex: &mut dyn HotCortexPort,
        scratch_buf: DeviceBufferId,
        x_off: usize,
        w_ref: VisTensorRef,
        b_ref: VisTensorRef,
        out_off: usize,
        num_rows: usize,
        dim: usize,
    ) -> Result<(), CortexError> {
        let num_rows_u32 =
            u32::try_from(num_rows).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let dim_u32 = u32::try_from(dim).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_LAYERNORM_F32_MODULE_ID,
            num_rows_u32.max(1),
            32,
            0,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: x_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.weights_buf,
                byte_offset: w_ref.data_offset,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.weights_buf,
                byte_offset: b_ref.data_offset,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: out_off,
            },
            KernelArg::U32(num_rows_u32),
            KernelArg::U32(dim_u32),
            KernelArg::F32(VISION_LAYERNORM_EPS),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_vis_qkv_split_rope_2d(
        cortex: &mut dyn HotCortexPort,
        scratch_buf: DeviceBufferId,
        qkv_off: usize,
        rope_cos_off: usize,
        rope_sin_off: usize,
        q_all_off: usize,
        k_all_off: usize,
        v_all_off: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), CortexError> {
        if head_dim < 2 || head_dim % 2 != 0 {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let seq_u32 = u32::try_from(seq_len).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let heads_u32 =
            u32::try_from(num_heads).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let hd_u32 =
            u32::try_from(head_dim).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let half_u32 = hd_u32 / 2;
        let total_pairs = seq_u32
            .checked_mul(heads_u32)
            .and_then(|v| v.checked_mul(half_u32))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let threads = 256u32;
        let blocks = total_pairs.max(1).div_ceil(threads);
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_VIS_QKV_SPLIT_ROPE_2D_F32_MODULE_ID,
            blocks,
            threads,
            0,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: qkv_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: rope_cos_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: rope_sin_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: q_all_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: k_all_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: v_all_off,
            },
            KernelArg::U32(seq_u32),
            KernelArg::U32(heads_u32),
            KernelArg::U32(hd_u32),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_vis_mha_batched(
        cortex: &mut dyn HotCortexPort,
        scratch_buf: DeviceBufferId,
        q_all_off: usize,
        k_all_off: usize,
        v_all_off: usize,
        attn_inner_off: usize,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), CortexError> {
        if head_dim == 0 || head_dim > 128 || head_dim % 2 != 0 {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let seq_u32 = u32::try_from(seq_len).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let heads_u32 =
            u32::try_from(num_heads).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let hd_u32 =
            u32::try_from(head_dim).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let num_blocks = seq_u32
            .checked_mul(heads_u32)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_VIS_MHA_BATCHED_F32_MODULE_ID,
            num_blocks.max(1),
            32,
            0,
        );
        let args = [
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: q_all_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: k_all_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: v_all_off,
            },
            KernelArg::DeviceBuffer {
                buffer_id: scratch_buf,
                byte_offset: attn_inner_off,
            },
            KernelArg::U32(seq_u32),
            KernelArg::U32(heads_u32),
            KernelArg::U32(hd_u32),
        ];
        cortex.launch_kernel_with_args(&spec, &args)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_vis_linear_batched(
        &self,
        cortex: &mut dyn HotCortexPort,
        tref: VisTensorRef,
        bias_ref: VisTensorRef,
        scratch_buf: DeviceBufferId,
        x_f32_off: usize,
        act_i8_off: usize,
        act_scales_off: usize,
        out_off: usize,
        num_rows: usize,
    ) -> Result<(), CortexError> {
        let rows = tref.rows as usize;
        let cols = tref.cols as usize;
        let num_rows_u32 =
            u32::try_from(num_rows).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        if num_rows_u32 == 0 {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let num_tiles = num_rows_u32.div_ceil(8);
        match tref.dtype {
            HotTensorDtype::I8RowScale => {
                let act_i8_stride_bytes = (cols + 3) & !3;
                let act_stride_u32 = u32::try_from(act_i8_stride_bytes)
                    .map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
                let quant_spec = KernelLaunchSpec::single_layer_1d(
                    BUILTIN_BATCH_QUANTIZE_ROW_I8_F32_MODULE_ID,
                    num_rows_u32,
                    256,
                    0,
                );
                let quant_args = [
                    KernelArg::DeviceBuffer {
                        buffer_id: scratch_buf,
                        byte_offset: x_f32_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: scratch_buf,
                        byte_offset: act_i8_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: scratch_buf,
                        byte_offset: act_scales_off,
                    },
                    KernelArg::U32(tref.cols),
                    KernelArg::U32(num_rows_u32),
                    KernelArg::U32(tref.cols),
                    KernelArg::U32(act_stride_u32),
                ];
                cortex.launch_kernel_with_args(&quant_spec, &quant_args)?;

                let warps_per_block = if tref.rows <= 256 { 4u32 } else { 8u32 };
                let row_blocks = tref.rows.max(1).div_ceil(warps_per_block);
                let grid_blocks = num_tiles
                    .checked_mul(row_blocks)
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                let spec = KernelLaunchSpec::single_layer_1d(
                    BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
                    grid_blocks,
                    warps_per_block * 32,
                    0,
                );
                let args = [
                    KernelArg::DeviceBuffer {
                        buffer_id: self.weights_buf,
                        byte_offset: tref.data_offset,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.weights_buf,
                        byte_offset: tref.scale_offset,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: scratch_buf,
                        byte_offset: act_i8_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: scratch_buf,
                        byte_offset: act_scales_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: scratch_buf,
                        byte_offset: out_off,
                    },
                    KernelArg::U32(tref.rows),
                    KernelArg::U32(tref.cols),
                    KernelArg::U32(num_rows_u32),
                    KernelArg::U32(act_stride_u32),
                    KernelArg::U32(tref.rows),
                ];
                cortex.launch_kernel_with_args(&spec, &args)?;
            }
            HotTensorDtype::F32 => {
                let warps_per_block = if tref.rows > 256 {
                    8u32
                } else if tref.rows >= 64 {
                    4u32
                } else {
                    1u32
                };
                let row_blocks = tref.rows.max(1).div_ceil(warps_per_block);
                let grid_blocks = num_tiles
                    .checked_mul(row_blocks)
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                let spec = KernelLaunchSpec::single_layer_1d(
                    BUILTIN_VIS_F32_GEMM_BATCHED_F32_MODULE_ID,
                    grid_blocks,
                    warps_per_block * 32,
                    0,
                );
                let args = [
                    KernelArg::DeviceBuffer {
                        buffer_id: self.weights_buf,
                        byte_offset: tref.data_offset,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: scratch_buf,
                        byte_offset: x_f32_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: scratch_buf,
                        byte_offset: out_off,
                    },
                    KernelArg::U32(tref.rows),
                    KernelArg::U32(tref.cols),
                    KernelArg::U32(num_rows_u32),
                    KernelArg::U32(tref.cols),
                    KernelArg::U32(tref.rows),
                ];
                cortex.launch_kernel_with_args(&spec, &args)?;
            }
            HotTensorDtype::BF16 => return Err(vis_err("BF16 unsupported in vision linear")),
        }

        // Single-launch 2D row-broadcast bias add on GPU (0 host-GPU roundtrips, 0 per-row loop).
        Self::launch_vis_bias_add_2d(
            cortex,
            scratch_buf,
            out_off,
            self.weights_buf,
            bias_ref.data_offset,
            num_rows,
            rows,
        )
    }

    /// Preprocess and encode an `RgbImage` on GPU (`CudaDriver` PTX 7.0 or `SimHotCortex`)
    /// into `[merged_tokens, out_hidden_size]` multimodal embeddings.
    pub fn encode_image(
        &self,
        cortex: &mut dyn HotCortexPort,
        image: &RgbImage,
    ) -> Result<VisionEncodedOutput, CortexError> {
        let prep = preprocess_image_to_patches(
            image,
            self.header.patch_size as usize,
            self.header.temporal_patch_size as usize,
            self.header.spatial_merge_size as usize,
        )
        .map_err(|_| vis_err("image preprocessing failed"))?;
        self.encode_patches(cortex, &prep)
    }

    /// Encode preprocessed `2x2` spatial-merge patches on GPU into `[merged_tokens, out_hidden_size]`
    /// with full GPU-resident batched `27L ViT` + `PatchMerger` execution (upload inputs ONCE,
    /// download output ONCE, zero intermediate host-GPU roundtrips).
    pub fn encode_patches(
        &self,
        cortex: &mut dyn HotCortexPort,
        prep: &PreprocessedVisionPatches,
    ) -> Result<VisionEncodedOutput, CortexError> {
        if self.released {
            return Err(CortexError::InvalidDeviceBuffer(self.weights_buf));
        }
        let seq_len = prep.seq_len;
        let h = self.header.hidden_size as usize;
        let inter = self.header.intermediate_size as usize;
        let out_h = self.header.out_hidden_size as usize;
        let num_heads = self.header.num_heads as usize;
        let head_dim = self.header.head_dim();
        let half = head_dim / 2;
        let merge_sq = (self.header.spatial_merge_size as usize)
            * (self.header.spatial_merge_size as usize);
        if seq_len == 0 || merge_sq == 0 || seq_len % merge_sq != 0 {
            return Err(vis_err("invalid vision seq_len for spatial merge"));
        }
        let merge_h = self.header.merger_hidden_dim();
        let merged_tokens = seq_len / merge_sq;

        let max_gelu_elems = (seq_len * inter).max(merged_tokens * merge_h).max(16);
        let max_act_i8_bytes = (seq_len * ((prep.patch_dim.max(h).max(inter) + 3) & !3))
            .max(merged_tokens * ((merge_h + 3) & !3))
            .max(64);

        // Allocate a single GPU scratch arena holding all batched ViT activations (freed on return).
        let mut cursor = 0usize;
        let mut alloc_span = |bytes: usize| -> Result<usize, CortexError> {
            let off = cursor;
            cursor = cursor
                .checked_add(align_up_64(bytes.max(64))?)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            Ok(off)
        };
        let patches_off = alloc_span(seq_len * prep.patch_dim * 4)?;
        let pos_embed_off = alloc_span(seq_len * h * 4)?;
        let x_off = alloc_span(seq_len * h * 4)?;
        let norm_off = alloc_span(seq_len * h * 4)?;
        let qkv_off = alloc_span(seq_len * 3 * h * 4)?;
        let q_all_off = alloc_span(seq_len * h * 4)?;
        let k_all_off = alloc_span(seq_len * h * 4)?;
        let v_all_off = alloc_span(seq_len * h * 4)?;
        let attn_inner_off = alloc_span(seq_len * h * 4)?;
        let attn_out_off = alloc_span(seq_len * h * 4)?;
        let mlp_hid_off = alloc_span(max_gelu_elems * 4)?;
        let out_embeds_off = alloc_span(merged_tokens * out_h * 4)?;
        let act_i8_off = alloc_span(max_act_i8_bytes)?;
        let act_scales_off = alloc_span(seq_len.max(merged_tokens) * 4)?;
        let rope_cos_off = alloc_span(seq_len * half * 4)?;
        let rope_sin_off = alloc_span(seq_len * half * 4)?;
        let use_batched_mha = head_dim <= 128 && head_dim % 2 == 0;
        let mha_scores_off = if use_batched_mha {
            0
        } else {
            alloc_span(num_heads * seq_len * 4)?
        };
        let scratch_buf = cortex.alloc_device_buffer(cursor)?;

        let result = (|| -> Result<VisionEncodedOutput, CortexError> {
            // Prepare host inputs and upload ONCE before GPU execution.
            let max_upload_elems = (seq_len * prep.patch_dim)
                .max(seq_len * h)
                .max(seq_len * half);
            let mut upload_bytes = vec![0u8; max_upload_elems * 4];
            let patch_bytes = seq_len * prep.patch_dim * 4;
            write_f32_slice_le(&prep.patches_f32, &mut upload_bytes[..patch_bytes]);
            cortex.upload_device_buffer(scratch_buf, patches_off, &upload_bytes[..patch_bytes])?;

            let pos_side = self
                .header
                .pos_grid_side()
                .ok_or_else(|| vis_err("invalid pos_grid_side"))?;
            let mut pos_interp = vec![0.0f32; seq_len * h];
            add_bilinear_pos_embed_f32(
                &mut pos_interp,
                &self.pos_embed_f32,
                pos_side,
                h,
                prep.grid_t,
                prep.grid_h,
                prep.grid_w,
                self.header.spatial_merge_size as usize,
            );
            let seq_h_bytes = seq_len * h * 4;
            write_f32_slice_le(&pos_interp, &mut upload_bytes[..seq_h_bytes]);
            cortex.upload_device_buffer(scratch_buf, pos_embed_off, &upload_bytes[..seq_h_bytes])?;

            let (cos_tbl, sin_tbl) = compute_vision_2d_rope_cos_sin(
                head_dim,
                prep.grid_t,
                prep.grid_h,
                prep.grid_w,
                self.header.spatial_merge_size as usize,
                VISION_ROPE_THETA,
            );
            let rope_tbl_bytes = seq_len * half * 4;
            write_f32_slice_le(&cos_tbl, &mut upload_bytes[..rope_tbl_bytes]);
            cortex.upload_device_buffer(
                scratch_buf,
                rope_cos_off,
                &upload_bytes[..rope_tbl_bytes],
            )?;
            write_f32_slice_le(&sin_tbl, &mut upload_bytes[..rope_tbl_bytes]);
            cortex.upload_device_buffer(
                scratch_buf,
                rope_sin_off,
                &upload_bytes[..rope_tbl_bytes],
            )?;

            // 1. Batched PatchEmbed projection + 2D bias on GPU
            self.launch_vis_linear_batched(
                cortex,
                self.patch_embed_w,
                self.patch_embed_b,
                scratch_buf,
                patches_off,
                act_i8_off,
                act_scales_off,
                x_off,
                seq_len,
            )?;

            // 2. Add bilinearly interpolated pos_embed on GPU
            Self::launch_residual_add_f32(
                cortex,
                scratch_buf,
                x_off,
                scratch_buf,
                pos_embed_off,
                seq_len * h,
            )?;

            let h_bytes = h * 4;
            let mha_fallback_spec = KernelLaunchSpec::single_layer_1d(
                BUILTIN_VIT_MHA_STEP_F32_MODULE_ID,
                num_heads as u32,
                32,
                0,
            );

            // 3. `depth` GPU-resident ViT Blocks (0 host-GPU roundtrips across all 27 layers!)
            for blk in &self.blocks {
                // 3a. Batched Norm1 (`num_rows = seq_len`)
                self.launch_vis_layernorm_batched(
                    cortex,
                    scratch_buf,
                    x_off,
                    blk.norm1_w,
                    blk.norm1_b,
                    norm_off,
                    seq_len,
                    h,
                )?;

                // 3b. Batched QKV linear (`[seq_len, h] -> [seq_len, 3*h]`)
                self.launch_vis_linear_batched(
                    cortex,
                    blk.qkv_w,
                    blk.qkv_b,
                    scratch_buf,
                    norm_off,
                    act_i8_off,
                    act_scales_off,
                    qkv_off,
                    seq_len,
                )?;

                // 3c. Single-launch fused QKV split + 2D axial RoPE across all `seq_len` patches
                Self::launch_vis_qkv_split_rope_2d(
                    cortex,
                    scratch_buf,
                    qkv_off,
                    rope_cos_off,
                    rope_sin_off,
                    q_all_off,
                    k_all_off,
                    v_all_off,
                    seq_len,
                    num_heads,
                    head_dim,
                )?;

                // 3d. Single-launch parallel online-softmax bidirectional MHA (`head_dim <= 128`),
                // keeping fallback to `saebyeok_vit_mha_step_f32` loop ONLY if `head_dim > 128`.
                if use_batched_mha {
                    Self::launch_vis_mha_batched(
                        cortex,
                        scratch_buf,
                        q_all_off,
                        k_all_off,
                        v_all_off,
                        attn_inner_off,
                        seq_len,
                        num_heads,
                        head_dim,
                    )?;
                } else {
                    for t in 0..seq_len {
                        let tok_off = t * h_bytes;
                        let mha_args = [
                            KernelArg::DeviceBuffer {
                                buffer_id: scratch_buf,
                                byte_offset: q_all_off + tok_off,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: scratch_buf,
                                byte_offset: k_all_off,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: scratch_buf,
                                byte_offset: v_all_off,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: scratch_buf,
                                byte_offset: attn_inner_off + tok_off,
                            },
                            KernelArg::DeviceBuffer {
                                buffer_id: scratch_buf,
                                byte_offset: mha_scores_off,
                            },
                            KernelArg::U32(seq_len as u32),
                            KernelArg::U32(num_heads as u32),
                            KernelArg::U32(head_dim as u32),
                        ];
                        cortex.launch_kernel_with_args(&mha_fallback_spec, &mha_args)?;
                    }
                }

                // 3e. Batched Attn Proj + Residual (`x += proj(attn_inner)`)
                self.launch_vis_linear_batched(
                    cortex,
                    blk.proj_w,
                    blk.proj_b,
                    scratch_buf,
                    attn_inner_off,
                    act_i8_off,
                    act_scales_off,
                    attn_out_off,
                    seq_len,
                )?;
                Self::launch_residual_add_f32(
                    cortex,
                    scratch_buf,
                    x_off,
                    scratch_buf,
                    attn_out_off,
                    seq_len * h,
                )?;

                // 3f. Batched Norm2 (`num_rows = seq_len`)
                self.launch_vis_layernorm_batched(
                    cortex,
                    scratch_buf,
                    x_off,
                    blk.norm2_w,
                    blk.norm2_b,
                    norm_off,
                    seq_len,
                    h,
                )?;

                // 3g. Batched MLP fc1 + dedicated GPU unary `gelu_pytorch_tanh` in-place
                self.launch_vis_linear_batched(
                    cortex,
                    blk.fc1_w,
                    blk.fc1_b,
                    scratch_buf,
                    norm_off,
                    act_i8_off,
                    act_scales_off,
                    mlp_hid_off,
                    seq_len,
                )?;
                Self::launch_vis_gelu_tanh_inplace(
                    cortex,
                    scratch_buf,
                    mlp_hid_off,
                    seq_len * inter,
                )?;

                // 3h. Batched MLP fc2 + Residual (`x += fc2(mlp_hid)`)
                self.launch_vis_linear_batched(
                    cortex,
                    blk.fc2_w,
                    blk.fc2_b,
                    scratch_buf,
                    mlp_hid_off,
                    act_i8_off,
                    act_scales_off,
                    attn_out_off,
                    seq_len,
                )?;
                Self::launch_residual_add_f32(
                    cortex,
                    scratch_buf,
                    x_off,
                    scratch_buf,
                    attn_out_off,
                    seq_len * h,
                )?;
            }

            // 4. Batched PatchMerger 100% on GPU (patches are already in `2x2` spatial-merge order)
            if !self.header.use_postshuffle_norm() {
                self.launch_vis_layernorm_batched(
                    cortex,
                    scratch_buf,
                    x_off,
                    self.merger_norm_w,
                    self.merger_norm_b,
                    norm_off,
                    seq_len,
                    h,
                )?;
            } else {
                self.launch_vis_layernorm_batched(
                    cortex,
                    scratch_buf,
                    x_off,
                    self.merger_norm_w,
                    self.merger_norm_b,
                    norm_off,
                    merged_tokens,
                    merge_h,
                )?;
            }

            self.launch_vis_linear_batched(
                cortex,
                self.merger_fc1_w,
                self.merger_fc1_b,
                scratch_buf,
                norm_off,
                act_i8_off,
                act_scales_off,
                mlp_hid_off,
                merged_tokens,
            )?;
            // Dedicated GPU unary exact erf-GELU in-place (0 host-GPU roundtrips!).
            Self::launch_vis_gelu_erf_inplace(
                cortex,
                scratch_buf,
                mlp_hid_off,
                merged_tokens * merge_h,
            )?;
            self.launch_vis_linear_batched(
                cortex,
                self.merger_fc2_w,
                self.merger_fc2_b,
                scratch_buf,
                mlp_hid_off,
                act_i8_off,
                act_scales_off,
                out_embeds_off,
                merged_tokens,
            )?;

            // 5. Download `[merged_tokens, out_hidden_size]` ONCE at the end!
            let out_elems = merged_tokens * out_h;
            let out_bytes = out_elems * 4;
            let mut out_raw = vec![0u8; out_bytes];
            cortex.download_device_buffer(scratch_buf, out_embeds_off, &mut out_raw)?;
            let mut visual_embeds = vec![0.0f32; out_elems];
            read_f32_slice_le(&out_raw, &mut visual_embeds);

            Ok(VisionEncodedOutput {
                visual_embeds,
                merged_tokens,
                out_hidden_size: out_h,
                grid_t: prep.grid_t,
                merged_h: prep.merged_h,
                merged_w: prep.merged_w,
            })
        })();

        let _ = cortex.free_device_buffer(scratch_buf);
        result
    }
}
