// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Extended PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) hot-path kernels for
//! `SAEBYEOK` (`M=1..=4` `dp4a` shortlist `lm_head`, zero-centered `(1+w)` `GemmaRMSNorm`,
//! `FP16` KV cache pack & `GQA` step, 2D `grid=[num_v_heads, 4]` chunkwise `GatedDeltaNet` +
//! batched `RMSNormGated`, and on-device `B0` GPU `LmHead` LoRA stage A/B) (`0` `unsafe`).

/// Built-in module ID for [`DP4A_SHORTLIST_GEMM_M4_DSCALE_PTX`].
pub const BUILTIN_DP4A_SHORTLIST_GEMM_M4_DSCALE_MODULE_ID: &str =
    "__builtin_dp4a_shortlist_gemm_m4_dscale_f32";
/// Entry symbol inside [`DP4A_SHORTLIST_GEMM_M4_DSCALE_PTX`].
pub const DP4A_SHORTLIST_GEMM_M4_DSCALE_ENTRY_SYMBOL: &str =
    "saebyeok_dp4a_shortlist_gemm_m4_dscale_f32";

/// Built-in module ID for [`RMSNORM_ZERO_CENTERED_F32_PTX`] (`(1 + w)` Gemma/Qwen4 norm).
pub const BUILTIN_RMSNORM_ZERO_CENTERED_F32_MODULE_ID: &str =
    "__builtin_rmsnorm_zero_centered_f32";
/// Entry symbol inside [`RMSNORM_ZERO_CENTERED_F32_PTX`].
pub const RMSNORM_ZERO_CENTERED_F32_ENTRY_SYMBOL: &str = "saebyeok_rmsnorm_zero_centered_f32";

/// Built-in module ID for [`F32_TO_F16_PACK_PTX`] (`F16` KV cache pack).
pub const BUILTIN_F32_TO_F16_PACK_MODULE_ID: &str = "__builtin_f32_to_f16_pack";
/// Entry symbol inside [`F32_TO_F16_PACK_ENTRY_SYMBOL`].
pub const F32_TO_F16_PACK_ENTRY_SYMBOL: &str = "saebyeok_f32_to_f16_pack";

/// Built-in module ID for [`GQA_ATTN_STEP_F16_KV_F32_PTX`].
pub const BUILTIN_GQA_ATTN_STEP_F16_KV_F32_MODULE_ID: &str =
    "__builtin_gqa_attn_step_f16_kv_f32";
/// Entry symbol inside [`GQA_ATTN_STEP_F16_KV_F32_PTX`].
pub const GQA_ATTN_STEP_F16_KV_F32_ENTRY_SYMBOL: &str = "saebyeok_gqa_attn_step_f16_kv_f32";

/// Built-in module ID for [`GATED_DELTANET_CHUNK_M4_F32_PTX`] (`grid=[32, 4]`, `M=1..=4`).
pub const BUILTIN_DELTANET_CHUNK_M4_F32_MODULE_ID: &str = "__builtin_deltanet_chunk_m4_f32";
/// Entry symbol inside [`GATED_DELTANET_CHUNK_M4_F32_PTX`].
pub const DELTANET_CHUNK_M4_F32_ENTRY_SYMBOL: &str = "saebyeok_gated_deltanet_chunk_m4_f32";

/// Built-in module ID for [`DELTANET_RMSNORM_GATED_BATCH_F32_PTX`].
pub const BUILTIN_DELTANET_RMSNORM_GATED_BATCH_F32_MODULE_ID: &str =
    "__builtin_deltanet_rmsnorm_gated_batch_f32";
/// Entry symbol inside [`DELTANET_RMSNORM_GATED_BATCH_F32_PTX`].
pub const DELTANET_RMSNORM_GATED_BATCH_F32_ENTRY_SYMBOL: &str =
    "saebyeok_deltanet_rmsnorm_gated_batch_f32";

/// Built-in module ID for [`LM_HEAD_LORA_A_BATCH_F32_PTX`] (`B0` GPU PTX LoRA stage 1).
pub const BUILTIN_LM_HEAD_LORA_A_BATCH_F32_MODULE_ID: &str =
    "__builtin_lm_head_lora_a_batch_f32";
/// Entry symbol inside [`LM_HEAD_LORA_A_BATCH_F32_PTX`].
pub const LM_HEAD_LORA_A_BATCH_F32_ENTRY_SYMBOL: &str = "saebyeok_lm_head_lora_a_batch_f32";

/// Built-in module ID for [`LM_HEAD_LORA_B_ADD_BATCH_F32_PTX`] (`B0` GPU PTX LoRA stage 2).
pub const BUILTIN_LM_HEAD_LORA_B_ADD_BATCH_F32_MODULE_ID: &str =
    "__builtin_lm_head_lora_b_add_batch_f32";
/// Entry symbol inside [`LM_HEAD_LORA_B_ADD_BATCH_F32_PTX`].
pub const LM_HEAD_LORA_B_ADD_BATCH_F32_ENTRY_SYMBOL: &str = "saebyeok_lm_head_lora_b_add_batch_f32";

/// Null-terminated PTX 7.0 (`sm_80+`) 1D batched (`M = 1..=4`) `I8RowScale` shortlist `lm_head`
/// GEMM reading each selected vocabulary row ONCE across all `M` tokens (`0`-ULP identical to
/// `saebyeok_dp4a_gemm_m4_dscale_f32`).
///
/// Params (12 <= 15):
/// `(weights, row_scales, act_in_batch, act_scales, shortlist_ids, out_batch, vocab_size, shortlist_len, cols, m_width, act_stride_bytes, out_stride_elems)`
/// Grid: `[ceil(shortlist_len / warps_per_block), 1, 1]`, Block: `[32 * warps_per_block, 1, 1]`.
pub const DP4A_SHORTLIST_GEMM_M4_DSCALE_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_dp4a_shortlist_gemm_m4_dscale_f32(\n\
    .param .u64 param_weights,\n\
    .param .u64 param_row_scales,\n\
    .param .u64 param_act_in_batch,\n\
    .param .u64 param_act_scales,\n\
    .param .u64 param_shortlist_ids,\n\
    .param .u64 param_out_batch,\n\
    .param .u32 param_vocab_size,\n\
    .param .u32 param_shortlist_len,\n\
    .param .u32 param_cols,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_act_stride_bytes,\n\
    .param .u32 param_out_stride_elems\n\
)\n\
{\n\
    .reg .pred %p<10>;\n\
    .reg .b32 %r<36>;\n\
    .reg .b64 %rd<28>;\n\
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
    ld.param.u32 %r32, [param_vocab_size];\n\
    ld.param.u32 %r1, [param_shortlist_len];\n\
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
    ld.param.u64 %rd24, [param_shortlist_ids];\n\
    ld.param.u64 %rd4, [param_out_batch];\n\
    cvta.to.global.u64 %rd5, %rd1;\n\
    cvta.to.global.u64 %rd6, %rd2;\n\
    cvta.to.global.u64 %rd7, %rd3;\n\
    cvta.to.global.u64 %rd16, %rd16;\n\
    cvta.to.global.u64 %rd24, %rd24;\n\
    cvta.to.global.u64 %rd8, %rd4;\n\
\n\
    setp.ge.u32 %p6, %r28, 2;\n\
    setp.ge.u32 %p7, %r28, 3;\n\
    setp.ge.u32 %p8, %r28, 4;\n\
\n\
    mul.wide.u32 %rd25, %r9, 4;\n\
    add.u64 %rd26, %rd24, %rd25;\n\
    ld.global.nc.u32 %r33, [%rd26];\n\
    setp.ge.u32 %p1, %r33, %r32;\n\
    @%p1 bra L_oob_row;\n\
\n\
    mul.wide.u32 %rd9, %r33, %r2;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
    cvt.u64.u32 %rd18, %r29;\n\
    add.u64 %rd19, %rd7, %rd18;\n\
    add.u64 %rd20, %rd19, %rd18;\n\
    add.u64 %rd21, %rd20, %rd18;\n\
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
    add.u64 %rd13, %rd7, %rd11;\n\
    ld.global.nc.u32 %r24, [%rd13];\n\
    dp4a.s32.s32 %r12, %r20, %r24, %r12;\n\
    @!%p6 bra L_s4_next;\n\
    add.u64 %rd13, %rd19, %rd11;\n\
    ld.global.nc.u32 %r24, [%rd13];\n\
    dp4a.s32.s32 %r13, %r20, %r24, %r13;\n\
    @!%p7 bra L_s4_next;\n\
    add.u64 %rd13, %rd20, %rd11;\n\
    ld.global.nc.u32 %r24, [%rd13];\n\
    dp4a.s32.s32 %r14, %r20, %r24, %r14;\n\
    @!%p8 bra L_s4_next;\n\
    add.u64 %rd13, %rd21, %rd11;\n\
    ld.global.nc.u32 %r24, [%rd13];\n\
    dp4a.s32.s32 %r15, %r20, %r24, %r15;\n\
L_s4_next:\n\
    add.u32 %r11, %r11, 32;\n\
    bra L_s4_loop;\n\
\n\
L_reduce:\n\
    shfl.sync.bfly.b32 %r31, %r12, 16, 31, 0xffffffff; add.s32 %r12, %r12, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r12, 8, 31, 0xffffffff; add.s32 %r12, %r12, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r12, 4, 31, 0xffffffff; add.s32 %r12, %r12, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r12, 2, 31, 0xffffffff; add.s32 %r12, %r12, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r12, 1, 31, 0xffffffff; add.s32 %r12, %r12, %r31;\n\
    @!%p6 bra L_emit;\n\
    shfl.sync.bfly.b32 %r31, %r13, 16, 31, 0xffffffff; add.s32 %r13, %r13, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r13, 8, 31, 0xffffffff; add.s32 %r13, %r13, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r13, 4, 31, 0xffffffff; add.s32 %r13, %r13, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r13, 2, 31, 0xffffffff; add.s32 %r13, %r13, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r13, 1, 31, 0xffffffff; add.s32 %r13, %r13, %r31;\n\
    @!%p7 bra L_emit;\n\
    shfl.sync.bfly.b32 %r31, %r14, 16, 31, 0xffffffff; add.s32 %r14, %r14, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r14, 8, 31, 0xffffffff; add.s32 %r14, %r14, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r14, 4, 31, 0xffffffff; add.s32 %r14, %r14, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r14, 2, 31, 0xffffffff; add.s32 %r14, %r14, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r14, 1, 31, 0xffffffff; add.s32 %r14, %r14, %r31;\n\
    @!%p8 bra L_emit;\n\
    shfl.sync.bfly.b32 %r31, %r15, 16, 31, 0xffffffff; add.s32 %r15, %r15, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r15, 8, 31, 0xffffffff; add.s32 %r15, %r15, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r15, 4, 31, 0xffffffff; add.s32 %r15, %r15, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r15, 2, 31, 0xffffffff; add.s32 %r15, %r15, %r31;\n\
    shfl.sync.bfly.b32 %r31, %r15, 1, 31, 0xffffffff; add.s32 %r15, %r15, %r31;\n\
\n\
L_emit:\n\
    setp.ne.u32 %p3, %r7, 0;\n\
    @%p3 bra L_done;\n\
    mul.wide.u32 %rd14, %r33, 4;\n\
    add.u64 %rd15, %rd6, %rd14;\n\
    ld.global.f32 %f3, [%rd15];\n\
    mul.wide.u32 %rd22, %r30, 4;\n\
    add.u64 %rd23, %rd8, %rd25;\n\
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
    bra L_done;\n\
\n\
L_oob_row:\n\
    setp.ne.u32 %p3, %r7, 0;\n\
    @%p3 bra L_done;\n\
    mov.f32 %f5, 0fFF800000;\n\
    mul.wide.u32 %rd22, %r30, 4;\n\
    add.u64 %rd23, %rd8, %rd25;\n\
    st.global.f32 [%rd23], %f5;\n\
    @!%p6 bra L_done;\n\
    add.u64 %rd23, %rd23, %rd22; st.global.f32 [%rd23], %f5;\n\
    @!%p7 bra L_done;\n\
    add.u64 %rd23, %rd23, %rd22; st.global.f32 [%rd23], %f5;\n\
    @!%p8 bra L_done;\n\
    add.u64 %rd23, %rd23, %rd22; st.global.f32 [%rd23], %f5;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) zero-centered multi-head `GemmaRMSNorm` kernel:
/// `out[h, i] = x[h, i] / sqrt(mean(x[h]^2) + eps) * (1.0 + weight[i])` (`Gemma 2/3/4` & `Qwen4`).
pub const RMSNORM_ZERO_CENTERED_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_rmsnorm_zero_centered_f32(\n\
    .param .u64 param_in,\n\
    .param .u64 param_weight,\n\
    .param .u64 param_out,\n\
    .param .u32 param_num_heads,\n\
    .param .u32 param_head_dim,\n\
    .param .f32 param_eps\n\
)\n\
{\n\
    .reg .pred %p<4>;\n\
    .reg .b32 %r<8>;\n\
    .reg .b64 %rd<12>;\n\
    .reg .f32 %f<10>;\n\
\n\
    mov.u32 %r0, %ctaid.x;\n\
    mov.u32 %r1, %tid.x;\n\
    ld.param.u32 %r2, [param_num_heads];\n\
    ld.param.u32 %r3, [param_head_dim];\n\
    setp.ge.u32 %p0, %r0, %r2;\n\
    @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r1, 32;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_in];\n\
    ld.param.u64 %rd1, [param_weight];\n\
    ld.param.u64 %rd2, [param_out];\n\
    ld.param.f32 %f5, [param_eps];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
\n\
    mul.wide.u32 %rd3, %r0, %r3;\n\
    shl.b64 %rd3, %rd3, 2;\n\
    add.u64 %rd0, %rd0, %rd3;\n\
    add.u64 %rd2, %rd2, %rd3;\n\
\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.u32 %r4, %r1;\n\
L_sq:\n\
    setp.ge.u32 %p1, %r4, %r3;\n\
    @%p1 bra L_red;\n\
    mul.wide.u32 %rd4, %r4, 4;\n\
    add.u64 %rd5, %rd0, %rd4;\n\
    ld.global.f32 %f1, [%rd5];\n\
    fma.rn.f32 %f0, %f1, %f1, %f0;\n\
    add.u32 %r4, %r4, 32;\n\
    bra L_sq;\n\
\n\
L_red:\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 16, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 8, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 4, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 2, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    mov.b32 %r5, %f0;\n\
    shfl.sync.bfly.b32 %r6, %r5, 1, 31, 0xffffffff;\n\
    mov.b32 %f2, %r6;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
\n\
    cvt.rn.f32.u32 %f3, %r3;\n\
    div.rn.f32 %f4, %f0, %f3;\n\
    add.rn.f32 %f4, %f4, %f5;\n\
    sqrt.rn.f32 %f4, %f4;\n\
    mov.f32 %f6, 0f3F800000;\n\
    div.rn.f32 %f7, %f6, %f4;\n\
\n\
    mov.u32 %r4, %r1;\n\
L_out:\n\
    setp.ge.u32 %p2, %r4, %r3;\n\
    @%p2 bra L_done;\n\
    mul.wide.u32 %rd4, %r4, 4;\n\
    add.u64 %rd5, %rd0, %rd4;\n\
    add.u64 %rd6, %rd1, %rd4;\n\
    add.u64 %rd7, %rd2, %rd4;\n\
    ld.global.f32 %f1, [%rd5];\n\
    ld.global.f32 %f8, [%rd6];\n\
    add.rn.f32 %f8, %f8, %f6;\n\
    mul.rn.f32 %f9, %f1, %f7;\n\
    mul.rn.f32 %f9, %f9, %f8;\n\
    st.global.f32 [%rd7], %f9;\n\
    add.u32 %r4, %r4, 32;\n\
    bra L_out;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) IEEE-754 `f32 -> f16` packer for `C2` `F16` KV cache writes.
/// Grid: `[ceil(n / 256), 1, 1]`, Block: `[256, 1, 1]`.
pub const F32_TO_F16_PACK_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_f32_to_f16_pack(\n\
    .param .u64 param_src_f32,\n\
    .param .u64 param_dst_f16,\n\
    .param .u32 param_n\n\
)\n\
{\n\
    .reg .pred %p<2>;\n\
    .reg .b32 %r<5>;\n\
    .reg .b16 %h<2>;\n\
    .reg .b64 %rd<6>;\n\
    .reg .f32 %f<2>;\n\
\n\
    mov.u32 %r0, %ctaid.x;\n\
    mov.u32 %r1, %ntid.x;\n\
    mov.u32 %r2, %tid.x;\n\
    mad.lo.u32 %r3, %r0, %r1, %r2;\n\
    ld.param.u32 %r4, [param_n];\n\
    setp.ge.u32 %p0, %r3, %r4;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_src_f32];\n\
    ld.param.u64 %rd1, [param_dst_f16];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    mul.wide.u32 %rd2, %r3, 4;\n\
    mul.wide.u32 %rd3, %r3, 2;\n\
    add.u64 %rd4, %rd0, %rd2;\n\
    add.u64 %rd5, %rd1, %rd3;\n\
    ld.global.f32 %f0, [%rd4];\n\
    cvt.rn.f16.f32 %h0, %f0;\n\
    st.global.u16 [%rd5], %h0;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) `C2` `F16` KV cache gated Grouped-Query Attention step kernel
/// (`11` params, reading `k_cache_f16` and `v_cache_f16` as `u16` and accumulating in `f32`).
pub const GQA_ATTN_STEP_F16_KV_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_gqa_attn_step_f16_kv_f32(\n\
    .param .u64 param_q,\n\
    .param .u64 param_q_gate,\n\
    .param .u64 param_k_cache_f16,\n\
    .param .u64 param_v_cache_f16,\n\
    .param .u64 param_out,\n\
    .param .u64 param_scores,\n\
    .param .u32 param_seq_len,\n\
    .param .u32 param_num_heads,\n\
    .param .u32 param_num_kv_heads,\n\
    .param .u32 param_head_dim,\n\
    .param .u32 param_kv_dim\n\
)\n\
{\n\
    .reg .pred %p<6>;\n\
    .reg .b16 %h<4>;\n\
    .reg .b32 %r<16>;\n\
    .reg .b64 %rd<18>;\n\
    .reg .f32 %f<18>;\n\
\n\
    mov.u32 %r0, %ctaid.x;\n\
    mov.u32 %r1, %tid.x;\n\
    ld.param.u32 %r2, [param_seq_len];\n\
    ld.param.u32 %r3, [param_num_heads];\n\
    ld.param.u32 %r4, [param_num_kv_heads];\n\
    ld.param.u32 %r5, [param_head_dim];\n\
    ld.param.u32 %r6, [param_kv_dim];\n\
    setp.ge.u32 %p0, %r0, %r3;\n\
    @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r1, 32;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0;\n\
    @%p0 bra L_done;\n\
\n\
    div.u32 %r7, %r3, %r4;\n\
    div.u32 %r8, %r0, %r7;\n\
\n\
    ld.param.u64 %rd0, [param_q];\n\
    ld.param.u64 %rd1, [param_q_gate];\n\
    ld.param.u64 %rd2, [param_k_cache_f16];\n\
    ld.param.u64 %rd3, [param_v_cache_f16];\n\
    ld.param.u64 %rd4, [param_out];\n\
    ld.param.u64 %rd5, [param_scores];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
    cvta.to.global.u64 %rd5, %rd5;\n\
\n\
    mul.wide.u32 %rd6, %r0, %r5;\n\
    shl.b64 %rd6, %rd6, 2;\n\
    add.u64 %rd0, %rd0, %rd6;\n\
    add.u64 %rd1, %rd1, %rd6;\n\
    add.u64 %rd4, %rd4, %rd6;\n\
    mul.wide.u32 %rd7, %r0, %r2;\n\
    shl.b64 %rd7, %rd7, 2;\n\
    add.u64 %rd5, %rd5, %rd7;\n\
    mul.wide.u32 %rd8, %r8, %r5;\n\
    shl.b64 %rd8, %rd8, 1;\n\
    add.u64 %rd2, %rd2, %rd8;\n\
    add.u64 %rd3, %rd3, %rd8;\n\
\n\
    cvt.rn.f32.u32 %f10, %r5;\n\
    sqrt.rn.f32 %f10, %f10;\n\
    mov.f32 %f11, 0f3F800000;\n\
    div.rn.f32 %f10, %f11, %f10;\n\
    mov.f32 %f12, 0fFF7FFFFF;\n\
\n\
    mov.u32 %r9, 0;\n\
L_score_t:\n\
    setp.ge.u32 %p1, %r9, %r2;\n\
    @%p1 bra L_softmax;\n\
    mul.wide.u32 %rd9, %r9, %r6;\n\
    shl.b64 %rd9, %rd9, 1;\n\
    add.u64 %rd10, %rd2, %rd9;\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.u32 %r10, %r1;\n\
L_dot_d:\n\
    setp.ge.u32 %p2, %r10, %r5;\n\
    @%p2 bra L_dot_red;\n\
    mul.wide.u32 %rd11, %r10, 4;\n\
    mul.wide.u32 %rd12, %r10, 2;\n\
    add.u64 %rd13, %rd0, %rd11;\n\
    add.u64 %rd14, %rd10, %rd12;\n\
    ld.global.f32 %f1, [%rd13];\n\
    ld.global.u16 %h0, [%rd14];\n\
    cvt.f32.f16 %f2, %h0;\n\
    fma.rn.f32 %f0, %f1, %f2, %f0;\n\
    add.u32 %r10, %r10, 32;\n\
    bra L_dot_d;\n\
L_dot_red:\n\
    mov.b32 %r11, %f0;\n\
    shfl.sync.bfly.b32 %r12, %r11, 16, 31, 0xffffffff;\n\
    mov.b32 %f3, %r12;\n\
    add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r11, %f0;\n\
    shfl.sync.bfly.b32 %r12, %r11, 8, 31, 0xffffffff;\n\
    mov.b32 %f3, %r12;\n\
    add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r11, %f0;\n\
    shfl.sync.bfly.b32 %r12, %r11, 4, 31, 0xffffffff;\n\
    mov.b32 %f3, %r12;\n\
    add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r11, %f0;\n\
    shfl.sync.bfly.b32 %r12, %r11, 2, 31, 0xffffffff;\n\
    mov.b32 %f3, %r12;\n\
    add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r11, %f0;\n\
    shfl.sync.bfly.b32 %r12, %r11, 1, 31, 0xffffffff;\n\
    mov.b32 %f3, %r12;\n\
    add.rn.f32 %f0, %f0, %f3;\n\
    mul.rn.f32 %f0, %f0, %f10;\n\
    max.f32 %f12, %f12, %f0;\n\
    setp.eq.u32 %p3, %r1, 0;\n\
    @!%p3 bra L_score_next;\n\
    mul.wide.u32 %rd15, %r9, 4;\n\
    add.u64 %rd15, %rd5, %rd15;\n\
    st.global.f32 [%rd15], %f0;\n\
L_score_next:\n\
    add.u32 %r9, %r9, 1;\n\
    bra L_score_t;\n\
\n\
L_softmax:\n\
    mov.f32 %f13, 0f00000000;\n\
    mov.f32 %f14, 0f3FB8AA3B;\n\
    mov.f32 %f15, 0fC2FC0000;\n\
    mov.f32 %f16, 0f42FC0000;\n\
    mov.u32 %r9, %r1;\n\
L_exp_t:\n\
    setp.ge.u32 %p1, %r9, %r2;\n\
    @%p1 bra L_exp_red;\n\
    mul.wide.u32 %rd15, %r9, 4;\n\
    add.u64 %rd15, %rd5, %rd15;\n\
    ld.global.f32 %f4, [%rd15];\n\
    sub.rn.f32 %f4, %f4, %f12;\n\
    mul.rn.f32 %f4, %f4, %f14;\n\
    max.f32 %f4, %f4, %f15;\n\
    min.f32 %f4, %f4, %f16;\n\
    ex2.approx.f32 %f4, %f4;\n\
    st.global.f32 [%rd15], %f4;\n\
    add.rn.f32 %f13, %f13, %f4;\n\
    add.u32 %r9, %r9, 32;\n\
    bra L_exp_t;\n\
L_exp_red:\n\
    mov.b32 %r11, %f13;\n\
    shfl.sync.bfly.b32 %r12, %r11, 16, 31, 0xffffffff;\n\
    mov.b32 %f3, %r12;\n\
    add.rn.f32 %f13, %f13, %f3;\n\
    mov.b32 %r11, %f13;\n\
    shfl.sync.bfly.b32 %r12, %r11, 8, 31, 0xffffffff;\n\
    mov.b32 %f3, %r12;\n\
    add.rn.f32 %f13, %f13, %f3;\n\
    mov.b32 %r11, %f13;\n\
    shfl.sync.bfly.b32 %r12, %r11, 4, 31, 0xffffffff;\n\
    mov.b32 %f3, %r12;\n\
    add.rn.f32 %f13, %f13, %f3;\n\
    mov.b32 %r11, %f13;\n\
    shfl.sync.bfly.b32 %r12, %r11, 2, 31, 0xffffffff;\n\
    mov.b32 %f3, %r12;\n\
    add.rn.f32 %f13, %f13, %f3;\n\
    mov.b32 %r11, %f13;\n\
    shfl.sync.bfly.b32 %r12, %r11, 1, 31, 0xffffffff;\n\
    mov.b32 %f3, %r12;\n\
    add.rn.f32 %f13, %f13, %f3;\n\
    div.rn.f32 %f17, %f11, %f13;\n\
\n\
    mov.u32 %r10, %r1;\n\
L_out_d:\n\
    setp.ge.u32 %p2, %r10, %r5;\n\
    @%p2 bra L_done;\n\
    mov.f32 %f5, 0f00000000;\n\
    mov.u32 %r9, 0;\n\
L_v_t:\n\
    setp.ge.u32 %p1, %r9, %r2;\n\
    @%p1 bra L_gate_st;\n\
    mul.wide.u32 %rd15, %r9, 4;\n\
    add.u64 %rd15, %rd5, %rd15;\n\
    ld.global.f32 %f6, [%rd15];\n\
    mul.wide.u32 %rd9, %r9, %r6;\n\
    cvt.u64.u32 %rd12, %r10;\n\
    add.u64 %rd9, %rd9, %rd12;\n\
    shl.b64 %rd9, %rd9, 1;\n\
    add.u64 %rd14, %rd3, %rd9;\n\
    ld.global.u16 %h1, [%rd14];\n\
    cvt.f32.f16 %f7, %h1;\n\
    fma.rn.f32 %f5, %f6, %f7, %f5;\n\
    add.u32 %r9, %r9, 1;\n\
    bra L_v_t;\n\
L_gate_st:\n\
    mul.rn.f32 %f5, %f5, %f17;\n\
    mul.wide.u32 %rd11, %r10, 4;\n\
    add.u64 %rd16, %rd1, %rd11;\n\
    ld.global.f32 %f8, [%rd16];\n\
    neg.f32 %f9, %f8;\n\
    mul.rn.f32 %f9, %f9, %f14;\n\
    max.f32 %f9, %f9, %f15;\n\
    min.f32 %f9, %f9, %f16;\n\
    ex2.approx.f32 %f9, %f9;\n\
    add.rn.f32 %f9, %f11, %f9;\n\
    div.rn.f32 %f9, %f11, %f9;\n\
    mul.rn.f32 %f5, %f5, %f9;\n\
    add.u64 %rd17, %rd4, %rd11;\n\
    st.global.f32 [%rd17], %f5;\n\
    add.u32 %r10, %r10, 32;\n\
    bra L_out_d;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) `C2` 2D `grid=[num_v_heads, 4, 1]` (`128` CTAs on 32 V-heads!)
/// chunkwise `M = 1..=4` `Gated DeltaNet` `S`-state update kernel (`block=[32, 1, 1]`).
pub const GATED_DELTANET_CHUNK_M4_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_gated_deltanet_chunk_m4_f32(\n\
    .param .u64 param_qkv,\n\
    .param .u64 param_b_raw,\n\
    .param .u64 param_a_raw,\n\
    .param .u64 param_a_log,\n\
    .param .u64 param_dt_bias,\n\
    .param .u64 param_state_active,\n\
    .param .u64 param_state_staging,\n\
    .param .u64 param_out_raw,\n\
    .param .u32 param_num_k_heads,\n\
    .param .u32 param_num_v_heads,\n\
    .param .u32 param_head_dim,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_qkv_stride_elems,\n\
    .param .u32 param_out_stride_elems\n\
)\n\
{\n\
    .shared .align 4 .f32 s_q[512];\n\
    .shared .align 4 .f32 s_k[512];\n\
    .reg .pred %p<6>;\n\
    .reg .b32 %r<20>;\n\
    .reg .b64 %rd<26>;\n\
    .reg .f32 %f<30>;\n\
\n\
    mov.u32 %r0, %ctaid.x;\n\
    mov.u32 %r1, %ctaid.y;\n\
    mov.u32 %r2, %tid.x;\n\
    ld.param.u32 %r3, [param_num_k_heads];\n\
    ld.param.u32 %r4, [param_num_v_heads];\n\
    ld.param.u32 %r5, [param_head_dim];\n\
    ld.param.u32 %r6, [param_m_width];\n\
    setp.ge.u32 %p0, %r0, %r4; @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r2, 32; @%p0 bra L_done;\n\
    shl.b32 %r7, %r1, 5;\n\
    add.u32 %r7, %r7, %r2;\n\
    setp.ge.u32 %p0, %r7, %r5; @%p0 bra L_done;\n\
    div.u32 %r8, %r4, %r3;\n\
    div.u32 %r9, %r0, %r8;\n\
\n\
    ld.param.u64 %rd0, [param_qkv]; cvta.to.global.u64 %rd0, %rd0;\n\
    ld.param.u64 %rd1, [param_b_raw]; cvta.to.global.u64 %rd1, %rd1;\n\
    ld.param.u64 %rd2, [param_a_raw]; cvta.to.global.u64 %rd2, %rd2;\n\
    ld.param.u64 %rd3, [param_a_log]; cvta.to.global.u64 %rd3, %rd3;\n\
    ld.param.u64 %rd4, [param_dt_bias]; cvta.to.global.u64 %rd4, %rd4;\n\
    ld.param.u64 %rd5, [param_state_active]; cvta.to.global.u64 %rd5, %rd5;\n\
    ld.param.u64 %rd6, [param_state_staging]; cvta.to.global.u64 %rd6, %rd6;\n\
    ld.param.u64 %rd7, [param_out_raw]; cvta.to.global.u64 %rd7, %rd7;\n\
    ld.param.u32 %r10, [param_qkv_stride_elems];\n\
    ld.param.u32 %r11, [param_out_stride_elems];\n\
\n\
    mul.wide.u32 %rd8, %r5, %r5;\n\
    cvt.u64.u32 %rd9, %r0;\n\
    mul.lo.u64 %rd8, %rd8, %rd9;\n\
    shl.b64 %rd8, %rd8, 2;\n\
    add.u64 %rd5, %rd5, %rd8;\n\
    add.u64 %rd6, %rd6, %rd8;\n\
\n\
    mov.f32 %f16, 0f3F800000; mov.f32 %f17, 0f358637BD;\n\
    mov.f32 %f18, 0f3FB8AA3B; mov.f32 %f19, 0fC2FC0000;\n\
    mov.f32 %f20, 0f42FC0000; mov.f32 %f21, 0f3F317218; mov.f32 %f22, 0f41A00000;\n\
\n\
    mov.u32 %r12, 0;\n\
L_m_loop:\n\
    setp.ge.u32 %p1, %r12, %r6;\n\
    @%p1 bra L_done;\n\
    mul.wide.u32 %rd10, %r12, %r10;\n\
    shl.b64 %rd10, %rd10, 2;\n\
    add.u64 %rd11, %rd0, %rd10;\n\
    mul.wide.u32 %rd12, %r3, %r5;\n\
    mul.wide.u32 %rd13, %r9, %r5;\n\
    shl.b64 %rd14, %rd13, 2; add.u64 %rd15, %rd11, %rd14;\n\
    add.u64 %rd14, %rd12, %rd13; shl.b64 %rd14, %rd14, 2; add.u64 %rd16, %rd11, %rd14;\n\
    shl.b64 %rd14, %rd12, 1; mul.wide.u32 %rd17, %r0, %r5; add.u64 %rd14, %rd14, %rd17;\n\
    shl.b64 %rd14, %rd14, 2; add.u64 %rd17, %rd11, %rd14;\n\
\n\
    mov.f32 %f0, 0f00000000; mov.f32 %f1, 0f00000000;\n\
    mov.u32 %r13, %r2;\n\
L_nrm:\n\
    setp.ge.u32 %p2, %r13, %r5; @%p2 bra L_nrm_r;\n\
    mul.wide.u32 %rd18, %r13, 4;\n\
    add.u64 %rd19, %rd15, %rd18; ld.global.f32 %f2, [%rd19]; fma.rn.f32 %f0, %f2, %f2, %f0;\n\
    add.u64 %rd19, %rd16, %rd18; ld.global.f32 %f3, [%rd19]; fma.rn.f32 %f1, %f3, %f3, %f1;\n\
    add.u32 %r13, %r13, 32; bra L_nrm;\n\
L_nrm_r:\n\
    mov.b32 %r14, %f0;\n\
    shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff;\n\
    mov.b32 %f2, %r15;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    mov.b32 %r14, %f0;\n\
    shfl.sync.bfly.b32 %r15, %r14, 8, 31, 0xffffffff;\n\
    mov.b32 %f2, %r15;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    mov.b32 %r14, %f0;\n\
    shfl.sync.bfly.b32 %r15, %r14, 4, 31, 0xffffffff;\n\
    mov.b32 %f2, %r15;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    mov.b32 %r14, %f0;\n\
    shfl.sync.bfly.b32 %r15, %r14, 2, 31, 0xffffffff;\n\
    mov.b32 %f2, %r15;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    mov.b32 %r14, %f0;\n\
    shfl.sync.bfly.b32 %r15, %r14, 1, 31, 0xffffffff;\n\
    mov.b32 %f2, %r15;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    mov.b32 %r14, %f1;\n\
    shfl.sync.bfly.b32 %r15, %r14, 16, 31, 0xffffffff;\n\
    mov.b32 %f3, %r15;\n\
    add.rn.f32 %f1, %f1, %f3;\n\
    mov.b32 %r14, %f1;\n\
    shfl.sync.bfly.b32 %r15, %r14, 8, 31, 0xffffffff;\n\
    mov.b32 %f3, %r15;\n\
    add.rn.f32 %f1, %f1, %f3;\n\
    mov.b32 %r14, %f1;\n\
    shfl.sync.bfly.b32 %r15, %r14, 4, 31, 0xffffffff;\n\
    mov.b32 %f3, %r15;\n\
    add.rn.f32 %f1, %f1, %f3;\n\
    mov.b32 %r14, %f1;\n\
    shfl.sync.bfly.b32 %r15, %r14, 2, 31, 0xffffffff;\n\
    mov.b32 %f3, %r15;\n\
    add.rn.f32 %f1, %f1, %f3;\n\
    mov.b32 %r14, %f1;\n\
    shfl.sync.bfly.b32 %r15, %r14, 1, 31, 0xffffffff;\n\
    mov.b32 %f3, %r15;\n\
    add.rn.f32 %f1, %f1, %f3;\n\
    cvt.rn.f32.u32 %f4, %r5; sqrt.rn.f32 %f4, %f4;\n\
    add.rn.f32 %f0, %f0, %f17; sqrt.rn.f32 %f0, %f0; mul.rn.f32 %f0, %f0, %f4; div.rn.f32 %f0, %f16, %f0;\n\
    add.rn.f32 %f1, %f1, %f17; sqrt.rn.f32 %f1, %f1; div.rn.f32 %f1, %f16, %f1;\n\
    mov.u64 %rd20, s_q; mov.u64 %rd21, s_k;\n\
    mov.u32 %r13, %r2;\n\
L_st_qk:\n\
    setp.ge.u32 %p2, %r13, %r5; @%p2 bra L_gates;\n\
    mul.wide.u32 %rd18, %r13, 4;\n\
    add.u64 %rd19, %rd15, %rd18; ld.global.f32 %f2, [%rd19]; mul.rn.f32 %f2, %f2, %f0;\n\
    add.u64 %rd22, %rd20, %rd18; st.shared.f32 [%rd22], %f2;\n\
    add.u64 %rd19, %rd16, %rd18; ld.global.f32 %f3, [%rd19]; mul.rn.f32 %f3, %f3, %f1;\n\
    add.u64 %rd22, %rd21, %rd18; st.shared.f32 [%rd22], %f3;\n\
    add.u32 %r13, %r13, 32; bra L_st_qk;\n\
\n\
L_gates:\n\
    mul.lo.u32 %r14, %r12, %r4; add.u32 %r14, %r14, %r0; mul.wide.u32 %rd18, %r14, 4;\n\
    add.u64 %rd19, %rd1, %rd18; ld.global.f32 %f5, [%rd19];\n\
    neg.f32 %f6, %f5; mul.rn.f32 %f6, %f6, %f18; max.f32 %f6, %f6, %f19; min.f32 %f6, %f6, %f20;\n\
    ex2.approx.f32 %f6, %f6; add.rn.f32 %f6, %f16, %f6; div.rn.f32 %f5, %f16, %f6;\n\
    add.u64 %rd19, %rd2, %rd18; ld.global.f32 %f6, [%rd19];\n\
    mul.wide.u32 %rd22, %r0, 4;\n\
    add.u64 %rd19, %rd4, %rd22; ld.global.f32 %f7, [%rd19]; add.rn.f32 %f6, %f6, %f7;\n\
    mul.rn.f32 %f8, %f6, %f18; max.f32 %f8, %f8, %f19; min.f32 %f8, %f8, %f20;\n\
    ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f16, %f8; lg2.approx.f32 %f8, %f8; mul.rn.f32 %f8, %f8, %f21;\n\
    setp.gt.f32 %p3, %f6, %f22; selp.f32 %f6, %f6, %f8, %p3;\n\
    add.u64 %rd19, %rd3, %rd22; ld.global.f32 %f7, [%rd19];\n\
    mul.rn.f32 %f7, %f7, %f18; max.f32 %f7, %f7, %f19; min.f32 %f7, %f7, %f20; ex2.approx.f32 %f7, %f7;\n\
    mul.rn.f32 %f7, %f7, %f6; neg.f32 %f7, %f7; mul.rn.f32 %f7, %f7, %f18;\n\
    max.f32 %f7, %f7, %f19; min.f32 %f7, %f7, %f20; ex2.approx.f32 %f7, %f7;\n\
\n\
    setp.le.u32 %p3, %r12, 1; selp.u64 %rd23, %rd5, %rd6, %p3;\n\
    setp.eq.u32 %p4, %r12, 0; selp.u64 %rd24, %rd5, %rd6, %p4;\n\
    mul.wide.u32 %rd18, %r7, 4;\n\
    mov.f32 %f9, 0f00000000;\n\
    mov.u32 %r13, 0;\n\
L_kvmem:\n\
    setp.ge.u32 %p2, %r13, %r5; @%p2 bra L_delta;\n\
    mul.wide.u32 %rd19, %r13, %r5; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd19, %rd18;\n\
    add.u64 %rd25, %rd23, %rd19; ld.global.f32 %f10, [%rd25];\n\
    mul.rn.f32 %f10, %f10, %f7;\n\
    mul.wide.u32 %rd22, %r13, 4; add.u64 %rd22, %rd21, %rd22; ld.shared.f32 %f11, [%rd22];\n\
    fma.rn.f32 %f9, %f10, %f11, %f9;\n\
    add.u32 %r13, %r13, 1; bra L_kvmem;\n\
L_delta:\n\
    add.u64 %rd19, %rd17, %rd18; ld.global.f32 %f12, [%rd19];\n\
    sub.rn.f32 %f12, %f12, %f9; mul.rn.f32 %f12, %f12, %f5;\n\
    mov.f32 %f13, 0f00000000;\n\
    mov.u32 %r13, 0;\n\
L_upd:\n\
    setp.ge.u32 %p2, %r13, %r5; @%p2 bra L_st_out;\n\
    mul.wide.u32 %rd19, %r13, %r5; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd19, %rd18;\n\
    add.u64 %rd25, %rd23, %rd19; ld.global.f32 %f10, [%rd25];\n\
    mul.rn.f32 %f10, %f10, %f7;\n\
    mul.wide.u32 %rd22, %r13, 4; add.u64 %rd25, %rd21, %rd22; ld.shared.f32 %f11, [%rd25];\n\
    fma.rn.f32 %f10, %f11, %f12, %f10;\n\
    add.u64 %rd25, %rd24, %rd19; st.global.f32 [%rd25], %f10;\n\
    add.u64 %rd25, %rd20, %rd22; ld.shared.f32 %f14, [%rd25];\n\
    fma.rn.f32 %f13, %f10, %f14, %f13;\n\
    add.u32 %r13, %r13, 1; bra L_upd;\n\
L_st_out:\n\
    mul.wide.u32 %rd19, %r12, %r11;\n\
    mul.wide.u32 %rd22, %r0, %r5; add.u64 %rd19, %rd19, %rd22;\n\
    cvt.u64.u32 %rd25, %r7; add.u64 %rd19, %rd19, %rd25;\n\
    shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd7, %rd19;\n\
    st.global.f32 [%rd19], %f13;\n\
    add.u32 %r12, %r12, 1; bra L_m_loop;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) batched `RMSNormGated` finalize kernel paired with
/// [`GATED_DELTANET_CHUNK_M4_F32_PTX`]: `grid=[num_v_heads, m_width, 1]`, `block=[32, 1, 1]`.
pub const DELTANET_RMSNORM_GATED_BATCH_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_deltanet_rmsnorm_gated_batch_f32(\n\
    .param .u64 param_io_out,\n\
    .param .u64 param_z,\n\
    .param .u64 param_gated_norm,\n\
    .param .u32 param_num_v_heads,\n\
    .param .u32 param_head_dim,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_io_stride_elems,\n\
    .param .u32 param_z_stride_elems,\n\
    .param .f32 param_rms_eps,\n\
    .param .u32 param_gate_mode\n\
)\n\
{\n\
    .reg .pred %p<5>;\n\
    .reg .b32 %r<14>;\n\
    .reg .b64 %rd<12>;\n\
    .reg .f32 %f<16>;\n\
\n\
    mov.u32 %r0, %ctaid.x;\n\
    mov.u32 %r1, %ctaid.y;\n\
    mov.u32 %r2, %tid.x;\n\
    ld.param.u32 %r3, [param_num_v_heads];\n\
    ld.param.u32 %r4, [param_head_dim];\n\
    ld.param.u32 %r5, [param_m_width];\n\
    setp.ge.u32 %p0, %r0, %r3; @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r1, %r5; @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r2, 32; @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_io_out]; cvta.to.global.u64 %rd0, %rd0;\n\
    ld.param.u64 %rd1, [param_z]; cvta.to.global.u64 %rd1, %rd1;\n\
    ld.param.u64 %rd2, [param_gated_norm]; cvta.to.global.u64 %rd2, %rd2;\n\
    ld.param.u32 %r6, [param_io_stride_elems];\n\
    ld.param.u32 %r7, [param_z_stride_elems];\n\
    ld.param.f32 %f10, [param_rms_eps];\n\
    ld.param.u32 %r8, [param_gate_mode];\n\
    setp.ne.u32 %p4, %r8, 0;\n\
\n\
    mul.wide.u32 %rd3, %r1, %r6; mul.wide.u32 %rd4, %r0, %r4; add.u64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 2; add.u64 %rd0, %rd0, %rd3;\n\
    mul.wide.u32 %rd3, %r1, %r7; add.u64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 2; add.u64 %rd1, %rd1, %rd3;\n\
\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.u32 %r9, %r2;\n\
L_sq:\n\
    setp.ge.u32 %p1, %r9, %r4; @%p1 bra L_red;\n\
    mul.wide.u32 %rd5, %r9, 4; add.u64 %rd6, %rd0, %rd5;\n\
    ld.global.f32 %f1, [%rd6]; fma.rn.f32 %f0, %f1, %f1, %f0;\n\
    add.u32 %r9, %r9, 32; bra L_sq;\n\
L_red:\n\
    mov.b32 %r10, %f0;\n\
    shfl.sync.bfly.b32 %r11, %r10, 16, 31, 0xffffffff;\n\
    mov.b32 %f2, %r11;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    mov.b32 %r10, %f0;\n\
    shfl.sync.bfly.b32 %r11, %r10, 8, 31, 0xffffffff;\n\
    mov.b32 %f2, %r11;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    mov.b32 %r10, %f0;\n\
    shfl.sync.bfly.b32 %r11, %r10, 4, 31, 0xffffffff;\n\
    mov.b32 %f2, %r11;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    mov.b32 %r10, %f0;\n\
    shfl.sync.bfly.b32 %r11, %r10, 2, 31, 0xffffffff;\n\
    mov.b32 %f2, %r11;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    mov.b32 %r10, %f0;\n\
    shfl.sync.bfly.b32 %r11, %r10, 1, 31, 0xffffffff;\n\
    mov.b32 %f2, %r11;\n\
    add.rn.f32 %f0, %f0, %f2;\n\
    cvt.rn.f32.u32 %f3, %r4; div.rn.f32 %f4, %f0, %f3; add.rn.f32 %f4, %f4, %f10; sqrt.rn.f32 %f4, %f4;\n\
    mov.f32 %f11, 0f3F800000; div.rn.f32 %f5, %f11, %f4;\n\
    mov.f32 %f12, 0f3FB8AA3B; mov.f32 %f13, 0fC2FC0000; mov.f32 %f14, 0f42FC0000;\n\
\n\
    mov.u32 %r9, %r2;\n\
L_out:\n\
    setp.ge.u32 %p2, %r9, %r4; @%p2 bra L_done;\n\
    mul.wide.u32 %rd5, %r9, 4;\n\
    add.u64 %rd6, %rd0, %rd5; add.u64 %rd7, %rd2, %rd5; add.u64 %rd8, %rd1, %rd5;\n\
    ld.global.f32 %f1, [%rd6]; ld.global.f32 %f6, [%rd7]; ld.global.f32 %f7, [%rd8];\n\
    mul.rn.f32 %f1, %f1, %f5; mul.rn.f32 %f1, %f1, %f6;\n\
    neg.f32 %f8, %f7; mul.rn.f32 %f8, %f8, %f12; max.f32 %f8, %f8, %f13; min.f32 %f8, %f8, %f14;\n\
    ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f11, %f8; div.rn.f32 %f8, %f11, %f8;\n\
    mul.rn.f32 %f9, %f7, %f8;\n\
    selp.f32 %f9, %f8, %f9, %p4;\n\
    mul.rn.f32 %f1, %f1, %f9;\n\
    st.global.f32 [%rd6], %f1;\n\
    add.u32 %r9, %r9, 32; bra L_out;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) `B0` GPU PTX `lm_head` LoRA stage 1 (`u[m, k] = scale * dot(A[k], h[m])`).
/// Grid: `[rank, m_width, 1]`, Block: `[32, 1, 1]` (1 warp per `(rank_k, batch_m)`).
pub const LM_HEAD_LORA_A_BATCH_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_lm_head_lora_a_batch_f32(\n\
    .param .u64 param_h_f32,\n\
    .param .u64 param_lora_a_f32,\n\
    .param .u64 param_u_out_f32,\n\
    .param .u32 param_hidden_dim,\n\
    .param .u32 param_rank,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_h_stride_elems,\n\
    .param .f32 param_scale\n\
)\n\
{\n\
    .reg .pred %p<4>;\n\
    .reg .b32 %r<12>;\n\
    .reg .b64 %rd<10>;\n\
    .reg .f32 %f<6>;\n\
\n\
    mov.u32 %r0, %ctaid.x;\n\
    mov.u32 %r1, %ctaid.y;\n\
    mov.u32 %r2, %tid.x;\n\
    ld.param.u32 %r3, [param_hidden_dim];\n\
    ld.param.u32 %r4, [param_rank];\n\
    ld.param.u32 %r5, [param_m_width];\n\
    setp.ge.u32 %p0, %r0, %r4; @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r1, %r5; @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r2, 32; @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_h_f32]; cvta.to.global.u64 %rd0, %rd0;\n\
    ld.param.u64 %rd1, [param_lora_a_f32]; cvta.to.global.u64 %rd1, %rd1;\n\
    ld.param.u64 %rd2, [param_u_out_f32]; cvta.to.global.u64 %rd2, %rd2;\n\
    ld.param.u32 %r6, [param_h_stride_elems];\n\
    ld.param.f32 %f4, [param_scale];\n\
\n\
    mul.wide.u32 %rd3, %r1, %r6; shl.b64 %rd3, %rd3, 2; add.u64 %rd0, %rd0, %rd3;\n\
    mul.wide.u32 %rd4, %r0, %r3; shl.b64 %rd4, %rd4, 2; add.u64 %rd1, %rd1, %rd4;\n\
\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.u32 %r7, %r2;\n\
L_dot:\n\
    setp.ge.u32 %p1, %r7, %r3; @%p1 bra L_red;\n\
    mul.wide.u32 %rd5, %r7, 4;\n\
    add.u64 %rd6, %rd0, %rd5; add.u64 %rd7, %rd1, %rd5;\n\
    ld.global.f32 %f1, [%rd6]; ld.global.f32 %f2, [%rd7];\n\
    fma.rn.f32 %f0, %f1, %f2, %f0;\n\
    add.u32 %r7, %r7, 32; bra L_dot;\n\
L_red:\n\
    mov.b32 %r8, %f0;\n\
    shfl.sync.bfly.b32 %r9, %r8, 16, 31, 0xffffffff;\n\
    mov.b32 %f3, %r9;\n\
    add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r8, %f0;\n\
    shfl.sync.bfly.b32 %r9, %r8, 8, 31, 0xffffffff;\n\
    mov.b32 %f3, %r9;\n\
    add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r8, %f0;\n\
    shfl.sync.bfly.b32 %r9, %r8, 4, 31, 0xffffffff;\n\
    mov.b32 %f3, %r9;\n\
    add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r8, %f0;\n\
    shfl.sync.bfly.b32 %r9, %r8, 2, 31, 0xffffffff;\n\
    mov.b32 %f3, %r9;\n\
    add.rn.f32 %f0, %f0, %f3;\n\
    mov.b32 %r8, %f0;\n\
    shfl.sync.bfly.b32 %r9, %r8, 1, 31, 0xffffffff;\n\
    mov.b32 %f3, %r9;\n\
    add.rn.f32 %f0, %f0, %f3;\n\
    setp.ne.u32 %p2, %r2, 0; @%p2 bra L_done;\n\
    mul.rn.f32 %f0, %f0, %f4;\n\
    mul.lo.u32 %r10, %r1, %r4; add.u32 %r10, %r10, %r0;\n\
    mul.wide.u32 %rd8, %r10, 4; add.u64 %rd8, %rd2, %rd8;\n\
    st.global.f32 [%rd8], %f0;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) `B0` GPU PTX `lm_head` LoRA stage 2:
/// `logits[m, v] += sum_{k=0..rank-1} B[v, k] * u[m, k]` for `M = 1..=4` (supports compact `18 MB`
/// `BF16` when `b_is_bf16 != 0` and `F32` when `b_is_bf16 == 0`).
pub const LM_HEAD_LORA_B_ADD_BATCH_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_lm_head_lora_b_add_batch_f32(\n\
    .param .u64 param_lora_b,\n\
    .param .u64 param_u_f32,\n\
    .param .u64 param_logits_io,\n\
    .param .u32 param_vocab_size,\n\
    .param .u32 param_rank,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_logits_stride_elems,\n\
    .param .u32 param_b_is_bf16\n\
)\n\
{\n\
    .reg .pred %p<4>;\n\
    .reg .b32 %r<14>;\n\
    .reg .b64 %rd<12>;\n\
    .reg .f32 %f<6>;\n\
\n\
    mov.u32 %r0, %ctaid.x;\n\
    mov.u32 %r1, %ntid.x;\n\
    mov.u32 %r2, %tid.x;\n\
    mad.lo.u32 %r3, %r0, %r1, %r2;\n\
    mov.u32 %r4, %ctaid.y;\n\
    ld.param.u32 %r5, [param_vocab_size];\n\
    ld.param.u32 %r6, [param_rank];\n\
    ld.param.u32 %r7, [param_m_width];\n\
    setp.ge.u32 %p0, %r3, %r5; @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r4, %r7; @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_lora_b]; cvta.to.global.u64 %rd0, %rd0;\n\
    ld.param.u64 %rd1, [param_u_f32]; cvta.to.global.u64 %rd1, %rd1;\n\
    ld.param.u64 %rd2, [param_logits_io]; cvta.to.global.u64 %rd2, %rd2;\n\
    ld.param.u32 %r8, [param_logits_stride_elems];\n\
    ld.param.u32 %r9, [param_b_is_bf16];\n\
    setp.ne.u32 %p3, %r9, 0;\n\
\n\
    mul.wide.u32 %rd3, %r4, %r6; shl.b64 %rd3, %rd3, 2; add.u64 %rd1, %rd1, %rd3;\n\
    mul.wide.u32 %rd4, %r3, %r6;\n\
    shl.b64 %rd5, %rd4, 1;\n\
    shl.b64 %rd6, %rd4, 2;\n\
    selp.u64 %rd5, %rd5, %rd6, %p3;\n\
    add.u64 %rd0, %rd0, %rd5;\n\
\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.u32 %r10, 0;\n\
L_k:\n\
    setp.ge.u32 %p1, %r10, %r6; @%p1 bra L_add;\n\
    mul.wide.u32 %rd7, %r10, 4; add.u64 %rd8, %rd1, %rd7; ld.global.f32 %f1, [%rd8];\n\
    @%p3 bra L_bf16;\n\
    add.u64 %rd9, %rd0, %rd7; ld.global.f32 %f2, [%rd9];\n\
    bra L_fma;\n\
L_bf16:\n\
    mul.wide.u32 %rd7, %r10, 2; add.u64 %rd9, %rd0, %rd7;\n\
    ld.global.u16 %r11, [%rd9]; shl.b32 %r11, %r11, 16; mov.b32 %f2, %r11;\n\
L_fma:\n\
    fma.rn.f32 %f0, %f2, %f1, %f0;\n\
    add.u32 %r10, %r10, 1; bra L_k;\n\
L_add:\n\
    mul.wide.u32 %rd10, %r4, %r8; cvt.u64.u32 %rd11, %r3; add.u64 %rd10, %rd10, %rd11;\n\
    shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd2, %rd10;\n\
    ld.global.f32 %f3, [%rd10];\n\
    add.rn.f32 %f3, %f3, %f0;\n\
    st.global.f32 [%rd10], %f3;\n\
L_done:\n\
    ret;\n\
}\n\0";
