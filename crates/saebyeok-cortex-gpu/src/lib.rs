#![deny(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! GPU Hot-Cortex Port & Adapter crate (`saebyeok-cortex-gpu`):
//! - Orthogonal `HotCortexPort` boundary (`0` redundant wrappers, `0` `-lcuda` `DT_NEEDED` ELF link).
//! - `CudaDriverCortex`: runtime `dlopen("libcuda.so.1")` GPU discovery (`cuMemGetInfo_v2` /
//!   `cuDeviceGetAttribute`), manifest-driven dynamic dual-stream Pinned-DMA, zero-alloc typed
//!   `KernelArg` PTX/CUBIN launcher, built-in `saebyeok_dp4a_gemv_f32` INT8/FP32 kernel, and mandatory
//!   1-block PTX `P0` wake kick (`unsafe` strictly confined to `cuda_driver_ffi.rs`).
//! - `SimHotCortex`: `100%` safe Rust deterministic digital-twin fallback for Windows, CI, or
//!   driverless hosts with bit-accurate `saebyeok_dp4a_gemv_f32` parity.

pub use saebyeok_contract;
pub use saebyeok_core;
pub use saebyeok_core::WORKSPACE_VERSION;

pub mod composable_kernels;
pub mod cuda_driver_ffi;
pub mod hot_kernels;
pub mod port;
pub mod sim;
pub mod vision_kernels;
pub mod vision_ptx;

pub use composable_kernels::{
    dense_ffn_elastic_headroom_bytes, gelu_tanh_f32, hc4_post_inject_reference_f32,
    hc4_pre_mix_reference_f32, launch_dense_ffn_i8_step, launch_dp4a_lm_head_shortlist_argmax_f32,
    launch_hc4_final_collapse_f32, launch_hc4_post_inject_f32, launch_hc4_pre_mix_f32,
    launch_mtp_combine_hidden_embed_f32, launch_qsa_indexer_topk_f32,
    mtp_combine_hidden_embed_reference_f32, qsa_compress_k_block_f32,
    qsa_indexer_topk_reference_f32, reduce_shortlist_argmax_partials, sigmoid_f32, silu_f32,
    ShortlistArgmaxResult, BUILTIN_DENSE_FFN_GATE_UP_ACT_F32_MODULE_ID,
    BUILTIN_DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_MODULE_ID, BUILTIN_GEGLU_F32_MODULE_ID,
    BUILTIN_HC4_GATE_REDUCE_F32_MODULE_ID, BUILTIN_HC4_GROUPED_RMSNORM_F32_MODULE_ID,
    BUILTIN_HC4_POST_INJECT_BATCH_F32_MODULE_ID, BUILTIN_HC4_POST_INJECT_F32_MODULE_ID,
    BUILTIN_HC4_PRE_MIX_F32_MODULE_ID, BUILTIN_HC4_REPLICATE_F32_MODULE_ID,
    BUILTIN_HC4_SCALE_SILU_F32_MODULE_ID, BUILTIN_MTP_COMBINE_HIDDEN_EMBED_F32_MODULE_ID,
    BUILTIN_PLE_DILATED_CONV_ADD_F32_MODULE_ID, BUILTIN_PLE_GATE_VFLAT_F32_MODULE_ID,
    BUILTIN_QSA_INDEXER_TOPK_F32_MODULE_ID, BUILTIN_ZERO_F32_MODULE_ID,
    BUILTIN_GEMM_F32_M4_MODULE_ID, DEFAULT_HC4_COUNT,
    DEFAULT_HC4_LOWRANK, DEFAULT_LM_HEAD_SHORTLIST_ROWS, DEFAULT_QSA_COMPRESS_RATIO,
    DEFAULT_QSA_INDEXER_BUDGET, DEFAULT_QSA_INDEXER_HEADS, DEFAULT_QSA_INDEXER_HEAD_DIM,
    DENSE_FFN_ACT_GEGLU, DENSE_FFN_ACT_SWIGLU, DENSE_FFN_GATE_UP_ACT_F32_ENTRY_SYMBOL,
    DENSE_FFN_GATE_UP_ACT_F32_PTX, DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_ENTRY_SYMBOL,
    DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_PTX, GEGLU_F32_ENTRY_SYMBOL, GEGLU_F32_PTX,
    GEMM_F32_M4_ENTRY_SYMBOL, GEMM_F32_M4_PTX,
    HC4_FLAG_USE_COMBINE, HC4_GATE_REDUCE_F32_ENTRY_SYMBOL, HC4_GATE_REDUCE_F32_PTX,
    HC4_GROUPED_RMSNORM_F32_ENTRY_SYMBOL, HC4_GROUPED_RMSNORM_F32_PTX,
    HC4_POST_INJECT_BATCH_F32_ENTRY_SYMBOL, HC4_POST_INJECT_BATCH_F32_PTX,
    HC4_POST_INJECT_F32_ENTRY_SYMBOL, HC4_POST_INJECT_F32_PTX, HC4_PRE_MIX_F32_ENTRY_SYMBOL,
    HC4_PRE_MIX_F32_PTX, HC4_REPLICATE_F32_ENTRY_SYMBOL, HC4_REPLICATE_F32_PTX,
    HC4_SCALE_SILU_F32_ENTRY_SYMBOL, HC4_SCALE_SILU_F32_PTX, MAX_HC4_COUNT,
    MTP_COMBINE_HIDDEN_EMBED_F32_ENTRY_SYMBOL, MTP_COMBINE_HIDDEN_EMBED_F32_PTX,
    NORM_FLAG_ZERO_CENTERED, PLE_DILATED_CONV_ADD_F32_ENTRY_SYMBOL, PLE_DILATED_CONV_ADD_F32_PTX,
    PLE_GATE_VFLAT_F32_ENTRY_SYMBOL, PLE_GATE_VFLAT_F32_PTX, QSA_INDEXER_TOPK_F32_ENTRY_SYMBOL,
    QSA_INDEXER_TOPK_F32_PTX, ZERO_F32_ENTRY_SYMBOL, ZERO_F32_PTX,
};
pub use cuda_driver_ffi::CudaDriverCortex;
pub use hot_kernels::{
    apply_token_penalties_f32, build_gated_deltanet_step_sigmoid_ptx, f32_kv_token_bytes,
    f32_to_q24_40_clamped, fused_epilogue, fused_residual_rmsnorm_q8_1_reference_f32,
    fused_swiglu_q8_1_reference_f32, gpu_sample_token_reference_f32, gpu_sampler,
    gqa_attn_step_rht_i8_kv_reference_f32, is_supported_rht_head_dim,
    kv_mode_byte_savings_fraction, launch_fused_residual_rmsnorm_q8_1_f32,
    launch_fused_swiglu_q8_1_f32, launch_rht_kv_write_planar_i8_f32, launch_rht_transform_f32,
    load_builtin_hot_kernels, plan_q4_elastic_cache_chunks, planar_rht_kv_token_bytes,
    q24_40_to_f32, q4_superblock_dp4a, rht_kv, rht_kv_write_head_planar_i8_f32,
    rht_transform_head_f32, unreleased_hot_runtime_drop_count, unreleased_sampler_drop_count,
    xorshift64star_step, xorshift64star_uniform_f32, GpuAttentionOp, GpuFfnOp,
    GpuLayerBlockConfig, GpuParallelSampler, GpuResidualOp, GpuSamplerParams, HotGpuModelRuntime,
    MtpPrefixCompanion, PrefixStateSnapshot, BATCH_QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL,
    BATCH_QUANTIZE_ROW_I8_F32_PTX, BUILTIN_BATCH_QUANTIZE_ROW_I8_F32_MODULE_ID,
    BUILTIN_COPY_F32_MODULE_ID, BUILTIN_DELTANET_CHUNK_M4_F32_MODULE_ID,
    BUILTIN_DELTANET_CONV1D_SILU_F32_MODULE_ID, BUILTIN_DELTANET_RMSNORM_GATED_BATCH_F32_MODULE_ID,
    BUILTIN_DELTANET_STEP_F32_MODULE_ID, BUILTIN_DELTANET_STEP_SIGMOID_F32_MODULE_ID,
    BUILTIN_DP4A_GEMM_M4_DSCALE_MODULE_ID, BUILTIN_DP4A_GEMV_DSCALE_MODULE_ID,
    BUILTIN_DP4A_SHORTLIST_GEMM_M4_DSCALE_MODULE_ID, BUILTIN_F32_TO_F16_PACK_MODULE_ID,
    BUILTIN_FUSED_RESIDUAL_RMSNORM_Q8_1_F32_MODULE_ID, BUILTIN_FUSED_SWIGLU_Q8_1_F32_MODULE_ID,
    BUILTIN_GEMV_F32_MODULE_ID, BUILTIN_GQA_ATTN_STEP_F16_KV_F32_MODULE_ID,
    BUILTIN_GQA_ATTN_STEP_F32_MODULE_ID, BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID,
    BUILTIN_GPU_SAMPLE_TOKEN_F32_MODULE_ID, BUILTIN_HOT_PTX_MODULES,
    BUILTIN_I8_2D_DOWN_Q24_40_ADD_MODULE_ID, BUILTIN_I8_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
    BUILTIN_IQ4_XS_GEMV_Q24_40_F32_MODULE_ID, BUILTIN_LM_HEAD_LORA_A_BATCH_F32_MODULE_ID,
    BUILTIN_LM_HEAD_LORA_B_ADD_BATCH_F32_MODULE_ID, BUILTIN_LOGITS_ARGMAX_STATS_F32_MODULE_ID,
    BUILTIN_MOE_ROUTER_TOPK_F32_MODULE_ID, BUILTIN_Q24_40_COMMIT_HIDDEN_F32_MODULE_ID,
    BUILTIN_Q4_2D_DOWN_Q24_40_ADD_MODULE_ID, BUILTIN_Q4_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
    BUILTIN_Q4_K_GEMV_Q24_40_F32_MODULE_ID, BUILTIN_Q4_SHORTLIST_GEMM_Q24_40_F32_MODULE_ID,
    BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID, BUILTIN_QUANTIZE_ROW_I8_F32_MODULE_ID,
    BUILTIN_RESIDUAL_SCALE_ADD_F32_MODULE_ID, BUILTIN_RESIDUAL_SIGMOID_SCALE_ADD_F32_MODULE_ID,
    BUILTIN_RHT_KV_WRITE_PLANAR_I8_F32_MODULE_ID, BUILTIN_RHT_TRANSFORM_F32_MODULE_ID,
    BUILTIN_RMSNORM_F32_MODULE_ID, BUILTIN_RMSNORM_ZERO_CENTERED_F32_MODULE_ID,
    BUILTIN_ROPE_INPLACE_F32_MODULE_ID, BUILTIN_SWIGLU_F32_MODULE_ID,
    BUILTIN_VQ165_2D_DOWN_Q24_40_ADD_MODULE_ID, BUILTIN_VQ165_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
    BUILTIN_VQ165_GEMV_DSCALE_MODULE_ID, COPY_F32_ENTRY_SYMBOL, COPY_F32_PTX, DEFAULT_ROPE_THETA,
    DEFAULT_VQ_CACHE_CHUNK_BYTES, DELTANET_CHUNK_M4_F32_ENTRY_SYMBOL,
    DELTANET_CONV1D_SILU_F32_ENTRY_SYMBOL, DELTANET_CONV1D_SILU_F32_PTX,
    DELTANET_RMSNORM_GATED_BATCH_F32_ENTRY_SYMBOL, DELTANET_RMSNORM_GATED_BATCH_F32_PTX,
    DELTANET_STEP_F32_ENTRY_SYMBOL, DELTANET_STEP_SIGMOID_F32_ENTRY_SYMBOL,
    DP4A_GEMM_M4_DSCALE_ENTRY_SYMBOL, DP4A_GEMM_M4_DSCALE_PTX, DP4A_GEMV_DSCALE_ENTRY_SYMBOL,
    DP4A_GEMV_DSCALE_PTX, DP4A_SHORTLIST_GEMM_M4_DSCALE_ENTRY_SYMBOL,
    DP4A_SHORTLIST_GEMM_M4_DSCALE_PTX, F32_TO_F16_PACK_ENTRY_SYMBOL, F32_TO_F16_PACK_PTX,
    FUSED_RESIDUAL_RMSNORM_Q8_1_F32_ENTRY_SYMBOL, FUSED_RESIDUAL_RMSNORM_Q8_1_F32_PTX,
    FUSED_SWIGLU_Q8_1_F32_ENTRY_SYMBOL, FUSED_SWIGLU_Q8_1_F32_PTX,
    GATED_DELTANET_CHUNK_M4_F32_PTX, GATED_DELTANET_STEP_F32_PTX, GEMV_F32_ENTRY_SYMBOL,
    GEMV_F32_PTX, GPU_Q24_40_FRAC_BITS, GPU_Q24_40_TERM_MAX_F32, GPU_Q24_40_TERM_MAX_I64,
    GPU_SAMPLER_GREEDY_TEMP_THRESHOLD, GPU_SAMPLER_TOP_P_BISECT_ITERS,
    GPU_SAMPLE_TOKEN_F32_ENTRY_SYMBOL, GPU_SAMPLE_TOKEN_F32_PTX,
    GQA_ATTN_STEP_F16_KV_F32_ENTRY_SYMBOL, GQA_ATTN_STEP_F16_KV_F32_PTX,
    GQA_ATTN_STEP_F32_ENTRY_SYMBOL, GQA_ATTN_STEP_F32_PTX,
    GQA_ATTN_STEP_RHT_I8_KV_F32_ENTRY_SYMBOL, GQA_ATTN_STEP_RHT_I8_KV_F32_PTX,
    I8_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL, I8_2D_DOWN_Q24_40_ADD_PTX,
    I8_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL, I8_2D_GATE_UP_SWIGLU_F32_PTX,
    IQ4_XS_GEMV_Q24_40_F32_ENTRY_SYMBOL, IQ4_XS_GEMV_Q24_40_F32_PTX,
    LM_HEAD_LORA_A_BATCH_F32_ENTRY_SYMBOL, LM_HEAD_LORA_A_BATCH_F32_PTX,
    LM_HEAD_LORA_B_ADD_BATCH_F32_ENTRY_SYMBOL, LM_HEAD_LORA_B_ADD_BATCH_F32_PTX,
    LOGITS_ARGMAX_STATS_F32_ENTRY_SYMBOL, LOGITS_ARGMAX_STATS_F32_PTX, MAX_FUSED_EXPERT_PAIRS,
    MOE_ROUTER_TOPK_F32_ENTRY_SYMBOL, MOE_ROUTER_TOPK_F32_PTX,
    Q24_40_COMMIT_HIDDEN_F32_ENTRY_SYMBOL, Q24_40_COMMIT_HIDDEN_F32_PTX,
    Q4_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL, Q4_2D_DOWN_Q24_40_ADD_PTX,
    Q4_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL, Q4_2D_GATE_UP_SWIGLU_F32_PTX,
    Q4_K_GEMV_Q24_40_F32_ENTRY_SYMBOL, Q4_K_GEMV_Q24_40_F32_PTX,
    Q4_SHORTLIST_GEMM_Q24_40_F32_ENTRY_SYMBOL, Q4_SHORTLIST_GEMM_Q24_40_F32_PTX, Q8_1_BLOCK_BYTES,
    QUANTIZE_Q8_1_F32_ENTRY_SYMBOL, QUANTIZE_Q8_1_F32_PTX, QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL,
    QUANTIZE_ROW_I8_F32_PTX, RESIDUAL_SCALE_ADD_F32_ENTRY_SYMBOL, RESIDUAL_SCALE_ADD_F32_PTX,
    RESIDUAL_SIGMOID_SCALE_ADD_F32_ENTRY_SYMBOL, RESIDUAL_SIGMOID_SCALE_ADD_F32_PTX,
    RHT_FALLBACK_SCALE_SENTINEL, RHT_KV_WRITE_PLANAR_I8_F32_ENTRY_SYMBOL,
    RHT_KV_WRITE_PLANAR_I8_F32_PTX, RHT_RUNTIME_FALLBACK_SLOTS, RHT_TRANSFORM_F32_ENTRY_SYMBOL,
    RHT_TRANSFORM_F32_PTX, RMSNORM_F32_ENTRY_SYMBOL, RMSNORM_F32_PTX,
    RMSNORM_ZERO_CENTERED_F32_ENTRY_SYMBOL, RMSNORM_ZERO_CENTERED_F32_PTX,
    ROPE_INPLACE_F32_ENTRY_SYMBOL, ROPE_INPLACE_F32_PTX, SWIGLU_F32_ENTRY_SYMBOL, SWIGLU_F32_PTX,
    VQ165_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL, VQ165_2D_DOWN_Q24_40_ADD_PTX,
    VQ165_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL, VQ165_2D_GATE_UP_SWIGLU_F32_PTX,
    VQ165_GEMV_DSCALE_ENTRY_SYMBOL, VQ165_GEMV_DSCALE_PTX,
};
pub use port::{
    compute_device_sol_report, estimate_ptx_jit_attr, validate_builtin_hot_kernel_contract,
    validate_dp4a_gemv_contract, validate_micro_expert_placement, CacheBlendStitchReport,
    CacheBlendStitchRequest, CortexBackendKind, CortexError, CortexPipelineConfig, DeviceBufferId,
    HotCortexPort, KernelArg, KernelLaunchSpec, LiveGpuTelemetry, PipelineSyncTelemetry,
    PowerTransitionReport, PtxParamSignature, WakeP0Report, ASYNC_STAGING_RING_SLOTS,
    ASYNC_STAGING_SLOT_BYTES, BUILTIN_DP4A_GEMV_MODULE_ID, DEFAULT_HOT_VRAM_BUDGET_FRACTION,
    DEEPSLEEP_VRAM_THRESHOLD_BYTES, DEFAULT_PIPELINE_LAYERS, DP4A_GEMV_ENTRY_SYMBOL, DP4A_GEMV_PTX,
    HOT_VRAM_RESIDENT_BYTES_4070S, HOT_VRAM_RESIDENT_BYTES_REF_12GB, LAYER_ACTIVATION_DMA_BYTES,
    MAX_BATCH_M, MAX_KERNEL_ARGS, MAX_LAYER_ACTIVATION_DMA_BYTES, MAX_PIPELINE_LAYERS,
    MAX_ROUTER_TOP_K, MIN_LAYER_ACTIVATION_DMA_BYTES, P0_WAKE_DUMMY_PTX, P0_WAKE_ENTRY_SYMBOL,
    ROUTER_TOPK_RECORD_BYTES,
};
pub use sim::SimHotCortex;
pub use vision_kernels::{
    load_builtin_vision_kernels, unreleased_vision_runtime_drop_count, VisionGpuModelRuntime,
    BUILTIN_LAYERNORM_F32_MODULE_ID, BUILTIN_VIT_MHA_STEP_F32_MODULE_ID,
    LAYERNORM_F32_ENTRY_SYMBOL, LAYERNORM_F32_PTX, VIT_MHA_STEP_F32_ENTRY_SYMBOL,
    VIT_MHA_STEP_F32_PTX,
};
pub use vision_ptx::{
    vis_gelu_erf_reference_f32, vis_gelu_tanh_reference_f32, BUILTIN_VISION_BATCHED_PTX_MODULES,
    BUILTIN_VISION_EXTRA_PTX_MODULES, BUILTIN_VIS_BIAS_ADD_2D_F32_MODULE_ID,
    BUILTIN_VIS_DP4A_GEMM_BATCHED_DSCALE_F32_MODULE_ID,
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

/// Single-binary runtime hot-cortex factory with default `8,192 B`/layer activation geometry.
pub fn open_hot_cortex_auto(
    prefer_sim: bool,
    num_layers: usize,
) -> Result<Box<dyn HotCortexPort + Send>, CortexError> {
    let cfg = CortexPipelineConfig::default_for_layers(num_layers)?;
    open_hot_cortex_with_config(prefer_sim, cfg)
}

/// Manifest-driven runtime hot-cortex factory: opens `CudaDriverCortex` with dynamic
/// [`CortexPipelineConfig`] unless `prefer_sim` is set, seamlessly falling back to `SimHotCortex`.
pub fn open_hot_cortex_with_config(
    prefer_sim: bool,
    config: CortexPipelineConfig,
) -> Result<Box<dyn HotCortexPort + Send>, CortexError> {
    if !prefer_sim {
        if let Ok(cuda) = CudaDriverCortex::try_open_with_config(0, config) {
            return Ok(Box::new(cuda));
        }
    }
    Ok(Box::new(SimHotCortex::with_config(config)?))
}

/// Open hot-cortex directly from a `DHSLAB02` [`saebyeok_contract::SuperSlabHeader`] manifest (`0` hardcoding).
pub fn open_hot_cortex_from_header(
    prefer_sim: bool,
    header: &saebyeok_contract::SuperSlabHeader,
) -> Result<Box<dyn HotCortexPort + Send>, CortexError> {
    let cfg = CortexPipelineConfig::from_superslab_header(header)?;
    open_hot_cortex_with_config(prefer_sim, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use saebyeok_contract::{
        encode_q16, DeltaNetFooterSummary, GpuPowerState, ModelTopologySpec, SuperSlabHeader,
    };

    #[test]
    fn test_auto_fallback_and_40x8kb_pipelined_dma() {
        let mut cortex =
            open_hot_cortex_auto(true, DEFAULT_PIPELINE_LAYERS).expect("open SimHotCortex");
        assert_eq!(cortex.backend_kind(), CortexBackendKind::SimFallback);
        assert_eq!(cortex.num_layers(), 40);
        assert_eq!(cortex.layer_activation_bytes(), LAYER_ACTIVATION_DMA_BYTES);
        assert!(cortex.device_caps().sm_count >= 1);

        let custom_ptx = b".version 7.0\n.target sm_89\n.address_size 64\n.visible .entry q4_hot_gemv() { ret; }\n";
        cortex
            .load_module_image("q4_hot_gemv_mod", custom_ptx, "q4_hot_gemv")
            .expect("PTX load ok");
        let mut fake_cubin = vec![0u8; 32];
        fake_cubin[..4].copy_from_slice(b"\x7FELF");
        cortex
            .load_module_image("sm89_tc_cubin", &fake_cubin, "tc_entry")
            .expect("CUBIN load ok");

        let act_in = [0x2Au8; LAYER_ACTIVATION_DMA_BYTES];
        for l in 0..DEFAULT_PIPELINE_LAYERS {
            cortex
                .submit_layer_activation_dma(l, &act_in)
                .expect("async DMA submit");
        }
        cortex
            .launch_module_kernel(&KernelLaunchSpec::single_layer_1d(
                "q4_hot_gemv_mod",
                4,
                128,
                39,
            ))
            .expect("launch PTX kernel");

        let mut out_buf = vec![0u8; DEFAULT_PIPELINE_LAYERS * LAYER_ACTIVATION_DMA_BYTES];
        let telem = cortex
            .sync_token_pipeline(&mut out_buf)
            .expect("single token-boundary sync");
        assert_eq!(telem.queued_layers, 40);
        assert_eq!(telem.launched_kernels, 1);
        assert_eq!(telem.stream_sync_calls, 1);
        assert!(
            telem.pipeline_elapsed_ms <= 0.50,
            "pipelined 40x8KB DMA {} ms > 0.50 ms budget",
            telem.pipeline_elapsed_ms
        );
    }

    #[test]
    fn test_manifest_driven_non_default_topology_and_128_layers() {
        // Test 96-layer (> 64!) model with d_model=5120 FP16 -> 10,240 B/layer (zero 40L/8KB hardcoding!)
        let topo = ModelTopologySpec::new(5120, 1536, 2, 6);
        let hdr = SuperSlabHeader::with_topology(96, 128, 640 * 1024, encode_q16(0.96), 72, 0, topo);
        let mut cortex = open_hot_cortex_from_header(false, &hdr).expect("open 96x10KB cortex");
        assert_eq!(cortex.num_layers(), 96);
        assert_eq!(cortex.layer_activation_bytes(), 10_240);

        let _ = cortex.wake_p0_if_needed().expect("wake P0");
        let act_10kb = vec![0x1Fu8; 10_240];
        // Passing old 8192B buffer MUST fail closed on 10,240B topology!
        assert_eq!(
            cortex.submit_layer_activation_dma(0, &[0u8; 8192]),
            Err(CortexError::InvalidDmaPayloadSize {
                got: 8192,
                expected: 10_240
            })
        );
        for l in 0..96 {
            cortex
                .submit_layer_activation_dma(l, &act_10kb)
                .expect("96L dynamic DMA");
        }
        let mut out_buf = vec![0u8; 96 * 10_240];
        let telem = cortex.sync_token_pipeline(&mut out_buf).expect("sync 96L");
        assert_eq!(telem.queued_layers, 96);
    }

    #[test]
    fn test_parameterized_dp4a_gemv_ptx_parity_and_arg_guards() {
        let mut cortex = open_hot_cortex_auto(false, 8).expect("open hot cortex");
        let _ = cortex.wake_p0_if_needed().expect("wake P0");

        // Verify fail-closed arity & width checking on built-in 7-arg `saebyeok_dp4a_gemv_f32`
        let spec = KernelLaunchSpec::for_dp4a_gemv(128, 0);
        assert!(matches!(
            cortex.launch_module_kernel(&spec),
            Err(CortexError::KernelArgCountMismatch {
                expected: 7,
                got: 0,
                ..
            })
        ));

        // Build arbitrary non-hardcoded matrix shape: 96 rows x 1536 cols
        let rows: usize = 96;
        let cols: usize = 1536;
        let mut weights_i8 = vec![0i8; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                weights_i8[r * cols + c] = (((r * 31 + c * 17 + 5) % 251) as i32 - 125) as i8;
            }
        }
        let mut x_i8 = vec![0i8; cols];
        for (c, slot) in x_i8.iter_mut().enumerate() {
            *slot = (((c * 23 + 11) % 241) as i32 - 120) as i8;
        }
        let row_scales: Vec<f32> = (0..rows)
            .map(|r| 0.015625 * (1.0 + (r % 13) as f32 * 0.04))
            .collect();
        let act_scale = 0.03125f32;

        // Compute exact CPU scalar golden reference
        let mut expected = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc: i32 = 0;
            for c in 0..cols {
                acc += i32::from(weights_i8[r * cols + c]) * i32::from(x_i8[c]);
            }
            expected[r] = (acc as f32) * (row_scales[r] * act_scale);
        }

        // Upload weights, row_scales, and input activation to safe DeviceBufferIds
        let w_bytes: Vec<u8> = weights_i8.iter().map(|&v| v as u8).collect();
        let x_bytes: Vec<u8> = x_i8.iter().map(|&v| v as u8).collect();
        let mut s_bytes = Vec::with_capacity(rows * 4);
        for &s in &row_scales {
            s_bytes.extend_from_slice(&s.to_le_bytes());
        }

        let buf_w = cortex.alloc_device_buffer(w_bytes.len()).unwrap();
        let buf_s = cortex.alloc_device_buffer(s_bytes.len()).unwrap();
        let buf_x = cortex.alloc_device_buffer(x_bytes.len()).unwrap();
        cortex.upload_device_buffer(buf_w, 0, &w_bytes).unwrap();
        cortex.upload_device_buffer(buf_s, 0, &s_bytes).unwrap();
        cortex.upload_device_buffer(buf_x, 0, &x_bytes).unwrap();

        // Wrong width (passing U32 instead of 8B pointer at arg[0]) MUST fail closed!
        let bad_args = [
            KernelArg::U32(0),
            KernelArg::DeviceBuffer {
                buffer_id: buf_s,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: buf_x,
                byte_offset: 0,
            },
            KernelArg::LayerActOut { layer_idx: 3 },
            KernelArg::U32(rows as u32),
            KernelArg::U32(cols as u32),
            KernelArg::F32(act_scale),
        ];
        assert!(matches!(
            cortex.launch_kernel_with_args(&KernelLaunchSpec::for_dp4a_gemv(rows as u32, 3), &bad_args),
            Err(CortexError::KernelArgWidthMismatch { arg_idx: 0, .. })
        ));

        // Valid launch writing directly into LayerActOut(3) -> retrieved via sync_token_pipeline!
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
                byte_offset: 0,
            },
            KernelArg::LayerActOut { layer_idx: 3 },
            KernelArg::U32(rows as u32),
            KernelArg::U32(cols as u32),
            KernelArg::F32(act_scale),
        ];
        cortex
            .launch_kernel_with_args(
                &KernelLaunchSpec::for_dp4a_gemv(rows as u32, 3),
                &args,
            )
            .expect("launch saebyeok_dp4a_gemv_f32");

        let mut out_all = vec![0u8; 8 * cortex.layer_activation_bytes()];
        let telem = cortex.sync_token_pipeline(&mut out_all).unwrap();
        assert_eq!(telem.launched_kernels, 1);

        let l3_start = 3 * cortex.layer_activation_bytes();
        let mut max_err = 0.0f32;
        for (r, &exp_v) in expected.iter().enumerate() {
            let off = l3_start + r * 4;
            let got_v = f32::from_le_bytes([
                out_all[off],
                out_all[off + 1],
                out_all[off + 2],
                out_all[off + 3],
            ]);
            max_err = max_err.max((got_v - exp_v).abs());
        }
        assert!(
            max_err <= 1e-4,
            "DP4A GEMV max_abs_err {max_err} exceeded tolerance"
        );

        cortex.free_device_buffer(buf_w).unwrap();
        cortex.free_device_buffer(buf_s).unwrap();
        cortex.free_device_buffer(buf_x).unwrap();
        // Use-after-free on freed DeviceBufferId MUST fail closed!
        assert_eq!(
            cortex.free_device_buffer(buf_w),
            Err(CortexError::InvalidDeviceBuffer(buf_w))
        );

        // Adversarial regression tests for F1, F2, F5:
        // (a) Forged `KernelArg::U64` pointer or small buffer OOB or writing into `LayerActIn` MUST fail closed!
        let tiny_buf = cortex.alloc_device_buffer(16).unwrap();
        let forged_ptr_args = [
            KernelArg::U64(0xDEAD_BEEF),
            KernelArg::DeviceBuffer {
                buffer_id: tiny_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: tiny_buf,
                byte_offset: 0,
            },
            KernelArg::LayerActOut { layer_idx: 0 },
            KernelArg::U32(4),
            KernelArg::U32(4),
            KernelArg::F32(1.0),
        ];
        assert!(cortex
            .launch_kernel_with_args(&KernelLaunchSpec::for_dp4a_gemv(4, 0), &forged_ptr_args)
            .is_err());

        let oob_gemv_args = [
            KernelArg::DeviceBuffer {
                buffer_id: tiny_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: tiny_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: tiny_buf,
                byte_offset: 0,
            },
            KernelArg::LayerActOut { layer_idx: 0 },
            KernelArg::U32(32), // requires 32 * 32 = 1024 B > 16 B!
            KernelArg::U32(32),
            KernelArg::F32(1.0),
        ];
        assert!(matches!(
            cortex.launch_kernel_with_args(&KernelLaunchSpec::for_dp4a_gemv(32, 0), &oob_gemv_args),
            Err(CortexError::DeviceBufferOutOfBounds { .. })
        ));

        let write_into_act_in_args = [
            KernelArg::DeviceBuffer {
                buffer_id: tiny_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: tiny_buf,
                byte_offset: 0,
            },
            KernelArg::DeviceBuffer {
                buffer_id: tiny_buf,
                byte_offset: 0,
            },
            KernelArg::LayerActIn { layer_idx: 0 }, // read-only input slot!
            KernelArg::U32(1),
            KernelArg::U32(4),
            KernelArg::F32(1.0),
        ];
        assert!(cortex
            .launch_kernel_with_args(
                &KernelLaunchSpec::for_dp4a_gemv(1, 0),
                &write_into_act_in_args
            )
            .is_err());

        // One-past-the-end offset (`byte_offset == byte_len`) MUST fail closed!
        let past_end_ptx = b".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry one_ptr(.param .u64 p0) { ret; }\n";
        cortex
            .load_module_image("one_ptr_mod", past_end_ptx, "one_ptr")
            .unwrap();
        assert!(matches!(
            cortex.launch_kernel_with_args(
                &KernelLaunchSpec::single_layer_1d("one_ptr_mod", 1, 1, 0),
                &[KernelArg::DeviceBuffer {
                    buffer_id: tiny_buf,
                    byte_offset: 16
                }]
            ),
            Err(CortexError::DeviceBufferOutOfBounds { .. })
        ));

        // (b) PTX comment spoofing (`// .entry spoofed()`) MUST NOT bypass actual `.param` signature!
        let commented_ptx = b"// .visible .entry spoofed()\n/* .entry spoofed() */\n.version 7.0\n.target sm_80\n.address_size 64\n.visible .entry spoofed(.param .u64 p0, .param .u32 p1)\n{\n    ret;\n}\n";
        cortex
            .load_module_image("spoof_mod", commented_ptx, "spoofed")
            .unwrap();
        assert!(matches!(
            cortex.launch_module_kernel(&KernelLaunchSpec::single_layer_1d("spoof_mod", 1, 1, 0)),
            Err(CortexError::KernelArgCountMismatch {
                expected: 2,
                got: 0,
                ..
            })
        ));

        // (c) Mixed natural alignment (`[.u64, .u32, .u64]`) via `CU_LAUNCH_PARAM_BUFFER_POINTER`:
        // Verify on real CUDA Driver (and Sim) that 4-byte padding between `.u32` and trailing `.u64` matches PTX ABI!
        let align_ptx = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry mixed_align_write(.param .u64 p_unused, .param .u32 p_val, .param .u64 p_dst)\n\
{\n\
    .reg .b32 %r1;\n\
    .reg .b64 %rd<3>;\n\
    ld.param.u32 %r1, [p_val];\n\
    ld.param.u64 %rd1, [p_dst];\n\
    cvta.to.global.u64 %rd2, %rd1;\n\
    st.global.u32 [%rd2], %r1;\n\
    ret;\n\
}\n";
        cortex
            .load_module_image("mixed_align_mod", align_ptx, "mixed_align_write")
            .unwrap();
        cortex
            .launch_kernel_with_args(
                &KernelLaunchSpec::single_layer_1d("mixed_align_mod", 1, 1, 0),
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: tiny_buf,
                        byte_offset: 0,
                    },
                    KernelArg::U32(0xCAFE_BABE),
                    KernelArg::DeviceBuffer {
                        buffer_id: tiny_buf,
                        byte_offset: 8,
                    },
                ],
            )
            .expect("mixed alignment launch ok");
        if cortex.backend_kind() == CortexBackendKind::CudaDriver {
            let mut readback = [0u8; 4];
            cortex
                .download_device_buffer(tiny_buf, 8, &mut readback)
                .unwrap();
            assert_eq!(u32::from_le_bytes(readback), 0xCAFE_BABE);
        }

        // (d) DeepSleep MUST NOT be bypassed by calling `evaluate_power_transition(0.0, true, ...)`!
        let _ = cortex.evaluate_power_transition(2400.0, false, 1800.0).unwrap();
        assert_eq!(cortex.power_state(), GpuPowerState::DeepSleep);
        let bypass_attempt = cortex.evaluate_power_transition(0.0, true, 1800.0).unwrap();
        assert_eq!(bypass_attempt.new_state, GpuPowerState::DeepSleep);
        assert_eq!(
            cortex.upload_device_buffer(tiny_buf, 0, &[1, 2, 3, 4]),
            Err(CortexError::P0WakeKickRequiredBeforeDma)
        );
        let _ = cortex.wake_p0_if_needed().unwrap();
        cortex.free_device_buffer(tiny_buf).unwrap();
    }

    #[test]
    fn test_two_stage_power_fsm_zero_d3cold_on_scanout_and_mandatory_p0_kick() {
        let mut sim = SimHotCortex::new(40).unwrap();
        let expected_vram = sim.resident_vram_bytes();
        assert!(expected_vram > DEEPSLEEP_VRAM_THRESHOLD_BYTES);

        for &idle_s in &[10.0, 600.0, 1800.0, 36_000.0] {
            let rep = sim
                .evaluate_power_transition(idle_s, true, 1800.0)
                .expect("power eval");
            assert_eq!(rep.new_state, GpuPowerState::P8LightSleep);
            assert_eq!(sim.d3cold_transitions(), 0);
            assert!(rep.resident_vram_bytes > DEEPSLEEP_VRAM_THRESHOLD_BYTES);
        }

        let deep = sim
            .evaluate_power_transition(2400.0, false, 1800.0)
            .expect("enter DeepSleep");
        assert_eq!(deep.new_state, GpuPowerState::DeepSleep);
        assert!(deep.resident_vram_bytes < DEEPSLEEP_VRAM_THRESHOLD_BYTES);
        assert_eq!(sim.d3cold_transitions(), 1);

        let act = [0u8; LAYER_ACTIVATION_DMA_BYTES];
        assert_eq!(
            sim.submit_layer_activation_dma(0, &act),
            Err(CortexError::P0WakeKickRequiredBeforeDma)
        );

        let wake = sim.wake_p0_if_needed().expect("wake P0");
        assert!(wake.p0_ptx_kick_fired);
        assert_eq!(wake.active_pcie_gen, 4);
        assert_eq!(wake.active_pcie_width, 16);
        assert_eq!(sim.p0_kick_count(), 1);
        assert_eq!(sim.power_state(), GpuPowerState::P0Active);
        assert_eq!(sim.resident_vram_bytes(), expected_vram);

        sim.submit_layer_activation_dma(0, &act)
            .expect("DMA after P0 kick");
    }

    #[test]
    fn test_cacheblend_deltanet_stitching_and_zero_drift_post_attn40_guard() {
        let mut sim = SimHotCortex::new(40).unwrap();
        sim.wake_p0_if_needed().unwrap();

        let bad_req = CacheBlendStitchRequest {
            b_ssd: 4,
            discont_severity: 0.65,
            requested_alpha_cb: 0.08,
            deltanet_footer: None,
            vram_bw_gbs: 0.0, // exercises runtime device_caps().estimated_vram_bw_gbs fallback
            gpu_int4_gops: 142_000.0,
        };
        assert!(matches!(
            sim.stitch_cacheblend_boundary(&bad_req),
            Err(CortexError::MissingDeltaNetFooterForDiscontinuousKv { b_ssd: 4 })
        ));

        let footer = DeltaNetFooterSummary::new(8192, 29, true, [0x42u8; 32], 1200, 950);
        let ok_req = CacheBlendStitchRequest {
            deltanet_footer: Some(footer),
            ..bad_req
        };
        let stitched = sim.stitch_cacheblend_boundary(&ok_req).expect("stitch ok");
        assert!(stitched.deltanet_phase_restored);
        assert!((stitched.effective_alpha_cb - 0.08).abs() < 1e-12);
        assert!(stitched.stitched_recall > 0.97);
        assert!(stitched.gpu_cost_ms > 0.0 && stitched.gpu_cost_ms < 0.30);

        for pre_layer in 0..39u32 {
            assert_eq!(
                validate_micro_expert_placement(pre_layer, 40, true),
                Err(CortexError::PreAttn40PersistedDriftForbidden {
                    layer_idx: pre_layer,
                    num_layers: 40
                })
            );
            assert!(validate_micro_expert_placement(pre_layer, 40, false).is_ok());
        }
        assert!(validate_micro_expert_placement(39, 40, true).is_ok());
    }

    #[test]
    fn test_live_or_auto_hot_cortex_40x8kb_dma_and_ptx_p0_kick() {
        let mut cortex =
            open_hot_cortex_auto(false, DEFAULT_PIPELINE_LAYERS).expect("open auto hot cortex");
        assert_eq!(cortex.num_layers(), DEFAULT_PIPELINE_LAYERS);
        assert!(cortex.device_caps().total_vram_bytes > 0);

        let valid_ptx = b".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry q4_hot_gemv()\n{\n    ret;\n}\n";
        cortex
            .load_module_image("q4_hot_gemv_mod", valid_ptx, "q4_hot_gemv")
            .expect("valid PTX load ok");

        // 1-arg PTX entry launched via zero-arg `launch_module_kernel` MUST fail closed on BOTH backends!
        let arg1_ptx = b".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry need_arg(.param .u64 p0)\n{\n    ret;\n}\n";
        cortex
            .load_module_image("arg1_mod", arg1_ptx, "need_arg")
            .expect("1-arg PTX module loads");
        assert!(
            cortex
                .launch_module_kernel(&KernelLaunchSpec::single_layer_1d("arg1_mod", 1, 1, 0))
                .is_err(),
            "1-arg PTX kernel with 0 args must fail closed"
        );

        if cortex.backend_kind() == CortexBackendKind::CudaDriver {
            let mut corrupt_cubin = [0u8; 32];
            corrupt_cubin[..4].copy_from_slice(b"\x7FELF");
            assert!(
                cortex
                    .load_module_image("corrupt_cubin", &corrupt_cubin, "tc_entry")
                    .is_err(),
                "real cuModuleLoadData must reject truncated ELF cubin"
            );

            cortex
                .load_module_image("q4_hot_gemv_mod", valid_ptx, "q4_hot_gemv")
                .expect("module hot-swap ok");
        }

        let deep = cortex
            .evaluate_power_transition(2400.0, false, 1800.0)
            .expect("enter DeepSleep");
        assert_eq!(deep.new_state, GpuPowerState::DeepSleep);
        let act_in = [0x5Au8; LAYER_ACTIVATION_DMA_BYTES];
        assert_eq!(
            cortex.submit_layer_activation_dma(0, &act_in),
            Err(CortexError::P0WakeKickRequiredBeforeDma)
        );
        let wake = cortex.wake_p0_if_needed().expect("1-block PTX P0 kick");
        assert!(wake.p0_ptx_kick_fired);
        assert_eq!(cortex.p0_kick_count(), 1);
        assert_eq!(cortex.power_state(), GpuPowerState::P0Active);
        assert!(wake.active_pcie_width >= 8);

        let mut out_buf = vec![0u8; DEFAULT_PIPELINE_LAYERS * LAYER_ACTIVATION_DMA_BYTES];
        for _ in 0..32 {
            for l in 0..DEFAULT_PIPELINE_LAYERS {
                cortex.submit_layer_activation_dma(l, &act_in).unwrap();
            }
            let _ = cortex.sync_token_pipeline(&mut out_buf).unwrap();
        }

        let n_tokens = 200u32;
        let mut elapsed_sum_ms = 0.0;
        for tok in 0..n_tokens {
            let t0 = std::time::Instant::now();
            for l in 0..DEFAULT_PIPELINE_LAYERS {
                cortex.submit_layer_activation_dma(l, &act_in).unwrap();
            }
            if tok == 0 {
                cortex
                    .launch_module_kernel(&KernelLaunchSpec::single_layer_1d(
                        "q4_hot_gemv_mod",
                        2,
                        64,
                        39,
                    ))
                    .unwrap();
            }
            let telem = cortex.sync_token_pipeline(&mut out_buf).unwrap();
            let full_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(telem.queued_layers, 40);
            assert_eq!(telem.launched_kernels, u32::from(tok == 0));
            assert_eq!(telem.stream_sync_calls, 1);
            elapsed_sum_ms += full_ms;
        }
        let mean_ms = elapsed_sum_ms / f64::from(n_tokens);
        assert!(
            mean_ms <= 0.50,
            "backend={:?} steady-state 40x8KB pipelined DMA {:.4} ms > 0.50 ms budget",
            cortex.backend_kind(),
            mean_ms
        );
    }

    #[test]
    fn test_vit_mha_step_f32_multi_patch_ptx_sim_parity() {
        let mut cortex = open_hot_cortex_auto(false, 4).expect("open hot cortex");
        let _ = cortex.wake_p0_if_needed().expect("wake P0");
        load_builtin_vision_kernels(&mut *cortex).expect("load builtin vision PTX kernels");

        // Test both multi-patch (`seq=16`) and multi-warp-pass (`seq=40 > 32`) geometries.
        for &seq_len in &[16usize, 40usize] {
            let num_heads = 4usize;
            let head_dim = 64usize;
            let h_dim = num_heads * head_dim;

            let q_all: Vec<f32> = (0..seq_len * h_dim)
                .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.03125)
                .collect();
            let k_all: Vec<f32> = (0..seq_len * h_dim)
                .map(|i| (((i * 29 + 7) % 89) as f32 - 44.0) * 0.03125)
                .collect();
            let v_all: Vec<f32> = (0..seq_len * h_dim)
                .map(|i| (((i * 13 + 11) % 83) as f32 - 41.0) * 0.03125)
                .collect();

            let to_le = |xs: &[f32]| -> Vec<u8> {
                let mut out = Vec::with_capacity(xs.len() * 4);
                for &v in xs {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            };

            let q_bytes = to_le(&q_all);
            let k_bytes = to_le(&k_all);
            let v_bytes = to_le(&v_all);
            let buf_q = cortex.alloc_device_buffer(q_bytes.len()).unwrap();
            let buf_k = cortex.alloc_device_buffer(k_bytes.len()).unwrap();
            let buf_v = cortex.alloc_device_buffer(v_bytes.len()).unwrap();
            let buf_out = cortex.alloc_device_buffer(h_dim * 4).unwrap();
            let buf_scores = cortex.alloc_device_buffer(num_heads * seq_len * 4).unwrap();

            cortex.upload_device_buffer(buf_q, 0, &q_bytes).unwrap();
            cortex.upload_device_buffer(buf_k, 0, &k_bytes).unwrap();
            cortex.upload_device_buffer(buf_v, 0, &v_bytes).unwrap();

            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let mut out_raw = vec![0u8; h_dim * 4];
            for &t in &[0usize, seq_len / 2, seq_len - 1] {
                let spec = KernelLaunchSpec::single_layer_1d(
                    BUILTIN_VIT_MHA_STEP_F32_MODULE_ID,
                    num_heads as u32,
                    32,
                    0,
                );
                let args = [
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_q,
                        byte_offset: t * h_dim * 4,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_k,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_v,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_out,
                        byte_offset: 0,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: buf_scores,
                        byte_offset: 0,
                    },
                    KernelArg::U32(seq_len as u32),
                    KernelArg::U32(num_heads as u32),
                    KernelArg::U32(head_dim as u32),
                ];
                cortex
                    .launch_kernel_with_args(&spec, &args)
                    .expect("launch saebyeok_vit_mha_step_f32");
                cortex
                    .download_device_buffer(buf_out, 0, &mut out_raw)
                    .unwrap();

                // Exact CPU golden bidirectional MHA for query token `t`.
                let mut max_err = 0.0f32;
                for h in 0..num_heads {
                    let q_head = &q_all[t * h_dim + h * head_dim..t * h_dim + (h + 1) * head_dim];
                    let mut scores = vec![0.0f32; seq_len];
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..seq_len {
                        let k_head = &k_all[s * h_dim + h * head_dim..s * h_dim + (h + 1) * head_dim];
                        let dot: f32 = q_head.iter().zip(k_head.iter()).map(|(&a, &b)| a * b).sum();
                        let sc = dot * scale;
                        scores[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        sum += *sc;
                    }
                    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                    for d in 0..head_dim {
                        let mut acc = 0.0f32;
                        for s in 0..seq_len {
                            acc += (scores[s] * inv) * v_all[s * h_dim + h * head_dim + d];
                        }
                        let off = (h * head_dim + d) * 4;
                        let got = f32::from_le_bytes([
                            out_raw[off],
                            out_raw[off + 1],
                            out_raw[off + 2],
                            out_raw[off + 3],
                        ]);
                        max_err = max_err.max((got - acc).abs());
                    }
                }
                assert!(
                    max_err <= 1e-4,
                    "backend={:?} seq_len={seq_len} t={t} ViT MHA max_abs_err {max_err} > 1e-4",
                    cortex.backend_kind()
                );
            }

            cortex.free_device_buffer(buf_q).unwrap();
            cortex.free_device_buffer(buf_k).unwrap();
            cortex.free_device_buffer(buf_v).unwrap();
            cortex.free_device_buffer(buf_out).unwrap();
            cortex.free_device_buffer(buf_scores).unwrap();
        }
    }

    #[test]
    fn test_p0_1_builtin_hot_kernel_contract_overflow_rejection() {
        let cfg = CortexPipelineConfig::default_for_layers(4).unwrap();
        let ptr = KernelArg::DeviceBuffer {
            buffer_id: DeviceBufferId(1),
            byte_offset: 0,
        };
        let ptr_near_end = KernelArg::DeviceBuffer {
            buffer_id: DeviceBufferId(1),
            byte_offset: usize::MAX & !3,
        };
        let spec_1d = KernelLaunchSpec::single_layer_1d("mod", 16, 256, 0);

        // 1. HC4_REPLICATE_F32: u32 element index `m_width * hc_count * h_dim` overflow (`4 * 4 * u32::MAX`)
        // MUST fail closed with InvalidKernelLaunchConfig even when buffer capacity is huge.
        assert_eq!(
            validate_builtin_hot_kernel_contract(
                HC4_REPLICATE_F32_ENTRY_SYMBOL,
                &spec_1d,
                &[
                    ptr,
                    ptr,
                    KernelArg::U32(4),
                    KernelArg::U32(4),
                    KernelArg::U32(u32::MAX),
                ],
                &cfg,
                |_| Ok(usize::MAX),
            ),
            Err(CortexError::InvalidKernelLaunchConfig)
        );

        // 2. HC4_SCALE_SILU_F32: u32::MAX len + near-end offset or bounded capacity MUST NOT panic or wrap.
        assert!(validate_builtin_hot_kernel_contract(
            HC4_SCALE_SILU_F32_ENTRY_SYMBOL,
            &spec_1d,
            &[ptr, KernelArg::U32(u32::MAX), KernelArg::F32(1.0)],
            &cfg,
            |_| Ok(1024),
        )
        .is_err());
        assert!(validate_builtin_hot_kernel_contract(
            HC4_SCALE_SILU_F32_ENTRY_SYMBOL,
            &spec_1d,
            &[ptr_near_end, KernelArg::U32(u32::MAX), KernelArg::F32(1.0)],
            &cfg,
            |_| Ok(usize::MAX),
        )
        .is_err());

        // 3. HC4_GATE_REDUCE_F32: u32 element index `m_width * hc_count * h_dim` overflow MUST fail closed.
        assert_eq!(
            validate_builtin_hot_kernel_contract(
                HC4_GATE_REDUCE_F32_ENTRY_SYMBOL,
                &spec_1d,
                &[
                    ptr,
                    ptr,
                    ptr,
                    KernelArg::U32(4),
                    KernelArg::U32(4),
                    KernelArg::U32(u32::MAX),
                ],
                &cfg,
                |_| Ok(usize::MAX),
            ),
            Err(CortexError::InvalidKernelLaunchConfig)
        );

        // 4. HC4_POST_INJECT_BATCH_F32: u32 element index `m_width * hc_count * h_dim` overflow MUST fail closed.
        assert_eq!(
            validate_builtin_hot_kernel_contract(
                HC4_POST_INJECT_BATCH_F32_ENTRY_SYMBOL,
                &spec_1d,
                &[
                    ptr,
                    ptr,
                    ptr,
                    KernelArg::U32(4),
                    KernelArg::U32(4),
                    KernelArg::U32(u32::MAX),
                ],
                &cfg,
                |_| Ok(usize::MAX),
            ),
            Err(CortexError::InvalidKernelLaunchConfig)
        );

        // 5. PLE_GATE_VFLAT_F32: u32::MAX h_dim MUST NOT wrap or panic.
        assert!(validate_builtin_hot_kernel_contract(
            PLE_GATE_VFLAT_F32_ENTRY_SYMBOL,
            &spec_1d,
            &[
                ptr,
                ptr,
                ptr,
                ptr,
                KernelArg::U32(4),
                KernelArg::U32(4),
                KernelArg::U32(u32::MAX),
            ],
            &cfg,
            |_| Ok(4096),
        )
        .is_err());
        assert!(validate_builtin_hot_kernel_contract(
            PLE_GATE_VFLAT_F32_ENTRY_SYMBOL,
            &spec_1d,
            &[
                ptr_near_end,
                ptr,
                ptr,
                ptr,
                KernelArg::U32(4),
                KernelArg::U32(4),
                KernelArg::U32(u32::MAX),
            ],
            &cfg,
            |_| Ok(usize::MAX),
        )
        .is_err());

        // 6. PLE_DILATED_CONV_ADD_F32: `9 * ch * 4` with ch = u32::MAX MUST NOT wrap or panic.
        assert!(validate_builtin_hot_kernel_contract(
            PLE_DILATED_CONV_ADD_F32_ENTRY_SYMBOL,
            &spec_1d,
            &[ptr, ptr, ptr, ptr, ptr, KernelArg::U32(u32::MAX)],
            &cfg,
            |_| Ok(4096),
        )
        .is_err());
        assert!(validate_builtin_hot_kernel_contract(
            PLE_DILATED_CONV_ADD_F32_ENTRY_SYMBOL,
            &spec_1d,
            &[ptr, ptr, ptr, ptr, ptr_near_end, KernelArg::U32(u32::MAX)],
            &cfg,
            |_| Ok(usize::MAX),
        )
        .is_err());

        // 7. ZERO_F32: `len * 4` with len = u32::MAX MUST NOT wrap or panic.
        assert!(validate_builtin_hot_kernel_contract(
            ZERO_F32_ENTRY_SYMBOL,
            &spec_1d,
            &[ptr, KernelArg::U32(u32::MAX)],
            &cfg,
            |_| Ok(1024),
        )
        .is_err());
        assert!(validate_builtin_hot_kernel_contract(
            ZERO_F32_ENTRY_SYMBOL,
            &spec_1d,
            &[ptr_near_end, KernelArg::U32(u32::MAX)],
            &cfg,
            |_| Ok(usize::MAX),
        )
        .is_err());
    }
}
