// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Orthogonal `HotCortexPort` boundary, runtime `GpuDeviceCaps` discovery contract, manifest-driven
//! `CortexPipelineConfig`, 2-Stage `P8 / DPMS-Off DeepSleep` power transition contract, mandatory
//! 1-block PTX `P0` wake kick, zero-alloc typed `KernelArg` PTX/CUBIN launch ABI, built-in dynamic
//! `saebyeok_dp4a_gemv_f32` PTX kernel, `CacheBlend` + `DeltaNet` stitching types, `cuFuncGetAttribute`
//! zero-spill JIT gate, and `Post-Attn` zero-drift placement guard.
//!
//! 100% safe Rust (`0` `unsafe`).

use core::fmt;
use std::borrow::Cow;

use saebyeok_contract::{
    compute_sol_pct, DeltaNetFooterSummary, GpuDeviceCaps, GpuPowerState, PtxKernelJitAttr,
    SolPctReport, SuperSlabHeader, MAX_HOT_PTX_KERNEL_REGS, MAX_LAYERS, MAX_LAYER_ACTIVATION_BYTES,
    Q4_SUPERBLOCK_WEIGHTS, SUBSLICE_ALIGN_BYTES,
};

use crate::composable_kernels::{
    DENSE_FFN_GATE_UP_ACT_F32_ENTRY_SYMBOL, DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_ENTRY_SYMBOL,
    GEGLU_F32_ENTRY_SYMBOL, GEMM_F32_M4_ENTRY_SYMBOL, HC4_FLAG_USE_COMBINE,
    HC4_GATE_REDUCE_F32_ENTRY_SYMBOL, HC4_GROUPED_RMSNORM_F32_ENTRY_SYMBOL,
    HC4_POST_INJECT_BATCH_F32_ENTRY_SYMBOL, HC4_POST_INJECT_F32_ENTRY_SYMBOL,
    HC4_PRE_MIX_F32_ENTRY_SYMBOL, HC4_REPLICATE_F32_ENTRY_SYMBOL, HC4_SCALE_SILU_F32_ENTRY_SYMBOL,
    MAX_HC4_COUNT, MTP_COMBINE_HIDDEN_EMBED_F32_ENTRY_SYMBOL,
    PLE_DILATED_CONV_ADD_F32_ENTRY_SYMBOL, PLE_GATE_VFLAT_F32_ENTRY_SYMBOL,
    QSA_INDEXER_TOPK_F32_ENTRY_SYMBOL, ZERO_F32_ENTRY_SYMBOL,
};
use crate::hot_kernels::fused_epilogue::{
    FUSED_RESIDUAL_RMSNORM_Q8_1_F32_ENTRY_SYMBOL, FUSED_SWIGLU_Q8_1_F32_ENTRY_SYMBOL,
};
use crate::hot_kernels::gpu_sampler::GPU_SAMPLE_TOKEN_F32_ENTRY_SYMBOL;
use crate::hot_kernels::rht_kv::{
    is_supported_rht_head_dim, GQA_ATTN_STEP_RHT_I8_KV_F32_ENTRY_SYMBOL,
    RHT_KV_WRITE_PLANAR_I8_F32_ENTRY_SYMBOL, RHT_TRANSFORM_F32_ENTRY_SYMBOL,
};
use crate::hot_kernels::{
    BATCH_QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL, BUILTIN_DP4A_GEMV_DSCALE_MODULE_ID,
    BUILTIN_VQ165_GEMV_DSCALE_MODULE_ID, COPY_F32_ENTRY_SYMBOL, DELTANET_CHUNK_M4_F32_ENTRY_SYMBOL,
    DELTANET_CONV1D_SILU_F32_ENTRY_SYMBOL, DELTANET_RMSNORM_GATED_BATCH_F32_ENTRY_SYMBOL,
    DELTANET_STEP_F32_ENTRY_SYMBOL, DELTANET_STEP_SIGMOID_F32_ENTRY_SYMBOL,
    DP4A_GEMM_M4_DSCALE_ENTRY_SYMBOL, DP4A_GEMV_DSCALE_ENTRY_SYMBOL,
    DP4A_SHORTLIST_GEMM_M4_DSCALE_ENTRY_SYMBOL, F32_TO_F16_PACK_ENTRY_SYMBOL,
    GEMV_F32_ENTRY_SYMBOL, GQA_ATTN_STEP_F16_KV_F32_ENTRY_SYMBOL, GQA_ATTN_STEP_F32_ENTRY_SYMBOL,
    I8_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL, I8_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL,
    IQ4_XS_GEMV_Q24_40_F32_ENTRY_SYMBOL, LM_HEAD_LORA_A_BATCH_F32_ENTRY_SYMBOL,
    LM_HEAD_LORA_B_ADD_BATCH_F32_ENTRY_SYMBOL, LOGITS_ARGMAX_STATS_F32_ENTRY_SYMBOL,
    MOE_ROUTER_TOPK_F32_ENTRY_SYMBOL, Q24_40_COMMIT_HIDDEN_F32_ENTRY_SYMBOL,
    Q4_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL, Q4_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL,
    Q4_K_GEMV_Q24_40_F32_ENTRY_SYMBOL, Q4_SHORTLIST_GEMM_Q24_40_F32_ENTRY_SYMBOL,
    Q8_1_BLOCK_BYTES, QUANTIZE_Q8_1_F32_ENTRY_SYMBOL, QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL,
    RESIDUAL_SCALE_ADD_F32_ENTRY_SYMBOL, RESIDUAL_SIGMOID_SCALE_ADD_F32_ENTRY_SYMBOL,
    RMSNORM_F32_ENTRY_SYMBOL, RMSNORM_ZERO_CENTERED_F32_ENTRY_SYMBOL, ROPE_INPLACE_F32_ENTRY_SYMBOL,
    SWIGLU_F32_ENTRY_SYMBOL, VQ165_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL,
    VQ165_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL, VQ165_GEMV_DSCALE_ENTRY_SYMBOL,
};
use crate::vision_kernels::{LAYERNORM_F32_ENTRY_SYMBOL, VIT_MHA_STEP_F32_ENTRY_SYMBOL};
use crate::vision_ptx::{
    VIS_BIAS_ADD_2D_F32_ENTRY_SYMBOL, VIS_DP4A_GEMM_BATCHED_DSCALE_F32_ENTRY_SYMBOL,
    VIS_F32_GEMM_BATCHED_F32_ENTRY_SYMBOL, VIS_GELU_ERF_F32_ENTRY_SYMBOL,
    VIS_GELU_TANH_F32_ENTRY_SYMBOL, VIS_MHA_BATCHED_F32_ENTRY_SYMBOL,
    VIS_QKV_SPLIT_ROPE_2D_F32_ENTRY_SYMBOL,
};

/// Default layer count when no manifest is supplied (`40`).
pub const DEFAULT_PIPELINE_LAYERS: usize = 40;
/// Hard ceiling on pipelined layers (`128`, matching `saebyeok_contract::MAX_LAYERS`).
pub const MAX_PIPELINE_LAYERS: usize = MAX_LAYERS as usize;
/// Default per-layer hidden activation transfer size (`4096 * 2 B = 8,192 B`) when unspecified.
pub const LAYER_ACTIVATION_DMA_BYTES: usize = 8192;
/// Minimum per-layer activation transfer size (`64 B` cacheline alignment).
pub const MIN_LAYER_ACTIVATION_DMA_BYTES: usize = SUBSLICE_ALIGN_BYTES as usize;
/// Maximum per-layer activation transfer size (`256 KiB`, matching `MAX_LAYER_ACTIVATION_BYTES`).
pub const MAX_LAYER_ACTIVATION_DMA_BYTES: usize = MAX_LAYER_ACTIVATION_BYTES as usize;
/// Maximum inline kernel arguments per launch (`0 B` heap allocation).
pub const MAX_KERNEL_ARGS: usize = 16;
/// Number of asynchronous pinned HtoD staging ring slots (`32 × 16,384 B = 512 KiB`, `4x` fewer DMA descriptors).
pub const ASYNC_STAGING_RING_SLOTS: usize = 32;
/// Byte capacity of each asynchronous pinned HtoD staging ring slot (`16,384 B` = `16 KiB`).
pub const ASYNC_STAGING_SLOT_BYTES: usize = 16_384;
/// Maximum speculative verification batch width (`M in 1..=4`).
pub const MAX_BATCH_M: usize = 4;
/// Maximum top-k experts supported by GPU router Top-K kernel (`k <= 16`).
pub const MAX_ROUTER_TOP_K: usize = 16;
/// Compact GPU router Top-K output record size per token (`144 B` = `16*u32 + 16*f32 + 4*u32`).
pub const ROUTER_TOPK_RECORD_BYTES: usize = 144;
/// Default fraction of discovered GPU VRAM reserved for hot-cortex weights (`0.90`).
pub const DEFAULT_HOT_VRAM_BUDGET_FRACTION: f64 = 0.90;
/// `NVreg_DynamicPowerManagementVideoMemoryThreshold` (`200 MiB`): VRAM must drop below this
/// ceiling during `DPMS-Off DeepSleep` so RTD3 (`D3hot`/`D3cold`) or Host `S3` can engage.
pub const DEEPSLEEP_VRAM_THRESHOLD_BYTES: u64 = 200 * 1024 * 1024;
/// Calibration reference footprint measured on RTX 4070 SUPER 12 GiB (`10.8 GiB`).
pub const HOT_VRAM_RESIDENT_BYTES_4070S: u64 = 11_596_411_699;
/// Calibration reference footprint alias for 12 GiB GPU workstation (`10.8 GiB`).
pub const HOT_VRAM_RESIDENT_BYTES_REF_12GB: u64 = HOT_VRAM_RESIDENT_BYTES_4070S;

/// Minimal null-terminated PTX 7.0 (`sm_80+`, Ampere/Ada compatible) 1-thread/1-block SM wake kernel.
///
/// Launching `saebyeok_p0_wake_kick` on an SM before bulk DeepSleep HtoD restoration forces
/// `nvidia.ko` out of copy-only `P2 Gen2 x16` (`7.51 GB/s`, `1.70 s` stall) into `P0 Gen4 x16` (`~25 GB/s`).
pub const P0_WAKE_DUMMY_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_p0_wake_kick()\n\
{\n\
    .reg .pred %p1;\n\
    .reg .u64 %rd<4>;\n\
    mov.u64 %rd1, %clock64;\n\
L_p0_spin:\n\
    mov.u64 %rd2, %clock64;\n\
    sub.u64 %rd3, %rd2, %rd1;\n\
    setp.lt.u64 %p1, %rd3, 500000;\n\
    @%p1 bra L_p0_spin;\n\
    ret;\n\
}\n\0";

/// Entry symbol inside [`P0_WAKE_DUMMY_PTX`].
pub const P0_WAKE_ENTRY_SYMBOL: &str = "saebyeok_p0_wake_kick";

/// Built-in null-terminated PTX 7.0 (`sm_80+`, Ampere/Ada `dp4a.s32.s32` + warp butterfly reduction)
/// dynamic-dimension quantized GEMV kernel (`0` hardcoded matrix dimensions or block sizes).
///
/// Computes `out_f32[r] = act_scale * row_scales[r] * sum_{c=0..cols-1} i32(W[r, c]) * i32(x[c])`
/// with 1 warp (`32` lanes, `128` INT8 elements per loop step via `dp4a.s32.s32`) per output row.
pub const DP4A_GEMV_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_dp4a_gemv_f32(\n\
    .param .u64 param_weights,\n\
    .param .u64 param_row_scales,\n\
    .param .u64 param_act_in,\n\
    .param .u64 param_out_f32,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols,\n\
    .param .f32 param_act_scale\n\
)\n\
{\n\
    .reg .pred %p<5>;\n\
    .reg .b32 %r<18>;\n\
    .reg .b64 %rd<16>;\n\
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
    ld.param.f32 %f1, [param_act_scale];\n\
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
\n\
    mul.wide.u32 %rd9, %r9, %r2;\n\
    add.u64 %rd10, %rd5, %rd9;\n\
\n\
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

/// Built-in module identifier for [`DP4A_GEMV_PTX`].
pub const BUILTIN_DP4A_GEMV_MODULE_ID: &str = "__builtin_dp4a_gemv";
/// Entry symbol inside [`DP4A_GEMV_PTX`].
pub const DP4A_GEMV_ENTRY_SYMBOL: &str = "saebyeok_dp4a_gemv_f32";

/// Active hot-cortex execution backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CortexBackendKind {
    /// Runtime `dlopen("libcuda.so.1")` Driver API + Pinned-DMA + `.ptx`/`.cubin` TensorCore adapter.
    CudaDriver,
    /// Deterministic `100%` safe Rust digital-twin adapter (Windows, CI, `--mode sim`, or driverless host).
    SimFallback,
}

/// Dynamic manifest-driven pipeline geometry and VRAM budget policy (`0` hardcoded model sizes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CortexPipelineConfig {
    pub num_layers: usize,
    pub layer_activation_bytes: usize,
    pub vram_budget_fraction: f64,
    pub explicit_vram_budget_bytes: Option<u64>,
}

impl CortexPipelineConfig {
    /// Validate and construct a dynamic pipeline configuration.
    pub fn new(num_layers: usize, layer_activation_bytes: usize) -> Result<Self, CortexError> {
        if num_layers == 0 || num_layers > MAX_PIPELINE_LAYERS {
            return Err(CortexError::InvalidLayerCount {
                layers: num_layers,
                max: MAX_PIPELINE_LAYERS,
            });
        }
        if layer_activation_bytes < MIN_LAYER_ACTIVATION_DMA_BYTES
            || layer_activation_bytes > MAX_LAYER_ACTIVATION_DMA_BYTES
            || layer_activation_bytes % MIN_LAYER_ACTIVATION_DMA_BYTES != 0
        {
            return Err(CortexError::InvalidActivationGeometry {
                bytes: layer_activation_bytes,
                align: MIN_LAYER_ACTIVATION_DMA_BYTES,
                max: MAX_LAYER_ACTIVATION_DMA_BYTES,
            });
        }
        Ok(Self {
            num_layers,
            layer_activation_bytes,
            vram_budget_fraction: DEFAULT_HOT_VRAM_BUDGET_FRACTION,
            explicit_vram_budget_bytes: None,
        })
    }

    /// Derive pipeline geometry directly from a `DHSLAB02` [`SuperSlabHeader`] manifest (`0` hardcoding).
    pub fn from_superslab_header(header: &SuperSlabHeader) -> Result<Self, CortexError> {
        Self::new(header.layer_count as usize, header.layer_activation_bytes())
    }

    /// Construct default `8,192 B`/layer pipeline configuration for `num_layers`.
    pub fn default_for_layers(num_layers: usize) -> Result<Self, CortexError> {
        Self::new(num_layers, LAYER_ACTIVATION_DMA_BYTES)
    }

    #[must_use]
    pub const fn with_vram_budget_fraction(mut self, fraction: f64) -> Self {
        self.vram_budget_fraction = fraction;
        self
    }

    #[must_use]
    pub const fn with_explicit_vram_budget(mut self, bytes: u64) -> Self {
        self.explicit_vram_budget_bytes = Some(bytes);
        self
    }

    #[must_use]
    pub const fn total_pipeline_dma_bytes(&self) -> usize {
        self.num_layers * self.layer_activation_bytes
    }

    /// Resolve target resident VRAM bytes against runtime-discovered [`GpuDeviceCaps`].
    #[must_use]
    pub fn resolve_resident_vram_bytes(&self, caps: &GpuDeviceCaps) -> u64 {
        if let Some(explicit) = self.explicit_vram_budget_bytes {
            if caps.total_vram_bytes > 0 {
                return explicit.min(caps.total_vram_bytes);
            }
            return explicit;
        }
        let dynamic = caps.compute_hot_vram_budget_bytes(
            self.vram_budget_fraction,
            DEEPSLEEP_VRAM_THRESHOLD_BYTES,
        );
        if dynamic > 0 {
            dynamic
        } else {
            HOT_VRAM_RESIDENT_BYTES_REF_12GB
        }
    }
}

/// Opaque bounds-checked GPU device buffer handle allocated via [`HotCortexPort::alloc_device_buffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceBufferId(pub u32);

/// Closed type-safe kernel argument (`0` forged raw pointers, `0 B` heap allocation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KernelArg {
    /// Device pointer to pre-allocated layer input activation slot (`d_act_in + layer_idx * act_bytes`).
    LayerActIn { layer_idx: usize },
    /// Device pointer to pre-allocated layer output activation slot (`d_act_out + layer_idx * act_bytes`).
    LayerActOut { layer_idx: usize },
    /// Device pointer into a registered [`DeviceBufferId`] at `4 B`-aligned `byte_offset`.
    DeviceBuffer {
        buffer_id: DeviceBufferId,
        byte_offset: usize,
    },
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
}

impl KernelArg {
    /// ABI slot width in bytes on `.address_size 64` CUDA targets (`4` or `8`).
    #[must_use]
    pub const fn byte_width(&self) -> u8 {
        match self {
            Self::LayerActIn { .. }
            | Self::LayerActOut { .. }
            | Self::DeviceBuffer { .. }
            | Self::U64(_) => 8,
            Self::U32(_) | Self::I32(_) | Self::F32(_) => 4,
        }
    }
}

/// Parsed `.param` signature of a PTX `.entry` function for fail-closed launch arity/width verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PtxParamSignature {
    pub arity: usize,
    pub widths: [u8; MAX_KERNEL_ARGS],
}

/// Strip `// ...` line comments and `/* ... */` block comments from PTX text so commented-out
/// `.entry` headers cannot spoof parameter signature parsing.
fn strip_ptx_comments(ptx_text: &str) -> String {
    let bytes = ptx_text.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push(' ');
            continue;
        }
        let ch = ptx_text[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

impl PtxParamSignature {
    /// Parse `.entry <entry_symbol>(...)` parameter count and byte widths from UTF-8 PTX text.
    ///
    /// Returns `Ok(None)` if a parameter uses aggregate byte arrays whose scalar width cannot be
    /// inferred statically, or `Err` if parameter count exceeds [`MAX_KERNEL_ARGS`].
    pub fn parse_from_ptx(
        module_id: &str,
        ptx_text: &str,
        entry_symbol: &str,
    ) -> Result<Option<Self>, CortexError> {
        let cleaned = strip_ptx_comments(ptx_text);
        let mut search_rest = cleaned.as_str();
        while let Some(entry_pos) = search_rest.find(".entry") {
            let after_kw = &search_rest[entry_pos + ".entry".len()..];
            let trimmed = after_kw.trim_start();
            if let Some(after_sym) = trimmed.strip_prefix(entry_symbol) {
                let first_ch = after_sym.chars().next().unwrap_or(' ');
                if first_ch.is_whitespace() || first_ch == '(' || first_ch == '{' {
                    let after_sym_trim = after_sym.trim_start();
                    if !after_sym_trim.starts_with('(') {
                        return Ok(Some(Self {
                            arity: 0,
                            widths: [0u8; MAX_KERNEL_ARGS],
                        }));
                    }
                    let Some(close_paren) = after_sym_trim.find(')') else {
                        return Err(CortexError::ModuleImageInvalid {
                            module_id: module_id.to_string(),
                            reason: "unclosed '(' in PTX .entry parameter list",
                        });
                    };
                    let inner = after_sym_trim[1..close_paren].trim();
                    if inner.is_empty() {
                        return Ok(Some(Self {
                            arity: 0,
                            widths: [0u8; MAX_KERNEL_ARGS],
                        }));
                    }
                    let mut widths = [0u8; MAX_KERNEL_ARGS];
                    let mut count = 0usize;
                    for raw_param in inner.split(',') {
                        if count >= MAX_KERNEL_ARGS {
                            return Err(CortexError::TooManyKernelArgs {
                                got: count + 1,
                                max: MAX_KERNEL_ARGS,
                            });
                        }
                        let decl = raw_param.trim();
                        if decl.contains('[') {
                            return Ok(None);
                        }
                        let w = if decl.contains(".u64")
                            || decl.contains(".b64")
                            || decl.contains(".s64")
                            || decl.contains(".f64")
                        {
                            8u8
                        } else if decl.contains(".u32")
                            || decl.contains(".b32")
                            || decl.contains(".s32")
                            || decl.contains(".f32")
                        {
                            4u8
                        } else {
                            return Ok(None);
                        };
                        widths[count] = w;
                        count += 1;
                    }
                    return Ok(Some(Self {
                        arity: count,
                        widths,
                    }));
                }
            }
            search_rest = after_kw;
        }
        Ok(None)
    }

    /// Validate `args` against this parsed PTX `.entry` parameter signature.
    pub fn validate_args(&self, module_id: &str, args: &[KernelArg]) -> Result<(), CortexError> {
        if args.len() != self.arity {
            return Err(CortexError::KernelArgCountMismatch {
                module_id: module_id.to_string(),
                expected: self.arity,
                got: args.len(),
            });
        }
        for (idx, arg) in args.iter().enumerate() {
            let got_w = arg.byte_width();
            let exp_w = self.widths[idx];
            if got_w != exp_w {
                return Err(CortexError::KernelArgWidthMismatch {
                    module_id: module_id.to_string(),
                    arg_idx: idx,
                    expected_bytes: exp_w,
                    got_bytes: got_w,
                });
            }
        }
        Ok(())
    }
}

fn check_typed_ptr_arg<F>(
    arg: KernelArg,
    min_bytes: usize,
    writable: bool,
    config: &CortexPipelineConfig,
    query_buffer_capacity: &mut F,
) -> Result<(), CortexError>
where
    F: FnMut(DeviceBufferId) -> Result<usize, CortexError>,
{
    match arg {
        KernelArg::LayerActIn { layer_idx } => {
            if writable {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            if layer_idx >= config.num_layers {
                return Err(CortexError::LayerOutOfRange {
                    layer_idx,
                    num_layers: config.num_layers,
                });
            }
            if min_bytes > config.layer_activation_bytes {
                return Err(CortexError::OutputBufferTooSmall {
                    got: config.layer_activation_bytes,
                    min: min_bytes,
                });
            }
            Ok(())
        }
        KernelArg::LayerActOut { layer_idx } => {
            if layer_idx >= config.num_layers {
                return Err(CortexError::LayerOutOfRange {
                    layer_idx,
                    num_layers: config.num_layers,
                });
            }
            if min_bytes > config.layer_activation_bytes {
                return Err(CortexError::OutputBufferTooSmall {
                    got: config.layer_activation_bytes,
                    min: min_bytes,
                });
            }
            Ok(())
        }
        KernelArg::DeviceBuffer {
            buffer_id,
            byte_offset,
        } => {
            let cap = query_buffer_capacity(buffer_id)?;
            let end = byte_offset
                .checked_add(min_bytes)
                .ok_or(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: min_bytes,
                    capacity: cap,
                })?;
            if byte_offset % 4 != 0 || byte_offset >= cap || end > cap {
                return Err(CortexError::DeviceBufferOutOfBounds {
                    buffer_id,
                    offset: byte_offset,
                    len: min_bytes,
                    capacity: cap,
                });
            }
            Ok(())
        }
        _ => Err(CortexError::InvalidKernelLaunchConfig),
    }
}

#[inline]
fn check_strict_1d_launch_geometry(spec: &KernelLaunchSpec) -> Result<(), CortexError> {
    if spec.grid_dim[0] == 0
        || spec.grid_dim[1] != 1
        || spec.grid_dim[2] != 1
        || spec.block_dim[0] == 0
        || spec.block_dim[1] != 1
        || spec.block_dim[2] != 1
        || spec.grid_dim[0].checked_mul(spec.block_dim[0]).is_none()
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    Ok(())
}

#[inline]
fn check_strict_2d_launch_geometry(spec: &KernelLaunchSpec) -> Result<(), CortexError> {
    if spec.grid_dim[0] == 0
        || spec.grid_dim[1] == 0
        || spec.grid_dim[2] != 1
        || spec.block_dim[0] == 0
        || spec.block_dim[1] != 1
        || spec.block_dim[2] != 1
        || spec.grid_dim[0].checked_mul(spec.block_dim[0]).is_none()
        || spec.grid_dim[0].checked_mul(spec.grid_dim[1]).is_none()
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    Ok(())
}

/// Validate all buffer bounds, pointer types (`0` forged `KernelArg::U64` pointers, `0` writes to
/// `LayerActIn`), and matrix dimensions for built-in [`DP4A_GEMV_ENTRY_SYMBOL`] identically across
/// `SimHotCortex` and `CudaDriverCortex`.
pub fn validate_dp4a_gemv_contract<F>(
    spec: &KernelLaunchSpec,
    args: &[KernelArg],
    config: &CortexPipelineConfig,
    mut query_buffer_capacity: F,
) -> Result<(usize, usize, f32), CortexError>
where
    F: FnMut(DeviceBufferId) -> Result<usize, CortexError>,
{
    if args.len() != 7 {
        return Err(CortexError::KernelArgCountMismatch {
            module_id: spec.module_id.to_string(),
            expected: 7,
            got: args.len(),
        });
    }
    check_strict_1d_launch_geometry(spec)?;
    if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let rows = match args[4] {
        KernelArg::U32(v) if v > 0 => v as usize,
        _ => return Err(CortexError::InvalidKernelLaunchConfig),
    };
    let cols = match args[5] {
        KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
        _ => return Err(CortexError::InvalidKernelLaunchConfig),
    };
    let act_scale = match args[6] {
        KernelArg::F32(v) => v,
        _ => return Err(CortexError::InvalidKernelLaunchConfig),
    };

    let w_bytes = rows
        .checked_mul(cols)
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let s_bytes = rows
        .checked_mul(4)
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let out_bytes = s_bytes;

    check_typed_ptr_arg(args[0], w_bytes, false, config, &mut query_buffer_capacity)?;
    check_typed_ptr_arg(args[1], s_bytes, false, config, &mut query_buffer_capacity)?;
    check_typed_ptr_arg(args[2], cols, false, config, &mut query_buffer_capacity)?;
    check_typed_ptr_arg(args[3], out_bytes, true, config, &mut query_buffer_capacity)?;

    Ok((rows, cols, act_scale))
}

/// Validate exact buffer byte spans, typed device pointers (`0` forged `KernelArg::U64` pointers,
/// `0` writes into `LayerActIn`), and grid/block geometry invariants for all built-in hot & vision
/// kernels identically on both `CudaDriverCortex` and `SimHotCortex`.
///
/// Returns `Ok(true)` if `entry_symbol` matched and passed validation, or `Ok(false)` for non-builtin symbols.
pub fn validate_builtin_hot_kernel_contract<F>(
    entry_symbol: &str,
    spec: &KernelLaunchSpec,
    args: &[KernelArg],
    config: &CortexPipelineConfig,
    mut query_buffer_capacity: F,
) -> Result<bool, CortexError>
where
    F: FnMut(DeviceBufferId) -> Result<usize, CortexError>,
{
    let check_arity = |expected: usize| -> Result<(), CortexError> {
        if args.len() != expected {
            return Err(CortexError::KernelArgCountMismatch {
                module_id: spec.module_id.to_string(),
                expected,
                got: args.len(),
            });
        }
        Ok(())
    };

    match entry_symbol {
        RMSNORM_F32_ENTRY_SYMBOL | RMSNORM_ZERO_CENTERED_F32_ENTRY_SYMBOL => {
            check_arity(6)?;
            check_strict_1d_launch_geometry(spec)?;
            let num_heads = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let head_dim = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if spec.block_dim != [32, 1, 1] || (spec.grid_dim[0] as usize) < num_heads {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            if !matches!(args[5], KernelArg::F32(_)) {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let vec_bytes = num_heads
                .checked_mul(head_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let w_bytes = head_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], vec_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], vec_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        ROPE_INPLACE_F32_ENTRY_SYMBOL => {
            check_arity(6)?;
            check_strict_1d_launch_geometry(spec)?;
            let num_heads = match args[3] {
                KernelArg::U32(v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let head_dim = match args[4] {
                KernelArg::U32(v) if v >= 2 && v % 2 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let rotary_dim = match args[5] {
                KernelArg::U32(v) if v >= 2 && (v as usize) <= head_dim && v % 2 == 0 => {
                    v as usize
                }
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let half = rotary_dim / 2;
            let vec_bytes = num_heads
                .checked_mul(head_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let tbl_bytes = half
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], vec_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], tbl_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], tbl_bytes, false, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        DELTANET_CONV1D_SILU_F32_ENTRY_SYMBOL => {
            check_arity(6)?;
            check_strict_1d_launch_geometry(spec)?;
            let conv_dim = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let kernel_dim = match args[5] {
                KernelArg::U32(v) if (1..=16).contains(&v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let vec_bytes = conv_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let w_bytes = conv_dim
                .checked_mul(kernel_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let state_bytes = kernel_dim
                .saturating_sub(1)
                .checked_mul(conv_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?
                .max(4);
            check_typed_ptr_arg(args[0], vec_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], state_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], vec_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        DELTANET_STEP_F32_ENTRY_SYMBOL | DELTANET_STEP_SIGMOID_F32_ENTRY_SYMBOL => {
            check_arity(13)?;
            check_strict_1d_launch_geometry(spec)?;
            let num_k_heads = match args[9] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_v_heads = match args[10] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let head_dim = match args[11] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if !matches!(args[12], KernelArg::F32(_)) {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            if !(spec.block_dim == [32, 1, 1]
                || (spec.block_dim == [128, 1, 1] && head_dim == 128))
                || (spec.grid_dim[0] as usize) < num_v_heads
                || num_v_heads % num_k_heads != 0
            {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let k_dim = num_k_heads
                .checked_mul(head_dim)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let v_dim = num_v_heads
                .checked_mul(head_dim)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let qkv_bytes = k_dim
                .checked_mul(2)
                .and_then(|n| n.checked_add(v_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let v_bytes = v_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let vh_bytes = num_v_heads
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let gnorm_bytes = head_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let state_bytes = num_v_heads
                .checked_mul(head_dim)
                .and_then(|n| n.checked_mul(head_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], qkv_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], v_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], vh_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], vh_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], vh_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[5], vh_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[6], gnorm_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[7], state_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[8], v_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        GQA_ATTN_STEP_F32_ENTRY_SYMBOL => {
            check_arity(11)?;
            check_strict_1d_launch_geometry(spec)?;
            let seq_len = match args[6] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_heads = match args[7] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_kv_heads = match args[8] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let head_dim = match args[9] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let kv_stride = match args[10] {
                KernelArg::U32(v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let kv_row_elems = num_kv_heads
                .checked_mul(head_dim)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            if !(spec.block_dim == [32, 1, 1]
                || (spec.block_dim == [256, 1, 1] && head_dim == 256))
                || (spec.grid_dim[0] as usize) < num_heads
                || num_heads % num_kv_heads != 0
                || kv_stride < kv_row_elems
            {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let q_bytes = num_heads
                .checked_mul(head_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let kv_bytes = seq_len
                .checked_mul(kv_stride)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let scores_bytes = num_heads
                .checked_mul(seq_len)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], q_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], q_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], kv_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], kv_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], q_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[5], scores_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        SWIGLU_F32_ENTRY_SYMBOL => {
            check_arity(4)?;
            check_strict_1d_launch_geometry(spec)?;
            let len = match args[3] {
                KernelArg::U32(v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let bytes = len
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        RESIDUAL_SCALE_ADD_F32_ENTRY_SYMBOL => {
            check_arity(4)?;
            check_strict_1d_launch_geometry(spec)?;
            let len = match args[2] {
                KernelArg::U32(v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if !matches!(args[3], KernelArg::F32(_)) {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let bytes = len
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], bytes, false, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        RESIDUAL_SIGMOID_SCALE_ADD_F32_ENTRY_SYMBOL => {
            check_arity(4)?;
            check_strict_1d_launch_geometry(spec)?;
            let len = match args[3] {
                KernelArg::U32(v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let bytes = len
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], 4, false, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL => {
            check_arity(4)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.grid_dim != [1, 1, 1] || spec.block_dim != [32, 1, 1] {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let len = match args[3] {
                KernelArg::U32(v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let src_bytes = len
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], src_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], len, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], 4, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        DP4A_GEMV_DSCALE_ENTRY_SYMBOL => {
            check_arity(7)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let rows = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let cols = match args[5] {
                KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let w_bytes = rows
                .checked_mul(cols)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let s_bytes = rows
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = s_bytes;
            check_typed_ptr_arg(args[0], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], s_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], cols, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], out_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[6], 4, false, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        VQ165_GEMV_DSCALE_ENTRY_SYMBOL => {
            check_arity(8)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let rows = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let cols = match args[6] {
                KernelArg::U32(v) if v > 0 && v % 256 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let row_bytes = (cols / 256)
                .checked_mul(192)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let w_bytes = rows
                .checked_mul(row_bytes)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let s_bytes = rows
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = s_bytes;
            check_typed_ptr_arg(args[0], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], 64, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], s_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], cols, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], out_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[7], 4, false, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        LOGITS_ARGMAX_STATS_F32_ENTRY_SYMBOL => {
            check_arity(4)?;
            check_strict_1d_launch_geometry(spec)?;
            let batch_m = spec.grid_dim[0] as usize;
            if batch_m == 0 || batch_m > 4 || spec.block_dim != [256, 1, 1] {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let vocab_size = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let logits_bytes = batch_m
                .checked_mul(vocab_size)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = batch_m
                .checked_mul(16)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], logits_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], vocab_size, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        GEMV_F32_ENTRY_SYMBOL => {
            check_arity(5)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let rows = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let cols = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let w_bytes = rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let x_bytes = cols
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = rows
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], x_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        LAYERNORM_F32_ENTRY_SYMBOL => {
            check_arity(7)?;
            check_strict_1d_launch_geometry(spec)?;
            let num_rows = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let dim = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if spec.block_dim != [32, 1, 1]
                || (spec.grid_dim[0] as usize) < num_rows
                || !matches!(args[6], KernelArg::F32(_))
            {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let x_bytes = num_rows
                .checked_mul(dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let wb_bytes = dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], x_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], wb_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], wb_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], x_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        VIT_MHA_STEP_F32_ENTRY_SYMBOL => {
            check_arity(8)?;
            check_strict_1d_launch_geometry(spec)?;
            let seq_len = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_heads = match args[6] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let head_dim = match args[7] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if spec.block_dim != [32, 1, 1] || (spec.grid_dim[0] as usize) < num_heads {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let h_dim = num_heads
                .checked_mul(head_dim)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let q_bytes = h_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let kv_bytes = seq_len
                .checked_mul(h_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let scores_bytes = num_heads
                .checked_mul(seq_len)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], q_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], kv_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], kv_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], q_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], scores_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        VIS_GELU_TANH_F32_ENTRY_SYMBOL | VIS_GELU_ERF_F32_ENTRY_SYMBOL => {
            check_arity(2)?;
            check_strict_1d_launch_geometry(spec)?;
            let len = match args[1] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let bytes = len
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        VIS_BIAS_ADD_2D_F32_ENTRY_SYMBOL => {
            check_arity(4)?;
            check_strict_1d_launch_geometry(spec)?;
            let num_rows = match args[2] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let cols = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let out_bytes = num_rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let bias_bytes = cols
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], out_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], bias_bytes, false, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        VIS_QKV_SPLIT_ROPE_2D_F32_ENTRY_SYMBOL => {
            check_arity(9)?;
            check_strict_1d_launch_geometry(spec)?;
            let seq_len = match args[6] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_heads = match args[7] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let head_dim = match args[8] {
                KernelArg::U32(v) if v >= 2 && v % 2 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let half = head_dim / 2;
            let seq_h_bytes = seq_len
                .checked_mul(num_heads)
                .and_then(|n| n.checked_mul(head_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let qkv_bytes = seq_h_bytes
                .checked_mul(3)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let rope_bytes = seq_len
                .checked_mul(half)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], qkv_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], rope_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], rope_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], seq_h_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], seq_h_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[5], seq_h_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        VIS_MHA_BATCHED_F32_ENTRY_SYMBOL => {
            check_arity(7)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim != [32, 1, 1] {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let seq_len = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_heads = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let head_dim = match args[6] {
                KernelArg::U32(v) if v > 0 && v <= 128 && v % 2 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let total_blocks = seq_len
                .checked_mul(num_heads)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            if (spec.grid_dim[0] as usize) < total_blocks {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let total_bytes = total_blocks
                .checked_mul(head_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], total_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], total_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], total_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], total_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        VIS_DP4A_GEMM_BATCHED_DSCALE_F32_ENTRY_SYMBOL => {
            check_arity(10)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let rows = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let cols = match args[6] {
                KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_rows = match args[7] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let act_stride_bytes = match args[8] {
                KernelArg::U32(v) if (v as usize) >= cols && v % 4 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let out_stride_elems = match args[9] {
                KernelArg::U32(v) if (v as usize) >= rows => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let warps_per_block = (spec.block_dim[0] as usize) / 32;
            let needed_blocks = num_rows
                .div_ceil(8)
                .checked_mul(rows.div_ceil(warps_per_block))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            if (spec.grid_dim[0] as usize) < needed_blocks {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let w_bytes = rows
                .checked_mul(cols)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let s_bytes = rows
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let act_bytes = (num_rows - 1)
                .checked_mul(act_stride_bytes)
                .and_then(|n| n.checked_add(cols))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let scales_bytes = num_rows
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = (num_rows - 1)
                .checked_mul(out_stride_elems)
                .and_then(|n| n.checked_add(rows))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], s_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], act_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], scales_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        VIS_F32_GEMM_BATCHED_F32_ENTRY_SYMBOL => {
            check_arity(8)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let rows = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let cols = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_rows = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let x_stride_elems = match args[6] {
                KernelArg::U32(v) if (v as usize) >= cols => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let out_stride_elems = match args[7] {
                KernelArg::U32(v) if (v as usize) >= rows => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let warps_per_block = (spec.block_dim[0] as usize) / 32;
            let needed_blocks = num_rows
                .div_ceil(8)
                .checked_mul(rows.div_ceil(warps_per_block))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            if (spec.grid_dim[0] as usize) < needed_blocks {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let w_bytes = rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let x_bytes = (num_rows - 1)
                .checked_mul(x_stride_elems)
                .and_then(|n| n.checked_add(cols))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = (num_rows - 1)
                .checked_mul(out_stride_elems)
                .and_then(|n| n.checked_add(rows))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], x_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        MOE_ROUTER_TOPK_F32_ENTRY_SYMBOL => {
            check_arity(5)?;
            check_strict_1d_launch_geometry(spec)?;
            let num_experts = match args[2] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let top_k = match args[3] {
                KernelArg::U32(v)
                    if v > 0 && (v as usize) <= MAX_ROUTER_TOP_K && (v as usize) <= num_experts =>
                {
                    v as usize
                }
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[4] {
                KernelArg::U32(v) if v > 0 && (v as usize) <= MAX_BATCH_M => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if spec.block_dim != [256, 1, 1] || (spec.grid_dim[0] as usize) < m_width {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let _ = top_k;
            let logits_bytes = m_width
                .checked_mul(num_experts)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = m_width
                .checked_mul(ROUTER_TOPK_RECORD_BYTES)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], logits_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        DP4A_GEMM_M4_DSCALE_ENTRY_SYMBOL => {
            check_arity(10)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let rows = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let cols = match args[6] {
                KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[7] {
                KernelArg::U32(v) if v > 0 && (v as usize) <= MAX_BATCH_M => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let act_stride_bytes = match args[8] {
                KernelArg::U32(v) if (v as usize) >= cols && v % 4 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let out_stride_elems = match args[9] {
                KernelArg::U32(v) if (v as usize) >= rows => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let w_bytes = rows
                .checked_mul(cols)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let s_bytes = rows
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let act_bytes = (m_width - 1)
                .checked_mul(act_stride_bytes)
                .and_then(|n| n.checked_add(cols))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let scales_bytes = m_width
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = (m_width - 1)
                .checked_mul(out_stride_elems)
                .and_then(|n| n.checked_add(rows))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], s_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], act_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], scales_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        BATCH_QUANTIZE_ROW_I8_F32_ENTRY_SYMBOL => {
            check_arity(7)?;
            check_strict_1d_launch_geometry(spec)?;
            let len = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_rows = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let src_stride_elems = match args[5] {
                KernelArg::U32(v) if (v as usize) >= len => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let dst_stride_bytes = match args[6] {
                KernelArg::U32(v) if (v as usize) >= len && v % 4 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if spec.block_dim != [256, 1, 1] || (spec.grid_dim[0] as usize) < num_rows {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let src_bytes = (num_rows - 1)
                .checked_mul(src_stride_elems)
                .and_then(|n| n.checked_add(len))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let dst_bytes = (num_rows - 1)
                .checked_mul(dst_stride_bytes)
                .and_then(|n| n.checked_add(len))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let scales_bytes = num_rows
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], src_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], dst_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], scales_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        VQ165_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL => {
            check_arity(6)?;
            check_strict_2d_launch_geometry(spec)?;
            if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let i_dim = match args[2] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let h_dim = match args[3] {
                KernelArg::U32(v) if v > 0 && v % 256 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_pairs = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let out_stride_elems = match args[5] {
                KernelArg::U32(v) if (v as usize) >= i_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let _ = h_dim;
            if (spec.grid_dim[1] as usize) < num_pairs {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let ptr_table_bytes = num_pairs
                .checked_mul(8)
                .and_then(|n| n.checked_mul(8))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = (num_pairs - 1)
                .checked_mul(out_stride_elems)
                .and_then(|n| n.checked_add(i_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(
                args[0],
                ptr_table_bytes,
                false,
                config,
                &mut query_buffer_capacity,
            )?;
            check_typed_ptr_arg(args[1], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        I8_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL => {
            check_arity(6)?;
            check_strict_2d_launch_geometry(spec)?;
            if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let i_dim = match args[2] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let h_dim = match args[3] {
                KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_pairs = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let out_stride_elems = match args[5] {
                KernelArg::U32(v) if (v as usize) >= i_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let _ = h_dim;
            if (spec.grid_dim[1] as usize) < num_pairs {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let ptr_table_bytes = num_pairs
                .checked_mul(6)
                .and_then(|n| n.checked_mul(8))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = (num_pairs - 1)
                .checked_mul(out_stride_elems)
                .and_then(|n| n.checked_add(i_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(
                args[0],
                ptr_table_bytes,
                false,
                config,
                &mut query_buffer_capacity,
            )?;
            check_typed_ptr_arg(args[1], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        VQ165_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL => {
            check_arity(8)?;
            check_strict_2d_launch_geometry(spec)?;
            if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let h_dim = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let i_dim = match args[4] {
                KernelArg::U32(v) if v > 0 && v % 256 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_pairs = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[6] {
                KernelArg::U32(v) if v > 0 && (v as usize) <= MAX_BATCH_M => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let accum_stride_elems = match args[7] {
                KernelArg::U32(v) if (v as usize) >= h_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let _ = i_dim;
            if (spec.grid_dim[1] as usize) < num_pairs {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let ptr_table_bytes = num_pairs
                .checked_mul(5)
                .and_then(|n| n.checked_mul(8))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let meta_bytes = num_pairs
                .checked_mul(8)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let accum_bytes = (m_width - 1)
                .checked_mul(accum_stride_elems)
                .and_then(|n| n.checked_add(h_dim))
                .and_then(|n| n.checked_mul(8))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(
                args[0],
                ptr_table_bytes,
                false,
                config,
                &mut query_buffer_capacity,
            )?;
            check_typed_ptr_arg(args[1], meta_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], accum_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        I8_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL => {
            check_arity(8)?;
            check_strict_2d_launch_geometry(spec)?;
            if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let h_dim = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let i_dim = match args[4] {
                KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_pairs = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[6] {
                KernelArg::U32(v) if v > 0 && (v as usize) <= MAX_BATCH_M => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let accum_stride_elems = match args[7] {
                KernelArg::U32(v) if (v as usize) >= h_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let _ = i_dim;
            if (spec.grid_dim[1] as usize) < num_pairs {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let ptr_table_bytes = num_pairs
                .checked_mul(4)
                .and_then(|n| n.checked_mul(8))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let meta_bytes = num_pairs
                .checked_mul(8)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let accum_bytes = (m_width - 1)
                .checked_mul(accum_stride_elems)
                .and_then(|n| n.checked_add(h_dim))
                .and_then(|n| n.checked_mul(8))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(
                args[0],
                ptr_table_bytes,
                false,
                config,
                &mut query_buffer_capacity,
            )?;
            check_typed_ptr_arg(args[1], meta_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], accum_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        Q24_40_COMMIT_HIDDEN_F32_ENTRY_SYMBOL => {
            check_arity(8)?;
            check_strict_2d_launch_geometry(spec)?;
            let h_dim = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[4] {
                KernelArg::U32(v) if v > 0 && (v as usize) <= MAX_BATCH_M => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let hidden_stride_elems = match args[5] {
                KernelArg::U32(v) if (v as usize) >= h_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let accum_stride_elems = match args[6] {
                KernelArg::U32(v) if (v as usize) >= h_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if !matches!(args[7], KernelArg::U32(_)) {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            if (spec.grid_dim[1] as usize) < m_width {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let hidden_bytes = (m_width - 1)
                .checked_mul(hidden_stride_elems)
                .and_then(|n| n.checked_add(h_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let accum_bytes = (m_width - 1)
                .checked_mul(accum_stride_elems)
                .and_then(|n| n.checked_add(h_dim))
                .and_then(|n| n.checked_mul(8))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], hidden_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], accum_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], accum_bytes, false, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        COPY_F32_ENTRY_SYMBOL => {
            check_arity(3)?;
            check_strict_1d_launch_geometry(spec)?;
            let len = match args[2] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let bytes = len
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], bytes, false, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        GEGLU_F32_ENTRY_SYMBOL => {
            check_arity(4)?;
            check_strict_1d_launch_geometry(spec)?;
            let len = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let bytes = len
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        DENSE_FFN_GATE_UP_ACT_F32_ENTRY_SYMBOL => {
            check_arity(10)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let i_dim = match args[7] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let h_dim = match args[8] {
                KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            match args[9] {
                KernelArg::U32(v) if v <= 1 => {}
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            }
            let w_bytes = i_dim
                .checked_mul(h_dim)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let s_bytes = i_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], s_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], s_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], h_dim, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[5], 4, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[6], s_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        HC4_PRE_MIX_F32_ENTRY_SYMBOL => {
            check_arity(13)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.grid_dim[0] != 1 || spec.block_dim[0] != 256 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let hc_count = match args[8] {
                KernelArg::U32(v) if v > 0 && v <= MAX_HC4_COUNT => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let hidden_dim = match args[9] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let lowrank = match args[10] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            match args[11] {
                KernelArg::F32(eps) if eps.is_finite() && eps > 0.0 => {}
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            }
            let flags = match args[12] {
                KernelArg::U32(v) if (v & !3) == 0 => v,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let total_dim = hc_count
                .checked_mul(hidden_dim)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let stream_bytes = total_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let down_up_bytes = lowrank
                .checked_mul(total_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let scratch_bytes = total_dim
                .checked_add(lowrank)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let mixed_bytes = hidden_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let (inj_bytes, alpha_bytes) = if (flags & HC4_FLAG_USE_COMBINE) != 0 {
                let ib = hc_count
                    .checked_mul(total_dim)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                let ab = hc_count
                    .checked_mul(4)
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                (ib, ab)
            } else {
                (4usize, 4usize)
            };
            check_typed_ptr_arg(args[0], stream_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], stream_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], down_up_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], down_up_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], inj_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[5], scratch_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[6], mixed_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[7], alpha_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        HC4_POST_INJECT_F32_ENTRY_SYMBOL => {
            check_arity(6)?;
            check_strict_1d_launch_geometry(spec)?;
            let hc_count = match args[4] {
                KernelArg::U32(v) if v > 0 && v <= MAX_HC4_COUNT => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let hidden_dim = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let stream_bytes = hc_count
                .checked_mul(hidden_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let y_bytes = hidden_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let alpha_bytes = hc_count
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], stream_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], y_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], alpha_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], stream_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        QSA_INDEXER_TOPK_F32_ENTRY_SYMBOL => {
            check_arity(10)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.grid_dim[0] != 1 || spec.block_dim[0] != 256 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let seq_len = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let n_heads = match args[6] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let head_dim = match args[7] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let compress = match args[8] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let budget = match args[9] {
                KernelArg::U32(v) if (v as usize) >= compress => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let q_bytes = n_heads
                .checked_mul(head_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let (k_bytes, score_bytes, out_idx_len) = if seq_len <= budget {
                (4usize, 4usize, seq_len)
            } else {
                let num_blocks = seq_len / compress;
                let k_select = (budget / compress).min(num_blocks);
                let tail_len = seq_len % compress;
                let kb = num_blocks
                    .checked_mul(head_dim)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                let sb = num_blocks
                    .checked_mul(4)
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                let oi = k_select
                    .checked_mul(compress)
                    .and_then(|n| n.checked_add(tail_len))
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                (kb.max(4), sb.max(4), oi)
            };
            let out_idx_bytes = out_idx_len
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], q_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], k_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], score_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], out_idx_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], 4, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_ENTRY_SYMBOL => {
            check_arity(10)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] != 256 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let vocab_size = match args[7] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let shortlist_len = match args[8] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let cols = match args[9] {
                KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let w_bytes = vocab_size
                .checked_mul(cols)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let rs_bytes = vocab_size
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let sl_bytes = shortlist_len
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let partials_bytes = (spec.grid_dim[0] as usize)
                .checked_mul(16)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], rs_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], cols, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], 4, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], sl_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[5], sl_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(
                args[6],
                partials_bytes,
                true,
                config,
                &mut query_buffer_capacity,
            )?;
            Ok(true)
        }
        MTP_COMBINE_HIDDEN_EMBED_F32_ENTRY_SYMBOL => {
            check_arity(12)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.grid_dim[0] != 1 || spec.block_dim[0] != 256 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let hc_count = match args[8] {
                KernelArg::U32(v) if v > 0 && v <= MAX_HC4_COUNT => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let hidden_dim = match args[9] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            match args[10] {
                KernelArg::F32(eps) if eps.is_finite() && eps > 0.0 => {}
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            }
            match args[11] {
                KernelArg::U32(v) if (v & !1) == 0 => {}
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            }
            let total_dim = hc_count
                .checked_mul(hidden_dim)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let emb_bytes = hidden_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let hid_bytes = total_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let fc_bytes = hidden_dim
                .checked_mul(hidden_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let scratch_bytes = hidden_dim
                .checked_add(total_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], emb_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], hid_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], emb_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], hid_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], fc_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[5], fc_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[6], scratch_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[7], hid_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        HC4_GROUPED_RMSNORM_F32_ENTRY_SYMBOL => {
            check_arity(8)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] != 256 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let m_width = match args[3] {
                KernelArg::U32(v) if v > 0 && v <= MAX_BATCH_M as u32 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let hc_count = match args[4] {
                KernelArg::U32(v) if v > 0 && v <= MAX_HC4_COUNT => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let h_dim = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let min_grid = m_width
                .checked_mul(hc_count)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            if (spec.grid_dim[0] as usize) < min_grid {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            if !matches!(args[6], KernelArg::F32(eps) if eps.is_finite() && eps > 0.0) {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            if !matches!(args[7], KernelArg::U32(_)) {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let vec_bytes = min_grid
                .checked_mul(h_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let w_bytes = hc_count
                .checked_mul(h_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], vec_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], vec_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        HC4_REPLICATE_F32_ENTRY_SYMBOL => {
            check_arity(5)?;
            check_strict_1d_launch_geometry(spec)?;
            let m_width = match args[2] {
                KernelArg::U32(v) if v > 0 && v <= MAX_BATCH_M as u32 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let hc_count = match args[3] {
                KernelArg::U32(v) if v > 0 && v <= MAX_HC4_COUNT => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let h_dim = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let _total_elems_u32 = (m_width as u32)
                .checked_mul(hc_count as u32)
                .and_then(|n| n.checked_mul(h_dim as u32))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let in_bytes = m_width
                .checked_mul(h_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = m_width
                .checked_mul(hc_count)
                .and_then(|n| n.checked_mul(h_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], in_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        HC4_SCALE_SILU_F32_ENTRY_SYMBOL => {
            check_arity(3)?;
            check_strict_1d_launch_geometry(spec)?;
            let len = match args[1] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if !matches!(args[2], KernelArg::F32(s) if s.is_finite()) {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let bytes = len
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        HC4_GATE_REDUCE_F32_ENTRY_SYMBOL => {
            check_arity(6)?;
            check_strict_1d_launch_geometry(spec)?;
            let m_width = match args[3] {
                KernelArg::U32(v) if v > 0 && v <= MAX_BATCH_M as u32 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let hc_count = match args[4] {
                KernelArg::U32(v) if v > 0 && v <= MAX_HC4_COUNT => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let h_dim = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let _total_elems_u32 = (m_width as u32)
                .checked_mul(hc_count as u32)
                .and_then(|n| n.checked_mul(h_dim as u32))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let hc_bytes = m_width
                .checked_mul(hc_count)
                .and_then(|n| n.checked_mul(h_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = m_width
                .checked_mul(h_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], hc_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], hc_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        HC4_POST_INJECT_BATCH_F32_ENTRY_SYMBOL => {
            check_arity(6)?;
            check_strict_1d_launch_geometry(spec)?;
            let m_width = match args[3] {
                KernelArg::U32(v) if v > 0 && v <= MAX_BATCH_M as u32 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let hc_count = match args[4] {
                KernelArg::U32(v) if v > 0 && v <= MAX_HC4_COUNT => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let h_dim = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let _total_elems_u32 = (m_width as u32)
                .checked_mul(hc_count as u32)
                .and_then(|n| n.checked_mul(h_dim as u32))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let hc_bytes = m_width
                .checked_mul(hc_count)
                .and_then(|n| n.checked_mul(h_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let y_bytes = m_width
                .checked_mul(h_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let a_bytes = m_width
                .checked_mul(hc_count)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], hc_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], y_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], a_bytes, false, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        PLE_GATE_VFLAT_F32_ENTRY_SYMBOL => {
            check_arity(7)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] != 256 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let m_width = match args[4] {
                KernelArg::U32(v) if v > 0 && v <= MAX_BATCH_M as u32 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let hc_count = match args[5] {
                KernelArg::U32(v) if v > 0 && v <= MAX_HC4_COUNT => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let h_dim = match args[6] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let min_grid = m_width
                .checked_mul(hc_count)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            if (spec.grid_dim[0] as usize) < min_grid {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let hc_bytes = min_grid
                .checked_mul(h_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let v_bytes = m_width
                .checked_mul(h_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], hc_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], hc_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], v_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], hc_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        PLE_DILATED_CONV_ADD_F32_ENTRY_SYMBOL => {
            check_arity(6)?;
            check_strict_1d_launch_geometry(spec)?;
            let ch = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let row_bytes = ch
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let w_bytes = row_bytes
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let st_bytes = ch
                .checked_mul(9)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], row_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], row_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], row_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], st_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        ZERO_F32_ENTRY_SYMBOL => {
            check_arity(2)?;
            check_strict_1d_launch_geometry(spec)?;
            let len = match args[1] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let bytes = len
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        GEMM_F32_M4_ENTRY_SYMBOL => {
            check_arity(8)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] == 0 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let rows = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let cols = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[5] {
                KernelArg::U32(v) if (1..=4).contains(&v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let x_stride = match args[6] {
                KernelArg::U32(v) if (v as usize) >= cols => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let out_stride = match args[7] {
                KernelArg::U32(v) if (v as usize) >= rows => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let w_bytes = rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let x_bytes = (m_width - 1)
                .checked_mul(x_stride)
                .and_then(|n| n.checked_add(cols))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let o_bytes = (m_width - 1)
                .checked_mul(out_stride)
                .and_then(|n| n.checked_add(rows))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], x_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], o_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        QUANTIZE_Q8_1_F32_ENTRY_SYMBOL => {
            check_arity(6)?;
            check_strict_2d_launch_geometry(spec)?;
            if spec.block_dim != [32, 1, 1] {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let cols = match args[2] {
                KernelArg::U32(v) if v >= 256 && v % 256 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[3] {
                KernelArg::U32(v) if (1..=64).contains(&v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let in_stride = match args[4] {
                KernelArg::U32(v) if (v as usize) >= cols => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_blocks = cols / 256;
            let min_out_row = num_blocks
                .checked_mul(Q8_1_BLOCK_BYTES)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_stride = match args[5] {
                KernelArg::U32(v) if (v as usize) >= min_out_row => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let in_bytes = (m_width - 1)
                .checked_mul(in_stride)
                .and_then(|n| n.checked_add(cols))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = (m_width - 1)
                .checked_mul(out_stride)
                .and_then(|n| n.checked_add(min_out_row))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], in_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        IQ4_XS_GEMV_Q24_40_F32_ENTRY_SYMBOL | Q4_K_GEMV_Q24_40_F32_ENTRY_SYMBOL => {
            check_arity(8)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] == 0 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let sb_bytes = if entry_symbol == IQ4_XS_GEMV_Q24_40_F32_ENTRY_SYMBOL {
                saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES
            } else {
                saebyeok_contract::Q4_K_SUPERBLOCK_BYTES
            };
            let rows = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let cols = match args[4] {
                KernelArg::U32(v) if v >= 256 && v % 256 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[5] {
                KernelArg::U32(v) if (1..=4).contains(&v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_blocks = cols / 256;
            let min_x_row = num_blocks
                .checked_mul(Q8_1_BLOCK_BYTES)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let x_stride = match args[6] {
                KernelArg::U32(v) if (v as usize) >= min_x_row => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let out_stride = match args[7] {
                KernelArg::U32(v) if (v as usize) >= rows => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let w_bytes = rows
                .checked_mul(num_blocks)
                .and_then(|n| n.checked_mul(sb_bytes))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let x_bytes = (m_width - 1)
                .checked_mul(x_stride)
                .and_then(|n| n.checked_add(min_x_row))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let o_bytes = (m_width - 1)
                .checked_mul(out_stride)
                .and_then(|n| n.checked_add(rows))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], x_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], o_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        DP4A_SHORTLIST_GEMM_M4_DSCALE_ENTRY_SYMBOL => {
            check_arity(12)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] == 0 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let vocab_size = match args[6] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let shortlist_len = match args[7] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let cols = match args[8] {
                KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[9] {
                KernelArg::U32(v) if (1..=4).contains(&v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let act_stride = match args[10] {
                KernelArg::U32(v) if (v as usize) >= cols => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let out_stride = match args[11] {
                KernelArg::U32(v) if (v as usize) >= shortlist_len => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let w_bytes = vocab_size
                .checked_mul(cols)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let rs_bytes = vocab_size
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let act_bytes = (m_width - 1)
                .checked_mul(act_stride)
                .and_then(|v| v.checked_add(cols))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let act_scale_bytes = m_width * 4;
            let sl_bytes = shortlist_len
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = (m_width - 1)
                .checked_mul(out_stride)
                .and_then(|v| v.checked_add(shortlist_len))
                .and_then(|v| v.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], rs_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], act_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(
                args[3],
                act_scale_bytes,
                false,
                config,
                &mut query_buffer_capacity,
            )?;
            check_typed_ptr_arg(args[4], sl_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[5], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        Q4_SHORTLIST_GEMM_Q24_40_F32_ENTRY_SYMBOL => {
            check_arity(11)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim[0] == 0 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let vocab_size = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let shortlist_len = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let cols = match args[6] {
                KernelArg::U32(v) if v >= 256 && v % 256 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[7] {
                KernelArg::U32(v) if (1..=4).contains(&v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_blocks = cols / 256;
            let min_x_row = num_blocks
                .checked_mul(Q8_1_BLOCK_BYTES)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let x_stride = match args[8] {
                KernelArg::U32(v) if (v as usize) >= min_x_row => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let out_stride = match args[9] {
                KernelArg::U32(v) if (v as usize) >= shortlist_len => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let sb_bytes = match args[10] {
                KernelArg::U32(1) => saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES,
                KernelArg::U32(2) => saebyeok_contract::Q4_K_SUPERBLOCK_BYTES,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let w_bytes = vocab_size
                .checked_mul(num_blocks)
                .and_then(|v| v.checked_mul(sb_bytes))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let x_bytes = (m_width - 1)
                .checked_mul(x_stride)
                .and_then(|v| v.checked_add(min_x_row))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let sl_bytes = shortlist_len
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = (m_width - 1)
                .checked_mul(out_stride)
                .and_then(|v| v.checked_add(shortlist_len))
                .and_then(|v| v.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], x_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], sl_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        Q4_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL => {
            check_arity(11)?;
            check_strict_2d_launch_geometry(spec)?;
            if spec.block_dim[0] == 0 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let inter_dim = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let hidden_dim = match args[6] {
                KernelArg::U32(v) if v >= 256 && v % 256 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_pairs = match args[7] {
                KernelArg::U32(v) if (1..=64).contains(&v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let min_x_row = (hidden_dim / 256)
                .checked_mul(Q8_1_BLOCK_BYTES)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let _x_stride = match args[8] {
                KernelArg::U32(v) if (v as usize) >= min_x_row => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            match args[9] {
                KernelArg::U32(1 | 2) => {}
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            }
            let out_stride = match args[10] {
                KernelArg::U32(v) if (v as usize) >= inter_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let ptr_bytes = num_pairs * 8;
            let tok_bytes = num_pairs * 4;
            let out_bytes = (num_pairs - 1)
                .checked_mul(out_stride)
                .and_then(|n| n.checked_add(inter_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], ptr_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], ptr_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], min_x_row, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], tok_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        Q4_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL => {
            check_arity(11)?;
            check_strict_2d_launch_geometry(spec)?;
            if spec.block_dim[0] == 0 || spec.block_dim[0] % 32 != 0 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let hidden_dim = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let inter_dim = match args[6] {
                KernelArg::U32(v) if v >= 256 && v % 256 == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_pairs = match args[7] {
                KernelArg::U32(v) if (1..=64).contains(&v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let min_a_row = (inter_dim / 256)
                .checked_mul(Q8_1_BLOCK_BYTES)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let a_stride = match args[8] {
                KernelArg::U32(v) if (v as usize) >= min_a_row => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            match args[9] {
                KernelArg::U32(1 | 2) => {}
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            }
            let acc_stride = match args[10] {
                KernelArg::U32(v) if (v as usize) >= hidden_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let ptr_bytes = num_pairs * 8;
            let tok_bytes = num_pairs * 4;
            let a_bytes = (num_pairs - 1)
                .checked_mul(a_stride)
                .and_then(|n| n.checked_add(min_a_row))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let acc_bytes = acc_stride
                .checked_mul(8)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], ptr_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], a_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], tok_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], tok_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], acc_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        F32_TO_F16_PACK_ENTRY_SYMBOL => {
            check_arity(3)?;
            check_strict_1d_launch_geometry(spec)?;
            let n = match args[2] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let in_bytes = n
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = n
                .checked_mul(2)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], in_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        GQA_ATTN_STEP_F16_KV_F32_ENTRY_SYMBOL => {
            check_arity(11)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim != [32, 1, 1] {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let seq_len = match args[6] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_heads = match args[7] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_kv_heads = match args[8] {
                KernelArg::U32(v) if v > 0 && num_heads % (v as usize) == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let head_dim = match args[9] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let min_kv_dim = num_kv_heads
                .checked_mul(head_dim)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let kv_dim = match args[10] {
                KernelArg::U32(v) if (v as usize) >= min_kv_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let q_bytes = num_heads
                .checked_mul(head_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let kv_bytes = seq_len
                .checked_mul(kv_dim)
                .and_then(|n| n.checked_mul(2))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let sc_bytes = num_heads
                .checked_mul(seq_len)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], q_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], q_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], kv_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], kv_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], q_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[5], sc_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        DELTANET_CHUNK_M4_F32_ENTRY_SYMBOL => {
            check_arity(14)?;
            check_strict_2d_launch_geometry(spec)?;
            if spec.block_dim != [32, 1, 1] {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let nk = match args[8] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let nv = match args[9] {
                KernelArg::U32(v) if v > 0 && (v as usize) % nk == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let hd = match args[10] {
                KernelArg::U32(v) if v > 0 && v <= 512 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[11] {
                KernelArg::U32(v) if (1..=4).contains(&v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let qkv_dim = nk
                .checked_mul(2)
                .and_then(|n| n.checked_add(nv))
                .and_then(|n| n.checked_mul(hd))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let v_dim = nv
                .checked_mul(hd)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let qkv_stride = match args[12] {
                KernelArg::U32(v) if (v as usize) >= qkv_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let out_stride = match args[13] {
                KernelArg::U32(v) if (v as usize) >= v_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let qkv_bytes = (m_width - 1)
                .checked_mul(qkv_stride)
                .and_then(|n| n.checked_add(qkv_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let gate_bytes = m_width
                .checked_mul(nv)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let head_bytes = nv
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let state_bytes = nv
                .checked_mul(hd)
                .and_then(|n| n.checked_mul(hd))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = (m_width - 1)
                .checked_mul(out_stride)
                .and_then(|n| n.checked_add(v_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], qkv_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], gate_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], gate_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], head_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], head_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[5], state_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[6], state_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[7], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        DELTANET_RMSNORM_GATED_BATCH_F32_ENTRY_SYMBOL => {
            check_arity(10)?;
            check_strict_2d_launch_geometry(spec)?;
            if spec.block_dim != [32, 1, 1] {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let nv = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let hd = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[5] {
                KernelArg::U32(v) if (1..=4).contains(&v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let v_dim = nv
                .checked_mul(hd)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let io_stride = match args[6] {
                KernelArg::U32(v) if (v as usize) >= v_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let z_stride = match args[7] {
                KernelArg::U32(v) if (v as usize) >= v_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if !matches!(args[8], KernelArg::F32(_)) || !matches!(args[9], KernelArg::U32(0 | 1)) {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let io_bytes = (m_width - 1)
                .checked_mul(io_stride)
                .and_then(|n| n.checked_add(v_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let z_bytes = (m_width - 1)
                .checked_mul(z_stride)
                .and_then(|n| n.checked_add(v_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let w_bytes = hd
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], io_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], z_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], w_bytes, false, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        LM_HEAD_LORA_A_BATCH_F32_ENTRY_SYMBOL => {
            check_arity(8)?;
            check_strict_2d_launch_geometry(spec)?;
            if spec.block_dim != [32, 1, 1] {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let h_dim = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let rank = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[5] {
                KernelArg::U32(v) if (1..=4).contains(&v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let h_stride = match args[6] {
                KernelArg::U32(v) if (v as usize) >= h_dim => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if !matches!(args[7], KernelArg::F32(_)) {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let h_bytes = (m_width - 1)
                .checked_mul(h_stride)
                .and_then(|n| n.checked_add(h_dim))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let a_bytes = rank
                .checked_mul(h_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let u_bytes = m_width
                .checked_mul(rank)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], h_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], a_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], u_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        LM_HEAD_LORA_B_ADD_BATCH_F32_ENTRY_SYMBOL => {
            check_arity(8)?;
            check_strict_2d_launch_geometry(spec)?;
            let vocab_size = match args[3] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let rank = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[5] {
                KernelArg::U32(v) if (1..=4).contains(&v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let logits_stride = match args[6] {
                KernelArg::U32(v) if (v as usize) >= vocab_size => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let b_elem_bytes = match args[7] {
                KernelArg::U32(0) => 4usize,
                KernelArg::U32(1) => 2usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let b_bytes = vocab_size
                .checked_mul(rank)
                .and_then(|n| n.checked_mul(b_elem_bytes))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let u_bytes = m_width
                .checked_mul(rank)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let l_bytes = (m_width - 1)
                .checked_mul(logits_stride)
                .and_then(|n| n.checked_add(vocab_size))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], b_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], u_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], l_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        RHT_TRANSFORM_F32_ENTRY_SYMBOL => {
            check_arity(5)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim != [32, 1, 1] {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let num_heads = match args[2] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let head_dim = match args[3] {
                KernelArg::U32(v) if is_supported_rht_head_dim(v as usize) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if !matches!(args[4], KernelArg::U32(0 | 1))
                || (spec.grid_dim[0] as usize) < num_heads
            {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let vec_bytes = num_heads
                .checked_mul(head_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], vec_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], vec_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        RHT_KV_WRITE_PLANAR_I8_F32_ENTRY_SYMBOL => {
            check_arity(8)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim != [32, 1, 1] {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let slot_idx = match args[4] {
                KernelArg::U32(v) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_kv_heads = match args[5] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let head_dim = match args[6] {
                KernelArg::U32(v) if is_supported_rht_head_dim(v as usize) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let fallback_slots = match args[7] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if (spec.grid_dim[0] as usize) < num_kv_heads {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let kv_dim = num_kv_heads
                .checked_mul(head_dim)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let in_bytes = kv_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let slots_needed = slot_idx
                .checked_add(1)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let codes_bytes = slots_needed
                .checked_mul(kv_dim)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let scales_bytes = slots_needed
                .checked_mul(num_kv_heads)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let fb_bytes = fallback_slots
                .checked_mul(in_bytes)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], in_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], codes_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], scales_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], fb_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        GQA_ATTN_STEP_RHT_I8_KV_F32_ENTRY_SYMBOL => {
            check_arity(15)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim != [32, 1, 1] {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let seq_len = match args[10] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_heads = match args[11] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let num_kv_heads = match args[12] {
                KernelArg::U32(v) if v > 0 && num_heads % (v as usize) == 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let head_dim = match args[13] {
                KernelArg::U32(v) if is_supported_rht_head_dim(v as usize) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let fb_packed = match args[14] {
                KernelArg::U32(v) if (v & 0xFFFF) > 0 && (v >> 17) == 0 => v,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let fallback_slots = (fb_packed & 0xFFFF) as usize;
            if (spec.grid_dim[0] as usize) < num_heads {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let q_bytes = num_heads
                .checked_mul(head_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let kv_dim = num_kv_heads
                .checked_mul(head_dim)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let codes_bytes = seq_len
                .checked_mul(kv_dim)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let scales_bytes = seq_len
                .checked_mul(num_kv_heads)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let fb_bytes = fallback_slots
                .checked_mul(kv_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let sc_bytes = num_heads
                .checked_mul(seq_len)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], q_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], q_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], codes_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], scales_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], fb_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[5], codes_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[6], scales_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[7], fb_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[8], q_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[9], sc_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        FUSED_RESIDUAL_RMSNORM_Q8_1_F32_ENTRY_SYMBOL => {
            check_arity(11)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim != [32, 1, 1] {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let h_dim = match args[5] {
                KernelArg::U32(v) if v >= 256 && (v as usize) % Q4_SUPERBLOCK_WEIGHTS == 0 => {
                    v as usize
                }
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[6] {
                KernelArg::U32(v) if (1..=MAX_BATCH_M).contains(&(v as usize)) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let row_q8 = (h_dim / Q4_SUPERBLOCK_WEIGHTS)
                .checked_mul(Q8_1_BLOCK_BYTES)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let q8_stride = match args[7] {
                KernelArg::U32(v) if (v as usize) >= row_q8 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if !matches!(args[8], KernelArg::F32(_))
                || !matches!(args[9], KernelArg::U32(0 | 1))
                || !matches!(args[10], KernelArg::F32(_))
                || (spec.grid_dim[0] as usize) < m_width
            {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let h_batch_bytes = m_width
                .checked_mul(h_dim)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let w_bytes = h_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let q8_bytes = (m_width - 1)
                .checked_mul(q8_stride)
                .and_then(|n| n.checked_add(row_q8))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], h_batch_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], h_batch_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], w_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], h_batch_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[4], q8_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        FUSED_SWIGLU_Q8_1_F32_ENTRY_SYMBOL => {
            check_arity(8)?;
            check_strict_2d_launch_geometry(spec)?;
            if spec.block_dim != [32, 1, 1] {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let cols = match args[3] {
                KernelArg::U32(v) if v >= 256 && (v as usize) % Q4_SUPERBLOCK_WEIGHTS == 0 => {
                    v as usize
                }
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let m_width = match args[4] {
                KernelArg::U32(v) if (1..=MAX_BATCH_M).contains(&(v as usize)) => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let in_stride = match args[5] {
                KernelArg::U32(v) if (v as usize) >= cols => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            let row_q8 = (cols / Q4_SUPERBLOCK_WEIGHTS)
                .checked_mul(Q8_1_BLOCK_BYTES)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_stride = match args[6] {
                KernelArg::U32(v) if (v as usize) >= row_q8 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if !matches!(args[7], KernelArg::U32(0)) {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let in_bytes = (m_width - 1)
                .checked_mul(in_stride)
                .and_then(|n| n.checked_add(cols))
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let out_bytes = (m_width - 1)
                .checked_mul(out_stride)
                .and_then(|n| n.checked_add(row_q8))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], in_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], in_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], out_bytes, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        GPU_SAMPLE_TOKEN_F32_ENTRY_SYMBOL => {
            check_arity(12)?;
            check_strict_1d_launch_geometry(spec)?;
            if spec.block_dim != [256, 1, 1] || spec.grid_dim[0] != 1 {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let vocab = match args[4] {
                KernelArg::U32(v) if v > 0 => v as usize,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            };
            if !matches!(args[5], KernelArg::F32(_))
                || !matches!(args[6], KernelArg::F32(_))
                || !matches!(args[7], KernelArg::F32(_))
                || !matches!(args[8], KernelArg::F32(_))
                || !matches!(args[9], KernelArg::F32(_))
                || !matches!(args[10], KernelArg::F32(_))
                || !matches!(args[11], KernelArg::U64(_))
            {
                return Err(CortexError::InvalidKernelLaunchConfig);
            }
            let vec_bytes = vocab
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            check_typed_ptr_arg(args[0], vec_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[1], vec_bytes, false, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[2], vec_bytes, true, config, &mut query_buffer_capacity)?;
            check_typed_ptr_arg(args[3], 4, true, config, &mut query_buffer_capacity)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Errors emitted by `HotCortexPort` implementations and zero-drift placement guards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CortexError {
    CudaDriverUnavailable(&'static str),
    CudaCallFailed {
        api: &'static str,
        code: i32,
    },
    InvalidLayerCount {
        layers: usize,
        max: usize,
    },
    InvalidActivationGeometry {
        bytes: usize,
        align: usize,
        max: usize,
    },
    LayerOutOfRange {
        layer_idx: usize,
        num_layers: usize,
    },
    InvalidDmaPayloadSize {
        got: usize,
        expected: usize,
    },
    OutputBufferTooSmall {
        got: usize,
        min: usize,
    },
    P0WakeKickRequiredBeforeDma,
    ModuleImageInvalid {
        module_id: String,
        reason: &'static str,
    },
    ModuleNotFound(String),
    InvalidKernelLaunchConfig,
    TooManyKernelArgs {
        got: usize,
        max: usize,
    },
    KernelArgCountMismatch {
        module_id: String,
        expected: usize,
        got: usize,
    },
    KernelArgWidthMismatch {
        module_id: String,
        arg_idx: usize,
        expected_bytes: u8,
        got_bytes: u8,
    },
    InvalidDeviceBuffer(DeviceBufferId),
    DeviceBufferOutOfBounds {
        buffer_id: DeviceBufferId,
        offset: usize,
        len: usize,
        capacity: usize,
    },
    MissingDeltaNetFooterForDiscontinuousKv {
        b_ssd: u32,
    },
    InvalidDeltaNetFooterMagic {
        got: u32,
    },
    PreAttn40PersistedDriftForbidden {
        layer_idx: u32,
        num_layers: u32,
    },
    PtxKernelZeroSpillGateFailed {
        module_id: String,
        num_regs: u32,
        local_size_bytes: u32,
        max_threads_per_block: u32,
    },
}

impl fmt::Display for CortexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CudaDriverUnavailable(msg) => write!(f, "CUDA Driver API unavailable: {msg}"),
            Self::CudaCallFailed { api, code } => {
                write!(f, "CUDA Driver call {api} failed with CUresult={code}")
            }
            Self::InvalidLayerCount { layers, max } => {
                write!(f, "pipeline layer count {layers} must be in 1..={max}")
            }
            Self::InvalidActivationGeometry { bytes, align, max } => {
                write!(
                    f,
                    "layer_activation_bytes {bytes} must be {align}B-aligned and in {align}..={max}"
                )
            }
            Self::LayerOutOfRange {
                layer_idx,
                num_layers,
            } => {
                write!(f, "layer_idx {layer_idx} out of range 0..{num_layers}")
            }
            Self::InvalidDmaPayloadSize { got, expected } => {
                write!(f, "layer activation DMA size {got} B != expected {expected} B")
            }
            Self::OutputBufferTooSmall { got, min } => {
                write!(f, "pipeline output buffer {got} B < required {min} B")
            }
            Self::P0WakeKickRequiredBeforeDma => write!(
                f,
                "cannot submit DMA from DeepSleep before firing 1-block PTX P0 wake kick"
            ),
            Self::ModuleImageInvalid { module_id, reason } => {
                write!(f, "invalid PTX/CUBIN module '{module_id}': {reason}")
            }
            Self::ModuleNotFound(id) => write!(f, "PTX/CUBIN module '{id}' is not loaded"),
            Self::InvalidKernelLaunchConfig => {
                write!(f, "kernel launch grid and block dimensions must all be >= 1")
            }
            Self::TooManyKernelArgs { got, max } => {
                write!(f, "kernel launch arg count {got} exceeds MAX_KERNEL_ARGS ({max})")
            }
            Self::KernelArgCountMismatch {
                module_id,
                expected,
                got,
            } => {
                write!(
                    f,
                    "kernel '{module_id}' parameter count mismatch (expected {expected}, got {got})"
                )
            }
            Self::KernelArgWidthMismatch {
                module_id,
                arg_idx,
                expected_bytes,
                got_bytes,
            } => {
                write!(
                    f,
                    "kernel '{module_id}' arg[{arg_idx}] width mismatch (expected {expected_bytes} B, got {got_bytes} B)"
                )
            }
            Self::InvalidDeviceBuffer(id) => {
                write!(f, "device buffer handle {:?} is invalid or freed", id)
            }
            Self::DeviceBufferOutOfBounds {
                buffer_id,
                offset,
                len,
                capacity,
            } => {
                write!(
                    f,
                    "device buffer {:?} access [{}..+{}) exceeds capacity {} B (or unaligned)",
                    buffer_id, offset, len, capacity
                )
            }
            Self::MissingDeltaNetFooterForDiscontinuousKv { b_ssd } => {
                write!(
                    f,
                    "discontinuous NVMe KV injection (B_ssd={b_ssd} >= 2) requires 30L DeltaNet footer digest"
                )
            }
            Self::InvalidDeltaNetFooterMagic { got } => {
                write!(f, "invalid DeltaNetFooterSummary magic 0x{got:08x}")
            }
            Self::PreAttn40PersistedDriftForbidden {
                layer_idx,
                num_layers,
            } => {
                write!(
                    f,
                    "persisted sleep-distilled micro-expert in layer {layer_idx} forbidden; only final post-Attn layer {} allowed (0.0 KV drift invariant)",
                    num_layers.saturating_sub(1)
                )
            }
            Self::PtxKernelZeroSpillGateFailed {
                module_id,
                num_regs,
                local_size_bytes,
                max_threads_per_block,
            } => {
                write!(
                    f,
                    "PTX kernel '{module_id}' violated zero-spill/reg gate: local_size_bytes={local_size_bytes} (must be 0), num_regs={num_regs} (max {MAX_HOT_PTX_KERNEL_REGS}), max_threads_per_block={max_threads_per_block}"
                )
            }
        }
    }
}

impl std::error::Error for CortexError {}

impl CortexError {
    /// Standard CUDA Driver API `CUDA_ERROR_OUT_OF_MEMORY` (`2`).
    pub const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;

    /// Returns `true` strictly when this error represents physical/simulated device VRAM exhaustion.
    #[must_use]
    pub const fn is_out_of_memory(&self) -> bool {
        matches!(
            self,
            Self::CudaCallFailed {
                code: Self::CUDA_ERROR_OUT_OF_MEMORY,
                ..
            }
        )
    }
}

/// Compute hardware roofline `SOL%` utilization report from runtime-discovered [`GpuDeviceCaps`].
#[must_use]
pub fn compute_device_sol_report(
    caps: &GpuDeviceCaps,
    bytes_moved: u64,
    flops: u64,
    elapsed_s: f64,
) -> SolPctReport {
    let peak_bw_gbps = if caps.memory_clock_khz > 0 && caps.memory_bus_width_bits > 0 {
        2.0 * (f64::from(caps.memory_clock_khz) * 1000.0)
            * (f64::from(caps.memory_bus_width_bits) / 8.0)
            / 1.0e9
    } else if caps.estimated_vram_bw_gbs.is_finite() && caps.estimated_vram_bw_gbs > 0.0 {
        caps.estimated_vram_bw_gbs
    } else {
        0.0
    };
    let fp32_cores_per_sm: f64 = if caps.compute_capability_major >= 9
        || (caps.compute_capability_major == 8 && caps.compute_capability_minor >= 6)
    {
        128.0
    } else {
        64.0
    };
    let assumed_boost_ghz: f64 = if caps.compute_capability_major >= 9
        || (caps.compute_capability_major == 8 && caps.compute_capability_minor >= 9)
    {
        2.475
    } else {
        1.75
    };
    let peak_tflops = if caps.sm_count > 0 {
        (f64::from(caps.sm_count) * fp32_cores_per_sm * 2.0 * assumed_boost_ghz) / 1000.0
    } else {
        0.0
    };
    compute_sol_pct(bytes_moved, flops, elapsed_s, peak_bw_gbps, peak_tflops)
}

/// Static PTX attribute estimator used by `SimHotCortex` (`0` unsafe, deterministic parity with
/// `cuFuncGetAttribute` zero-spill & `<= 128`-reg enforcement).
#[must_use]
pub fn estimate_ptx_jit_attr(
    module_id: &str,
    ptx_or_cubin: &[u8],
    max_threads_per_block: u32,
) -> PtxKernelJitAttr {
    let max_threads = max_threads_per_block.max(1);
    if ptx_or_cubin.starts_with(b"\x7FELF") {
        return PtxKernelJitAttr {
            module_name: module_id.to_string(),
            num_regs: 32,
            local_size_bytes: 0,
            shared_size_bytes: 0,
            max_threads_per_block: max_threads,
        };
    }
    let trimmed = ptx_or_cubin.strip_suffix(b"\0").unwrap_or(ptx_or_cubin);
    let Ok(text) = core::str::from_utf8(trimmed) else {
        return PtxKernelJitAttr {
            module_name: module_id.to_string(),
            num_regs: 32,
            local_size_bytes: 0,
            shared_size_bytes: 0,
            max_threads_per_block: max_threads,
        };
    };
    let cleaned = strip_ptx_comments(text);
    let mut virtual_32b_regs: u32 = 0;
    let mut local_bytes: u32 = 0;
    let mut shared_bytes: u32 = 0;

    for raw_stmt in cleaned.split(';') {
        let stmt = raw_stmt.trim();
        if stmt.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = stmt.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        if let Some(pos) = tokens.iter().position(|&t| t == ".reg") {
            let ty = tokens.get(pos + 1).copied().unwrap_or("");
            let reg_spec = tokens.get(pos + 2).copied().unwrap_or("");
            let mult: u32 = match ty {
                ".b64" | ".u64" | ".s64" | ".f64" => 2,
                ".pred" => 0,
                _ => 1,
            };
            let count: u32 =
                if let (Some(lt), Some(gt)) = (reg_spec.find('<'), reg_spec.find('>')) {
                    reg_spec[lt + 1..gt].parse::<u32>().unwrap_or(1)
                } else {
                    1
                };
            virtual_32b_regs = virtual_32b_regs.saturating_add(mult.saturating_mul(count));
        } else if let Some(pos) = tokens.iter().position(|&t| t == ".local" || t == ".shared") {
            let is_local = tokens[pos] == ".local";
            let mut elem_bytes: u32 = 4;
            let mut elem_count: u32 = 1;
            for &tok in &tokens[pos + 1..] {
                match tok {
                    ".b8" | ".u8" | ".s8" => elem_bytes = 1,
                    ".b16" | ".u16" | ".s16" | ".f16" => elem_bytes = 2,
                    ".b32" | ".u32" | ".s32" | ".f32" => elem_bytes = 4,
                    ".b64" | ".u64" | ".s64" | ".f64" => elem_bytes = 8,
                    _ => {
                        if let (Some(lb), Some(rb)) = (tok.find('['), tok.find(']')) {
                            elem_count = tok[lb + 1..rb].parse::<u32>().unwrap_or(1).max(1);
                        }
                    }
                }
            }
            let bytes = elem_bytes.saturating_mul(elem_count).max(4);
            if is_local {
                local_bytes = local_bytes.saturating_add(bytes);
            } else {
                shared_bytes = shared_bytes.saturating_add(bytes);
            }
        }
    }

    let num_regs = ((virtual_32b_regs.saturating_mul(55).saturating_add(99)) / 100).max(8);
    PtxKernelJitAttr {
        module_name: module_id.to_string(),
        num_regs,
        local_size_bytes: local_bytes,
        shared_size_bytes: shared_bytes,
        max_threads_per_block: max_threads,
    }
}

/// Enforce Zero-Drift `Post-Attn(N) MoE(N)` placement.
///
/// Persisted sleep-distilled micro-experts MUST sit strictly in the final MoE layer (`layer_idx + 1 == num_layers`)
/// so all upstream attention `K·V` and `DeltaNet` recurrent coordinates suffer `0.0` drift.
pub fn validate_micro_expert_placement(
    layer_idx: u32,
    num_layers: u32,
    persisted: bool,
) -> Result<(), CortexError> {
    if num_layers == 0 || layer_idx >= num_layers {
        return Err(CortexError::LayerOutOfRange {
            layer_idx: layer_idx as usize,
            num_layers: num_layers as usize,
        });
    }
    if persisted && layer_idx + 1 != num_layers {
        return Err(CortexError::PreAttn40PersistedDriftForbidden {
            layer_idx,
            num_layers,
        });
    }
    Ok(())
}

/// Telemetry returned by [`HotCortexPort::evaluate_power_transition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerTransitionReport {
    pub prev_state: GpuPowerState,
    pub new_state: GpuPowerState,
    pub idle_watts: f64,
    pub estimated_wake_ms: f64,
    pub resident_vram_bytes: u64,
    pub d3cold_blocked_by_scanout: bool,
}

/// Telemetry returned by [`HotCortexPort::wake_p0_if_needed`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WakeP0Report {
    pub prev_state: GpuPowerState,
    pub p0_ptx_kick_fired: bool,
    pub active_pcie_gen: u8,
    pub active_pcie_width: u8,
    pub restored_vram_bytes: u64,
    pub wake_elapsed_ms: f64,
}

/// Grid/block launch specification for a loaded `.ptx` or `.cubin` TensorCore module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelLaunchSpec {
    pub module_id: Cow<'static, str>,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub shared_mem_bytes: u32,
    pub target_layer_idx: usize,
}

impl KernelLaunchSpec {
    #[must_use]
    pub fn single_layer_1d(
        module_id: impl Into<Cow<'static, str>>,
        blocks: u32,
        threads: u32,
        target_layer_idx: usize,
    ) -> Self {
        Self {
            module_id: module_id.into(),
            grid_dim: [blocks, 1, 1],
            block_dim: [threads, 1, 1],
            shared_mem_bytes: 0,
            target_layer_idx,
        }
    }

    #[must_use]
    pub fn single_layer_2d(
        module_id: impl Into<Cow<'static, str>>,
        grid_x: u32,
        grid_y: u32,
        threads: u32,
        target_layer_idx: usize,
    ) -> Self {
        Self {
            module_id: module_id.into(),
            grid_dim: [grid_x, grid_y, 1],
            block_dim: [threads, 1, 1],
            shared_mem_bytes: 0,
            target_layer_idx,
        }
    }

    /// Construct optimal 1-warp-per-row (`128` threads = `4` warps/block) launch grid for [`DP4A_GEMV_PTX`].
    #[must_use]
    pub fn for_dp4a_gemv(rows: u32, target_layer_idx: usize) -> Self {
        let warps_per_block = 4u32;
        let blocks = rows.max(1).div_ceil(warps_per_block);
        Self::single_layer_1d(
            BUILTIN_DP4A_GEMV_MODULE_ID,
            blocks,
            warps_per_block * 32,
            target_layer_idx,
        )
    }

    /// Construct optimal 1-warp-per-row (`256` threads = `8` warps/block) launch grid for
    /// device-scale `saebyeok_dp4a_gemv_dscale_f32` (high SM occupancy on RTX 4070 SUPER).
    #[must_use]
    pub fn for_dp4a_gemv_dscale(rows: u32, target_layer_idx: usize) -> Self {
        let warps_per_block = 8u32;
        let blocks = rows.max(1).div_ceil(warps_per_block);
        Self::single_layer_1d(
            BUILTIN_DP4A_GEMV_DSCALE_MODULE_ID,
            blocks,
            warps_per_block * 32,
            target_layer_idx,
        )
    }

    /// `C2` wave-split `64 -> 128` CTA launcher for `saebyeok_dp4a_gemv_dscale_f32`:
    /// uses `2` warps/block (`64` threads) when `rows <= 512` (`HcMixDown`, `MoeRouterGate`,
    /// `GqaK/V`) so small-row projections saturate all SMs (`128..256` CTAs), and `8` warps/block
    /// (`256` threads) for larger matrices.
    #[must_use]
    pub fn for_dp4a_gemv_dscale_wave_split(rows: u32, target_layer_idx: usize) -> Self {
        let warps_per_block = if rows <= 512 { 2u32 } else { 8u32 };
        let blocks = rows.max(1).div_ceil(warps_per_block);
        Self::single_layer_1d(
            BUILTIN_DP4A_GEMV_DSCALE_MODULE_ID,
            blocks,
            warps_per_block * 32,
            target_layer_idx,
        )
    }

    /// Construct optimal 1-warp-per-row (`256` threads = `8` warps/block) launch grid for
    /// device-scale `6-bit` 64-entry VQ-LUT `saebyeok_vq165_gemv_dscale_f32`.
    #[must_use]
    pub fn for_vq165_gemv_dscale(rows: u32, target_layer_idx: usize) -> Self {
        let warps_per_block = 8u32;
        let blocks = rows.max(1).div_ceil(warps_per_block);
        Self::single_layer_1d(
            BUILTIN_VQ165_GEMV_DSCALE_MODULE_ID,
            blocks,
            warps_per_block * 32,
            target_layer_idx,
        )
    }
}

/// Token-boundary pipeline synchronization telemetry (`0` per-layer blocking syncs!).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PipelineSyncTelemetry {
    pub queued_layers: u32,
    pub launched_kernels: u32,
    /// Logical token-boundary synchronization count (`1` per token boundary).
    pub stream_sync_calls: u32,
    pub pipeline_elapsed_ms: f64,
    pub total_p0_kicks: u64,
}

/// Request for `CacheBlend` + `DeltaNet` discontinuous NVMe KV boundary stitching.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CacheBlendStitchRequest {
    pub b_ssd: u32,
    pub discont_severity: f64,
    /// Requested boundary token recomputation ratio (clamped into `[0.08, 0.15]` when `b_ssd >= 2`).
    pub requested_alpha_cb: f64,
    pub deltanet_footer: Option<DeltaNetFooterSummary>,
    pub vram_bw_gbs: f64,
    pub gpu_int4_gops: f64,
}

/// Result of [`HotCortexPort::stitch_cacheblend_boundary`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CacheBlendStitchReport {
    pub effective_alpha_cb: f64,
    pub deltanet_phase_restored: bool,
    pub stitched_recall: f64,
    pub gpu_cost_ms: f64,
}

/// Live hardware NVML P-state, power, and PCIe link telemetry (populated on `CudaDriverCortex`
/// when `libnvidia-ml.so.1` is present; `None` on `SimHotCortex` or NVML-less hosts).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveGpuTelemetry {
    pub pstate: u32,
    pub power_watts: f64,
    pub curr_pcie_gen: u8,
    pub curr_pcie_width: u8,
    pub max_pcie_gen: u8,
    pub max_pcie_width: u8,
}

/// Orthogonal single-port boundary for GPU hot-cortex execution (`docs/ETHOS.md` §3.2 & §3.5).
pub trait HotCortexPort {
    #[must_use]
    fn backend_kind(&self) -> CortexBackendKind;

    /// Runtime-discovered GPU capabilities (`cuDeviceGetAttribute` + `cuMemGetInfo_v2` on CUDA).
    #[must_use]
    fn device_caps(&self) -> &GpuDeviceCaps;

    /// Active manifest-driven pipeline geometry (`num_layers`, `layer_activation_bytes`).
    #[must_use]
    fn pipeline_config(&self) -> CortexPipelineConfig;

    /// Sample live NVML hardware telemetry when backed by a physical NVIDIA GPU.
    #[must_use]
    fn live_gpu_telemetry(&self) -> Option<LiveGpuTelemetry> {
        None
    }

    /// Query live free GPU VRAM bytes (`cuMemGetInfo_v2` on `CudaDriverCortex`,
    /// static `device_caps().free_vram_bytes` on `SimHotCortex`).
    #[must_use]
    fn query_free_vram_bytes(&mut self) -> u64 {
        self.device_caps().free_vram_bytes
    }

    #[must_use]
    fn num_layers(&self) -> usize {
        self.pipeline_config().num_layers
    }

    #[must_use]
    fn layer_activation_bytes(&self) -> usize {
        self.pipeline_config().layer_activation_bytes
    }

    #[must_use]
    fn power_state(&self) -> GpuPowerState;

    #[must_use]
    fn resident_vram_bytes(&self) -> u64;

    /// Live total byte count of currently allocated user `DeviceBufferId` buffers (`0` when all freed).
    #[must_use]
    fn allocated_device_bytes(&self) -> u64 {
        0
    }

    #[must_use]
    fn p0_kick_count(&self) -> u64;

    /// Advance the 2-Stage Desktop GPU Sleep FSM (`0` `D3cold` transitions while `scanout_active`).
    fn evaluate_power_transition(
        &mut self,
        idle_sec: f64,
        scanout_active: bool,
        deep_sleep_thresh_sec: f64,
    ) -> Result<PowerTransitionReport, CortexError>;

    /// Wake the hot cortex into `P0Active`, firing the mandatory 1-block PTX `P0` kick before
    /// DeepSleep bulk HtoD VRAM restoration (`E3` `P2 Gen2` link-trap mitigation).
    fn wake_p0_if_needed(&mut self) -> Result<WakeP0Report, CortexError>;

    /// Queue asynchronous `layer_activation_bytes` HtoD/DtoH layer activation DMA onto dual
    /// `CU_STREAM_NON_BLOCKING` streams without per-layer blocking synchronization (`0 B` heap alloc).
    fn submit_layer_activation_dma(
        &mut self,
        layer_idx: usize,
        host_act: &[u8],
    ) -> Result<(), CortexError>;

    /// Allocate a bounds-checked device buffer of `byte_len` bytes (`byte_len > 0`).
    fn alloc_device_buffer(&mut self, byte_len: usize) -> Result<DeviceBufferId, CortexError>;

    /// Synchronously upload `src` into `buffer_id` starting at `byte_offset`.
    fn upload_device_buffer(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CortexError>;

    /// Asynchronously upload `src` (`<= ASYNC_STAGING_SLOT_BYTES` = `16,384 B`) into `buffer_id`
    /// starting at `byte_offset` using the monotonic pinned staging ring (`0` stream syncs!).
    fn upload_device_buffer_async(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        src: &[u8],
        ring_slot: usize,
    ) -> Result<(), CortexError>;

    /// Bounds-check every `(buf_id, byte_off, min_len)` entry against live buffers (`0` forged
    /// raw pointers!) and asynchronously stage a `u64` device-pointer table into `dst_buf` at
    /// `dst_offset` via the monotonic pinned staging ring (`0` stream syncs!).
    fn stage_typed_ptr_table_async(
        &mut self,
        dst_buf: DeviceBufferId,
        dst_offset: usize,
        entries: &[(DeviceBufferId, usize, usize)],
        ring_slot: usize,
    ) -> Result<(), CortexError>;

    /// Synchronize pending stream work and download `dst.len()` bytes from `buffer_id` at `byte_offset`.
    fn download_device_buffer(
        &mut self,
        buffer_id: DeviceBufferId,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), CortexError>;

    /// Release a previously allocated [`DeviceBufferId`].
    fn free_device_buffer(&mut self, buffer_id: DeviceBufferId) -> Result<(), CortexError>;

    /// Register a `.ptx` or `.cubin` TensorCore module via `cuModuleLoadData` + `cuModuleGetFunction`.
    fn load_module_image(
        &mut self,
        module_id: &str,
        ptx_or_cubin: &[u8],
        entry_symbol: &str,
    ) -> Result<(), CortexError>;

    /// Queue a `0`-argument `.ptx`/`.cubin` kernel launch on the non-blocking pipeline stream.
    fn launch_module_kernel(&mut self, spec: &KernelLaunchSpec) -> Result<(), CortexError> {
        self.launch_kernel_with_args(spec, &[])
    }

    /// Queue a bounds-checked, parameterized `.ptx`/`.cubin` kernel launch (`0 B` heap allocation).
    fn launch_kernel_with_args(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError>;

    /// Synchronize the non-blocking dual-stream pipeline once at token boundary and copy DtoH outputs.
    fn sync_token_pipeline(
        &mut self,
        out_all_layers: &mut [u8],
    ) -> Result<PipelineSyncTelemetry, CortexError>;

    /// Restore `DeltaNet` footer state and recompute top `alpha_cb in [0.08, 0.15]` boundary tokens.
    fn stitch_cacheblend_boundary(
        &mut self,
        req: &CacheBlendStitchRequest,
    ) -> Result<CacheBlendStitchReport, CortexError>;

    /// Query `cuFuncGetAttribute` (or static `SimHotCortex` estimate) JIT attributes for `module_id`.
    fn query_kernel_jit_attr(&self, module_id: &str) -> Result<PtxKernelJitAttr, CortexError> {
        Err(CortexError::ModuleNotFound(module_id.to_string()))
    }

    /// Audit EVERY registered hot PTX kernel against Clause 21 hard gate (`local_size_bytes == 0`,
    /// `num_regs <= MAX_HOT_PTX_KERNEL_REGS (128)`, `max_threads_per_block > 0`).
    fn audit_hot_kernels_zero_spill(&self) -> Result<Vec<PtxKernelJitAttr>, CortexError> {
        Ok(Vec::new())
    }
}
