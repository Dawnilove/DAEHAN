// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Cross-crate telemetry, planar `RHT_INT8` Walsh-Hadamard KV constants, `0`-spill `<= 128`-reg
//! PTX JIT attribute gate, `SOL%` roofline metrics, online cost-ratio speculation width buckets,
//! OpenAI error codes, per-turn timings, and gateway health snapshots
//! (`#![forbid(unsafe_code)]`, `0` OS/FS/socket/FFI imports).

/// Canonical 512-bit signed Walsh-Hadamard diagonal mask shared across CPU (`saebyeok-core`),
/// GPU PTX (`saebyeok-cortex-gpu`), and numerical golden verification vectors.
pub const RHT_SIGN_MASK_512: [u64; 8] = [
    0x9E37_79B9_7F4A_7C15,
    0xBF58_476D_1CE4_E5B9,
    0x94D0_49BB_1331_11EB,
    0xD6E8_FEB8_6659_FD93,
    0xA5A3_5625_E79F_C31D,
    0x517C_C1B7_2722_0A95,
    0x2545_F491_4F6C_DD1D,
    0xC6BC_2796_92B5_C323,
];

/// Power-of-two head dimensions supported by planar `RHT_INT8` Walsh-Hadamard KV rotation.
pub const RHT_SUPPORTED_HEAD_DIMS: [usize; 4] = [64, 128, 256, 512];

/// Deterministic diagonal sign `S[index] in {-1.0, +1.0}` for `index in 0..512`.
///
/// Bit `1` maps to `-1.0`, bit `0` maps to `+1.0`.
#[must_use]
pub const fn rht_sign_f32(index: usize) -> f32 {
    assert!(index < 512, "rht_sign_f32 index out of range 0..512");
    if ((RHT_SIGN_MASK_512[index >> 6] >> (index & 63)) & 1) != 0 {
        -1.0
    } else {
        1.0
    }
}

/// Extreme-exponent prescale trigger (`f32::from_bits(0x7A00_0000)`): guards all `|x| >= 2^119`
/// (and `2^117..2^119`) so unnormalized 512-point butterfly sums stay strictly finite in `f32`.
pub const RHT_EXTREME_EXP_THRESHOLD_F32: f32 = f32::from_bits(0x7A00_0000);

/// Pre-butterfly scaling factor (`2^-9`) applied when `max(|x_i|) >= RHT_EXTREME_EXP_THRESHOLD_F32`.
pub const RHT_EXTREME_PRESCALE_F32: f32 = 1.0 / 512.0;

/// Post-butterfly scaling factor (`2^9`) paired with finite clamp after extreme-exponent prescaling.
pub const RHT_EXTREME_POSTSCALE_F32: f32 = 512.0;

/// Hard register ceiling per hot PTX kernel enforced by `cuFuncGetAttribute` zero-spill gate.
pub const MAX_HOT_PTX_KERNEL_REGS: u32 = 128;

/// Active KV-cache storage format (`RhtInt8` planar rotated `int8 + f32 scale` or `F32` fallback).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KvQuantMode {
    /// Planar 16B-aligned `int8[Slots][D]` + `f32[Slots]` scale rotated via `RHT_SIGN_MASK_512`.
    #[default]
    RhtInt8 = 1,
    /// Unquantized `f32[Slots][D]` reference / atomic fail-closed fallback mode.
    F32 = 2,
}

impl KvQuantMode {
    /// Parse canonical CLI/wire string (`"rht_int8"` or `"f32"`).
    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "rht_int8" => Ok(Self::RhtInt8),
            "f32" => Ok(Self::F32),
            other => Err(format!(
                "invalid kv_quant mode '{other}': expected 'rht_int8' or 'f32'"
            )),
        }
    }

    /// Canonical lowercase wire/CLI identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RhtInt8 => "rht_int8",
            Self::F32 => "f32",
        }
    }
}

/// CUDA JIT attributes queried via `cuFuncGetAttribute` for hot-path PTX modules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PtxKernelJitAttr {
    pub module_name: String,
    pub num_regs: u32,
    pub local_size_bytes: u32,
    pub shared_size_bytes: u32,
    pub max_threads_per_block: u32,
}

impl PtxKernelJitAttr {
    /// True iff the compiled kernel incurs `0 B` local spill, uses `<= 128` registers,
    /// and reports a valid positive block thread ceiling.
    #[must_use]
    pub const fn passes_zero_spill_gate(&self) -> bool {
        self.local_size_bytes == 0
            && self.num_regs <= MAX_HOT_PTX_KERNEL_REGS
            && self.max_threads_per_block > 0
    }
}

/// Speed-of-Light (`SOL%`) hardware roofline utilization snapshot for a kernel or turn.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SolPctReport {
    pub achieved_gbps: f64,
    pub peak_bw_gbps: f64,
    pub achieved_tflops: f64,
    pub peak_tflops: f64,
    pub bw_sol_pct: f64,
    pub compute_sol_pct: f64,
    pub effective_sol_pct: f64,
}

/// Compute bandwidth, compute, and effective roofline `SOL%` fail-closed (non-finite or
/// non-positive `elapsed_s` / peaks yield `0.0` instead of `NaN`/`Inf`).
#[must_use]
pub fn compute_sol_pct(
    bytes_moved: u64,
    flops: u64,
    elapsed_s: f64,
    peak_bw_gbps: f64,
    peak_tflops: f64,
) -> SolPctReport {
    let safe_peak_bw = if peak_bw_gbps.is_finite() && peak_bw_gbps > 0.0 {
        peak_bw_gbps
    } else {
        0.0
    };
    let safe_peak_tflops = if peak_tflops.is_finite() && peak_tflops > 0.0 {
        peak_tflops
    } else {
        0.0
    };
    if !elapsed_s.is_finite() || elapsed_s <= 0.0 {
        return SolPctReport {
            achieved_gbps: 0.0,
            peak_bw_gbps: safe_peak_bw,
            achieved_tflops: 0.0,
            peak_tflops: safe_peak_tflops,
            bw_sol_pct: 0.0,
            compute_sol_pct: 0.0,
            effective_sol_pct: 0.0,
        };
    }

    let raw_gbps = (bytes_moved as f64) / (elapsed_s * 1.0e9);
    let achieved_gbps = if raw_gbps.is_finite() && raw_gbps >= 0.0 {
        raw_gbps
    } else {
        0.0
    };
    let raw_tflops = (flops as f64) / (elapsed_s * 1.0e12);
    let achieved_tflops = if raw_tflops.is_finite() && raw_tflops >= 0.0 {
        raw_tflops
    } else {
        0.0
    };

    let bw_sol_pct = if safe_peak_bw > 0.0 {
        let pct = (achieved_gbps / safe_peak_bw) * 100.0;
        if pct.is_finite() && pct >= 0.0 {
            pct
        } else {
            0.0
        }
    } else {
        0.0
    };
    let compute_sol_pct = if safe_peak_tflops > 0.0 {
        let pct = (achieved_tflops / safe_peak_tflops) * 100.0;
        if pct.is_finite() && pct >= 0.0 {
            pct
        } else {
            0.0
        }
    } else {
        0.0
    };
    let effective_sol_pct = bw_sol_pct.max(compute_sol_pct);

    SolPctReport {
        achieved_gbps,
        peak_bw_gbps: safe_peak_bw,
        achieved_tflops,
        peak_tflops: safe_peak_tflops,
        bw_sol_pct,
        compute_sol_pct,
        effective_sol_pct,
    }
}

/// Online cost-ratio EMA speculation width buckets (`M in {1, 2, 4}`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SpecWidthBucket {
    #[default]
    M1 = 1,
    M2 = 2,
    M4 = 4,
}

impl SpecWidthBucket {
    /// Ordered canonical bucket slice (`[M1, M2, M4]`).
    pub const ALL: [Self; 3] = [Self::M1, Self::M2, Self::M4];

    /// Verification batch width `M in {1, 2, 4}`.
    #[must_use]
    pub const fn as_width(self) -> usize {
        self as usize
    }

    /// Dense array index `0..3` for EMA tables.
    #[must_use]
    pub const fn as_index(self) -> usize {
        match self {
            Self::M1 => 0,
            Self::M2 => 1,
            Self::M4 => 2,
        }
    }

    /// Reverse map from EMA table index (`0 => M1`, `1 => M2`, `2 => M4`, out-of-range => `M1`).
    #[must_use]
    pub const fn from_index(index: usize) -> Self {
        match index {
            0 => Self::M1,
            1 => Self::M2,
            2 => Self::M4,
            _ => Self::M1,
        }
    }
}

/// Canonical machine-readable `error.code` values emitted by `saebyeokctl serve-openai`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpenAiErrorCode {
    ContextLengthExceeded,
    CapacityExhausted,
    ModelNotFound,
    DaemonUnavailable,
    InvalidRequest,
    UnsupportedModality,
}

impl OpenAiErrorCode {
    /// Exact snake-case JSON `error.code` string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContextLengthExceeded => "context_length_exceeded",
            Self::CapacityExhausted => "capacity_exhausted",
            Self::ModelNotFound => "model_not_found",
            Self::DaemonUnavailable => "daemon_unavailable",
            Self::InvalidRequest => "invalid_request",
            Self::UnsupportedModality => "unsupported_modality",
        }
    }

    /// Canonical HTTP status code paired with this error code.
    #[must_use]
    pub const fn http_status(self) -> u16 {
        match self {
            Self::ContextLengthExceeded => 400,
            Self::CapacityExhausted => 503,
            Self::ModelNotFound => 404,
            Self::DaemonUnavailable => 503,
            Self::InvalidRequest => 400,
            Self::UnsupportedModality => 400,
        }
    }
}

/// Structured per-turn latency, throughput, speculation, cache, and `SOL%` telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TurnTimingsReport {
    pub ttft_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub spec_proposed: u32,
    pub spec_accepted: u32,
    pub gpu_hit_pct: f64,
    pub sol_pct: f64,
    pub cached_prompt_tokens: u32,
    pub reasoning_tokens: u32,
}

/// Gateway capacity, KV-headroom, active epoch, and graceful-drain snapshot for `GET /v1/health`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GatewayHealthSnapshot {
    pub ready: bool,
    pub draining: bool,
    pub free_slots: u32,
    pub total_slots: u32,
    pub kv_free_pct: f32,
    pub queued_requests: u32,
    pub generation_epoch: u64,
    pub kv_quant: KvQuantMode,
}
