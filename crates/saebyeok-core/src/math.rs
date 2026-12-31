// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure domain mathematics for `SAEBYEOK`:
//! - All `36` golden-vector kernels (`zipf_vram_hit_rate`, `retina_emission_fraction`,
//!   `endocrine_controller_step`, `colab_marginal_kl_distortion`, `nvme_flush_fraction`,
//!   `dhslab_layout_efficiency`, `cacheblend_stitching`, `gpu_sleep_power_fsm_step`).
//! - Canonical `silu_f32` and `SplitMix64` deterministic PRNG (`0` duplicate implementations).
//! - Scalar reference `1.65-bit` 64-entry VQ-LUT (`192 B` / `256`-weight cacheline-sympathetic blocks)
//!   and `1.58-bit` ternary sentinel LUT kernels (`0` unsafe, `0` OS I/O, `0` post-init heap alloc).

use saebyeok_contract::{EndocrineControlAction, GpuPowerState};

/// Canonical `Qwen/Qwen3.6-35B-A3B` routed parameter count (`32.2B` across `40L x 256E`).
pub const QWEN36_ROUTED_TOTAL_PARAMS: f64 = 32.2e9;
/// Canonical `Qwen/Qwen3.6-35B-A3B` total hybrid layer count (`30` DeltaNet + `10` Full Attention).
pub const QWEN36_NUM_LAYERS: u32 = 40;
/// Canonical `Qwen/Qwen3.6-35B-A3B` routed experts per layer.
pub const QWEN36_NUM_EXPERTS: u32 = 256;
/// `2 MiB` HugePage alignment in bytes.
pub const HUGEPAGE_BYTES_U64: u64 = 2 * 1024 * 1024;
/// `64 B` AVX-512 cacheline alignment in bytes.
pub const CACHELINE_BYTES_U64: u64 = 64;
/// Legacy kernel slab descriptor ceiling (`4096`), used in `dhslab_layout_efficiency` proof.
pub const DHSLAB_MAX_SLABS_CEILING: u64 = 4096;
/// Per-layer `ExpertSubSlice` table size (`256 * 32 B = 8,192 B`).
pub const DHSLAB02_DESC_TABLE_BYTES: u64 = 256 * 32;
/// Per-layer `PleLookupPort` reserved landmark slot (`640 KiB`).
pub const DHSLAB02_PLE_SLOT_BYTES: u64 = 640 * 1024;

/// Number of `6-bit` (`1.65-bit/weight`) indices packed per `192 B` VQ block (`4 x 64`).
pub const VQ165_BLOCK_WEIGHTS: usize = 256;
/// Byte size of one `256`-weight `1.65-bit` VQ block (`3 x 64 B = 192 B`, `64 B`-aligned).
pub const VQ165_BLOCK_BYTES: usize = 192;

/// Packed 2-bit ternary code for weight `0`.
pub const TRIT_ZERO: u8 = 0b00;
/// Packed 2-bit ternary code for weight `+1`.
pub const TRIT_POS1: u8 = 0b01;
/// Packed 2-bit ternary code for weight `-1`.
pub const TRIT_NEG1: u8 = 0b10;
/// Reserved 2-bit ternary code deterministically normalized to `0`.
pub const TRIT_RESERVED: u8 = 0b11;

// Precomputed offline Colab marginal-KL convex slope thresholds (`0` runtime `exp()` in 10ms ticks!).
const ENDOCRINE_DK3: f64 = 0.076_149_034_131_512_4;
const ENDOCRINE_DK4: f64 = 0.043_934_170_802_833_28;
const ENDOCRINE_DK5: f64 = 0.025_347_811_513_918_58;
const ENDOCRINE_DK6: f64 = 0.014_624_415_046_515_64;
const ENDOCRINE_DK7: f64 = 0.008_437_553_488_012_736;

const ENDOCRINE_DB1: f64 = 0.033_024_670_816_344_026;
const ENDOCRINE_DB2: f64 = 0.016_540_014_669_133_32;
const ENDOCRINE_DB4: f64 = 0.006_333_053_950_735_163;

const ENDOCRINE_DT1: f64 = (0.16 / 1.15) * 0.65;
const ENDOCRINE_DT2: f64 = 0.16;
const ENDOCRINE_DT3: f64 = (0.16 / 1.15) * 1.55;

#[inline]
const fn align_up_u64(byte_count: u64, align: u64) -> u64 {
    let rem = byte_count % align;
    if rem == 0 {
        byte_count
    } else {
        byte_count + align - rem
    }
}

#[inline]
fn quantize_f32_as_f64(v: f64) -> f64 {
    f64::from(v as f32)
}

// ============================================================================
// SAEBYEOK v3.1+ Golden-Vector Mathematical Kernels (36 Vectors) & Shared Primitives
// ============================================================================

/// Finite-guarded SiLU (`x / (1 + exp(-x))`), saturating cleanly on `|x| >= 40` and returning `0.0` on `NaN`/`Inf`.
#[inline]
#[must_use]
pub fn silu_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    if x >= 40.0 {
        return x;
    }
    if x <= -40.0 {
        return 0.0;
    }
    x / (1.0 + (-x).exp())
}

/// Canonical deterministic `SplitMix64` PRNG shared across `vision`, `forward_oracle`, and `pointer_motion`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_unit_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform `f32` in `[-scale, +scale]`.
    #[inline]
    pub fn next_signed_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    #[must_use]
    pub fn fill_signed(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_signed_f32(scale)).collect()
    }

    #[must_use]
    pub fn fill_matrix(&mut self, len: usize, scale: f32) -> Vec<f32> {
        self.fill_signed(len, scale)
    }

    #[must_use]
    pub fn fill_around(&mut self, len: usize, center: f32, half_span: f32) -> Vec<f32> {
        (0..len)
            .map(|_| center + self.next_signed_f32(half_span))
            .collect()
    }
}

/// Physical memory & slab-count metrics returned by [`dhslab_layout_efficiency`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DhslabLayoutEfficiency {
    pub layout_version: u32,
    pub total_slabs: u64,
    pub max_slabs_overflow: u32,
    pub allocated_gb: f64,
    pub useful_gb: f64,
    pub padding_ratio: f64,
    pub cluster_cohesion_rho: f64,
}

/// Exact physical memory & slab-count model comparing 1-expert-per-slab (`v1`), `DHSLAB02` `40L`
/// `2 MiB` SuperSlabs (`v2`, `< 0.5%` padding, `rho = 0.97`), and `4 KB` non-SuperSlab OS pages (`v0`).
#[must_use]
pub fn dhslab_layout_efficiency(
    cold_experts_per_layer: f64,
    bits_per_weight: f64,
    layout_version: u32,
    num_layers: u32,
) -> DhslabLayoutEfficiency {
    let n_cold: u64 = if !cold_experts_per_layer.is_finite() {
        147
    } else {
        (cold_experts_per_layer.round() as i64).clamp(1, i64::from(QWEN36_NUM_EXPERTS)) as u64
    };
    let bpw = if !bits_per_weight.is_finite() {
        1.65
    } else {
        bits_per_weight.clamp(1.0, 16.0)
    };
    let layers = u64::from(num_layers.clamp(1, 128));

    let expert_params =
        QWEN36_ROUTED_TOTAL_PARAMS / (f64::from(QWEN36_NUM_LAYERS) * f64::from(QWEN36_NUM_EXPERTS));
    let raw_expert_bytes = expert_params * (bpw / 8.0);
    let raw_expert_int = raw_expert_bytes.ceil() as u64;

    let (total_slabs, allocated_bytes, useful_bytes, rho) = if layout_version == 1 {
        let total = layers * n_cold;
        let per_slab_alloc = align_up_u64(raw_expert_int, HUGEPAGE_BYTES_U64);
        let alloc = total * per_slab_alloc;
        let useful = (total as f64) * raw_expert_bytes;
        (total, alloc, useful, 0.91)
    } else if layout_version == 2 {
        let total = layers;
        let subslice_bytes = align_up_u64(raw_expert_int, CACHELINE_BYTES_U64);
        let layer_struct_bytes =
            DHSLAB02_DESC_TABLE_BYTES + DHSLAB02_PLE_SLOT_BYTES + n_cold * subslice_bytes;
        let per_layer_alloc = align_up_u64(layer_struct_bytes, HUGEPAGE_BYTES_U64);
        let alloc = layers * per_layer_alloc;
        let useful = (layers as f64)
            * ((DHSLAB02_DESC_TABLE_BYTES + DHSLAB02_PLE_SLOT_BYTES) as f64
                + (n_cold as f64) * raw_expert_bytes);
        (total, alloc, useful, 0.97)
    } else {
        let total = layers * n_cold;
        let per_exp_4kb = align_up_u64(raw_expert_int, 4096);
        let alloc = total * per_exp_4kb;
        let useful = (total as f64) * raw_expert_bytes;
        let r = if bpw <= 2.2 { 0.78 } else { 0.72 };
        (total, alloc, useful, r)
    };

    let padding_bytes = ((allocated_bytes as f64) - useful_bytes).max(0.0);
    let padding_ratio = padding_bytes / (allocated_bytes as f64).max(1.0);

    DhslabLayoutEfficiency {
        layout_version,
        total_slabs,
        max_slabs_overflow: u32::from(total_slabs > DHSLAB_MAX_SLABS_CEILING),
        allocated_gb: (allocated_bytes as f64) / 1e9,
        useful_gb: useful_bytes / 1e9,
        padding_ratio,
        cluster_cohesion_rho: rho,
    }
}

/// Zipfian hot-expert VRAM capture probability in `[0.0, 1.0]` with topic-shift transient drop.
#[must_use]
pub fn zipf_vram_hit_rate(
    vram_expert_frac: f64,
    zipf_s: f64,
    topic_shift_penalty: f64,
    num_experts: u32,
) -> f64 {
    let f = if vram_expert_frac.is_finite() {
        vram_expert_frac.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if f <= 0.0 {
        return 0.0;
    }
    let n_exp = if num_experts < 2 {
        2.0
    } else {
        f64::from(num_experts)
    };
    let s = if zipf_s.is_finite() {
        zipf_s.clamp(0.2, 1.5)
    } else {
        0.96
    };
    let base_hit = if (1.0 - s).abs() < 1e-4 {
        (1.0 + (n_exp - 1.0) * f).ln() / n_exp.ln()
    } else {
        let one_minus_s = 1.0 - s;
        let num = (1.0 + (n_exp - 1.0) * f).powf(one_minus_s) - 1.0;
        let den = n_exp.powf(one_minus_s) - 1.0;
        num / den
    };
    let shift = if topic_shift_penalty.is_finite() {
        topic_shift_penalty.clamp(0.0, 0.8)
    } else {
        0.0
    };
    (base_hit * (1.0 - shift)).clamp(0.0, 1.0)
}

/// Foveated predictive-coding `DMA-BUF` sensory emission fraction in `[0.0, 1.0]`.
#[must_use]
pub fn retina_emission_fraction(tau_ret: f64, motion_innovation: f64, fovea_frac: f64) -> f64 {
    if !(tau_ret.is_finite() && motion_innovation.is_finite() && fovea_frac.is_finite()) {
        return 0.08;
    }
    if tau_ret <= 1e-6 {
        return 1.0;
    }
    let tau = tau_ret.min(1.0);
    let motion = motion_innovation.clamp(0.0, 1.5);
    let fov = fovea_frac.clamp(0.0, 1.0);
    let ratio = motion / tau.max(1e-4);
    let peripheral = 1.0 / (1.0 + (-5.0 * (ratio - 1.0)).exp());
    (fov + (1.0 - fov) * peripheral).clamp(0.0, 1.0)
}

/// Hardware-agnostic frozen-cortex normalized marginal KL distortion map.
#[must_use]
pub fn colab_marginal_kl_distortion(
    k_active: f64,
    b_ssd: f64,
    tau_ret: f64,
    xi_difficulty: f64,
) -> f64 {
    if !(k_active.is_finite()
        && b_ssd.is_finite()
        && tau_ret.is_finite()
        && xi_difficulty.is_finite())
    {
        return 0.5;
    }
    let k = k_active.clamp(3.0, 8.0);
    let b = b_ssd.clamp(0.0, 8.0);
    let tau = tau_ret.clamp(0.0, 1.0);
    let xi = xi_difficulty.clamp(0.1, 3.0);
    xi * (0.18 * (-0.55 * (k - 3.0)).exp() + 0.14 * (-0.48 * b).exp() + 0.16 * (tau * tau))
}

/// `O(1)` 7-threshold Lyapunov Drift-Plus-Penalty endocrine controller + Brainstem Hard Clamp.
///
/// Executes **`0` loops, `0` `exp()`, and `0 B` heap allocation** per `10 ms` tick (`< 2 us`).
/// Any non-finite input, `psi_mem_pct >= 25.0`, or `vram_util >= 0.98` unconditionally clamps
/// output to [`EndocrineControlAction::BRAINSTEM_CLAMP`] `(3, 1, 0.85, 0)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn endocrine_controller_step(
    xi_est: f64,
    q_vram: f64,
    q_bus: f64,
    q_dram: f64,
    q_tbw: f64,
    psi_mem_pct: f64,
    vram_util: f64,
    v_weight: f64,
    quantize_f32: bool,
) -> EndocrineControlAction {
    if !(xi_est.is_finite()
        && q_vram.is_finite()
        && q_bus.is_finite()
        && q_dram.is_finite()
        && q_tbw.is_finite()
        && psi_mem_pct.is_finite()
        && vram_util.is_finite()
        && v_weight.is_finite())
    {
        return EndocrineControlAction::BRAINSTEM_CLAMP;
    }
    if psi_mem_pct >= 25.0 || vram_util >= 0.98 {
        return EndocrineControlAction::BRAINSTEM_CLAMP;
    }

    let (qv, qb, qd, qt, vx) = if quantize_f32 {
        let xi = quantize_f32_as_f64(xi_est).clamp(0.2, 2.5);
        let qv = quantize_f32_as_f64(q_vram).clamp(0.0, 1e6);
        let qb = quantize_f32_as_f64(q_bus).clamp(0.0, 1e6);
        let qd = quantize_f32_as_f64(q_dram).clamp(0.0, 1e6);
        let qt = quantize_f32_as_f64(q_tbw).clamp(0.0, 1e6);
        let vx = quantize_f32_as_f64(v_weight).max(1.0) * xi;
        (qv, qb, qd, qt, vx)
    } else {
        let xi = xi_est.clamp(0.2, 2.5);
        let qv = q_vram.max(0.0);
        let qb = q_bus.max(0.0);
        let qd = q_dram.max(0.0);
        let qt = q_tbw.max(0.0);
        let vx = v_weight.max(1.0) * xi;
        (qv, qb, qd, qt, vx)
    };

    let inv_vx = 1.0 / vx;

    // 3 comparisons -> exact optimal top-k* in {3, 4, 5, 6, 7, 8}
    let rk = (0.06 * qv + 0.22 * qd) * inv_vx;
    let k_active = if rk >= ENDOCRINE_DK5 {
        if rk >= ENDOCRINE_DK3 {
            3
        } else if rk >= ENDOCRINE_DK4 {
            4
        } else {
            5
        }
    } else if rk >= ENDOCRINE_DK6 {
        6
    } else if rk >= ENDOCRINE_DK7 {
        7
    } else {
        8
    };

    // 2 comparisons -> exact optimal NVMe prefetch slab count B_ssd* in {1, 2, 4, 6}
    let rb = (0.08 * qv + 0.18 * qb) * inv_vx;
    let b_ssd = if rb >= ENDOCRINE_DB2 {
        if rb >= ENDOCRINE_DB1 {
            1
        } else {
            2
        }
    } else if rb >= ENDOCRINE_DB4 {
        4
    } else {
        6
    };

    // 2 comparisons -> exact optimal retina innovation gate tau_ret* in {0.20, 0.45, 0.70, 0.85}
    let rt = qb * inv_vx;
    let tau_ret = if rt <= ENDOCRINE_DT2 {
        if rt <= ENDOCRINE_DT1 {
            0.20
        } else {
            0.45
        }
    } else if rt <= ENDOCRINE_DT3 {
        0.70
    } else {
        0.85
    };

    let sleep_flush_ok = u32::from(qt < 4.0 && qb < 3.5 && psi_mem_pct < 8.0);

    EndocrineControlAction {
        k_active,
        b_ssd,
        tau_ret,
        sleep_flush_ok,
    }
}

/// Zero-allocation 4-Queue Lyapunov virtual deficit state `(Q_vram, Q_bus, Q_dram, Q_tbw)`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LyapunovDeficitQueues {
    pub q_vram: f64,
    pub q_bus: f64,
    pub q_dram: f64,
    pub q_tbw: f64,
}

impl LyapunovDeficitQueues {
    /// Update `Q_r(t+1) = max(0, Q_r(t) + c_r(u_t) - C_r(t))` in place with zero allocation.
    pub fn update_tick(
        &mut self,
        action: &EndocrineControlAction,
        cap_vram: f64,
        cap_bus: f64,
        cap_dram: f64,
        cap_tbw: f64,
        write_demand_gb: f64,
    ) {
        let k = f64::from(action.k_active);
        let b = f64::from(action.b_ssd);
        let tau = action.tau_ret.clamp(0.0, 1.0);
        let cost_vram = 0.06 * k + 0.08 * b;
        let cost_bus = 0.18 * b + 1.15 * (1.0 - tau);
        let cost_dram = 0.22 * k;
        let cost_tbw = if write_demand_gb.is_finite() {
            write_demand_gb.max(0.0)
        } else {
            0.0
        };

        self.q_vram = (self.q_vram + cost_vram - cap_vram.max(0.0)).clamp(0.0, 1e6);
        self.q_bus = (self.q_bus + cost_bus - cap_bus.max(0.0)).clamp(0.0, 1e6);
        self.q_dram = (self.q_dram + cost_dram - cap_dram.max(0.0)).clamp(0.0, 1e6);
        self.q_tbw = (self.q_tbw + cost_tbw - cap_tbw.max(0.0)).clamp(0.0, 1e6);
    }
}

/// Smooth monotone sleep-consolidation NVMe flush gating in `[0.0, 1.0]` (nonincreasing in `q_tbw`).
#[must_use]
pub fn nvme_flush_fraction(q_tbw: f64, psi_mem_pct: f64) -> f64 {
    if !(q_tbw.is_finite() && psi_mem_pct.is_finite()) {
        return 0.0;
    }
    let qt = q_tbw.clamp(0.0, 100.0);
    let pm = psi_mem_pct.clamp(0.0, 100.0);
    1.0 / (1.0 + (1.2 * (qt - 3.5) + 0.35 * (pm - 5.0).max(0.0)).exp())
}

/// Combined `CacheBlend` discontinuous-KV recall and GPU boundary recomputation cost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CacheBlendMetrics {
    pub stitched_recall: f64,
    pub gpu_cost_ms: f64,
}

/// Discontinuous NVMe KV recall in `[0.05, 1.0]` with `CacheBlend` selective boundary stitching.
#[must_use]
pub fn cacheblend_stitched_recall(b_ssd: f64, discont_severity: f64, alpha_cb: f64) -> f64 {
    if !(b_ssd.is_finite() && discont_severity.is_finite() && alpha_cb.is_finite()) {
        return 0.80;
    }
    let b = b_ssd.clamp(0.0, 12.0);
    let sev = discont_severity.clamp(0.0, 1.0);
    let alpha = alpha_cb.clamp(0.0, 0.25);

    let r_base = 1.0 - 0.18 * (-0.55 * b).exp();
    let b_eff = b.max(1.0);
    let delta_r_disc = 0.16 * sev * (1.0 - (1.0 / b_eff));
    let residual_loss = delta_r_disc * (-28.0 * alpha).exp();
    (r_base - residual_loss).clamp(0.05, 1.0)
}

/// Exact GPU HBM + TensorCore latency (`ms`) for `CacheBlend` selective boundary recomputation.
#[must_use]
pub fn cacheblend_gpu_cost_ms(
    b_ssd: f64,
    alpha_cb: f64,
    vram_bw_gbs: f64,
    gpu_int4_gops: f64,
) -> f64 {
    if !(b_ssd.is_finite()
        && alpha_cb.is_finite()
        && vram_bw_gbs.is_finite()
        && gpu_int4_gops.is_finite())
    {
        return 0.0;
    }
    let b = b_ssd.clamp(0.0, 12.0);
    let alpha = alpha_cb.clamp(0.0, 0.25);
    let bw = vram_bw_gbs.max(50.0);
    let gops = gpu_int4_gops.max(5_000.0);
    if b <= 1.0 || alpha <= 1e-9 {
        return 0.0;
    }
    alpha * b * ((180.0 / bw) + (52_000.0 / gops))
}

/// Evaluate both `stitched_recall` and `gpu_cost_ms` for a `CacheBlend` boundary-stitching pass.
#[must_use]
pub fn cacheblend_stitching(
    b_ssd: f64,
    discont_severity: f64,
    alpha_cb: f64,
    vram_bw_gbs: f64,
    gpu_int4_gops: f64,
) -> CacheBlendMetrics {
    CacheBlendMetrics {
        stitched_recall: cacheblend_stitched_recall(b_ssd, discont_severity, alpha_cb),
        gpu_cost_ms: cacheblend_gpu_cost_ms(b_ssd, alpha_cb, vram_bw_gbs, gpu_int4_gops),
    }
}

/// Deterministic 2-Stage Desktop GPU Sleep Power FSM transition output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuSleepFsmDecision {
    pub state: GpuPowerState,
    pub idle_watts: f64,
    pub wake_latency_ms: f64,
    pub vram_reload_gb: f64,
}

/// 2-Stage Desktop GPU Sleep Power FSM calibrated to `saebyeok-4070s` defaults
/// (`vram = 10.8 GiB`, `pcie = 25.0 GB/s`, `P0 = 52.0 W`, `P8 = 15.13 W`, `DeepSleep = 1.20 W`).
///
/// Enforces **`0` `DeepSleep` (`D3cold`) transitions whenever `scanout_active != 0`**.
#[must_use]
pub fn gpu_sleep_power_fsm_step(
    idle_sec: f64,
    scanout_active: u32,
    deep_sleep_thresh_sec: f64,
) -> GpuSleepFsmDecision {
    gpu_sleep_power_fsm_step_with_params(
        idle_sec,
        scanout_active,
        deep_sleep_thresh_sec,
        10.8,
        25.0,
        52.0,
        15.13,
        1.20,
    )
}

/// Parameterized 2-Stage Desktop GPU Sleep Power FSM across arbitrary host hardware profiles.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn gpu_sleep_power_fsm_step_with_params(
    idle_sec: f64,
    scanout_active: u32,
    deep_sleep_thresh_sec: f64,
    vram_loaded_gb: f64,
    pcie_bw_gbs: f64,
    p0_watts: f64,
    p8_watts: f64,
    deep_sleep_watts: f64,
) -> GpuSleepFsmDecision {
    let p8_w = if p8_watts.is_finite() {
        p8_watts.max(1.0)
    } else {
        15.13
    };
    if !(idle_sec.is_finite() && deep_sleep_thresh_sec.is_finite()) {
        return GpuSleepFsmDecision {
            state: GpuPowerState::P8LightSleep,
            idle_watts: p8_w,
            wake_latency_ms: 1.65,
            vram_reload_gb: 0.0,
        };
    }

    let idle = idle_sec.max(0.0);
    let thresh = deep_sleep_thresh_sec.clamp(10.0, 86_400.0);
    let p0_w = if p0_watts.is_finite() {
        p0_watts.max(p8_w)
    } else {
        52.0
    };
    let ds_w = if deep_sleep_watts.is_finite() {
        deep_sleep_watts.clamp(0.1, p8_w)
    } else {
        1.20
    };
    let vram_gb = if vram_loaded_gb.is_finite() {
        vram_loaded_gb.clamp(0.0, 64.0)
    } else {
        10.8
    };
    let pcie_bw = if pcie_bw_gbs.is_finite() {
        pcie_bw_gbs.clamp(4.0, 128.0)
    } else {
        25.0
    };

    if idle <= 0.05 {
        return GpuSleepFsmDecision {
            state: GpuPowerState::P0Active,
            idle_watts: p0_w,
            wake_latency_ms: 0.0,
            vram_reload_gb: 0.0,
        };
    }
    if scanout_active != 0 || idle < thresh {
        return GpuSleepFsmDecision {
            state: GpuPowerState::P8LightSleep,
            idle_watts: p8_w,
            wake_latency_ms: 1.65,
            vram_reload_gb: 0.0,
        };
    }
    let reload_ms = (vram_gb / pcie_bw) * 1000.0 + 35.0;
    GpuSleepFsmDecision {
        state: GpuPowerState::DeepSleep,
        idle_watts: ds_w,
        wake_latency_ms: reload_ms,
        vram_reload_gb: vram_gb,
    }
}

// ============================================================================
// Scalar Reference 1.65-bit 64-Entry VQ-LUT Kernel (192 B = 256 Weights)
// ============================================================================

/// Packed byte count per row of `cols` weights in canonical `192 B` (`256`-weight) `1.65-bit` VQ format.
#[must_use]
pub const fn vq165_packed_row_bytes(cols: usize) -> usize {
    cols.div_ceil(VQ165_BLOCK_WEIGHTS) * VQ165_BLOCK_BYTES
}

/// Pack `cols` `6-bit` VQ codebook indices (`0..63`) into canonical `192 B` (`3 x 64 B`) blocks.
///
/// Layout per `192 B` block (`256` weights, zero cross-byte shift bleed in `AVX2` & `AVX-512`):
/// - `b0[lane]` (`0..64`): `(c0 & 0x3F) | ((c1 & 0x03) << 6)` (`c0 = col[lane]`, `c1 = col[64 + lane]`)
/// - `b1[lane]` (`64..128`): `((c1 >> 2) & 0x0F) | ((c2 & 0x0F) << 4)` (`c2 = col[128 + lane]`)
/// - `b2[lane]` (`128..192`): `((c2 >> 4) & 0x03) | ((c3 & 0x3F) << 2)` (`c3 = col[192 + lane]`)
pub fn vq165_pack_row_into(indices_6bit: &[u8], cols: usize, out_blocks: &mut [u8]) -> usize {
    let needed = vq165_packed_row_bytes(cols);
    assert!(
        indices_6bit.len() >= cols,
        "vq165_pack_row_into: indices_6bit too small"
    );
    assert!(
        out_blocks.len() >= needed,
        "vq165_pack_row_into: out_blocks too small ({} < {needed})",
        out_blocks.len()
    );
    out_blocks[..needed].fill(0);

    let num_blocks = cols.div_ceil(VQ165_BLOCK_WEIGHTS);
    for blk in 0..num_blocks {
        let col_base = blk * VQ165_BLOCK_WEIGHTS;
        let out_base = blk * VQ165_BLOCK_BYTES;
        for lane in 0..64 {
            let c0 = if col_base + lane < cols {
                indices_6bit[col_base + lane] & 0x3F
            } else {
                0
            };
            let c1 = if col_base + 64 + lane < cols {
                indices_6bit[col_base + 64 + lane] & 0x3F
            } else {
                0
            };
            let c2 = if col_base + 128 + lane < cols {
                indices_6bit[col_base + 128 + lane] & 0x3F
            } else {
                0
            };
            let c3 = if col_base + 192 + lane < cols {
                indices_6bit[col_base + 192 + lane] & 0x3F
            } else {
                0
            };

            out_blocks[out_base + lane] = c0 | ((c1 & 0x03) << 6);
            out_blocks[out_base + 64 + lane] = ((c1 >> 2) & 0x0F) | ((c2 & 0x0F) << 4);
            out_blocks[out_base + 128 + lane] = ((c2 >> 4) & 0x03) | (c3 << 2);
        }
    }
    needed
}

/// Unpack `cols` `6-bit` VQ codebook indices from canonical `192 B` blocks into `out_indices`.
pub fn vq165_unpack_row_into(packed_blocks: &[u8], cols: usize, out_indices: &mut [u8]) {
    let needed = vq165_packed_row_bytes(cols);
    assert!(
        packed_blocks.len() >= needed,
        "vq165_unpack_row_into: packed_blocks too small"
    );
    assert!(
        out_indices.len() >= cols,
        "vq165_unpack_row_into: out_indices too small"
    );

    let num_blocks = cols.div_ceil(VQ165_BLOCK_WEIGHTS);
    for blk in 0..num_blocks {
        let col_base = blk * VQ165_BLOCK_WEIGHTS;
        let in_base = blk * VQ165_BLOCK_BYTES;
        for lane in 0..64 {
            let b0 = packed_blocks[in_base + lane];
            let b1 = packed_blocks[in_base + 64 + lane];
            let b2 = packed_blocks[in_base + 128 + lane];

            let c0 = b0 & 0x3F;
            let c1 = ((b0 >> 6) & 0x03) | ((b1 << 2) & 0x3C);
            let c2 = ((b1 >> 4) & 0x0F) | ((b2 << 4) & 0x30);
            let c3 = (b2 >> 2) & 0x3F;

            if col_base + lane < cols {
                out_indices[col_base + lane] = c0;
            }
            if col_base + 64 + lane < cols {
                out_indices[col_base + 64 + lane] = c1;
            }
            if col_base + 128 + lane < cols {
                out_indices[col_base + 128 + lane] = c2;
            }
            if col_base + 192 + lane < cols {
                out_indices[col_base + 192 + lane] = c3;
            }
        }
    }
}

/// Exact overflow-safe scalar `1.65-bit` 64-entry VQ-LUT single-row dot product in `i32`.
///
/// Bit-exact oracle for `AVX-512 VBMI+VNNI` (`vpermb + vpdpbusd`) and `AVX2` (`vpshufb + vpmaddubsw`).
#[must_use]
pub fn vq165_dot_packed_scalar_i32(
    packed_row: &[u8],
    codebook_64: &[i8; 64],
    activations_i8: &[i8],
) -> i32 {
    let cols = activations_i8.len();
    if cols == 0 {
        return 0;
    }
    let num_blocks = cols.div_ceil(VQ165_BLOCK_WEIGHTS);
    let avail_blocks = packed_row.len() / VQ165_BLOCK_BYTES;
    let blocks = num_blocks.min(avail_blocks);
    let full_blocks = (cols / VQ165_BLOCK_WEIGHTS).min(blocks);

    let mut acc: i32 = 0;
    for blk in 0..full_blocks {
        let col_base = blk * VQ165_BLOCK_WEIGHTS;
        let in_base = blk * VQ165_BLOCK_BYTES;
        let p_blk = &packed_row[in_base..in_base + VQ165_BLOCK_BYTES];
        let a_blk = &activations_i8[col_base..col_base + VQ165_BLOCK_WEIGHTS];
        for lane in 0..64 {
            let b0 = p_blk[lane];
            let b1 = p_blk[64 + lane];
            let b2 = p_blk[128 + lane];

            let c0 = (b0 & 0x3F) as usize;
            let c1 = (((b0 >> 6) & 0x03) | ((b1 << 2) & 0x3C)) as usize;
            let c2 = (((b1 >> 4) & 0x0F) | ((b2 << 4) & 0x30)) as usize;
            let c3 = ((b2 >> 2) & 0x3F) as usize;

            let s0 = i32::from(codebook_64[c0]) * i32::from(a_blk[lane]);
            let s1 = i32::from(codebook_64[c1]) * i32::from(a_blk[64 + lane]);
            let s2 = i32::from(codebook_64[c2]) * i32::from(a_blk[128 + lane]);
            let s3 = i32::from(codebook_64[c3]) * i32::from(a_blk[192 + lane]);
            acc = acc.wrapping_add(s0 + s1 + s2 + s3);
        }
    }

    for blk in full_blocks..blocks {
        let col_base = blk * VQ165_BLOCK_WEIGHTS;
        let in_base = blk * VQ165_BLOCK_BYTES;
        for lane in 0..64 {
            let b0 = packed_row[in_base + lane];
            let b1 = packed_row[in_base + 64 + lane];
            let b2 = packed_row[in_base + 128 + lane];

            let c0 = (b0 & 0x3F) as usize;
            let c1 = (((b0 >> 6) & 0x03) | ((b1 << 2) & 0x3C)) as usize;
            let c2 = (((b1 >> 4) & 0x0F) | ((b2 << 4) & 0x30)) as usize;
            let c3 = ((b2 >> 2) & 0x3F) as usize;

            if col_base + lane < cols {
                acc = acc.wrapping_add(
                    i32::from(codebook_64[c0]) * i32::from(activations_i8[col_base + lane]),
                );
            }
            if col_base + 64 + lane < cols {
                acc = acc.wrapping_add(
                    i32::from(codebook_64[c1]) * i32::from(activations_i8[col_base + 64 + lane]),
                );
            }
            if col_base + 128 + lane < cols {
                acc = acc.wrapping_add(
                    i32::from(codebook_64[c2]) * i32::from(activations_i8[col_base + 128 + lane]),
                );
            }
            if col_base + 192 + lane < cols {
                acc = acc.wrapping_add(
                    i32::from(codebook_64[c3]) * i32::from(activations_i8[col_base + 192 + lane]),
                );
            }
        }
    }
    acc
}

/// Zero-allocation scalar `1.65-bit` 64-entry VQ-LUT GEMV producing scaled `f32` outputs.
#[allow(clippy::too_many_arguments)]
pub fn vq165_gemv_scalar_f32(
    packed_matrix: &[u8],
    codebook_64: &[i8; 64],
    row_scales: &[f32],
    act_scale: f32,
    activations_i8: &[i8],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) {
    let row_bytes = vq165_packed_row_bytes(cols);
    let max_rows = rows.min(out_f32.len());
    let safe_act_scale = if act_scale.is_finite() {
        act_scale
    } else {
        0.0
    };
    let act_slice = &activations_i8[..cols.min(activations_i8.len())];

    for (r, out_slot) in out_f32.iter_mut().enumerate().take(max_rows) {
        let Some(r_off) = r.checked_mul(row_bytes) else {
            *out_slot = 0.0;
            continue;
        };
        let Some(r_end) = r_off.checked_add(row_bytes) else {
            *out_slot = 0.0;
            continue;
        };
        if r_end > packed_matrix.len() {
            *out_slot = 0.0;
            continue;
        }
        let dot = vq165_dot_packed_scalar_i32(
            &packed_matrix[r_off..r_end],
            codebook_64,
            act_slice,
        );
        let r_scale = row_scales
            .get(r)
            .copied()
            .filter(|s| s.is_finite())
            .unwrap_or(1.0);
        *out_slot = (dot as f32) * r_scale * safe_act_scale;
    }
}

// ============================================================================
// Retained Roofline / PSI / L3 Sentinel & 1.58-bit Ternary Kernels
// ============================================================================

/// Exact Poisson-clustered OS page touch fraction in `[0.0, 1.0]`.
#[must_use]
pub fn page_read_fraction(active_prob: f64, rows_per_page: f64, cluster_cohesion: f64) -> f64 {
    let p = if active_prob.is_nan() {
        1.0
    } else {
        active_prob.clamp(0.0, 1.0)
    };
    let rho = if cluster_cohesion.is_nan() {
        0.0
    } else {
        cluster_cohesion.clamp(0.0, 1.0)
    };
    let r = if !rows_per_page.is_finite() || rows_per_page <= 0.0 {
        1.0
    } else {
        rows_per_page
    };
    let m_eff = 1.0 + (1.0 - rho) * (r - 1.0).max(0.0);
    if p >= 1.0 {
        return 1.0;
    }
    if p <= 0.0 {
        return 0.0;
    }
    (1.0 - (m_eff * (1.0 - p).ln()).exp()).clamp(0.0, 1.0)
}

/// Hardware L3 cache budgeter enforcing `sentinel_1_58b + hot_index <= floor(eta * l3_bytes)`.
#[must_use]
pub fn l3_budget_clamp(l3_bytes: u64, req_draft: u64, req_hot: u64, eta: f64) -> [u64; 2] {
    let eta_clamped = if eta.is_finite() {
        eta.clamp(0.05, 1.0)
    } else {
        0.35
    };
    let budget = (eta_clamped * (l3_bytes as f64)).floor().max(0.0) as u64;
    let total_req = u128::from(req_draft) + u128::from(req_hot);
    if total_req <= u128::from(budget) || total_req == 0 {
        return [req_draft, req_hot];
    }
    let clamped_d = ((u128::from(req_draft) * u128::from(budget)) / total_req) as u64;
    let clamped_h = req_hot.min(budget.saturating_sub(clamped_d));
    [clamped_d, clamped_h]
}

/// Non-double-counted L3 capacity spillover penalty `Delta_L3` (`ms/pass`).
#[must_use]
pub fn l3_spill_ms(
    draft_bytes: f64,
    hot_bytes: f64,
    l3_bytes: f64,
    dram_bw_gbs: f64,
    l3_bw_gbs: f64,
    k_nodes: u32,
    eta: f64,
) -> f64 {
    if !(draft_bytes.is_finite()
        && hot_bytes.is_finite()
        && l3_bytes.is_finite()
        && dram_bw_gbs.is_finite()
        && l3_bw_gbs.is_finite()
        && eta.is_finite())
    {
        return 0.0;
    }
    let m_d = draft_bytes.max(0.0);
    let m_h = hot_bytes.max(0.0);
    let m_res = m_d + m_h;
    let c_l3 = l3_bytes.max(1e-9);
    let eta_eff = eta.clamp(0.05, 1.0);
    let m_spill = (m_res - eta_eff * c_l3).max(0.0);
    if m_spill <= 0.0 {
        return 0.0;
    }
    let bw_dram = dram_bw_gbs.max(1.0);
    let bw_l3 = l3_bw_gbs.max(bw_dram);
    let inv_bw_delta = ((1.0 / bw_dram) - (1.0 / bw_l3)).max(0.0);
    let k_eff = k_nodes.max(1);
    let sweeps = if k_eff == 1 { 1.0 } else { f64::from(k_eff) };
    let conflict_factor = 1.0 + 2.0 * (m_res - c_l3).max(0.0) / c_l3;
    m_spill * sweeps * conflict_factor * inv_bw_delta * 1e-6
}

/// Exact speculative acceptance expectation `tau(K, alpha) = (1 - alpha^K)/(1 - alpha) <= K`.
#[must_use]
pub fn expected_accepted_tokens(k_nodes: u32, alpha: f64) -> f64 {
    let k = k_nodes.max(1);
    if k == 1 || !alpha.is_finite() {
        return 1.0;
    }
    let a = alpha.clamp(0.05, 0.95);
    let raw = (1.0 - a.powi(k as i32)) / (1.0 - a);
    raw.clamp(1.0, f64::from(k))
}

/// Single speculative verification pass latency `T_pass(K)` in milliseconds.
#[must_use]
pub fn pass_latency_ms(
    k_nodes: u32,
    t_mem_ms: f64,
    t_cmp1_ms: f64,
    t_draft1_ms: f64,
    t_l3_ms: f64,
    spill_ms: f64,
    t_ipc_ms: f64,
) -> f64 {
    let k = k_nodes.max(1);
    let t_m = if t_mem_ms.is_finite() {
        t_mem_ms.max(0.0)
    } else {
        0.0
    };
    let t_c1 = if t_cmp1_ms.is_finite() {
        t_cmp1_ms.max(1e-6)
    } else {
        1e-6
    };
    let gemm_reuse = if k == 1 {
        1.0
    } else {
        (1.0 + 0.12 * f64::from(k).log2()).min(1.35)
    };
    let t_cmp = (t_c1 * f64::from(k)) / gemm_reuse;
    let t_draft = if k == 1 {
        0.0
    } else {
        let td = if t_draft1_ms.is_finite() {
            t_draft1_ms.max(0.0)
        } else {
            0.0
        };
        td * f64::from(k - 1)
    };
    let t_l3 = if t_l3_ms.is_finite() {
        t_l3_ms.max(0.0)
    } else {
        0.0
    };
    let sp = if spill_ms.is_finite() {
        spill_ms.max(0.0)
    } else {
        0.0
    };
    let t_ipc = if t_ipc_ms.is_finite() {
        t_ipc_ms.max(0.0)
    } else {
        0.0
    };

    (t_m + t_l3).max(t_cmp) + 0.12 * t_m.min(t_cmp) + t_draft + sp + t_ipc
}

/// Exact `O(1)` 4-point argmax Roofline-Ridge controller `K*(t)` in `[1, 4]`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn ridge_optimal_k(
    t_mem_ms: f64,
    t_cmp1_ms: f64,
    alpha: f64,
    t_draft1_ms: f64,
    t_l3_ms: f64,
    t_ipc_ms: f64,
    k_max: i32,
    alpha_floor: f64,
) -> i32 {
    if !(t_mem_ms.is_finite()
        && t_cmp1_ms.is_finite()
        && alpha.is_finite()
        && t_draft1_ms.is_finite()
        && t_l3_ms.is_finite()
        && t_ipc_ms.is_finite()
        && alpha_floor.is_finite())
    {
        return 1;
    }
    let k_cap = k_max.clamp(1, 4);
    if alpha < alpha_floor || k_cap <= 1 {
        return 1;
    }

    let t_m = t_mem_ms.max(0.0);
    let t_l3 = t_l3_ms.max(0.0);
    let t_c1 = t_cmp1_ms.max(1e-6);
    let t_d1 = t_draft1_ms.max(0.0);
    let t_ipc = t_ipc_ms.max(0.0);
    let base_m = t_m + t_l3;

    let mut best_k: i32 = 1;
    let t1 = (base_m.max(t_c1) + 0.12 * t_m.min(t_c1) + t_ipc).max(1e-9);
    let mut best_eff = 1.0 / t1;
    let mut tau_k = 1.0;
    let mut alpha_pow = alpha;
    const REUSE_TABLE: [f64; 5] = [1.0, 1.0, 1.12, 1.190_195_500_086_538_7, 1.24];

    let mut k = 2;
    while k <= k_cap {
        tau_k += alpha_pow;
        alpha_pow *= alpha;
        let t_cmp = (t_c1 * f64::from(k)) / REUSE_TABLE[k as usize];
        let t_k = base_m.max(t_cmp) + 0.12 * t_m.min(t_cmp) + t_d1 * f64::from(k - 1) + t_ipc;
        let eff = tau_k / t_k.max(1e-9);
        if eff > best_eff + 1e-12 {
            best_eff = eff;
            best_k = k;
        }
        k += 1;
    }
    best_k
}

/// PSI-coupled foreground yield & `ElasticHugePagePolicy` law (`[workers, k_max, reclaim, pool_mb]`).
#[must_use]
pub fn psi_yield_schedule(
    cpu_some_pct: f64,
    mem_some_pct: f64,
    max_workers: i32,
    host_ram_gb: i32,
) -> [i32; 4] {
    let p_cpu = if cpu_some_pct.is_nan() {
        100.0
    } else {
        cpu_some_pct.clamp(0.0, 100.0)
    };
    let p_mem = if mem_some_pct.is_nan() {
        100.0
    } else {
        mem_some_pct.clamp(0.0, 100.0)
    };
    let c_max = max_workers.max(1);
    let c_min = (c_max / 2).max(1);
    let ram_gb = host_ram_gb.max(1);

    let pi_cpu = ((p_cpu - 10.0) / 15.0).clamp(0.0, 1.0);
    let pi_mem = ((p_mem - 5.0) / 10.0).clamp(0.0, 1.0);
    let pi = pi_cpu.max(pi_mem);

    let (workers, k_max) = if pi >= 1.0 {
        (c_min, 1)
    } else if pi <= 0.0 {
        (c_max, 4)
    } else {
        let w = (f64::from(c_max) - pi * f64::from(c_max - c_min) + 0.5).floor() as i32;
        let k = (4.0 - 3.0 * pi + 0.5).floor() as i32;
        (w.clamp(c_min, c_max), k.clamp(1, 4))
    };

    let (reclaim, pool_mb) = if ram_gb < 16 {
        let r = i32::from(p_mem >= 10.0);
        (r, if r == 1 { 400 } else { 1536 })
    } else {
        let r = i32::from(p_mem >= 60.0);
        (r, if r == 1 { 400 } else { 4096 })
    };

    [workers, k_max, reclaim, pool_mb]
}

/// Encode a signed trit weight into a 2-bit code (`0b00=0, 0b01=+1, 0b10=-1`).
#[must_use]
pub const fn encode_trit(w: i8) -> u8 {
    if w > 0 {
        TRIT_POS1
    } else if w < 0 {
        TRIT_NEG1
    } else {
        TRIT_ZERO
    }
}

/// Decode a 2-bit ternary code into `{-1, 0, +1}`, deterministically mapping reserved `0b11 -> 0`.
#[must_use]
pub const fn decode_trit_code(code: u8) -> i8 {
    match code & 0b11 {
        TRIT_POS1 => 1,
        TRIT_NEG1 => -1,
        _ => 0,
    }
}

/// Pack 4 ternary weights per byte (`2` bits per weight, LSB first) into `out` with zero allocation.
pub fn pack_trits_into(weights_trit: &[i8], out: &mut [u8]) -> usize {
    let needed = weights_trit.len().div_ceil(4);
    assert!(
        out.len() >= needed,
        "pack_trits_into: output slice too small ({} < {needed})",
        out.len()
    );
    for (byte_idx, chunk) in weights_trit.chunks(4).enumerate() {
        let mut packed = 0u8;
        for (j, &w) in chunk.iter().enumerate() {
            packed |= encode_trit(w) << (2 * j);
        }
        out[byte_idx] = packed;
    }
    needed
}

/// Allocate and pack ternary weights (4 trits per byte, LSB first).
#[must_use]
pub fn pack_trits(weights_trit: &[i8]) -> Vec<u8> {
    let mut out = vec![0u8; weights_trit.len().div_ceil(4)];
    pack_trits_into(weights_trit, &mut out);
    out
}

/// Unpack `len` ternary weights from packed 4-trit/byte encoding (`0b11` normalized to `0`).
pub fn unpack_trits_into(packed: &[u8], len: usize, out: &mut [i8]) {
    assert!(out.len() >= len, "unpack_trits_into: output slice too small");
    assert!(
        packed.len() >= len.div_ceil(4),
        "unpack_trits_into: packed input too small"
    );
    for i in 0..len {
        let b = packed[i >> 2];
        let shift = (i & 3) * 2;
        out[i] = decode_trit_code(b >> shift);
    }
}

/// Exact overflow-safe scalar ternary dot product in `i32`.
#[must_use]
pub fn ternary_dot_i32(weights_trit: &[i8], activations_i8: &[i8]) -> i32 {
    let mut acc: i32 = 0;
    for (&w_raw, &x_raw) in weights_trit.iter().zip(activations_i8.iter()) {
        let w: i32 = if w_raw > 0 {
            1
        } else if w_raw < 0 {
            -1
        } else {
            0
        };
        acc = acc.wrapping_add(w * i32::from(x_raw));
    }
    acc
}

/// Zero-allocation scalar ternary dot product directly from packed 4-trit/byte weights.
#[must_use]
pub fn ternary_dot_packed_i32(packed_weights: &[u8], activations_i8: &[i8]) -> i32 {
    let max_elems = packed_weights.len().saturating_mul(4);
    let len = activations_i8.len().min(max_elems);
    let full_bytes = len / 4;
    let mut acc: i32 = 0;

    for byte_idx in 0..full_bytes {
        let b = packed_weights[byte_idx];
        let base = byte_idx * 4;
        let w0 = i32::from(decode_trit_code(b));
        let w1 = i32::from(decode_trit_code(b >> 2));
        let w2 = i32::from(decode_trit_code(b >> 4));
        let w3 = i32::from(decode_trit_code(b >> 6));
        acc = acc.wrapping_add(w0 * i32::from(activations_i8[base]));
        acc = acc.wrapping_add(w1 * i32::from(activations_i8[base + 1]));
        acc = acc.wrapping_add(w2 * i32::from(activations_i8[base + 2]));
        acc = acc.wrapping_add(w3 * i32::from(activations_i8[base + 3]));
    }

    let rem_start = full_bytes * 4;
    if rem_start < len {
        let b = packed_weights[full_bytes];
        for j in 0..(len - rem_start) {
            let w = i32::from(decode_trit_code(b >> (2 * j)));
            acc = acc.wrapping_add(w * i32::from(activations_i8[rem_start + j]));
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_precomputed_endocrine_thresholds_exact() {
        assert!((ENDOCRINE_DK3 - 0.18 * (1.0 - (-0.55_f64).exp())).abs() < 1e-15);
        assert!((ENDOCRINE_DK4 - 0.18 * ((-0.55_f64).exp() - (-1.10_f64).exp())).abs() < 1e-15);
        assert!((ENDOCRINE_DK5 - 0.18 * ((-1.10_f64).exp() - (-1.65_f64).exp())).abs() < 1e-15);
        assert!((ENDOCRINE_DK6 - 0.18 * ((-1.65_f64).exp() - (-2.20_f64).exp())).abs() < 1e-15);
        assert!((ENDOCRINE_DK7 - 0.18 * ((-2.20_f64).exp() - (-2.75_f64).exp())).abs() < 1e-15);
        assert!((ENDOCRINE_DB1 - 0.14 * ((-0.48_f64).exp() - (-0.96_f64).exp())).abs() < 1e-15);
        assert!((ENDOCRINE_DB2 - 0.07 * ((-0.96_f64).exp() - (-1.92_f64).exp())).abs() < 1e-15);
        assert!((ENDOCRINE_DB4 - 0.07 * ((-1.92_f64).exp() - (-2.88_f64).exp())).abs() < 1e-15);
    }

    #[test]
    fn test_v31_golden_spot_checks_and_brainstem_clamp() {
        // zipf_vram_hit_rate_01 & 02
        assert!((zipf_vram_hit_rate(0.426, 0.96, 0.0, 256) - 0.832_334_425).abs() < 1e-8);
        assert!((zipf_vram_hit_rate(0.426, 0.96, 0.3, 256) - 0.582_634_097).abs() < 1e-8);

        // retina_emission_fraction_01 & 05
        assert!((retina_emission_fraction(0.2, 0.05, 0.08) - 0.101_139_18).abs() < 1e-8);
        assert!((retina_emission_fraction(0.0, 0.01, 0.08) - 1.0).abs() < 1e-12);

        // endocrine_controller_step_01..05 (including PSI >= 25% and VRAM >= 98% Brainstem Clamps)
        let e1 = endocrine_controller_step(1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.72, 20.0, false);
        assert_eq!((e1.k_active, e1.b_ssd, e1.sleep_flush_ok), (8, 6, 1));
        assert!((e1.tau_ret - 0.2).abs() < 1e-12);

        let e2 = endocrine_controller_step(1.8, 1.2, 4.0, 5.5, 1.0, 6.0, 0.85, 20.0, false);
        assert_eq!((e2.k_active, e2.b_ssd, e2.sleep_flush_ok), (5, 2, 0));
        assert!((e2.tau_ret - 0.45).abs() < 1e-12);

        assert_eq!(
            endocrine_controller_step(1.2, 0.5, 1.0, 2.0, 2.0, 28.0, 0.80, 20.0, false),
            EndocrineControlAction::BRAINSTEM_CLAMP
        );
        assert_eq!(
            endocrine_controller_step(1.2, 0.5, 1.0, 2.0, 2.0, 4.0, 0.99, 20.0, false),
            EndocrineControlAction::BRAINSTEM_CLAMP
        );
        assert_eq!(
            endocrine_controller_step(f64::NAN, 0.0, 0.0, 0.0, 0.0, 2.0, 0.5, 20.0, false),
            EndocrineControlAction::BRAINSTEM_CLAMP
        );

        // colab_marginal_kl_distortion_01 & nvme_flush_fraction_02
        assert!((colab_marginal_kl_distortion(3.0, 1.0, 0.85, 1.0) - 0.382_229_675).abs() < 1e-8);
        assert!((nvme_flush_fraction(2.0, 2.0) - 0.858_148_935).abs() < 1e-8);

        // dhslab_layout_efficiency_01 & 03
        let l1 = dhslab_layout_efficiency(147.0, 1.65, 1, 40);
        assert_eq!((l1.total_slabs, l1.max_slabs_overflow), (5880, 1));
        let l2 = dhslab_layout_efficiency(147.0, 1.65, 2, 40);
        assert_eq!((l2.total_slabs, l2.max_slabs_overflow), (40, 0));
        assert!((l2.padding_ratio - 0.004_842_832).abs() < 1e-8);

        // cacheblend_stitching_03 & 04
        let cb3 = cacheblend_stitching(4.0, 0.65, 0.08, 504.0, 142_000.0);
        assert!((cb3.stitched_recall - 0.971_751_668).abs() < 1e-8);
        assert!((cb3.gpu_cost_ms - 0.231_468_813).abs() < 1e-8);
        let cb4 = cacheblend_stitching(1.0, 0.80, 0.08, 504.0, 142_000.0);
        assert_eq!(cb4.gpu_cost_ms, 0.0);

        // gpu_sleep_power_fsm_step_03 (scanout_active=1 @ 3600s -> 0 D3cold!) & 04 (scanout_active=0 -> DeepSleep)
        let p_scan = gpu_sleep_power_fsm_step(3600.0, 1, 1800.0);
        assert_eq!(p_scan.state, GpuPowerState::P8LightSleep);
        assert_eq!(p_scan.vram_reload_gb, 0.0);
        let p_deep = gpu_sleep_power_fsm_step(3600.0, 0, 1800.0);
        assert_eq!(p_deep.state, GpuPowerState::DeepSleep);
        assert!((p_deep.wake_latency_ms - 467.0).abs() < 1e-9);
    }

    #[test]
    fn test_vq165_pack_unpack_and_scalar_dot_bijection() {
        let mut codebook = [0i8; 64];
        for (i, slot) in codebook.iter_mut().enumerate() {
            *slot = (i as i8 * 2) - 63;
        }

        for cols in [1usize, 17, 63, 64, 129, 255, 256, 257, 512, 600] {
            let mut indices = vec![0u8; cols];
            let mut acts = vec![0i8; cols];
            let mut expected: i32 = 0;
            for c in 0..cols {
                let idx = ((c * 37 + 11) & 0x3F) as u8;
                let x = (((c * 53) & 0xFF) as i16 - 128) as i8;
                indices[c] = idx;
                acts[c] = x;
                expected += i32::from(codebook[idx as usize]) * i32::from(x);
            }

            let mut packed = vec![0u8; vq165_packed_row_bytes(cols)];
            vq165_pack_row_into(&indices, cols, &mut packed);

            let mut unpacked = vec![0u8; cols];
            vq165_unpack_row_into(&packed, cols, &mut unpacked);
            assert_eq!(unpacked, indices, "pack/unpack mismatch at cols={cols}");

            let got = vq165_dot_packed_scalar_i32(&packed, &codebook, &acts);
            assert_eq!(got, expected, "scalar VQ165 dot mismatch at cols={cols}");
        }
    }
}
