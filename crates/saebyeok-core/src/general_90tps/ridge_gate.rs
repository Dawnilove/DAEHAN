// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Clause 10 fail-closed `CausalOnlineRidgeGate` (`select_m` + v3.4/v3.6 `select_m_v34`) and
//! dual-slot zero-copy `Gated DeltaNet` rollback planner (`0` unsafe, `0` OS I/O).

use crate::speculation::{
    deltanet_sequential_s_state_cost_ms, expected_accepted_tokens_geometric_decay,
    sam_peak_prob_allows_draft, SpeculationDraftSource, DEFAULT_MTP_DEPTH_DECAY_GAMMA,
    DEFAULT_SAM_DEPTH_DECAY_GAMMA, DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
};

use super::vram_lease::{GENERAL_90TPS_EXPERTS_PER_LAYER, GENERAL_90TPS_NUM_LAYERS};

/// Interactive dGPU per-step WCET latency ceiling (`28.0 ms`).
pub const STEP_WCET_MS: f32 = 28.0;
/// `0 GiB` CPU-only batch step WCET latency ceiling (`84.0 ms`).
pub const CPU_ONLY_STEP_WCET_MS: f32 = 84.0;

const RIDGE_TOP_K: f64 = 8.0;

/// Fail-closed `L2`-regularized Recursive Least Squares (`5x5` `f32` Online Ridge) speculative
/// verification width gate (`M in {1, 2, 4}` for `select_m`, `M in {1, 2, 3, 4}` for `select_m_v34`).
#[derive(Debug, Clone, PartialEq)]
pub struct CausalOnlineRidgeGate {
    pub p_mat: [[f32; 5]; 5],
    pub w: [f32; 5],
    pub alpha_ema: f32,
    pub consec_zero_accept: u32,
    pub forgetting: f32,
    pub gamma_margin: f32,
}

impl Default for CausalOnlineRidgeGate {
    fn default() -> Self {
        Self::new(1.0, 0.985, 1.04)
    }
}

impl CausalOnlineRidgeGate {
    #[must_use]
    pub fn new(lambda_reg: f32, forgetting: f32, gamma_margin: f32) -> Self {
        let inv_lam = 1.0f32 / lambda_reg.max(1e-6);
        let mut p_mat = [[0.0f32; 5]; 5];
        for (i, row) in p_mat.iter_mut().enumerate() {
            row[i] = inv_lam;
        }
        Self {
            p_mat,
            w: [0.04, 0.52, 0.32, 0.28, 0.04],
            alpha_ema: 0.35,
            consec_zero_accept: 0,
            forgetting,
            gamma_margin,
        }
    }

    #[must_use]
    pub fn state_is_finite(&self) -> bool {
        if !self.alpha_ema.is_finite()
            || !self.forgetting.is_finite()
            || self.forgetting <= 0.0
            || !self.gamma_margin.is_finite()
            || self.gamma_margin <= 0.0
        {
            return false;
        }
        for &wi in &self.w {
            if !wi.is_finite() {
                return false;
            }
        }
        for row in &self.p_mat {
            for &v in row {
                if !v.is_finite() {
                    return false;
                }
            }
        }
        true
    }

    #[must_use]
    pub fn features(&self, suffix_len: usize, top1_margin: f32, h_gpu: f32) -> Option<[f32; 5]> {
        if !top1_margin.is_finite() || !h_gpu.is_finite() || !self.state_is_finite() {
            return None;
        }
        let l_norm = (suffix_len.min(8) as f32) / 8.0;
        let m_clamped = top1_margin.clamp(0.0, 1.0);
        let h_clamped = h_gpu.clamp(0.0, 1.0);
        Some([1.0, l_norm, self.alpha_ema, m_clamped, h_clamped])
    }

    #[must_use]
    pub fn predict_alpha(&self, z: &[f32; 5]) -> f32 {
        if !self.state_is_finite() || z.iter().any(|v| !v.is_finite()) {
            return 0.0;
        }
        let mut raw = 0.0f64;
        for i in 0..5 {
            raw += f64::from(self.w[i] * z[i]);
        }
        if !raw.is_finite() {
            return 0.0;
        }
        (raw as f32).clamp(0.0, 0.96)
    }

    #[must_use]
    pub fn predicted_step_cost_ms(m_width: usize, h_gpu: f32, cpu_only: bool) -> f32 {
        if !h_gpu.is_finite() || m_width < 1 {
            return f32::INFINITY;
        }
        let mw = m_width as f64;
        let union_mult = if m_width == 1 {
            1.0
        } else if m_width == 2 {
            1.42
        } else {
            1.85
        };
        let num_layers = GENERAL_90TPS_NUM_LAYERS as f64;
        let experts_per_layer = GENERAL_90TPS_EXPERTS_PER_LAYER as f64;

        if cpu_only {
            let spine_cpu = 21.60 + 1.15 * (mw - 1.0);
            let u_cold = experts_per_layer.min(RIDGE_TOP_K * union_mult);
            let extra_evals = (RIDGE_TOP_K * mw - u_cold).max(0.0);
            let cost =
                spine_cpu + num_layers * (0.018 + 0.0740 * u_cold + 0.0035 * extra_evals);
            return cost as f32;
        }

        let h = f64::from(h_gpu).clamp(0.0, 1.0);
        let n_hit_1 = RIDGE_TOP_K * h;
        let n_miss_1 = RIDGE_TOP_K * (1.0 - h);
        let u_hit = experts_per_layer.min(n_hit_1 * union_mult);
        let u_miss = experts_per_layer.min(n_miss_1 * union_mult);
        let gpu_evals = n_hit_1 * mw;
        let cold_extra = (n_miss_1 * mw - u_miss).max(0.0);

        let spine = 5.55 + 0.52 * (mw - 1.0);
        let t_gpu_l = if u_hit > 1e-6 {
            0.0080 + 0.0058 * u_hit + 0.0014 * gpu_evals
        } else {
            0.0
        };
        let miss_prob_layer = 1.0 - h.powf((RIDGE_TOP_K * union_mult).min(20.0));
        let t_cpu_l = (0.0080 * miss_prob_layer) + 0.0740 * u_miss + 0.0035 * cold_extra;
        let t_dma_l = 0.055 * miss_prob_layer;
        let cost = spine + num_layers * (t_gpu_l.max(t_cpu_l) + t_dma_l) + 0.16;
        cost as f32
    }

    /// v3.4/v3.6 analytical step latency proxy (`ms`) adding sequential `DeltaNet` `S`-state cost.
    #[must_use]
    pub fn predicted_step_cost_ms_v34(
        m_width: usize,
        h_gpu: f32,
        cpu_only: bool,
        has_deltanet: bool,
    ) -> f32 {
        let base = Self::predicted_step_cost_ms(m_width, h_gpu, cpu_only);
        if !base.is_finite() {
            return f32::INFINITY;
        }
        (f64::from(base) + deltanet_sequential_s_state_cost_ms(m_width, has_deltanet)) as f32
    }

    /// v3.4/v3.6 `T >= 0` speculative batch width selector (`M in {1, 2, 3, 4}`).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn select_m_v34(
        &self,
        source: SpeculationDraftSource,
        suffix_len: usize,
        avail_drafts: usize,
        top1_margin: f32,
        h_gpu: f32,
        temperature: f32,
        target_peak_prob: f32,
        has_deltanet: bool,
        vram_pressure: bool,
        step_wcet_ms: f32,
        cpu_only: bool,
    ) -> (usize, f32, Option<[f32; 5]>) {
        if !top1_margin.is_finite()
            || !h_gpu.is_finite()
            || !temperature.is_finite()
            || !target_peak_prob.is_finite()
            || !step_wcet_ms.is_finite()
            || step_wcet_ms <= 0.0
            || !self.state_is_finite()
        {
            return (1, 0.0, None);
        }

        let Some(z) = self.features(suffix_len, top1_margin, h_gpu) else {
            return (1, 0.0, None);
        };
        let alpha_hat = self.predict_alpha(&z);
        if !alpha_hat.is_finite() {
            return (1, 0.0, None);
        }

        if source == SpeculationDraftSource::DisabledM1
            || vram_pressure
            || avail_drafts == 0
            || self.consec_zero_accept >= 2
        {
            return (1, alpha_hat, Some(z));
        }

        let depth_decay_gamma: f64 = match source {
            SpeculationDraftSource::Native1LMtp => f64::from(DEFAULT_MTP_DEPTH_DECAY_GAMMA),
            SpeculationDraftSource::SuffixAutomatonSam
            | SpeculationDraftSource::PromptLookupNgram => {
                if suffix_len < 2
                    || !sam_peak_prob_allows_draft(
                        target_peak_prob,
                        temperature,
                        DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
                    )
                {
                    return (1, alpha_hat, Some(z));
                }
                f64::from(DEFAULT_SAM_DEPTH_DECAY_GAMMA)
            }
            SpeculationDraftSource::DisabledM1 => return (1, alpha_hat, Some(z)),
        };

        let j1 = Self::predicted_step_cost_ms_v34(1, h_gpu, cpu_only, has_deltanet);
        if !j1.is_finite() || j1 <= 0.0 {
            return (1, alpha_hat, Some(z));
        }

        let mut best_m = 1usize;
        let mut best_j = j1 / self.gamma_margin;
        for m_cand in [2usize, 3usize, 4usize] {
            if avail_drafts < (m_cand - 1) {
                continue;
            }
            let dt_hat = Self::predicted_step_cost_ms_v34(m_cand, h_gpu, cpu_only, has_deltanet);
            if !dt_hat.is_finite() || dt_hat > step_wcet_ms {
                continue;
            }
            let tau_hat = expected_accepted_tokens_geometric_decay(
                f64::from(alpha_hat),
                m_cand,
                depth_decay_gamma,
            );
            let j_cand = (f64::from(dt_hat) / tau_hat.max(1.0)) as f32;
            if j_cand.is_finite() && j_cand <= best_j {
                best_j = j_cand;
                best_m = m_cand;
            }
        }

        (best_m, alpha_hat, Some(z))
    }

    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn select_m(
        &self,
        suffix_len: usize,
        avail_drafts: usize,
        top1_margin: f32,
        h_gpu: f32,
        vram_pressure: bool,
        step_wcet_ms: f32,
        cpu_only: bool,
    ) -> (usize, f32, Option<[f32; 5]>) {
        if !top1_margin.is_finite()
            || !h_gpu.is_finite()
            || !step_wcet_ms.is_finite()
            || step_wcet_ms <= 0.0
            || !self.state_is_finite()
        {
            return (1, 0.0, None);
        }

        let Some(z) = self.features(suffix_len, top1_margin, h_gpu) else {
            return (1, 0.0, None);
        };
        let alpha_hat = self.predict_alpha(&z);
        if !alpha_hat.is_finite() {
            return (1, 0.0, None);
        }

        if vram_pressure || suffix_len < 2 || avail_drafts == 0 || self.consec_zero_accept >= 2 {
            return (1, alpha_hat, Some(z));
        }

        let j1 = Self::predicted_step_cost_ms(1, h_gpu, cpu_only);
        if !j1.is_finite() || j1 <= 0.0 {
            return (1, alpha_hat, Some(z));
        }

        let mut best_m = 1usize;
        let mut best_j = j1 / self.gamma_margin;
        let wcet_cap = step_wcet_ms;

        for m_cand in [2usize, 4usize] {
            if avail_drafts < (m_cand - 1) {
                continue;
            }
            let dt_hat = Self::predicted_step_cost_ms(m_cand, h_gpu, cpu_only);
            if !dt_hat.is_finite() || dt_hat > wcet_cap {
                continue;
            }
            let mut tau_hat = 1.0f64;
            let mut a_pow = 1.0f64;
            for _ in 1..m_cand {
                a_pow *= f64::from(alpha_hat);
                tau_hat += a_pow;
            }
            let j_cand = (f64::from(dt_hat) / tau_hat.max(1.0)) as f32;
            if j_cand.is_finite() && j_cand <= best_j {
                best_j = j_cand;
                best_m = m_cand;
            }
        }

        (best_m, alpha_hat, Some(z))
    }

    pub fn update(&mut self, z: &[f32; 5], realized_alpha: f32, is_shadow: bool) {
        if !realized_alpha.is_finite()
            || z.iter().any(|v| !v.is_finite())
            || !self.state_is_finite()
        {
            return;
        }

        let y = realized_alpha.clamp(0.0, 1.0);
        let was_backed_off = self.consec_zero_accept >= 2;
        if y <= 1e-6 {
            self.consec_zero_accept = self.consec_zero_accept.saturating_add(1);
            if self.consec_zero_accept >= 2 {
                self.alpha_ema = (self.alpha_ema * 0.45).min(0.12);
                if is_shadow {
                    return;
                }
            }
        } else {
            self.consec_zero_accept = 0;
            if was_backed_off {
                self.alpha_ema = self.alpha_ema.max(0.38);
            }
        }

        let mut pz = [0.0f32; 5];
        for i in 0..5 {
            let mut acc = 0.0f64;
            for j in 0..5 {
                acc += f64::from(self.p_mat[i][j] * z[j]);
            }
            pz[i] = acc as f32;
        }

        let mut z_pz = 0.0f64;
        for i in 0..5 {
            z_pz += f64::from(z[i] * pz[i]);
        }
        let denom = (f64::from(self.forgetting) + z_pz) as f32;
        if !denom.is_finite() || denom <= 1e-8 {
            return;
        }

        let mut gain = [0.0f32; 5];
        for i in 0..5 {
            gain[i] = pz[i] / denom;
        }

        let mut pred = 0.0f64;
        for i in 0..5 {
            pred += f64::from(self.w[i] * z[i]);
        }
        let err = (f64::from(y) - pred) as f32;
        for i in 0..5 {
            self.w[i] += gain[i] * err;
        }

        let inv_f = 1.0f32 / self.forgetting;
        let mut new_p = [[0.0f32; 5]; 5];
        for i in 0..5 {
            for j in 0..5 {
                let raw = (self.p_mat[i][j] - gain[i] * pz[j]) * inv_f;
                new_p[i][j] = if i == j {
                    raw.clamp(1e-4, 10.0)
                } else {
                    raw.clamp(-10.0, 10.0)
                };
            }
        }
        self.p_mat = new_p;
        self.alpha_ema = 0.85 * self.alpha_ema + 0.15 * y;
    }
}

/// Action taken by the dual-slot (Active / Staging) zero-copy `Gated DeltaNet` commit/rollback engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaNetCommitAction {
    M1Direct,
    Tau1ZeroCopyNoop,
    TauMZeroCopySwap,
    PartialFactorCommit,
}

impl DeltaNetCommitAction {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::M1Direct => "m1_direct",
            Self::Tau1ZeroCopyNoop => "tau1_zero_copy_noop",
            Self::TauMZeroCopySwap => "tauM_zero_copy_swap",
            Self::PartialFactorCommit => "partial_factor_commit",
        }
    }
}

#[inline]
#[must_use]
pub const fn plan_dual_slot_deltanet_commit(
    active_slot: u8,
    m_width: usize,
    accepted_tau: usize,
) -> (u8, DeltaNetCommitAction) {
    let slot = active_slot & 1;
    if m_width <= 1 {
        return (slot, DeltaNetCommitAction::M1Direct);
    }
    if accepted_tau <= 1 {
        return (slot, DeltaNetCommitAction::Tau1ZeroCopyNoop);
    }
    if accepted_tau >= m_width {
        return (slot ^ 1, DeltaNetCommitAction::TauMZeroCopySwap);
    }
    (slot, DeltaNetCommitAction::PartialFactorCommit)
}

#[inline]
#[must_use]
pub fn deltanet_step_2x2(
    state: [f64; 4],
    k_vec: (f64, f64),
    v_vec: (f64, f64),
    beta: f64,
    gate: f64,
) -> [f64; 4] {
    let [s00, s01, s10, s11] = state;
    let (k0, k1) = k_vec;
    let (v0, v1) = v_vec;
    let sk0 = s00 * k0 + s01 * k1;
    let sk1 = s10 * k0 + s11 * k1;
    let n00 = gate * (s00 - beta * sk0 * k0) + beta * v0 * k0;
    let n01 = gate * (s01 - beta * sk0 * k1) + beta * v0 * k1;
    let n10 = gate * (s10 - beta * sk1 * k0) + beta * v1 * k0;
    let n11 = gate * (s11 - beta * sk1 * k1) + beta * v1 * k1;
    [n00, n01, n10, n11]
}

pub fn dual_slot_deltanet_verify_and_commit_2x2(
    init_state: [f64; 4],
    steps: &[((f64, f64), (f64, f64), f64, f64)],
    accepted_tau: usize,
) -> Result<([f64; 4], u8, DeltaNetCommitAction), &'static str> {
    let m_width = steps.len();
    if m_width == 0 || accepted_tau == 0 || accepted_tau > m_width {
        return Err("invalid m_width or accepted_tau for dual-slot DeltaNet commit");
    }

    let mut slots = [init_state, [0.0f64; 4]];
    let active_idx = 0usize;
    let staging_idx = 1usize;

    let (k0, v0, b0, g0) = steps[0];
    slots[active_idx] = deltanet_step_2x2(slots[active_idx], k0, v0, b0, g0);

    if m_width == 1 {
        return Ok((slots[active_idx], 0, DeltaNetCommitAction::M1Direct));
    }

    let mut cur = slots[active_idx];
    for &(kf, vf, bf, gf) in &steps[1..] {
        cur = deltanet_step_2x2(cur, kf, vf, bf, gf);
    }
    slots[staging_idx] = cur;

    let (next_slot, action) = plan_dual_slot_deltanet_commit(0, m_width, accepted_tau);
    match action {
        DeltaNetCommitAction::M1Direct
        | DeltaNetCommitAction::Tau1ZeroCopyNoop
        | DeltaNetCommitAction::TauMZeroCopySwap => Ok((slots[next_slot as usize], next_slot, action)),
        DeltaNetCommitAction::PartialFactorCommit => {
            let mut state_acc = slots[active_idx];
            for &(kf, vf, bf, gf) in &steps[1..accepted_tau] {
                state_acc = deltanet_step_2x2(state_acc, kf, vf, bf, gf);
            }
            slots[active_idx] = state_acc;
            Ok((slots[active_idx], next_slot, action))
        }
    }
}
