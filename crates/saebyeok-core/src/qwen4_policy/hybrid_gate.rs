// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Clause 12 `QSA` bounded KV selection and single-path `HybridSamMtpGate` (`select` + v3.4/v3.6
//! `select_v34` with `DeltaNet` `S`-state cost and `T >= 0` peak-prob geometric decay).

use crate::general_90tps::q24_40_cross_tier_reduce;
use crate::speculation::{
    deltanet_sequential_s_state_cost_ms, expected_accepted_tokens_geometric_decay,
    sam_peak_prob_allows_draft, DEFAULT_MTP_DEPTH_DECAY_GAMMA, DEFAULT_SAM_DEPTH_DECAY_GAMMA,
    DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
};

use super::ple_policy::{QWEN4_NUM_LAYERS, QWEN4_TOP_K};

pub const QSA_INDEXER_BUDGET: usize = 2048;
pub const QSA_COMPRESS_RATIO: usize = 4;

/// Unified consecutive-zero-acceptance backoff limit for single-path [`HybridSamMtpGate`].
pub const CONSEC_ZERO_BACKOFF_LIMIT: u32 = 2;
/// Calibrated `16K`-shortlist `1L MTP` draft cost (`0.74 ms` body + `0.12 ms` 16K lm_head).
pub const MTP_1L_SHORTLIST_16K_DRAFT_MS: f64 = 0.86;
/// Zero-weight `SAM` prefix lookup cost (`ms`).
pub const SAM_DRAFT_MS: f64 = 0.002;
/// Default per-step WCET guard (`ms`).
pub const QWEN4_STEP_WCET_MS: f64 = 28.0;

#[inline]
fn qf32(x: f64) -> f64 {
    f64::from(x as f32)
}

/// Exact `Qwen4` `QSA` selected KV token count: exact-full for `L <= 2051`, bounded `<= 2051` up to `1M`.
#[inline]
#[must_use]
pub const fn qsa_selected_token_count(
    seq_len: usize,
    budget: usize,
    compress_ratio: usize,
    include_tail: bool,
) -> usize {
    if seq_len == 0 || compress_ratio == 0 {
        return 0;
    }
    let complete_groups = seq_len / compress_ratio;
    let budget_groups = budget / compress_ratio;
    let selected_groups = if budget_groups < complete_groups {
        budget_groups
    } else {
        complete_groups
    };
    let tail = if include_tail {
        seq_len % compress_ratio
    } else {
        0
    };
    selected_groups * compress_ratio + tail
}

/// Discrete speculation drafter mode chosen by [`HybridSamMtpGate`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecDraftMode {
    None = 0,
    Sam = 1,
    Mtp = 2,
}

impl SpecDraftMode {
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }
}

/// Calibrated `Qwen4-35B-A3B` 40-layer verification step latency (`ms`).
#[must_use]
pub fn estimate_qwen4_verify_step_ms(
    m_width: usize,
    h_gpu: f64,
    ple_net_ms: f64,
    quantize_f32: bool,
) -> f64 {
    let (m_eff, mut hg, mut ple_eff) = if !h_gpu.is_finite() || !ple_net_ms.is_finite() {
        (1usize, 0.0f64, 0.15f64)
    } else {
        (
            m_width.clamp(1, 4),
            h_gpu.clamp(0.0, 1.0),
            ple_net_ms.max(0.0),
        )
    };

    if quantize_f32 {
        hg = qf32(hg);
        ple_eff = qf32(ple_eff);
    }

    let m_minus_1 = (m_eff - 1) as f64;
    let spine_ms = 7.45 + 0.25 * m_minus_1 + 0.88 + 0.09 + ple_eff;
    let cold_per_tok = (QWEN4_TOP_K as f64) * (1.0 - hg);
    let distinct_cold_per_layer = if m_eff == 1 {
        cold_per_tok
    } else {
        cold_per_tok * (1.0 + 0.54 * m_minus_1)
    };
    let t_cold_expert = 0.0740;
    let cold_ms = (QWEN4_NUM_LAYERS as f64) * distinct_cold_per_layer * t_cold_expert;
    let gpu_moe_ms = (QWEN4_NUM_LAYERS as f64)
        * (0.0080 + (QWEN4_TOP_K as f64) * hg * 0.0046 * (1.0 + 0.12 * m_minus_1));

    if quantize_f32 {
        let gpu_terms = [spine_ms as f32, gpu_moe_ms as f32];
        let cpu_terms = [cold_ms as f32];
        match q24_40_cross_tier_reduce(&gpu_terms, &cpu_terms) {
            Ok((total_f32, _, _)) => f64::from(total_f32),
            Err(_) => qf32(spine_ms + cold_ms + gpu_moe_ms),
        }
    } else {
        spine_ms + cold_ms + gpu_moe_ms
    }
}

/// v3.4/v3.6 calibrated verify step latency (`ms`) adding sequential `Gated DeltaNet` `S`-state
/// cost `+0.32 ms * (M - 1)` when `has_deltanet == true`.
#[must_use]
pub fn estimate_qwen4_verify_step_ms_v34(
    m_width: usize,
    h_gpu: f64,
    ple_net_ms: f64,
    has_deltanet: bool,
    quantize_f32: bool,
) -> f64 {
    let base = estimate_qwen4_verify_step_ms(m_width, h_gpu, ple_net_ms, quantize_f32);
    let dn_cost = deltanet_sequential_s_state_cost_ms(m_width.clamp(1, 4), has_deltanet);
    if quantize_f32 {
        qf32(base + dn_cost)
    } else {
        base + dn_cost
    }
}

/// Pure `5x5` Recursive Least-Squares Ridge acceptance-rate predictor (`lambda = 8.0`, fail-closed).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4OnlineRidgePredictor {
    pub forgetting: f64,
    pub ridge_lambda: f64,
    pub w0: [f64; 5],
    pub w: [f64; 5],
    pub p_mat: [[f64; 5]; 5],
    pub alpha_ema: f64,
    pub consec_zero: u32,
    pub idle_steps: u32,
}

impl Qwen4OnlineRidgePredictor {
    #[must_use]
    pub fn new(init_weights: [f64; 5], forgetting: f64, ridge_lambda: f64) -> Self {
        let inv_l = 1.0 / ridge_lambda;
        let mut p_mat = [[0.0f64; 5]; 5];
        for (i, row) in p_mat.iter_mut().enumerate() {
            row[i] = inv_l;
        }
        Self {
            forgetting,
            ridge_lambda,
            w0: init_weights,
            w: init_weights,
            p_mat,
            alpha_ema: 0.68,
            consec_zero: 0,
            idle_steps: 0,
        }
    }

    pub fn tick_idle(&mut self) {
        if self.consec_zero > 0 {
            self.idle_steps = self.idle_steps.saturating_add(1);
            if self.idle_steps >= 8 {
                self.consec_zero = self.consec_zero.saturating_sub(1);
                self.idle_steps = 0;
            }
        }
    }

    #[must_use]
    pub fn is_healthy(&self) -> bool {
        if !self.alpha_ema.is_finite() {
            return false;
        }
        if self.w.iter().any(|v| !v.is_finite()) {
            return false;
        }
        self.p_mat.iter().all(|row| row.iter().all(|v| v.is_finite()))
    }

    #[must_use]
    pub fn predict(&self, feats: [f64; 5], quantize_f32: bool) -> f64 {
        if !self.is_healthy() || feats.iter().any(|f| !f.is_finite()) {
            return 0.0;
        }
        let blended = if quantize_f32 {
            let mut raw = 0.0f64;
            for i in 0..5 {
                raw = qf32(raw + qf32(qf32(self.w[i]) * qf32(feats[i])));
            }
            qf32(qf32(0.65 * raw) + qf32(0.35 * qf32(self.alpha_ema)))
        } else {
            let mut raw = 0.0f64;
            for i in 0..5 {
                raw += self.w[i] * feats[i];
            }
            0.65 * raw + 0.35 * self.alpha_ema
        };
        if !blended.is_finite() {
            return 0.0;
        }
        blended.clamp(0.0, 0.97)
    }

    pub fn update(
        &mut self,
        feats: [f64; 5],
        realized_alpha: f64,
        drafted_count: usize,
        accepted_drafts: usize,
        quantize_f32: bool,
    ) {
        if drafted_count == 0 {
            return;
        }
        if !self.is_healthy()
            || feats.iter().any(|f| !f.is_finite())
            || !realized_alpha.is_finite()
        {
            return;
        }
        let mut y = realized_alpha.clamp(0.0, 1.0);
        let mut feats_eff = feats;
        if quantize_f32 {
            y = qf32(y);
            for f in &mut feats_eff {
                *f = qf32(*f);
            }
        }

        if accepted_drafts == 0 {
            self.consec_zero = self.consec_zero.saturating_add(1);
            self.idle_steps = 0;
            self.alpha_ema = if quantize_f32 {
                qf32(0.68 * qf32(self.alpha_ema))
            } else {
                0.68 * self.alpha_ema
            };
        } else {
            self.consec_zero = 0;
            self.idle_steps = 0;
            self.alpha_ema = if quantize_f32 {
                qf32(qf32(0.78 * qf32(self.alpha_ema)) + qf32(0.22 * y))
            } else {
                0.78 * self.alpha_ema + 0.22 * y
            };
        }

        let mut px = [0.0f64; 5];
        let denom = if quantize_f32 {
            for i in 0..5 {
                let mut acc = 0.0f64;
                for j in 0..5 {
                    acc = qf32(acc + qf32(qf32(self.p_mat[i][j]) * feats_eff[j]));
                }
                px[i] = acc;
            }
            let mut quad = 0.0f64;
            for i in 0..5 {
                quad = qf32(quad + qf32(feats_eff[i] * px[i]));
            }
            qf32(qf32(self.forgetting) + quad)
        } else {
            for i in 0..5 {
                let mut acc = 0.0f64;
                for j in 0..5 {
                    acc += self.p_mat[i][j] * feats_eff[j];
                }
                px[i] = acc;
            }
            let mut quad = 0.0f64;
            for i in 0..5 {
                quad += feats_eff[i] * px[i];
            }
            self.forgetting + quad
        };

        if denom <= 1e-9 || !denom.is_finite() {
            return;
        }

        if quantize_f32 {
            let mut gain = [0.0f64; 5];
            let mut pred_w = 0.0f64;
            for i in 0..5 {
                gain[i] = qf32(px[i] / denom);
                pred_w = qf32(pred_w + qf32(qf32(self.w[i]) * feats_eff[i]));
            }
            let err = qf32(y - pred_w);
            for i in 0..5 {
                self.w[i] = qf32(qf32(self.w[i]) + qf32(gain[i] * err)).clamp(-2.0, 2.0);
            }
            let inv_f = qf32(1.0 / self.forgetting);
            let inv_l = qf32(1.0 / self.ridge_lambda);
            for i in 0..5 {
                for j in 0..5 {
                    let p0_ij = if i == j { inv_l } else { 0.0 };
                    let upd = qf32(qf32(qf32(self.p_mat[i][j]) - qf32(gain[i] * px[j])) * inv_f);
                    let val = qf32(qf32(0.96 * upd) + qf32(0.04 * p0_ij));
                    self.p_mat[i][j] = val.clamp(-10.0, 10.0);
                }
            }
        } else {
            let mut gain = [0.0f64; 5];
            let mut pred_w = 0.0f64;
            for i in 0..5 {
                gain[i] = px[i] / denom;
                pred_w += self.w[i] * feats_eff[i];
            }
            let err = y - pred_w;
            for i in 0..5 {
                self.w[i] = (self.w[i] + gain[i] * err).clamp(-2.0, 2.0);
            }
            let inv_f = 1.0 / self.forgetting;
            let inv_l = 1.0 / self.ridge_lambda;
            for i in 0..5 {
                for j in 0..5 {
                    let p0_ij = if i == j { inv_l } else { 0.0 };
                    let upd = (self.p_mat[i][j] - gain[i] * px[j]) * inv_f;
                    self.p_mat[i][j] = (0.96 * upd + 0.04 * p0_ij).clamp(-10.0, 10.0);
                }
            }
        }
    }
}

/// Deterministic decision returned by [`HybridSamMtpGate::select`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridGateDecision {
    pub mode: SpecDraftMode,
    pub m_width: usize,
    pub predicted_alpha: f64,
    pub est_ms_per_tok: f64,
}

/// Single-path Clause 12 Causal Online-Ridge `SAM + 1L MTP` Lossless Gate (`CONSEC_ZERO_BACKOFF_LIMIT = 2`).
#[derive(Debug, Clone, PartialEq)]
pub struct HybridSamMtpGate {
    pub mtp_available: bool,
    pub mtp_draft_ms: f64,
    pub sam_rls: Qwen4OnlineRidgePredictor,
    pub mtp_rls: Qwen4OnlineRidgePredictor,
}

impl Default for HybridSamMtpGate {
    fn default() -> Self {
        Self::new(true, MTP_1L_SHORTLIST_16K_DRAFT_MS)
    }
}

impl HybridSamMtpGate {
    #[must_use]
    pub fn new(mtp_available: bool, mtp_draft_ms: f64) -> Self {
        Self {
            mtp_available,
            mtp_draft_ms,
            sam_rls: Qwen4OnlineRidgePredictor::new([0.04, 0.46, 0.36, 0.06, 0.04], 0.99, 8.0),
            mtp_rls: Qwen4OnlineRidgePredictor::new([0.10, 0.44, 0.34, 0.06, 0.04], 0.99, 8.0),
        }
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn select(
        &self,
        suffix_len: f64,
        avail_sam_drafts: usize,
        top1_margin: f64,
        mtp_top1_conf: f64,
        h_gpu: f64,
        ple_hit_rate: f64,
        vram_pressure: bool,
        ram_pressure: bool,
        step_wcet_ms: f64,
        quantize_f32: bool,
    ) -> HybridGateDecision {
        if !suffix_len.is_finite()
            || !top1_margin.is_finite()
            || !mtp_top1_conf.is_finite()
            || !h_gpu.is_finite()
            || !ple_hit_rate.is_finite()
            || !step_wcet_ms.is_finite()
            || !self.mtp_draft_ms.is_finite()
            || !self.sam_rls.is_healthy()
            || !self.mtp_rls.is_healthy()
        {
            return HybridGateDecision {
                mode: SpecDraftMode::None,
                m_width: 1,
                predicted_alpha: 0.0,
                est_ms_per_tok: estimate_qwen4_verify_step_ms(1, 0.0, 0.15, quantize_f32),
            };
        }

        let suf_i = if suffix_len <= 0.0 {
            0usize
        } else {
            suffix_len as usize
        };
        let avail_i = avail_sam_drafts.min(3);
        let mut margin = top1_margin.clamp(0.0, 1.0);
        let mut m_conf = mtp_top1_conf.clamp(0.0, 1.0);
        let mut hg = h_gpu.clamp(0.0, 1.0);
        let mut ph = ple_hit_rate.clamp(0.0, 1.0);
        let mut wcet = step_wcet_ms;
        let mut mtp_dms = self.mtp_draft_ms.max(0.0);

        if quantize_f32 {
            margin = qf32(margin);
            m_conf = qf32(m_conf);
            hg = qf32(hg);
            ph = qf32(ph);
            wcet = qf32(wcet);
            mtp_dms = qf32(mtp_dms);
        }

        let ple_net = if quantize_f32 {
            qf32(0.055 + 0.065 * (1.0 - ph))
        } else {
            0.055 + 0.065 * (1.0 - ph)
        };
        let j_m1 = estimate_qwen4_verify_step_ms(1, hg, ple_net, quantize_f32);

        let sam_feats = [1.0, (suf_i.min(8) as f64) / 8.0, margin, hg, ph];
        let mtp_feats = [1.0, m_conf, margin, hg, ph];
        let alpha_sam = self.sam_rls.predict(sam_feats, quantize_f32);
        let alpha_mtp = self.mtp_rls.predict(mtp_feats, quantize_f32);

        if vram_pressure || ram_pressure || wcet <= 0.0 {
            return HybridGateDecision {
                mode: SpecDraftMode::None,
                m_width: 1,
                predicted_alpha: 0.0,
                est_ms_per_tok: j_m1,
            };
        }

        let cz_sam = self.sam_rls.consec_zero;
        let cz_mtp = self.mtp_rls.consec_zero;

        let mut best_mode = SpecDraftMode::None;
        let mut best_m = 1usize;
        let mut best_alpha = 0.0f64;
        let mut best_j = if quantize_f32 {
            qf32(j_m1 * 0.975)
        } else {
            j_m1 * 0.975
        };

        let min_sam_suf = if self.mtp_available && m_conf >= 0.55 {
            3
        } else {
            2
        };
        if suf_i >= min_sam_suf
            && avail_i >= 1
            && cz_sam < CONSEC_ZERO_BACKOFF_LIMIT
            && margin >= 0.22
        {
            let cand_ms: &[usize] = if avail_i < 3 || suf_i < 4 {
                &[2]
            } else {
                &[2, 4]
            };
            for &m_cand in cand_ms {
                let v_ms = estimate_qwen4_verify_step_ms(m_cand, hg, ple_net, quantize_f32);
                let step_cost = if quantize_f32 {
                    qf32(SAM_DRAFT_MS + v_ms)
                } else {
                    SAM_DRAFT_MS + v_ms
                };
                if step_cost > wcet {
                    continue;
                }
                let mut exp_tau = 1.0f64;
                let mut a_pow = 1.0f64;
                for _ in 1..m_cand {
                    a_pow = if quantize_f32 {
                        qf32(a_pow * alpha_sam)
                    } else {
                        a_pow * alpha_sam
                    };
                    exp_tau = if quantize_f32 {
                        qf32(exp_tau + a_pow)
                    } else {
                        exp_tau + a_pow
                    };
                }
                let j_sam = if quantize_f32 {
                    qf32(step_cost / exp_tau)
                } else {
                    step_cost / exp_tau
                };
                if j_sam < best_j {
                    best_j = j_sam;
                    best_mode = SpecDraftMode::Sam;
                    best_m = m_cand;
                    best_alpha = alpha_sam;
                }
            }
        }

        if self.mtp_available
            && cz_mtp < CONSEC_ZERO_BACKOFF_LIMIT
            && m_conf >= 0.36
            && margin >= 0.24
        {
            for m_cand in [2usize, 3usize] {
                if m_cand == 3 && m_conf < 0.66 {
                    continue;
                }
                let draft_cost = if quantize_f32 {
                    qf32(((m_cand - 1) as f64) * mtp_dms)
                } else {
                    ((m_cand - 1) as f64) * mtp_dms
                };
                let v_ms = estimate_qwen4_verify_step_ms(m_cand, hg, ple_net, quantize_f32);
                let step_cost = if quantize_f32 {
                    qf32(draft_cost + v_ms)
                } else {
                    draft_cost + v_ms
                };
                if step_cost > wcet {
                    continue;
                }
                let mut exp_tau = 1.0f64;
                let mut a_pow = 1.0f64;
                for _ in 1..m_cand {
                    a_pow = if quantize_f32 {
                        qf32(a_pow * alpha_mtp)
                    } else {
                        a_pow * alpha_mtp
                    };
                    exp_tau = if quantize_f32 {
                        qf32(exp_tau + a_pow)
                    } else {
                        exp_tau + a_pow
                    };
                }
                let j_mtp = if quantize_f32 {
                    qf32(step_cost / exp_tau)
                } else {
                    step_cost / exp_tau
                };
                if j_mtp < best_j {
                    best_j = j_mtp;
                    best_mode = SpecDraftMode::Mtp;
                    best_m = m_cand;
                    best_alpha = alpha_mtp;
                }
            }
        }

        if best_mode == SpecDraftMode::None {
            let fallback_alpha = (if suf_i >= 2 { alpha_sam } else { 0.0 }).max(alpha_mtp);
            return HybridGateDecision {
                mode: SpecDraftMode::None,
                m_width: 1,
                predicted_alpha: fallback_alpha,
                est_ms_per_tok: j_m1,
            };
        }
        HybridGateDecision {
            mode: best_mode,
            m_width: best_m,
            predicted_alpha: best_alpha,
            est_ms_per_tok: best_j,
        }
    }

    /// v3.4/v3.6 `T >= 0` single-path `HybridSamMtpGate` selector (`U2-3`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn select_v34(
        &self,
        suffix_len: f64,
        avail_sam_drafts: usize,
        top1_margin: f64,
        mtp_top1_conf: f64,
        h_gpu: f64,
        ple_hit_rate: f64,
        temperature: f32,
        target_peak_prob: f32,
        has_deltanet: bool,
        vram_pressure: bool,
        ram_pressure: bool,
        step_wcet_ms: f64,
        quantize_f32: bool,
    ) -> HybridGateDecision {
        if !suffix_len.is_finite()
            || !top1_margin.is_finite()
            || !mtp_top1_conf.is_finite()
            || !h_gpu.is_finite()
            || !ple_hit_rate.is_finite()
            || !temperature.is_finite()
            || !target_peak_prob.is_finite()
            || !step_wcet_ms.is_finite()
            || !self.mtp_draft_ms.is_finite()
            || !self.sam_rls.is_healthy()
            || !self.mtp_rls.is_healthy()
        {
            return HybridGateDecision {
                mode: SpecDraftMode::None,
                m_width: 1,
                predicted_alpha: 0.0,
                est_ms_per_tok: estimate_qwen4_verify_step_ms_v34(
                    1,
                    0.0,
                    0.15,
                    has_deltanet,
                    quantize_f32,
                ),
            };
        }

        let suf_i = if suffix_len <= 0.0 {
            0usize
        } else {
            suffix_len as usize
        };
        let avail_i = avail_sam_drafts.min(3);
        let mut margin = top1_margin.clamp(0.0, 1.0);
        let mut m_conf = mtp_top1_conf.clamp(0.0, 1.0);
        let mut hg = h_gpu.clamp(0.0, 1.0);
        let mut ph = ple_hit_rate.clamp(0.0, 1.0);
        let mut wcet = step_wcet_ms;
        let mut mtp_dms = self.mtp_draft_ms.max(0.0);

        if quantize_f32 {
            margin = qf32(margin);
            m_conf = qf32(m_conf);
            hg = qf32(hg);
            ph = qf32(ph);
            wcet = qf32(wcet);
            mtp_dms = qf32(mtp_dms);
        }

        let ple_net = if quantize_f32 {
            qf32(0.055 + 0.065 * (1.0 - ph))
        } else {
            0.055 + 0.065 * (1.0 - ph)
        };
        let j_m1 = estimate_qwen4_verify_step_ms_v34(1, hg, ple_net, has_deltanet, quantize_f32);

        let sam_feats = [1.0, (suf_i.min(8) as f64) / 8.0, margin, hg, ph];
        let mtp_feats = [1.0, m_conf, margin, hg, ph];
        let alpha_sam = self.sam_rls.predict(sam_feats, quantize_f32);
        let alpha_mtp = self.mtp_rls.predict(mtp_feats, quantize_f32);

        if vram_pressure || ram_pressure || wcet <= 0.0 {
            return HybridGateDecision {
                mode: SpecDraftMode::None,
                m_width: 1,
                predicted_alpha: 0.0,
                est_ms_per_tok: j_m1,
            };
        }

        let cz_sam = self.sam_rls.consec_zero;
        let cz_mtp = self.mtp_rls.consec_zero;
        let sam_allowed = sam_peak_prob_allows_draft(
            target_peak_prob,
            temperature,
            DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
        );

        let mut best_mode = SpecDraftMode::None;
        let mut best_m = 1usize;
        let mut best_alpha = 0.0f64;
        let mut best_j = if quantize_f32 {
            qf32(j_m1 * 0.975)
        } else {
            j_m1 * 0.975
        };

        let min_sam_suf = if self.mtp_available && m_conf >= 0.55 {
            3
        } else {
            2
        };
        if sam_allowed
            && suf_i >= min_sam_suf
            && avail_i >= 1
            && cz_sam < CONSEC_ZERO_BACKOFF_LIMIT
            && margin >= 0.22
        {
            let cand_ms: &[usize] = if avail_i < 3 || suf_i < 4 {
                &[2]
            } else {
                &[2, 4]
            };
            for &m_cand in cand_ms {
                let v_ms = estimate_qwen4_verify_step_ms_v34(
                    m_cand,
                    hg,
                    ple_net,
                    has_deltanet,
                    quantize_f32,
                );
                let step_cost = if quantize_f32 {
                    qf32(SAM_DRAFT_MS + v_ms)
                } else {
                    SAM_DRAFT_MS + v_ms
                };
                if step_cost > wcet {
                    continue;
                }
                let exp_tau = expected_accepted_tokens_geometric_decay(
                    alpha_sam,
                    m_cand,
                    f64::from(DEFAULT_SAM_DEPTH_DECAY_GAMMA),
                );
                let j_sam = if quantize_f32 {
                    qf32(step_cost / exp_tau)
                } else {
                    step_cost / exp_tau
                };
                if j_sam < best_j {
                    best_j = j_sam;
                    best_mode = SpecDraftMode::Sam;
                    best_m = m_cand;
                    best_alpha = alpha_sam;
                }
            }
        }

        if self.mtp_available
            && cz_mtp < CONSEC_ZERO_BACKOFF_LIMIT
            && m_conf >= 0.36
            && margin >= 0.24
        {
            for m_cand in [2usize, 3usize, 4usize] {
                if m_cand >= 3 && m_conf < 0.66 {
                    continue;
                }
                let draft_cost = if quantize_f32 {
                    qf32(((m_cand - 1) as f64) * mtp_dms)
                } else {
                    ((m_cand - 1) as f64) * mtp_dms
                };
                let v_ms = estimate_qwen4_verify_step_ms_v34(
                    m_cand,
                    hg,
                    ple_net,
                    has_deltanet,
                    quantize_f32,
                );
                let step_cost = if quantize_f32 {
                    qf32(draft_cost + v_ms)
                } else {
                    draft_cost + v_ms
                };
                if step_cost > wcet {
                    continue;
                }
                let exp_tau = expected_accepted_tokens_geometric_decay(
                    alpha_mtp,
                    m_cand,
                    f64::from(DEFAULT_MTP_DEPTH_DECAY_GAMMA),
                );
                let j_mtp = if quantize_f32 {
                    qf32(step_cost / exp_tau)
                } else {
                    step_cost / exp_tau
                };
                if j_mtp < best_j {
                    best_j = j_mtp;
                    best_mode = SpecDraftMode::Mtp;
                    best_m = m_cand;
                    best_alpha = alpha_mtp;
                }
            }
        }

        if best_mode == SpecDraftMode::None {
            let fallback_alpha = (if suf_i >= 2 && sam_allowed {
                alpha_sam
            } else {
                0.0
            })
            .max(alpha_mtp);
            return HybridGateDecision {
                mode: SpecDraftMode::None,
                m_width: 1,
                predicted_alpha: fallback_alpha,
                est_ms_per_tok: j_m1,
            };
        }
        HybridGateDecision {
            mode: best_mode,
            m_width: best_m,
            predicted_alpha: best_alpha,
            est_ms_per_tok: best_j,
        }
    }
}
