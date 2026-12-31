// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O `T >= 0` exact Leviathan-Chen speculative sampling, v3.5 online cost-ratio
//! EMA speculation width gate (`M in {1, 2, 4}`, zero hardcoded ms constants), and
//! `PromptLookup` -> `1L MTP` -> peak-prob `SAM` draft cascade (`#![forbid(unsafe_code)]`).

use saebyeok_contract::SpecWidthBucket;

use crate::prompt_lookup::PromptLookupRing;
use crate::shortlist::ShortlistCap;

pub use crate::speculation_sampling::{
    argmax_logits_f32, argmax_probs_f64, sample_categorical_f64, sample_logits_extended_f32,
    sample_logits_extended_seeded_f32, softmax_probs_f64, softmax_probs_top_p_f64,
    xorshift64_unit_f64, ExtendedSamplingParams,
};

pub const DEFAULT_MTP_DEPTH_DECAY_GAMMA: f32 = 0.78;
pub const DEFAULT_SAM_DEPTH_DECAY_GAMMA: f32 = 0.82;
pub const MAX_SPECULATIVE_VERIFY_WIDTH: usize = 4;
pub const DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB: f32 = 0.45;
pub const SPEC_EMA_OLD_WEIGHT: f64 = 0.8;
pub const SPEC_EMA_NEW_WEIGHT: f64 = 0.2;
pub const EXPLORE_INTERVAL_ROUNDS: u32 = 32;
pub const SPEC_MIN_ROUND_MS: f64 = 1e-3;
pub const SPEC_ZERO_ACCEPT_STREAK_LIMIT: u32 = 2;
pub const DELTANET_SEQUENTIAL_S_STATE_COST_MS: f64 = 0.32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SpeculationDraftSource {
    #[default]
    DisabledM1,
    PromptLookupNgram,
    Native1LMtp,
    SuffixAutomatonSam,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeculationConfig {
    pub max_verify_width: usize,
    pub shortlist_cap: ShortlistCap,
    pub mtp_depth_decay_gamma: f32,
    pub sam_depth_decay_gamma: f32,
    pub ridge_min_accept_prob: f32,
    pub enable_mtp: bool,
    pub enable_sam_fallback: bool,
}

impl Default for SpeculationConfig {
    fn default() -> Self {
        Self {
            max_verify_width: MAX_SPECULATIVE_VERIFY_WIDTH,
            shortlist_cap: ShortlistCap::Cap16K,
            mtp_depth_decay_gamma: DEFAULT_MTP_DEPTH_DECAY_GAMMA,
            sam_depth_decay_gamma: DEFAULT_SAM_DEPTH_DECAY_GAMMA,
            ridge_min_accept_prob: 0.55,
            enable_mtp: true,
            enable_sam_fallback: true,
        }
    }
}

impl SpeculationConfig {
    #[must_use]
    pub const fn clamped_verify_width(&self) -> usize {
        if self.max_verify_width == 0 {
            1
        } else if self.max_verify_width > MAX_SPECULATIVE_VERIFY_WIDTH {
            MAX_SPECULATIVE_VERIFY_WIDTH
        } else {
            self.max_verify_width
        }
    }
}

/// v3.5 online cost-ratio EMA speculation width controller (`M in {1, 2, 4}`, `0` hardcoded ms).
#[derive(Debug, Clone, PartialEq)]
pub struct OnlineCostRatioSpecGate {
    ema_tok_per_ms: [f64; 3],
    counts: [u64; 3],
    rounds_since_explore: u32,
    explore_cursor: usize,
    consec_zero_accept: u32,
    fail_closed_m1: bool,
}

impl Default for OnlineCostRatioSpecGate {
    fn default() -> Self {
        Self::new()
    }
}

impl OnlineCostRatioSpecGate {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ema_tok_per_ms: [0.0; 3],
            counts: [0; 3],
            rounds_since_explore: 0,
            explore_cursor: 0,
            consec_zero_accept: 0,
            fail_closed_m1: false,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    #[must_use]
    pub const fn ema_tok_per_ms(&self) -> [f64; 3] {
        self.ema_tok_per_ms
    }

    #[inline]
    #[must_use]
    pub const fn bucket_counts(&self) -> [u64; 3] {
        self.counts
    }

    #[inline]
    #[must_use]
    pub const fn is_fail_closed(&self) -> bool {
        self.fail_closed_m1 || self.consec_zero_accept >= SPEC_ZERO_ACCEPT_STREAK_LIMIT
    }

    #[inline]
    #[must_use]
    pub const fn consec_zero_accept(&self) -> u32 {
        self.consec_zero_accept
    }

    #[inline]
    #[must_use]
    pub fn best_bucket(&self) -> SpecWidthBucket {
        let mut best_idx = 0usize;
        let mut best_val = self.ema_tok_per_ms[0];
        for i in 1..3 {
            let v = self.ema_tok_per_ms[i];
            if v.is_finite() && (!best_val.is_finite() || v > best_val) {
                best_val = v;
                best_idx = i;
            }
        }
        SpecWidthBucket::from_index(best_idx)
    }

    #[must_use]
    pub fn select_bucket(&mut self) -> SpecWidthBucket {
        if self.is_fail_closed() {
            return SpecWidthBucket::M1;
        }
        for idx in 0..3 {
            if self.counts[idx] == 0 {
                return SpecWidthBucket::from_index(idx);
            }
        }
        let best_idx = self.best_bucket().as_index();
        if self.rounds_since_explore >= EXPLORE_INTERVAL_ROUNDS {
            self.rounds_since_explore = 0;
            let mut neighbors = [0usize; 2];
            let mut n_idx = 0usize;
            for idx in 0..3 {
                if idx != best_idx {
                    neighbors[n_idx] = idx;
                    n_idx += 1;
                }
            }
            let probe_idx = neighbors[self.explore_cursor & 1];
            self.explore_cursor = self.explore_cursor.wrapping_add(1);
            return SpecWidthBucket::from_index(probe_idx);
        }
        self.rounds_since_explore = self.rounds_since_explore.saturating_add(1);
        SpecWidthBucket::from_index(best_idx)
    }

    pub fn observe(
        &mut self,
        bucket: SpecWidthBucket,
        accepted_tokens: usize,
        round_ms: f64,
    ) -> f64 {
        let idx = bucket.as_index();
        if !round_ms.is_finite() || round_ms <= 0.0 {
            self.fail_closed_m1 = true;
            return self.ema_tok_per_ms[idx];
        }
        if accepted_tokens == 0 {
            self.consec_zero_accept = self.consec_zero_accept.saturating_add(1);
        } else {
            self.consec_zero_accept = 0;
            self.fail_closed_m1 = false;
        }

        let rate = (accepted_tokens as f64) / round_ms.max(SPEC_MIN_ROUND_MS);
        if !rate.is_finite() {
            self.fail_closed_m1 = true;
            return self.ema_tok_per_ms[idx];
        }
        if self.counts[idx] == 0 {
            self.ema_tok_per_ms[idx] = rate;
        } else {
            self.ema_tok_per_ms[idx] =
                SPEC_EMA_OLD_WEIGHT * self.ema_tok_per_ms[idx] + SPEC_EMA_NEW_WEIGHT * rate;
        }
        self.counts[idx] = self.counts[idx].saturating_add(1);
        self.ema_tok_per_ms[idx]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DraftProposal {
    pub source: SpeculationDraftSource,
    pub tokens: [u32; MAX_SPECULATIVE_VERIFY_WIDTH - 1],
    pub len: usize,
    pub matched_ngram_len: usize,
}

impl DraftProposal {
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.tokens[..self.len]
    }
}

#[must_use]
pub fn propose_speculative_drafts(
    bucket: SpecWidthBucket,
    prompt_lookup: &PromptLookupRing,
    mtp_drafts: &[u32],
    sam_drafts: &[u32],
    target_peak_prob: f32,
    temperature: f32,
    config: &SpeculationConfig,
) -> DraftProposal {
    let max_draft = bucket
        .as_width()
        .saturating_sub(1)
        .min(config.clamped_verify_width().saturating_sub(1));
    if max_draft == 0 {
        return DraftProposal::default();
    }

    let mut tokens = [0u32; MAX_SPECULATIVE_VERIFY_WIDTH - 1];
    let (pl_count, pl_ngram) =
        prompt_lookup.propose_continuation_with_match_len(3, max_draft, &mut tokens);
    if pl_count > 0 {
        return DraftProposal {
            source: SpeculationDraftSource::PromptLookupNgram,
            tokens,
            len: pl_count,
            matched_ngram_len: pl_ngram,
        };
    }

    if config.enable_mtp && !mtp_drafts.is_empty() {
        let count = mtp_drafts.len().min(max_draft);
        tokens[..count].copy_from_slice(&mtp_drafts[..count]);
        return DraftProposal {
            source: SpeculationDraftSource::Native1LMtp,
            tokens,
            len: count,
            matched_ngram_len: 0,
        };
    }

    if config.enable_sam_fallback
        && !sam_drafts.is_empty()
        && sam_peak_prob_allows_draft(
            target_peak_prob,
            temperature,
            DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB,
        )
    {
        let count = sam_drafts.len().min(max_draft);
        tokens[..count].copy_from_slice(&sam_drafts[..count]);
        return DraftProposal {
            source: SpeculationDraftSource::SuffixAutomatonSam,
            tokens,
            len: count,
            matched_ngram_len: 0,
        };
    }

    DraftProposal::default()
}

#[inline]
#[must_use]
pub fn speculative_accept_prob(p_target: f64, p_draft: f64) -> f64 {
    if !p_target.is_finite() || !p_draft.is_finite() || p_target <= 0.0 {
        return 0.0;
    }
    if p_draft <= 0.0 {
        return 1.0;
    }
    (p_target / p_draft).clamp(0.0, 1.0)
}

#[must_use]
pub fn leviathan_chen_residual_distribution(p_target: &[f64], p_draft: &[f64]) -> Vec<f64> {
    let n = p_target.len();
    if n == 0 {
        return Vec::new();
    }
    let mut res = vec![0.0f64; n];
    let mut z = 0.0f64;
    for i in 0..n {
        let pt = if p_target[i].is_finite() {
            p_target[i].max(0.0)
        } else {
            0.0
        };
        let pd = if i < p_draft.len() && p_draft[i].is_finite() {
            p_draft[i].max(0.0)
        } else {
            0.0
        };
        let diff = (pt - pd).max(0.0);
        res[i] = diff;
        z += diff;
    }
    if z > 1e-15 && z.is_finite() {
        let inv_z = 1.0 / z;
        for r in &mut res {
            *r *= inv_z;
        }
        return res;
    }

    let mut z_t = 0.0f64;
    for (r, &pt) in res.iter_mut().zip(p_target.iter()) {
        let v = if pt.is_finite() { pt.max(0.0) } else { 0.0 };
        *r = v;
        z_t += v;
    }
    if z_t > 0.0 && z_t.is_finite() {
        let inv = 1.0 / z_t;
        for r in &mut res {
            *r *= inv;
        }
    } else {
        res[0] = 1.0;
    }
    res
}

pub fn leviathan_chen_emitted_distribution(
    p_target: &[f64],
    p_draft: &[f64],
) -> Result<(Vec<f64>, f64), &'static str> {
    if p_target.is_empty() || p_target.len() != p_draft.len() {
        return Err("target and draft probability vectors must be non-empty and equal length");
    }
    let n = p_target.len();
    let mut accepted_mass = vec![0.0f64; n];
    let mut expected_accept = 0.0f64;
    for i in 0..n {
        let pt = p_target[i];
        let pd = p_draft[i];
        if !pt.is_finite() || !pd.is_finite() || pt < 0.0 || pd < 0.0 {
            return Err("non-finite or negative probability entry");
        }
        let acc = if pd > 0.0 {
            pd * speculative_accept_prob(pt, pd)
        } else {
            0.0
        };
        accepted_mass[i] = acc;
        expected_accept += acc;
    }
    let reject_prob = (1.0 - expected_accept).max(0.0);
    let residual = leviathan_chen_residual_distribution(p_target, p_draft);
    let mut emitted = vec![0.0f64; n];
    let mut total = 0.0f64;
    for i in 0..n {
        emitted[i] = accepted_mass[i] + reject_prob * residual[i];
        total += emitted[i];
    }
    Ok((emitted, total))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeStepOutcome {
    pub accepted_drafts: usize,
    pub accepted_tau: usize,
    pub emitted_tokens: Vec<u32>,
    pub bonus_from_residual: bool,
}

pub fn speculative_verify_step_exact(
    draft_tokens: &[u32],
    draft_probs_per_pos: &[&[f64]],
    target_probs_per_pos: &[&[f64]],
    temperature: f32,
    rng_state: &mut u64,
) -> Result<SpeculativeStepOutcome, &'static str> {
    let k = draft_tokens.len();
    if draft_probs_per_pos.len() != k || target_probs_per_pos.len() != k + 1 {
        return Err("speculative_verify_step_exact slice length mismatch");
    }
    let vocab = target_probs_per_pos[0].len();
    if vocab == 0 {
        return Err("empty target probability vector");
    }
    for p in target_probs_per_pos {
        if p.len() != vocab {
            return Err("inconsistent target vocab length across batch");
        }
    }
    for q in draft_probs_per_pos {
        if q.len() != vocab {
            return Err("inconsistent draft vocab length across batch");
        }
    }

    let mut emitted = Vec::with_capacity(k + 1);
    let greedy = !temperature.is_finite() || temperature <= 1e-6;
    if greedy {
        for j in 0..k {
            let target_tok = argmax_probs_f64(target_probs_per_pos[j]) as u32;
            emitted.push(target_tok);
            if draft_tokens[j] != target_tok {
                return Ok(SpeculativeStepOutcome {
                    accepted_drafts: j,
                    accepted_tau: j + 1,
                    emitted_tokens: emitted,
                    bonus_from_residual: true,
                });
            }
        }
        emitted.push(argmax_probs_f64(target_probs_per_pos[k]) as u32);
        return Ok(SpeculativeStepOutcome {
            accepted_drafts: k,
            accepted_tau: k + 1,
            emitted_tokens: emitted,
            bonus_from_residual: false,
        });
    }

    for j in 0..k {
        let d_tok = draft_tokens[j] as usize;
        let p_t = target_probs_per_pos[j].get(d_tok).copied().unwrap_or(0.0);
        let p_d = draft_probs_per_pos[j].get(d_tok).copied().unwrap_or(0.0);
        if xorshift64_unit_f64(rng_state) < speculative_accept_prob(p_t, p_d) {
            emitted.push(draft_tokens[j]);
        } else {
            let res = leviathan_chen_residual_distribution(
                target_probs_per_pos[j],
                draft_probs_per_pos[j],
            );
            emitted.push(sample_categorical_f64(&res, xorshift64_unit_f64(rng_state)));
            return Ok(SpeculativeStepOutcome {
                accepted_drafts: j,
                accepted_tau: j + 1,
                emitted_tokens: emitted,
                bonus_from_residual: true,
            });
        }
    }

    emitted.push(sample_categorical_f64(
        target_probs_per_pos[k],
        xorshift64_unit_f64(rng_state),
    ));
    Ok(SpeculativeStepOutcome {
        accepted_drafts: k,
        accepted_tau: k + 1,
        emitted_tokens: emitted,
        bonus_from_residual: false,
    })
}

pub fn speculative_verify_sam_point_mass_exact(
    draft_tokens: &[u32],
    target_probs_per_pos: &[&[f64]],
    temperature: f32,
    rng_state: &mut u64,
) -> Result<SpeculativeStepOutcome, &'static str> {
    let k = draft_tokens.len();
    if target_probs_per_pos.len() != k + 1 {
        return Err("target_probs_per_pos length must equal draft_tokens.len() + 1");
    }
    let vocab = target_probs_per_pos[0].len();
    if vocab == 0 {
        return Err("empty target probability vector");
    }

    let mut emitted = Vec::with_capacity(k + 1);
    let greedy = !temperature.is_finite() || temperature <= 1e-6;
    if greedy {
        for j in 0..k {
            let target_tok = argmax_probs_f64(target_probs_per_pos[j]) as u32;
            emitted.push(target_tok);
            if draft_tokens[j] != target_tok {
                return Ok(SpeculativeStepOutcome {
                    accepted_drafts: j,
                    accepted_tau: j + 1,
                    emitted_tokens: emitted,
                    bonus_from_residual: true,
                });
            }
        }
        emitted.push(argmax_probs_f64(target_probs_per_pos[k]) as u32);
        return Ok(SpeculativeStepOutcome {
            accepted_drafts: k,
            accepted_tau: k + 1,
            emitted_tokens: emitted,
            bonus_from_residual: false,
        });
    }

    let mut res_buf = vec![0.0f64; vocab];
    for j in 0..k {
        let p = target_probs_per_pos[j];
        if p.len() != vocab {
            return Err("inconsistent target vocab length");
        }
        let d_idx = draft_tokens[j] as usize;
        let p_d = p
            .get(d_idx)
            .copied()
            .filter(|v| v.is_finite())
            .map_or(0.0, |v| v.clamp(0.0, 1.0));
        if xorshift64_unit_f64(rng_state) < p_d {
            emitted.push(draft_tokens[j]);
        } else {
            let mut z = 0.0f64;
            for (idx, (&pt, dst)) in p.iter().zip(res_buf.iter_mut()).enumerate() {
                let v = if idx == d_idx || !pt.is_finite() {
                    0.0
                } else {
                    pt.max(0.0)
                };
                *dst = v;
                z += v;
            }
            let sampled = if z > 1e-15 && z.is_finite() {
                let inv_z = 1.0 / z;
                for dst in &mut res_buf {
                    *dst *= inv_z;
                }
                sample_categorical_f64(&res_buf, xorshift64_unit_f64(rng_state))
            } else {
                d_idx as u32
            };
            emitted.push(sampled);
            return Ok(SpeculativeStepOutcome {
                accepted_drafts: j,
                accepted_tau: j + 1,
                emitted_tokens: emitted,
                bonus_from_residual: true,
            });
        }
    }

    emitted.push(sample_categorical_f64(
        target_probs_per_pos[k],
        xorshift64_unit_f64(rng_state),
    ));
    Ok(SpeculativeStepOutcome {
        accepted_drafts: k,
        accepted_tau: k + 1,
        emitted_tokens: emitted,
        bonus_from_residual: false,
    })
}

#[inline]
#[must_use]
pub fn sam_peak_prob_allows_draft(
    target_peak_prob: f32,
    temperature: f32,
    min_peak_prob: f32,
) -> bool {
    if !temperature.is_finite() || temperature <= 1e-6 {
        return true;
    }
    if !target_peak_prob.is_finite() || !min_peak_prob.is_finite() {
        return false;
    }
    target_peak_prob >= min_peak_prob.clamp(0.0, 1.0)
}

#[must_use]
pub fn expected_accepted_tokens_geometric_decay(
    alpha_0: f64,
    m_width: usize,
    depth_decay_gamma: f64,
) -> f64 {
    if m_width <= 1 || !alpha_0.is_finite() || !depth_decay_gamma.is_finite() {
        return 1.0;
    }
    let a0 = alpha_0.clamp(0.0, 1.0);
    let gamma = depth_decay_gamma.clamp(0.0, 1.0);
    let m_eff = m_width.min(MAX_SPECULATIVE_VERIFY_WIDTH);
    let mut tau_hat = 1.0f64;
    let mut survival = 1.0f64;
    let mut gamma_pow = 1.0f64;
    for _j in 0..(m_eff - 1) {
        let alpha_j = (a0 * gamma_pow).clamp(0.0, 1.0);
        survival *= alpha_j;
        tau_hat += survival;
        gamma_pow *= gamma;
    }
    tau_hat
}

/// Sequential `Gated DeltaNet` `S`-state update latency overhead (`+0.32 ms * (M - 1)`).
#[inline]
#[must_use]
pub const fn deltanet_sequential_s_state_cost_ms(m_width: usize, has_deltanet: bool) -> f64 {
    if !has_deltanet || m_width <= 1 {
        return 0.0;
    }
    DELTANET_SEQUENTIAL_S_STATE_COST_MS * ((m_width - 1) as f64)
}

#[must_use]
pub fn propose_next_speculative_drafts(
    gate: &mut OnlineCostRatioSpecGate,
    prompt_lookup: &PromptLookupRing,
    mtp_drafts: &[u32],
    sam_drafts: &[u32],
    target_peak_prob: f32,
    temperature: f32,
    config: &SpeculationConfig,
) -> (SpecWidthBucket, DraftProposal) {
    let bucket = gate.select_bucket();
    let proposal = propose_speculative_drafts(
        bucket,
        prompt_lookup,
        mtp_drafts,
        sam_drafts,
        target_peak_prob,
        temperature,
        config,
    );
    (bucket, proposal)
}
