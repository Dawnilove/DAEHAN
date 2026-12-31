// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Teacher-forced multi-domain Perplexity (`PPL`) and Kullback-Leibler Divergence (`KLD`)
//! evaluator for `v3.4+` `W4` (`IQ4_XS` / `Q4_K`) quality-gate verification (`<= +1.50%` PPL delta).
//!
//! Strictly single-model VRAM residency: [`compare_models_ppl_kld`] evaluates the baseline model,
//! explicitly calls `release_gpu_resources()` and drops the baseline engine (`0 B` VRAM overlap),
//! and only then loads the candidate model over the exact same tokenized corpus.

use std::path::Path;
use std::time::Instant;

use saebyeok_contract::KvQuantMode;
use saebyeok_core::{json_escape_str, MIN_VRAM_HEADROOM_PCT};

use crate::composable_engine::UnifiedComposableEngine;

/// Default maximum tokens evaluated per domain (`3 * 64 = 192` tokens -> `<= 190 MiB` KLD RAM
/// even for `248,320`-vocab models, deterministic across reference 12 GiB VRAM hosts).
pub const DEFAULT_PPL_MAX_TOKENS_PER_DOMAIN: usize = 64;

/// Default `v3.4` quality-gate ceiling (`<= +1.50%` relative perplexity increase over baseline).
pub const V34_PPL_DELTA_GATE_PCT: f64 = 1.50;

/// Fixed 3-domain deterministic evaluation corpus (`WikiText-2` style prose, Korean analytical
/// prose, and systems Rust code) for reproducible integration/hardware `PPL/KLD` gating.
pub const DEFAULT_PPL_EVAL_CORPUS: &[(&str, &str)] = &[
    (
        "wikitext2",
        "Virtual memory management in modern operating systems separates the address space seen by \
         user processes from physical memory frames through multi-level page tables and translation \
         lookaside buffers. When large neural language models exceed available accelerator memory, \
         deterministic paging and asynchronous direct memory access allow active parameter blocks \
         to stream across the host interconnect while preserving numerical consistency across tiers.",
    ),
    (
        "korean_prose",
        "현대 리눅스 커널의 페이지 캐시와 비동기 직접 입출력 경로는 고대역폭 인공지능 추론 엔진에서 \
         메모리 병목을 해소하는 핵심 기반입니다. 제한된 그래픽 메모리 환경에서도 계층적 전문가 캐시와 \
         정밀한 양자화 연산을 결합하면 응답 품질의 손실을 최소화하면서 일관된 처리량을 유지할 수 있습니다.",
    ),
    (
        "rust_code",
        "pub struct RingCursor { head: usize, tail: usize, mask: usize }\n\
         impl RingCursor {\n\
             pub const fn new(power_of_two_cap: usize) -> Self {\n\
                 Self { head: 0, tail: 0, mask: power_of_two_cap.saturating_sub(1) }\n\
             }\n\
             pub const fn len(&self) -> usize { self.head.wrapping_sub(self.tail) }\n\
             pub fn try_push(&mut self) -> Option<usize> {\n\
                 if self.len() > self.mask { return None; }\n\
                 let slot = self.head & self.mask;\n\
                 self.head = self.head.wrapping_add(1);\n\
                 Some(slot)\n\
             }\n\
         }\n",
    ),
];

/// Per-domain teacher-forced perplexity summary for a single model.
#[derive(Debug, Clone)]
pub struct PplDomainMetrics {
    pub domain: String,
    pub eval_tokens: usize,
    pub mean_nll: f64,
    pub ppl: f64,
}

/// Full multi-domain teacher-forced perplexity report for a single model.
#[derive(Debug, Clone)]
pub struct ModelPplReport {
    pub model_dir: String,
    pub total_eval_tokens: usize,
    pub mean_nll: f64,
    pub ppl: f64,
    pub elapsed_ms: f64,
    pub domains: Vec<PplDomainMetrics>,
}

/// Per-domain baseline vs candidate `PPL` + `KLD` comparison metrics.
#[derive(Debug, Clone)]
pub struct PplCompareDomainMetrics {
    pub domain: String,
    pub eval_tokens: usize,
    pub baseline_ppl: f64,
    pub candidate_ppl: f64,
    pub ppl_delta_pct: f64,
    pub mean_kld: f64,
}

/// Complete baseline vs candidate teacher-forced `PPL` + `KLD` comparison report.
#[derive(Debug, Clone)]
pub struct PplCompareReport {
    pub baseline_dir: String,
    pub candidate_dir: String,
    pub total_eval_tokens: usize,
    pub baseline_mean_nll: f64,
    pub candidate_mean_nll: f64,
    pub baseline_ppl: f64,
    pub candidate_ppl: f64,
    pub ppl_delta_pct: f64,
    pub mean_kld: f64,
    pub quality_gate_pass: bool,
    pub elapsed_ms: f64,
    pub domains: Vec<PplCompareDomainMetrics>,
}

impl ModelPplReport {
    /// Render deterministic compact JSON (`0` external crates).
    #[must_use]
    pub fn to_json(&self) -> String {
        let doms: Vec<String> = self
            .domains
            .iter()
            .map(|d| {
                format!(
                    "{{\"domain\":{},\"eval_tokens\":{},\"mean_nll\":{:.6},\"ppl\":{:.6}}}",
                    json_escape_str(&d.domain),
                    d.eval_tokens,
                    d.mean_nll,
                    d.ppl
                )
            })
            .collect();
        format!(
            "{{\n\
             \x20 \"model_dir\": {},\n\
             \x20 \"total_eval_tokens\": {},\n\
             \x20 \"mean_nll\": {:.6},\n\
             \x20 \"ppl\": {:.6},\n\
             \x20 \"elapsed_ms\": {:.3},\n\
             \x20 \"domains\": [{}]\n\
             }}\n",
            json_escape_str(&self.model_dir),
            self.total_eval_tokens,
            self.mean_nll,
            self.ppl,
            self.elapsed_ms,
            doms.join(", "),
        )
    }
}

impl PplCompareReport {
    /// Render deterministic compact JSON (`0` external crates).
    #[must_use]
    pub fn to_json(&self) -> String {
        let doms: Vec<String> = self
            .domains
            .iter()
            .map(|d| {
                format!(
                    "{{\"domain\":{},\"eval_tokens\":{},\"baseline_ppl\":{:.6},\"candidate_ppl\":{:.6},\"ppl_delta_pct\":{:.6},\"mean_kld\":{:.6}}}",
                    json_escape_str(&d.domain),
                    d.eval_tokens,
                    d.baseline_ppl,
                    d.candidate_ppl,
                    d.ppl_delta_pct,
                    d.mean_kld
                )
            })
            .collect();
        format!(
            "{{\n\
             \x20 \"baseline_dir\": {},\n\
             \x20 \"candidate_dir\": {},\n\
             \x20 \"total_eval_tokens\": {},\n\
             \x20 \"baseline_mean_nll\": {:.6},\n\
             \x20 \"candidate_mean_nll\": {:.6},\n\
             \x20 \"baseline_ppl\": {:.6},\n\
             \x20 \"candidate_ppl\": {:.6},\n\
             \x20 \"ppl_delta_pct\": {:.6},\n\
             \x20 \"mean_kld\": {:.6},\n\
             \x20 \"quality_gate_pass\": {},\n\
             \x20 \"elapsed_ms\": {:.3},\n\
             \x20 \"domains\": [{}]\n\
             }}\n",
            json_escape_str(&self.baseline_dir),
            json_escape_str(&self.candidate_dir),
            self.total_eval_tokens,
            self.baseline_mean_nll,
            self.candidate_mean_nll,
            self.baseline_ppl,
            self.candidate_ppl,
            self.ppl_delta_pct,
            self.mean_kld,
            self.quality_gate_pass,
            self.elapsed_ms,
            doms.join(", "),
        )
    }
}

/// Compute exact masked `f64` log-softmax NLL for `target_tok` and optionally write per-vocab
/// `f32` log-probabilities into `out_log_probs` (`-inf` on masked/invalid tokens).
pub(crate) fn masked_log_softmax_f64_to_f32(
    logits: &[f32],
    valid_mask: &[bool],
    target_tok: u32,
    out_log_probs: Option<&mut Vec<f32>>,
) -> Result<f64, String> {
    let n = logits.len().min(valid_mask.len());
    if n == 0 {
        return Err("teacher-forced eval received empty logits/vocab mask".to_owned());
    }
    let mut max_v = f64::NEG_INFINITY;
    for i in 0..n {
        if valid_mask[i] && logits[i].is_finite() {
            let v = f64::from(logits[i]);
            if v > max_v {
                max_v = v;
            }
        }
    }
    if !max_v.is_finite() {
        return Err("teacher-forced eval encountered all non-finite/masked logits".to_owned());
    }
    let mut sum_exp = 0.0f64;
    for i in 0..n {
        if valid_mask[i] && logits[i].is_finite() {
            sum_exp += (f64::from(logits[i]) - max_v).exp();
        }
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err("teacher-forced eval softmax normalizer underflowed".to_owned());
    }
    let lse = max_v + sum_exp.ln();
    let tid = target_tok as usize;
    if tid >= n || !valid_mask[tid] || !logits[tid].is_finite() {
        return Err(format!(
            "target token {target_tok} out of valid vocab range (n={n}) or non-finite logit"
        ));
    }
    let target_log_p = f64::from(logits[tid]) - lse;
    if let Some(dst) = out_log_probs {
        dst.clear();
        dst.reserve(n);
        for i in 0..n {
            if valid_mask[i] && logits[i].is_finite() {
                dst.push((f64::from(logits[i]) - lse) as f32);
            } else {
                dst.push(f32::NEG_INFINITY);
            }
        }
    }
    Ok(-target_log_p)
}

/// Exact discrete forward KL divergence `D_KL(P_base || P_cand) = sum_v P_base(v) * (log P_base(v) - log P_cand(v))`.
#[must_use]
pub fn kl_divergence_from_log_probs(base_log_p: &[f32], cand_log_p: &[f32]) -> f64 {
    let n = base_log_p.len().min(cand_log_p.len());
    let mut kld = 0.0f64;
    for i in 0..n {
        let lb = base_log_p[i];
        let lc = cand_log_p[i];
        if lb.is_finite() && lc.is_finite() {
            let pb = f64::from(lb).exp();
            kld += pb * (f64::from(lb) - f64::from(lc));
        }
    }
    if kld.is_finite() {
        kld.max(0.0)
    } else {
        0.0
    }
}

fn prepare_domain_tokens(
    eng: &UnifiedComposableEngine,
    corpus: &[(&str, &str)],
    max_tokens_per_domain: usize,
    max_seq_len: usize,
) -> Result<Vec<(String, Vec<u32>)>, String> {
    let cap = max_tokens_per_domain.min(max_seq_len).max(2);
    let mut out = Vec::with_capacity(corpus.len());
    for &(name, text) in corpus {
        let mut ids = eng.encode_text_tokens(text)?;
        if ids.len() > cap {
            ids.truncate(cap);
        }
        if ids.len() < 2 {
            return Err(format!(
                "PPL corpus domain '{name}' encoded to < 2 tokens ({})",
                ids.len()
            ));
        }
        out.push((name.to_owned(), ids));
    }
    if out.is_empty() {
        return Err("PPL evaluation corpus is empty".to_owned());
    }
    Ok(out)
}

/// Evaluate teacher-forced multi-domain Perplexity (`PPL`) on a single SAEBYEOK model directory.
pub fn eval_model_ppl(
    model_dir: &Path,
    prefer_sim: bool,
    max_seq_len: usize,
    max_tokens_per_domain: usize,
    custom_corpus: Option<&[(&str, &str)]>,
) -> Result<ModelPplReport, String> {
    eval_model_ppl_with_kv_quant(
        model_dir,
        prefer_sim,
        max_seq_len,
        max_tokens_per_domain,
        custom_corpus,
        KvQuantMode::RhtInt8,
    )
}

/// Evaluate teacher-forced multi-domain `PPL` using an explicit [`KvQuantMode`] (`rht_int8` | `f32`).
pub fn eval_model_ppl_with_kv_quant(
    model_dir: &Path,
    prefer_sim: bool,
    max_seq_len: usize,
    max_tokens_per_domain: usize,
    custom_corpus: Option<&[(&str, &str)]>,
    kv_quant_mode: KvQuantMode,
) -> Result<ModelPplReport, String> {
    let t0 = Instant::now();
    let corpus = custom_corpus.unwrap_or(DEFAULT_PPL_EVAL_CORPUS);
    let eff_seq = max_seq_len.max(max_tokens_per_domain.saturating_add(8)).max(32);

    let mut eng = UnifiedComposableEngine::load_with_headroom_and_kv_quant(
        model_dir,
        prefer_sim,
        eff_seq,
        MIN_VRAM_HEADROOM_PCT,
        kv_quant_mode,
    )?;
    let tokenized = prepare_domain_tokens(&eng, corpus, max_tokens_per_domain, eff_seq)?;

    let mut domains = Vec::with_capacity(tokenized.len());
    let mut total_nll = 0.0f64;
    let mut total_toks = 0usize;
    for (dom_name, ids) in &tokenized {
        let (nll_sum, cnt, _) = eng.eval_teacher_forced_tokens(ids, false)?;
        let mean_nll = nll_sum / (cnt as f64);
        domains.push(PplDomainMetrics {
            domain: dom_name.clone(),
            eval_tokens: cnt,
            mean_nll,
            ppl: mean_nll.exp(),
        });
        total_nll += nll_sum;
        total_toks += cnt;
    }
    let _ = eng.release_gpu_resources();
    drop(eng);

    let mean_nll = total_nll / (total_toks.max(1) as f64);
    Ok(ModelPplReport {
        model_dir: model_dir.display().to_string(),
        total_eval_tokens: total_toks,
        mean_nll,
        ppl: mean_nll.exp(),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        domains,
    })
}

/// Compare baseline vs candidate SAEBYEOK models via sequential single-model VRAM teacher-forced
/// `PPL` and exact full-vocab `KLD` (`0 B` VRAM overlap between baseline and candidate!).
pub fn compare_models_ppl_kld(
    baseline_dir: &Path,
    candidate_dir: &Path,
    prefer_sim: bool,
    max_seq_len: usize,
    max_tokens_per_domain: usize,
    custom_corpus: Option<&[(&str, &str)]>,
) -> Result<PplCompareReport, String> {
    compare_models_ppl_kld_with_kv_quant(
        baseline_dir,
        candidate_dir,
        prefer_sim,
        max_seq_len,
        max_tokens_per_domain,
        custom_corpus,
        KvQuantMode::RhtInt8,
    )
}

/// Compare baseline vs candidate SAEBYEOK models using an explicit [`KvQuantMode`] (`rht_int8` | `f32`).
pub fn compare_models_ppl_kld_with_kv_quant(
    baseline_dir: &Path,
    candidate_dir: &Path,
    prefer_sim: bool,
    max_seq_len: usize,
    max_tokens_per_domain: usize,
    custom_corpus: Option<&[(&str, &str)]>,
    kv_quant_mode: KvQuantMode,
) -> Result<PplCompareReport, String> {
    let t0 = Instant::now();
    let corpus = custom_corpus.unwrap_or(DEFAULT_PPL_EVAL_CORPUS);
    let eff_seq = max_seq_len.max(max_tokens_per_domain.saturating_add(8)).max(32);

    let mut base_eng = UnifiedComposableEngine::load_with_headroom_and_kv_quant(
        baseline_dir,
        prefer_sim,
        eff_seq,
        MIN_VRAM_HEADROOM_PCT,
        kv_quant_mode,
    )?;
    let tokenized = prepare_domain_tokens(&base_eng, corpus, max_tokens_per_domain, eff_seq)?;

    let mut base_results: Vec<(f64, usize, Vec<Vec<f32>>)> = Vec::with_capacity(tokenized.len());
    for (_dom_name, ids) in &tokenized {
        base_results.push(base_eng.eval_teacher_forced_tokens(ids, true)?);
    }
    let rem_base = base_eng.release_gpu_resources()?;
    drop(base_eng);
    if rem_base != 0 {
        return Err(format!(
            "baseline engine leaked {rem_base} B VRAM before candidate load"
        ));
    }

    let mut cand_eng = UnifiedComposableEngine::load_with_headroom_and_kv_quant(
        candidate_dir,
        prefer_sim,
        eff_seq,
        MIN_VRAM_HEADROOM_PCT,
        kv_quant_mode,
    )?;
    let mut domains = Vec::with_capacity(tokenized.len());
    let mut base_total_nll = 0.0f64;
    let mut cand_total_nll = 0.0f64;
    let mut total_kld_sum = 0.0f64;
    let mut total_toks = 0usize;

    for (idx, (dom_name, ids)) in tokenized.iter().enumerate() {
        let (base_nll, base_cnt, ref base_lps) = base_results[idx];
        let (cand_nll, cand_cnt, cand_lps) = cand_eng.eval_teacher_forced_tokens(ids, true)?;
        if base_cnt != cand_cnt || base_lps.len() != cand_lps.len() {
            return Err(format!(
                "domain '{dom_name}' eval count mismatch: baseline={base_cnt}, candidate={cand_cnt}"
            ));
        }
        let mut dom_kld_sum = 0.0f64;
        for (blp, clp) in base_lps.iter().zip(cand_lps.iter()) {
            dom_kld_sum += kl_divergence_from_log_probs(blp, clp);
        }
        let base_mean_nll = base_nll / (base_cnt as f64);
        let cand_mean_nll = cand_nll / (cand_cnt as f64);
        let base_ppl = base_mean_nll.exp();
        let cand_ppl = cand_mean_nll.exp();
        let delta_pct = if base_ppl > 0.0 {
            ((cand_ppl - base_ppl) / base_ppl) * 100.0
        } else {
            0.0
        };
        let dom_mean_kld = dom_kld_sum / (base_cnt as f64);

        domains.push(PplCompareDomainMetrics {
            domain: dom_name.clone(),
            eval_tokens: base_cnt,
            baseline_ppl: base_ppl,
            candidate_ppl: cand_ppl,
            ppl_delta_pct: delta_pct,
            mean_kld: dom_mean_kld,
        });
        base_total_nll += base_nll;
        cand_total_nll += cand_nll;
        total_kld_sum += dom_kld_sum;
        total_toks += base_cnt;
    }

    let _ = cand_eng.release_gpu_resources();
    drop(cand_eng);

    let baseline_mean_nll = base_total_nll / (total_toks.max(1) as f64);
    let candidate_mean_nll = cand_total_nll / (total_toks.max(1) as f64);
    let baseline_ppl = baseline_mean_nll.exp();
    let candidate_ppl = candidate_mean_nll.exp();
    let ppl_delta_pct = if baseline_ppl > 0.0 {
        ((candidate_ppl - baseline_ppl) / baseline_ppl) * 100.0
    } else {
        0.0
    };
    let mean_kld = total_kld_sum / (total_toks.max(1) as f64);
    let quality_gate_pass = ppl_delta_pct.is_finite() && ppl_delta_pct <= V34_PPL_DELTA_GATE_PCT;

    Ok(PplCompareReport {
        baseline_dir: baseline_dir.display().to_string(),
        candidate_dir: candidate_dir.display().to_string(),
        total_eval_tokens: total_toks,
        baseline_mean_nll,
        candidate_mean_nll,
        baseline_ppl,
        candidate_ppl,
        ppl_delta_pct,
        mean_kld,
        quality_gate_pass,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        domains,
    })
}
