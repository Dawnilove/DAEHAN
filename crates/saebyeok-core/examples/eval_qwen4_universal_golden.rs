#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Cross-language golden-vector equivalence evaluator for `qwen4_universal_os` (`36` vectors).
//!
//! Reads stripped `{"id": ..., "input": ...}` JSONL records from `stdin` (parsed via
//! [`saebyeok_core::parse_json`]) and writes `{"id": ..., "output": [...]}` JSONL lines to `stdout`.

use std::io::{self, BufRead, Write};

use saebyeok_core::{
    json_escape_str, parse_json, qsa_selected_token_count, qwen4_dual_slot_deltanet_commit,
    Hc4MixReference, HybridSamMtpGate, JsonValue, PleNgramHasher, PleRamCachePolicy,
    QWEN4_STEP_WCET_MS,
};

fn req_f64_or_special(obj: &JsonValue, key: &str) -> Result<f64, String> {
    let val = obj
        .get(key)
        .ok_or_else(|| format!("missing field '{key}'"))?;
    if let Some(f) = val.as_f64() {
        return Ok(f);
    }
    if let Some(s) = val.as_str() {
        return match s {
            "NaN" => Ok(f64::NAN),
            "Infinity" | "+Infinity" => Ok(f64::INFINITY),
            "-Infinity" => Ok(f64::NEG_INFINITY),
            _ => Err(format!("non-numeric string '{s}' for field '{key}'")),
        };
    }
    Err(format!("unsupported value type for field '{key}'"))
}

fn req_u64(obj: &JsonValue, key: &str) -> Result<u64, String> {
    obj.get(key)
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| format!("missing or non-u64 field '{key}'"))
}

fn req_usize(obj: &JsonValue, key: &str) -> Result<usize, String> {
    req_u64(obj, key).map(|v| v as usize)
}

fn req_bool(obj: &JsonValue, key: &str) -> Result<bool, String> {
    match obj.get(key) {
        Some(JsonValue::Bool(b)) => Ok(*b),
        _ => Err(format!("missing or non-bool field '{key}'")),
    }
}

fn req_u16_vec(obj: &JsonValue, key: &str) -> Result<Vec<u16>, String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing or non-array field '{key}'"))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let u = v
            .as_u64()
            .ok_or_else(|| format!("non-integer element in '{key}'"))?;
        out.push(u as u16);
    }
    Ok(out)
}

fn req_f64_arr4(obj: &JsonValue, key: &str) -> Result<[f64; 4], String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing or non-array field '{key}'"))?;
    if arr.len() != 4 {
        return Err(format!("expected 4 elements in '{key}', got {}", arr.len()));
    }
    let mut out = [0.0f64; 4];
    for (dst, v) in out.iter_mut().zip(arr.iter()) {
        *dst = v
            .as_f64()
            .ok_or_else(|| format!("non-numeric element in '{key}'"))?;
    }
    Ok(out)
}

fn req_f64_mat4x4(obj: &JsonValue, key: &str) -> Result<[[f64; 4]; 4], String> {
    let rows = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing or non-array field '{key}'"))?;
    if rows.len() != 4 {
        return Err(format!("expected 4 rows in '{key}', got {}", rows.len()));
    }
    let mut out = [[0.0f64; 4]; 4];
    for (r_idx, row_v) in rows.iter().enumerate() {
        let cols = row_v
            .as_array()
            .ok_or_else(|| format!("row {r_idx} in '{key}' is not an array"))?;
        if cols.len() != 4 {
            return Err(format!(
                "expected 4 cols in '{key}' row {r_idx}, got {}",
                cols.len()
            ));
        }
        for (c_idx, v) in cols.iter().enumerate() {
            out[r_idx][c_idx] = v
                .as_f64()
                .ok_or_else(|| format!("non-numeric element in '{key}'[{r_idx}][{c_idx}]"))?;
        }
    }
    Ok(out)
}

fn format_f64_json(val: f64) -> String {
    if val.fract() == 0.0 && val.abs() < 1e15 {
        format!("{val:.1}")
    } else {
        format!("{val}")
    }
}

fn format_f64_array(vals: &[f64]) -> String {
    let mut s = String::from("[");
    for (idx, &v) in vals.iter().enumerate() {
        if idx > 0 {
            s.push_str(", ");
        }
        s.push_str(&format_f64_json(v));
    }
    s.push(']');
    s
}

fn eval_record(id: &str, input: &JsonValue) -> Result<String, String> {
    let id_json = json_escape_str(id);
    let subsystem = input
        .get("subsystem")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("missing string 'subsystem' for id '{id}'"))?;

    let out_vals: Vec<f64> = match subsystem {
        "clause11_ple_ram_cache_policy" => {
            let ram_total = req_f64_or_special(input, "ram_total_mib")?;
            let fixed_rss = req_f64_or_special(input, "fixed_rss_mib")?;
            let desktop_extra = req_f64_or_special(input, "desktop_extra_mib")?;
            let dec = PleRamCachePolicy::compute_budget(ram_total, fixed_rss, desktop_extra);
            vec![
                (dec.free_ram_mib * 1e4).round() / 1e4,
                (dec.budget_mib * 1e4).round() / 1e4,
                dec.max_cached_rows as f64,
                if dec.ram_pressure { 1.0 } else { 0.0 },
            ]
        }
        "clause11_ple_wtinylfu_eviction" => {
            let mut counters = req_u16_vec(input, "counters_before")?;
            let cand_f = req_usize(input, "candidate_freq")? as u16;
            let vic_f = req_usize(input, "victim_freq")? as u16;
            let cache_full = req_bool(input, "cache_full")?;
            let do_shift = req_bool(input, "do_window_shift")?;
            let admit = PleRamCachePolicy::wtinylfu_step(
                &mut counters,
                cand_f,
                vic_f,
                cache_full,
                do_shift,
            );
            let mut vals: Vec<f64> = counters.iter().map(|&c| f64::from(c)).collect();
            vals.push(if admit { 1.0 } else { 0.0 });
            vals
        }
        "clause11_ple_splitmix64_ngram_hash" => {
            let w_curr = req_u64(input, "w_curr")?;
            let w_prev1 = req_u64(input, "w_prev1")?;
            let w_prev2 = req_u64(input, "w_prev2")?;
            let pos = req_usize(input, "pos_in_segment")?;
            let hasher = PleNgramHasher::qwen4_canonical();
            let rows = hasher.hash_token_16(w_curr, w_prev1, w_prev2, pos);
            let mut vals = Vec::with_capacity(9);
            for h_idx in [0usize, 8, 15] {
                let c = rows[h_idx];
                vals.push(f64::from(c.shard_id));
                vals.push(f64::from(c.local_row / 1024));
                vals.push(f64::from(c.local_row % 1024));
            }
            vals
        }
        "clause12_qsa_bounded_kv_selection" => {
            let seq_len = req_usize(input, "seq_len")?;
            let budget = req_usize(input, "budget")?;
            let compress_ratio = req_usize(input, "compress_ratio")?;
            let selected = qsa_selected_token_count(seq_len, budget, compress_ratio, true);
            let complete_blocks = seq_len / compress_ratio.max(1);
            vec![selected as f64, complete_blocks as f64]
        }
        "clause12_hybrid_sam_mtp_gate" => {
            let suffix_len = req_f64_or_special(input, "suffix_len")?;
            let avail_sam_drafts = req_usize(input, "avail_sam_drafts")?;
            let top1_margin = req_f64_or_special(input, "top1_margin")?;
            let mtp_top1_conf = req_f64_or_special(input, "mtp_top1_conf")?;
            let h_gpu = req_f64_or_special(input, "h_gpu")?;
            let ple_hit_rate = req_f64_or_special(input, "ple_hit_rate")?;
            let vram_pressure = req_bool(input, "vram_pressure")?;
            let ram_pressure = req_bool(input, "ram_pressure")?;
            let consec_zero_sam = req_usize(input, "consec_zero_sam")? as u32;
            let consec_zero_mtp = req_usize(input, "consec_zero_mtp")? as u32;
            let mtp_draft_ms = req_f64_or_special(input, "mtp_draft_ms")?;

            let mut gate = HybridSamMtpGate::new(true, mtp_draft_ms);
            gate.sam_rls.consec_zero = consec_zero_sam;
            gate.mtp_rls.consec_zero = consec_zero_mtp;
            let dec = gate.select(
                suffix_len,
                avail_sam_drafts,
                top1_margin,
                mtp_top1_conf,
                h_gpu,
                ple_hit_rate,
                vram_pressure,
                ram_pressure,
                QWEN4_STEP_WCET_MS,
                true,
            );
            vec![
                f64::from(dec.mode.code()),
                dec.m_width as f64,
                dec.predicted_alpha,
                dec.est_ms_per_tok,
            ]
        }
        "clause12_dual_slot_deltanet_rollback" => {
            let init_state = req_f64_arr4(input, "init_state")?;
            let m_width = req_usize(input, "m_width")?;
            let accepted_tau = req_usize(input, "accepted_tau")?;
            let (st_out, slot_idx, writes) =
                qwen4_dual_slot_deltanet_commit(init_state, m_width, accepted_tau);
            vec![
                st_out[0],
                st_out[1],
                st_out[2],
                st_out[3],
                slot_idx as f64,
                writes as f64,
            ]
        }
        "clause12_hc4_gated_residual" => {
            let streams4 = req_f64_arr4(input, "streams4")?;
            let w_norm4 = req_f64_arr4(input, "w_norm4")?;
            let w_down4 = req_f64_arr4(input, "w_down4")?;
            let w_up4 = req_f64_arr4(input, "w_up4")?;
            let w_inj_4x4 = req_f64_mat4x4(input, "w_inj_4x4")?;
            let sublayer_out = req_f64_or_special(input, "sublayer_out")?;
            let out = Hc4MixReference::mix_and_combine_scalar_streams(
                streams4,
                w_norm4,
                w_down4,
                w_up4,
                w_inj_4x4,
                sublayer_out,
            );
            vec![
                out.mixed,
                out.alphas[0],
                out.alphas[1],
                out.alphas[2],
                out.alphas[3],
                out.combined[0],
                out.combined[1],
                out.combined[2],
                out.combined[3],
            ]
        }
        other => return Err(format!("unsupported subsystem '{other}' for id '{id}'")),
    };

    let arr = format_f64_array(&out_vals);
    Ok(format!("{{\"id\": {id_json}, \"output\": {arr}}}"))
}

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                eprintln!("stdin read error: {e}");
                std::process::exit(1);
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed = match parse_json(trimmed) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("JSON parse error: {e:?}");
                std::process::exit(1);
            }
        };
        let id = match parsed.get("id").and_then(JsonValue::as_str) {
            Some(s) => s,
            None => {
                eprintln!("missing string 'id' in record");
                std::process::exit(1);
            }
        };
        let input = match parsed.get("input") {
            Some(v) => v,
            None => {
                eprintln!("missing 'input' in record '{id}'");
                std::process::exit(1);
            }
        };
        match eval_record(id, input) {
            Ok(out_line) => {
                if let Err(e) = writeln!(out, "{out_line}") {
                    eprintln!("stdout write error: {e}");
                    std::process::exit(1);
                }
            }
            Err(e) => {
                eprintln!("eval error for '{id}': {e}");
                std::process::exit(1);
            }
        }
    }
    let _ = out.flush();
}
