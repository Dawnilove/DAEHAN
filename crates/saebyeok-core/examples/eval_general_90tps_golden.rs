#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Cross-language golden-vector equivalence evaluator for `general_90tps` (`34` vectors).
//!
//! Reads stripped `{"id": ..., "input": ...}` JSONL records from `stdin` (parsed via
//! [`saebyeok_core::parse_json`]) and writes `{"id": ..., "output": ...}` JSONL lines to `stdout`.

use std::io::{self, BufRead, Write};

use saebyeok_core::{
    chunks_to_global_vq_slots, compute_free_vram_floor_mib,
    dual_slot_deltanet_verify_and_commit_2x2, json_escape_str, parse_json, plan_elastic_chunks,
    q24_40_cross_tier_reduce, static_hot_experts_per_layer, wtinylfu_decay_shift_slice,
    wtinylfu_should_admit, CausalOnlineRidgeGate, JsonValue, GENERAL_90TPS_NUM_LAYERS,
};

const DELTANET_GOLDEN_STEPS: [((f64, f64), (f64, f64), f64, f64); 4] = [
    ((0.5, -0.25), (0.75, -0.5), 0.4, 0.9),
    ((-0.5, 0.5), (-0.25, 0.75), 0.5, 0.88),
    ((0.25, 0.5), (0.5, 0.5), 0.45, 0.92),
    ((-0.75, -0.25), (0.25, -0.5), 0.35, 0.91),
];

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

fn req_usize(obj: &JsonValue, key: &str) -> Result<usize, String> {
    obj.get(key)
        .and_then(JsonValue::as_u64)
        .map(|v| v as usize)
        .ok_or_else(|| format!("missing or non-u64 field '{key}'"))
}

fn req_bool(obj: &JsonValue, key: &str) -> Result<bool, String> {
    match obj.get(key) {
        Some(JsonValue::Bool(b)) => Ok(*b),
        _ => Err(format!("missing or non-bool field '{key}'")),
    }
}

fn req_f32_vec(obj: &JsonValue, key: &str) -> Result<Vec<f32>, String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("missing or non-array field '{key}'"))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let f = v
            .as_f64()
            .ok_or_else(|| format!("non-numeric element in '{key}'"))?;
        out.push(f as f32);
    }
    Ok(out)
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

fn format_u16_array(vals: &[u16]) -> String {
    let mut s = String::from("[");
    for (idx, v) in vals.iter().enumerate() {
        if idx > 0 {
            s.push_str(", ");
        }
        s.push_str(&v.to_string());
    }
    s.push(']');
    s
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

fn eval_record(id: &str, input: &JsonValue, numeric_array: bool) -> Result<String, String> {
    let id_json = json_escape_str(id);

    if id.starts_with("vram_") {
        let vt = req_f64_or_special(input, "vram_total_mib")?;
        let vf = req_f64_or_special(input, "vram_free_mib")?;
        let cur_c = req_usize(input, "current_chunks")?;
        let floor_mib = compute_free_vram_floor_mib(vt);
        let (next_chunks, delta_chunks) = plan_elastic_chunks(vt, vf, cur_c, 4);
        let s_hot = static_hot_experts_per_layer(vt);
        let global_vq_slots = chunks_to_global_vq_slots(next_chunks, s_hot);
        let static_hot_slots = GENERAL_90TPS_NUM_LAYERS * s_hot;
        if numeric_array {
            let arr = format_f64_array(&[
                floor_mib,
                next_chunks as f64,
                delta_chunks as f64,
                global_vq_slots as f64,
                static_hot_slots as f64,
            ]);
            return Ok(format!("{{\"id\": {id_json}, \"output\": {arr}}}"));
        }
        return Ok(format!(
            "{{\"id\": {id_json}, \"output\": {{\"free_floor_mib\": {}, \"next_chunks\": {next_chunks}, \"delta_chunks\": {delta_chunks}, \"global_vq_slots\": {global_vq_slots}, \"static_hot_slots\": {static_hot_slots}}}}}",
            format_f64_json(floor_mib)
        ));
    }

    if id.starts_with("wtlfu_") {
        let mut counters = req_u16_vec(input, "counters_before_shift")?;
        let cand_f = req_usize(input, "candidate_freq")? as u16;
        let victim_f = req_usize(input, "min_victim_freq")? as u16;
        let cache_full = req_bool(input, "cache_full")?;
        wtinylfu_decay_shift_slice(&mut counters);
        let admit = (!cache_full) || wtinylfu_should_admit(cand_f, victim_f);
        if numeric_array {
            let mut vals: Vec<f64> = counters.iter().map(|&c| f64::from(c)).collect();
            vals.push(if admit { 1.0 } else { 0.0 });
            let arr = format_f64_array(&vals);
            return Ok(format!("{{\"id\": {id_json}, \"output\": {arr}}}"));
        }
        let arr_json = format_u16_array(&counters);
        return Ok(format!(
            "{{\"id\": {id_json}, \"output\": {{\"counters_after_shift\": {arr_json}, \"admit_candidate\": {admit}}}}}"
        ));
    }

    if id.starts_with("q24_") {
        let gpu_c = req_f32_vec(input, "gpu_contribs")?;
        let cpu_c = req_f32_vec(input, "cpu_contribs")?;
        let (merged_f32, merged_i64, clamped_terms) =
            q24_40_cross_tier_reduce(&gpu_c, &cpu_c).map_err(str::to_owned)?;
        if numeric_array {
            let hi = (merged_i64 >> 32) as f64;
            let lo = (merged_i64 as u32) as f64;
            let arr = format_f64_array(&[hi, lo, f64::from(merged_f32), clamped_terms as f64]);
            return Ok(format!("{{\"id\": {id_json}, \"output\": {arr}}}"));
        }
        return Ok(format!(
            "{{\"id\": {id_json}, \"output\": {{\"merged_q24_40_i64\": {merged_i64}, \"merged_f32\": {}, \"clamped_terms\": {clamped_terms}}}}}",
            format_f64_json(f64::from(merged_f32))
        ));
    }

    if id.starts_with("ridge_") {
        let suffix_len = req_usize(input, "suffix_len")?;
        let avail_drafts = req_usize(input, "avail_drafts")?;
        let top1_margin = req_f64_or_special(input, "top1_margin")? as f32;
        let h_gpu = req_f64_or_special(input, "h_gpu")? as f32;
        let vram_pressure = req_bool(input, "vram_pressure")?;
        let step_wcet_ms = req_f64_or_special(input, "step_wcet_ms")? as f32;
        let consec_zero_accept = req_usize(input, "consec_zero_accept")? as u32;

        let mut rg = CausalOnlineRidgeGate::default();
        if id.contains("low_ema") {
            rg.alpha_ema = 0.02f32;
            rg.w = [0.0, 0.08, 0.05, 0.02, 0.0];
        }
        rg.consec_zero_accept = consec_zero_accept;
        let (selected_m, predicted_alpha, _) = rg.select_m(
            suffix_len,
            avail_drafts,
            top1_margin,
            h_gpu,
            vram_pressure,
            step_wcet_ms,
            false,
        );
        if numeric_array {
            let arr = format_f64_array(&[selected_m as f64, f64::from(predicted_alpha)]);
            return Ok(format!("{{\"id\": {id_json}, \"output\": {arr}}}"));
        }
        return Ok(format!(
            "{{\"id\": {id_json}, \"output\": {{\"selected_m\": {selected_m}, \"predicted_alpha\": {}}}}}",
            format_f64_json(f64::from(predicted_alpha))
        ));
    }

    if id.starts_with("deltanet_") {
        let arr = input
            .get("init_state")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "missing array 'init_state'".to_owned())?;
        if arr.len() != 4 {
            return Err(format!("expected 4 elements in 'init_state', got {}", arr.len()));
        }
        let mut init_state = [0.0f64; 4];
        for (dst, v) in init_state.iter_mut().zip(arr.iter()) {
            *dst = v
                .as_f64()
                .ok_or_else(|| "non-numeric element in 'init_state'".to_owned())?;
        }
        let m_width = req_usize(input, "m_width")?;
        let accepted_tau = req_usize(input, "accepted_tau")?;
        if m_width == 0 || m_width > DELTANET_GOLDEN_STEPS.len() {
            return Err(format!("invalid deltanet m_width={m_width}"));
        }
        let (committed, slot_idx, action) = dual_slot_deltanet_verify_and_commit_2x2(
            init_state,
            &DELTANET_GOLDEN_STEPS[..m_width],
            accepted_tau,
        )
        .map_err(str::to_owned)?;
        if numeric_array {
            let action_code = match action.as_str() {
                "m1_direct" => 0.0,
                "tau1_zero_copy_noop" => 1.0,
                "tauM_zero_copy_swap" => 2.0,
                "partial_factor_commit" => 3.0,
                other => return Err(format!("unexpected deltanet action '{other}'")),
            };
            let arr = format_f64_array(&[
                committed[0],
                committed[1],
                committed[2],
                committed[3],
                f64::from(slot_idx),
                action_code,
            ]);
            return Ok(format!("{{\"id\": {id_json}, \"output\": {arr}}}"));
        }
        let action_json = json_escape_str(action.as_str());
        return Ok(format!(
            "{{\"id\": {id_json}, \"output\": {{\"committed_state\": [{}, {}, {}, {}], \"active_slot_idx\": {slot_idx}, \"action\": {action_json}}}}}",
            committed[0], committed[1], committed[2], committed[3]
        ));
    }

    Err(format!("unknown golden vector id prefix '{id}'"))
}

fn main() -> Result<(), String> {
    let numeric_array = std::env::args().any(|a| a == "--numeric-array");
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for (line_idx, line_res) in stdin.lock().lines().enumerate() {
        let line = line_res.map_err(|e| format!("stdin read error on line {}: {e}", line_idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec = parse_json(trimmed)
            .map_err(|e| format!("line {} JSON parse error: {e}", line_idx + 1))?;
        let id = rec
            .get("id")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("line {} missing string 'id'", line_idx + 1))?;
        let input = rec
            .get("input")
            .ok_or_else(|| format!("line {} missing 'input'", line_idx + 1))?;
        let emitted = eval_record(id, input, numeric_array)?;
        writeln!(out, "{emitted}")
            .map_err(|e| format!("stdout write error on line {}: {e}", line_idx + 1))?;
    }
    out.flush()
        .map_err(|e| format!("stdout flush error: {e}"))?;
    Ok(())
}
