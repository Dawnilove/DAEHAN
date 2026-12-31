#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Integration test verifying `34/34` exact/tolerance equivalence of `saebyeok_core::general_90tps`
//! against `crates/saebyeok-core/tests/fixtures/general_90tps_golden_vectors.jsonl`.

use saebyeok_core::{
    chunks_to_global_vq_slots, compute_free_vram_floor_mib,
    dual_slot_deltanet_verify_and_commit_2x2, parse_json, plan_elastic_chunks,
    q24_40_cross_tier_reduce, static_hot_experts_per_layer, wtinylfu_decay_shift_slice,
    wtinylfu_should_admit, CausalOnlineRidgeGate, JsonValue, GENERAL_90TPS_NUM_LAYERS,
};

const GOLDEN_JSONL: &str = include_str!("fixtures/general_90tps_golden_vectors.jsonl");

const DELTANET_GOLDEN_STEPS: [((f64, f64), (f64, f64), f64, f64); 4] = [
    ((0.5, -0.25), (0.75, -0.5), 0.4, 0.9),
    ((-0.5, 0.5), (-0.25, 0.75), 0.5, 0.88),
    ((0.25, 0.5), (0.5, 0.5), 0.45, 0.92),
    ((-0.75, -0.25), (0.25, -0.5), 0.35, 0.91),
];

fn get_f64_or_special(obj: &JsonValue, key: &str) -> f64 {
    let val = obj
        .get(key)
        .unwrap_or_else(|| panic!("missing field '{key}'"));
    if let Some(f) = val.as_f64() {
        return f;
    }
    match val.as_str() {
        Some("NaN") => f64::NAN,
        Some("Infinity" | "+Infinity") => f64::INFINITY,
        Some("-Infinity") => f64::NEG_INFINITY,
        other => panic!("unexpected value {other:?} for field '{key}'"),
    }
}

fn get_bool(obj: &JsonValue, key: &str) -> bool {
    match obj.get(key) {
        Some(JsonValue::Bool(b)) => *b,
        other => panic!("expected bool for '{key}', got {other:?}"),
    }
}

#[test]
fn test_all_34_general_90tps_golden_vectors_equivalence() {
    let lines: Vec<&str> = GOLDEN_JSONL
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(lines.len(), 34, "expected exactly 34 golden vectors");

    let mut vram_count = 0usize;
    let mut wtlfu_count = 0usize;
    let mut q24_count = 0usize;
    let mut ridge_count = 0usize;
    let mut fail_closed_count = 0usize;
    let mut deltanet_count = 0usize;
    let mut q24_outlier_a: Option<(f32, i64, usize)> = None;
    let mut q24_outlier_b: Option<(f32, i64, usize)> = None;

    for (idx, line) in lines.iter().enumerate() {
        let rec = parse_json(line)
            .unwrap_or_else(|e| panic!("failed to parse golden line {}: {e}", idx + 1));
        let id = rec
            .get("id")
            .and_then(JsonValue::as_str)
            .expect("golden vector string id");
        let input = rec.get("input").expect("golden vector input");
        let expected = rec.get("output").expect("golden vector output");

        if id.starts_with("vram_") {
            vram_count += 1;
            let vt = get_f64_or_special(input, "vram_total_mib");
            let vf = get_f64_or_special(input, "vram_free_mib");
            let cur_c = input
                .get("current_chunks")
                .and_then(JsonValue::as_u64)
                .expect("current_chunks") as usize;

            let floor_mib = compute_free_vram_floor_mib(vt);
            let (next_chunks, delta_chunks) = plan_elastic_chunks(vt, vf, cur_c, 4);
            let s_hot = static_hot_experts_per_layer(vt);
            let global_vq_slots = chunks_to_global_vq_slots(next_chunks, s_hot);
            let static_hot_slots = GENERAL_90TPS_NUM_LAYERS * s_hot;

            let exp_floor = expected
                .get("free_floor_mib")
                .and_then(JsonValue::as_f64)
                .expect("free_floor_mib");
            assert!(
                (floor_mib - exp_floor).abs() <= 1e-12,
                "{id}: free_floor_mib {floor_mib} != {exp_floor}"
            );
            assert_eq!(
                next_chunks as i64,
                expected
                    .get("next_chunks")
                    .and_then(JsonValue::as_i64)
                    .expect("next_chunks"),
                "{id}: next_chunks mismatch"
            );
            assert_eq!(
                delta_chunks as i64,
                expected
                    .get("delta_chunks")
                    .and_then(JsonValue::as_i64)
                    .expect("delta_chunks"),
                "{id}: delta_chunks mismatch"
            );
            assert_eq!(
                global_vq_slots as i64,
                expected
                    .get("global_vq_slots")
                    .and_then(JsonValue::as_i64)
                    .expect("global_vq_slots"),
                "{id}: global_vq_slots mismatch"
            );
            assert_eq!(
                static_hot_slots as i64,
                expected
                    .get("static_hot_slots")
                    .and_then(JsonValue::as_i64)
                    .expect("static_hot_slots"),
                "{id}: static_hot_slots mismatch"
            );
        } else if id.starts_with("wtlfu_") {
            wtlfu_count += 1;
            let mut counters: Vec<u16> = input
                .get("counters_before_shift")
                .and_then(JsonValue::as_array)
                .expect("counters_before_shift")
                .iter()
                .map(|v| v.as_u64().expect("u16 counter") as u16)
                .collect();
            let cand_f = input
                .get("candidate_freq")
                .and_then(JsonValue::as_u64)
                .expect("candidate_freq") as u16;
            let victim_f = input
                .get("min_victim_freq")
                .and_then(JsonValue::as_u64)
                .expect("min_victim_freq") as u16;
            let cache_full = get_bool(input, "cache_full");

            wtinylfu_decay_shift_slice(&mut counters);
            let admit = (!cache_full) || wtinylfu_should_admit(cand_f, victim_f);

            let exp_counters: Vec<u16> = expected
                .get("counters_after_shift")
                .and_then(JsonValue::as_array)
                .expect("counters_after_shift")
                .iter()
                .map(|v| v.as_u64().expect("u16 counter") as u16)
                .collect();
            let exp_admit = get_bool(expected, "admit_candidate");
            assert_eq!(counters, exp_counters, "{id}: counters_after_shift mismatch");
            assert_eq!(admit, exp_admit, "{id}: admit_candidate mismatch");
        } else if id.starts_with("q24_") {
            q24_count += 1;
            let gpu_c: Vec<f32> = input
                .get("gpu_contribs")
                .and_then(JsonValue::as_array)
                .expect("gpu_contribs")
                .iter()
                .map(|v| v.as_f64().expect("f32") as f32)
                .collect();
            let cpu_c: Vec<f32> = input
                .get("cpu_contribs")
                .and_then(JsonValue::as_array)
                .expect("cpu_contribs")
                .iter()
                .map(|v| v.as_f64().expect("f32") as f32)
                .collect();

            let (merged_f32, merged_i64, clamped_terms) =
                q24_40_cross_tier_reduce(&gpu_c, &cpu_c).expect("q24_40_cross_tier_reduce");
            let exp_i64 = expected
                .get("merged_q24_40_i64")
                .and_then(JsonValue::as_i64)
                .expect("merged_q24_40_i64");
            let exp_f32 = expected
                .get("merged_f32")
                .and_then(JsonValue::as_f64)
                .expect("merged_f32") as f32;
            let exp_clamped = expected
                .get("clamped_terms")
                .and_then(JsonValue::as_u64)
                .expect("clamped_terms") as usize;

            assert_eq!(merged_i64, exp_i64, "{id}: 0 LSB exact i64 mismatch");
            assert_eq!(
                merged_f32.to_bits(),
                exp_f32.to_bits(),
                "{id}: bit-exact f32 mismatch"
            );
            assert_eq!(clamped_terms, exp_clamped, "{id}: clamped_terms mismatch");

            if id.ends_with("split_a") {
                q24_outlier_a = Some((merged_f32, merged_i64, clamped_terms));
            } else if id.ends_with("split_b") {
                q24_outlier_b = Some((merged_f32, merged_i64, clamped_terms));
            }
        } else if id.starts_with("ridge_") {
            ridge_count += 1;
            let suffix_len = input
                .get("suffix_len")
                .and_then(JsonValue::as_u64)
                .expect("suffix_len") as usize;
            let avail_drafts = input
                .get("avail_drafts")
                .and_then(JsonValue::as_u64)
                .expect("avail_drafts") as usize;
            let top1_margin = get_f64_or_special(input, "top1_margin") as f32;
            let h_gpu = get_f64_or_special(input, "h_gpu") as f32;
            let vram_pressure = get_bool(input, "vram_pressure");
            let step_wcet_ms = get_f64_or_special(input, "step_wcet_ms") as f32;
            let consec_zero_accept = input
                .get("consec_zero_accept")
                .and_then(JsonValue::as_u64)
                .expect("consec_zero_accept") as u32;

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

            let exp_m = expected
                .get("selected_m")
                .and_then(JsonValue::as_u64)
                .expect("selected_m") as usize;
            let exp_alpha = expected
                .get("predicted_alpha")
                .and_then(JsonValue::as_f64)
                .expect("predicted_alpha");

            assert_eq!(selected_m, exp_m, "{id}: selected_m mismatch");
            assert!(
                (f64::from(predicted_alpha) - exp_alpha).abs() <= 1e-6,
                "{id}: predicted_alpha {predicted_alpha} != {exp_alpha}"
            );

            if id.contains("fail_closed_m1") {
                fail_closed_count += 1;
                assert_eq!(selected_m, 1, "{id}: fail_closed_m1 must select M=1");
            }
        } else if id.starts_with("deltanet_") {
            deltanet_count += 1;
            let arr = input
                .get("init_state")
                .and_then(JsonValue::as_array)
                .expect("init_state");
            let init_state = [
                arr[0].as_f64().expect("s00"),
                arr[1].as_f64().expect("s01"),
                arr[2].as_f64().expect("s10"),
                arr[3].as_f64().expect("s11"),
            ];
            let m_width = input
                .get("m_width")
                .and_then(JsonValue::as_u64)
                .expect("m_width") as usize;
            let accepted_tau = input
                .get("accepted_tau")
                .and_then(JsonValue::as_u64)
                .expect("accepted_tau") as usize;

            let (committed, slot_idx, action) = dual_slot_deltanet_verify_and_commit_2x2(
                init_state,
                &DELTANET_GOLDEN_STEPS[..m_width],
                accepted_tau,
            )
            .expect("dual_slot_deltanet_verify_and_commit_2x2");

            let exp_state = expected
                .get("committed_state")
                .and_then(JsonValue::as_array)
                .expect("committed_state");
            for i in 0..4 {
                let ev = exp_state[i].as_f64().expect("state elem");
                assert!(
                    (committed[i] - ev).abs() <= 1e-12,
                    "{id}: committed_state[{i}] {} != {ev}",
                    committed[i]
                );
            }
            assert_eq!(
                slot_idx as u64,
                expected
                    .get("active_slot_idx")
                    .and_then(JsonValue::as_u64)
                    .expect("active_slot_idx"),
                "{id}: active_slot_idx mismatch"
            );
            assert_eq!(
                action.as_str(),
                expected
                    .get("action")
                    .and_then(JsonValue::as_str)
                    .expect("action"),
                "{id}: action mismatch"
            );
        } else {
            panic!("unrecognized golden vector id '{id}'");
        }
    }

    assert_eq!(vram_count, 6);
    assert_eq!(wtlfu_count, 6);
    assert_eq!(q24_count, 6);
    assert_eq!(ridge_count, 10);
    assert_eq!(fail_closed_count, 6);
    assert_eq!(deltanet_count, 6);
    assert_eq!(q24_outlier_a, q24_outlier_b);
    assert_eq!(q24_outlier_a.expect("outlier_a").2, 5);
}
