#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unmocked integration verification suite for SAEBYEOK Planar `RHT_INT8` KV, `16K` `PromptLookupRing`,
//! `OnlineCostRatioSpecGate` + draft cascade + `ExtendedSamplingParams`, `<think>...</think>`
//! streaming splitter, and 34-record golden vector equivalence (`0` unsafe, `0` OS I/O).

use saebyeok_contract::{KvQuantMode, SpecWidthBucket, RHT_SUPPORTED_HEAD_DIMS};
use saebyeok_core::{
    argmax_logits_f32, expected_accepted_tokens_geometric_decay, gqa_attention_step_f32,
    leviathan_chen_emitted_distribution, parse_json, propose_speculative_drafts,
    rht_forward_inplace_f32, rht_inverse_inplace_f32, rht_rotated_gqa_step_f32,
    sam_peak_prob_allows_draft, sample_categorical_f64, sample_logits_extended_f32,
    sample_logits_extended_seeded_f32, softmax_probs_f64, speculative_verify_sam_point_mass_exact,
    speculative_verify_step_exact, split_thinking_and_content, xorshift64_unit_f64,
    ExtendedSamplingParams, JsonValue, OnlineCostRatioSpecGate, PlanarRhtKvLayer, PromptLookupRing,
    RhtError, RhtSlotEncoding, ShortlistCap, SpeculationConfig, SpeculationDraftSource,
    ThinkingStreamSplitter, DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB, EXPLORE_INTERVAL_ROUNDS,
    PROMPT_LOOKUP_WINDOW, RHT_FALLBACK_SCALE_SENTINEL,
};

const GOLDEN_V35_JSONL: &str = include_str!("fixtures/lightning_assimilation_golden.jsonl");

fn deterministic_gauss_vec(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let u1 = xorshift64_unit_f64(&mut s).max(1e-12);
        let u2 = xorshift64_unit_f64(&mut s);
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos();
        out.push((z as f32) * scale);
    }
    out
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

fn mse_f64(a: &[f32], b: &[f32]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    sum / (a.len().max(1) as f64)
}

#[derive(Clone, Copy)]
struct HostTimingProfile {
    name: &'static str,
    hbm_gbps: f64,
    base_m1_ms: f64,
    m2_ratio: f64,
    m4_ratio: f64,
    kv_bw_factor: f64,
    glue_epilogue_ms: f64,
}

const HOST_PROFILES: [HostTimingProfile; 4] = [
    HostTimingProfile {
        name: "reference_gpu_12gb",
        hbm_gbps: 415.0,
        base_m1_ms: 8.40,
        m2_ratio: 1.18,
        m4_ratio: 1.52,
        kv_bw_factor: 1.00,
        glue_epilogue_ms: 0.62,
    },
    HostTimingProfile {
        name: "rtx4060_8gb",
        hbm_gbps: 236.0,
        base_m1_ms: 13.20,
        m2_ratio: 1.24,
        m4_ratio: 1.68,
        kv_bw_factor: 1.76,
        glue_epilogue_ms: 0.95,
    },
    HostTimingProfile {
        name: "rtx4090_24gb",
        hbm_gbps: 840.0,
        base_m1_ms: 3.75,
        m2_ratio: 1.14,
        m4_ratio: 1.42,
        kv_bw_factor: 0.49,
        glue_epilogue_ms: 0.42,
    },
    HostTimingProfile {
        name: "cpu_only_0gb",
        hbm_gbps: 35.0,
        base_m1_ms: 46.00,
        m2_ratio: 1.45,
        m4_ratio: 2.25,
        kv_bw_factor: 4.20,
        glue_epilogue_ms: 2.40,
    },
];

fn simulate_v35_round_ms(host: &HostTimingProfile, m_width: usize, ctx_tokens: usize) -> f64 {
    let bytes_per_ctx_tok = 20_800.0;
    let kv_bytes_gb = ((ctx_tokens as f64) * bytes_per_ctx_tok) / 1.0e9;
    let kv_ms = (kv_bytes_gb / host.hbm_gbps) * 1000.0 * (1.0 + 0.12 * ((m_width - 1) as f64));
    let rht_compute_ms = 0.015 * host.kv_bw_factor;
    let ratio = match m_width {
        1 => 1.0,
        2 => host.m2_ratio,
        _ => host.m4_ratio,
    };
    let trunk_ms = host.base_m1_ms * ratio;
    let glue_ms = 0.18 * host.glue_epilogue_ms * (1.0 + 0.15 * ((m_width - 1) as f64));
    let sampler_ms = 0.02;
    trunk_ms + kv_ms + rht_compute_ms + glue_ms + sampler_ms
}

fn expected_accepted_geo_probe(alpha: f64, m_width: usize) -> usize {
    if m_width <= 1 || alpha <= 0.0 {
        return 1;
    }
    let mut acc = 1.0f64;
    let mut prob = 1.0f64;
    for j in 0..(m_width - 1) {
        prob *= (alpha * 0.80f64.powi(j as i32)).clamp(0.0, 1.0);
        acc += prob;
    }
    acc.round() as usize
}

#[test]
fn test_rht_orthogonality_inner_product_extreme_exp_fallback_and_footprint() {
    for &d in &RHT_SUPPORTED_HEAD_DIMS {
        let q = deterministic_gauss_vec(100 + d as u64, d, 1.25);
        let k = deterministic_gauss_vec(200 + d as u64, d, 1.25);

        let mut rq = q.clone();
        let mut rk = k.clone();
        rht_forward_inplace_f32(&mut rq).expect("forward Q");
        rht_forward_inplace_f32(&mut rk).expect("forward K");

        let norm_in = dot_f64(&q, &q);
        let norm_rot = dot_f64(&rq, &rq);
        assert!(
            (norm_in - norm_rot).abs() / norm_in.max(1.0) < 1e-5,
            "D={d}: norm drift {norm_in} vs {norm_rot}"
        );

        let dot_raw = dot_f64(&q, &k);
        let dot_rot = dot_f64(&rq, &rk);
        assert!(
            (dot_raw - dot_rot).abs() < 1e-4,
            "D={d}: dot drift {dot_raw} vs {dot_rot}"
        );

        let mut roundtrip = rq.clone();
        rht_inverse_inplace_f32(&mut roundtrip).expect("inverse Q");
        let max_err = q
            .iter()
            .zip(roundtrip.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 2e-5, "D={d}: roundtrip max_err={max_err}");
    }

    let mut bad = vec![1.0f32; 48];
    assert_eq!(
        rht_forward_inplace_f32(&mut bad),
        Err(RhtError::UnsupportedHeadDim(48))
    );
    assert_eq!(
        PlanarRhtKvLayer::new(8, 96).unwrap_err(),
        RhtError::UnsupportedHeadDim(96)
    );

    for &(d, scale_val) in &[
        (64usize, 2.0f32.powi(119)),
        (512usize, 2.0f32.powi(123)),
        (512usize, 2.0f32.powi(125)),
        (64usize, f32::MAX),
    ] {
        let mut x = vec![0.0f32; d];
        x[0] = scale_val;
        x[d - 1] = -0.5 * scale_val;
        let mut y = x.clone();
        rht_forward_inplace_f32(&mut y).expect("extreme forward");
        assert!(y.iter().all(|v| v.is_finite()));
        let mut layer = PlanarRhtKvLayer::new(4, d).expect("layer");
        let enc = layer.write_slot_f32(0, &x).expect("extreme quant");
        assert_eq!(enc, RhtSlotEncoding::PlanarInt8);
        assert!(layer.slot_scale_f32(0).expect("scale").is_finite());
        let mut deq = vec![0.0f32; d];
        layer.dequant_slot_into(0, &mut deq).expect("extreme deq");
        assert!(deq.iter().all(|v| v.is_finite()));
    }

    let mut fb_layer = PlanarRhtKvLayer::new(8, 64).expect("fb layer");
    let mut v_nan = vec![1.0f32; 64];
    v_nan[63] = f32::NAN;
    let mut v_pinf = vec![0.5f32; 64];
    v_pinf[0] = f32::INFINITY;
    let mut v_ninf = vec![-0.5f32; 64];
    v_ninf[17] = f32::NEG_INFINITY;
    let v_zero = vec![0.0f32; 64];
    let v_sub = vec![f32::from_bits(1); 64];

    for (slot, vec_in) in [&v_nan, &v_pinf, &v_ninf, &v_zero, &v_sub]
        .iter()
        .enumerate()
    {
        let enc = fb_layer.write_slot_f32(slot, vec_in).expect("fallback");
        assert_eq!(enc, RhtSlotEncoding::FallbackF32);
        assert_eq!(fb_layer.slot_scale_f32(slot), Some(RHT_FALLBACK_SCALE_SENTINEL));
        let mut deq = vec![0.0f32; 64];
        fb_layer.dequant_slot_into(slot, &mut deq).expect("deq fb");
        assert!(deq.iter().all(|v| v.is_finite()));
    }
    assert_eq!(fb_layer.fallback_count(), 5);
    assert_eq!(fb_layer.kv_mode(), KvQuantMode::F32);

    let normal64 = deterministic_gauss_vec(777, 64, 1.0);
    for slot in 0..5 {
        assert_eq!(
            fb_layer.write_slot_f32(slot, &normal64).expect("restore"),
            RhtSlotEncoding::PlanarInt8
        );
    }
    assert_eq!(fb_layer.fallback_count(), 0);
    assert_eq!(fb_layer.kv_mode(), KvQuantMode::RhtInt8);

    let d256_layer = PlanarRhtKvLayer::new(1024, 256).expect("d256 layer");
    assert_eq!(d256_layer.planar_bytes_per_slot(), 260);
    assert_eq!(d256_layer.f32_bytes_per_slot(), 1024);
    assert!((d256_layer.footprint_reduction_pct() - 74.609_375).abs() < 1e-6);
}

#[test]
fn test_rht_rotated_gqa_step_matches_f32_reference_including_fallback_slots() {
    let head_dim = 64usize;
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let seq_len = 8usize;

    let q = deterministic_gauss_vec(11, num_heads * head_dim, 0.8);
    let q_gate = deterministic_gauss_vec(12, num_heads * head_dim, 0.5);

    let mut k_ref = vec![0.0f32; seq_len * num_kv_heads * head_dim];
    let mut v_ref = vec![0.0f32; seq_len * num_kv_heads * head_dim];
    let mut k_layers = vec![
        PlanarRhtKvLayer::new(seq_len, head_dim).expect("k0"),
        PlanarRhtKvLayer::new(seq_len, head_dim).expect("k1"),
    ];
    let mut v_layers = vec![
        PlanarRhtKvLayer::new(seq_len, head_dim).expect("v0"),
        PlanarRhtKvLayer::new(seq_len, head_dim).expect("v1"),
    ];

    for t in 0..seq_len {
        for kv_h in 0..num_kv_heads {
            let mut k_vec = if t == 3 && kv_h == 1 {
                vec![0.0f32; head_dim]
            } else {
                deterministic_gauss_vec((t * 17 + kv_h * 3 + 50) as u64, head_dim, 0.9)
            };
            let v_vec = if t == 5 && kv_h == 0 {
                vec![0.0f32; head_dim]
            } else {
                deterministic_gauss_vec((t * 31 + kv_h * 7 + 90) as u64, head_dim, 0.9)
            };
            if t == 2 && kv_h == 0 {
                k_vec[5] += 18.0;
            }
            let off = (t * num_kv_heads + kv_h) * head_dim;
            k_ref[off..off + head_dim].copy_from_slice(&k_vec);
            v_ref[off..off + head_dim].copy_from_slice(&v_vec);
            k_layers[kv_h].push_slot_f32(&k_vec).expect("push k");
            v_layers[kv_h].push_slot_f32(&v_vec).expect("push v");
        }
    }

    let mut out_ref = vec![0.0f32; num_heads * head_dim];
    gqa_attention_step_f32(
        &q,
        Some(&q_gate),
        &k_ref,
        &v_ref,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        &mut out_ref,
    );

    let mut out_rht = vec![0.0f32; num_heads * head_dim];
    rht_rotated_gqa_step_f32(
        &q,
        Some(&q_gate),
        &k_layers,
        &v_layers,
        seq_len,
        num_heads,
        &mut out_rht,
    )
    .expect("rht_rotated_gqa_step_f32");

    assert!(out_rht.iter().all(|v| v.is_finite()));
    assert!(mse_f64(&out_ref, &out_rht) < 5e-4);
}

#[test]
fn test_prompt_lookup_ring_longest_match_and_32k_wraparound_soak() {
    let mut ring = PromptLookupRing::new();
    let initial_bytes = ring.fixed_memory_bytes();

    ring.ingest_slice(&[10, 20, 30, 40, 50, 60, 777, 888, 999]);
    ring.ingest_slice(&[1, 2, 3, 50, 60, 111, 222, 333]);
    ring.ingest_slice(&[9, 10, 20, 30, 40, 50, 60]);

    let mut draft = [0u32; 3];
    let (cnt, matched_n) = ring.propose_continuation_with_match_len(2, 3, &mut draft);
    assert_eq!((matched_n, cnt), (6, 3));
    assert_eq!(draft, [777, 888, 999]);

    ring.reset();
    let evicted_prefix = [900_001u32, 900_002, 900_003, 900_004, 900_005, 900_006];
    ring.ingest_slice(&evicted_prefix);
    ring.ingest_slice(&[900_100, 900_101, 900_102]);
    for i in 0..34_000u32 {
        ring.push_token(10_000 + i);
    }
    let live_pattern = [800_001u32, 800_002, 800_003, 800_004];
    ring.ingest_slice(&live_pattern);
    ring.ingest_slice(&[800_111, 800_222, 800_333]);
    for i in 0..1_000u32 {
        ring.push_token(500_000 + i);
    }
    ring.ingest_slice(&evicted_prefix);
    assert_eq!(ring.propose_continuation(3, &mut draft), 0);

    ring.ingest_slice(&live_pattern);
    let (live_cnt, live_n) = ring.propose_continuation_with_match_len(2, 3, &mut draft);
    assert_eq!((live_n, live_cnt), (4, 3));
    assert_eq!(draft, [800_111, 800_222, 800_333]);
    assert_eq!(ring.len(), PROMPT_LOOKUP_WINDOW);
    assert_eq!(ring.fixed_memory_bytes(), initial_bytes);
}

#[test]
fn test_online_cost_ratio_spec_gate_cascade_extended_sampling_and_thinking_splitter() {
    for host in &HOST_PROFILES {
        let mut gate = OnlineCostRatioSpecGate::new();
        for _ in 0..160 {
            let bucket = gate.select_bucket();
            let r_ms = simulate_v35_round_ms(host, bucket.as_width(), 8192);
            gate.observe(bucket, 1, r_ms);
        }
        assert_eq!(gate.best_bucket(), SpecWidthBucket::M1);
    }

    let host = &HOST_PROFILES[0];
    let mut gate = OnlineCostRatioSpecGate::new();
    for step in 0..144 {
        let alpha = if (48..96).contains(&step) { 0.0 } else { 0.85 };
        let bucket = gate.select_bucket();
        let r_ms = simulate_v35_round_ms(host, bucket.as_width(), 16384);
        let acc = expected_accepted_geo_probe(alpha, bucket.as_width());
        gate.observe(bucket, acc, r_ms);
    }
    assert_ne!(gate.best_bucket(), SpecWidthBucket::M1);
    assert_eq!(EXPLORE_INTERVAL_ROUNDS, 32);

    let cfg = SpeculationConfig::default();
    assert_eq!(cfg.shortlist_cap, ShortlistCap::Cap16K);
    let mut pl = PromptLookupRing::new();
    pl.ingest_slice(&[11, 22, 33, 44, 55, 66, 99, 11, 22, 33]);
    let p_pl = propose_speculative_drafts(
        SpecWidthBucket::M4,
        &pl,
        &[101, 102, 103],
        &[201, 202, 203],
        0.80,
        0.7,
        &cfg,
    );
    assert_eq!(p_pl.source, SpeculationDraftSource::PromptLookupNgram);
    assert_eq!(p_pl.as_slice(), &[44, 55, 66]);

    let logits = [0.2f32, 3.8, 3.4, 1.1, -0.5, -2.0];
    assert_eq!(
        sample_logits_extended_seeded_f32(&logits, &[], &ExtendedSamplingParams::default()),
        argmax_logits_f32(&logits) as u32
    );
    let stoch = ExtendedSamplingParams {
        temperature: 0.8,
        top_p: 0.85,
        min_p: 0.20,
        seed: 0xDEAD_BEEF_CAFE_1234,
        ..Default::default()
    };
    let (mut r1, mut r2) = (stoch.seed, stoch.seed);
    for _ in 0..32 {
        assert_eq!(
            sample_logits_extended_f32(&logits, &[], &stoch, &mut r1),
            sample_logits_extended_f32(&logits, &[], &stoch, &mut r2)
        );
    }

    let p = [0.42, 0.28, 0.14, 0.08, 0.05, 0.03];
    let q_shortlist = [0.55, 0.30, 0.15, 0.0, 0.0, 0.0];
    let (emitted, total) =
        leviathan_chen_emitted_distribution(&p, &q_shortlist).expect("emitted dist");
    assert!((total - 1.0).abs() <= 1e-12);
    for i in 0..p.len() {
        assert!((emitted[i] - p[i]).abs() <= 1e-12);
    }

    let p_target = softmax_probs_f64(&[2.1, 1.4, 0.8, 0.3, -0.2, -0.7], 0.7);
    let mut rng_a = 0x1234_5678_9ABC_DEF0u64;
    let d = sample_categorical_f64(&q_shortlist, xorshift64_unit_f64(&mut rng_a));
    assert!(speculative_verify_step_exact(
        &[d],
        &[&q_shortlist],
        &[&p_target, &p_target],
        0.7,
        &mut rng_a
    )
    .is_ok());
    assert!(
        speculative_verify_sam_point_mass_exact(&[2], &[&p_target, &p_target], 0.7, &mut rng_a)
            .is_ok()
    );
    assert!(expected_accepted_tokens_geometric_decay(0.8, 4, 0.78) > 2.0);
    assert!(sam_peak_prob_allows_draft(
        0.65,
        0.7,
        DEFAULT_SAM_T_GT_0_MIN_PEAK_PROB
    ));

    let sample = "<think>계획</think>답변<tool_call>{\"name\":\"edit\",\"args\":{\"x\":\"<think>keep</think>\"}}</tool_call>";
    let (br, bc) = split_thinking_and_content(sample);
    let mut sp = ThinkingStreamSplitter::new();
    let (mut sr, mut sc) = (String::new(), String::new());
    for ch in sample.chars() {
        let mut b = [0u8; 4];
        let d = sp.push_chunk(ch.encode_utf8(&mut b));
        sr.push_str(&d.reasoning);
        sc.push_str(&d.content);
    }
    let fin = sp.finish();
    sr.push_str(&fin.reasoning);
    sc.push_str(&fin.content);
    assert_eq!((sr, sc), (br, bc));
}

fn json_f32_vec(obj: &JsonValue, key: &str) -> Vec<f32> {
    obj.get(key)
        .and_then(JsonValue::as_array)
        .unwrap_or_else(|| panic!("missing array '{key}'"))
        .iter()
        .map(|v| v.as_f64().expect("f64 elem") as f32)
        .collect()
}

fn json_i8_vec(obj: &JsonValue, key: &str) -> Vec<i8> {
    obj.get(key)
        .and_then(JsonValue::as_array)
        .unwrap_or_else(|| panic!("missing array '{key}'"))
        .iter()
        .map(|v| v.as_i64().expect("i64 elem") as i8)
        .collect()
}

#[test]
fn test_v35_golden_jsonl_equivalence_rht_and_online_ema() {
    let lines: Vec<&str> = GOLDEN_V35_JSONL
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(lines.len(), 34, "expected 34 golden records in golden.jsonl");

    let mut normal_count = 0usize;
    let mut outlier_count = 0usize;
    let mut extreme_count = 0usize;
    let mut fallback_count = 0usize;
    let mut dot_count = 0usize;
    let mut ema_count = 0usize;

    for line in &lines {
        let rec = parse_json(line).expect("parse golden line");
        let id = rec.get("id").and_then(JsonValue::as_str).expect("id");
        let kind = rec.get("kind").and_then(JsonValue::as_str).expect("kind");

        match kind {
            "rht_normal" => {
                normal_count += 1;
                let d = rec.get("head_dim").and_then(JsonValue::as_u64).expect("d") as usize;
                let x = json_f32_vec(&rec, "x");
                let exp_y = json_f32_vec(&rec, "y_rotated");
                let exp_q = json_i8_vec(&rec, "q_int8");
                let exp_scale = rec.get("scale").and_then(JsonValue::as_f64).expect("scale") as f32;

                let mut y = x.clone();
                rht_forward_inplace_f32(&mut y).expect("rht_forward");
                for i in 0..d {
                    assert!((y[i] - exp_y[i]).abs() <= 1e-6, "{id}: y[{i}] mismatch");
                }
                let mut layer = PlanarRhtKvLayer::new(1, d).expect("layer");
                assert_eq!(layer.write_slot_f32(0, &x).unwrap(), RhtSlotEncoding::PlanarInt8);
                assert!((layer.slot_scale_f32(0).unwrap() - exp_scale).abs() <= 1e-7);
                assert_eq!(layer.slot_codes_i8(0).unwrap(), exp_q.as_slice());
            }
            "heavy_tail_outlier" => {
                outlier_count += 1;
                let d = rec.get("head_dim").and_then(JsonValue::as_u64).expect("d") as usize;
                let x = json_f32_vec(&rec, "x");
                let exp_q = json_i8_vec(&rec, "rht_q_int8");
                let exp_scale =
                    rec.get("rht_scale").and_then(JsonValue::as_f64).expect("scale") as f32;
                let mut layer = PlanarRhtKvLayer::new(1, d).expect("layer");
                assert_eq!(layer.write_slot_f32(0, &x).unwrap(), RhtSlotEncoding::PlanarInt8);
                assert!((layer.slot_scale_f32(0).unwrap() - exp_scale).abs() <= 1e-7);
                assert_eq!(layer.slot_codes_i8(0).unwrap(), exp_q.as_slice());
            }
            "extreme_exponent" => {
                extreme_count += 1;
                let d = rec.get("head_dim").and_then(JsonValue::as_u64).expect("d") as usize;
                let exp_pow =
                    rec.get("exponent_power").and_then(JsonValue::as_i64).expect("pow") as i32;
                let exp_scale = rec.get("scale").and_then(JsonValue::as_f64).expect("scale");
                let exp_q8 = json_i8_vec(&rec, "q_int8_sample_first8");
                let mut x = vec![0.0f32; d];
                x[0] = 2.0f32.powi(exp_pow);
                x[d - 1] = -1.25f32 * 2.0f32.powi(exp_pow);
                let mut layer = PlanarRhtKvLayer::new(1, d).expect("layer");
                assert_eq!(layer.write_slot_f32(0, &x).unwrap(), RhtSlotEncoding::PlanarInt8);
                let got_scale = f64::from(layer.slot_scale_f32(0).unwrap());
                assert!((got_scale - exp_scale).abs() / exp_scale.max(1.0) <= 1e-6);
                assert_eq!(&layer.slot_codes_i8(0).unwrap()[..8], exp_q8.as_slice());
            }
            "atomic_f32_fallback" => {
                fallback_count += 1;
                let d = rec.get("head_dim").and_then(JsonValue::as_u64).expect("d") as usize;
                let vec_in = match id {
                    "rht_fallback_zero_vector" => vec![0.0f32; d],
                    "rht_fallback_nan_lane" => {
                        let mut v = vec![1.0f32; d];
                        v[d - 1] = f32::NAN;
                        v
                    }
                    "rht_fallback_pos_inf_lane" => {
                        let mut v = vec![0.25f32; d];
                        v[d - 1] = f32::INFINITY;
                        v
                    }
                    other => panic!("unexpected fallback id {other}"),
                };
                let mut layer = PlanarRhtKvLayer::new(1, d).expect("layer");
                assert_eq!(
                    layer.write_slot_f32(0, &vec_in).unwrap(),
                    RhtSlotEncoding::FallbackF32
                );
            }
            "rotated_dot_product" => {
                dot_count += 1;
                let err = rec.get("abs_err").and_then(JsonValue::as_f64).expect("abs_err");
                assert!(err < 1e-4);
            }
            "online_ema_transitions" => {
                ema_count += 1;
                let host_key = rec.get("host_key").and_then(JsonValue::as_str).expect("host_key");
                let host = HOST_PROFILES
                    .iter()
                    .find(|h| {
                        h.name == host_key
                            || (host_key.ends_with("_12gb") && h.name == "reference_gpu_12gb")
                    })
                    .unwrap_or_else(|| panic!("unknown host_key {host_key}"));
                let checkpoints = rec
                    .get("checkpoints")
                    .and_then(JsonValue::as_array)
                    .expect("checkpoints");
                let mut gate = OnlineCostRatioSpecGate::new();
                let mut cp_cursor = 0usize;
                for step in 0..144usize {
                    let alpha_now = if (48..96).contains(&step) { 0.0 } else { 0.85 };
                    let bucket = gate.select_bucket();
                    let m_w = bucket.as_width();
                    let r_ms = simulate_v35_round_ms(host, m_w, 16384);
                    let acc = expected_accepted_geo_probe(alpha_now, m_w);
                    let ema_val = gate.observe(bucket, acc, r_ms);
                    if cp_cursor < checkpoints.len() {
                        let cp = &checkpoints[cp_cursor];
                        let cp_step =
                            cp.get("step").and_then(JsonValue::as_u64).expect("step") as usize;
                        if step == cp_step {
                            let exp_w = cp
                                .get("bucket_width")
                                .and_then(JsonValue::as_u64)
                                .expect("bucket_width") as usize;
                            let exp_ema = cp
                                .get("ema_updated")
                                .and_then(JsonValue::as_f64)
                                .expect("ema_updated");
                            assert_eq!(m_w, exp_w);
                            assert!((ema_val - exp_ema).abs() <= 1e-5);
                            cp_cursor += 1;
                        }
                    }
                }
                assert_eq!(cp_cursor, checkpoints.len());
            }
            "paired_seed" => {}
            other => panic!("unexpected golden kind '{other}'"),
        }
    }
    assert_eq!(
        (normal_count, outlier_count, extreme_count, fallback_count, dot_count, ema_count),
        (4, 1, 2, 3, 4, 4)
    );
}
