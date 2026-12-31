// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure `U-A` Phase 1 policy & math core for `Qwen/Qwen4-35B-A3B` (`docs/ETHOS.md` Clauses 11–12):
//! 1. [`PleRamCachePolicy`]: bounded `<= min(2 GiB, 25% free RAM)` `W-TinyLFU` RAM cache policy.
//! 2. [`PleNgramHasher`]: exact `SplitMix64` (`+0x9E3779B97F4A7C15` pre-mix) 16-head PLE hasher.
//! 3. [`Nf4G32Quantizer`]: `DHPLE001` `68 B/row` (`NF4_G32`) quantizer with 4-step branchless
//!    midpoint binary search and strict IEEE-754 binary16 `[-65504, 65504]` row super-scale clamp.
//! 4. [`qsa_selected_token_count`] & [`HybridSamMtpGate`] (`select` + `select_v34`).
//! 5. [`Hc4MixReference`] + reusable zero-alloc [`Hc4Scratch`] and [`qwen4_dual_slot_deltanet_commit`].
//!
//! Strictly `#![forbid(unsafe_code)]`, `0` OS I/O, `0` external crates.

mod hc4;
mod hybrid_gate;
mod ple_policy;

pub use hc4::{qwen4_dual_slot_deltanet_commit, Hc4MixReference, Hc4ScalarOutput, Hc4Scratch};
pub use hybrid_gate::{
    estimate_qwen4_verify_step_ms, estimate_qwen4_verify_step_ms_v34, qsa_selected_token_count,
    HybridGateDecision, HybridSamMtpGate, Qwen4OnlineRidgePredictor, SpecDraftMode,
    CONSEC_ZERO_BACKOFF_LIMIT, MTP_1L_SHORTLIST_16K_DRAFT_MS, QSA_COMPRESS_RATIO,
    QSA_INDEXER_BUDGET, QWEN4_STEP_WCET_MS, SAM_DRAFT_MS,
};
pub use ple_policy::{
    build_ple_layer_multipliers, f64_to_f16_clamped_bits, nf4_nearest_code_idx, splitmix64_step,
    Nf4G32Quantizer, PleNgramHasher, PleNgramRowCoord, PleRamBudgetDecision, PleRamCachePolicy,
    FP16_MAX_F32, FP16_MAX_F64, NF4_CODEBOOK_F64, NF4_MIDPOINTS_F64, OS_EMERGENCY_RESERVE_MIB,
    PLE_CACHE_SLOT_BYTES, PLE_HEADS_PER_NGRAM, PLE_MAX_CACHE_CAP_MIB, PLE_NGRAM_SIZE,
    PLE_PADDED_VOCAB_ROWS, PLE_ROWS_PER_SHARD, PLE_SHARDS, PLE_SUBARENA_QUANT_MIB,
    QWEN4_EOS_TOKEN_ID, QWEN4_HC_COUNT, QWEN4_HC_LOWRANK, QWEN4_HIDDEN_DIM, QWEN4_NUM_LAYERS,
    QWEN4_TOP_K, QWEN4_VOCAB_SIZE, SPLITMIX64_GAMMA,
};

#[cfg(test)]
mod tests {
    use super::*;
    use saebyeok_contract::{PLE_HEAD_DIM, PLE_NF4_G32_ROW_BYTES, PLE_QWEN4_LAYER_MULTIPLIERS};

    fn linear_nf4_nearest_ref(norm_v: f64) -> usize {
        let mut best_c_idx = 0usize;
        let mut best_d = f64::INFINITY;
        for (ci, &c_val) in NF4_CODEBOOK_F64.iter().enumerate() {
            let d_c = (norm_v - c_val).abs();
            if d_c < best_d {
                best_d = d_c;
                best_c_idx = ci;
            }
        }
        best_c_idx
    }

    #[test]
    fn test_nf4_4step_binary_midpoint_search_exact_parity_with_linear_scan() {
        // Test exact centroids, exact midpoints, +-1 ULP around midpoints, and 10,001 grid points.
        for &c in &NF4_CODEBOOK_F64 {
            assert_eq!(nf4_nearest_code_idx(c), linear_nf4_nearest_ref(c));
        }
        for &m in &NF4_MIDPOINTS_F64 {
            let m_prev = f64::from_bits(m.to_bits() - 1);
            let m_next = f64::from_bits(m.to_bits() + 1);
            for v in [m_prev, m, m_next] {
                assert_eq!(
                    nf4_nearest_code_idx(v),
                    linear_nf4_nearest_ref(v),
                    "NF4 midpoint tie-break mismatch at v={v}"
                );
            }
        }
        for step in 0..=10_000 {
            let x = -1.0 + 2.0 * (step as f64) / 10_000.0;
            assert_eq!(nf4_nearest_code_idx(x), linear_nf4_nearest_ref(x));
        }
    }

    #[test]
    fn test_splitmix64_exact_qwen4_multipliers_and_hashes() {
        let mults = build_ple_layer_multipliers(0, 1234);
        assert_eq!(mults, PLE_QWEN4_LAYER_MULTIPLIERS);
        assert_eq!(
            mults,
            [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );

        let hasher = PleNgramHasher::qwen4_canonical();
        let rows = hasher.hash_token_16(1512, 999, 888, 0);
        assert_eq!(
            [
                rows[0].shard_id,
                rows[0].local_row / 1024,
                rows[0].local_row % 1024,
                rows[8].shard_id,
                rows[8].local_row / 1024,
                rows[8].local_row % 1024,
                rows[15].shard_id,
                rows[15].local_row / 1024,
                rows[15].local_row % 1024,
            ],
            [6, 73, 698, 65, 888, 590, 126, 1123, 458]
        );
    }

    #[test]
    fn test_ple_ram_cache_policy_bounds_and_fail_closed() {
        let steady = PleRamCachePolicy::compute_budget(31_744.0, 22_405.12, 0.0);
        assert!((steady.budget_mib - 2048.0).abs() < 1e-6);
        assert_eq!(steady.max_cached_rows, 28_256_363);
        assert!(!steady.ram_pressure);

        let spiked = PleRamCachePolicy::compute_budget(31_744.0, 22_405.12, 4096.0);
        assert!((spiked.budget_mib - 1296.0).abs() < 1e-6);
        assert_eq!(spiked.max_cached_rows, 17_880_980);
        assert!(!spiked.ram_pressure);

        let nan_case = PleRamCachePolicy::compute_budget(f64::NAN, 22_405.12, 0.0);
        assert_eq!(nan_case.budget_mib, 0.0);
        assert_eq!(nan_case.max_cached_rows, 0);
        assert!(nan_case.ram_pressure);

        let neg_case = PleRamCachePolicy::compute_budget(-32_768.0, 22_405.12, 0.0);
        assert_eq!(neg_case.budget_mib, 0.0);
        assert!(neg_case.ram_pressure);
    }

    #[test]
    fn test_nf4_g32_quantizer_accuracy_and_extreme_fp16_clamp() {
        let mut src = [0.0f32; PLE_HEAD_DIM];
        for (i, slot) in src.iter_mut().enumerate() {
            let t = (i as f32) * 0.37 - 12.0;
            *slot = t.sin() * 0.45 + (t * 0.23).cos() * 0.15;
        }
        let mut packed = [0u8; PLE_NF4_G32_ROW_BYTES];
        let cos_err = Nf4G32Quantizer::quantize_row_128(&src, &mut packed);
        assert!(cos_err <= 0.01, "NF4_G32 cosine error {cos_err} exceeded 0.01");

        let mut recon = [0.0f32; PLE_HEAD_DIM];
        Nf4G32Quantizer::dequantize_row_128_default(&packed, &mut recon);
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in src.iter().zip(recon.iter()) {
            assert!(b.is_finite());
            dot += f64::from(a) * f64::from(b);
            na += f64::from(a) * f64::from(a);
            nb += f64::from(b) * f64::from(b);
        }
        let dequant_err = 1.0 - dot / (na.sqrt() * nb.sqrt());
        assert!(
            dequant_err <= 0.01,
            "dequantized NF4_G32 cosine error {dequant_err} exceeded 0.01"
        );

        let huge = [1.0e35f32; PLE_HEAD_DIM];
        let mut huge_packed = [0u8; PLE_NF4_G32_ROW_BYTES];
        let _ = Nf4G32Quantizer::quantize_row_128(&huge, &mut huge_packed);
        let mut huge_out = [0.0f32; PLE_HEAD_DIM];
        Nf4G32Quantizer::dequantize_row_128_default(&huge_packed, &mut huge_out);
        assert!(huge_out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_hybrid_sam_mtp_gate_select_and_v34_deltanet_peak_prob() {
        let gate = HybridSamMtpGate::default();
        let d_code = gate.select(
            7.0,
            3,
            0.88,
            0.82,
            0.80,
            0.74,
            false,
            false,
            QWEN4_STEP_WCET_MS,
            true,
        );
        assert_eq!(d_code.mode, SpecDraftMode::Sam);
        assert_eq!(d_code.m_width, 4);

        // v3.4/v3.6: T > 0 with low peak prob blocks SAM and routes to MTP
        let d_v34_low_peak = gate.select_v34(
            7.0,
            3,
            0.88,
            0.84,
            0.80,
            0.74,
            0.7,
            0.20,
            true,
            false,
            false,
            QWEN4_STEP_WCET_MS,
            true,
        );
        assert_eq!(d_v34_low_peak.mode, SpecDraftMode::Mtp);

        let d_nan = gate.select(
            6.0,
            3,
            f64::NAN,
            0.85,
            0.80,
            0.72,
            false,
            false,
            QWEN4_STEP_WCET_MS,
            true,
        );
        assert_eq!(d_nan.mode, SpecDraftMode::None);
        assert_eq!(d_nan.m_width, 1);
        assert_eq!(d_nan.predicted_alpha, 0.0);
    }

    #[test]
    fn test_hc4_mix_reference_with_scratch_zero_drift() {
        let w_inj = [
            [0.30, -0.10, 0.40, 0.20],
            [-0.25, 0.45, -0.15, 0.35],
            [0.50, 0.20, -0.40, -0.10],
            [-0.15, -0.30, 0.25, 0.55],
        ];
        let out = Hc4MixReference::mix_and_combine_scalar_streams(
            [0.8, -0.4, 1.2, 0.2],
            [0.05, -0.02, 0.04, 0.01],
            [0.6, -0.3, 0.5, 0.2],
            [0.4, 0.2, -0.5, 0.3],
            w_inj,
            0.75,
        );
        assert!((out.mixed - 0.265_110_299_7).abs() < 1e-7);

        let mut streams_f32 = [0.8f32, -0.4, 1.2, 0.2];
        let w_norm_f32 = [0.05f32, -0.02, 0.04, 0.01];
        let w_down_f32 = [0.6f32, -0.3, 0.5, 0.2];
        let w_up_f32 = [0.4f32, 0.2, -0.5, 0.3];
        let w_inj_flat: Vec<f32> = w_inj.iter().flatten().map(|&v| v as f32).collect();
        let mut mixed_alloc = [0.0f32; 1];
        let mut mixed_scratch = [0.0f32; 1];
        let mut scratch = Hc4Scratch::with_capacity(1, 1);

        let alphas_a = Hc4MixReference::mix_streams_f32(
            &streams_f32,
            1,
            1,
            &w_norm_f32,
            &w_down_f32,
            &w_up_f32,
            Some(&w_inj_flat),
            1e-6,
            &mut mixed_alloc,
        )
        .expect("HC4 alloc mix");
        let alphas_s = Hc4MixReference::mix_streams_f32_with_scratch(
            &streams_f32,
            1,
            1,
            &w_norm_f32,
            &w_down_f32,
            &w_up_f32,
            Some(&w_inj_flat),
            1e-6,
            &mut mixed_scratch,
            &mut scratch,
        )
        .expect("HC4 scratch mix");
        assert_eq!(mixed_alloc[0].to_bits(), mixed_scratch[0].to_bits());
        assert_eq!(alphas_a, alphas_s);

        Hc4MixReference::combine_streams_inplace_f32(&mut streams_f32, 1, alphas_s, &[0.75f32])
            .expect("HC4 combine");
        for c in 0..4 {
            assert!((f64::from(streams_f32[c]) - out.combined[c]).abs() < 1e-5);
        }
    }
}
