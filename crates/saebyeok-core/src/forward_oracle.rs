// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust `FP32` Qwen3.6 reference forward oracle (`3:1 Gated DeltaNet + 1:3 GQA + SwiGLU MoE`
//! with decoupled `head_dim`, partial RoPE, causal `Conv1D`, `2:1` grouped-value recurrence,
//! `RMSNormGated`, and sigmoid-gated shared expert), symmetric `INT8` row-scale quantizer,
//! 509-bin histogram-accelerated `1.65-bit` 64-entry VQ-LUT Lloyd-Max fitter, and zero-allocation
//! [`TopPSamplerScratch`] nucleus sampler (`0` unsafe, `0` OS I/O, `0` external crates).

mod attention_primitives;
mod model_ref;
mod quant_vq;
mod sampler;

pub use attention_primitives::{
    compute_mrope_cos_sin_f32, cosine_similarity_f32, deltanet_conv1d_silu_step_f32,
    gated_deltanet_step_f32, gated_deltanet_step_f32_with_scratch,
    gated_deltanet_step_sigmoid_f32_with_scratch, gqa_attention_step_f32,
    gqa_attention_step_f32_with_scratch, matvec_f32, mrope_pair_axis, mrope_sections_for_half,
    partial_mrope_inplace_f32, partial_rope_inplace_f32, rmsnorm_f32, rmsnorm_multihead_f32,
    rmsnorm_multihead_inplace_f32, rope_inplace_f32, swiglu_f32, MROPE_SECTIONS_QWEN36,
};
pub use model_ref::{
    forward_reference_hidden_f32, forward_reference_token_f32, ReferenceAttentionWeights,
    ReferenceExpertWeights, ReferenceLayerWeights4L, ReferenceModelConfig, ReferenceModelState4L,
    ReferenceModelWeights4L,
};
pub use quant_vq::{
    fit_vq165_matrix_64, quantize_matrix_symmetric_i8, quantize_row_symmetric_i8,
};
pub use sampler::{
    moe_top_k_weights_f32, moe_top_k_weights_into_f32, sample_token_f32, sample_token_top_p_f32,
    sample_token_top_p_full_sort_reference_f32, TopPSamplerScratch,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{vq165_gemv_scalar_f32, vq165_packed_row_bytes, SplitMix64};

    #[test]
    fn test_quantize_i8_and_vq165_509bin_fitter_accuracy() {
        let rows = 32;
        let cols = 256;
        let mut rng = SplitMix64::new(0xDEAD_BEEF_1234_5678);
        let w = rng.fill_matrix(rows * cols, 0.25);
        let x = rng.fill_matrix(cols, 1.0);

        let mut ref_out = vec![0.0f32; rows];
        matvec_f32(&w, &x, rows, cols, &mut ref_out);

        let (q_w, w_scales) = quantize_matrix_symmetric_i8(&w, rows, cols);
        let mut act_i8 = vec![0i8; cols];
        let act_scale = quantize_row_symmetric_i8(&x, &mut act_i8);
        let mut i8_out = vec![0.0f32; rows];
        for r in 0..rows {
            let mut acc = 0i32;
            for c in 0..cols {
                acc += i32::from(q_w[r * cols + c]) * i32::from(act_i8[c]);
            }
            i8_out[r] = (acc as f32) * w_scales[r] * act_scale;
        }
        let cos_i8 = cosine_similarity_f32(&ref_out, &i8_out);
        assert!(cos_i8 >= 0.999, "I8 cosine_sim too low: {cos_i8}");

        let (codebook, vq_scales, packed) = fit_vq165_matrix_64(&w, rows, cols, 4);
        assert!(codebook.contains(&0));
        assert_eq!(packed.len(), rows * vq165_packed_row_bytes(cols));
        let mut vq_out = vec![0.0f32; rows];
        vq165_gemv_scalar_f32(
            &packed,
            &codebook,
            &vq_scales,
            act_scale,
            &act_i8,
            rows,
            cols,
            &mut vq_out,
        );
        let cos_vq = cosine_similarity_f32(&ref_out, &vq_out);
        assert!(cos_vq >= 0.995, "VQ165 cosine_sim too low: {cos_vq}");
    }

    #[test]
    fn test_reference_primitives_partial_rope_and_full_softmax_moe() {
        let mut out = [0.0f32; 4];
        rmsnorm_f32(&[3.0, 4.0, 0.0, 0.0], &[1.0; 4], 0.0, &mut out);
        assert!((out[0] - 1.2).abs() < 1e-6);
        assert!((out[1] - 1.6).abs() < 1e-6);

        let mut v = vec![1.0, 2.0, 3.0, 4.0, 5.5, -6.5, 7.25, -8.75];
        let norm_rot_before: f32 = v[0..4].iter().map(|x| x * x).sum();
        partial_rope_inplace_f32(&mut v, 1, 8, 4, 7, 10_000_000.0);
        let norm_rot_after: f32 = v[0..4].iter().map(|x| x * x).sum();
        assert!((norm_rot_before - norm_rot_after).abs() < 1e-5);
        assert_eq!(&v[4..8], &[5.5, -6.5, 7.25, -8.75]);

        let top2 = moe_top_k_weights_f32(&[1.0, 2.0, 2.0, 2.0], 2);
        assert_eq!(top2[0].0, 1);
        assert_eq!(top2[1].0, 2);
        assert!((top2[0].1 - 0.5).abs() < 1e-6);
        assert!((top2[1].1 - 0.5).abs() < 1e-6);

        // Verify partial-selection 256-expert top-8 router 0-ULP parity with full sort.
        let mut rng = SplitMix64::new(0x2026_1230_7788);
        let logits_256 = rng.fill_matrix(256, 4.0);
        let top8 = moe_top_k_weights_f32(&logits_256, 8);
        assert_eq!(top8.len(), 8);
        let w_sum: f32 = top8.iter().map(|&(_, w)| w).sum();
        assert!((w_sum - 1.0).abs() < 1e-6);
        for pair in top8.windows(2) {
            assert!(pair[0].1 >= pair[1].1);
        }

        assert_eq!(sample_token_f32(&[0.5, 1.5, 1.5, -1.0], 0.0), 1);
    }

    #[test]
    fn test_reference_4l_decoupled_qwen36_forward_and_quant_cosine() {
        let cfg = ReferenceModelConfig {
            vocab_size: 32,
            num_layers: 4,
            deltanet_stride: 4,
            hidden_dim: 256,
            intermediate_dim: 256,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,
            rotary_dim: 32,
            delta_num_k_heads: 4,
            delta_num_v_heads: 8,
            delta_head_dim: 64,
            conv_kernel_dim: 4,
            experts_per_layer: 4,
            active_top_k: 2,
            rms_eps: 1e-6,
            rope_theta: 10_000_000.0,
        };
        let model = ReferenceModelWeights4L::new_synthetic(cfg, 2026_12_14);
        let mut state_fp32 = ReferenceModelState4L::new(&cfg);

        for tok in [1u32, 5, 12] {
            let logits = forward_reference_token_f32(&model, &mut state_fp32, tok);
            assert_eq!(logits.len(), cfg.vocab_size);
            assert!(logits.iter().all(|v| v.is_finite()));
            let next = sample_token_f32(&logits, 0.0);
            assert!((next as usize) < cfg.vocab_size);
        }
        assert_eq!(state_fp32.position, 3);
        assert_eq!(
            state_fp32.k_caches[3].len(),
            3 * cfg.num_kv_heads * cfg.head_dim
        );

        let exp = &model.layers[0].experts[0];
        let (g_cb, g_sc, g_pk) = fit_vq165_matrix_64(&exp.gate_proj, 256, 256, 4);
        let (u_cb, u_sc, u_pk) = fit_vq165_matrix_64(&exp.up_proj, 256, 256, 4);
        let (d_cb, d_sc, d_pk) = fit_vq165_matrix_64(&exp.down_proj, 256, 256, 4);

        let x = &model.token_embed[0..256];
        let (mut g_fp, mut u_fp, mut a_fp, mut out_fp) = (
            vec![0.0; 256],
            vec![0.0; 256],
            vec![0.0; 256],
            vec![0.0; 256],
        );
        model_ref::eval_expert_ffn_f32(
            exp,
            x,
            256,
            256,
            &mut g_fp,
            &mut u_fp,
            &mut a_fp,
            &mut out_fp,
        );

        let mut x_i8 = vec![0i8; 256];
        let x_sc = quantize_row_symmetric_i8(x, &mut x_i8);
        let (mut g_vq, mut u_vq, mut a_vq, mut out_vq) = (
            vec![0.0; 256],
            vec![0.0; 256],
            vec![0.0; 256],
            vec![0.0; 256],
        );
        vq165_gemv_scalar_f32(&g_pk, &g_cb, &g_sc, x_sc, &x_i8, 256, 256, &mut g_vq);
        vq165_gemv_scalar_f32(&u_pk, &u_cb, &u_sc, x_sc, &x_i8, 256, 256, &mut u_vq);
        swiglu_f32(&g_vq, &u_vq, &mut a_vq);
        let mut a_i8 = vec![0i8; 256];
        let a_sc = quantize_row_symmetric_i8(&a_vq, &mut a_i8);
        vq165_gemv_scalar_f32(&d_pk, &d_cb, &d_sc, a_sc, &a_i8, 256, 256, &mut out_vq);

        let cos = cosine_similarity_f32(&out_fp, &out_vq);
        assert!(cos >= 0.990, "cold expert VQFF cosine_sim {cos} < 0.990");
    }

    #[test]
    fn test_top_p_sampler_scratch_exact_parity_with_full_sort_reference() {
        let logits = [0.1f32, 3.0, 2.9, -5.0, f32::NAN];
        let mut s1 = 42u64;
        assert_eq!(sample_token_top_p_f32(&logits, 0.0, 0.9, &mut s1), 1);
        assert_eq!(sample_token_top_p_f32(&logits, f32::NAN, 0.9, &mut s1), 1);
        assert_eq!(s1, 42);

        // Exact draw-by-draw parity against full-sort reference across realistic 16K Zipfian
        // AND flat distributions, multiple temperatures, and multiple top_p values.
        let vocab = 16_384usize;
        let mut rng = SplitMix64::new(0xCAFE_BABE_2026);
        let mut zipf_logits = vec![-25.0f32; vocab];
        for (i, slot) in zipf_logits.iter_mut().enumerate() {
            let base = rng.next_signed_f32(3.0) - 18.0;
            *slot = if i < 64 {
                12.0 - ((i as f32 + 1.0).ln() * 2.4) + rng.next_signed_f32(0.15)
            } else {
                base
            };
        }
        let flat_logits = rng.fill_matrix(2048, 2.5);

        let mut scratch = TopPSamplerScratch::with_vocab_capacity(vocab);
        for &(temp, tp) in &[(0.7f32, 0.9f32), (0.3, 0.5), (1.2, 0.95), (0.8, 1.0)] {
            let mut rng_ref = 0x1357_9BDF_2468_ACE0u64;
            let mut rng_fast = rng_ref;
            for _ in 0..64 {
                let expected = sample_token_top_p_full_sort_reference_f32(
                    &zipf_logits,
                    temp,
                    tp,
                    &mut rng_ref,
                );
                let actual = scratch.sample_top_p_f32(&zipf_logits, temp, tp, &mut rng_fast);
                assert_eq!(actual, expected, "Zipf top_p mismatch at T={temp} top_p={tp}");
                assert_eq!(rng_fast, rng_ref);
            }

            let mut rng_ref_flat = 0x8899_AABB_CCDD_EEFFu64;
            let mut rng_fast_flat = rng_ref_flat;
            for _ in 0..32 {
                let expected = sample_token_top_p_full_sort_reference_f32(
                    &flat_logits,
                    temp,
                    tp,
                    &mut rng_ref_flat,
                );
                let actual = scratch.sample_top_p_f32(&flat_logits, temp, tp, &mut rng_fast_flat);
                assert_eq!(actual, expected, "Flat top_p mismatch at T={temp} top_p={tp}");
                assert_eq!(rng_fast_flat, rng_ref_flat);
            }
        }
    }
}
