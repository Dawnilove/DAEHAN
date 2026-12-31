#![forbid(unsafe_code)]
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Before-vs-after microbenchmark & accuracy verification suite for the Wave 2A Contract-Core
//! Overhaul (`CRC32C`, `248,320`-vocab `TopP`, `FP8 E4M3`, and pure-Rust `PNG` & `Baseline JPEG`).

use std::hint::black_box;
use std::time::Instant;

use saebyeok_contract::{crc32c, crc32c_update_scalar_1b};
use saebyeok_core::{
    decode_image_bytes, decode_jpeg_to_rgb24, decode_png_to_rgb24,
    dequantize_fp8_e4m3_scalar_branching_reference, dequantize_fp8_e4m3_subrange_with_f32_scales,
    encode_baseline_jpeg_rgb24, encode_png_rgb8, sample_token_top_p_full_sort_reference_f32,
    Fp8ScaleLayout, SplitMix64, TopPSamplerScratch, QWEN4_VOCAB_SIZE,
};

#[test]
fn test_wave2a_overhaul_before_vs_after_microbenchmarks() {
    // =========================================================================
    // 1. CRC32C: 1-byte/iter scalar (before) vs Slicing-by-8 (after) on 16 MiB
    // =========================================================================
    let crc_len = 16 * 1024 * 1024;
    let mut crc_buf = vec![0u8; crc_len];
    for (i, b) in crc_buf.iter_mut().enumerate() {
        *b = (i.wrapping_mul(131).wrapping_add(17) & 0xFF) as u8;
    }

    let crc_before_val = crc32c_update_scalar_1b(0, black_box(&crc_buf));
    let crc_after_val = crc32c(black_box(&crc_buf));
    assert_eq!(crc_before_val, crc_after_val, "CRC32C Slicing-by-8 bit parity");

    let crc_iters = 8usize;
    let t0 = Instant::now();
    let mut acc_crc_1b = 0u32;
    for _ in 0..crc_iters {
        acc_crc_1b ^= crc32c_update_scalar_1b(0, black_box(&crc_buf));
    }
    let crc_1b_sec = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut acc_crc_s8 = 0u32;
    for _ in 0..crc_iters {
        acc_crc_s8 ^= crc32c(black_box(&crc_buf));
    }
    let crc_s8_sec = t1.elapsed().as_secs_f64();
    assert_eq!(acc_crc_1b, acc_crc_s8);

    let total_crc_gib = ((crc_len * crc_iters) as f64) / (1024.0 * 1024.0 * 1024.0);
    let crc_1b_gibs = total_crc_gib / crc_1b_sec;
    let crc_s8_gibs = total_crc_gib / crc_s8_sec;
    let crc_speedup = crc_1b_sec / crc_s8_sec;

    // =========================================================================
    // 2. Top-P Sampler on 248,320 Qwen3.6/Qwen4 vocab: full-sort vs TopPSamplerScratch
    // =========================================================================
    let vocab = QWEN4_VOCAB_SIZE as usize;
    let mut rng = SplitMix64::new(0x2026_1230_99AA_BBCC);
    let mut logits = vec![-28.0f32; vocab];
    for (i, slot) in logits.iter_mut().enumerate() {
        *slot = if i < 64 {
            13.5 - ((i as f32 + 1.0).ln() * 2.35) + rng.next_signed_f32(0.12)
        } else if i < 2048 {
            1.5 - ((i as f32).ln() * 1.4) + rng.next_signed_f32(0.5)
        } else {
            -22.0 + rng.next_signed_f32(4.0)
        };
    }

    let top_p_iters = 64usize;
    let mut scratch = TopPSamplerScratch::with_vocab_capacity(vocab);
    // Warmup & exact token-by-token parity verification across all 64 steps
    {
        let mut s_ref = 0xCAFE_F00D_1234_5678u64;
        let mut s_fast = s_ref;
        for step in 0..top_p_iters {
            let tok_ref = sample_token_top_p_full_sort_reference_f32(
                black_box(&logits),
                0.7,
                0.9,
                &mut s_ref,
            );
            let tok_fast =
                scratch.sample_top_p_f32(black_box(&logits), 0.7, 0.9, &mut s_fast);
            assert_eq!(tok_ref, tok_fast, "248K vocab TopP parity mismatch at step {step}");
        }
    }

    let mut s_ref_bench = 0x1122_3344_5566_7788u64;
    let t_top_before = Instant::now();
    let mut sum_ref = 0u64;
    for _ in 0..top_p_iters {
        sum_ref += u64::from(sample_token_top_p_full_sort_reference_f32(
            black_box(&logits),
            0.7,
            0.9,
            &mut s_ref_bench,
        ));
    }
    let top_before_us = t_top_before.elapsed().as_secs_f64() * 1.0e6 / (top_p_iters as f64);

    let mut s_fast_bench = 0x1122_3344_5566_7788u64;
    let t_top_after = Instant::now();
    let mut sum_fast = 0u64;
    for _ in 0..top_p_iters {
        sum_fast += u64::from(scratch.sample_top_p_f32(
            black_box(&logits),
            0.7,
            0.9,
            &mut s_fast_bench,
        ));
    }
    let top_after_us = t_top_after.elapsed().as_secs_f64() * 1.0e6 / (top_p_iters as f64);
    assert_eq!(sum_ref, sum_fast);
    let top_speedup = top_before_us / top_after_us;

    // =========================================================================
    // 3. FP8 E4M3 Dequantization: per-byte NaN branching vs SWAR branchless
    // =========================================================================
    let rows = 2048usize;
    let cols = 2048usize; // 4 MiB FP8 tensor -> 16 MiB FP32 output
    let mut fp8_raw = vec![0u8; rows * cols];
    for (i, slot) in fp8_raw.iter_mut().enumerate() {
        let cand = ((i * 73 + 19) & 0xFF) as u8;
        *slot = if (cand & 0x7F) == 0x7F { 0x38 } else { cand };
    }
    let scale_1 = [0.03125f32];
    let mut out_branch = vec![0.0f32; rows * cols];
    let mut out_swar = vec![0.0f32; rows * cols];

    dequantize_fp8_e4m3_scalar_branching_reference(
        &fp8_raw,
        0.03125,
        &mut out_branch,
    )
    .expect("branching fp8 ref");
    dequantize_fp8_e4m3_subrange_with_f32_scales(
        &fp8_raw,
        0,
        Fp8ScaleLayout::PerTensorScalar,
        &scale_1,
        &mut out_swar,
    )
    .expect("swar fp8");
    for i in 0..out_branch.len() {
        assert_eq!(
            out_branch[i].to_bits(),
            out_swar[i].to_bits(),
            "0-ULP FP8 parity at {i}"
        );
    }

    let fp8_iters = 16usize;
    let t_fp8_b = Instant::now();
    for _ in 0..fp8_iters {
        dequantize_fp8_e4m3_scalar_branching_reference(
            black_box(&fp8_raw),
            black_box(0.03125),
            black_box(&mut out_branch),
        )
        .unwrap();
    }
    let fp8_before_ms = t_fp8_b.elapsed().as_secs_f64() * 1000.0 / (fp8_iters as f64);

    let t_fp8_a = Instant::now();
    for _ in 0..fp8_iters {
        dequantize_fp8_e4m3_subrange_with_f32_scales(
            black_box(&fp8_raw),
            0,
            Fp8ScaleLayout::PerTensorScalar,
            black_box(&scale_1),
            black_box(&mut out_swar),
        )
        .unwrap();
    }
    let fp8_after_ms = t_fp8_a.elapsed().as_secs_f64() * 1000.0 / (fp8_iters as f64);
    let fp8_speedup = fp8_before_ms / fp8_after_ms;

    // =========================================================================
    // 4. Pure-Rust Multimodal Codecs: PNG & Baseline JPEG (256x256 & 512x512)
    // =========================================================================
    let (img_w, img_h) = (512usize, 512usize);
    let mut rgb_orig = vec![0u8; img_w * img_h * 3];
    for y in 0..img_h {
        for x in 0..img_w {
            let off = (y * img_w + x) * 3;
            rgb_orig[off] = ((x * 255) / img_w) as u8;
            rgb_orig[off + 1] = ((y * 255) / img_h) as u8;
            rgb_orig[off + 2] = (((x ^ y) * 3) & 0xFF) as u8;
        }
    }
    let png_bytes = encode_png_rgb8(img_w, img_h, &rgb_orig);
    let jpeg_bytes = encode_baseline_jpeg_rgb24(img_w, img_h, &rgb_orig, 92).expect("encode 512 JPEG");

    let codec_iters = 8usize;
    let t_png = Instant::now();
    let mut png_dec = Vec::new();
    for _ in 0..codec_iters {
        let (dw, dh, d) = decode_png_to_rgb24(black_box(&png_bytes)).expect("decode 512 PNG");
        assert_eq!((dw, dh), (img_w, img_h));
        png_dec = d;
    }
    let png_decode_ms = t_png.elapsed().as_secs_f64() * 1000.0 / (codec_iters as f64);
    assert_eq!(png_dec, rgb_orig, "PNG decode must be 100% lossless (MAE=0)");

    let t_jpg = Instant::now();
    let mut jpg_dec = Vec::new();
    for _ in 0..codec_iters {
        let (dw, dh, d) = decode_jpeg_to_rgb24(black_box(&jpeg_bytes)).expect("decode 512 JPEG");
        assert_eq!((dw, dh), (img_w, img_h));
        jpg_dec = d;
    }
    let jpeg_decode_ms = t_jpg.elapsed().as_secs_f64() * 1000.0 / (codec_iters as f64);
    assert_eq!(decode_image_bytes(&jpeg_bytes).unwrap().0, img_w);

    let (mut abs_sum, mut sq_sum) = (0.0f64, 0.0f64);
    for (&a, &b) in rgb_orig.iter().zip(jpg_dec.iter()) {
        let d = f64::from(a) - f64::from(b);
        abs_sum += d.abs();
        sq_sum += d * d;
    }
    let n_samples = rgb_orig.len() as f64;
    let jpeg_mae = abs_sum / n_samples;
    let jpeg_mse = (sq_sum / n_samples).max(1e-12);
    let jpeg_psnr_db = 10.0 * ((255.0 * 255.0) / jpeg_mse).log10();

    println!(
        "\n=== WAVE 2A MICROBENCHMARK RESULTS ===\n\
         [CRC32C 16 MiB] before(1B/iter): {:.3} GiB/s ({:.2} ms/16MiB) -> after(Slicing-by-8): {:.3} GiB/s ({:.2} ms/16MiB) | speedup = {:.2}x\n\
         [TopP 248,320 vocab T=0.7 p=0.9] before(full alloc+sort): {:.1} us/tok -> after(TopPSamplerScratch 0-alloc): {:.1} us/tok | speedup = {:.2}x\n\
         [FP8 E4M3 4M elems -> 16 MiB FP32] before(per-byte branch): {:.3} ms -> after(SWAR branchless): {:.3} ms | speedup = {:.2}x\n\
         [PNG 512x512 RGB24 ({} B)] decode = {:.3} ms | MAE = 0.000 (lossless)\n\
         [JPEG 512x512 RGB24 Q92 ({} B)] decode = {:.3} ms | MAE = {:.3} | PSNR = {:.2} dB\n",
        crc_1b_gibs,
        (crc_1b_sec * 1000.0) / (crc_iters as f64),
        crc_s8_gibs,
        (crc_s8_sec * 1000.0) / (crc_iters as f64),
        crc_speedup,
        top_before_us,
        top_after_us,
        top_speedup,
        fp8_before_ms,
        fp8_after_ms,
        fp8_speedup,
        png_bytes.len(),
        png_decode_ms,
        jpeg_bytes.len(),
        jpeg_decode_ms,
        jpeg_mae,
        jpeg_psnr_db
    );

    assert!(crc_speedup > 2.5, "expected significant CRC32C speedup, got {crc_speedup:.2}x");
    assert!(top_speedup > 20.0, "expected >20x TopP speedup, got {top_speedup:.2}x");
    assert!(jpeg_mae < 3.0 && jpeg_psnr_db > 36.0);
}
