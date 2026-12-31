// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Symmetric per-row `INT8` quantizer and 509-bin histogram-accelerated `1.65-bit` 64-entry
//! VQ-LUT Lloyd-Max fitter (`0` unsafe, `0` OS I/O, `0` external crates).

use crate::math::{vq165_pack_row_into, vq165_packed_row_bytes, VQ165_BLOCK_WEIGHTS};

const VQ165_HIST_BINS: usize = 509;

/// Symmetric per-row `INT8` quantization (`scale = max(|x|) / 127.0`, fallback `1.0 / 127.0`).
pub fn quantize_row_symmetric_i8(src: &[f32], dst_i8: &mut [i8]) -> f32 {
    assert!(
        dst_i8.len() >= src.len(),
        "quantize_row_symmetric_i8: dst_i8 too small ({} < {})",
        dst_i8.len(),
        src.len()
    );
    let mut max_abs = 0.0f32;
    for &v in src {
        if v.is_finite() {
            max_abs = max_abs.max(v.abs());
        }
    }
    if max_abs <= 1e-12 {
        dst_i8[..src.len()].fill(0);
        return 1.0 / 127.0;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for (dst, &v) in dst_i8.iter_mut().zip(src.iter()) {
        *dst = if v.is_finite() {
            (v * inv_scale).round().clamp(-127.0, 127.0) as i8
        } else {
            0
        };
    }
    scale
}

/// Symmetric per-row `INT8` matrix quantization returning `(quantized_i8, row_scales)`.
#[must_use]
pub fn quantize_matrix_symmetric_i8(src: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    assert!(
        src.len() >= rows.saturating_mul(cols),
        "quantize_matrix_symmetric_i8: src too small"
    );
    let mut q = vec![0i8; rows * cols];
    let mut scales = vec![0.0f32; rows];
    for r in 0..rows {
        let base = r * cols;
        scales[r] = quantize_row_symmetric_i8(&src[base..base + cols], &mut q[base..base + cols]);
    }
    (q, scales)
}

#[inline]
fn nearest_sorted_f32(centroids: &[f32; 64], v: f32) -> usize {
    let idx = centroids.partition_point(|&c| c < v);
    if idx == 0 {
        0
    } else if idx >= 64 {
        63
    } else if (v - centroids[idx - 1]).abs() <= (centroids[idx] - v).abs() {
        idx - 1
    } else {
        idx
    }
}

#[inline]
fn nearest_sorted_i8(centroids: &[i8; 64], v: f32) -> usize {
    let idx = centroids.partition_point(|&c| f32::from(c) < v);
    if idx == 0 {
        0
    } else if idx >= 64 {
        63
    } else if (v - f32::from(centroids[idx - 1])).abs() <= (f32::from(centroids[idx]) - v).abs() {
        idx - 1
    } else {
        idx
    }
}

#[inline]
fn half_int_hist_bin(nv: f32) -> usize {
    ((nv + 127.0) * 2.0).round().clamp(0.0, 508.0) as usize
}

/// Fit a 64-entry `i8` VQ-1.65b codebook (always containing `0`) via `iters.clamp(1, 6)`
/// 509-bin half-integer histogram 1D Lloyd-Max passes and pack every row in `O(1)` per weight
/// via a `509`-entry LUT into canonical `192 B` (`256`-weight) blocks (zero `norm_weights` alloc).
///
/// Requires `cols > 0 && cols % 256 == 0`.
#[must_use]
pub fn fit_vq165_matrix_64(
    src: &[f32],
    rows: usize,
    cols: usize,
    iters: usize,
) -> ([i8; 64], Vec<f32>, Vec<u8>) {
    assert!(
        cols > 0 && cols % VQ165_BLOCK_WEIGHTS == 0,
        "fit_vq165_matrix_64: cols ({cols}) must be a positive multiple of {VQ165_BLOCK_WEIGHTS}"
    );
    assert!(
        src.len() >= rows.saturating_mul(cols),
        "fit_vq165_matrix_64: src too small"
    );

    let mut centroids_f32 = [0.0f32; 64];
    for (i, slot) in centroids_f32.iter_mut().enumerate() {
        *slot = -127.0 + (254.0 * (i as f32)) / 63.0;
    }
    centroids_f32[32] = 0.0;
    centroids_f32.sort_by(f32::total_cmp);

    if rows == 0 {
        let mut cb = [0i8; 64];
        for (dst, &c) in cb.iter_mut().zip(centroids_f32.iter()) {
            *dst = c.round().clamp(-127.0, 127.0) as i8;
        }
        return (cb, Vec::new(), Vec::new());
    }

    let mut row_scales = vec![0.0f32; rows];
    let mut hist_counts = [0u64; VQ165_HIST_BINS];
    let mut hist_sums = [0.0f64; VQ165_HIST_BINS];

    for r in 0..rows {
        let base = r * cols;
        let row = &src[base..base + cols];
        let mut max_abs = 0.0f32;
        for &v in row {
            if v.is_finite() {
                max_abs = max_abs.max(v.abs());
            }
        }
        if max_abs <= 1e-12 {
            row_scales[r] = 1.0 / 127.0;
            hist_counts[254] += cols as u64;
        } else {
            row_scales[r] = max_abs / 127.0;
            let inv_scale = 127.0 / max_abs;
            for &v in row {
                let nv = if v.is_finite() {
                    (v * inv_scale).clamp(-127.0, 127.0)
                } else {
                    0.0
                };
                let bin = half_int_hist_bin(nv);
                hist_counts[bin] += 1;
                hist_sums[bin] += f64::from(nv);
            }
        }
    }

    let passes = iters.clamp(1, 6);
    for _ in 0..passes {
        let mut sums = [0.0f64; 64];
        let mut counts = [0u64; 64];
        for bin in 0..VQ165_HIST_BINS {
            let cnt = hist_counts[bin];
            if cnt == 0 {
                continue;
            }
            let bin_val = -127.0 + 0.5 * (bin as f32);
            let k = nearest_sorted_f32(&centroids_f32, bin_val);
            sums[k] += hist_sums[bin];
            counts[k] += cnt;
        }
        for k in 0..64 {
            if counts[k] > 0 {
                centroids_f32[k] = ((sums[k] / (counts[k] as f64)) as f32).clamp(-127.0, 127.0);
            }
        }
        let mut zero_slot = 0usize;
        let mut zero_dist = f32::INFINITY;
        for (k, &c) in centroids_f32.iter().enumerate() {
            let d = c.abs();
            if d < zero_dist {
                zero_dist = d;
                zero_slot = k;
            }
        }
        centroids_f32[zero_slot] = 0.0;
        centroids_f32.sort_by(f32::total_cmp);
    }

    let mut codebook = [0i8; 64];
    for (dst, &c) in codebook.iter_mut().zip(centroids_f32.iter()) {
        *dst = c.round().clamp(-127.0, 127.0) as i8;
    }
    if !codebook.contains(&0) {
        let mut best_k = 0usize;
        let mut best_abs = i16::MAX;
        for (k, &c) in codebook.iter().enumerate() {
            let a = i16::from(c).abs();
            if a < best_abs {
                best_abs = a;
                best_k = k;
            }
        }
        codebook[best_k] = 0;
    }
    codebook.sort_unstable();

    let mut bin_to_code = [0u8; VQ165_HIST_BINS];
    for (bin, slot) in bin_to_code.iter_mut().enumerate() {
        let bin_val = -127.0 + 0.5 * (bin as f32);
        *slot = nearest_sorted_i8(&codebook, bin_val) as u8;
    }

    let row_bytes = vq165_packed_row_bytes(cols);
    let mut packed = vec![0u8; rows * row_bytes];
    let mut row_indices = vec![0u8; cols];
    for r in 0..rows {
        let w_base = r * cols;
        let inv_scale = 1.0 / row_scales[r];
        let row = &src[w_base..w_base + cols];
        for (dst, &v) in row_indices.iter_mut().zip(row.iter()) {
            let nv = if v.is_finite() {
                (v * inv_scale).clamp(-127.0, 127.0)
            } else {
                0.0
            };
            *dst = bin_to_code[half_int_hist_bin(nv)];
        }
        let p_base = r * row_bytes;
        vq165_pack_row_into(&row_indices, cols, &mut packed[p_base..p_base + row_bytes]);
    }

    (codebook, row_scales, packed)
}
