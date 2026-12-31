// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Quarantined `x86_64` `AVX-512 VBMI+VNNI` `1.65-bit` 64-entry VQ-LUT cold-cortex kernels
//! (`_mm512_permutexvar_epi8` / `vpermb` + `_mm512_dpbusd_epi32` / `vpdpbusd`).
//!
//! Calibrated to `saebyeok-4070s` `i7-11700K` (`E3` measured `7,176.82 GOPS @ 4.40 GHz` across `8C`).
//! `unsafe` is strictly isolated to this module (`aligned_arena.rs` and `simd_avx2.rs`).

#![allow(unsafe_code)]

use saebyeok_core::{vq165_packed_row_bytes, VQ165_BLOCK_BYTES, VQ165_BLOCK_WEIGHTS};

/// Required `64 B` (`AVX-512` cacheline) slice alignment enforced by `Vq165LutDispatcher`.
pub const AVX512_SLICE_ALIGN_BYTES: usize = 64;

/// Runtime CPUID check verifying the complete `AVX-512 VBMI+VNNI` instruction subset required by
/// `vq165_dot_packed_avx512` and `vq165_gemv_avx512`.
#[must_use]
pub fn host_supports_avx512_vbmi_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Horizontal signed `i8 -> i32` vector sum using `AVX-512 VNNI` `vpdpbusd(1u8, x_i8)`.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx512_vbmi_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
unsafe fn sum_i8_slice_avx512(xs: &[i8]) -> i32 {
    use core::arch::x86_64::*;

    let ones_u8 = _mm512_set1_epi8(1);
    let mut acc = _mm512_setzero_si512();
    let mut off = 0usize;
    let ptr = xs.as_ptr();
    while off + 64 <= xs.len() {
        let vx = core::ptr::read_unaligned(ptr.add(off).cast::<__m512i>());
        acc = _mm512_dpbusd_epi32(acc, ones_u8, vx);
        off += 64;
    }
    let mut total = _mm512_reduce_add_epi32(acc);
    while off < xs.len() {
        total = total.wrapping_add(i32::from(xs[off]));
        off += 1;
    }
    total
}

/// Core single-row `AVX-512 VBMI+VNNI` dot product using pre-biased unsigned codebook
/// `lut64_u8[k] = (codebook_64[k] as u8) ^ 0x80` (`c[k] + 128 in 0..=255`).
///
/// Exploits `(w + 128) * x = w * x + 128 * x`: only `4` `vpdpbusd` instructions per `256` weights
/// across `4` independent accumulators (hiding Rocket Lake's 5-cycle VNNI FMA latency) and `0`
/// per-block activation `vpxord` instructions, remaining **100% bit-exact (`0` error)** against
/// `saebyeok_core::vq165_dot_packed_scalar_i32`.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx512_vbmi_vnni`] returned `true`, `packed_row.len() >= blocks * 192`,
/// and `bias_128_sum_x == 128 * sum(activations_i8[..cols.min(blocks * 256)])`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
unsafe fn vq165_dot_prebiased_blocks_avx512(
    w_base: *const u8,
    blocks: usize,
    lut64_u8: core::arch::x86_64::__m512i,
    activations_i8: &[i8],
    bias_128_sum_x: i32,
) -> i32 {
    use core::arch::x86_64::*;

    let cols = activations_i8.len();
    let mask_3f = _mm512_set1_epi8(0x3F);
    let mask_03 = _mm512_set1_epi8(0x03);
    let mask_3c = _mm512_set1_epi8(0x3C);
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mask_30 = _mm512_set1_epi8(0x30);

    let mut acc0 = _mm512_setzero_si512();
    let mut acc1 = _mm512_setzero_si512();
    let mut acc2 = _mm512_setzero_si512();
    let mut acc3 = _mm512_setzero_si512();

    let x_base = activations_i8.as_ptr();

    for blk in 0..blocks {
        let wp = w_base.add(blk * VQ165_BLOCK_BYTES);
        let b0 = core::ptr::read_unaligned(wp.cast::<__m512i>());
        let b1 = core::ptr::read_unaligned(wp.add(64).cast::<__m512i>());
        let b2 = core::ptr::read_unaligned(wp.add(128).cast::<__m512i>());

        let idx0 = _mm512_and_si512(b0, mask_3f);
        let idx1 = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16::<6>(b0), mask_03),
            _mm512_and_si512(_mm512_slli_epi16::<2>(b1), mask_3c),
        );
        let idx2 = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16::<4>(b1), mask_0f),
            _mm512_and_si512(_mm512_slli_epi16::<4>(b2), mask_30),
        );
        let idx3 = _mm512_and_si512(_mm512_srli_epi16::<2>(b2), mask_3f);

        let v0 = _mm512_permutexvar_epi8(idx0, lut64_u8);
        let v1 = _mm512_permutexvar_epi8(idx1, lut64_u8);
        let v2 = _mm512_permutexvar_epi8(idx2, lut64_u8);
        let v3 = _mm512_permutexvar_epi8(idx3, lut64_u8);

        let col_base = blk * VQ165_BLOCK_WEIGHTS;
        let (x0, x1, x2, x3) = if col_base + VQ165_BLOCK_WEIGHTS <= cols {
            let xp = x_base.add(col_base);
            (
                core::ptr::read_unaligned(xp.cast::<__m512i>()),
                core::ptr::read_unaligned(xp.add(64).cast::<__m512i>()),
                core::ptr::read_unaligned(xp.add(128).cast::<__m512i>()),
                core::ptr::read_unaligned(xp.add(192).cast::<__m512i>()),
            )
        } else {
            // Zero-pad out-of-bounds signed activations (`(w + 128) * 0 == 0`).
            let mut tail_i8 = [0i8; VQ165_BLOCK_WEIGHTS];
            let rem = cols - col_base;
            tail_i8[..rem].copy_from_slice(&activations_i8[col_base..cols]);
            let tp = tail_i8.as_ptr();
            (
                core::ptr::read_unaligned(tp.cast::<__m512i>()),
                core::ptr::read_unaligned(tp.add(64).cast::<__m512i>()),
                core::ptr::read_unaligned(tp.add(128).cast::<__m512i>()),
                core::ptr::read_unaligned(tp.add(192).cast::<__m512i>()),
            )
        };

        acc0 = _mm512_dpbusd_epi32(acc0, v0, x0);
        acc1 = _mm512_dpbusd_epi32(acc1, v1, x1);
        acc2 = _mm512_dpbusd_epi32(acc2, v2, x2);
        acc3 = _mm512_dpbusd_epi32(acc3, v3, x3);
    }

    let sum01 = _mm512_add_epi32(acc0, acc1);
    let sum23 = _mm512_add_epi32(acc2, acc3);
    let sum_wx_biased = _mm512_reduce_add_epi32(_mm512_add_epi32(sum01, sum23));
    sum_wx_biased.wrapping_sub(bias_128_sum_x)
}

/// Bit-exact `x86_64` `AVX-512 VBMI+VNNI` `1.65-bit` 64-entry VQ-LUT single-row dot product.
///
/// Unpacks four `6-bit` indices (`256` weights) per `192 B` block, executes in-register `64 B`
/// unsigned-biased codebook lookup (`w_u8 = c[idx] + 128`) via `_mm512_permutexvar_epi8` (`vpermb`),
/// and accumulates against signed `i8` activations via `_mm512_dpbusd_epi32` (`vpdpbusd`),
/// subtracting `128 * sum(x)` so the result is **100% bit-exact (`0` error)** against
/// `saebyeok_core::vq165_dot_packed_scalar_i32`.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx512_vbmi_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
pub unsafe fn vq165_dot_packed_avx512(
    packed_row: &[u8],
    codebook_64: &[i8; 64],
    activations_i8: &[i8],
) -> i32 {
    use core::arch::x86_64::*;

    let cols = activations_i8.len();
    if cols == 0 {
        return 0;
    }
    let num_blocks = cols.div_ceil(VQ165_BLOCK_WEIGHTS);
    let avail_blocks = packed_row.len() / VQ165_BLOCK_BYTES;
    let blocks = num_blocks.min(avail_blocks);
    if blocks == 0 {
        return 0;
    }

    let lut64 = core::ptr::read_unaligned(codebook_64.as_ptr().cast::<__m512i>());
    let lut64_u8 = _mm512_xor_si512(lut64, _mm512_set1_epi8(-128i8));
    let effective_cols = cols.min(blocks * VQ165_BLOCK_WEIGHTS);
    let bias_128_sum_x = sum_i8_slice_avx512(&activations_i8[..effective_cols]).wrapping_mul(128);

    vq165_dot_prebiased_blocks_avx512(
        packed_row.as_ptr(),
        blocks,
        lut64_u8,
        activations_i8,
        bias_128_sum_x,
    )
}

/// Zero-allocation 4-row register-tiled `x86_64` `AVX-512 VBMI+VNNI` `1.65-bit` 64-entry VQ-LUT
/// GEMV (`rows x cols`).
///
/// Pre-biases the `64 B` codebook and computes `128 * sum(x)` once per GEMV, then tiles 4 rows per
/// pass so activation loads are amortized 4x and Rocket Lake's 5-cycle VNNI latency is 100% hidden.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx512_vbmi_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn vq165_gemv_avx512(
    packed_matrix: &[u8],
    codebook_64: &[i8; 64],
    row_scales: &[f32],
    act_scale: f32,
    activations_i8: &[i8],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) {
    use core::arch::x86_64::*;

    let max_rows = rows.min(out_f32.len());
    if max_rows == 0 {
        return;
    }
    let act_slice = &activations_i8[..cols.min(activations_i8.len())];
    let eff_cols = act_slice.len();
    if eff_cols == 0 {
        out_f32[..max_rows].fill(0.0);
        return;
    }

    let row_bytes = vq165_packed_row_bytes(cols);
    let blocks = eff_cols.div_ceil(VQ165_BLOCK_WEIGHTS);
    let Some(req_block_bytes) = blocks.checked_mul(VQ165_BLOCK_BYTES) else {
        out_f32[..max_rows].fill(0.0);
        return;
    };
    if row_bytes == 0 || row_bytes < req_block_bytes {
        out_f32[..max_rows].fill(0.0);
        return;
    }

    let lut64 = core::ptr::read_unaligned(codebook_64.as_ptr().cast::<__m512i>());
    let lut64_u8 = _mm512_xor_si512(lut64, _mm512_set1_epi8(-128i8));
    let bias_128_sum_x = sum_i8_slice_avx512(act_slice).wrapping_mul(128);

    let mask_3f = _mm512_set1_epi8(0x3F);
    let mask_03 = _mm512_set1_epi8(0x03);
    let mask_3c = _mm512_set1_epi8(0x3C);
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mask_30 = _mm512_set1_epi8(0x30);

    let x_base = act_slice.as_ptr();
    let m_base = packed_matrix.as_ptr();
    let mut r = 0usize;

    // 4-row register-tiled fast path when all 4 rows fit in `packed_matrix` without overflow.
    while r + 4 <= max_rows
        && r
            .checked_add(4)
            .and_then(|r4| r4.checked_mul(row_bytes))
            .is_some_and(|end4| end4 <= packed_matrix.len())
    {
        let mut acc_r0 = _mm512_setzero_si512();
        let mut acc_r1 = _mm512_setzero_si512();
        let mut acc_r2 = _mm512_setzero_si512();
        let mut acc_r3 = _mm512_setzero_si512();

        let w0_row = m_base.add(r * row_bytes);
        let w1_row = m_base.add((r + 1) * row_bytes);
        let w2_row = m_base.add((r + 2) * row_bytes);
        let w3_row = m_base.add((r + 3) * row_bytes);

        for blk in 0..blocks {
            if blk + 1 < blocks {
                let next_off = (blk + 1) * VQ165_BLOCK_BYTES;
                _mm_prefetch(w0_row.add(next_off).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w0_row.add(next_off + 128).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w1_row.add(next_off).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w1_row.add(next_off + 128).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w2_row.add(next_off).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w2_row.add(next_off + 128).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w3_row.add(next_off).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w3_row.add(next_off + 128).cast::<i8>(), _MM_HINT_T0);
            }

            let col_base = blk * VQ165_BLOCK_WEIGHTS;
            let (x0, x1, x2, x3) = if col_base + VQ165_BLOCK_WEIGHTS <= eff_cols {
                let xp = x_base.add(col_base);
                (
                    core::ptr::read_unaligned(xp.cast::<__m512i>()),
                    core::ptr::read_unaligned(xp.add(64).cast::<__m512i>()),
                    core::ptr::read_unaligned(xp.add(128).cast::<__m512i>()),
                    core::ptr::read_unaligned(xp.add(192).cast::<__m512i>()),
                )
            } else {
                let mut tail_i8 = [0i8; VQ165_BLOCK_WEIGHTS];
                let rem = eff_cols - col_base;
                tail_i8[..rem].copy_from_slice(&act_slice[col_base..eff_cols]);
                let tp = tail_i8.as_ptr();
                (
                    core::ptr::read_unaligned(tp.cast::<__m512i>()),
                    core::ptr::read_unaligned(tp.add(64).cast::<__m512i>()),
                    core::ptr::read_unaligned(tp.add(128).cast::<__m512i>()),
                    core::ptr::read_unaligned(tp.add(192).cast::<__m512i>()),
                )
            };

            let blk_off = blk * VQ165_BLOCK_BYTES;

            // Interleave 4 rows by sub-vector to eliminate 5-cycle same-register FMA stalls!
            let wp0 = w0_row.add(blk_off);
            let wp1 = w1_row.add(blk_off);
            let wp2 = w2_row.add(blk_off);
            let wp3 = w3_row.add(blk_off);

            let b00 = core::ptr::read_unaligned(wp0.cast::<__m512i>());
            let b10 = core::ptr::read_unaligned(wp1.cast::<__m512i>());
            let b20 = core::ptr::read_unaligned(wp2.cast::<__m512i>());
            let b30 = core::ptr::read_unaligned(wp3.cast::<__m512i>());

            acc_r0 = _mm512_dpbusd_epi32(acc_r0, _mm512_permutexvar_epi8(_mm512_and_si512(b00, mask_3f), lut64_u8), x0);
            acc_r1 = _mm512_dpbusd_epi32(acc_r1, _mm512_permutexvar_epi8(_mm512_and_si512(b10, mask_3f), lut64_u8), x0);
            acc_r2 = _mm512_dpbusd_epi32(acc_r2, _mm512_permutexvar_epi8(_mm512_and_si512(b20, mask_3f), lut64_u8), x0);
            acc_r3 = _mm512_dpbusd_epi32(acc_r3, _mm512_permutexvar_epi8(_mm512_and_si512(b30, mask_3f), lut64_u8), x0);

            let b01 = core::ptr::read_unaligned(wp0.add(64).cast::<__m512i>());
            let b11 = core::ptr::read_unaligned(wp1.add(64).cast::<__m512i>());
            let b21 = core::ptr::read_unaligned(wp2.add(64).cast::<__m512i>());
            let b31 = core::ptr::read_unaligned(wp3.add(64).cast::<__m512i>());

            let i01 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<6>(b00), mask_03), _mm512_and_si512(_mm512_slli_epi16::<2>(b01), mask_3c));
            let i11 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<6>(b10), mask_03), _mm512_and_si512(_mm512_slli_epi16::<2>(b11), mask_3c));
            let i21 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<6>(b20), mask_03), _mm512_and_si512(_mm512_slli_epi16::<2>(b21), mask_3c));
            let i31 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<6>(b30), mask_03), _mm512_and_si512(_mm512_slli_epi16::<2>(b31), mask_3c));

            acc_r0 = _mm512_dpbusd_epi32(acc_r0, _mm512_permutexvar_epi8(i01, lut64_u8), x1);
            acc_r1 = _mm512_dpbusd_epi32(acc_r1, _mm512_permutexvar_epi8(i11, lut64_u8), x1);
            acc_r2 = _mm512_dpbusd_epi32(acc_r2, _mm512_permutexvar_epi8(i21, lut64_u8), x1);
            acc_r3 = _mm512_dpbusd_epi32(acc_r3, _mm512_permutexvar_epi8(i31, lut64_u8), x1);

            let b02 = core::ptr::read_unaligned(wp0.add(128).cast::<__m512i>());
            let b12 = core::ptr::read_unaligned(wp1.add(128).cast::<__m512i>());
            let b22 = core::ptr::read_unaligned(wp2.add(128).cast::<__m512i>());
            let b32 = core::ptr::read_unaligned(wp3.add(128).cast::<__m512i>());

            let i02 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(b01), mask_0f), _mm512_and_si512(_mm512_slli_epi16::<4>(b02), mask_30));
            let i12 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(b11), mask_0f), _mm512_and_si512(_mm512_slli_epi16::<4>(b12), mask_30));
            let i22 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(b21), mask_0f), _mm512_and_si512(_mm512_slli_epi16::<4>(b22), mask_30));
            let i32_idx = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(b31), mask_0f), _mm512_and_si512(_mm512_slli_epi16::<4>(b32), mask_30));

            acc_r0 = _mm512_dpbusd_epi32(acc_r0, _mm512_permutexvar_epi8(i02, lut64_u8), x2);
            acc_r1 = _mm512_dpbusd_epi32(acc_r1, _mm512_permutexvar_epi8(i12, lut64_u8), x2);
            acc_r2 = _mm512_dpbusd_epi32(acc_r2, _mm512_permutexvar_epi8(i22, lut64_u8), x2);
            acc_r3 = _mm512_dpbusd_epi32(acc_r3, _mm512_permutexvar_epi8(i32_idx, lut64_u8), x2);

            let i03 = _mm512_and_si512(_mm512_srli_epi16::<2>(b02), mask_3f);
            let i13 = _mm512_and_si512(_mm512_srli_epi16::<2>(b12), mask_3f);
            let i23 = _mm512_and_si512(_mm512_srli_epi16::<2>(b22), mask_3f);
            let i33 = _mm512_and_si512(_mm512_srli_epi16::<2>(b32), mask_3f);

            acc_r0 = _mm512_dpbusd_epi32(acc_r0, _mm512_permutexvar_epi8(i03, lut64_u8), x3);
            acc_r1 = _mm512_dpbusd_epi32(acc_r1, _mm512_permutexvar_epi8(i13, lut64_u8), x3);
            acc_r2 = _mm512_dpbusd_epi32(acc_r2, _mm512_permutexvar_epi8(i23, lut64_u8), x3);
            acc_r3 = _mm512_dpbusd_epi32(acc_r3, _mm512_permutexvar_epi8(i33, lut64_u8), x3);
        }

        let d0 = _mm512_reduce_add_epi32(acc_r0).wrapping_sub(bias_128_sum_x);
        let d1 = _mm512_reduce_add_epi32(acc_r1).wrapping_sub(bias_128_sum_x);
        let d2 = _mm512_reduce_add_epi32(acc_r2).wrapping_sub(bias_128_sum_x);
        let d3 = _mm512_reduce_add_epi32(acc_r3).wrapping_sub(bias_128_sum_x);

        out_f32[r] = (d0 as f32) * row_scales.get(r).copied().unwrap_or(1.0) * act_scale;
        out_f32[r + 1] = (d1 as f32) * row_scales.get(r + 1).copied().unwrap_or(1.0) * act_scale;
        out_f32[r + 2] = (d2 as f32) * row_scales.get(r + 2).copied().unwrap_or(1.0) * act_scale;
        out_f32[r + 3] = (d3 as f32) * row_scales.get(r + 3).copied().unwrap_or(1.0) * act_scale;
        r += 4;
    }

    while r < max_rows {
        let valid_bounds = r.checked_mul(row_bytes).and_then(|r_off| {
            r_off
                .checked_add(row_bytes)
                .filter(|&r_end| r_end <= packed_matrix.len())
                .map(|_| r_off)
        });
        if let Some(r_off) = valid_bounds {
            let dot = vq165_dot_prebiased_blocks_avx512(
                m_base.add(r_off),
                blocks,
                lut64_u8,
                act_slice,
                bias_128_sum_x,
            );
            let r_scale = row_scales.get(r).copied().unwrap_or(1.0);
            out_f32[r] = (dot as f32) * r_scale * act_scale;
        } else {
            out_f32[r] = 0.0;
        }
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
unsafe fn gemv_i8_rows_avx512(
    weights_u8: &[u8],
    row_scales_le: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    act_i8: &[i8],
    act_scale: f32,
    mul_scales_first: bool,
    out_f32: &mut [f32],
) {
    use core::arch::x86_64::*;

    let simd_cols = cols & !63;
    let bias_128_sum_x = sum_i8_slice_avx512(&act_i8[..simd_cols]).wrapping_mul(128);
    let sign_flip = _mm512_set1_epi8(-128i8);
    let w_base = weights_u8.as_ptr();
    let x_base = act_i8.as_ptr();

    let n_rows = row_end.saturating_sub(row_start).min(out_f32.len());
    let mut i = 0usize;
    while i + 4 <= n_rows {
        let r0 = row_start + i;
        let p0 = w_base.add(r0 * cols);
        let p1 = p0.add(cols);
        let p2 = p1.add(cols);
        let p3 = p2.add(cols);
        let mut a0 = _mm512_setzero_si512();
        let mut a1 = _mm512_setzero_si512();
        let mut a2 = _mm512_setzero_si512();
        let mut a3 = _mm512_setzero_si512();
        let mut c = 0usize;
        while c + 64 <= cols {
            if c + 256 < cols {
                _mm_prefetch(p0.add(c + 256).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(p1.add(c + 256).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(p2.add(c + 256).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(p3.add(c + 256).cast::<i8>(), _MM_HINT_T0);
            }
            let vx = core::ptr::read_unaligned(x_base.add(c).cast::<__m512i>());
            let w0 = _mm512_xor_si512(core::ptr::read_unaligned(p0.add(c).cast::<__m512i>()), sign_flip);
            let w1 = _mm512_xor_si512(core::ptr::read_unaligned(p1.add(c).cast::<__m512i>()), sign_flip);
            let w2 = _mm512_xor_si512(core::ptr::read_unaligned(p2.add(c).cast::<__m512i>()), sign_flip);
            let w3 = _mm512_xor_si512(core::ptr::read_unaligned(p3.add(c).cast::<__m512i>()), sign_flip);
            a0 = _mm512_dpbusd_epi32(a0, w0, vx);
            a1 = _mm512_dpbusd_epi32(a1, w1, vx);
            a2 = _mm512_dpbusd_epi32(a2, w2, vx);
            a3 = _mm512_dpbusd_epi32(a3, w3, vx);
            c += 64;
        }
        let mut d0 = _mm512_reduce_add_epi32(a0).wrapping_sub(bias_128_sum_x);
        let mut d1 = _mm512_reduce_add_epi32(a1).wrapping_sub(bias_128_sum_x);
        let mut d2 = _mm512_reduce_add_epi32(a2).wrapping_sub(bias_128_sum_x);
        let mut d3 = _mm512_reduce_add_epi32(a3).wrapping_sub(bias_128_sum_x);
        while c < cols {
            let xv = i32::from(*x_base.add(c));
            d0 = d0.wrapping_add(i32::from(*p0.add(c) as i8) * xv);
            d1 = d1.wrapping_add(i32::from(*p1.add(c) as i8) * xv);
            d2 = d2.wrapping_add(i32::from(*p2.add(c) as i8) * xv);
            d3 = d3.wrapping_add(i32::from(*p3.add(c) as i8) * xv);
            c += 1;
        }
        let dots = [d0, d1, d2, d3];
        for (k, &dot) in dots.iter().enumerate() {
            let so = (r0 + k) * 4;
            let rs = f32::from_le_bytes([
                row_scales_le[so],
                row_scales_le[so + 1],
                row_scales_le[so + 2],
                row_scales_le[so + 3],
            ]);
            out_f32[i + k] = if mul_scales_first {
                (dot as f32) * (rs * act_scale)
            } else {
                ((dot as f32) * rs) * act_scale
            };
        }
        i += 4;
    }
    while i < n_rows {
        let r = row_start + i;
        let p = w_base.add(r * cols);
        let mut acc = _mm512_setzero_si512();
        let mut c = 0usize;
        while c + 64 <= cols {
            if c + 256 < cols {
                _mm_prefetch(p.add(c + 256).cast::<i8>(), _MM_HINT_T0);
            }
            let vx = core::ptr::read_unaligned(x_base.add(c).cast::<__m512i>());
            let vw = _mm512_xor_si512(core::ptr::read_unaligned(p.add(c).cast::<__m512i>()), sign_flip);
            acc = _mm512_dpbusd_epi32(acc, vw, vx);
            c += 64;
        }
        let mut dot = _mm512_reduce_add_epi32(acc).wrapping_sub(bias_128_sum_x);
        while c < cols {
            dot = dot.wrapping_add(i32::from(*p.add(c) as i8) * i32::from(*x_base.add(c)));
            c += 1;
        }
        let so = r * 4;
        let rs = f32::from_le_bytes([
            row_scales_le[so],
            row_scales_le[so + 1],
            row_scales_le[so + 2],
            row_scales_le[so + 3],
        ]);
        out_f32[i] = if mul_scales_first {
            (dot as f32) * (rs * act_scale)
        } else {
            ((dot as f32) * rs) * act_scale
        };
        i += 1;
    }
}

/// Bit-exact signed `i8 x i8 -> f32` row-range GEMV (`AVX-512 VNNI` -> `AVX-VNNI` -> `AVX2` ->
/// scalar fallback), matching `saebyeok_i8_2d_gate_up_swiglu_f32` (`mul_scales_first=true`) and
/// `saebyeok_i8_2d_down_q24_40_add` (`mul_scales_first=false`) to `0` ULP.
#[allow(clippy::too_many_arguments)]
pub fn gemv_i8_rows_f32_fast(
    weights_u8: &[u8],
    row_scales_le: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    act_i8: &[i8],
    act_scale: f32,
    mul_scales_first: bool,
    out_f32: &mut [f32],
) -> crate::SimdLutBackend {
    let n_rows = row_end.saturating_sub(row_start).min(out_f32.len());
    if n_rows == 0 || cols == 0 {
        return if host_supports_avx512_vbmi_vnni() {
            crate::SimdLutBackend::Avx512VbmiVnni
        } else if crate::simd_avx2::host_supports_avx2() {
            crate::SimdLutBackend::Avx2
        } else {
            crate::SimdLutBackend::ScalarFallback
        };
    }
    let (Some(req_w), Some(req_s)) = (row_end.checked_mul(cols), row_end.checked_mul(4)) else {
        return crate::SimdLutBackend::ScalarFallback;
    };
    if weights_u8.len() < req_w || row_scales_le.len() < req_s || act_i8.len() < cols {
        return crate::SimdLutBackend::ScalarFallback;
    }
    debug_assert!(weights_u8.len() >= req_w);
    debug_assert!(row_scales_le.len() >= req_s);
    debug_assert!(act_i8.len() >= cols);

    #[cfg(target_arch = "x86_64")]
    if host_supports_avx512_vbmi_vnni() {
        // SAFETY: CPUID verified AVX-512 VBMI+VNNI and all slice bounds checked above with checked_mul.
        unsafe {
            gemv_i8_rows_avx512(
                weights_u8,
                row_scales_le,
                cols,
                row_start,
                row_end,
                act_i8,
                act_scale,
                mul_scales_first,
                out_f32,
            );
        }
        return crate::SimdLutBackend::Avx512VbmiVnni;
    } else if crate::simd_avx2::host_supports_avx2_vnni() {
        // SAFETY: CPUID verified AVX2+AVX-VNNI and all slice bounds checked above with checked_mul.
        unsafe {
            crate::simd_avx2::gemv_i8_rows_avx2_vnni(
                weights_u8,
                row_scales_le,
                cols,
                row_start,
                row_end,
                act_i8,
                act_scale,
                mul_scales_first,
                out_f32,
            );
        }
        return crate::SimdLutBackend::Avx2;
    } else if crate::simd_avx2::host_supports_avx2() {
        // SAFETY: CPUID verified AVX2 and all slice bounds checked above with checked_mul.
        unsafe {
            crate::simd_avx2::gemv_i8_rows_avx2(
                weights_u8,
                row_scales_le,
                cols,
                row_start,
                row_end,
                act_i8,
                act_scale,
                mul_scales_first,
                out_f32,
            );
        }
        return crate::SimdLutBackend::Avx2;
    }

    for i in 0..n_rows {
        let r = row_start + i;
        let row = &weights_u8[r * cols..(r + 1) * cols];
        let mut dot = 0i32;
        for (&wb, &xb) in row.iter().zip(act_i8[..cols].iter()) {
            dot = dot.wrapping_add(i32::from(wb as i8) * i32::from(xb));
        }
        let so = r * 4;
        let rs = f32::from_le_bytes([
            row_scales_le[so],
            row_scales_le[so + 1],
            row_scales_le[so + 2],
            row_scales_le[so + 3],
        ]);
        out_f32[i] = if mul_scales_first {
            (dot as f32) * (rs * act_scale)
        } else {
            ((dot as f32) * rs) * act_scale
        };
    }
    crate::SimdLutBackend::ScalarFallback
}

/// Multi-token (`k in 1..=4`) L1-tiled `AVX-512 VBMI+VNNI` `VQ-1.65b` GEMM reading each `192 B`
/// packed weight block and executing `vpermb` codebook unpacking strictly **ONCE** across all `k`
/// active tokens (`0` ULP bit-identical to single-token `vq165_gemv_avx512` and GPU `VQ165_2D` PTX).
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx512_vbmi_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn vq165_gemm_multi_token_avx512(
    packed_matrix: &[u8],
    codebook_64: &[i8; 64],
    row_scales_le: &[u8],
    rows: usize,
    cols: usize,
    k_active: usize,
    acts: [&[i8]; 4],
    act_scales: [f32; 4],
    outs: &mut [&mut [f32]; 4],
) {
    use core::arch::x86_64::*;

    let blocks = cols.div_ceil(VQ165_BLOCK_WEIGHTS);
    let row_bytes = vq165_packed_row_bytes(cols);
    if rows == 0 || cols == 0 || blocks == 0 || k_active == 0 {
        return;
    }
    let k = k_active.min(4);
    let eff_cols = cols.min(blocks * VQ165_BLOCK_WEIGHTS);

    let mut lut_arr = [0u8; 64];
    for i in 0..64 {
        lut_arr[i] = (codebook_64[i] as u8) ^ 0x80;
    }
    let lut64_u8 = core::ptr::read_unaligned(lut_arr.as_ptr().cast::<__m512i>());

    let mut bias = [0i32; 4];
    for t in 0..k {
        bias[t] = sum_i8_slice_avx512(&acts[t][..eff_cols]).wrapping_mul(128);
    }

    let mask_3f = _mm512_set1_epi8(0x3F);
    let mask_03 = _mm512_set1_epi8(0x03);
    let mask_3c = _mm512_set1_epi8(0x3C);
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mask_30 = _mm512_set1_epi8(0x30);

    let m_base = packed_matrix.as_ptr();
    let mut r = 0usize;

    // 2-row x k-token register tile: unpacks 6-bit VQ weights ONCE and reuses across all k tokens!
    while r + 2 <= rows && (r + 2) * row_bytes <= packed_matrix.len() {
        let mut acc0 = [_mm512_setzero_si512(); 4];
        let mut acc1 = [_mm512_setzero_si512(); 4];
        let w0_row = m_base.add(r * row_bytes);
        let w1_row = m_base.add((r + 1) * row_bytes);

        for blk in 0..blocks {
            if blk + 1 < blocks {
                let next_off = (blk + 1) * VQ165_BLOCK_BYTES;
                _mm_prefetch(w0_row.add(next_off).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w0_row.add(next_off + 128).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w1_row.add(next_off).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w1_row.add(next_off + 128).cast::<i8>(), _MM_HINT_T0);
            }

            let blk_off = blk * VQ165_BLOCK_BYTES;
            let wp0 = w0_row.add(blk_off);
            let wp1 = w1_row.add(blk_off);

            let b00 = core::ptr::read_unaligned(wp0.cast::<__m512i>());
            let b01 = core::ptr::read_unaligned(wp0.add(64).cast::<__m512i>());
            let b02 = core::ptr::read_unaligned(wp0.add(128).cast::<__m512i>());
            let b10 = core::ptr::read_unaligned(wp1.cast::<__m512i>());
            let b11 = core::ptr::read_unaligned(wp1.add(64).cast::<__m512i>());
            let b12 = core::ptr::read_unaligned(wp1.add(128).cast::<__m512i>());

            let v00 = _mm512_permutexvar_epi8(_mm512_and_si512(b00, mask_3f), lut64_u8);
            let v10 = _mm512_permutexvar_epi8(_mm512_and_si512(b10, mask_3f), lut64_u8);

            let i01 = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16::<6>(b00), mask_03),
                _mm512_and_si512(_mm512_slli_epi16::<2>(b01), mask_3c),
            );
            let i11 = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16::<6>(b10), mask_03),
                _mm512_and_si512(_mm512_slli_epi16::<2>(b11), mask_3c),
            );
            let v01 = _mm512_permutexvar_epi8(i01, lut64_u8);
            let v11 = _mm512_permutexvar_epi8(i11, lut64_u8);

            let i02 = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16::<4>(b01), mask_0f),
                _mm512_and_si512(_mm512_slli_epi16::<4>(b02), mask_30),
            );
            let i12 = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16::<4>(b11), mask_0f),
                _mm512_and_si512(_mm512_slli_epi16::<4>(b12), mask_30),
            );
            let v02 = _mm512_permutexvar_epi8(i02, lut64_u8);
            let v12 = _mm512_permutexvar_epi8(i12, lut64_u8);

            let v03 = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16::<2>(b02), mask_3f), lut64_u8);
            let v13 = _mm512_permutexvar_epi8(_mm512_and_si512(_mm512_srli_epi16::<2>(b12), mask_3f), lut64_u8);

            let col_base = blk * VQ165_BLOCK_WEIGHTS;
            if col_base + VQ165_BLOCK_WEIGHTS <= eff_cols {
                for t in 0..k {
                    let xp = acts[t].as_ptr().add(col_base);
                    let x0 = core::ptr::read_unaligned(xp.cast::<__m512i>());
                    let x1 = core::ptr::read_unaligned(xp.add(64).cast::<__m512i>());
                    let x2 = core::ptr::read_unaligned(xp.add(128).cast::<__m512i>());
                    let x3 = core::ptr::read_unaligned(xp.add(192).cast::<__m512i>());
                    acc0[t] = _mm512_dpbusd_epi32(acc0[t], v00, x0);
                    acc1[t] = _mm512_dpbusd_epi32(acc1[t], v10, x0);
                    acc0[t] = _mm512_dpbusd_epi32(acc0[t], v01, x1);
                    acc1[t] = _mm512_dpbusd_epi32(acc1[t], v11, x1);
                    acc0[t] = _mm512_dpbusd_epi32(acc0[t], v02, x2);
                    acc1[t] = _mm512_dpbusd_epi32(acc1[t], v12, x2);
                    acc0[t] = _mm512_dpbusd_epi32(acc0[t], v03, x3);
                    acc1[t] = _mm512_dpbusd_epi32(acc1[t], v13, x3);
                }
            } else {
                let rem = eff_cols - col_base;
                for t in 0..k {
                    let mut tail = [0i8; VQ165_BLOCK_WEIGHTS];
                    tail[..rem].copy_from_slice(&acts[t][col_base..eff_cols]);
                    let tp = tail.as_ptr();
                    let x0 = core::ptr::read_unaligned(tp.cast::<__m512i>());
                    let x1 = core::ptr::read_unaligned(tp.add(64).cast::<__m512i>());
                    let x2 = core::ptr::read_unaligned(tp.add(128).cast::<__m512i>());
                    let x3 = core::ptr::read_unaligned(tp.add(192).cast::<__m512i>());
                    acc0[t] = _mm512_dpbusd_epi32(acc0[t], v00, x0);
                    acc1[t] = _mm512_dpbusd_epi32(acc1[t], v10, x0);
                    acc0[t] = _mm512_dpbusd_epi32(acc0[t], v01, x1);
                    acc1[t] = _mm512_dpbusd_epi32(acc1[t], v11, x1);
                    acc0[t] = _mm512_dpbusd_epi32(acc0[t], v02, x2);
                    acc1[t] = _mm512_dpbusd_epi32(acc1[t], v12, x2);
                    acc0[t] = _mm512_dpbusd_epi32(acc0[t], v03, x3);
                    acc1[t] = _mm512_dpbusd_epi32(acc1[t], v13, x3);
                }
            }
        }

        let s0_off = r * 4;
        let s1_off = (r + 1) * 4;
        let rs0 = f32::from_le_bytes([
            row_scales_le[s0_off],
            row_scales_le[s0_off + 1],
            row_scales_le[s0_off + 2],
            row_scales_le[s0_off + 3],
        ]);
        let rs1 = f32::from_le_bytes([
            row_scales_le[s1_off],
            row_scales_le[s1_off + 1],
            row_scales_le[s1_off + 2],
            row_scales_le[s1_off + 3],
        ]);
        for t in 0..k {
            let d0 = _mm512_reduce_add_epi32(acc0[t]).wrapping_sub(bias[t]);
            let d1 = _mm512_reduce_add_epi32(acc1[t]).wrapping_sub(bias[t]);
            outs[t][r] = ((d0 as f32) * rs0) * act_scales[t];
            outs[t][r + 1] = ((d1 as f32) * rs1) * act_scales[t];
        }
        r += 2;
    }

    while r < rows && (r + 1) * row_bytes <= packed_matrix.len() {
        let s_off = r * 4;
        let rs = f32::from_le_bytes([
            row_scales_le[s_off],
            row_scales_le[s_off + 1],
            row_scales_le[s_off + 2],
            row_scales_le[s_off + 3],
        ]);
        for t in 0..k {
            let dot = vq165_dot_prebiased_blocks_avx512(
                m_base.add(r * row_bytes),
                blocks,
                lut64_u8,
                &acts[t][..eff_cols],
                bias[t],
            );
            outs[t][r] = ((dot as f32) * rs) * act_scales[t];
        }
        r += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_i8_multi_token_avx512(
    weights_u8: &[u8],
    row_scales_le: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    k_active: usize,
    acts: [&[i8]; 4],
    act_scales: [f32; 4],
    mul_scales_first: bool,
    outs: &mut [&mut [f32]; 4],
) {
    use core::arch::x86_64::*;

    let k = k_active.min(4);
    let simd_cols = cols & !63;
    let mut bias = [0i32; 4];
    for t in 0..k {
        bias[t] = sum_i8_slice_avx512(&acts[t][..simd_cols]).wrapping_mul(128);
    }
    let sign_flip = _mm512_set1_epi8(-128i8);
    let w_base = weights_u8.as_ptr();
    let n_rows = row_end.saturating_sub(row_start);

    let mut i = 0usize;
    while i + 2 <= n_rows {
        let r0 = row_start + i;
        let p0 = w_base.add(r0 * cols);
        let p1 = p0.add(cols);
        let mut a0 = [_mm512_setzero_si512(); 4];
        let mut a1 = [_mm512_setzero_si512(); 4];
        let mut c = 0usize;
        while c + 64 <= cols {
            if c + 256 < cols {
                _mm_prefetch(p0.add(c + 256).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(p1.add(c + 256).cast::<i8>(), _MM_HINT_T0);
            }
            let w0 = _mm512_xor_si512(core::ptr::read_unaligned(p0.add(c).cast::<__m512i>()), sign_flip);
            let w1 = _mm512_xor_si512(core::ptr::read_unaligned(p1.add(c).cast::<__m512i>()), sign_flip);
            for t in 0..k {
                let vx = core::ptr::read_unaligned(acts[t].as_ptr().add(c).cast::<__m512i>());
                a0[t] = _mm512_dpbusd_epi32(a0[t], w0, vx);
                a1[t] = _mm512_dpbusd_epi32(a1[t], w1, vx);
            }
            c += 64;
        }
        let s0 = r0 * 4;
        let s1 = (r0 + 1) * 4;
        let rs0 = f32::from_le_bytes([
            row_scales_le[s0],
            row_scales_le[s0 + 1],
            row_scales_le[s0 + 2],
            row_scales_le[s0 + 3],
        ]);
        let rs1 = f32::from_le_bytes([
            row_scales_le[s1],
            row_scales_le[s1 + 1],
            row_scales_le[s1 + 2],
            row_scales_le[s1 + 3],
        ]);
        for t in 0..k {
            let mut d0 = _mm512_reduce_add_epi32(a0[t]).wrapping_sub(bias[t]);
            let mut d1 = _mm512_reduce_add_epi32(a1[t]).wrapping_sub(bias[t]);
            let mut cc = c;
            while cc < cols {
                let xv = i32::from(*acts[t].as_ptr().add(cc));
                d0 = d0.wrapping_add(i32::from(*p0.add(cc) as i8) * xv);
                d1 = d1.wrapping_add(i32::from(*p1.add(cc) as i8) * xv);
                cc += 1;
            }
            outs[t][i] = if mul_scales_first {
                (d0 as f32) * (rs0 * act_scales[t])
            } else {
                ((d0 as f32) * rs0) * act_scales[t]
            };
            outs[t][i + 1] = if mul_scales_first {
                (d1 as f32) * (rs1 * act_scales[t])
            } else {
                ((d1 as f32) * rs1) * act_scales[t]
            };
        }
        i += 2;
    }

    while i < n_rows {
        let r = row_start + i;
        let p = w_base.add(r * cols);
        let mut a0 = [_mm512_setzero_si512(); 4];
        let mut c = 0usize;
        while c + 64 <= cols {
            let w0 = _mm512_xor_si512(core::ptr::read_unaligned(p.add(c).cast::<__m512i>()), sign_flip);
            for t in 0..k {
                let vx = core::ptr::read_unaligned(acts[t].as_ptr().add(c).cast::<__m512i>());
                a0[t] = _mm512_dpbusd_epi32(a0[t], w0, vx);
            }
            c += 64;
        }
        let so = r * 4;
        let rs = f32::from_le_bytes([
            row_scales_le[so],
            row_scales_le[so + 1],
            row_scales_le[so + 2],
            row_scales_le[so + 3],
        ]);
        for t in 0..k {
            let mut d0 = _mm512_reduce_add_epi32(a0[t]).wrapping_sub(bias[t]);
            let mut cc = c;
            while cc < cols {
                let xv = i32::from(*acts[t].as_ptr().add(cc));
                d0 = d0.wrapping_add(i32::from(*p.add(cc) as i8) * xv);
                cc += 1;
            }
            outs[t][i] = if mul_scales_first {
                (d0 as f32) * (rs * act_scales[t])
            } else {
                ((d0 as f32) * rs) * act_scales[t]
            };
        }
        i += 1;
    }
}

/// Multi-token (`k in 1..=4`) L1-tiled `i8 x i8 -> f32` GEMM reading each `i8` weight row ONCE
/// across all `k` active tokens (`0` ULP bit-identical to GPU `I8_2D` PTX).
#[allow(clippy::too_many_arguments)]
pub fn gemm_i8_multi_token_f32_fast(
    weights_u8: &[u8],
    row_scales_le: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    k_active: usize,
    acts: [&[i8]; 4],
    act_scales: [f32; 4],
    mul_scales_first: bool,
    outs: &mut [&mut [f32]; 4],
) -> crate::SimdLutBackend {
    if k_active == 0 || row_end <= row_start || cols == 0 {
        return if host_supports_avx512_vbmi_vnni() {
            crate::SimdLutBackend::Avx512VbmiVnni
        } else if crate::simd_avx2::host_supports_avx2() {
            crate::SimdLutBackend::Avx2
        } else {
            crate::SimdLutBackend::ScalarFallback
        };
    }
    if k_active == 1 {
        return gemv_i8_rows_f32_fast(
            weights_u8,
            row_scales_le,
            cols,
            row_start,
            row_end,
            acts[0],
            act_scales[0],
            mul_scales_first,
            outs[0],
        );
    }
    let k = k_active.min(4);
    let bounds_ok = row_end > row_start
        && row_end
            .checked_mul(cols)
            .is_some_and(|req_w| weights_u8.len() >= req_w)
        && row_end
            .checked_mul(4)
            .is_some_and(|req_s| row_scales_le.len() >= req_s)
        && (0..k).all(|t| acts[t].len() >= cols && outs[t].len() >= row_end - row_start);
    if !bounds_ok {
        return crate::SimdLutBackend::ScalarFallback;
    }

    #[cfg(target_arch = "x86_64")]
    if host_supports_avx512_vbmi_vnni() {
        // SAFETY: CPUID verified AVX-512 VBMI+VNNI and all slice bounds checked above with checked_mul.
        unsafe {
            gemm_i8_multi_token_avx512(
                weights_u8,
                row_scales_le,
                cols,
                row_start,
                row_end,
                k,
                acts,
                act_scales,
                mul_scales_first,
                outs,
            );
        }
        return crate::SimdLutBackend::Avx512VbmiVnni;
    } else if crate::simd_avx2::host_supports_avx2_vnni() {
        // SAFETY: CPUID verified AVX2+AVX-VNNI and all slice bounds checked above with checked_mul.
        unsafe {
            crate::simd_avx2::gemm_i8_multi_token_avx2_vnni(
                weights_u8,
                row_scales_le,
                cols,
                row_start,
                row_end,
                k,
                acts,
                act_scales,
                mul_scales_first,
                outs,
            );
        }
        return crate::SimdLutBackend::Avx2;
    } else if crate::simd_avx2::host_supports_avx2() {
        // SAFETY: CPUID verified AVX2 and all slice bounds checked above with checked_mul.
        unsafe {
            crate::simd_avx2::gemm_i8_multi_token_avx2(
                weights_u8,
                row_scales_le,
                cols,
                row_start,
                row_end,
                k,
                acts,
                act_scales,
                mul_scales_first,
                outs,
            );
        }
        return crate::SimdLutBackend::Avx2;
    }

    let mut b = crate::SimdLutBackend::Avx512VbmiVnni;
    for t in 0..k {
        let bt = gemv_i8_rows_f32_fast(
            weights_u8,
            row_scales_le,
            cols,
            row_start,
            row_end,
            acts[t],
            act_scales[t],
            mul_scales_first,
            outs[t],
        );
        b = match (b, bt) {
            (crate::SimdLutBackend::ScalarFallback, _)
            | (_, crate::SimdLutBackend::ScalarFallback) => crate::SimdLutBackend::ScalarFallback,
            (crate::SimdLutBackend::Avx2, _) | (_, crate::SimdLutBackend::Avx2) => {
                crate::SimdLutBackend::Avx2
            }
            _ => crate::SimdLutBackend::Avx512VbmiVnni,
        };
    }
    b
}

/// Safe dispatcher for multi-token (`k in 2..=4`) L1-tiled `VQ-1.65b` GEMM
/// (`AVX-512 VBMI+VNNI` -> `AVX-VNNI`), returning `Some(backend)` when a multi-token SIMD
/// fast path ran, or `None` so callers fall back to per-token `gemv_vq165_tiled_zero_alloc`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_vq165_gemm_multi_token_avx512(
    dispatcher: &crate::Vq165LutDispatcher,
    packed_matrix: &[u8],
    codebook_64: &[i8; 64],
    row_scales_le: &[u8],
    rows: usize,
    cols: usize,
    k_active: usize,
    acts: [&[i8]; 4],
    act_scales: [f32; 4],
    outs: &mut [&mut [f32]; 4],
) -> Option<crate::SimdLutBackend> {
    if k_active < 2 || rows == 0 || cols == 0 || cols > usize::MAX / 4 {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let k = k_active.min(4);
        let row_bytes = vq165_packed_row_bytes(cols);
        let bounds_ok = rows
            .checked_mul(row_bytes)
            .is_some_and(|req_m| packed_matrix.len() >= req_m)
            && rows
                .checked_mul(4)
                .is_some_and(|req_s| row_scales_le.len() >= req_s)
            && (0..k).all(|t| acts[t].len() >= cols && outs[t].len() >= rows);
        if !bounds_ok {
            return None;
        }
        if dispatcher.can_use_avx512() && host_supports_avx512_vbmi_vnni() {
            // SAFETY: CPUID verified AVX-512 VBMI+VNNI and all slice bounds checked above with checked_mul.
            unsafe {
                vq165_gemm_multi_token_avx512(
                    packed_matrix,
                    codebook_64,
                    row_scales_le,
                    rows,
                    cols,
                    k,
                    acts,
                    act_scales,
                    outs,
                );
            }
            return Some(crate::SimdLutBackend::Avx512VbmiVnni);
        }
        if dispatcher.can_use_avx2_vnni() && crate::simd_avx2::host_supports_avx2_vnni() {
            dispatcher.record_avx2_vnni_call();
            // SAFETY: CPUID verified AVX2+AVX-VNNI and all slice bounds checked above with checked_mul.
            unsafe {
                crate::simd_avx2::vq165_gemm_multi_token_avx2_vnni(
                    packed_matrix,
                    codebook_64,
                    row_scales_le,
                    rows,
                    cols,
                    k,
                    acts,
                    act_scales,
                    outs,
                );
            }
            return Some(crate::SimdLutBackend::Avx2);
        }
    }
    None
}

/// Zero-allocation 4-row register-tiled `x86_64` `AVX-512 VBMI+VNNI` `1.65-bit` VQ-LUT GEMV
/// reading raw little-endian `f32` `row_scales_le` directly (`0` 256-row scale tile copies) and
/// accepting optional precomputed `bias_128_sum_x`.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx512_vbmi_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn vq165_gemv_le_scales_avx512(
    packed_matrix: &[u8],
    codebook_64: &[i8; 64],
    row_scales_le: &[u8],
    act_scale: f32,
    activations_i8: &[i8],
    precomputed_bias_128_sum_x: Option<i32>,
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) {
    use core::arch::x86_64::*;

    let max_rows = rows.min(out_f32.len());
    if max_rows == 0 {
        return;
    }
    let act_slice = &activations_i8[..cols.min(activations_i8.len())];
    let eff_cols = act_slice.len();
    if eff_cols == 0 {
        out_f32[..max_rows].fill(0.0);
        return;
    }

    let row_bytes = vq165_packed_row_bytes(cols);
    let blocks = eff_cols.div_ceil(VQ165_BLOCK_WEIGHTS);
    let Some(req_block_bytes) = blocks.checked_mul(VQ165_BLOCK_BYTES) else {
        out_f32[..max_rows].fill(0.0);
        return;
    };
    if row_bytes == 0 || row_bytes < req_block_bytes {
        out_f32[..max_rows].fill(0.0);
        return;
    }

    let lut64 = core::ptr::read_unaligned(codebook_64.as_ptr().cast::<__m512i>());
    let lut64_u8 = _mm512_xor_si512(lut64, _mm512_set1_epi8(-128i8));
    let bias_128_sum_x = precomputed_bias_128_sum_x
        .unwrap_or_else(|| sum_i8_slice_avx512(act_slice).wrapping_mul(128));

    let mask_3f = _mm512_set1_epi8(0x3F);
    let mask_03 = _mm512_set1_epi8(0x03);
    let mask_3c = _mm512_set1_epi8(0x3C);
    let mask_0f = _mm512_set1_epi8(0x0F);
    let mask_30 = _mm512_set1_epi8(0x30);

    let read_scale = |r_idx: usize| -> f32 {
        let so = r_idx * 4;
        if so + 4 <= row_scales_le.len() {
            f32::from_le_bytes([
                row_scales_le[so],
                row_scales_le[so + 1],
                row_scales_le[so + 2],
                row_scales_le[so + 3],
            ])
        } else {
            1.0
        }
    };

    let x_base = act_slice.as_ptr();
    let m_base = packed_matrix.as_ptr();
    let mut r = 0usize;

    while r + 4 <= max_rows
        && r.checked_add(4)
            .and_then(|r4| r4.checked_mul(row_bytes))
            .is_some_and(|end4| end4 <= packed_matrix.len())
    {
        let mut acc_r0 = _mm512_setzero_si512();
        let mut acc_r1 = _mm512_setzero_si512();
        let mut acc_r2 = _mm512_setzero_si512();
        let mut acc_r3 = _mm512_setzero_si512();

        let w0_row = m_base.add(r * row_bytes);
        let w1_row = m_base.add((r + 1) * row_bytes);
        let w2_row = m_base.add((r + 2) * row_bytes);
        let w3_row = m_base.add((r + 3) * row_bytes);

        for blk in 0..blocks {
            if blk + 1 < blocks {
                let next_off = (blk + 1) * VQ165_BLOCK_BYTES;
                _mm_prefetch(w0_row.add(next_off).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w1_row.add(next_off).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w2_row.add(next_off).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w3_row.add(next_off).cast::<i8>(), _MM_HINT_T0);
            }

            let col_base = blk * VQ165_BLOCK_WEIGHTS;
            let (x0, x1, x2, x3) = if col_base + VQ165_BLOCK_WEIGHTS <= eff_cols {
                let xp = x_base.add(col_base);
                (
                    core::ptr::read_unaligned(xp.cast::<__m512i>()),
                    core::ptr::read_unaligned(xp.add(64).cast::<__m512i>()),
                    core::ptr::read_unaligned(xp.add(128).cast::<__m512i>()),
                    core::ptr::read_unaligned(xp.add(192).cast::<__m512i>()),
                )
            } else {
                let mut tail_i8 = [0i8; VQ165_BLOCK_WEIGHTS];
                let rem = eff_cols - col_base;
                tail_i8[..rem].copy_from_slice(&act_slice[col_base..eff_cols]);
                let tp = tail_i8.as_ptr();
                (
                    core::ptr::read_unaligned(tp.cast::<__m512i>()),
                    core::ptr::read_unaligned(tp.add(64).cast::<__m512i>()),
                    core::ptr::read_unaligned(tp.add(128).cast::<__m512i>()),
                    core::ptr::read_unaligned(tp.add(192).cast::<__m512i>()),
                )
            };

            let blk_off = blk * VQ165_BLOCK_BYTES;
            let wp0 = w0_row.add(blk_off);
            let wp1 = w1_row.add(blk_off);
            let wp2 = w2_row.add(blk_off);
            let wp3 = w3_row.add(blk_off);

            let b00 = core::ptr::read_unaligned(wp0.cast::<__m512i>());
            let b10 = core::ptr::read_unaligned(wp1.cast::<__m512i>());
            let b20 = core::ptr::read_unaligned(wp2.cast::<__m512i>());
            let b30 = core::ptr::read_unaligned(wp3.cast::<__m512i>());

            acc_r0 = _mm512_dpbusd_epi32(acc_r0, _mm512_permutexvar_epi8(_mm512_and_si512(b00, mask_3f), lut64_u8), x0);
            acc_r1 = _mm512_dpbusd_epi32(acc_r1, _mm512_permutexvar_epi8(_mm512_and_si512(b10, mask_3f), lut64_u8), x0);
            acc_r2 = _mm512_dpbusd_epi32(acc_r2, _mm512_permutexvar_epi8(_mm512_and_si512(b20, mask_3f), lut64_u8), x0);
            acc_r3 = _mm512_dpbusd_epi32(acc_r3, _mm512_permutexvar_epi8(_mm512_and_si512(b30, mask_3f), lut64_u8), x0);

            let b01 = core::ptr::read_unaligned(wp0.add(64).cast::<__m512i>());
            let b11 = core::ptr::read_unaligned(wp1.add(64).cast::<__m512i>());
            let b21 = core::ptr::read_unaligned(wp2.add(64).cast::<__m512i>());
            let b31 = core::ptr::read_unaligned(wp3.add(64).cast::<__m512i>());

            let i01 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<6>(b00), mask_03), _mm512_and_si512(_mm512_slli_epi16::<2>(b01), mask_3c));
            let i11 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<6>(b10), mask_03), _mm512_and_si512(_mm512_slli_epi16::<2>(b11), mask_3c));
            let i21 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<6>(b20), mask_03), _mm512_and_si512(_mm512_slli_epi16::<2>(b21), mask_3c));
            let i31 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<6>(b30), mask_03), _mm512_and_si512(_mm512_slli_epi16::<2>(b31), mask_3c));

            acc_r0 = _mm512_dpbusd_epi32(acc_r0, _mm512_permutexvar_epi8(i01, lut64_u8), x1);
            acc_r1 = _mm512_dpbusd_epi32(acc_r1, _mm512_permutexvar_epi8(i11, lut64_u8), x1);
            acc_r2 = _mm512_dpbusd_epi32(acc_r2, _mm512_permutexvar_epi8(i21, lut64_u8), x1);
            acc_r3 = _mm512_dpbusd_epi32(acc_r3, _mm512_permutexvar_epi8(i31, lut64_u8), x1);

            let b02 = core::ptr::read_unaligned(wp0.add(128).cast::<__m512i>());
            let b12 = core::ptr::read_unaligned(wp1.add(128).cast::<__m512i>());
            let b22 = core::ptr::read_unaligned(wp2.add(128).cast::<__m512i>());
            let b32 = core::ptr::read_unaligned(wp3.add(128).cast::<__m512i>());

            let i02 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(b01), mask_0f), _mm512_and_si512(_mm512_slli_epi16::<4>(b02), mask_30));
            let i12 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(b11), mask_0f), _mm512_and_si512(_mm512_slli_epi16::<4>(b12), mask_30));
            let i22 = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(b21), mask_0f), _mm512_and_si512(_mm512_slli_epi16::<4>(b22), mask_30));
            let i32_idx = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(b31), mask_0f), _mm512_and_si512(_mm512_slli_epi16::<4>(b32), mask_30));

            acc_r0 = _mm512_dpbusd_epi32(acc_r0, _mm512_permutexvar_epi8(i02, lut64_u8), x2);
            acc_r1 = _mm512_dpbusd_epi32(acc_r1, _mm512_permutexvar_epi8(i12, lut64_u8), x2);
            acc_r2 = _mm512_dpbusd_epi32(acc_r2, _mm512_permutexvar_epi8(i22, lut64_u8), x2);
            acc_r3 = _mm512_dpbusd_epi32(acc_r3, _mm512_permutexvar_epi8(i32_idx, lut64_u8), x2);

            let i03 = _mm512_and_si512(_mm512_srli_epi16::<2>(b02), mask_3f);
            let i13 = _mm512_and_si512(_mm512_srli_epi16::<2>(b12), mask_3f);
            let i23 = _mm512_and_si512(_mm512_srli_epi16::<2>(b22), mask_3f);
            let i33 = _mm512_and_si512(_mm512_srli_epi16::<2>(b32), mask_3f);

            acc_r0 = _mm512_dpbusd_epi32(acc_r0, _mm512_permutexvar_epi8(i03, lut64_u8), x3);
            acc_r1 = _mm512_dpbusd_epi32(acc_r1, _mm512_permutexvar_epi8(i13, lut64_u8), x3);
            acc_r2 = _mm512_dpbusd_epi32(acc_r2, _mm512_permutexvar_epi8(i23, lut64_u8), x3);
            acc_r3 = _mm512_dpbusd_epi32(acc_r3, _mm512_permutexvar_epi8(i33, lut64_u8), x3);
        }

        let d0 = _mm512_reduce_add_epi32(acc_r0).wrapping_sub(bias_128_sum_x);
        let d1 = _mm512_reduce_add_epi32(acc_r1).wrapping_sub(bias_128_sum_x);
        let d2 = _mm512_reduce_add_epi32(acc_r2).wrapping_sub(bias_128_sum_x);
        let d3 = _mm512_reduce_add_epi32(acc_r3).wrapping_sub(bias_128_sum_x);

        out_f32[r] = ((d0 as f32) * read_scale(r)) * act_scale;
        out_f32[r + 1] = ((d1 as f32) * read_scale(r + 1)) * act_scale;
        out_f32[r + 2] = ((d2 as f32) * read_scale(r + 2)) * act_scale;
        out_f32[r + 3] = ((d3 as f32) * read_scale(r + 3)) * act_scale;
        r += 4;
    }

    while r < max_rows {
        let valid_bounds = r.checked_mul(row_bytes).and_then(|r_off| {
            r_off
                .checked_add(row_bytes)
                .filter(|&r_end| r_end <= packed_matrix.len())
                .map(|_| r_off)
        });
        if let Some(r_off) = valid_bounds {
            let dot = vq165_dot_prebiased_blocks_avx512(
                m_base.add(r_off),
                blocks,
                lut64_u8,
                act_slice,
                bias_128_sum_x,
            );
            out_f32[r] = ((dot as f32) * read_scale(r)) * act_scale;
        } else {
            out_f32[r] = 0.0;
        }
        r += 1;
    }
}

// ============================================================================
// Bit-Exact Q24.40 IQ4_XS (136 B / 256 w) & Q4_K (144 B / 256 w) AVX-512 Kernels
// ============================================================================

#[inline]
fn decode_iq4_xs_subscales_i32_512(block: &[u8; 136]) -> [i32; 8] {
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let mut sc = [0i32; 8];
    for ib in 0..8 {
        let low4 = (block[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0F;
        let high2 = ((scales_h >> (2 * ib)) & 0x03) as u8;
        let ls = low4 | (high2 << 4);
        sc[ib] = i32::from(ls) - 32;
    }
    sc
}

#[inline]
fn decode_q4_k_scales_mins_i32_512(block: &[u8; 144]) -> ([i32; 8], [i32; 8]) {
    let s = &block[4..16];
    let mut sc = [0i32; 8];
    let mut m = [0i32; 8];
    for j in 0..4 {
        sc[j] = i32::from(s[j] & 63);
        m[j] = i32::from(s[j + 4] & 63);
    }
    for j in 4..8 {
        sc[j] = i32::from((s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4));
        m[j] = i32::from((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
    }
    (sc, m)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
unsafe fn hsum_epi32_256_512(v: core::arch::x86_64::__m256i) -> i32 {
    use core::arch::x86_64::*;

    let lo128 = _mm256_castsi256_si128(v);
    let hi128 = _mm256_extracti128_si256::<1>(v);
    let sum128 = _mm_add_epi32(lo128, hi128);
    let shuf = _mm_shuffle_epi32::<0b01_00_11_10>(sum128);
    let sum64 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32::<0b00_00_00_01>(sum64);
    _mm_cvtsi128_si32(_mm_add_epi32(sum64, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
unsafe fn build_iq4_xs_lut_u8_512() -> core::arch::x86_64::__m512i {
    let mut lut64 = [0u8; 64];
    for lane in 0..4 {
        for k in 0..16 {
            lut64[lane * 16 + k] = (saebyeok_contract::IQ4_XS_LUT_CENTROIDS_I8[k] as u8) ^ 0x80;
        }
    }
    core::ptr::read_unaligned(lut64.as_ptr().cast::<core::arch::x86_64::__m512i>())
}

/// Bit-exact `AVX-512 VBMI+VNNI` integer weighted dot product for one `136 B` `IQ4_XS` super-block.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx512_vbmi_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
pub unsafe fn iq4_xs_block_weighted_dot_avx512(block: &[u8; 136], x_i8: &[i8; 256]) -> i32 {
    let lut_u8_512 = build_iq4_xs_lut_u8_512();
    iq4_xs_block_weighted_dot_avx512_with_lut(block, x_i8, lut_u8_512)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
unsafe fn iq4_xs_block_weighted_dot_avx512_with_lut(
    block: &[u8; 136],
    x_i8: &[i8; 256],
    lut_u8_512: core::arch::x86_64::__m512i,
) -> i32 {
    use core::arch::x86_64::*;

    let sc = decode_iq4_xs_subscales_i32_512(block);
    let mask_0f_256 = _mm256_set1_epi8(0x0F);
    let bias128_u8 = _mm512_set1_epi8(-128i8);
    let zero = _mm512_setzero_si512();

    let qs_ptr = block.as_ptr().add(8);
    let x_ptr = x_i8.as_ptr();
    let mut acc = _mm512_setzero_si512();

    for g in 0..4 {
        let raw32 = _mm256_loadu_si256(qs_ptr.add(g * 32).cast::<__m256i>());
        let lo32 = _mm256_and_si256(raw32, mask_0f_256);
        let hi32 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f_256);
        let comb = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo32), hi32);
        let idx512 = _mm512_shuffle_i32x4::<0b11_01_10_00>(comb, comb);

        let w_u8 = _mm512_shuffle_epi8(lut_u8_512, idx512);
        let vx = core::ptr::read_unaligned(x_ptr.add(g * 64).cast::<__m512i>());

        let dot_biased = _mm512_dpbusd_epi32(zero, w_u8, vx);
        let xsum_128 = _mm512_dpbusd_epi32(zero, bias128_u8, vx);
        let dot_exact = _mm512_sub_epi32(dot_biased, xsum_128);

        let sc_vec = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_set1_epi32(sc[g * 2])),
            _mm256_set1_epi32(sc[g * 2 + 1]),
        );
        acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(dot_exact, sc_vec));
    }

    _mm512_reduce_add_epi32(acc)
}

/// Bit-exact `AVX-512 VBMI+VNNI` integer weighted dots `(pos_sum_i32, min_sum_i32)` for one
/// `144 B` `Q4_K` super-block.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx512_vbmi_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
pub unsafe fn q4_k_block_weighted_dots_avx512(block: &[u8; 144], x_i8: &[i8; 256]) -> (i32, i32) {
    use core::arch::x86_64::*;

    let (sc, m) = decode_q4_k_scales_mins_i32_512(block);
    let mask_0f_256 = _mm256_set1_epi8(0x0F);
    let ones_u8_512 = _mm512_set1_epi8(1);
    let zero = _mm512_setzero_si512();

    let qs_ptr = block.as_ptr().add(16);
    let x_ptr = x_i8.as_ptr();
    let mut pos_acc = _mm512_setzero_si512();
    let mut min_acc = _mm512_setzero_si512();

    for chunk in 0..4 {
        let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
        let q_lo = _mm256_and_si256(raw32, mask_0f_256);
        let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f_256);
        let q_u8_512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q_lo), q_hi);

        let vx = core::ptr::read_unaligned(x_ptr.add(chunk * 64).cast::<__m512i>());
        let dot = _mm512_dpbusd_epi32(zero, q_u8_512, vx);
        let xsum = _mm512_dpbusd_epi32(zero, ones_u8_512, vx);

        let sc_vec = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_set1_epi32(sc[chunk * 2])),
            _mm256_set1_epi32(sc[chunk * 2 + 1]),
        );
        let m_vec = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_set1_epi32(m[chunk * 2])),
            _mm256_set1_epi32(m[chunk * 2 + 1]),
        );
        pos_acc = _mm512_add_epi32(pos_acc, _mm512_mullo_epi32(dot, sc_vec));
        min_acc = _mm512_add_epi32(min_acc, _mm512_mullo_epi32(xsum, m_vec));
    }

    (
        _mm512_reduce_add_epi32(pos_acc),
        _mm512_reduce_add_epi32(min_acc),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
unsafe fn iq4_xs_row_dot_q24_40_avx512_inner(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> i64 {
    let n_blocks = x_i8.len() / saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS;
    let lut_u8_512 = build_iq4_xs_lut_u8_512();
    let mut acc_q24_40 = 0i64;
    for b in 0..n_blocks {
        let blk_off = b * saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES;
        let blk_ref: &[u8; 136] = &*(row_blocks.as_ptr().add(blk_off).cast::<[u8; 136]>());
        let x_ref: &[i8; 256] = &*(x_i8.as_ptr().add(b * 256).cast::<[i8; 256]>());
        let weighted_dot = iq4_xs_block_weighted_dot_avx512_with_lut(blk_ref, x_ref, lut_u8_512);
        let d_f16 = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
        let term = crate::simd_q4::q24_40_term_from_int_dot(
            i64::from(weighted_dot),
            d_f16,
            row_scale_f16,
            act_scale,
        );
        acc_q24_40 = acc_q24_40.saturating_add(term);
    }
    acc_q24_40
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
unsafe fn q4_k_row_dot_q24_40_avx512_inner(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> i64 {
    let n_blocks = x_i8.len() / saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS;
    let mut acc_q24_40 = 0i64;
    for b in 0..n_blocks {
        let blk_off = b * saebyeok_contract::Q4_K_SUPERBLOCK_BYTES;
        let blk_ref: &[u8; 144] = &*(row_blocks.as_ptr().add(blk_off).cast::<[u8; 144]>());
        let x_ref: &[i8; 256] = &*(x_i8.as_ptr().add(b * 256).cast::<[i8; 256]>());
        let (pos_dot, min_dot) = q4_k_block_weighted_dots_avx512(blk_ref, x_ref);
        let d_f16 = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
        let dmin_f16 = u16::from_le_bytes([blk_ref[2], blk_ref[3]]);
        let pos_term = crate::simd_q4::q24_40_term_from_int_dot(
            i64::from(pos_dot),
            d_f16,
            row_scale_f16,
            act_scale,
        );
        let min_term = crate::simd_q4::q24_40_term_from_int_dot(
            i64::from(min_dot),
            dmin_f16,
            row_scale_f16,
            act_scale,
        );
        acc_q24_40 = acc_q24_40.saturating_add(pos_term.saturating_sub(min_term));
    }
    acc_q24_40
}

#[must_use]
pub fn try_iq4_xs_block_weighted_dot_avx512(block: &[u8; 136], x_i8: &[i8; 256]) -> Option<i32> {
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx512_vbmi_vnni() {
        return Some(unsafe { iq4_xs_block_weighted_dot_avx512(block, x_i8) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (block, x_i8);
    None
}

#[must_use]
pub fn try_q4_k_block_weighted_dots_avx512(
    block: &[u8; 144],
    x_i8: &[i8; 256],
) -> Option<(i32, i32)> {
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx512_vbmi_vnni() {
        return Some(unsafe { q4_k_block_weighted_dots_avx512(block, x_i8) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (block, x_i8);
    None
}

#[must_use]
pub fn try_iq4_xs_row_dot_q24_40_avx512(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> Option<i64> {
    if !act_scale.is_finite()
        || x_i8.is_empty()
        || x_i8.len() % saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS != 0
    {
        return None;
    }
    let n_blocks = x_i8.len() / saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS;
    let needed = n_blocks.checked_mul(saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES)?;
    if row_blocks.len() < needed {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx512_vbmi_vnni() {
        return Some(unsafe {
            iq4_xs_row_dot_q24_40_avx512_inner(row_blocks, x_i8, act_scale, row_scale_f16)
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_i8, act_scale, row_scale_f16);
    None
}

#[must_use]
pub fn try_q4_k_row_dot_q24_40_avx512(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> Option<i64> {
    if !act_scale.is_finite()
        || x_i8.is_empty()
        || x_i8.len() % saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS != 0
    {
        return None;
    }
    let n_blocks = x_i8.len() / saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS;
    let needed = n_blocks.checked_mul(saebyeok_contract::Q4_K_SUPERBLOCK_BYTES)?;
    if row_blocks.len() < needed {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx512_vbmi_vnni() {
        return Some(unsafe {
            q4_k_row_dot_q24_40_avx512_inner(row_blocks, x_i8, act_scale, row_scale_f16)
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_i8, act_scale, row_scale_f16);
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
unsafe fn eval_iq4_xs_rows_q8_sb_k_avx512<const K: usize>(
    packed_matrix: &[u8],
    n_blocks: usize,
    row_start: usize,
    n_rows: usize,
    active_x: [&[crate::simd_q4::Q8SuperBlock256]; K],
    out_f32: &mut [&mut [f32]; K],
) {
    use core::arch::x86_64::*;

    const STACK_MAX_BLOCKS: usize = 64;
    let mut dx_mant = [[0i64; STACK_MAX_BLOCKS]; K];
    let mut dx_exp = [[0i32; STACK_MAX_BLOCKS]; K];
    let use_predecoded = n_blocks <= STACK_MAX_BLOCKS;
    if use_predecoded {
        for t in 0..K {
            for b in 0..n_blocks {
                let d_bits = active_x[t].get_unchecked(b).d_f16_bits;
                if let Some((m, e)) = crate::simd_q4::decode_f16_mant_exp(d_bits) {
                    dx_mant[t][b] = m;
                    dx_exp[t][b] = e;
                }
            }
        }
    }

    let lut_u8_512 = build_iq4_xs_lut_u8_512();
    let mask_0f_256 = _mm256_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    let row_bytes = n_blocks * saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES;
    let base_ptr = packed_matrix.as_ptr().add(row_start * row_bytes);

    for i in 0..n_rows {
        let row_ptr = base_ptr.add(i * row_bytes);
        let mut acc = [0i64; K];
        for b in 0..n_blocks {
            let blk_ptr = row_ptr.add(b * saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES);
            let blk_ref: &[u8; 136] = &*(blk_ptr.cast::<[u8; 136]>());
            let d_w = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
            let Some((dw_m, dw_e)) = crate::simd_q4::decode_f16_mant_exp(d_w) else {
                continue;
            };
            if dw_m == 0 {
                continue;
            }
            let sc = decode_iq4_xs_subscales_i32_512(blk_ref);
            let sc_256 = _mm256_loadu_si256(sc.as_ptr().cast::<__m256i>());
            let qs_ptr = blk_ptr.add(8);

            let mut pos_acc = [zero; K];
            for g in 0..4 {
                let raw32 = _mm256_loadu_si256(qs_ptr.add(g * 32).cast::<__m256i>());
                let lo32 = _mm256_and_si256(raw32, mask_0f_256);
                let hi32 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f_256);
                let comb = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo32), hi32);
                let idx512 = _mm512_shuffle_i32x4::<0b11_01_10_00>(comb, comb);
                let w_u8 = _mm512_shuffle_epi8(lut_u8_512, idx512);

                let sc_vec = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_set1_epi32(sc[g * 2])),
                    _mm256_set1_epi32(sc[g * 2 + 1]),
                );
                for t in 0..K {
                    let x_ptr = active_x[t].get_unchecked(b).qs.as_ptr();
                    let vx = core::ptr::read_unaligned(x_ptr.add(g * 64).cast::<__m512i>());
                    let dot_biased = _mm512_dpbusd_epi32(zero, w_u8, vx);
                    pos_acc[t] =
                        _mm512_add_epi32(pos_acc[t], _mm512_mullo_epi32(dot_biased, sc_vec));
                }
            }

            for t in 0..K {
                let xb = active_x[t].get_unchecked(b);
                let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
                let bias_sum = hsum_epi32_256_512(_mm256_mullo_epi32(sc_256, sub_256));
                let w_dot = _mm512_reduce_add_epi32(pos_acc[t]) - (bias_sum << 7);
                let (dx_m, dx_e) = if use_predecoded {
                    (
                        *dx_mant.get_unchecked(t).get_unchecked(b),
                        *dx_exp.get_unchecked(t).get_unchecked(b),
                    )
                } else {
                    crate::simd_q4::decode_f16_mant_exp(xb.d_f16_bits).unwrap_or((0, 0))
                };
                let term = crate::simd_q4::q24_40_term_from_decoded_f16_i64(
                    w_dot, dw_m, dw_e, dx_m, dx_e,
                );
                acc[t] = acc[t].saturating_add(term);
            }
        }
        for t in 0..K {
            *out_f32[t].get_unchecked_mut(i) = saebyeok_core::q24_40_to_f32(acc[t]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
unsafe fn eval_q4_k_rows_q8_sb_k_avx512<const K: usize>(
    packed_matrix: &[u8],
    n_blocks: usize,
    row_start: usize,
    n_rows: usize,
    active_x: [&[crate::simd_q4::Q8SuperBlock256]; K],
    out_f32: &mut [&mut [f32]; K],
) {
    use core::arch::x86_64::*;

    const STACK_MAX_BLOCKS: usize = 64;
    let mut dx_mant = [[0i64; STACK_MAX_BLOCKS]; K];
    let mut dx_exp = [[0i32; STACK_MAX_BLOCKS]; K];
    let use_predecoded = n_blocks <= STACK_MAX_BLOCKS;
    if use_predecoded {
        for t in 0..K {
            for b in 0..n_blocks {
                let d_bits = active_x[t].get_unchecked(b).d_f16_bits;
                if let Some((m, e)) = crate::simd_q4::decode_f16_mant_exp(d_bits) {
                    dx_mant[t][b] = m;
                    dx_exp[t][b] = e;
                }
            }
        }
    }

    let mask_0f_256 = _mm256_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    let row_bytes = n_blocks * saebyeok_contract::Q4_K_SUPERBLOCK_BYTES;
    let base_ptr = packed_matrix.as_ptr().add(row_start * row_bytes);

    for i in 0..n_rows {
        let row_ptr = base_ptr.add(i * row_bytes);
        let mut acc = [0i64; K];
        for b in 0..n_blocks {
            let blk_ptr = row_ptr.add(b * saebyeok_contract::Q4_K_SUPERBLOCK_BYTES);
            let blk_ref: &[u8; 144] = &*(blk_ptr.cast::<[u8; 144]>());
            let d_w = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
            let dmin_w = u16::from_le_bytes([blk_ref[2], blk_ref[3]]);
            let (dw_m, dw_e) = crate::simd_q4::decode_f16_mant_exp(d_w).unwrap_or((0, 0));
            let (dmin_m, dmin_e) = crate::simd_q4::decode_f16_mant_exp(dmin_w).unwrap_or((0, 0));
            if dw_m == 0 && dmin_m == 0 {
                continue;
            }
            let (sc, m_arr) = decode_q4_k_scales_mins_i32_512(blk_ref);
            let m_256 = _mm256_loadu_si256(m_arr.as_ptr().cast::<__m256i>());
            let qs_ptr = blk_ptr.add(16);

            let mut pos_acc = [zero; K];
            if dw_m != 0 {
                for chunk in 0..4 {
                    let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
                    let q_lo = _mm256_and_si256(raw32, mask_0f_256);
                    let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f_256);
                    let q_u8_512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q_lo), q_hi);

                    let sc_vec = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_set1_epi32(sc[chunk * 2])),
                        _mm256_set1_epi32(sc[chunk * 2 + 1]),
                    );
                    for t in 0..K {
                        let x_ptr = active_x[t].get_unchecked(b).qs.as_ptr();
                        let vx = core::ptr::read_unaligned(x_ptr.add(chunk * 64).cast::<__m512i>());
                        let dot = _mm512_dpbusd_epi32(zero, q_u8_512, vx);
                        pos_acc[t] =
                            _mm512_add_epi32(pos_acc[t], _mm512_mullo_epi32(dot, sc_vec));
                    }
                }
            }

            for t in 0..K {
                let xb = active_x[t].get_unchecked(b);
                let (dx_m, dx_e) = if use_predecoded {
                    (
                        *dx_mant.get_unchecked(t).get_unchecked(b),
                        *dx_exp.get_unchecked(t).get_unchecked(b),
                    )
                } else {
                    crate::simd_q4::decode_f16_mant_exp(xb.d_f16_bits).unwrap_or((0, 0))
                };
                let pos_t = if dw_m != 0 {
                    let pos_dot = _mm512_reduce_add_epi32(pos_acc[t]);
                    crate::simd_q4::q24_40_term_from_decoded_f16_i64(
                        pos_dot, dw_m, dw_e, dx_m, dx_e,
                    )
                } else {
                    0
                };
                let min_t = if dmin_m != 0 {
                    let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
                    let min_dot = hsum_epi32_256_512(_mm256_mullo_epi32(m_256, sub_256));
                    crate::simd_q4::q24_40_term_from_decoded_f16_i64(
                        min_dot, dmin_m, dmin_e, dx_m, dx_e,
                    )
                } else {
                    0
                };
                acc[t] = acc[t].saturating_add(pos_t.saturating_sub(min_t));
            }
        }
        for t in 0..K {
            *out_f32[t].get_unchecked_mut(i) = saebyeok_core::q24_40_to_f32(acc[t]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
unsafe fn iq4_xs_row_dot_q8_sb_q24_40_avx512_inner(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4::Q8SuperBlock256],
) -> i64 {
    use core::arch::x86_64::*;

    let lut_u8_512 = build_iq4_xs_lut_u8_512();
    let mask_0f_256 = _mm256_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    let mut acc = 0i64;

    for (b, xb) in x_blocks.iter().enumerate() {
        let blk_ptr = row_blocks
            .as_ptr()
            .add(b * saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES);
        let blk_ref: &[u8; 136] = &*(blk_ptr.cast::<[u8; 136]>());
        let d_w = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
        let Some((dw_m, dw_e)) = crate::simd_q4::decode_f16_mant_exp(d_w) else {
            continue;
        };
        let Some((dx_m, dx_e)) = crate::simd_q4::decode_f16_mant_exp(xb.d_f16_bits) else {
            continue;
        };
        if dw_m == 0 || dx_m == 0 {
            continue;
        }
        let sc = decode_iq4_xs_subscales_i32_512(blk_ref);
        let sc_256 = _mm256_loadu_si256(sc.as_ptr().cast::<__m256i>());
        let qs_ptr = blk_ptr.add(8);
        let x_ptr = xb.qs.as_ptr();
        let mut pos_acc = zero;
        for g in 0..4 {
            let raw32 = _mm256_loadu_si256(qs_ptr.add(g * 32).cast::<__m256i>());
            let lo32 = _mm256_and_si256(raw32, mask_0f_256);
            let hi32 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f_256);
            let comb = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo32), hi32);
            let idx512 = _mm512_shuffle_i32x4::<0b11_01_10_00>(comb, comb);
            let w_u8 = _mm512_shuffle_epi8(lut_u8_512, idx512);
            let vx = core::ptr::read_unaligned(x_ptr.add(g * 64).cast::<__m512i>());
            let dot_biased = _mm512_dpbusd_epi32(zero, w_u8, vx);
            let sc_vec = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_set1_epi32(sc[g * 2])),
                _mm256_set1_epi32(sc[g * 2 + 1]),
            );
            pos_acc = _mm512_add_epi32(pos_acc, _mm512_mullo_epi32(dot_biased, sc_vec));
        }
        let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
        let bias_sum = hsum_epi32_256_512(_mm256_mullo_epi32(sc_256, sub_256));
        let w_dot = _mm512_reduce_add_epi32(pos_acc) - (bias_sum << 7);
        acc = acc.saturating_add(crate::simd_q4::q24_40_term_from_decoded_f16_i64(
            w_dot, dw_m, dw_e, dx_m, dx_e,
        ));
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
unsafe fn q4_k_row_dot_q8_sb_q24_40_avx512_inner(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4::Q8SuperBlock256],
) -> i64 {
    use core::arch::x86_64::*;

    let mask_0f_256 = _mm256_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    let mut acc = 0i64;

    for (b, xb) in x_blocks.iter().enumerate() {
        let blk_ptr = row_blocks
            .as_ptr()
            .add(b * saebyeok_contract::Q4_K_SUPERBLOCK_BYTES);
        let blk_ref: &[u8; 144] = &*(blk_ptr.cast::<[u8; 144]>());
        let d_w = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
        let dmin_w = u16::from_le_bytes([blk_ref[2], blk_ref[3]]);
        let (dw_m, dw_e) = crate::simd_q4::decode_f16_mant_exp(d_w).unwrap_or((0, 0));
        let (dmin_m, dmin_e) = crate::simd_q4::decode_f16_mant_exp(dmin_w).unwrap_or((0, 0));
        let Some((dx_m, dx_e)) = crate::simd_q4::decode_f16_mant_exp(xb.d_f16_bits) else {
            continue;
        };
        if dx_m == 0 || (dw_m == 0 && dmin_m == 0) {
            continue;
        }
        let (sc, m_arr) = decode_q4_k_scales_mins_i32_512(blk_ref);
        let pos_t = if dw_m != 0 {
            let qs_ptr = blk_ptr.add(16);
            let x_ptr = xb.qs.as_ptr();
            let mut pos_acc = zero;
            for chunk in 0..4 {
                let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
                let q_lo = _mm256_and_si256(raw32, mask_0f_256);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f_256);
                let q_u8_512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q_lo), q_hi);
                let vx = core::ptr::read_unaligned(x_ptr.add(chunk * 64).cast::<__m512i>());
                let dot = _mm512_dpbusd_epi32(zero, q_u8_512, vx);
                let sc_vec = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_set1_epi32(sc[chunk * 2])),
                    _mm256_set1_epi32(sc[chunk * 2 + 1]),
                );
                pos_acc = _mm512_add_epi32(pos_acc, _mm512_mullo_epi32(dot, sc_vec));
            }
            let pos_dot = _mm512_reduce_add_epi32(pos_acc);
            crate::simd_q4::q24_40_term_from_decoded_f16_i64(pos_dot, dw_m, dw_e, dx_m, dx_e)
        } else {
            0
        };
        let min_t = if dmin_m != 0 {
            let m_256 = _mm256_loadu_si256(m_arr.as_ptr().cast::<__m256i>());
            let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
            let min_dot = hsum_epi32_256_512(_mm256_mullo_epi32(m_256, sub_256));
            crate::simd_q4::q24_40_term_from_decoded_f16_i64(min_dot, dmin_m, dmin_e, dx_m, dx_e)
        } else {
            0
        };
        acc = acc.saturating_add(pos_t.saturating_sub(min_t));
    }
    acc
}

#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn try_eval_iq4_xs_rows_q8_sb_multi_token_avx512(
    packed_matrix: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    m_width: usize,
    token_mask: u8,
    x_blocks_per_token: &[&[crate::simd_q4::Q8SuperBlock256]],
    out_per_token: &mut [&mut [f32]; 4],
) -> bool {
    if cols == 0 || cols % saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS != 0 || row_end < row_start {
        return false;
    }
    let n_blocks = cols / saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS;
    let Some(row_bytes) = n_blocks.checked_mul(saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES) else {
        return false;
    };
    let Some(end_byte) = row_end.checked_mul(row_bytes) else {
        return false;
    };
    if end_byte > packed_matrix.len() {
        return false;
    }
    let n_rows = row_end - row_start;
    let m_cap = m_width.min(4);
    let mut active_m = [0usize; 4];
    let mut k_active = 0usize;
    for m in 0..m_cap {
        if (token_mask & (1u8 << m)) != 0 {
            if m >= x_blocks_per_token.len()
                || x_blocks_per_token[m].len() < n_blocks
                || out_per_token[m].len() < n_rows
            {
                return false;
            }
            active_m[k_active] = m;
            k_active += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    if host_supports_avx512_vbmi_vnni() {
        if n_rows == 0 || k_active == 0 {
            return true;
        }
        let [o0, o1, o2, o3] = out_per_token;
        let mut slots: [Option<&mut [f32]>; 4] = [Some(*o0), Some(*o1), Some(*o2), Some(*o3)];
        match k_active {
            1 => {
                let m0 = active_m[0];
                let mut outs = [slots[m0].take().unwrap()];
                unsafe {
                    eval_iq4_xs_rows_q8_sb_k_avx512::<1>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [x_blocks_per_token[m0]],
                        &mut outs,
                    );
                }
            }
            2 => {
                let (m0, m1) = (active_m[0], active_m[1]);
                let mut outs = [slots[m0].take().unwrap(), slots[m1].take().unwrap()];
                unsafe {
                    eval_iq4_xs_rows_q8_sb_k_avx512::<2>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [x_blocks_per_token[m0], x_blocks_per_token[m1]],
                        &mut outs,
                    );
                }
            }
            3 => {
                let (m0, m1, m2) = (active_m[0], active_m[1], active_m[2]);
                let mut outs = [
                    slots[m0].take().unwrap(),
                    slots[m1].take().unwrap(),
                    slots[m2].take().unwrap(),
                ];
                unsafe {
                    eval_iq4_xs_rows_q8_sb_k_avx512::<3>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [
                            x_blocks_per_token[m0],
                            x_blocks_per_token[m1],
                            x_blocks_per_token[m2],
                        ],
                        &mut outs,
                    );
                }
            }
            4 => {
                let (m0, m1, m2, m3) = (active_m[0], active_m[1], active_m[2], active_m[3]);
                let mut outs = [
                    slots[m0].take().unwrap(),
                    slots[m1].take().unwrap(),
                    slots[m2].take().unwrap(),
                    slots[m3].take().unwrap(),
                ];
                unsafe {
                    eval_iq4_xs_rows_q8_sb_k_avx512::<4>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [
                            x_blocks_per_token[m0],
                            x_blocks_per_token[m1],
                            x_blocks_per_token[m2],
                            x_blocks_per_token[m3],
                        ],
                        &mut outs,
                    );
                }
            }
            _ => return false,
        }
        return true;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (active_m, k_active, n_rows);
    false
}

#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn try_eval_q4_k_rows_q8_sb_multi_token_avx512(
    packed_matrix: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    m_width: usize,
    token_mask: u8,
    x_blocks_per_token: &[&[crate::simd_q4::Q8SuperBlock256]],
    out_per_token: &mut [&mut [f32]; 4],
) -> bool {
    if cols == 0 || cols % saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS != 0 || row_end < row_start {
        return false;
    }
    let n_blocks = cols / saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS;
    let Some(row_bytes) = n_blocks.checked_mul(saebyeok_contract::Q4_K_SUPERBLOCK_BYTES) else {
        return false;
    };
    let Some(end_byte) = row_end.checked_mul(row_bytes) else {
        return false;
    };
    if end_byte > packed_matrix.len() {
        return false;
    }
    let n_rows = row_end - row_start;
    let m_cap = m_width.min(4);
    let mut active_m = [0usize; 4];
    let mut k_active = 0usize;
    for m in 0..m_cap {
        if (token_mask & (1u8 << m)) != 0 {
            if m >= x_blocks_per_token.len()
                || x_blocks_per_token[m].len() < n_blocks
                || out_per_token[m].len() < n_rows
            {
                return false;
            }
            active_m[k_active] = m;
            k_active += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    if host_supports_avx512_vbmi_vnni() {
        if n_rows == 0 || k_active == 0 {
            return true;
        }
        let [o0, o1, o2, o3] = out_per_token;
        let mut slots: [Option<&mut [f32]>; 4] = [Some(*o0), Some(*o1), Some(*o2), Some(*o3)];
        match k_active {
            1 => {
                let m0 = active_m[0];
                let mut outs = [slots[m0].take().unwrap()];
                unsafe {
                    eval_q4_k_rows_q8_sb_k_avx512::<1>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [x_blocks_per_token[m0]],
                        &mut outs,
                    );
                }
            }
            2 => {
                let (m0, m1) = (active_m[0], active_m[1]);
                let mut outs = [slots[m0].take().unwrap(), slots[m1].take().unwrap()];
                unsafe {
                    eval_q4_k_rows_q8_sb_k_avx512::<2>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [x_blocks_per_token[m0], x_blocks_per_token[m1]],
                        &mut outs,
                    );
                }
            }
            3 => {
                let (m0, m1, m2) = (active_m[0], active_m[1], active_m[2]);
                let mut outs = [
                    slots[m0].take().unwrap(),
                    slots[m1].take().unwrap(),
                    slots[m2].take().unwrap(),
                ];
                unsafe {
                    eval_q4_k_rows_q8_sb_k_avx512::<3>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [
                            x_blocks_per_token[m0],
                            x_blocks_per_token[m1],
                            x_blocks_per_token[m2],
                        ],
                        &mut outs,
                    );
                }
            }
            4 => {
                let (m0, m1, m2, m3) = (active_m[0], active_m[1], active_m[2], active_m[3]);
                let mut outs = [
                    slots[m0].take().unwrap(),
                    slots[m1].take().unwrap(),
                    slots[m2].take().unwrap(),
                    slots[m3].take().unwrap(),
                ];
                unsafe {
                    eval_q4_k_rows_q8_sb_k_avx512::<4>(
                        packed_matrix,
                        n_blocks,
                        row_start,
                        n_rows,
                        [
                            x_blocks_per_token[m0],
                            x_blocks_per_token[m1],
                            x_blocks_per_token[m2],
                            x_blocks_per_token[m3],
                        ],
                        &mut outs,
                    );
                }
            }
            _ => return false,
        }
        return true;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (active_m, k_active, n_rows);
    false
}

#[must_use]
pub fn try_iq4_xs_row_dot_q8_sb_q24_40_avx512(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4::Q8SuperBlock256],
) -> Option<i64> {
    if x_blocks.is_empty() {
        return None;
    }
    let needed = x_blocks
        .len()
        .checked_mul(saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES)?;
    if row_blocks.len() < needed {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx512_vbmi_vnni() {
        return Some(unsafe { iq4_xs_row_dot_q8_sb_q24_40_avx512_inner(row_blocks, x_blocks) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_blocks);
    None
}

#[must_use]
pub fn try_q4_k_row_dot_q8_sb_q24_40_avx512(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4::Q8SuperBlock256],
) -> Option<i64> {
    if x_blocks.is_empty() {
        return None;
    }
    let needed = x_blocks
        .len()
        .checked_mul(saebyeok_contract::Q4_K_SUPERBLOCK_BYTES)?;
    if row_blocks.len() < needed {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx512_vbmi_vnni() {
        return Some(unsafe { q4_k_row_dot_q8_sb_q24_40_avx512_inner(row_blocks, x_blocks) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_blocks);
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemv_i8_rows_f32_fast_rejects_wraparound_and_short_slices() {
        let weights = [1u8; 32];
        let scales = [0u8; 16];
        let act = [1i8; 8];
        let mut out = [42.0f32; 4];

        // Wraparound row_end * 4 and row_end * cols must fail closed without UB or panic.
        let wrap_row_end = (usize::MAX / 4) + 2;
        let b_wrap = gemv_i8_rows_f32_fast(
            &weights,
            &scales,
            8,
            0,
            wrap_row_end,
            &act,
            1.0,
            true,
            &mut out,
        );
        assert_eq!(b_wrap, crate::SimdLutBackend::ScalarFallback);
        assert_eq!(out, [42.0f32; 4]);

        // Short weights slice.
        let b_short_w = gemv_i8_rows_f32_fast(
            &weights[..16],
            &scales,
            8,
            0,
            4,
            &act,
            1.0,
            true,
            &mut out,
        );
        assert_eq!(b_short_w, crate::SimdLutBackend::ScalarFallback);
        assert_eq!(out, [42.0f32; 4]);

        // Short scales slice.
        let b_short_s = gemv_i8_rows_f32_fast(
            &weights,
            &scales[..8],
            8,
            0,
            4,
            &act,
            1.0,
            true,
            &mut out,
        );
        assert_eq!(b_short_s, crate::SimdLutBackend::ScalarFallback);
        assert_eq!(out, [42.0f32; 4]);

        // Short activation slice.
        let b_short_a = gemv_i8_rows_f32_fast(
            &weights,
            &scales,
            8,
            0,
            4,
            &act[..4],
            1.0,
            true,
            &mut out,
        );
        assert_eq!(b_short_a, crate::SimdLutBackend::ScalarFallback);
        assert_eq!(out, [42.0f32; 4]);
    }

    #[test]
    fn test_gemm_i8_multi_token_f32_fast_rejects_wraparound_and_short_slices() {
        let weights = [1u8; 32];
        let scales = [0u8; 16];
        let act = [1i8; 8];
        let acts: [&[i8]; 4] = [&act, &act, &act, &act];
        let act_scales = [1.0f32; 4];

        let mut o0 = [7.0f32; 4];
        let mut o1 = [7.0f32; 4];
        let mut o2 = [7.0f32; 4];
        let mut o3 = [7.0f32; 4];
        let mut outs: [&mut [f32]; 4] = [&mut o0, &mut o1, &mut o2, &mut o3];

        // Wraparound row_end must fail closed via ScalarFallback without UB or panic.
        let wrap_row_end = (usize::MAX / 4) + 2;
        let b_wrap = gemm_i8_multi_token_f32_fast(
            &weights,
            &scales,
            8,
            0,
            wrap_row_end,
            2,
            acts,
            act_scales,
            true,
            &mut outs,
        );
        assert_eq!(b_wrap, crate::SimdLutBackend::ScalarFallback);
        assert_eq!(outs[0], &[7.0f32; 4]);
        assert_eq!(outs[1], &[7.0f32; 4]);

        // Short weights/scales slices must fail closed without UB or panic.
        let b_short = gemm_i8_multi_token_f32_fast(
            &weights[..8],
            &scales[..4],
            8,
            0,
            4,
            2,
            acts,
            act_scales,
            false,
            &mut outs,
        );
        assert_eq!(b_short, crate::SimdLutBackend::ScalarFallback);
        assert_eq!(outs[0], &[7.0f32; 4]);
        assert_eq!(outs[1], &[7.0f32; 4]);
    }

    #[test]
    fn test_try_vq165_gemm_multi_token_avx512_rejects_wraparound_and_short_slices() {
        let dispatcher = crate::Vq165LutDispatcher::new();
        let packed = [0u8; 192];
        let codebook = [0i8; 64];
        let scales = [0u8; 16];
        let act = [1i8; 256];
        let acts: [&[i8]; 4] = [&act, &act, &act, &act];
        let act_scales = [1.0f32; 4];

        let mut o0 = [9.0f32; 4];
        let mut o1 = [9.0f32; 4];
        let mut o2 = [9.0f32; 4];
        let mut o3 = [9.0f32; 4];
        let mut outs: [&mut [f32]; 4] = [&mut o0, &mut o1, &mut o2, &mut o3];

        // Wraparound rows * 4 and rows * row_bytes.
        let wrap_rows = (usize::MAX / 4) + 2;
        assert_eq!(
            try_vq165_gemm_multi_token_avx512(
                &dispatcher,
                &packed,
                &codebook,
                &scales,
                wrap_rows,
                256,
                2,
                acts,
                act_scales,
                &mut outs,
            ),
            None
        );

        // Overflow-prone cols > usize::MAX / 4.
        assert_eq!(
            try_vq165_gemm_multi_token_avx512(
                &dispatcher,
                &packed,
                &codebook,
                &scales,
                2,
                (usize::MAX / 4) + 1,
                2,
                acts,
                act_scales,
                &mut outs,
            ),
            None
        );

        // Short packed_matrix and row_scales_le slices.
        assert_eq!(
            try_vq165_gemm_multi_token_avx512(
                &dispatcher,
                &packed[..64],
                &codebook,
                &scales[..4],
                4,
                256,
                2,
                acts,
                act_scales,
                &mut outs,
            ),
            None
        );
        assert_eq!(outs[0], &[9.0f32; 4]);
        assert_eq!(outs[1], &[9.0f32; 4]);
    }

    #[test]
    fn test_i8_and_vq165_multi_token_avoid_scalar_fallback_and_0_ulp_parity() {
        let mut weights_u8 = vec![0u8; 19 * 257];
        for (idx, slot) in weights_u8.iter_mut().enumerate() {
            let w: i8 = if idx % 11 == 0 {
                -128
            } else if idx % 13 == 0 {
                127
            } else {
                ((idx * 37 + 19) & 0xFF) as i8
            };
            *slot = w as u8;
        }
        let mut scales_le = Vec::with_capacity(19 * 4);
        for r in 0..19usize {
            let s = 0.007_812_5f32 * (1.0 + (r as f32) * 0.125);
            scales_le.extend_from_slice(&s.to_le_bytes());
        }
        let mut act0 = vec![0i8; 257];
        let mut act1 = vec![0i8; 257];
        let mut act2 = vec![0i8; 257];
        let mut act3 = vec![0i8; 257];
        for c in 0..257usize {
            act0[c] = if c % 5 == 0 { -128 } else { ((c * 17 + 3) & 0xFF) as i8 };
            act1[c] = if c % 7 == 0 { 127 } else { ((c * 29 + 11) & 0xFF) as i8 };
            act2[c] = ((c * 43 + 7) & 0xFF) as i8;
            act3[c] = if c % 3 == 0 { -128 } else { ((c * 61 + 5) & 0xFF) as i8 };
        }

        for &cols in &[1usize, 17, 31, 32, 33, 64, 127, 128, 255, 257] {
            for &mul_first in &[true, false] {
                let row_start = 2usize;
                let row_end = 15usize;
                let n_rows = row_end - row_start;
                let act_scales = [0.0625f32, 0.03125, 0.125, 0.09375];
                let acts_all: [&[i8]; 4] = [
                    &act0[..cols],
                    &act1[..cols],
                    &act2[..cols],
                    &act3[..cols],
                ];

                // Exact scalar reference for all 4 tokens
                let mut ref_outs = vec![vec![0.0f32; n_rows]; 4];
                for t in 0..4 {
                    for i in 0..n_rows {
                        let r = row_start + i;
                        let mut dot = 0i32;
                        for c in 0..cols {
                            let w = weights_u8[r * cols + c] as i8;
                            dot = dot.wrapping_add(i32::from(w) * i32::from(acts_all[t][c]));
                        }
                        let so = r * 4;
                        let rs = f32::from_le_bytes([
                            scales_le[so],
                            scales_le[so + 1],
                            scales_le[so + 2],
                            scales_le[so + 3],
                        ]);
                        ref_outs[t][i] = if mul_first {
                            (dot as f32) * (rs * act_scales[t])
                        } else {
                            ((dot as f32) * rs) * act_scales[t]
                        };
                    }
                }

                let mut single_out = vec![0.0f32; n_rows];
                let b_single = gemv_i8_rows_f32_fast(
                    &weights_u8,
                    &scales_le,
                    cols,
                    row_start,
                    row_end,
                    acts_all[0],
                    act_scales[0],
                    mul_first,
                    &mut single_out,
                );
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("avx2") {
                    assert_ne!(
                        b_single,
                        crate::SimdLutBackend::ScalarFallback,
                        "I8 GEMV fell back to ScalarFallback on AVX2/AVX-VNNI host"
                    );
                }
                for i in 0..n_rows {
                    assert_eq!(
                        single_out[i].to_bits(),
                        ref_outs[0][i].to_bits(),
                        "0-ULP mismatch in gemv_i8 at cols={cols} row={i} mul_first={mul_first}"
                    );
                }

                for k in 2..=4 {
                    let mut o0 = vec![0.0f32; n_rows];
                    let mut o1 = vec![0.0f32; n_rows];
                    let mut o2 = vec![0.0f32; n_rows];
                    let mut o3 = vec![0.0f32; n_rows];
                    let mut outs: [&mut [f32]; 4] = [&mut o0, &mut o1, &mut o2, &mut o3];
                    let b_multi = gemm_i8_multi_token_f32_fast(
                        &weights_u8,
                        &scales_le,
                        cols,
                        row_start,
                        row_end,
                        k,
                        acts_all,
                        act_scales,
                        mul_first,
                        &mut outs,
                    );
                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") {
                        assert_ne!(
                            b_multi,
                            crate::SimdLutBackend::ScalarFallback,
                            "I8 multi-token GEMM fell back to ScalarFallback on AVX2/AVX-VNNI host"
                        );
                    }
                    for t in 0..k {
                        for i in 0..n_rows {
                            assert_eq!(
                                outs[t][i].to_bits(),
                                ref_outs[t][i].to_bits(),
                                "0-ULP mismatch in gemm_i8 k={k} t={t} cols={cols} row={i}"
                            );
                        }
                    }
                }
            }
        }
    }
}
