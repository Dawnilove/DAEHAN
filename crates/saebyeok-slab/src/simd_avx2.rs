// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Quarantined `x86_64` `AVX2` overflow-safe `i16`-split 1.58-bit ternary LUT kernels
//! and Safe Baseline Fallback circuit-breaker (`[N2]`, `[Major-3a]`).
//!
//! `unsafe` is strictly isolated to this module (and `aligned_arena.rs`).

#![allow(unsafe_code)]

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use saebyeok_contract::crc32c;
use saebyeok_core::{
    decode_trit_code, encode_trit, ternary_dot_packed_i32, vq165_dot_packed_scalar_i32,
    vq165_gemv_scalar_f32, vq165_packed_row_bytes, VQ165_BLOCK_BYTES, VQ165_BLOCK_WEIGHTS,
};

use crate::simd_avx512::host_supports_avx512_vbmi_vnni;
#[cfg(target_arch = "x86_64")]
use crate::simd_avx512::{vq165_dot_packed_avx512, vq165_gemv_avx512};

/// Required SIMD alignment (bytes) enforced by the checked AVX2 fast path.
pub const AVX2_SLICE_ALIGN_BYTES: usize = 32;

/// Runtime CPUID check verifying `AVX2` support (`x86` / `x86_64`).
#[must_use]
pub fn host_supports_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

/// Runtime CPUID check verifying `AVX2 + AVX-VNNI` (`{vex} vpdpbusd`, `_mm256_dpbusd_avx_epi32`)
/// on `x86_64` (e.g. `i7-13700K` Raptor Cove).
#[must_use]
pub fn host_supports_avx2_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_epi32(v: core::arch::x86_64::__m256i) -> i32 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let s128 = _mm_add_epi32(lo, hi);
    let sh1 = _mm_shuffle_epi32::<0b01_00_11_10>(s128);
    let s64 = _mm_add_epi32(s128, sh1);
    let sh2 = _mm_shuffle_epi32::<0b00_00_00_01>(s64);
    _mm_cvtsi128_si32(_mm_add_epi32(s64, sh2))
}

/// Horizontal signed `i8 -> i32` vector sum using `AVX-VNNI` `{vex} vpdpbusd(1u8, x_i8)`.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
pub(crate) unsafe fn sum_i8_slice_avx2_vnni(xs: &[i8]) -> i32 {
    use core::arch::x86_64::*;

    let ones_u8 = _mm256_set1_epi8(1);
    let mut acc = _mm256_setzero_si256();
    let mut off = 0usize;
    let ptr = xs.as_ptr();
    while off + 32 <= xs.len() {
        let vx = _mm256_loadu_si256(ptr.add(off).cast::<__m256i>());
        acc = _mm256_dpbusd_avx_epi32(acc, ones_u8, vx);
        off += 32;
    }
    let mut total = hsum256_epi32(acc);
    while off < xs.len() {
        total = total.wrapping_add(i32::from(*ptr.add(off)));
        off += 1;
    }
    total
}

/// Number of tiled packed bytes required for a `(rows, cols)` ternary matrix
/// (`32`-row blocks x `ceil(cols / 4)` column groups x `32` bytes).
#[must_use]
pub const fn packed_gemv_tiled_len(rows: usize, cols: usize) -> usize {
    let row_blocks = rows.div_ceil(32);
    let col_groups = cols.div_ceil(4);
    row_blocks * col_groups * 32
}

/// Scratch buffer length (bytes) required by the zero-alloc `i16`-split 2-weight LUT GEMV.
#[must_use]
pub const fn lut_scratch_len(cols: usize) -> usize {
    cols.div_ceil(4) * 2 * 32
}

/// Pack a row-major `rows x cols` trit matrix (`{-1, 0, +1}`) into the `32`-row-tiled
/// 4-trit/byte format consumed by `gemv_tiled_checked` (zero heap allocation).
pub fn pack_gemv_tiled_into(weights_row_major: &[i8], rows: usize, cols: usize, out: &mut [u8]) {
    let needed = packed_gemv_tiled_len(rows, cols);
    assert!(
        weights_row_major.len() >= rows.saturating_mul(cols),
        "weights_row_major too small"
    );
    assert!(out.len() >= needed, "tiled output buffer too small");
    out[..needed].fill(0);

    let row_blocks = rows.div_ceil(32);
    let col_groups = cols.div_ceil(4);

    for rb in 0..row_blocks {
        for cg in 0..col_groups {
            let block_base = (rb * col_groups + cg) * 32;
            let c_base = cg * 4;
            for r_off in 0..32 {
                let r = rb * 32 + r_off;
                if r >= rows {
                    continue;
                }
                let row_start = r * cols;
                let mut packed = 0u8;
                for j in 0..4 {
                    let c = c_base + j;
                    if c < cols {
                        packed |= encode_trit(weights_row_major[row_start + c]) << (2 * j);
                    }
                }
                out[block_base + r_off] = packed;
            }
        }
    }
}

/// Build the overflow-safe `i16`-split 2-weight LUT tables (`lut_lo`, `lut_hi`) for `activations_i8`.
///
/// Each 2-trit nibble `nib = (c1 << 2) | c0` spans `[-256, +256]`, which NEVER overflows `i16`
/// (unlike signed `i8` which overflows on `[-512, +508]`). Reserved code `0b11` maps to `0`.
#[inline]
pub fn build_i16_split_luts(activations_i8: &[i8], cols: usize, lut_scratch: &mut [u8]) {
    let col_groups = cols.div_ceil(4);
    let total_pairs = col_groups * 2;
    assert!(
        lut_scratch.len() >= total_pairs * 32,
        "lut_scratch too small"
    );

    for pair_idx in 0..total_pairs {
        let c0 = pair_idx * 2;
        let c1 = c0 + 1;
        let x0: i16 = if c0 < cols {
            i16::from(activations_i8[c0])
        } else {
            0
        };
        let x1: i16 = if c1 < cols {
            i16::from(activations_i8[c1])
        } else {
            0
        };

        // 4-bit nibble index = (code1 << 2) | code0, with 0b11 -> 0 deterministically.
        let s: [i16; 16] = [
            0,        // 00_00:  0,  0
            x0,       // 00_01: +1,  0
            -x0,      // 00_10: -1,  0
            0,        // 00_11:  0,  0 (0b11 normalized)
            x1,       // 01_00:  0, +1
            x0 + x1,  // 01_01: +1, +1
            -x0 + x1, // 01_10: -1, +1
            x1,       // 01_11:  0, +1
            -x1,      // 10_00:  0, -1
            x0 - x1,  // 10_01: +1, -1
            -x0 - x1, // 10_10: -1, -1
            -x1,      // 10_11:  0, -1
            0,        // 11_00:  0,  0
            x0,       // 11_01: +1,  0
            -x0,      // 11_10: -1,  0
            0,        // 11_11:  0,  0
        ];

        let base = pair_idx * 32;
        for nib in 0..16 {
            let bits = s[nib] as u16;
            lut_scratch[base + nib] = (bits & 0x00FF) as u8;
            lut_scratch[base + 16 + nib] = (bits >> 8) as u8;
        }
    }
}

/// Zero-allocation scalar reference GEMV on the `32`-row-tiled weight layout (`0b11 -> 0`).
pub fn gemv_tiled_scalar_i32(
    packed_tiled: &[u8],
    activations_i8: &[i8],
    rows: usize,
    cols: usize,
    out: &mut [i32],
) {
    let row_blocks = rows.div_ceil(32);
    let col_groups = cols.div_ceil(4);
    let max_rows = rows.min(out.len());
    out[..max_rows].fill(0);
    let max_cols = cols.min(activations_i8.len());

    for rb in 0..row_blocks {
        let r_start = rb * 32;
        let r_count = (max_rows.saturating_sub(r_start)).min(32);
        if r_count == 0 {
            break;
        }
        for cg in 0..col_groups {
            let blk_off = (rb * col_groups + cg) * 32;
            if blk_off + 32 > packed_tiled.len() {
                break;
            }
            let c0 = cg * 4;
            let x0 = if c0 < max_cols { i32::from(activations_i8[c0]) } else { 0 };
            let x1 = if c0 + 1 < max_cols { i32::from(activations_i8[c0 + 1]) } else { 0 };
            let x2 = if c0 + 2 < max_cols { i32::from(activations_i8[c0 + 2]) } else { 0 };
            let x3 = if c0 + 3 < max_cols { i32::from(activations_i8[c0 + 3]) } else { 0 };

            for r_off in 0..r_count {
                let b = packed_tiled[blk_off + r_off];
                let w0 = i32::from(decode_trit_code(b));
                let w1 = i32::from(decode_trit_code(b >> 2));
                let w2 = i32::from(decode_trit_code(b >> 4));
                let w3 = i32::from(decode_trit_code(b >> 6));
                let sum = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
                out[r_start + r_off] = out[r_start + r_off].wrapping_add(sum);
            }
        }
    }
}

/// Real `x86_64` `AVX2` overflow-safe single-vector 1.58-bit ternary dot product.
///
/// Uses `vpshufb` 2-bit trit decoding (`0b11 -> 0`) + `_mm256_cvtepi8_epi16` widening +
/// `_mm256_madd_epi16` direct `i32` accumulation so `w = -1, x = -128 -> +128` never overflows.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn ternary_dot_packed_avx2(packed_weights: &[u8], activations_i8: &[i8]) -> i32 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    let max_elems = packed_weights.len().saturating_mul(4);
    let len = activations_i8.len().min(max_elems);
    if len == 0 {
        return 0;
    }

    let w_base = packed_weights.as_ptr();
    let x_base = activations_i8.as_ptr();

    let mask_03 = _mm256_set1_epi8(0x03);
    // 4-entry trit decode LUT in both 128-bit lanes: 0b00->0, 0b01->+1, 0b10->-1, 0b11->0.
    let trit_lut = _mm256_setr_epi8(
        0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    );

    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut idx = 0usize;

    // 128 elements (32 packed weight bytes) per loop iteration.
    while idx + 128 <= len {
        let p = _mm256_loadu_si256(w_base.add(idx >> 2) as *const __m256i);

        let t0 = _mm256_and_si256(p, mask_03);
        let t1 = _mm256_and_si256(_mm256_srli_epi16::<2>(p), mask_03);
        let t2 = _mm256_and_si256(_mm256_srli_epi16::<4>(p), mask_03);
        let t3 = _mm256_and_si256(_mm256_srli_epi16::<6>(p), mask_03);

        let w0 = _mm256_shuffle_epi8(trit_lut, t0);
        let w1 = _mm256_shuffle_epi8(trit_lut, t1);
        let w2 = _mm256_shuffle_epi8(trit_lut, t2);
        let w3 = _mm256_shuffle_epi8(trit_lut, t3);

        let lo01 = _mm256_unpacklo_epi8(w0, w1);
        let hi01 = _mm256_unpackhi_epi8(w0, w1);
        let lo23 = _mm256_unpacklo_epi8(w2, w3);
        let hi23 = _mm256_unpackhi_epi8(w2, w3);

        // Lane 0: 0..16, 16..32, 32..48, 48..64; Lane 1: 64..80, 80..96, 96..112, 112..128.
        let q0 = _mm256_unpacklo_epi16(lo01, lo23);
        let q1 = _mm256_unpackhi_epi16(lo01, lo23);
        let q2 = _mm256_unpacklo_epi16(hi01, hi23);
        let q3 = _mm256_unpackhi_epi16(hi01, hi23);

        let xp = x_base.add(idx);

        // Lower 64 elements
        let w_00 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q0));
        let x_00 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w_00, x_00));

        let w_16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q1));
        let x_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16) as *const __m128i));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w_16, x_16));

        let w_32 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q2));
        let x_32 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(32) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w_32, x_32));

        let w_48 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(q3));
        let x_48 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(48) as *const __m128i));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w_48, x_48));

        // Upper 64 elements
        let w_64 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(q0));
        let x_64 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(64) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w_64, x_64));

        let w_80 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(q1));
        let x_80 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(80) as *const __m128i));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w_80, x_80));

        let w_96 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(q2));
        let x_96 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(96) as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w_96, x_96));

        let w_112 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(q3));
        let x_112 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(112) as *const __m128i));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w_112, x_112));

        idx += 128;
    }

    // 32-element (8 packed bytes) medium-tail AVX2 loop.
    let mask_03_128 = _mm_set1_epi8(0x03);
    let trit_lut_128 = _mm_setr_epi8(0, 1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    while idx + 32 <= len {
        let raw64 = core::ptr::read_unaligned(w_base.add(idx >> 2) as *const i64);
        let p = _mm_cvtsi64_si128(raw64);

        let t0 = _mm_and_si128(p, mask_03_128);
        let t1 = _mm_and_si128(_mm_srli_epi16::<2>(p), mask_03_128);
        let t2 = _mm_and_si128(_mm_srli_epi16::<4>(p), mask_03_128);
        let t3 = _mm_and_si128(_mm_srli_epi16::<6>(p), mask_03_128);

        let w0 = _mm_shuffle_epi8(trit_lut_128, t0);
        let w1 = _mm_shuffle_epi8(trit_lut_128, t1);
        let w2 = _mm_shuffle_epi8(trit_lut_128, t2);
        let w3 = _mm_shuffle_epi8(trit_lut_128, t3);

        let lo01 = _mm_unpacklo_epi8(w0, w1);
        let lo23 = _mm_unpacklo_epi8(w2, w3);
        let q0 = _mm_unpacklo_epi16(lo01, lo23);
        let q1 = _mm_unpackhi_epi16(lo01, lo23);

        let xp = x_base.add(idx);
        let w_a = _mm256_cvtepi8_epi16(q0);
        let x_a = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp as *const __m128i));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(w_a, x_a));

        let w_b = _mm256_cvtepi8_epi16(q1);
        let x_b = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16) as *const __m128i));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(w_b, x_b));

        idx += 32;
    }

    // Horizontal reduction of acc0 + acc1 -> scalar i32.
    let sum256 = _mm256_add_epi32(acc0, acc1);
    let lo128 = _mm256_castsi256_si128(sum256);
    let hi128 = _mm256_extracti128_si256::<1>(sum256);
    let sum128 = _mm_add_epi32(lo128, hi128);
    let shuf = _mm_shuffle_epi32::<0b01_00_11_10>(sum128);
    let sum64 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32::<0b00_00_00_01>(sum64);
    let sum32 = _mm_add_epi32(sum64, shuf2);
    let mut total = _mm_cvtsi128_si32(sum32);

    // Exact non-32-multiple tail handled via scalar reference.
    if idx < len {
        total = total.wrapping_add(ternary_dot_packed_i32(
            &packed_weights[idx >> 2..],
            &activations_i8[idx..len],
        ));
    }
    total
}

/// Bit-exact `x86_64` `AVX-VNNI` (`{vex} vpdpbusd`) single-vector 1.58-bit ternary dot product.
///
/// Uses `+1`-biased unsigned trit LUT (`w + 1 in {0, 1, 2}`, reserved `0b11 -> 1`) so 128 ternary
/// MACs execute in 4 `_mm256_dpbusd_avx_epi32` instructions without widening, then subtracts
/// `sum(x)` for `max_i32_diff == 0` bit-exact equivalence.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn ternary_dot_packed_avx2_vnni(packed_weights: &[u8], activations_i8: &[i8]) -> i32 {
    use core::arch::x86_64::*;

    let max_elems = packed_weights.len().saturating_mul(4);
    let len = activations_i8.len().min(max_elems);
    if len == 0 {
        return 0;
    }

    let simd_len = len & !127;
    let mut total = 0i32;
    if simd_len > 0 {
        let w_base = packed_weights.as_ptr();
        let x_base = activations_i8.as_ptr();
        let mask_03 = _mm256_set1_epi8(0x03);
        // +1-biased unsigned trit decode LUT: 0b00->1, 0b01->2, 0b10->0, 0b11->1.
        let trit_lut_u8 = _mm256_setr_epi8(
            1, 2, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 2, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        );
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut idx = 0usize;

        while idx + 128 <= simd_len {
            let p = _mm256_loadu_si256(w_base.add(idx >> 2).cast::<__m256i>());
            let t0 = _mm256_and_si256(p, mask_03);
            let t1 = _mm256_and_si256(_mm256_srli_epi16::<2>(p), mask_03);
            let t2 = _mm256_and_si256(_mm256_srli_epi16::<4>(p), mask_03);
            let t3 = _mm256_and_si256(_mm256_srli_epi16::<6>(p), mask_03);

            let w0 = _mm256_shuffle_epi8(trit_lut_u8, t0);
            let w1 = _mm256_shuffle_epi8(trit_lut_u8, t1);
            let w2 = _mm256_shuffle_epi8(trit_lut_u8, t2);
            let w3 = _mm256_shuffle_epi8(trit_lut_u8, t3);

            let lo01 = _mm256_unpacklo_epi8(w0, w1);
            let hi01 = _mm256_unpackhi_epi8(w0, w1);
            let lo23 = _mm256_unpacklo_epi8(w2, w3);
            let hi23 = _mm256_unpackhi_epi8(w2, w3);

            let q0 = _mm256_unpacklo_epi16(lo01, lo23);
            let q1 = _mm256_unpackhi_epi16(lo01, lo23);
            let q2 = _mm256_unpacklo_epi16(hi01, hi23);
            let q3 = _mm256_unpackhi_epi16(hi01, hi23);

            let u0 = _mm256_permute2x128_si256::<0x20>(q0, q1);
            let u1 = _mm256_permute2x128_si256::<0x20>(q2, q3);
            let u2 = _mm256_permute2x128_si256::<0x31>(q0, q1);
            let u3 = _mm256_permute2x128_si256::<0x31>(q2, q3);

            let xp = x_base.add(idx);
            acc0 = _mm256_dpbusd_avx_epi32(acc0, u0, _mm256_loadu_si256(xp.cast::<__m256i>()));
            acc1 = _mm256_dpbusd_avx_epi32(acc1, u1, _mm256_loadu_si256(xp.add(32).cast::<__m256i>()));
            acc0 = _mm256_dpbusd_avx_epi32(acc0, u2, _mm256_loadu_si256(xp.add(64).cast::<__m256i>()));
            acc1 = _mm256_dpbusd_avx_epi32(acc1, u3, _mm256_loadu_si256(xp.add(96).cast::<__m256i>()));

            idx += 128;
        }
        let biased = hsum256_epi32(_mm256_add_epi32(acc0, acc1));
        let sum_x = sum_i8_slice_avx2_vnni(&activations_i8[..simd_len]);
        total = biased.wrapping_sub(sum_x);
    }

    if simd_len < len {
        total = total.wrapping_add(ternary_dot_packed_avx2(
            &packed_weights[simd_len >> 2..],
            &activations_i8[simd_len..len],
        ));
    }
    total
}

/// Real `x86_64` `AVX2` overflow-safe `i16`-split `vpshufb` 1.58-bit ternary LUT GEMV.
///
/// Splits each 4-weight byte into two 2-weight nibbles; each nibble indexes split `lut_lo`/`lut_hi`
/// tables via `_mm256_shuffle_epi8`, reconstructs exact `i16` values via `_mm256_unpack{lo,hi}_epi8`
/// (`[-256, +256]` — zero `i8` overflow!), and flushes every `<= 64` pairs into `i32` accumulators.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn ternary_gemv_lut_avx2(
    packed_tiled: &[u8],
    activations_i8: &[i8],
    rows: usize,
    cols: usize,
    out: &mut [i32],
    lut_scratch: &mut [u8],
) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    if rows == 0 || cols == 0 {
        return;
    }
    let row_blocks = rows.div_ceil(32);
    let col_groups = cols.div_ceil(4);
    assert!(packed_tiled.len() >= row_blocks * col_groups * 32);
    assert!(out.len() >= rows);
    assert!(activations_i8.len() >= cols);
    assert!(lut_scratch.len() >= col_groups * 2 * 32);

    build_i16_split_luts(activations_i8, cols, lut_scratch);

    let w_base = packed_tiled.as_ptr();
    let lut_base = lut_scratch.as_ptr();
    let mask_0f = _mm256_set1_epi8(0x0F);

    // 32 column groups = 64 2-weight pairs; max |acc16| <= 64 * 256 = 16,384 <= 32,767 (zero overflow).
    const CHUNK_GROUPS: usize = 32;

    for rb in 0..row_blocks {
        let mut acc32_0 = _mm256_setzero_si256(); // rows  0..8
        let mut acc32_1 = _mm256_setzero_si256(); // rows  8..16
        let mut acc32_2 = _mm256_setzero_si256(); // rows 16..24
        let mut acc32_3 = _mm256_setzero_si256(); // rows 24..32

        let rb_w_base = w_base.add(rb * col_groups * 32);
        let mut cg_start = 0usize;
        while cg_start < col_groups {
            let cg_end = (cg_start + CHUNK_GROUPS).min(col_groups);
            let mut acc16_lo = _mm256_setzero_si256();
            let mut acc16_hi = _mm256_setzero_si256();

            let mut cg = cg_start;
            while cg < cg_end {
                let w = _mm256_loadu_si256(rb_w_base.add(cg * 32) as *const __m256i);
                let idx0 = _mm256_and_si256(w, mask_0f);
                let idx1 = _mm256_and_si256(_mm256_srli_epi16::<4>(w), mask_0f);

                // Pair 0 (low nibble)
                let lp0 = lut_base.add((cg * 2) * 32);
                let t0_lo_128 = _mm_loadu_si128(lp0 as *const __m128i);
                let t0_hi_128 = _mm_loadu_si128(lp0.add(16) as *const __m128i);
                let t0_lo = _mm256_broadcastsi128_si256(t0_lo_128);
                let t0_hi = _mm256_broadcastsi128_si256(t0_hi_128);
                let p0_lo = _mm256_shuffle_epi8(t0_lo, idx0);
                let p0_hi = _mm256_shuffle_epi8(t0_hi, idx0);
                acc16_lo = _mm256_add_epi16(acc16_lo, _mm256_unpacklo_epi8(p0_lo, p0_hi));
                acc16_hi = _mm256_add_epi16(acc16_hi, _mm256_unpackhi_epi8(p0_lo, p0_hi));

                // Pair 1 (high nibble)
                let lp1 = lp0.add(32);
                let t1_lo_128 = _mm_loadu_si128(lp1 as *const __m128i);
                let t1_hi_128 = _mm_loadu_si128(lp1.add(16) as *const __m128i);
                let t1_lo = _mm256_broadcastsi128_si256(t1_lo_128);
                let t1_hi = _mm256_broadcastsi128_si256(t1_hi_128);
                let p1_lo = _mm256_shuffle_epi8(t1_lo, idx1);
                let p1_hi = _mm256_shuffle_epi8(t1_hi, idx1);
                acc16_lo = _mm256_add_epi16(acc16_lo, _mm256_unpacklo_epi8(p1_lo, p1_hi));
                acc16_hi = _mm256_add_epi16(acc16_hi, _mm256_unpackhi_epi8(p1_lo, p1_hi));

                cg += 1;
            }

            // Widen exact i16 accumulators into i32 accumulators (lane mapping preserved).
            acc32_0 = _mm256_add_epi32(acc32_0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_lo)));
            acc32_1 = _mm256_add_epi32(acc32_1, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc16_hi)));
            acc32_2 = _mm256_add_epi32(
                acc32_2,
                _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(acc16_lo)),
            );
            acc32_3 = _mm256_add_epi32(
                acc32_3,
                _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(acc16_hi)),
            );

            cg_start = cg_end;
        }

        let r_start = rb * 32;
        if r_start + 32 <= rows {
            let out_ptr = out.as_mut_ptr().add(r_start);
            _mm256_storeu_si256(out_ptr as *mut __m256i, acc32_0);
            _mm256_storeu_si256(out_ptr.add(8) as *mut __m256i, acc32_1);
            _mm256_storeu_si256(out_ptr.add(16) as *mut __m256i, acc32_2);
            _mm256_storeu_si256(out_ptr.add(24) as *mut __m256i, acc32_3);
        } else {
            let mut tmp = [0i32; 32];
            let tp = tmp.as_mut_ptr();
            _mm256_storeu_si256(tp as *mut __m256i, acc32_0);
            _mm256_storeu_si256(tp.add(8) as *mut __m256i, acc32_1);
            _mm256_storeu_si256(tp.add(16) as *mut __m256i, acc32_2);
            _mm256_storeu_si256(tp.add(24) as *mut __m256i, acc32_3);
            let rem = rows - r_start;
            out[r_start..rows].copy_from_slice(&tmp[..rem]);
        }
    }
}

/// Runtime CPUID dispatcher with fail-closed Safe Baseline Fallback circuit-breaker.
///
/// Any missing AVX2 feature, corrupt CRC32C, unaligned slice (`ptr % 32 != 0`), truncated buffer,
/// or non-finite (`NaN`/`Inf`) activation scale atomically routes to scalar `saebyeok_core` and
/// increments `fallback_count`.
#[derive(Debug)]
pub struct TernaryLutDispatcher {
    avx2_vnni_available: bool,
    avx2_available: bool,
    force_scalar: AtomicBool,
    avx2_calls: AtomicU64,
    fallback_count: AtomicU64,
}

impl Default for TernaryLutDispatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl TernaryLutDispatcher {
    #[must_use]
    pub fn new() -> Self {
        let avx2_vnni_available = host_supports_avx2_vnni();
        let avx2_available = host_supports_avx2();

        Self {
            avx2_vnni_available,
            avx2_available,
            force_scalar: AtomicBool::new(false),
            avx2_calls: AtomicU64::new(0),
            fallback_count: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub const fn avx2_vnni_available(&self) -> bool {
        self.avx2_vnni_available
    }

    #[must_use]
    pub const fn avx2_available(&self) -> bool {
        self.avx2_available
    }

    pub fn set_force_scalar(&self, force: bool) {
        self.force_scalar.store(force, Ordering::Release);
    }

    #[must_use]
    pub fn avx2_calls(&self) -> u64 {
        self.avx2_calls.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn fallback_count(&self) -> u64 {
        self.fallback_count.load(Ordering::Acquire)
    }

    /// Checked single-vector dot product returning `(result_i32, used_avx2)`.
    #[must_use]
    pub fn dot_packed_checked(
        &self,
        packed_weights: &[u8],
        activations_i8: &[i8],
        expected_crc32c: Option<u32>,
        activation_scale: f32,
    ) -> (i32, bool) {
        let required_bytes = activations_i8.len().div_ceil(4);
        let aligned = (packed_weights.as_ptr() as usize) % AVX2_SLICE_ALIGN_BYTES == 0;
        let crc_ok = match expected_crc32c {
            Some(exp) => crc32c(packed_weights) == exp,
            None => true,
        };
        let can_use_avx2 = self.avx2_available
            && !self.force_scalar.load(Ordering::Acquire)
            && activation_scale.is_finite()
            && packed_weights.len() >= required_bytes
            && aligned
            && crc_ok;

        if !can_use_avx2 {
            self.fallback_count.fetch_add(1, Ordering::AcqRel);
            return (ternary_dot_packed_i32(packed_weights, activations_i8), false);
        }

        #[cfg(target_arch = "x86_64")]
        if self.avx2_vnni_available {
            self.avx2_calls.fetch_add(1, Ordering::AcqRel);
            // SAFETY: `self.avx2_vnni_available` verified `avx2` + `avxvnni` via CPUID.
            let res = unsafe { ternary_dot_packed_avx2_vnni(packed_weights, activations_i8) };
            return (res, true);
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            self.avx2_calls.fetch_add(1, Ordering::AcqRel);
            // SAFETY: `self.avx2_available` was confirmed via `is_x86_feature_detected!("avx2")`.
            let res = unsafe { ternary_dot_packed_avx2(packed_weights, activations_i8) };
            (res, true)
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            self.fallback_count.fetch_add(1, Ordering::AcqRel);
            (ternary_dot_packed_i32(packed_weights, activations_i8), false)
        }
    }

    /// Checked `32`-row-tiled `i16`-split LUT GEMV returning `used_avx2` (`true` = AVX2, `false` = fallback).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_tiled_checked(
        &self,
        packed_tiled: &[u8],
        activations_i8: &[i8],
        rows: usize,
        cols: usize,
        out: &mut [i32],
        lut_scratch: &mut [u8],
        expected_crc32c: Option<u32>,
        activation_scale: f32,
    ) -> bool {
        let needed_weights = packed_gemv_tiled_len(rows, cols);
        let needed_lut = lut_scratch_len(cols);
        let aligned = (packed_tiled.as_ptr() as usize) % AVX2_SLICE_ALIGN_BYTES == 0;
        let crc_ok = match expected_crc32c {
            Some(exp) => crc32c(packed_tiled) == exp,
            None => true,
        };
        let can_use_avx2 = self.avx2_available
            && !self.force_scalar.load(Ordering::Acquire)
            && activation_scale.is_finite()
            && packed_tiled.len() >= needed_weights
            && activations_i8.len() >= cols
            && out.len() >= rows
            && lut_scratch.len() >= needed_lut
            && aligned
            && crc_ok;

        if !can_use_avx2 {
            self.fallback_count.fetch_add(1, Ordering::AcqRel);
            gemv_tiled_scalar_i32(packed_tiled, activations_i8, rows, cols, out);
            return false;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            self.avx2_calls.fetch_add(1, Ordering::AcqRel);
            // SAFETY: `self.avx2_available` verified and all slice bounds checked above.
            unsafe {
                ternary_gemv_lut_avx2(packed_tiled, activations_i8, rows, cols, out, lut_scratch);
            }
            true
        }
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            self.fallback_count.fetch_add(1, Ordering::AcqRel);
            gemv_tiled_scalar_i32(packed_tiled, activations_i8, rows, cols, out);
            false
        }
    }
}

/// Scalar `Q4_0`-layout INT4 dequantize-FMA GEMV baseline (group size 32: low nibbles `0..16`, high nibbles `16..32`).
pub fn int4_dequant_fma_gemv_scalar(
    packed_i4: &[u8],
    block_scales: &[f32],
    acts_f32: &[f32],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) {
    assert_eq!(cols % 32, 0, "cols must be a multiple of 32");
    let row_bytes = cols / 2;
    let blocks_per_row = cols / 32;
    assert!(packed_i4.len() >= rows * row_bytes);
    assert!(block_scales.len() >= rows * blocks_per_row);
    assert!(acts_f32.len() >= cols);
    assert!(out_f32.len() >= rows);

    for r in 0..rows {
        let w_row = &packed_i4[r * row_bytes..(r + 1) * row_bytes];
        let s_row = &block_scales[r * blocks_per_row..(r + 1) * blocks_per_row];
        let mut acc = 0.0f32;
        for b in 0..blocks_per_row {
            let scale = s_row[b];
            let w_blk = &w_row[b * 16..(b + 1) * 16];
            let x_blk = &acts_f32[b * 32..(b + 1) * 32];
            let mut blk_acc = 0.0f32;
            for j in 0..16 {
                let p = w_blk[j];
                let q_lo = ((p & 0x0F) as i32) - 8;
                let q_hi = ((p >> 4) as i32) - 8;
                blk_acc += (q_lo as f32) * x_blk[j];
                blk_acc += (q_hi as f32) * x_blk[j + 16];
            }
            acc += blk_acc * scale;
        }
        out_f32[r] = acc;
    }
}

/// Equal-ISA `AVX2+FMA` `Q4_0`-layout INT4 dequantize-FMA GEMV baseline (`KS-U2` fair comparison).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn int4_dequant_fma_gemv_avx2(
    packed_i4: &[u8],
    block_scales: &[f32],
    acts_f32: &[f32],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    assert_eq!(cols % 32, 0, "cols must be a multiple of 32");
    let row_bytes = cols / 2;
    let blocks_per_row = cols / 32;
    assert!(packed_i4.len() >= rows * row_bytes);
    assert!(block_scales.len() >= rows * blocks_per_row);
    assert!(acts_f32.len() >= cols);
    assert!(out_f32.len() >= rows);

    let mask_0f = _mm_set1_epi8(0x0F);
    let bias_8 = _mm_set1_epi8(8);

    let w_base = packed_i4.as_ptr();
    let s_base = block_scales.as_ptr();
    let x_base = acts_f32.as_ptr();

    for r in 0..rows {
        let w_row = w_base.add(r * row_bytes);
        let s_row = s_base.add(r * blocks_per_row);
        let mut row_acc = _mm256_setzero_ps();

        for b in 0..blocks_per_row {
            let raw = _mm_loadu_si128(w_row.add(b * 16) as *const __m128i);
            let lo16 = _mm_sub_epi8(_mm_and_si128(raw, mask_0f), bias_8);
            let hi16 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f), bias_8);

            let xp = x_base.add(b * 32);
            let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16));
            let x0 = _mm256_loadu_ps(xp);
            let mut blk = _mm256_mul_ps(w0, x0);

            let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo16)));
            let x1 = _mm256_loadu_ps(xp.add(8));
            blk = _mm256_fmadd_ps(w1, x1, blk);

            let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16));
            let x2 = _mm256_loadu_ps(xp.add(16));
            blk = _mm256_fmadd_ps(w2, x2, blk);

            let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi16)));
            let x3 = _mm256_loadu_ps(xp.add(24));
            blk = _mm256_fmadd_ps(w3, x3, blk);

            let scale_v = _mm256_set1_ps(*s_row.add(b));
            row_acc = _mm256_fmadd_ps(blk, scale_v, row_acc);
        }

        // Horizontal f32 sum of 8 lanes
        let lo128 = _mm256_castps256_ps128(row_acc);
        let hi128 = _mm256_extractf128_ps::<1>(row_acc);
        let sum128 = _mm_add_ps(lo128, hi128);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let total = _mm_add_ss(sums, shuf2);
        out_f32[r] = _mm_cvtss_f32(total);
    }
}

/// Safe runtime dispatcher for the equal-ISA `AVX2+FMA` INT4 dequantize-FMA baseline.
/// Returns `true` if `AVX2+FMA` executed, `false` if scalar fallback ran.
pub fn int4_dequant_fma_gemv_checked(
    packed_i4: &[u8],
    block_scales: &[f32],
    acts_f32: &[f32],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: CPUID verified both `avx2` and `fma`.
            unsafe {
                int4_dequant_fma_gemv_avx2(packed_i4, block_scales, acts_f32, rows, cols, out_f32);
            }
            return true;
        }
    }
    int4_dequant_fma_gemv_scalar(packed_i4, block_scales, acts_f32, rows, cols, out_f32);
    false
}

// ============================================================================
// 1.65-bit 64-Entry VQ-LUT AVX2 Fallback + Unified AVX-512 -> AVX2 -> Scalar Ladder
// ============================================================================

/// Active SIMD ISA tier selected at runtime by [`Vq165LutDispatcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdLutBackend {
    Avx512VbmiVnni,
    Avx2,
    ScalarFallback,
}

/// Bit-exact `x86_64` `AVX2` `1.65-bit` 64-entry VQ-LUT single-row dot product.
///
/// Consumes the identical `192 B` (`256`-weight) canonical block layout as `AVX-512 VBMI+VNNI`
/// using 4-way `_mm256_shuffle_epi8` + `_mm256_blendv_epi8` codebook lookup and overflow-free
/// `u_half = x_u8 >> 1` (`0..127`) + `u_lsb = x_u8 & 1` (`0..1`) `_mm256_maddubs_epi16` widening
/// (`max |pair| <= 32,512 <= 32,767` -> zero `i16` saturation across all `i8 x i8` values!).
///
/// # Safety
/// Caller MUST confirm `std::is_x86_feature_detected!("avx2")` returned `true`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn vq165_dot_packed_avx2(
    packed_row: &[u8],
    codebook_64: &[i8; 64],
    activations_i8: &[i8],
) -> i32 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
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

    let cb_ptr = codebook_64.as_ptr();
    let tbl0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(cb_ptr.cast::<__m128i>()));
    let tbl1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(cb_ptr.add(16).cast::<__m128i>()));
    let tbl2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(cb_ptr.add(32).cast::<__m128i>()));
    let tbl3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(cb_ptr.add(48).cast::<__m128i>()));

    let mask_3f = _mm256_set1_epi8(0x3F);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mask_3c = _mm256_set1_epi8(0x3C);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_30 = _mm256_set1_epi8(0x30);
    let mask_7f = _mm256_set1_epi8(0x7F);
    let mask_01 = _mm256_set1_epi8(0x01);
    let bit4 = _mm256_set1_epi8(0x10);
    let bit5 = _mm256_set1_epi8(0x20);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let bias_80 = _mm256_set1_epi8(-128i8);

    let mut acc_half = _mm256_setzero_si256();
    let mut acc_lsb = _mm256_setzero_si256();
    let mut acc_w = _mm256_setzero_si256();

    let w_base = packed_row.as_ptr();
    let x_base = activations_i8.as_ptr();

    for blk in 0..blocks {
        let wp = w_base.add(blk * VQ165_BLOCK_BYTES);
        let col_base = blk * VQ165_BLOCK_WEIGHTS;

        let mut tail_buf = [0x80u8; VQ165_BLOCK_WEIGHTS];
        let full_block = col_base + VQ165_BLOCK_WEIGHTS <= cols;
        if !full_block {
            let rem = cols - col_base;
            for k in 0..rem {
                tail_buf[k] = (activations_i8[col_base + k] as u8) ^ 0x80;
            }
        }

        for half in 0..2usize {
            let h_off = half * 32;
            let b0 = _mm256_loadu_si256(wp.add(h_off).cast::<__m256i>());
            let b1 = _mm256_loadu_si256(wp.add(64 + h_off).cast::<__m256i>());
            let b2 = _mm256_loadu_si256(wp.add(128 + h_off).cast::<__m256i>());

            let idx0 = _mm256_and_si256(b0, mask_3f);
            let idx1 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<6>(b0), mask_03),
                _mm256_and_si256(_mm256_slli_epi16::<2>(b1), mask_3c),
            );
            let idx2 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(b1), mask_0f),
                _mm256_and_si256(_mm256_slli_epi16::<4>(b2), mask_30),
            );
            let idx3 = _mm256_and_si256(_mm256_srli_epi16::<2>(b2), mask_3f);

            let idxs = [idx0, idx1, idx2, idx3];
            for (q, &ix) in idxs.iter().enumerate() {
                let lo = _mm256_and_si256(ix, mask_0f);
                let r0 = _mm256_shuffle_epi8(tbl0, lo);
                let r1 = _mm256_shuffle_epi8(tbl1, lo);
                let r2 = _mm256_shuffle_epi8(tbl2, lo);
                let r3 = _mm256_shuffle_epi8(tbl3, lo);
                let m4 = _mm256_cmpeq_epi8(_mm256_and_si256(ix, bit4), bit4);
                let m5 = _mm256_cmpeq_epi8(_mm256_and_si256(ix, bit5), bit5);
                let r01 = _mm256_blendv_epi8(r0, r1, m4);
                let r23 = _mm256_blendv_epi8(r2, r3, m4);
                let w_val = _mm256_blendv_epi8(r01, r23, m5);

                let x_off = q * 64 + h_off;
                let x_u8 = if full_block {
                    _mm256_xor_si256(
                        _mm256_loadu_si256(x_base.add(col_base + x_off).cast::<__m256i>()),
                        bias_80,
                    )
                } else {
                    _mm256_loadu_si256(tail_buf.as_ptr().add(x_off).cast::<__m256i>())
                };

                let u_half = _mm256_and_si256(_mm256_srli_epi16::<1>(x_u8), mask_7f);
                let u_lsb = _mm256_and_si256(x_u8, mask_01);

                let p_half = _mm256_maddubs_epi16(u_half, w_val);
                let p_lsb = _mm256_maddubs_epi16(u_lsb, w_val);
                let p_w = _mm256_maddubs_epi16(ones_u8, w_val);

                acc_half = _mm256_add_epi32(acc_half, _mm256_madd_epi16(p_half, ones_i16));
                acc_lsb = _mm256_add_epi32(acc_lsb, _mm256_madd_epi16(p_lsb, ones_i16));
                acc_w = _mm256_add_epi32(acc_w, _mm256_madd_epi16(p_w, ones_i16));
            }
        }
    }

    let hsum256 = |v: __m256i| -> i32 {
        let lo128 = _mm256_castsi256_si128(v);
        let hi128 = _mm256_extracti128_si256::<1>(v);
        let s128 = _mm_add_epi32(lo128, hi128);
        let sh1 = _mm_shuffle_epi32::<0b01_00_11_10>(s128);
        let s64 = _mm_add_epi32(s128, sh1);
        let sh2 = _mm_shuffle_epi32::<0b00_00_00_01>(s64);
        _mm_cvtsi128_si32(_mm_add_epi32(s64, sh2))
    };

    let sum_half = hsum256(acc_half);
    let sum_lsb = hsum256(acc_lsb);
    let sum_w = hsum256(acc_w);
    let sum_xw = sum_half.wrapping_mul(2).wrapping_add(sum_lsb);
    sum_xw.wrapping_sub(sum_w.wrapping_mul(128))
}

/// Zero-allocation `x86_64` `AVX2` `1.65-bit` 64-entry VQ-LUT GEMV (`rows x cols`).
///
/// # Safety
/// Caller MUST confirm `std::is_x86_feature_detected!("avx2")` returned `true`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn vq165_gemv_avx2(
    packed_matrix: &[u8],
    codebook_64: &[i8; 64],
    row_scales: &[f32],
    act_scale: f32,
    activations_i8: &[i8],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) {
    let row_bytes = vq165_packed_row_bytes(cols);
    let max_rows = rows.min(out_f32.len());
    let act_slice = &activations_i8[..cols.min(activations_i8.len())];

    for (r, out_slot) in out_f32.iter_mut().enumerate().take(max_rows) {
        let r_off = r * row_bytes;
        if r_off + row_bytes > packed_matrix.len() {
            *out_slot = 0.0;
            continue;
        }
        let dot = vq165_dot_packed_avx2(
            &packed_matrix[r_off..r_off + row_bytes],
            codebook_64,
            act_slice,
        );
        let r_scale = row_scales.get(r).copied().unwrap_or(1.0);
        *out_slot = (dot as f32) * r_scale * act_scale;
    }
}

/// Shift-MSB `vpblendvb` 64-entry unsigned codebook lookup (`0` extra mask constants).
///
/// Shifts bit 4 (`<< 3`) and bit 5 (`<< 2`) of each 6-bit index byte (`0..63`) directly into
/// bit 7 (MSB) for `_mm256_blendv_epi8`, keeping peak live YMM usage strictly within 16 registers.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn lut64_u8_shift_blend_avx2(
    ix: core::arch::x86_64::__m256i,
    utbl0: core::arch::x86_64::__m256i,
    utbl1: core::arch::x86_64::__m256i,
    utbl2: core::arch::x86_64::__m256i,
    utbl3: core::arch::x86_64::__m256i,
    mask_0f: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;

    let lo = _mm256_and_si256(ix, mask_0f);
    let r0 = _mm256_shuffle_epi8(utbl0, lo);
    let r1 = _mm256_shuffle_epi8(utbl1, lo);
    let m4 = _mm256_slli_epi16::<3>(ix);
    let r01 = _mm256_blendv_epi8(r0, r1, m4);
    let r2 = _mm256_shuffle_epi8(utbl2, lo);
    let r3 = _mm256_shuffle_epi8(utbl3, lo);
    let r23 = _mm256_blendv_epi8(r2, r3, m4);
    let m5 = _mm256_slli_epi16::<2>(ix);
    _mm256_blendv_epi8(r01, r23, m5)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn vq165_accum_one_block_1row_avx2_vnni(
    wp: *const u8,
    xp: *const i8,
    utbl0: core::arch::x86_64::__m256i,
    utbl1: core::arch::x86_64::__m256i,
    utbl2: core::arch::x86_64::__m256i,
    utbl3: core::arch::x86_64::__m256i,
    mask_0f: core::arch::x86_64::__m256i,
    mask_3f: core::arch::x86_64::__m256i,
    acc0: &mut core::arch::x86_64::__m256i,
    acc1: &mut core::arch::x86_64::__m256i,
    acc2: &mut core::arch::x86_64::__m256i,
    acc3: &mut core::arch::x86_64::__m256i,
) {
    use core::arch::x86_64::*;

    for half in 0..2usize {
        let h_off = half * 32;
        let b0 = _mm256_loadu_si256(wp.add(h_off).cast::<__m256i>());
        let b1 = _mm256_loadu_si256(wp.add(64 + h_off).cast::<__m256i>());
        let b2 = _mm256_loadu_si256(wp.add(128 + h_off).cast::<__m256i>());

        let i0 = _mm256_and_si256(b0, mask_3f);
        let v0 = lut64_u8_shift_blend_avx2(i0, utbl0, utbl1, utbl2, utbl3, mask_0f);
        *acc0 = _mm256_dpbusd_avx_epi32(
            *acc0,
            v0,
            _mm256_loadu_si256(xp.add(h_off).cast::<__m256i>()),
        );

        let m03 = _mm256_and_si256(_mm256_srli_epi16::<4>(mask_3f), mask_0f);
        let m3c = _mm256_andnot_si256(m03, mask_3f);
        let i1 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<6>(b0), m03),
            _mm256_and_si256(_mm256_slli_epi16::<2>(b1), m3c),
        );
        let v1 = lut64_u8_shift_blend_avx2(i1, utbl0, utbl1, utbl2, utbl3, mask_0f);
        *acc1 = _mm256_dpbusd_avx_epi32(
            *acc1,
            v1,
            _mm256_loadu_si256(xp.add(64 + h_off).cast::<__m256i>()),
        );

        let m30 = _mm256_andnot_si256(mask_0f, mask_3f);
        let i2 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(b1), mask_0f),
            _mm256_and_si256(_mm256_slli_epi16::<4>(b2), m30),
        );
        let v2 = lut64_u8_shift_blend_avx2(i2, utbl0, utbl1, utbl2, utbl3, mask_0f);
        *acc2 = _mm256_dpbusd_avx_epi32(
            *acc2,
            v2,
            _mm256_loadu_si256(xp.add(128 + h_off).cast::<__m256i>()),
        );

        let i3 = _mm256_and_si256(_mm256_srli_epi16::<2>(b2), mask_3f);
        let v3 = lut64_u8_shift_blend_avx2(i3, utbl0, utbl1, utbl2, utbl3, mask_0f);
        *acc3 = _mm256_dpbusd_avx_epi32(
            *acc3,
            v3,
            _mm256_loadu_si256(xp.add(192 + h_off).cast::<__m256i>()),
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn vq165_dot_prebiased_blocks_avx2_vnni(
    w_base: *const u8,
    full_blocks: usize,
    tail_block_ptr: Option<*const i8>,
    utbl0: core::arch::x86_64::__m256i,
    utbl1: core::arch::x86_64::__m256i,
    utbl2: core::arch::x86_64::__m256i,
    utbl3: core::arch::x86_64::__m256i,
    x_base: *const i8,
    bias_128_sum_x: i32,
) -> i32 {
    use core::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_3f = _mm256_set1_epi8(0x3F);

    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = _mm256_setzero_si256();
    let mut acc2 = _mm256_setzero_si256();
    let mut acc3 = _mm256_setzero_si256();

    for blk in 0..full_blocks {
        vq165_accum_one_block_1row_avx2_vnni(
            w_base.add(blk * VQ165_BLOCK_BYTES),
            x_base.add(blk * VQ165_BLOCK_WEIGHTS),
            utbl0,
            utbl1,
            utbl2,
            utbl3,
            mask_0f,
            mask_3f,
            &mut acc0,
            &mut acc1,
            &mut acc2,
            &mut acc3,
        );
    }
    if let Some(tp) = tail_block_ptr {
        vq165_accum_one_block_1row_avx2_vnni(
            w_base.add(full_blocks * VQ165_BLOCK_BYTES),
            tp,
            utbl0,
            utbl1,
            utbl2,
            utbl3,
            mask_0f,
            mask_3f,
            &mut acc0,
            &mut acc1,
            &mut acc2,
            &mut acc3,
        );
    }

    let sum01 = _mm256_add_epi32(acc0, acc1);
    let sum23 = _mm256_add_epi32(acc2, acc3);
    hsum256_epi32(_mm256_add_epi32(sum01, sum23)).wrapping_sub(bias_128_sum_x)
}

/// Bit-exact `x86_64` `AVX-VNNI` (`{vex} vpdpbusd`) `1.65-bit` 64-entry VQ-LUT single-row dot product.
///
/// Pre-biases the 64-entry codebook into unsigned `[0..=255]` (`^ 0x80`), accumulates via
/// `_mm256_dpbusd_avx_epi32` without intermediate `i16` saturation, and subtracts `128 * sum(x)`
/// for `max_i32_diff == 0` bit-exact equivalence against [`vq165_dot_packed_scalar_i32`].
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn vq165_dot_packed_avx2_vnni(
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

    let mut lut_u8 = [0u8; 64];
    for k in 0..64 {
        lut_u8[k] = (codebook_64[k] as u8) ^ 0x80;
    }
    let lp = lut_u8.as_ptr();
    let utbl0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.cast::<__m128i>()));
    let utbl1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(16).cast::<__m128i>()));
    let utbl2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(32).cast::<__m128i>()));
    let utbl3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(48).cast::<__m128i>()));

    let effective_cols = cols.min(blocks * VQ165_BLOCK_WEIGHTS);
    let bias_128_sum_x =
        sum_i8_slice_avx2_vnni(&activations_i8[..effective_cols]).wrapping_mul(128);
    let full_blocks = effective_cols / VQ165_BLOCK_WEIGHTS;
    let rem = effective_cols % VQ165_BLOCK_WEIGHTS;
    let mut tail_i8 = [0i8; VQ165_BLOCK_WEIGHTS];
    let tail_ptr = if rem > 0 && full_blocks < blocks {
        let base = full_blocks * VQ165_BLOCK_WEIGHTS;
        tail_i8[..rem].copy_from_slice(&activations_i8[base..base + rem]);
        Some(tail_i8.as_ptr())
    } else {
        None
    };

    vq165_dot_prebiased_blocks_avx2_vnni(
        packed_row.as_ptr(),
        full_blocks,
        tail_ptr,
        utbl0,
        utbl1,
        utbl2,
        utbl3,
        activations_i8.as_ptr(),
        bias_128_sum_x,
    )
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn vq165_accum_one_block_2row_avx2_vnni(
    w0_blk: *const u8,
    w1_blk: *const u8,
    xp: *const i8,
    utbl0: core::arch::x86_64::__m256i,
    utbl1: core::arch::x86_64::__m256i,
    utbl2: core::arch::x86_64::__m256i,
    utbl3: core::arch::x86_64::__m256i,
    mask_0f: core::arch::x86_64::__m256i,
    mask_3f: core::arch::x86_64::__m256i,
    acc0_a: &mut core::arch::x86_64::__m256i,
    acc0_b: &mut core::arch::x86_64::__m256i,
    acc1_a: &mut core::arch::x86_64::__m256i,
    acc1_b: &mut core::arch::x86_64::__m256i,
) {
    use core::arch::x86_64::*;

    for half in 0..2usize {
        let h_off = half * 32;
        let wp0 = w0_blk.add(h_off);
        let wp1 = w1_blk.add(h_off);

        let x0 = _mm256_loadu_si256(xp.add(h_off).cast::<__m256i>());
        let b0_0 = _mm256_loadu_si256(wp0.cast::<__m256i>());
        let b1_0 = _mm256_loadu_si256(wp1.cast::<__m256i>());
        *acc0_a = _mm256_dpbusd_avx_epi32(
            *acc0_a,
            lut64_u8_shift_blend_avx2(_mm256_and_si256(b0_0, mask_3f), utbl0, utbl1, utbl2, utbl3, mask_0f),
            x0,
        );
        *acc1_a = _mm256_dpbusd_avx_epi32(
            *acc1_a,
            lut64_u8_shift_blend_avx2(_mm256_and_si256(b1_0, mask_3f), utbl0, utbl1, utbl2, utbl3, mask_0f),
            x0,
        );

        let x1 = _mm256_loadu_si256(xp.add(64 + h_off).cast::<__m256i>());
        let b0_1 = _mm256_loadu_si256(wp0.add(64).cast::<__m256i>());
        let b1_1 = _mm256_loadu_si256(wp1.add(64).cast::<__m256i>());
        let m03 = _mm256_and_si256(_mm256_srli_epi16::<4>(mask_3f), mask_0f);
        let m3c = _mm256_andnot_si256(m03, mask_3f);
        let i01 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<6>(b0_0), m03),
            _mm256_and_si256(_mm256_slli_epi16::<2>(b0_1), m3c),
        );
        let i11 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<6>(b1_0), m03),
            _mm256_and_si256(_mm256_slli_epi16::<2>(b1_1), m3c),
        );
        *acc0_b = _mm256_dpbusd_avx_epi32(
            *acc0_b,
            lut64_u8_shift_blend_avx2(i01, utbl0, utbl1, utbl2, utbl3, mask_0f),
            x1,
        );
        *acc1_b = _mm256_dpbusd_avx_epi32(
            *acc1_b,
            lut64_u8_shift_blend_avx2(i11, utbl0, utbl1, utbl2, utbl3, mask_0f),
            x1,
        );

        let x2 = _mm256_loadu_si256(xp.add(128 + h_off).cast::<__m256i>());
        let b0_2 = _mm256_loadu_si256(wp0.add(128).cast::<__m256i>());
        let b1_2 = _mm256_loadu_si256(wp1.add(128).cast::<__m256i>());
        let m30 = _mm256_andnot_si256(mask_0f, mask_3f);
        let i02 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(b0_1), mask_0f),
            _mm256_and_si256(_mm256_slli_epi16::<4>(b0_2), m30),
        );
        let i12 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(b1_1), mask_0f),
            _mm256_and_si256(_mm256_slli_epi16::<4>(b1_2), m30),
        );
        *acc0_a = _mm256_dpbusd_avx_epi32(
            *acc0_a,
            lut64_u8_shift_blend_avx2(i02, utbl0, utbl1, utbl2, utbl3, mask_0f),
            x2,
        );
        *acc1_a = _mm256_dpbusd_avx_epi32(
            *acc1_a,
            lut64_u8_shift_blend_avx2(i12, utbl0, utbl1, utbl2, utbl3, mask_0f),
            x2,
        );

        let x3 = _mm256_loadu_si256(xp.add(192 + h_off).cast::<__m256i>());
        let i03 = _mm256_and_si256(_mm256_srli_epi16::<2>(b0_2), mask_3f);
        let i13 = _mm256_and_si256(_mm256_srli_epi16::<2>(b1_2), mask_3f);
        *acc0_b = _mm256_dpbusd_avx_epi32(
            *acc0_b,
            lut64_u8_shift_blend_avx2(i03, utbl0, utbl1, utbl2, utbl3, mask_0f),
            x3,
        );
        *acc1_b = _mm256_dpbusd_avx_epi32(
            *acc1_b,
            lut64_u8_shift_blend_avx2(i13, utbl0, utbl1, utbl2, utbl3, mask_0f),
            x3,
        );
    }
}

/// Zero-allocation register-tiled `x86_64` `AVX-VNNI` (`{vex} vpdpbusd`)
/// `1.65-bit` 64-entry VQ-LUT GEMV (`rows x cols`).
///
/// Pre-pads any non-256-multiple activation tail ONCE outside all row loops (`0` inner-loop
/// `memcpy` calls) and tiles 2 rows x 2 accumulators (`4` independent `vpdpbusd` chains, each
/// `192 B` weight block loaded strictly ONCE, `0` YMM stack spills inside `0..full_blocks`) with
/// dual-level software prefetching (`+384 B` `T0` -> L1d, `+768 B` `T1` -> L2).
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn vq165_gemv_avx2_vnni(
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

    let mut lut_u8 = [0u8; 64];
    for k in 0..64 {
        lut_u8[k] = (codebook_64[k] as u8) ^ 0x80;
    }
    let lp = lut_u8.as_ptr();
    let utbl0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.cast::<__m128i>()));
    let utbl1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(16).cast::<__m128i>()));
    let utbl2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(32).cast::<__m128i>()));
    let utbl3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(48).cast::<__m128i>()));

    let bias_128_sum_x = sum_i8_slice_avx2_vnni(act_slice).wrapping_mul(128);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_3f = _mm256_set1_epi8(0x3F);

    let full_blocks = eff_cols / VQ165_BLOCK_WEIGHTS;
    let rem_cols = eff_cols % VQ165_BLOCK_WEIGHTS;
    let mut tail_i8 = [0i8; VQ165_BLOCK_WEIGHTS];
    let tail_ptr = if rem_cols > 0 {
        let base = full_blocks * VQ165_BLOCK_WEIGHTS;
        tail_i8[..rem_cols].copy_from_slice(&act_slice[base..base + rem_cols]);
        Some(tail_i8.as_ptr())
    } else {
        None
    };

    let m_base = packed_matrix.as_ptr();
    let x_base = act_slice.as_ptr();
    let mut r = 0usize;

    // 2-row x 2-accumulator register-tiled fast path: loads each `192 B` weight block ONCE,
    // maintains 4 independent `vpdpbusd` chains, and keeps peak live YMM <= 15 (0 spills!).
    while r + 2 <= max_rows
        && r.checked_add(2)
            .and_then(|r2| r2.checked_mul(row_bytes))
            .is_some_and(|end2| end2 <= packed_matrix.len())
    {
        let mut acc0_a = _mm256_setzero_si256();
        let mut acc0_b = _mm256_setzero_si256();
        let mut acc1_a = _mm256_setzero_si256();
        let mut acc1_b = _mm256_setzero_si256();

        let w0_row = m_base.add(r * row_bytes);
        let w1_row = w0_row.add(row_bytes);

        for blk in 0..full_blocks {
            if blk + 2 < blocks {
                let pf_t0 = (blk + 2) * VQ165_BLOCK_BYTES;
                _mm_prefetch(w0_row.add(pf_t0).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w1_row.add(pf_t0).cast::<i8>(), _MM_HINT_T0);
            }
            if blk + 4 < blocks {
                let pf_t1 = (blk + 4) * VQ165_BLOCK_BYTES;
                _mm_prefetch(w0_row.add(pf_t1).cast::<i8>(), _MM_HINT_T1);
                _mm_prefetch(w1_row.add(pf_t1).cast::<i8>(), _MM_HINT_T1);
            }
            let blk_off = blk * VQ165_BLOCK_BYTES;
            vq165_accum_one_block_2row_avx2_vnni(
                w0_row.add(blk_off),
                w1_row.add(blk_off),
                x_base.add(blk * VQ165_BLOCK_WEIGHTS),
                utbl0,
                utbl1,
                utbl2,
                utbl3,
                mask_0f,
                mask_3f,
                &mut acc0_a,
                &mut acc0_b,
                &mut acc1_a,
                &mut acc1_b,
            );
        }
        if let Some(tp) = tail_ptr {
            let blk_off = full_blocks * VQ165_BLOCK_BYTES;
            vq165_accum_one_block_2row_avx2_vnni(
                w0_row.add(blk_off),
                w1_row.add(blk_off),
                tp,
                utbl0,
                utbl1,
                utbl2,
                utbl3,
                mask_0f,
                mask_3f,
                &mut acc0_a,
                &mut acc0_b,
                &mut acc1_a,
                &mut acc1_b,
            );
        }

        let d0 = hsum256_epi32(_mm256_add_epi32(acc0_a, acc0_b)).wrapping_sub(bias_128_sum_x);
        let d1 = hsum256_epi32(_mm256_add_epi32(acc1_a, acc1_b)).wrapping_sub(bias_128_sum_x);

        out_f32[r] = (d0 as f32) * row_scales.get(r).copied().unwrap_or(1.0) * act_scale;
        out_f32[r + 1] = (d1 as f32) * row_scales.get(r + 1).copied().unwrap_or(1.0) * act_scale;
        r += 2;
    }

    while r < max_rows {
        let valid_bounds = r.checked_mul(row_bytes).and_then(|r_off| {
            r_off
                .checked_add(row_bytes)
                .filter(|&r_end| r_end <= packed_matrix.len())
                .map(|_| r_off)
        });
        if let Some(r_off) = valid_bounds {
            let dot = vq165_dot_prebiased_blocks_avx2_vnni(
                m_base.add(r_off),
                full_blocks,
                tail_ptr,
                utbl0,
                utbl1,
                utbl2,
                utbl3,
                x_base,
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

/// Multi-token (`k in 2..=4`) L1-tiled `AVX-VNNI` (`{vex} vpdpbusd`) `VQ-1.65b` GEMM reading each
/// `192 B` packed weight block and unpacking 6-bit codebook weights strictly **ONCE** across all
/// `k` active tokens (`0` ULP bit-identical to single-token GEMV and `0` inner-loop `memcpy`/spills).
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
/// Compute `128 * sum(activations_i8)` using `AVX-VNNI` (`vpdpbusd`) when available, falling back
/// to wrapping scalar `i32` accumulation (`0` error, hoisted once across `Gate` & `Up`).
#[inline]
#[must_use]
pub fn sum_i8_x128_fast(activations_i8: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2_vnni() {
        // SAFETY: CPUID verified `avx2` + `avxvnni`.
        return unsafe { sum_i8_slice_avx2_vnni(activations_i8).wrapping_mul(128) };
    }
    let mut s = 0i32;
    for &x in activations_i8 {
        s = s.wrapping_add(i32::from(x));
    }
    s.wrapping_mul(128)
}

/// Zero-allocation `x86_64` `AVX2` `1.65-bit` VQ-LUT GEMV reading raw LE `f32` `row_scales_le`
/// directly without intermediate 256-row tile copies.
///
/// # Safety
/// Caller MUST confirm `std::is_x86_feature_detected!("avx2")` returned `true`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn vq165_gemv_le_scales_avx2(
    packed_matrix: &[u8],
    codebook_64: &[i8; 64],
    row_scales_le: &[u8],
    act_scale: f32,
    activations_i8: &[i8],
    rows: usize,
    cols: usize,
    out_f32: &mut [f32],
) {
    let row_bytes = vq165_packed_row_bytes(cols);
    let max_rows = rows.min(out_f32.len());
    let act_slice = &activations_i8[..cols.min(activations_i8.len())];

    for (r, out_slot) in out_f32.iter_mut().enumerate().take(max_rows) {
        let Some(r_off) = r.checked_mul(row_bytes) else {
            *out_slot = 0.0;
            continue;
        };
        if r_off.checked_add(row_bytes).is_none_or(|end| end > packed_matrix.len()) {
            *out_slot = 0.0;
            continue;
        }
        let dot = vq165_dot_packed_avx2(
            &packed_matrix[r_off..r_off + row_bytes],
            codebook_64,
            act_slice,
        );
        let so = r * 4;
        let r_scale = if so + 4 <= row_scales_le.len() {
            f32::from_le_bytes([
                row_scales_le[so],
                row_scales_le[so + 1],
                row_scales_le[so + 2],
                row_scales_le[so + 3],
            ])
        } else {
            1.0
        };
        *out_slot = ((dot as f32) * r_scale) * act_scale;
    }
}

/// Zero-allocation register-tiled `x86_64` `AVX-VNNI` (`{vex} vpdpbusd`) `1.65-bit` VQ-LUT GEMV
/// reading raw little-endian `f32` `row_scales_le` directly (`0` 256-row scale tile copies) and
/// accepting optional precomputed `bias_128_sum_x`.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn vq165_gemv_le_scales_avx2_vnni(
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

    let mut lut_u8 = [0u8; 64];
    for k in 0..64 {
        lut_u8[k] = (codebook_64[k] as u8) ^ 0x80;
    }
    let lp = lut_u8.as_ptr();
    let utbl0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.cast::<__m128i>()));
    let utbl1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(16).cast::<__m128i>()));
    let utbl2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(32).cast::<__m128i>()));
    let utbl3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(48).cast::<__m128i>()));

    let bias_128_sum_x = precomputed_bias_128_sum_x
        .unwrap_or_else(|| sum_i8_slice_avx2_vnni(act_slice).wrapping_mul(128));
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_3f = _mm256_set1_epi8(0x3F);

    let full_blocks = eff_cols / VQ165_BLOCK_WEIGHTS;
    let rem_cols = eff_cols % VQ165_BLOCK_WEIGHTS;
    let mut tail_i8 = [0i8; VQ165_BLOCK_WEIGHTS];
    let tail_ptr = if rem_cols > 0 {
        let base = full_blocks * VQ165_BLOCK_WEIGHTS;
        tail_i8[..rem_cols].copy_from_slice(&act_slice[base..base + rem_cols]);
        Some(tail_i8.as_ptr())
    } else {
        None
    };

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

    let m_base = packed_matrix.as_ptr();
    let x_base = act_slice.as_ptr();
    let mut r = 0usize;

    while r + 2 <= max_rows
        && r.checked_add(2)
            .and_then(|r2| r2.checked_mul(row_bytes))
            .is_some_and(|end2| end2 <= packed_matrix.len())
    {
        let mut acc0_a = _mm256_setzero_si256();
        let mut acc0_b = _mm256_setzero_si256();
        let mut acc1_a = _mm256_setzero_si256();
        let mut acc1_b = _mm256_setzero_si256();

        let w0_row = m_base.add(r * row_bytes);
        let w1_row = w0_row.add(row_bytes);

        for blk in 0..full_blocks {
            if blk + 2 < blocks {
                let pf_t0 = (blk + 2) * VQ165_BLOCK_BYTES;
                _mm_prefetch(w0_row.add(pf_t0).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(w1_row.add(pf_t0).cast::<i8>(), _MM_HINT_T0);
            }
            if blk + 4 < blocks {
                let pf_t1 = (blk + 4) * VQ165_BLOCK_BYTES;
                _mm_prefetch(w0_row.add(pf_t1).cast::<i8>(), _MM_HINT_T1);
                _mm_prefetch(w1_row.add(pf_t1).cast::<i8>(), _MM_HINT_T1);
            }
            let blk_off = blk * VQ165_BLOCK_BYTES;
            vq165_accum_one_block_2row_avx2_vnni(
                w0_row.add(blk_off),
                w1_row.add(blk_off),
                x_base.add(blk * VQ165_BLOCK_WEIGHTS),
                utbl0,
                utbl1,
                utbl2,
                utbl3,
                mask_0f,
                mask_3f,
                &mut acc0_a,
                &mut acc0_b,
                &mut acc1_a,
                &mut acc1_b,
            );
        }
        if let Some(tp) = tail_ptr {
            let blk_off = full_blocks * VQ165_BLOCK_BYTES;
            vq165_accum_one_block_2row_avx2_vnni(
                w0_row.add(blk_off),
                w1_row.add(blk_off),
                tp,
                utbl0,
                utbl1,
                utbl2,
                utbl3,
                mask_0f,
                mask_3f,
                &mut acc0_a,
                &mut acc0_b,
                &mut acc1_a,
                &mut acc1_b,
            );
        }

        let d0 = hsum256_epi32(_mm256_add_epi32(acc0_a, acc0_b)).wrapping_sub(bias_128_sum_x);
        let d1 = hsum256_epi32(_mm256_add_epi32(acc1_a, acc1_b)).wrapping_sub(bias_128_sum_x);

        out_f32[r] = ((d0 as f32) * read_scale(r)) * act_scale;
        out_f32[r + 1] = ((d1 as f32) * read_scale(r + 1)) * act_scale;
        r += 2;
    }

    while r < max_rows {
        let valid_bounds = r.checked_mul(row_bytes).and_then(|r_off| {
            r_off
                .checked_add(row_bytes)
                .filter(|&r_end| r_end <= packed_matrix.len())
                .map(|_| r_off)
        });
        if let Some(r_off) = valid_bounds {
            let dot = vq165_dot_prebiased_blocks_avx2_vnni(
                m_base.add(r_off),
                full_blocks,
                tail_ptr,
                utbl0,
                utbl1,
                utbl2,
                utbl3,
                x_base,
                bias_128_sum_x,
            );
            out_f32[r] = ((dot as f32) * read_scale(r)) * act_scale;
        } else {
            out_f32[r] = 0.0;
        }
        r += 1;
    }
}

/// Const-generic (`K in 1..=4`) monomorphized `AVX-VNNI` (`{vex} vpdpbusd`) `VQ-1.65b` multi-token
/// GEMM keeping all `K` token accumulators in dedicated YMM registers (`acc0..acc3`, `0` stack
/// spills of `[__m256i; 4]`) with `_mm_prefetch(..., _MM_HINT_T0)`.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`, `1 <= K <= 4`, and bounds checked.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn vq165_gemm_multi_token_avx2_vnni_const<const K: usize>(
    packed_matrix: &[u8],
    codebook_64: &[i8; 64],
    row_scales_le: &[u8],
    rows: usize,
    cols: usize,
    acts: [&[i8]; 4],
    act_scales: [f32; 4],
    outs: &mut [&mut [f32]; 4],
) {
    use core::arch::x86_64::*;
    debug_assert!(K >= 1 && K <= 4);

    let blocks = cols.div_ceil(VQ165_BLOCK_WEIGHTS);
    let row_bytes = vq165_packed_row_bytes(cols);
    if rows == 0 || cols == 0 || blocks == 0 || K == 0 {
        return;
    }
    let eff_cols = cols.min(blocks * VQ165_BLOCK_WEIGHTS);

    let mut lut_u8 = [0u8; 64];
    for i in 0..64 {
        lut_u8[i] = (codebook_64[i] as u8) ^ 0x80;
    }
    let lp = lut_u8.as_ptr();
    let utbl0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.cast::<__m128i>()));
    let utbl1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(16).cast::<__m128i>()));
    let utbl2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(32).cast::<__m128i>()));
    let utbl3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(lp.add(48).cast::<__m128i>()));

    let bias0 = sum_i8_slice_avx2_vnni(&acts[0][..eff_cols]).wrapping_mul(128);
    let bias1 = if K >= 2 {
        sum_i8_slice_avx2_vnni(&acts[1][..eff_cols]).wrapping_mul(128)
    } else {
        0
    };
    let bias2 = if K >= 3 {
        sum_i8_slice_avx2_vnni(&acts[2][..eff_cols]).wrapping_mul(128)
    } else {
        0
    };
    let bias3 = if K >= 4 {
        sum_i8_slice_avx2_vnni(&acts[3][..eff_cols]).wrapping_mul(128)
    } else {
        0
    };

    let full_blocks = eff_cols / VQ165_BLOCK_WEIGHTS;
    let rem_cols = eff_cols % VQ165_BLOCK_WEIGHTS;
    let mut tails = [[0i8; VQ165_BLOCK_WEIGHTS]; 4];
    if rem_cols > 0 {
        let base = full_blocks * VQ165_BLOCK_WEIGHTS;
        tails[0][..rem_cols].copy_from_slice(&acts[0][base..base + rem_cols]);
        if K >= 2 {
            tails[1][..rem_cols].copy_from_slice(&acts[1][base..base + rem_cols]);
        }
        if K >= 3 {
            tails[2][..rem_cols].copy_from_slice(&acts[2][base..base + rem_cols]);
        }
        if K >= 4 {
            tails[3][..rem_cols].copy_from_slice(&acts[3][base..base + rem_cols]);
        }
    }

    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_3f = _mm256_set1_epi8(0x3F);
    let m_base = packed_matrix.as_ptr();
    let x0_base = acts[0].as_ptr();
    let x1_base = if K >= 2 { acts[1].as_ptr() } else { x0_base };
    let x2_base = if K >= 3 { acts[2].as_ptr() } else { x0_base };
    let x3_base = if K >= 4 { acts[3].as_ptr() } else { x0_base };

    macro_rules! accum_block_const_k {
        ($wp_blk:expr, $acc0:ident, $acc1:ident, $acc2:ident, $acc3:ident, $p0:expr, $p1:expr, $p2:expr, $p3:expr) => {{
            for half in 0..2usize {
                let h_off = half * 32;
                let wp = ($wp_blk).add(h_off);
                let b0 = _mm256_loadu_si256(wp.cast::<__m256i>());
                let b1 = _mm256_loadu_si256(wp.add(64).cast::<__m256i>());
                let b2 = _mm256_loadu_si256(wp.add(128).cast::<__m256i>());

                let v0 = lut64_u8_shift_blend_avx2(
                    _mm256_and_si256(b0, mask_3f),
                    utbl0,
                    utbl1,
                    utbl2,
                    utbl3,
                    mask_0f,
                );
                $acc0 = _mm256_dpbusd_avx_epi32(
                    $acc0,
                    v0,
                    _mm256_loadu_si256(($p0).add(h_off).cast::<__m256i>()),
                );
                if K >= 2 {
                    $acc1 = _mm256_dpbusd_avx_epi32(
                        $acc1,
                        v0,
                        _mm256_loadu_si256(($p1).add(h_off).cast::<__m256i>()),
                    );
                }
                if K >= 3 {
                    $acc2 = _mm256_dpbusd_avx_epi32(
                        $acc2,
                        v0,
                        _mm256_loadu_si256(($p2).add(h_off).cast::<__m256i>()),
                    );
                }
                if K >= 4 {
                    $acc3 = _mm256_dpbusd_avx_epi32(
                        $acc3,
                        v0,
                        _mm256_loadu_si256(($p3).add(h_off).cast::<__m256i>()),
                    );
                }

                let m03 = _mm256_and_si256(_mm256_srli_epi16::<4>(mask_3f), mask_0f);
                let m3c = _mm256_andnot_si256(m03, mask_3f);
                let i1 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<6>(b0), m03),
                    _mm256_and_si256(_mm256_slli_epi16::<2>(b1), m3c),
                );
                let v1 = lut64_u8_shift_blend_avx2(i1, utbl0, utbl1, utbl2, utbl3, mask_0f);
                $acc0 = _mm256_dpbusd_avx_epi32(
                    $acc0,
                    v1,
                    _mm256_loadu_si256(($p0).add(64 + h_off).cast::<__m256i>()),
                );
                if K >= 2 {
                    $acc1 = _mm256_dpbusd_avx_epi32(
                        $acc1,
                        v1,
                        _mm256_loadu_si256(($p1).add(64 + h_off).cast::<__m256i>()),
                    );
                }
                if K >= 3 {
                    $acc2 = _mm256_dpbusd_avx_epi32(
                        $acc2,
                        v1,
                        _mm256_loadu_si256(($p2).add(64 + h_off).cast::<__m256i>()),
                    );
                }
                if K >= 4 {
                    $acc3 = _mm256_dpbusd_avx_epi32(
                        $acc3,
                        v1,
                        _mm256_loadu_si256(($p3).add(64 + h_off).cast::<__m256i>()),
                    );
                }

                let m30 = _mm256_andnot_si256(mask_0f, mask_3f);
                let i2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(b1), mask_0f),
                    _mm256_and_si256(_mm256_slli_epi16::<4>(b2), m30),
                );
                let v2 = lut64_u8_shift_blend_avx2(i2, utbl0, utbl1, utbl2, utbl3, mask_0f);
                $acc0 = _mm256_dpbusd_avx_epi32(
                    $acc0,
                    v2,
                    _mm256_loadu_si256(($p0).add(128 + h_off).cast::<__m256i>()),
                );
                if K >= 2 {
                    $acc1 = _mm256_dpbusd_avx_epi32(
                        $acc1,
                        v2,
                        _mm256_loadu_si256(($p1).add(128 + h_off).cast::<__m256i>()),
                    );
                }
                if K >= 3 {
                    $acc2 = _mm256_dpbusd_avx_epi32(
                        $acc2,
                        v2,
                        _mm256_loadu_si256(($p2).add(128 + h_off).cast::<__m256i>()),
                    );
                }
                if K >= 4 {
                    $acc3 = _mm256_dpbusd_avx_epi32(
                        $acc3,
                        v2,
                        _mm256_loadu_si256(($p3).add(128 + h_off).cast::<__m256i>()),
                    );
                }

                let i3 = _mm256_and_si256(_mm256_srli_epi16::<2>(b2), mask_3f);
                let v3 = lut64_u8_shift_blend_avx2(i3, utbl0, utbl1, utbl2, utbl3, mask_0f);
                $acc0 = _mm256_dpbusd_avx_epi32(
                    $acc0,
                    v3,
                    _mm256_loadu_si256(($p0).add(192 + h_off).cast::<__m256i>()),
                );
                if K >= 2 {
                    $acc1 = _mm256_dpbusd_avx_epi32(
                        $acc1,
                        v3,
                        _mm256_loadu_si256(($p1).add(192 + h_off).cast::<__m256i>()),
                    );
                }
                if K >= 3 {
                    $acc2 = _mm256_dpbusd_avx_epi32(
                        $acc2,
                        v3,
                        _mm256_loadu_si256(($p2).add(192 + h_off).cast::<__m256i>()),
                    );
                }
                if K >= 4 {
                    $acc3 = _mm256_dpbusd_avx_epi32(
                        $acc3,
                        v3,
                        _mm256_loadu_si256(($p3).add(192 + h_off).cast::<__m256i>()),
                    );
                }
            }
        }};
    }

    for r in 0..rows {
        let Some(r_off) = r.checked_mul(row_bytes) else {
            break;
        };
        if r_off.checked_add(row_bytes).is_none_or(|end| end > packed_matrix.len()) {
            break;
        }
        let w_row = m_base.add(r_off);
        if r + 1 < rows && r_off + 2 * row_bytes <= packed_matrix.len() {
            _mm_prefetch(w_row.add(row_bytes).cast::<i8>(), _MM_HINT_T0);
        }
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        for blk in 0..full_blocks {
            if blk + 2 < blocks {
                _mm_prefetch(w_row.add((blk + 2) * VQ165_BLOCK_BYTES).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(
                    w_row.add((blk + 2) * VQ165_BLOCK_BYTES + 128).cast::<i8>(),
                    _MM_HINT_T0,
                );
            }
            let col_base = blk * VQ165_BLOCK_WEIGHTS;
            accum_block_const_k!(
                w_row.add(blk * VQ165_BLOCK_BYTES),
                acc0,
                acc1,
                acc2,
                acc3,
                x0_base.add(col_base),
                x1_base.add(col_base),
                x2_base.add(col_base),
                x3_base.add(col_base)
            );
        }
        if rem_cols > 0 {
            accum_block_const_k!(
                w_row.add(full_blocks * VQ165_BLOCK_BYTES),
                acc0,
                acc1,
                acc2,
                acc3,
                tails[0].as_ptr(),
                tails[1].as_ptr(),
                tails[2].as_ptr(),
                tails[3].as_ptr()
            );
        }

        let s_off = r * 4;
        let rs = f32::from_le_bytes([
            row_scales_le[s_off],
            row_scales_le[s_off + 1],
            row_scales_le[s_off + 2],
            row_scales_le[s_off + 3],
        ]);
        let d0 = hsum256_epi32(acc0).wrapping_sub(bias0);
        outs[0][r] = ((d0 as f32) * rs) * act_scales[0];
        if K >= 2 {
            let d1 = hsum256_epi32(acc1).wrapping_sub(bias1);
            outs[1][r] = ((d1 as f32) * rs) * act_scales[1];
        }
        if K >= 3 {
            let d2 = hsum256_epi32(acc2).wrapping_sub(bias2);
            outs[2][r] = ((d2 as f32) * rs) * act_scales[2];
        }
        if K >= 4 {
            let d3 = hsum256_epi32(acc3).wrapping_sub(bias3);
            outs[3][r] = ((d3 as f32) * rs) * act_scales[3];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn vq165_gemm_multi_token_avx2_vnni(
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
    match k_active.min(4) {
        0 => {}
        1 => vq165_gemm_multi_token_avx2_vnni_const::<1>(
            packed_matrix,
            codebook_64,
            row_scales_le,
            rows,
            cols,
            acts,
            act_scales,
            outs,
        ),
        2 => vq165_gemm_multi_token_avx2_vnni_const::<2>(
            packed_matrix,
            codebook_64,
            row_scales_le,
            rows,
            cols,
            acts,
            act_scales,
            outs,
        ),
        3 => vq165_gemm_multi_token_avx2_vnni_const::<3>(
            packed_matrix,
            codebook_64,
            row_scales_le,
            rows,
            cols,
            acts,
            act_scales,
            outs,
        ),
        _ => vq165_gemm_multi_token_avx2_vnni_const::<4>(
            packed_matrix,
            codebook_64,
            row_scales_le,
            rows,
            cols,
            acts,
            act_scales,
            outs,
        ),
    }
}

/// Bit-exact `x86_64` `AVX-VNNI` (`{vex} vpdpbusd`) signed `i8 x i8 -> f32` row-range GEMV
/// (`simd_cols = cols & !31`, `0` ULP `mul_scales_first` parity).
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true` and slice bounds were verified.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemv_i8_rows_avx2_vnni(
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

    let simd_cols = cols & !31;
    let bias_128_sum_x = sum_i8_slice_avx2_vnni(&act_i8[..simd_cols]).wrapping_mul(128);
    let sign_flip = _mm256_set1_epi8(-128i8);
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
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut a2 = _mm256_setzero_si256();
        let mut a3 = _mm256_setzero_si256();
        let mut c = 0usize;
        while c + 32 <= cols {
            if c + 256 < cols {
                _mm_prefetch(p0.add(c + 256).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(p1.add(c + 256).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(p2.add(c + 256).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(p3.add(c + 256).cast::<i8>(), _MM_HINT_T0);
            }
            let vx = _mm256_loadu_si256(x_base.add(c).cast::<__m256i>());
            let w0 = _mm256_xor_si256(_mm256_loadu_si256(p0.add(c).cast::<__m256i>()), sign_flip);
            let w1 = _mm256_xor_si256(_mm256_loadu_si256(p1.add(c).cast::<__m256i>()), sign_flip);
            let w2 = _mm256_xor_si256(_mm256_loadu_si256(p2.add(c).cast::<__m256i>()), sign_flip);
            let w3 = _mm256_xor_si256(_mm256_loadu_si256(p3.add(c).cast::<__m256i>()), sign_flip);
            a0 = _mm256_dpbusd_avx_epi32(a0, w0, vx);
            a1 = _mm256_dpbusd_avx_epi32(a1, w1, vx);
            a2 = _mm256_dpbusd_avx_epi32(a2, w2, vx);
            a3 = _mm256_dpbusd_avx_epi32(a3, w3, vx);
            c += 32;
        }
        let mut d0 = hsum256_epi32(a0).wrapping_sub(bias_128_sum_x);
        let mut d1 = hsum256_epi32(a1).wrapping_sub(bias_128_sum_x);
        let mut d2 = hsum256_epi32(a2).wrapping_sub(bias_128_sum_x);
        let mut d3 = hsum256_epi32(a3).wrapping_sub(bias_128_sum_x);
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
        let mut acc = _mm256_setzero_si256();
        let mut c = 0usize;
        while c + 32 <= cols {
            if c + 256 < cols {
                _mm_prefetch(p.add(c + 256).cast::<i8>(), _MM_HINT_T0);
            }
            let vx = _mm256_loadu_si256(x_base.add(c).cast::<__m256i>());
            let vw = _mm256_xor_si256(_mm256_loadu_si256(p.add(c).cast::<__m256i>()), sign_flip);
            acc = _mm256_dpbusd_avx_epi32(acc, vw, vx);
            c += 32;
        }
        let mut dot = hsum256_epi32(acc).wrapping_sub(bias_128_sum_x);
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

/// Pure `AVX2` (non-VNNI) overflow-free signed `i8 x i8 -> f32` row-range GEMV using
/// `_mm256_cvtepi8_epi16` + `_mm256_madd_epi16` (`0` `i16` saturation, `0` ULP parity).
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2`] returned `true` and slice bounds were verified.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemv_i8_rows_avx2(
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

    let w_base = weights_u8.as_ptr();
    let x_base = act_i8.as_ptr();
    let n_rows = row_end.saturating_sub(row_start).min(out_f32.len());
    let mut i = 0usize;

    while i + 2 <= n_rows {
        let r0 = row_start + i;
        let p0 = w_base.add(r0 * cols);
        let p1 = p0.add(cols);
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut c = 0usize;
        while c + 32 <= cols {
            let x_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(x_base.add(c).cast::<__m128i>()));
            let x_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(x_base.add(c + 16).cast::<__m128i>()));
            let w0_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(c).cast::<__m128i>()));
            let w0_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(c + 16).cast::<__m128i>()));
            let w1_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(c).cast::<__m128i>()));
            let w1_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(c + 16).cast::<__m128i>()));
            a0 = _mm256_add_epi32(
                a0,
                _mm256_add_epi32(_mm256_madd_epi16(w0_lo, x_lo), _mm256_madd_epi16(w0_hi, x_hi)),
            );
            a1 = _mm256_add_epi32(
                a1,
                _mm256_add_epi32(_mm256_madd_epi16(w1_lo, x_lo), _mm256_madd_epi16(w1_hi, x_hi)),
            );
            c += 32;
        }
        let mut d0 = hsum256_epi32(a0);
        let mut d1 = hsum256_epi32(a1);
        while c < cols {
            let xv = i32::from(*x_base.add(c));
            d0 = d0.wrapping_add(i32::from(*p0.add(c) as i8) * xv);
            d1 = d1.wrapping_add(i32::from(*p1.add(c) as i8) * xv);
            c += 1;
        }
        for (k, dot) in [d0, d1].into_iter().enumerate() {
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
        i += 2;
    }

    while i < n_rows {
        let r = row_start + i;
        let p = w_base.add(r * cols);
        let mut acc = _mm256_setzero_si256();
        let mut c = 0usize;
        while c + 32 <= cols {
            let x_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(x_base.add(c).cast::<__m128i>()));
            let x_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(x_base.add(c + 16).cast::<__m128i>()));
            let w_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(c).cast::<__m128i>()));
            let w_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(c + 16).cast::<__m128i>()));
            acc = _mm256_add_epi32(
                acc,
                _mm256_add_epi32(_mm256_madd_epi16(w_lo, x_lo), _mm256_madd_epi16(w_hi, x_hi)),
            );
            c += 32;
        }
        let mut dot = hsum256_epi32(acc);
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

/// Const-generic (`K in 1..=4`) monomorphized L1-tiled `AVX-VNNI` (`{vex} vpdpbusd`) signed
/// `i8 x i8 -> f32` GEMM keeping all `2 × K` row-token accumulators in dedicated YMM registers
/// (`0` `[__m256i; 4]` stack spills) with `_mm_prefetch(..., _MM_HINT_T0)`.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`, `1 <= K <= 4`, and slice bounds checked.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_i8_multi_token_avx2_vnni_const<const K: usize>(
    weights_u8: &[u8],
    row_scales_le: &[u8],
    cols: usize,
    row_start: usize,
    row_end: usize,
    acts: [&[i8]; 4],
    act_scales: [f32; 4],
    mul_scales_first: bool,
    outs: &mut [&mut [f32]; 4],
) {
    use core::arch::x86_64::*;
    debug_assert!(K >= 1 && K <= 4);

    let simd_cols = cols & !31;
    let bias0 = sum_i8_slice_avx2_vnni(&acts[0][..simd_cols]).wrapping_mul(128);
    let bias1 = if K >= 2 {
        sum_i8_slice_avx2_vnni(&acts[1][..simd_cols]).wrapping_mul(128)
    } else {
        0
    };
    let bias2 = if K >= 3 {
        sum_i8_slice_avx2_vnni(&acts[2][..simd_cols]).wrapping_mul(128)
    } else {
        0
    };
    let bias3 = if K >= 4 {
        sum_i8_slice_avx2_vnni(&acts[3][..simd_cols]).wrapping_mul(128)
    } else {
        0
    };
    let sign_flip = _mm256_set1_epi8(-128i8);
    let w_base = weights_u8.as_ptr();
    let x0_ptr = acts[0].as_ptr();
    let x1_ptr = if K >= 2 { acts[1].as_ptr() } else { x0_ptr };
    let x2_ptr = if K >= 3 { acts[2].as_ptr() } else { x0_ptr };
    let x3_ptr = if K >= 4 { acts[3].as_ptr() } else { x0_ptr };
    let n_rows = row_end.saturating_sub(row_start);

    let finish_out = |dot: i32, rs: f32, ascl: f32| -> f32 {
        if mul_scales_first {
            (dot as f32) * (rs * ascl)
        } else {
            ((dot as f32) * rs) * ascl
        }
    };

    let mut i = 0usize;
    while i + 2 <= n_rows {
        let r0 = row_start + i;
        let p0 = w_base.add(r0 * cols);
        let p1 = p0.add(cols);
        if i + 4 <= n_rows {
            _mm_prefetch(p1.add(cols).cast::<i8>(), _MM_HINT_T0);
            _mm_prefetch(p1.add(2 * cols).cast::<i8>(), _MM_HINT_T0);
        }
        let mut a0_0 = _mm256_setzero_si256();
        let mut a0_1 = _mm256_setzero_si256();
        let mut a0_2 = _mm256_setzero_si256();
        let mut a0_3 = _mm256_setzero_si256();
        let mut a1_0 = _mm256_setzero_si256();
        let mut a1_1 = _mm256_setzero_si256();
        let mut a1_2 = _mm256_setzero_si256();
        let mut a1_3 = _mm256_setzero_si256();

        let mut c = 0usize;
        while c + 32 <= cols {
            if c + 256 < cols {
                _mm_prefetch(p0.add(c + 256).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(p1.add(c + 256).cast::<i8>(), _MM_HINT_T0);
            }
            let w0 = _mm256_xor_si256(_mm256_loadu_si256(p0.add(c).cast::<__m256i>()), sign_flip);
            let w1 = _mm256_xor_si256(_mm256_loadu_si256(p1.add(c).cast::<__m256i>()), sign_flip);

            let vx0 = _mm256_loadu_si256(x0_ptr.add(c).cast::<__m256i>());
            a0_0 = _mm256_dpbusd_avx_epi32(a0_0, w0, vx0);
            a1_0 = _mm256_dpbusd_avx_epi32(a1_0, w1, vx0);
            if K >= 2 {
                let vx1 = _mm256_loadu_si256(x1_ptr.add(c).cast::<__m256i>());
                a0_1 = _mm256_dpbusd_avx_epi32(a0_1, w0, vx1);
                a1_1 = _mm256_dpbusd_avx_epi32(a1_1, w1, vx1);
            }
            if K >= 3 {
                let vx2 = _mm256_loadu_si256(x2_ptr.add(c).cast::<__m256i>());
                a0_2 = _mm256_dpbusd_avx_epi32(a0_2, w0, vx2);
                a1_2 = _mm256_dpbusd_avx_epi32(a1_2, w1, vx2);
            }
            if K >= 4 {
                let vx3 = _mm256_loadu_si256(x3_ptr.add(c).cast::<__m256i>());
                a0_3 = _mm256_dpbusd_avx_epi32(a0_3, w0, vx3);
                a1_3 = _mm256_dpbusd_avx_epi32(a1_3, w1, vx3);
            }
            c += 32;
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

        macro_rules! store_2row_tok {
            ($t:expr, $acc_r0:ident, $acc_r1:ident, $bias_t:ident, $xp:ident) => {{
                let mut d0 = hsum256_epi32($acc_r0).wrapping_sub($bias_t);
                let mut d1 = hsum256_epi32($acc_r1).wrapping_sub($bias_t);
                let mut cc = c;
                while cc < cols {
                    let xv = i32::from(*$xp.add(cc));
                    d0 = d0.wrapping_add(i32::from(*p0.add(cc) as i8) * xv);
                    d1 = d1.wrapping_add(i32::from(*p1.add(cc) as i8) * xv);
                    cc += 1;
                }
                outs[$t][i] = finish_out(d0, rs0, act_scales[$t]);
                outs[$t][i + 1] = finish_out(d1, rs1, act_scales[$t]);
            }};
        }
        store_2row_tok!(0, a0_0, a1_0, bias0, x0_ptr);
        if K >= 2 {
            store_2row_tok!(1, a0_1, a1_1, bias1, x1_ptr);
        }
        if K >= 3 {
            store_2row_tok!(2, a0_2, a1_2, bias2, x2_ptr);
        }
        if K >= 4 {
            store_2row_tok!(3, a0_3, a1_3, bias3, x3_ptr);
        }
        i += 2;
    }

    while i < n_rows {
        let r = row_start + i;
        let p = w_base.add(r * cols);
        let mut a0_0 = _mm256_setzero_si256();
        let mut a0_1 = _mm256_setzero_si256();
        let mut a0_2 = _mm256_setzero_si256();
        let mut a0_3 = _mm256_setzero_si256();
        let mut c = 0usize;
        while c + 32 <= cols {
            if c + 256 < cols {
                _mm_prefetch(p.add(c + 256).cast::<i8>(), _MM_HINT_T0);
            }
            let w0 = _mm256_xor_si256(_mm256_loadu_si256(p.add(c).cast::<__m256i>()), sign_flip);
            a0_0 = _mm256_dpbusd_avx_epi32(
                a0_0,
                w0,
                _mm256_loadu_si256(x0_ptr.add(c).cast::<__m256i>()),
            );
            if K >= 2 {
                a0_1 = _mm256_dpbusd_avx_epi32(
                    a0_1,
                    w0,
                    _mm256_loadu_si256(x1_ptr.add(c).cast::<__m256i>()),
                );
            }
            if K >= 3 {
                a0_2 = _mm256_dpbusd_avx_epi32(
                    a0_2,
                    w0,
                    _mm256_loadu_si256(x2_ptr.add(c).cast::<__m256i>()),
                );
            }
            if K >= 4 {
                a0_3 = _mm256_dpbusd_avx_epi32(
                    a0_3,
                    w0,
                    _mm256_loadu_si256(x3_ptr.add(c).cast::<__m256i>()),
                );
            }
            c += 32;
        }
        let so = r * 4;
        let rs = f32::from_le_bytes([
            row_scales_le[so],
            row_scales_le[so + 1],
            row_scales_le[so + 2],
            row_scales_le[so + 3],
        ]);
        macro_rules! store_1row_tok {
            ($t:expr, $acc:ident, $bias_t:ident, $xp:ident) => {{
                let mut d0 = hsum256_epi32($acc).wrapping_sub($bias_t);
                let mut cc = c;
                while cc < cols {
                    d0 = d0.wrapping_add(i32::from(*p.add(cc) as i8) * i32::from(*$xp.add(cc)));
                    cc += 1;
                }
                outs[$t][i] = finish_out(d0, rs, act_scales[$t]);
            }};
        }
        store_1row_tok!(0, a0_0, bias0, x0_ptr);
        if K >= 2 {
            store_1row_tok!(1, a0_1, bias1, x1_ptr);
        }
        if K >= 3 {
            store_1row_tok!(2, a0_2, bias2, x2_ptr);
        }
        if K >= 4 {
            store_1row_tok!(3, a0_3, bias3, x3_ptr);
        }
        i += 1;
    }
}

/// Multi-token (`k in 1..=4`) L1-tiled `AVX-VNNI` (`{vex} vpdpbusd`) signed `i8 x i8 -> f32` GEMM
/// dispatching to monomorphized [`gemm_i8_multi_token_avx2_vnni_const`] (`0` YMM stack spills).
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true` and slice bounds were verified.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_i8_multi_token_avx2_vnni(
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
    match k_active.min(4) {
        0 => {}
        1 => gemm_i8_multi_token_avx2_vnni_const::<1>(
            weights_u8,
            row_scales_le,
            cols,
            row_start,
            row_end,
            acts,
            act_scales,
            mul_scales_first,
            outs,
        ),
        2 => gemm_i8_multi_token_avx2_vnni_const::<2>(
            weights_u8,
            row_scales_le,
            cols,
            row_start,
            row_end,
            acts,
            act_scales,
            mul_scales_first,
            outs,
        ),
        3 => gemm_i8_multi_token_avx2_vnni_const::<3>(
            weights_u8,
            row_scales_le,
            cols,
            row_start,
            row_end,
            acts,
            act_scales,
            mul_scales_first,
            outs,
        ),
        _ => gemm_i8_multi_token_avx2_vnni_const::<4>(
            weights_u8,
            row_scales_le,
            cols,
            row_start,
            row_end,
            acts,
            act_scales,
            mul_scales_first,
            outs,
        ),
    }
}

/// Multi-token (`k in 2..=4`) L1-tiled pure `AVX2` (non-VNNI) signed `i8 x i8 -> f32` GEMM.
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2`] returned `true` and slice bounds were verified.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_i8_multi_token_avx2(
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
    let w_base = weights_u8.as_ptr();
    let n_rows = row_end.saturating_sub(row_start);

    for i in 0..n_rows {
        let r = row_start + i;
        let p = w_base.add(r * cols);
        let mut a0 = [_mm256_setzero_si256(); 4];
        let mut c = 0usize;
        while c + 32 <= cols {
            let w_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(c).cast::<__m128i>()));
            let w_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(c + 16).cast::<__m128i>()));
            for t in 0..k {
                let xp = acts[t].as_ptr().add(c);
                let x_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>()));
                let x_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>()));
                a0[t] = _mm256_add_epi32(
                    a0[t],
                    _mm256_add_epi32(
                        _mm256_madd_epi16(w_lo, x_lo),
                        _mm256_madd_epi16(w_hi, x_hi),
                    ),
                );
            }
            c += 32;
        }
        let so = r * 4;
        let rs = f32::from_le_bytes([
            row_scales_le[so],
            row_scales_le[so + 1],
            row_scales_le[so + 2],
            row_scales_le[so + 3],
        ]);
        for t in 0..k {
            let mut d0 = hsum256_epi32(a0[t]);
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
    }
}

/// Unified Runtime CPUID Dispatcher (`AVX-512 VBMI+VNNI` -> `AVX-VNNI` -> `AVX2` -> `Scalar`) for
/// `DHSLAB02` `1.65-bit` cold-cortex experts (`openspec/specs/slab-and-lut-engine/spec.md` §3).
#[derive(Debug)]
pub struct Vq165LutDispatcher {
    avx512_vbmi_vnni_available: bool,
    avx2_vnni_available: bool,
    avx2_available: bool,
    force_scalar: AtomicBool,
    force_avx2_max: AtomicBool,
    force_pure_avx2: AtomicBool,
    avx512_calls: AtomicU64,
    avx2_vnni_calls: AtomicU64,
    avx2_calls: AtomicU64,
    fallback_count: AtomicU64,
}

impl Default for Vq165LutDispatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Vq165LutDispatcher {
    #[must_use]
    pub fn new() -> Self {
        let avx512_vbmi_vnni_available = host_supports_avx512_vbmi_vnni();
        let avx2_vnni_available = host_supports_avx2_vnni();
        let avx2_available = host_supports_avx2();

        Self {
            avx512_vbmi_vnni_available,
            avx2_vnni_available,
            avx2_available,
            force_scalar: AtomicBool::new(false),
            force_avx2_max: AtomicBool::new(false),
            force_pure_avx2: AtomicBool::new(false),
            avx512_calls: AtomicU64::new(0),
            avx2_vnni_calls: AtomicU64::new(0),
            avx2_calls: AtomicU64::new(0),
            fallback_count: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub const fn avx512_available(&self) -> bool {
        self.avx512_vbmi_vnni_available
    }

    #[must_use]
    pub const fn avx2_vnni_available(&self) -> bool {
        self.avx2_vnni_available
    }

    #[inline]
    #[must_use]
    pub(crate) fn can_use_avx512(&self) -> bool {
        self.avx512_vbmi_vnni_available
            && !self.force_scalar.load(Ordering::Acquire)
            && !self.force_avx2_max.load(Ordering::Acquire)
            && !self.force_pure_avx2.load(Ordering::Acquire)
    }

    #[inline]
    #[must_use]
    pub(crate) fn can_use_avx2_vnni(&self) -> bool {
        self.avx2_vnni_available
            && !self.force_scalar.load(Ordering::Acquire)
            && !self.force_pure_avx2.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn record_avx2_vnni_call(&self) {
        self.avx2_vnni_calls.fetch_add(1, Ordering::AcqRel);
        self.avx2_calls.fetch_add(1, Ordering::AcqRel);
    }

    #[must_use]
    pub const fn avx2_available(&self) -> bool {
        self.avx2_available
    }

    pub fn set_force_scalar(&self, force: bool) {
        self.force_scalar.store(force, Ordering::Release);
    }

    pub fn set_force_avx2_max(&self, force: bool) {
        self.force_avx2_max.store(force, Ordering::Release);
    }

    pub fn set_force_pure_avx2(&self, force: bool) {
        self.force_pure_avx2.store(force, Ordering::Release);
    }

    #[must_use]
    pub fn avx512_calls(&self) -> u64 {
        self.avx512_calls.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn avx2_vnni_calls(&self) -> u64 {
        self.avx2_vnni_calls.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn avx2_calls(&self) -> u64 {
        self.avx2_calls.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn fallback_count(&self) -> u64 {
        self.fallback_count.load(Ordering::Acquire)
    }

    /// Checked single-row `1.65-bit` VQ dot product returning `(dot_i32, backend_used)`
    /// (`_mm256_loadu_si256` unaligned-safe: zero scalar fallback on unaligned row subslices).
    #[must_use]
    pub fn dot_packed_checked(
        &self,
        packed_row: &[u8],
        codebook_64: &[i8; 64],
        activations_i8: &[i8],
        expected_crc32c: Option<u32>,
        activation_scale: f32,
    ) -> (i32, SimdLutBackend) {
        let needed = vq165_packed_row_bytes(activations_i8.len());
        let crc_ok = match expected_crc32c {
            Some(exp) => crc32c(packed_row) == exp,
            None => true,
        };
        let valid = !self.force_scalar.load(Ordering::Acquire)
            && activation_scale.is_finite()
            && packed_row.len() >= needed
            && crc_ok;

        if valid && self.can_use_avx512() {
            #[cfg(target_arch = "x86_64")]
            {
                self.avx512_calls.fetch_add(1, Ordering::AcqRel);
                // SAFETY: `self.avx512_vbmi_vnni_available` verified all 5 AVX-512 flags via CPUID;
                // `vq165_dot_packed_avx512` uses `core::ptr::read_unaligned`.
                let res = unsafe { vq165_dot_packed_avx512(packed_row, codebook_64, activations_i8) };
                return (res, SimdLutBackend::Avx512VbmiVnni);
            }
        }

        if valid && self.can_use_avx2_vnni() {
            #[cfg(target_arch = "x86_64")]
            {
                self.record_avx2_vnni_call();
                // SAFETY: `self.avx2_vnni_available` verified `avx2` + `avxvnni` via CPUID;
                // `vq165_dot_packed_avx2_vnni` uses `_mm256_loadu_si256`.
                let res =
                    unsafe { vq165_dot_packed_avx2_vnni(packed_row, codebook_64, activations_i8) };
                return (res, SimdLutBackend::Avx2);
            }
        }

        if valid && self.avx2_available {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                self.avx2_calls.fetch_add(1, Ordering::AcqRel);
                // SAFETY: `self.avx2_available` verified `avx2` via CPUID;
                // `vq165_dot_packed_avx2` uses `_mm256_loadu_si256`.
                let res = unsafe { vq165_dot_packed_avx2(packed_row, codebook_64, activations_i8) };
                return (res, SimdLutBackend::Avx2);
            }
        }

        self.fallback_count.fetch_add(1, Ordering::AcqRel);
        (
            vq165_dot_packed_scalar_i32(packed_row, codebook_64, activations_i8),
            SimdLutBackend::ScalarFallback,
        )
    }

    /// Checked zero-allocation `1.65-bit` VQ GEMV returning the active [`SimdLutBackend`]
    /// (`_mm256_loadu_si256` unaligned-safe).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_checked(
        &self,
        packed_matrix: &[u8],
        codebook_64: &[i8; 64],
        row_scales: &[f32],
        act_scale: f32,
        activations_i8: &[i8],
        rows: usize,
        cols: usize,
        out_f32: &mut [f32],
        expected_crc32c: Option<u32>,
    ) -> SimdLutBackend {
        let Some(needed) = rows.checked_mul(vq165_packed_row_bytes(cols)) else {
            self.fallback_count.fetch_add(1, Ordering::AcqRel);
            return SimdLutBackend::ScalarFallback;
        };
        let crc_ok = match expected_crc32c {
            Some(exp) => crc32c(packed_matrix) == exp,
            None => true,
        };
        let scales_ok = act_scale.is_finite()
            && row_scales.len() >= rows
            && row_scales[..rows].iter().all(|s| s.is_finite());
        let valid = !self.force_scalar.load(Ordering::Acquire)
            && scales_ok
            && packed_matrix.len() >= needed
            && activations_i8.len() >= cols
            && out_f32.len() >= rows
            && crc_ok;

        if valid && self.can_use_avx512() {
            #[cfg(target_arch = "x86_64")]
            {
                self.avx512_calls.fetch_add(1, Ordering::AcqRel);
                // SAFETY: `self.avx512_vbmi_vnni_available` verified via CPUID and bounds checked above.
                unsafe {
                    vq165_gemv_avx512(
                        packed_matrix,
                        codebook_64,
                        row_scales,
                        act_scale,
                        activations_i8,
                        rows,
                        cols,
                        out_f32,
                    );
                }
                return SimdLutBackend::Avx512VbmiVnni;
            }
        }

        if valid && self.can_use_avx2_vnni() {
            #[cfg(target_arch = "x86_64")]
            {
                self.record_avx2_vnni_call();
                // SAFETY: `self.avx2_vnni_available` verified via CPUID and bounds checked above.
                unsafe {
                    vq165_gemv_avx2_vnni(
                        packed_matrix,
                        codebook_64,
                        row_scales,
                        act_scale,
                        activations_i8,
                        rows,
                        cols,
                        out_f32,
                    );
                }
                return SimdLutBackend::Avx2;
            }
        }

        if valid && self.avx2_available {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                self.avx2_calls.fetch_add(1, Ordering::AcqRel);
                // SAFETY: `self.avx2_available` verified via CPUID and bounds checked above.
                unsafe {
                    vq165_gemv_avx2(
                        packed_matrix,
                        codebook_64,
                        row_scales,
                        act_scale,
                        activations_i8,
                        rows,
                        cols,
                        out_f32,
                    );
                }
                return SimdLutBackend::Avx2;
            }
        }

        self.fallback_count.fetch_add(1, Ordering::AcqRel);
        vq165_gemv_scalar_f32(
            packed_matrix,
            codebook_64,
            row_scales,
            act_scale,
            activations_i8,
            rows,
            cols,
            out_f32,
        );
        SimdLutBackend::ScalarFallback
    }

    /// Untiled zero-allocation `1.65-bit` VQ GEMV reading raw LE `f32` `row_scales_le` directly
    /// from the `VQFF` payload (`0` 256-row scale tile copies) and accepting an optional hoisted
    /// `precomputed_bias_128_sum_x = Some(128 * sum(activations_i8[..cols]))`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_le_scales_checked(
        &self,
        packed_matrix: &[u8],
        codebook_64: &[i8; 64],
        row_scales_le: &[u8],
        act_scale: f32,
        activations_i8: &[i8],
        precomputed_bias_128_sum_x: Option<i32>,
        rows: usize,
        cols: usize,
        out_f32: &mut [f32],
    ) -> SimdLutBackend {
        if rows == 0 {
            return if self.can_use_avx512() {
                SimdLutBackend::Avx512VbmiVnni
            } else if self.avx2_available && !self.force_scalar.load(Ordering::Acquire) {
                SimdLutBackend::Avx2
            } else {
                SimdLutBackend::ScalarFallback
            };
        }
        let row_bytes = vq165_packed_row_bytes(cols);
        let (Some(needed_m), Some(needed_s)) =
            (rows.checked_mul(row_bytes), rows.checked_mul(4))
        else {
            self.fallback_count.fetch_add(1, Ordering::AcqRel);
            return SimdLutBackend::ScalarFallback;
        };
        let valid = !self.force_scalar.load(Ordering::Acquire)
            && act_scale.is_finite()
            && cols > 0
            && row_bytes > 0
            && packed_matrix.len() >= needed_m
            && row_scales_le.len() >= needed_s
            && activations_i8.len() >= cols
            && out_f32.len() >= rows;

        if valid && self.can_use_avx512() {
            #[cfg(target_arch = "x86_64")]
            {
                self.avx512_calls.fetch_add(1, Ordering::Relaxed);
                // SAFETY: CPUID verified AVX-512 VBMI+VNNI and all slice bounds checked above.
                unsafe {
                    crate::simd_avx512::vq165_gemv_le_scales_avx512(
                        packed_matrix,
                        codebook_64,
                        row_scales_le,
                        act_scale,
                        activations_i8,
                        precomputed_bias_128_sum_x,
                        rows,
                        cols,
                        out_f32,
                    );
                }
                return SimdLutBackend::Avx512VbmiVnni;
            }
        }

        if valid && self.can_use_avx2_vnni() {
            #[cfg(target_arch = "x86_64")]
            {
                self.avx2_vnni_calls.fetch_add(1, Ordering::Relaxed);
                self.avx2_calls.fetch_add(1, Ordering::Relaxed);
                // SAFETY: CPUID verified AVX2+AVX-VNNI and all slice bounds checked above.
                unsafe {
                    vq165_gemv_le_scales_avx2_vnni(
                        packed_matrix,
                        codebook_64,
                        row_scales_le,
                        act_scale,
                        activations_i8,
                        precomputed_bias_128_sum_x,
                        rows,
                        cols,
                        out_f32,
                    );
                }
                return SimdLutBackend::Avx2;
            }
        }

        if valid && self.avx2_available {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                self.avx2_calls.fetch_add(1, Ordering::Relaxed);
                // SAFETY: CPUID verified AVX2 and all slice bounds checked above.
                unsafe {
                    vq165_gemv_le_scales_avx2(
                        packed_matrix,
                        codebook_64,
                        row_scales_le,
                        act_scale,
                        activations_i8,
                        rows,
                        cols,
                        out_f32,
                    );
                }
                return SimdLutBackend::Avx2;
            }
        }

        self.fallback_count.fetch_add(1, Ordering::Relaxed);
        let max_rows = rows.min(out_f32.len());
        let act_slice = &activations_i8[..cols.min(activations_i8.len())];
        for (r, out_slot) in out_f32.iter_mut().enumerate().take(max_rows) {
            let Some(r_off) = r.checked_mul(row_bytes) else {
                *out_slot = 0.0;
                continue;
            };
            if r_off.checked_add(row_bytes).is_none_or(|end| end > packed_matrix.len()) {
                *out_slot = 0.0;
                continue;
            }
            let dot = vq165_dot_packed_scalar_i32(
                &packed_matrix[r_off..r_off + row_bytes],
                codebook_64,
                act_slice,
            );
            let so = r * 4;
            let rs = if so + 4 <= row_scales_le.len() {
                f32::from_le_bytes([
                    row_scales_le[so],
                    row_scales_le[so + 1],
                    row_scales_le[so + 2],
                    row_scales_le[so + 3],
                ])
            } else {
                1.0
            };
            *out_slot = ((dot as f32) * rs) * act_scale;
        }
        SimdLutBackend::ScalarFallback
    }
}

// ============================================================================
// [C-OPT-7] Zero-Copy AVX2 NF4_G32 (68 B -> 128 f32) & I8RowScale (132 B -> 128 f32) Dequantizers
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dequantize_nf4_g32_row_128_avx2(
    packed_68: &[u8; 68],
    codebook_16: &[f32; 16],
    dst_128: &mut [f32; 128],
) {
    use core::arch::x86_64::*;

    let super_scale = saebyeok_core::f16_le_to_f32([packed_68[64], packed_68[65]]);
    if !super_scale.is_finite() || super_scale == 0.0 {
        dst_128.fill(0.0);
        return;
    }
    let sub_scales = [
        f32::from(packed_68[66] & 0x0F),
        f32::from((packed_68[66] >> 4) & 0x0F),
        f32::from(packed_68[67] & 0x0F),
        f32::from((packed_68[67] >> 4) & 0x0F),
    ];

    let cb_lo = _mm256_loadu_ps(codebook_16.as_ptr());
    let cb_hi = _mm256_loadu_ps(codebook_16.as_ptr().add(8));
    let mask_0f = _mm_set1_epi8(0x0F);
    let src_ptr = packed_68.as_ptr();
    let dst_ptr = dst_128.as_mut_ptr();

    for g in 0..4usize {
        let eff_s = super_scale * sub_scales[g];
        let v_eff_s = _mm256_set1_ps(eff_s);
        let raw16 = _mm_loadu_si128(src_ptr.add(g * 16).cast::<__m128i>());
        let lo16 = _mm_and_si128(raw16, mask_0f);
        let hi16 = _mm_and_si128(_mm_srli_epi16::<4>(raw16), mask_0f);

        // Interleave [lo_0, hi_0, lo_1, hi_1, ..., lo_15, hi_15] matching Nf4G32Quantizer::dequantize_row_128
        let nib_0_15 = _mm_unpacklo_epi8(lo16, hi16);
        let nib_16_31 = _mm_unpackhi_epi8(lo16, hi16);

        let halves = [
            nib_0_15,
            _mm_srli_si128::<8>(nib_0_15),
            nib_16_31,
            _mm_srli_si128::<8>(nib_16_31),
        ];
        let g_dst = dst_ptr.add(g * 32);
        for (h, &nib8) in halves.iter().enumerate() {
            let idx8 = _mm256_cvtepu8_epi32(nib8);
            let v_lo = _mm256_permutevar8x32_ps(cb_lo, idx8);
            let v_hi = _mm256_permutevar8x32_ps(cb_hi, idx8);
            let sel = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(idx8));
            let v_cb = _mm256_blendv_ps(v_lo, v_hi, sel);
            _mm256_storeu_ps(g_dst.add(h * 8), _mm256_mul_ps(v_cb, v_eff_s));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dequantize_i8_row_128_avx2(raw_132: &[u8; 132], dst_128: &mut [f32; 128]) {
    use core::arch::x86_64::*;

    let scale = f32::from_le_bytes([raw_132[128], raw_132[129], raw_132[130], raw_132[131]]);
    let safe_scale = if scale.is_finite() { scale } else { 0.0 };
    if safe_scale == 0.0 {
        dst_128.fill(0.0);
        return;
    }
    let v_scale = _mm256_set1_ps(safe_scale);
    let src_ptr = raw_132.as_ptr();
    let dst_ptr = dst_128.as_mut_ptr();
    for k in 0..16usize {
        let q8 = _mm_loadl_epi64(src_ptr.add(k * 8).cast::<__m128i>());
        let qi32 = _mm256_cvtepi8_epi32(q8);
        let qf32 = _mm256_cvtepi32_ps(qi32);
        _mm256_storeu_ps(dst_ptr.add(k * 8), _mm256_mul_ps(qf32, v_scale));
    }
}

/// Safe `0-ULP` bit-exact `NF4_G32` (`68 B -> 128 f32`) dequantizer dispatching directly from a
/// cache/sector slice into `dst[..128]` via `AVX2` (`_mm256_permutevar8x32_ps` + `_mm256_blendv_ps`)
/// with zero intermediate stack copies.
#[inline]
pub fn dequantize_nf4_g32_row_128_fast(
    raw_68: &[u8],
    codebook_16: &[f32; 16],
    dst: &mut [f32],
) {
    let (Ok(packed_ref), Ok(dst_ref)) = (
        <&[u8; 68]>::try_from(&raw_68[..68]),
        <&mut [f32; 128]>::try_from(&mut dst[..128]),
    ) else {
        return;
    };
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2() {
        // SAFETY: CPUID verified `avx2`; `packed_ref` is 68 B and `dst_ref` is 128 f32s.
        unsafe {
            dequantize_nf4_g32_row_128_avx2(packed_ref, codebook_16, dst_ref);
        }
        return;
    }
    saebyeok_core::Nf4G32Quantizer::dequantize_row_128(packed_ref, codebook_16, dst_ref);
}

/// Safe `0-ULP` bit-exact `I8RowScale` (`132 B -> 128 f32`) PLE row dequantizer dispatching
/// directly from a cache/sector slice into `dst[..128]` via `AVX2` with zero intermediate copies.
#[inline]
pub fn dequantize_i8_row_128_fast(raw_132: &[u8], dst: &mut [f32]) {
    let (Ok(raw_ref), Ok(dst_ref)) = (
        <&[u8; 132]>::try_from(&raw_132[..132]),
        <&mut [f32; 128]>::try_from(&mut dst[..128]),
    ) else {
        return;
    };
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2() {
        // SAFETY: CPUID verified `avx2`; `raw_ref` is 132 B and `dst_ref` is 128 f32s.
        unsafe {
            dequantize_i8_row_128_avx2(raw_ref, dst_ref);
        }
        return;
    }
    let scale = f32::from_le_bytes([raw_ref[128], raw_ref[129], raw_ref[130], raw_ref[131]]);
    let safe_scale = if scale.is_finite() { scale } else { 0.0 };
    for d in 0..128usize {
        dst_ref[d] = f32::from(raw_ref[d] as i8) * safe_scale;
    }
}

// ============================================================================
// Bit-Exact Q24.40 IQ4_XS (136 B / 256 w) & Q4_K (144 B / 256 w)
// Pure AVX2 + Original-Superseding SAEBYEOK AVX-VNNI (`{vex} vpdpbusd`) Kernels
// ============================================================================

#[inline]
fn decode_iq4_xs_subscales_i32(block: &[u8; 136]) -> [i32; 8] {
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
fn decode_q4_k_scales_mins_i32(block: &[u8; 144]) -> ([i32; 8], [i32; 8]) {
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
#[target_feature(enable = "avx2")]
unsafe fn iq4_xs_block_weighted_dot_avx2_with_lut(
    block: &[u8; 136],
    x_i8: &[i8; 256],
    lut128: core::arch::x86_64::__m128i,
) -> i32 {
    use core::arch::x86_64::*;

    let sc = decode_iq4_xs_subscales_i32(block);
    let mask_0f = _mm_set1_epi8(0x0F);
    let qs_ptr = block.as_ptr().add(8);
    let x_ptr = x_i8.as_ptr();
    let mut acc = _mm256_setzero_si256();

    for ib in 0..8 {
        let raw16 = _mm_loadu_si128(qs_ptr.add(ib * 16).cast::<__m128i>());
        let lo_idx = _mm_and_si128(raw16, mask_0f);
        let hi_idx = _mm_and_si128(_mm_srli_epi16::<4>(raw16), mask_0f);
        let w_lo_i16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, lo_idx));
        let w_hi_i16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, hi_idx));

        let xp = x_ptr.add(ib * 32);
        let x_lo_i16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>()));
        let x_hi_i16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>()));

        let sub_prod = _mm256_add_epi32(
            _mm256_madd_epi16(w_lo_i16, x_lo_i16),
            _mm256_madd_epi16(w_hi_i16, x_hi_i16),
        );
        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(sub_prod, _mm256_set1_epi32(sc[ib])));
    }

    hsum256_epi32(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn iq4_xs_block_weighted_dot_avx2(block: &[u8; 136], x_i8: &[i8; 256]) -> i32 {
    use core::arch::x86_64::*;
    let lut128 = _mm_loadu_si128(
        saebyeok_contract::IQ4_XS_LUT_CENTROIDS_I8
            .as_ptr()
            .cast::<__m128i>(),
    );
    iq4_xs_block_weighted_dot_avx2_with_lut(block, x_i8, lut128)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn build_iq4_xs_lut_u8_256() -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let mut lut16 = [0u8; 16];
    for k in 0..16 {
        lut16[k] = (saebyeok_contract::IQ4_XS_LUT_CENTROIDS_I8[k] as u8) ^ 0x80;
    }
    _mm256_broadcastsi128_si256(_mm_loadu_si128(lut16.as_ptr().cast::<__m128i>()))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn iq4_xs_block_weighted_dot_avx2_vnni_with_lut(
    block: &[u8; 136],
    x_i8: &[i8; 256],
    lut256_u8: core::arch::x86_64::__m256i,
) -> i32 {
    use core::arch::x86_64::*;

    let sc = decode_iq4_xs_subscales_i32(block);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let bias128_u8 = _mm256_set1_epi8(-128i8);
    let zero = _mm256_setzero_si256();
    let qs_ptr = block.as_ptr().add(8);
    let x_ptr = x_i8.as_ptr();
    let mut acc = _mm256_setzero_si256();

    for g in 0..4usize {
        let raw32 = _mm256_loadu_si256(qs_ptr.add(g * 32).cast::<__m256i>());
        let lo_256 = _mm256_and_si256(raw32, mask_0f);
        let hi_256 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);
        let w_lo_both = _mm256_shuffle_epi8(lut256_u8, lo_256);
        let w_hi_both = _mm256_shuffle_epi8(lut256_u8, hi_256);
        let w_ib0 = _mm256_permute2x128_si256::<0x20>(w_lo_both, w_hi_both);
        let w_ib1 = _mm256_permute2x128_si256::<0x31>(w_lo_both, w_hi_both);

        let xp = x_ptr.add(g * 64);
        let x0 = _mm256_loadu_si256(xp.cast::<__m256i>());
        let x1 = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());

        let d0 = _mm256_sub_epi32(
            _mm256_dpbusd_avx_epi32(zero, w_ib0, x0),
            _mm256_dpbusd_avx_epi32(zero, bias128_u8, x0),
        );
        let d1 = _mm256_sub_epi32(
            _mm256_dpbusd_avx_epi32(zero, w_ib1, x1),
            _mm256_dpbusd_avx_epi32(zero, bias128_u8, x1),
        );
        acc = _mm256_add_epi32(
            acc,
            _mm256_add_epi32(
                _mm256_mullo_epi32(d0, _mm256_set1_epi32(sc[g * 2])),
                _mm256_mullo_epi32(d1, _mm256_set1_epi32(sc[g * 2 + 1])),
            ),
        );
    }

    hsum256_epi32(acc)
}

/// Original-superseding `SAEBYEOK` `AVX-VNNI` (`{vex} vpdpbusd`) integer weighted dot product for
/// one `136 B` `IQ4_XS` super-block (`256` weights, `0 LSB` drift vs scalar / `AVX2` / `AVX-512`).
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn iq4_xs_block_weighted_dot_avx2_vnni(block: &[u8; 136], x_i8: &[i8; 256]) -> i32 {
    let lut256_u8 = build_iq4_xs_lut_u8_256();
    iq4_xs_block_weighted_dot_avx2_vnni_with_lut(block, x_i8, lut256_u8)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn q4_k_block_weighted_dots_avx2(block: &[u8; 144], x_i8: &[i8; 256]) -> (i32, i32) {
    use core::arch::x86_64::*;

    let (sc, m) = decode_q4_k_scales_mins_i32(block);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let qs_ptr = block.as_ptr().add(16);
    let x_ptr = x_i8.as_ptr();
    let mut pos_acc = _mm256_setzero_si256();
    let mut min_acc = _mm256_setzero_si256();

    for chunk in 0..4 {
        let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
        let q_lo = _mm256_and_si256(raw32, mask_0f);
        let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);

        let xp = x_ptr.add(chunk * 64);
        let x_lo = _mm256_loadu_si256(xp.cast::<__m256i>());
        let x_hi = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());

        let dot_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones_i16);
        let dot_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones_i16);
        pos_acc = _mm256_add_epi32(
            pos_acc,
            _mm256_mullo_epi32(dot_lo, _mm256_set1_epi32(sc[chunk * 2])),
        );
        pos_acc = _mm256_add_epi32(
            pos_acc,
            _mm256_mullo_epi32(dot_hi, _mm256_set1_epi32(sc[chunk * 2 + 1])),
        );

        let xsum_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, x_lo), ones_i16);
        let xsum_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, x_hi), ones_i16);
        min_acc = _mm256_add_epi32(
            min_acc,
            _mm256_mullo_epi32(xsum_lo, _mm256_set1_epi32(m[chunk * 2])),
        );
        min_acc = _mm256_add_epi32(
            min_acc,
            _mm256_mullo_epi32(xsum_hi, _mm256_set1_epi32(m[chunk * 2 + 1])),
        );
    }

    (hsum256_epi32(pos_acc), hsum256_epi32(min_acc))
}

/// Original-superseding `SAEBYEOK` `AVX-VNNI` (`{vex} vpdpbusd`) integer weighted dots
/// `(pos_sum_i32, min_sum_i32)` for one `144 B` `Q4_K` super-block (`0 LSB` drift vs scalar).
///
/// # Safety
/// Caller MUST confirm [`host_supports_avx2_vnni`] returned `true`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn q4_k_block_weighted_dots_avx2_vnni(
    block: &[u8; 144],
    x_i8: &[i8; 256],
) -> (i32, i32) {
    use core::arch::x86_64::*;

    let (sc, m) = decode_q4_k_scales_mins_i32(block);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_u8 = _mm256_set1_epi8(1);
    let zero = _mm256_setzero_si256();
    let qs_ptr = block.as_ptr().add(16);
    let x_ptr = x_i8.as_ptr();
    let mut pos_acc = _mm256_setzero_si256();
    let mut min_acc = _mm256_setzero_si256();

    for chunk in 0..4usize {
        let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
        let q_lo = _mm256_and_si256(raw32, mask_0f);
        let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);

        let xp = x_ptr.add(chunk * 64);
        let x_lo = _mm256_loadu_si256(xp.cast::<__m256i>());
        let x_hi = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());

        let dot_lo = _mm256_dpbusd_avx_epi32(zero, q_lo, x_lo);
        let dot_hi = _mm256_dpbusd_avx_epi32(zero, q_hi, x_hi);
        pos_acc = _mm256_add_epi32(
            pos_acc,
            _mm256_add_epi32(
                _mm256_mullo_epi32(dot_lo, _mm256_set1_epi32(sc[chunk * 2])),
                _mm256_mullo_epi32(dot_hi, _mm256_set1_epi32(sc[chunk * 2 + 1])),
            ),
        );

        let xsum_lo = _mm256_dpbusd_avx_epi32(zero, ones_u8, x_lo);
        let xsum_hi = _mm256_dpbusd_avx_epi32(zero, ones_u8, x_hi);
        min_acc = _mm256_add_epi32(
            min_acc,
            _mm256_add_epi32(
                _mm256_mullo_epi32(xsum_lo, _mm256_set1_epi32(m[chunk * 2])),
                _mm256_mullo_epi32(xsum_hi, _mm256_set1_epi32(m[chunk * 2 + 1])),
            ),
        );
    }

    (hsum256_epi32(pos_acc), hsum256_epi32(min_acc))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq4_xs_row_dot_q24_40_avx2_inner(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> i64 {
    use core::arch::x86_64::*;

    let n_blocks = x_i8.len() / saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS;
    let lut128 = _mm_loadu_si128(
        saebyeok_contract::IQ4_XS_LUT_CENTROIDS_I8
            .as_ptr()
            .cast::<__m128i>(),
    );
    let mut acc_q24_40 = 0i64;
    for b in 0..n_blocks {
        let blk_off = b * saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES;
        let blk_ref: &[u8; 136] = &*(row_blocks.as_ptr().add(blk_off).cast::<[u8; 136]>());
        let x_ref: &[i8; 256] = &*(x_i8.as_ptr().add(b * 256).cast::<[i8; 256]>());
        let weighted_dot = iq4_xs_block_weighted_dot_avx2_with_lut(blk_ref, x_ref, lut128);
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
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn iq4_xs_row_dot_q24_40_avx2_vnni_inner(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> i64 {
    let n_blocks = x_i8.len() / saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS;
    let lut256_u8 = build_iq4_xs_lut_u8_256();
    let mut acc_q24_40 = 0i64;
    for b in 0..n_blocks {
        let blk_off = b * saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES;
        let blk_ref: &[u8; 136] = &*(row_blocks.as_ptr().add(blk_off).cast::<[u8; 136]>());
        let x_ref: &[i8; 256] = &*(x_i8.as_ptr().add(b * 256).cast::<[i8; 256]>());
        let weighted_dot =
            iq4_xs_block_weighted_dot_avx2_vnni_with_lut(blk_ref, x_ref, lut256_u8);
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
#[target_feature(enable = "avx2")]
unsafe fn q4_k_row_dot_q24_40_avx2_inner(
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
        let (pos_dot, min_dot) = q4_k_block_weighted_dots_avx2(blk_ref, x_ref);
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn q4_k_row_dot_q24_40_avx2_vnni_inner(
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
        let (pos_dot, min_dot) = q4_k_block_weighted_dots_avx2_vnni(blk_ref, x_ref);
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
pub fn try_iq4_xs_block_weighted_dot_avx2(block: &[u8; 136], x_i8: &[i8; 256]) -> Option<i32> {
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2() {
        return Some(unsafe { iq4_xs_block_weighted_dot_avx2(block, x_i8) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (block, x_i8);
    None
}

#[must_use]
pub fn try_iq4_xs_block_weighted_dot_avx2_vnni(
    block: &[u8; 136],
    x_i8: &[i8; 256],
) -> Option<i32> {
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2_vnni() {
        return Some(unsafe { iq4_xs_block_weighted_dot_avx2_vnni(block, x_i8) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (block, x_i8);
    None
}

#[must_use]
pub fn try_q4_k_block_weighted_dots_avx2(
    block: &[u8; 144],
    x_i8: &[i8; 256],
) -> Option<(i32, i32)> {
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2() {
        return Some(unsafe { q4_k_block_weighted_dots_avx2(block, x_i8) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (block, x_i8);
    None
}

#[must_use]
pub fn try_q4_k_block_weighted_dots_avx2_vnni(
    block: &[u8; 144],
    x_i8: &[i8; 256],
) -> Option<(i32, i32)> {
    #[cfg(target_arch = "x86_64")]
    if host_supports_avx2_vnni() {
        return Some(unsafe { q4_k_block_weighted_dots_avx2_vnni(block, x_i8) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (block, x_i8);
    None
}

#[must_use]
pub fn try_iq4_xs_row_dot_q24_40_avx2(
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
    if host_supports_avx2() {
        return Some(unsafe {
            iq4_xs_row_dot_q24_40_avx2_inner(row_blocks, x_i8, act_scale, row_scale_f16)
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_i8, act_scale, row_scale_f16);
    None
}

#[must_use]
pub fn try_iq4_xs_row_dot_q24_40_avx2_vnni(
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
    if host_supports_avx2_vnni() {
        return Some(unsafe {
            iq4_xs_row_dot_q24_40_avx2_vnni_inner(row_blocks, x_i8, act_scale, row_scale_f16)
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_i8, act_scale, row_scale_f16);
    None
}

#[must_use]
pub fn try_q4_k_row_dot_q24_40_avx2(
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
    if host_supports_avx2() {
        return Some(unsafe {
            q4_k_row_dot_q24_40_avx2_inner(row_blocks, x_i8, act_scale, row_scale_f16)
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_i8, act_scale, row_scale_f16);
    None
}

#[must_use]
pub fn try_q4_k_row_dot_q24_40_avx2_vnni(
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
    if host_supports_avx2_vnni() {
        return Some(unsafe {
            q4_k_row_dot_q24_40_avx2_vnni_inner(row_blocks, x_i8, act_scale, row_scale_f16)
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_i8, act_scale, row_scale_f16);
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_iq4_xs_rows_q8_sb_k_avx2<const K: usize>(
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

    let lut128 = _mm_loadu_si128(
        saebyeok_contract::IQ4_XS_LUT_CENTROIDS_I8
            .as_ptr()
            .cast::<__m128i>(),
    );
    let mask_0f = _mm_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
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
            let sc = decode_iq4_xs_subscales_i32(blk_ref);
            let qs_ptr = blk_ptr.add(8);

            let mut pos_acc = [zero; K];
            for ib in 0..8 {
                let raw16 = _mm_loadu_si128(qs_ptr.add(ib * 16).cast::<__m128i>());
                let lo_idx = _mm_and_si128(raw16, mask_0f);
                let hi_idx = _mm_and_si128(_mm_srli_epi16::<4>(raw16), mask_0f);
                let w_lo_i16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, lo_idx));
                let w_hi_i16 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, hi_idx));
                let sc_v = _mm256_set1_epi32(sc[ib]);

                for t in 0..K {
                    let xp = active_x[t].get_unchecked(b).qs.as_ptr().add(ib * 32);
                    let x_lo_i16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>()));
                    let x_hi_i16 =
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>()));
                    let sub_prod = _mm256_add_epi32(
                        _mm256_madd_epi16(w_lo_i16, x_lo_i16),
                        _mm256_madd_epi16(w_hi_i16, x_hi_i16),
                    );
                    pos_acc[t] = _mm256_add_epi32(pos_acc[t], _mm256_mullo_epi32(sub_prod, sc_v));
                }
            }

            for t in 0..K {
                let w_dot = hsum256_epi32(pos_acc[t]);
                let (dx_m, dx_e) = if use_predecoded {
                    (
                        *dx_mant.get_unchecked(t).get_unchecked(b),
                        *dx_exp.get_unchecked(t).get_unchecked(b),
                    )
                } else {
                    crate::simd_q4::decode_f16_mant_exp(active_x[t].get_unchecked(b).d_f16_bits)
                        .unwrap_or((0, 0))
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

/// Original-superseding `SAEBYEOK` `AVX-VNNI` (`{vex} vpdpbusd`) multi-token `IQ4_XS` ×
/// `Q8SuperBlock256` kernel: 256-bit 2-subblock `vpshufb` unsigned-biased LUT (`^ 0x80`) +
/// `_mm256_permute2x128_si256` + `_mm256_dpbusd_avx_epi32` + `Q8SuperBlock256::sub_sums` bias
/// subtraction + `_mm_prefetch` (`0 LSB` dyadic `Q24.40` parity, `>2x` fewer SIMD instructions
/// than upstream pure `AVX2`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn eval_iq4_xs_rows_q8_sb_k_avx2_vnni<const K: usize>(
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

    let lut256_u8 = build_iq4_xs_lut_u8_256();
    let mask_0f = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let row_bytes = n_blocks * saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES;
    let base_ptr = packed_matrix.as_ptr().add(row_start * row_bytes);

    for i in 0..n_rows {
        let row_ptr = base_ptr.add(i * row_bytes);
        if i + 1 < n_rows {
            _mm_prefetch(row_ptr.add(row_bytes).cast::<i8>(), _MM_HINT_T0);
        }
        let mut acc0 = 0i64;
        let mut acc1 = 0i64;
        let mut acc2 = 0i64;
        let mut acc3 = 0i64;

        for b in 0..n_blocks {
            let blk_ptr = row_ptr.add(b * saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES);
            if b + 2 < n_blocks {
                _mm_prefetch(
                    blk_ptr
                        .add(2 * saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES)
                        .cast::<i8>(),
                    _MM_HINT_T0,
                );
            }
            let blk_ref: &[u8; 136] = &*(blk_ptr.cast::<[u8; 136]>());
            let d_w = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
            let Some((dw_m, dw_e)) = crate::simd_q4::decode_f16_mant_exp(d_w) else {
                continue;
            };
            if dw_m == 0 {
                continue;
            }
            let sc = decode_iq4_xs_subscales_i32(blk_ref);
            let sc_256 = _mm256_loadu_si256(sc.as_ptr().cast::<__m256i>());
            let qs_ptr = blk_ptr.add(8);

            let mut p0 = zero;
            let mut p1 = zero;
            let mut p2 = zero;
            let mut p3 = zero;

            for g in 0..4usize {
                let raw32 = _mm256_loadu_si256(qs_ptr.add(g * 32).cast::<__m256i>());
                let lo_256 = _mm256_and_si256(raw32, mask_0f);
                let hi_256 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);
                let w_lo_both = _mm256_shuffle_epi8(lut256_u8, lo_256);
                let w_hi_both = _mm256_shuffle_epi8(lut256_u8, hi_256);
                let w_ib0 = _mm256_permute2x128_si256::<0x20>(w_lo_both, w_hi_both);
                let w_ib1 = _mm256_permute2x128_si256::<0x31>(w_lo_both, w_hi_both);

                let sc0 = _mm256_set1_epi32(sc[g * 2]);
                let sc1 = _mm256_set1_epi32(sc[g * 2 + 1]);

                macro_rules! accum_tok_iq4 {
                    ($t:expr, $pa:ident) => {{
                        let xp = active_x[$t].get_unchecked(b).qs.as_ptr().add(g * 64);
                        let x0 = _mm256_loadu_si256(xp.cast::<__m256i>());
                        let x1 = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());
                        let d0 = _mm256_dpbusd_avx_epi32(zero, w_ib0, x0);
                        let d1 = _mm256_dpbusd_avx_epi32(zero, w_ib1, x1);
                        $pa = _mm256_add_epi32(
                            $pa,
                            _mm256_add_epi32(
                                _mm256_mullo_epi32(d0, sc0),
                                _mm256_mullo_epi32(d1, sc1),
                            ),
                        );
                    }};
                }
                accum_tok_iq4!(0, p0);
                if K >= 2 {
                    accum_tok_iq4!(1, p1);
                }
                if K >= 3 {
                    accum_tok_iq4!(2, p2);
                }
                if K >= 4 {
                    accum_tok_iq4!(3, p3);
                }
            }

            macro_rules! finish_tok_iq4 {
                ($t:expr, $pa:ident, $acc_t:ident) => {{
                    let xb = active_x[$t].get_unchecked(b);
                    let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
                    let bias_sum = hsum256_epi32(_mm256_mullo_epi32(sc_256, sub_256));
                    let w_dot = hsum256_epi32($pa) - (bias_sum << 7);
                    let (dx_m, dx_e) = if use_predecoded {
                        (
                            *dx_mant.get_unchecked($t).get_unchecked(b),
                            *dx_exp.get_unchecked($t).get_unchecked(b),
                        )
                    } else {
                        crate::simd_q4::decode_f16_mant_exp(xb.d_f16_bits).unwrap_or((0, 0))
                    };
                    let term = crate::simd_q4::q24_40_term_from_decoded_f16_i64(
                        w_dot, dw_m, dw_e, dx_m, dx_e,
                    );
                    $acc_t = $acc_t.saturating_add(term);
                }};
            }
            finish_tok_iq4!(0, p0, acc0);
            if K >= 2 {
                finish_tok_iq4!(1, p1, acc1);
            }
            if K >= 3 {
                finish_tok_iq4!(2, p2, acc2);
            }
            if K >= 4 {
                finish_tok_iq4!(3, p3, acc3);
            }
        }

        *out_f32[0].get_unchecked_mut(i) = saebyeok_core::q24_40_to_f32(acc0);
        if K >= 2 {
            *out_f32[1].get_unchecked_mut(i) = saebyeok_core::q24_40_to_f32(acc1);
        }
        if K >= 3 {
            *out_f32[2].get_unchecked_mut(i) = saebyeok_core::q24_40_to_f32(acc2);
        }
        if K >= 4 {
            *out_f32[3].get_unchecked_mut(i) = saebyeok_core::q24_40_to_f32(acc3);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_q4_k_rows_q8_sb_k_avx2<const K: usize>(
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

    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let zero = _mm256_setzero_si256();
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
            let (sc, m_arr) = decode_q4_k_scales_mins_i32(blk_ref);
            let m_256 = _mm256_loadu_si256(m_arr.as_ptr().cast::<__m256i>());
            let qs_ptr = blk_ptr.add(16);

            let mut pos_acc = [zero; K];
            if dw_m != 0 {
                for chunk in 0..4 {
                    let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
                    let q_lo = _mm256_and_si256(raw32, mask_0f);
                    let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);
                    let sc_lo = _mm256_set1_epi32(sc[chunk * 2]);
                    let sc_hi = _mm256_set1_epi32(sc[chunk * 2 + 1]);

                    for t in 0..K {
                        let xp = active_x[t].get_unchecked(b).qs.as_ptr().add(chunk * 64);
                        let x_lo = _mm256_loadu_si256(xp.cast::<__m256i>());
                        let x_hi = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());
                        let dot_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones_i16);
                        let dot_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones_i16);
                        pos_acc[t] = _mm256_add_epi32(
                            pos_acc[t],
                            _mm256_add_epi32(
                                _mm256_mullo_epi32(dot_lo, sc_lo),
                                _mm256_mullo_epi32(dot_hi, sc_hi),
                            ),
                        );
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
                    let pos_dot = hsum256_epi32(pos_acc[t]);
                    crate::simd_q4::q24_40_term_from_decoded_f16_i64(
                        pos_dot, dw_m, dw_e, dx_m, dx_e,
                    )
                } else {
                    0
                };
                let min_t = if dmin_m != 0 {
                    let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
                    let min_dot = hsum256_epi32(_mm256_mullo_epi32(m_256, sub_256));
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

/// Original-superseding `SAEBYEOK` `AVX-VNNI` (`{vex} vpdpbusd`) multi-token `Q4_K` ×
/// `Q8SuperBlock256` kernel (`0 LSB` dyadic `Q24.40` parity, single `{vex} vpdpbusd` per 32
/// unsigned nibbles, explicit register accumulators, and `_mm_prefetch`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn eval_q4_k_rows_q8_sb_k_avx2_vnni<const K: usize>(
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

    let mask_0f = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
    let row_bytes = n_blocks * saebyeok_contract::Q4_K_SUPERBLOCK_BYTES;
    let base_ptr = packed_matrix.as_ptr().add(row_start * row_bytes);

    for i in 0..n_rows {
        let row_ptr = base_ptr.add(i * row_bytes);
        if i + 1 < n_rows {
            _mm_prefetch(row_ptr.add(row_bytes).cast::<i8>(), _MM_HINT_T0);
        }
        let mut acc0 = 0i64;
        let mut acc1 = 0i64;
        let mut acc2 = 0i64;
        let mut acc3 = 0i64;

        for b in 0..n_blocks {
            let blk_ptr = row_ptr.add(b * saebyeok_contract::Q4_K_SUPERBLOCK_BYTES);
            if b + 2 < n_blocks {
                _mm_prefetch(
                    blk_ptr
                        .add(2 * saebyeok_contract::Q4_K_SUPERBLOCK_BYTES)
                        .cast::<i8>(),
                    _MM_HINT_T0,
                );
            }
            let blk_ref: &[u8; 144] = &*(blk_ptr.cast::<[u8; 144]>());
            let d_w = u16::from_le_bytes([blk_ref[0], blk_ref[1]]);
            let dmin_w = u16::from_le_bytes([blk_ref[2], blk_ref[3]]);
            let (dw_m, dw_e) = crate::simd_q4::decode_f16_mant_exp(d_w).unwrap_or((0, 0));
            let (dmin_m, dmin_e) = crate::simd_q4::decode_f16_mant_exp(dmin_w).unwrap_or((0, 0));
            if dw_m == 0 && dmin_m == 0 {
                continue;
            }
            let (sc, m_arr) = decode_q4_k_scales_mins_i32(blk_ref);
            let m_256 = _mm256_loadu_si256(m_arr.as_ptr().cast::<__m256i>());
            let qs_ptr = blk_ptr.add(16);

            let mut p0 = zero;
            let mut p1 = zero;
            let mut p2 = zero;
            let mut p3 = zero;

            if dw_m != 0 {
                for chunk in 0..4usize {
                    let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
                    let q_lo = _mm256_and_si256(raw32, mask_0f);
                    let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);
                    let sc_lo = _mm256_set1_epi32(sc[chunk * 2]);
                    let sc_hi = _mm256_set1_epi32(sc[chunk * 2 + 1]);

                    macro_rules! accum_tok_q4k {
                        ($t:expr, $pa:ident) => {{
                            let xp = active_x[$t].get_unchecked(b).qs.as_ptr().add(chunk * 64);
                            let x_lo = _mm256_loadu_si256(xp.cast::<__m256i>());
                            let x_hi = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());
                            let dot_lo = _mm256_dpbusd_avx_epi32(zero, q_lo, x_lo);
                            let dot_hi = _mm256_dpbusd_avx_epi32(zero, q_hi, x_hi);
                            $pa = _mm256_add_epi32(
                                $pa,
                                _mm256_add_epi32(
                                    _mm256_mullo_epi32(dot_lo, sc_lo),
                                    _mm256_mullo_epi32(dot_hi, sc_hi),
                                ),
                            );
                        }};
                    }
                    accum_tok_q4k!(0, p0);
                    if K >= 2 {
                        accum_tok_q4k!(1, p1);
                    }
                    if K >= 3 {
                        accum_tok_q4k!(2, p2);
                    }
                    if K >= 4 {
                        accum_tok_q4k!(3, p3);
                    }
                }
            }

            macro_rules! finish_tok_q4k {
                ($t:expr, $pa:ident, $acc_t:ident) => {{
                    let xb = active_x[$t].get_unchecked(b);
                    let (dx_m, dx_e) = if use_predecoded {
                        (
                            *dx_mant.get_unchecked($t).get_unchecked(b),
                            *dx_exp.get_unchecked($t).get_unchecked(b),
                        )
                    } else {
                        crate::simd_q4::decode_f16_mant_exp(xb.d_f16_bits).unwrap_or((0, 0))
                    };
                    let pos_t = if dw_m != 0 {
                        let pos_dot = hsum256_epi32($pa);
                        crate::simd_q4::q24_40_term_from_decoded_f16_i64(
                            pos_dot, dw_m, dw_e, dx_m, dx_e,
                        )
                    } else {
                        0
                    };
                    let min_t = if dmin_m != 0 {
                        let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
                        let min_dot = hsum256_epi32(_mm256_mullo_epi32(m_256, sub_256));
                        crate::simd_q4::q24_40_term_from_decoded_f16_i64(
                            min_dot, dmin_m, dmin_e, dx_m, dx_e,
                        )
                    } else {
                        0
                    };
                    $acc_t = $acc_t.saturating_add(pos_t.saturating_sub(min_t));
                }};
            }
            finish_tok_q4k!(0, p0, acc0);
            if K >= 2 {
                finish_tok_q4k!(1, p1, acc1);
            }
            if K >= 3 {
                finish_tok_q4k!(2, p2, acc2);
            }
            if K >= 4 {
                finish_tok_q4k!(3, p3, acc3);
            }
        }

        *out_f32[0].get_unchecked_mut(i) = saebyeok_core::q24_40_to_f32(acc0);
        if K >= 2 {
            *out_f32[1].get_unchecked_mut(i) = saebyeok_core::q24_40_to_f32(acc1);
        }
        if K >= 3 {
            *out_f32[2].get_unchecked_mut(i) = saebyeok_core::q24_40_to_f32(acc2);
        }
        if K >= 4 {
            *out_f32[3].get_unchecked_mut(i) = saebyeok_core::q24_40_to_f32(acc3);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq4_xs_row_dot_q8_sb_q24_40_avx2_inner(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4::Q8SuperBlock256],
) -> i64 {
    use core::arch::x86_64::*;

    let lut128 = _mm_loadu_si128(
        saebyeok_contract::IQ4_XS_LUT_CENTROIDS_I8
            .as_ptr()
            .cast::<__m128i>(),
    );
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
        let w_dot = iq4_xs_block_weighted_dot_avx2_with_lut(blk_ref, &xb.qs, lut128);
        acc = acc.saturating_add(crate::simd_q4::q24_40_term_from_decoded_f16_i64(
            w_dot, dw_m, dw_e, dx_m, dx_e,
        ));
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn iq4_xs_row_dot_q8_sb_q24_40_avx2_vnni_inner(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4::Q8SuperBlock256],
) -> i64 {
    use core::arch::x86_64::*;

    let lut256_u8 = build_iq4_xs_lut_u8_256();
    let mask_0f = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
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
        let sc = decode_iq4_xs_subscales_i32(blk_ref);
        let sc_256 = _mm256_loadu_si256(sc.as_ptr().cast::<__m256i>());
        let qs_ptr = blk_ptr.add(8);
        let x_ptr = xb.qs.as_ptr();
        let mut pos_acc = zero;
        for g in 0..4usize {
            let raw32 = _mm256_loadu_si256(qs_ptr.add(g * 32).cast::<__m256i>());
            let lo_256 = _mm256_and_si256(raw32, mask_0f);
            let hi_256 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);
            let w_lo_both = _mm256_shuffle_epi8(lut256_u8, lo_256);
            let w_hi_both = _mm256_shuffle_epi8(lut256_u8, hi_256);
            let w_ib0 = _mm256_permute2x128_si256::<0x20>(w_lo_both, w_hi_both);
            let w_ib1 = _mm256_permute2x128_si256::<0x31>(w_lo_both, w_hi_both);
            let x0 = _mm256_loadu_si256(x_ptr.add(g * 64).cast::<__m256i>());
            let x1 = _mm256_loadu_si256(x_ptr.add(g * 64 + 32).cast::<__m256i>());
            let d0 = _mm256_dpbusd_avx_epi32(zero, w_ib0, x0);
            let d1 = _mm256_dpbusd_avx_epi32(zero, w_ib1, x1);
            pos_acc = _mm256_add_epi32(
                pos_acc,
                _mm256_add_epi32(
                    _mm256_mullo_epi32(d0, _mm256_set1_epi32(sc[g * 2])),
                    _mm256_mullo_epi32(d1, _mm256_set1_epi32(sc[g * 2 + 1])),
                ),
            );
        }
        let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
        let bias_sum = hsum256_epi32(_mm256_mullo_epi32(sc_256, sub_256));
        let w_dot = hsum256_epi32(pos_acc) - (bias_sum << 7);
        acc = acc.saturating_add(crate::simd_q4::q24_40_term_from_decoded_f16_i64(
            w_dot, dw_m, dw_e, dx_m, dx_e,
        ));
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4_k_row_dot_q8_sb_q24_40_avx2_inner(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4::Q8SuperBlock256],
) -> i64 {
    use core::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let zero = _mm256_setzero_si256();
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
        let (sc, m_arr) = decode_q4_k_scales_mins_i32(blk_ref);
        let pos_t = if dw_m != 0 {
            let qs_ptr = blk_ptr.add(16);
            let x_ptr = xb.qs.as_ptr();
            let mut pos_acc = zero;
            for chunk in 0..4 {
                let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
                let q_lo = _mm256_and_si256(raw32, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);
                let xp = x_ptr.add(chunk * 64);
                let x_lo = _mm256_loadu_si256(xp.cast::<__m256i>());
                let x_hi = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());
                let dot_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones_i16);
                let dot_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones_i16);
                pos_acc = _mm256_add_epi32(
                    pos_acc,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(dot_lo, _mm256_set1_epi32(sc[chunk * 2])),
                        _mm256_mullo_epi32(dot_hi, _mm256_set1_epi32(sc[chunk * 2 + 1])),
                    ),
                );
            }
            let pos_dot = hsum256_epi32(pos_acc);
            crate::simd_q4::q24_40_term_from_decoded_f16_i64(pos_dot, dw_m, dw_e, dx_m, dx_e)
        } else {
            0
        };
        let min_t = if dmin_m != 0 {
            let m_256 = _mm256_loadu_si256(m_arr.as_ptr().cast::<__m256i>());
            let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
            let min_dot = hsum256_epi32(_mm256_mullo_epi32(m_256, sub_256));
            crate::simd_q4::q24_40_term_from_decoded_f16_i64(min_dot, dmin_m, dmin_e, dx_m, dx_e)
        } else {
            0
        };
        acc = acc.saturating_add(pos_t.saturating_sub(min_t));
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn q4_k_row_dot_q8_sb_q24_40_avx2_vnni_inner(
    row_blocks: &[u8],
    x_blocks: &[crate::simd_q4::Q8SuperBlock256],
) -> i64 {
    use core::arch::x86_64::*;

    let mask_0f = _mm256_set1_epi8(0x0F);
    let zero = _mm256_setzero_si256();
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
        let (sc, m_arr) = decode_q4_k_scales_mins_i32(blk_ref);
        let pos_t = if dw_m != 0 {
            let qs_ptr = blk_ptr.add(16);
            let x_ptr = xb.qs.as_ptr();
            let mut pos_acc = zero;
            for chunk in 0..4usize {
                let raw32 = _mm256_loadu_si256(qs_ptr.add(chunk * 32).cast::<__m256i>());
                let q_lo = _mm256_and_si256(raw32, mask_0f);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw32), mask_0f);
                let xp = x_ptr.add(chunk * 64);
                let x_lo = _mm256_loadu_si256(xp.cast::<__m256i>());
                let x_hi = _mm256_loadu_si256(xp.add(32).cast::<__m256i>());
                let dot_lo = _mm256_dpbusd_avx_epi32(zero, q_lo, x_lo);
                let dot_hi = _mm256_dpbusd_avx_epi32(zero, q_hi, x_hi);
                pos_acc = _mm256_add_epi32(
                    pos_acc,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(dot_lo, _mm256_set1_epi32(sc[chunk * 2])),
                        _mm256_mullo_epi32(dot_hi, _mm256_set1_epi32(sc[chunk * 2 + 1])),
                    ),
                );
            }
            let pos_dot = hsum256_epi32(pos_acc);
            crate::simd_q4::q24_40_term_from_decoded_f16_i64(pos_dot, dw_m, dw_e, dx_m, dx_e)
        } else {
            0
        };
        let min_t = if dmin_m != 0 {
            let m_256 = _mm256_loadu_si256(m_arr.as_ptr().cast::<__m256i>());
            let sub_256 = _mm256_loadu_si256(xb.sub_sums.as_ptr().cast::<__m256i>());
            let min_dot = hsum256_epi32(_mm256_mullo_epi32(m_256, sub_256));
            crate::simd_q4::q24_40_term_from_decoded_f16_i64(min_dot, dmin_m, dmin_e, dx_m, dx_e)
        } else {
            0
        };
        acc = acc.saturating_add(pos_t.saturating_sub(min_t));
    }
    acc
}

#[must_use]
pub fn try_iq4_xs_row_dot_q8_sb_q24_40_avx2(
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
    if host_supports_avx2() {
        return Some(unsafe { iq4_xs_row_dot_q8_sb_q24_40_avx2_inner(row_blocks, x_blocks) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_blocks);
    None
}

#[must_use]
pub fn try_iq4_xs_row_dot_q8_sb_q24_40_avx2_vnni(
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
    if host_supports_avx2_vnni() {
        return Some(unsafe {
            iq4_xs_row_dot_q8_sb_q24_40_avx2_vnni_inner(row_blocks, x_blocks)
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_blocks);
    None
}

#[must_use]
pub fn try_q4_k_row_dot_q8_sb_q24_40_avx2(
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
    if host_supports_avx2() {
        return Some(unsafe { q4_k_row_dot_q8_sb_q24_40_avx2_inner(row_blocks, x_blocks) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_blocks);
    None
}

#[must_use]
pub fn try_q4_k_row_dot_q8_sb_q24_40_avx2_vnni(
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
    if host_supports_avx2_vnni() {
        return Some(unsafe { q4_k_row_dot_q8_sb_q24_40_avx2_vnni_inner(row_blocks, x_blocks) });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row_blocks, x_blocks);
    None
}

macro_rules! impl_q4_multi_token_dispatcher {
    ($fn_name:ident, $sb_bytes:expr, $feature_check:expr, $kernel_fn:ident) => {
        #[allow(clippy::too_many_arguments)]
        #[must_use]
        pub fn $fn_name(
            packed_matrix: &[u8],
            cols: usize,
            row_start: usize,
            row_end: usize,
            m_width: usize,
            token_mask: u8,
            x_blocks_per_token: &[&[crate::simd_q4::Q8SuperBlock256]],
            out_per_token: &mut [&mut [f32]; 4],
        ) -> bool {
            if cols == 0
                || cols % saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS != 0
                || row_end < row_start
            {
                return false;
            }
            let n_blocks = cols / saebyeok_contract::Q4_SUPERBLOCK_WEIGHTS;
            let Some(row_bytes) = n_blocks.checked_mul($sb_bytes) else {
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
            if ($feature_check)() {
                if n_rows == 0 || k_active == 0 {
                    return true;
                }
                let [o0, o1, o2, o3] = out_per_token;
                let mut slots: [Option<&mut [f32]>; 4] =
                    [Some(*o0), Some(*o1), Some(*o2), Some(*o3)];
                match k_active {
                    1 => {
                        let m0 = active_m[0];
                        let mut outs = [slots[m0].take().unwrap()];
                        unsafe {
                            $kernel_fn::<1>(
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
                            $kernel_fn::<2>(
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
                            $kernel_fn::<3>(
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
                        let (m0, m1, m2, m3) =
                            (active_m[0], active_m[1], active_m[2], active_m[3]);
                        let mut outs = [
                            slots[m0].take().unwrap(),
                            slots[m1].take().unwrap(),
                            slots[m2].take().unwrap(),
                            slots[m3].take().unwrap(),
                        ];
                        unsafe {
                            $kernel_fn::<4>(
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
    };
}

impl_q4_multi_token_dispatcher!(
    try_eval_iq4_xs_rows_q8_sb_multi_token_avx2,
    saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES,
    host_supports_avx2,
    eval_iq4_xs_rows_q8_sb_k_avx2
);
impl_q4_multi_token_dispatcher!(
    try_eval_iq4_xs_rows_q8_sb_multi_token_avx2_vnni,
    saebyeok_contract::IQ4_XS_SUPERBLOCK_BYTES,
    host_supports_avx2_vnni,
    eval_iq4_xs_rows_q8_sb_k_avx2_vnni
);
impl_q4_multi_token_dispatcher!(
    try_eval_q4_k_rows_q8_sb_multi_token_avx2,
    saebyeok_contract::Q4_K_SUPERBLOCK_BYTES,
    host_supports_avx2,
    eval_q4_k_rows_q8_sb_k_avx2
);
impl_q4_multi_token_dispatcher!(
    try_eval_q4_k_rows_q8_sb_multi_token_avx2_vnni,
    saebyeok_contract::Q4_K_SUPERBLOCK_BYTES,
    host_supports_avx2_vnni,
    eval_q4_k_rows_q8_sb_k_avx2_vnni
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aligned_arena::AlignedArena;
    use saebyeok_core::{pack_trits_into, ternary_dot_i32};

    struct XorShift64(u64);
    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    #[test]
    fn test_avx2_dot_bit_exact_adversarial_and_randomized() {
        let disp = TernaryLutDispatcher::new();
        let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABE);

        // 1. Adversarial w=-1, x=-128 across various non-32-multiple lengths
        for &len in &[1usize, 3, 7, 15, 19, 31, 32, 33, 63, 64, 67, 127, 128, 129, 255, 513] {
            let weights = vec![-1i8; len];
            let acts = vec![-128i8; len];
            let mut arena = AlignedArena::new_cacheline_aligned(len.div_ceil(4).max(32)).unwrap();
            let packed_len = pack_trits_into(&weights, arena.as_mut_slice());
            let packed = &arena.as_slice()[..packed_len];
            let crc = crc32c(packed);

            let expected = ternary_dot_i32(&weights, &acts);
            assert_eq!(expected, (len as i32) * 128);

            let (got, used_avx2) = disp.dot_packed_checked(packed, &acts, Some(crc), 1.0);
            assert_eq!(got, expected, "mismatch at len={len}");
            if disp.avx2_available() {
                assert!(used_avx2);
            }
        }

        // 2. Randomized fuzz vectors across lengths 1..=600
        for case in 0..64 {
            let len = 1 + ((rng.next_u64() as usize) % 600);
            let mut weights = Vec::with_capacity(len);
            let mut acts = Vec::with_capacity(len);
            for _ in 0..len {
                let w = match rng.next_u64() % 3 {
                    0 => -1i8,
                    1 => 0i8,
                    _ => 1i8,
                };
                let x = (rng.next_u64() & 0xFF) as i8;
                weights.push(w);
                acts.push(x);
            }
            let mut arena = AlignedArena::new_cacheline_aligned(len.div_ceil(4).max(32)).unwrap();
            let packed_len = pack_trits_into(&weights, arena.as_mut_slice());
            let packed = &arena.as_slice()[..packed_len];
            let expected = ternary_dot_i32(&weights, &acts);
            let (got, _) = disp.dot_packed_checked(packed, &acts, None, 1.0);
            assert_eq!(got, expected, "random case {case} (len={len}) mismatch");
        }

        // 3. Reserved 0b11 normalization check (all 0xFF bytes -> 0)
        let mut arena = AlignedArena::new_cacheline_aligned(64).unwrap();
        arena.as_mut_slice().fill(0xFF);
        let acts = vec![-128i8; 256];
        let (got_res, _) = disp.dot_packed_checked(arena.as_slice(), &acts, None, 1.0);
        assert_eq!(got_res, 0);
    }

    #[test]
    fn test_avx2_gemv_i16_split_lut_bit_exact() {
        let disp = TernaryLutDispatcher::new();
        let mut rng = XorShift64(0x1234_5678_9ABC_DEF0);

        for &(rows, cols) in &[
            (1, 5),
            (17, 33),
            (32, 64),
            (35, 131),
            (64, 256),
            (99, 300),
        ] {
            let mut weights = vec![0i8; rows * cols];
            let mut acts = vec![0i8; cols];
            for (i, w) in weights.iter_mut().enumerate() {
                *w = if i % 11 == 0 {
                    -1
                } else {
                    match rng.next_u64() % 3 {
                        0 => -1,
                        1 => 0,
                        _ => 1,
                    }
                };
            }
            for (i, x) in acts.iter_mut().enumerate() {
                *x = if i % 7 == 0 {
                    -128
                } else {
                    (rng.next_u64() & 0xFF) as i8
                };
            }

            let tiled_len = packed_gemv_tiled_len(rows, cols);
            let mut arena = AlignedArena::new_cacheline_aligned(tiled_len).unwrap();
            pack_gemv_tiled_into(&weights, rows, cols, arena.as_mut_slice());
            let mut scratch = vec![0u8; lut_scratch_len(cols)];
            let mut out_avx2 = vec![0i32; rows];

            let crc = crc32c(arena.as_slice());
            let used_avx2 = disp.gemv_tiled_checked(
                arena.as_slice(),
                &acts,
                rows,
                cols,
                &mut out_avx2,
                &mut scratch,
                Some(crc),
                1.0,
            );
            if disp.avx2_available() {
                assert!(used_avx2);
            }

            for r in 0..rows {
                let expected = ternary_dot_i32(&weights[r * cols..(r + 1) * cols], &acts);
                assert_eq!(
                    out_avx2[r], expected,
                    "GEMV mismatch at rows={rows}, cols={cols}, r={r}"
                );
            }
        }

        // Adversarial worst-case i16 accumulation test: all w=-1, x=-128 across 512 cols
        let rows = 32;
        let cols = 512;
        let weights = vec![-1i8; rows * cols];
        let acts = vec![-128i8; cols];
        let mut arena = AlignedArena::new_cacheline_aligned(packed_gemv_tiled_len(rows, cols)).unwrap();
        pack_gemv_tiled_into(&weights, rows, cols, arena.as_mut_slice());
        let mut scratch = vec![0u8; lut_scratch_len(cols)];
        let mut out = vec![0i32; rows];
        disp.gemv_tiled_checked(arena.as_slice(), &acts, rows, cols, &mut out, &mut scratch, None, 1.0);
        for &val in &out {
            assert_eq!(val, 512 * 128);
        }
    }

    #[test]
    fn test_safe_baseline_fallback_circuit_breaker() {
        let disp = TernaryLutDispatcher::new();
        let weights = vec![1i8, -1, 0, 1, -1, -1, 1, 0, 1, -1, 1, -1, 1, 1, -1, -1,
                           1, -1, 0, 1, -1, -1, 1, 0, 1, -1, 1, -1, 1, 1, -1, -1];
        let acts = vec![-128i8; 32];
        let expected = ternary_dot_i32(&weights, &acts);

        let mut arena = AlignedArena::new_cacheline_aligned(64).unwrap();
        let packed_len = pack_trits_into(&weights, arena.as_mut_slice());
        let packed = &arena.as_slice()[..packed_len];
        let good_crc = crc32c(packed);

        let fb0 = disp.fallback_count();

        // 1. Corrupt CRC triggers fallback
        let (r_crc, used_crc) = disp.dot_packed_checked(packed, &acts, Some(good_crc ^ 1), 1.0);
        assert!(!used_crc);
        assert_eq!(r_crc, expected);
        assert_eq!(disp.fallback_count(), fb0 + 1);

        // 2. NaN activation scale triggers fallback
        let (r_nan, used_nan) = disp.dot_packed_checked(packed, &acts, Some(good_crc), f32::NAN);
        assert!(!used_nan);
        assert_eq!(r_nan, expected);
        assert_eq!(disp.fallback_count(), fb0 + 2);

        // 3. Inf activation scale triggers fallback
        let (r_inf, used_inf) = disp.dot_packed_checked(packed, &acts, Some(good_crc), f32::INFINITY);
        assert!(!used_inf);
        assert_eq!(r_inf, expected);
        assert_eq!(disp.fallback_count(), fb0 + 3);

        // 4. Unaligned slice (offset +1) triggers fallback
        arena.copy_from_slice_at(1, &packed.to_vec()).unwrap();
        let unaligned = &arena.as_slice()[1..1 + packed_len];
        let (r_unalign, used_unalign) = disp.dot_packed_checked(unaligned, &acts, None, 1.0);
        assert!(!used_unalign);
        assert_eq!(r_unalign, expected);
        assert_eq!(disp.fallback_count(), fb0 + 4);
    }

    #[test]
    fn test_int4_avx2_fma_matches_scalar() {
        let rows = 32;
        let cols = 128;
        let mut rng = XorShift64(0xABCD_EF01_2345_6789);
        let mut packed = vec![0u8; rows * (cols / 2)];
        for b in &mut packed {
            *b = (rng.next_u64() & 0xFF) as u8;
        }
        let mut scales = vec![0.0f32; rows * (cols / 32)];
        for s in &mut scales {
            *s = 0.01 + ((rng.next_u64() & 0x3F) as f32) * 0.001;
        }
        let mut acts = vec![0.0f32; cols];
        for x in &mut acts {
            *x = (((rng.next_u64() & 0xFF) as i8) as f32) * 0.05;
        }
        let mut out_scalar = vec![0.0f32; rows];
        let mut out_avx2 = vec![0.0f32; rows];
        int4_dequant_fma_gemv_scalar(&packed, &scales, &acts, rows, cols, &mut out_scalar);
        let _ = int4_dequant_fma_gemv_checked(&packed, &scales, &acts, rows, cols, &mut out_avx2);
        for r in 0..rows {
            assert!(
                (out_scalar[r] - out_avx2[r]).abs() < 1e-4,
                "INT4 AVX2/scalar mismatch at row {r}: {} vs {}",
                out_scalar[r],
                out_avx2[r]
            );
        }
    }

    #[test]
    fn test_vq165_avx512_avx2_scalar_bit_exact_parity() {
        use saebyeok_core::vq165_pack_row_into;

        let disp = Vq165LutDispatcher::new();
        let mut rng = XorShift64(0x165B_DAE4_A105_2026);

        // Extreme signed i8 codebook spanning full [-128, 127] range to stress i16 saturation guards
        let mut codebook = [0i8; 64];
        for (i, slot) in codebook.iter_mut().enumerate() {
            *slot = if i == 0 {
                -128
            } else if i == 63 {
                127
            } else {
                ((i as i16 * 4) - 128).clamp(-128, 127) as i8
            };
        }

        for &cols in &[1usize, 13, 63, 64, 127, 192, 255, 256, 257, 384, 512, 601] {
            let mut indices = vec![0u8; cols];
            let mut acts = vec![0i8; cols];
            for c in 0..cols {
                indices[c] = (rng.next_u64() & 0x3F) as u8;
                acts[c] = if c % 5 == 0 {
                    -128
                } else if c % 7 == 0 {
                    127
                } else {
                    (rng.next_u64() & 0xFF) as i8
                };
            }

            let row_bytes = vq165_packed_row_bytes(cols);
            let mut arena = AlignedArena::new_cacheline_aligned(row_bytes).unwrap();
            vq165_pack_row_into(&indices, cols, arena.as_mut_slice());
            let packed = &arena.as_slice()[..row_bytes];
            let crc = crc32c(packed);

            let scalar_oracle = vq165_dot_packed_scalar_i32(packed, &codebook, &acts);

            // Best available SIMD tier (AVX-512 VBMI+VNNI or AVX2)
            disp.set_force_scalar(false);
            disp.set_force_avx2_max(false);
            let (got_best, backend_best) =
                disp.dot_packed_checked(packed, &codebook, &acts, Some(crc), 1.0);
            assert_eq!(got_best, scalar_oracle, "best-tier VQ165 mismatch at cols={cols}");
            if disp.avx512_available() {
                assert_eq!(backend_best, SimdLutBackend::Avx512VbmiVnni);
            } else if disp.avx2_available() {
                assert_eq!(backend_best, SimdLutBackend::Avx2);
            }

            // Explicit AVX2 tier test (even on AVX-512 hosts!)
            disp.set_force_avx2_max(true);
            let (got_avx2, backend_avx2) =
                disp.dot_packed_checked(packed, &codebook, &acts, Some(crc), 1.0);
            assert_eq!(got_avx2, scalar_oracle, "AVX2 VQ165 mismatch at cols={cols}");
            if disp.avx2_available() {
                assert_eq!(backend_avx2, SimdLutBackend::Avx2);
            }

            // Corrupt CRC circuit-breaker fallback test
            let fb_before = disp.fallback_count();
            let (got_fb, backend_fb) =
                disp.dot_packed_checked(packed, &codebook, &acts, Some(crc ^ 0xFF), 1.0);
            assert_eq!(got_fb, scalar_oracle);
            assert_eq!(backend_fb, SimdLutBackend::ScalarFallback);
            assert_eq!(disp.fallback_count(), fb_before + 1);
        }

        // GEMV f32 multi-row parity check
        disp.set_force_avx2_max(false);
        disp.set_force_scalar(false);
        let rows = 16;
        let cols = 300;
        let row_bytes = vq165_packed_row_bytes(cols);
        let mut mat_arena = AlignedArena::new_cacheline_aligned(rows * row_bytes).unwrap();
        for r in 0..rows {
            let mut idx_row = vec![0u8; cols];
            for c in 0..cols {
                idx_row[c] = ((r * 19 + c * 7) & 0x3F) as u8;
            }
            let start = r * row_bytes;
            vq165_pack_row_into(&idx_row, cols, &mut mat_arena.as_mut_slice()[start..start + row_bytes]);
        }
        let scales: Vec<f32> = (0..rows).map(|r| 0.015625 * (1.0 + r as f32 * 0.1)).collect();
        let acts: Vec<i8> = (0..cols).map(|c| ((c as i32 * 13) % 251 - 125) as i8).collect();
        let mut out_simd = vec![0.0f32; rows];
        let mut out_ref = vec![0.0f32; rows];
        vq165_gemv_scalar_f32(
            mat_arena.as_slice(),
            &codebook,
            &scales,
            0.0625,
            &acts,
            rows,
            cols,
            &mut out_ref,
        );
        let _ = disp.gemv_checked(
            mat_arena.as_slice(),
            &codebook,
            &scales,
            0.0625,
            &acts,
            rows,
            cols,
            &mut out_simd,
            None,
        );
        for r in 0..rows {
            assert!(
                (out_simd[r] - out_ref[r]).abs() <= 1e-5,
                "VQ165 GEMV row {r} mismatch: {} vs {}",
                out_simd[r],
                out_ref[r]
            );
        }
    }

    #[test]
    fn test_avx2_vnni_and_pure_avx2_vq165_and_i8_0_ulp_parity() {
        use saebyeok_core::vq165_pack_row_into;

        let disp = Vq165LutDispatcher::new();
        let mut codebook = [0i8; 64];
        for (i, slot) in codebook.iter_mut().enumerate() {
            *slot = if i == 0 {
                -128
            } else if i == 63 {
                127
            } else {
                ((i as i16 * 4) - 128).clamp(-128, 127) as i8
            };
        }

        // Verify max_i32_diff == 0 and 0-ULP f32 GEMV parity for BOTH AVX-VNNI and pure AVX2
        for &(rows, cols) in &[
            (1usize, 1usize),
            (3, 63),
            (4, 128),
            (7, 255),
            (8, 256),
            (11, 257),
            (19, 513),
        ] {
            let row_bytes = vq165_packed_row_bytes(cols);
            let mut mat_arena = AlignedArena::new_cacheline_aligned(rows * row_bytes).unwrap();
            for r in 0..rows {
                let mut idx_row = vec![0u8; cols];
                for c in 0..cols {
                    idx_row[c] = if (r + c) % 9 == 0 {
                        0 // codebook[0] == -128
                    } else if (r + c) % 11 == 0 {
                        63 // codebook[63] == +127
                    } else {
                        ((r * 23 + c * 13) & 0x3F) as u8
                    };
                }
                let start = r * row_bytes;
                vq165_pack_row_into(
                    &idx_row,
                    cols,
                    &mut mat_arena.as_mut_slice()[start..start + row_bytes],
                );
            }

            let scales: Vec<f32> = (0..rows)
                .map(|r| 0.015_625 * (1.0 + (r as f32) * 0.125))
                .collect();
            let acts: Vec<i8> = (0..cols)
                .map(|c| {
                    if c % 5 == 0 {
                        -128
                    } else if c % 7 == 0 {
                        127
                    } else {
                        ((c as i32 * 17) % 251 - 125) as i8
                    }
                })
                .collect();

            let mut out_scalar = vec![0.0f32; rows];
            vq165_gemv_scalar_f32(
                mat_arena.as_slice(),
                &codebook,
                &scales,
                0.0625,
                &acts,
                rows,
                cols,
                &mut out_scalar,
            );

            for force_pure in [false, true] {
                disp.set_force_scalar(false);
                disp.set_force_avx2_max(true);
                disp.set_force_pure_avx2(force_pure);

                for r in 0..rows {
                    let r_slice = &mat_arena.as_slice()[r * row_bytes..(r + 1) * row_bytes];
                    let oracle = vq165_dot_packed_scalar_i32(r_slice, &codebook, &acts);
                    let (got, _) = disp.dot_packed_checked(r_slice, &codebook, &acts, None, 1.0);
                    assert_eq!(
                        got, oracle,
                        "max_i32_diff != 0 (force_pure={force_pure}, rows={rows}, cols={cols}, r={r})"
                    );
                }

                let mut out_simd = vec![0.0f32; rows];
                let backend = disp.gemv_checked(
                    mat_arena.as_slice(),
                    &codebook,
                    &scales,
                    0.0625,
                    &acts,
                    rows,
                    cols,
                    &mut out_simd,
                    None,
                );
                if disp.avx2_available() {
                    assert_eq!(backend, SimdLutBackend::Avx2);
                }
                for r in 0..rows {
                    assert_eq!(
                        out_simd[r].to_bits(),
                        out_scalar[r].to_bits(),
                        "0-ULP VQ165 GEMV mismatch (force_pure={force_pure}, rows={rows}, cols={cols}, r={r})"
                    );
                }
            }
            disp.set_force_pure_avx2(false);
            disp.set_force_avx2_max(false);

            // Verify multi-token VQ165 AVX-VNNI 0-ULP parity vs single-token scalar
            #[cfg(target_arch = "x86_64")]
            if host_supports_avx2_vnni() {
                let scales_le: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
                let act1: Vec<i8> = acts.iter().map(|&x| x.wrapping_neg()).collect();
                let act2: Vec<i8> = (0..cols).map(|c| ((c * 31 + 7) & 0xFF) as i8).collect();
                let act3: Vec<i8> = vec![-128i8; cols];
                let acts_arr: [&[i8]; 4] = [&acts, &act1, &act2, &act3];
                let act_scales = [0.0625f32, 0.03125, 0.125, 0.09375];

                let mut o0 = vec![0.0f32; rows];
                let mut o1 = vec![0.0f32; rows];
                let mut o2 = vec![0.0f32; rows];
                let mut o3 = vec![0.0f32; rows];
                let mut outs: [&mut [f32]; 4] = [&mut o0, &mut o1, &mut o2, &mut o3];
                unsafe {
                    vq165_gemm_multi_token_avx2_vnni(
                        mat_arena.as_slice(),
                        &codebook,
                        &scales_le,
                        rows,
                        cols,
                        4,
                        acts_arr,
                        act_scales,
                        &mut outs,
                    );
                }
                for t in 0..4 {
                    let mut ref_t = vec![0.0f32; rows];
                    vq165_gemv_scalar_f32(
                        mat_arena.as_slice(),
                        &codebook,
                        &scales,
                        act_scales[t],
                        acts_arr[t],
                        rows,
                        cols,
                        &mut ref_t,
                    );
                    for r in 0..rows {
                        assert_eq!(
                            outs[t][r].to_bits(),
                            ref_t[r].to_bits(),
                            "0-ULP multi-token VQ165 mismatch (rows={rows}, cols={cols}, t={t}, r={r})"
                        );
                    }
                }
            }
        }

        // Cross-check pure AVX2 I8 GEMV/GEMM against AVX-VNNI I8 GEMV/GEMM (0-ULP parity)
        #[cfg(target_arch = "x86_64")]
        if host_supports_avx2_vnni() {
            let rows = 11usize;
            let cols = 131usize;
            let weights: Vec<u8> = (0..rows * cols)
                .map(|i| if i % 7 == 0 { 0x80 } else { ((i * 41 + 9) & 0xFF) as u8 })
                .collect();
            let scales_le: Vec<u8> = (0..rows)
                .flat_map(|r| (0.015_625f32 * (1.0 + r as f32 * 0.25)).to_le_bytes())
                .collect();
            let a0: Vec<i8> = (0..cols)
                .map(|c| if c % 3 == 0 { -128 } else { ((c * 19 + 5) & 0xFF) as i8 })
                .collect();
            let a1: Vec<i8> = (0..cols).map(|c| ((c * 29 + 13) & 0xFF) as i8).collect();
            let acts: [&[i8]; 4] = [&a0, &a1, &a0, &a1];
            let act_scales = [0.0625f32, 0.125, 0.03125, 0.25];

            for mul_first in [true, false] {
                let mut v_vnni = vec![0.0f32; rows];
                let mut v_avx2 = vec![0.0f32; rows];
                unsafe {
                    gemv_i8_rows_avx2_vnni(
                        &weights, &scales_le, cols, 0, rows, &a0, 0.0625, mul_first, &mut v_vnni,
                    );
                    gemv_i8_rows_avx2(
                        &weights, &scales_le, cols, 0, rows, &a0, 0.0625, mul_first, &mut v_avx2,
                    );
                }
                for r in 0..rows {
                    assert_eq!(v_vnni[r].to_bits(), v_avx2[r].to_bits());
                }

                let mut m_vnni = [vec![0.0f32; rows], vec![0.0f32; rows], vec![0.0f32; rows], vec![0.0f32; rows]];
                let mut m_avx2 = [vec![0.0f32; rows], vec![0.0f32; rows], vec![0.0f32; rows], vec![0.0f32; rows]];
                unsafe {
                    let [r0, r1, r2, r3] = &mut m_vnni;
                    let mut outs_v: [&mut [f32]; 4] = [r0, r1, r2, r3];
                    gemm_i8_multi_token_avx2_vnni(
                        &weights, &scales_le, cols, 0, rows, 4, acts, act_scales, mul_first, &mut outs_v,
                    );
                    let [q0, q1, q2, q3] = &mut m_avx2;
                    let mut outs_a: [&mut [f32]; 4] = [q0, q1, q2, q3];
                    gemm_i8_multi_token_avx2(
                        &weights, &scales_le, cols, 0, rows, 4, acts, act_scales, mul_first, &mut outs_a,
                    );
                }
                for t in 0..4 {
                    for r in 0..rows {
                        assert_eq!(m_vnni[t][r].to_bits(), m_avx2[t][r].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "on-demand hardware throughput benchmark (--ignored --nocapture)"]
    fn bench_avx2_vnni_vs_avx2_and_i8_roofline_on_host() {
        use core::hint::black_box;
        use saebyeok_core::vq165_pack_row_into;
        use std::time::Instant;

        const ROWS: usize = 64;
        const COLS: usize = 2048;
        const ITERS: usize = 4_000;
        let ops_m1 = (2 * ROWS * COLS * ITERS) as f64;
        let ops_m4 = (4 * 2 * ROWS * COLS * ITERS) as f64;

        let mut codebook = [0i8; 64];
        for (i, slot) in codebook.iter_mut().enumerate() {
            *slot = ((i as i16 * 4) - 128).clamp(-128, 127) as i8;
        }
        let row_bytes = vq165_packed_row_bytes(COLS);
        let mut mat_arena = AlignedArena::new_cacheline_aligned(ROWS * row_bytes).unwrap();
        for r in 0..ROWS {
            let idx_row: Vec<u8> = (0..COLS).map(|c| ((r * 19 + c * 7) & 0x3F) as u8).collect();
            let s = r * row_bytes;
            vq165_pack_row_into(&idx_row, COLS, &mut mat_arena.as_mut_slice()[s..s + row_bytes]);
        }
        let scales = vec![0.015_625f32; ROWS];
        let scales_le: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let acts: Vec<i8> = (0..COLS).map(|c| ((c * 13 + 5) & 0xFF) as i8).collect();
        let mut out = vec![0.0f32; ROWS];

        let disp = Vq165LutDispatcher::new();
        disp.set_force_avx2_max(true);

        // 1. Pure AVX2 VQ165 M=1
        disp.set_force_pure_avx2(true);
        for _ in 0..64 {
            let _ = disp.gemv_checked(mat_arena.as_slice(), &codebook, &scales, 0.0625, &acts, ROWS, COLS, &mut out, None);
        }
        let t0 = Instant::now();
        for _ in 0..ITERS {
            let _ = disp.gemv_checked(
                black_box(mat_arena.as_slice()),
                black_box(&codebook),
                black_box(&scales),
                0.0625,
                black_box(&acts),
                ROWS,
                COLS,
                black_box(&mut out),
                None,
            );
        }
        let vq_avx2_gops = ops_m1 / t0.elapsed().as_secs_f64() / 1e9;

        // 2. AVX-VNNI VQ165 M=1
        disp.set_force_pure_avx2(false);
        for _ in 0..64 {
            let _ = disp.gemv_checked(mat_arena.as_slice(), &codebook, &scales, 0.0625, &acts, ROWS, COLS, &mut out, None);
        }
        let t1 = Instant::now();
        for _ in 0..ITERS {
            let _ = disp.gemv_checked(
                black_box(mat_arena.as_slice()),
                black_box(&codebook),
                black_box(&scales),
                0.0625,
                black_box(&acts),
                ROWS,
                COLS,
                black_box(&mut out),
                None,
            );
        }
        let vq_vnni_m1_gops = ops_m1 / t1.elapsed().as_secs_f64() / 1e9;

        // 3. AVX-VNNI VQ165 M=4
        let mut o0 = vec![0.0f32; ROWS];
        let mut o1 = vec![0.0f32; ROWS];
        let mut o2 = vec![0.0f32; ROWS];
        let mut o3 = vec![0.0f32; ROWS];
        let acts4: [&[i8]; 4] = [&acts, &acts, &acts, &acts];
        let ascales4 = [0.0625f32; 4];
        let t2 = Instant::now();
        for _ in 0..ITERS {
            let mut outs: [&mut [f32]; 4] = [&mut o0, &mut o1, &mut o2, &mut o3];
            let _ = crate::simd_avx512::try_vq165_gemm_multi_token_avx512(
                &disp,
                black_box(mat_arena.as_slice()),
                black_box(&codebook),
                black_box(&scales_le),
                ROWS,
                COLS,
                4,
                black_box(acts4),
                ascales4,
                black_box(&mut outs),
            );
        }
        let vq_vnni_m4_gops = ops_m4 / t2.elapsed().as_secs_f64() / 1e9;

        // 4. I8 Scalar baseline vs AVX-VNNI M=1 & M=4
        let i8_w: Vec<u8> = (0..ROWS * COLS).map(|i| ((i * 29 + 3) & 0xFF) as u8).collect();
        let scalar_iters = 200usize;
        let t_sc = Instant::now();
        for _ in 0..scalar_iters {
            let w = black_box(i8_w.as_slice());
            let x = black_box(acts.as_slice());
            for r in 0..ROWS {
                let row = &w[r * COLS..(r + 1) * COLS];
                let mut dot = 0i32;
                for (&wb, &xb) in row.iter().zip(x.iter()) {
                    dot = dot.wrapping_add(i32::from(wb as i8) * i32::from(xb));
                }
                out[r] = (dot as f32) * 0.001;
            }
            black_box(&out);
        }
        let i8_scalar_gops = ((2 * ROWS * COLS * scalar_iters) as f64) / t_sc.elapsed().as_secs_f64() / 1e9;

        let t_i8_m1 = Instant::now();
        for _ in 0..ITERS {
            let _ = crate::simd_avx512::gemv_i8_rows_f32_fast(
                black_box(&i8_w),
                black_box(&scales_le),
                COLS,
                0,
                ROWS,
                black_box(&acts),
                0.0625,
                true,
                black_box(&mut out),
            );
        }
        let i8_vnni_m1_gops = ops_m1 / t_i8_m1.elapsed().as_secs_f64() / 1e9;

        let t_i8_m4 = Instant::now();
        for _ in 0..ITERS {
            let mut outs: [&mut [f32]; 4] = [&mut o0, &mut o1, &mut o2, &mut o3];
            let _ = crate::simd_avx512::gemm_i8_multi_token_f32_fast(
                black_box(&i8_w),
                black_box(&scales_le),
                COLS,
                0,
                ROWS,
                4,
                black_box(acts4),
                ascales4,
                true,
                black_box(&mut outs),
            );
        }
        let i8_vnni_m4_gops = ops_m4 / t_i8_m4.elapsed().as_secs_f64() / 1e9;

        println!(
            "[1-Core L2 Bench 64x2048] VQ165: AVX2={vq_avx2_gops:.2} GOPS -> AVX-VNNI(M=1)={vq_vnni_m1_gops:.2} GOPS ({:.2}x), AVX-VNNI(M=4)={vq_vnni_m4_gops:.2} GOPS ({:.2}x) | I8: Scalar={i8_scalar_gops:.2} GOPS -> AVX-VNNI(M=1)={i8_vnni_m1_gops:.2} GOPS ({:.1}x), AVX-VNNI(M=4)={i8_vnni_m4_gops:.2} GOPS ({:.1}x)",
            vq_vnni_m1_gops / vq_avx2_gops,
            vq_vnni_m4_gops / vq_avx2_gops,
            i8_vnni_m1_gops / i8_scalar_gops,
            i8_vnni_m4_gops / i8_scalar_gops,
        );
    }

    #[test]
    fn test_nf4_g32_and_i8_avx2_dequant_zero_ulp_and_unaligned_untiled_vq165_parity() {
        use saebyeok_contract::PLE_NF4_CODEBOOK_F32;
        use saebyeok_core::{vq165_pack_row_into, Nf4G32Quantizer};

        // 1. NF4_G32 & I8RowScale 128-element AVX2 fastpath 0-ULP parity across 64 adversarial/random rows
        let mut rng = XorShift64(0x4E46_3432_504C_4531);
        for case in 0..64usize {
            let mut src = [0.0f32; 128];
            for (i, slot) in src.iter_mut().enumerate() {
                *slot = if case == 0 {
                    0.0
                } else {
                    (((rng.next_u64() & 0xFFFF) as f32 / 32768.0) - 1.0)
                        * (0.1 + (i / 32) as f32 * 0.25)
                };
            }
            let mut packed_68 = [0u8; 68];
            let _ = Nf4G32Quantizer::quantize_row_128(&src, &mut packed_68);

            let mut ref_f32 = [0.0f32; 128];
            let mut fast_f32 = [0.0f32; 128];
            Nf4G32Quantizer::dequantize_row_128(&packed_68, &PLE_NF4_CODEBOOK_F32, &mut ref_f32);
            dequantize_nf4_g32_row_128_fast(&packed_68, &PLE_NF4_CODEBOOK_F32, &mut fast_f32);
            assert_eq!(
                fast_f32.map(f32::to_bits),
                ref_f32.map(f32::to_bits),
                "NF4_G32 AVX2 dequant 0-ULP mismatch at case={case}"
            );

            let mut raw_132 = [0u8; 132];
            for b in &mut raw_132[..128] {
                *b = (rng.next_u64() & 0xFF) as u8;
            }
            let scale = 0.0078125f32 * (case as f32 + 1.0);
            raw_132[128..132].copy_from_slice(&scale.to_le_bytes());
            let mut i8_fast = [0.0f32; 128];
            dequantize_i8_row_128_fast(&raw_132, &mut i8_fast);
            for d in 0..128 {
                let exp = f32::from(raw_132[d] as i8) * scale;
                assert_eq!(i8_fast[d].to_bits(), exp.to_bits());
            }
        }

        // 2. Unaligned (+3 byte offset!) & untiled `gemv_le_scales_checked` MUST stay on SIMD
        //    (0 scalar fallbacks!) and match aligned `gemv_checked` to 0 ULP across 300 rows!
        let rows = 300usize;
        let cols = 512usize;
        let row_bytes = vq165_packed_row_bytes(cols);
        let mut codebook = [0i8; 64];
        for (i, slot) in codebook.iter_mut().enumerate() {
            *slot = ((i as i16 * 4) - 128).clamp(-128, 127) as i8;
        }
        let mut unaligned_buf = vec![0u8; 3 + rows * row_bytes];
        for r in 0..rows {
            let idx_row: Vec<u8> = (0..cols).map(|c| ((r * 17 + c * 11) & 0x3F) as u8).collect();
            let s = 3 + r * row_bytes;
            vq165_pack_row_into(&idx_row, cols, &mut unaligned_buf[s..s + row_bytes]);
        }
        let scales_f32: Vec<f32> = (0..rows).map(|r| 0.0125 * (1.0 + (r % 19) as f32 * 0.05)).collect();
        let scales_le: Vec<u8> = scales_f32.iter().flat_map(|s| s.to_le_bytes()).collect();
        let acts: Vec<i8> = (0..cols).map(|c| ((c as i32 * 23 - 117) & 0xFF) as i8).collect();
        let hoisted_bias = sum_i8_x128_fast(&acts);

        let disp = Vq165LutDispatcher::new();
        let fb_before = disp.fallback_count();
        let mut out_ref = vec![0.0f32; rows];
        let mut out_untiled = vec![0.0f32; rows];

        let b_ref = disp.gemv_checked(
            &unaligned_buf[3..],
            &codebook,
            &scales_f32,
            0.03125,
            &acts,
            rows,
            cols,
            &mut out_ref,
            None,
        );
        let b_untiled = disp.gemv_le_scales_checked(
            &unaligned_buf[3..],
            &codebook,
            &scales_le,
            0.03125,
            &acts,
            Some(hoisted_bias),
            rows,
            cols,
            &mut out_untiled,
        );
        if disp.avx2_available() {
            assert_ne!(b_ref, SimdLutBackend::ScalarFallback);
            assert_eq!(b_untiled, b_ref);
            assert_eq!(disp.fallback_count(), fb_before, "unaligned slice must NOT fall back to scalar");
        }
        assert_eq!(
            out_untiled.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "untiled LE-scale VQ165 GEMV must be 0-ULP identical to reference"
        );
    }
}
