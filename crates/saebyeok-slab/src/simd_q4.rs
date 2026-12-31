// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Safe (`0` raw-pointer blocks) deterministic `IQ4_XS` (`4.25 bpw`, `136 B / 256 w`) and `Q4_K`
//! (`4.50 bpw`, `144 B / 256 w`) block quantize/dequantize, bit-exact `Q24.40` (`i64`) integer
//! dot-product reference, runtime CPU ISA dispatcher (`AVX-512` -> `SAEBYEOK AVX-VNNI` -> `AVX2`
//! -> `Scalar`), and zero-allocation `ColdExpertQ4FfnHeader` (`Q4FF`) evaluators.
//!
//! # Bit-Exact Cross-Tier Integer Contract (`Scalar == AVX2 == AVX-VNNI == AVX-512 == GPU PTX dp4a`)
//! All tiers compute the exact same integer per-superblock dot sums:
//! - `IQ4_XS`:
//!   `weighted_dot_i32 = sum_{ib=0..8} ((ls[ib] as i32) - 32) * sum_{k=0..32} IQ4_XS_LUT[nib(ib,k)] * x_i8[ib*32+k]`
//!   (max magnitude `133,169,152 < 2^28`, zero `i32` overflow).
//! - `Q4_K`:
//!   `pos_dot_i32 = sum_{ib=0..8} sc[ib] * sum_{k=0..32} q4_u8(ib,k) * x_i8[ib*32+k]`
//!   `min_dot_i32 = sum_{ib=0..8} m[ib]  * sum_{k=0..32} x_i8[ib*32+k]`
//!   (max magnitudes `30,965,760` and `2,064,384`, zero `i32` overflow).
//!
//! Each superblock's integer dot is converted to `Q24.40` (`i64`, 40 fractional bits, clamped to
//! `±Q24_40_TERM_MAX_I64 = ±2^59`) via exact integer IEEE-754 `f16`/`f32` mantissa-exponent
//! decomposition (`i128` product + deterministic round-to-nearest-even right-shift), then summed
//! in exact `i64` (`0` floating-point rounding or FTZ/subnormal drift across x86 and NVIDIA PTX).

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use saebyeok_contract::{
    crc32c, validate_cold_expert_q4_ffn_slice, ColdExpertQ4FfnHeader, WeightQuantKind,
    COLD_EXPERT_Q4_FFN_HEADER_SIZE, COLD_EXPERT_Q4_FFN_MAGIC, IQ4_XS_LUT_CENTROIDS_I8,
    IQ4_XS_SUPERBLOCK_BYTES, Q4_K_SUPERBLOCK_BYTES, Q4_SUPERBLOCK_WEIGHTS,
};
use saebyeok_core::{
    f16_le_to_f32, f64_to_f16_clamped_bits, q24_40_to_f32, quantize_row_symmetric_i8,
    vq165_swiglu_elem_f32, Q24_40_FRAC_BITS, Q24_40_TERM_MAX_I64,
};

use crate::simd_avx2::{
    host_supports_avx2, host_supports_avx2_vnni, try_eval_iq4_xs_rows_q8_sb_multi_token_avx2,
    try_eval_iq4_xs_rows_q8_sb_multi_token_avx2_vnni, try_eval_q4_k_rows_q8_sb_multi_token_avx2,
    try_eval_q4_k_rows_q8_sb_multi_token_avx2_vnni, try_iq4_xs_block_weighted_dot_avx2,
    try_iq4_xs_block_weighted_dot_avx2_vnni, try_iq4_xs_row_dot_q24_40_avx2,
    try_iq4_xs_row_dot_q24_40_avx2_vnni, try_iq4_xs_row_dot_q8_sb_q24_40_avx2,
    try_iq4_xs_row_dot_q8_sb_q24_40_avx2_vnni, try_q4_k_block_weighted_dots_avx2,
    try_q4_k_block_weighted_dots_avx2_vnni, try_q4_k_row_dot_q24_40_avx2,
    try_q4_k_row_dot_q24_40_avx2_vnni, try_q4_k_row_dot_q8_sb_q24_40_avx2,
    try_q4_k_row_dot_q8_sb_q24_40_avx2_vnni, SimdLutBackend,
};
use crate::simd_avx512::{
    host_supports_avx512_vbmi_vnni, try_eval_iq4_xs_rows_q8_sb_multi_token_avx512,
    try_eval_q4_k_rows_q8_sb_multi_token_avx512, try_iq4_xs_block_weighted_dot_avx512,
    try_iq4_xs_row_dot_q24_40_avx512, try_iq4_xs_row_dot_q8_sb_q24_40_avx512,
    try_q4_k_block_weighted_dots_avx512, try_q4_k_row_dot_q24_40_avx512,
    try_q4_k_row_dot_q8_sb_q24_40_avx512,
};

/// IEEE-754 binary16 encoding of `1.0` (`0x3C00`).
pub const F16_ONE_BITS: u16 = 0x3C00;

/// Deterministic `Q8_1`-style quantized 256-element activation super-block for integer `dp4a`
/// dot products against `IQ4_XS` and `Q4_K` weight super-blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q8SuperBlock256 {
    pub d_f16_bits: u16,
    pub qs: [i8; Q4_SUPERBLOCK_WEIGHTS],
    pub sub_sums: [i32; 8],
}

impl Default for Q8SuperBlock256 {
    #[inline]
    fn default() -> Self {
        Self {
            d_f16_bits: 0,
            qs: [0i8; Q4_SUPERBLOCK_WEIGHTS],
            sub_sums: [0i32; 8],
        }
    }
}

/// Zero-allocation quantization of a contiguous `f32` vector (`len > 0 && len % 256 == 0`) into
/// pre-allocated [`Q8SuperBlock256`] blocks matching GPU `QUANTIZE_Q8_1_F32_PTX` bit-for-bit.
pub fn quantize_f32_slice_to_q8_sb_into(
    src: &[f32],
    dst: &mut [Q8SuperBlock256],
) -> Result<usize, String> {
    if src.is_empty() || src.len() % Q4_SUPERBLOCK_WEIGHTS != 0 {
        return Err(format!(
            "quantize_f32_slice_to_q8_sb_into length ({}) must be > 0 and divisible by {Q4_SUPERBLOCK_WEIGHTS}",
            src.len()
        ));
    }
    let blocks = src.len() / Q4_SUPERBLOCK_WEIGHTS;
    if dst.len() < blocks {
        return Err(format!(
            "quantize_f32_slice_to_q8_sb_into dst len {} < required {blocks}",
            dst.len()
        ));
    }
    for b in 0..blocks {
        let chunk: &[f32; Q4_SUPERBLOCK_WEIGHTS] = src
            [b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS]
            .try_into()
            .unwrap();
        dst[b] = Q8SuperBlock256::quantize_from_f32(chunk);
    }
    Ok(blocks)
}

impl Q8SuperBlock256 {
    /// Quantize `256` `f32` activations into a deterministic `Q8SuperBlock256` with `f16` scale
    /// and precomputed 32-element signed sub-block sums.
    #[must_use]
    pub fn quantize_from_f32(src: &[f32; Q4_SUPERBLOCK_WEIGHTS]) -> Self {
        let mut max_abs = 0.0f32;
        for &v in src {
            if v.is_finite() {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
        if max_abs == 0.0 {
            return Self {
                d_f16_bits: 0,
                qs: [0i8; Q4_SUPERBLOCK_WEIGHTS],
                sub_sums: [0i32; 8],
            };
        }
        let d_bits = f64_to_f16_clamped_bits(f64::from(max_abs / 127.0f32));
        let d = f16_le_to_f32(d_bits.to_le_bytes());
        if d == 0.0 || !d.is_finite() {
            return Self {
                d_f16_bits: 0,
                qs: [0i8; Q4_SUPERBLOCK_WEIGHTS],
                sub_sums: [0i32; 8],
            };
        }
        let inv_d = 1.0f32 / d;
        let mut qs = [0i8; Q4_SUPERBLOCK_WEIGHTS];
        let mut sub_sums = [0i32; 8];
        for ib in 0..8 {
            let mut s = 0i32;
            for k in 0..32 {
                let idx = ib * 32 + k;
                let v = if src[idx].is_finite() { src[idx] } else { 0.0 };
                let q = (v * inv_d).clamp(-127.0, 127.0).round_ties_even() as i8;
                qs[idx] = q;
                s += i32::from(q);
            }
            sub_sums[ib] = s;
        }
        Self {
            d_f16_bits: d_bits,
            qs,
            sub_sums,
        }
    }
}

/// Exact integer IEEE-754 binary16 decomposition `(signed_mantissa, binary_exp)` such that
/// `value == signed_mantissa * 2^binary_exp`, returning `None` for `NaN`/`Inf`.
#[inline]
#[must_use]
pub const fn decode_f16_mant_exp(bits: u16) -> Option<(i64, i32)> {
    let sign = (bits >> 15) != 0;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as i64;
    if exp == 31 {
        return None;
    }
    let (mant, shift) = if exp == 0 {
        if frac == 0 {
            return Some((0, 0));
        }
        (frac, -24)
    } else {
        ((1i64 << 10) | frac, exp - 25)
    };
    Some((if sign { -mant } else { mant }, shift))
}

/// Exact integer IEEE-754 binary32 decomposition `(signed_mantissa, binary_exp)` such that
/// `value == signed_mantissa * 2^binary_exp`, returning `None` for `NaN`/`Inf`.
#[inline]
#[must_use]
pub fn decode_f32_mant_exp(val: f32) -> Option<(i64, i32)> {
    let bits = val.to_bits();
    let sign = (bits >> 31) != 0;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = (bits & 0x007F_FFFF) as i64;
    if exp == 255 {
        return None;
    }
    let (mant, shift) = if exp == 0 {
        if frac == 0 {
            return Some((0, 0));
        }
        (frac, -149)
    } else {
        ((1i64 << 23) | frac, exp - 150)
    };
    Some((if sign { -mant } else { mant }, shift))
}

/// Pure-integer conversion of `mant * 2^shift_to_q24_40` into clamped `Q24.40` (`i64`,
/// `±Q24_40_TERM_MAX_I64`) using deterministic round-to-nearest-even (`0` FPU instructions).
#[inline]
#[must_use]
pub const fn scale_i128_to_q24_40_clamped(mant: i128, shift_to_q24_40: i32) -> i64 {
    if mant == 0 {
        return 0;
    }
    let neg = mant < 0;
    let abs_m: u128 = mant.unsigned_abs();
    let limit: u128 = Q24_40_TERM_MAX_I64 as u128;

    let mag: u128 = if shift_to_q24_40 >= 0 {
        let lshift = shift_to_q24_40 as u32;
        if lshift >= 64 {
            limit
        } else {
            match abs_m.checked_shl(lshift) {
                Some(v) if v <= limit => v,
                _ => limit,
            }
        }
    } else {
        let rshift = shift_to_q24_40.unsigned_abs();
        if rshift >= 128 {
            0
        } else {
            let q = abs_m >> rshift;
            let mask = (1u128 << rshift) - 1;
            let rem = abs_m & mask;
            let half = 1u128 << (rshift - 1);
            let rounded = if rem > half || (rem == half && (q & 1) == 1) {
                q + 1
            } else {
                q
            };
            if rounded > limit {
                limit
            } else {
                rounded
            }
        }
    };

    let signed_mag = mag as i64;
    if neg {
        -signed_mag
    } else {
        signed_mag
    }
}

/// Convert one super-block's integer weighted dot `int_dot` scaled by `d_w_f16 * row_scale_f16 * act_scale`
/// directly into clamped `Q24.40` (`i64`) with `0` floating-point rounding.
#[inline]
#[must_use]
pub fn q24_40_term_from_int_dot(
    int_dot: i64,
    d_w_f16: u16,
    row_scale_f16: u16,
    act_scale: f32,
) -> i64 {
    if int_dot == 0 {
        return 0;
    }
    let (Some((dw_m, dw_e)), Some((rs_m, rs_e)), Some((ax_m, ax_e))) = (
        decode_f16_mant_exp(d_w_f16),
        decode_f16_mant_exp(row_scale_f16),
        decode_f32_mant_exp(act_scale),
    ) else {
        return 0;
    };
    if dw_m == 0 || rs_m == 0 || ax_m == 0 {
        return 0;
    }
    let prod = i128::from(int_dot) * i128::from(dw_m) * i128::from(rs_m) * i128::from(ax_m);
    let shift = dw_e + rs_e + ax_e + (Q24_40_FRAC_BITS as i32);
    scale_i128_to_q24_40_clamped(prod, shift)
}

/// Pure-integer `Q24.40` term helper for `Q8SuperBlock256` (`f16` weight scale × `f16` activation scale).
#[inline]
#[must_use]
pub const fn q24_40_term_from_f16_pair(int_dot: i64, d_w_f16: u16, d_x_f16: u16) -> i64 {
    if int_dot == 0 {
        return 0;
    }
    let (Some((dw_m, dw_e)), Some((dx_m, dx_e))) =
        (decode_f16_mant_exp(d_w_f16), decode_f16_mant_exp(d_x_f16))
    else {
        return 0;
    };
    if dw_m == 0 || dx_m == 0 {
        return 0;
    }
    let prod = (int_dot as i128) * (dw_m as i128) * (dx_m as i128);
    let shift = dw_e + dx_e + (Q24_40_FRAC_BITS as i32);
    scale_i128_to_q24_40_clamped(prod, shift)
}

/// Fast pure-`i64` exact `Q24.40` term helper from pre-decoded `f16` `(mant, exp)` pairs.
#[inline]
#[must_use]
pub const fn q24_40_term_from_decoded_f16_i64(
    int_dot: i32,
    dw_m: i64,
    dw_e: i32,
    dx_m: i64,
    dx_e: i32,
) -> i64 {
    if int_dot == 0 || dw_m == 0 || dx_m == 0 {
        return 0;
    }
    let prod = (int_dot as i64) * dw_m * dx_m;
    let shift = dw_e + dx_e + (Q24_40_FRAC_BITS as i32);
    let neg = prod < 0;
    let abs_m = prod.unsigned_abs();
    let limit = Q24_40_TERM_MAX_I64 as u64;

    let mag = if shift >= 0 {
        let lshift = shift as u32;
        if lshift >= 64 || abs_m > (limit >> lshift) {
            limit
        } else {
            abs_m << lshift
        }
    } else {
        let rshift = shift.unsigned_abs();
        if rshift >= 64 {
            0
        } else {
            let q = abs_m >> rshift;
            let mask = (1u64 << rshift) - 1;
            let rem = abs_m & mask;
            let half = 1u64 << (rshift - 1);
            let rounded = if rem > half || (rem == half && (q & 1) == 1) {
                q + 1
            } else {
                q
            };
            if rounded > limit {
                limit
            } else {
                rounded
            }
        }
    };

    let signed_mag = mag as i64;
    if neg {
        -signed_mag
    } else {
        signed_mag
    }
}

// ============================================================================
// IQ4_XS (4.25 bpw, 136 B / 256 w) Block Quantize / Dequantize / Scalar Dot
// ============================================================================

/// Decode the 8 signed 6-bit sub-block scales `sc[ib] in -32..=31` from a `136 B` `IQ4_XS` block.
#[inline]
#[must_use]
pub fn decode_iq4_xs_subscales(block: &[u8; IQ4_XS_SUPERBLOCK_BYTES]) -> [i32; 8] {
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

/// Deterministically quantize `256` `f32` weights into one `136 B` `IQ4_XS` super-block
/// matching `ggml` `block_iq4_xs` (`d: f16 | scales_h: u16 | scales_l: [u8; 4] | qs: [u8; 128]`).
pub fn iq4_xs_quantize_block_256(
    src: &[f32; Q4_SUPERBLOCK_WEIGHTS],
    out: &mut [u8; IQ4_XS_SUPERBLOCK_BYTES],
) {
    out.fill(0);

    let mut sub_scales = [0.0f32; 8];
    let mut max_sub_scale = 0.0f32;
    for ib in 0..8 {
        let mut max_pos = 0.0f32;
        let mut max_neg = 0.0f32;
        let base = ib * 32;
        for k in 0..32 {
            let v = src[base + k];
            if !v.is_finite() {
                continue;
            }
            if v > max_pos {
                max_pos = v;
            } else if -v > max_neg {
                max_neg = -v;
            }
        }
        let s_ib = (max_pos / 113.0).max(max_neg / 127.0);
        sub_scales[ib] = s_ib;
        if s_ib > max_sub_scale {
            max_sub_scale = s_ib;
        }
    }

    if max_sub_scale == 0.0 {
        out[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes());
        return;
    }

    let d_f16 = f64_to_f16_clamped_bits(f64::from(max_sub_scale) / 31.0);
    let d = f16_le_to_f32(d_f16.to_le_bytes());
    if d == 0.0 || !d.is_finite() {
        out[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes());
        return;
    }

    out[0..2].copy_from_slice(&d_f16.to_le_bytes());

    let mut scales_h = 0u16;
    let mut scales_l = [0u8; 4];

    for ib in 0..8 {
        let sc_i32 = (sub_scales[ib] / d).round().clamp(0.0, 31.0) as i32;
        let ls = (sc_i32 + 32) as u8;
        let low4 = ls & 0x0F;
        let high2 = u16::from((ls >> 4) & 0x03);
        scales_l[ib >> 1] |= low4 << (4 * (ib & 1));
        scales_h |= high2 << (2 * ib);

        let dl = d * (sc_i32 as f32);
        let base_w = ib * 32;
        let base_q = 8 + ib * 16;

        for j in 0..16 {
            let w_lo = if src[base_w + j].is_finite() {
                src[base_w + j]
            } else {
                0.0
            };
            let w_hi = if src[base_w + 16 + j].is_finite() {
                src[base_w + 16 + j]
            } else {
                0.0
            };
            let n_lo = nearest_iq4_xs_nibble(w_lo, dl);
            let n_hi = nearest_iq4_xs_nibble(w_hi, dl);
            out[base_q + j] = (n_lo & 0x0F) | ((n_hi & 0x0F) << 4);
        }
    }

    out[2..4].copy_from_slice(&scales_h.to_le_bytes());
    out[4..8].copy_from_slice(&scales_l);
}

#[inline]
fn nearest_iq4_xs_nibble(w: f32, dl: f32) -> u8 {
    if dl == 0.0 {
        return 8;
    }
    let mut best_idx = 0u8;
    let mut best_err = f32::INFINITY;
    for (idx, &c) in IQ4_XS_LUT_CENTROIDS_I8.iter().enumerate() {
        let diff = w - dl * f32::from(c);
        let err = diff * diff;
        if err < best_err {
            best_err = err;
            best_idx = idx as u8;
        }
    }
    best_idx
}

/// Deterministically dequantize one `136 B` `IQ4_XS` super-block into `256` `f32` weights.
pub fn iq4_xs_dequantize_block_256(
    block: &[u8; IQ4_XS_SUPERBLOCK_BYTES],
    out: &mut [f32; Q4_SUPERBLOCK_WEIGHTS],
) {
    let d = f16_le_to_f32([block[0], block[1]]);
    let sc = decode_iq4_xs_subscales(block);
    let qs = &block[8..136];
    for ib in 0..8 {
        let dl = d * (sc[ib] as f32);
        let q_sub = &qs[ib * 16..ib * 16 + 16];
        let o_base = ib * 32;
        for j in 0..16 {
            let b = q_sub[j];
            let lo = IQ4_XS_LUT_CENTROIDS_I8[(b & 0x0F) as usize];
            let hi = IQ4_XS_LUT_CENTROIDS_I8[(b >> 4) as usize];
            out[o_base + j] = dl * f32::from(lo);
            out[o_base + 16 + j] = dl * f32::from(hi);
        }
    }
}

/// Scalar bit-exact integer weighted dot product for one `136 B` `IQ4_XS` super-block (`256` weights).
#[inline]
#[must_use]
pub fn iq4_xs_block_weighted_dot_scalar(
    block: &[u8; IQ4_XS_SUPERBLOCK_BYTES],
    x_i8: &[i8; Q4_SUPERBLOCK_WEIGHTS],
) -> i32 {
    let sc = decode_iq4_xs_subscales(block);
    let qs = &block[8..136];
    let mut total = 0i32;
    for ib in 0..8 {
        let q_sub = &qs[ib * 16..ib * 16 + 16];
        let x_sub = &x_i8[ib * 32..ib * 32 + 32];
        let mut sub_dot = 0i32;
        for j in 0..16 {
            let b = q_sub[j];
            let w_lo = i32::from(IQ4_XS_LUT_CENTROIDS_I8[(b & 0x0F) as usize]);
            let w_hi = i32::from(IQ4_XS_LUT_CENTROIDS_I8[(b >> 4) as usize]);
            sub_dot += w_lo * i32::from(x_sub[j]) + w_hi * i32::from(x_sub[16 + j]);
        }
        total += sc[ib] * sub_dot;
    }
    total
}

/// Scalar bit-exact `Q24.40` (`i64`) row dot product over contiguous `136 B` `IQ4_XS` super-blocks.
#[must_use]
pub fn iq4_xs_row_dot_q24_40_scalar(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> i64 {
    if !act_scale.is_finite() || x_i8.is_empty() || x_i8.len() % Q4_SUPERBLOCK_WEIGHTS != 0 {
        return 0;
    }
    let n_blocks = x_i8.len() / Q4_SUPERBLOCK_WEIGHTS;
    if row_blocks.len() < n_blocks.saturating_mul(IQ4_XS_SUPERBLOCK_BYTES) {
        return 0;
    }
    let mut acc_q24_40 = 0i64;
    for b in 0..n_blocks {
        let blk_slice = &row_blocks[b * IQ4_XS_SUPERBLOCK_BYTES..(b + 1) * IQ4_XS_SUPERBLOCK_BYTES];
        let x_slice = &x_i8[b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS];
        let blk_arr: &[u8; IQ4_XS_SUPERBLOCK_BYTES] = blk_slice.try_into().unwrap();
        let x_arr: &[i8; Q4_SUPERBLOCK_WEIGHTS] = x_slice.try_into().unwrap();
        let weighted_dot = iq4_xs_block_weighted_dot_scalar(blk_arr, x_arr);
        let d_f16 = u16::from_le_bytes([blk_arr[0], blk_arr[1]]);
        let term = q24_40_term_from_int_dot(
            i64::from(weighted_dot),
            d_f16,
            row_scale_f16,
            act_scale,
        );
        acc_q24_40 = acc_q24_40.saturating_add(term);
    }
    acc_q24_40
}

// ============================================================================
// Q4_K (4.50 bpw, 144 B / 256 w) Block Quantize / Dequantize / Scalar Dot
// ============================================================================

/// Decode the 8 unsigned 6-bit sub-block scales `sc[0..8]` and mins `m[0..8]` from a `144 B`
/// `Q4_K` super-block (exact `ggml` `get_scale_min_k4`).
#[inline]
#[must_use]
pub fn decode_q4_k_scales_mins(block: &[u8; Q4_K_SUPERBLOCK_BYTES]) -> ([i32; 8], [i32; 8]) {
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

/// Deterministically quantize `256` `f32` weights into one `144 B` `Q4_K` super-block
/// matching `ggml` `block_q4_K` (`d: f16 | dmin: f16 | scales: [u8; 12] | qs: [u8; 128]`).
pub fn q4_k_quantize_block_256(
    src: &[f32; Q4_SUPERBLOCK_WEIGHTS],
    out: &mut [u8; Q4_K_SUPERBLOCK_BYTES],
) {
    out.fill(0);

    let mut sub_scales = [0.0f32; 8];
    let mut sub_mins = [0.0f32; 8];
    let mut max_scale = 0.0f32;
    let mut max_min = 0.0f32;

    for ib in 0..8 {
        let base = ib * 32;
        let mut w_min = 0.0f32;
        let mut w_max = 0.0f32;
        for k in 0..32 {
            let v = src[base + k];
            if !v.is_finite() {
                continue;
            }
            if v < w_min {
                w_min = v;
            }
            if v > w_max {
                w_max = v;
            }
        }
        let min_pos = -w_min;
        let span = (w_max - w_min) / 15.0;
        sub_scales[ib] = span;
        sub_mins[ib] = min_pos;
        if span > max_scale {
            max_scale = span;
        }
        if min_pos > max_min {
            max_min = min_pos;
        }
    }

    let d_f16 = if max_scale > 0.0 {
        f64_to_f16_clamped_bits(f64::from(max_scale) / 63.0)
    } else {
        0
    };
    let dmin_f16 = if max_min > 0.0 {
        f64_to_f16_clamped_bits(f64::from(max_min) / 63.0)
    } else {
        0
    };
    let d = f16_le_to_f32(d_f16.to_le_bytes());
    let dmin = f16_le_to_f32(dmin_f16.to_le_bytes());

    out[0..2].copy_from_slice(&d_f16.to_le_bytes());
    out[2..4].copy_from_slice(&dmin_f16.to_le_bytes());

    let mut sc = [0u8; 8];
    let mut m = [0u8; 8];
    for ib in 0..8 {
        sc[ib] = if d > 0.0 {
            (sub_scales[ib] / d).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        m[ib] = if dmin > 0.0 {
            (sub_mins[ib] / dmin).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
    }

    let mut scales_packed = [0u8; 12];
    for j in 0..4 {
        scales_packed[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        scales_packed[j + 4] = (m[j] & 63) | ((m[j + 4] >> 4) << 6);
        scales_packed[j + 8] = (sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4);
    }
    out[4..16].copy_from_slice(&scales_packed);

    for chunk in 0..4 {
        let sub_lo = chunk * 2;
        let sub_hi = sub_lo + 1;
        let d_lo = d * f32::from(sc[sub_lo]);
        let min_lo = dmin * f32::from(m[sub_lo]);
        let d_hi = d * f32::from(sc[sub_hi]);
        let min_hi = dmin * f32::from(m[sub_hi]);
        let base_w = chunk * 64;
        let base_q = 16 + chunk * 32;
        for l in 0..32 {
            let v_lo = if src[base_w + l].is_finite() {
                src[base_w + l]
            } else {
                0.0
            };
            let v_hi = if src[base_w + 32 + l].is_finite() {
                src[base_w + 32 + l]
            } else {
                0.0
            };
            let q_lo = if d_lo > 0.0 {
                ((v_lo + min_lo) / d_lo).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            let q_hi = if d_hi > 0.0 {
                ((v_hi + min_hi) / d_hi).round().clamp(0.0, 15.0) as u8
            } else {
                0
            };
            out[base_q + l] = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4);
        }
    }
}

/// Deterministically dequantize one `144 B` `Q4_K` super-block into `256` `f32` weights.
pub fn q4_k_dequantize_block_256(
    block: &[u8; Q4_K_SUPERBLOCK_BYTES],
    out: &mut [f32; Q4_SUPERBLOCK_WEIGHTS],
) {
    let d = f16_le_to_f32([block[0], block[1]]);
    let dmin = f16_le_to_f32([block[2], block[3]]);
    let (sc, m) = decode_q4_k_scales_mins(block);
    let qs = &block[16..144];
    for chunk in 0..4 {
        let sub_lo = chunk * 2;
        let sub_hi = sub_lo + 1;
        let d_lo = d * (sc[sub_lo] as f32);
        let min_lo = dmin * (m[sub_lo] as f32);
        let d_hi = d * (sc[sub_hi] as f32);
        let min_hi = dmin * (m[sub_hi] as f32);
        let q_chunk = &qs[chunk * 32..chunk * 32 + 32];
        let o_base = chunk * 64;
        for l in 0..32 {
            let b = q_chunk[l];
            out[o_base + l] = d_lo * f32::from(b & 0x0F) - min_lo;
            out[o_base + 32 + l] = d_hi * f32::from(b >> 4) - min_hi;
        }
    }
}

/// Scalar bit-exact integer weighted dots `(pos_sum_i32, min_sum_i32)` for one `144 B` `Q4_K`
/// super-block (`256` weights).
#[inline]
#[must_use]
pub fn q4_k_block_weighted_dots_scalar(
    block: &[u8; Q4_K_SUPERBLOCK_BYTES],
    x_i8: &[i8; Q4_SUPERBLOCK_WEIGHTS],
) -> (i32, i32) {
    let (sc, m) = decode_q4_k_scales_mins(block);
    let qs = &block[16..144];
    let mut pos_sum = 0i32;
    let mut min_sum = 0i32;

    for chunk in 0..4 {
        let q_chunk = &qs[chunk * 32..chunk * 32 + 32];
        let x_lo = &x_i8[chunk * 64..chunk * 64 + 32];
        let x_hi = &x_i8[chunk * 64 + 32..chunk * 64 + 64];
        let mut dot_lo = 0i32;
        let mut dot_hi = 0i32;
        let mut xsum_lo = 0i32;
        let mut xsum_hi = 0i32;
        for l in 0..32 {
            let b = q_chunk[l];
            let ql = i32::from(b & 0x0F);
            let qh = i32::from(b >> 4);
            let xl = i32::from(x_lo[l]);
            let xh = i32::from(x_hi[l]);
            dot_lo += ql * xl;
            dot_hi += qh * xh;
            xsum_lo += xl;
            xsum_hi += xh;
        }
        pos_sum += sc[chunk * 2] * dot_lo + sc[chunk * 2 + 1] * dot_hi;
        min_sum += m[chunk * 2] * xsum_lo + m[chunk * 2 + 1] * xsum_hi;
    }

    (pos_sum, min_sum)
}

/// Scalar bit-exact `Q24.40` (`i64`) row dot product over contiguous `144 B` `Q4_K` super-blocks.
#[must_use]
pub fn q4_k_row_dot_q24_40_scalar(
    row_blocks: &[u8],
    x_i8: &[i8],
    act_scale: f32,
    row_scale_f16: u16,
) -> i64 {
    if !act_scale.is_finite() || x_i8.is_empty() || x_i8.len() % Q4_SUPERBLOCK_WEIGHTS != 0 {
        return 0;
    }
    let n_blocks = x_i8.len() / Q4_SUPERBLOCK_WEIGHTS;
    if row_blocks.len() < n_blocks.saturating_mul(Q4_K_SUPERBLOCK_BYTES) {
        return 0;
    }
    let mut acc_q24_40 = 0i64;
    for b in 0..n_blocks {
        let blk_slice = &row_blocks[b * Q4_K_SUPERBLOCK_BYTES..(b + 1) * Q4_K_SUPERBLOCK_BYTES];
        let x_slice = &x_i8[b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS];
        let blk_arr: &[u8; Q4_K_SUPERBLOCK_BYTES] = blk_slice.try_into().unwrap();
        let x_arr: &[i8; Q4_SUPERBLOCK_WEIGHTS] = x_slice.try_into().unwrap();
        let (pos_dot, min_dot) = q4_k_block_weighted_dots_scalar(blk_arr, x_arr);
        let d_f16 = u16::from_le_bytes([blk_arr[0], blk_arr[1]]);
        let dmin_f16 = u16::from_le_bytes([blk_arr[2], blk_arr[3]]);
        let pos_term = q24_40_term_from_int_dot(
            i64::from(pos_dot),
            d_f16,
            row_scale_f16,
            act_scale,
        );
        let min_term = q24_40_term_from_int_dot(
            i64::from(min_dot),
            dmin_f16,
            row_scale_f16,
            act_scale,
        );
        acc_q24_40 = acc_q24_40.saturating_add(pos_term.saturating_sub(min_term));
    }
    acc_q24_40
}

// ============================================================================
// Matrix Quantization Helpers (IQ4_XS / Q4_K)
// ============================================================================

/// Super-block byte width (`136` for `IQ4_XS`, `144` for `Q4_K`).
#[inline]
#[must_use]
pub const fn q4_superblock_bytes(quant: WeightQuantKind) -> Option<usize> {
    match quant {
        WeightQuantKind::Iq4Xs => Some(IQ4_XS_SUPERBLOCK_BYTES),
        WeightQuantKind::Q4K => Some(Q4_K_SUPERBLOCK_BYTES),
        _ => None,
    }
}

/// Checked packed row byte length for a `Q4` (`IQ4_XS` or `Q4_K`) matrix (`cols % 256 == 0`).
#[inline]
#[must_use]
pub const fn q4_packed_row_bytes(cols: usize, quant: WeightQuantKind) -> Option<usize> {
    if cols == 0 || cols % Q4_SUPERBLOCK_WEIGHTS != 0 {
        return None;
    }
    let Some(sb) = q4_superblock_bytes(quant) else {
        return None;
    };
    (cols / Q4_SUPERBLOCK_WEIGHTS).checked_mul(sb)
}

/// Quantize `rows × cols` row-major `f32` weights (`cols % 256 == 0`) directly into `out` (`0` extra
/// heap allocation beyond caller's slice).
pub fn q4_quantize_rows_into(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
    quant: WeightQuantKind,
    out: &mut [u8],
) -> Result<(), String> {
    let sb = q4_superblock_bytes(quant)
        .ok_or_else(|| format!("unsupported Q4 quant kind {quant:?} (expected Iq4Xs or Q4K)"))?;
    if cols == 0 || cols % Q4_SUPERBLOCK_WEIGHTS != 0 {
        return Err(format!(
            "Q4 quantization requires cols ({cols}) > 0 and divisible by {Q4_SUPERBLOCK_WEIGHTS}"
        ));
    }
    let expected_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| "Q4 matrix element count overflow".to_owned())?;
    if weights_f32.len() < expected_elems {
        return Err(format!(
            "Q4 source weights len {} < {}x{}",
            weights_f32.len(),
            rows,
            cols
        ));
    }
    let blocks_per_row = cols / Q4_SUPERBLOCK_WEIGHTS;
    let row_bytes = blocks_per_row
        .checked_mul(sb)
        .ok_or_else(|| "Q4 row byte count overflow".to_owned())?;
    let total_bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "Q4 matrix byte count overflow".to_owned())?;
    if out.len() < total_bytes {
        return Err(format!(
            "Q4 destination buffer len {} < required {total_bytes}",
            out.len()
        ));
    }

    for r in 0..rows {
        let src_row = &weights_f32[r * cols..(r + 1) * cols];
        let dst_row = &mut out[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..blocks_per_row {
            let src_blk: &[f32; Q4_SUPERBLOCK_WEIGHTS] = src_row
                [b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS]
                .try_into()
                .unwrap();
            match quant {
                WeightQuantKind::Iq4Xs => {
                    let dst_blk: &mut [u8; IQ4_XS_SUPERBLOCK_BYTES] =
                        (&mut dst_row[b * IQ4_XS_SUPERBLOCK_BYTES..(b + 1) * IQ4_XS_SUPERBLOCK_BYTES])
                            .try_into()
                            .unwrap();
                    iq4_xs_quantize_block_256(src_blk, dst_blk);
                }
                WeightQuantKind::Q4K => {
                    let dst_blk: &mut [u8; Q4_K_SUPERBLOCK_BYTES] =
                        (&mut dst_row[b * Q4_K_SUPERBLOCK_BYTES..(b + 1) * Q4_K_SUPERBLOCK_BYTES])
                            .try_into()
                            .unwrap();
                    q4_k_quantize_block_256(src_blk, dst_blk);
                }
                _ => unreachable!(),
            }
        }
    }
    Ok(())
}

/// Quantize a `rows × cols` `f32` matrix into contiguous `IQ4_XS` (`136 B / 256 w`) super-blocks.
pub fn iq4_xs_quantize_matrix(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, String> {
    let row_bytes = q4_packed_row_bytes(cols, WeightQuantKind::Iq4Xs)
        .ok_or_else(|| format!("invalid IQ4_XS cols={cols}"))?;
    let total = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "IQ4_XS matrix byte size overflow".to_owned())?;
    let mut out = vec![0u8; total];
    q4_quantize_rows_into(weights_f32, rows, cols, WeightQuantKind::Iq4Xs, &mut out)?;
    Ok(out)
}

/// Quantize a `rows × cols` `f32` matrix into contiguous `Q4_K` (`144 B / 256 w`) super-blocks.
pub fn q4_k_quantize_matrix(
    weights_f32: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, String> {
    let row_bytes = q4_packed_row_bytes(cols, WeightQuantKind::Q4K)
        .ok_or_else(|| format!("invalid Q4_K cols={cols}"))?;
    let total = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| "Q4_K matrix byte size overflow".to_owned())?;
    let mut out = vec![0u8; total];
    q4_quantize_rows_into(weights_f32, rows, cols, WeightQuantKind::Q4K, &mut out)?;
    Ok(out)
}

// ============================================================================
// Runtime CPU ISA Dispatcher (AVX-512 VBMI+VNNI -> SAEBYEOK AVX-VNNI -> AVX2 -> Scalar)
// ============================================================================

/// Runtime CPU ISA dispatcher for bit-exact `Q24.40` `IQ4_XS` and `Q4_K` dot products
/// (`AVX-512 VBMI+VNNI` -> `SAEBYEOK AVX-VNNI` -> `AVX2` -> `Scalar`).
#[derive(Debug)]
pub struct Q4SimdDispatcher {
    avx512_available: bool,
    avx2_vnni_available: bool,
    avx2_available: bool,
    force_scalar: AtomicBool,
    force_avx2_max: AtomicBool,
    force_pure_avx2: AtomicBool,
    avx512_calls: AtomicU64,
    avx2_vnni_calls: AtomicU64,
    avx2_calls: AtomicU64,
    scalar_calls: AtomicU64,
}

impl Default for Q4SimdDispatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl Q4SimdDispatcher {
    #[must_use]
    pub fn new() -> Self {
        let avx512_available = host_supports_avx512_vbmi_vnni();
        let avx2_vnni_available = host_supports_avx2_vnni();
        let avx2_available = host_supports_avx2();

        Self {
            avx512_available,
            avx2_vnni_available,
            avx2_available,
            force_scalar: AtomicBool::new(false),
            force_avx2_max: AtomicBool::new(false),
            force_pure_avx2: AtomicBool::new(false),
            avx512_calls: AtomicU64::new(0),
            avx2_vnni_calls: AtomicU64::new(0),
            avx2_calls: AtomicU64::new(0),
            scalar_calls: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub const fn avx512_available(&self) -> bool {
        self.avx512_available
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

    pub fn set_force_avx2_max(&self, force: bool) {
        self.force_avx2_max.store(force, Ordering::Release);
    }

    /// Force pure `AVX2` (`vpmaddubsw` + `vpmaddwd`) instead of `AVX-VNNI` (`{vex} vpdpbusd`),
    /// enabling direct apples-to-apples parity tests and Raptor Lake `AVX2` vs `AVX-VNNI` benchmarks.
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
    pub fn scalar_calls(&self) -> u64 {
        self.scalar_calls.load(Ordering::Acquire)
    }

    #[inline]
    fn record_avx2_vnni(&self) {
        self.avx2_vnni_calls.fetch_add(1, Ordering::Relaxed);
        self.avx2_calls.fetch_add(1, Ordering::Relaxed);
    }

    /// Dispatch one `IQ4_XS` super-block integer weighted dot product across
    /// `AVX-512` -> `AVX-VNNI` -> `AVX2` -> `Scalar`.
    #[must_use]
    pub fn iq4_xs_block_weighted_dot(
        &self,
        block: &[u8; IQ4_XS_SUPERBLOCK_BYTES],
        x_i8: &[i8; Q4_SUPERBLOCK_WEIGHTS],
    ) -> (i32, SimdLutBackend) {
        if !self.force_scalar.load(Ordering::Acquire) {
            let pure_avx2 = self.force_pure_avx2.load(Ordering::Acquire);
            if self.avx512_available && !self.force_avx2_max.load(Ordering::Acquire) && !pure_avx2 {
                if let Some(v) = try_iq4_xs_block_weighted_dot_avx512(block, x_i8) {
                    self.avx512_calls.fetch_add(1, Ordering::Relaxed);
                    return (v, SimdLutBackend::Avx512VbmiVnni);
                }
            }
            if self.avx2_vnni_available && !pure_avx2 {
                if let Some(v) = try_iq4_xs_block_weighted_dot_avx2_vnni(block, x_i8) {
                    self.record_avx2_vnni();
                    return (v, SimdLutBackend::Avx2);
                }
            }
            if self.avx2_available {
                if let Some(v) = try_iq4_xs_block_weighted_dot_avx2(block, x_i8) {
                    self.avx2_calls.fetch_add(1, Ordering::Relaxed);
                    return (v, SimdLutBackend::Avx2);
                }
            }
        }
        self.scalar_calls.fetch_add(1, Ordering::Relaxed);
        (
            iq4_xs_block_weighted_dot_scalar(block, x_i8),
            SimdLutBackend::ScalarFallback,
        )
    }

    /// Dispatch one `Q4_K` super-block integer weighted dot pair across
    /// `AVX-512` -> `AVX-VNNI` -> `AVX2` -> `Scalar`.
    #[must_use]
    pub fn q4_k_block_weighted_dots(
        &self,
        block: &[u8; Q4_K_SUPERBLOCK_BYTES],
        x_i8: &[i8; Q4_SUPERBLOCK_WEIGHTS],
    ) -> ((i32, i32), SimdLutBackend) {
        if !self.force_scalar.load(Ordering::Acquire) {
            let pure_avx2 = self.force_pure_avx2.load(Ordering::Acquire);
            if self.avx512_available && !self.force_avx2_max.load(Ordering::Acquire) && !pure_avx2 {
                if let Some(v) = try_q4_k_block_weighted_dots_avx512(block, x_i8) {
                    self.avx512_calls.fetch_add(1, Ordering::Relaxed);
                    return (v, SimdLutBackend::Avx512VbmiVnni);
                }
            }
            if self.avx2_vnni_available && !pure_avx2 {
                if let Some(v) = try_q4_k_block_weighted_dots_avx2_vnni(block, x_i8) {
                    self.record_avx2_vnni();
                    return (v, SimdLutBackend::Avx2);
                }
            }
            if self.avx2_available {
                if let Some(v) = try_q4_k_block_weighted_dots_avx2(block, x_i8) {
                    self.avx2_calls.fetch_add(1, Ordering::Relaxed);
                    return (v, SimdLutBackend::Avx2);
                }
            }
        }
        self.scalar_calls.fetch_add(1, Ordering::Relaxed);
        (
            q4_k_block_weighted_dots_scalar(block, x_i8),
            SimdLutBackend::ScalarFallback,
        )
    }

    #[inline]
    fn iq4_xs_row_dot_q24_40_no_stat(
        &self,
        force_scalar: bool,
        force_avx2_max: bool,
        force_pure_avx2: bool,
        row_blocks: &[u8],
        x_i8: &[i8],
        act_scale: f32,
        row_scale_f16: u16,
    ) -> (i64, SimdLutBackend, bool) {
        if !force_scalar {
            if self.avx512_available && !force_avx2_max && !force_pure_avx2 {
                if let Some(v) =
                    try_iq4_xs_row_dot_q24_40_avx512(row_blocks, x_i8, act_scale, row_scale_f16)
                {
                    return (v, SimdLutBackend::Avx512VbmiVnni, false);
                }
            }
            if self.avx2_vnni_available && !force_pure_avx2 {
                if let Some(v) = try_iq4_xs_row_dot_q24_40_avx2_vnni(
                    row_blocks,
                    x_i8,
                    act_scale,
                    row_scale_f16,
                ) {
                    return (v, SimdLutBackend::Avx2, true);
                }
            }
            if self.avx2_available {
                if let Some(v) =
                    try_iq4_xs_row_dot_q24_40_avx2(row_blocks, x_i8, act_scale, row_scale_f16)
                {
                    return (v, SimdLutBackend::Avx2, false);
                }
            }
        }
        (
            iq4_xs_row_dot_q24_40_scalar(row_blocks, x_i8, act_scale, row_scale_f16),
            SimdLutBackend::ScalarFallback,
            false,
        )
    }

    #[inline]
    fn q4_k_row_dot_q24_40_no_stat(
        &self,
        force_scalar: bool,
        force_avx2_max: bool,
        force_pure_avx2: bool,
        row_blocks: &[u8],
        x_i8: &[i8],
        act_scale: f32,
        row_scale_f16: u16,
    ) -> (i64, SimdLutBackend, bool) {
        if !force_scalar {
            if self.avx512_available && !force_avx2_max && !force_pure_avx2 {
                if let Some(v) =
                    try_q4_k_row_dot_q24_40_avx512(row_blocks, x_i8, act_scale, row_scale_f16)
                {
                    return (v, SimdLutBackend::Avx512VbmiVnni, false);
                }
            }
            if self.avx2_vnni_available && !force_pure_avx2 {
                if let Some(v) =
                    try_q4_k_row_dot_q24_40_avx2_vnni(row_blocks, x_i8, act_scale, row_scale_f16)
                {
                    return (v, SimdLutBackend::Avx2, true);
                }
            }
            if self.avx2_available {
                if let Some(v) =
                    try_q4_k_row_dot_q24_40_avx2(row_blocks, x_i8, act_scale, row_scale_f16)
                {
                    return (v, SimdLutBackend::Avx2, false);
                }
            }
        }
        (
            q4_k_row_dot_q24_40_scalar(row_blocks, x_i8, act_scale, row_scale_f16),
            SimdLutBackend::ScalarFallback,
            false,
        )
    }

    /// Bit-exact `Q24.40` (`i64`) `IQ4_XS` row dot product (`AVX-512` -> `AVX-VNNI` -> `AVX2` -> `Scalar`).
    #[must_use]
    pub fn iq4_xs_row_dot_q24_40(
        &self,
        row_blocks: &[u8],
        x_i8: &[i8],
        act_scale: f32,
        row_scale_f16: u16,
    ) -> (i64, SimdLutBackend) {
        let (v, b, used_vnni) = self.iq4_xs_row_dot_q24_40_no_stat(
            self.force_scalar.load(Ordering::Relaxed),
            self.force_avx2_max.load(Ordering::Relaxed),
            self.force_pure_avx2.load(Ordering::Relaxed),
            row_blocks,
            x_i8,
            act_scale,
            row_scale_f16,
        );
        self.record_call_ext(b, used_vnni);
        (v, b)
    }

    /// Bit-exact `Q24.40` (`i64`) `Q4_K` row dot product (`AVX-512` -> `AVX-VNNI` -> `AVX2` -> `Scalar`).
    #[must_use]
    pub fn q4_k_row_dot_q24_40(
        &self,
        row_blocks: &[u8],
        x_i8: &[i8],
        act_scale: f32,
        row_scale_f16: u16,
    ) -> (i64, SimdLutBackend) {
        let (v, b, used_vnni) = self.q4_k_row_dot_q24_40_no_stat(
            self.force_scalar.load(Ordering::Relaxed),
            self.force_avx2_max.load(Ordering::Relaxed),
            self.force_pure_avx2.load(Ordering::Relaxed),
            row_blocks,
            x_i8,
            act_scale,
            row_scale_f16,
        );
        self.record_call_ext(b, used_vnni);
        (v, b)
    }

    /// Unified bit-exact `Q24.40` (`i64`) row dot product for either `IQ4_XS` or `Q4_K`.
    #[must_use]
    pub fn q4_row_dot_q24_40(
        &self,
        quant: WeightQuantKind,
        row_blocks: &[u8],
        x_i8: &[i8],
        act_scale: f32,
        row_scale_f16: u16,
    ) -> (i64, SimdLutBackend) {
        match quant {
            WeightQuantKind::Iq4Xs => {
                self.iq4_xs_row_dot_q24_40(row_blocks, x_i8, act_scale, row_scale_f16)
            }
            WeightQuantKind::Q4K => {
                self.q4_k_row_dot_q24_40(row_blocks, x_i8, act_scale, row_scale_f16)
            }
            _ => (0, SimdLutBackend::ScalarFallback),
        }
    }

    #[inline]
    fn record_call_ext(&self, backend: SimdLutBackend, used_vnni: bool) {
        match backend {
            SimdLutBackend::Avx512VbmiVnni => {
                self.avx512_calls.fetch_add(1, Ordering::Relaxed);
            }
            SimdLutBackend::Avx2 => {
                if used_vnni {
                    self.record_avx2_vnni();
                } else {
                    self.avx2_calls.fetch_add(1, Ordering::Relaxed);
                }
            }
            SimdLutBackend::ScalarFallback => {
                self.scalar_calls.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Bit-exact `Q24.40` (`i64`) row dot product against pre-quantized [`Q8SuperBlock256`] blocks.
    #[must_use]
    pub fn q4_row_dot_q8_sb_q24_40(
        &self,
        quant: WeightQuantKind,
        row_blocks: &[u8],
        x_blocks: &[Q8SuperBlock256],
    ) -> (i64, SimdLutBackend) {
        let Some(sb) = q4_superblock_bytes(quant) else {
            return (0, SimdLutBackend::ScalarFallback);
        };
        if x_blocks.is_empty() || row_blocks.len() < x_blocks.len().saturating_mul(sb) {
            return (0, SimdLutBackend::ScalarFallback);
        }
        let force_scalar = self.force_scalar.load(Ordering::Relaxed);
        let force_avx2_max = self.force_avx2_max.load(Ordering::Relaxed);
        let force_pure_avx2 = self.force_pure_avx2.load(Ordering::Relaxed);
        if !force_scalar {
            if self.avx512_available && !force_avx2_max && !force_pure_avx2 {
                let res = match quant {
                    WeightQuantKind::Iq4Xs => {
                        try_iq4_xs_row_dot_q8_sb_q24_40_avx512(row_blocks, x_blocks)
                    }
                    WeightQuantKind::Q4K => {
                        try_q4_k_row_dot_q8_sb_q24_40_avx512(row_blocks, x_blocks)
                    }
                    _ => None,
                };
                if let Some(acc) = res {
                    self.record_call_ext(SimdLutBackend::Avx512VbmiVnni, false);
                    return (acc, SimdLutBackend::Avx512VbmiVnni);
                }
            }
            if self.avx2_vnni_available && !force_pure_avx2 {
                let res = match quant {
                    WeightQuantKind::Iq4Xs => {
                        try_iq4_xs_row_dot_q8_sb_q24_40_avx2_vnni(row_blocks, x_blocks)
                    }
                    WeightQuantKind::Q4K => {
                        try_q4_k_row_dot_q8_sb_q24_40_avx2_vnni(row_blocks, x_blocks)
                    }
                    _ => None,
                };
                if let Some(acc) = res {
                    self.record_call_ext(SimdLutBackend::Avx2, true);
                    return (acc, SimdLutBackend::Avx2);
                }
            }
            if self.avx2_available {
                let res = match quant {
                    WeightQuantKind::Iq4Xs => {
                        try_iq4_xs_row_dot_q8_sb_q24_40_avx2(row_blocks, x_blocks)
                    }
                    WeightQuantKind::Q4K => {
                        try_q4_k_row_dot_q8_sb_q24_40_avx2(row_blocks, x_blocks)
                    }
                    _ => None,
                };
                if let Some(acc) = res {
                    self.record_call_ext(SimdLutBackend::Avx2, false);
                    return (acc, SimdLutBackend::Avx2);
                }
            }
        }
        let acc = q4_row_dot_q8_sb_q24_40_scalar(quant, row_blocks, x_blocks);
        self.record_call_ext(SimdLutBackend::ScalarFallback, false);
        (acc, SimdLutBackend::ScalarFallback)
    }

    /// Zero-allocation bit-exact `Q24.40 -> f32` multi-token (`m_width in 1..=4`, `token_mask`)
    /// matrix-stripe evaluation `[row_start..row_end)` against pre-quantized [`Q8SuperBlock256`]
    /// activations (`AVX-512` -> `SAEBYEOK AVX-VNNI` -> `AVX2` -> `Scalar`).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_gemm_rows_q8_sb_multi_token_f32_into(
        &self,
        quant: WeightQuantKind,
        packed_matrix: &[u8],
        cols: usize,
        row_start: usize,
        row_end: usize,
        m_width: usize,
        token_mask: u8,
        x_blocks_per_token: &[&[Q8SuperBlock256]],
        out_per_token: &mut [&mut [f32]; 4],
    ) -> SimdLutBackend {
        let Some(row_bytes) = q4_packed_row_bytes(cols, quant) else {
            return SimdLutBackend::ScalarFallback;
        };
        let need_blocks = cols / Q4_SUPERBLOCK_WEIGHTS;
        let n_rows = row_end.saturating_sub(row_start);
        let m_cap = m_width.min(4);
        if n_rows == 0 || m_cap == 0 || (token_mask & ((1u8 << m_cap) - 1)) == 0 {
            return SimdLutBackend::Avx512VbmiVnni;
        }

        let force_scalar = self.force_scalar.load(Ordering::Relaxed);
        let force_avx2_max = self.force_avx2_max.load(Ordering::Relaxed);
        let force_pure_avx2 = self.force_pure_avx2.load(Ordering::Relaxed);
        if !force_scalar {
            if self.avx512_available && !force_avx2_max && !force_pure_avx2 {
                let ok = match quant {
                    WeightQuantKind::Iq4Xs => try_eval_iq4_xs_rows_q8_sb_multi_token_avx512(
                        packed_matrix,
                        cols,
                        row_start,
                        row_end,
                        m_cap,
                        token_mask,
                        x_blocks_per_token,
                        out_per_token,
                    ),
                    WeightQuantKind::Q4K => try_eval_q4_k_rows_q8_sb_multi_token_avx512(
                        packed_matrix,
                        cols,
                        row_start,
                        row_end,
                        m_cap,
                        token_mask,
                        x_blocks_per_token,
                        out_per_token,
                    ),
                    _ => false,
                };
                if ok {
                    self.record_call_ext(SimdLutBackend::Avx512VbmiVnni, false);
                    return SimdLutBackend::Avx512VbmiVnni;
                }
            }
            if self.avx2_vnni_available && !force_pure_avx2 {
                let ok = match quant {
                    WeightQuantKind::Iq4Xs => try_eval_iq4_xs_rows_q8_sb_multi_token_avx2_vnni(
                        packed_matrix,
                        cols,
                        row_start,
                        row_end,
                        m_cap,
                        token_mask,
                        x_blocks_per_token,
                        out_per_token,
                    ),
                    WeightQuantKind::Q4K => try_eval_q4_k_rows_q8_sb_multi_token_avx2_vnni(
                        packed_matrix,
                        cols,
                        row_start,
                        row_end,
                        m_cap,
                        token_mask,
                        x_blocks_per_token,
                        out_per_token,
                    ),
                    _ => false,
                };
                if ok {
                    self.record_call_ext(SimdLutBackend::Avx2, true);
                    return SimdLutBackend::Avx2;
                }
            }
            if self.avx2_available {
                let ok = match quant {
                    WeightQuantKind::Iq4Xs => try_eval_iq4_xs_rows_q8_sb_multi_token_avx2(
                        packed_matrix,
                        cols,
                        row_start,
                        row_end,
                        m_cap,
                        token_mask,
                        x_blocks_per_token,
                        out_per_token,
                    ),
                    WeightQuantKind::Q4K => try_eval_q4_k_rows_q8_sb_multi_token_avx2(
                        packed_matrix,
                        cols,
                        row_start,
                        row_end,
                        m_cap,
                        token_mask,
                        x_blocks_per_token,
                        out_per_token,
                    ),
                    _ => false,
                };
                if ok {
                    self.record_call_ext(SimdLutBackend::Avx2, false);
                    return SimdLutBackend::Avx2;
                }
            }
        }

        for i in 0..n_rows {
            let r = row_start + i;
            let row_slice = r
                .checked_mul(row_bytes)
                .and_then(|off| off.checked_add(row_bytes).map(|end| (off, end)))
                .filter(|&(_, end)| end <= packed_matrix.len())
                .map(|(off, end)| &packed_matrix[off..end]);
            for m in 0..m_cap {
                if (token_mask & (1u8 << m)) == 0 {
                    continue;
                }
                if i >= out_per_token[m].len() {
                    continue;
                }
                if let (Some(rs), Some(xb)) = (
                    row_slice,
                    x_blocks_per_token
                        .get(m)
                        .filter(|s| s.len() >= need_blocks)
                        .map(|s| &s[..need_blocks]),
                ) {
                    let q = q4_row_dot_q8_sb_q24_40_scalar(quant, rs, xb);
                    out_per_token[m][i] = q24_40_to_f32(q);
                } else {
                    out_per_token[m][i] = 0.0;
                }
            }
        }
        self.record_call_ext(SimdLutBackend::ScalarFallback, false);
        SimdLutBackend::ScalarFallback
    }

    /// Zero-allocation bit-exact `Q24.40` (`i64`) matrix-vector range evaluation `[row_start..row_end)`
    /// (`1` atomic stat update per matrix range, `0` per-row atomics).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_gemv_rows_q24_40_into(
        &self,
        quant: WeightQuantKind,
        packed_matrix: &[u8],
        row_scales_f16_le: Option<&[u8]>,
        cols: usize,
        row_start: usize,
        row_end: usize,
        x_i8: &[i8],
        act_scale: f32,
        out_q24_40: &mut [i64],
    ) -> SimdLutBackend {
        let Some(row_bytes) = q4_packed_row_bytes(cols, quant) else {
            return SimdLutBackend::ScalarFallback;
        };
        let n_rows = row_end.saturating_sub(row_start).min(out_q24_40.len());
        if n_rows == 0 || x_i8.len() < cols {
            return SimdLutBackend::ScalarFallback;
        }
        let x_slice = &x_i8[..cols];
        let force_scalar = self.force_scalar.load(Ordering::Relaxed);
        let force_avx2_max = self.force_avx2_max.load(Ordering::Relaxed);
        let force_pure_avx2 = self.force_pure_avx2.load(Ordering::Relaxed);
        let mut weakest = SimdLutBackend::Avx512VbmiVnni;
        let mut any_vnni = false;
        for i in 0..n_rows {
            let r = row_start + i;
            let Some(r_off) = r.checked_mul(row_bytes) else {
                out_q24_40[i] = 0;
                weakest = SimdLutBackend::ScalarFallback;
                continue;
            };
            let Some(r_end) = r_off.checked_add(row_bytes) else {
                out_q24_40[i] = 0;
                weakest = SimdLutBackend::ScalarFallback;
                continue;
            };
            if r_end > packed_matrix.len() {
                out_q24_40[i] = 0;
                weakest = SimdLutBackend::ScalarFallback;
                continue;
            }
            let rs_f16 = match row_scales_f16_le {
                Some(rs) if (r + 1) * 2 <= rs.len() => {
                    u16::from_le_bytes([rs[r * 2], rs[r * 2 + 1]])
                }
                _ => F16_ONE_BITS,
            };
            let (q, b, used_vnni) = match quant {
                WeightQuantKind::Iq4Xs => self.iq4_xs_row_dot_q24_40_no_stat(
                    force_scalar,
                    force_avx2_max,
                    force_pure_avx2,
                    &packed_matrix[r_off..r_end],
                    x_slice,
                    act_scale,
                    rs_f16,
                ),
                WeightQuantKind::Q4K => self.q4_k_row_dot_q24_40_no_stat(
                    force_scalar,
                    force_avx2_max,
                    force_pure_avx2,
                    &packed_matrix[r_off..r_end],
                    x_slice,
                    act_scale,
                    rs_f16,
                ),
                _ => (0, SimdLutBackend::ScalarFallback, false),
            };
            out_q24_40[i] = q;
            any_vnni |= used_vnni;
            weakest = weakest_backend(weakest, b);
        }
        self.record_call_ext(weakest, any_vnni);
        weakest
    }

    /// Zero-allocation bit-exact `Q24.40 -> f32` matrix-vector range evaluation `[row_start..row_end)`
    /// (`1` atomic stat update per matrix range, `0` per-row atomics).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_gemv_rows_f32_into(
        &self,
        quant: WeightQuantKind,
        packed_matrix: &[u8],
        row_scales_f16_le: Option<&[u8]>,
        cols: usize,
        row_start: usize,
        row_end: usize,
        x_i8: &[i8],
        act_scale: f32,
        out_f32: &mut [f32],
    ) -> SimdLutBackend {
        let Some(row_bytes) = q4_packed_row_bytes(cols, quant) else {
            return SimdLutBackend::ScalarFallback;
        };
        let n_rows = row_end.saturating_sub(row_start).min(out_f32.len());
        if n_rows == 0 || x_i8.len() < cols {
            return SimdLutBackend::ScalarFallback;
        }
        let x_slice = &x_i8[..cols];
        let force_scalar = self.force_scalar.load(Ordering::Relaxed);
        let force_avx2_max = self.force_avx2_max.load(Ordering::Relaxed);
        let force_pure_avx2 = self.force_pure_avx2.load(Ordering::Relaxed);
        let mut weakest = SimdLutBackend::Avx512VbmiVnni;
        let mut any_vnni = false;
        for i in 0..n_rows {
            let r = row_start + i;
            let Some(r_off) = r.checked_mul(row_bytes) else {
                out_f32[i] = 0.0;
                weakest = SimdLutBackend::ScalarFallback;
                continue;
            };
            let Some(r_end) = r_off.checked_add(row_bytes) else {
                out_f32[i] = 0.0;
                weakest = SimdLutBackend::ScalarFallback;
                continue;
            };
            if r_end > packed_matrix.len() {
                out_f32[i] = 0.0;
                weakest = SimdLutBackend::ScalarFallback;
                continue;
            }
            let rs_f16 = match row_scales_f16_le {
                Some(rs) if (r + 1) * 2 <= rs.len() => {
                    u16::from_le_bytes([rs[r * 2], rs[r * 2 + 1]])
                }
                _ => F16_ONE_BITS,
            };
            let (q, b, used_vnni) = match quant {
                WeightQuantKind::Iq4Xs => self.iq4_xs_row_dot_q24_40_no_stat(
                    force_scalar,
                    force_avx2_max,
                    force_pure_avx2,
                    &packed_matrix[r_off..r_end],
                    x_slice,
                    act_scale,
                    rs_f16,
                ),
                WeightQuantKind::Q4K => self.q4_k_row_dot_q24_40_no_stat(
                    force_scalar,
                    force_avx2_max,
                    force_pure_avx2,
                    &packed_matrix[r_off..r_end],
                    x_slice,
                    act_scale,
                    rs_f16,
                ),
                _ => (0, SimdLutBackend::ScalarFallback, false),
            };
            out_f32[i] = q24_40_to_f32(q);
            any_vnni |= used_vnni;
            weakest = weakest_backend(weakest, b);
        }
        self.record_call_ext(weakest, any_vnni);
        weakest
    }

    /// Zero-allocation bit-exact `Q24.40 -> f32` matrix-vector range evaluation `[row_start..row_end)`
    /// against pre-quantized per-256 [`Q8SuperBlock256`] activations.
    #[allow(clippy::too_many_arguments)]
    pub fn q4_gemv_rows_q8_sb_f32_into(
        &self,
        quant: WeightQuantKind,
        packed_matrix: &[u8],
        cols: usize,
        row_start: usize,
        row_end: usize,
        x_blocks: &[Q8SuperBlock256],
        out_f32: &mut [f32],
    ) -> SimdLutBackend {
        let n_rows = row_end.saturating_sub(row_start).min(out_f32.len());
        if n_rows == 0 {
            return SimdLutBackend::ScalarFallback;
        }
        let x_arr = [x_blocks];
        let mut empty1: [f32; 0] = [];
        let mut empty2: [f32; 0] = [];
        let mut empty3: [f32; 0] = [];
        let mut outs: [&mut [f32]; 4] = [
            &mut out_f32[..n_rows],
            &mut empty1,
            &mut empty2,
            &mut empty3,
        ];
        self.q4_gemm_rows_q8_sb_multi_token_f32_into(
            quant,
            packed_matrix,
            cols,
            row_start,
            row_start + n_rows,
            1,
            1,
            &x_arr,
            &mut outs,
        )
    }
}

#[inline]
fn q4_row_dot_q8_sb_q24_40_scalar(
    quant: WeightQuantKind,
    row_blocks: &[u8],
    x_blocks: &[Q8SuperBlock256],
) -> i64 {
    let mut acc = 0i64;
    for (b, xb) in x_blocks.iter().enumerate() {
        match quant {
            WeightQuantKind::Iq4Xs => {
                let blk: &[u8; IQ4_XS_SUPERBLOCK_BYTES] = row_blocks
                    [b * IQ4_XS_SUPERBLOCK_BYTES..(b + 1) * IQ4_XS_SUPERBLOCK_BYTES]
                    .try_into()
                    .unwrap();
                let w_dot = iq4_xs_block_weighted_dot_scalar(blk, &xb.qs);
                let d_w = u16::from_le_bytes([blk[0], blk[1]]);
                acc = acc.saturating_add(q24_40_term_from_f16_pair(
                    i64::from(w_dot),
                    d_w,
                    xb.d_f16_bits,
                ));
            }
            WeightQuantKind::Q4K => {
                let blk: &[u8; Q4_K_SUPERBLOCK_BYTES] = row_blocks
                    [b * Q4_K_SUPERBLOCK_BYTES..(b + 1) * Q4_K_SUPERBLOCK_BYTES]
                    .try_into()
                    .unwrap();
                let (pos_dot, min_dot) = q4_k_block_weighted_dots_scalar(blk, &xb.qs);
                let d_w = u16::from_le_bytes([blk[0], blk[1]]);
                let dmin_w = u16::from_le_bytes([blk[2], blk[3]]);
                let pos_t = q24_40_term_from_f16_pair(i64::from(pos_dot), d_w, xb.d_f16_bits);
                let min_t = q24_40_term_from_f16_pair(i64::from(min_dot), dmin_w, xb.d_f16_bits);
                acc = acc.saturating_add(pos_t.saturating_sub(min_t));
            }
            _ => return 0,
        }
    }
    acc
}

#[inline]
const fn weakest_backend(a: SimdLutBackend, b: SimdLutBackend) -> SimdLutBackend {
    match (a, b) {
        (SimdLutBackend::ScalarFallback, _) | (_, SimdLutBackend::ScalarFallback) => {
            SimdLutBackend::ScalarFallback
        }
        (SimdLutBackend::Avx2, _) | (_, SimdLutBackend::Avx2) => SimdLutBackend::Avx2,
        (SimdLutBackend::Avx512VbmiVnni, SimdLutBackend::Avx512VbmiVnni) => {
            SimdLutBackend::Avx512VbmiVnni
        }
    }
}

// ============================================================================
// Canonical ColdExpertQ4FfnHeader ("Q4FF") Packing & Zero-Alloc Evaluators
// ============================================================================

/// Pack a single MoE SwiGLU expert `(gate_w[I×H], up_w[I×H], down_w[H×I])` into canonical
/// `64 B`-aligned `ColdExpertQ4FfnHeader` (`"Q4FF"`) format (`IQ4_XS` = `1,677,376 B` / `40` slots
/// per `64 MiB` chunk; `Q4_K` = `1,775,680 B` / `37` slots per `64 MiB` chunk for `2048×512`).
pub fn pack_cold_expert_q4_ffn(
    hidden_dim: u32,
    intermediate_dim: u32,
    quant: WeightQuantKind,
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
) -> Result<(Vec<u8>, u32), String> {
    let hdr = ColdExpertQ4FfnHeader::canonical_layout(hidden_dim, intermediate_dim, quant)
        .map_err(|e| format!("ColdExpertQ4FfnHeader layout error: {e}"))?;
    let h = hidden_dim as usize;
    let i_dim = intermediate_dim as usize;
    let total_bytes = hdr.total_payload_bytes as usize;
    let mut buf = vec![0u8; total_bytes];

    buf[..COLD_EXPERT_Q4_FFN_HEADER_SIZE].copy_from_slice(&hdr.to_le_bytes());

    let sb = q4_superblock_bytes(quant).ok_or_else(|| format!("unsupported Q4 quant {quant:?}"))?;
    let gu_blocks_len = i_dim * (h / Q4_SUPERBLOCK_WEIGHTS) * sb;
    let dn_blocks_len = h * (i_dim / Q4_SUPERBLOCK_WEIGHTS) * sb;

    let g_off = hdr.gate_blocks_offset as usize;
    let u_off = hdr.up_blocks_offset as usize;
    let d_off = hdr.down_blocks_offset as usize;

    q4_quantize_rows_into(gate_w, i_dim, h, quant, &mut buf[g_off..g_off + gu_blocks_len])?;
    q4_quantize_rows_into(up_w, i_dim, h, quant, &mut buf[u_off..u_off + gu_blocks_len])?;
    q4_quantize_rows_into(down_w, h, i_dim, quant, &mut buf[d_off..d_off + dn_blocks_len])?;

    let one_le = F16_ONE_BITS.to_le_bytes();
    let gs_off = hdr.gate_row_scales_f16_offset as usize;
    let us_off = hdr.up_row_scales_f16_offset as usize;
    let ds_off = hdr.down_row_scales_f16_offset as usize;
    for r in 0..i_dim {
        buf[gs_off + r * 2..gs_off + r * 2 + 2].copy_from_slice(&one_le);
        buf[us_off + r * 2..us_off + r * 2 + 2].copy_from_slice(&one_le);
    }
    for r in 0..h {
        buf[ds_off + r * 2..ds_off + r * 2 + 2].copy_from_slice(&one_le);
    }

    validate_cold_expert_q4_ffn_slice(&buf, hidden_dim, intermediate_dim)
        .map_err(|e| format!("Q4FF self-validation failed: {e}"))?;
    let crc = crc32c(&buf);
    Ok((buf, crc))
}

/// Pack pre-quantized `IQ4_XS` or `Q4_K` matrix byte buffers directly into canonical `Q4FF` format
/// without re-quantization (zero quality loss for GGUF -> native transcode).
pub fn pack_cold_expert_q4_ffn_prequantized(
    hidden_dim: u32,
    intermediate_dim: u32,
    quant: WeightQuantKind,
    gate_blocks: &[u8],
    up_blocks: &[u8],
    down_blocks: &[u8],
) -> Result<(Vec<u8>, u32), String> {
    let hdr = ColdExpertQ4FfnHeader::canonical_layout(hidden_dim, intermediate_dim, quant)
        .map_err(|e| format!("ColdExpertQ4FfnHeader layout error: {e}"))?;
    let h = hidden_dim as usize;
    let i_dim = intermediate_dim as usize;
    let sb = q4_superblock_bytes(quant).ok_or_else(|| format!("unsupported Q4 quant {quant:?}"))?;
    let gu_blocks_len = i_dim * (h / Q4_SUPERBLOCK_WEIGHTS) * sb;
    let dn_blocks_len = h * (i_dim / Q4_SUPERBLOCK_WEIGHTS) * sb;
    if gate_blocks.len() != gu_blocks_len
        || up_blocks.len() != gu_blocks_len
        || down_blocks.len() != dn_blocks_len
    {
        return Err(format!(
            "prequantized Q4FF block length mismatch (gate={}, up={}, down={}, expected gu={gu_blocks_len}, dn={dn_blocks_len})",
            gate_blocks.len(),
            up_blocks.len(),
            down_blocks.len()
        ));
    }

    let mut buf = vec![0u8; hdr.total_payload_bytes as usize];
    buf[..COLD_EXPERT_Q4_FFN_HEADER_SIZE].copy_from_slice(&hdr.to_le_bytes());

    let g_off = hdr.gate_blocks_offset as usize;
    let u_off = hdr.up_blocks_offset as usize;
    let d_off = hdr.down_blocks_offset as usize;
    buf[g_off..g_off + gu_blocks_len].copy_from_slice(gate_blocks);
    buf[u_off..u_off + gu_blocks_len].copy_from_slice(up_blocks);
    buf[d_off..d_off + dn_blocks_len].copy_from_slice(down_blocks);

    let one_le = F16_ONE_BITS.to_le_bytes();
    let gs_off = hdr.gate_row_scales_f16_offset as usize;
    let us_off = hdr.up_row_scales_f16_offset as usize;
    let ds_off = hdr.down_row_scales_f16_offset as usize;
    for r in 0..i_dim {
        buf[gs_off + r * 2..gs_off + r * 2 + 2].copy_from_slice(&one_le);
        buf[us_off + r * 2..us_off + r * 2 + 2].copy_from_slice(&one_le);
    }
    for r in 0..h {
        buf[ds_off + r * 2..ds_off + r * 2 + 2].copy_from_slice(&one_le);
    }

    validate_cold_expert_q4_ffn_slice(&buf, hidden_dim, intermediate_dim)
        .map_err(|e| format!("prequantized Q4FF self-validation failed: {e}"))?;
    let crc = crc32c(&buf);
    Ok((buf, crc))
}

/// Fast zero-allocation check whether `cold_slice` carries a `Q4FF` (`IQ4_XS`/`Q4_K`) header.
#[inline]
#[must_use]
pub fn is_cold_expert_q4_ffn_slice(cold_slice: &[u8]) -> bool {
    cold_slice.len() >= COLD_EXPERT_Q4_FFN_HEADER_SIZE
        && cold_slice[0..4] == COLD_EXPERT_Q4_FFN_MAGIC
}

/// Decode and validate a `ColdExpertQ4FfnHeader` from `cold_slice` (`0 B` heap allocation).
pub fn decode_cold_expert_q4_header(cold_slice: &[u8]) -> Result<ColdExpertQ4FfnHeader, String> {
    if cold_slice.len() < COLD_EXPERT_Q4_FFN_HEADER_SIZE {
        return Err("Q4FF cold expert slice shorter than 64B header".to_owned());
    }
    let hdr_bytes: [u8; COLD_EXPERT_Q4_FFN_HEADER_SIZE] = cold_slice
        [..COLD_EXPERT_Q4_FFN_HEADER_SIZE]
        .try_into()
        .unwrap();
    let hdr = ColdExpertQ4FfnHeader::from_le_bytes(&hdr_bytes);
    validate_cold_expert_q4_ffn_slice(cold_slice, hdr.hidden_dim, hdr.intermediate_dim)
        .map_err(|e| format!("invalid Q4FF cold expert slice: {e}"))?;
    Ok(hdr)
}

/// Zero-allocation single-token `Q4FF` (`IQ4_XS` / `Q4_K`) SwiGLU FFN evaluation using bit-exact
/// `Q24.40` (`i64`) integer dot products.
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_expert_q4_ffn_slice(
    cold_slice: &[u8],
    dispatcher: &Q4SimdDispatcher,
    act_i8: &[i8],
    act_scale: f32,
    scratch_gate: &mut [f32],
    scratch_up: &mut [f32],
    scratch_act_i8: &mut [i8],
    out_f32: &mut [f32],
) -> Result<SimdLutBackend, String> {
    let hdr = decode_cold_expert_q4_header(cold_slice)?;
    let quant = hdr
        .weight_quant_kind()
        .ok_or_else(|| format!("unsupported Q4FF quant_kind {}", hdr.quant_kind))?;
    let h = hdr.hidden_dim as usize;
    let i_dim = hdr.intermediate_dim as usize;
    if act_i8.len() < h
        || scratch_gate.len() < i_dim
        || scratch_up.len() < i_dim
        || scratch_act_i8.len() < i_dim
        || out_f32.len() < h
    {
        return Err("Q4FF evaluation scratch buffer too small".to_owned());
    }

    let bg = eval_cold_q4_rows_range(
        cold_slice,
        quant,
        hdr.gate_blocks_offset,
        hdr.gate_row_scales_f16_offset,
        h,
        0,
        i_dim,
        dispatcher,
        act_i8,
        act_scale,
        &mut scratch_gate[..i_dim],
    );
    let bu = eval_cold_q4_rows_range(
        cold_slice,
        quant,
        hdr.up_blocks_offset,
        hdr.up_row_scales_f16_offset,
        h,
        0,
        i_dim,
        dispatcher,
        act_i8,
        act_scale,
        &mut scratch_up[..i_dim],
    );
    for r in 0..i_dim {
        scratch_gate[r] = vq165_swiglu_elem_f32(scratch_gate[r], scratch_up[r]);
    }
    let mid_scale =
        quantize_row_symmetric_i8(&scratch_gate[..i_dim], &mut scratch_act_i8[..i_dim]);
    let bd = eval_cold_q4_rows_range(
        cold_slice,
        quant,
        hdr.down_blocks_offset,
        hdr.down_row_scales_f16_offset,
        i_dim,
        0,
        h,
        dispatcher,
        &scratch_act_i8[..i_dim],
        mid_scale,
        &mut out_f32[..h],
    );
    Ok(weakest_backend(weakest_backend(bg, bu), bd))
}

/// Zero-allocation multi-token (`m_width in 1..=4`) union-batch `Q4FF` SwiGLU FFN evaluation.
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_expert_q4_ffn_slice_multi_token(
    cold_slice: &[u8],
    dispatcher: &Q4SimdDispatcher,
    m_width: usize,
    token_mask: u8,
    act_i8_per_token: &[&[i8]],
    act_scale_per_token: &[f32],
    scratch_gate: &mut [Vec<f32>; 4],
    scratch_up: &mut [Vec<f32>; 4],
    scratch_act_i8: &mut [Vec<i8>; 4],
    out_f32: &mut [Vec<f32>; 4],
) -> Result<SimdLutBackend, String> {
    let hdr = decode_cold_expert_q4_header(cold_slice)?;
    let quant = hdr
        .weight_quant_kind()
        .ok_or_else(|| format!("unsupported Q4FF quant_kind {}", hdr.quant_kind))?;
    let h = hdr.hidden_dim as usize;
    let i_dim = hdr.intermediate_dim as usize;
    let m_cap = m_width.min(4);
    let mut weakest = SimdLutBackend::Avx512VbmiVnni;

    for m in 0..m_cap {
        if (token_mask & (1u8 << m)) == 0 {
            continue;
        }
        let bg = eval_cold_q4_rows_range(
            cold_slice,
            quant,
            hdr.gate_blocks_offset,
            hdr.gate_row_scales_f16_offset,
            h,
            0,
            i_dim,
            dispatcher,
            act_i8_per_token[m],
            act_scale_per_token[m],
            &mut scratch_gate[m][..i_dim],
        );
        let bu = eval_cold_q4_rows_range(
            cold_slice,
            quant,
            hdr.up_blocks_offset,
            hdr.up_row_scales_f16_offset,
            h,
            0,
            i_dim,
            dispatcher,
            act_i8_per_token[m],
            act_scale_per_token[m],
            &mut scratch_up[m][..i_dim],
        );
        for r in 0..i_dim {
            scratch_gate[m][r] = vq165_swiglu_elem_f32(scratch_gate[m][r], scratch_up[m][r]);
        }
        let mid_scale =
            quantize_row_symmetric_i8(&scratch_gate[m][..i_dim], &mut scratch_act_i8[m][..i_dim]);
        let bd = eval_cold_q4_rows_range(
            cold_slice,
            quant,
            hdr.down_blocks_offset,
            hdr.down_row_scales_f16_offset,
            i_dim,
            0,
            h,
            dispatcher,
            &scratch_act_i8[m][..i_dim],
            mid_scale,
            &mut out_f32[m][..h],
        );
        weakest = weakest_backend(weakest, weakest_backend(weakest_backend(bg, bu), bd));
    }
    Ok(weakest)
}

/// Zero-allocation row-range evaluator `[row_start..row_end)` on one `Q4FF` matrix (`gate`/`up`/`down`).
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_q4_rows_range(
    cold_slice: &[u8],
    quant: WeightQuantKind,
    blocks_offset: u32,
    scales_offset: u32,
    cols: usize,
    row_start: usize,
    row_end: usize,
    dispatcher: &Q4SimdDispatcher,
    act_i8: &[i8],
    act_scale: f32,
    out_f32: &mut [f32],
) -> SimdLutBackend {
    let b_off = blocks_offset as usize;
    let s_off = scales_offset as usize;
    if b_off >= cold_slice.len() || s_off > cold_slice.len() {
        return SimdLutBackend::ScalarFallback;
    }
    dispatcher.q4_gemv_rows_f32_into(
        quant,
        &cold_slice[b_off..],
        Some(&cold_slice[s_off..]),
        cols,
        row_start,
        row_end,
        act_i8,
        act_scale,
        out_f32,
    )
}

/// Zero-allocation multi-token (`m_width in 1..=4`) row-range evaluator on one `Q4FF` matrix.
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_q4_rows_range_multi_token(
    cold_slice: &[u8],
    quant: WeightQuantKind,
    blocks_offset: u32,
    scales_offset: u32,
    cols: usize,
    row_start: usize,
    row_end: usize,
    dispatcher: &Q4SimdDispatcher,
    m_width: usize,
    token_mask: u8,
    act_i8_per_token: &[&[i8]],
    act_scale_per_token: &[f32],
    out_per_token: &mut [Vec<f32>; 4],
) -> SimdLutBackend {
    let row_len = row_end.saturating_sub(row_start);
    let m_cap = m_width.min(4);
    let mut weakest = SimdLutBackend::Avx512VbmiVnni;
    for m in 0..m_cap {
        if (token_mask & (1u8 << m)) == 0 {
            continue;
        }
        let b = eval_cold_q4_rows_range(
            cold_slice,
            quant,
            blocks_offset,
            scales_offset,
            cols,
            row_start,
            row_end,
            dispatcher,
            act_i8_per_token[m],
            act_scale_per_token[m],
            &mut out_per_token[m][..row_len],
        );
        weakest = weakest_backend(weakest, b);
    }
    weakest
}

/// Zero-allocation row-range evaluator `[row_start..row_end)` on one `Q4FF` matrix using per-256
/// [`Q8SuperBlock256`] activations (`0 LSB` / `0 ULP` identical to GPU `Q4_2D` PTX kernels).
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_q4_rows_range_q8_sb(
    cold_slice: &[u8],
    quant: WeightQuantKind,
    blocks_offset: u32,
    cols: usize,
    row_start: usize,
    row_end: usize,
    dispatcher: &Q4SimdDispatcher,
    x_blocks: &[Q8SuperBlock256],
    out_f32: &mut [f32],
) -> SimdLutBackend {
    let b_off = blocks_offset as usize;
    if b_off >= cold_slice.len() {
        return SimdLutBackend::ScalarFallback;
    }
    dispatcher.q4_gemv_rows_q8_sb_f32_into(
        quant,
        &cold_slice[b_off..],
        cols,
        row_start,
        row_end,
        x_blocks,
        out_f32,
    )
}

/// Zero-allocation multi-token (`m_width in 1..=4`) row-range evaluator on one `Q4FF` matrix
/// using per-256 [`Q8SuperBlock256`] activations (`0 LSB` GPU parity, 1x weight read across all
/// active tokens, zero per-block atomics).
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_q4_rows_range_q8_sb_multi_token(
    cold_slice: &[u8],
    quant: WeightQuantKind,
    blocks_offset: u32,
    cols: usize,
    row_start: usize,
    row_end: usize,
    dispatcher: &Q4SimdDispatcher,
    m_width: usize,
    token_mask: u8,
    x_blocks_per_token: &[&[Q8SuperBlock256]],
    out_per_token: &mut [Vec<f32>; 4],
) -> SimdLutBackend {
    let b_off = blocks_offset as usize;
    if b_off >= cold_slice.len() {
        return SimdLutBackend::ScalarFallback;
    }
    let [o0, o1, o2, o3] = out_per_token;
    let mut out_slices: [&mut [f32]; 4] = [
        o0.as_mut_slice(),
        o1.as_mut_slice(),
        o2.as_mut_slice(),
        o3.as_mut_slice(),
    ];
    dispatcher.q4_gemm_rows_q8_sb_multi_token_f32_into(
        quant,
        &cold_slice[b_off..],
        cols,
        row_start,
        row_end,
        m_width,
        token_mask,
        x_blocks_per_token,
        &mut out_slices,
    )
}

/// Zero-allocation multi-token (`m_width in 1..=4`) union-batch `Q4FF` SwiGLU FFN evaluation
/// using per-256 [`Q8SuperBlock256`] activations (`0 LSB` / `0 ULP` identical to GPU `Q4_2D` PTX,
/// reading `gate`, `up`, and `down` matrices ONCE across all active tokens).
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_expert_q4_ffn_slice_q8_sb_multi_token(
    cold_slice: &[u8],
    dispatcher: &Q4SimdDispatcher,
    m_width: usize,
    token_mask: u8,
    x_blocks_per_token: &[&[Q8SuperBlock256]],
    scratch_gate: &mut [Vec<f32>; 4],
    scratch_up: &mut [Vec<f32>; 4],
    scratch_mid_q8: &mut [Vec<Q8SuperBlock256>; 4],
    out_f32: &mut [Vec<f32>; 4],
) -> Result<SimdLutBackend, String> {
    let hdr = decode_cold_expert_q4_header(cold_slice)?;
    let quant = hdr
        .weight_quant_kind()
        .ok_or_else(|| format!("unsupported Q4FF quant_kind {}", hdr.quant_kind))?;
    let h = hdr.hidden_dim as usize;
    let i_dim = hdr.intermediate_dim as usize;
    let i_blocks = i_dim / Q4_SUPERBLOCK_WEIGHTS;
    let m_cap = m_width.min(4);
    if m_cap == 0 || (token_mask & ((1u8 << m_cap) - 1)) == 0 {
        return Ok(SimdLutBackend::Avx512VbmiVnni);
    }

    let bg = eval_cold_q4_rows_range_q8_sb_multi_token(
        cold_slice,
        quant,
        hdr.gate_blocks_offset,
        h,
        0,
        i_dim,
        dispatcher,
        m_cap,
        token_mask,
        x_blocks_per_token,
        scratch_gate,
    );
    let bu = eval_cold_q4_rows_range_q8_sb_multi_token(
        cold_slice,
        quant,
        hdr.up_blocks_offset,
        h,
        0,
        i_dim,
        dispatcher,
        m_cap,
        token_mask,
        x_blocks_per_token,
        scratch_up,
    );
    for m in 0..m_cap {
        if (token_mask & (1u8 << m)) == 0 {
            continue;
        }
        for r in 0..i_dim {
            scratch_gate[m][r] = vq165_swiglu_elem_f32(scratch_gate[m][r], scratch_up[m][r]);
        }
        quantize_f32_slice_to_q8_sb_into(
            &scratch_gate[m][..i_dim],
            &mut scratch_mid_q8[m][..i_blocks],
        )?;
    }
    let mid_slices: [&[Q8SuperBlock256]; 4] = [
        scratch_mid_q8[0].as_slice(),
        scratch_mid_q8[1].as_slice(),
        scratch_mid_q8[2].as_slice(),
        scratch_mid_q8[3].as_slice(),
    ];
    let bd = eval_cold_q4_rows_range_q8_sb_multi_token(
        cold_slice,
        quant,
        hdr.down_blocks_offset,
        i_dim,
        0,
        h,
        dispatcher,
        m_cap,
        token_mask,
        &mid_slices[..m_cap],
        out_f32,
    );
    Ok(weakest_backend(weakest_backend(bg, bu), bd))
}

#[cfg(test)]
mod tests {
    use super::*;
    use saebyeok_contract::{
        IQ4_XS_CANONICAL_2048_512_EXPERT_BYTES, IQ4_XS_SLOTS_PER_64MIB_CHUNK,
        Q4_EXPERT_CACHE_CHUNK_BYTES, Q4_K_CANONICAL_2048_512_EXPERT_BYTES,
        Q4_K_SLOTS_PER_64MIB_CHUNK,
    };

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
        fn next_f32_unit(&mut self) -> f32 {
            let u = (self.next_u64() & 0xFFFF) as f32 / 32768.0;
            u - 1.0
        }
    }

    #[test]
    fn test_q4_block_geometry_and_64mib_chunk_slot_density() {
        assert_eq!(IQ4_XS_SUPERBLOCK_BYTES, 136);
        assert_eq!(Q4_K_SUPERBLOCK_BYTES, 144);
        assert_eq!(Q4_SUPERBLOCK_WEIGHTS, 256);

        let hdr_iq4 = ColdExpertQ4FfnHeader::canonical_layout(2048, 512, WeightQuantKind::Iq4Xs)
            .expect("IQ4_XS 2048x512 layout");
        assert_eq!(
            hdr_iq4.total_payload_bytes as usize,
            IQ4_XS_CANONICAL_2048_512_EXPERT_BYTES
        );
        assert_eq!(
            Q4_EXPERT_CACHE_CHUNK_BYTES / (hdr_iq4.total_payload_bytes as usize),
            IQ4_XS_SLOTS_PER_64MIB_CHUNK
        );
        assert_eq!(IQ4_XS_SLOTS_PER_64MIB_CHUNK, 40);

        let hdr_q4k = ColdExpertQ4FfnHeader::canonical_layout(2048, 512, WeightQuantKind::Q4K)
            .expect("Q4_K 2048x512 layout");
        assert_eq!(
            hdr_q4k.total_payload_bytes as usize,
            Q4_K_CANONICAL_2048_512_EXPERT_BYTES
        );
        assert_eq!(
            Q4_EXPERT_CACHE_CHUNK_BYTES / (hdr_q4k.total_payload_bytes as usize),
            Q4_K_SLOTS_PER_64MIB_CHUNK
        );
        assert_eq!(Q4_K_SLOTS_PER_64MIB_CHUNK, 37);
    }

    #[test]
    fn test_iq4_xs_and_q4_k_quantize_dequantize_roundtrip_fidelity() {
        let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
        let mut src = [0.0f32; 256];
        for (i, slot) in src.iter_mut().enumerate() {
            let sub_amp = 0.05 * ((i / 32) as f32 + 1.0);
            *slot = rng.next_f32_unit() * sub_amp;
        }

        let mut iq4_blk = [0u8; IQ4_XS_SUPERBLOCK_BYTES];
        let mut iq4_deq = [0.0f32; 256];
        iq4_xs_quantize_block_256(&src, &mut iq4_blk);
        iq4_xs_dequantize_block_256(&iq4_blk, &mut iq4_deq);

        let mut q4k_blk = [0u8; Q4_K_SUPERBLOCK_BYTES];
        let mut q4k_deq = [0.0f32; 256];
        q4_k_quantize_block_256(&src, &mut q4k_blk);
        q4_k_dequantize_block_256(&q4k_blk, &mut q4k_deq);

        let cosine = |a: &[f32; 256], b: &[f32; 256]| -> f64 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for i in 0..256 {
                dot += f64::from(a[i]) * f64::from(b[i]);
                na += f64::from(a[i]) * f64::from(a[i]);
                nb += f64::from(b[i]) * f64::from(b[i]);
            }
            dot / (na.sqrt() * nb.sqrt())
        };

        assert!(cosine(&src, &iq4_deq) > 0.990);
        assert!(cosine(&src, &q4k_deq) > 0.995);
    }

    #[test]
    fn test_scalar_vs_avx2_vs_avxvnni_vs_avx512_zero_lsb_q24_40_parity_randomized_and_adversarial() {
        let disp = Q4SimdDispatcher::new();
        let mut rng = XorShift64(0xCAFE_BABE_1337_2026);

        let adversarial_x: [[i8; 256]; 4] = [
            [-128i8; 256],
            [127i8; 256],
            core::array::from_fn(|i| if i % 2 == 0 { -128 } else { 127 }),
            core::array::from_fn(|i| ((i as i32 * 37 - 128) & 0xFF) as i8),
        ];
        let adversarial_f16_scales: [u16; 6] = [
            0x0000,
            0x0001,
            0x8001,
            0x3C00,
            0xBC00,
            0x7BFF,
        ];

        for &d_bits in &adversarial_f16_scales {
            for x in &adversarial_x {
                let mut iq4_blk = [0u8; 136];
                iq4_blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                iq4_blk[2..4].copy_from_slice(&0xF00Fu16.to_le_bytes());
                iq4_blk[4..8].copy_from_slice(&[0x0F, 0xF0, 0xFF, 0x00]);
                for (k, b) in iq4_blk[8..136].iter_mut().enumerate() {
                    *b = if k % 3 == 0 {
                        0x00
                    } else if k % 3 == 1 {
                        0xFF
                    } else {
                        0xF0
                    };
                }

                let scalar_dot = iq4_xs_block_weighted_dot_scalar(&iq4_blk, x);
                if let Some(avx2_dot) = try_iq4_xs_block_weighted_dot_avx2(&iq4_blk, x) {
                    assert_eq!(avx2_dot, scalar_dot, "IQ4_XS AVX2 block dot drift");
                }
                if let Some(vnni_dot) = try_iq4_xs_block_weighted_dot_avx2_vnni(&iq4_blk, x) {
                    assert_eq!(vnni_dot, scalar_dot, "IQ4_XS AVX-VNNI block dot drift");
                }
                if let Some(avx512_dot) = try_iq4_xs_block_weighted_dot_avx512(&iq4_blk, x) {
                    assert_eq!(avx512_dot, scalar_dot, "IQ4_XS AVX-512 block dot drift");
                }

                let scalar_q24 = iq4_xs_row_dot_q24_40_scalar(&iq4_blk, x, 0.03125, F16_ONE_BITS);
                if let Some(avx2_q24) =
                    try_iq4_xs_row_dot_q24_40_avx2(&iq4_blk, x, 0.03125, F16_ONE_BITS)
                {
                    assert_eq!(avx2_q24, scalar_q24, "IQ4_XS AVX2 Q24.40 LSB drift");
                }
                if let Some(vnni_q24) =
                    try_iq4_xs_row_dot_q24_40_avx2_vnni(&iq4_blk, x, 0.03125, F16_ONE_BITS)
                {
                    assert_eq!(vnni_q24, scalar_q24, "IQ4_XS AVX-VNNI Q24.40 LSB drift");
                }
                if let Some(avx512_q24) =
                    try_iq4_xs_row_dot_q24_40_avx512(&iq4_blk, x, 0.03125, F16_ONE_BITS)
                {
                    assert_eq!(avx512_q24, scalar_q24, "IQ4_XS AVX-512 Q24.40 LSB drift");
                }

                let mut q4k_blk = [0u8; 144];
                q4k_blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                q4k_blk[2..4].copy_from_slice(&(d_bits ^ 0x8000).to_le_bytes());
                q4k_blk[4..16].fill(0xFF);
                q4k_blk[16..144].fill(0xFF);

                let scalar_dots = q4_k_block_weighted_dots_scalar(&q4k_blk, x);
                if let Some(avx2_dots) = try_q4_k_block_weighted_dots_avx2(&q4k_blk, x) {
                    assert_eq!(avx2_dots, scalar_dots, "Q4_K AVX2 block dots drift");
                }
                if let Some(vnni_dots) = try_q4_k_block_weighted_dots_avx2_vnni(&q4k_blk, x) {
                    assert_eq!(vnni_dots, scalar_dots, "Q4_K AVX-VNNI block dots drift");
                }
                if let Some(avx512_dots) = try_q4_k_block_weighted_dots_avx512(&q4k_blk, x) {
                    assert_eq!(avx512_dots, scalar_dots, "Q4_K AVX-512 block dots drift");
                }

                let scalar_q24_k = q4_k_row_dot_q24_40_scalar(&q4k_blk, x, 0.03125, F16_ONE_BITS);
                if let Some(avx2_q24_k) =
                    try_q4_k_row_dot_q24_40_avx2(&q4k_blk, x, 0.03125, F16_ONE_BITS)
                {
                    assert_eq!(avx2_q24_k, scalar_q24_k, "Q4_K AVX2 Q24.40 LSB drift");
                }
                if let Some(vnni_q24_k) =
                    try_q4_k_row_dot_q24_40_avx2_vnni(&q4k_blk, x, 0.03125, F16_ONE_BITS)
                {
                    assert_eq!(vnni_q24_k, scalar_q24_k, "Q4_K AVX-VNNI Q24.40 LSB drift");
                }
                if let Some(avx512_q24_k) =
                    try_q4_k_row_dot_q24_40_avx512(&q4k_blk, x, 0.03125, F16_ONE_BITS)
                {
                    assert_eq!(avx512_q24_k, scalar_q24_k, "Q4_K AVX-512 Q24.40 LSB drift");
                }
            }
        }

        // Randomized multi-block rows across cols = 256, 512, 1024, 2048 across Scalar / Pure AVX2 / AVX-VNNI / Best.
        for &cols in &[256usize, 512, 1024, 2048] {
            for case in 0..16 {
                let weights: Vec<f32> = (0..cols).map(|_| rng.next_f32_unit() * 0.35).collect();
                let x_i8: Vec<i8> = (0..cols).map(|_| (rng.next_u64() & 0xFF) as i8).collect();
                let act_scale = 0.004 + (case as f32) * 0.0017;
                let rs_f16 = f64_to_f16_clamped_bits(0.75 + (case as f64) * 0.05);

                let iq4_row = iq4_xs_quantize_matrix(&weights, 1, cols).unwrap();
                let q4k_row = q4_k_quantize_matrix(&weights, 1, cols).unwrap();

                disp.set_force_scalar(true);
                disp.set_force_avx2_max(false);
                disp.set_force_pure_avx2(false);
                let (iq4_sc, b_sc) = disp.iq4_xs_row_dot_q24_40(&iq4_row, &x_i8, act_scale, rs_f16);
                let (q4k_sc, _) = disp.q4_k_row_dot_q24_40(&q4k_row, &x_i8, act_scale, rs_f16);
                assert_eq!(b_sc, SimdLutBackend::ScalarFallback);

                disp.set_force_scalar(false);
                disp.set_force_pure_avx2(true);
                let (iq4_pure_a2, b_pa2) =
                    disp.iq4_xs_row_dot_q24_40(&iq4_row, &x_i8, act_scale, rs_f16);
                let (q4k_pure_a2, _) = disp.q4_k_row_dot_q24_40(&q4k_row, &x_i8, act_scale, rs_f16);
                if disp.avx2_available() {
                    assert_eq!(b_pa2, SimdLutBackend::Avx2);
                }
                assert_eq!(iq4_pure_a2, iq4_sc, "IQ4_XS Pure AVX2 vs Scalar 0-LSB mismatch");
                assert_eq!(q4k_pure_a2, q4k_sc, "Q4_K Pure AVX2 vs Scalar 0-LSB mismatch");

                disp.set_force_pure_avx2(false);
                disp.set_force_avx2_max(true);
                let vnni_before = disp.avx2_vnni_calls();
                let (iq4_vnni, _) = disp.iq4_xs_row_dot_q24_40(&iq4_row, &x_i8, act_scale, rs_f16);
                let (q4k_vnni, _) = disp.q4_k_row_dot_q24_40(&q4k_row, &x_i8, act_scale, rs_f16);
                if disp.avx2_vnni_available() {
                    assert_eq!(disp.avx2_vnni_calls(), vnni_before + 2);
                }
                assert_eq!(iq4_vnni, iq4_sc, "IQ4_XS AVX-VNNI vs Scalar 0-LSB mismatch");
                assert_eq!(q4k_vnni, q4k_sc, "Q4_K AVX-VNNI vs Scalar 0-LSB mismatch");

                disp.set_force_avx2_max(false);
                let (iq4_best, _) = disp.iq4_xs_row_dot_q24_40(&iq4_row, &x_i8, act_scale, rs_f16);
                let (q4k_best, _) = disp.q4_k_row_dot_q24_40(&q4k_row, &x_i8, act_scale, rs_f16);
                assert_eq!(iq4_best, iq4_sc);
                assert_eq!(q4k_best, q4k_sc);
            }
        }
    }

    #[test]
    fn test_multi_token_q8_sb_stripe_and_ffn_zero_lsb_parity_across_scalar_avx2_avxvnni() {
        const H: usize = 512;
        const I: usize = 256;
        let mut rng = XorShift64(0xBEEF_2026_7777_4242);
        let gate: Vec<f32> = (0..I * H).map(|_| rng.next_f32_unit() * 0.25).collect();
        let up: Vec<f32> = (0..I * H).map(|_| rng.next_f32_unit() * 0.25).collect();
        let down: Vec<f32> = (0..H * I).map(|_| rng.next_f32_unit() * 0.25).collect();

        let x_q8_vecs: [Vec<Q8SuperBlock256>; 4] = core::array::from_fn(|m| {
            let x_f32: Vec<f32> = (0..H)
                .map(|c| (((c + m * 31) as f32) * 0.17).sin() * (0.5 + 0.3 * m as f32))
                .collect();
            let mut dst = vec![Q8SuperBlock256::default(); H / Q4_SUPERBLOCK_WEIGHTS];
            quantize_f32_slice_to_q8_sb_into(&x_f32, &mut dst).unwrap();
            dst
        });
        let x_refs: [&[Q8SuperBlock256]; 4] = core::array::from_fn(|m| x_q8_vecs[m].as_slice());

        let disp = Q4SimdDispatcher::new();
        for quant in [WeightQuantKind::Iq4Xs, WeightQuantKind::Q4K] {
            let (buf, _) =
                pack_cold_expert_q4_ffn(H as u32, I as u32, quant, &gate, &up, &down).unwrap();
            let hdr = decode_cold_expert_q4_header(&buf).unwrap();

            // Row-level Q24.40 parity across Scalar / Pure AVX2 / AVX-VNNI / Best.
            let g_off = hdr.gate_blocks_offset as usize;
            let row_bytes = q4_packed_row_bytes(H, quant).unwrap();
            for r in [0usize, 1, 17, I - 1] {
                let row_sl = &buf[g_off + r * row_bytes..g_off + (r + 1) * row_bytes];
                disp.set_force_scalar(true);
                disp.set_force_pure_avx2(false);
                let (q_sc, _) = disp.q4_row_dot_q8_sb_q24_40(quant, row_sl, x_refs[0]);

                disp.set_force_scalar(false);
                disp.set_force_pure_avx2(true);
                let (q_pa2, _) = disp.q4_row_dot_q8_sb_q24_40(quant, row_sl, x_refs[0]);
                assert_eq!(q_pa2, q_sc, "{quant:?} Pure AVX2 row Q24.40 drift at row={r}");

                disp.set_force_pure_avx2(false);
                disp.set_force_avx2_max(true);
                let (q_vnni, _) = disp.q4_row_dot_q8_sb_q24_40(quant, row_sl, x_refs[0]);
                assert_eq!(q_vnni, q_sc, "{quant:?} AVX-VNNI row Q24.40 drift at row={r}");
                disp.set_force_avx2_max(false);
            }

            // Multi-token odd & even row-stripe + full Q4FF parity (M=1..4, sparse masks, odd row counts!).
            for &(m_width, mask) in &[
                (1usize, 0b0001u8),
                (2, 0b0011),
                (3, 0b0111),
                (4, 0b1111),
                (4, 0b1010),
                (4, 0b0101),
            ] {
                let mut sg_sc: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; I]);
                let mut su_sc: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; I]);
                let mut sm_sc: [Vec<Q8SuperBlock256>; 4] =
                    core::array::from_fn(|_| vec![Q8SuperBlock256::default(); I / 256]);
                let mut out_sc: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; H]);

                disp.set_force_scalar(true);
                disp.set_force_pure_avx2(false);
                eval_cold_expert_q4_ffn_slice_q8_sb_multi_token(
                    &buf,
                    &disp,
                    m_width,
                    mask,
                    &x_refs[..m_width],
                    &mut sg_sc,
                    &mut su_sc,
                    &mut sm_sc,
                    &mut out_sc,
                )
                .unwrap();

                for &pure_avx2 in &[true, false] {
                    let mut sg_simd: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; I]);
                    let mut su_simd: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; I]);
                    let mut sm_simd: [Vec<Q8SuperBlock256>; 4] =
                        core::array::from_fn(|_| vec![Q8SuperBlock256::default(); I / 256]);
                    let mut out_simd: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; H]);

                    disp.set_force_scalar(false);
                    disp.set_force_pure_avx2(pure_avx2);
                    let c_before = disp.avx512_calls() + disp.avx2_calls() + disp.scalar_calls();
                    let vnni_before = disp.avx2_vnni_calls();
                    eval_cold_expert_q4_ffn_slice_q8_sb_multi_token(
                        &buf,
                        &disp,
                        m_width,
                        mask,
                        &x_refs[..m_width],
                        &mut sg_simd,
                        &mut su_simd,
                        &mut sm_simd,
                        &mut out_simd,
                    )
                    .unwrap();
                    let c_after = disp.avx512_calls() + disp.avx2_calls() + disp.scalar_calls();
                    assert_eq!(c_after - c_before, 3);
                    if !pure_avx2 && !disp.avx512_available() && disp.avx2_vnni_available() {
                        assert_eq!(disp.avx2_vnni_calls() - vnni_before, 3);
                    }

                    for m in 0..m_width {
                        if (mask & (1u8 << m)) == 0 {
                            continue;
                        }
                        assert_eq!(
                            out_simd[m].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            out_sc[m].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "{quant:?} (pure_avx2={pure_avx2}) multi-token Q4FF mismatch for m_width={m_width} mask={mask:#b} m={m}"
                        );
                    }

                    // Test odd row-stripe [13..176) (`163` rows, exercising 2-row tile + odd tail!).
                    let mut st_sc: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; 163]);
                    let mut st_simd: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0; 163]);
                    disp.set_force_scalar(true);
                    eval_cold_q4_rows_range_q8_sb_multi_token(
                        &buf,
                        quant,
                        hdr.gate_blocks_offset,
                        H,
                        13,
                        176,
                        &disp,
                        m_width,
                        mask,
                        &x_refs[..m_width],
                        &mut st_sc,
                    );
                    disp.set_force_scalar(false);
                    disp.set_force_pure_avx2(pure_avx2);
                    eval_cold_q4_rows_range_q8_sb_multi_token(
                        &buf,
                        quant,
                        hdr.gate_blocks_offset,
                        H,
                        13,
                        176,
                        &disp,
                        m_width,
                        mask,
                        &x_refs[..m_width],
                        &mut st_simd,
                    );
                    for m in 0..m_width {
                        if (mask & (1u8 << m)) == 0 {
                            continue;
                        }
                        assert_eq!(
                            st_simd[m].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            st_sc[m].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "{quant:?} (pure_avx2={pure_avx2}) odd stripe [13..176) mismatch"
                        );
                    }
                }
            }
        }
    }
}
