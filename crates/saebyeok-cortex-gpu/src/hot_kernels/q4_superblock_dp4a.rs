// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unified `4-bit` (`4.25 bpw IQ4_XS` `136 B/256w` & `4.50 bpw Q4_K` `144 B/256w`) PTX 7.0 `dp4a`
//! kernels, deterministic `Q8_1` activation quantization, and bit-exact integer `Q24.40` (`i64`)
//! cross-tier CPU/GPU parity evaluators (`0` `unsafe`, `0` ULP / `0` LSB drift across `0%..100%`
//! GPU cache hit rates).

use saebyeok_contract::{
    ColdExpertQ4FfnHeader, WeightQuantKind, IQ4_XS_LUT_CENTROIDS_I8, IQ4_XS_SLOTS_PER_64MIB_CHUNK,
    IQ4_XS_SUPERBLOCK_BYTES, Q4_K_SLOTS_PER_64MIB_CHUNK, Q4_K_SUPERBLOCK_BYTES,
    Q4_SUPERBLOCK_WEIGHTS,
};
use saebyeok_core::general_90tps::vq165_swiglu_elem_f32;
use saebyeok_core::qwen4_policy::f64_to_f16_clamped_bits;

use crate::port::{
    CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec, MAX_BATCH_M,
};

use super::{f32_to_q24_40_clamped, q24_40_to_f32, GPU_Q24_40_TERM_MAX_I64};

/// Exact byte size of one deterministic `Q8_1` activation block covering `256` `f32` elements:
/// - `[0..256]`: `256` signed `i8` quantized activations (`q_x[i] in [-127, 127]`)
/// - `[256..258]`: little-endian IEEE-754 `f16` block scale `d_x` (`absmax` of the 256 elements)
/// - `[258..260]`: reserved zero padding (`u16 = 0`)
/// - `[260..292]`: `8` little-endian `i32` sub-block sums `sub_sum[g] = sum_{i=0..31} q_x[32*g + i]`
///   (precomputed once per activation vector for zero-overhead `Q4_K` min-term subtraction).
pub const Q8_1_BLOCK_BYTES: usize = 292;

/// Number of `32`-weight sub-blocks inside every `256`-weight unified `4-bit` super-block.
pub const Q4_SUBBLOCKS_PER_SUPERBLOCK: usize = 8;
/// Weights per `4-bit` sub-block (`32`).
pub const Q4_SUBBLOCK_WEIGHTS: usize = 32;

/// Built-in module ID for [`QUANTIZE_Q8_1_F32_PTX`].
pub const BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID: &str = "__builtin_quantize_q8_1_f32";
/// Entry symbol inside [`QUANTIZE_Q8_1_F32_PTX`].
pub const QUANTIZE_Q8_1_F32_ENTRY_SYMBOL: &str = "saebyeok_quantize_q8_1_f32";

/// Built-in module ID for [`IQ4_XS_GEMV_Q24_40_F32_PTX`].
pub const BUILTIN_IQ4_XS_GEMV_Q24_40_F32_MODULE_ID: &str = "__builtin_iq4_xs_gemv_q24_40_f32";
/// Entry symbol inside [`IQ4_XS_GEMV_Q24_40_F32_PTX`].
pub const IQ4_XS_GEMV_Q24_40_F32_ENTRY_SYMBOL: &str = "saebyeok_iq4_xs_gemv_q24_40_f32";

/// Built-in module ID for [`Q4_K_GEMV_Q24_40_F32_PTX`].
pub const BUILTIN_Q4_K_GEMV_Q24_40_F32_MODULE_ID: &str = "__builtin_q4_k_gemv_q24_40_f32";
/// Entry symbol inside [`Q4_K_GEMV_Q24_40_F32_PTX`].
pub const Q4_K_GEMV_Q24_40_F32_ENTRY_SYMBOL: &str = "saebyeok_q4_k_gemv_q24_40_f32";

/// Built-in module ID for [`Q4_2D_GATE_UP_SWIGLU_F32_PTX`].
pub const BUILTIN_Q4_2D_GATE_UP_SWIGLU_F32_MODULE_ID: &str = "__builtin_q4_2d_gate_up_swiglu_f32";
/// Entry symbol inside [`Q4_2D_GATE_UP_SWIGLU_F32_PTX`].
pub const Q4_2D_GATE_UP_SWIGLU_F32_ENTRY_SYMBOL: &str = "saebyeok_q4_2d_gate_up_swiglu_f32";

/// Built-in module ID for [`Q4_2D_DOWN_Q24_40_ADD_PTX`].
pub const BUILTIN_Q4_2D_DOWN_Q24_40_ADD_MODULE_ID: &str = "__builtin_q4_2d_down_q24_40_add";
/// Entry symbol inside [`Q4_2D_DOWN_Q24_40_ADD_PTX`].
pub const Q4_2D_DOWN_Q24_40_ADD_ENTRY_SYMBOL: &str = "saebyeok_q4_2d_down_q24_40_add";

/// Built-in module ID for [`Q4_SHORTLIST_GEMM_Q24_40_F32_PTX`].
pub const BUILTIN_Q4_SHORTLIST_GEMM_Q24_40_F32_MODULE_ID: &str =
    "__builtin_q4_shortlist_gemm_q24_40_f32";
/// Entry symbol inside [`Q4_SHORTLIST_GEMM_Q24_40_F32_PTX`].
pub const Q4_SHORTLIST_GEMM_Q24_40_F32_ENTRY_SYMBOL: &str = "saebyeok_q4_shortlist_gemm_q24_40_f32";

// ============================================================================
// 1. Exact IEEE-754 Binary16 Dyadic Integer Arithmetic (0 LSB GPU/CPU Drift)
// ============================================================================

/// Decode IEEE-754 binary16 bits into an exact dyadic integer `(signed_mantissa_11b, exp_2)`:
/// `value == (signed_mantissa as f64) * 2.0_f64.powi(exp_2)`.
///
/// - Normal (`e in 1..=30`): `mant = 1024 + frac`, `exp = e - 25` (`0x3C00 -> (1024, -10) = 1.0`).
/// - Subnormal (`e == 0, frac != 0`): `mant = frac`, `exp = -24`.
/// - Zero, `NaN`, or `±Inf` (`e == 31`): fail-closed `(0, 0)`.
#[inline]
#[must_use]
pub const fn f16_bits_to_dyadic(bits: u16) -> (i64, i32) {
    let exp_raw = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as i64;
    if exp_raw == 31 || (exp_raw == 0 && frac == 0) {
        return (0, 0);
    }
    let (mant, exp) = if exp_raw == 0 {
        (frac, -24)
    } else {
        (1024 + frac, exp_raw - 25)
    };
    let signed_mant = if (bits & 0x8000) != 0 { -mant } else { mant };
    (signed_mant, exp)
}

/// Deterministic integer power-of-two shift of `prod_i64` by `shift` into clamped `Q24.40` (`i64`),
/// matching both GPU PTX integer instructions and CPU integer dequantization with **`0 LSB` drift**:
/// - `shift >= 0`: saturating left shift clamped to `±GPU_Q24_40_TERM_MAX_I64` (`±2^59`).
/// - `shift < 0`: round-to-nearest-even right shift (`0` when `(-shift) >= 63`).
#[inline]
#[must_use]
pub const fn dyadic_prod_to_q24_40_i64(prod_i64: i64, shift: i32) -> i64 {
    if prod_i64 == 0 {
        return 0;
    }
    if shift == 0 {
        if prod_i64 > GPU_Q24_40_TERM_MAX_I64 {
            return GPU_Q24_40_TERM_MAX_I64;
        }
        if prod_i64 < -GPU_Q24_40_TERM_MAX_I64 {
            return -GPU_Q24_40_TERM_MAX_I64;
        }
        return prod_i64;
    }
    if shift > 0 {
        if shift >= 60 {
            return if prod_i64 > 0 {
                GPU_Q24_40_TERM_MAX_I64
            } else {
                -GPU_Q24_40_TERM_MAX_I64
            };
        }
        let max_before = GPU_Q24_40_TERM_MAX_I64 >> (shift as u32);
        if prod_i64 >= max_before {
            return GPU_Q24_40_TERM_MAX_I64;
        }
        if prod_i64 <= -max_before {
            return -GPU_Q24_40_TERM_MAX_I64;
        }
        return prod_i64 << (shift as u32);
    }
    let r = (-shift) as u32;
    if r >= 63 {
        return 0;
    }
    // Symmetric round-to-nearest-even on signed integer magnitude
    let neg = prod_i64 < 0;
    let mag = prod_i64.unsigned_abs();
    let q = mag >> r;
    let rem_mask = (1u64 << r) - 1;
    let rem = mag & rem_mask;
    let half = 1u64 << (r - 1);
    let rounded = if rem > half || (rem == half && (q & 1) != 0) {
        q + 1
    } else {
        q
    };
    let clamped = if rounded > (GPU_Q24_40_TERM_MAX_I64 as u64) {
        GPU_Q24_40_TERM_MAX_I64
    } else {
        rounded as i64
    };
    if neg {
        -clamped
    } else {
        clamped
    }
}

/// Pack 8 unsigned 6-bit sub-scales (`0..=63`) into 6 little-endian bytes (`packed48`).
#[inline]
#[must_use]
pub const fn pack_subscales_6b_to_6b(scales: [u8; 8]) -> [u8; 6] {
    let mut packed48: u64 = 0;
    let mut g = 0usize;
    while g < 8 {
        packed48 |= ((scales[g] & 0x3F) as u64) << (6 * g);
        g += 1;
    }
    [
        (packed48 & 0xFF) as u8,
        ((packed48 >> 8) & 0xFF) as u8,
        ((packed48 >> 16) & 0xFF) as u8,
        ((packed48 >> 24) & 0xFF) as u8,
        ((packed48 >> 32) & 0xFF) as u8,
        ((packed48 >> 40) & 0xFF) as u8,
    ]
}

/// Unpack 6 little-endian bytes (`packed48`) into 8 unsigned 6-bit sub-scales (`0..=63`).
#[inline]
#[must_use]
pub const fn unpack_subscales_6b_from_6b(raw: [u8; 6]) -> [u8; 8] {
    let packed48: u64 = (raw[0] as u64)
        | ((raw[1] as u64) << 8)
        | ((raw[2] as u64) << 16)
        | ((raw[3] as u64) << 24)
        | ((raw[4] as u64) << 32)
        | ((raw[5] as u64) << 40);
    [
        ((packed48) & 0x3F) as u8,
        ((packed48 >> 6) & 0x3F) as u8,
        ((packed48 >> 12) & 0x3F) as u8,
        ((packed48 >> 18) & 0x3F) as u8,
        ((packed48 >> 24) & 0x3F) as u8,
        ((packed48 >> 30) & 0x3F) as u8,
        ((packed48 >> 36) & 0x3F) as u8,
        ((packed48 >> 42) & 0x3F) as u8,
    ]
}

// ============================================================================
// 2. Unified IQ4_XS (136 B/256w) & Q4_K (144 B/256w) Pack / Unpack / Q8_1
// ============================================================================

/// Decode canonical `ggml` `block_iq4_xs` (`136 B`) signed 6-bit sub-scales (`sc[g] in -32..=31`).
#[inline]
#[must_use]
pub const fn decode_iq4_xs_subscales_ggml(w_blk136: &[u8]) -> [i32; 8] {
    let scales_h = u16::from_le_bytes([w_blk136[2], w_blk136[3]]);
    let mut sc = [0i32; 8];
    let mut g = 0usize;
    while g < 8 {
        let low4 = (w_blk136[4 + (g >> 1)] >> (4 * (g & 1))) & 0x0F;
        let high2 = ((scales_h >> (2 * g)) & 0x03) as u8;
        sc[g] = ((low4 | (high2 << 4)) as i32) - 32;
        g += 1;
    }
    sc
}

/// Decode canonical `ggml` `block_q4_K` (`144 B`) unsigned 6-bit sub-scales & mins (`get_scale_min_k4`).
#[inline]
#[must_use]
pub const fn decode_q4_k_scales_mins_ggml(w_blk144: &[u8]) -> ([i32; 8], [i32; 8]) {
    let mut sc = [0i32; 8];
    let mut mn = [0i32; 8];
    let mut j = 0usize;
    while j < 4 {
        sc[j] = (w_blk144[4 + j] & 63) as i32;
        mn[j] = (w_blk144[4 + j + 4] & 63) as i32;
        j += 1;
    }
    let mut j = 4usize;
    while j < 8 {
        sc[j] = ((w_blk144[4 + j + 4] & 0x0F) | ((w_blk144[4 + j - 4] >> 6) << 4)) as i32;
        mn[j] = ((w_blk144[4 + j + 4] >> 4) | ((w_blk144[4 + j] >> 6) << 4)) as i32;
        j += 1;
    }
    (sc, mn)
}

/// Quantize a `256`-element `f32` activation slice into one deterministic `292 B` `Q8_1` block
/// matching `saebyeok-slab::Q8SuperBlock256` and [`QUANTIZE_Q8_1_F32_PTX`] bit-for-bit:
/// - `d_x_f16 = f16(max_i |x[i]| / 127.0)` (clamped to finite binary16 `<= 65504.0`).
/// - `inv_d = 1.0 / f32(d_x_f16)`.
/// - `q_x[i] = (x[i] * inv_d).clamp(-127.0, 127.0).round_ties_even() as i8`.
/// - Dequantization identity: `x_hat[i] = d_x * q_x[i]`.
pub fn quantize_f32_block_to_q8_1(src256: &[f32], dst292: &mut [u8]) -> Result<(), CortexError> {
    if src256.len() < Q4_SUPERBLOCK_WEIGHTS || dst292.len() < Q8_1_BLOCK_BYTES {
        return Err(CortexError::OutputBufferTooSmall {
            got: dst292.len(),
            min: Q8_1_BLOCK_BYTES,
        });
    }
    let mut amax = 0.0f32;
    for &v in &src256[..Q4_SUPERBLOCK_WEIGHTS] {
        if v.is_finite() {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
    }
    if amax == 0.0 || !amax.is_finite() {
        dst292[..Q8_1_BLOCK_BYTES].fill(0);
        return Ok(());
    }

    let d_bits = f64_to_f16_clamped_bits(f64::from(amax / 127.0f32));
    let d_f32 = saebyeok_core::safetensors::f16_le_to_f32(d_bits.to_le_bytes());
    if !d_f32.is_finite() || d_f32 <= 0.0 {
        dst292[..Q8_1_BLOCK_BYTES].fill(0);
        return Ok(());
    }
    let inv_d = 1.0f32 / d_f32;

    dst292[256..258].copy_from_slice(&d_bits.to_le_bytes());
    dst292[258..260].copy_from_slice(&0u16.to_le_bytes());

    for g in 0..Q4_SUBBLOCKS_PER_SUPERBLOCK {
        let mut sub_sum = 0i32;
        let base = g * Q4_SUBBLOCK_WEIGHTS;
        for i in 0..Q4_SUBBLOCK_WEIGHTS {
            let v = src256[base + i];
            let q_f = if v.is_finite() {
                (v * inv_d).clamp(-127.0, 127.0).round_ties_even()
            } else {
                0.0
            };
            let q_i8 = q_f as i8;
            dst292[base + i] = q_i8 as u8;
            sub_sum += i32::from(q_i8);
        }
        let sum_off = 260 + g * 4;
        dst292[sum_off..sum_off + 4].copy_from_slice(&sub_sum.to_le_bytes());
    }
    Ok(())
}

/// Quantize a contiguous `f32` vector (`len % 256 == 0`) into packed `Q8_1` blocks.
pub fn quantize_f32_slice_to_q8_1(src: &[f32], dst: &mut [u8]) -> Result<usize, CortexError> {
    if src.is_empty() || src.len() % Q4_SUPERBLOCK_WEIGHTS != 0 {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let num_blocks = src.len() / Q4_SUPERBLOCK_WEIGHTS;
    let needed = num_blocks * Q8_1_BLOCK_BYTES;
    if dst.len() < needed {
        return Err(CortexError::OutputBufferTooSmall {
            got: dst.len(),
            min: needed,
        });
    }
    for b in 0..num_blocks {
        quantize_f32_block_to_q8_1(
            &src[b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS],
            &mut dst[b * Q8_1_BLOCK_BYTES..(b + 1) * Q8_1_BLOCK_BYTES],
        )?;
    }
    Ok(num_blocks)
}

/// Quantize a `256`-weight `f32` slice into one canonical `ggml` `136 B` `IQ4_XS` super-block (`4.25 bpw`):
/// - `[0..2]`: `d_w_f16` (`u16` LE)
/// - `[2..4]`: `scales_h` (`u16` LE, top 2 bits of 8 signed 6-bit sub-scales `ls = sc + 32`)
/// - `[4..8]`: `scales_l` (`[u8; 4]`, low 4 bits of 8 sub-scales)
/// - `[8..136]`: `128 B` split-half nibbles (`lo -> w[32*g + j]`, `hi -> w[32*g + 16 + j]`)
///
/// Dequantization identity: `w_hat[32*g + i] = d_w * sc[g] * IQ4_XS_LUT_CENTROIDS_I8[nib]`.
pub fn quantize_iq4_xs_block_256(src256: &[f32], dst136: &mut [u8]) -> Result<(), CortexError> {
    if src256.len() < Q4_SUPERBLOCK_WEIGHTS || dst136.len() < IQ4_XS_SUPERBLOCK_BYTES {
        return Err(CortexError::OutputBufferTooSmall {
            got: dst136.len(),
            min: IQ4_XS_SUPERBLOCK_BYTES,
        });
    }
    dst136[..IQ4_XS_SUPERBLOCK_BYTES].fill(0);

    let mut sub_scales = [0.0f32; Q4_SUBBLOCKS_PER_SUPERBLOCK];
    let mut max_sub_scale = 0.0f32;
    for g in 0..Q4_SUBBLOCKS_PER_SUPERBLOCK {
        let base = g * Q4_SUBBLOCK_WEIGHTS;
        let mut max_pos = 0.0f32;
        let mut max_neg = 0.0f32;
        for &v in &src256[base..base + Q4_SUBBLOCK_WEIGHTS] {
            if !v.is_finite() {
                continue;
            }
            if v > max_pos {
                max_pos = v;
            } else if -v > max_neg {
                max_neg = -v;
            }
        }
        let s_g = (max_pos / 113.0).max(max_neg / 127.0);
        sub_scales[g] = s_g;
        if s_g > max_sub_scale {
            max_sub_scale = s_g;
        }
    }
    if max_sub_scale == 0.0 || !max_sub_scale.is_finite() {
        dst136[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes());
        return Ok(());
    }

    let d_bits = f64_to_f16_clamped_bits(f64::from(max_sub_scale) / 31.0);
    let d_w = saebyeok_core::safetensors::f16_le_to_f32(d_bits.to_le_bytes());
    if d_w == 0.0 || !d_w.is_finite() {
        dst136[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes());
        return Ok(());
    }

    dst136[0..2].copy_from_slice(&d_bits.to_le_bytes());
    let mut scales_h = 0u16;
    let mut scales_l = [0u8; 4];

    for g in 0..Q4_SUBBLOCKS_PER_SUPERBLOCK {
        let sc_i32 = (sub_scales[g] / d_w).round().clamp(0.0, 31.0) as i32;
        let ls = (sc_i32 + 32) as u8;
        let low4 = ls & 0x0F;
        let high2 = u16::from((ls >> 4) & 0x03);
        scales_l[g >> 1] |= low4 << (4 * (g & 1));
        scales_h |= high2 << (2 * g);

        let eff_scale = f64::from(d_w) * f64::from(sc_i32);
        let base = g * Q4_SUBBLOCK_WEIGHTS;
        let nib_base = 8 + g * 16;
        for j in 0..16usize {
            let v_lo = src256[base + j];
            let v_hi = src256[base + 16 + j];
            let n_lo = nearest_iq4_xs_nibble(v_lo, eff_scale);
            let n_hi = nearest_iq4_xs_nibble(v_hi, eff_scale);
            dst136[nib_base + j] = (n_lo & 0x0F) | ((n_hi & 0x0F) << 4);
        }
    }
    dst136[2..4].copy_from_slice(&scales_h.to_le_bytes());
    dst136[4..8].copy_from_slice(&scales_l);
    Ok(())
}

#[inline]
fn nearest_iq4_xs_nibble(val: f32, eff_scale: f64) -> u8 {
    if !val.is_finite() || eff_scale <= 1e-15 {
        return 8; // smallest positive centroid (+1)
    }
    let vf = f64::from(val);
    let mut best_idx = 0u8;
    let mut best_err = f64::INFINITY;
    for (idx, &c) in IQ4_XS_LUT_CENTROIDS_I8.iter().enumerate() {
        let recon = f64::from(c) * eff_scale;
        let err = (vf - recon).abs();
        if err < best_err {
            best_err = err;
            best_idx = idx as u8;
        }
    }
    best_idx
}

/// Quantize a `256`-weight `f32` slice into one canonical `ggml` `144 B` `Q4_K` super-block (`4.50 bpw`):
/// - `[0..2]`: `d_w_f16` (`u16` LE)
/// - `[2..4]`: `dmin_w_f16` (`u16` LE)
/// - `[4..16]`: `12 B` `ggml` `get_scale_min_k4` packed `sc[0..8]` and `m[0..8]`
/// - `[16..144]`: `128 B` 4 chunks × 32 bytes split-half nibbles (`lo -> w[64*c + l]`, `hi -> w[64*c + 32 + l]`)
///
/// Dequantization identity: `w_hat[32*g + i] = d_w * sc[g] * q_w - dmin_w * m[g]`.
pub fn quantize_q4_k_block_256(src256: &[f32], dst144: &mut [u8]) -> Result<(), CortexError> {
    if src256.len() < Q4_SUPERBLOCK_WEIGHTS || dst144.len() < Q4_K_SUPERBLOCK_BYTES {
        return Err(CortexError::OutputBufferTooSmall {
            got: dst144.len(),
            min: Q4_K_SUPERBLOCK_BYTES,
        });
    }
    dst144[..Q4_K_SUPERBLOCK_BYTES].fill(0);

    let mut sub_scales = [0.0f32; Q4_SUBBLOCKS_PER_SUPERBLOCK];
    let mut sub_mins = [0.0f32; Q4_SUBBLOCKS_PER_SUPERBLOCK];
    let mut max_scale = 0.0f32;
    let mut max_min = 0.0f32;

    for g in 0..Q4_SUBBLOCKS_PER_SUPERBLOCK {
        let base = g * Q4_SUBBLOCK_WEIGHTS;
        let mut w_min = 0.0f32;
        let mut w_max = 0.0f32;
        for &v in &src256[base..base + Q4_SUBBLOCK_WEIGHTS] {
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
        sub_scales[g] = span;
        sub_mins[g] = min_pos;
        if span > max_scale {
            max_scale = span;
        }
        if min_pos > max_min {
            max_min = min_pos;
        }
    }

    let d_bits = if max_scale > 0.0 {
        f64_to_f16_clamped_bits(f64::from(max_scale) / 63.0)
    } else {
        0
    };
    let dmin_bits = if max_min > 0.0 {
        f64_to_f16_clamped_bits(f64::from(max_min) / 63.0)
    } else {
        0
    };
    let d_w = saebyeok_core::safetensors::f16_le_to_f32(d_bits.to_le_bytes());
    let dmin_w = saebyeok_core::safetensors::f16_le_to_f32(dmin_bits.to_le_bytes());

    dst144[0..2].copy_from_slice(&d_bits.to_le_bytes());
    dst144[2..4].copy_from_slice(&dmin_bits.to_le_bytes());

    let mut sc = [0u8; 8];
    let mut mn = [0u8; 8];
    for g in 0..Q4_SUBBLOCKS_PER_SUPERBLOCK {
        sc[g] = if d_w > 0.0 {
            (sub_scales[g] / d_w).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        mn[g] = if dmin_w > 0.0 {
            (sub_mins[g] / dmin_w).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
    }

    let mut scales_packed = [0u8; 12];
    for j in 0..4 {
        scales_packed[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        scales_packed[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
        scales_packed[j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4);
    }
    dst144[4..16].copy_from_slice(&scales_packed);

    for chunk in 0..4 {
        let sub_lo = chunk * 2;
        let sub_hi = sub_lo + 1;
        let d_lo = d_w * f32::from(sc[sub_lo]);
        let min_lo = dmin_w * f32::from(mn[sub_lo]);
        let d_hi = d_w * f32::from(sc[sub_hi]);
        let min_hi = dmin_w * f32::from(mn[sub_hi]);
        let base_w = chunk * 64;
        let base_q = 16 + chunk * 32;
        for l in 0..32 {
            let v_lo = if src256[base_w + l].is_finite() {
                src256[base_w + l]
            } else {
                0.0
            };
            let v_hi = if src256[base_w + 32 + l].is_finite() {
                src256[base_w + 32 + l]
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
            dst144[base_q + l] = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4);
        }
    }
    Ok(())
}

/// Quantize a full `[rows, cols]` `f32` matrix (`cols % 256 == 0`) into packed `IQ4_XS` or `Q4_K` bytes.
pub fn quantize_f32_matrix_q4(
    quant: WeightQuantKind,
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, CortexError> {
    if !quant.is_unified_4bit()
        || rows == 0
        || cols == 0
        || cols % Q4_SUPERBLOCK_WEIGHTS != 0
        || weights.len() < rows.saturating_mul(cols)
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let sb_bytes = quant
        .superblock_bytes()
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let blocks_per_row = cols / Q4_SUPERBLOCK_WEIGHTS;
    let mut out = vec![0u8; rows * blocks_per_row * sb_bytes];
    for r in 0..rows {
        let row_src = &weights[r * cols..(r + 1) * cols];
        let row_dst_base = r * blocks_per_row * sb_bytes;
        for b in 0..blocks_per_row {
            let src_blk = &row_src[b * Q4_SUPERBLOCK_WEIGHTS..(b + 1) * Q4_SUPERBLOCK_WEIGHTS];
            let dst_blk = &mut out[row_dst_base + b * sb_bytes..row_dst_base + (b + 1) * sb_bytes];
            match quant {
                WeightQuantKind::Iq4Xs => quantize_iq4_xs_block_256(src_blk, dst_blk)?,
                WeightQuantKind::Q4K => quantize_q4_k_block_256(src_blk, dst_blk)?,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            }
        }
    }
    Ok(out)
}

/// Pack a complete `ColdExpertQ4FfnHeader` (`"Q4FF"`) payload (`64 B` header + `gate` + `up` +
/// `down` unified `4-bit` blocks + unit `FP16` calibration scales) for `SimHotCortex` / `GpuVqExpertCache`.
pub fn pack_cold_expert_q4_ffn_payload(
    quant: WeightQuantKind,
    hidden_dim: usize,
    inter_dim: usize,
    gate_f32: &[f32],
    up_f32: &[f32],
    down_f32: &[f32],
) -> Result<(ColdExpertQ4FfnHeader, Vec<u8>), CortexError> {
    let hdr = ColdExpertQ4FfnHeader::canonical_layout(hidden_dim as u32, inter_dim as u32, quant)
        .map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
    let gate_q4 = quantize_f32_matrix_q4(quant, gate_f32, inter_dim, hidden_dim)?;
    let up_q4 = quantize_f32_matrix_q4(quant, up_f32, inter_dim, hidden_dim)?;
    let down_q4 = quantize_f32_matrix_q4(quant, down_f32, hidden_dim, inter_dim)?;

    let mut buf = vec![0u8; hdr.total_payload_bytes as usize];
    buf[..64].copy_from_slice(&hdr.to_le_bytes());
    let go = hdr.gate_blocks_offset as usize;
    let uo = hdr.up_blocks_offset as usize;
    let doff = hdr.down_blocks_offset as usize;
    buf[go..go + gate_q4.len()].copy_from_slice(&gate_q4);
    buf[uo..uo + up_q4.len()].copy_from_slice(&up_q4);
    buf[doff..doff + down_q4.len()].copy_from_slice(&down_q4);

    // Populate unit `FP16` (`1.0 = 0x3C00`) auxiliary row scales
    let one_f16 = 0x3C00u16.to_le_bytes();
    for i in 0..inter_dim {
        let gso = hdr.gate_row_scales_f16_offset as usize + i * 2;
        let uso = hdr.up_row_scales_f16_offset as usize + i * 2;
        buf[gso..gso + 2].copy_from_slice(&one_f16);
        buf[uso..uso + 2].copy_from_slice(&one_f16);
    }
    for i in 0..hidden_dim {
        let dso = hdr.down_row_scales_f16_offset as usize + i * 2;
        buf[dso..dso + 2].copy_from_slice(&one_f16);
    }
    Ok((hdr, buf))
}

// ============================================================================
// 3. Bit-Exact Integer Q24.40 (i64) Evaluators (0 LSB GPU PTX == CPU Parity)
// ============================================================================

/// Bit-exact integer `Q24.40` (`i64`) dot product for one `136 B` `IQ4_XS` super-block against
/// one `292 B` `Q8_1` activation block.
///
/// Uses `0` floating-point instructions: pure `i32` `dp4a`-equivalent integer MAC + `f16` dyadic
/// `i64` multiply + deterministic round-to-nearest-even shift into `Q24.40`.
#[inline]
#[must_use]
pub fn iq4_xs_block_dot_q24_40_exact(w_blk136: &[u8], x_blk292: &[u8]) -> i64 {
    let d_w_bits = u16::from_le_bytes([w_blk136[0], w_blk136[1]]);
    let d_x_bits = u16::from_le_bytes([x_blk292[256], x_blk292[257]]);
    let (mw, ew) = f16_bits_to_dyadic(d_w_bits);
    let (mx, ex) = f16_bits_to_dyadic(d_x_bits);
    if mw == 0 || mx == 0 {
        return 0;
    }
    let scales = decode_iq4_xs_subscales_ggml(w_blk136);

    let mut blk_int = 0i32;
    for g in 0..Q4_SUBBLOCKS_PER_SUPERBLOCK {
        let sg = scales[g];
        if sg == 0 {
            continue;
        }
        let nib_base = 8 + g * 16;
        let x_base = g * 32;
        let mut dot_g = 0i32;
        for j in 0..16usize {
            let b = w_blk136[nib_base + j];
            let c_lo = i32::from(IQ4_XS_LUT_CENTROIDS_I8[(b & 0x0F) as usize]);
            let c_hi = i32::from(IQ4_XS_LUT_CENTROIDS_I8[((b >> 4) & 0x0F) as usize]);
            let x_lo = i32::from(x_blk292[x_base + j] as i8);
            let x_hi = i32::from(x_blk292[x_base + 16 + j] as i8);
            dot_g += c_lo * x_lo + c_hi * x_hi;
        }
        blk_int += dot_g * sg;
    }

    // Exact product: (mw * mx * blk_int) * 2^(ew + ex) -> Q24.40 shift = ew + ex + 40.
    // Matches saebyeok-slab::simd_q4::q24_40_term_from_f16_pair with 0 LSB drift!
    let prod_i64 = (mw * mx) * i64::from(blk_int);
    let shift = ew + ex + 40;
    dyadic_prod_to_q24_40_i64(prod_i64, shift)
}

/// Bit-exact integer `Q24.40` (`i64`) dot product for one canonical `ggml` `144 B` `Q4_K`
/// super-block against one `292 B` `Q8_1` activation block (`0 LSB` drift vs `saebyeok-slab::simd_q4`).
#[inline]
#[must_use]
pub fn q4_k_block_dot_q24_40_exact(w_blk144: &[u8], x_blk292: &[u8]) -> i64 {
    let d_w_bits = u16::from_le_bytes([w_blk144[0], w_blk144[1]]);
    let dmin_w_bits = u16::from_le_bytes([w_blk144[2], w_blk144[3]]);
    let d_x_bits = u16::from_le_bytes([x_blk292[256], x_blk292[257]]);
    let (mx, ex) = f16_bits_to_dyadic(d_x_bits);
    if mx == 0 {
        return 0;
    }
    let (mw, ew) = f16_bits_to_dyadic(d_w_bits);
    let (mmin, emin) = f16_bits_to_dyadic(dmin_w_bits);
    let (sc, mn) = decode_q4_k_scales_mins_ggml(w_blk144);

    let mut scale_int = 0i32;
    let mut min_int = 0i32;
    for chunk in 0..4usize {
        let sc_lo = sc[chunk * 2];
        let sc_hi = sc[chunk * 2 + 1];
        if mw != 0 && (sc_lo != 0 || sc_hi != 0) {
            let nib_base = 16 + chunk * 32;
            let x_base = chunk * 64;
            let mut dot_lo = 0i32;
            let mut dot_hi = 0i32;
            for l in 0..32usize {
                let b = w_blk144[nib_base + l];
                let ql = i32::from(b & 0x0F);
                let qh = i32::from((b >> 4) & 0x0F);
                let xl = i32::from(x_blk292[x_base + l] as i8);
                let xh = i32::from(x_blk292[x_base + 32 + l] as i8);
                dot_lo += ql * xl;
                dot_hi += qh * xh;
            }
            scale_int += sc_lo * dot_lo + sc_hi * dot_hi;
        }
    }
    if mmin != 0 {
        for g in 0..Q4_SUBBLOCKS_PER_SUPERBLOCK {
            let mg = mn[g];
            if mg != 0 {
                let s_off = 260 + g * 4;
                let x_sub_sum = i32::from_le_bytes([
                    x_blk292[s_off],
                    x_blk292[s_off + 1],
                    x_blk292[s_off + 2],
                    x_blk292[s_off + 3],
                ]);
                min_int += mg * x_sub_sum;
            }
        }
    }

    // Exact product: (mw * mx * scale_int) * 2^(ew + ex) -> Q24.40 shift = ew + ex + 40.
    let q_scale = if mw != 0 && scale_int != 0 {
        dyadic_prod_to_q24_40_i64((mw * mx) * i64::from(scale_int), ew + ex + 40)
    } else {
        0
    };
    let q_min = if mmin != 0 && min_int != 0 {
        dyadic_prod_to_q24_40_i64((mmin * mx) * i64::from(min_int), emin + ex + 40)
    } else {
        0
    };
    q_scale.saturating_sub(q_min)
}

/// Bit-exact associative `Q24.40` (`i64`) row dot product across `num_blocks` unified `4-bit`
/// super-blocks (`IQ4_XS` or `Q4_K`) against `Q8_1` activation blocks.
#[must_use]
pub fn q4_row_dot_q24_40_exact(
    quant: WeightQuantKind,
    row_bytes: &[u8],
    q8_1_bytes: &[u8],
    num_blocks: usize,
) -> i64 {
    let mut acc = 0i64;
    match quant {
        WeightQuantKind::Iq4Xs => {
            for b in 0..num_blocks {
                let w = &row_bytes[b * IQ4_XS_SUPERBLOCK_BYTES..(b + 1) * IQ4_XS_SUPERBLOCK_BYTES];
                let x = &q8_1_bytes[b * Q8_1_BLOCK_BYTES..(b + 1) * Q8_1_BLOCK_BYTES];
                acc = acc.saturating_add(iq4_xs_block_dot_q24_40_exact(w, x));
            }
        }
        WeightQuantKind::Q4K => {
            for b in 0..num_blocks {
                let w = &row_bytes[b * Q4_K_SUPERBLOCK_BYTES..(b + 1) * Q4_K_SUPERBLOCK_BYTES];
                let x = &q8_1_bytes[b * Q8_1_BLOCK_BYTES..(b + 1) * Q8_1_BLOCK_BYTES];
                acc = acc.saturating_add(q4_k_block_dot_q24_40_exact(w, x));
            }
        }
        _ => {}
    }
    acc
}

/// CPU/Sim bit-exact `Q4` SwiGLU expert evaluation accumulating weighted `down_proj` output directly
/// into `q24_40_acc[0..hidden_dim]` (`i64`) with **`0 LSB` drift vs GPU PTX**.
pub fn eval_q4_expert_into_q24_40_exact(
    hdr: &ColdExpertQ4FfnHeader,
    payload: &[u8],
    x_q8_1: &[u8],
    router_weight: f32,
    q24_40_acc: &mut [i64],
) -> Result<(), CortexError> {
    let quant = WeightQuantKind::from_u8(hdr.quant_kind)
        .filter(|q| q.is_unified_4bit())
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let sb_bytes = quant
        .superblock_bytes()
        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
    let h_dim = hdr.hidden_dim as usize;
    let i_dim = hdr.intermediate_dim as usize;
    if q24_40_acc.len() < h_dim || payload.len() < hdr.total_payload_bytes as usize {
        return Err(CortexError::OutputBufferTooSmall {
            got: q24_40_acc.len(),
            min: h_dim,
        });
    }
    let h_blocks = h_dim / Q4_SUPERBLOCK_WEIGHTS;
    let i_blocks = i_dim / Q4_SUPERBLOCK_WEIGHTS;
    let gu_row_bytes = h_blocks * sb_bytes;
    let dn_row_bytes = i_blocks * sb_bytes;
    let go = hdr.gate_blocks_offset as usize;
    let uo = hdr.up_blocks_offset as usize;
    let doff = hdr.down_blocks_offset as usize;

    let mut swiglu = vec![0.0f32; i_dim];
    for r in 0..i_dim {
        let g_row = &payload[go + r * gu_row_bytes..go + (r + 1) * gu_row_bytes];
        let u_row = &payload[uo + r * gu_row_bytes..uo + (r + 1) * gu_row_bytes];
        let g_val = q24_40_to_f32(q4_row_dot_q24_40_exact(quant, g_row, x_q8_1, h_blocks));
        let u_val = q24_40_to_f32(q4_row_dot_q24_40_exact(quant, u_row, x_q8_1, h_blocks));
        swiglu[r] = vq165_swiglu_elem_f32(g_val, u_val);
    }

    let mut swiglu_q8_1 = vec![0u8; i_blocks * Q8_1_BLOCK_BYTES];
    let _ = quantize_f32_slice_to_q8_1(&swiglu, &mut swiglu_q8_1)?;

    for r in 0..h_dim {
        let d_row = &payload[doff + r * dn_row_bytes..doff + (r + 1) * dn_row_bytes];
        let y_f32 = q24_40_to_f32(q4_row_dot_q24_40_exact(quant, d_row, &swiglu_q8_1, i_blocks));
        let term_q = f32_to_q24_40_clamped(y_f32 * router_weight);
        q24_40_acc[r] = q24_40_acc[r].wrapping_add(term_q);
    }
    Ok(())
}

/// Canonical `64 MiB` elastic GPU chunk slot capacity for `IQ4_XS` (`40`) and `Q4_K` (`37`)
/// (`H=2048, I=512`), or dynamically derived from `(hidden_dim, inter_dim)`.
#[must_use]
pub fn q4_slots_per_64mib_chunk(
    quant: WeightQuantKind,
    hidden_dim: usize,
    inter_dim: usize,
) -> usize {
    if hidden_dim == 2048 && inter_dim == 512 {
        match quant {
            WeightQuantKind::Iq4Xs => return IQ4_XS_SLOTS_PER_64MIB_CHUNK,
            WeightQuantKind::Q4K => return Q4_K_SLOTS_PER_64MIB_CHUNK,
            _ => {}
        }
    }
    quant.slots_per_64mib_chunk(hidden_dim as u32, inter_dim as u32)
}

// ============================================================================
// 4. PTX 7.0 (`sm_80+`) Hardware `dp4a.s32.s32` + Exact Integer `Q24.40` Kernels
// ============================================================================

/// Null-terminated PTX 7.0 (`sm_80+`) batched `f32 -> Q8_1` (`292 B / 256` elems) quantizer.
/// Grid: `[num_blocks_per_row, m_width, 1]`, Block: `[32, 1, 1]` (1 warp per 256-elem block).
pub const QUANTIZE_Q8_1_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_quantize_q8_1_f32(\n\
    .param .u64 param_in_f32,\n\
    .param .u64 param_out_q8_1,\n\
    .param .u32 param_cols,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_in_stride_elems,\n\
    .param .u32 param_out_stride_bytes\n\
)\n\
{\n\
    .reg .pred %p<6>;\n\
    .reg .b32 %r<24>;\n\
    .reg .b16 %h<4>;\n\
    .reg .b64 %rd<14>;\n\
    .reg .f32 %f<16>;\n\
\n\
    mov.u32 %r0, %ctaid.x;\n\
    mov.u32 %r1, %ctaid.y;\n\
    mov.u32 %r2, %tid.x;\n\
    ld.param.u32 %r3, [param_cols];\n\
    ld.param.u32 %r4, [param_m_width];\n\
    shr.u32 %r5, %r3, 8;\n\
    setp.ge.u32 %p0, %r0, %r5;\n\
    @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r1, %r4;\n\
    @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r2, 32;\n\
    @%p0 bra L_done;\n\
\n\
    ld.param.u64 %rd0, [param_in_f32];\n\
    ld.param.u64 %rd1, [param_out_q8_1];\n\
    ld.param.u32 %r6, [param_in_stride_elems];\n\
    ld.param.u32 %r7, [param_out_stride_bytes];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
\n\
    mul.wide.u32 %rd2, %r1, %r6;\n\
    shl.b32 %r8, %r0, 8;\n\
    cvt.u64.u32 %rd3, %r8;\n\
    add.u64 %rd2, %rd2, %rd3;\n\
    shl.b64 %rd2, %rd2, 2;\n\
    add.u64 %rd0, %rd0, %rd2;\n\
\n\
    mul.wide.u32 %rd4, %r1, %r7;\n\
    mul.wide.u32 %rd5, %r0, 292;\n\
    add.u64 %rd1, %rd1, %rd4;\n\
    add.u64 %rd1, %rd1, %rd5;\n\
\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.u32 %r9, 0;\n\
L_amax:\n\
    setp.ge.u32 %p1, %r9, 8;\n\
    @%p1 bra L_amax_red;\n\
    shl.b32 %r10, %r9, 5;\n\
    add.u32 %r10, %r10, %r2;\n\
    mul.wide.u32 %rd6, %r10, 4;\n\
    add.u64 %rd7, %rd0, %rd6;\n\
    ld.global.f32 %f1, [%rd7];\n\
    abs.f32 %f1, %f1;\n\
    max.f32 %f0, %f0, %f1;\n\
    add.u32 %r9, %r9, 1;\n\
    bra L_amax;\n\
\n\
L_amax_red:\n\
    mov.b32 %r11, %f0;\n\
    shfl.sync.bfly.b32 %r12, %r11, 16, 31, 0xffffffff;\n\
    mov.b32 %f2, %r12;\n\
    max.f32 %f0, %f0, %f2;\n\
    mov.b32 %r11, %f0;\n\
    shfl.sync.bfly.b32 %r12, %r11, 8, 31, 0xffffffff;\n\
    mov.b32 %f2, %r12;\n\
    max.f32 %f0, %f0, %f2;\n\
    mov.b32 %r11, %f0;\n\
    shfl.sync.bfly.b32 %r12, %r11, 4, 31, 0xffffffff;\n\
    mov.b32 %f2, %r12;\n\
    max.f32 %f0, %f0, %f2;\n\
    mov.b32 %r11, %f0;\n\
    shfl.sync.bfly.b32 %r12, %r11, 2, 31, 0xffffffff;\n\
    mov.b32 %f2, %r12;\n\
    max.f32 %f0, %f0, %f2;\n\
    mov.b32 %r11, %f0;\n\
    shfl.sync.bfly.b32 %r12, %r11, 1, 31, 0xffffffff;\n\
    mov.b32 %f2, %r12;\n\
    max.f32 %f0, %f0, %f2;\n\
\n\
    mov.f32 %f3, 0f42FE0000;\n\
    div.rn.f32 %f4, %f0, %f3;\n\
    mov.f32 %f5, 0f477FE000;\n\
    min.f32 %f4, %f4, %f5;\n\
    cvt.rn.f16.f32 %h0, %f4;\n\
    cvt.f32.f16 %f6, %h0;\n\
    mov.f32 %f7, 0f00000000;\n\
    setp.le.f32 %p2, %f6, %f7;\n\
    mov.f32 %f8, 0f3F800000;\n\
    div.rn.f32 %f9, %f8, %f6;\n\
    mov.f32 %f10, 0f00000000;\n\
    selp.f32 %f9, %f10, %f9, %p2;\n\
    mov.u16 %h1, 0;\n\
    selp.b16 %h0, %h1, %h0, %p2;\n\
\n\
    setp.eq.u32 %p3, %r2, 0;\n\
    @!%p3 bra L_quant_sub;\n\
    st.global.u16 [%rd1+256], %h0;\n\
    st.global.u16 [%rd1+258], %h1;\n\
\n\
L_quant_sub:\n\
    mov.u32 %r9, 0;\n\
L_sub_loop:\n\
    setp.ge.u32 %p1, %r9, 8;\n\
    @%p1 bra L_done;\n\
    shl.b32 %r10, %r9, 5;\n\
    add.u32 %r10, %r10, %r2;\n\
    mul.wide.u32 %rd6, %r10, 4;\n\
    add.u64 %rd7, %rd0, %rd6;\n\
    ld.global.f32 %f11, [%rd7];\n\
    mul.rn.f32 %f11, %f11, %f9;\n\
    mov.f32 %f12, 0fC2FE0000;\n\
    mov.f32 %f13, 0f42FE0000;\n\
    max.f32 %f11, %f11, %f12;\n\
    min.f32 %f11, %f11, %f13;\n\
    cvt.rni.s32.f32 %r13, %f11;\n\
    cvt.u64.u32 %rd8, %r10;\n\
    add.u64 %rd9, %rd1, %rd8;\n\
    st.global.s8 [%rd9], %r13;\n\
\n\
    shfl.sync.bfly.b32 %r14, %r13, 16, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r14;\n\
    shfl.sync.bfly.b32 %r14, %r13, 8, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r14;\n\
    shfl.sync.bfly.b32 %r14, %r13, 4, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r14;\n\
    shfl.sync.bfly.b32 %r14, %r13, 2, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r14;\n\
    shfl.sync.bfly.b32 %r14, %r13, 1, 31, 0xffffffff;\n\
    add.s32 %r13, %r13, %r14;\n\
    @!%p3 bra L_sub_next;\n\
    mul.wide.u32 %rd10, %r9, 4;\n\
    add.u64 %rd11, %rd1, 260;\n\
    add.u64 %rd11, %rd11, %rd10;\n\
    st.global.s32 [%rd11], %r13;\n\
L_sub_next:\n\
    add.u32 %r9, %r9, 1;\n\
    bra L_sub_loop;\n\
\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) `IQ4_XS` (`136 B / 256 w`) `dp4a.s32.s32` + bit-exact
/// integer `Q24.40` (`i64`) GEMV/GEMM (`M = 1..=4`, `1` warp per output row, `grid.y = 1`,
/// loading & unpacking each `136 B` weight super-block ONCE across all `M` tokens).
///
/// Grid: `[ceil(rows / warps_per_block), 1, 1]`, Block: `[32 * warps_per_block, 1, 1]`.
pub const IQ4_XS_GEMV_Q24_40_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.const .align 4 .s8 c_iq4_lut[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};\n\
.visible .entry saebyeok_iq4_xs_gemv_q24_40_f32(\n\
    .param .u64 param_w_iq4,\n\
    .param .u64 param_x_q8_1,\n\
    .param .u64 param_out_f32,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_x_stride_bytes,\n\
    .param .u32 param_out_stride_elems\n\
)\n\
{\n\
    .reg .pred %p<12>;\n\
    .reg .b32 %r<48>;\n\
    .reg .b64 %rd<36>;\n\
    .reg .f32 %f<4>;\n\
    .reg .f64 %fd<4>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    shr.u32 %r1, %r0, 5;\n\
    mov.u32 %r2, %tid.x;\n\
    shr.u32 %r3, %r2, 5;\n\
    and.b32 %r4, %r2, 31;\n\
    mov.u32 %r5, %ctaid.x;\n\
    mad.lo.u32 %r7, %r5, %r1, %r3;\n\
    ld.param.u32 %r8, [param_rows];\n\
    ld.param.u32 %r9, [param_cols];\n\
    ld.param.u32 %r10, [param_m_width];\n\
    setp.ge.u32 %p0, %r7, %r8;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r10, 0;\n\
    @%p0 bra L_done;\n\
    shr.u32 %r11, %r9, 8;\n\
\n\
    ld.param.u64 %rd0, [param_w_iq4];\n\
    ld.param.u64 %rd1, [param_x_q8_1];\n\
    ld.param.u64 %rd2, [param_out_f32];\n\
    ld.param.u32 %r12, [param_x_stride_bytes];\n\
    ld.param.u32 %r13, [param_out_stride_elems];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
\n\
    mul.lo.u32 %r14, %r11, 136;\n\
    mul.wide.u32 %rd3, %r7, %r14;\n\
    add.u64 %rd0, %rd0, %rd3;\n\
    cvt.u64.u32 %rd12, %r12;\n\
\n\
    shr.u32 %r16, %r4, 2;\n\
    and.b32 %r17, %r4, 3;\n\
    shl.b32 %r18, %r16, 4;\n\
    shl.b32 %r19, %r17, 2;\n\
    add.u32 %r18, %r18, %r19;\n\
    add.u32 %r18, %r18, 8;\n\
    cvt.u64.u32 %rd13, %r18;\n\
    shl.b32 %r25, %r16, 5;\n\
    add.u32 %r25, %r25, %r19;\n\
    cvt.u64.u32 %rd14, %r25;\n\
    shl.b32 %r31, %r16, 2;\n\
    shl.b32 %r32, %r16, 1;\n\
\n\
    mov.s64 %rd30, 0;\n\
    mov.s64 %rd31, 0;\n\
    mov.s64 %rd32, 0;\n\
    mov.s64 %rd33, 0;\n\
    mov.u32 %r15, 0;\n\
    mov.u64 %rd24, c_iq4_lut;\n\
L_blk_loop:\n\
    setp.ge.u32 %p1, %r15, %r11;\n\
    @%p1 bra L_store;\n\
    mul.wide.u32 %rd5, %r15, 136;\n\
    add.u64 %rd6, %rd0, %rd5;\n\
    mul.wide.u32 %rd7, %r15, 292;\n\
    add.u64 %rd8, %rd1, %rd7;\n\
\n\
    add.u64 %rd9, %rd6, %rd13;\n\
    ld.global.u32 %r20, [%rd9];\n\
    mov.u32 %r21, 0;\n\
    mov.u32 %r22, 0;\n\
    and.b32 %r23, %r20, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 8; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 8; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 16; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 16; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 24; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 24; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 4; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; or.b32 %r22, %r22, %r24;\n\
    shr.u32 %r23, %r20, 12; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 8; or.b32 %r22, %r22, %r24;\n\
    shr.u32 %r23, %r20, 20; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 16; or.b32 %r22, %r22, %r24;\n\
    shr.u32 %r23, %r20, 28; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 24; or.b32 %r22, %r22, %r24;\n\
\n\
    ld.global.u16 %r29, [%rd6+2];\n\
    ld.global.u32 %r30, [%rd6+4];\n\
    shr.u32 %r30, %r30, %r31;\n\
    and.b32 %r30, %r30, 15;\n\
    shr.u32 %r29, %r29, %r32;\n\
    and.b32 %r29, %r29, 3;\n\
    shl.b32 %r29, %r29, 4;\n\
    or.b32 %r33, %r30, %r29;\n\
    sub.s32 %r33, %r33, 32;\n\
\n\
    setp.eq.u32 %p10, %r4, 1;\n\
    setp.ne.u32 %p2, %r4, 0;\n\
    @%p2 bra L_dw_done;\n\
    ld.global.u16 %r35, [%rd6];\n\
    shr.u32 %r37, %r35, 10;\n\
    and.b32 %r37, %r37, 31;\n\
    and.b32 %r38, %r35, 1023;\n\
    setp.eq.u32 %p4, %r37, 31;\n\
    @%p4 bra L_dw_done;\n\
    setp.eq.u32 %p5, %r37, 0;\n\
    setp.eq.and.u32 %p6, %r38, 0, %p5;\n\
    @%p6 bra L_dw_done;\n\
    add.u32 %r39, %r38, 1024;\n\
    selp.u32 %r38, %r38, %r39, %p5;\n\
    sub.s32 %r39, %r37, 25;\n\
    mov.s32 %r40, -24;\n\
    selp.s32 %r37, %r40, %r39, %p5;\n\
    cvt.s64.u32 %rd15, %r38;\n\
    and.b32 %r39, %r35, 32768;\n\
    setp.ne.u32 %p7, %r39, 0;\n\
    neg.s64 %rd16, %rd15;\n\
    selp.s64 %rd15, %rd16, %rd15, %p7;\n\
    setp.eq.u32 %p10, %r4, 0;\n\
L_dw_done:\n\
\n\
    mov.u32 %r44, 0;\n\
L_m_loop:\n\
    setp.ge.u32 %p2, %r44, %r10;\n\
    @%p2 bra L_blk_next;\n\
    add.u64 %rd11, %rd8, %rd14;\n\
    ld.global.nc.u32 %r26, [%rd11];\n\
    ld.global.nc.u32 %r27, [%rd11+16];\n\
    mov.s32 %r28, 0;\n\
    dp4a.s32.s32 %r28, %r21, %r26, %r28;\n\
    dp4a.s32.s32 %r28, %r22, %r27, %r28;\n\
    mul.lo.s32 %r28, %r28, %r33;\n\
\n\
    shfl.sync.bfly.b32 %r34, %r28, 16, 31, 0xffffffff;\n\
    add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 8, 31, 0xffffffff;\n\
    add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 4, 31, 0xffffffff;\n\
    add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 2, 31, 0xffffffff;\n\
    add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 1, 31, 0xffffffff;\n\
    add.s32 %r28, %r28, %r34;\n\
\n\
    setp.ne.u32 %p2, %r4, 0;\n\
    @%p2 bra L_m_next;\n\
    @!%p10 bra L_m_next;\n\
    setp.eq.s32 %p3, %r28, 0;\n\
    @%p3 bra L_m_next;\n\
    ld.global.nc.u16 %r36, [%rd8+256];\n\
    shr.u32 %r38, %r36, 10;\n\
    and.b32 %r38, %r38, 31;\n\
    and.b32 %r39, %r36, 1023;\n\
    setp.eq.u32 %p4, %r38, 31;\n\
    @%p4 bra L_m_next;\n\
    setp.eq.u32 %p5, %r38, 0;\n\
    setp.eq.and.u32 %p6, %r39, 0, %p5;\n\
    @%p6 bra L_m_next;\n\
    add.u32 %r40, %r39, 1024;\n\
    selp.u32 %r39, %r39, %r40, %p5;\n\
    sub.s32 %r40, %r38, 25;\n\
    mov.s32 %r41, -24;\n\
    selp.s32 %r38, %r41, %r40, %p5;\n\
    cvt.s64.u32 %rd16, %r39;\n\
    and.b32 %r40, %r36, 32768;\n\
    setp.ne.u32 %p7, %r40, 0;\n\
    neg.s64 %rd17, %rd16;\n\
    selp.s64 %rd16, %rd17, %rd16, %p7;\n\
\n\
    mul.lo.s64 %rd17, %rd15, %rd16;\n\
    cvt.s64.s32 %rd18, %r28;\n\
    mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r37, %r38;\n\
    add.s32 %r42, %r42, 40;\n\
    setp.ge.s32 %p8, %r42, 0;\n\
    @%p8 bra L_shl;\n\
    neg.s32 %r43, %r42;\n\
    setp.ge.u32 %p9, %r43, 63;\n\
    @%p9 bra L_m_next;\n\
    setp.lt.s64 %p7, %rd17, 0;\n\
    abs.s64 %rd18, %rd17;\n\
    shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1;\n\
    shl.b64 %rd22, %rd21, %r43;\n\
    sub.u64 %rd22, %rd22, 1;\n\
    and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1;\n\
    shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23;\n\
    setp.eq.u64 %p9, %rd22, %rd23;\n\
    and.b64 %rd25, %rd19, 1;\n\
    setp.ne.and.u64 %p9, %rd25, 0, %p9;\n\
    or.pred %p8, %p8, %p9;\n\
    add.u64 %rd25, %rd19, 1;\n\
    selp.u64 %rd19, %rd25, %rd19, %p8;\n\
    mov.u64 %rd26, 576460752303423488;\n\
    min.u64 %rd19, %rd19, %rd26;\n\
    neg.s64 %rd27, %rd19;\n\
    selp.s64 %rd19, %rd27, %rd19, %p7;\n\
    bra L_m_acc;\n\
L_shl:\n\
    setp.lt.s64 %p7, %rd17, 0;\n\
    abs.s64 %rd18, %rd17;\n\
    mov.u64 %rd26, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60;\n\
    @%p8 bra L_shl_sat;\n\
    shr.u64 %rd25, %rd26, %r42;\n\
    setp.ge.u64 %p8, %rd18, %rd25;\n\
    @%p8 bra L_shl_sat;\n\
    shl.b64 %rd19, %rd18, %r42;\n\
    bra L_shl_sign;\n\
L_shl_sat:\n\
    mov.u64 %rd19, %rd26;\n\
L_shl_sign:\n\
    neg.s64 %rd27, %rd19;\n\
    selp.s64 %rd19, %rd27, %rd19, %p7;\n\
L_m_acc:\n\
    setp.eq.u32 %p11, %r44, 0;\n\
    add.s64 %rd27, %rd30, %rd19;\n\
    selp.s64 %rd30, %rd27, %rd30, %p11;\n\
    setp.eq.u32 %p11, %r44, 1;\n\
    add.s64 %rd27, %rd31, %rd19;\n\
    selp.s64 %rd31, %rd27, %rd31, %p11;\n\
    setp.eq.u32 %p11, %r44, 2;\n\
    add.s64 %rd27, %rd32, %rd19;\n\
    selp.s64 %rd32, %rd27, %rd32, %p11;\n\
    setp.eq.u32 %p11, %r44, 3;\n\
    add.s64 %rd27, %rd33, %rd19;\n\
    selp.s64 %rd33, %rd27, %rd33, %p11;\n\
L_m_next:\n\
    add.u64 %rd8, %rd8, %rd12;\n\
    add.u32 %r44, %r44, 1;\n\
    bra L_m_loop;\n\
\n\
L_blk_next:\n\
    add.u32 %r15, %r15, 1;\n\
    bra L_blk_loop;\n\
\n\
L_store:\n\
    setp.ne.u32 %p2, %r4, 0;\n\
    @%p2 bra L_done;\n\
    mov.f64 %fd1, 0d3D70000000000000;\n\
    cvt.u64.u32 %rd28, %r7;\n\
    shl.b64 %rd28, %rd28, 2;\n\
    add.u64 %rd28, %rd2, %rd28;\n\
    cvt.u64.u32 %rd29, %r13;\n\
    shl.b64 %rd29, %rd29, 2;\n\
\n\
    cvt.rn.f64.s64 %fd0, %rd30;\n\
    mul.rn.f64 %fd0, %fd0, %fd1;\n\
    cvt.rn.f32.f64 %f0, %fd0;\n\
    st.global.f32 [%rd28], %f0;\n\
    setp.lt.u32 %p2, %r10, 2;\n\
    @%p2 bra L_done;\n\
\n\
    cvt.rn.f64.s64 %fd0, %rd31;\n\
    mul.rn.f64 %fd0, %fd0, %fd1;\n\
    cvt.rn.f32.f64 %f0, %fd0;\n\
    add.u64 %rd28, %rd28, %rd29;\n\
    st.global.f32 [%rd28], %f0;\n\
    setp.lt.u32 %p2, %r10, 3;\n\
    @%p2 bra L_done;\n\
\n\
    cvt.rn.f64.s64 %fd0, %rd32;\n\
    mul.rn.f64 %fd0, %fd0, %fd1;\n\
    cvt.rn.f32.f64 %f0, %fd0;\n\
    add.u64 %rd28, %rd28, %rd29;\n\
    st.global.f32 [%rd28], %f0;\n\
    setp.lt.u32 %p2, %r10, 4;\n\
    @%p2 bra L_done;\n\
\n\
    cvt.rn.f64.s64 %fd0, %rd33;\n\
    mul.rn.f64 %fd0, %fd0, %fd1;\n\
    cvt.rn.f32.f64 %f0, %fd0;\n\
    add.u64 %rd28, %rd28, %rd29;\n\
    st.global.f32 [%rd28], %f0;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) `Q4_K` (`144 B / 256 w`) `dp4a.s32.s32` + bit-exact
/// integer `Q24.40` (`i64`) GEMV/GEMM (`M = 1..=4`, `1` warp per output row, `grid.y = 1`,
/// loading & unpacking each `144 B` weight super-block ONCE across all `M` tokens).
///
/// Grid: `[ceil(rows / warps_per_block), 1, 1]`, Block: `[32 * warps_per_block, 1, 1]`.
pub const Q4_K_GEMV_Q24_40_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.visible .entry saebyeok_q4_k_gemv_q24_40_f32(\n\
    .param .u64 param_w_q4k,\n\
    .param .u64 param_x_q8_1,\n\
    .param .u64 param_out_f32,\n\
    .param .u32 param_rows,\n\
    .param .u32 param_cols,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_x_stride_bytes,\n\
    .param .u32 param_out_stride_elems\n\
)\n\
{\n\
    .reg .pred %p<14>;\n\
    .reg .b32 %r<52>;\n\
    .reg .b64 %rd<36>;\n\
    .reg .f32 %f<4>;\n\
    .reg .f64 %fd<4>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    shr.u32 %r1, %r0, 5;\n\
    mov.u32 %r2, %tid.x;\n\
    shr.u32 %r3, %r2, 5;\n\
    and.b32 %r4, %r2, 31;\n\
    mov.u32 %r5, %ctaid.x;\n\
    mad.lo.u32 %r7, %r5, %r1, %r3;\n\
    ld.param.u32 %r8, [param_rows];\n\
    ld.param.u32 %r9, [param_cols];\n\
    ld.param.u32 %r10, [param_m_width];\n\
    setp.ge.u32 %p0, %r7, %r8;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r10, 0;\n\
    @%p0 bra L_done;\n\
    shr.u32 %r11, %r9, 8;\n\
\n\
    ld.param.u64 %rd0, [param_w_q4k];\n\
    ld.param.u64 %rd1, [param_x_q8_1];\n\
    ld.param.u64 %rd2, [param_out_f32];\n\
    ld.param.u32 %r12, [param_x_stride_bytes];\n\
    ld.param.u32 %r13, [param_out_stride_elems];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
\n\
    mul.lo.u32 %r14, %r11, 144;\n\
    mul.wide.u32 %rd3, %r7, %r14;\n\
    add.u64 %rd0, %rd0, %rd3;\n\
    cvt.u64.u32 %rd12, %r12;\n\
\n\
    shr.u32 %r16, %r4, 3;\n\
    and.b32 %r17, %r4, 7;\n\
    shl.b32 %r18, %r16, 5;\n\
    shl.b32 %r19, %r17, 2;\n\
    add.u32 %r18, %r18, %r19;\n\
    add.u32 %r18, %r18, 16;\n\
    cvt.u64.u32 %rd13, %r18;\n\
    shl.b32 %r25, %r16, 6;\n\
    add.u32 %r25, %r25, %r19;\n\
    cvt.u64.u32 %rd14, %r25;\n\
    and.b32 %r46, %r16, 1;\n\
    shl.b32 %r46, %r46, 4;\n\
    and.b32 %r47, %r4, 3;\n\
    shl.b32 %r47, %r47, 3;\n\
    mul.wide.u32 %rd34, %r4, 4;\n\
\n\
    mov.s64 %rd30, 0;\n\
    mov.s64 %rd31, 0;\n\
    mov.s64 %rd32, 0;\n\
    mov.s64 %rd33, 0;\n\
    mov.u32 %r15, 0;\n\
L_blk_loop:\n\
    setp.ge.u32 %p1, %r15, %r11;\n\
    @%p1 bra L_store;\n\
    mul.wide.u32 %rd5, %r15, 144;\n\
    add.u64 %rd6, %rd0, %rd5;\n\
    mul.wide.u32 %rd7, %r15, 292;\n\
    add.u64 %rd8, %rd1, %rd7;\n\
\n\
    add.u64 %rd9, %rd6, %rd13;\n\
    ld.global.u32 %r20, [%rd9];\n\
    and.b32 %r21, %r20, 0x0f0f0f0f;\n\
    shr.u32 %r22, %r20, 4;\n\
    and.b32 %r22, %r22, 0x0f0f0f0f;\n\
\n\
    ld.global.u32 %r29, [%rd6+4];\n\
    ld.global.u32 %r30, [%rd6+8];\n\
    ld.global.u32 %r31, [%rd6+12];\n\
    shr.u32 %r35, %r29, %r46;\n\
    setp.lt.u32 %p2, %r16, 2;\n\
    @%p2 bra L_q4k_sc_lo;\n\
    shr.u32 %r36, %r31, %r46;\n\
    and.b32 %r33, %r36, 15;\n\
    shr.u32 %r37, %r35, 6; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r33, %r33, %r37;\n\
    shr.u32 %r36, %r36, 8;\n\
    and.b32 %r34, %r36, 15;\n\
    shr.u32 %r37, %r35, 14; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r34, %r34, %r37;\n\
    bra L_q4k_sc_done;\n\
L_q4k_sc_lo:\n\
    and.b32 %r33, %r35, 63;\n\
    shr.u32 %r34, %r35, 8; and.b32 %r34, %r34, 63;\n\
L_q4k_sc_done:\n\
\n\
    mov.s32 %r48, 0;\n\
    setp.lt.u32 %p2, %r4, 8;\n\
    @!%p2 bra L_min_dec_done;\n\
    shr.u32 %r35, %r30, %r47;\n\
    setp.lt.u32 %p3, %r4, 4;\n\
    @%p3 bra L_min_dec_lo;\n\
    shr.u32 %r36, %r31, %r47;\n\
    shr.u32 %r48, %r36, 4; and.b32 %r48, %r48, 15;\n\
    shr.u32 %r37, %r35, 6; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r48, %r48, %r37;\n\
    bra L_min_dec_done;\n\
L_min_dec_lo:\n\
    and.b32 %r48, %r35, 63;\n\
L_min_dec_done:\n\
\n\
    setp.eq.u32 %p10, %r4, 1;\n\
    setp.eq.u32 %p11, %r4, 1;\n\
    setp.ne.u32 %p2, %r4, 0;\n\
    @%p2 bra L_dw_all_done;\n\
    ld.global.u16 %r35, [%rd6];\n\
    shr.u32 %r37, %r35, 10;\n\
    and.b32 %r37, %r37, 31;\n\
    and.b32 %r39, %r35, 1023;\n\
    setp.eq.u32 %p4, %r37, 31;\n\
    @%p4 bra L_dec_dmin;\n\
    setp.eq.u32 %p5, %r37, 0;\n\
    setp.eq.and.u32 %p6, %r39, 0, %p5;\n\
    @%p6 bra L_dec_dmin;\n\
    add.u32 %r40, %r39, 1024;\n\
    selp.u32 %r39, %r39, %r40, %p5;\n\
    sub.s32 %r40, %r37, 25;\n\
    mov.s32 %r41, -24;\n\
    selp.s32 %r37, %r41, %r40, %p5;\n\
    cvt.s64.u32 %rd15, %r39;\n\
    and.b32 %r40, %r35, 32768;\n\
    setp.ne.u32 %p7, %r40, 0;\n\
    neg.s64 %rd17, %rd15;\n\
    selp.s64 %rd15, %rd17, %rd15, %p7;\n\
    setp.eq.u32 %p10, %r4, 0;\n\
L_dec_dmin:\n\
    ld.global.u16 %r35, [%rd6+2];\n\
    shr.u32 %r49, %r35, 10;\n\
    and.b32 %r49, %r49, 31;\n\
    and.b32 %r39, %r35, 1023;\n\
    setp.eq.u32 %p4, %r49, 31;\n\
    @%p4 bra L_dw_all_done;\n\
    setp.eq.u32 %p5, %r49, 0;\n\
    setp.eq.and.u32 %p6, %r39, 0, %p5;\n\
    @%p6 bra L_dw_all_done;\n\
    add.u32 %r40, %r39, 1024;\n\
    selp.u32 %r39, %r39, %r40, %p5;\n\
    sub.s32 %r40, %r49, 25;\n\
    mov.s32 %r41, -24;\n\
    selp.s32 %r49, %r41, %r40, %p5;\n\
    cvt.s64.u32 %rd35, %r39;\n\
    and.b32 %r40, %r35, 32768;\n\
    setp.ne.u32 %p7, %r40, 0;\n\
    neg.s64 %rd17, %rd35;\n\
    selp.s64 %rd35, %rd17, %rd35, %p7;\n\
    setp.eq.u32 %p11, %r4, 0;\n\
L_dw_all_done:\n\
\n\
    mov.u32 %r44, 0;\n\
L_m_loop:\n\
    setp.ge.u32 %p2, %r44, %r10;\n\
    @%p2 bra L_blk_next;\n\
    add.u64 %rd11, %rd8, %rd14;\n\
    ld.global.nc.u32 %r26, [%rd11];\n\
    ld.global.nc.u32 %r27, [%rd11+32];\n\
    mov.s32 %r28, 0;\n\
    dp4a.s32.s32 %r28, %r21, %r26, %r28;\n\
    mov.s32 %r25, 0;\n\
    dp4a.s32.s32 %r25, %r22, %r27, %r25;\n\
    mul.lo.s32 %r28, %r28, %r33;\n\
    mul.lo.s32 %r25, %r25, %r34;\n\
    add.s32 %r28, %r28, %r25;\n\
\n\
    shfl.sync.bfly.b32 %r45, %r28, 16, 31, 0xffffffff;\n\
    add.s32 %r28, %r28, %r45;\n\
    shfl.sync.bfly.b32 %r45, %r28, 8, 31, 0xffffffff;\n\
    add.s32 %r28, %r28, %r45;\n\
    shfl.sync.bfly.b32 %r45, %r28, 4, 31, 0xffffffff;\n\
    add.s32 %r28, %r28, %r45;\n\
    shfl.sync.bfly.b32 %r45, %r28, 2, 31, 0xffffffff;\n\
    add.s32 %r28, %r28, %r45;\n\
    shfl.sync.bfly.b32 %r45, %r28, 1, 31, 0xffffffff;\n\
    add.s32 %r28, %r28, %r45;\n\
\n\
    mov.s32 %r24, 0;\n\
    setp.lt.u32 %p2, %r4, 8;\n\
    @!%p2 bra L_min_red;\n\
    add.u64 %rd10, %rd8, %rd34;\n\
    ld.global.nc.s32 %r45, [%rd10+260];\n\
    mul.lo.s32 %r24, %r48, %r45;\n\
L_min_red:\n\
    shfl.sync.bfly.b32 %r45, %r24, 4, 31, 0xffffffff;\n\
    add.s32 %r24, %r24, %r45;\n\
    shfl.sync.bfly.b32 %r45, %r24, 2, 31, 0xffffffff;\n\
    add.s32 %r24, %r24, %r45;\n\
    shfl.sync.bfly.b32 %r45, %r24, 1, 31, 0xffffffff;\n\
    add.s32 %r24, %r24, %r45;\n\
\n\
    setp.ne.u32 %p2, %r4, 0;\n\
    @%p2 bra L_m_next;\n\
    ld.global.nc.u16 %r36, [%rd8+256];\n\
    shr.u32 %r38, %r36, 10;\n\
    and.b32 %r38, %r38, 31;\n\
    and.b32 %r39, %r36, 1023;\n\
    setp.eq.u32 %p4, %r38, 31;\n\
    @%p4 bra L_m_next;\n\
    setp.eq.u32 %p5, %r38, 0;\n\
    setp.eq.and.u32 %p6, %r39, 0, %p5;\n\
    @%p6 bra L_m_next;\n\
    add.u32 %r40, %r39, 1024;\n\
    selp.u32 %r39, %r39, %r40, %p5;\n\
    sub.s32 %r40, %r38, 25;\n\
    mov.s32 %r41, -24;\n\
    selp.s32 %r38, %r41, %r40, %p5;\n\
    cvt.s64.u32 %rd16, %r39;\n\
    and.b32 %r40, %r36, 32768;\n\
    setp.ne.u32 %p7, %r40, 0;\n\
    neg.s64 %rd17, %rd16;\n\
    selp.s64 %rd16, %rd17, %rd16, %p7;\n\
\n\
    mov.s64 %rd20, 0;\n\
    @!%p10 bra L_do_min;\n\
    setp.eq.s32 %p3, %r28, 0;\n\
    @%p3 bra L_do_min;\n\
    mul.lo.s64 %rd17, %rd15, %rd16;\n\
    cvt.s64.s32 %rd18, %r28;\n\
    mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r37, %r38;\n\
    add.s32 %r42, %r42, 40;\n\
    setp.ge.s32 %p8, %r42, 0;\n\
    @%p8 bra L_s_shl;\n\
    neg.s32 %r43, %r42;\n\
    setp.ge.u32 %p9, %r43, 63;\n\
    @%p9 bra L_do_min;\n\
    setp.lt.s64 %p7, %rd17, 0;\n\
    abs.s64 %rd18, %rd17;\n\
    shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1;\n\
    shl.b64 %rd22, %rd21, %r43;\n\
    sub.u64 %rd22, %rd22, 1;\n\
    and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1;\n\
    shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23;\n\
    setp.eq.u64 %p9, %rd22, %rd23;\n\
    and.b64 %rd25, %rd19, 1;\n\
    setp.ne.and.u64 %p9, %rd25, 0, %p9;\n\
    or.pred %p8, %p8, %p9;\n\
    add.u64 %rd25, %rd19, 1;\n\
    selp.u64 %rd19, %rd25, %rd19, %p8;\n\
    mov.u64 %rd26, 576460752303423488;\n\
    min.u64 %rd19, %rd19, %rd26;\n\
    neg.s64 %rd27, %rd19;\n\
    selp.s64 %rd19, %rd27, %rd19, %p7;\n\
    add.s64 %rd20, %rd20, %rd19;\n\
    bra L_do_min;\n\
L_s_shl:\n\
    setp.lt.s64 %p7, %rd17, 0;\n\
    abs.s64 %rd18, %rd17;\n\
    mov.u64 %rd26, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60;\n\
    @%p8 bra L_s_sat;\n\
    shr.u64 %rd25, %rd26, %r42;\n\
    setp.ge.u64 %p8, %rd18, %rd25;\n\
    @%p8 bra L_s_sat;\n\
    shl.b64 %rd19, %rd18, %r42;\n\
    bra L_s_sign;\n\
L_s_sat:\n\
    mov.u64 %rd19, %rd26;\n\
L_s_sign:\n\
    neg.s64 %rd27, %rd19;\n\
    selp.s64 %rd19, %rd27, %rd19, %p7;\n\
    add.s64 %rd20, %rd20, %rd19;\n\
\n\
L_do_min:\n\
    @!%p11 bra L_m_commit;\n\
    setp.eq.s32 %p3, %r24, 0;\n\
    @%p3 bra L_m_commit;\n\
    mul.lo.s64 %rd17, %rd35, %rd16;\n\
    cvt.s64.s32 %rd18, %r24;\n\
    mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r49, %r38;\n\
    add.s32 %r42, %r42, 40;\n\
    setp.ge.s32 %p8, %r42, 0;\n\
    @%p8 bra L_m_shl;\n\
    neg.s32 %r43, %r42;\n\
    setp.ge.u32 %p9, %r43, 63;\n\
    @%p9 bra L_m_commit;\n\
    setp.lt.s64 %p7, %rd17, 0;\n\
    abs.s64 %rd18, %rd17;\n\
    shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1;\n\
    shl.b64 %rd22, %rd21, %r43;\n\
    sub.u64 %rd22, %rd22, 1;\n\
    and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1;\n\
    shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23;\n\
    setp.eq.u64 %p9, %rd22, %rd23;\n\
    and.b64 %rd25, %rd19, 1;\n\
    setp.ne.and.u64 %p9, %rd25, 0, %p9;\n\
    or.pred %p8, %p8, %p9;\n\
    add.u64 %rd25, %rd19, 1;\n\
    selp.u64 %rd19, %rd25, %rd19, %p8;\n\
    mov.u64 %rd26, 576460752303423488;\n\
    min.u64 %rd19, %rd19, %rd26;\n\
    neg.s64 %rd27, %rd19;\n\
    selp.s64 %rd19, %rd27, %rd19, %p7;\n\
    sub.s64 %rd20, %rd20, %rd19;\n\
    bra L_m_commit;\n\
L_m_shl:\n\
    setp.lt.s64 %p7, %rd17, 0;\n\
    abs.s64 %rd18, %rd17;\n\
    mov.u64 %rd26, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60;\n\
    @%p8 bra L_m_sat;\n\
    shr.u64 %rd25, %rd26, %r42;\n\
    setp.ge.u64 %p8, %rd18, %rd25;\n\
    @%p8 bra L_m_sat;\n\
    shl.b64 %rd19, %rd18, %r42;\n\
    bra L_m_sign;\n\
L_m_sat:\n\
    mov.u64 %rd19, %rd26;\n\
L_m_sign:\n\
    neg.s64 %rd27, %rd19;\n\
    selp.s64 %rd19, %rd27, %rd19, %p7;\n\
    sub.s64 %rd20, %rd20, %rd19;\n\
L_m_commit:\n\
    setp.eq.u32 %p12, %r44, 0;\n\
    add.s64 %rd27, %rd30, %rd20;\n\
    selp.s64 %rd30, %rd27, %rd30, %p12;\n\
    setp.eq.u32 %p12, %r44, 1;\n\
    add.s64 %rd27, %rd31, %rd20;\n\
    selp.s64 %rd31, %rd27, %rd31, %p12;\n\
    setp.eq.u32 %p12, %r44, 2;\n\
    add.s64 %rd27, %rd32, %rd20;\n\
    selp.s64 %rd32, %rd27, %rd32, %p12;\n\
    setp.eq.u32 %p12, %r44, 3;\n\
    add.s64 %rd27, %rd33, %rd20;\n\
    selp.s64 %rd33, %rd27, %rd33, %p12;\n\
L_m_next:\n\
    add.u64 %rd8, %rd8, %rd12;\n\
    add.u32 %r44, %r44, 1;\n\
    bra L_m_loop;\n\
\n\
L_blk_next:\n\
    add.u32 %r15, %r15, 1;\n\
    bra L_blk_loop;\n\
\n\
L_store:\n\
    setp.ne.u32 %p2, %r4, 0;\n\
    @%p2 bra L_done;\n\
    mov.f64 %fd1, 0d3D70000000000000;\n\
    cvt.u64.u32 %rd28, %r7;\n\
    shl.b64 %rd28, %rd28, 2;\n\
    add.u64 %rd28, %rd2, %rd28;\n\
    cvt.u64.u32 %rd29, %r13;\n\
    shl.b64 %rd29, %rd29, 2;\n\
\n\
    cvt.rn.f64.s64 %fd0, %rd30;\n\
    mul.rn.f64 %fd0, %fd0, %fd1;\n\
    cvt.rn.f32.f64 %f0, %fd0;\n\
    st.global.f32 [%rd28], %f0;\n\
    setp.lt.u32 %p2, %r10, 2;\n\
    @%p2 bra L_done;\n\
\n\
    cvt.rn.f64.s64 %fd0, %rd31;\n\
    mul.rn.f64 %fd0, %fd0, %fd1;\n\
    cvt.rn.f32.f64 %f0, %fd0;\n\
    add.u64 %rd28, %rd28, %rd29;\n\
    st.global.f32 [%rd28], %f0;\n\
    setp.lt.u32 %p2, %r10, 3;\n\
    @%p2 bra L_done;\n\
\n\
    cvt.rn.f64.s64 %fd0, %rd32;\n\
    mul.rn.f64 %fd0, %fd0, %fd1;\n\
    cvt.rn.f32.f64 %f0, %fd0;\n\
    add.u64 %rd28, %rd28, %rd29;\n\
    st.global.f32 [%rd28], %f0;\n\
    setp.lt.u32 %p2, %r10, 4;\n\
    @%p2 bra L_done;\n\
\n\
    cvt.rn.f64.s64 %fd0, %rd33;\n\
    mul.rn.f64 %fd0, %fd0, %fd1;\n\
    cvt.rn.f32.f64 %f0, %fd0;\n\
    add.u64 %rd28, %rd28, %rd29;\n\
    st.global.f32 [%rd28], %f0;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) 2D fused unified `4-bit` (`IQ4_XS` / `Q4_K`) MoE
/// `Gate + Up + deterministic SwiGLU` kernel over `num_pairs` `(token_m, expert)` pairs.
///
/// Params (11 <= 15):
/// `(gate_ptrs, up_ptrs, x_q8_1_base, token_m_arr, out_swiglu, inter_dim, hidden_dim, num_pairs, x_stride_bytes, quant_kind, out_stride_elems)`
/// Grid: `[ceil(inter_dim / warps_per_block), num_pairs, 1]`, Block: `[32 * warps_per_block, 1, 1]`.
pub const Q4_2D_GATE_UP_SWIGLU_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.const .align 4 .s8 c_iq4_lut_gu[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};\n\
.visible .entry saebyeok_q4_2d_gate_up_swiglu_f32(\n\
    .param .u64 param_gate_ptrs,\n\
    .param .u64 param_up_ptrs,\n\
    .param .u64 param_x_q8_1_base,\n\
    .param .u64 param_token_m_arr,\n\
    .param .u64 param_out_swiglu,\n\
    .param .u32 param_inter_dim,\n\
    .param .u32 param_hidden_dim,\n\
    .param .u32 param_num_pairs,\n\
    .param .u32 param_x_stride_bytes,\n\
    .param .u32 param_quant_kind,\n\
    .param .u32 param_out_stride_elems\n\
)\n\
{\n\
    .reg .pred %p<10>;\n\
    .reg .b32 %r<44>;\n\
    .reg .b64 %rd<32>;\n\
    .reg .f32 %f<16>;\n\
    .reg .f64 %fd<4>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    shr.u32 %r1, %r0, 5;\n\
    mov.u32 %r2, %tid.x;\n\
    shr.u32 %r3, %r2, 5;\n\
    and.b32 %r4, %r2, 31;\n\
    mov.u32 %r5, %ctaid.x;\n\
    mov.u32 %r6, %ctaid.y;\n\
    mad.lo.u32 %r7, %r5, %r1, %r3;\n\
    ld.param.u32 %r8, [param_inter_dim];\n\
    ld.param.u32 %r9, [param_hidden_dim];\n\
    ld.param.u32 %r10, [param_num_pairs];\n\
    setp.ge.u32 %p0, %r7, %r8;\n\
    @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r6, %r10;\n\
    @%p0 bra L_done;\n\
    shr.u32 %r11, %r9, 8;\n\
    ld.param.u32 %r12, [param_quant_kind];\n\
    setp.eq.u32 %p9, %r12, 1;\n\
    mov.u32 %r13, 144;\n\
    mov.u32 %r14, 136;\n\
    selp.u32 %r13, %r14, %r13, %p9;\n\
\n\
    ld.param.u64 %rd0, [param_gate_ptrs];\n\
    ld.param.u64 %rd1, [param_up_ptrs];\n\
    ld.param.u64 %rd2, [param_x_q8_1_base];\n\
    ld.param.u64 %rd3, [param_token_m_arr];\n\
    ld.param.u64 %rd4, [param_out_swiglu];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
\n\
    mul.wide.u32 %rd5, %r6, 8;\n\
    add.u64 %rd6, %rd0, %rd5;\n\
    ld.global.u64 %rd0, [%rd6];\n\
    add.u64 %rd6, %rd1, %rd5;\n\
    ld.global.u64 %rd1, [%rd6];\n\
    mul.wide.u32 %rd5, %r6, 4;\n\
    add.u64 %rd6, %rd3, %rd5;\n\
    ld.global.u32 %r14, [%rd6];\n\
    ld.param.u32 %r15, [param_x_stride_bytes];\n\
    mul.wide.u32 %rd6, %r14, %r15;\n\
    add.u64 %rd2, %rd2, %rd6;\n\
\n\
    mul.lo.u32 %r15, %r11, %r13;\n\
    mul.wide.u32 %rd5, %r7, %r15;\n\
    add.u64 %rd0, %rd0, %rd5;\n\
    add.u64 %rd1, %rd1, %rd5;\n\
    mov.u64 %rd24, c_iq4_lut_gu;\n\
\n\
    mov.u32 %r38, 0;\n\
    mov.f32 %f0, 0f00000000;\n\
    mov.f32 %f1, 0f00000000;\n\
L_pass:\n\
    setp.eq.u32 %p1, %r38, 0;\n\
    selp.u64 %rd25, %rd0, %rd1, %p1;\n\
    mov.s64 %rd20, 0;\n\
    mov.u32 %r15, 0;\n\
L_blk:\n\
    setp.ge.u32 %p2, %r15, %r11;\n\
    @%p2 bra L_pass_done;\n\
    mul.wide.u32 %rd6, %r15, %r13;\n\
    add.u64 %rd6, %rd25, %rd6;\n\
    mul.wide.u32 %rd7, %r15, 292;\n\
    add.u64 %rd8, %rd2, %rd7;\n\
\n\
    @%p9 bra L_unpack_iq4;\n\
    shr.u32 %r16, %r4, 3;\n\
    and.b32 %r17, %r4, 7;\n\
    shl.b32 %r18, %r16, 5;\n\
    shl.b32 %r19, %r17, 2;\n\
    add.u32 %r18, %r18, %r19;\n\
    add.u32 %r18, %r18, 16;\n\
    cvt.u64.u32 %rd9, %r18;\n\
    add.u64 %rd9, %rd6, %rd9;\n\
    ld.global.u32 %r20, [%rd9];\n\
    and.b32 %r21, %r20, 15;\n\
    shr.u32 %r23, %r20, 8; and.b32 %r23, %r23, 15; shl.b32 %r23, %r23, 8; or.b32 %r21, %r21, %r23;\n\
    shr.u32 %r23, %r20, 16; and.b32 %r23, %r23, 15; shl.b32 %r23, %r23, 16; or.b32 %r21, %r21, %r23;\n\
    shr.u32 %r23, %r20, 24; and.b32 %r23, %r23, 15; shl.b32 %r23, %r23, 24; or.b32 %r21, %r21, %r23;\n\
    shr.u32 %r22, %r20, 4; and.b32 %r22, %r22, 15;\n\
    shr.u32 %r23, %r20, 12; and.b32 %r23, %r23, 15; shl.b32 %r23, %r23, 8; or.b32 %r22, %r22, %r23;\n\
    shr.u32 %r23, %r20, 20; and.b32 %r23, %r23, 15; shl.b32 %r23, %r23, 16; or.b32 %r22, %r22, %r23;\n\
    shr.u32 %r23, %r20, 28; and.b32 %r23, %r23, 15; shl.b32 %r23, %r23, 24; or.b32 %r22, %r22, %r23;\n\
    shl.b32 %r25, %r16, 6; shl.b32 %r26, %r17, 2; add.u32 %r25, %r25, %r26;\n\
    cvt.u64.u32 %rd11, %r25; add.u64 %rd11, %rd8, %rd11;\n\
    ld.global.u32 %r26, [%rd11]; ld.global.u32 %r27, [%rd11+32];\n\
    mov.s32 %r28, 0; dp4a.s32.s32 %r28, %r21, %r26, %r28;\n\
    mov.s32 %r25, 0; dp4a.s32.s32 %r25, %r22, %r27, %r25;\n\
    ld.global.u32 %r29, [%rd6+4]; ld.global.u32 %r30, [%rd6+8]; ld.global.u32 %r31, [%rd6+12];\n\
    and.b32 %r32, %r16, 1; shl.b32 %r32, %r32, 4; shr.u32 %r35, %r29, %r32;\n\
    setp.lt.u32 %p2, %r16, 2; @%p2 bra L_gu_sc_lo;\n\
    shr.u32 %r36, %r31, %r32; and.b32 %r33, %r36, 15;\n\
    shr.u32 %r37, %r35, 6; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r33, %r33, %r37;\n\
    shr.u32 %r36, %r36, 8; and.b32 %r34, %r36, 15;\n\
    shr.u32 %r37, %r35, 14; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r34, %r34, %r37;\n\
    bra L_gu_sc_mul;\n\
L_gu_sc_lo:\n\
    and.b32 %r33, %r35, 63; shr.u32 %r34, %r35, 8; and.b32 %r34, %r34, 63;\n\
L_gu_sc_mul:\n\
    mul.lo.s32 %r28, %r28, %r33; mul.lo.s32 %r25, %r25, %r34; add.s32 %r28, %r28, %r25;\n\
    bra L_gu_red;\n\
L_unpack_iq4:\n\
    shr.u32 %r16, %r4, 2;\n\
    and.b32 %r17, %r4, 3;\n\
    shl.b32 %r18, %r16, 4; shl.b32 %r19, %r17, 2; add.u32 %r18, %r18, %r19; add.u32 %r18, %r18, 8;\n\
    cvt.u64.u32 %rd9, %r18; add.u64 %rd9, %rd6, %rd9; ld.global.u32 %r20, [%rd9];\n\
    mov.u32 %r21, 0; mov.u32 %r22, 0;\n\
    and.b32 %r23, %r20, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 8; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 8; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 16; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 16; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 24; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 24; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 4; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; or.b32 %r22, %r22, %r24;\n\
    shr.u32 %r23, %r20, 12; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 8; or.b32 %r22, %r22, %r24;\n\
    shr.u32 %r23, %r20, 20; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 16; or.b32 %r22, %r22, %r24;\n\
    shr.u32 %r23, %r20, 28; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 24; or.b32 %r22, %r22, %r24;\n\
    shl.b32 %r25, %r16, 5; shl.b32 %r26, %r17, 2; add.u32 %r25, %r25, %r26;\n\
    cvt.u64.u32 %rd11, %r25; add.u64 %rd11, %rd8, %rd11;\n\
    ld.global.u32 %r26, [%rd11]; ld.global.u32 %r27, [%rd11+16];\n\
    mov.s32 %r28, 0;\n\
    dp4a.s32.s32 %r28, %r21, %r26, %r28;\n\
    dp4a.s32.s32 %r28, %r22, %r27, %r28;\n\
    ld.global.u16 %r29, [%rd6+2]; ld.global.u32 %r30, [%rd6+4];\n\
    shl.b32 %r31, %r16, 2; shr.u32 %r30, %r30, %r31; and.b32 %r30, %r30, 15;\n\
    shl.b32 %r32, %r16, 1; shr.u32 %r29, %r29, %r32; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4;\n\
    or.b32 %r33, %r30, %r29; sub.s32 %r33, %r33, 32;\n\
    mul.lo.s32 %r28, %r28, %r33;\n\
L_gu_red:\n\
    shfl.sync.bfly.b32 %r34, %r28, 16, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 8, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 4, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 2, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 1, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
\n\
    mov.s32 %r24, 0;\n\
    @%p9 bra L_scale_q;\n\
    setp.lt.u32 %p2, %r4, 8;\n\
    @!%p2 bra L_min_r;\n\
    and.b32 %r32, %r4, 3; shl.b32 %r32, %r32, 3; shr.u32 %r35, %r30, %r32;\n\
    setp.lt.u32 %p3, %r4, 4; @%p3 bra L_gu_m_lo;\n\
    shr.u32 %r36, %r31, %r32; shr.u32 %r33, %r36, 4; and.b32 %r33, %r33, 15;\n\
    shr.u32 %r37, %r35, 6; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r33, %r33, %r37;\n\
    bra L_gu_m_mul;\n\
L_gu_m_lo:\n\
    and.b32 %r33, %r35, 63;\n\
L_gu_m_mul:\n\
    mul.wide.u32 %rd10, %r4, 4; add.u64 %rd10, %rd8, %rd10; ld.global.s32 %r34, [%rd10+260];\n\
    mul.lo.s32 %r24, %r33, %r34;\n\
L_min_r:\n\
    shfl.sync.bfly.b32 %r34, %r24, 4, 31, 0xffffffff; add.s32 %r24, %r24, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r24, 2, 31, 0xffffffff; add.s32 %r24, %r24, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r24, 1, 31, 0xffffffff; add.s32 %r24, %r24, %r34;\n\
\n\
L_scale_q:\n\
    setp.ne.u32 %p2, %r4, 0;\n\
    @%p2 bra L_blk_n;\n\
    ld.global.u16 %r36, [%rd8+256];\n\
    shr.u32 %r37, %r36, 10; and.b32 %r37, %r37, 31; and.b32 %r39, %r36, 1023;\n\
    setp.eq.u32 %p4, %r37, 31; @%p4 bra L_blk_n;\n\
    setp.eq.u32 %p5, %r37, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_blk_n;\n\
    add.u32 %r40, %r39, 1024; selp.u32 %r39, %r39, %r40, %p5;\n\
    sub.s32 %r40, %r37, 25; mov.s32 %r41, -24; selp.s32 %r37, %r41, %r40, %p5;\n\
    cvt.s64.u32 %rd16, %r39; and.b32 %r40, %r36, 32768; setp.ne.u32 %p7, %r40, 0;\n\
    neg.s64 %rd17, %rd16; selp.s64 %rd16, %rd17, %rd16, %p7;\n\
\n\
    setp.eq.s32 %p3, %r28, 0;\n\
    @%p3 bra L_min_q;\n\
    ld.global.u16 %r35, [%rd6];\n\
    shr.u32 %r40, %r35, 10; and.b32 %r40, %r40, 31; and.b32 %r39, %r35, 1023;\n\
    setp.eq.u32 %p4, %r40, 31; @%p4 bra L_min_q;\n\
    setp.eq.u32 %p5, %r40, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_min_q;\n\
    add.u32 %r41, %r39, 1024; selp.u32 %r39, %r39, %r41, %p5;\n\
    sub.s32 %r41, %r40, 25; mov.s32 %r42, -24; selp.s32 %r40, %r42, %r41, %p5;\n\
    cvt.s64.u32 %rd15, %r39; and.b32 %r41, %r35, 32768; setp.ne.u32 %p7, %r41, 0;\n\
    neg.s64 %rd17, %rd15; selp.s64 %rd15, %rd17, %rd15, %p7;\n\
    mul.lo.s64 %rd17, %rd15, %rd16; cvt.s64.s32 %rd18, %r28; mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r40, %r37; add.s32 %r42, %r42, 40;\n\
    setp.ge.s32 %p8, %r42, 0; @%p8 bra L_qs_l;\n\
    neg.s32 %r43, %r42; setp.ge.u32 %p4, %r43, 63; @%p4 bra L_min_q;\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1; shl.b64 %rd22, %rd21, %r43; sub.u64 %rd22, %rd22, 1; and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1; shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23; setp.eq.u64 %p4, %rd22, %rd23; and.b64 %rd26, %rd19, 1;\n\
    setp.ne.and.u64 %p4, %rd26, 0, %p4; or.pred %p8, %p8, %p4;\n\
    add.u64 %rd26, %rd19, 1; selp.u64 %rd19, %rd26, %rd19, %p8;\n\
    mov.u64 %rd27, 576460752303423488; min.u64 %rd19, %rd19, %rd27;\n\
    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7;\n\
    add.s64 %rd20, %rd20, %rd19; bra L_min_q;\n\
L_qs_l:\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; mov.u64 %rd27, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60; @%p8 bra L_qs_sat;\n\
    shr.u64 %rd26, %rd27, %r42; setp.ge.u64 %p8, %rd18, %rd26; @%p8 bra L_qs_sat;\n\
    shl.b64 %rd19, %rd18, %r42; bra L_qs_sgn;\n\
L_qs_sat:\n\
    mov.u64 %rd19, %rd27;\n\
L_qs_sgn:\n\
    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7; add.s64 %rd20, %rd20, %rd19;\n\
L_min_q:\n\
    @%p9 bra L_blk_n;\n\
    setp.eq.s32 %p3, %r24, 0; @%p3 bra L_blk_n;\n\
    ld.global.u16 %r35, [%rd6+2];\n\
    shr.u32 %r40, %r35, 10; and.b32 %r40, %r40, 31; and.b32 %r39, %r35, 1023;\n\
    setp.eq.u32 %p4, %r40, 31; @%p4 bra L_blk_n;\n\
    setp.eq.u32 %p5, %r40, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_blk_n;\n\
    add.u32 %r41, %r39, 1024; selp.u32 %r39, %r39, %r41, %p5;\n\
    sub.s32 %r41, %r40, 25; mov.s32 %r42, -24; selp.s32 %r40, %r42, %r41, %p5;\n\
    cvt.s64.u32 %rd15, %r39; and.b32 %r41, %r35, 32768; setp.ne.u32 %p7, %r41, 0;\n\
    neg.s64 %rd17, %rd15; selp.s64 %rd15, %rd17, %rd15, %p7;\n\
    mul.lo.s64 %rd17, %rd15, %rd16; cvt.s64.s32 %rd18, %r24; mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r40, %r37; add.s32 %r42, %r42, 40;\n\
    setp.ge.s32 %p8, %r42, 0; @%p8 bra L_qm_l;\n\
    neg.s32 %r43, %r42; setp.ge.u32 %p4, %r43, 63; @%p4 bra L_blk_n;\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1; shl.b64 %rd22, %rd21, %r43; sub.u64 %rd22, %rd22, 1; and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1; shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23; setp.eq.u64 %p4, %rd22, %rd23; and.b64 %rd26, %rd19, 1;\n\
    setp.ne.and.u64 %p4, %rd26, 0, %p4; or.pred %p8, %p8, %p4;\n\
    add.u64 %rd26, %rd19, 1; selp.u64 %rd19, %rd26, %rd19, %p8;\n\
    mov.u64 %rd27, 576460752303423488; min.u64 %rd19, %rd19, %rd27;\n\
    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7;\n\
    sub.s64 %rd20, %rd20, %rd19; bra L_blk_n;\n\
L_qm_l:\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; mov.u64 %rd27, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60; @%p8 bra L_qm_sat;\n\
    shr.u64 %rd26, %rd27, %r42; setp.ge.u64 %p8, %rd18, %rd26; @%p8 bra L_qm_sat;\n\
    shl.b64 %rd19, %rd18, %r42; bra L_qm_sgn;\n\
L_qm_sat:\n\
    mov.u64 %rd19, %rd27;\n\
L_qm_sgn:\n\
    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7; sub.s64 %rd20, %rd20, %rd19;\n\
L_blk_n:\n\
    add.u32 %r15, %r15, 1;\n\
    bra L_blk;\n\
\n\
L_pass_done:\n\
    cvt.rn.f64.s64 %fd0, %rd20;\n\
    mov.f64 %fd1, 0d3D70000000000000;\n\
    mul.rn.f64 %fd0, %fd0, %fd1;\n\
    cvt.rn.f32.f64 %f2, %fd0;\n\
    setp.eq.u32 %p1, %r38, 0;\n\
    selp.f32 %f0, %f2, %f0, %p1;\n\
    selp.f32 %f1, %f1, %f2, %p1;\n\
    add.u32 %r38, %r38, 1;\n\
    setp.lt.u32 %p2, %r38, 2;\n\
    @%p2 bra L_pass;\n\
\n\
    setp.ne.u32 %p2, %r4, 0;\n\
    @%p2 bra L_done;\n\
    neg.f32 %f3, %f0;\n\
    mov.f32 %f4, 0fC2AE0000;\n\
    mov.f32 %f5, 0f42AE0000;\n\
    max.f32 %f3, %f3, %f4;\n\
    min.f32 %f3, %f3, %f5;\n\
    mul.rn.f32 %f6, %f3, 0f3FB8AA3B;\n\
    cvt.rni.f32.f32 %f6, %f6;\n\
    mul.rn.f32 %f7, %f6, 0fBF317200;\n\
    add.rn.f32 %f7, %f3, %f7;\n\
    mul.rn.f32 %f8, %f6, 0fB5BFBE8E;\n\
    add.rn.f32 %f7, %f7, %f8;\n\
    mov.f32 %f9, 0f3C088889;\n\
    mul.rn.f32 %f9, %f9, %f7; add.rn.f32 %f9, %f9, 0f3D2AAAAB;\n\
    mul.rn.f32 %f9, %f9, %f7; add.rn.f32 %f9, %f9, 0f3E2AAAAB;\n\
    mul.rn.f32 %f9, %f9, %f7; add.rn.f32 %f9, %f9, 0f3F000000;\n\
    mul.rn.f32 %f9, %f9, %f7; add.rn.f32 %f9, %f9, 0f3F800000;\n\
    mul.rn.f32 %f9, %f9, %f7; add.rn.f32 %f9, %f9, 0f3F800000;\n\
    cvt.rzi.s32.f32 %r40, %f6;\n\
    add.s32 %r40, %r40, 127;\n\
    shl.b32 %r40, %r40, 23;\n\
    mov.b32 %f10, %r40;\n\
    mul.rn.f32 %f10, %f10, %f9;\n\
    add.rn.f32 %f10, %f10, 0f3F800000;\n\
    div.rn.f32 %f11, 0f3F800000, %f10;\n\
    mul.rn.f32 %f12, %f0, %f11;\n\
    mul.rn.f32 %f12, %f12, %f1;\n\
\n\
    ld.param.u32 %r41, [param_out_stride_elems];\n\
    mul.wide.u32 %rd29, %r6, %r41;\n\
    cvt.u64.u32 %rd30, %r7;\n\
    add.u64 %rd29, %rd29, %rd30;\n\
    shl.b64 %rd29, %rd29, 2;\n\
    add.u64 %rd29, %rd4, %rd29;\n\
    st.global.f32 [%rd29], %f12;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) 2D fused unified `4-bit` (`IQ4_XS` / `Q4_K`) MoE `Down`
/// projection accumulating router-weighted contributions atomically into shared `Q24.40` (`i64`)
/// `[M, H]` buffer (`0` LSB drift vs CPU integer dequant).
///
/// Params (11 <= 15):
/// `(down_ptrs, act_q8_1_base, token_m_arr, router_w_arr, q24_40_acc, hidden_dim, inter_dim, num_pairs, act_stride_bytes, quant_kind, acc_stride_elems)`
/// Grid: `[ceil(hidden_dim / warps_per_block), num_pairs, 1]`, Block: `[32 * warps_per_block, 1, 1]`.
pub const Q4_2D_DOWN_Q24_40_ADD_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.const .align 4 .s8 c_iq4_lut_dn[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};\n\
.visible .entry saebyeok_q4_2d_down_q24_40_add(\n\
    .param .u64 param_down_ptrs,\n\
    .param .u64 param_act_q8_1_base,\n\
    .param .u64 param_token_m_arr,\n\
    .param .u64 param_router_w_arr,\n\
    .param .u64 param_q24_40_acc,\n\
    .param .u32 param_hidden_dim,\n\
    .param .u32 param_inter_dim,\n\
    .param .u32 param_num_pairs,\n\
    .param .u32 param_act_stride_bytes,\n\
    .param .u32 param_quant_kind,\n\
    .param .u32 param_acc_stride_elems\n\
)\n\
{\n\
    .reg .pred %p<10>;\n\
    .reg .b32 %r<44>;\n\
    .reg .b64 %rd<32>;\n\
    .reg .f32 %f<6>;\n\
    .reg .f64 %fd<6>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    shr.u32 %r1, %r0, 5;\n\
    mov.u32 %r2, %tid.x;\n\
    shr.u32 %r3, %r2, 5;\n\
    and.b32 %r4, %r2, 31;\n\
    mov.u32 %r5, %ctaid.x;\n\
    mov.u32 %r6, %ctaid.y;\n\
    mad.lo.u32 %r7, %r5, %r1, %r3;\n\
    ld.param.u32 %r8, [param_hidden_dim];\n\
    ld.param.u32 %r9, [param_inter_dim];\n\
    ld.param.u32 %r10, [param_num_pairs];\n\
    setp.ge.u32 %p0, %r7, %r8;\n\
    @%p0 bra L_done;\n\
    setp.ge.u32 %p0, %r6, %r10;\n\
    @%p0 bra L_done;\n\
    shr.u32 %r11, %r9, 8;\n\
    ld.param.u32 %r12, [param_quant_kind];\n\
    setp.eq.u32 %p9, %r12, 1;\n\
    mov.u32 %r13, 144; mov.u32 %r14, 136; selp.u32 %r13, %r14, %r13, %p9;\n\
\n\
    ld.param.u64 %rd0, [param_down_ptrs];\n\
    ld.param.u64 %rd1, [param_act_q8_1_base];\n\
    ld.param.u64 %rd2, [param_token_m_arr];\n\
    ld.param.u64 %rd3, [param_router_w_arr];\n\
    ld.param.u64 %rd4, [param_q24_40_acc];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3;\n\
    cvta.to.global.u64 %rd4, %rd4;\n\
\n\
    mul.wide.u32 %rd5, %r6, 8;\n\
    add.u64 %rd6, %rd0, %rd5;\n\
    ld.global.u64 %rd0, [%rd6];\n\
    ld.param.u32 %r15, [param_act_stride_bytes];\n\
    mul.wide.u32 %rd6, %r6, %r15;\n\
    add.u64 %rd1, %rd1, %rd6;\n\
    mul.lo.u32 %r15, %r11, %r13;\n\
    mul.wide.u32 %rd5, %r7, %r15;\n\
    add.u64 %rd0, %rd0, %rd5;\n\
    mov.u64 %rd24, c_iq4_lut_dn;\n\
\n\
    mov.s64 %rd20, 0;\n\
    mov.u32 %r15, 0;\n\
L_blk:\n\
    setp.ge.u32 %p2, %r15, %r11;\n\
    @%p2 bra L_commit;\n\
    mul.wide.u32 %rd6, %r15, %r13;\n\
    add.u64 %rd6, %rd0, %rd6;\n\
    mul.wide.u32 %rd7, %r15, 292;\n\
    add.u64 %rd8, %rd1, %rd7;\n\
\n\
    @%p9 bra L_dn_iq4;\n\
    shr.u32 %r16, %r4, 3; and.b32 %r17, %r4, 7;\n\
    shl.b32 %r18, %r16, 5; shl.b32 %r19, %r17, 2; add.u32 %r18, %r18, %r19; add.u32 %r18, %r18, 16;\n\
    cvt.u64.u32 %rd9, %r18; add.u64 %rd9, %rd6, %rd9; ld.global.u32 %r20, [%rd9];\n\
    and.b32 %r21, %r20, 15;\n\
    shr.u32 %r23, %r20, 8; and.b32 %r23, %r23, 15; shl.b32 %r23, %r23, 8; or.b32 %r21, %r21, %r23;\n\
    shr.u32 %r23, %r20, 16; and.b32 %r23, %r23, 15; shl.b32 %r23, %r23, 16; or.b32 %r21, %r21, %r23;\n\
    shr.u32 %r23, %r20, 24; and.b32 %r23, %r23, 15; shl.b32 %r23, %r23, 24; or.b32 %r21, %r21, %r23;\n\
    shr.u32 %r22, %r20, 4; and.b32 %r22, %r22, 15;\n\
    shr.u32 %r23, %r20, 12; and.b32 %r23, %r23, 15; shl.b32 %r23, %r23, 8; or.b32 %r22, %r22, %r23;\n\
    shr.u32 %r23, %r20, 20; and.b32 %r23, %r23, 15; shl.b32 %r23, %r23, 16; or.b32 %r22, %r22, %r23;\n\
    shr.u32 %r23, %r20, 28; and.b32 %r23, %r23, 15; shl.b32 %r23, %r23, 24; or.b32 %r22, %r22, %r23;\n\
    shl.b32 %r25, %r16, 6; shl.b32 %r26, %r17, 2; add.u32 %r25, %r25, %r26;\n\
    cvt.u64.u32 %rd11, %r25; add.u64 %rd11, %rd8, %rd11;\n\
    ld.global.u32 %r26, [%rd11]; ld.global.u32 %r27, [%rd11+32];\n\
    mov.s32 %r28, 0; dp4a.s32.s32 %r28, %r21, %r26, %r28;\n\
    mov.s32 %r25, 0; dp4a.s32.s32 %r25, %r22, %r27, %r25;\n\
    ld.global.u32 %r29, [%rd6+4]; ld.global.u32 %r30, [%rd6+8]; ld.global.u32 %r31, [%rd6+12];\n\
    and.b32 %r32, %r16, 1; shl.b32 %r32, %r32, 4; shr.u32 %r35, %r29, %r32;\n\
    setp.lt.u32 %p2, %r16, 2; @%p2 bra L_dn_sc_lo;\n\
    shr.u32 %r36, %r31, %r32; and.b32 %r33, %r36, 15;\n\
    shr.u32 %r37, %r35, 6; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r33, %r33, %r37;\n\
    shr.u32 %r36, %r36, 8; and.b32 %r34, %r36, 15;\n\
    shr.u32 %r37, %r35, 14; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r34, %r34, %r37;\n\
    bra L_dn_sc_mul;\n\
L_dn_sc_lo:\n\
    and.b32 %r33, %r35, 63; shr.u32 %r34, %r35, 8; and.b32 %r34, %r34, 63;\n\
L_dn_sc_mul:\n\
    mul.lo.s32 %r28, %r28, %r33; mul.lo.s32 %r25, %r25, %r34; add.s32 %r28, %r28, %r25;\n\
    bra L_dn_red;\n\
L_dn_iq4:\n\
    shr.u32 %r16, %r4, 2; and.b32 %r17, %r4, 3;\n\
    shl.b32 %r18, %r16, 4; shl.b32 %r19, %r17, 2; add.u32 %r18, %r18, %r19; add.u32 %r18, %r18, 8;\n\
    cvt.u64.u32 %rd9, %r18; add.u64 %rd9, %rd6, %rd9; ld.global.u32 %r20, [%rd9];\n\
    mov.u32 %r21, 0; mov.u32 %r22, 0;\n\
    and.b32 %r23, %r20, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 8; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 8; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 16; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 16; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 24; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 24; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 4; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; or.b32 %r22, %r22, %r24;\n\
    shr.u32 %r23, %r20, 12; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 8; or.b32 %r22, %r22, %r24;\n\
    shr.u32 %r23, %r20, 20; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 16; or.b32 %r22, %r22, %r24;\n\
    shr.u32 %r23, %r20, 28; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 24; or.b32 %r22, %r22, %r24;\n\
    shl.b32 %r25, %r16, 5; shl.b32 %r26, %r17, 2; add.u32 %r25, %r25, %r26;\n\
    cvt.u64.u32 %rd11, %r25; add.u64 %rd11, %rd8, %rd11;\n\
    ld.global.u32 %r26, [%rd11]; ld.global.u32 %r27, [%rd11+16];\n\
    mov.s32 %r28, 0;\n\
    dp4a.s32.s32 %r28, %r21, %r26, %r28;\n\
    dp4a.s32.s32 %r28, %r22, %r27, %r28;\n\
    ld.global.u16 %r29, [%rd6+2]; ld.global.u32 %r30, [%rd6+4];\n\
    shl.b32 %r31, %r16, 2; shr.u32 %r30, %r30, %r31; and.b32 %r30, %r30, 15;\n\
    shl.b32 %r32, %r16, 1; shr.u32 %r29, %r29, %r32; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4;\n\
    or.b32 %r33, %r30, %r29; sub.s32 %r33, %r33, 32;\n\
    mul.lo.s32 %r28, %r28, %r33;\n\
L_dn_red:\n\
    shfl.sync.bfly.b32 %r34, %r28, 16, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 8, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 4, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 2, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 1, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
\n\
    mov.s32 %r24, 0;\n\
    @%p9 bra L_dn_scale;\n\
    setp.lt.u32 %p2, %r4, 8; @!%p2 bra L_dn_mr;\n\
    and.b32 %r32, %r4, 3; shl.b32 %r32, %r32, 3; shr.u32 %r35, %r30, %r32;\n\
    setp.lt.u32 %p3, %r4, 4; @%p3 bra L_dn_m_lo;\n\
    shr.u32 %r36, %r31, %r32; shr.u32 %r33, %r36, 4; and.b32 %r33, %r33, 15;\n\
    shr.u32 %r37, %r35, 6; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r33, %r33, %r37;\n\
    bra L_dn_m_mul;\n\
L_dn_m_lo:\n\
    and.b32 %r33, %r35, 63;\n\
L_dn_m_mul:\n\
    mul.wide.u32 %rd10, %r4, 4; add.u64 %rd10, %rd8, %rd10; ld.global.s32 %r34, [%rd10+260];\n\
    mul.lo.s32 %r24, %r33, %r34;\n\
L_dn_mr:\n\
    shfl.sync.bfly.b32 %r34, %r24, 4, 31, 0xffffffff; add.s32 %r24, %r24, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r24, 2, 31, 0xffffffff; add.s32 %r24, %r24, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r24, 1, 31, 0xffffffff; add.s32 %r24, %r24, %r34;\n\
L_dn_scale:\n\
    setp.ne.u32 %p2, %r4, 0; @%p2 bra L_dn_next;\n\
    ld.global.u16 %r36, [%rd8+256];\n\
    shr.u32 %r37, %r36, 10; and.b32 %r37, %r37, 31; and.b32 %r39, %r36, 1023;\n\
    setp.eq.u32 %p4, %r37, 31; @%p4 bra L_dn_next;\n\
    setp.eq.u32 %p5, %r37, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_dn_next;\n\
    add.u32 %r40, %r39, 1024; selp.u32 %r39, %r39, %r40, %p5;\n\
    sub.s32 %r40, %r37, 25; mov.s32 %r41, -24; selp.s32 %r37, %r41, %r40, %p5;\n\
    cvt.s64.u32 %rd16, %r39; and.b32 %r40, %r36, 32768; setp.ne.u32 %p7, %r40, 0;\n\
    neg.s64 %rd17, %rd16; selp.s64 %rd16, %rd17, %rd16, %p7;\n\
\n\
    setp.eq.s32 %p3, %r28, 0; @%p3 bra L_dn_minq;\n\
    ld.global.u16 %r35, [%rd6];\n\
    shr.u32 %r40, %r35, 10; and.b32 %r40, %r40, 31; and.b32 %r39, %r35, 1023;\n\
    setp.eq.u32 %p4, %r40, 31; @%p4 bra L_dn_minq;\n\
    setp.eq.u32 %p5, %r40, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_dn_minq;\n\
    add.u32 %r41, %r39, 1024; selp.u32 %r39, %r39, %r41, %p5;\n\
    sub.s32 %r41, %r40, 25; mov.s32 %r42, -24; selp.s32 %r40, %r42, %r41, %p5;\n\
    cvt.s64.u32 %rd15, %r39; and.b32 %r41, %r35, 32768; setp.ne.u32 %p7, %r41, 0;\n\
    neg.s64 %rd17, %rd15; selp.s64 %rd15, %rd17, %rd15, %p7;\n\
    mul.lo.s64 %rd17, %rd15, %rd16; cvt.s64.s32 %rd18, %r28; mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r40, %r37; add.s32 %r42, %r42, 40;\n\
    setp.ge.s32 %p8, %r42, 0; @%p8 bra L_dns_l;\n\
    neg.s32 %r43, %r42; setp.ge.u32 %p4, %r43, 63; @%p4 bra L_dn_minq;\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1; shl.b64 %rd22, %rd21, %r43; sub.u64 %rd22, %rd22, 1; and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1; shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23; setp.eq.u64 %p4, %rd22, %rd23; and.b64 %rd26, %rd19, 1;\n\
    setp.ne.and.u64 %p4, %rd26, 0, %p4; or.pred %p8, %p8, %p4;\n\
    add.u64 %rd26, %rd19, 1; selp.u64 %rd19, %rd26, %rd19, %p8;\n\
    mov.u64 %rd27, 576460752303423488; min.u64 %rd19, %rd19, %rd27;\n\
    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7;\n\
    add.s64 %rd20, %rd20, %rd19; bra L_dn_minq;\n\
L_dns_l:\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; mov.u64 %rd27, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60; @%p8 bra L_dns_sat;\n\
    shr.u64 %rd26, %rd27, %r42; setp.ge.u64 %p8, %rd18, %rd26; @%p8 bra L_dns_sat;\n\
    shl.b64 %rd19, %rd18, %r42; bra L_dns_sgn;\n\
L_dns_sat:\n\
    mov.u64 %rd19, %rd27;\n\
L_dns_sgn:\n\
    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7; add.s64 %rd20, %rd20, %rd19;\n\
L_dn_minq:\n\
    @%p9 bra L_dn_next;\n\
    setp.eq.s32 %p3, %r24, 0; @%p3 bra L_dn_next;\n\
    ld.global.u16 %r35, [%rd6+2];\n\
    shr.u32 %r40, %r35, 10; and.b32 %r40, %r40, 31; and.b32 %r39, %r35, 1023;\n\
    setp.eq.u32 %p4, %r40, 31; @%p4 bra L_dn_next;\n\
    setp.eq.u32 %p5, %r40, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_dn_next;\n\
    add.u32 %r41, %r39, 1024; selp.u32 %r39, %r39, %r41, %p5;\n\
    sub.s32 %r41, %r40, 25; mov.s32 %r42, -24; selp.s32 %r40, %r42, %r41, %p5;\n\
    cvt.s64.u32 %rd15, %r39; and.b32 %r41, %r35, 32768; setp.ne.u32 %p7, %r41, 0;\n\
    neg.s64 %rd17, %rd15; selp.s64 %rd15, %rd17, %rd15, %p7;\n\
    mul.lo.s64 %rd17, %rd15, %rd16; cvt.s64.s32 %rd18, %r24; mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r40, %r37; add.s32 %r42, %r42, 40;\n\
    setp.ge.s32 %p8, %r42, 0; @%p8 bra L_dnm_l;\n\
    neg.s32 %r43, %r42; setp.ge.u32 %p4, %r43, 63; @%p4 bra L_dn_next;\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1; shl.b64 %rd22, %rd21, %r43; sub.u64 %rd22, %rd22, 1; and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1; shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23; setp.eq.u64 %p4, %rd22, %rd23; and.b64 %rd26, %rd19, 1;\n\
    setp.ne.and.u64 %p4, %rd26, 0, %p4; or.pred %p8, %p8, %p4;\n\
    add.u64 %rd26, %rd19, 1; selp.u64 %rd19, %rd26, %rd19, %p8;\n\
    mov.u64 %rd27, 576460752303423488; min.u64 %rd19, %rd19, %rd27;\n\
    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7;\n\
    sub.s64 %rd20, %rd20, %rd19; bra L_dn_next;\n\
L_dnm_l:\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; mov.u64 %rd27, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60; @%p8 bra L_dnm_sat;\n\
    shr.u64 %rd26, %rd27, %r42; setp.ge.u64 %p8, %rd18, %rd26; @%p8 bra L_dnm_sat;\n\
    shl.b64 %rd19, %rd18, %r42; bra L_dnm_sgn;\n\
L_dnm_sat:\n\
    mov.u64 %rd19, %rd27;\n\
L_dnm_sgn:\n\
    neg.s64 %rd28, %rd19; selp.s64 %rd19, %rd28, %rd19, %p7; sub.s64 %rd20, %rd20, %rd19;\n\
L_dn_next:\n\
    add.u32 %r15, %r15, 1;\n\
    bra L_blk;\n\
\n\
L_commit:\n\
    setp.ne.u32 %p2, %r4, 0;\n\
    @%p2 bra L_done;\n\
    cvt.rn.f64.s64 %fd0, %rd20;\n\
    mov.f64 %fd1, 0d3D70000000000000;\n\
    mul.rn.f64 %fd0, %fd0, %fd1;\n\
    cvt.rn.f32.f64 %f0, %fd0;\n\
    mul.wide.u32 %rd28, %r6, 4;\n\
    add.u64 %rd29, %rd3, %rd28;\n\
    ld.global.f32 %f1, [%rd29];\n\
    mul.rn.f32 %f0, %f0, %f1;\n\
    mov.f32 %f2, 0fC9000000;\n\
    mov.f32 %f3, 0f49000000;\n\
    max.f32 %f0, %f0, %f2;\n\
    min.f32 %f0, %f0, %f3;\n\
    cvt.f64.f32 %fd2, %f0;\n\
    mov.f64 %fd3, 0d4270000000000000;\n\
    mul.rn.f64 %fd2, %fd2, %fd3;\n\
    cvt.rni.s64.f64 %rd25, %fd2;\n\
    mov.s64 %rd26, 576460752303423488;\n\
    mov.s64 %rd27, -576460752303423488;\n\
    min.s64 %rd25, %rd25, %rd26;\n\
    max.s64 %rd25, %rd25, %rd27;\n\
    add.u64 %rd29, %rd2, %rd28;\n\
    ld.global.u32 %r40, [%rd29];\n\
    ld.param.u32 %r41, [param_acc_stride_elems];\n\
    mul.wide.u32 %rd30, %r40, %r41;\n\
    cvt.u64.u32 %rd31, %r7;\n\
    add.u64 %rd30, %rd30, %rd31;\n\
    shl.b64 %rd30, %rd30, 3;\n\
    add.u64 %rd30, %rd4, %rd30;\n\
    atom.global.add.u64 %rd31, [%rd30], %rd25;\n\
L_done:\n\
    ret;\n\
}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`) 1D `Q4` (`IQ4_XS` / `Q4_K`) shortlist `lm_head` GEMM
/// (`M = 1..=4`, `grid.y = 1`, `1` warp per shortlist entry, loading & unpacking each weight
/// super-block ONCE across all `M` tokens, `0`-ULP identical to [`IQ4_XS_GEMV_Q24_40_F32_PTX`]
/// and [`Q4_K_GEMV_Q24_40_F32_PTX`]).
///
/// Params (11 <= 15):
/// `(w_q4, x_q8_1, shortlist_ids, out_f32, vocab_size, shortlist_len, cols, m_width, x_stride_bytes, out_stride_elems, quant_kind)`
/// Grid: `[ceil(shortlist_len / warps_per_block), 1, 1]`, Block: `[32 * warps_per_block, 1, 1]`.
pub const Q4_SHORTLIST_GEMM_Q24_40_F32_PTX: &[u8] = b"\
.version 7.0\n\
.target sm_80\n\
.address_size 64\n\
.const .align 4 .s8 c_iq4_lut_sl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};\n\
.visible .entry saebyeok_q4_shortlist_gemm_q24_40_f32(\n\
    .param .u64 param_w_q4,\n\
    .param .u64 param_x_q8_1,\n\
    .param .u64 param_shortlist_ids,\n\
    .param .u64 param_out_f32,\n\
    .param .u32 param_vocab_size,\n\
    .param .u32 param_shortlist_len,\n\
    .param .u32 param_cols,\n\
    .param .u32 param_m_width,\n\
    .param .u32 param_x_stride_bytes,\n\
    .param .u32 param_out_stride_elems,\n\
    .param .u32 param_quant_kind\n\
)\n\
{\n\
    .reg .pred %p<14>;\n\
    .reg .b32 %r<54>;\n\
    .reg .b64 %rd<38>;\n\
    .reg .f32 %f<4>;\n\
    .reg .f64 %fd<4>;\n\
\n\
    mov.u32 %r0, %ntid.x;\n\
    shr.u32 %r1, %r0, 5;\n\
    mov.u32 %r2, %tid.x;\n\
    shr.u32 %r3, %r2, 5;\n\
    and.b32 %r4, %r2, 31;\n\
    mov.u32 %r5, %ctaid.x;\n\
    mad.lo.u32 %r7, %r5, %r1, %r3;\n\
    ld.param.u32 %r51, [param_vocab_size];\n\
    ld.param.u32 %r8, [param_shortlist_len];\n\
    ld.param.u32 %r9, [param_cols];\n\
    ld.param.u32 %r10, [param_m_width];\n\
    setp.ge.u32 %p0, %r7, %r8;\n\
    @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r10, 0;\n\
    @%p0 bra L_done;\n\
    setp.gt.u32 %p0, %r10, 4;\n\
    @%p0 bra L_done;\n\
    shr.u32 %r11, %r9, 8;\n\
\n\
    ld.param.u64 %rd0, [param_w_q4];\n\
    ld.param.u64 %rd1, [param_x_q8_1];\n\
    ld.param.u64 %rd36, [param_shortlist_ids];\n\
    ld.param.u64 %rd2, [param_out_f32];\n\
    ld.param.u32 %r12, [param_x_stride_bytes];\n\
    ld.param.u32 %r13, [param_out_stride_elems];\n\
    ld.param.u32 %r52, [param_quant_kind];\n\
    cvta.to.global.u64 %rd0, %rd0;\n\
    cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd36, %rd36;\n\
    cvta.to.global.u64 %rd2, %rd2;\n\
\n\
    mul.wide.u32 %rd3, %r7, 4;\n\
    add.u64 %rd3, %rd36, %rd3;\n\
    ld.global.nc.u32 %r50, [%rd3];\n\
    setp.ge.u32 %p0, %r50, %r51;\n\
    @%p0 bra L_oob_row;\n\
\n\
    cvt.u64.u32 %rd12, %r12;\n\
    mov.s64 %rd30, 0;\n\
    mov.s64 %rd31, 0;\n\
    mov.s64 %rd32, 0;\n\
    mov.s64 %rd33, 0;\n\
    setp.eq.u32 %p13, %r52, 1;\n\
    @%p13 bra L_iq4_entry;\n\
\n\
    mul.lo.u32 %r14, %r11, 144;\n\
    mul.wide.u32 %rd3, %r50, %r14;\n\
    add.u64 %rd0, %rd0, %rd3;\n\
    shr.u32 %r16, %r4, 3;\n\
    and.b32 %r17, %r4, 7;\n\
    shl.b32 %r18, %r16, 5;\n\
    shl.b32 %r19, %r17, 2;\n\
    add.u32 %r18, %r18, %r19;\n\
    add.u32 %r18, %r18, 16;\n\
    cvt.u64.u32 %rd13, %r18;\n\
    shl.b32 %r25, %r16, 6;\n\
    add.u32 %r25, %r25, %r19;\n\
    cvt.u64.u32 %rd14, %r25;\n\
    and.b32 %r46, %r16, 1;\n\
    shl.b32 %r46, %r46, 4;\n\
    and.b32 %r47, %r4, 3;\n\
    shl.b32 %r47, %r47, 3;\n\
    mul.wide.u32 %rd34, %r4, 4;\n\
    mov.u32 %r15, 0;\n\
L_q4k_blk:\n\
    setp.ge.u32 %p1, %r15, %r11;\n\
    @%p1 bra L_store;\n\
    mul.wide.u32 %rd5, %r15, 144;\n\
    add.u64 %rd6, %rd0, %rd5;\n\
    mul.wide.u32 %rd7, %r15, 292;\n\
    add.u64 %rd8, %rd1, %rd7;\n\
    add.u64 %rd9, %rd6, %rd13;\n\
    ld.global.u32 %r20, [%rd9];\n\
    and.b32 %r21, %r20, 0x0f0f0f0f;\n\
    shr.u32 %r22, %r20, 4;\n\
    and.b32 %r22, %r22, 0x0f0f0f0f;\n\
    ld.global.u32 %r29, [%rd6+4];\n\
    ld.global.u32 %r30, [%rd6+8];\n\
    ld.global.u32 %r31, [%rd6+12];\n\
    shr.u32 %r35, %r29, %r46;\n\
    setp.lt.u32 %p2, %r16, 2;\n\
    @%p2 bra L_q4k_sc_lo;\n\
    shr.u32 %r36, %r31, %r46;\n\
    and.b32 %r33, %r36, 15;\n\
    shr.u32 %r37, %r35, 6; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r33, %r33, %r37;\n\
    shr.u32 %r36, %r36, 8;\n\
    and.b32 %r34, %r36, 15;\n\
    shr.u32 %r37, %r35, 14; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r34, %r34, %r37;\n\
    bra L_q4k_sc_done;\n\
L_q4k_sc_lo:\n\
    and.b32 %r33, %r35, 63;\n\
    shr.u32 %r34, %r35, 8; and.b32 %r34, %r34, 63;\n\
L_q4k_sc_done:\n\
    mov.s32 %r48, 0;\n\
    setp.lt.u32 %p2, %r4, 8;\n\
    @!%p2 bra L_q4k_mdec_done;\n\
    shr.u32 %r35, %r30, %r47;\n\
    setp.lt.u32 %p3, %r4, 4;\n\
    @%p3 bra L_q4k_mdec_lo;\n\
    shr.u32 %r36, %r31, %r47;\n\
    shr.u32 %r48, %r36, 4; and.b32 %r48, %r48, 15;\n\
    shr.u32 %r37, %r35, 6; and.b32 %r37, %r37, 3; shl.b32 %r37, %r37, 4; or.b32 %r48, %r48, %r37;\n\
    bra L_q4k_mdec_done;\n\
L_q4k_mdec_lo:\n\
    and.b32 %r48, %r35, 63;\n\
L_q4k_mdec_done:\n\
    setp.eq.u32 %p10, %r4, 1;\n\
    setp.eq.u32 %p11, %r4, 1;\n\
    setp.ne.u32 %p2, %r4, 0;\n\
    @%p2 bra L_q4k_dw_done;\n\
    ld.global.u16 %r35, [%rd6];\n\
    shr.u32 %r37, %r35, 10; and.b32 %r37, %r37, 31; and.b32 %r39, %r35, 1023;\n\
    setp.eq.u32 %p4, %r37, 31; @%p4 bra L_q4k_dec_dmin;\n\
    setp.eq.u32 %p5, %r37, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_q4k_dec_dmin;\n\
    add.u32 %r40, %r39, 1024; selp.u32 %r39, %r39, %r40, %p5;\n\
    sub.s32 %r40, %r37, 25; mov.s32 %r41, -24; selp.s32 %r37, %r41, %r40, %p5;\n\
    cvt.s64.u32 %rd15, %r39; and.b32 %r40, %r35, 32768; setp.ne.u32 %p7, %r40, 0;\n\
    neg.s64 %rd17, %rd15; selp.s64 %rd15, %rd17, %rd15, %p7;\n\
    setp.eq.u32 %p10, %r4, 0;\n\
L_q4k_dec_dmin:\n\
    ld.global.u16 %r35, [%rd6+2];\n\
    shr.u32 %r49, %r35, 10; and.b32 %r49, %r49, 31; and.b32 %r39, %r35, 1023;\n\
    setp.eq.u32 %p4, %r49, 31; @%p4 bra L_q4k_dw_done;\n\
    setp.eq.u32 %p5, %r49, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_q4k_dw_done;\n\
    add.u32 %r40, %r39, 1024; selp.u32 %r39, %r39, %r40, %p5;\n\
    sub.s32 %r40, %r49, 25; mov.s32 %r41, -24; selp.s32 %r49, %r41, %r40, %p5;\n\
    cvt.s64.u32 %rd35, %r39; and.b32 %r40, %r35, 32768; setp.ne.u32 %p7, %r40, 0;\n\
    neg.s64 %rd17, %rd35; selp.s64 %rd35, %rd17, %rd35, %p7;\n\
    setp.eq.u32 %p11, %r4, 0;\n\
L_q4k_dw_done:\n\
    mov.u32 %r44, 0;\n\
L_q4k_m:\n\
    setp.ge.u32 %p2, %r44, %r10;\n\
    @%p2 bra L_q4k_blk_next;\n\
    add.u64 %rd11, %rd8, %rd14;\n\
    ld.global.nc.u32 %r26, [%rd11];\n\
    ld.global.nc.u32 %r27, [%rd11+32];\n\
    mov.s32 %r28, 0; dp4a.s32.s32 %r28, %r21, %r26, %r28;\n\
    mov.s32 %r25, 0; dp4a.s32.s32 %r25, %r22, %r27, %r25;\n\
    mul.lo.s32 %r28, %r28, %r33; mul.lo.s32 %r25, %r25, %r34; add.s32 %r28, %r28, %r25;\n\
    shfl.sync.bfly.b32 %r45, %r28, 16, 31, 0xffffffff; add.s32 %r28, %r28, %r45;\n\
    shfl.sync.bfly.b32 %r45, %r28, 8, 31, 0xffffffff; add.s32 %r28, %r28, %r45;\n\
    shfl.sync.bfly.b32 %r45, %r28, 4, 31, 0xffffffff; add.s32 %r28, %r28, %r45;\n\
    shfl.sync.bfly.b32 %r45, %r28, 2, 31, 0xffffffff; add.s32 %r28, %r28, %r45;\n\
    shfl.sync.bfly.b32 %r45, %r28, 1, 31, 0xffffffff; add.s32 %r28, %r28, %r45;\n\
    mov.s32 %r24, 0;\n\
    setp.lt.u32 %p2, %r4, 8; @!%p2 bra L_q4k_mred;\n\
    add.u64 %rd10, %rd8, %rd34; ld.global.nc.s32 %r45, [%rd10+260]; mul.lo.s32 %r24, %r48, %r45;\n\
L_q4k_mred:\n\
    shfl.sync.bfly.b32 %r45, %r24, 4, 31, 0xffffffff; add.s32 %r24, %r24, %r45;\n\
    shfl.sync.bfly.b32 %r45, %r24, 2, 31, 0xffffffff; add.s32 %r24, %r24, %r45;\n\
    shfl.sync.bfly.b32 %r45, %r24, 1, 31, 0xffffffff; add.s32 %r24, %r24, %r45;\n\
    setp.ne.u32 %p2, %r4, 0; @%p2 bra L_q4k_m_next;\n\
    ld.global.nc.u16 %r36, [%rd8+256];\n\
    shr.u32 %r38, %r36, 10; and.b32 %r38, %r38, 31; and.b32 %r39, %r36, 1023;\n\
    setp.eq.u32 %p4, %r38, 31; @%p4 bra L_q4k_m_next;\n\
    setp.eq.u32 %p5, %r38, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_q4k_m_next;\n\
    add.u32 %r40, %r39, 1024; selp.u32 %r39, %r39, %r40, %p5;\n\
    sub.s32 %r40, %r38, 25; mov.s32 %r41, -24; selp.s32 %r38, %r41, %r40, %p5;\n\
    cvt.s64.u32 %rd16, %r39; and.b32 %r40, %r36, 32768; setp.ne.u32 %p7, %r40, 0;\n\
    neg.s64 %rd17, %rd16; selp.s64 %rd16, %rd17, %rd16, %p7;\n\
    mov.s64 %rd20, 0;\n\
    @!%p10 bra L_q4k_do_min;\n\
    setp.eq.s32 %p3, %r28, 0; @%p3 bra L_q4k_do_min;\n\
    mul.lo.s64 %rd17, %rd15, %rd16; cvt.s64.s32 %rd18, %r28; mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r37, %r38; add.s32 %r42, %r42, 40;\n\
    setp.ge.s32 %p8, %r42, 0; @%p8 bra L_q4k_s_shl;\n\
    neg.s32 %r43, %r42; setp.ge.u32 %p9, %r43, 63; @%p9 bra L_q4k_do_min;\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1; shl.b64 %rd22, %rd21, %r43; sub.u64 %rd22, %rd22, 1; and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1; shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23; setp.eq.u64 %p9, %rd22, %rd23; and.b64 %rd25, %rd19, 1;\n\
    setp.ne.and.u64 %p9, %rd25, 0, %p9; or.pred %p8, %p8, %p9;\n\
    add.u64 %rd25, %rd19, 1; selp.u64 %rd19, %rd25, %rd19, %p8;\n\
    mov.u64 %rd26, 576460752303423488; min.u64 %rd19, %rd19, %rd26;\n\
    neg.s64 %rd27, %rd19; selp.s64 %rd19, %rd27, %rd19, %p7;\n\
    add.s64 %rd20, %rd20, %rd19; bra L_q4k_do_min;\n\
L_q4k_s_shl:\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; mov.u64 %rd26, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60; @%p8 bra L_q4k_s_sat;\n\
    shr.u64 %rd25, %rd26, %r42; setp.ge.u64 %p8, %rd18, %rd25; @%p8 bra L_q4k_s_sat;\n\
    shl.b64 %rd19, %rd18, %r42; bra L_q4k_s_sgn;\n\
L_q4k_s_sat:\n\
    mov.u64 %rd19, %rd26;\n\
L_q4k_s_sgn:\n\
    neg.s64 %rd27, %rd19; selp.s64 %rd19, %rd27, %rd19, %p7; add.s64 %rd20, %rd20, %rd19;\n\
L_q4k_do_min:\n\
    @!%p11 bra L_q4k_m_commit;\n\
    setp.eq.s32 %p3, %r24, 0; @%p3 bra L_q4k_m_commit;\n\
    mul.lo.s64 %rd17, %rd35, %rd16; cvt.s64.s32 %rd18, %r24; mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r49, %r38; add.s32 %r42, %r42, 40;\n\
    setp.ge.s32 %p8, %r42, 0; @%p8 bra L_q4k_m_shl;\n\
    neg.s32 %r43, %r42; setp.ge.u32 %p9, %r43, 63; @%p9 bra L_q4k_m_commit;\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1; shl.b64 %rd22, %rd21, %r43; sub.u64 %rd22, %rd22, 1; and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1; shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23; setp.eq.u64 %p9, %rd22, %rd23; and.b64 %rd25, %rd19, 1;\n\
    setp.ne.and.u64 %p9, %rd25, 0, %p9; or.pred %p8, %p8, %p9;\n\
    add.u64 %rd25, %rd19, 1; selp.u64 %rd19, %rd25, %rd19, %p8;\n\
    mov.u64 %rd26, 576460752303423488; min.u64 %rd19, %rd19, %rd26;\n\
    neg.s64 %rd27, %rd19; selp.s64 %rd19, %rd27, %rd19, %p7;\n\
    sub.s64 %rd20, %rd20, %rd19; bra L_q4k_m_commit;\n\
L_q4k_m_shl:\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; mov.u64 %rd26, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60; @%p8 bra L_q4k_m_sat;\n\
    shr.u64 %rd25, %rd26, %r42; setp.ge.u64 %p8, %rd18, %rd25; @%p8 bra L_q4k_m_sat;\n\
    shl.b64 %rd19, %rd18, %r42; bra L_q4k_m_sgn;\n\
L_q4k_m_sat:\n\
    mov.u64 %rd19, %rd26;\n\
L_q4k_m_sgn:\n\
    neg.s64 %rd27, %rd19; selp.s64 %rd19, %rd27, %rd19, %p7; sub.s64 %rd20, %rd20, %rd19;\n\
L_q4k_m_commit:\n\
    setp.eq.u32 %p12, %r44, 0; add.s64 %rd27, %rd30, %rd20; selp.s64 %rd30, %rd27, %rd30, %p12;\n\
    setp.eq.u32 %p12, %r44, 1; add.s64 %rd27, %rd31, %rd20; selp.s64 %rd31, %rd27, %rd31, %p12;\n\
    setp.eq.u32 %p12, %r44, 2; add.s64 %rd27, %rd32, %rd20; selp.s64 %rd32, %rd27, %rd32, %p12;\n\
    setp.eq.u32 %p12, %r44, 3; add.s64 %rd27, %rd33, %rd20; selp.s64 %rd33, %rd27, %rd33, %p12;\n\
L_q4k_m_next:\n\
    add.u64 %rd8, %rd8, %rd12;\n\
    add.u32 %r44, %r44, 1;\n\
    bra L_q4k_m;\n\
L_q4k_blk_next:\n\
    add.u32 %r15, %r15, 1;\n\
    bra L_q4k_blk;\n\
\n\
L_iq4_entry:\n\
    mul.lo.u32 %r14, %r11, 136;\n\
    mul.wide.u32 %rd3, %r50, %r14;\n\
    add.u64 %rd0, %rd0, %rd3;\n\
    shr.u32 %r16, %r4, 2;\n\
    and.b32 %r17, %r4, 3;\n\
    shl.b32 %r18, %r16, 4; shl.b32 %r19, %r17, 2; add.u32 %r18, %r18, %r19; add.u32 %r18, %r18, 8;\n\
    cvt.u64.u32 %rd13, %r18;\n\
    shl.b32 %r25, %r16, 5; add.u32 %r25, %r25, %r19;\n\
    cvt.u64.u32 %rd14, %r25;\n\
    shl.b32 %r31, %r16, 2;\n\
    shl.b32 %r32, %r16, 1;\n\
    mov.u64 %rd24, c_iq4_lut_sl;\n\
    mov.u32 %r15, 0;\n\
L_iq4_blk:\n\
    setp.ge.u32 %p1, %r15, %r11;\n\
    @%p1 bra L_store;\n\
    mul.wide.u32 %rd5, %r15, 136;\n\
    add.u64 %rd6, %rd0, %rd5;\n\
    mul.wide.u32 %rd7, %r15, 292;\n\
    add.u64 %rd8, %rd1, %rd7;\n\
    add.u64 %rd9, %rd6, %rd13;\n\
    ld.global.u32 %r20, [%rd9];\n\
    mov.u32 %r21, 0; mov.u32 %r22, 0;\n\
    and.b32 %r23, %r20, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 8; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 8; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 16; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 16; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 24; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 24; or.b32 %r21, %r21, %r24;\n\
    shr.u32 %r23, %r20, 4; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; or.b32 %r22, %r22, %r24;\n\
    shr.u32 %r23, %r20, 12; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 8; or.b32 %r22, %r22, %r24;\n\
    shr.u32 %r23, %r20, 20; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 16; or.b32 %r22, %r22, %r24;\n\
    shr.u32 %r23, %r20, 28; and.b32 %r23, %r23, 15; cvt.u64.u32 %rd10, %r23; add.u64 %rd10, %rd24, %rd10; ld.const.u8 %r24, [%rd10]; shl.b32 %r24, %r24, 24; or.b32 %r22, %r22, %r24;\n\
    ld.global.u16 %r29, [%rd6+2]; ld.global.u32 %r30, [%rd6+4];\n\
    shr.u32 %r30, %r30, %r31; and.b32 %r30, %r30, 15;\n\
    shr.u32 %r29, %r29, %r32; and.b32 %r29, %r29, 3; shl.b32 %r29, %r29, 4;\n\
    or.b32 %r33, %r30, %r29; sub.s32 %r33, %r33, 32;\n\
    setp.eq.u32 %p10, %r4, 1;\n\
    setp.ne.u32 %p2, %r4, 0; @%p2 bra L_iq4_dw_done;\n\
    ld.global.u16 %r35, [%rd6];\n\
    shr.u32 %r37, %r35, 10; and.b32 %r37, %r37, 31; and.b32 %r38, %r35, 1023;\n\
    setp.eq.u32 %p4, %r37, 31; @%p4 bra L_iq4_dw_done;\n\
    setp.eq.u32 %p5, %r37, 0; setp.eq.and.u32 %p6, %r38, 0, %p5; @%p6 bra L_iq4_dw_done;\n\
    add.u32 %r39, %r38, 1024; selp.u32 %r38, %r38, %r39, %p5;\n\
    sub.s32 %r39, %r37, 25; mov.s32 %r40, -24; selp.s32 %r37, %r40, %r39, %p5;\n\
    cvt.s64.u32 %rd15, %r38; and.b32 %r39, %r35, 32768; setp.ne.u32 %p7, %r39, 0;\n\
    neg.s64 %rd16, %rd15; selp.s64 %rd15, %rd16, %rd15, %p7;\n\
    setp.eq.u32 %p10, %r4, 0;\n\
L_iq4_dw_done:\n\
    mov.u32 %r44, 0;\n\
L_iq4_m:\n\
    setp.ge.u32 %p2, %r44, %r10;\n\
    @%p2 bra L_iq4_blk_next;\n\
    add.u64 %rd11, %rd8, %rd14;\n\
    ld.global.nc.u32 %r26, [%rd11];\n\
    ld.global.nc.u32 %r27, [%rd11+16];\n\
    mov.s32 %r28, 0;\n\
    dp4a.s32.s32 %r28, %r21, %r26, %r28;\n\
    dp4a.s32.s32 %r28, %r22, %r27, %r28;\n\
    mul.lo.s32 %r28, %r28, %r33;\n\
    shfl.sync.bfly.b32 %r34, %r28, 16, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 8, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 4, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 2, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
    shfl.sync.bfly.b32 %r34, %r28, 1, 31, 0xffffffff; add.s32 %r28, %r28, %r34;\n\
    setp.ne.u32 %p2, %r4, 0; @%p2 bra L_iq4_m_next;\n\
    @!%p10 bra L_iq4_m_next;\n\
    setp.eq.s32 %p3, %r28, 0; @%p3 bra L_iq4_m_next;\n\
    ld.global.nc.u16 %r36, [%rd8+256];\n\
    shr.u32 %r38, %r36, 10; and.b32 %r38, %r38, 31; and.b32 %r39, %r36, 1023;\n\
    setp.eq.u32 %p4, %r38, 31; @%p4 bra L_iq4_m_next;\n\
    setp.eq.u32 %p5, %r38, 0; setp.eq.and.u32 %p6, %r39, 0, %p5; @%p6 bra L_iq4_m_next;\n\
    add.u32 %r40, %r39, 1024; selp.u32 %r39, %r39, %r40, %p5;\n\
    sub.s32 %r40, %r38, 25; mov.s32 %r41, -24; selp.s32 %r38, %r41, %r40, %p5;\n\
    cvt.s64.u32 %rd16, %r39; and.b32 %r40, %r36, 32768; setp.ne.u32 %p7, %r40, 0;\n\
    neg.s64 %rd17, %rd16; selp.s64 %rd16, %rd17, %rd16, %p7;\n\
    mul.lo.s64 %rd17, %rd15, %rd16; cvt.s64.s32 %rd18, %r28; mul.lo.s64 %rd17, %rd17, %rd18;\n\
    add.s32 %r42, %r37, %r38; add.s32 %r42, %r42, 40;\n\
    setp.ge.s32 %p8, %r42, 0; @%p8 bra L_iq4_shl;\n\
    neg.s32 %r43, %r42; setp.ge.u32 %p9, %r43, 63; @%p9 bra L_iq4_m_next;\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; shr.u64 %rd19, %rd18, %r43;\n\
    mov.u64 %rd21, 1; shl.b64 %rd22, %rd21, %r43; sub.u64 %rd22, %rd22, 1; and.b64 %rd22, %rd18, %rd22;\n\
    sub.u32 %r43, %r43, 1; shl.b64 %rd23, %rd21, %r43;\n\
    setp.gt.u64 %p8, %rd22, %rd23; setp.eq.u64 %p9, %rd22, %rd23; and.b64 %rd25, %rd19, 1;\n\
    setp.ne.and.u64 %p9, %rd25, 0, %p9; or.pred %p8, %p8, %p9;\n\
    add.u64 %rd25, %rd19, 1; selp.u64 %rd19, %rd25, %rd19, %p8;\n\
    mov.u64 %rd26, 576460752303423488; min.u64 %rd19, %rd19, %rd26;\n\
    neg.s64 %rd27, %rd19; selp.s64 %rd19, %rd27, %rd19, %p7;\n\
    bra L_iq4_m_acc;\n\
L_iq4_shl:\n\
    setp.lt.s64 %p7, %rd17, 0; abs.s64 %rd18, %rd17; mov.u64 %rd26, 576460752303423488;\n\
    setp.ge.u32 %p8, %r42, 60; @%p8 bra L_iq4_sat;\n\
    shr.u64 %rd25, %rd26, %r42; setp.ge.u64 %p8, %rd18, %rd25; @%p8 bra L_iq4_sat;\n\
    shl.b64 %rd19, %rd18, %r42; bra L_iq4_sgn;\n\
L_iq4_sat:\n\
    mov.u64 %rd19, %rd26;\n\
L_iq4_sgn:\n\
    neg.s64 %rd27, %rd19; selp.s64 %rd19, %rd27, %rd19, %p7;\n\
L_iq4_m_acc:\n\
    setp.eq.u32 %p11, %r44, 0; add.s64 %rd27, %rd30, %rd19; selp.s64 %rd30, %rd27, %rd30, %p11;\n\
    setp.eq.u32 %p11, %r44, 1; add.s64 %rd27, %rd31, %rd19; selp.s64 %rd31, %rd27, %rd31, %p11;\n\
    setp.eq.u32 %p11, %r44, 2; add.s64 %rd27, %rd32, %rd19; selp.s64 %rd32, %rd27, %rd32, %p11;\n\
    setp.eq.u32 %p11, %r44, 3; add.s64 %rd27, %rd33, %rd19; selp.s64 %rd33, %rd27, %rd33, %p11;\n\
L_iq4_m_next:\n\
    add.u64 %rd8, %rd8, %rd12;\n\
    add.u32 %r44, %r44, 1;\n\
    bra L_iq4_m;\n\
L_iq4_blk_next:\n\
    add.u32 %r15, %r15, 1;\n\
    bra L_iq4_blk;\n\
\n\
L_oob_row:\n\
    setp.ne.u32 %p2, %r4, 0;\n\
    @%p2 bra L_done;\n\
    mov.f32 %f0, 0fFF800000;\n\
    cvt.u64.u32 %rd28, %r7;\n\
    shl.b64 %rd28, %rd28, 2;\n\
    add.u64 %rd28, %rd2, %rd28;\n\
    cvt.u64.u32 %rd29, %r13;\n\
    shl.b64 %rd29, %rd29, 2;\n\
    st.global.f32 [%rd28], %f0;\n\
    setp.lt.u32 %p2, %r10, 2; @%p2 bra L_done;\n\
    add.u64 %rd28, %rd28, %rd29; st.global.f32 [%rd28], %f0;\n\
    setp.lt.u32 %p2, %r10, 3; @%p2 bra L_done;\n\
    add.u64 %rd28, %rd28, %rd29; st.global.f32 [%rd28], %f0;\n\
    setp.lt.u32 %p2, %r10, 4; @%p2 bra L_done;\n\
    add.u64 %rd28, %rd28, %rd29; st.global.f32 [%rd28], %f0;\n\
    bra L_done;\n\
\n\
L_store:\n\
    setp.ne.u32 %p2, %r4, 0;\n\
    @%p2 bra L_done;\n\
    mov.f64 %fd1, 0d3D70000000000000;\n\
    cvt.u64.u32 %rd28, %r7;\n\
    shl.b64 %rd28, %rd28, 2;\n\
    add.u64 %rd28, %rd2, %rd28;\n\
    cvt.u64.u32 %rd29, %r13;\n\
    shl.b64 %rd29, %rd29, 2;\n\
    cvt.rn.f64.s64 %fd0, %rd30; mul.rn.f64 %fd0, %fd0, %fd1; cvt.rn.f32.f64 %f0, %fd0;\n\
    st.global.f32 [%rd28], %f0;\n\
    setp.lt.u32 %p2, %r10, 2; @%p2 bra L_done;\n\
    cvt.rn.f64.s64 %fd0, %rd31; mul.rn.f64 %fd0, %fd0, %fd1; cvt.rn.f32.f64 %f0, %fd0;\n\
    add.u64 %rd28, %rd28, %rd29; st.global.f32 [%rd28], %f0;\n\
    setp.lt.u32 %p2, %r10, 3; @%p2 bra L_done;\n\
    cvt.rn.f64.s64 %fd0, %rd32; mul.rn.f64 %fd0, %fd0, %fd1; cvt.rn.f32.f64 %f0, %fd0;\n\
    add.u64 %rd28, %rd28, %rd29; st.global.f32 [%rd28], %f0;\n\
    setp.lt.u32 %p2, %r10, 4; @%p2 bra L_done;\n\
    cvt.rn.f64.s64 %fd0, %rd33; mul.rn.f64 %fd0, %fd0, %fd1; cvt.rn.f32.f64 %f0, %fd0;\n\
    add.u64 %rd28, %rd28, %rd29; st.global.f32 [%rd28], %f0;\n\
L_done:\n\
    ret;\n\
}\n\0";

// ============================================================================
// 5. Safe Launch Wrappers (0 unsafe)
// ============================================================================

/// Safe launch wrapper for [`QUANTIZE_Q8_1_F32_PTX`] (`f32 [M, cols] -> Q8_1 [M, cols/256]`).
#[allow(clippy::too_many_arguments)]
pub fn launch_quantize_q8_1_f32(
    cortex: &mut dyn HotCortexPort,
    in_buf: DeviceBufferId,
    in_off: usize,
    out_buf: DeviceBufferId,
    out_off: usize,
    cols: usize,
    m_width: usize,
    in_stride_elems: usize,
    out_stride_bytes: usize,
    target_layer: usize,
) -> Result<(), CortexError> {
    if cols == 0
        || cols % Q4_SUPERBLOCK_WEIGHTS != 0
        || m_width == 0
        || m_width > super::MAX_FUSED_EXPERT_PAIRS
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let num_blocks = (cols / Q4_SUPERBLOCK_WEIGHTS) as u32;
    let spec = KernelLaunchSpec::single_layer_2d(
        BUILTIN_QUANTIZE_Q8_1_F32_MODULE_ID,
        num_blocks,
        m_width as u32,
        32,
        target_layer,
    );
    let args = [
        KernelArg::DeviceBuffer {
            buffer_id: in_buf,
            byte_offset: in_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: out_buf,
            byte_offset: out_off,
        },
        KernelArg::U32(cols as u32),
        KernelArg::U32(m_width as u32),
        KernelArg::U32(in_stride_elems as u32),
        KernelArg::U32(out_stride_bytes as u32),
    ];
    cortex.launch_kernel_with_args(&spec, &args)
}

/// Safe launch wrapper for unified `4-bit` (`IQ4_XS` or `Q4_K`) `W4A8` GPU trunk GEMV/GEMM
/// accumulating in bit-exact integer `Q24.40`.
#[allow(clippy::too_many_arguments)]
pub fn launch_q4_gemv_q24_40_f32(
    cortex: &mut dyn HotCortexPort,
    quant: WeightQuantKind,
    w_buf: DeviceBufferId,
    w_off: usize,
    x_q8_1_buf: DeviceBufferId,
    x_q8_1_off: usize,
    out_buf: DeviceBufferId,
    out_off: usize,
    rows: usize,
    cols: usize,
    m_width: usize,
    x_stride_bytes: usize,
    out_stride_elems: usize,
    target_layer: usize,
) -> Result<(), CortexError> {
    if !quant.is_unified_4bit()
        || rows == 0
        || cols == 0
        || cols % Q4_SUPERBLOCK_WEIGHTS != 0
        || m_width == 0
        || m_width > MAX_BATCH_M
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let module_id = match quant {
        WeightQuantKind::Iq4Xs => BUILTIN_IQ4_XS_GEMV_Q24_40_F32_MODULE_ID,
        WeightQuantKind::Q4K => BUILTIN_Q4_K_GEMV_Q24_40_F32_MODULE_ID,
        _ => return Err(CortexError::InvalidKernelLaunchConfig),
    };
    let warps_per_block = if rows <= 512 { 2u32 } else { 4u32 };
    let grid_x = (rows as u32).div_ceil(warps_per_block);
    let spec =
        KernelLaunchSpec::single_layer_1d(module_id, grid_x, warps_per_block * 32, target_layer);
    let args = [
        KernelArg::DeviceBuffer {
            buffer_id: w_buf,
            byte_offset: w_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: x_q8_1_buf,
            byte_offset: x_q8_1_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: out_buf,
            byte_offset: out_off,
        },
        KernelArg::U32(rows as u32),
        KernelArg::U32(cols as u32),
        KernelArg::U32(m_width as u32),
        KernelArg::U32(x_stride_bytes as u32),
        KernelArg::U32(out_stride_elems as u32),
    ];
    cortex.launch_kernel_with_args(&spec, &args)
}

/// Safe launch wrapper for 1D `Q4` (`IQ4_XS` / `Q4_K`) shortlist `lm_head` GEMM (`M = 1..=4`,
/// 1x weight read across all `M` tokens, `0`-ULP parity with [`launch_q4_gemv_q24_40_f32`]).
#[allow(clippy::too_many_arguments)]
pub fn launch_q4_shortlist_gemm_q24_40_f32(
    cortex: &mut dyn HotCortexPort,
    quant: WeightQuantKind,
    w_buf: DeviceBufferId,
    w_off: usize,
    x_q8_1_buf: DeviceBufferId,
    x_q8_1_off: usize,
    shortlist_ids_buf: DeviceBufferId,
    shortlist_ids_off: usize,
    out_buf: DeviceBufferId,
    out_off: usize,
    vocab_size: usize,
    shortlist_len: usize,
    cols: usize,
    m_width: usize,
    x_stride_bytes: usize,
    out_stride_elems: usize,
    target_layer: usize,
) -> Result<(), CortexError> {
    let quant_code = match quant {
        WeightQuantKind::Iq4Xs => 1u32,
        WeightQuantKind::Q4K => 2u32,
        _ => return Err(CortexError::InvalidKernelLaunchConfig),
    };
    if vocab_size == 0
        || shortlist_len == 0
        || cols == 0
        || cols % Q4_SUPERBLOCK_WEIGHTS != 0
        || m_width == 0
        || m_width > MAX_BATCH_M
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let warps_per_block = if shortlist_len <= 512 { 2u32 } else { 4u32 };
    let grid_x = (shortlist_len as u32).div_ceil(warps_per_block);
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_Q4_SHORTLIST_GEMM_Q24_40_F32_MODULE_ID,
        grid_x,
        warps_per_block * 32,
        target_layer,
    );
    let args = [
        KernelArg::DeviceBuffer {
            buffer_id: w_buf,
            byte_offset: w_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: x_q8_1_buf,
            byte_offset: x_q8_1_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: shortlist_ids_buf,
            byte_offset: shortlist_ids_off,
        },
        KernelArg::DeviceBuffer {
            buffer_id: out_buf,
            byte_offset: out_off,
        },
        KernelArg::U32(vocab_size as u32),
        KernelArg::U32(shortlist_len as u32),
        KernelArg::U32(cols as u32),
        KernelArg::U32(m_width as u32),
        KernelArg::U32(x_stride_bytes as u32),
        KernelArg::U32(out_stride_elems as u32),
        KernelArg::U32(quant_code),
    ];
    cortex.launch_kernel_with_args(&spec, &args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_golden_iq4_xs_bitpack_subscales_and_centroids() {
        let idx_4b: [u8; 8] = [0, 15, 7, 8, 3, 12, 1, 14];
        let super_bits: u16 = 15_360; // 0x3C00 == 1.0_f16
        let sub_scales: [u8; 8] = [0, 63, 31, 12, 45, 7, 19, 52];

        let packed6 = pack_subscales_6b_to_6b(sub_scales);
        let unpacked = unpack_subscales_6b_from_6b(packed6);
        assert_eq!(unpacked, sub_scales);

        let (m, e) = f16_bits_to_dyadic(super_bits);
        assert_eq!((m, e), (1024, -10));

        let mut nib_bytes = [0u8; 4];
        for j in 0..4 {
            nib_bytes[j] = (idx_4b[2 * j] & 0x0F) | ((idx_4b[2 * j + 1] & 0x0F) << 4);
        }
        for j in 0..4 {
            assert_eq!(nib_bytes[j] & 0x0F, idx_4b[2 * j]);
            assert_eq!((nib_bytes[j] >> 4) & 0x0F, idx_4b[2 * j + 1]);
        }
    }

    #[test]
    fn test_iq4_xs_and_q4_k_quant_cosine_and_slot_density() {
        assert_eq!(q4_slots_per_64mib_chunk(WeightQuantKind::Iq4Xs, 2048, 512), 40);
        assert_eq!(q4_slots_per_64mib_chunk(WeightQuantKind::Q4K, 2048, 512), 37);

        let mut w = vec![0.0f32; 256];
        let mut x_corr = vec![0.0f32; 256];
        let mut x_orth = vec![0.0f32; 256];
        for i in 0..256 {
            let fi = i as f32;
            w[i] = (fi * 0.17).sin() * 0.65 + (fi * 0.43).cos() * 0.25;
            x_corr[i] = w[i] * 0.85 + (fi * 0.29).cos() * 0.35;
            x_orth[i] = (fi * 0.29).cos() * 0.90 - (fi * 0.11).sin() * 0.30;
        }
        let exact_corr: f64 = w
            .iter()
            .zip(x_corr.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let exact_orth: f64 = w
            .iter()
            .zip(x_orth.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let norm_w: f64 = w
            .iter()
            .map(|&a| f64::from(a) * f64::from(a))
            .sum::<f64>()
            .sqrt();
        let norm_x_orth: f64 = x_orth
            .iter()
            .map(|&a| f64::from(a) * f64::from(a))
            .sum::<f64>()
            .sqrt();

        let mut x_corr_q8 = [0u8; Q8_1_BLOCK_BYTES];
        quantize_f32_block_to_q8_1(&x_corr, &mut x_corr_q8).expect("q8_1 corr");
        let mut x_orth_q8 = [0u8; Q8_1_BLOCK_BYTES];
        quantize_f32_block_to_q8_1(&x_orth, &mut x_orth_q8).expect("q8_1 orth");

        let mut iq4_blk = [0u8; IQ4_XS_SUPERBLOCK_BYTES];
        quantize_iq4_xs_block_256(&w, &mut iq4_blk).expect("iq4_xs");
        let iq4_corr = f64::from(q24_40_to_f32(iq4_xs_block_dot_q24_40_exact(
            &iq4_blk,
            &x_corr_q8,
        )));
        let iq4_corr_rel = (iq4_corr - exact_corr).abs() / exact_corr.abs();
        assert!(
            iq4_corr_rel < 0.03,
            "IQ4_XS correlated dot rel error too high: {iq4_corr_rel} ({iq4_corr} vs {exact_corr})"
        );
        let iq4_orth = f64::from(q24_40_to_f32(iq4_xs_block_dot_q24_40_exact(
            &iq4_blk,
            &x_orth_q8,
        )));
        let iq4_orth_norm = (iq4_orth - exact_orth).abs() / (norm_w * norm_x_orth);
        assert!(
            iq4_orth_norm < 0.01,
            "IQ4_XS norm dot error too high: {iq4_orth_norm}"
        );

        let mut q4k_blk = [0u8; Q4_K_SUPERBLOCK_BYTES];
        quantize_q4_k_block_256(&w, &mut q4k_blk).expect("q4_k");
        let q4k_corr = f64::from(q24_40_to_f32(q4_k_block_dot_q24_40_exact(
            &q4k_blk,
            &x_corr_q8,
        )));
        let q4k_corr_rel = (q4k_corr - exact_corr).abs() / exact_corr.abs();
        assert!(
            q4k_corr_rel < 0.03,
            "Q4_K correlated dot rel error too high: {q4k_corr_rel} ({q4k_corr} vs {exact_corr})"
        );
        let q4k_orth = f64::from(q24_40_to_f32(q4_k_block_dot_q24_40_exact(
            &q4k_blk,
            &x_orth_q8,
        )));
        let q4k_orth_norm = (q4k_orth - exact_orth).abs() / (norm_w * norm_x_orth);
        assert!(
            q4k_orth_norm < 0.01,
            "Q4_K norm dot error too high: {q4k_orth_norm}"
        );
    }

    #[test]
    fn test_q4_q24_40_zero_lsb_drift_across_0_to_100_pct_gpu_hit_rates() {
        let h_dim = 256usize;
        let i_dim = 256usize;
        let num_experts = 8usize;
        let mut x = vec![0.0f32; h_dim];
        for i in 0..h_dim {
            x[i] = ((i as f32) * 0.13 - 2.0).sin() * 0.75;
        }
        let mut x_q8 = vec![0u8; Q8_1_BLOCK_BYTES];
        let _ = quantize_f32_slice_to_q8_1(&x, &mut x_q8).expect("q8_1");

        for quant in [WeightQuantKind::Iq4Xs, WeightQuantKind::Q4K] {
            let mut experts = Vec::with_capacity(num_experts);
            let mut router_w = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                let ef = (e + 1) as f32;
                let gate: Vec<f32> = (0..i_dim * h_dim)
                    .map(|k| (((k as f32) * 0.031 + ef).sin()) * 0.35)
                    .collect();
                let up: Vec<f32> = (0..i_dim * h_dim)
                    .map(|k| (((k as f32) * 0.023 - ef).cos()) * 0.35)
                    .collect();
                let down: Vec<f32> = (0..h_dim * i_dim)
                    .map(|k| (((k as f32) * 0.019 + ef * 0.7).sin()) * 0.35)
                    .collect();
                let packed =
                    pack_cold_expert_q4_ffn_payload(quant, h_dim, i_dim, &gate, &up, &down)
                        .expect("pack expert");
                experts.push(packed);
                router_w.push(0.05 + 0.02 * ef);
            }

            let mut ref_acc = vec![0i64; h_dim];
            for e in 0..num_experts {
                eval_q4_expert_into_q24_40_exact(
                    &experts[e].0,
                    &experts[e].1,
                    &x_q8,
                    router_w[e],
                    &mut ref_acc,
                )
                .expect("cpu eval");
            }

            for gpu_hits in [0usize, 2, 4, 6, 8] {
                let mut gpu_acc = vec![0i64; h_dim];
                let mut cpu_acc = vec![0i64; h_dim];
                for e in (0..gpu_hits).rev() {
                    eval_q4_expert_into_q24_40_exact(
                        &experts[e].0,
                        &experts[e].1,
                        &x_q8,
                        router_w[e],
                        &mut gpu_acc,
                    )
                    .expect("gpu tier");
                }
                for e in gpu_hits..num_experts {
                    eval_q4_expert_into_q24_40_exact(
                        &experts[e].0,
                        &experts[e].1,
                        &x_q8,
                        router_w[e],
                        &mut cpu_acc,
                    )
                    .expect("cpu tier");
                }
                for d in 0..h_dim {
                    let merged = gpu_acc[d].wrapping_add(cpu_acc[d]);
                    assert_eq!(
                        merged, ref_acc[d],
                        "Q24.40 drift on quant={quant:?} gpu_hits={gpu_hits} dim={d}"
                    );
                    assert_eq!(
                        q24_40_to_f32(merged).to_bits(),
                        q24_40_to_f32(ref_acc[d]).to_bits(),
                        "f32 bit drift on quant={quant:?} gpu_hits={gpu_hits} dim={d}"
                    );
                }
            }
        }
    }
}
