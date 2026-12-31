// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Clause 11 PLE RAM `W-TinyLFU` cache policy, `SplitMix64` 16-head `PleNgramHasher`, and
//! 4-step binary-midpoint `Nf4G32Quantizer` (`0` unsafe, `0` OS I/O, `0` external crates).

use saebyeok_contract::{
    PLE_CANONICAL_ROWS_PER_SHARD, PLE_HEAD_DIM, PLE_NF4_CODEBOOK_F32, PLE_NF4_G32_ROW_BYTES,
    PLE_QWEN4_HEAD_OFFSETS, PLE_QWEN4_HEAD_VOCAB_SIZES, PLE_QWEN4_LAYER_MULTIPLIERS,
    PLE_TOTAL_HEADS,
};

use crate::safetensors::f16_le_to_f32;

pub const QWEN4_VOCAB_SIZE: u64 = 248_320;
pub const QWEN4_EOS_TOKEN_ID: u64 = 248_044;
pub const QWEN4_HIDDEN_DIM: usize = 2048;
pub const QWEN4_HC_COUNT: usize = 4;
pub const QWEN4_HC_LOWRANK: usize = 256;
pub const QWEN4_NUM_LAYERS: usize = 40;
pub const QWEN4_TOP_K: usize = 8;

pub const PLE_NGRAM_SIZE: usize = 3;
pub const PLE_HEADS_PER_NGRAM: usize = 8;
pub const PLE_SHARDS: usize = 128;
pub const PLE_ROWS_PER_SHARD: u64 = PLE_CANONICAL_ROWS_PER_SHARD as u64;
pub const PLE_PADDED_VOCAB_ROWS: u64 = (PLE_SHARDS as u64) * PLE_ROWS_PER_SHARD;

/// SplitMix64 Weyl increment added BEFORE Stafford-13 bit-mixing in HF `modeling_qwen4_moe.py`.
pub const SPLITMIX64_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Clause 11 hard `2.00 GiB` PLE RAM cache cap (`MiB`).
pub const PLE_MAX_CACHE_CAP_MIB: f64 = 2048.0;
/// `0 B` swap Linux emergency free-RAM reserve (`MiB`).
pub const OS_EMERGENCY_RESERVE_MIB: f64 = 512.0;
/// Downward quantization granularity for PLE RAM sub-arenas (`16 MiB`).
pub const PLE_SUBARENA_QUANT_MIB: f64 = 16.0;
/// Packed `NF4_G32` RAM cache slot footprint (`68 B` payload + `8 B` metadata = `76 B/slot`).
pub const PLE_CACHE_SLOT_BYTES: usize = 76;

/// Strict IEEE-754 binary16 maximum finite magnitude (`65504.0`).
pub const FP16_MAX_F64: f64 = 65_504.0;
pub const FP16_MAX_F32: f32 = 65_504.0;

/// Exact 16-entry NormalFloat4 (`NF4`, Dettmers et al. NeurIPS 2023) codebook in `f64`.
pub const NF4_CODEBOOK_F64: [f64; 16] = [
    -1.0,
    -0.696_192_800_998_687_7,
    -0.525_073_051_452_636_7,
    -0.394_917_488_098_144_53,
    -0.284_441_381_692_886_35,
    -0.184_773_430_228_233_34,
    -0.091_050_036_251_544_95,
    0.0,
    0.079_580_299_556_255_34,
    0.160_930_201_411_247_25,
    0.246_112_301_945_686_34,
    0.337_915_241_718_292_24,
    0.440_709_829_330_444_34,
    0.562_617_003_917_694_1,
    0.722_956_836_223_602_3,
    1.0,
];

/// Compile-time 15-entry exact midpoints between adjacent [`NF4_CODEBOOK_F64`] centroids
/// enabling 4-step branchless binary search (`~8x` faster than 16-entry linear scan).
pub const NF4_MIDPOINTS_F64: [f64; 15] = {
    let mut mids = [0.0f64; 15];
    let mut i = 0usize;
    while i < 15 {
        mids[i] = 0.5 * (NF4_CODEBOOK_F64[i] + NF4_CODEBOOK_F64[i + 1]);
        i += 1;
    }
    mids
};

/// 4-step branchless complete-binary-tree nearest-centroid search over [`NF4_MIDPOINTS_F64`],
/// preserving deterministic smaller-index tie-breaking (`norm_v <= mid[i] -> i`).
#[inline]
#[must_use]
pub fn nf4_nearest_code_idx(norm_v: f64) -> usize {
    let b3 = usize::from(norm_v > NF4_MIDPOINTS_F64[7]) << 3;
    let b2 = b3 + (usize::from(norm_v > NF4_MIDPOINTS_F64[b3 + 3]) << 2);
    let b1 = b2 + (usize::from(norm_v > NF4_MIDPOINTS_F64[b2 + 1]) << 1);
    b1 + usize::from(norm_v > NF4_MIDPOINTS_F64[b1])
}

/// Result of evaluating [`PleRamCachePolicy::compute_budget`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PleRamBudgetDecision {
    pub free_ram_mib: f64,
    pub budget_mib: f64,
    pub max_cached_rows: usize,
    pub ram_pressure: bool,
}

/// Pure Clause 11 PLE RAM cache sizing and `W-TinyLFU` eviction policy (`0` I/O, fail-closed).
pub struct PleRamCachePolicy;

impl PleRamCachePolicy {
    #[must_use]
    pub fn compute_budget(
        ram_total_mib: f64,
        fixed_rss_mib: f64,
        desktop_extra_mib: f64,
    ) -> PleRamBudgetDecision {
        if !ram_total_mib.is_finite()
            || !fixed_rss_mib.is_finite()
            || !desktop_extra_mib.is_finite()
            || ram_total_mib <= 0.0
            || fixed_rss_mib < 0.0
            || desktop_extra_mib < 0.0
        {
            return PleRamBudgetDecision {
                free_ram_mib: 0.0,
                budget_mib: 0.0,
                max_cached_rows: 0,
                ram_pressure: true,
            };
        }

        let free_mib = (ram_total_mib - fixed_rss_mib - desktop_extra_mib).max(0.0);
        if free_mib < OS_EMERGENCY_RESERVE_MIB {
            return PleRamBudgetDecision {
                free_ram_mib: free_mib,
                budget_mib: 0.0,
                max_cached_rows: 0,
                ram_pressure: true,
            };
        }

        let raw_cap_mib = PLE_MAX_CACHE_CAP_MIB.min(0.25 * free_mib);
        let sub_arenas = (raw_cap_mib / PLE_SUBARENA_QUANT_MIB).floor();
        let mut budget_mib = sub_arenas * PLE_SUBARENA_QUANT_MIB;
        if free_mib - budget_mib < OS_EMERGENCY_RESERVE_MIB {
            let safe_sub =
                ((free_mib - OS_EMERGENCY_RESERVE_MIB) / PLE_SUBARENA_QUANT_MIB).floor();
            budget_mib = (safe_sub * PLE_SUBARENA_QUANT_MIB).max(0.0);
        }
        let max_rows = ((budget_mib * 1024.0 * 1024.0) / (PLE_CACHE_SLOT_BYTES as f64)).floor()
            as usize;
        let ram_pressure = free_mib < 2048.0;

        PleRamBudgetDecision {
            free_ram_mib: free_mib,
            budget_mib,
            max_cached_rows: max_rows,
            ram_pressure,
        }
    }

    #[must_use]
    pub fn wtinylfu_step(
        counters: &mut [u16],
        candidate_freq: u16,
        victim_freq: u16,
        cache_full: bool,
        do_window_shift: bool,
    ) -> bool {
        if do_window_shift {
            for c in counters.iter_mut() {
                *c >>= 1;
            }
        }
        if !cache_full {
            return true;
        }
        candidate_freq > victim_freq
    }
}

/// Exact HF `modeling_qwen4_moe.py` `SplitMix64` step: adds `SPLITMIX64_GAMMA` BEFORE mixing.
#[inline]
#[must_use]
pub const fn splitmix64_step(state: u64) -> u64 {
    let s = state.wrapping_add(SPLITMIX64_GAMMA);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Reproduce byte-exact `Qwen4-35B-A3B` `ple_embedding.layer_multipliers` (`I64 [3]`).
#[must_use]
pub const fn build_ple_layer_multipliers(layer_index: u64, base_seed: u64) -> [u64; 3] {
    let max_long: u64 = (1u64 << 63) - 1;
    let half_bound: u64 = (max_long / QWEN4_VOCAB_SIZE) / 2;
    let seed0 = base_seed.wrapping_add(10_007u64.wrapping_mul(layer_index));
    let mut out = [0u64; 3];
    let mut p = 0u64;
    while p < 3 {
        let st = seed0.wrapping_add(SPLITMIX64_GAMMA.wrapping_mul(p + 1));
        let rnd = splitmix64_step(st);
        out[p as usize] = 2u64.wrapping_mul(rnd % half_bound).wrapping_add(1);
        p += 1;
    }
    out
}

/// Resolved PLE table coordinates for one of the `16` hashed n-gram heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleNgramRowCoord {
    pub global_row: u64,
    pub shard_id: u32,
    pub local_row: u32,
}

/// Deterministic zero-allocation `Qwen4` 16-head (`8` bigram + `8` trigram) `SplitMix64` PLE hasher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleNgramHasher {
    pub eos_token_id: u64,
    pub rows_per_shard: u64,
    pub layer_multipliers: [u64; 3],
    pub head_vocab_sizes: [u64; PLE_TOTAL_HEADS],
    pub head_offsets: [u64; PLE_TOTAL_HEADS],
}

impl Default for PleNgramHasher {
    fn default() -> Self {
        Self::qwen4_canonical()
    }
}

impl PleNgramHasher {
    #[must_use]
    pub const fn qwen4_canonical() -> Self {
        Self {
            eos_token_id: QWEN4_EOS_TOKEN_ID,
            rows_per_shard: PLE_ROWS_PER_SHARD,
            layer_multipliers: PLE_QWEN4_LAYER_MULTIPLIERS,
            head_vocab_sizes: PLE_QWEN4_HEAD_VOCAB_SIZES,
            head_offsets: PLE_QWEN4_HEAD_OFFSETS,
        }
    }

    #[must_use]
    pub const fn hash_token_16(
        &self,
        w_curr: u64,
        w_prev1: u64,
        w_prev2: u64,
        pos_in_segment: usize,
    ) -> [PleNgramRowCoord; PLE_TOTAL_HEADS] {
        let eos = self.eos_token_id;
        let t0 = if w_curr == eos { eos } else { w_curr };
        let t1 = if pos_in_segment < 1 || w_prev1 == eos {
            eos
        } else {
            w_prev1
        };
        let t2 = if pos_in_segment < 2 || w_prev1 == eos || w_prev2 == eos {
            eos
        } else {
            w_prev2
        };

        let m0 = self.layer_multipliers[0];
        let m1 = self.layer_multipliers[1];
        let m2 = self.layer_multipliers[2];

        let mix_bigram = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
        let mix_trigram = mix_bigram ^ t2.wrapping_mul(m2);

        let rps = if self.rows_per_shard == 0 {
            1
        } else {
            self.rows_per_shard
        };

        let mut out = [PleNgramRowCoord {
            global_row: 0,
            shard_id: 0,
            local_row: 0,
        }; PLE_TOTAL_HEADS];

        let mut h = 0usize;
        while h < PLE_TOTAL_HEADS {
            let mixed = if h < PLE_HEADS_PER_NGRAM {
                mix_bigram
            } else {
                mix_trigram
            };
            let prime = if self.head_vocab_sizes[h] == 0 {
                1
            } else {
                self.head_vocab_sizes[h]
            };
            let global_row = self.head_offsets[h].wrapping_add(mixed % prime);
            let shard_id = (global_row / rps) as u32;
            let local_row = (global_row % rps) as u32;
            out[h] = PleNgramRowCoord {
                global_row,
                shard_id,
                local_row,
            };
            h += 1;
        }
        out
    }
}

/// Convert finite `f64` clamped to `[-65504.0, 65504.0]` into IEEE-754 binary16 bits.
#[must_use]
pub fn f64_to_f16_clamped_bits(val: f64) -> u16 {
    if !val.is_finite() {
        return 0;
    }
    let clamped = val.clamp(-FP16_MAX_F64, FP16_MAX_F64) as f32;
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0 {
        return sign;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7BFF;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let half_mant = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }

    let half_frac = frac >> 13;
    let rem = frac & 0x1FFF;
    let rounded_frac = if rem > 0x1000 || (rem == 0x1000 && (half_frac & 1) != 0) {
        half_frac + 1
    } else {
        half_frac
    };
    if rounded_frac == 0x0400 {
        let next_exp = half_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7BFF;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | (rounded_frac as u16)
}

/// Pure `DHPLE001` `NF4_G32` (`68 B/row`: 64 B packed 4-bit indices + 2 B FP16 row super-scale +
/// 2 B 4x4b subgroup scales) quantizer and zero-allocation dequantizer.
pub struct Nf4G32Quantizer;

impl Nf4G32Quantizer {
    /// Quantize a `128`-dim `f32` PLE row into `68 B` packed `NF4_G32` bytes using hoisted
    /// `inv_eff_s` reciprocal scaling and 4-step branchless binary midpoint search (`~8x` faster).
    #[must_use]
    pub fn quantize_row_128(
        vec128: &[f32; PLE_HEAD_DIM],
        out_packed: &mut [u8; PLE_NF4_G32_ROW_BYTES],
    ) -> f64 {
        out_packed.fill(0);
        let mut vals = [0.0f64; PLE_HEAD_DIM];
        let mut raw_amax = 0.0f64;
        for (dst, &v) in vals.iter_mut().zip(vec128.iter()) {
            let fv = f64::from(v);
            if !fv.is_finite() {
                return 0.0;
            }
            *dst = fv;
            let a = fv.abs();
            if a > raw_amax {
                raw_amax = a;
            }
        }
        if !raw_amax.is_finite() || raw_amax <= 1e-12 {
            return 0.0;
        }

        let clamped_scale = (raw_amax / 15.0).clamp(-FP16_MAX_F64, FP16_MAX_F64);
        let super_bits = f64_to_f16_clamped_bits(clamped_scale);
        let mut super_scale = f64::from(f16_le_to_f32(super_bits.to_le_bytes()));
        if super_scale <= 0.0 || !super_scale.is_finite() {
            let min_pos_bits = f64_to_f16_clamped_bits(clamped_scale.max(6.0e-8));
            super_scale = f64::from(f16_le_to_f32(min_pos_bits.to_le_bytes())).max(1e-12);
            out_packed[64..66].copy_from_slice(&min_pos_bits.to_le_bytes());
        } else {
            out_packed[64..66].copy_from_slice(&super_bits.to_le_bytes());
        }

        let mut recon = [0.0f64; PLE_HEAD_DIM];
        let mut sub_scales_4 = [0u8; 4];

        for g in 0..4usize {
            let g_start = g * 32;
            let grp = &vals[g_start..g_start + 32];
            let mut g_amax = 0.0f64;
            for &v in grp {
                let a = v.abs();
                if a > g_amax {
                    g_amax = a;
                }
            }
            if !g_amax.is_finite() || g_amax <= 1e-12 {
                for j in 0..16usize {
                    out_packed[g * 16 + j] = (7u8) | (7u8 << 4);
                }
                sub_scales_4[g] = 0;
                continue;
            }

            let inv_g = 1.0 / g_amax;
            let mut best_err = f64::INFINITY;
            let mut best_mq: u8 = 1;
            let mut best_idx = [7u8; 32];
            let mut best_recon = [0.0f64; 32];

            for m_q in 1u8..=15u8 {
                let eff_s = super_scale * f64::from(m_q);
                let inv_eff_s = 1.0 / eff_s;
                let mut cand_idx = [0u8; 32];
                let mut cand_recon = [0.0f64; 32];
                let mut sq_err = 0.0f64;
                for (k, &v) in grp.iter().enumerate() {
                    let norm_v = (v * inv_eff_s).clamp(-1.0, 1.0);
                    let best_c_idx = nf4_nearest_code_idx(norm_v);
                    let rv = NF4_CODEBOOK_F64[best_c_idx] * eff_s;
                    cand_idx[k] = best_c_idx as u8;
                    cand_recon[k] = rv;
                    let diff_scaled = (v - rv) * inv_g;
                    sq_err += diff_scaled * diff_scaled;
                }
                if sq_err < best_err {
                    best_err = sq_err;
                    best_mq = m_q;
                    best_idx = cand_idx;
                    best_recon = cand_recon;
                }
            }

            sub_scales_4[g] = best_mq;
            for j in 0..16usize {
                let lo = best_idx[2 * j] & 0x0F;
                let hi = best_idx[2 * j + 1] & 0x0F;
                out_packed[g * 16 + j] = lo | (hi << 4);
            }
            recon[g_start..g_start + 32].copy_from_slice(&best_recon);
        }

        out_packed[66] = (sub_scales_4[0] & 0x0F) | ((sub_scales_4[1] & 0x0F) << 4);
        out_packed[67] = (sub_scales_4[2] & 0x0F) | ((sub_scales_4[3] & 0x0F) << 4);

        let mut recon_amax = 0.0f64;
        for &b in &recon {
            let a = b.abs();
            if a > recon_amax {
                recon_amax = a;
            }
        }
        if !recon_amax.is_finite() || recon_amax <= 1e-12 {
            return 0.0;
        }
        let inv_a = 1.0 / raw_amax;
        let inv_b = 1.0 / recon_amax;
        let mut dot = 0.0f64;
        let mut na_sq = 0.0f64;
        let mut nb_sq = 0.0f64;
        for (&a, &b) in vals.iter().zip(recon.iter()) {
            let sa = a * inv_a;
            let sb = b * inv_b;
            dot += sa * sb;
            na_sq += sa * sa;
            nb_sq += sb * sb;
        }
        let na = na_sq.sqrt();
        let nb = nb_sq.sqrt();
        if na <= 1e-12 || nb <= 1e-12 || !dot.is_finite() || !na.is_finite() || !nb.is_finite() {
            return 0.0;
        }
        let cos_sim = (dot / (na * nb)).clamp(-1.0, 1.0);
        (1.0 - cos_sim).max(0.0)
    }

    /// Zero-allocation hot-loop dequantization of one `68 B` `NF4_G32` row into `out[0..128]`.
    #[inline]
    pub fn dequantize_row_128(
        packed: &[u8; PLE_NF4_G32_ROW_BYTES],
        codebook: &[f32; 16],
        out: &mut [f32; PLE_HEAD_DIM],
    ) {
        let super_scale = f16_le_to_f32([packed[64], packed[65]]);
        if !super_scale.is_finite() || super_scale == 0.0 {
            out.fill(0.0);
            return;
        }
        let sub_scales = [
            f32::from(packed[66] & 0x0F),
            f32::from((packed[66] >> 4) & 0x0F),
            f32::from(packed[67] & 0x0F),
            f32::from((packed[67] >> 4) & 0x0F),
        ];
        for g in 0..4usize {
            let eff_s = super_scale * sub_scales[g];
            let byte_base = g * 16;
            let out_base = g * 32;
            for j in 0..16usize {
                let byte = packed[byte_base + j];
                let lo = usize::from(byte & 0x0F);
                let hi = usize::from((byte >> 4) & 0x0F);
                out[out_base + 2 * j] = codebook[lo] * eff_s;
                out[out_base + 2 * j + 1] = codebook[hi] * eff_s;
            }
        }
    }

    #[inline]
    pub fn dequantize_row_128_default(
        packed: &[u8; PLE_NF4_G32_ROW_BYTES],
        out: &mut [f32; PLE_HEAD_DIM],
    ) {
        Self::dequantize_row_128(packed, &PLE_NF4_CODEBOOK_F32, out);
    }
}
