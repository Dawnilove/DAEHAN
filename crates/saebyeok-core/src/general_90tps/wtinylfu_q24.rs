// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Clause 9 global `W-TinyLFU` periodic `>>= 1` decay, 1-bit Doorkeeper, round-robin cursor,
//! and strictly associative per-term `±2^19`-clamped `Q24.40` (`i64`) cross-tier reduction.

/// Canonical `W-TinyLFU` strict admission predicate (`cand_freq > victim_freq`).
#[inline]
#[must_use]
pub const fn wtinylfu_should_admit(cand_freq: u16, victim_freq: u16) -> bool {
    cand_freq > victim_freq
}

/// Age every frequency counter in-place via logical right shift (`c >>= 1`).
#[inline]
pub fn wtinylfu_decay_shift_slice(counters: &mut [u16]) {
    for c in counters.iter_mut() {
        *c >>= 1;
    }
}

/// Periodic `W-TinyLFU` decay window `W = max(512, 8 * cap_global)`.
#[inline]
#[must_use]
pub const fn wtinylfu_decay_window(cap_global: usize) -> usize {
    let scaled = cap_global.saturating_mul(8);
    if scaled > 512 {
        scaled
    } else {
        512
    }
}

/// Coprime round-robin starting layer cursor `(token_step_idx * 7) % max(1, num_layers)`.
#[inline]
#[must_use]
pub const fn round_robin_start_layer(token_step_idx: u64, num_layers: usize) -> usize {
    let nl = if num_layers == 0 { 1 } else { num_layers };
    (token_step_idx.wrapping_mul(7) % (nl as u64)) as usize
}

const WTINYLFU_MAX_COUNTER: u16 = 15;

/// Zero-allocation global `W-TinyLFU` routing frequency & 1-bit Doorkeeper tracker across
/// `[num_layers x experts_per_layer]` experts (`0 B` heap allocation after `new`).
#[derive(Debug, Clone)]
pub struct GlobalWTinyLfuTracker {
    num_layers: usize,
    experts_per_layer: usize,
    pub route_freqs: Vec<u16>,
    pub doorkeeper_bits: Vec<u64>,
    pub events_since_decay: usize,
    pub decay_shifts: u64,
}

impl GlobalWTinyLfuTracker {
    #[must_use]
    pub fn new(num_layers: usize, experts_per_layer: usize) -> Self {
        let total_slots = num_layers.saturating_mul(experts_per_layer);
        let words = total_slots.div_ceil(64);
        Self {
            num_layers,
            experts_per_layer,
            route_freqs: vec![0u16; total_slots],
            doorkeeper_bits: vec![0u64; words],
            events_since_decay: 0,
            decay_shifts: 0,
        }
    }

    #[inline]
    fn flat_index(&self, layer_idx: usize, expert_id: usize) -> Option<usize> {
        if layer_idx < self.num_layers && expert_id < self.experts_per_layer {
            Some(layer_idx * self.experts_per_layer + expert_id)
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub fn doorkeeper_contains(&self, layer_idx: usize, expert_id: usize) -> bool {
        let Some(idx) = self.flat_index(layer_idx, expert_id) else {
            return false;
        };
        ((self.doorkeeper_bits[idx >> 6] >> (idx & 63)) & 1) != 0
    }

    #[inline]
    #[must_use]
    pub fn effective_freq(&self, layer_idx: usize, expert_id: usize) -> u16 {
        let Some(idx) = self.flat_index(layer_idx, expert_id) else {
            return 0;
        };
        let dk = ((self.doorkeeper_bits[idx >> 6] >> (idx & 63)) & 1) as u16;
        self.route_freqs[idx].saturating_add(dk)
    }

    #[inline]
    pub fn mark_boot_resident(&mut self, layer_idx: usize, expert_id: usize) {
        if let Some(idx) = self.flat_index(layer_idx, expert_id) {
            self.doorkeeper_bits[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    pub fn decay_now(&mut self) {
        wtinylfu_decay_shift_slice(&mut self.route_freqs);
        self.doorkeeper_bits.fill(0);
        self.events_since_decay = 0;
        self.decay_shifts = self.decay_shifts.saturating_add(1);
    }

    pub fn record_route(
        &mut self,
        layer_idx: usize,
        expert_id: usize,
        cap_global: usize,
    ) -> (u16, bool) {
        let Some(idx) = self.flat_index(layer_idx, expert_id) else {
            return (0, false);
        };
        let word = idx >> 6;
        let mask = 1u64 << (idx & 63);
        if (self.doorkeeper_bits[word] & mask) == 0 {
            self.doorkeeper_bits[word] |= mask;
        } else if self.route_freqs[idx] < WTINYLFU_MAX_COUNTER {
            self.route_freqs[idx] += 1;
        }

        self.events_since_decay = self.events_since_decay.saturating_add(1);
        let window = wtinylfu_decay_window(cap_global);
        let mut did_decay = false;
        if self.events_since_decay >= window {
            self.decay_now();
            did_decay = true;
        }
        (self.effective_freq(layer_idx, expert_id), did_decay)
    }

    #[inline]
    #[must_use]
    pub fn should_admit(
        &self,
        cand_layer: usize,
        cand_expert: usize,
        victim_freq: u16,
        cache_full: bool,
    ) -> bool {
        if !cache_full {
            return true;
        }
        wtinylfu_should_admit(self.effective_freq(cand_layer, cand_expert), victim_freq)
    }

    pub fn reset(&mut self) {
        self.route_freqs.fill(0);
        self.doorkeeper_bits.fill(0);
        self.events_since_decay = 0;
        self.decay_shifts = 0;
    }
}

/// Number of fractional bits in signed `Q24.40` fixed-point accumulators.
pub const Q24_40_FRAC_BITS: u32 = 40;
/// `2^40` scaling factor for `f32 -> Q24.40` conversion.
pub const Q24_40_SCALE_F64: f64 = (1u64 << 40) as f64;
/// `2^-40` inverse scaling factor for `Q24.40 -> f32` conversion.
pub const Q24_40_INV_SCALE_F64: f64 = 1.0 / ((1u64 << 40) as f64);
/// Per-term magnitude rail (`2^19 = 524,288.0`).
pub const Q24_40_TERM_MAX_F32: f32 = 524_288.0;
/// Per-term signed `i64` rail (`1 << 59`).
pub const Q24_40_TERM_MAX_I64: i64 = 1i64 << 59;
/// Maximum terms per associative `Q24.40` sum (`15 * 2^59 < i64::MAX`).
pub const Q24_40_MAX_TERMS: usize = 15;

#[inline]
#[must_use]
pub fn f32_to_q24_40(val: f32) -> (i64, bool) {
    if !val.is_finite() {
        return (0, true);
    }
    let mut was_clamped = false;
    let clamped = if val > Q24_40_TERM_MAX_F32 {
        was_clamped = true;
        Q24_40_TERM_MAX_F32
    } else if val < -Q24_40_TERM_MAX_F32 {
        was_clamped = true;
        -Q24_40_TERM_MAX_F32
    } else {
        val
    };
    let mut q = (f64::from(clamped) * Q24_40_SCALE_F64).round_ties_even() as i64;
    if q > Q24_40_TERM_MAX_I64 {
        q = Q24_40_TERM_MAX_I64;
        was_clamped = true;
    } else if q < -Q24_40_TERM_MAX_I64 {
        q = -Q24_40_TERM_MAX_I64;
        was_clamped = true;
    }
    (q, was_clamped)
}

#[inline]
#[must_use]
pub fn q24_40_to_f32(acc: i64) -> f32 {
    ((acc as f64) * Q24_40_INV_SCALE_F64) as f32
}

#[inline]
#[must_use]
pub fn vq165_exp_deterministic_f32(x: f32) -> f32 {
    let xc = x.clamp(-87.0f32, 87.0f32);
    let k = (xc * f32::from_bits(0x3FB8_AA3B)).round_ties_even();
    let r1 = xc + (k * f32::from_bits(0xBF31_7200));
    let r = r1 + (k * f32::from_bits(0xB5BF_BE8E));
    let mut p = f32::from_bits(0x3C08_8889);
    p = (p * r) + f32::from_bits(0x3D2A_AAAB);
    p = (p * r) + f32::from_bits(0x3E2A_AAAB);
    p = (p * r) + f32::from_bits(0x3F00_0000);
    p = (p * r) + 1.0f32;
    p = (p * r) + 1.0f32;
    let ki = k as i32;
    let pow2k = f32::from_bits(((ki + 127) as u32) << 23);
    pow2k * p
}

#[inline]
#[must_use]
pub fn vq165_swiglu_elem_f32(g: f32, u: f32) -> f32 {
    let sig = 1.0f32 / (1.0f32 + vq165_exp_deterministic_f32(-g));
    (g * sig) * u
}

pub fn q24_40_cross_tier_reduce(
    gpu_contribs: &[f32],
    cpu_contribs: &[f32],
) -> Result<(f32, i64, usize), &'static str> {
    let total_terms = gpu_contribs.len().saturating_add(cpu_contribs.len());
    if total_terms > Q24_40_MAX_TERMS {
        return Err("Q24.40 reduction supports at most 15 terms");
    }
    let mut gpu_acc: i64 = 0;
    let mut cpu_acc: i64 = 0;
    let mut clamp_count: usize = 0;

    for &u in gpu_contribs {
        let (q, clamped) = f32_to_q24_40(u);
        gpu_acc += q;
        clamp_count += usize::from(clamped);
    }
    for &u in cpu_contribs {
        let (q, clamped) = f32_to_q24_40(u);
        cpu_acc += q;
        clamp_count += usize::from(clamped);
    }
    let merged_i64 = gpu_acc + cpu_acc;
    Ok((q24_40_to_f32(merged_i64), merged_i64, clamp_count))
}
