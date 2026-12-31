// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O planar `RHT_INT8` randomized Walsh-Hadamard KV rotation (`docs/ETHOS.md`
//! Clause 21; `#![forbid(unsafe_code)]`, `0` OS/FS/socket/FFI imports).

use core::fmt;
use std::collections::BTreeMap;

use saebyeok_contract::{
    rht_sign_f32, KvQuantMode, RHT_EXTREME_EXP_THRESHOLD_F32, RHT_EXTREME_POSTSCALE_F32,
    RHT_EXTREME_PRESCALE_F32, RHT_SUPPORTED_HEAD_DIMS,
};

/// Sentinel stored in `PlanarRhtKvLayer::scales_f32` whenever a slot fails closed to `FallbackF32`.
pub const RHT_FALLBACK_SCALE_SENTINEL: f32 = -1.0;

/// Error returned by planar `RHT_INT8` transform, storage, or attention operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RhtError {
    UnsupportedHeadDim(usize),
    NonFiniteInput,
    SlotOutOfRange { slot: usize, capacity: usize },
    DimensionMismatch { expected: usize, actual: usize },
    InvalidAttentionShape,
}

impl fmt::Display for RhtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnsupportedHeadDim(d) => write!(
                f,
                "unsupported RHT head_dim {d}; expected one of {:?}",
                RHT_SUPPORTED_HEAD_DIMS
            ),
            Self::NonFiniteInput => write!(f, "non-finite input lane (NaN or Inf) in RHT vector"),
            Self::SlotOutOfRange { slot, capacity } => {
                write!(f, "RHT KV slot {slot} out of range for capacity {capacity}")
            }
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "RHT slice length mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidAttentionShape => write!(f, "invalid rotated GQA attention dimensions"),
        }
    }
}

impl std::error::Error for RhtError {}

/// Per-slot encoding state inside [`PlanarRhtKvLayer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RhtSlotEncoding {
    PlanarInt8,
    FallbackF32,
}

/// True iff `head_dim` is one of `{64, 128, 256, 512}`.
#[inline]
#[must_use]
pub const fn is_supported_rht_head_dim(head_dim: usize) -> bool {
    matches!(head_dim, 64 | 128 | 256 | 512)
}

#[inline]
fn clamp_f64_to_f32_finite(x: f64) -> f32 {
    if !x.is_finite() {
        if x.is_nan() {
            0.0
        } else if x.is_sign_positive() {
            f32::MAX
        } else {
            -f32::MAX
        }
    } else if x >= f64::from(f32::MAX) {
        f32::MAX
    } else if x <= f64::from(-f32::MAX) {
        -f32::MAX
    } else {
        x as f32
    }
}

#[inline]
fn sanitize_f32_lane(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-f32::MAX, f32::MAX)
    } else {
        0.0
    }
}

#[inline]
fn inv_sqrt_dim_f32(head_dim: usize) -> f32 {
    (1.0f64 / (head_dim as f64).sqrt()) as f32
}

#[inline]
fn sylvester_wht_inplace_f32(buf: &mut [f32]) {
    let n = buf.len();
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..(i + h) {
                let u = buf[j];
                let v = buf[j + h];
                buf[j] = u + v;
                buf[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
}

#[inline]
fn validate_and_amax_f32(buf: &[f32]) -> Result<f32, RhtError> {
    if !is_supported_rht_head_dim(buf.len()) {
        return Err(RhtError::UnsupportedHeadDim(buf.len()));
    }
    let mut amax = 0.0f32;
    for &v in buf {
        if !v.is_finite() {
            return Err(RhtError::NonFiniteInput);
        }
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    Ok(amax)
}

/// Forward orthogonal Randomized Hadamard Transform in-place:
/// `y = (1 / sqrt(D)) * H_D * (S * x)` for `D in {64, 128, 256, 512}`.
pub fn rht_forward_inplace_f32(buf: &mut [f32]) -> Result<(), RhtError> {
    let amax = validate_and_amax_f32(buf)?;
    let d = buf.len();
    let extreme = amax >= RHT_EXTREME_EXP_THRESHOLD_F32;
    let inv_sqrt_d = inv_sqrt_dim_f32(d);

    for (i, slot) in buf.iter_mut().enumerate() {
        let s = rht_sign_f32(i);
        if extreme {
            let pre = *slot * RHT_EXTREME_PRESCALE_F32;
            *slot = pre * s;
        } else {
            *slot *= s;
        }
    }

    sylvester_wht_inplace_f32(buf);

    for slot in buf.iter_mut() {
        let scaled = *slot * inv_sqrt_d;
        if extreme {
            let post = f64::from(scaled) * f64::from(RHT_EXTREME_POSTSCALE_F32);
            *slot = clamp_f64_to_f32_finite(post);
        } else {
            *slot = scaled;
        }
    }
    Ok(())
}

/// Inverse orthogonal Randomized Hadamard Transform in-place:
/// `x = S * ((1 / sqrt(D)) * H_D * y)` for `D in {64, 128, 256, 512}`.
pub fn rht_inverse_inplace_f32(buf: &mut [f32]) -> Result<(), RhtError> {
    let amax = validate_and_amax_f32(buf)?;
    let d = buf.len();
    let extreme = amax >= RHT_EXTREME_EXP_THRESHOLD_F32;
    let inv_sqrt_d = inv_sqrt_dim_f32(d);

    if extreme {
        for slot in buf.iter_mut() {
            *slot *= RHT_EXTREME_PRESCALE_F32;
        }
    }

    sylvester_wht_inplace_f32(buf);

    for (i, slot) in buf.iter_mut().enumerate() {
        let scaled = *slot * inv_sqrt_d;
        let signed = scaled * rht_sign_f32(i);
        if extreme {
            let post = f64::from(signed) * f64::from(RHT_EXTREME_POSTSCALE_F32);
            *slot = clamp_f64_to_f32_finite(post);
        } else {
            *slot = signed;
        }
    }
    Ok(())
}

/// Planar `RHT_INT8` single-KV-head storage (`codes_i8[Slots * D]` + `scales_f32[Slots]`) with
/// sparse atomic `F32` fallback (`scale == -1.0` sentinel) on non-finite or zero-scale lanes.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanarRhtKvLayer {
    head_dim: usize,
    capacity_slots: usize,
    len: usize,
    codes_i8: Vec<i8>,
    scales_f32: Vec<f32>,
    fallback_f32: BTreeMap<usize, Vec<f32>>,
}

impl PlanarRhtKvLayer {
    pub fn new(capacity_slots: usize, head_dim: usize) -> Result<Self, RhtError> {
        if !is_supported_rht_head_dim(head_dim) {
            return Err(RhtError::UnsupportedHeadDim(head_dim));
        }
        let total_codes = capacity_slots
            .checked_mul(head_dim)
            .ok_or(RhtError::InvalidAttentionShape)?;
        Ok(Self {
            head_dim,
            capacity_slots,
            len: 0,
            codes_i8: vec![0i8; total_codes],
            scales_f32: vec![0.0f32; capacity_slots],
            fallback_f32: BTreeMap::new(),
        })
    }

    #[inline]
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[inline]
    #[must_use]
    pub const fn capacity_slots(&self) -> usize {
        self.capacity_slots
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    #[must_use]
    pub fn fallback_count(&self) -> usize {
        self.fallback_f32.len()
    }

    #[inline]
    #[must_use]
    pub fn kv_mode(&self) -> KvQuantMode {
        if self.fallback_f32.is_empty() {
            KvQuantMode::RhtInt8
        } else {
            KvQuantMode::F32
        }
    }

    #[inline]
    #[must_use]
    pub fn codes_i8(&self) -> &[i8] {
        &self.codes_i8
    }

    #[inline]
    #[must_use]
    pub fn scales_f32(&self) -> &[f32] {
        &self.scales_f32
    }

    #[inline]
    #[must_use]
    pub fn slot_encoding(&self, slot: usize) -> Option<RhtSlotEncoding> {
        if slot >= self.capacity_slots {
            return None;
        }
        if self.scales_f32[slot] == RHT_FALLBACK_SCALE_SENTINEL
            && self.fallback_f32.contains_key(&slot)
        {
            Some(RhtSlotEncoding::FallbackF32)
        } else {
            Some(RhtSlotEncoding::PlanarInt8)
        }
    }

    #[inline]
    #[must_use]
    pub fn slot_codes_i8(&self, slot: usize) -> Option<&[i8]> {
        if slot >= self.capacity_slots {
            return None;
        }
        let off = slot * self.head_dim;
        Some(&self.codes_i8[off..off + self.head_dim])
    }

    #[inline]
    #[must_use]
    pub fn slot_scale_f32(&self, slot: usize) -> Option<f32> {
        self.scales_f32.get(slot).copied()
    }

    #[inline]
    #[must_use]
    pub fn slot_fallback_f32(&self, slot: usize) -> Option<&[f32]> {
        self.fallback_f32.get(&slot).map(Vec::as_slice)
    }

    #[inline]
    #[must_use]
    pub const fn planar_bytes_per_slot(&self) -> usize {
        self.head_dim + core::mem::size_of::<f32>()
    }

    #[inline]
    #[must_use]
    pub const fn f32_bytes_per_slot(&self) -> usize {
        self.head_dim * core::mem::size_of::<f32>()
    }

    #[inline]
    #[must_use]
    pub fn footprint_bytes(&self) -> usize {
        let fb_bytes: usize = self
            .fallback_f32
            .values()
            .map(|v| v.len() * core::mem::size_of::<f32>())
            .sum();
        self.codes_i8.len() + self.scales_f32.len() * core::mem::size_of::<f32>() + fb_bytes
    }

    #[inline]
    #[must_use]
    pub fn footprint_reduction_pct(&self) -> f64 {
        let f32_b = self.f32_bytes_per_slot() as f64;
        if f32_b <= 0.0 {
            return 0.0;
        }
        (1.0 - (self.planar_bytes_per_slot() as f64 / f32_b)) * 100.0
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.codes_i8.fill(0);
        self.scales_f32.fill(0.0);
        self.fallback_f32.clear();
    }

    fn store_fallback_slot(&mut self, slot: usize, raw_vec: &[f32]) -> RhtSlotEncoding {
        let off = slot * self.head_dim;
        self.codes_i8[off..off + self.head_dim].fill(0);
        self.scales_f32[slot] = RHT_FALLBACK_SCALE_SENTINEL;
        let sanitized: Vec<f32> = raw_vec.iter().copied().map(sanitize_f32_lane).collect();
        self.fallback_f32.insert(slot, sanitized);
        if slot + 1 > self.len {
            self.len = slot + 1;
        }
        RhtSlotEncoding::FallbackF32
    }

    pub fn write_slot_f32(
        &mut self,
        slot: usize,
        raw_vec: &[f32],
    ) -> Result<RhtSlotEncoding, RhtError> {
        if slot >= self.capacity_slots {
            return Err(RhtError::SlotOutOfRange {
                slot,
                capacity: self.capacity_slots,
            });
        }
        if raw_vec.len() != self.head_dim {
            return Err(RhtError::DimensionMismatch {
                expected: self.head_dim,
                actual: raw_vec.len(),
            });
        }
        if raw_vec.iter().any(|v| !v.is_finite()) {
            return Ok(self.store_fallback_slot(slot, raw_vec));
        }

        let mut rotated = raw_vec.to_vec();
        if rht_forward_inplace_f32(&mut rotated).is_err() || rotated.iter().any(|v| !v.is_finite())
        {
            return Ok(self.store_fallback_slot(slot, raw_vec));
        }

        let mut amax = 0.0f32;
        for &v in &rotated {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let scale = amax / 127.0f32;
        if !scale.is_finite() || scale <= 0.0 {
            return Ok(self.store_fallback_slot(slot, raw_vec));
        }

        let off = slot * self.head_dim;
        let dst_row = &mut self.codes_i8[off..off + self.head_dim];
        for (dst, &y) in dst_row.iter_mut().zip(rotated.iter()) {
            let q = (y / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
            *dst = q;
        }
        self.scales_f32[slot] = scale;
        self.fallback_f32.remove(&slot);
        if slot + 1 > self.len {
            self.len = slot + 1;
        }
        Ok(RhtSlotEncoding::PlanarInt8)
    }

    #[inline]
    pub fn push_slot_f32(&mut self, raw_vec: &[f32]) -> Result<(usize, RhtSlotEncoding), RhtError> {
        let slot = self.len;
        let enc = self.write_slot_f32(slot, raw_vec)?;
        Ok((slot, enc))
    }

    #[inline]
    pub fn dequant_rotated_slot_into(
        &self,
        slot: usize,
        out_rot: &mut [f32],
    ) -> Result<RhtSlotEncoding, RhtError> {
        if slot >= self.capacity_slots {
            return Err(RhtError::SlotOutOfRange {
                slot,
                capacity: self.capacity_slots,
            });
        }
        if out_rot.len() != self.head_dim {
            return Err(RhtError::DimensionMismatch {
                expected: self.head_dim,
                actual: out_rot.len(),
            });
        }
        if let Some(fb) = self.fallback_f32.get(&slot) {
            if self.scales_f32[slot] == RHT_FALLBACK_SCALE_SENTINEL {
                out_rot.copy_from_slice(fb);
                rht_forward_inplace_f32(out_rot)?;
                return Ok(RhtSlotEncoding::FallbackF32);
            }
        }
        let scale = self.scales_f32[slot];
        let off = slot * self.head_dim;
        for (dst, &code) in out_rot
            .iter_mut()
            .zip(self.codes_i8[off..off + self.head_dim].iter())
        {
            *dst = f32::from(code) * scale;
        }
        Ok(RhtSlotEncoding::PlanarInt8)
    }

    #[inline]
    pub fn dequant_slot_into(
        &self,
        slot: usize,
        out_raw: &mut [f32],
    ) -> Result<RhtSlotEncoding, RhtError> {
        if slot >= self.capacity_slots {
            return Err(RhtError::SlotOutOfRange {
                slot,
                capacity: self.capacity_slots,
            });
        }
        if out_raw.len() != self.head_dim {
            return Err(RhtError::DimensionMismatch {
                expected: self.head_dim,
                actual: out_raw.len(),
            });
        }
        if let Some(fb) = self.fallback_f32.get(&slot) {
            if self.scales_f32[slot] == RHT_FALLBACK_SCALE_SENTINEL {
                out_raw.copy_from_slice(fb);
                return Ok(RhtSlotEncoding::FallbackF32);
            }
        }
        let enc = self.dequant_rotated_slot_into(slot, out_raw)?;
        rht_inverse_inplace_f32(out_raw)?;
        Ok(enc)
    }

    #[inline]
    pub fn dot_rotated_query_slot(
        &self,
        rotated_q: &[f32],
        raw_q: &[f32],
        slot: usize,
    ) -> Result<f32, RhtError> {
        if slot >= self.capacity_slots {
            return Err(RhtError::SlotOutOfRange {
                slot,
                capacity: self.capacity_slots,
            });
        }
        if rotated_q.len() != self.head_dim || raw_q.len() != self.head_dim {
            return Err(RhtError::DimensionMismatch {
                expected: self.head_dim,
                actual: rotated_q.len().min(raw_q.len()),
            });
        }
        if self.scales_f32[slot] == RHT_FALLBACK_SCALE_SENTINEL {
            if let Some(fb) = self.fallback_f32.get(&slot) {
                let mut acc = 0.0f64;
                for (&q_i, &k_i) in raw_q.iter().zip(fb.iter()) {
                    acc += f64::from(q_i) * f64::from(k_i);
                }
                return Ok(acc as f32);
            }
        }
        let scale = self.scales_f32[slot];
        let off = slot * self.head_dim;
        let row = &self.codes_i8[off..off + self.head_dim];
        let mut acc = 0.0f64;
        for (&rq_i, &code) in rotated_q.iter().zip(row.iter()) {
            acc += f64::from(rq_i) * f64::from(code);
        }
        Ok((acc * f64::from(scale)) as f32)
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Rotated-space Grouped-Query Attention reference oracle.
pub fn rht_rotated_gqa_step_f32(
    q: &[f32],
    q_gate: Option<&[f32]>,
    k_heads: &[PlanarRhtKvLayer],
    v_heads: &[PlanarRhtKvLayer],
    seq_len: usize,
    num_heads: usize,
    out: &mut [f32],
) -> Result<(), RhtError> {
    let num_kv_heads = k_heads.len();
    if num_kv_heads == 0
        || v_heads.len() != num_kv_heads
        || num_heads == 0
        || !num_heads.is_multiple_of(num_kv_heads)
    {
        return Err(RhtError::InvalidAttentionShape);
    }
    let head_dim = k_heads[0].head_dim();
    if !is_supported_rht_head_dim(head_dim) {
        return Err(RhtError::UnsupportedHeadDim(head_dim));
    }
    for kv_h in 0..num_kv_heads {
        if k_heads[kv_h].head_dim() != head_dim
            || v_heads[kv_h].head_dim() != head_dim
            || seq_len > k_heads[kv_h].capacity_slots()
            || seq_len > v_heads[kv_h].capacity_slots()
        {
            return Err(RhtError::InvalidAttentionShape);
        }
    }
    let q_total = num_heads
        .checked_mul(head_dim)
        .ok_or(RhtError::InvalidAttentionShape)?;
    if q.len() != q_total || out.len() != q_total {
        return Err(RhtError::DimensionMismatch {
            expected: q_total,
            actual: q.len().min(out.len()),
        });
    }
    if let Some(qg) = q_gate {
        if qg.len() != q_total {
            return Err(RhtError::DimensionMismatch {
                expected: q_total,
                actual: qg.len(),
            });
        }
    }
    if seq_len == 0 {
        out.fill(0.0);
        return Ok(());
    }

    let heads_per_kv = num_heads / num_kv_heads;
    let inv_sqrt_d = inv_sqrt_dim_f32(head_dim);
    let mut q_rot = vec![0.0f32; head_dim];
    let mut scores = vec![0.0f32; seq_len];
    let mut y_rot = vec![0.0f32; head_dim];
    let mut y_raw_fb = vec![0.0f32; head_dim];

    for h in 0..num_heads {
        let kv_h = h / heads_per_kv;
        let k_layer = &k_heads[kv_h];
        let v_layer = &v_heads[kv_h];
        let q_h = &q[h * head_dim..(h + 1) * head_dim];

        q_rot.copy_from_slice(q_h);
        rht_forward_inplace_f32(&mut q_rot)?;

        let mut max_score = f32::NEG_INFINITY;
        for (t, score_slot) in scores.iter_mut().enumerate() {
            let dot = k_layer.dot_rotated_query_slot(&q_rot, q_h, t)?;
            let s = dot * inv_sqrt_d;
            *score_slot = s;
            if s > max_score {
                max_score = s;
            }
        }

        let mut denom = 0.0f32;
        for s in &mut scores {
            let e = (*s - max_score).exp();
            *s = e;
            denom += e;
        }
        let inv_denom = if denom > 0.0 && denom.is_finite() {
            1.0 / denom
        } else {
            0.0
        };

        y_rot.fill(0.0);
        y_raw_fb.fill(0.0);
        let mut had_v_fallback = false;
        for (t, &w) in scores.iter().enumerate() {
            let prob = w * inv_denom;
            if v_layer.scales_f32[t] == RHT_FALLBACK_SCALE_SENTINEL {
                if let Some(fb) = v_layer.slot_fallback_f32(t) {
                    had_v_fallback = true;
                    for (dst, &val) in y_raw_fb.iter_mut().zip(fb.iter()) {
                        *dst += prob * val;
                    }
                    continue;
                }
            }
            let v_scale = v_layer.scales_f32[t];
            let coeff = prob * v_scale;
            let off = t * head_dim;
            let v_codes = &v_layer.codes_i8[off..off + head_dim];
            for (dst, &code) in y_rot.iter_mut().zip(v_codes.iter()) {
                *dst += coeff * f32::from(code);
            }
        }

        rht_inverse_inplace_f32(&mut y_rot)?;
        let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
        if had_v_fallback {
            for ((dst, &yr), &yf) in out_h.iter_mut().zip(y_rot.iter()).zip(y_raw_fb.iter()) {
                *dst = yr + yf;
            }
        } else {
            out_h.copy_from_slice(&y_rot);
        }
        if let Some(qg) = q_gate {
            let g_h = &qg[h * head_dim..(h + 1) * head_dim];
            for (dst, &g) in out_h.iter_mut().zip(g_h.iter()) {
                *dst *= sigmoid_f32(g);
            }
        }
    }
    Ok(())
}

/// Memory footprint and fallback telemetry snapshot for a [`PlanarRhtKvLayer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanarRhtKvStats {
    pub len: usize,
    pub capacity_slots: usize,
    pub fallback_count: usize,
    pub kv_mode: KvQuantMode,
    pub footprint_bytes: usize,
    pub footprint_reduction_pct: f64,
}

/// Collect planar footprint and fallback telemetry for a [`PlanarRhtKvLayer`].
#[must_use]
pub fn planar_rht_kv_stats(layer: &PlanarRhtKvLayer) -> PlanarRhtKvStats {
    PlanarRhtKvStats {
        len: layer.len(),
        capacity_slots: layer.capacity_slots(),
        fallback_count: layer.fallback_count(),
        kv_mode: layer.kv_mode(),
        footprint_bytes: layer.footprint_bytes(),
        footprint_reduction_pct: layer.footprint_reduction_pct(),
    }
}

/// Append one `f32` KV vector into `layer` via [`PlanarRhtKvLayer::push_slot_f32`].
pub fn rht_push_kv_slot_f32(
    layer: &mut PlanarRhtKvLayer,
    raw_vec: &[f32],
) -> Result<(usize, RhtSlotEncoding), RhtError> {
    layer.push_slot_f32(raw_vec)
}

/// Dequantize one slot back into unrotated `f32` space via [`PlanarRhtKvLayer::dequant_slot_into`].
pub fn rht_dequant_kv_slot_f32(
    layer: &PlanarRhtKvLayer,
    slot: usize,
    out_raw: &mut [f32],
) -> Result<RhtSlotEncoding, RhtError> {
    layer.dequant_slot_into(slot, out_raw)
}
