// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Zero-allocation online `VQFF` (`ColdExpertVqFfnHeader`, `1.65-bit` 64-centroid VQ-LUT)
//! cold-expert SwiGLU FFN evaluators (`100%` safe Rust, `0` external crates).
//!
//! Architectural separation & `[C-OPT-6]` fast path:
//! - Separates online inference `VQ-1.65b` cold-expert evaluation from offline `.safetensors`
//!   streaming and `DHHOT002` / `DHSLAB02` serialization in `checkpoint_stream`.
//! - Eliminates the legacy `256`-row `scale_tile` stack copy loop by passing raw little-endian
//!   `row_scales_le: &[u8]` and hoisted `sum_i8_x128_fast` activation bias directly to
//!   [`Vq165LutDispatcher::gemv_le_scales_checked`], preserving full `AVX-512` / `AVX-VNNI` /
//!   `AVX2` vectorization on both `64 B`-aligned and unaligned sub-slices.

use saebyeok_contract::{validate_cold_expert_vq_ffn_slice, ColdExpertVqFfnHeader};
use saebyeok_core::{quantize_row_symmetric_i8, vq165_packed_row_bytes, vq165_swiglu_elem_f32};

use crate::simd_avx2::{sum_i8_x128_fast, SimdLutBackend, Vq165LutDispatcher};

#[inline]
pub(crate) const fn weakest_simd_backend(a: SimdLutBackend, b: SimdLutBackend) -> SimdLutBackend {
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

#[inline]
pub(crate) fn decode_codebook_64(slice: &[u8], offset: u32) -> [i8; 64] {
    let base = offset as usize;
    let mut cb = [0i8; 64];
    for (idx, dst) in cb.iter_mut().enumerate() {
        *dst = slice[base + idx] as i8;
    }
    cb
}

/// Validate and decode a `VQFF` (`ColdExpertVqFfnHeader`) header from a cold-expert sub-slice.
pub fn decode_cold_expert_header(cold_slice: &[u8]) -> Result<ColdExpertVqFfnHeader, String> {
    validate_cold_expert_vq_ffn_slice(cold_slice)
        .map_err(|e| format!("invalid cold VQFF slice: {e}"))
}

/// Zero-allocation, `100%` safe Rust untiled evaluation of a contiguous `[row_start..row_end)`
/// row stripe of a `VQ-1.65b` matrix (`gate`, `up`, or `down`) inside a validated `VQFF`
/// cold-expert slice, accepting an optional precomputed `128 * sum(act_i8)` bias so fused
/// `Gate + Up` stripes compute the activation sum strictly once.
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_vq165_rows_range_with_bias(
    cold_slice: &[u8],
    matrix_packed_off: u32,
    codebook_off: u32,
    scales_off: u32,
    cols: usize,
    row_start: usize,
    row_end: usize,
    dispatcher: &Vq165LutDispatcher,
    act_i8: &[i8],
    act_scale: f32,
    precomputed_bias_128_sum_x: Option<i32>,
    out_rows_slice: &mut [f32],
) -> SimdLutBackend {
    let row_len = row_end.saturating_sub(row_start);
    if row_len == 0 {
        return SimdLutBackend::Avx512VbmiVnni;
    }

    let row_bytes = vq165_packed_row_bytes(cols);
    let p_start = (matrix_packed_off as usize) + row_start * row_bytes;
    let p_end = (matrix_packed_off as usize) + row_end * row_bytes;
    let packed_sub = &cold_slice[p_start..p_end];

    let cb = decode_codebook_64(cold_slice, codebook_off);

    let s_start = (scales_off as usize) + row_start * 4;
    let s_end = (scales_off as usize) + row_end * 4;
    let scales_sub = &cold_slice[s_start..s_end];

    dispatcher.gemv_le_scales_checked(
        packed_sub,
        &cb,
        scales_sub,
        act_scale,
        &act_i8[..cols],
        precomputed_bias_128_sum_x,
        row_len,
        cols,
        &mut out_rows_slice[..row_len],
    )
}

/// Zero-allocation, `100%` safe Rust untiled evaluation of a contiguous `[row_start..row_end)`
/// row stripe of a `VQ-1.65b` matrix (`gate`, `up`, or `down`) inside a validated `VQFF`
/// cold-expert slice.
///
/// Alignment invariant: because `matrix_packed_off % 64 == 0` and
/// `vq165_packed_row_bytes(cols) = 192 * blocks`, `(row_start * row_bytes) % 64 == 0` always holds
/// when `row_start % 4 == 0`, preserving `64 B` cacheline alignment for every stripe while
/// remaining fully vectorized even on arbitrary unaligned slices.
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_vq165_rows_range(
    cold_slice: &[u8],
    matrix_packed_off: u32,
    codebook_off: u32,
    scales_off: u32,
    cols: usize,
    row_start: usize,
    row_end: usize,
    dispatcher: &Vq165LutDispatcher,
    act_i8: &[i8],
    act_scale: f32,
    out_rows_slice: &mut [f32],
) -> SimdLutBackend {
    eval_cold_vq165_rows_range_with_bias(
        cold_slice,
        matrix_packed_off,
        codebook_off,
        scales_off,
        cols,
        row_start,
        row_end,
        dispatcher,
        act_i8,
        act_scale,
        None,
        out_rows_slice,
    )
}

/// Zero-allocation, `100%` safe Rust untiled evaluation of a cold `VQFF`
/// (`ColdExpertVqFfnHeader`) SwiGLU FFN sub-slice using [`Vq165LutDispatcher`]
/// (`AVX-512 VBMI+VNNI` -> `AVX-VNNI` -> `AVX2` -> `Scalar`).
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_expert_vq_ffn_slice(
    cold_slice: &[u8],
    dispatcher: &Vq165LutDispatcher,
    act_i8: &[i8],
    act_scale: f32,
    scratch_gate: &mut [f32],
    scratch_up: &mut [f32],
    scratch_act_i8: &mut [i8],
    out_f32: &mut [f32],
) -> Result<SimdLutBackend, String> {
    out_f32.fill(0.0);

    let hdr = decode_cold_expert_header(cold_slice)?;
    let h = hdr.hidden_dim as usize;
    let i_dim = hdr.intermediate_dim as usize;

    if act_i8.len() != h {
        return Err(format!("act_i8 length mismatch ({} != {h})", act_i8.len()));
    }
    if scratch_gate.len() != i_dim {
        return Err(format!(
            "scratch_gate length mismatch ({} != {i_dim})",
            scratch_gate.len()
        ));
    }
    if scratch_up.len() != i_dim {
        return Err(format!(
            "scratch_up length mismatch ({} != {i_dim})",
            scratch_up.len()
        ));
    }
    if scratch_act_i8.len() != i_dim {
        return Err(format!(
            "scratch_act_i8 length mismatch ({} != {i_dim})",
            scratch_act_i8.len()
        ));
    }
    if out_f32.len() != h {
        return Err(format!("out_f32 length mismatch ({} != {h})", out_f32.len()));
    }

    let gate_row_b = vq165_packed_row_bytes(h);
    let gate_packed_len = i_dim * gate_row_b;
    let down_row_b = vq165_packed_row_bytes(i_dim);
    let down_packed_len = h * down_row_b;

    let gate_packed = &cold_slice
        [hdr.gate_packed_offset as usize..hdr.gate_packed_offset as usize + gate_packed_len];
    let up_packed = &cold_slice
        [hdr.up_packed_offset as usize..hdr.up_packed_offset as usize + gate_packed_len];
    let down_packed = &cold_slice
        [hdr.down_packed_offset as usize..hdr.down_packed_offset as usize + down_packed_len];

    let gate_cb = decode_codebook_64(cold_slice, hdr.gate_codebook_offset);
    let up_cb = decode_codebook_64(cold_slice, hdr.up_codebook_offset);
    let down_cb = decode_codebook_64(cold_slice, hdr.down_codebook_offset);

    let gate_scales_bytes =
        &cold_slice[hdr.gate_scales_offset as usize..hdr.gate_scales_offset as usize + i_dim * 4];
    let up_scales_bytes =
        &cold_slice[hdr.up_scales_offset as usize..hdr.up_scales_offset as usize + i_dim * 4];
    let down_scales_bytes =
        &cold_slice[hdr.down_scales_offset as usize..hdr.down_scales_offset as usize + h * 4];

    // Hoist `128 * sum(act_i8)` once across both Gate and Up untiled GEMVs (`[C-OPT-6]`).
    let in_bias = Some(sum_i8_x128_fast(&act_i8[..h]));

    let b_gate = dispatcher.gemv_le_scales_checked(
        gate_packed,
        &gate_cb,
        gate_scales_bytes,
        act_scale,
        &act_i8[..h],
        in_bias,
        i_dim,
        h,
        &mut scratch_gate[..i_dim],
    );
    let b_up = dispatcher.gemv_le_scales_checked(
        up_packed,
        &up_cb,
        up_scales_bytes,
        act_scale,
        &act_i8[..h],
        in_bias,
        i_dim,
        h,
        &mut scratch_up[..i_dim],
    );

    // In-place SwiGLU: silu(gate) * up (`0-ULP` bit-identical with GPU VQ165 PTX).
    for idx in 0..i_dim {
        scratch_gate[idx] = vq165_swiglu_elem_f32(scratch_gate[idx], scratch_up[idx]);
    }

    let mid_scale = quantize_row_symmetric_i8(&scratch_gate[..i_dim], &mut scratch_act_i8[..i_dim]);
    let mid_bias = Some(sum_i8_x128_fast(&scratch_act_i8[..i_dim]));

    let b_down = dispatcher.gemv_le_scales_checked(
        down_packed,
        &down_cb,
        down_scales_bytes,
        mid_scale,
        &scratch_act_i8[..i_dim],
        mid_bias,
        h,
        i_dim,
        &mut out_f32[..h],
    );

    Ok(weakest_simd_backend(
        weakest_simd_backend(b_gate, b_up),
        b_down,
    ))
}

/// Zero-allocation, `100%` safe Rust evaluation of a contiguous `[row_start..row_end)` row stripe
/// of one `VQ-1.65b` matrix (`gate`, `up`, or `down`) across all active tokens `m in 0..m_width`
/// indicated by `token_mask`.
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_vq165_rows_range_multi_token<const MAX_M: usize>(
    cold_slice: &[u8],
    matrix_packed_off: u32,
    codebook_off: u32,
    scales_off: u32,
    cols: usize,
    row_start: usize,
    row_end: usize,
    dispatcher: &Vq165LutDispatcher,
    m_width: usize,
    token_mask: u8,
    act_i8_per_token: &[&[i8]],
    act_scale_per_token: &[f32],
    out_rows_per_token: &mut [Vec<f32>; MAX_M],
) -> SimdLutBackend {
    let row_len = row_end.saturating_sub(row_start);
    if row_len == 0 || token_mask == 0 {
        return SimdLutBackend::Avx512VbmiVnni;
    }

    let row_bytes = vq165_packed_row_bytes(cols);
    let p_start = (matrix_packed_off as usize) + row_start * row_bytes;
    let p_end = (matrix_packed_off as usize) + row_end * row_bytes;
    let packed_sub = &cold_slice[p_start..p_end];

    let cb = decode_codebook_64(cold_slice, codebook_off);

    let s_start = (scales_off as usize) + row_start * 4;
    let s_end = (scales_off as usize) + row_end * 4;
    let scales_sub = &cold_slice[s_start..s_end];

    let mut merged: Option<SimdLutBackend> = None;
    let limit = m_width.min(MAX_M);
    let active_count = (0..limit)
        .filter(|&m| (token_mask & (1u8 << m)) != 0)
        .count();
    if active_count >= 2 && limit <= 4 && out_rows_per_token.len() == 4 {
        let mut active_ms = [0usize; 4];
        let mut k = 0usize;
        for m in 0..limit {
            if (token_mask & (1u8 << m)) != 0 {
                active_ms[k] = m;
                k += 1;
            }
        }
        let acts: [&[i8]; 4] = [
            &act_i8_per_token[active_ms[0]][..cols],
            &act_i8_per_token[active_ms[1.min(k - 1)]][..cols],
            &act_i8_per_token[active_ms[2.min(k - 1)]][..cols],
            &act_i8_per_token[active_ms[3.min(k - 1)]][..cols],
        ];
        let scales = [
            act_scale_per_token[active_ms[0]],
            act_scale_per_token[active_ms[1.min(k - 1)]],
            act_scale_per_token[active_ms[2.min(k - 1)]],
            act_scale_per_token[active_ms[3.min(k - 1)]],
        ];
        let (s01, s23) = out_rows_per_token.split_at_mut(2);
        let (s0, s1) = s01.split_at_mut(1);
        let (s2, s3) = s23.split_at_mut(1);
        let mut all_opts: [Option<&mut [f32]>; 4] = [
            Some(&mut s0[0][..row_len]),
            Some(&mut s1[0][..row_len]),
            Some(&mut s2[0][..row_len]),
            Some(&mut s3[0][..row_len]),
        ];
        let mut dummy0: [f32; 0] = [];
        let mut dummy1: [f32; 0] = [];
        let mut outs: [&mut [f32]; 4] = [
            all_opts[active_ms[0]].take().unwrap(),
            all_opts[active_ms[1]].take().unwrap(),
            if k > 2 {
                all_opts[active_ms[2]].take().unwrap()
            } else {
                &mut dummy0[..]
            },
            if k > 3 {
                all_opts[active_ms[3]].take().unwrap()
            } else {
                &mut dummy1[..]
            },
        ];
        if let Some(b) = crate::simd_avx512::try_vq165_gemm_multi_token_avx512(
            dispatcher,
            packed_sub,
            &cb,
            scales_sub,
            row_len,
            cols,
            k,
            acts,
            scales,
            &mut outs,
        ) {
            return b;
        }
    }
    for m in 0..limit {
        if (token_mask & (1u8 << m)) == 0 {
            continue;
        }
        let bias = Some(sum_i8_x128_fast(&act_i8_per_token[m][..cols]));
        let b = dispatcher.gemv_le_scales_checked(
            packed_sub,
            &cb,
            scales_sub,
            act_scale_per_token[m],
            &act_i8_per_token[m][..cols],
            bias,
            row_len,
            cols,
            &mut out_rows_per_token[m][..row_len],
        );
        merged = Some(match merged {
            Some(prev) => weakest_simd_backend(prev, b),
            None => b,
        });
    }
    merged.unwrap_or(SimdLutBackend::Avx512VbmiVnni)
}

/// Zero-allocation, `100%` safe Rust evaluation of a cold `VQFF` (`ColdExpertVqFfnHeader`)
/// SwiGLU FFN sub-slice ONCE across all active tokens `m in 0..m_width` in `token_mask`.
#[allow(clippy::too_many_arguments)]
pub fn eval_cold_expert_vq_ffn_slice_multi_token<const MAX_M: usize>(
    cold_slice: &[u8],
    dispatcher: &Vq165LutDispatcher,
    m_width: usize,
    token_mask: u8,
    act_i8_per_token: &[&[i8]],
    act_scale_per_token: &[f32],
    scratch_gate: &mut [Vec<f32>; MAX_M],
    scratch_up: &mut [Vec<f32>; MAX_M],
    scratch_act_i8: &mut [Vec<i8>; MAX_M],
    out_f32: &mut [Vec<f32>; MAX_M],
) -> Result<SimdLutBackend, String> {
    let hdr = decode_cold_expert_header(cold_slice)?;
    let h = hdr.hidden_dim as usize;
    let i_dim = hdr.intermediate_dim as usize;
    let limit = m_width.min(MAX_M);

    for m in 0..limit {
        if (token_mask & (1u8 << m)) == 0 {
            continue;
        }
        if act_i8_per_token[m].len() != h {
            return Err(format!(
                "act_i8[{m}] length mismatch ({} != {h})",
                act_i8_per_token[m].len()
            ));
        }
        if scratch_gate[m].len() != i_dim
            || scratch_up[m].len() != i_dim
            || scratch_act_i8[m].len() != i_dim
        {
            return Err(format!(
                "union scratch intermediate_dim mismatch (expected {i_dim})"
            ));
        }
        if out_f32[m].len() != h {
            return Err(format!(
                "out_f32[{m}] length mismatch ({} != {h})",
                out_f32[m].len()
            ));
        }
        out_f32[m][..h].fill(0.0);
    }

    if token_mask == 0 {
        return Ok(SimdLutBackend::Avx512VbmiVnni);
    }

    let gate_row_b = vq165_packed_row_bytes(h);
    let gate_packed_len = i_dim * gate_row_b;
    let down_row_b = vq165_packed_row_bytes(i_dim);
    let down_packed_len = h * down_row_b;

    let gate_packed = &cold_slice
        [hdr.gate_packed_offset as usize..hdr.gate_packed_offset as usize + gate_packed_len];
    let up_packed = &cold_slice
        [hdr.up_packed_offset as usize..hdr.up_packed_offset as usize + gate_packed_len];
    let down_packed = &cold_slice
        [hdr.down_packed_offset as usize..hdr.down_packed_offset as usize + down_packed_len];

    let gate_cb = decode_codebook_64(cold_slice, hdr.gate_codebook_offset);
    let up_cb = decode_codebook_64(cold_slice, hdr.up_codebook_offset);
    let down_cb = decode_codebook_64(cold_slice, hdr.down_codebook_offset);

    let gate_scales_bytes =
        &cold_slice[hdr.gate_scales_offset as usize..hdr.gate_scales_offset as usize + i_dim * 4];
    let up_scales_bytes =
        &cold_slice[hdr.up_scales_offset as usize..hdr.up_scales_offset as usize + i_dim * 4];
    let down_scales_bytes =
        &cold_slice[hdr.down_scales_offset as usize..hdr.down_scales_offset as usize + h * 4];

    let mut merged: Option<SimdLutBackend> = None;
    let mut active_ms = [0usize; 4];
    let mut k_active = 0usize;
    for m in 0..limit {
        if (token_mask & (1u8 << m)) != 0 {
            active_ms[k_active] = m;
            k_active += 1;
        }
    }

    let mut in_biases = [None; MAX_M];
    if k_active == 1 || limit > 4 || scratch_gate.len() != 4 {
        for m in 0..limit {
            if (token_mask & (1u8 << m)) != 0 {
                in_biases[m] = Some(sum_i8_x128_fast(&act_i8_per_token[m][..h]));
            }
        }
    }

    // 1. Gate sweep across all active tokens (L1-tiled multi-token AVX-512 / const-K AVX-VNNI when k >= 2).
    let mut gate_fast_done = false;
    if k_active >= 2 && limit <= 4 && scratch_gate.len() == 4 {
        let acts: [&[i8]; 4] = [
            &act_i8_per_token[active_ms[0]][..h],
            &act_i8_per_token[active_ms[1]][..h],
            &act_i8_per_token[active_ms[2.min(k_active - 1)]][..h],
            &act_i8_per_token[active_ms[3.min(k_active - 1)]][..h],
        ];
        let scales = [
            act_scale_per_token[active_ms[0]],
            act_scale_per_token[active_ms[1]],
            act_scale_per_token[active_ms[2.min(k_active - 1)]],
            act_scale_per_token[active_ms[3.min(k_active - 1)]],
        ];
        let (s01, s23) = scratch_gate.split_at_mut(2);
        let (s0, s1) = s01.split_at_mut(1);
        let (s2, s3) = s23.split_at_mut(1);
        let mut all_opts: [Option<&mut [f32]>; 4] = [
            Some(&mut s0[0][..i_dim]),
            Some(&mut s1[0][..i_dim]),
            Some(&mut s2[0][..i_dim]),
            Some(&mut s3[0][..i_dim]),
        ];
        let mut d0: [f32; 0] = [];
        let mut d1: [f32; 0] = [];
        let mut outs: [&mut [f32]; 4] = [
            all_opts[active_ms[0]].take().unwrap(),
            all_opts[active_ms[1]].take().unwrap(),
            if k_active > 2 {
                all_opts[active_ms[2]].take().unwrap()
            } else {
                &mut d0[..]
            },
            if k_active > 3 {
                all_opts[active_ms[3]].take().unwrap()
            } else {
                &mut d1[..]
            },
        ];
        if let Some(b_gate) = crate::simd_avx512::try_vq165_gemm_multi_token_avx512(
            dispatcher,
            gate_packed,
            &gate_cb,
            gate_scales_bytes,
            i_dim,
            h,
            k_active,
            acts,
            scales,
            &mut outs,
        ) {
            merged = Some(b_gate);
            gate_fast_done = true;
        }
    }
    if !gate_fast_done {
        for m in 0..limit {
            if (token_mask & (1u8 << m)) == 0 {
                continue;
            }
            let bias = in_biases[m].or_else(|| Some(sum_i8_x128_fast(&act_i8_per_token[m][..h])));
            let b_gate = dispatcher.gemv_le_scales_checked(
                gate_packed,
                &gate_cb,
                gate_scales_bytes,
                act_scale_per_token[m],
                &act_i8_per_token[m][..h],
                bias,
                i_dim,
                h,
                &mut scratch_gate[m][..i_dim],
            );
            merged = Some(match merged {
                Some(prev) => weakest_simd_backend(prev, b_gate),
                None => b_gate,
            });
        }
    }

    // 2. Up sweep across all active tokens (L1-tiled multi-token AVX-512 / const-K AVX-VNNI when k >= 2).
    let mut up_fast_done = false;
    if k_active >= 2 && limit <= 4 && scratch_up.len() == 4 {
        let acts: [&[i8]; 4] = [
            &act_i8_per_token[active_ms[0]][..h],
            &act_i8_per_token[active_ms[1]][..h],
            &act_i8_per_token[active_ms[2.min(k_active - 1)]][..h],
            &act_i8_per_token[active_ms[3.min(k_active - 1)]][..h],
        ];
        let scales = [
            act_scale_per_token[active_ms[0]],
            act_scale_per_token[active_ms[1]],
            act_scale_per_token[active_ms[2.min(k_active - 1)]],
            act_scale_per_token[active_ms[3.min(k_active - 1)]],
        ];
        let (s01, s23) = scratch_up.split_at_mut(2);
        let (s0, s1) = s01.split_at_mut(1);
        let (s2, s3) = s23.split_at_mut(1);
        let mut all_opts: [Option<&mut [f32]>; 4] = [
            Some(&mut s0[0][..i_dim]),
            Some(&mut s1[0][..i_dim]),
            Some(&mut s2[0][..i_dim]),
            Some(&mut s3[0][..i_dim]),
        ];
        let mut d0: [f32; 0] = [];
        let mut d1: [f32; 0] = [];
        let mut outs: [&mut [f32]; 4] = [
            all_opts[active_ms[0]].take().unwrap(),
            all_opts[active_ms[1]].take().unwrap(),
            if k_active > 2 {
                all_opts[active_ms[2]].take().unwrap()
            } else {
                &mut d0[..]
            },
            if k_active > 3 {
                all_opts[active_ms[3]].take().unwrap()
            } else {
                &mut d1[..]
            },
        ];
        if let Some(b_up) = crate::simd_avx512::try_vq165_gemm_multi_token_avx512(
            dispatcher,
            up_packed,
            &up_cb,
            up_scales_bytes,
            i_dim,
            h,
            k_active,
            acts,
            scales,
            &mut outs,
        ) {
            merged = Some(match merged {
                Some(prev) => weakest_simd_backend(prev, b_up),
                None => b_up,
            });
            up_fast_done = true;
        }
    }
    if !up_fast_done {
        for m in 0..limit {
            if (token_mask & (1u8 << m)) == 0 {
                continue;
            }
            let bias = in_biases[m].or_else(|| Some(sum_i8_x128_fast(&act_i8_per_token[m][..h])));
            let b_up = dispatcher.gemv_le_scales_checked(
                up_packed,
                &up_cb,
                up_scales_bytes,
                act_scale_per_token[m],
                &act_i8_per_token[m][..h],
                bias,
                i_dim,
                h,
                &mut scratch_up[m][..i_dim],
            );
            merged = Some(match merged {
                Some(prev) => weakest_simd_backend(prev, b_up),
                None => b_up,
            });
        }
    }

    // 3. In-place SwiGLU + symmetric i8 quantization for each active token.
    let mut mid_scales = [0.0f32; MAX_M];
    for m in 0..limit {
        if (token_mask & (1u8 << m)) == 0 {
            continue;
        }
        let gate_buf = &mut scratch_gate[m][..i_dim];
        let up_buf = &scratch_up[m][..i_dim];
        for idx in 0..i_dim {
            gate_buf[idx] = vq165_swiglu_elem_f32(gate_buf[idx], up_buf[idx]);
        }
        mid_scales[m] = quantize_row_symmetric_i8(gate_buf, &mut scratch_act_i8[m][..i_dim]);
    }

    // 4. Down sweep across all active tokens (L1-tiled multi-token AVX-512 / const-K AVX-VNNI when k >= 2).
    let mut down_fast_done = false;
    if k_active >= 2 && limit <= 4 && out_f32.len() == 4 {
        let acts: [&[i8]; 4] = [
            &scratch_act_i8[active_ms[0]][..i_dim],
            &scratch_act_i8[active_ms[1]][..i_dim],
            &scratch_act_i8[active_ms[2.min(k_active - 1)]][..i_dim],
            &scratch_act_i8[active_ms[3.min(k_active - 1)]][..i_dim],
        ];
        let scales = [
            mid_scales[active_ms[0]],
            mid_scales[active_ms[1]],
            mid_scales[active_ms[2.min(k_active - 1)]],
            mid_scales[active_ms[3.min(k_active - 1)]],
        ];
        let (s01, s23) = out_f32.split_at_mut(2);
        let (s0, s1) = s01.split_at_mut(1);
        let (s2, s3) = s23.split_at_mut(1);
        let mut all_opts: [Option<&mut [f32]>; 4] = [
            Some(&mut s0[0][..h]),
            Some(&mut s1[0][..h]),
            Some(&mut s2[0][..h]),
            Some(&mut s3[0][..h]),
        ];
        let mut d0: [f32; 0] = [];
        let mut d1: [f32; 0] = [];
        let mut outs: [&mut [f32]; 4] = [
            all_opts[active_ms[0]].take().unwrap(),
            all_opts[active_ms[1]].take().unwrap(),
            if k_active > 2 {
                all_opts[active_ms[2]].take().unwrap()
            } else {
                &mut d0[..]
            },
            if k_active > 3 {
                all_opts[active_ms[3]].take().unwrap()
            } else {
                &mut d1[..]
            },
        ];
        if let Some(b_down) = crate::simd_avx512::try_vq165_gemm_multi_token_avx512(
            dispatcher,
            down_packed,
            &down_cb,
            down_scales_bytes,
            h,
            i_dim,
            k_active,
            acts,
            scales,
            &mut outs,
        ) {
            merged = Some(match merged {
                Some(prev) => weakest_simd_backend(prev, b_down),
                None => b_down,
            });
            down_fast_done = true;
        }
    }
    if !down_fast_done {
        for m in 0..limit {
            if (token_mask & (1u8 << m)) == 0 {
                continue;
            }
            let mid_bias = Some(sum_i8_x128_fast(&scratch_act_i8[m][..i_dim]));
            let b_down = dispatcher.gemv_le_scales_checked(
                down_packed,
                &down_cb,
                down_scales_bytes,
                mid_scales[m],
                &scratch_act_i8[m][..i_dim],
                mid_bias,
                h,
                i_dim,
                &mut out_f32[m][..h],
            );
            merged = Some(match merged {
                Some(prev) => weakest_simd_backend(prev, b_down),
                None => b_down,
            });
        }
    }

    Ok(merged.unwrap_or(SimdLutBackend::Avx512VbmiVnni))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint_stream::pack_cold_expert_vq_ffn;

    #[test]
    fn test_untiled_vq_ffn_eval_aligned_unaligned_and_multi_token_0_ulp_parity() {
        let h = 256usize;
        let i_dim = 512usize; // > 256 rows exercises untiled > 1 legacy tile boundary!
        let gate: Vec<f32> = (0..i_dim * h)
            .map(|idx| ((idx as f32) * 0.0173).sin() * 0.35)
            .collect();
        let up: Vec<f32> = (0..i_dim * h)
            .map(|idx| ((idx as f32) * 0.0231).cos() * 0.31)
            .collect();
        let down: Vec<f32> = (0..h * i_dim)
            .map(|idx| ((idx as f32) * 0.0119).sin() * 0.27)
            .collect();
        let (packed, _crc) =
            pack_cold_expert_vq_ffn(h as u32, i_dim as u32, &gate, &up, &down, 2)
                .expect("pack VQFF");

        // Create an intentionally +3-byte unaligned copy to verify zero scalar fallback cliff!
        let mut unaligned_buf = vec![0u8; packed.len() + 3];
        unaligned_buf[3..].copy_from_slice(&packed);
        let unaligned_slice = &unaligned_buf[3..];

        let dispatcher = Vq165LutDispatcher::new();
        let x0: Vec<f32> = (0..h).map(|k| ((k as f32) * 0.13).sin() * 1.4).collect();
        let x1: Vec<f32> = (0..h).map(|k| ((k as f32) * 0.19).cos() * 1.1).collect();
        let mut q0 = vec![0i8; h];
        let mut q1 = vec![0i8; h];
        let s0 = quantize_row_symmetric_i8(&x0, &mut q0);
        let s1 = quantize_row_symmetric_i8(&x1, &mut q1);

        let mut g_scr = vec![0.0f32; i_dim];
        let mut u_scr = vec![0.0f32; i_dim];
        let mut m_scr = vec![0i8; i_dim];
        let mut out0_aligned = vec![0.0f32; h];
        let mut out0_unaligned = vec![0.0f32; h];
        let mut out1_aligned = vec![0.0f32; h];

        let b_aligned = eval_cold_expert_vq_ffn_slice(
            &packed,
            &dispatcher,
            &q0,
            s0,
            &mut g_scr,
            &mut u_scr,
            &mut m_scr,
            &mut out0_aligned,
        )
        .expect("aligned eval");
        let b_unaligned = eval_cold_expert_vq_ffn_slice(
            unaligned_slice,
            &dispatcher,
            &q0,
            s0,
            &mut g_scr,
            &mut u_scr,
            &mut m_scr,
            &mut out0_unaligned,
        )
        .expect("unaligned eval");
        assert_eq!(
            b_aligned, b_unaligned,
            "unaligned VQFF slice must not fall back to scalar"
        );
        for k in 0..h {
            assert_eq!(out0_aligned[k].to_bits(), out0_unaligned[k].to_bits());
        }

        let _ = eval_cold_expert_vq_ffn_slice(
            &packed,
            &dispatcher,
            &q1,
            s1,
            &mut g_scr,
            &mut u_scr,
            &mut m_scr,
            &mut out1_aligned,
        )
        .expect("token 1 eval");

        let mut mg: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0f32; i_dim]);
        let mut mu: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0f32; i_dim]);
        let mut ma: [Vec<i8>; 4] = core::array::from_fn(|_| vec![0i8; i_dim]);
        let mut mo: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.0f32; h]);
        let b_multi = eval_cold_expert_vq_ffn_slice_multi_token(
            unaligned_slice,
            &dispatcher,
            2,
            0b0011,
            &[&q0, &q1],
            &[s0, s1],
            &mut mg,
            &mut mu,
            &mut ma,
            &mut mo,
        )
        .expect("multi-token eval");
        assert_eq!(b_multi, b_aligned);
        for k in 0..h {
            assert_eq!(mo[0][k].to_bits(), out0_aligned[k].to_bits());
            assert_eq!(mo[1][k].to_bits(), out1_aligned[k].to_bits());
        }
    }
}
