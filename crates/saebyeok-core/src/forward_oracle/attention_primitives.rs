// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust `FP32` RMSNorm, interleaved `M-RoPE [11, 11, 10]`, causal `Conv1D`, `2:1`
//! Grouped-Value `GatedDeltaNet`, `GQA`, `SwiGLU`, dense `matvec_f32`, and cosine similarity.

use crate::math::silu_f32;

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_sign_positive() { 1.0 } else { 0.0 };
    }
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Pure `FP32` RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
pub fn rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert_eq!(weight.len(), n, "rmsnorm_f32: weight length mismatch");
    assert_eq!(out.len(), n, "rmsnorm_f32: out length mismatch");
    if n == 0 {
        return;
    }
    let sum_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let inv_rms = (1.0 / ((sum_sq / (n as f64)) + f64::from(eps)).sqrt()) as f32;
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

/// Pure `FP32` per-head RMSNorm (`num_heads` heads of width `head_dim`, sharing `weight[..head_dim]`).
pub fn rmsnorm_multihead_f32(
    x: &[f32],
    weight: &[f32],
    num_heads: usize,
    head_dim: usize,
    eps: f32,
    out: &mut [f32],
) {
    assert_eq!(weight.len(), head_dim, "rmsnorm_multihead_f32: weight length mismatch");
    let total = num_heads * head_dim;
    assert!(x.len() >= total && out.len() >= total);
    for h in 0..num_heads {
        let off = h * head_dim;
        rmsnorm_f32(
            &x[off..off + head_dim],
            weight,
            eps,
            &mut out[off..off + head_dim],
        );
    }
}

/// In-place per-head RMSNorm (`num_heads` heads of width `head_dim`, sharing `weight[..head_dim]`).
pub fn rmsnorm_multihead_inplace_f32(
    vec: &mut [f32],
    weight: &[f32],
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    assert_eq!(
        weight.len(),
        head_dim,
        "rmsnorm_multihead_inplace_f32: weight length mismatch"
    );
    let total = num_heads * head_dim;
    assert!(vec.len() >= total);
    if head_dim == 0 {
        return;
    }
    for h in 0..num_heads {
        let off = h * head_dim;
        let slice = &mut vec[off..off + head_dim];
        let sum_sq: f64 = slice.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv_rms = (1.0 / ((sum_sq / (head_dim as f64)) + f64::from(eps)).sqrt()) as f32;
        for d in 0..head_dim {
            slice[d] = slice[d] * inv_rms * weight[d];
        }
    }
}

/// Canonical Qwen3.6 interleaved `M-RoPE` sections across `32` rotary pairs (`rotary_dim = 64`):
/// `11` temporal (T) + `11` height (H) + `10` width (W) = `32` pairs.
pub const MROPE_SECTIONS_QWEN36: [usize; 3] = [11, 11, 10];

/// Derive interleaved `M-RoPE` `[T, H, W]` section counts for `half = rotary_dim / 2` pairs.
#[inline]
#[must_use]
pub const fn mrope_sections_for_half(half: usize) -> [usize; 3] {
    if half == 32 {
        return MROPE_SECTIONS_QWEN36;
    }
    let w = half / 3;
    let h = (half - w) / 2;
    let t = half - h - w;
    [t, h, w]
}

/// Exact HuggingFace `recomposition_frequencies` interleaved axis selector (`0=T`, `1=H`, `2=W`).
#[inline]
#[must_use]
pub const fn mrope_pair_axis(pair: usize, sections: [usize; 3]) -> usize {
    if pair % 3 == 1 && pair < sections[1] * 3 {
        1
    } else if pair % 3 == 2 && pair < sections[2] * 3 {
        2
    } else {
        0
    }
}

/// Compute interleaved `M-RoPE [11, 11, 10]` `cos` and `sin` tables for `0..(rotary_dim / 2)`.
pub fn compute_mrope_cos_sin_f32(
    rotary_dim: usize,
    pos_thw: [u32; 3],
    theta: f32,
    cos_out: &mut [f32],
    sin_out: &mut [f32],
) {
    assert!(
        rotary_dim >= 2 && rotary_dim % 2 == 0,
        "compute_mrope_cos_sin_f32: rotary_dim ({rotary_dim}) must be even and >= 2"
    );
    let half = rotary_dim / 2;
    assert!(
        cos_out.len() >= half && sin_out.len() >= half,
        "compute_mrope_cos_sin_f32: output slices too small"
    );
    let sections = mrope_sections_for_half(half);
    let rdim_f = rotary_dim as f32;
    for i in 0..half {
        let axis = mrope_pair_axis(i, sections);
        let pos_f = pos_thw[axis] as f32;
        let inv_freq = theta.powf(-((2 * i) as f32) / rdim_f);
        let (s, c) = (pos_f * inv_freq).sin_cos();
        cos_out[i] = c;
        sin_out[i] = s;
    }
}

/// In-place half-split Partial Interleaved `M-RoPE [11, 11, 10]` over `0..rotary_dim` per head.
pub fn partial_mrope_inplace_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_thw: [u32; 3],
    theta: f32,
) {
    assert!(
        rotary_dim >= 2 && rotary_dim <= head_dim && rotary_dim % 2 == 0,
        "partial_mrope_inplace_f32: rotary_dim ({rotary_dim}) must be even and in 2..={head_dim}"
    );
    assert!(
        vec.len() >= num_heads * head_dim,
        "partial_mrope_inplace_f32: vec too small"
    );
    let half = rotary_dim / 2;
    let sections = mrope_sections_for_half(half);
    let rdim_f = rotary_dim as f32;
    for i in 0..half {
        let axis = mrope_pair_axis(i, sections);
        let pos_f = pos_thw[axis] as f32;
        let inv_freq = theta.powf(-((2 * i) as f32) / rdim_f);
        let angle = pos_f * inv_freq;
        let (sin_a, cos_a) = angle.sin_cos();
        for h in 0..num_heads {
            let base = h * head_dim;
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            vec[base + i] = x0 * cos_a - x1 * sin_a;
            vec[base + i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/// In-place half-split Partial Rotary Position Embedding over `0..rotary_dim` per head.
pub fn partial_rope_inplace_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    theta: f32,
) {
    let p = pos as u32;
    partial_mrope_inplace_f32(vec, num_heads, head_dim, rotary_dim, [p, p, p], theta);
}

/// In-place full-head Rotary Position Embedding (`rotary_dim == head_dim`).
pub fn rope_inplace_f32(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
) {
    partial_rope_inplace_f32(vec, num_heads, head_dim, head_dim, pos, theta);
}

/// Causal depthwise `Conv1D` (`kernel = kernel_dim`) + `SiLU` step for `GatedDeltaNet`.
pub fn deltanet_conv1d_silu_step_f32(
    qkv_raw: &[f32],
    conv_weight: &[f32],
    conv_state: &mut [f32],
    conv_dim: usize,
    kernel_dim: usize,
    out: &mut [f32],
) {
    assert!(kernel_dim >= 1, "deltanet_conv1d_silu_step_f32: kernel_dim must be >= 1");
    let hist_frames = kernel_dim - 1;
    assert!(qkv_raw.len() >= conv_dim && out.len() >= conv_dim);
    assert!(conv_weight.len() >= conv_dim * kernel_dim);
    assert!(conv_state.len() >= hist_frames * conv_dim);

    for c in 0..conv_dim {
        let w_base = c * kernel_dim;
        let mut acc = 0.0f32;
        for k in 0..hist_frames {
            acc += conv_state[k * conv_dim + c] * conv_weight[w_base + k];
        }
        let x_cur = qkv_raw[c];
        acc += x_cur * conv_weight[w_base + hist_frames];
        out[c] = silu_f32(acc);
    }

    if hist_frames > 0 {
        for k in 0..(hist_frames - 1) {
            let dst_off = k * conv_dim;
            let src_off = (k + 1) * conv_dim;
            conv_state.copy_within(src_off..src_off + conv_dim, dst_off);
        }
        let last_off = (hist_frames - 1) * conv_dim;
        conv_state[last_off..last_off + conv_dim].copy_from_slice(&qkv_raw[..conv_dim]);
    }
}

#[allow(clippy::too_many_arguments)]
fn gated_deltanet_step_impl(
    qkv: &[f32],
    z: &[f32],
    b_raw: &[f32],
    a_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    gated_norm: &[f32],
    state: &mut [f32],
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    use_sigmoid_gate: bool,
    out: &mut [f32],
    q_norm: &mut [f32],
    k_norm: &mut [f32],
    out_hv: &mut [f32],
) {
    assert!(
        num_k_heads > 0 && num_v_heads > 0 && num_v_heads % num_k_heads == 0 && head_dim > 0,
        "invalid Qwen3.6 GatedDeltaNet head geometry"
    );
    let k_dim = num_k_heads * head_dim;
    let v_dim = num_v_heads * head_dim;
    let conv_dim = 2 * k_dim + v_dim;
    assert!(qkv.len() >= conv_dim);
    assert!(z.len() >= v_dim && out.len() >= v_dim);
    assert!(
        b_raw.len() >= num_v_heads
            && a_raw.len() >= num_v_heads
            && a_log.len() >= num_v_heads
            && dt_bias.len() >= num_v_heads
    );
    assert!(gated_norm.len() >= head_dim);
    assert!(state.len() >= num_v_heads * head_dim * head_dim);
    assert!(q_norm.len() >= head_dim && k_norm.len() >= head_dim && out_hv.len() >= head_dim);

    let q_all = &qkv[0..k_dim];
    let k_all = &qkv[k_dim..2 * k_dim];
    let v_all = &qkv[2 * k_dim..conv_dim];
    let v_per_k = num_v_heads / num_k_heads;
    let q_scale = (head_dim as f32).sqrt().recip();

    for hv in 0..num_v_heads {
        let hk = hv / v_per_k;
        let q_hk = &q_all[hk * head_dim..(hk + 1) * head_dim];
        let k_hk = &k_all[hk * head_dim..(hk + 1) * head_dim];
        let v_hv = &v_all[hv * head_dim..(hv + 1) * head_dim];
        let z_hv = &z[hv * head_dim..(hv + 1) * head_dim];

        let q_sq: f32 = q_hk.iter().map(|&x| x * x).sum();
        let k_sq: f32 = k_hk.iter().map(|&x| x * x).sum();
        let inv_q = q_scale / (q_sq + 1e-6).sqrt();
        let inv_k = 1.0 / (k_sq + 1e-6).sqrt();
        for d in 0..head_dim {
            q_norm[d] = q_hk[d] * inv_q;
            k_norm[d] = k_hk[d] * inv_k;
        }

        let beta = sigmoid_f32(b_raw[hv]);
        let sp_a = softplus_f32(a_raw[hv] + dt_bias[hv]);
        let g = -a_log[hv].exp() * sp_a;
        let decay = g.exp();

        let s_base = hv * head_dim * head_dim;
        let s_hv = &mut state[s_base..s_base + head_dim * head_dim];

        for elem in s_hv.iter_mut() {
            *elem *= decay;
        }

        for dv in 0..head_dim {
            let mut kv_mem = 0.0f32;
            for dk in 0..head_dim {
                kv_mem += s_hv[dk * head_dim + dv] * k_norm[dk];
            }
            let delta = (v_hv[dv] - kv_mem) * beta;
            let mut o_val = 0.0f32;
            for dk in 0..head_dim {
                let idx = dk * head_dim + dv;
                let s_new = s_hv[idx] + k_norm[dk] * delta;
                s_hv[idx] = s_new;
                o_val += s_new * q_norm[dk];
            }
            out_hv[dv] = o_val;
        }

        let sum_sq: f64 = out_hv[..head_dim]
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum();
        let inv_rms = (1.0 / ((sum_sq / (head_dim as f64)) + f64::from(rms_eps)).sqrt()) as f32;
        let dst_hv = &mut out[hv * head_dim..(hv + 1) * head_dim];
        for d in 0..head_dim {
            let g = if use_sigmoid_gate {
                sigmoid_f32(z_hv[d])
            } else {
                silu_f32(z_hv[d])
            };
            dst_hv[d] = out_hv[d] * inv_rms * gated_norm[d] * g;
        }
    }
}

/// Zero-allocation `GatedDeltaNet` (`Qwen3.6` `silu(z)` output gate) step using caller scratch.
#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_step_f32_with_scratch(
    qkv: &[f32],
    z: &[f32],
    b_raw: &[f32],
    a_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    gated_norm: &[f32],
    state: &mut [f32],
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    out: &mut [f32],
    q_norm: &mut [f32],
    k_norm: &mut [f32],
    out_hv: &mut [f32],
) {
    gated_deltanet_step_impl(
        qkv,
        z,
        b_raw,
        a_raw,
        a_log,
        dt_bias,
        gated_norm,
        state,
        num_k_heads,
        num_v_heads,
        head_dim,
        rms_eps,
        false,
        out,
        q_norm,
        k_norm,
        out_hv,
    );
}

/// Zero-allocation `GatedDeltaNet` (`Qwen4` `sigmoid(z)` output gate) step using caller scratch.
#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_step_sigmoid_f32_with_scratch(
    qkv: &[f32],
    z: &[f32],
    b_raw: &[f32],
    a_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    gated_norm: &[f32],
    state: &mut [f32],
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    out: &mut [f32],
    q_norm: &mut [f32],
    k_norm: &mut [f32],
    out_hv: &mut [f32],
) {
    gated_deltanet_step_impl(
        qkv,
        z,
        b_raw,
        a_raw,
        a_log,
        dt_bias,
        gated_norm,
        state,
        num_k_heads,
        num_v_heads,
        head_dim,
        rms_eps,
        true,
        out,
        q_norm,
        k_norm,
        out_hv,
    );
}

/// Allocating wrapper around [`gated_deltanet_step_f32_with_scratch`].
#[allow(clippy::too_many_arguments)]
pub fn gated_deltanet_step_f32(
    qkv: &[f32],
    z: &[f32],
    b_raw: &[f32],
    a_raw: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    gated_norm: &[f32],
    state: &mut [f32],
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
    rms_eps: f32,
    out: &mut [f32],
) {
    let mut q_norm = vec![0.0f32; head_dim];
    let mut k_norm = vec![0.0f32; head_dim];
    let mut out_hv = vec![0.0f32; head_dim];
    gated_deltanet_step_f32_with_scratch(
        qkv,
        z,
        b_raw,
        a_raw,
        a_log,
        dt_bias,
        gated_norm,
        state,
        num_k_heads,
        num_v_heads,
        head_dim,
        rms_eps,
        out,
        &mut q_norm,
        &mut k_norm,
        &mut out_hv,
    );
}

/// Zero-allocation `FP32` single-token Grouped-Query Attention step using caller `scores` scratch.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_step_f32_with_scratch(
    q: &[f32],
    q_gate: Option<&[f32]>,
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    kv_stride: usize,
    out: &mut [f32],
    scores: &mut [f32],
) {
    assert!(num_kv_heads > 0 && num_heads % num_kv_heads == 0);
    assert!(seq_len > 0);
    assert!(kv_stride >= num_kv_heads * head_dim);
    let attn_dim = num_heads * head_dim;
    assert!(q.len() >= attn_dim && out.len() >= attn_dim);
    if let Some(qg) = q_gate {
        assert!(qg.len() >= attn_dim);
    }
    assert!(k_cache.len() >= seq_len * kv_stride && v_cache.len() >= seq_len * kv_stride);
    assert!(scores.len() >= seq_len);

    let group_size = num_heads / num_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let scores_slice = &mut scores[..seq_len];

    for h in 0..num_heads {
        let kv_h = h / group_size;
        let q_h = &q[h * head_dim..(h + 1) * head_dim];

        let mut max_score = f32::NEG_INFINITY;
        for (t, score_slot) in scores_slice.iter_mut().enumerate() {
            let k_off = t * kv_stride + kv_h * head_dim;
            let k_t = &k_cache[k_off..k_off + head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_h[d] * k_t[d];
            }
            let s = dot * scale;
            *score_slot = s;
            if s > max_score {
                max_score = s;
            }
        }

        let mut denom = 0.0f32;
        for s in scores_slice.iter_mut() {
            let e = (*s - max_score).exp();
            *s = e;
            denom += e;
        }
        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };

        let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
        out_h.fill(0.0);
        for (t, &w) in scores_slice.iter().enumerate() {
            let prob = w * inv_denom;
            let v_off = t * kv_stride + kv_h * head_dim;
            let v_t = &v_cache[v_off..v_off + head_dim];
            for d in 0..head_dim {
                out_h[d] += prob * v_t[d];
            }
        }
        if let Some(qg) = q_gate {
            let g_h = &qg[h * head_dim..(h + 1) * head_dim];
            for d in 0..head_dim {
                out_h[d] *= sigmoid_f32(g_h[d]);
            }
        }
    }
}

/// Pure `FP32` single-token Grouped-Query Attention step.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_step_f32(
    q: &[f32],
    q_gate: Option<&[f32]>,
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let kv_stride = num_kv_heads * head_dim;
    let mut scores = vec![0.0f32; seq_len];
    gqa_attention_step_f32_with_scratch(
        q,
        q_gate,
        k_cache,
        v_cache,
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        kv_stride,
        out,
        &mut scores,
    );
}

/// Element-wise SwiGLU activation: `out[i] = silu(gate[i]) * up[i]`.
pub fn swiglu_f32(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = gate.len();
    assert_eq!(up.len(), n, "swiglu_f32: up length mismatch");
    assert_eq!(out.len(), n, "swiglu_f32: out length mismatch");
    for i in 0..n {
        out[i] = silu_f32(gate[i]) * up[i];
    }
}

/// Row-major dense matrix-vector product `out[r] = sum_c w[r * cols + c] * x[c]`.
pub fn matvec_f32(w: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    assert!(w.len() >= rows * cols, "matvec_f32: w too small");
    assert!(x.len() >= cols, "matvec_f32: x too small");
    assert!(out.len() >= rows, "matvec_f32: out too small");
    for (r, out_slot) in out.iter_mut().enumerate().take(rows) {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += f64::from(row[c]) * f64::from(x[c]);
        }
        *out_slot = acc as f32;
    }
}

/// Cosine similarity between two `f32` vectors (`f64` accumulation; returns `0.0` if zero norm).
#[must_use]
pub fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        let av = f64::from(a[i]);
        let bv = f64::from(b[i]);
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom) as f32
    }
}
