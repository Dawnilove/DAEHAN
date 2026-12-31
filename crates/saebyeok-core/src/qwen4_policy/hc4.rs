// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Clause 12 4-stream `HyperConnection` (`Hc4MixReference` + reusable zero-alloc [`Hc4Scratch`])
//! and dual-slot `GatedDeltaNet` rollback mirror (`0` unsafe, `0` OS I/O, `0` external crates).

use super::ple_policy::QWEN4_HC_COUNT;

/// Scalar 4-stream `HC4` verification output (`mixed`, distinct `alphas[4]`, `combined[4]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hc4ScalarOutput {
    pub mixed: f64,
    pub alphas: [f64; QWEN4_HC_COUNT],
    pub combined: [f64; QWEN4_HC_COUNT],
}

/// Reusable zero-allocation scratch buffers for [`Hc4MixReference::mix_streams_f32_with_scratch`]
/// eliminating `2` heap allocations (`~33.8 KiB` per sublayer, `~2.7 MiB/token` across 40L x 2).
#[derive(Debug, Clone, Default)]
pub struct Hc4Scratch {
    normed: Vec<f32>,
    u: Vec<f32>,
}

impl Hc4Scratch {
    /// Pre-allocate scratch buffers for hidden dimension `h_dim` and low-rank projection `lowrank`.
    #[must_use]
    pub fn with_capacity(h_dim: usize, lowrank: usize) -> Self {
        Self {
            normed: Vec::with_capacity(QWEN4_HC_COUNT.saturating_mul(h_dim)),
            u: Vec::with_capacity(lowrank),
        }
    }
}

/// Pure reference implementation of `Qwen4MoeTextGatedResidual` (`hc_count = 4`, `/ 4` scaling,
/// Gemma `(1 + w)` grouped RMSNorm, and per-stream `2 * sigmoid((W_inj[c] . normed) / 4)` injection).
pub struct Hc4MixReference;

impl Hc4MixReference {
    /// 1D-per-stream verification mirror of `Qwen4MoeTextGatedResidual` (`hc_count = 4`).
    #[must_use]
    pub fn mix_and_combine_scalar_streams(
        streams4: [f64; 4],
        w_norm4: [f64; 4],
        w_down4: [f64; 4],
        w_up4: [f64; 4],
        w_inj_4x4: [[f64; 4]; 4],
        sublayer_out: f64,
    ) -> Hc4ScalarOutput {
        const EPS: f64 = 1e-6;
        let mut normed = [0.0f64; 4];
        for c in 0..4 {
            let s_val = streams4[c];
            let rrms = 1.0 / (s_val * s_val + EPS).sqrt();
            normed[c] = s_val * rrms * (1.0 + w_norm4[c]);
        }

        let mut down_sum = 0.0f64;
        for c in 0..4 {
            down_sum += w_down4[c] * normed[c];
        }
        let down_pre = down_sum / 4.0;
        let u = down_pre / (1.0 + (-down_pre).exp());

        let mut mixed = 0.0f64;
        for c in 0..4 {
            let gate_c = 1.0 / (1.0 + (-(w_up4[c] * u)).exp());
            mixed += gate_c * normed[c];
        }
        mixed /= 4.0;

        let mut alphas = [0.0f64; 4];
        let mut combined = [0.0f64; 4];
        for c in 0..4 {
            let mut inj_dot = 0.0f64;
            for j in 0..4 {
                inj_dot += w_inj_4x4[c][j] * normed[j];
            }
            let inj_logit_c = inj_dot / 4.0;
            let alpha_c = 2.0 / (1.0 + (-inj_logit_c).exp());
            alphas[c] = alpha_c;
            combined[c] = streams4[c] + alpha_c * sublayer_out;
        }

        Hc4ScalarOutput {
            mixed,
            alphas,
            combined,
        }
    }

    /// Zero-allocation hot-loop multi-stream `f32` `HC4` mix using caller-provided [`Hc4Scratch`].
    #[allow(clippy::too_many_arguments)]
    pub fn mix_streams_f32_with_scratch(
        streams_flat: &[f32],
        h_dim: usize,
        lowrank: usize,
        w_norm: &[f32],
        w_down: &[f32],
        w_up: &[f32],
        w_inj: Option<&[f32]>,
        eps: f32,
        out_mixed: &mut [f32],
        scratch: &mut Hc4Scratch,
    ) -> Result<[f32; QWEN4_HC_COUNT], &'static str> {
        let total = QWEN4_HC_COUNT
            .checked_mul(h_dim)
            .ok_or("HC4 total dim overflow")?;
        let down_len = lowrank
            .checked_mul(total)
            .ok_or("HC4 w_down len overflow")?;
        let inj_len = QWEN4_HC_COUNT
            .checked_mul(total)
            .ok_or("HC4 w_inj len overflow")?;
        if streams_flat.len() < total
            || w_norm.len() < total
            || w_down.len() < down_len
            || w_up.len() < down_len
            || out_mixed.len() < h_dim
        {
            return Err("HC4 slice length mismatch");
        }
        if let Some(wi) = w_inj {
            if wi.len() < inj_len {
                return Err("HC4 w_inj slice too short");
            }
        }

        scratch.normed.resize(total, 0.0);
        scratch.u.resize(lowrank, 0.0);
        let normed = &mut scratch.normed[..total];
        let u = &mut scratch.u[..lowrank];

        // 1. Per-branch grouped GemmaRMSNorm ((1 + weight), group_size = H)
        for c in 0..QWEN4_HC_COUNT {
            let base = c * h_dim;
            let mut sq = 0.0f64;
            for i in 0..h_dim {
                let x = f64::from(streams_flat[base + i]);
                sq += x * x;
            }
            let rrms = 1.0 / (sq / (h_dim as f64) + f64::from(eps)).sqrt();
            for i in 0..h_dim {
                let x = f64::from(streams_flat[base + i]);
                let wn = 1.0 + f64::from(w_norm[base + i]);
                normed[base + i] = (x * rrms * wn) as f32;
            }
        }

        // 2. u = SiLU((normed @ W_down^T) / 4)
        for (r, u_slot) in u.iter_mut().enumerate() {
            let row_off = r * total;
            let mut acc = 0.0f64;
            for j in 0..total {
                acc += f64::from(w_down[row_off + j]) * f64::from(normed[j]);
            }
            let pre = acc / (QWEN4_HC_COUNT as f64);
            *u_slot = (pre / (1.0 + (-pre).exp())) as f32;
        }

        // 3. G = sigmoid(u @ W_up^T), mixed[d] = (1/4) * sum_c G[c, d] * normed[c, d]
        out_mixed[..h_dim].fill(0.0);
        for c in 0..QWEN4_HC_COUNT {
            let base = c * h_dim;
            for d in 0..h_dim {
                let row_idx = base + d;
                let row_off = row_idx * lowrank;
                let mut acc = 0.0f64;
                for r in 0..lowrank {
                    acc += f64::from(w_up[row_off + r]) * f64::from(u[r]);
                }
                let g = 1.0 / (1.0 + (-acc).exp());
                out_mixed[d] += (g * f64::from(normed[row_idx]) * 0.25) as f32;
            }
        }

        // 4. Optional per-stream alpha_c = 2 * sigmoid((normed @ W_inj[c]^T) / 4)
        let mut alphas = [0.0f32; QWEN4_HC_COUNT];
        if let Some(wi) = w_inj {
            for (c, alpha_slot) in alphas.iter_mut().enumerate() {
                let row_off = c * total;
                let mut acc = 0.0f64;
                for j in 0..total {
                    acc += f64::from(wi[row_off + j]) * f64::from(normed[j]);
                }
                let logit = acc / (QWEN4_HC_COUNT as f64);
                *alpha_slot = (2.0 / (1.0 + (-logit).exp())) as f32;
            }
        }
        Ok(alphas)
    }

    /// Allocating wrapper around [`Self::mix_streams_f32_with_scratch`].
    #[allow(clippy::too_many_arguments)]
    pub fn mix_streams_f32(
        streams_flat: &[f32],
        h_dim: usize,
        lowrank: usize,
        w_norm: &[f32],
        w_down: &[f32],
        w_up: &[f32],
        w_inj: Option<&[f32]>,
        eps: f32,
        out_mixed: &mut [f32],
    ) -> Result<[f32; QWEN4_HC_COUNT], &'static str> {
        let mut scratch = Hc4Scratch::with_capacity(h_dim, lowrank);
        Self::mix_streams_f32_with_scratch(
            streams_flat,
            h_dim,
            lowrank,
            w_norm,
            w_down,
            w_up,
            w_inj,
            eps,
            out_mixed,
            &mut scratch,
        )
    }

    /// Inject `sublayer_out [H]` into unnormalized 4-stream `streams_flat [4 * H]` using `alphas [4]`.
    pub fn combine_streams_inplace_f32(
        streams_flat: &mut [f32],
        h_dim: usize,
        alphas: [f32; QWEN4_HC_COUNT],
        sublayer_out: &[f32],
    ) -> Result<(), &'static str> {
        let total = QWEN4_HC_COUNT
            .checked_mul(h_dim)
            .ok_or("HC4 total dim overflow")?;
        if streams_flat.len() < total || sublayer_out.len() < h_dim {
            return Err("HC4 combine slice length mismatch");
        }
        for (c, &a) in alphas.iter().enumerate() {
            let base = c * h_dim;
            for d in 0..h_dim {
                streams_flat[base + d] += a * sublayer_out[d];
            }
        }
        Ok(())
    }
}

/// Clause 10 & 12 Dual-Slot `GatedDeltaNet` zero-copy rollback mirror for `SAM` & `1L MTP`.
#[must_use]
pub fn qwen4_dual_slot_deltanet_commit(
    init_state4: [f64; 4],
    m_width: usize,
    accepted_tau: usize,
) -> ([f64; 4], usize, usize) {
    #[inline]
    fn step_one(st: [f64; 4], step_idx: usize) -> [f64; 4] {
        let s_f = step_idx as f64;
        let decay = 0.88 - 0.02 * s_f;
        let beta = 0.35 + 0.05 * s_f;
        let k0 = 0.6;
        let k1 = -0.4;
        let v0 = 0.75 - 0.1 * s_f;
        let v1 = 0.25 + 0.1 * s_f;
        let s00 = st[0] * decay;
        let s01 = st[1] * decay;
        let s10 = st[2] * decay;
        let s11 = st[3] * decay;
        let mem0 = s00 * k0 + s10 * k1;
        let mem1 = s01 * k0 + s11 * k1;
        let d0 = (v0 - mem0) * beta;
        let d1 = (v1 - mem1) * beta;
        [
            s00 + k0 * d0,
            s01 + k0 * d1,
            s10 + k1 * d0,
            s11 + k1 * d1,
        ]
    }

    let active = step_one(init_state4, 0);
    if m_width <= 1 {
        return (active, 0, 1);
    }

    let mut staging = active;
    let mut snapshots = [[0.0f64; 4]; 8];
    snapshots[0] = active;
    let m_capped = m_width.min(snapshots.len());
    let mut writes = 1usize;
    for m_idx in 1..m_capped {
        staging = step_one(staging, m_idx);
        snapshots[m_idx] = staging;
        writes += 1;
    }

    let tau = accepted_tau.clamp(1, m_capped);
    if tau == 1 {
        return (active, 0, writes);
    }
    if tau == m_capped {
        return (staging, 1, writes);
    }
    (snapshots[tau - 1], 0, writes + 1)
}
