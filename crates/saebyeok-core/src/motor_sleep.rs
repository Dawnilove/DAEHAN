// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Phase 4 pure mathematical kernels (`0` unsafe, `0` OS/FS/socket I/O):
//! 1. Seat-isolated Wayland & `< 10 ms` `evdev` human preemption FSM ([`evaluate_motor_reflex_step`])
//! 2. Metacognitive `< 0.24 s` (`240 ms`) triangular fault detector & sleep priority tagger
//!    ([`evaluate_metacognitive_rollback`])
//! 3. `T-A+` `DHSLEEP1` `Post-Attn(40) MoE(40)` conformal cosine-margin trust-region gate,
//!    `I8RowScale` SwiGLU micro-expert forward with Safe Baseline Fallback, single-layer
//!    ridge-regularized contrastive residual distillation, and lifelong slot utility scoring.

use saebyeok_contract::{
    dhsleep1_bank_byte_geometry, MotorSurfaceMode, LINUX_BUS_VIRTUAL, SAEBYEOK_VIRTUAL_INPUT_PID,
    SAEBYEOK_VIRTUAL_INPUT_VID,
};

use crate::forward_oracle::quantize_row_symmetric_i8;
use crate::math::silu_f32;

/// Deterministic decision returned by [`evaluate_motor_reflex_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotorReflexDecision {
    pub allow_actuation: bool,
    pub yield_active: bool,
    pub emit_all_keys_up: bool,
    pub preempt_total_ms: f64,
    pub within_10ms_sla: bool,
    pub seat0_interference: bool,
}

/// Deterministic decision returned by [`evaluate_metacognitive_rollback`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetacognitiveRollbackDecision {
    pub trigger_rollback: bool,
    pub within_240ms_sla: bool,
    pub emit_sleep_episode: bool,
    pub sleep_priority_q16: u16,
}

/// In-memory `I8RowScale` SwiGLU nascent micro-expert slot belonging strictly to the final layer
/// (`target_layer_idx + 1 == model_num_layers`, `0.0` `L1..L40` KV/`30L DeltaNet` drift).
#[derive(Debug, Clone, PartialEq)]
pub struct DistilledSleepSlotI8 {
    pub cluster_tag: u32,
    pub hidden_dim: usize,
    pub rank: usize,
    pub tau_margin: f32,
    pub gamma: f32,
    pub key_unit: Vec<f32>,
    pub w_gate_i8: Vec<i8>,
    pub s_gate: Vec<f32>,
    pub w_up_i8: Vec<i8>,
    pub s_up: Vec<f32>,
    pub w_down_i8: Vec<i8>,
    pub s_down: Vec<f32>,
    pub prevented_rollbacks: u32,
    pub hit_count: u32,
    pub created_epoch: u32,
    pub anchor_kl_micro: u32,
}

#[inline]
fn clamp_f64(val: f64, lo: f64, hi: f64) -> f64 {
    if !val.is_finite() {
        return lo;
    }
    val.clamp(lo, hi)
}

/// Alias preserving compatibility with `v3.6` tests (`is_saebyeok_virtual_self_device`).
#[must_use]
pub const fn is_daehan_virtual_self_device(
    bus_type: u16,
    vendor_id: u16,
    product_id: u16,
) -> bool {
    is_saebyeok_virtual_self_device(bus_type, vendor_id, product_id)
}

/// Returns `true` when an `evdev` device descriptor belongs to SAEBYEOK's own virtual actuator
/// (`BUS_VIRTUAL = 0x06` and `VID:PID = 0xDAE4:0x0001`), preventing self-preemption on `seat0`.
#[must_use]
pub const fn is_saebyeok_virtual_self_device(
    bus_type: u16,
    vendor_id: u16,
    product_id: u16,
) -> bool {
    bus_type == LINUX_BUS_VIRTUAL
        && vendor_id == SAEBYEOK_VIRTUAL_INPUT_VID
        && product_id == SAEBYEOK_VIRTUAL_INPUT_PID
}

/// Evaluate the `< 10 ms` spinal motor reflex & Linux Wayland seat isolation rule.
///
/// Matches `probe_template.py::evaluate_motor_reflex_step` across all golden vectors.
#[must_use]
pub fn evaluate_motor_reflex_step(
    surface_mode: MotorSurfaceMode,
    is_virtual_self_event: bool,
    human_evdev_delta_ms: f64,
    holdoff_cooldown_ms: f64,
    pressed_key_count: u32,
    epoll_dispatch_us: f64,
) -> MotorReflexDecision {
    let bounded_keys = pressed_key_count.min(16);

    if !human_evdev_delta_ms.is_finite()
        || !holdoff_cooldown_ms.is_finite()
        || !epoll_dispatch_us.is_finite()
        || epoll_dispatch_us < 0.0
        || holdoff_cooldown_ms <= 0.0
    {
        return MotorReflexDecision {
            allow_actuation: false,
            yield_active: true,
            emit_all_keys_up: pressed_key_count > 0,
            preempt_total_ms: 9.99,
            within_10ms_sla: false,
            seat0_interference: false,
        };
    }

    let preempt_ms = (epoll_dispatch_us / 1000.0) + 0.08 * f64::from(bounded_keys) + 0.05;

    if surface_mode == MotorSurfaceMode::VirtWayland {
        return MotorReflexDecision {
            allow_actuation: true,
            yield_active: false,
            emit_all_keys_up: false,
            preempt_total_ms: preempt_ms,
            within_10ms_sla: preempt_ms < 10.0,
            seat0_interference: false,
        };
    }

    if !is_virtual_self_event
        && human_evdev_delta_ms >= 0.0
        && human_evdev_delta_ms <= holdoff_cooldown_ms
    {
        return MotorReflexDecision {
            allow_actuation: false,
            yield_active: true,
            emit_all_keys_up: pressed_key_count > 0,
            preempt_total_ms: preempt_ms,
            within_10ms_sla: preempt_ms < 10.0,
            seat0_interference: false,
        };
    }

    if preempt_ms >= 10.0 {
        return MotorReflexDecision {
            allow_actuation: false,
            yield_active: true,
            emit_all_keys_up: pressed_key_count > 0,
            preempt_total_ms: preempt_ms,
            within_10ms_sla: false,
            seat0_interference: false,
        };
    }

    MotorReflexDecision {
        allow_actuation: true,
        yield_active: false,
        emit_all_keys_up: false,
        preempt_total_ms: preempt_ms,
        within_10ms_sla: true,
        seat0_interference: false,
    }
}

/// Evaluate the `< 0.24 s` (`240 ms`) 3-way metacognitive fault detector & `DHSLEEP1` priority tagger.
///
/// Matches `probe_template.py::evaluate_metacognitive_rollback` across all golden vectors.
#[must_use]
pub fn evaluate_metacognitive_rollback(
    exit_code: i32,
    visual_prediction_err: f64,
    tau_vis_err: f64,
    logit_norm_entropy: f64,
    hippocampus_grounded_sim: f64,
    estimated_wal_restore_ms: f64,
) -> MetacognitiveRollbackDecision {
    if !visual_prediction_err.is_finite()
        || !tau_vis_err.is_finite()
        || !logit_norm_entropy.is_finite()
        || !hippocampus_grounded_sim.is_finite()
        || !estimated_wal_restore_ms.is_finite()
        || visual_prediction_err < 0.0
        || tau_vis_err <= 0.0
        || estimated_wal_restore_ms < 0.0
    {
        return MetacognitiveRollbackDecision {
            trigger_rollback: true,
            within_240ms_sla: false,
            emit_sleep_episode: false,
            sleep_priority_q16: 0,
        };
    }

    let h_clamped = clamp_f64(logit_norm_entropy, 0.0, 1.0);
    let s_clamped = clamp_f64(hippocampus_grounded_sim, 0.0, 1.0);
    let v_clamped = visual_prediction_err.min(2.0);

    let exec_fault = exit_code != 0;
    let visual_fault = v_clamped > tau_vis_err;
    let metacog_fault = h_clamped > 0.78 && s_clamped < 0.30 && v_clamped > 0.5 * tau_vis_err;
    let trigger = exec_fault || visual_fault || metacog_fault;

    if !trigger {
        return MetacognitiveRollbackDecision {
            trigger_rollback: false,
            within_240ms_sla: estimated_wal_restore_ms < 240.0,
            emit_sleep_episode: false,
            sleep_priority_q16: 0,
        };
    }

    let priority = clamp_f64(
        (if exec_fault { 0.45 } else { 0.0 })
            + 0.35 * v_clamped.min(1.0)
            + 0.20 * h_clamped * (1.0 - s_clamped),
        0.0,
        1.0,
    );
    let priority_q16 = (priority * 65_535.0).round().clamp(0.0, 65_535.0) as u16;
    MetacognitiveRollbackDecision {
        trigger_rollback: true,
        within_240ms_sla: estimated_wal_restore_ms < 240.0,
        emit_sleep_episode: true,
        sleep_priority_q16: priority_q16,
    }
}

/// Sparse trust-region cosine-margin gate $g_m(h) = \max(0, \cos(h, k_m) - \tau_m)$.
#[must_use]
pub fn cosine_margin_gate_f32(h: &[f32], key_unit: &[f32], tau_margin: f32) -> f32 {
    if h.is_empty() || h.len() != key_unit.len() || !tau_margin.is_finite() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut nh = 0.0_f64;
    let mut nk = 0.0_f64;
    for (&hv, &kv) in h.iter().zip(key_unit.iter()) {
        if !hv.is_finite() || !kv.is_finite() {
            return 0.0;
        }
        let hd = f64::from(hv);
        let kd = f64::from(kv);
        dot += hd * kd;
        nh += hd * hd;
        nk += kd * kd;
    }
    let denom = nh.sqrt() * nk.sqrt() + 1e-8;
    let cos_sim = dot / denom;
    let tau_c = f64::from(tau_margin).clamp(0.20, 0.999);
    (cos_sim - tau_c).max(0.0) as f32
}

/// Calibrate $\tau_m$ strictly above maximum anchor cosine similarity (`0.0` anchor interference).
#[must_use]
pub fn calibrate_conformal_anchor_tau_f32(
    key_unit: &[f32],
    anchor_hiddens: &[&[f32]],
    guard_margin: f32,
) -> f32 {
    if key_unit.is_empty() || anchor_hiddens.is_empty() {
        return 0.65;
    }
    let nk = key_unit
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt()
        + 1e-8;
    let mut max_cos = -1.0_f64;
    for anc in anchor_hiddens {
        if anc.len() != key_unit.len() {
            continue;
        }
        let na = anc
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
            + 1e-8;
        let dot: f64 = anc
            .iter()
            .zip(key_unit.iter())
            .map(|(&a, &k)| f64::from(a) * f64::from(k))
            .sum();
        let c = dot / (na * nk);
        if c > max_cos {
            max_cos = c;
        }
    }
    let g = if guard_margin.is_finite() {
        f64::from(guard_margin).max(0.005)
    } else {
        0.04
    };
    clamp_f64(max_cos + g, 0.30, 0.96) as f32
}

/// Lifelong utility score for `DHSLEEP1` slot eviction and consolidation.
#[must_use]
pub fn score_sleep_slot_utility(
    prevented_rollbacks: u32,
    hit_count: u32,
    age_epochs: u32,
    anchor_kl: f64,
) -> f64 {
    if !anchor_kl.is_finite() || anchor_kl < 0.0 {
        return -1.0e6;
    }
    let prev_term = 2.0 * (f64::from(prevented_rollbacks)).ln_1p();
    let hit_term =
        0.75 * (f64::from(hit_count)).ln_1p() * (-0.05 * f64::from(age_epochs)).exp();
    let kl_pen = 500.0 * anchor_kl;
    prev_term + hit_term - kl_pen
}

/// Zero-allocation scratch variant of [`contrastive_margin_loss_and_grad`].
pub fn contrastive_margin_loss_and_grad_into(
    w_vec: &[f64],
    delta_target_dir: &[f64],
    beta: f64,
    margin: f64,
    l2_reg: f64,
    grad_out: &mut [f64],
) -> f64 {
    let n = w_vec.len().min(delta_target_dir.len()).min(grad_out.len());
    let mut proj = 0.0_f64;
    let mut norm_sq = 0.0_f64;
    for i in 0..n {
        proj += w_vec[i] * delta_target_dir[i];
        norm_sq += w_vec[i] * w_vec[i];
    }
    let z = beta * proj - margin;
    let nll = if -z > 30.0 {
        -z
    } else if -z < -30.0 {
        (-z).exp()
    } else {
        (-z).exp().ln_1p()
    };
    let loss = nll + 0.5 * l2_reg * norm_sq;
    let sig = if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    };
    let coeff = (sig - 1.0) * beta;
    for i in 0..n {
        grad_out[i] = coeff * delta_target_dir[i] + l2_reg * w_vec[i];
    }
    loss
}

/// Single-layer smooth contrastive logit-margin objective and analytical gradient (`0` 40L backprop).
#[must_use]
pub fn contrastive_margin_loss_and_grad(
    w_vec: &[f64],
    delta_target_dir: &[f64],
    beta: f64,
    margin: f64,
    l2_reg: f64,
) -> (f64, Vec<f64>) {
    let n = w_vec.len().min(delta_target_dir.len());
    let mut grad = vec![0.0_f64; n];
    let loss = contrastive_margin_loss_and_grad_into(
        w_vec,
        delta_target_dir,
        beta,
        margin,
        l2_reg,
        &mut grad,
    );
    (loss, grad)
}

/// Evaluate one `DHSLEEP1` `I8RowScale` SwiGLU micro-expert slot into `out_delta` using
/// pre-allocated `scratch_inter` (`0 B` hot-loop heap alloc!) and mandatory Safe Baseline Fallback.
///
/// Unconditionally zeroes `out_delta` on entry so stale caller scratch can never leak on early exit.
pub fn eval_sleep_micro_expert_into_f32(
    h: &[f32],
    slot: &DistilledSleepSlotI8,
    scratch_inter: &mut [f32],
    out_delta: &mut [f32],
    norm_cap_ratio: f32,
) -> bool {
    out_delta.fill(0.0);
    let dim = slot.hidden_dim;
    let rank = slot.rank;
    if h.len() != dim
        || out_delta.len() != dim
        || scratch_inter.len() < rank
        || slot.key_unit.len() != dim
        || slot.w_gate_i8.len() != rank * dim
        || slot.w_up_i8.len() != rank * dim
        || slot.w_down_i8.len() != dim * rank
        || slot.s_gate.len() != rank
        || slot.s_up.len() != rank
        || slot.s_down.len() != dim
    {
        return false;
    }

    let g = cosine_margin_gate_f32(h, &slot.key_unit, slot.tau_margin);
    if g <= 0.0 || !slot.gamma.is_finite() || slot.gamma <= 0.0 {
        return false;
    }

    for r_i in 0..rank {
        let row_off = r_i * dim;
        let rg = &slot.w_gate_i8[row_off..row_off + dim];
        let ru = &slot.w_up_i8[row_off..row_off + dim];
        let mut acc_g = 0.0_f32;
        let mut acc_u = 0.0_f32;
        for j in 0..dim {
            let hj = h[j];
            acc_g += f32::from(rg[j]) * hj;
            acc_u += f32::from(ru[j]) * hj;
        }
        let gv = acc_g * slot.s_gate[r_i];
        let uv = acc_u * slot.s_up[r_i];
        scratch_inter[r_i] = silu_f32(gv) * uv;
    }

    let scale_outer = slot.gamma * g;
    let mut norm_d_sq = 0.0_f64;
    let mut any_non_finite = false;

    for i in 0..dim {
        let row_off = i * rank;
        let rd = &slot.w_down_i8[row_off..row_off + rank];
        let mut acc_d = 0.0_f32;
        for r_i in 0..rank {
            acc_d += f32::from(rd[r_i]) * scratch_inter[r_i];
        }
        let dv = scale_outer * (acc_d * slot.s_down[i]);
        if !dv.is_finite() {
            any_non_finite = true;
            break;
        }
        out_delta[i] = dv;
        norm_d_sq += f64::from(dv) * f64::from(dv);
    }

    // Mandatory Safe Baseline Fallback circuit breaker
    if any_non_finite {
        out_delta.fill(0.0);
        return false;
    }

    let norm_h = h
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt()
        + 1e-8;
    let norm_d = norm_d_sq.sqrt();
    let cap = f64::from(norm_cap_ratio.max(0.05)) * norm_h;
    if norm_d > cap && norm_d > 1e-12 {
        let clamp_s = (cap / norm_d) as f32;
        for v in out_delta.iter_mut() {
            *v *= clamp_s;
        }
    }
    true
}

/// Distill a cluster of `Layer 39` failure-correction episodes into an `I8RowScale` SwiGLU slot.
pub fn distill_sleep_micro_expert_slot_i8(
    cluster_tag: u32,
    created_epoch: u32,
    rank: usize,
    failure_hiddens: &[&[f32]],
    correction_dirs: &[&[f32]],
    anchor_hiddens: &[&[f32]],
) -> Result<DistilledSleepSlotI8, String> {
    if failure_hiddens.is_empty() || failure_hiddens.len() != correction_dirs.len() {
        return Err("failure_hiddens and correction_dirs must be non-empty and equal count".into());
    }
    let dim = failure_hiddens[0].len();
    if dim == 0 || rank == 0 {
        return Err("hidden_dim and rank must be > 0".into());
    }
    for (h, c) in failure_hiddens.iter().zip(correction_dirs.iter()) {
        if h.len() != dim || c.len() != dim {
            return Err("inconsistent hidden_dim across failure episode vectors".into());
        }
        if h.iter().any(|v| !v.is_finite()) || c.iter().any(|v| !v.is_finite()) {
            return Err("non-finite float in failure_hiddens or correction_dirs".into());
        }
    }
    for anc in anchor_hiddens {
        if anc.iter().any(|v| !v.is_finite()) {
            return Err("non-finite float in anchor_hiddens".into());
        }
    }

    let mut mean_h = vec![0.0_f64; dim];
    for h in failure_hiddens {
        let nh = h
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
            + 1e-8;
        for (i, &v) in h.iter().enumerate() {
            mean_h[i] += f64::from(v) / nh;
        }
    }
    let norm_mh = mean_h.iter().map(|v| v * v).sum::<f64>().sqrt() + 1e-8;
    let key_unit: Vec<f32> = mean_h.iter().map(|&v| (v / norm_mh) as f32).collect();

    let tau_margin = calibrate_conformal_anchor_tau_f32(&key_unit, anchor_hiddens, 0.04);

    let inv_n = 1.0 / (correction_dirs.len() as f64);
    let mut mean_corr = vec![0.0_f64; dim];
    for cd in correction_dirs {
        for (i, &v) in cd.iter().enumerate() {
            mean_corr[i] += f64::from(v) * inv_n;
        }
    }

    let mut w_opt = vec![0.0_f64; dim];
    let mut grad_buf = vec![0.0_f64; dim];
    let lr = 0.22_f64;
    for _ in 0..24 {
        let _loss = contrastive_margin_loss_and_grad_into(
            &w_opt,
            &mean_corr,
            4.5,
            0.45,
            0.04,
            &mut grad_buf,
        );
        for i in 0..dim {
            w_opt[i] -= lr * grad_buf[i];
        }
    }

    let mut w_gate_f32 = vec![0.0_f32; rank * dim];
    let mut w_up_f32 = vec![0.0_f32; rank * dim];
    for r_i in 0..rank {
        let phase = if r_i == 0 {
            1.0_f32
        } else {
            0.35_f32 / ((r_i + 1) as f32)
        };
        let u_scale = if r_i == 0 { 1.0_f32 } else { 0.25_f32 };
        let row_off = r_i * dim;
        for j in 0..dim {
            w_gate_f32[row_off + j] = phase * key_unit[j];
            w_up_f32[row_off + j] = u_scale * key_unit[j];
        }
    }

    let g0_dot: f32 = (0..dim).map(|j| w_gate_f32[j] * key_unit[j]).sum();
    let u0_dot: f32 = (0..dim).map(|j| w_up_f32[j] * key_unit[j]).sum();
    let denom_act = (silu_f32(g0_dot) * u0_dot).abs().max(0.15);
    let ref_gate = (1.0 - tau_margin).max(0.12);
    let inv_scale = 1.0 / f64::from(denom_act * ref_gate);

    let mut w_down_f32 = vec![0.0_f32; dim * rank];
    for i in 0..dim {
        w_down_f32[i * rank] = (w_opt[i] * inv_scale) as f32;
    }

    let mut w_gate_i8 = vec![0_i8; rank * dim];
    let mut s_gate = Vec::with_capacity(rank);
    let mut w_up_i8 = vec![0_i8; rank * dim];
    let mut s_up = Vec::with_capacity(rank);
    for r_i in 0..rank {
        let off = r_i * dim;
        s_gate.push(quantize_row_symmetric_i8(
            &w_gate_f32[off..off + dim],
            &mut w_gate_i8[off..off + dim],
        ));
        s_up.push(quantize_row_symmetric_i8(
            &w_up_f32[off..off + dim],
            &mut w_up_i8[off..off + dim],
        ));
    }

    let mut w_down_i8 = vec![0_i8; dim * rank];
    let mut s_down = Vec::with_capacity(dim);
    for i in 0..dim {
        let off = i * rank;
        s_down.push(quantize_row_symmetric_i8(
            &w_down_f32[off..off + rank],
            &mut w_down_i8[off..off + rank],
        ));
    }

    Ok(DistilledSleepSlotI8 {
        cluster_tag,
        hidden_dim: dim,
        rank,
        tau_margin,
        gamma: 1.0,
        key_unit,
        w_gate_i8,
        s_gate,
        w_up_i8,
        s_up,
        w_down_i8,
        s_down,
        prevented_rollbacks: 1,
        hit_count: 0,
        created_epoch,
        anchor_kl_micro: 0,
    })
}

/// Convenience helper returning `(per_slot_payload_bytes, extents_per_gen, gen_ab_total_bytes)`
/// for `DHSLEEP1` golden equivalence checks.
#[must_use]
pub fn dhsleep1_geometry_triple(max_slots: u16, hidden_dim: u32, rank: u32) -> Option<(usize, usize, usize)> {
    let g = dhsleep1_bank_byte_geometry(max_slots, hidden_dim, rank)?;
    Some((
        g.per_slot_payload_bytes,
        g.extents_per_generation,
        g.double_buffered_total_bytes,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json_mini::{parse_json, JsonValue};
    use std::collections::BTreeMap;

    const PHASE4_GOLDEN_JSONL: &str =
        include_str!("../tests/fixtures/motor_sleep_golden_vectors.jsonl");

    fn val_f64(v: &JsonValue) -> Option<f64> {
        v.as_f64()
    }

    fn get_num(obj: &BTreeMap<String, JsonValue>, key: &str) -> f64 {
        obj.get(key)
            .and_then(val_f64)
            .unwrap_or_else(|| panic!("missing numeric field '{key}'"))
    }

    fn get_bool(obj: &BTreeMap<String, JsonValue>, key: &str) -> bool {
        obj.get(key)
            .and_then(|v| match *v {
                JsonValue::Bool(b) => Some(b),
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing bool field '{key}'"))
    }

    #[test]
    fn test_phase4_golden_vectors_exact_parity() {
        let mut count = 0usize;
        for raw_line in PHASE4_GOLDEN_JSONL.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let val = parse_json(line).expect("valid golden JSONL line");
            let root = val.as_object().expect("golden line must be JSON object");
            let id = root.get("id").and_then(JsonValue::as_str).expect("id");
            let fn_name = root.get("fn").and_then(JsonValue::as_str).expect("fn");
            let inp = root
                .get("input")
                .and_then(JsonValue::as_object)
                .expect("input object");
            let expected: Vec<f64> = root
                .get("output")
                .and_then(JsonValue::as_array)
                .expect("output array")
                .iter()
                .map(|x| val_f64(x).expect("expected number"))
                .collect();

            let actual: Vec<f64> = match fn_name {
                "evaluate_motor_reflex_step" => {
                    let mode_u8 = get_num(inp, "surface_mode") as u8;
                    let mode = MotorSurfaceMode::from_u8(mode_u8).expect("surface_mode");
                    let res = evaluate_motor_reflex_step(
                        mode,
                        get_bool(inp, "is_virtual_self_event"),
                        get_num(inp, "human_evdev_delta_ms"),
                        get_num(inp, "holdoff_cooldown_ms"),
                        get_num(inp, "pressed_key_count") as u32,
                        get_num(inp, "epoll_dispatch_us"),
                    );
                    vec![
                        f64::from(u8::from(res.allow_actuation)),
                        f64::from(u8::from(res.yield_active)),
                        f64::from(u8::from(res.emit_all_keys_up)),
                        res.preempt_total_ms,
                        f64::from(u8::from(res.within_10ms_sla)),
                    ]
                }
                "evaluate_metacognitive_rollback" => {
                    let res = evaluate_metacognitive_rollback(
                        get_num(inp, "exit_code") as i32,
                        get_num(inp, "visual_prediction_err"),
                        get_num(inp, "tau_vis_err"),
                        get_num(inp, "logit_norm_entropy"),
                        get_num(inp, "hippocampus_grounded_sim"),
                        get_num(inp, "estimated_wal_restore_ms"),
                    );
                    vec![
                        f64::from(u8::from(res.trigger_rollback)),
                        f64::from(u8::from(res.within_240ms_sla)),
                        f64::from(u8::from(res.emit_sleep_episode)),
                        f64::from(res.sleep_priority_q16),
                    ]
                }
                "sleep_bank_primitives" => {
                    let g1 = f64::from(cosine_margin_gate_f32(
                        &[0.8, 0.6, 0.0, 0.0],
                        &[0.8, 0.6, 0.0, 0.0],
                        0.75,
                    ));
                    let g2 = f64::from(cosine_margin_gate_f32(
                        &[0.0, 1.0, 0.0, 0.0],
                        &[1.0, 0.0, 0.0, 0.0],
                        0.55,
                    ));
                    let a1 = [0.40_f32, 0.916_515, 0.0, 0.0];
                    let a2 = [-0.25_f32, 0.968_246, 0.0, 0.0];
                    let anchors: [&[f32]; 2] = [&a1, &a2];
                    let tau_cal = f64::from(calibrate_conformal_anchor_tau_f32(
                        &[1.0, 0.0, 0.0, 0.0],
                        &anchors,
                        get_num(inp, "guard_margin") as f32,
                    ));
                    let (per_slot, ext_per_gen, total_ab) = dhsleep1_geometry_triple(
                        get_num(inp, "num_slots") as u16,
                        get_num(inp, "hidden_dim") as u32,
                        get_num(inp, "rank") as u32,
                    )
                    .expect("geom");
                    let util = score_sleep_slot_utility(8, 24, 3, 0.0002);
                    vec![
                        g1,
                        g2,
                        tau_cal,
                        per_slot as f64,
                        ext_per_gen as f64,
                        total_ab as f64,
                        util,
                    ]
                }
                other => panic!("unexpected golden fn '{other}'"),
            };

            assert_eq!(actual.len(), expected.len(), "arity mismatch on {id}");
            for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
                let diff = (a - e).abs();
                assert!(
                    diff <= 1e-5,
                    "golden mismatch on {id}[{idx}]: actual={a} vs expected={e} (diff={diff})"
                );
            }
            count += 1;
        }
        assert_eq!(count, 12, "expected all 12 Phase 4 golden vectors");
    }

    #[test]
    fn test_distill_zero_anchor_interference_and_safe_fallback() {
        let f1 = [0.92_f32, 0.39, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let f2 = [0.89_f32, 0.45, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let c1 = [0.0_f32, 0.0, 0.75, 0.66, 0.0, 0.0, 0.0, 0.0];
        let anc1 = [0.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let anc2 = [-0.20_f32, 0.10, 0.0, 0.0, 0.0, 0.97, 0.0, 0.0];

        let slot = distill_sleep_micro_expert_slot_i8(
            42,
            1,
            4,
            &[&f1, &f2],
            &[&c1, &c1],
            &[&anc1, &anc2],
        )
        .expect("distill slot");

        let mut scratch = [0.0_f32; 4];
        let mut delta = [0.0_f32; 8];

        // Anchor queries MUST experience exact 0.0 interference (gate does not fire!)
        assert!(!eval_sleep_micro_expert_into_f32(
            &anc1,
            &slot,
            &mut scratch,
            &mut delta,
            1.5
        ));
        assert_eq!(delta, [0.0_f32; 8]);

        // Failure-cone query fires gate and aligns positively with correction_dir c1!
        assert!(eval_sleep_micro_expert_into_f32(
            &f1,
            &slot,
            &mut scratch,
            &mut delta,
            1.5
        ));
        let align: f32 = delta.iter().zip(c1.iter()).map(|(d, c)| d * c).sum();
        assert!(align > 0.25, "expected positive correction alignment, got {align}");

        // Non-finite gamma triggers Safe Baseline Fallback -> exact 0.0 output!
        let mut corrupted = slot.clone();
        corrupted.s_down[0] = f32::NAN;
        assert!(!eval_sleep_micro_expert_into_f32(
            &f1,
            &corrupted,
            &mut scratch,
            &mut delta,
            1.5
        ));
        assert_eq!(delta, [0.0_f32; 8]);
    }
}
