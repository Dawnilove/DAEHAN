// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Planar `RHT_INT8` Walsh-Hadamard KV cache PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs)
//! kernels, pure-Rust exact `SimHotCortex` parity evaluators, and launch helpers (`0` `unsafe`).
//!
//! Uses `saebyeok_contract::{RHT_SIGN_MASK_512, RHT_EXTREME_EXP_THRESHOLD_F32, ...}` so GPU PTX,
//! `SimHotCortex`, and numerical golden vectors share the exact same 512-bit sign law.

use saebyeok_contract::{
    rht_sign_f32, KvQuantMode, RHT_EXTREME_EXP_THRESHOLD_F32, RHT_EXTREME_POSTSCALE_F32,
    RHT_EXTREME_PRESCALE_F32, RHT_SIGN_MASK_512, RHT_SUPPORTED_HEAD_DIMS,
};

use crate::composable_kernels::sigmoid_f32;
use crate::port::{CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec};

/// Built-in module ID for [`RHT_TRANSFORM_F32_PTX`].
pub const BUILTIN_RHT_TRANSFORM_F32_MODULE_ID: &str = "__builtin_rht_transform_f32";
/// Entry symbol inside [`RHT_TRANSFORM_F32_PTX`].
pub const RHT_TRANSFORM_F32_ENTRY_SYMBOL: &str = "saebyeok_rht_transform_f32";

/// Built-in module ID for [`RHT_KV_WRITE_PLANAR_I8_F32_PTX`].
pub const BUILTIN_RHT_KV_WRITE_PLANAR_I8_F32_MODULE_ID: &str =
    "__builtin_rht_kv_write_planar_i8_f32";
/// Entry symbol inside [`RHT_KV_WRITE_PLANAR_I8_F32_PTX`].
pub const RHT_KV_WRITE_PLANAR_I8_F32_ENTRY_SYMBOL: &str = "saebyeok_rht_kv_write_planar_i8_f32";

/// Built-in module ID for [`GQA_ATTN_STEP_RHT_I8_KV_F32_PTX`].
pub const BUILTIN_GQA_ATTN_STEP_RHT_I8_KV_F32_MODULE_ID: &str =
    "__builtin_gqa_attn_step_rht_i8_kv_f32";
/// Entry symbol inside [`GQA_ATTN_STEP_RHT_I8_KV_F32_PTX`].
pub const GQA_ATTN_STEP_RHT_I8_KV_F32_ENTRY_SYMBOL: &str = "saebyeok_gqa_attn_step_rht_i8_kv_f32";

/// Atomic sentinel written to the `f32[Slots]` scale plane whenever a KV head falls back to `F32`.
pub const RHT_FALLBACK_SCALE_SENTINEL: f32 = -1.0;

/// Per-layer fallback slot capacity used in `HotGpuModelRuntime` scratch (`0` host sync).
pub const RHT_RUNTIME_FALLBACK_SLOTS: usize = 64;

/// Returns `true` iff `head_dim` is one of `{64, 128, 256, 512}`.
#[inline]
#[must_use]
pub const fn is_supported_rht_head_dim(head_dim: usize) -> bool {
    let mut i = 0usize;
    while i < RHT_SUPPORTED_HEAD_DIMS.len() {
        if RHT_SUPPORTED_HEAD_DIMS[i] == head_dim {
            return true;
        }
        i += 1;
    }
    false
}

/// Exact planar byte footprint per token for one KV matrix (`K` or `V`):
/// `num_kv_heads * head_dim` (`int8` codes, 16B-aligned) + `num_kv_heads * 4` (`f32` scales).
#[inline]
#[must_use]
pub const fn planar_rht_kv_token_bytes(num_kv_heads: usize, head_dim: usize) -> usize {
    num_kv_heads * (head_dim + 4)
}

/// Reference `F32` byte footprint per token for one KV matrix (`K` or `V`).
#[inline]
#[must_use]
pub const fn f32_kv_token_bytes(num_kv_heads: usize, head_dim: usize) -> usize {
    num_kv_heads * head_dim * 4
}

/// Byte savings ratio `(1.0 - rht_bytes / f32_bytes)` for a given `KvQuantMode` and `head_dim`.
#[inline]
#[must_use]
pub fn kv_mode_byte_savings_fraction(mode: KvQuantMode, head_dim: usize) -> f64 {
    match mode {
        KvQuantMode::F32 => 0.0,
        KvQuantMode::RhtInt8 => {
            if head_dim == 0 {
                return 0.0;
            }
            1.0 - ((head_dim as f64) + 4.0) / ((head_dim as f64) * 4.0)
        }
    }
}

#[inline]
fn clamp_f32_finite(x: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else if x.is_infinite() {
        if x.is_sign_positive() {
            f32::MAX
        } else {
            -f32::MAX
        }
    } else {
        x.clamp(-f32::MAX, f32::MAX)
    }
}

#[inline]
fn sylvester_wht_inplace_f32(buf: &mut [f32]) {
    let n = buf.len();
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let (u, v) = (buf[j], buf[j + h]);
                buf[j] = u + v;
                buf[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
}

/// Exact forward (`is_inverse == false`: `y = (1/sqrt(D)) H_D (S x)`) or inverse
/// (`is_inverse == true`: `x = S ((1/sqrt(D)) H_D y)`) Walsh-Hadamard transform with
/// extreme-exponent `|x_i| >= 2^117` (`0x7A00_0000`) `2^-9`/`512.0` guard and finite clamp.
pub fn rht_transform_head_f32(
    src: &[f32],
    dst: &mut [f32],
    is_inverse: bool,
) -> Result<(), CortexError> {
    let d = src.len();
    if !is_supported_rht_head_dim(d) || dst.len() < d {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let _ = RHT_SIGN_MASK_512[0];
    let mut amax = 0.0f32;
    for &v in src {
        if !v.is_finite() {
            dst[..d].fill(f32::NAN);
            return Ok(());
        }
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let extreme = amax >= RHT_EXTREME_EXP_THRESHOLD_F32;
    let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();

    if !is_inverse {
        for i in 0..d {
            let v = if extreme {
                src[i] * RHT_EXTREME_PRESCALE_F32
            } else {
                src[i]
            };
            dst[i] = v * rht_sign_f32(i);
        }
        sylvester_wht_inplace_f32(&mut dst[..d]);
        for v in &mut dst[..d] {
            let scaled = *v * inv_sqrt_d;
            *v = if extreme {
                clamp_f32_finite(scaled * RHT_EXTREME_POSTSCALE_F32)
            } else {
                scaled
            };
        }
    } else {
        for i in 0..d {
            dst[i] = if extreme {
                src[i] * RHT_EXTREME_PRESCALE_F32
            } else {
                src[i]
            };
        }
        sylvester_wht_inplace_f32(&mut dst[..d]);
        for i in 0..d {
            let signed = (dst[i] * inv_sqrt_d) * rht_sign_f32(i);
            dst[i] = if extreme {
                clamp_f32_finite(signed * RHT_EXTREME_POSTSCALE_F32)
            } else {
                signed
            };
        }
    }
    Ok(())
}

/// Quantize one head vector into planar `RHT_INT8` `(codes_i8[D], scale_f32)` or atomically fall
/// back to `scale = -1.0f32` and store sanitized raw `F32` into `fallback_f32[D]`.
///
/// Returns `true` when quantized to `RHT_INT8`, or `false` when atomic `F32` fallback fired.
pub fn rht_kv_write_head_planar_i8_f32(
    src: &[f32],
    codes_dst: &mut [i8],
    scale_dst: &mut f32,
    fallback_dst: &mut [f32],
    rot_scratch: &mut [f32],
) -> Result<bool, CortexError> {
    let d = src.len();
    if !is_supported_rht_head_dim(d)
        || codes_dst.len() < d
        || fallback_dst.len() < d
        || rot_scratch.len() < d
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    if src.iter().any(|v| !v.is_finite()) {
        for i in 0..d {
            fallback_dst[i] = if src[i].is_finite() {
                clamp_f32_finite(src[i])
            } else {
                0.0
            };
            codes_dst[i] = 0;
        }
        *scale_dst = RHT_FALLBACK_SCALE_SENTINEL;
        return Ok(false);
    }

    rht_transform_head_f32(src, &mut rot_scratch[..d], false)?;
    let mut amax = 0.0f32;
    let mut rot_bad = false;
    for &v in &rot_scratch[..d] {
        if !v.is_finite() {
            rot_bad = true;
            break;
        }
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let scale = amax / 127.0f32;
    let inv_scale = if scale > 0.0 {
        1.0f32 / scale
    } else {
        f32::INFINITY
    };
    if rot_bad || !scale.is_finite() || scale <= 0.0 || !inv_scale.is_finite() {
        for i in 0..d {
            fallback_dst[i] = clamp_f32_finite(src[i]);
            codes_dst[i] = 0;
        }
        *scale_dst = RHT_FALLBACK_SCALE_SENTINEL;
        return Ok(false);
    }

    for i in 0..d {
        codes_dst[i] = (rot_scratch[i] * inv_scale)
            .round_ties_even()
            .clamp(-127.0, 127.0) as i8;
    }
    *scale_dst = scale;
    Ok(true)
}

/// Exact rotated-space GQA attention step over planar `RHT_INT8` KV cache (`scale < 0.0` seamlessly
/// reads the `F32` fallback plane and rotates on the fly), applying inverse `R^T` once pre-`O_proj`.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attn_step_rht_i8_kv_reference_f32(
    q_rot: &[f32],
    q_gate: &[f32],
    k_codes: &[i8],
    k_scales: &[f32],
    k_fallback: &[f32],
    v_codes: &[i8],
    v_scales: &[f32],
    v_fallback: &[f32],
    out: &mut [f32],
    scores_scratch: &mut [f32],
    seq_len: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    fallback_slots: usize,
    use_q_gate: bool,
) -> Result<(), CortexError> {
    if !is_supported_rht_head_dim(head_dim)
        || seq_len == 0
        || num_heads == 0
        || num_kv_heads == 0
        || num_heads % num_kv_heads != 0
        || fallback_slots == 0
    {
        return Err(CortexError::InvalidKernelLaunchConfig);
    }
    let group = num_heads / num_kv_heads;
    let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
    let kv_dim = num_kv_heads * head_dim;
    let mut fb_rot = [0.0f32; 512];
    let mut acc_rot = [0.0f32; 512];
    let mut acc_out = [0.0f32; 512];

    for h in 0..num_heads {
        let kh = h / group;
        let q_h = &q_rot[h * head_dim..(h + 1) * head_dim];
        let qg_h = &q_gate[h * head_dim..(h + 1) * head_dim];
        let sc_h = &mut scores_scratch[h * seq_len..(h + 1) * seq_len];

        let mut max_score = f32::NEG_INFINITY;
        for (t, sc_slot) in sc_h.iter_mut().enumerate().take(seq_len) {
            let k_scale = k_scales[t * num_kv_heads + kh];
            let dot = if k_scale < 0.0 {
                let fb_off = (t % fallback_slots) * kv_dim + kh * head_dim;
                rht_transform_head_f32(
                    &k_fallback[fb_off..fb_off + head_dim],
                    &mut fb_rot[..head_dim],
                    false,
                )?;
                let mut sum = 0.0f32;
                for i in 0..head_dim {
                    sum += q_h[i] * fb_rot[i];
                }
                sum
            } else {
                let k_off = (t * num_kv_heads + kh) * head_dim;
                let mut sum = 0.0f32;
                for i in 0..head_dim {
                    sum += q_h[i] * f32::from(k_codes[k_off + i]);
                }
                sum * k_scale
            };
            let s = dot * inv_sqrt_d;
            *sc_slot = s;
            if s > max_score {
                max_score = s;
            }
        }

        let mut exp_sum = 0.0f32;
        for sc_slot in sc_h.iter_mut().take(seq_len) {
            let w = (*sc_slot - max_score).exp();
            *sc_slot = w;
            exp_sum += w;
        }
        let inv_sum = if exp_sum > 0.0 && exp_sum.is_finite() {
            1.0f32 / exp_sum
        } else {
            0.0
        };

        acc_rot[..head_dim].fill(0.0);
        for (t, &w_raw) in sc_h.iter().enumerate().take(seq_len) {
            let alpha = w_raw * inv_sum;
            let v_scale = v_scales[t * num_kv_heads + kh];
            if v_scale < 0.0 {
                let fb_off = (t % fallback_slots) * kv_dim + kh * head_dim;
                rht_transform_head_f32(
                    &v_fallback[fb_off..fb_off + head_dim],
                    &mut fb_rot[..head_dim],
                    false,
                )?;
                for i in 0..head_dim {
                    acc_rot[i] += alpha * fb_rot[i];
                }
            } else {
                let v_off = (t * num_kv_heads + kh) * head_dim;
                let coeff = alpha * v_scale;
                for i in 0..head_dim {
                    acc_rot[i] += coeff * f32::from(v_codes[v_off + i]);
                }
            }
        }

        rht_transform_head_f32(&acc_rot[..head_dim], &mut acc_out[..head_dim], true)?;
        let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
        if use_q_gate {
            for i in 0..head_dim {
                out_h[i] = acc_out[i] * sigmoid_f32(qg_h[i]);
            }
        } else {
            out_h.copy_from_slice(&acc_out[..head_dim]);
        }
    }
    Ok(())
}

/// Launch `saebyeok_rht_transform_f32` (`is_inverse = false` for Q rotation, `true` for inverse).
#[allow(clippy::too_many_arguments)]
pub fn launch_rht_transform_f32(
    cortex: &mut dyn HotCortexPort,
    in_buf: DeviceBufferId,
    in_offset: usize,
    out_buf: DeviceBufferId,
    out_offset: usize,
    num_heads: usize,
    head_dim: usize,
    is_inverse: bool,
    target_layer: usize,
) -> Result<(), CortexError> {
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_RHT_TRANSFORM_F32_MODULE_ID,
        num_heads as u32,
        32,
        target_layer,
    );
    let args = [
        KernelArg::DeviceBuffer {
            buffer_id: in_buf,
            byte_offset: in_offset,
        },
        KernelArg::DeviceBuffer {
            buffer_id: out_buf,
            byte_offset: out_offset,
        },
        KernelArg::U32(num_heads as u32),
        KernelArg::U32(head_dim as u32),
        KernelArg::U32(u32::from(is_inverse)),
    ];
    cortex.launch_kernel_with_args(&spec, &args)
}

/// Launch `saebyeok_rht_kv_write_planar_i8_f32` to rotate + quantize `K`/`V` into planar `RHT_INT8`.
#[allow(clippy::too_many_arguments)]
pub fn launch_rht_kv_write_planar_i8_f32(
    cortex: &mut dyn HotCortexPort,
    in_buf: DeviceBufferId,
    in_offset: usize,
    codes_buf: DeviceBufferId,
    codes_offset: usize,
    scales_buf: DeviceBufferId,
    scales_offset: usize,
    fallback_buf: DeviceBufferId,
    fallback_offset: usize,
    slot_idx: usize,
    num_kv_heads: usize,
    head_dim: usize,
    fallback_slots: usize,
    target_layer: usize,
) -> Result<(), CortexError> {
    let spec = KernelLaunchSpec::single_layer_1d(
        BUILTIN_RHT_KV_WRITE_PLANAR_I8_F32_MODULE_ID,
        num_kv_heads as u32,
        32,
        target_layer,
    );
    let args = [
        KernelArg::DeviceBuffer {
            buffer_id: in_buf,
            byte_offset: in_offset,
        },
        KernelArg::DeviceBuffer {
            buffer_id: codes_buf,
            byte_offset: codes_offset,
        },
        KernelArg::DeviceBuffer {
            buffer_id: scales_buf,
            byte_offset: scales_offset,
        },
        KernelArg::DeviceBuffer {
            buffer_id: fallback_buf,
            byte_offset: fallback_offset,
        },
        KernelArg::U32(slot_idx as u32),
        KernelArg::U32(num_kv_heads as u32),
        KernelArg::U32(head_dim as u32),
        KernelArg::U32(fallback_slots as u32),
    ];
    cortex.launch_kernel_with_args(&spec, &args)
}

/// Null-terminated PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) forward/inverse
/// 512-bit signed Sylvester Walsh-Hadamard transform (`D in {64, 128, 256, 512}`, `block = [32,1,1]`).
pub const RHT_TRANSFORM_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.const .align 8 .u64 c_rht_sign_512[8] = {\
0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0xD6E8FEB86659FD93,\
0xA5A35625E79FC31D, 0x517CC1B727220A95, 0x2545F4914F6CDD1D, 0xC6BC279692B5C323};\n\
.visible .entry saebyeok_rht_transform_f32(\n\
    .param .u64 param_in_f32,\n    .param .u64 param_out_f32,\n\
    .param .u32 param_num_heads,\n    .param .u32 param_head_dim,\n    .param .u32 param_is_inverse\n)\n{\n\
    .shared .align 16 .f32 s_buf[512];\n\
    .reg .pred %p<6>;\n    .reg .b32 %r<22>;\n    .reg .b64 %rd<12>;\n    .reg .f32 %f<12>;\n\
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x;\n\
    ld.param.u32 %r2, [param_num_heads];\n    ld.param.u32 %r3, [param_head_dim];\n    ld.param.u32 %r4, [param_is_inverse];\n\
    setp.ge.u32 %p0, %r0, %r2; @%p0 bra L_done;\n    setp.ge.u32 %p0, %r1, 32; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 64; setp.eq.u32 %p1, %r3, 128; or.pred %p0, %p0, %p1;\n\
    setp.eq.u32 %p1, %r3, 256; or.pred %p0, %p0, %p1; setp.eq.u32 %p1, %r3, 512; or.pred %p0, %p0, %p1; @!%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_in_f32];\n    ld.param.u64 %rd1, [param_out_f32];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1;\n\
    mul.wide.u32 %rd2, %r0, %r3; shl.b64 %rd2, %rd2, 2;\n\
    add.u64 %rd0, %rd0, %rd2; add.u64 %rd1, %rd1, %rd2; mov.u64 %rd3, s_buf; mov.u64 %rd4, c_rht_sign_512;\n\
    mov.f32 %f0, 0f00000000; mov.u32 %r5, 0; mov.u32 %r6, %r1;\n\
L_load:\n    setp.ge.u32 %p0, %r6, %r3; @%p0 bra L_red;\n\
    mul.wide.u32 %rd5, %r6, 4; add.u64 %rd6, %rd0, %rd5; ld.global.f32 %f1, [%rd6];\n\
    add.u64 %rd7, %rd3, %rd5; st.shared.f32 [%rd7], %f1;\n\
    abs.f32 %f2, %f1; mov.b32 %r7, %f2; setp.ge.u32 %p1, %r7, 0x7f800000;\n\
    selp.u32 %r8, 1, 0, %p1; or.b32 %r5, %r5, %r8; max.f32 %f0, %f0, %f2; add.u32 %r6, %r6, 32; bra L_load;\n\
L_red:\n    mov.u32 %r9, 16;\n\
L_wred:\n    setp.eq.u32 %p0, %r9, 0; @%p0 bra L_pre;\n\
    shfl.sync.bfly.b32 %r10, %r5, %r9, 31, 0xffffffff;\n    or.b32 %r5, %r5, %r10; mov.b32 %r11, %f0;\n\
    shfl.sync.bfly.b32 %r12, %r11, %r9, 31, 0xffffffff;\n    mov.b32 %f2, %r12; max.f32 %f0, %f0, %f2; shr.u32 %r9, %r9, 1; bra L_wred;\n\
L_pre:\n    setp.ne.u32 %p1, %r5, 0; @!%p1 bra L_fin;\n    mov.f32 %f3, 0f7FC00000; mov.u32 %r6, %r1;\n\
L_nan:\n    setp.ge.u32 %p0, %r6, %r3; @%p0 bra L_done;\n\
    mul.wide.u32 %rd5, %r6, 4; add.u64 %rd6, %rd1, %rd5; st.global.f32 [%rd6], %f3; add.u32 %r6, %r6, 32; bra L_nan;\n\
L_fin:\n    mov.f32 %f4, 0f7A000000; setp.ge.f32 %p2, %f0, %f4;\n\
    mov.f32 %f5, 0f3B000000; mov.f32 %f6, 0f3F800000; selp.f32 %f7, %f5, %f6, %p2;\n\
    setp.eq.u32 %p3, %r4, 0; mov.u32 %r6, %r1;\n\
L_ps:\n    setp.ge.u32 %p0, %r6, %r3; @%p0 bra L_wi;\n\
    mul.wide.u32 %rd5, %r6, 4; add.u64 %rd7, %rd3, %rd5; ld.shared.f32 %f1, [%rd7]; mul.rn.f32 %f1, %f1, %f7;\n\
    @!%p3 bra L_ps_st;\n    shr.u32 %r13, %r6, 6; and.b32 %r14, %r6, 63; mul.wide.u32 %rd8, %r13, 8;\n\
    add.u64 %rd9, %rd4, %rd8; ld.const.u64 %rd10, [%rd9]; shr.b64 %rd10, %rd10, %r14; and.b64 %rd10, %rd10, 1;\n\
    setp.ne.u64 %p4, %rd10, 0; neg.f32 %f2, %f1; selp.f32 %f1, %f2, %f1, %p4;\n\
L_ps_st:\n    st.shared.f32 [%rd7], %f1; add.u32 %r6, %r6, 32; bra L_ps;\n\
L_wi:\n    bar.warp.sync 0xffffffff; mov.u32 %r15, 1; mov.u32 %r16, 0; shr.u32 %r17, %r3, 1;\n\
L_ws:\n    setp.ge.u32 %p0, %r15, %r3; @%p0 bra L_post;\n    sub.u32 %r18, %r15, 1; add.u32 %r19, %r16, 1; mov.u32 %r6, %r1;\n\
L_wp:\n    setp.ge.u32 %p0, %r6, %r17; @%p0 bra L_wn;\n\
    shr.u32 %r20, %r6, %r16; and.b32 %r21, %r6, %r18; shl.b32 %r20, %r20, %r19; add.u32 %r20, %r20, %r21;\n\
    add.u32 %r21, %r20, %r15; mul.wide.u32 %rd5, %r20, 4; mul.wide.u32 %rd6, %r21, 4;\n\
    add.u64 %rd7, %rd3, %rd5; add.u64 %rd8, %rd3, %rd6; ld.shared.f32 %f1, [%rd7]; ld.shared.f32 %f2, [%rd8];\n\
    add.rn.f32 %f8, %f1, %f2; sub.rn.f32 %f9, %f1, %f2; st.shared.f32 [%rd7], %f8; st.shared.f32 [%rd8], %f9;\n\
    add.u32 %r6, %r6, 32; bra L_wp;\n\
L_wn:\n    bar.warp.sync 0xffffffff; shl.b32 %r15, %r15, 1; add.u32 %r16, %r16, 1; bra L_ws;\n\
L_post:\n    cvt.rn.f32.u32 %f8, %r3; sqrt.rn.f32 %f8, %f8; div.rn.f32 %f8, %f6, %f8;\n\
    mov.f32 %f9, 0f44000000; mov.f32 %f10, 0fFF7FFFFF; mov.f32 %f11, 0f7F7FFFFF; mov.u32 %r6, %r1;\n\
L_st:\n    setp.ge.u32 %p0, %r6, %r3; @%p0 bra L_done;\n\
    mul.wide.u32 %rd5, %r6, 4; add.u64 %rd7, %rd3, %rd5; ld.shared.f32 %f1, [%rd7]; mul.rn.f32 %f1, %f1, %f8;\n\
    @%p3 bra L_pe;\n    shr.u32 %r13, %r6, 6; and.b32 %r14, %r6, 63; mul.wide.u32 %rd8, %r13, 8;\n\
    add.u64 %rd9, %rd4, %rd8; ld.const.u64 %rd10, [%rd9]; shr.b64 %rd10, %rd10, %r14; and.b64 %rd10, %rd10, 1;\n\
    setp.ne.u64 %p4, %rd10, 0; neg.f32 %f2, %f1; selp.f32 %f1, %f2, %f1, %p4;\n\
L_pe:\n    @!%p2 bra L_sg;\n    mul.rn.f32 %f1, %f1, %f9; max.f32 %f1, %f1, %f10; min.f32 %f1, %f1, %f11;\n\
L_sg:\n    add.u64 %rd6, %rd1, %rd5; st.global.f32 [%rd6], %f1; add.u32 %r6, %r6, 32; bra L_st;\n\
L_done:\n    ret;\n}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) planar `RHT_INT8` KV writer:
/// forward RHT + warp `amax` + `cvt.rni.s32.f32` `[-127, 127]` + atomic `scale = -1.0f32` fallback
/// to raw `F32` plane with `0` host sync.
pub const RHT_KV_WRITE_PLANAR_I8_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.const .align 8 .u64 c_rht_sign_w[8] = {\
0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0xD6E8FEB86659FD93,\
0xA5A35625E79FC31D, 0x517CC1B727220A95, 0x2545F4914F6CDD1D, 0xC6BC279692B5C323};\n\
.visible .entry saebyeok_rht_kv_write_planar_i8_f32(\n\
    .param .u64 param_in_f32,\n    .param .u64 param_codes_i8,\n\
    .param .u64 param_scales_f32,\n    .param .u64 param_fallback_f32,\n\
    .param .u32 param_slot_idx,\n    .param .u32 param_num_kv_heads,\n\
    .param .u32 param_head_dim,\n    .param .u32 param_fallback_slots\n)\n{\n\
    .shared .align 16 .f32 s_buf[512];\n\
    .reg .pred %p<6>;\n    .reg .b32 %r<24>;\n    .reg .b64 %rd<16>;\n    .reg .f32 %f<13>;\n\
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x;\n\
    ld.param.u32 %r2, [param_num_kv_heads];\n    ld.param.u32 %r3, [param_head_dim];\n\
    ld.param.u32 %r4, [param_slot_idx];\n    ld.param.u32 %r5, [param_fallback_slots];\n\
    setp.ge.u32 %p0, %r0, %r2; @%p0 bra L_done;\n    setp.ge.u32 %p0, %r1, 32; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r5, 0; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r3, 64; setp.eq.u32 %p1, %r3, 128; or.pred %p0, %p0, %p1;\n\
    setp.eq.u32 %p1, %r3, 256; or.pred %p0, %p0, %p1; setp.eq.u32 %p1, %r3, 512; or.pred %p0, %p0, %p1; @!%p0 bra L_done;\n\
    ld.param.u64 %rd0, [param_in_f32];\n    ld.param.u64 %rd1, [param_codes_i8];\n\
    ld.param.u64 %rd2, [param_scales_f32];\n    ld.param.u64 %rd3, [param_fallback_f32];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1;\n\
    cvta.to.global.u64 %rd2, %rd2; cvta.to.global.u64 %rd3, %rd3;\n\
    mul.wide.u32 %rd4, %r0, %r3; shl.b64 %rd5, %rd4, 2; add.u64 %rd0, %rd0, %rd5;\n\
    mad.lo.u32 %r6, %r4, %r2, %r0; mul.wide.u32 %rd6, %r6, %r3; add.u64 %rd1, %rd1, %rd6;\n\
    mul.wide.u32 %rd7, %r6, 4; add.u64 %rd2, %rd2, %rd7;\n\
    rem.u32 %r7, %r4, %r5; mad.lo.u32 %r8, %r7, %r2, %r0; mul.wide.u32 %rd8, %r8, %r3;\n\
    shl.b64 %rd8, %rd8, 2; add.u64 %rd3, %rd3, %rd8; mov.u64 %rd9, s_buf; mov.u64 %rd10, c_rht_sign_w;\n\
    mov.f32 %f0, 0f00000000; mov.u32 %r9, 0; mov.u32 %r10, %r1;\n\
L_ld:\n    setp.ge.u32 %p0, %r10, %r3; @%p0 bra L_r1;\n\
    mul.wide.u32 %rd11, %r10, 4; add.u64 %rd12, %rd0, %rd11; ld.global.f32 %f1, [%rd12];\n\
    add.u64 %rd13, %rd9, %rd11; st.shared.f32 [%rd13], %f1;\n\
    abs.f32 %f2, %f1; mov.b32 %r11, %f2; setp.ge.u32 %p1, %r11, 0x7f800000;\n\
    selp.u32 %r12, 1, 0, %p1; or.b32 %r9, %r9, %r12; max.f32 %f0, %f0, %f2; add.u32 %r10, %r10, 32; bra L_ld;\n\
L_r1:\n    mov.u32 %r13, 16;\n\
L_wr1:\n    setp.eq.u32 %p0, %r13, 0; @%p0 bra L_c1;\n\
    shfl.sync.bfly.b32 %r14, %r9, %r13, 31, 0xffffffff;\n    or.b32 %r9, %r9, %r14; mov.b32 %r15, %f0;\n\
    shfl.sync.bfly.b32 %r16, %r15, %r13, 31, 0xffffffff;\n    mov.b32 %f2, %r16; max.f32 %f0, %f0, %f2; shr.u32 %r13, %r13, 1; bra L_wr1;\n\
L_c1:\n    setp.ne.u32 %p1, %r9, 0; @%p1 bra L_fb;\n\
    mov.f32 %f3, 0f7A000000; setp.ge.f32 %p2, %f0, %f3;\n\
    mov.f32 %f4, 0f3B000000; mov.f32 %f5, 0f3F800000; selp.f32 %f6, %f4, %f5, %p2; mov.u32 %r10, %r1;\n\
L_sg:\n    setp.ge.u32 %p0, %r10, %r3; @%p0 bra L_wi;\n\
    mul.wide.u32 %rd11, %r10, 4; add.u64 %rd13, %rd9, %rd11; ld.shared.f32 %f1, [%rd13]; mul.rn.f32 %f1, %f1, %f6;\n\
    shr.u32 %r14, %r10, 6; and.b32 %r15, %r10, 63; mul.wide.u32 %rd14, %r14, 8; add.u64 %rd14, %rd10, %rd14;\n\
    ld.const.u64 %rd15, [%rd14]; shr.b64 %rd15, %rd15, %r15; and.b64 %rd15, %rd15, 1;\n\
    setp.ne.u64 %p3, %rd15, 0; neg.f32 %f2, %f1; selp.f32 %f1, %f2, %f1, %p3;\n\
    st.shared.f32 [%rd13], %f1; add.u32 %r10, %r10, 32; bra L_sg;\n\
L_wi:\n    bar.warp.sync 0xffffffff; mov.u32 %r17, 1; mov.u32 %r18, 0; shr.u32 %r19, %r3, 1;\n\
L_ws:\n    setp.ge.u32 %p0, %r17, %r3; @%p0 bra L_a2i;\n    sub.u32 %r20, %r17, 1; add.u32 %r21, %r18, 1; mov.u32 %r10, %r1;\n\
L_wp:\n    setp.ge.u32 %p0, %r10, %r19; @%p0 bra L_wn;\n\
    shr.u32 %r22, %r10, %r18; and.b32 %r23, %r10, %r20; shl.b32 %r22, %r22, %r21; add.u32 %r22, %r22, %r23;\n\
    add.u32 %r23, %r22, %r17; mul.wide.u32 %rd11, %r22, 4; mul.wide.u32 %rd12, %r23, 4;\n\
    add.u64 %rd13, %rd9, %rd11; add.u64 %rd14, %rd9, %rd12; ld.shared.f32 %f1, [%rd13]; ld.shared.f32 %f2, [%rd14];\n\
    add.rn.f32 %f7, %f1, %f2; sub.rn.f32 %f8, %f1, %f2; st.shared.f32 [%rd13], %f7; st.shared.f32 [%rd14], %f8;\n\
    add.u32 %r10, %r10, 32; bra L_wp;\n\
L_wn:\n    bar.warp.sync 0xffffffff; shl.b32 %r17, %r17, 1; add.u32 %r18, %r18, 1; bra L_ws;\n\
L_a2i:\n    cvt.rn.f32.u32 %f7, %r3; sqrt.rn.f32 %f7, %f7; div.rn.f32 %f7, %f5, %f7;\n\
    mov.f32 %f8, 0f44000000; mov.f32 %f9, 0fFF7FFFFF; mov.f32 %f10, 0f7F7FFFFF;\n\
    mov.f32 %f0, 0f00000000; mov.u32 %r9, 0; mov.u32 %r10, %r1;\n\
L_a2:\n    setp.ge.u32 %p0, %r10, %r3; @%p0 bra L_r2;\n\
    mul.wide.u32 %rd11, %r10, 4; add.u64 %rd13, %rd9, %rd11; ld.shared.f32 %f1, [%rd13]; mul.rn.f32 %f1, %f1, %f7;\n\
    @!%p2 bra L_a2s;\n    mul.rn.f32 %f1, %f1, %f8; max.f32 %f1, %f1, %f9; min.f32 %f1, %f1, %f10;\n\
L_a2s:\n    st.shared.f32 [%rd13], %f1; abs.f32 %f2, %f1; mov.b32 %r11, %f2;\n\
    setp.ge.u32 %p1, %r11, 0x7f800000; selp.u32 %r12, 1, 0, %p1; or.b32 %r9, %r9, %r12;\n\
    max.f32 %f0, %f0, %f2; add.u32 %r10, %r10, 32; bra L_a2;\n\
L_r2:\n    mov.u32 %r13, 16;\n\
L_wr2:\n    setp.eq.u32 %p0, %r13, 0; @%p0 bra L_qc;\n\
    shfl.sync.bfly.b32 %r14, %r9, %r13, 31, 0xffffffff;\n    or.b32 %r9, %r9, %r14; mov.b32 %r15, %f0;\n\
    shfl.sync.bfly.b32 %r16, %r15, %r13, 31, 0xffffffff;\n    mov.b32 %f2, %r16; max.f32 %f0, %f0, %f2; shr.u32 %r13, %r13, 1; bra L_wr2;\n\
L_qc:\n    mov.f32 %f11, 0f42FE0000; div.rn.f32 %f12, %f0, %f11; abs.f32 %f2, %f12; mov.b32 %r11, %f2;\n\
    setp.ge.u32 %p1, %r11, 0x7f800000; @%p1 bra L_fb;\n    setp.ne.u32 %p1, %r9, 0; @%p1 bra L_fb;\n\
    mov.f32 %f2, 0f00000000; setp.le.f32 %p1, %f12, %f2; @%p1 bra L_fb;\n\
    div.rn.f32 %f4, %f5, %f12; abs.f32 %f2, %f4; mov.b32 %r11, %f2; setp.ge.u32 %p1, %r11, 0x7f800000; @%p1 bra L_fb;\n\
    mov.f32 %f9, 0fC2FE0000; mov.u32 %r10, %r1;\n\
L_qs:\n    setp.ge.u32 %p0, %r10, %r3; @%p0 bra L_ss;\n\
    mul.wide.u32 %rd11, %r10, 4; add.u64 %rd13, %rd9, %rd11; ld.shared.f32 %f1, [%rd13];\n\
    mul.rn.f32 %f1, %f1, %f4; max.f32 %f1, %f1, %f9; min.f32 %f1, %f1, %f11; cvt.rni.s32.f32 %r12, %f1;\n\
    cvt.u64.u32 %rd12, %r10; add.u64 %rd14, %rd1, %rd12; st.global.s8 [%rd14], %r12; add.u32 %r10, %r10, 32; bra L_qs;\n\
L_ss:\n    setp.eq.u32 %p0, %r1, 0; @!%p0 bra L_done;\n    st.global.f32 [%rd2], %f12; bra L_done;\n\
L_fb:\n    mov.u32 %r10, %r1; mov.f32 %f2, 0f00000000; mov.u32 %r12, 0;\n\
L_fbl:\n    setp.ge.u32 %p0, %r10, %r3; @%p0 bra L_fbf;\n\
    mul.wide.u32 %rd11, %r10, 4; add.u64 %rd12, %rd0, %rd11; ld.global.f32 %f1, [%rd12];\n\
    abs.f32 %f3, %f1; mov.b32 %r11, %f3; setp.ge.u32 %p1, %r11, 0x7f800000; selp.f32 %f1, %f2, %f1, %p1;\n\
    add.u64 %rd13, %rd3, %rd11; st.global.f32 [%rd13], %f1;\n\
    cvt.u64.u32 %rd14, %r10; add.u64 %rd14, %rd1, %rd14; st.global.s8 [%rd14], %r12; add.u32 %r10, %r10, 32; bra L_fbl;\n\
L_fbf:\n    bar.warp.sync 0xffffffff; membar.gl; setp.eq.u32 %p0, %r1, 0; @!%p0 bra L_done;\n\
    mov.f32 %f12, 0fBF800000; st.global.wt.f32 [%rd2], %f12;\n\
L_done:\n    ret;\n}\n\0";

/// Null-terminated PTX 7.0 (`sm_80+`, `0` `.local` spill, `<= 128` regs) rotated-space GQA
/// attention step over planar `RHT_INT8` KV (`scale < 0.0` reads `F32` fallback slot), applying
/// inverse `R^T` once before output projection.
pub const GQA_ATTN_STEP_RHT_I8_KV_F32_PTX: &[u8] = b"\
.version 7.0\n.target sm_80\n.address_size 64\n\
.const .align 8 .u64 c_rht_sign_a[8] = {\
0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0xD6E8FEB86659FD93,\
0xA5A35625E79FC31D, 0x517CC1B727220A95, 0x2545F4914F6CDD1D, 0xC6BC279692B5C323};\n\
.visible .entry saebyeok_gqa_attn_step_rht_i8_kv_f32(\n\
    .param .u64 param_q_rot_f32,\n    .param .u64 param_q_gate_f32,\n\
    .param .u64 param_k_codes_i8,\n    .param .u64 param_k_scales_f32,\n    .param .u64 param_k_fallback_f32,\n\
    .param .u64 param_v_codes_i8,\n    .param .u64 param_v_scales_f32,\n    .param .u64 param_v_fallback_f32,\n\
    .param .u64 param_out_f32,\n    .param .u64 param_scores_f32,\n\
    .param .u32 param_seq_len,\n    .param .u32 param_num_heads,\n    .param .u32 param_num_kv_heads,\n\
    .param .u32 param_head_dim,\n    .param .u32 param_fb_slots_and_flags\n)\n{\n\
    .shared .align 16 .f32 s_q[512];\n    .shared .align 16 .f32 s_acc[512];\n    .shared .align 16 .f32 s_fb[512];\n\
    .reg .pred %p<6>;\n    .reg .b32 %r<26>;\n    .reg .b64 %rd<22>;\n    .reg .f32 %f<20>;\n\
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x;\n\
    ld.param.u32 %r2, [param_seq_len];\n    ld.param.u32 %r3, [param_num_heads];\n    ld.param.u32 %r4, [param_num_kv_heads];\n\
    ld.param.u32 %r5, [param_head_dim];\n    ld.param.u32 %r6, [param_fb_slots_and_flags];\n\
    shr.u32 %r7, %r6, 16; and.b32 %r7, %r7, 1; and.b32 %r6, %r6, 65535;\n\
    setp.ge.u32 %p0, %r0, %r3; @%p0 bra L_done;\n    setp.ge.u32 %p0, %r1, 32; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r2, 0; @%p0 bra L_done;\n    setp.eq.u32 %p0, %r4, 0; @%p0 bra L_done;\n    setp.eq.u32 %p0, %r6, 0; @%p0 bra L_done;\n\
    setp.eq.u32 %p0, %r5, 64; setp.eq.u32 %p1, %r5, 128; or.pred %p0, %p0, %p1;\n\
    setp.eq.u32 %p1, %r5, 256; or.pred %p0, %p0, %p1; setp.eq.u32 %p1, %r5, 512; or.pred %p0, %p0, %p1; @!%p0 bra L_done;\n\
    div.u32 %r8, %r3, %r4; div.u32 %r9, %r0, %r8;\n\
    ld.param.u64 %rd0, [param_q_rot_f32];\n    ld.param.u64 %rd1, [param_q_gate_f32];\n\
    ld.param.u64 %rd2, [param_k_codes_i8];\n    ld.param.u64 %rd3, [param_k_scales_f32];\n    ld.param.u64 %rd4, [param_k_fallback_f32];\n\
    ld.param.u64 %rd5, [param_v_codes_i8];\n    ld.param.u64 %rd6, [param_v_scales_f32];\n    ld.param.u64 %rd7, [param_v_fallback_f32];\n\
    ld.param.u64 %rd8, [param_out_f32];\n    ld.param.u64 %rd9, [param_scores_f32];\n\
    cvta.to.global.u64 %rd0, %rd0; cvta.to.global.u64 %rd1, %rd1; cvta.to.global.u64 %rd2, %rd2;\n\
    cvta.to.global.u64 %rd3, %rd3; cvta.to.global.u64 %rd4, %rd4; cvta.to.global.u64 %rd5, %rd5;\n\
    cvta.to.global.u64 %rd6, %rd6; cvta.to.global.u64 %rd7, %rd7; cvta.to.global.u64 %rd8, %rd8; cvta.to.global.u64 %rd9, %rd9;\n\
    mul.wide.u32 %rd10, %r0, %r5; shl.b64 %rd10, %rd10, 2;\n\
    add.u64 %rd0, %rd0, %rd10; add.u64 %rd1, %rd1, %rd10; add.u64 %rd8, %rd8, %rd10;\n\
    mul.wide.u32 %rd11, %r0, %r2; shl.b64 %rd11, %rd11, 2; add.u64 %rd9, %rd9, %rd11;\n\
    mov.u64 %rd12, s_q; mov.u64 %rd13, s_acc; mov.u64 %rd14, s_fb; mov.u64 %rd15, c_rht_sign_a;\n\
    mov.f32 %f0, 0f00000000; mov.u32 %r10, %r1;\n\
L_lq:\n    setp.ge.u32 %p0, %r10, %r5; @%p0 bra L_qs;\n\
    mul.wide.u32 %rd16, %r10, 4; add.u64 %rd17, %rd0, %rd16; ld.global.f32 %f1, [%rd17];\n\
    add.u64 %rd18, %rd12, %rd16; st.shared.f32 [%rd18], %f1; add.u64 %rd19, %rd13, %rd16; st.shared.f32 [%rd19], %f0;\n\
    add.u32 %r10, %r10, 32; bra L_lq;\n\
L_qs:\n    bar.warp.sync 0xffffffff; cvt.rn.f32.u32 %f2, %r5; sqrt.rn.f32 %f2, %f2;\n\
    mov.f32 %f3, 0f3F800000; div.rn.f32 %f4, %f3, %f2; mov.f32 %f5, 0fFF800000; mov.u32 %r11, 0;\n\
L_tk:\n    setp.ge.u32 %p0, %r11, %r2; @%p0 bra L_sm;\n\
    mad.lo.u32 %r12, %r11, %r4, %r9; mul.wide.u32 %rd16, %r12, 4; add.u64 %rd17, %rd3, %rd16;\n\
    ld.global.f32 %f6, [%rd17]; setp.lt.f32 %p1, %f6, %f0; @%p1 bra L_kfb;\n\
    mul.wide.u32 %rd16, %r12, %r5; add.u64 %rd17, %rd2, %rd16; mov.f32 %f7, 0f00000000; mov.u32 %r10, %r1;\n\
L_kd:\n    setp.ge.u32 %p0, %r10, %r5; @%p0 bra L_kr;\n\
    mul.wide.u32 %rd18, %r10, 4; add.u64 %rd19, %rd12, %rd18; ld.shared.f32 %f8, [%rd19];\n\
    cvt.u64.u32 %rd20, %r10; add.u64 %rd20, %rd17, %rd20; ld.global.s8 %r13, [%rd20];\n\
    cvt.rn.f32.s32 %f9, %r13; fma.rn.f32 %f7, %f8, %f9, %f7; add.u32 %r10, %r10, 32; bra L_kd;\n\
L_kr:\n    mov.u32 %r14, 16;\n\
L_kwr:\n    setp.eq.u32 %p0, %r14, 0; @%p0 bra L_ksc;\n\
    mov.b32 %r15, %f7;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f9, %r16; add.rn.f32 %f7, %f7, %f9; shr.u32 %r14, %r14, 1; bra L_kwr;\n\
L_ksc:\n    mul.rn.f32 %f7, %f7, %f6; bra L_kst;\n\
L_kfb:\n    rem.u32 %r13, %r11, %r6; mad.lo.u32 %r14, %r13, %r4, %r9;\n\
    mul.wide.u32 %rd16, %r14, %r5; shl.b64 %rd16, %rd16, 2; add.u64 %rd17, %rd4, %rd16; mov.f32 %f16, 0f00000000; mov.u32 %r10, %r1;\n\
L_kfl:\n    setp.ge.u32 %p0, %r10, %r5; @%p0 bra L_kfa;\n\
    mul.wide.u32 %rd18, %r10, 4; add.u64 %rd19, %rd17, %rd18; ld.global.f32 %f8, [%rd19];\n\
    add.u64 %rd20, %rd14, %rd18; st.shared.f32 [%rd20], %f8; abs.f32 %f9, %f8; max.f32 %f16, %f16, %f9; add.u32 %r10, %r10, 32; bra L_kfl;\n\
L_kfa:\n    mov.u32 %r14, 16;\n\
L_kfaw:\n    setp.eq.u32 %p0, %r14, 0; @%p0 bra L_kfp0;\n\
    mov.b32 %r15, %f16;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f9, %r16; max.f32 %f16, %f16, %f9; shr.u32 %r14, %r14, 1; bra L_kfaw;\n\
L_kfp0:\n    mov.f32 %f17, 0f7A000000; setp.ge.f32 %p4, %f16, %f17; mov.f32 %f17, 0f3B000000; selp.f32 %f17, %f17, %f3, %p4; mov.u32 %r10, %r1;\n\
L_kfsgn:\n    setp.ge.u32 %p0, %r10, %r5; @%p0 bra L_kfw;\n\
    mul.wide.u32 %rd18, %r10, 4; add.u64 %rd20, %rd14, %rd18; ld.shared.f32 %f8, [%rd20]; mul.rn.f32 %f8, %f8, %f17;\n\
    shr.u32 %r15, %r10, 6; and.b32 %r16, %r10, 63; mul.wide.u32 %rd21, %r15, 8; add.u64 %rd21, %rd15, %rd21;\n\
    ld.const.u64 %rd21, [%rd21]; shr.b64 %rd21, %rd21, %r16; and.b64 %rd21, %rd21, 1;\n\
    setp.ne.u64 %p2, %rd21, 0; neg.f32 %f9, %f8; selp.f32 %f8, %f9, %f8, %p2; st.shared.f32 [%rd20], %f8; add.u32 %r10, %r10, 32; bra L_kfsgn;\n\
L_kfw:\n    bar.warp.sync 0xffffffff; mov.u32 %r17, 1; mov.u32 %r18, 0; shr.u32 %r19, %r5, 1;\n\
L_kfs:\n    setp.ge.u32 %p0, %r17, %r5; @%p0 bra L_kdi;\n    sub.u32 %r20, %r17, 1; add.u32 %r21, %r18, 1; mov.u32 %r10, %r1;\n\
L_kfp:\n    setp.ge.u32 %p0, %r10, %r19; @%p0 bra L_kfn;\n\
    shr.u32 %r22, %r10, %r18; and.b32 %r23, %r10, %r20; shl.b32 %r22, %r22, %r21; add.u32 %r22, %r22, %r23;\n\
    add.u32 %r23, %r22, %r17; mul.wide.u32 %rd18, %r22, 4; mul.wide.u32 %rd19, %r23, 4;\n\
    add.u64 %rd20, %rd14, %rd18; add.u64 %rd21, %rd14, %rd19; ld.shared.f32 %f8, [%rd20]; ld.shared.f32 %f9, [%rd21];\n\
    add.rn.f32 %f10, %f8, %f9; sub.rn.f32 %f11, %f8, %f9; st.shared.f32 [%rd20], %f10; st.shared.f32 [%rd21], %f11;\n\
    add.u32 %r10, %r10, 32; bra L_kfp;\n\
L_kfn:\n    bar.warp.sync 0xffffffff; shl.b32 %r17, %r17, 1; add.u32 %r18, %r18, 1; bra L_kfs;\n\
L_kdi:\n    mov.f32 %f7, 0f00000000; mov.f32 %f17, 0f44000000; mov.f32 %f18, 0fFF7FFFFF; mov.f32 %f19, 0f7F7FFFFF; mov.u32 %r10, %r1;\n\
L_kfd:\n    setp.ge.u32 %p0, %r10, %r5; @%p0 bra L_kfr;\n\
    mul.wide.u32 %rd18, %r10, 4; add.u64 %rd19, %rd12, %rd18; add.u64 %rd20, %rd14, %rd18;\n\
    ld.shared.f32 %f8, [%rd19]; ld.shared.f32 %f9, [%rd20]; mul.rn.f32 %f9, %f9, %f4;\n\
    @!%p4 bra L_kfd2; mul.rn.f32 %f9, %f9, %f17; max.f32 %f9, %f9, %f18; min.f32 %f9, %f9, %f19;\n\
L_kfd2:\n    fma.rn.f32 %f7, %f8, %f9, %f7; add.u32 %r10, %r10, 32; bra L_kfd;\n\
L_kfr:\n    mov.u32 %r14, 16;\n\
L_kfwr:\n    setp.eq.u32 %p0, %r14, 0; @%p0 bra L_kst;\n\
    mov.b32 %r15, %f7;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f9, %r16; add.rn.f32 %f7, %f7, %f9; shr.u32 %r14, %r14, 1; bra L_kfwr;\n\
L_kst:\n    mul.rn.f32 %f7, %f7, %f4; max.f32 %f5, %f5, %f7; setp.eq.u32 %p2, %r1, 0; @!%p2 bra L_tkn;\n\
    mul.wide.u32 %rd16, %r11, 4; add.u64 %rd17, %rd9, %rd16; st.global.f32 [%rd17], %f7;\n\
L_tkn:\n    add.u32 %r11, %r11, 1; bra L_tk;\n\
L_sm:\n    bar.warp.sync 0xffffffff; mov.f32 %f10, 0f00000000; mov.f32 %f11, 0f3FB8AA3B; mov.f32 %f12, 0fC2FC0000; mov.u32 %r11, %r1;\n\
L_sml:\n    setp.ge.u32 %p0, %r11, %r2; @%p0 bra L_smr;\n\
    mul.wide.u32 %rd16, %r11, 4; add.u64 %rd17, %rd9, %rd16; ld.global.f32 %f8, [%rd17];\n\
    sub.rn.f32 %f8, %f8, %f5; mul.rn.f32 %f8, %f8, %f11; max.f32 %f8, %f8, %f12; ex2.approx.f32 %f8, %f8;\n\
    st.global.f32 [%rd17], %f8; add.rn.f32 %f10, %f10, %f8; add.u32 %r11, %r11, 32; bra L_sml;\n\
L_smr:\n    mov.u32 %r14, 16;\n\
L_smw:\n    setp.eq.u32 %p0, %r14, 0; @%p0 bra L_vi;\n\
    mov.b32 %r15, %f10;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f9, %r16; add.rn.f32 %f10, %f10, %f9; shr.u32 %r14, %r14, 1; bra L_smw;\n\
L_vi:\n    setp.gt.f32 %p1, %f10, %f0; mov.b32 %r15, %f10; setp.lt.u32 %p2, %r15, 0x7f800000; and.pred %p1, %p1, %p2;\n\
    div.rn.f32 %f13, %f3, %f10; selp.f32 %f13, %f13, %f0, %p1; bar.warp.sync 0xffffffff; mov.u32 %r11, 0;\n\
L_tv:\n    setp.ge.u32 %p0, %r11, %r2; @%p0 bra L_iw;\n\
    mul.wide.u32 %rd16, %r11, 4; add.u64 %rd17, %rd9, %rd16; ld.global.f32 %f8, [%rd17]; mul.rn.f32 %f8, %f8, %f13;\n\
    mad.lo.u32 %r12, %r11, %r4, %r9; mul.wide.u32 %rd16, %r12, 4; add.u64 %rd17, %rd6, %rd16;\n\
    ld.global.f32 %f6, [%rd17]; setp.lt.f32 %p1, %f6, %f0; @%p1 bra L_vfb;\n\
    mul.rn.f32 %f9, %f8, %f6; mul.wide.u32 %rd16, %r12, %r5; add.u64 %rd17, %rd5, %rd16; mov.u32 %r10, %r1;\n\
L_va:\n    setp.ge.u32 %p0, %r10, %r5; @%p0 bra L_tvn;\n\
    cvt.u64.u32 %rd18, %r10; add.u64 %rd19, %rd17, %rd18; ld.global.s8 %r13, [%rd19]; cvt.rn.f32.s32 %f14, %r13;\n\
    mul.wide.u32 %rd20, %r10, 4; add.u64 %rd20, %rd13, %rd20; ld.shared.f32 %f15, [%rd20];\n\
    fma.rn.f32 %f15, %f9, %f14, %f15; st.shared.f32 [%rd20], %f15; add.u32 %r10, %r10, 32; bra L_va;\n\
L_vfb:\n    rem.u32 %r13, %r11, %r6; mad.lo.u32 %r14, %r13, %r4, %r9;\n\
    mul.wide.u32 %rd16, %r14, %r5; shl.b64 %rd16, %rd16, 2; add.u64 %rd17, %rd7, %rd16; mov.f32 %f16, 0f00000000; mov.u32 %r10, %r1;\n\
L_vfl:\n    setp.ge.u32 %p0, %r10, %r5; @%p0 bra L_vfa0;\n\
    mul.wide.u32 %rd18, %r10, 4; add.u64 %rd19, %rd17, %rd18; ld.global.f32 %f14, [%rd19];\n\
    add.u64 %rd20, %rd14, %rd18; st.shared.f32 [%rd20], %f14; abs.f32 %f15, %f14; max.f32 %f16, %f16, %f15; add.u32 %r10, %r10, 32; bra L_vfl;\n\
L_vfa0:\n    mov.u32 %r14, 16;\n\
L_vfaw:\n    setp.eq.u32 %p0, %r14, 0; @%p0 bra L_vfp0;\n\
    mov.b32 %r15, %f16;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f15, %r16; max.f32 %f16, %f16, %f15; shr.u32 %r14, %r14, 1; bra L_vfaw;\n\
L_vfp0:\n    mov.f32 %f17, 0f7A000000; setp.ge.f32 %p4, %f16, %f17; mov.f32 %f17, 0f3B000000; selp.f32 %f17, %f17, %f3, %p4; mov.u32 %r10, %r1;\n\
L_vfsgn:\n    setp.ge.u32 %p0, %r10, %r5; @%p0 bra L_vfw;\n\
    mul.wide.u32 %rd18, %r10, 4; add.u64 %rd20, %rd14, %rd18; ld.shared.f32 %f14, [%rd20]; mul.rn.f32 %f14, %f14, %f17;\n\
    shr.u32 %r15, %r10, 6; and.b32 %r16, %r10, 63; mul.wide.u32 %rd21, %r15, 8; add.u64 %rd21, %rd15, %rd21;\n\
    ld.const.u64 %rd21, [%rd21]; shr.b64 %rd21, %rd21, %r16; and.b64 %rd21, %rd21, 1;\n\
    setp.ne.u64 %p2, %rd21, 0; neg.f32 %f15, %f14; selp.f32 %f14, %f15, %f14, %p2; st.shared.f32 [%rd20], %f14; add.u32 %r10, %r10, 32; bra L_vfsgn;\n\
L_vfw:\n    bar.warp.sync 0xffffffff; mov.u32 %r17, 1; mov.u32 %r18, 0; shr.u32 %r19, %r5, 1;\n\
L_vfs:\n    setp.ge.u32 %p0, %r17, %r5; @%p0 bra L_vfa;\n    sub.u32 %r20, %r17, 1; add.u32 %r21, %r18, 1; mov.u32 %r10, %r1;\n\
L_vfp:\n    setp.ge.u32 %p0, %r10, %r19; @%p0 bra L_vfn;\n\
    shr.u32 %r22, %r10, %r18; and.b32 %r23, %r10, %r20; shl.b32 %r22, %r22, %r21; add.u32 %r22, %r22, %r23;\n\
    add.u32 %r23, %r22, %r17; mul.wide.u32 %rd18, %r22, 4; mul.wide.u32 %rd19, %r23, 4;\n\
    add.u64 %rd20, %rd14, %rd18; add.u64 %rd21, %rd14, %rd19; ld.shared.f32 %f14, [%rd20]; ld.shared.f32 %f15, [%rd21];\n\
    add.rn.f32 %f6, %f14, %f15; sub.rn.f32 %f9, %f14, %f15; st.shared.f32 [%rd20], %f6; st.shared.f32 [%rd21], %f9;\n\
    add.u32 %r10, %r10, 32; bra L_vfp;\n\
L_vfn:\n    bar.warp.sync 0xffffffff; shl.b32 %r17, %r17, 1; add.u32 %r18, %r18, 1; bra L_vfs;\n\
L_vfa:\n    mov.f32 %f17, 0f44000000; mov.f32 %f18, 0fFF7FFFFF; mov.f32 %f19, 0f7F7FFFFF; mov.u32 %r10, %r1;\n\
L_vfal:\n    setp.ge.u32 %p0, %r10, %r5; @%p0 bra L_tvn;\n\
    mul.wide.u32 %rd18, %r10, 4; add.u64 %rd19, %rd14, %rd18; add.u64 %rd20, %rd13, %rd18;\n\
    ld.shared.f32 %f14, [%rd19]; mul.rn.f32 %f14, %f14, %f4;\n\
    @!%p4 bra L_vfal2; mul.rn.f32 %f14, %f14, %f17; max.f32 %f14, %f14, %f18; min.f32 %f14, %f14, %f19;\n\
L_vfal2:\n    ld.shared.f32 %f15, [%rd20]; fma.rn.f32 %f15, %f8, %f14, %f15;\n\
    st.shared.f32 [%rd20], %f15; add.u32 %r10, %r10, 32; bra L_vfal;\n\
L_tvn:\n    add.u32 %r11, %r11, 1; bra L_tv;\n\
L_iw:\n    bar.warp.sync 0xffffffff; mov.f32 %f16, 0f00000000; mov.u32 %r10, %r1;\n\
L_iwa:\n    setp.ge.u32 %p0, %r10, %r5; @%p0 bra L_iwar;\n\
    mul.wide.u32 %rd18, %r10, 4; add.u64 %rd19, %rd13, %rd18; ld.shared.f32 %f14, [%rd19]; abs.f32 %f15, %f14; max.f32 %f16, %f16, %f15; add.u32 %r10, %r10, 32; bra L_iwa;\n\
L_iwar:\n    mov.u32 %r14, 16;\n\
L_iwaw:\n    setp.eq.u32 %p0, %r14, 0; @%p0 bra L_iwp;\n\
    mov.b32 %r15, %f16;\n    shfl.sync.bfly.b32 %r16, %r15, %r14, 31, 0xffffffff;\n    mov.b32 %f15, %r16; max.f32 %f16, %f16, %f15; shr.u32 %r14, %r14, 1; bra L_iwaw;\n\
L_iwp:\n    mov.f32 %f17, 0f7A000000; setp.ge.f32 %p4, %f16, %f17; @!%p4 bra L_iwgo; mov.f32 %f17, 0f3B000000; mov.u32 %r10, %r1;\n\
L_iwps:\n    setp.ge.u32 %p0, %r10, %r5; @%p0 bra L_iwgo;\n\
    mul.wide.u32 %rd18, %r10, 4; add.u64 %rd19, %rd13, %rd18; ld.shared.f32 %f14, [%rd19]; mul.rn.f32 %f14, %f14, %f17; st.shared.f32 [%rd19], %f14; add.u32 %r10, %r10, 32; bra L_iwps;\n\
L_iwgo:\n    bar.warp.sync 0xffffffff; mov.u32 %r17, 1; mov.u32 %r18, 0; shr.u32 %r19, %r5, 1;\n\
L_is:\n    setp.ge.u32 %p0, %r17, %r5; @%p0 bra L_oi;\n    sub.u32 %r20, %r17, 1; add.u32 %r21, %r18, 1; mov.u32 %r10, %r1;\n\
L_ip:\n    setp.ge.u32 %p0, %r10, %r19; @%p0 bra L_in;\n\
    shr.u32 %r22, %r10, %r18; and.b32 %r23, %r10, %r20; shl.b32 %r22, %r22, %r21; add.u32 %r22, %r22, %r23;\n\
    add.u32 %r23, %r22, %r17; mul.wide.u32 %rd18, %r22, 4; mul.wide.u32 %rd19, %r23, 4;\n\
    add.u64 %rd20, %rd13, %rd18; add.u64 %rd21, %rd13, %rd19; ld.shared.f32 %f14, [%rd20]; ld.shared.f32 %f15, [%rd21];\n\
    add.rn.f32 %f6, %f14, %f15; sub.rn.f32 %f9, %f14, %f15; st.shared.f32 [%rd20], %f6; st.shared.f32 [%rd21], %f9;\n\
    add.u32 %r10, %r10, 32; bra L_ip;\n\
L_in:\n    bar.warp.sync 0xffffffff; shl.b32 %r17, %r17, 1; add.u32 %r18, %r18, 1; bra L_is;\n\
L_oi:\n    setp.ne.u32 %p3, %r7, 0; mov.f32 %f12, 0f42FC0000; mov.f32 %f13, 0fC2FC0000;\n\
    mov.f32 %f17, 0f44000000; mov.f32 %f18, 0fFF7FFFFF; mov.f32 %f19, 0f7F7FFFFF; mov.u32 %r10, %r1;\n\
L_ol:\n    setp.ge.u32 %p0, %r10, %r5; @%p0 bra L_done;\n\
    mul.wide.u32 %rd18, %r10, 4; add.u64 %rd19, %rd13, %rd18; ld.shared.f32 %f14, [%rd19]; mul.rn.f32 %f14, %f14, %f4;\n\
    shr.u32 %r15, %r10, 6; and.b32 %r16, %r10, 63; mul.wide.u32 %rd20, %r15, 8; add.u64 %rd20, %rd15, %rd20;\n\
    ld.const.u64 %rd21, [%rd20]; shr.b64 %rd21, %rd21, %r16; and.b64 %rd21, %rd21, 1;\n\
    setp.ne.u64 %p2, %rd21, 0; neg.f32 %f15, %f14; selp.f32 %f14, %f15, %f14, %p2;\n\
    @!%p4 bra L_og; mul.rn.f32 %f14, %f14, %f17; max.f32 %f14, %f14, %f18; min.f32 %f14, %f14, %f19;\n\
L_og:\n    @!%p3 bra L_os;\n\
    add.u64 %rd20, %rd1, %rd18; ld.global.f32 %f6, [%rd20]; neg.f32 %f6, %f6; mul.rn.f32 %f6, %f6, %f11;\n\
    max.f32 %f6, %f6, %f13; min.f32 %f6, %f6, %f12; ex2.approx.f32 %f6, %f6;\n\
    add.rn.f32 %f6, %f3, %f6; div.rn.f32 %f6, %f3, %f6; mul.rn.f32 %f14, %f14, %f6;\n\
L_os:\n    add.u64 %rd20, %rd8, %rd18; st.global.f32 [%rd20], %f14; add.u32 %r10, %r10, 32; bra L_ol;\n\
L_done:\n    ret;\n}\n\0";
