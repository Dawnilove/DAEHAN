// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `SimHotCortex` digital-twin execution kernels for `SAEBYEOK` batched `27L ViT` (`vision_ptx`),
//! unified 4-bit `IQ4_XS` / `Q4_K` `Q8_1` dyadic `dp4a`, planar `RHT_INT8` + `FP16` KV cache,
//! on-device `LmHead` LoRA, batched `GatedDeltaNet` chunk `M=4`, fused `Q8_1` epilogues, and
//! parallel `GpuParallelSampler` (`100%` safe Rust, `0` `unsafe`).

use saebyeok_contract::{WeightQuantKind, Q4_SUPERBLOCK_WEIGHTS};
use saebyeok_core::forward_oracle::gqa_attention_step_f32_with_scratch;
use saebyeok_core::qwen4_policy::f64_to_f16_clamped_bits;
use saebyeok_core::safetensors::{bf16_le_to_f32, f16_le_to_f32};
use saebyeok_core::vq165_swiglu_elem_f32;

use crate::composable_kernels::{sigmoid_f32, silu_f32};
use crate::hot_kernels::fused_epilogue::{
    fused_residual_rmsnorm_q8_1_reference_f32, fused_swiglu_q8_1_reference_f32,
};
use crate::hot_kernels::gpu_sampler::{gpu_sample_token_reference_f32, GpuSamplerParams};
use crate::hot_kernels::q4_superblock_dp4a::{
    q4_row_dot_q24_40_exact, quantize_f32_block_to_q8_1,
};
use crate::hot_kernels::rht_kv::{
    gqa_attn_step_rht_i8_kv_reference_f32, rht_kv_write_head_planar_i8_f32,
    rht_transform_head_f32,
};
use crate::hot_kernels::{f32_to_q24_40_clamped, q24_40_to_f32, Q8_1_BLOCK_BYTES};
use crate::port::{CortexError, CortexPipelineConfig, KernelArg, KernelLaunchSpec};
use crate::vision_ptx::{vis_gelu_erf_reference_f32, vis_gelu_tanh_reference_f32};

use super::{SimDeviceBuffer, SimHotCortex};

impl SimHotCortex {
    pub(super) fn resolve_write_slice_parts<'a>(
        config: &CortexPipelineConfig,
        pinned_dtoh: &'a mut [u8],
        device_buffers: &'a mut [SimDeviceBuffer],
        arg: KernelArg,
        min_bytes: usize,
    ) -> Result<&'a mut [u8], CortexError> {
        let act_bytes = config.layer_activation_bytes;
        match arg {
            KernelArg::LayerActOut { layer_idx } => {
                if layer_idx >= config.num_layers {
                    return Err(CortexError::LayerOutOfRange {
                        layer_idx,
                        num_layers: config.num_layers,
                    });
                }
                if min_bytes > act_bytes {
                    return Err(CortexError::OutputBufferTooSmall {
                        got: act_bytes,
                        min: min_bytes,
                    });
                }
                let start = layer_idx * act_bytes;
                Ok(&mut pinned_dtoh[start..start + min_bytes])
            }
            KernelArg::DeviceBuffer {
                buffer_id,
                byte_offset,
            } => {
                let buf = Self::find_live_buffer_mut_in(device_buffers, buffer_id)?;
                let end = byte_offset.checked_add(min_bytes).ok_or(
                    CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: min_bytes,
                        capacity: buf.data.len(),
                    },
                )?;
                if byte_offset % 4 != 0 || end > buf.data.len() {
                    return Err(CortexError::DeviceBufferOutOfBounds {
                        buffer_id,
                        offset: byte_offset,
                        len: min_bytes,
                        capacity: buf.data.len(),
                    });
                }
                Ok(&mut buf.data[byte_offset..end])
            }
            _ => Err(CortexError::InvalidKernelLaunchConfig),
        }
    }

    pub(super) fn execute_sim_vis_gelu_tanh_inplace_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let len = match args[1] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            len,
            &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_out.resize(len, 0.0);
        for i in 0..len {
            self.scratch.buf_out[i] = vis_gelu_tanh_reference_f32(self.scratch.buf_a[i]);
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[0],
            &self.scratch.buf_out[..len],
        )
    }

    pub(super) fn execute_sim_vis_gelu_erf_inplace_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let len = match args[1] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            len,
            &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_out.resize(len, 0.0);
        for i in 0..len {
            self.scratch.buf_out[i] = vis_gelu_erf_reference_f32(self.scratch.buf_a[i]);
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[0],
            &self.scratch.buf_out[..len],
        )
    }

    pub(super) fn execute_sim_vis_bias_add_2d_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let num_rows = match args[2] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let cols = match args[3] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let total = num_rows
            .checked_mul(cols)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            cols,
            &mut self.scratch.buf_b,
        )?;
        self.scratch.buf_out.resize(total, 0.0);
        for r in 0..num_rows {
            let row_off = r * cols;
            for c in 0..cols {
                self.scratch.buf_out[row_off + c] =
                    self.scratch.buf_a[row_off + c] + self.scratch.buf_b[c];
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[0],
            &self.scratch.buf_out[..total],
        )
    }

    pub(super) fn execute_sim_vis_qkv_split_rope_2d_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let seq_len = match args[6] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_heads = match args[7] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let head_dim = match args[8] {
            KernelArg::U32(v) if v >= 2 && v % 2 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let half = head_dim / 2;
        let h_dim = num_heads
            .checked_mul(head_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let seq_h = seq_len
            .checked_mul(h_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let qkv_elems = seq_h
            .checked_mul(3)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let rope_elems = seq_len
            .checked_mul(half)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            qkv_elems,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            rope_elems,
            &mut self.scratch.buf_b,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            rope_elems,
            &mut self.scratch.buf_c,
        )?;

        self.scratch.buf_d.resize(seq_h, 0.0);
        self.scratch.buf_e.resize(seq_h, 0.0);
        self.scratch.buf_f.resize(seq_h, 0.0);

        for t in 0..seq_len {
            let qkv_base = t * 3 * h_dim;
            let dst_base = t * h_dim;
            let cs_base = t * half;
            for h_idx in 0..num_heads {
                let h_off = h_idx * head_dim;
                for pair in 0..half {
                    let cos_v = self.scratch.buf_b[cs_base + pair];
                    let sin_v = self.scratch.buf_c[cs_base + pair];

                    let q0 = self.scratch.buf_a[qkv_base + h_off + pair];
                    let q1 = self.scratch.buf_a[qkv_base + h_off + pair + half];
                    self.scratch.buf_d[dst_base + h_off + pair] = q0 * cos_v - q1 * sin_v;
                    self.scratch.buf_d[dst_base + h_off + pair + half] = q0 * sin_v + q1 * cos_v;

                    let k0 = self.scratch.buf_a[qkv_base + h_dim + h_off + pair];
                    let k1 = self.scratch.buf_a[qkv_base + h_dim + h_off + pair + half];
                    self.scratch.buf_e[dst_base + h_off + pair] = k0 * cos_v - k1 * sin_v;
                    self.scratch.buf_e[dst_base + h_off + pair + half] = k0 * sin_v + k1 * cos_v;

                    self.scratch.buf_f[dst_base + h_off + pair] =
                        self.scratch.buf_a[qkv_base + 2 * h_dim + h_off + pair];
                    self.scratch.buf_f[dst_base + h_off + pair + half] =
                        self.scratch.buf_a[qkv_base + 2 * h_dim + h_off + pair + half];
                }
            }
        }

        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[3],
            &self.scratch.buf_d[..seq_h],
        )?;
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[4],
            &self.scratch.buf_e[..seq_h],
        )?;
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[5],
            &self.scratch.buf_f[..seq_h],
        )
    }

    pub(super) fn execute_sim_vis_mha_batched_f32(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        if spec.block_dim != [32, 1, 1] {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let seq_len = match args[4] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_heads = match args[5] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let head_dim = match args[6] {
            KernelArg::U32(v) if v > 0 && v <= 128 && v % 2 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let total_blocks = seq_len
            .checked_mul(num_heads)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if (spec.grid_dim[0] as usize) < total_blocks {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let h_dim = num_heads
            .checked_mul(head_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let total_elems = seq_len
            .checked_mul(h_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total_elems,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            total_elems,
            &mut self.scratch.buf_b,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            total_elems,
            &mut self.scratch.buf_c,
        )?;

        self.scratch.buf_out.resize(total_elems, 0.0);
        let inv_sqrt_d = 1.0f32 / (head_dim as f32).sqrt();
        let mut o_acc = [0.0f32; 128];
        for t in 0..seq_len {
            for head in 0..num_heads {
                let q_off = t * h_dim + head * head_dim;
                let q_head = &self.scratch.buf_a[q_off..q_off + head_dim];
                o_acc[..head_dim].fill(0.0);
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                for s in 0..seq_len {
                    let kv_off = s * h_dim + head * head_dim;
                    let k_head = &self.scratch.buf_b[kv_off..kv_off + head_dim];
                    let v_head = &self.scratch.buf_c[kv_off..kv_off + head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot = q_head[d].mul_add(k_head[d], dot);
                    }
                    dot *= inv_sqrt_d;
                    let new_m = m.max(dot);
                    let alpha = ((m - new_m) * core::f32::consts::LOG2_E)
                        .clamp(-126.0, 0.0)
                        .exp2();
                    let w = ((dot - new_m) * core::f32::consts::LOG2_E)
                        .clamp(-126.0, 0.0)
                        .exp2();
                    l = l.mul_add(alpha, w);
                    m = new_m;
                    for d in 0..head_dim {
                        o_acc[d] = w.mul_add(v_head[d], o_acc[d] * alpha);
                    }
                }
                let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                let dst = &mut self.scratch.buf_out[q_off..q_off + head_dim];
                for d in 0..head_dim {
                    dst[d] = o_acc[d] * inv_l;
                }
            }
        }

        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[3],
            &self.scratch.buf_out[..total_elems],
        )
    }

    pub(super) fn execute_sim_vis_dp4a_gemm_batched_dscale_f32(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let rows = match args[5] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let cols = match args[6] {
            KernelArg::U32(v) if v >= 4 && v % 4 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_rows = match args[7] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let act_stride_bytes = match args[8] {
            KernelArg::U32(v) if (v as usize) >= cols && v % 4 == 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride_elems = match args[9] {
            KernelArg::U32(v) if (v as usize) >= rows => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let warps_per_block = (spec.block_dim[0] as usize) / 32;
        let row_blocks = rows.div_ceil(warps_per_block);
        let num_tiles = num_rows.div_ceil(8);
        let needed_blocks = num_tiles
            .checked_mul(row_blocks)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if (spec.grid_dim[0] as usize) < needed_blocks {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        let w_bytes = rows
            .checked_mul(cols)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let s_bytes = rows
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let act_bytes = (num_rows - 1)
            .checked_mul(act_stride_bytes)
            .and_then(|v| v.checked_add(cols))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let scales_bytes = num_rows
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let total_out_elems = (num_rows - 1)
            .checked_mul(out_stride_elems)
            .and_then(|v| v.checked_add(rows))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[4],
            total_out_elems,
            &mut self.scratch.buf_out,
        )?;
        {
            let w_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[0],
                w_bytes,
            )?;
            let s_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[1],
                s_bytes,
            )?;
            let x_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[2],
                act_bytes,
            )?;
            let as_slice = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[3],
                scales_bytes,
            )?;

            for tile_idx in 0..num_tiles {
                let t_base = tile_idx * 8;
                let m_tile = (num_rows - t_base).min(8);
                let mut act_scales = [0.0f32; 8];
                for (m, dst) in act_scales.iter_mut().take(m_tile).enumerate() {
                    let off = (t_base + m) * 4;
                    *dst = f32::from_le_bytes([
                        as_slice[off],
                        as_slice[off + 1],
                        as_slice[off + 2],
                        as_slice[off + 3],
                    ]);
                }
                for r in 0..rows {
                    let row_w = &w_slice[r * cols..(r + 1) * cols];
                    let sb = &s_slice[r * 4..(r + 1) * 4];
                    let r_scale = f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
                    for (m, &a_scale) in act_scales.iter().take(m_tile).enumerate() {
                        let row_t = t_base + m;
                        let x_m = &x_slice[row_t * act_stride_bytes..row_t * act_stride_bytes + cols];
                        let mut acc: i32 = 0;
                        for c in 0..cols {
                            acc = acc
                                .wrapping_add(i32::from(row_w[c] as i8) * i32::from(x_m[c] as i8));
                        }
                        self.scratch.buf_out[row_t * out_stride_elems + r] =
                            (acc as f32) * (r_scale * a_scale);
                    }
                }
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[4],
            &self.scratch.buf_out[..total_out_elems],
        )
    }

    pub(super) fn execute_sim_vis_f32_gemm_batched_f32(
        &mut self,
        spec: &KernelLaunchSpec,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        if spec.block_dim[0] < 32 || spec.block_dim[0] % 32 != 0 {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let rows = match args[3] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let cols = match args[4] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_rows = match args[5] {
            KernelArg::U32(v) if v > 0 => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let x_stride = match args[6] {
            KernelArg::U32(v) if (v as usize) >= cols => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride = match args[7] {
            KernelArg::U32(v) if (v as usize) >= rows => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let warps_per_block = (spec.block_dim[0] as usize) / 32;
        let row_blocks = rows.div_ceil(warps_per_block);
        let num_tiles = num_rows.div_ceil(8);
        let needed_blocks = num_tiles
            .checked_mul(row_blocks)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if (spec.grid_dim[0] as usize) < needed_blocks {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        let w_len = rows
            .checked_mul(cols)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let x_len = (num_rows - 1)
            .checked_mul(x_stride)
            .and_then(|v| v.checked_add(cols))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let o_len = (num_rows - 1)
            .checked_mul(out_stride)
            .and_then(|v| v.checked_add(rows))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            w_len,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            x_len,
            &mut self.scratch.buf_b,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            o_len,
            &mut self.scratch.buf_out,
        )?;
        for t in 0..num_rows {
            let x_row = &self.scratch.buf_b[t * x_stride..t * x_stride + cols];
            for r in 0..rows {
                let w_row = &self.scratch.buf_a[r * cols..(r + 1) * cols];
                let mut acc = 0.0f64;
                for c in 0..cols {
                    acc = f64::from(w_row[c]).mul_add(f64::from(x_row[c]), acc);
                }
                self.scratch.buf_out[t * out_stride + r] = acc as f32;
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_out[..o_len],
        )
    }

    pub(super) fn execute_sim_quantize_q8_1_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let cols = match args[2] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[3] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let in_stride = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_blocks = cols / 256;
        let in_len = (m_width - 1) * in_stride + cols;
        let out_bytes = (m_width - 1) * out_stride + num_blocks * Q8_1_BLOCK_BYTES;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            in_len,
            &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_bytes.resize(out_bytes, 0);
        self.scratch.buf_bytes[..out_bytes].fill(0);
        for m in 0..m_width {
            let src_row = &self.scratch.buf_a[m * in_stride..m * in_stride + cols];
            let dst_base = m * out_stride;
            for b in 0..num_blocks {
                quantize_f32_block_to_q8_1(
                    &src_row[b * 256..(b + 1) * 256],
                    &mut self.scratch.buf_bytes[dst_base + b * Q8_1_BLOCK_BYTES
                        ..dst_base + (b + 1) * Q8_1_BLOCK_BYTES],
                )?;
            }
        }
        let dst = Self::resolve_write_slice_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[1],
            out_bytes,
        )?;
        dst.copy_from_slice(&self.scratch.buf_bytes[..out_bytes]);
        Ok(())
    }

    pub(super) fn execute_sim_q4_gemv_q24_40_f32(
        &mut self,
        quant: WeightQuantKind,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let rows = match args[3] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let cols = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let x_stride = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride = match args[7] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let sb_bytes = quant
            .superblock_bytes()
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let num_blocks = cols / 256;
        let row_bytes = num_blocks * sb_bytes;
        let w_bytes = rows * row_bytes;
        let x_bytes = (m_width - 1) * x_stride + num_blocks * Q8_1_BLOCK_BYTES;
        let out_len = (m_width - 1) * out_stride + rows;

        let w_copy = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            w_bytes,
        )?
        .to_vec();
        let x_copy = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            x_bytes,
        )?
        .to_vec();

        self.scratch.buf_out.resize(out_len, 0.0);
        for m in 0..m_width {
            let x_row = &x_copy[m * x_stride..m * x_stride + num_blocks * Q8_1_BLOCK_BYTES];
            for r in 0..rows {
                let w_row = &w_copy[r * row_bytes..(r + 1) * row_bytes];
                let q24 = q4_row_dot_q24_40_exact(quant, w_row, x_row, num_blocks);
                self.scratch.buf_out[m * out_stride + r] = q24_40_to_f32(q24);
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_out[..out_len],
        )
    }

    pub(super) fn execute_sim_dp4a_shortlist_gemm_m4_dscale(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let vocab_size = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let shortlist_len = match args[7] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let cols = match args[8] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[9] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let act_stride = match args[10] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride = match args[11] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };

        let act_bytes = (m_width - 1) * act_stride + cols;
        let out_len = (m_width - 1) * out_stride + shortlist_len;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            vocab_size,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[3],
            m_width,
            &mut self.scratch.buf_b,
        )?;
        {
            let sl_bytes = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[4],
                shortlist_len * 4,
            )?;
            self.scratch.buf_u32.resize(shortlist_len, 0);
            for (c, dst) in sl_bytes
                .chunks_exact(4)
                .zip(self.scratch.buf_u32.iter_mut())
            {
                *dst = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        let weights = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            vocab_size * cols,
        )?;
        let acts = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            act_bytes,
        )?;

        self.scratch.buf_out.resize(out_len, f32::NEG_INFINITY);
        for s in 0..shortlist_len {
            let row_id = self.scratch.buf_u32[s] as usize;
            if row_id >= vocab_size {
                for m in 0..m_width {
                    self.scratch.buf_out[m * out_stride + s] = f32::NEG_INFINITY;
                }
                continue;
            }
            let w_row = &weights[row_id * cols..(row_id + 1) * cols];
            let r_scale = self.scratch.buf_a[row_id];
            for m in 0..m_width {
                let x_row = &acts[m * act_stride..m * act_stride + cols];
                let mut dot = 0i32;
                for c in 0..cols {
                    dot = dot.wrapping_add(i32::from(w_row[c] as i8) * i32::from(x_row[c] as i8));
                }
                let comb_scale = r_scale * self.scratch.buf_b[m];
                self.scratch.buf_out[m * out_stride + s] = (dot as f32) * comb_scale;
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[5],
            &self.scratch.buf_out[..out_len],
        )
    }

    pub(super) fn execute_sim_q4_shortlist_gemm_q24_40_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let vocab_size = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let shortlist_len = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let cols = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[7] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let x_stride = match args[8] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride = match args[9] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let quant = match args[10] {
            KernelArg::U32(1) => WeightQuantKind::Iq4Xs,
            KernelArg::U32(2) => WeightQuantKind::Q4K,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let sb_bytes = quant
            .superblock_bytes()
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let num_blocks = cols / 256;
        let row_bytes = num_blocks * sb_bytes;
        let w_bytes = vocab_size * row_bytes;
        let x_bytes = (m_width - 1) * x_stride + num_blocks * Q8_1_BLOCK_BYTES;
        let out_len = (m_width - 1) * out_stride + shortlist_len;

        let w_copy = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            w_bytes,
        )?
        .to_vec();
        let x_copy = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            x_bytes,
        )?
        .to_vec();
        {
            let sl_bytes = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[2],
                shortlist_len * 4,
            )?;
            self.scratch.buf_u32.resize(shortlist_len, 0);
            for (c, dst) in sl_bytes
                .chunks_exact(4)
                .zip(self.scratch.buf_u32.iter_mut())
            {
                *dst = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }

        self.scratch.buf_out.resize(out_len, f32::NEG_INFINITY);
        for s in 0..shortlist_len {
            let row_id = self.scratch.buf_u32[s] as usize;
            if row_id >= vocab_size {
                for m in 0..m_width {
                    self.scratch.buf_out[m * out_stride + s] = f32::NEG_INFINITY;
                }
                continue;
            }
            let w_row = &w_copy[row_id * row_bytes..(row_id + 1) * row_bytes];
            for m in 0..m_width {
                let x_row = &x_copy[m * x_stride..m * x_stride + num_blocks * Q8_1_BLOCK_BYTES];
                let q24 = q4_row_dot_q24_40_exact(quant, w_row, x_row, num_blocks);
                self.scratch.buf_out[m * out_stride + s] = q24_40_to_f32(q24);
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[3],
            &self.scratch.buf_out[..out_len],
        )
    }

    pub(super) fn execute_sim_q4_2d_gate_up_swiglu_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let inter_dim = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let hidden_dim = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_pairs = match args[7] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let x_stride = match args[8] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let quant = match args[9] {
            KernelArg::U32(1) => WeightQuantKind::Iq4Xs,
            KernelArg::U32(2) => WeightQuantKind::Q4K,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride = match args[10] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let sb_bytes = quant
            .superblock_bytes()
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let num_blocks = hidden_dim / 256;
        let row_bytes = num_blocks * sb_bytes;
        let mat_bytes = inter_dim * row_bytes;
        let x_row_bytes = num_blocks * Q8_1_BLOCK_BYTES;

        let read_u64s =
            |arg: KernelArg, n: usize, sim: &SimHotCortex| -> Result<Vec<u64>, CortexError> {
                let s = Self::resolve_read_slice_parts(
                    &sim.config,
                    &sim.pinned_htod,
                    &sim.pinned_dtoh,
                    &sim.device_buffers,
                    arg,
                    n * 8,
                )?;
                Ok(s.chunks_exact(8)
                    .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                    .collect())
            };
        let gate_ptrs = read_u64s(args[0], num_pairs, self)?;
        let up_ptrs = read_u64s(args[1], num_pairs, self)?;
        let tok_raw = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[3],
            num_pairs * 4,
        )?;
        let tok_ms: Vec<usize> = tok_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
            .collect();
        let max_m = tok_ms.iter().copied().max().unwrap_or(0);
        let x_total_bytes = max_m * x_stride + x_row_bytes;
        let x_all = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            x_total_bytes,
        )?
        .to_vec();

        let out_len = (num_pairs - 1) * out_stride + inter_dim;
        self.scratch.buf_out.resize(out_len, 0.0);
        for p in 0..num_pairs {
            let gate_w =
                Self::resolve_tagged_ptr_slice(&self.device_buffers, gate_ptrs[p], mat_bytes)?;
            let up_w = Self::resolve_tagged_ptr_slice(&self.device_buffers, up_ptrs[p], mat_bytes)?;
            let m = tok_ms[p];
            let x_row = &x_all[m * x_stride..m * x_stride + x_row_bytes];
            for r in 0..inter_dim {
                let g_val = q24_40_to_f32(q4_row_dot_q24_40_exact(
                    quant,
                    &gate_w[r * row_bytes..(r + 1) * row_bytes],
                    x_row,
                    num_blocks,
                ));
                let u_val = q24_40_to_f32(q4_row_dot_q24_40_exact(
                    quant,
                    &up_w[r * row_bytes..(r + 1) * row_bytes],
                    x_row,
                    num_blocks,
                ));
                self.scratch.buf_out[p * out_stride + r] = vq165_swiglu_elem_f32(g_val, u_val);
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[4],
            &self.scratch.buf_out[..out_len],
        )
    }

    pub(super) fn execute_sim_q4_2d_down_q24_40_add(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let hidden_dim = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let inter_dim = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_pairs = match args[7] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let act_stride = match args[8] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let quant = match args[9] {
            KernelArg::U32(1) => WeightQuantKind::Iq4Xs,
            KernelArg::U32(2) => WeightQuantKind::Q4K,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let acc_stride = match args[10] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let sb_bytes = quant
            .superblock_bytes()
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let num_blocks = inter_dim / 256;
        let row_bytes = num_blocks * sb_bytes;
        let mat_bytes = hidden_dim * row_bytes;
        let a_row_bytes = num_blocks * Q8_1_BLOCK_BYTES;

        let down_raw = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            num_pairs * 8,
        )?;
        let down_ptrs: Vec<u64> = down_raw
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        let a_total_bytes = (num_pairs - 1) * act_stride + a_row_bytes;
        let act_all = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            a_total_bytes,
        )?
        .to_vec();
        let tok_raw = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            num_pairs * 4,
        )?;
        let tok_ms: Vec<usize> = tok_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
            .collect();
        let rw_raw = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[3],
            num_pairs * 4,
        )?;
        let router_ws: Vec<f32> = rw_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let max_m = tok_ms.iter().copied().max().unwrap_or(0);
        let acc_elems = max_m * acc_stride + hidden_dim;
        self.scratch.buf_i64.resize(acc_elems, 0);
        {
            let acc_raw = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[4],
                acc_elems * 8,
            )?;
            for (c, dst) in acc_raw
                .chunks_exact(8)
                .zip(self.scratch.buf_i64[..acc_elems].iter_mut())
            {
                *dst = i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            }
        }

        for p in 0..num_pairs {
            let down_w =
                Self::resolve_tagged_ptr_slice(&self.device_buffers, down_ptrs[p], mat_bytes)?;
            let a_row = &act_all[p * act_stride..p * act_stride + a_row_bytes];
            let m = tok_ms[p];
            let rw = router_ws[p];
            for r in 0..hidden_dim {
                let y = q24_40_to_f32(q4_row_dot_q24_40_exact(
                    quant,
                    &down_w[r * row_bytes..(r + 1) * row_bytes],
                    a_row,
                    num_blocks,
                ));
                let q_term = f32_to_q24_40_clamped(y * rw);
                let idx = m * acc_stride + r;
                self.scratch.buf_i64[idx] = self.scratch.buf_i64[idx].wrapping_add(q_term);
            }
        }
        let acc_dst = Self::resolve_write_slice_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[4],
            acc_elems * 8,
        )?;
        for (&v, chunk) in self.scratch.buf_i64[..acc_elems]
            .iter()
            .zip(acc_dst.chunks_exact_mut(8))
        {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }

    pub(super) fn execute_sim_rmsnorm_zero_centered_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let num_heads = match args[3] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let head_dim = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let eps = match args[5] {
            KernelArg::F32(v) => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let total = num_heads * head_dim;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            head_dim,
            &mut self.scratch.buf_b,
        )?;
        self.scratch.buf_out.resize(total, 0.0);
        for h in 0..num_heads {
            let base = h * head_dim;
            let mut sq = 0.0f32;
            for i in 0..head_dim {
                let x = self.scratch.buf_a[base + i];
                sq = x.mul_add(x, sq);
            }
            let rrms = 1.0f32 / (sq / (head_dim as f32) + eps).sqrt();
            for i in 0..head_dim {
                self.scratch.buf_out[base + i] =
                    self.scratch.buf_a[base + i] * rrms * (1.0f32 + self.scratch.buf_b[i]);
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_out[..total],
        )
    }

    pub(super) fn execute_sim_f32_to_f16_pack(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let n = match args[2] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            n,
            &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_bytes.resize(n * 2, 0);
        for i in 0..n {
            let bits = f64_to_f16_clamped_bits(f64::from(self.scratch.buf_a[i]));
            self.scratch.buf_bytes[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
        let dst = Self::resolve_write_slice_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[1],
            n * 2,
        )?;
        dst.copy_from_slice(&self.scratch.buf_bytes[..n * 2]);
        Ok(())
    }

    pub(super) fn execute_sim_gqa_attn_step_f16_kv_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let seq_len = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_heads = match args[7] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_kv_heads = match args[8] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let head_dim = match args[9] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let kv_dim = match args[10] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let q_len = num_heads * head_dim;
        let kv_elems = seq_len * kv_dim;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            q_len,
            &mut self.scratch.buf_a,
        )?;
        let has_q_gate = !matches!(args[1], KernelArg::U64(0));
        if has_q_gate {
            Self::read_f32_arg_into_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[1],
                q_len,
                &mut self.scratch.buf_b,
            )?;
        }
        let k_raw = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            kv_elems * 2,
        )?;
        self.scratch.buf_c.resize(kv_elems, 0.0);
        for (c, dst) in k_raw
            .chunks_exact(2)
            .zip(self.scratch.buf_c[..kv_elems].iter_mut())
        {
            *dst = f16_le_to_f32([c[0], c[1]]);
        }
        let v_raw = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[3],
            kv_elems * 2,
        )?;
        self.scratch.buf_d.resize(kv_elems, 0.0);
        for (c, dst) in v_raw
            .chunks_exact(2)
            .zip(self.scratch.buf_d[..kv_elems].iter_mut())
        {
            *dst = f16_le_to_f32([c[0], c[1]]);
        }
        self.scratch.buf_out.resize(q_len, 0.0);
        self.scratch.scores.resize(seq_len, 0.0);
        let q_gate_opt = if has_q_gate {
            Some(&self.scratch.buf_b[..q_len])
        } else {
            None
        };
        gqa_attention_step_f32_with_scratch(
            &self.scratch.buf_a[..q_len],
            q_gate_opt,
            &self.scratch.buf_c[..kv_elems],
            &self.scratch.buf_d[..kv_elems],
            seq_len,
            num_heads,
            num_kv_heads,
            head_dim,
            kv_dim,
            &mut self.scratch.buf_out[..q_len],
            &mut self.scratch.scores[..seq_len],
        );
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[4],
            &self.scratch.buf_out[..q_len],
        )
    }

    pub(super) fn execute_sim_deltanet_chunk_m4_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let nk = match args[8] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let nv = match args[9] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let hd = match args[10] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[11] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let qkv_stride = match args[12] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride = match args[13] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let qkv_dim = (2 * nk + nv) * hd;
        let v_dim = nv * hd;
        let state_len = nv * hd * hd;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            (m_width - 1) * qkv_stride + qkv_dim,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            m_width * nv,
            &mut self.scratch.buf_b,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            m_width * nv,
            &mut self.scratch.buf_c,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[3],
            nv,
            &mut self.scratch.buf_d,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[4],
            nv,
            &mut self.scratch.buf_e,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[5],
            state_len,
            &mut self.scratch.buf_f,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[6],
            state_len,
            &mut self.scratch.buf_g,
        )?;

        let out_len = (m_width - 1) * out_stride + v_dim;
        self.scratch.buf_out.resize(out_len, 0.0);
        let v_per_k = nv / nk;
        let inv_sqrt_d = 1.0f32 / (hd as f32).sqrt();

        for m in 0..m_width {
            let qkv_m = &self.scratch.buf_a[m * qkv_stride..m * qkv_stride + qkv_dim];
            for hv in 0..nv {
                let hk = hv / v_per_k;
                let q_raw = &qkv_m[hk * hd..(hk + 1) * hd];
                let k_raw = &qkv_m[(nk + hk) * hd..(nk + hk + 1) * hd];
                let v_raw = &qkv_m[(2 * nk + hv) * hd..(2 * nk + hv + 1) * hd];
                let q_sq: f32 = q_raw.iter().map(|&x| x * x).sum();
                let k_sq: f32 = k_raw.iter().map(|&x| x * x).sum();
                let q_inv = inv_sqrt_d / (q_sq + 1e-6f32).sqrt();
                let k_inv = 1.0f32 / (k_sq + 1e-6f32).sqrt();
                let beta = sigmoid_f32(self.scratch.buf_b[m * nv + hv]);
                let x_a = self.scratch.buf_c[m * nv + hv] + self.scratch.buf_e[hv];
                let sp = if x_a > 20.0 {
                    x_a
                } else {
                    (1.0f32 + x_a.exp()).ln()
                };
                let g_decay = (-self.scratch.buf_d[hv].exp() * sp).exp();

                let s_off = hv * hd * hd;
                let mut cur_s = vec![0.0f32; hd * hd];
                if m <= 1 {
                    cur_s.copy_from_slice(&self.scratch.buf_f[s_off..s_off + hd * hd]);
                } else {
                    cur_s.copy_from_slice(&self.scratch.buf_g[s_off..s_off + hd * hd]);
                }
                for dv in 0..hd {
                    let mut kv_mem = 0.0f32;
                    for dk in 0..hd {
                        let s_dec = cur_s[dk * hd + dv] * g_decay;
                        kv_mem = s_dec.mul_add(k_raw[dk] * k_inv, kv_mem);
                    }
                    let delta = (v_raw[dv] - kv_mem) * beta;
                    let mut o_val = 0.0f32;
                    for dk in 0..hd {
                        let s_new = (cur_s[dk * hd + dv] * g_decay) + (k_raw[dk] * k_inv) * delta;
                        cur_s[dk * hd + dv] = s_new;
                        o_val = s_new.mul_add(q_raw[dk] * q_inv, o_val);
                    }
                    self.scratch.buf_out[m * out_stride + hv * hd + dv] = o_val;
                }
                if m == 0 {
                    self.scratch.buf_f[s_off..s_off + hd * hd].copy_from_slice(&cur_s);
                } else {
                    self.scratch.buf_g[s_off..s_off + hd * hd].copy_from_slice(&cur_s);
                }
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[5],
            &self.scratch.buf_f[..state_len],
        )?;
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[6],
            &self.scratch.buf_g[..state_len],
        )?;
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[7],
            &self.scratch.buf_out[..out_len],
        )
    }

    pub(super) fn execute_sim_deltanet_rmsnorm_gated_batch_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let nv = match args[3] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let hd = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let io_stride = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let z_stride = match args[7] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let eps = match args[8] {
            KernelArg::F32(v) => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let use_sigmoid = matches!(args[9], KernelArg::U32(1));
        let v_dim = nv * hd;
        let io_len = (m_width - 1) * io_stride + v_dim;
        let z_len = (m_width - 1) * z_stride + v_dim;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            io_len,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            z_len,
            &mut self.scratch.buf_b,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            hd,
            &mut self.scratch.buf_c,
        )?;
        for m in 0..m_width {
            for hv in 0..nv {
                let io_base = m * io_stride + hv * hd;
                let z_base = m * z_stride + hv * hd;
                let mut sq = 0.0f32;
                for i in 0..hd {
                    let v = self.scratch.buf_a[io_base + i];
                    sq = v.mul_add(v, sq);
                }
                let rrms = 1.0f32 / (sq / (hd as f32) + eps).sqrt();
                for i in 0..hd {
                    let z = self.scratch.buf_b[z_base + i];
                    let gate = if use_sigmoid {
                        sigmoid_f32(z)
                    } else {
                        silu_f32(z)
                    };
                    self.scratch.buf_a[io_base + i] =
                        self.scratch.buf_a[io_base + i] * rrms * self.scratch.buf_c[i] * gate;
                }
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[0],
            &self.scratch.buf_a[..io_len],
        )
    }

    pub(super) fn execute_sim_lm_head_lora_a_batch_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let h_dim = match args[3] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let rank = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let h_stride = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let scale = match args[7] {
            KernelArg::F32(v) => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let h_len = (m_width - 1) * h_stride + h_dim;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            h_len,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            rank * h_dim,
            &mut self.scratch.buf_b,
        )?;
        self.scratch.buf_out.resize(m_width * rank, 0.0);
        for m in 0..m_width {
            let h_row = &self.scratch.buf_a[m * h_stride..m * h_stride + h_dim];
            for k in 0..rank {
                let a_row = &self.scratch.buf_b[k * h_dim..(k + 1) * h_dim];
                let mut acc = 0.0f32;
                for j in 0..h_dim {
                    acc = h_row[j].mul_add(a_row[j], acc);
                }
                self.scratch.buf_out[m * rank + k] = acc * scale;
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_out[..m_width * rank],
        )
    }

    pub(super) fn execute_sim_lm_head_lora_b_add_batch_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let vocab_size = match args[3] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let rank = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let logits_stride = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let b_is_bf16 = matches!(args[7], KernelArg::U32(1));
        let b_bytes = vocab_size * rank * if b_is_bf16 { 2 } else { 4 };
        let l_len = (m_width - 1) * logits_stride + vocab_size;

        let b_raw = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            b_bytes,
        )?
        .to_vec();
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            m_width * rank,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            l_len,
            &mut self.scratch.buf_out,
        )?;

        for m in 0..m_width {
            let u_row = &self.scratch.buf_a[m * rank..(m + 1) * rank];
            let l_base = m * logits_stride;
            for v in 0..vocab_size {
                let mut acc = 0.0f32;
                if b_is_bf16 {
                    let row_off = v * rank * 2;
                    for k in 0..rank {
                        let o = row_off + k * 2;
                        let bv = bf16_le_to_f32([b_raw[o], b_raw[o + 1]]);
                        acc = bv.mul_add(u_row[k], acc);
                    }
                } else {
                    let row_off = v * rank * 4;
                    for k in 0..rank {
                        let o = row_off + k * 4;
                        let bv = f32::from_le_bytes([b_raw[o], b_raw[o + 1], b_raw[o + 2], b_raw[o + 3]]);
                        acc = bv.mul_add(u_row[k], acc);
                    }
                }
                self.scratch.buf_out[l_base + v] += acc;
            }
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_out[..l_len],
        )
    }

    pub(super) fn execute_sim_rht_transform_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let num_heads = match args[2] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let head_dim = match args[3] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let is_inverse = matches!(args[4], KernelArg::U32(1));
        let total = num_heads * head_dim;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total,
            &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_out.resize(total, 0.0);
        for h in 0..num_heads {
            let off = h * head_dim;
            rht_transform_head_f32(
                &self.scratch.buf_a[off..off + head_dim],
                &mut self.scratch.buf_out[off..off + head_dim],
                is_inverse,
            )?;
        }
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[1],
            &self.scratch.buf_out[..total],
        )
    }

    pub(super) fn execute_sim_rht_kv_write_planar_i8_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let slot_idx = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_kv_heads = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let head_dim = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let fallback_slots = match args[7] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let kv_dim = num_kv_heads * head_dim;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            kv_dim,
            &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_i8.resize(kv_dim, 0);
        self.scratch.buf_b.resize(num_kv_heads, 0.0);
        self.scratch.buf_c.resize(kv_dim, 0.0);
        self.scratch.buf_d.resize(head_dim, 0.0);

        let mut any_fallback = false;
        for kh in 0..num_kv_heads {
            let off = kh * head_dim;
            let quantized = rht_kv_write_head_planar_i8_f32(
                &self.scratch.buf_a[off..off + head_dim],
                &mut self.scratch.buf_i8[off..off + head_dim],
                &mut self.scratch.buf_b[kh],
                &mut self.scratch.buf_c[off..off + head_dim],
                &mut self.scratch.buf_d[..head_dim],
            )?;
            if !quantized {
                any_fallback = true;
            }
        }

        let codes_off = slot_idx * kv_dim;
        let scales_off = slot_idx * num_kv_heads * 4;
        let fb_off = (slot_idx % fallback_slots) * kv_dim * 4;

        let codes_slice = Self::resolve_write_slice_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[1],
            codes_off + kv_dim,
        )?;
        for i in 0..kv_dim {
            codes_slice[codes_off + i] = self.scratch.buf_i8[i] as u8;
        }
        if any_fallback {
            let fb_slice = Self::resolve_write_slice_parts(
                &self.config,
                &mut self.pinned_dtoh,
                &mut self.device_buffers,
                args[3],
                fb_off + kv_dim * 4,
            )?;
            for (i, &val) in self.scratch.buf_c[..kv_dim].iter().enumerate() {
                let o = fb_off + i * 4;
                fb_slice[o..o + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        let scales_slice = Self::resolve_write_slice_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            scales_off + num_kv_heads * 4,
        )?;
        for (kh, &sc) in self.scratch.buf_b[..num_kv_heads].iter().enumerate() {
            let o = scales_off + kh * 4;
            scales_slice[o..o + 4].copy_from_slice(&sc.to_le_bytes());
        }
        Ok(())
    }

    pub(super) fn execute_sim_gqa_attn_step_rht_i8_kv_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let seq_len = match args[10] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_heads = match args[11] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let num_kv_heads = match args[12] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let head_dim = match args[13] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let fb_packed = match args[14] {
            KernelArg::U32(v) => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let fallback_slots = (fb_packed & 0xFFFF) as usize;
        let use_q_gate = ((fb_packed >> 16) & 1) != 0;
        let q_len = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let codes_len = seq_len * kv_dim;
        let scales_len = seq_len * num_kv_heads;
        let fb_len = fallback_slots * kv_dim;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            q_len,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            q_len,
            &mut self.scratch.buf_b,
        )?;
        let k_codes: Vec<i8> = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            codes_len,
        )?
        .iter()
        .map(|&b| b as i8)
        .collect();
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[3],
            scales_len,
            &mut self.scratch.buf_c,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[4],
            fb_len,
            &mut self.scratch.buf_d,
        )?;
        let v_codes: Vec<i8> = Self::resolve_read_slice_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[5],
            codes_len,
        )?
        .iter()
        .map(|&b| b as i8)
        .collect();
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[6],
            scales_len,
            &mut self.scratch.buf_e,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[7],
            fb_len,
            &mut self.scratch.buf_f,
        )?;

        self.scratch.buf_out.resize(q_len, 0.0);
        self.scratch.scores.resize(num_heads * seq_len, 0.0);
        gqa_attn_step_rht_i8_kv_reference_f32(
            &self.scratch.buf_a[..q_len],
            &self.scratch.buf_b[..q_len],
            &k_codes,
            &self.scratch.buf_c[..scales_len],
            &self.scratch.buf_d[..fb_len],
            &v_codes,
            &self.scratch.buf_e[..scales_len],
            &self.scratch.buf_f[..fb_len],
            &mut self.scratch.buf_out[..q_len],
            &mut self.scratch.scores[..num_heads * seq_len],
            seq_len,
            num_heads,
            num_kv_heads,
            head_dim,
            fallback_slots,
            use_q_gate,
        )?;
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[8],
            &self.scratch.buf_out[..q_len],
        )?;
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[9],
            &self.scratch.scores[..num_heads * seq_len],
        )
    }

    pub(super) fn execute_sim_fused_residual_rmsnorm_q8_1_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let h_dim = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let q8_stride = match args[7] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let eps = match args[8] {
            KernelArg::F32(v) => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let zero_centered = matches!(args[9], KernelArg::U32(1));
        let residual_scale = match args[10] {
            KernelArg::F32(v) => v,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let total = m_width * h_dim;
        let row_q8 = (h_dim / Q4_SUPERBLOCK_WEIGHTS) * Q8_1_BLOCK_BYTES;
        let q8_total = (m_width - 1) * q8_stride + row_q8;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            total,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            total,
            &mut self.scratch.buf_b,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[2],
            h_dim,
            &mut self.scratch.buf_c,
        )?;
        self.scratch.buf_out.resize(total, 0.0);
        self.scratch.buf_bytes.resize(q8_total, 0);
        {
            let existing = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[4],
                q8_total,
            )?;
            self.scratch.buf_bytes[..q8_total].copy_from_slice(existing);
        }
        fused_residual_rmsnorm_q8_1_reference_f32(
            &mut self.scratch.buf_a[..total],
            &self.scratch.buf_b[..total],
            &self.scratch.buf_c[..h_dim],
            &mut self.scratch.buf_out[..total],
            &mut self.scratch.buf_bytes[..q8_total],
            h_dim,
            m_width,
            q8_stride,
            eps,
            zero_centered,
            residual_scale,
        )?;
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[0],
            &self.scratch.buf_a[..total],
        )?;
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[3],
            &self.scratch.buf_out[..total],
        )?;
        let dst = Self::resolve_write_slice_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[4],
            q8_total,
        )?;
        dst.copy_from_slice(&self.scratch.buf_bytes[..q8_total]);
        Ok(())
    }

    pub(super) fn execute_sim_fused_swiglu_q8_1_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let cols = match args[3] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let m_width = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let in_stride = match args[5] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let out_stride = match args[6] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let in_len = (m_width - 1) * in_stride + cols;
        let row_q8 = (cols / Q4_SUPERBLOCK_WEIGHTS) * Q8_1_BLOCK_BYTES;
        let out_len = (m_width - 1) * out_stride + row_q8;

        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            in_len,
            &mut self.scratch.buf_a,
        )?;
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[1],
            in_len,
            &mut self.scratch.buf_b,
        )?;
        self.scratch.buf_bytes.resize(out_len, 0);
        {
            let existing = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[2],
                out_len,
            )?;
            self.scratch.buf_bytes[..out_len].copy_from_slice(existing);
        }
        fused_swiglu_q8_1_reference_f32(
            &self.scratch.buf_a[..in_len],
            &self.scratch.buf_b[..in_len],
            &mut self.scratch.buf_bytes[..out_len],
            cols,
            m_width,
            in_stride,
            out_stride,
        )?;
        let dst = Self::resolve_write_slice_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            out_len,
        )?;
        dst.copy_from_slice(&self.scratch.buf_bytes[..out_len]);
        Ok(())
    }

    pub(super) fn execute_sim_gpu_sample_token_f32(
        &mut self,
        args: &[KernelArg],
    ) -> Result<(), CortexError> {
        let vocab = match args[4] {
            KernelArg::U32(v) => v as usize,
            _ => return Err(CortexError::InvalidKernelLaunchConfig),
        };
        let params = GpuSamplerParams {
            temperature: match args[5] {
                KernelArg::F32(v) => v,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            },
            top_p: match args[6] {
                KernelArg::F32(v) => v,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            },
            min_p: match args[7] {
                KernelArg::F32(v) => v,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            },
            presence_penalty: match args[8] {
                KernelArg::F32(v) => v,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            },
            frequency_penalty: match args[9] {
                KernelArg::F32(v) => v,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            },
            repetition_penalty: match args[10] {
                KernelArg::F32(v) => v,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            },
            seed: match args[11] {
                KernelArg::U64(v) => v,
                _ => return Err(CortexError::InvalidKernelLaunchConfig),
            },
            auto_record_sampled: false,
        };
        Self::read_f32_arg_into_parts(
            &self.config,
            &self.pinned_htod,
            &self.pinned_dtoh,
            &self.device_buffers,
            args[0],
            vocab,
            &mut self.scratch.buf_a,
        )?;
        self.scratch.buf_u32.resize(vocab, 0);
        {
            let raw_counts = Self::resolve_read_slice_parts(
                &self.config,
                &self.pinned_htod,
                &self.pinned_dtoh,
                &self.device_buffers,
                args[1],
                vocab * 4,
            )?;
            for (chunk, dst) in raw_counts
                .chunks_exact(4)
                .zip(self.scratch.buf_u32[..vocab].iter_mut())
            {
                *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        self.scratch.buf_out.resize(vocab, 0.0);
        let tok = gpu_sample_token_reference_f32(
            &self.scratch.buf_a[..vocab],
            &self.scratch.buf_u32[..vocab],
            &mut self.scratch.buf_out[..vocab],
            &params,
        )?;
        Self::write_f32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[2],
            &self.scratch.buf_out[..vocab],
        )?;
        Self::write_u32_arg_parts(
            &self.config,
            &mut self.pinned_dtoh,
            &mut self.device_buffers,
            args[3],
            &[tok],
        )
    }
}
