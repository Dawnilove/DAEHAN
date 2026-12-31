// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Zero-roundtrip GPU-resident `1L MTP` speculative drafting (`copy_hc_streams_rows_to_mtp`,
//! `begin_mtp_draft_batch_on_device`, `populate_mtp_layer0_kv_only_batch_on_device`,
//! `run_mtp_final_hc4_collapse_and_shortlist_argmax`), `[G-OPT-5]` leading `SharedExpert` stream
//! overlap + pre-quantized `(post_norm_i8, post_norm_scale)` (`2 KiB + 4 B`) on-demand download,
//! and CRC32C-sealed [`PrefixStateSnapshot`] snapshot / restore / truncate (`0` `unsafe`).

use saebyeok_contract::{crc32c, HotTensorDtypeV3, KvQuantMode};
use saebyeok_core::forward_oracle::compute_mrope_cos_sin_f32;

use crate::composable_kernels::{
    reduce_shortlist_argmax_partials, BUILTIN_DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_MODULE_ID,
    BUILTIN_HC4_GROUPED_RMSNORM_F32_MODULE_ID,
};
use crate::port::{
    CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec, MAX_BATCH_M,
    MAX_ROUTER_TOP_K, ROUTER_TOPK_RECORD_BYTES,
};

use super::fused_epilogue::launch_fused_swiglu_q8_1_f32;
use super::ptx_src::{BUILTIN_LOGITS_ARGMAX_STATS_F32_MODULE_ID, BUILTIN_MOE_ROUTER_TOPK_F32_MODULE_ID};
use super::q4_superblock_dp4a::{
    launch_q4_gemv_q24_40_f32, launch_q4_shortlist_gemm_q24_40_f32, launch_quantize_q8_1_f32,
    Q8_1_BLOCK_BYTES,
};
use super::rht_kv::{launch_rht_kv_write_planar_i8_f32, RHT_RUNTIME_FALLBACK_SLOTS};
use super::runtime::{
    align_up_64, hot_err, read_f32_slice_le, write_f32_slice_le, ExpertTensors,
    HotGpuModelRuntime, LayerAttentionTensors,
};
use super::{PrefixStateSnapshot, MAX_FUSED_EXPERT_PAIRS};

impl HotGpuModelRuntime {
    /// Copy trunk `hc_streams[src_m]` (`4 * H` floats = `32 KiB`) directly on device into `mtp`'s
    /// `scratch.hc_streams[0]` for Scheme-A `1L MTP` drafting (`0` CPU round-trip).
    pub fn copy_hc_streams_row_to_mtp(
        &self,
        mtp: &mut Self,
        cortex: &mut dyn HotCortexPort,
        src_m: usize,
    ) -> Result<(), CortexError> {
        self.copy_hc_streams_rows_to_mtp(mtp, cortex, &[src_m])
    }

    /// Copy `1..=MAX_BATCH_M` trunk `hc_streams[src_ms[dst_m]]` rows directly on device into
    /// `mtp.scratch.hc_streams[0..src_ms.len()]` (`0` CPU round-trip; coalesced into a single copy
    /// kernel whenever `src_ms` is contiguous).
    pub fn copy_hc_streams_rows_to_mtp(
        &self,
        mtp: &mut Self,
        cortex: &mut dyn HotCortexPort,
        src_ms: &[usize],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        mtp.ensure_live()?;
        if !self.is_hc4
            || !mtp.is_hc4
            || self.hc_count != mtp.hc_count
            || self.header.hidden_dim != mtp.header.hidden_dim
            || src_ms.is_empty()
            || src_ms.len() > MAX_BATCH_M
            || src_ms.iter().any(|&s| s >= MAX_BATCH_M)
        {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let hc_flat = self.hc_count * (self.header.hidden_dim as usize);
        let row_bytes = hc_flat * 4;
        let target_layer = self.clamped_target_layer(cortex, 0);
        let is_contiguous = src_ms.windows(2).all(|w| w[1] == w[0] + 1);
        if is_contiguous {
            return self.launch_copy_f32(
                cortex,
                mtp.scratch_buf,
                mtp.scratch.hc_streams,
                self.scratch_buf,
                self.scratch.hc_streams + src_ms[0] * row_bytes,
                (src_ms.len() * hc_flat) as u32,
                target_layer,
            );
        }
        for (dst_m, &src_m) in src_ms.iter().enumerate() {
            self.launch_copy_f32(
                cortex,
                mtp.scratch_buf,
                mtp.scratch.hc_streams + dst_m * row_bytes,
                self.scratch_buf,
                self.scratch.hc_streams + src_m * row_bytes,
                hc_flat as u32,
                target_layer,
            )?;
        }
        Ok(())
    }

    /// Execute batched (`m_width in 1..=MAX_BATCH_M`) `1L MTP` `residual_linear_shared` pre-FC
    /// norms + shared-branch `fc_hidden` + broadcast `fc_embedding` directly on GPU, placing the
    /// combined 4-stream states into `self.scratch.hc_streams[0..m_width]`.
    pub fn begin_mtp_draft_batch_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        embed_batch: &[&[f32]],
        pos_thw_batch: &[[u32; 3]],
        m_width: usize,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let mtp_c = self
            .mtp_combine
            .ok_or_else(|| hot_err("missing MTP combine tensors"))?;
        if m_width == 0 || m_width > MAX_BATCH_M {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if embed_batch.len() < m_width || pos_thw_batch.len() < m_width {
            return Err(CortexError::OutputBufferTooSmall {
                got: embed_batch.len().min(pos_thw_batch.len()),
                min: m_width,
            });
        }
        let h_dim = self.header.hidden_dim as usize;
        let h_bytes = h_dim * 4;
        let hc_count = self.hc_count;
        let hc_flat = hc_count * h_dim;
        for (m, emb) in embed_batch.iter().take(m_width).enumerate() {
            if emb.len() < h_dim {
                return Err(CortexError::OutputBufferTooSmall {
                    got: emb.len(),
                    min: h_dim,
                });
            }
            write_f32_slice_le(
                &emb[..h_dim],
                &mut self.host_byte_scratch[m * h_bytes..(m + 1) * h_bytes],
            );
        }
        cortex.upload_device_buffer(
            self.scratch_buf,
            self.scratch.hidden,
            &self.host_byte_scratch[..m_width * h_bytes],
        )?;

        let rotary_dim = self.header.rotary_dim as usize;
        let half = rotary_dim / 2;
        if half > 0 {
            let half_bytes = half * 4;
            let stride = self.scratch.rope_pair_stride;
            let total_bytes = m_width * stride;
            self.host_byte_scratch[..total_bytes].fill(0);
            for (m, &pos_thw) in pos_thw_batch.iter().take(m_width).enumerate() {
                compute_mrope_cos_sin_f32(
                    rotary_dim,
                    pos_thw,
                    self.rope_theta,
                    &mut self.host_rope_cos[..half],
                    &mut self.host_rope_sin[..half],
                );
                let base = m * stride;
                write_f32_slice_le(
                    &self.host_rope_cos[..half],
                    &mut self.host_byte_scratch[base..base + half_bytes],
                );
                write_f32_slice_le(
                    &self.host_rope_sin[..half],
                    &mut self.host_byte_scratch[base + half_bytes..base + half_bytes * 2],
                );
            }
            self.upload_bytes_chunked_async(
                cortex,
                self.scratch_buf,
                self.scratch.rope_cos,
                total_bytes,
            )?;
        }

        let target_layer = self.clamped_target_layer(cortex, 0);
        let rms_eps = self.header.rms_eps_f32();
        let zc = u32::from(self.zero_centered_rms_norm);
        let gnorm_m = KernelLaunchSpec::single_layer_1d(
            BUILTIN_HC4_GROUPED_RMSNORM_F32_MODULE_ID,
            m_width as u32,
            256,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &gnorm_m,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hidden,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.weights_buf,
                    byte_offset: mtp_c.pre_norm_embed.data_offset,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.norm,
                },
                KernelArg::U32(m_width as u32),
                KernelArg::U32(1),
                KernelArg::U32(h_dim as u32),
                KernelArg::F32(rms_eps),
                KernelArg::U32(zc),
            ],
        )?;
        if mtp_c.fc_embed.dtype == HotTensorDtypeV3::I8RowScale {
            self.launch_batch_quantize_row_i8(
                cortex,
                self.scratch.norm,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                h_dim as u32,
                m_width as u32,
                h_dim as u32,
                self.scratch.quant_i8_stride as u32,
                target_layer,
            )?;
        }
        self.launch_linear_batch_m4(
            cortex,
            mtp_c.fc_embed,
            self.scratch.norm,
            h_dim,
            self.scratch.quant_i8,
            self.scratch.quant_i8_stride,
            self.scratch.quant_scale,
            self.scratch_buf,
            self.scratch.attn_out,
            h_dim,
            m_width,
            target_layer,
        )?;

        cortex.launch_kernel_with_args(
            &gnorm_m,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_streams,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.weights_buf,
                    byte_offset: mtp_c.pre_norm_hidden.data_offset,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.hc_norm,
                },
                KernelArg::U32(m_width as u32),
                KernelArg::U32(1),
                KernelArg::U32(hc_flat as u32),
                KernelArg::F32(rms_eps),
                KernelArg::U32(zc),
            ],
        )?;
        let hc_row_bytes = hc_flat * 4;
        for m in 0..m_width {
            let src_off = self.scratch.hc_norm + m * hc_row_bytes;
            let dst_off = self.scratch.hc_streams + m * hc_row_bytes;
            if mtp_c.fc_hidden.dtype == HotTensorDtypeV3::I8RowScale {
                self.launch_batch_quantize_row_i8(
                    cortex,
                    src_off,
                    self.scratch.quant_i8,
                    self.scratch.quant_scale,
                    h_dim as u32,
                    hc_count as u32,
                    h_dim as u32,
                    self.scratch.quant_i8_stride as u32,
                    target_layer,
                )?;
            }
            self.launch_linear_batch_m4(
                cortex,
                mtp_c.fc_hidden,
                src_off,
                h_dim,
                self.scratch.quant_i8,
                self.scratch.quant_i8_stride,
                self.scratch.quant_scale,
                self.scratch_buf,
                dst_off,
                h_dim,
                hc_count,
                target_layer,
            )?;
        }
        self.launch_zero_f32(
            cortex,
            self.scratch.hc_alpha,
            (m_width * hc_count) as u32,
            target_layer,
        )?;
        self.post_norm_i8_ready = false;
        self.post_norm_q8_1_ready = false;
        self.shared_expert_prelaunched_layer = None;
        self.launch_hc4_post_inject_batch(cortex, self.scratch.attn_out, m_width, target_layer)
    }

    /// Zero-DtoH-sync GPU-only `1L MTP` Layer-0 KV population for `m_width in 1..=MAX_BATCH_M`
    /// tokens once MTP's elastic VQ/Q4 cache is already warm (`!vq_cache_has_empty_slot()`) and
    /// Layer 0 is causal `GQA` (`!header.is_deltanet_layer(0)`).
    ///
    /// Computes ONLY Layer-0 pre-attention norm (`HC4` pre-mix / `RMSNorm`) + `K_proj` + `V_proj`
    /// + `K_norm` + `RoPE(K)` (+ planar `RHT_INT8` KV cache write when active), skipping `Q_proj`,
    /// `Q_gate_proj`, causal attention scan, `O_proj`, `hc4_post_inject`, `mlp_hc`, `post_norm`,
    /// `router_gate`, `moe_router_topk`, and `cuMemcpyDtoH` (`0` host synchronization!).
    pub fn populate_mtp_layer0_kv_only_batch_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        base_pos: usize,
        m_width: usize,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if self.layers.is_empty()
            || self.header.is_deltanet_layer(0)
            || m_width == 0
            || m_width > MAX_BATCH_M
            || base_pos.saturating_add(m_width) > self.max_seq_len
        {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let LayerAttentionTensors::Gqa {
            k_proj,
            v_proj,
            k_norm,
            k_cache_offset,
            v_cache_offset,
            k_scales_offset,
            v_scales_offset,
            gqa_layer_idx,
            ..
        } = self.layers[0].attn
        else {
            return Err(CortexError::InvalidKernelLaunchConfig);
        };

        let h_dim = self.header.hidden_dim as usize;
        let num_kv_heads = self.header.num_kv_heads as usize;
        let head_dim = self.header.head_dim as usize;
        let rotary_dim = self.header.rotary_dim as usize;
        let gqa_kv_dim = self.header.gqa_kv_dim();
        let target_layer = self.clamped_target_layer(cortex, 0);
        let rms_eps = self.header.rms_eps_f32();
        self.post_norm_i8_ready = false;
        self.post_norm_q8_1_ready = false;
        self.shared_expert_prelaunched_layer = None;

        if let Some(hc) = self.layers[0].attn_hc {
            self.enqueue_hc4_pre_mix_batch(cortex, hc, m_width, self.scratch.norm, target_layer)?;
        } else {
            let an = self.layers[0]
                .attn_norm
                .ok_or_else(|| hot_err("missing LayerAttnNorm"))?;
            self.launch_rmsnorm_multihead(
                cortex,
                self.scratch_buf,
                self.scratch.hidden,
                an.data_offset,
                self.scratch_buf,
                self.scratch.norm,
                m_width as u32,
                h_dim as u32,
                rms_eps,
                target_layer,
            )?;
        }

        let any_i8 = k_proj.dtype == HotTensorDtypeV3::I8RowScale
            || v_proj.dtype == HotTensorDtypeV3::I8RowScale;
        let any_q4 = k_proj.q4_quant_kind().is_some() || v_proj.q4_quant_kind().is_some();
        if any_i8 {
            self.launch_batch_quantize_row_i8(
                cortex,
                self.scratch.norm,
                self.scratch.quant_i8,
                self.scratch.quant_scale,
                h_dim as u32,
                m_width as u32,
                h_dim as u32,
                self.scratch.quant_i8_stride as u32,
                target_layer,
            )?;
        }
        let norm_q8_1 = if any_q4 {
            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.norm,
                self.scratch_buf,
                self.scratch.q8_1_quant,
                h_dim,
                m_width,
                h_dim,
                self.scratch.q8_1_quant_stride,
                target_layer,
            )?;
            Some((self.scratch.q8_1_quant, self.scratch.q8_1_quant_stride))
        } else {
            None
        };

        match self.kv_quant_mode {
            KvQuantMode::F32 => {
                let kv_base_bytes = base_pos
                    .checked_mul(gqa_kv_dim)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                let k_base_off = k_cache_offset
                    .checked_add(kv_base_bytes)
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                let v_base_off = v_cache_offset
                    .checked_add(kv_base_bytes)
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;

                self.launch_linear_batch_m4_with_q8_1(
                    cortex,
                    k_proj,
                    self.scratch.norm,
                    h_dim,
                    self.scratch.quant_i8,
                    self.scratch.quant_i8_stride,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.kv_cache_buf,
                    k_base_off,
                    gqa_kv_dim,
                    m_width,
                    target_layer,
                )?;
                self.launch_linear_batch_m4_with_q8_1(
                    cortex,
                    v_proj,
                    self.scratch.norm,
                    h_dim,
                    self.scratch.quant_i8,
                    self.scratch.quant_i8_stride,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.kv_cache_buf,
                    v_base_off,
                    gqa_kv_dim,
                    m_width,
                    target_layer,
                )?;
                self.launch_rmsnorm_multihead(
                    cortex,
                    self.kv_cache_buf,
                    k_base_off,
                    k_norm.data_offset,
                    self.kv_cache_buf,
                    k_base_off,
                    (m_width * num_kv_heads) as u32,
                    head_dim as u32,
                    rms_eps,
                    target_layer,
                )?;

                for m in 0..m_width {
                    let k_slot_off = k_base_off + m * gqa_kv_dim * 4;
                    let cos_off = self.scratch.rope_cos + m * self.scratch.rope_pair_stride;
                    let sin_off = self.scratch.rope_sin + m * self.scratch.rope_pair_stride;
                    self.launch_rope_inplace_at(
                        cortex,
                        self.kv_cache_buf,
                        k_slot_off,
                        cos_off,
                        sin_off,
                        num_kv_heads as u32,
                        head_dim as u32,
                        rotary_dim as u32,
                        target_layer,
                    )?;
                }
            }
            KvQuantMode::RhtInt8 => {
                self.launch_linear_batch_m4_with_q8_1(
                    cortex,
                    k_proj,
                    self.scratch.norm,
                    h_dim,
                    self.scratch.quant_i8,
                    self.scratch.quant_i8_stride,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.kv_tmp_k,
                    gqa_kv_dim,
                    m_width,
                    target_layer,
                )?;
                self.launch_linear_batch_m4_with_q8_1(
                    cortex,
                    v_proj,
                    self.scratch.norm,
                    h_dim,
                    self.scratch.quant_i8,
                    self.scratch.quant_i8_stride,
                    self.scratch.quant_scale,
                    norm_q8_1,
                    self.scratch_buf,
                    self.scratch.kv_tmp_v,
                    gqa_kv_dim,
                    m_width,
                    target_layer,
                )?;
                self.launch_rmsnorm_multihead(
                    cortex,
                    self.scratch_buf,
                    self.scratch.kv_tmp_k,
                    k_norm.data_offset,
                    self.scratch_buf,
                    self.scratch.kv_tmp_k,
                    (m_width * num_kv_heads) as u32,
                    head_dim as u32,
                    rms_eps,
                    target_layer,
                )?;

                let k_fb_off = self.scratch.rht_k_fallback
                    + gqa_layer_idx * self.scratch.rht_fallback_layer_stride;
                let v_fb_off = self.scratch.rht_v_fallback
                    + gqa_layer_idx * self.scratch.rht_fallback_layer_stride;

                for m in 0..m_width {
                    let k_tmp_off = self.scratch.kv_tmp_k + m * gqa_kv_dim * 4;
                    let v_tmp_off = self.scratch.kv_tmp_v + m * gqa_kv_dim * 4;
                    let cos_off = self.scratch.rope_cos + m * self.scratch.rope_pair_stride;
                    let sin_off = self.scratch.rope_sin + m * self.scratch.rope_pair_stride;
                    self.launch_rope_inplace_at(
                        cortex,
                        self.scratch_buf,
                        k_tmp_off,
                        cos_off,
                        sin_off,
                        num_kv_heads as u32,
                        head_dim as u32,
                        rotary_dim as u32,
                        target_layer,
                    )?;
                    launch_rht_kv_write_planar_i8_f32(
                        cortex,
                        self.scratch_buf,
                        k_tmp_off,
                        self.kv_cache_buf,
                        k_cache_offset,
                        self.kv_cache_buf,
                        k_scales_offset,
                        self.scratch_buf,
                        k_fb_off,
                        base_pos + m,
                        num_kv_heads,
                        head_dim,
                        RHT_RUNTIME_FALLBACK_SLOTS,
                        target_layer,
                    )?;
                    launch_rht_kv_write_planar_i8_f32(
                        cortex,
                        self.scratch_buf,
                        v_tmp_off,
                        self.kv_cache_buf,
                        v_cache_offset,
                        self.kv_cache_buf,
                        v_scales_offset,
                        self.scratch_buf,
                        v_fb_off,
                        base_pos + m,
                        num_kv_heads,
                        head_dim,
                        RHT_RUNTIME_FALLBACK_SLOTS,
                        target_layer,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Execute `1L MTP` `residual_linear_shared` pre-FC norms + shared-branch `fc_hidden` +
    /// broadcast `fc_embedding` directly on GPU (`qwen4_reference_math.md` §4.2), placing the
    /// combined 4-stream state into `self.scratch.hc_streams[0]`.
    pub fn begin_mtp_draft_step_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        embed_in: &[f32],
        pos_thw: [u32; 3],
    ) -> Result<(), CortexError> {
        self.begin_mtp_draft_batch_on_device(cortex, &[embed_in], &[pos_thw], 1)
    }

    /// Collapse `self.scratch.hc_streams[0]` via `self.hc_final` and evaluate `trunk`'s resident
    /// `I8RowScale` or `Q4` `lm_head` ONLY on the `16K` hot-vocab shortlist (`~0.12 ms` on RTX 4070
    /// SUPER!), returning the top-1 draft token ID (`0` duplicated `lm_head` matrix).
    pub fn run_mtp_final_hc4_collapse_and_shortlist_argmax(
        &mut self,
        trunk: &mut Self,
        cortex: &mut dyn HotCortexPort,
    ) -> Result<u32, CortexError> {
        self.ensure_live()?;
        trunk.ensure_live()?;
        let hc_final = self
            .hc_final
            .ok_or_else(|| hot_err("missing MTP hc_final"))?;
        let trunk_lm_head = trunk
            .lm_head
            .ok_or_else(|| hot_err("missing trunk LmHead"))?;
        let h_dim = self.header.hidden_dim as usize;
        let vocab_size = trunk.header.vocab_size as usize;
        let target_layer = self.clamped_target_layer(cortex, 0);

        self.enqueue_hc4_pre_mix_batch(cortex, hc_final, 1, self.scratch.norm, target_layer)?;

        if let Some(quant) = trunk_lm_head.q4_quant_kind() {
            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.norm,
                self.scratch_buf,
                self.scratch.q8_1_quant,
                h_dim,
                1,
                h_dim,
                self.scratch.q8_1_quant_stride,
                target_layer,
            )?;
            let use_shortlist = trunk.shortlist_len > 0 && trunk.shortlist_len < vocab_size;
            let (eval_len, logits_off, mask_off) = if use_shortlist {
                launch_q4_shortlist_gemm_q24_40_f32(
                    cortex,
                    quant,
                    trunk.weights_buf,
                    trunk_lm_head.data_offset,
                    self.scratch_buf,
                    self.scratch.q8_1_quant,
                    trunk.scratch_buf,
                    trunk.scratch.shortlist_ids,
                    trunk.scratch_buf,
                    trunk.scratch.shortlist_logits,
                    vocab_size,
                    trunk.shortlist_len,
                    h_dim,
                    1,
                    self.scratch.q8_1_quant_stride,
                    trunk.shortlist_len,
                    target_layer,
                )?;
                (
                    trunk.shortlist_len,
                    trunk.scratch.shortlist_logits,
                    trunk.scratch.shortlist_valid_mask,
                )
            } else {
                launch_q4_gemv_q24_40_f32(
                    cortex,
                    quant,
                    trunk.weights_buf,
                    trunk_lm_head.data_offset,
                    self.scratch_buf,
                    self.scratch.q8_1_quant,
                    trunk.scratch_buf,
                    trunk.scratch.logits,
                    vocab_size,
                    h_dim,
                    1,
                    self.scratch.q8_1_quant_stride,
                    vocab_size,
                    target_layer,
                )?;
                (
                    vocab_size,
                    trunk.scratch.logits,
                    trunk.scratch.valid_vocab_mask,
                )
            };
            let arg_spec = KernelLaunchSpec::single_layer_1d(
                BUILTIN_LOGITS_ARGMAX_STATS_F32_MODULE_ID,
                1,
                256,
                target_layer,
            );
            cortex.launch_kernel_with_args(
                &arg_spec,
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: trunk.scratch_buf,
                        byte_offset: logits_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: trunk.scratch_buf,
                        byte_offset: mask_off,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: trunk.scratch_buf,
                        byte_offset: trunk.scratch.argmax_stats,
                    },
                    KernelArg::U32(eval_len as u32),
                ],
            )?;
            let mut stats_bytes = [0u8; 16];
            cortex.download_device_buffer(
                trunk.scratch_buf,
                trunk.scratch.argmax_stats,
                &mut stats_bytes,
            )?;
            let best_idx = u32::from_le_bytes([
                stats_bytes[0],
                stats_bytes[1],
                stats_bytes[2],
                stats_bytes[3],
            ]);
            let best_id = if use_shortlist {
                if (best_idx as usize) >= trunk.shortlist_len {
                    return Err(hot_err("W4 MTP shortlist argmax produced out-of-range slot"));
                }
                trunk.host_shortlist_ids[best_idx as usize]
            } else {
                best_idx
            };
            if (best_id as usize) >= vocab_size {
                return Err(hot_err("W4 MTP argmax produced out-of-range vocabulary ID"));
            }
            return Ok(best_id);
        }

        if trunk_lm_head.dtype != HotTensorDtypeV3::I8RowScale || trunk.shortlist_len == 0 {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        self.launch_batch_quantize_row_i8(
            cortex,
            self.scratch.norm,
            self.scratch.quant_i8,
            self.scratch.quant_scale,
            h_dim as u32,
            1,
            h_dim as u32,
            self.scratch.quant_i8_stride as u32,
            target_layer,
        )?;

        let grid_blocks = 32u32;
        let sl_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_DP4A_LM_HEAD_SHORTLIST_ARGMAX_F32_MODULE_ID,
            grid_blocks,
            256,
            target_layer,
        );
        let sl_args = [
            KernelArg::DeviceBuffer {
                buffer_id: trunk.weights_buf,
                byte_offset: trunk_lm_head.data_offset,
            },
            KernelArg::DeviceBuffer {
                buffer_id: trunk.weights_buf,
                byte_offset: trunk_lm_head.scale_offset,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.quant_i8,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.quant_scale,
            },
            KernelArg::DeviceBuffer {
                buffer_id: trunk.scratch_buf,
                byte_offset: trunk.scratch.shortlist_ids,
            },
            KernelArg::DeviceBuffer {
                buffer_id: trunk.scratch_buf,
                byte_offset: trunk.scratch.shortlist_logits,
            },
            KernelArg::DeviceBuffer {
                buffer_id: trunk.scratch_buf,
                byte_offset: trunk.scratch.shortlist_partials,
            },
            KernelArg::U32(vocab_size as u32),
            KernelArg::U32(trunk.shortlist_len as u32),
            KernelArg::U32(h_dim as u32),
        ];
        cortex.launch_kernel_with_args(&sl_spec, &sl_args)?;
        let partial_bytes = (grid_blocks as usize) * 16;
        let mut raw = [0u8; 64 * 16];
        cortex.download_device_buffer(
            trunk.scratch_buf,
            trunk.scratch.shortlist_partials,
            &mut raw[..partial_bytes],
        )?;
        let mut words = [0u32; 64 * 4];
        for i in 0..(grid_blocks as usize * 4) {
            words[i] = u32::from_le_bytes([
                raw[i * 4],
                raw[i * 4 + 1],
                raw[i * 4 + 2],
                raw[i * 4 + 3],
            ]);
        }
        let res = reduce_shortlist_argmax_partials(&words[..grid_blocks as usize * 4]);
        if res.valid_count == 0
            || res.best_vocab_id == u32::MAX
            || (res.best_vocab_id as usize) >= vocab_size
            || !res.best_logit.is_finite()
        {
            return Err(hot_err(
                "shortlist argmax produced no valid vocabulary candidate",
            ));
        }
        Ok(res.best_vocab_id)
    }

    /// **`[G-OPT-5]`** Enqueue the layer's `SharedExpert` across `m_width in 1..=4` tokens directly
    /// onto the GPU stream (`0` host sync, `0 B` heap alloc, `0-ULP` identical to fused MoE).
    ///
    /// - Ungated `I8RowScale` `SharedExpert` accumulates into associative `Q24.40` `q24_40_accum`
    ///   (`0 LSB` order-invariant with routed 2D experts).
    /// - Sigmoid-scalar-gated / `Q4` / `F32` `SharedExpert` accumulates directly onto
    ///   `scratch.hidden` (identical to `run_shared_fallback`).
    pub fn enqueue_layer_shared_expert_batch_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        m_width: usize,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        if m_width == 0 || m_width > MAX_BATCH_M {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if self.shared_expert_prelaunched_layer == Some(layer_idx) {
            return Ok(());
        }
        let Some(shared) = self.layers[layer_idx].shared_expert else {
            self.shared_expert_prelaunched_layer = Some(layer_idx);
            return Ok(());
        };
        let sg = self.layers[layer_idx].shared_expert_scalar_gate;
        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        let target_layer = self.clamped_target_layer(cortex, layer_idx);

        let shared_needs_i8 = sg.is_some_and(|t| t.dtype == HotTensorDtypeV3::I8RowScale)
            || shared.gate.dtype == HotTensorDtypeV3::I8RowScale
            || shared.up.dtype == HotTensorDtypeV3::I8RowScale;
        if shared_needs_i8 && !self.post_norm_i8_ready {
            self.launch_batch_quantize_row_i8(
                cortex,
                self.scratch.post_norm_batch,
                self.scratch.post_norm_i8,
                self.scratch.post_norm_scale,
                h_dim as u32,
                m_width as u32,
                h_dim as u32,
                self.scratch.post_norm_i8_stride as u32,
                target_layer,
            )?;
            self.post_norm_i8_ready = true;
        }

        if sg.is_none()
            && shared.gate.dtype == HotTensorDtypeV3::I8RowScale
            && shared.up.dtype == HotTensorDtypeV3::I8RowScale
            && shared.down.dtype == HotTensorDtypeV3::I8RowScale
        {
            let mut pairs: [(usize, DeviceBufferId, ExpertTensors, f32); MAX_BATCH_M] =
                [(0, self.weights_buf, shared, 1.0f32); MAX_BATCH_M];
            for (m, slot) in pairs.iter_mut().take(m_width).enumerate() {
                *slot = (m, self.weights_buf, shared, 1.0f32);
            }
            self.flush_i8_2d_q24_40_batch(cortex, &pairs[..m_width], m_width, target_layer)?;
            self.shared_expert_prelaunched_layer = Some(layer_idx);
            return Ok(());
        }

        self.enqueue_shared_expert_fallback_batch_inner(
            cortex,
            shared,
            sg,
            m_width,
            h_dim,
            i_dim,
            target_layer,
        )?;
        self.shared_expert_prelaunched_layer = Some(layer_idx);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_shared_expert_fallback_batch_inner(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        shared: ExpertTensors,
        sg: Option<super::runtime::TensorRef>,
        m_width: usize,
        h_dim: usize,
        i_dim: usize,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let shared_needs_pn_q8_1 = sg.is_some_and(|t| t.q4_quant_kind().is_some())
            || shared.gate.q4_quant_kind().is_some()
            || shared.up.q4_quant_kind().is_some();
        if shared_needs_pn_q8_1 && !self.post_norm_q8_1_ready && h_dim >= 256 && h_dim % 256 == 0
        {
            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.post_norm_batch,
                self.scratch_buf,
                self.scratch.q8_1_post_norm,
                h_dim,
                m_width,
                h_dim,
                self.scratch.q8_1_post_norm_stride,
                target_layer,
            )?;
            self.post_norm_q8_1_ready = true;
        }
        let pn_q8_1 = if self.post_norm_q8_1_ready {
            Some((self.scratch.q8_1_post_norm, self.scratch.q8_1_post_norm_stride))
        } else {
            None
        };
        if let Some(sg_tensor) = sg {
            self.launch_linear_batch_m4_with_q8_1(
                cortex,
                sg_tensor,
                self.scratch.post_norm_batch,
                h_dim,
                self.scratch.post_norm_i8,
                self.scratch.post_norm_i8_stride,
                self.scratch.post_norm_scale,
                pn_q8_1,
                self.scratch_buf,
                self.scratch.scalar_gate,
                1,
                m_width,
                target_layer,
            )?;
        }
        if shared.gate.is_quantized_linear()
            && shared.up.is_quantized_linear()
            && shared.down.is_quantized_linear()
            && MAX_FUSED_EXPERT_PAIRS >= 3 * MAX_BATCH_M
        {
            let gate_base = self.scratch.fused_act_f32;
            let up_base = self.scratch.fused_act_f32 + MAX_BATCH_M * i_dim * 4;
            let act_base = self.scratch.fused_act_f32 + (2 * MAX_BATCH_M) * i_dim * 4;
            self.launch_linear_batch_m4_with_q8_1(
                cortex,
                shared.gate,
                self.scratch.post_norm_batch,
                h_dim,
                self.scratch.post_norm_i8,
                self.scratch.post_norm_i8_stride,
                self.scratch.post_norm_scale,
                pn_q8_1,
                self.scratch_buf,
                gate_base,
                i_dim,
                m_width,
                target_layer,
            )?;
            self.launch_linear_batch_m4_with_q8_1(
                cortex,
                shared.up,
                self.scratch.post_norm_batch,
                h_dim,
                self.scratch.post_norm_i8,
                self.scratch.post_norm_i8_stride,
                self.scratch.post_norm_scale,
                pn_q8_1,
                self.scratch_buf,
                up_base,
                i_dim,
                m_width,
                target_layer,
            )?;
            let down_q8_1 = if shared.down.q4_quant_kind().is_some()
                && i_dim >= 256
                && i_dim % 256 == 0
            {
                launch_fused_swiglu_q8_1_f32(
                    cortex,
                    self.scratch_buf,
                    gate_base,
                    self.scratch_buf,
                    up_base,
                    self.scratch_buf,
                    self.scratch.q8_1_fused_act,
                    i_dim,
                    m_width,
                    i_dim,
                    self.scratch.q8_1_fused_act_stride,
                    target_layer,
                )?;
                Some((
                    self.scratch.q8_1_fused_act,
                    self.scratch.q8_1_fused_act_stride,
                ))
            } else {
                self.launch_swiglu(
                    cortex,
                    gate_base,
                    up_base,
                    act_base,
                    (m_width * i_dim) as u32,
                    target_layer,
                )?;
                if shared.down.dtype == HotTensorDtypeV3::I8RowScale {
                    self.launch_batch_quantize_row_i8(
                        cortex,
                        act_base,
                        self.scratch.fused_act_i8,
                        self.scratch.fused_act_scale,
                        i_dim as u32,
                        m_width as u32,
                        i_dim as u32,
                        self.scratch.fused_act_i8_stride as u32,
                        target_layer,
                    )?;
                    None
                } else if shared.down.q4_quant_kind().is_some() {
                    launch_quantize_q8_1_f32(
                        cortex,
                        self.scratch_buf,
                        act_base,
                        self.scratch_buf,
                        self.scratch.q8_1_fused_act,
                        i_dim,
                        m_width,
                        i_dim,
                        self.scratch.q8_1_fused_act_stride,
                        target_layer,
                    )?;
                    Some((
                        self.scratch.q8_1_fused_act,
                        self.scratch.q8_1_fused_act_stride,
                    ))
                } else {
                    None
                }
            };
            self.launch_linear_batch_m4_with_q8_1(
                cortex,
                shared.down,
                act_base,
                i_dim,
                self.scratch.fused_act_i8,
                self.scratch.fused_act_i8_stride,
                self.scratch.fused_act_scale,
                down_q8_1,
                self.scratch_buf,
                self.scratch.attn_out,
                h_dim,
                m_width,
                target_layer,
            )?;
            for m in 0..m_width {
                let hidden_off = self.scratch.hidden + m * h_dim * 4;
                let ffn_off = self.scratch.attn_out + m * h_dim * 4;
                if sg.is_some() {
                    self.launch_residual_sigmoid_scale_add(
                        cortex,
                        hidden_off,
                        ffn_off,
                        self.scratch.scalar_gate + m * 4,
                        h_dim as u32,
                        target_layer,
                    )?;
                } else {
                    self.launch_residual_scale_add(
                        cortex,
                        hidden_off,
                        ffn_off,
                        h_dim as u32,
                        1.0,
                        target_layer,
                    )?;
                }
            }
        } else {
            for m in 0..m_width {
                let sg_off = sg.map(|_| self.scratch.scalar_gate + m * 4);
                self.enqueue_single_expert_fallback_to_hidden(
                    cortex,
                    shared,
                    m,
                    1.0,
                    sg_off,
                    h_dim,
                    i_dim,
                    target_layer,
                )?;
            }
        }
        Ok(())
    }

    /// **`[G-OPT-5]`** Execute batched (`m_width in 1..=4`) attention + residual + post-attention
    /// RMSNorm + `i8`/`Q8_1` quantization + MoE router + GPU Router Top-K AND enqueue the layer's
    /// `SharedExpert` onto the GPU stream **BEFORE** the blocking `router_topk_out` DtoH readback!
    ///
    /// Keeps the GPU SMs busy executing `SharedExpert` throughout PCIe DtoH + CPU cold-expert
    /// dispatch while automatically suppressing duplicate `SharedExpert` execution in the
    /// subsequent `enqueue_layer_gpu_experts_2d_q24_40_on_device` call (`0-ULP` bit-exact).
    #[allow(clippy::too_many_arguments)]
    pub fn run_layer_attn_shared_and_router_topk_batch_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        base_pos: usize,
        m_width: usize,
        top_k: usize,
        out_topk_ids: &mut [[u32; 16]; 4],
        out_topk_weights: &mut [[f32; 16]; 4],
        out_dispersions: &mut [f32; 4],
    ) -> Result<(), CortexError> {
        self.enqueue_layer_attn_and_router_topk_no_download(
            cortex, layer_idx, base_pos, m_width, top_k,
        )?;
        self.enqueue_layer_shared_expert_batch_on_device(cortex, layer_idx, m_width)?;
        self.download_router_topk_records(
            cortex,
            m_width,
            out_topk_ids,
            out_topk_weights,
            out_dispersions,
        )
    }

    pub(super) fn enqueue_layer_attn_and_router_topk_no_download(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        base_pos: usize,
        m_width: usize,
        top_k: usize,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        if m_width == 0
            || m_width > MAX_BATCH_M
            || base_pos.saturating_add(m_width) > self.max_seq_len
        {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let experts_per_layer = self.header.experts_per_layer as usize;
        if top_k == 0 || top_k > MAX_ROUTER_TOP_K || top_k > experts_per_layer {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        self.enqueue_layer_attn_post_norm_and_router_batch_inner(
            cortex, layer_idx, base_pos, m_width,
        )?;
        let target_layer = self.clamped_target_layer(cortex, layer_idx);
        let topk_spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_MOE_ROUTER_TOPK_F32_MODULE_ID,
            m_width as u32,
            256,
            target_layer,
        );
        let topk_args = [
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.router_batch,
            },
            KernelArg::DeviceBuffer {
                buffer_id: self.scratch_buf,
                byte_offset: self.scratch.router_topk_out,
            },
            KernelArg::U32(experts_per_layer as u32),
            KernelArg::U32(top_k as u32),
            KernelArg::U32(m_width as u32),
        ];
        cortex.launch_kernel_with_args(&topk_spec, &topk_args)
    }

    pub(super) fn download_router_topk_records(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        m_width: usize,
        out_topk_ids: &mut [[u32; 16]; 4],
        out_topk_weights: &mut [[f32; 16]; 4],
        out_dispersions: &mut [f32; 4],
    ) -> Result<(), CortexError> {
        let total_rec_bytes = m_width * ROUTER_TOPK_RECORD_BYTES;
        cortex.download_device_buffer(
            self.scratch_buf,
            self.scratch.router_topk_out,
            &mut self.host_byte_scratch[..total_rec_bytes],
        )?;
        for m in 0..m_width {
            let base = m * ROUTER_TOPK_RECORD_BYTES;
            for j in 0..16 {
                let id_off = base + j * 4;
                let w_off = base + 64 + j * 4;
                out_topk_ids[m][j] = u32::from_le_bytes([
                    self.host_byte_scratch[id_off],
                    self.host_byte_scratch[id_off + 1],
                    self.host_byte_scratch[id_off + 2],
                    self.host_byte_scratch[id_off + 3],
                ]);
                out_topk_weights[m][j] = f32::from_le_bytes([
                    self.host_byte_scratch[w_off],
                    self.host_byte_scratch[w_off + 1],
                    self.host_byte_scratch[w_off + 2],
                    self.host_byte_scratch[w_off + 3],
                ]);
            }
            let d_off = base + 128;
            out_dispersions[m] = f32::from_le_bytes([
                self.host_byte_scratch[d_off],
                self.host_byte_scratch[d_off + 1],
                self.host_byte_scratch[d_off + 2],
                self.host_byte_scratch[d_off + 3],
            ]);
        }
        Ok(())
    }

    /// **`[G-OPT-5]`** Download GPU-pre-quantized `(post_norm_i8, post_norm_scale)` (`2 KiB + 4 B`
    /// per token at `H = 2048` vs `8 KiB` `f32`, cutting cold-miss PCIe DtoH payload by `75%` and
    /// retiring duplicate CPU row quantization) ONLY for tokens selected by `m_mask` (`0 B` alloc).
    pub fn download_layer_post_norm_i8_batch_on_demand(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        m_width: usize,
        m_mask: u8,
        out_post_norm_i8: &mut [&mut [i8]],
        out_post_norm_scales: &mut [f32; MAX_BATCH_M],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        if m_width == 0 || m_width > MAX_BATCH_M {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let eff_mask = m_mask & ((1u8 << m_width) - 1);
        if eff_mask == 0 {
            return Ok(());
        }
        let h_dim = self.header.hidden_dim as usize;
        let mut first_m = MAX_BATCH_M;
        let mut last_m = 0usize;
        for m in 0..m_width {
            if (eff_mask & (1u8 << m)) == 0 {
                continue;
            }
            if m >= out_post_norm_i8.len() {
                return Err(CortexError::OutputBufferTooSmall {
                    got: out_post_norm_i8.len(),
                    min: m + 1,
                });
            }
            if out_post_norm_i8[m].len() < h_dim {
                return Err(CortexError::OutputBufferTooSmall {
                    got: out_post_norm_i8[m].len(),
                    min: h_dim,
                });
            }
            if first_m == MAX_BATCH_M {
                first_m = m;
            }
            last_m = m;
        }
        if first_m == MAX_BATCH_M {
            return Ok(());
        }

        if !self.post_norm_i8_ready {
            let target_layer = self.clamped_target_layer(cortex, layer_idx);
            self.launch_batch_quantize_row_i8(
                cortex,
                self.scratch.post_norm_batch,
                self.scratch.post_norm_i8,
                self.scratch.post_norm_scale,
                h_dim as u32,
                m_width as u32,
                h_dim as u32,
                self.scratch.post_norm_i8_stride as u32,
                target_layer,
            )?;
            self.post_norm_i8_ready = true;
        }

        let stride = self.scratch.post_norm_i8_stride;
        let span_bytes = (last_m - first_m) * stride + h_dim;
        cortex.download_device_buffer(
            self.scratch_buf,
            self.scratch.post_norm_i8 + first_m * stride,
            &mut self.host_byte_scratch[..span_bytes],
        )?;
        for m in first_m..=last_m {
            if (eff_mask & (1u8 << m)) == 0 {
                continue;
            }
            let rel = (m - first_m) * stride;
            for (dst, &b) in out_post_norm_i8[m][..h_dim]
                .iter_mut()
                .zip(self.host_byte_scratch[rel..rel + h_dim].iter())
            {
                *dst = b as i8;
            }
        }

        let mut scale_raw = [0u8; MAX_BATCH_M * 4];
        let scale_span_bytes = (last_m - first_m + 1) * 4;
        cortex.download_device_buffer(
            self.scratch_buf,
            self.scratch.post_norm_scale + first_m * 4,
            &mut scale_raw[..scale_span_bytes],
        )?;
        for m in first_m..=last_m {
            if (eff_mask & (1u8 << m)) == 0 {
                continue;
            }
            let rel = (m - first_m) * 4;
            out_post_norm_scales[m] = f32::from_le_bytes([
                scale_raw[rel],
                scale_raw[rel + 1],
                scale_raw[rel + 2],
                scale_raw[rel + 3],
            ]);
        }
        Ok(())
    }

    /// **`[G-OPT-5]`** Download GPU-pre-quantized `Q8_1` post-norm superblocks (`(H / 256) * 36 B`
    /// = `2,304 B/token` at `H = 2048` vs `8 KiB` `f32`) ONLY for tokens selected by `m_mask`
    /// (`0 B` heap allocation).
    pub fn download_layer_post_norm_q8_1_batch_on_demand(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        m_width: usize,
        m_mask: u8,
        out_post_norm_q8_1: &mut [&mut [u8]],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        let h_dim = self.header.hidden_dim as usize;
        if m_width == 0 || m_width > MAX_BATCH_M || h_dim < 256 || h_dim % 256 != 0 {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let eff_mask = m_mask & ((1u8 << m_width) - 1);
        if eff_mask == 0 {
            return Ok(());
        }
        let row_q8_bytes = (h_dim / 256) * Q8_1_BLOCK_BYTES;
        let mut first_m = MAX_BATCH_M;
        let mut last_m = 0usize;
        for m in 0..m_width {
            if (eff_mask & (1u8 << m)) == 0 {
                continue;
            }
            if m >= out_post_norm_q8_1.len() {
                return Err(CortexError::OutputBufferTooSmall {
                    got: out_post_norm_q8_1.len(),
                    min: m + 1,
                });
            }
            if out_post_norm_q8_1[m].len() < row_q8_bytes {
                return Err(CortexError::OutputBufferTooSmall {
                    got: out_post_norm_q8_1[m].len(),
                    min: row_q8_bytes,
                });
            }
            if first_m == MAX_BATCH_M {
                first_m = m;
            }
            last_m = m;
        }
        if first_m == MAX_BATCH_M {
            return Ok(());
        }
        if !self.post_norm_q8_1_ready {
            let target_layer = self.clamped_target_layer(cortex, layer_idx);
            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.post_norm_batch,
                self.scratch_buf,
                self.scratch.q8_1_post_norm,
                h_dim,
                m_width,
                h_dim,
                self.scratch.q8_1_post_norm_stride,
                target_layer,
            )?;
            self.post_norm_q8_1_ready = true;
        }
        let stride = self.scratch.q8_1_post_norm_stride;
        let span_bytes = (last_m - first_m) * stride + row_q8_bytes;
        cortex.download_device_buffer(
            self.scratch_buf,
            self.scratch.q8_1_post_norm + first_m * stride,
            &mut self.host_byte_scratch[..span_bytes],
        )?;
        for m in first_m..=last_m {
            if (eff_mask & (1u8 << m)) == 0 {
                continue;
            }
            let rel = (m - first_m) * stride;
            out_post_norm_q8_1[m][..row_q8_bytes]
                .copy_from_slice(&self.host_byte_scratch[rel..rel + row_q8_bytes]);
        }
        Ok(())
    }

    /// Deterministic CRC32C fingerprint of `self.header.to_le_bytes()` used by
    /// [`PrefixStateSnapshot`] to prevent cross-model state restoration.
    #[inline]
    #[must_use]
    pub fn model_fingerprint_crc32c(&self) -> u32 {
        crc32c(&self.header.to_le_bytes())
    }

    /// Download trunk `scratch.hc_streams[src_m]` (`hc_count * hidden_dim` floats, e.g. `4 * 2048 = 8192`
    /// floats on `Qwen4` `HC4`) to host `out_f32` after calling `self.ensure_live()?`, enabling lossless
    /// `last_hidden_f32` capture for `copy_hc_streams_row_to_mtp` across multi-turn prefix restores.
    pub fn download_hc_streams_row_f32(
        &self,
        cortex: &mut dyn HotCortexPort,
        src_m: usize,
        out_f32: &mut [f32],
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if !self.is_hc4 || src_m >= MAX_BATCH_M {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let hc_flat = self
            .hc_count
            .checked_mul(self.header.hidden_dim as usize)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if hc_flat == 0 {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if out_f32.len() < hc_flat {
            return Err(CortexError::OutputBufferTooSmall {
                got: out_f32.len(),
                min: hc_flat,
            });
        }
        let byte_len = hc_flat
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let byte_off = src_m
            .checked_mul(byte_len)
            .and_then(|d| self.scratch.hc_streams.checked_add(d))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let mut raw = vec![0u8; byte_len];
        cortex.download_device_buffer(self.scratch_buf, byte_off, &mut raw)?;
        read_f32_slice_le(&raw, &mut out_f32[..hc_flat]);
        Ok(())
    }

    #[inline]
    pub(super) fn prefix_state_byte_sizes(
        &self,
        seq_len: usize,
    ) -> Result<(usize, usize, usize, usize, usize, usize), CortexError> {
        let gqa_kv_dim = self.header.gqa_kv_dim();
        let num_kv_heads = self.header.num_kv_heads as usize;
        let (kv_prefix_bytes, kv_scales_bytes, kv_fallback_bytes) = match self.kv_quant_mode {
            KvQuantMode::F32 => (
                seq_len
                    .checked_mul(gqa_kv_dim)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?,
                0usize,
                0usize,
            ),
            KvQuantMode::RhtInt8 => (
                seq_len
                    .checked_mul(gqa_kv_dim)
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?,
                seq_len
                    .checked_mul(num_kv_heads)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?,
                RHT_RUNTIME_FALLBACK_SLOTS
                    .checked_mul(gqa_kv_dim)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?,
            ),
        };
        let conv_state_bytes = (self.header.conv_kernel_dim as usize)
            .saturating_sub(1)
            .checked_mul(self.header.delta_conv_dim())
            .and_then(|n| n.checked_mul(4))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let delta_head_dim = self.header.delta_head_dim as usize;
        let deltanet_state_bytes = (self.header.delta_num_v_heads as usize)
            .checked_mul(delta_head_dim)
            .and_then(|n| n.checked_mul(delta_head_dim))
            .and_then(|n| n.checked_mul(4))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let ple_state_bytes = if self.ple_layer_idx.is_some() {
            let hc_flat = self
                .hc_count
                .checked_mul(self.header.hidden_dim as usize)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let raw_bytes = 9usize
                .checked_mul(hc_flat)
                .and_then(|n| n.checked_mul(4))
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            align_up_64(raw_bytes)?
        } else {
            0
        };
        Ok((
            kv_prefix_bytes,
            kv_scales_bytes,
            kv_fallback_bytes,
            conv_state_bytes,
            deltanet_state_bytes,
            ple_state_bytes,
        ))
    }

    /// Call `self.ensure_live()?`, reject `token_ids.is_empty() || token_ids.len() > self.max_seq_len`
    /// and any `last_hidden_f32.len()` outside `{0, hidden_dim, self.hc_count * hidden_dim}`
    /// (`Err(CortexError::InvalidKernelLaunchConfig)`), then download `[0..token_ids.len()]` `GQA` KV
    /// slices (both `RhtInt8` planar codes/scales/fallback and `F32` modes), active-slot
    /// `30L DeltaNet` `Conv1D` + recurrent state, and `PLE` conv1d state into a CRC32C-sealed
    /// [`PrefixStateSnapshot`].
    pub fn snapshot_prefix_state(
        &self,
        cortex: &mut dyn HotCortexPort,
        token_ids: &[u32],
        qsa_k_blocks: &[u8],
        last_hidden_f32: &[f32],
    ) -> Result<PrefixStateSnapshot, CortexError> {
        self.ensure_live()?;
        let seq_len = token_ids.len();
        if seq_len == 0 || seq_len > self.max_seq_len {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let h_dim = self.header.hidden_dim as usize;
        let hc_flat = self
            .hc_count
            .checked_mul(h_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let lh_len = last_hidden_f32.len();
        if lh_len != 0 && lh_len != h_dim && lh_len != hc_flat {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        let (
            kv_prefix_bytes,
            kv_scales_bytes,
            kv_fallback_bytes,
            conv_state_bytes,
            deltanet_state_bytes,
            ple_state_bytes,
        ) = self.prefix_state_byte_sizes(seq_len)?;

        let mut gqa_kv_layers = Vec::new();
        let mut gqa_kv_scales = Vec::new();
        let mut gqa_kv_fallback = Vec::new();
        let mut deltanet_layers = Vec::new();

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let layer_u16 =
                u16::try_from(l_idx).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
            match layer.attn {
                LayerAttentionTensors::Gqa {
                    k_cache_offset,
                    v_cache_offset,
                    k_scales_offset,
                    v_scales_offset,
                    gqa_layer_idx,
                    ..
                } => {
                    let mut k_bytes = vec![0u8; kv_prefix_bytes];
                    let mut v_bytes = vec![0u8; kv_prefix_bytes];
                    if kv_prefix_bytes > 0 {
                        cortex.download_device_buffer(
                            self.kv_cache_buf,
                            k_cache_offset,
                            &mut k_bytes,
                        )?;
                        cortex.download_device_buffer(
                            self.kv_cache_buf,
                            v_cache_offset,
                            &mut v_bytes,
                        )?;
                    }
                    gqa_kv_layers.push((layer_u16, k_bytes, v_bytes));
                    if self.kv_quant_mode == KvQuantMode::RhtInt8 {
                        let mut ks_bytes = vec![0u8; kv_scales_bytes];
                        let mut vs_bytes = vec![0u8; kv_scales_bytes];
                        if kv_scales_bytes > 0 {
                            cortex.download_device_buffer(
                                self.kv_cache_buf,
                                k_scales_offset,
                                &mut ks_bytes,
                            )?;
                            cortex.download_device_buffer(
                                self.kv_cache_buf,
                                v_scales_offset,
                                &mut vs_bytes,
                            )?;
                        }
                        gqa_kv_scales.push((layer_u16, ks_bytes, vs_bytes));
                        let mut kf_bytes = vec![0u8; kv_fallback_bytes];
                        let mut vf_bytes = vec![0u8; kv_fallback_bytes];
                        if kv_fallback_bytes > 0 {
                            let k_fb_off = self.scratch.rht_k_fallback
                                + gqa_layer_idx * self.scratch.rht_fallback_layer_stride;
                            let v_fb_off = self.scratch.rht_v_fallback
                                + gqa_layer_idx * self.scratch.rht_fallback_layer_stride;
                            cortex.download_device_buffer(
                                self.scratch_buf,
                                k_fb_off,
                                &mut kf_bytes,
                            )?;
                            cortex.download_device_buffer(
                                self.scratch_buf,
                                v_fb_off,
                                &mut vf_bytes,
                            )?;
                        }
                        gqa_kv_fallback.push((layer_u16, kf_bytes, vf_bytes));
                    }
                }
                LayerAttentionTensors::DeltaNet {
                    conv_state_offset,
                    state_offset,
                    slot_b_conv_state_offset,
                    slot_b_state_offset,
                    ..
                } => {
                    let (dn_buf, dn_conv_off, dn_state_off) = if self.active_deltanet_slot == 0 {
                        (self.state_buf, conv_state_offset, state_offset)
                    } else {
                        (
                            self.deltanet_slot_b_buf,
                            slot_b_conv_state_offset,
                            slot_b_state_offset,
                        )
                    };
                    let mut conv_bytes = vec![0u8; conv_state_bytes];
                    let mut state_bytes = vec![0u8; deltanet_state_bytes];
                    if conv_state_bytes > 0 {
                        cortex.download_device_buffer(dn_buf, dn_conv_off, &mut conv_bytes)?;
                    }
                    if deltanet_state_bytes > 0 {
                        cortex.download_device_buffer(dn_buf, dn_state_off, &mut state_bytes)?;
                    }
                    deltanet_layers.push((layer_u16, conv_bytes, state_bytes));
                }
            }
        }

        let mut ple_conv_state = vec![0u8; ple_state_bytes];
        if ple_state_bytes > 0 {
            let (ple_buf, ple_off) = if self.active_deltanet_slot == 0 {
                (self.state_buf, self.ple_conv_state_a_offset)
            } else {
                (self.deltanet_slot_b_buf, self.ple_conv_state_b_offset)
            };
            cortex.download_device_buffer(ple_buf, ple_off, &mut ple_conv_state)?;
        }

        let lh_bytes_len = lh_len
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let mut last_hidden_bytes = vec![0u8; lh_bytes_len];
        if lh_len > 0 {
            write_f32_slice_le(last_hidden_f32, &mut last_hidden_bytes);
        }

        let mut snap = PrefixStateSnapshot {
            model_fingerprint_crc32c: self.model_fingerprint_crc32c(),
            token_ids: token_ids.to_vec(),
            seq_len,
            kv_quant_mode: self.kv_quant_mode,
            gqa_kv_layers,
            gqa_kv_scales,
            gqa_kv_fallback,
            deltanet_layers,
            ple_conv_state,
            qsa_k_blocks: qsa_k_blocks.to_vec(),
            last_hidden_bytes,
            mtp_seq_pos: 0,
            mtp_companion: None,
            snapshot_crc32c: 0,
        };
        snap.snapshot_crc32c = snap.compute_crc32c();
        Ok(snap)
    }

    /// Call `self.ensure_live()?`, validate `snapshot.verify_crc32c()`, `snapshot.kv_quant_mode`,
    /// `!snapshot.token_ids.is_empty()`, `snapshot.seq_len == snapshot.token_ids.len()`,
    /// `snapshot.seq_len <= self.max_seq_len`, `snapshot.model_fingerprint_crc32c`, and
    /// `snapshot.last_hidden_bytes.len()` before mutating VRAM; then upload all `GQA` KV
    /// (`RhtInt8` planar codes/scales/fallback or `F32`), `DeltaNet` `Conv1D` + recurrent state
    /// into Slot `0` (`self.state_buf`), reset `self.active_deltanet_slot = 0`, restore `PLE`
    /// conv1d state, restore `last_hidden_bytes`, and zero `q24_40_accum` on-device.
    pub fn restore_prefix_state(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        snapshot: &PrefixStateSnapshot,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if !snapshot.verify_crc32c() {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if snapshot.token_ids.is_empty()
            || snapshot.seq_len != snapshot.token_ids.len()
            || snapshot.seq_len > self.max_seq_len
        {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if snapshot.model_fingerprint_crc32c != self.model_fingerprint_crc32c()
            || snapshot.kv_quant_mode != self.kv_quant_mode
        {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        let h_dim = self.header.hidden_dim as usize;
        let hc_flat = self
            .hc_count
            .checked_mul(h_dim)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let h_bytes = h_dim
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let hc_flat_bytes = hc_flat
            .checked_mul(4)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let lh_len = snapshot.last_hidden_bytes.len();
        if lh_len != 0 && lh_len != h_bytes && lh_len != hc_flat_bytes {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        let (
            kv_prefix_bytes,
            kv_scales_bytes,
            kv_fallback_bytes,
            conv_state_bytes,
            deltanet_state_bytes,
            ple_state_bytes,
        ) = self.prefix_state_byte_sizes(snapshot.seq_len)?;

        if snapshot.ple_conv_state.len() != ple_state_bytes {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        let mut gqa_idx = 0usize;
        let mut dn_idx = 0usize;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let expected_layer =
                u16::try_from(l_idx).map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
            match layer.attn {
                LayerAttentionTensors::Gqa { .. } => {
                    let Some((snap_l, k_bytes, v_bytes)) = snapshot.gqa_kv_layers.get(gqa_idx)
                    else {
                        return Err(CortexError::InvalidKernelLaunchConfig);
                    };
                    if *snap_l != expected_layer
                        || k_bytes.len() != kv_prefix_bytes
                        || v_bytes.len() != kv_prefix_bytes
                    {
                        return Err(CortexError::InvalidKernelLaunchConfig);
                    }
                    if self.kv_quant_mode == KvQuantMode::RhtInt8 {
                        let Some((s_l, ks_bytes, vs_bytes)) = snapshot.gqa_kv_scales.get(gqa_idx)
                        else {
                            return Err(CortexError::InvalidKernelLaunchConfig);
                        };
                        let Some((f_l, kf_bytes, vf_bytes)) = snapshot.gqa_kv_fallback.get(gqa_idx)
                        else {
                            return Err(CortexError::InvalidKernelLaunchConfig);
                        };
                        if *s_l != expected_layer
                            || *f_l != expected_layer
                            || ks_bytes.len() != kv_scales_bytes
                            || vs_bytes.len() != kv_scales_bytes
                            || kf_bytes.len() != kv_fallback_bytes
                            || vf_bytes.len() != kv_fallback_bytes
                        {
                            return Err(CortexError::InvalidKernelLaunchConfig);
                        }
                    }
                    gqa_idx += 1;
                }
                LayerAttentionTensors::DeltaNet { .. } => {
                    let Some((snap_l, conv_bytes, state_bytes)) =
                        snapshot.deltanet_layers.get(dn_idx)
                    else {
                        return Err(CortexError::InvalidKernelLaunchConfig);
                    };
                    if *snap_l != expected_layer
                        || conv_bytes.len() != conv_state_bytes
                        || state_bytes.len() != deltanet_state_bytes
                    {
                        return Err(CortexError::InvalidKernelLaunchConfig);
                    }
                    dn_idx += 1;
                }
            }
        }
        let expected_rht_aux = if self.kv_quant_mode == KvQuantMode::RhtInt8 {
            gqa_idx
        } else {
            0
        };
        if gqa_idx != snapshot.gqa_kv_layers.len()
            || dn_idx != snapshot.deltanet_layers.len()
            || snapshot.gqa_kv_scales.len() != expected_rht_aux
            || snapshot.gqa_kv_fallback.len() != expected_rht_aux
        {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        let mut gqa_pos = 0usize;
        let mut dn_pos = 0usize;
        for layer in &self.layers {
            match layer.attn {
                LayerAttentionTensors::Gqa {
                    k_cache_offset,
                    v_cache_offset,
                    k_scales_offset,
                    v_scales_offset,
                    gqa_layer_idx,
                    ..
                } => {
                    let (_, k_bytes, v_bytes) = &snapshot.gqa_kv_layers[gqa_pos];
                    if kv_prefix_bytes > 0 {
                        cortex.upload_device_buffer(self.kv_cache_buf, k_cache_offset, k_bytes)?;
                        cortex.upload_device_buffer(self.kv_cache_buf, v_cache_offset, v_bytes)?;
                    }
                    if self.kv_quant_mode == KvQuantMode::RhtInt8 {
                        let (_, ks_bytes, vs_bytes) = &snapshot.gqa_kv_scales[gqa_pos];
                        if kv_scales_bytes > 0 {
                            cortex.upload_device_buffer(
                                self.kv_cache_buf,
                                k_scales_offset,
                                ks_bytes,
                            )?;
                            cortex.upload_device_buffer(
                                self.kv_cache_buf,
                                v_scales_offset,
                                vs_bytes,
                            )?;
                        }
                        let (_, kf_bytes, vf_bytes) = &snapshot.gqa_kv_fallback[gqa_pos];
                        if kv_fallback_bytes > 0 {
                            let k_fb_off = self.scratch.rht_k_fallback
                                + gqa_layer_idx * self.scratch.rht_fallback_layer_stride;
                            let v_fb_off = self.scratch.rht_v_fallback
                                + gqa_layer_idx * self.scratch.rht_fallback_layer_stride;
                            cortex.upload_device_buffer(self.scratch_buf, k_fb_off, kf_bytes)?;
                            cortex.upload_device_buffer(self.scratch_buf, v_fb_off, vf_bytes)?;
                        }
                    }
                    gqa_pos += 1;
                }
                LayerAttentionTensors::DeltaNet {
                    conv_state_offset,
                    state_offset,
                    ..
                } => {
                    let (_, conv_bytes, state_bytes) = &snapshot.deltanet_layers[dn_pos];
                    if conv_state_bytes > 0 {
                        cortex.upload_device_buffer(
                            self.state_buf,
                            conv_state_offset,
                            conv_bytes,
                        )?;
                    }
                    if deltanet_state_bytes > 0 {
                        cortex.upload_device_buffer(self.state_buf, state_offset, state_bytes)?;
                    }
                    dn_pos += 1;
                }
            }
        }
        if ple_state_bytes > 0 {
            cortex.upload_device_buffer(
                self.state_buf,
                self.ple_conv_state_a_offset,
                &snapshot.ple_conv_state,
            )?;
        }
        self.active_deltanet_slot = 0;
        self.post_norm_i8_ready = false;
        self.post_norm_q8_1_ready = false;
        self.shared_expert_prelaunched_layer = None;

        if self.is_hc4 && lh_len == hc_flat_bytes && lh_len > 0 {
            cortex.upload_device_buffer(
                self.scratch_buf,
                self.scratch.hc_streams,
                &snapshot.last_hidden_bytes,
            )?;
        } else if lh_len == h_bytes && lh_len > 0 {
            cortex.upload_device_buffer(
                self.scratch_buf,
                self.scratch.hidden,
                &snapshot.last_hidden_bytes,
            )?;
        }

        let q24_bytes = h_dim
            .checked_mul(8)
            .and_then(|n| n.checked_mul(MAX_BATCH_M))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        self.zero_device_span_fast(
            cortex,
            self.scratch_buf,
            self.scratch.q24_40_accum,
            q24_bytes,
        )
    }

    /// Call `self.ensure_live()?`, enforce `new_pos <= prev_len && prev_len <= self.max_seq_len`
    /// (`Err(CortexError::InvalidKernelLaunchConfig)` otherwise), and rewind/zero `GQA` KV tail
    /// `[new_pos..prev_len]` in VRAM on pure `GQA`/`QSA` models
    /// (`self.num_deltanet_layers == 0 && self.ple_layer_idx.is_none()`).
    pub fn truncate_to_pos(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        new_pos: usize,
        prev_len: usize,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if new_pos > prev_len || prev_len > self.max_seq_len {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if self.num_deltanet_layers > 0 || self.ple_layer_idx.is_some() {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let tail_tokens = prev_len - new_pos;
        if tail_tokens == 0 {
            return Ok(());
        }
        let gqa_kv_dim = self.header.gqa_kv_dim();
        let num_kv_heads = self.header.num_kv_heads as usize;
        let row_bytes = match self.kv_quant_mode {
            KvQuantMode::F32 => gqa_kv_dim
                .checked_mul(4)
                .ok_or(CortexError::InvalidKernelLaunchConfig)?,
            KvQuantMode::RhtInt8 => gqa_kv_dim,
        };
        let start_bytes = new_pos
            .checked_mul(row_bytes)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let tail_bytes = tail_tokens
            .checked_mul(row_bytes)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let scale_start = new_pos
            .checked_mul(num_kv_heads)
            .and_then(|n| n.checked_mul(4))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        let scale_tail = tail_tokens
            .checked_mul(num_kv_heads)
            .and_then(|n| n.checked_mul(4))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        for layer in &self.layers {
            if let LayerAttentionTensors::Gqa {
                k_cache_offset,
                v_cache_offset,
                k_scales_offset,
                v_scales_offset,
                ..
            } = layer.attn
            {
                let k_start = k_cache_offset
                    .checked_add(start_bytes)
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                let v_start = v_cache_offset
                    .checked_add(start_bytes)
                    .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                self.zero_device_span_fast(cortex, self.kv_cache_buf, k_start, tail_bytes)?;
                self.zero_device_span_fast(cortex, self.kv_cache_buf, v_start, tail_bytes)?;
                if self.kv_quant_mode == KvQuantMode::RhtInt8 {
                    let ks_start = k_scales_offset
                        .checked_add(scale_start)
                        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                    let vs_start = v_scales_offset
                        .checked_add(scale_start)
                        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                    self.zero_device_span_fast(cortex, self.kv_cache_buf, ks_start, scale_tail)?;
                    self.zero_device_span_fast(cortex, self.kv_cache_buf, vs_start, scale_tail)?;
                }
            }
        }
        Ok(())
    }
}
