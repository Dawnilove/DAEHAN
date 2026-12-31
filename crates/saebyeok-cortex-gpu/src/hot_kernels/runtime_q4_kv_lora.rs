// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unified `4-bit` (`IQ4_XS` / `Q4_K`) elastic expert cache, Planar `RHT_INT8` / `F32` / `F16`
//! KV cache management, on-device `ZERO_F32` fast zeroing (`[G-OPT-7]`), GPU `LmHead` LoRA (`B0`),
//! zero-allocation `GpuParallelSampler` integration, and `C2` 2D chunkwise `DeltaNet` launchers
//! for [`HotGpuModelRuntime`] (`0` `unsafe`, `0 B` steady-state heap allocation).

use saebyeok_contract::{
    validate_cold_expert_q4_ffn_slice, ColdExpertQ4FfnHeader, HotWeightsHeader, KvQuantMode,
    WeightQuantKind,
};

use crate::composable_kernels::BUILTIN_ZERO_F32_MODULE_ID;
use crate::port::{
    CortexError, DeviceBufferId, HotCortexPort, KernelArg, KernelLaunchSpec, MAX_BATCH_M,
};

use super::gpu_sampler::{GpuParallelSampler, GpuSamplerParams};
use super::ptx_src::{
    BUILTIN_DELTANET_CHUNK_M4_F32_MODULE_ID, BUILTIN_DELTANET_RMSNORM_GATED_BATCH_F32_MODULE_ID,
    BUILTIN_F32_TO_F16_PACK_MODULE_ID, BUILTIN_GQA_ATTN_STEP_F16_KV_F32_MODULE_ID,
    BUILTIN_LM_HEAD_LORA_A_BATCH_F32_MODULE_ID, BUILTIN_LM_HEAD_LORA_B_ADD_BATCH_F32_MODULE_ID,
    BUILTIN_RMSNORM_ZERO_CENTERED_F32_MODULE_ID,
};
use super::q4_superblock_dp4a::{
    launch_quantize_q8_1_f32, BUILTIN_Q4_2D_DOWN_Q24_40_ADD_MODULE_ID,
    BUILTIN_Q4_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
};
use super::rht_kv::is_supported_rht_head_dim;
use super::runtime::{
    align_up_64, hot_err, write_f32_slice_le, HotGpuModelRuntime, LayerAttentionTensors,
    LayerTensors,
};
use super::vq_cache::GpuVqExpertCache;

/// Maximum `f32` elements (`16M` words = `64 MiB`) cleared per `saebyeok_zero_f32` launch.
const ZERO_KERNEL_MAX_WORDS_PER_LAUNCH: usize = 16 * 1024 * 1024;

/// GPU-resident `B0` fused `lm_head` LoRA buffers (`<= 18 MB` `BF16` or `F32`, `0 B` leak on drop).
#[derive(Debug, Clone, Copy)]
pub(super) struct GpuLmHeadLoraState {
    pub(super) rank: usize,
    pub(super) scale: f32,
    pub(super) b_is_bf16: bool,
    pub(super) a_buf: DeviceBufferId,
    pub(super) b_buf: DeviceBufferId,
    pub(super) u_buf: DeviceBufferId,
}

pub(super) fn layout_gqa_kv_cache_offsets(
    layers: &mut [LayerTensors],
    header: &HotWeightsHeader,
    max_seq_len: usize,
    mode: KvQuantMode,
) -> Result<usize, CortexError> {
    let gqa_kv_dim = header.gqa_kv_dim();
    let num_kv_heads = header.num_kv_heads as usize;
    let mut cursor = 0usize;
    for layer in layers.iter_mut() {
        if let LayerAttentionTensors::Gqa {
            k_cache_offset,
            v_cache_offset,
            k_scales_offset,
            v_scales_offset,
            ..
        } = &mut layer.attn
        {
            match mode {
                KvQuantMode::F32 => {
                    let kv_bytes = max_seq_len
                        .checked_mul(gqa_kv_dim)
                        .and_then(|n| n.checked_mul(4))
                        .ok_or_else(|| hot_err("GQA F32 KV cache size overflow"))?;
                    let kv_span = align_up_64(kv_bytes.max(64))?;
                    *k_cache_offset = cursor;
                    cursor = cursor
                        .checked_add(kv_span)
                        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                    *v_cache_offset = cursor;
                    cursor = cursor
                        .checked_add(kv_span)
                        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                    *k_scales_offset = 0;
                    *v_scales_offset = 0;
                }
                KvQuantMode::RhtInt8 => {
                    let codes_bytes = max_seq_len
                        .checked_mul(gqa_kv_dim)
                        .ok_or_else(|| hot_err("GQA RHT_INT8 KV code plane overflow"))?;
                    let scales_bytes = max_seq_len
                        .checked_mul(num_kv_heads)
                        .and_then(|n| n.checked_mul(4))
                        .ok_or_else(|| hot_err("GQA RHT_INT8 KV scale plane overflow"))?;
                    let codes_span = align_up_64(codes_bytes.max(64))?;
                    let scales_span = align_up_64(scales_bytes.max(64))?;
                    *k_cache_offset = cursor;
                    cursor = cursor
                        .checked_add(codes_span)
                        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                    *k_scales_offset = cursor;
                    cursor = cursor
                        .checked_add(scales_span)
                        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                    *v_cache_offset = cursor;
                    cursor = cursor
                        .checked_add(codes_span)
                        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                    *v_scales_offset = cursor;
                    cursor = cursor
                        .checked_add(scales_span)
                        .ok_or(CortexError::InvalidKernelLaunchConfig)?;
                }
            }
        }
    }
    Ok(cursor)
}

impl HotGpuModelRuntime {
    /// **`[G-OPT-7]`** Fast on-device buffer span zeroing via `saebyeok_zero_f32` (`504 GB/s`
    /// GDDR6X VRAM bandwidth, `< 0.5 ms` vs `~50 ms` for thousands of `64 KiB` synchronous PCIe
    /// `cuMemcpyHtoD` roundtrips), falling back to tiny `1..=3 B` boundary uploads only when
    /// `byte_offset` or `byte_len` is not 4-byte aligned (`0 B` heap allocation).
    pub(super) fn zero_device_span_fast(
        &self,
        cortex: &mut dyn HotCortexPort,
        buf: DeviceBufferId,
        byte_offset: usize,
        byte_len: usize,
    ) -> Result<(), CortexError> {
        if byte_len == 0 {
            return Ok(());
        }
        let mut cur_off = byte_offset;
        let mut rem = byte_len;
        let unaligned_head = cur_off & 3;
        if unaligned_head != 0 {
            let head = (4 - unaligned_head).min(rem);
            cortex.upload_device_buffer(buf, cur_off, &self.zero_chunk[..head])?;
            cur_off += head;
            rem -= head;
        }
        let target_layer = self.clamped_target_layer(cortex, 0);
        while rem >= 4 {
            let words = (rem / 4).min(ZERO_KERNEL_MAX_WORDS_PER_LAUNCH);
            let words_u32 = words as u32;
            let spec = KernelLaunchSpec::single_layer_1d(
                BUILTIN_ZERO_F32_MODULE_ID,
                words_u32.div_ceil(256),
                256,
                target_layer,
            );
            let args = [
                KernelArg::DeviceBuffer {
                    buffer_id: buf,
                    byte_offset: cur_off,
                },
                KernelArg::U32(words_u32),
            ];
            cortex.launch_kernel_with_args(&spec, &args)?;
            let cleared = words * 4;
            cur_off += cleared;
            rem -= cleared;
        }
        if rem > 0 {
            cortex.upload_device_buffer(buf, cur_off, &self.zero_chunk[..rem])?;
        }
        Ok(())
    }

    pub(super) fn zero_kv_cache_buffer(
        &self,
        cortex: &mut dyn HotCortexPort,
    ) -> Result<(), CortexError> {
        let total = self.kv_cache_buf_bytes.max(64);
        self.zero_device_span_fast(cortex, self.kv_cache_buf, 0, total)?;
        let fb_total = self
            .num_gqa_layers
            .max(1)
            .saturating_mul(self.scratch.rht_fallback_layer_stride);
        if fb_total > 0 {
            self.zero_device_span_fast(
                cortex,
                self.scratch_buf,
                self.scratch.rht_k_fallback,
                fb_total,
            )?;
            self.zero_device_span_fast(
                cortex,
                self.scratch_buf,
                self.scratch.rht_v_fallback,
                fb_total,
            )?;
        }
        Ok(())
    }

    /// Active GQA/QSA KV cache quantization mode (`KvQuantMode::RhtInt8` default on supported head
    /// dims `{64, 128, 256, 512}`, opt-out `KvQuantMode::F32`).
    #[must_use]
    pub const fn kv_quant_mode(&self) -> KvQuantMode {
        self.kv_quant_mode
    }

    /// Total GPU VRAM bytes allocated for GQA/QSA KV caches (`~74.6%` smaller in `RhtInt8` vs `F32` at `D=256`).
    #[must_use]
    pub const fn kv_cache_allocated_bytes(&self) -> usize {
        self.kv_cache_buf_bytes
    }

    /// Switch GQA/QSA KV cache mode (`RhtInt8` <-> `F32`), reallocating `kv_cache_buf` cleanly and
    /// resetting KV state (`0` VRAM leak; fails closed if `RhtInt8` requested for unsupported `head_dim`).
    pub fn set_kv_quant_mode(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        mode: KvQuantMode,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        if mode == KvQuantMode::RhtInt8
            && !is_supported_rht_head_dim(self.header.head_dim as usize)
        {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if mode == self.kv_quant_mode {
            return Ok(());
        }
        let mut next_layers = self.layers.clone();
        let next_bytes =
            layout_gqa_kv_cache_offsets(&mut next_layers, &self.header, self.max_seq_len, mode)?;
        let new_buf = cortex.alloc_device_buffer(next_bytes.max(64))?;
        let old_buf = self.kv_cache_buf;
        self.kv_cache_buf = new_buf;
        self.kv_cache_buf_bytes = next_bytes;
        self.kv_quant_mode = mode;
        self.layers = next_layers;
        let _ = cortex.free_device_buffer(old_buf);
        self.zero_kv_cache_buffer(cortex)
    }

    /// Initialize unified `4-bit` (`4.25 bpw IQ4_XS` = `40` slots/chunk or `4.50 bpw Q4_K` =
    /// `37` slots/chunk) elastic `64 MiB` sub-arena GPU expert cache (`C1 / U2-2`).
    pub fn init_elastic_q4_expert_cache(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        quant: WeightQuantKind,
        chunk_bytes: usize,
        initial_chunks: usize,
    ) -> Result<usize, CortexError> {
        self.ensure_live()?;
        if !quant.is_unified_4bit() {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        if let Some(prev) = self.vq_cache.take() {
            for chunk_buf in prev.chunks {
                cortex.free_device_buffer(chunk_buf)?;
            }
        }
        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        if h_dim % 256 != 0 || i_dim % 256 != 0 || chunk_bytes == 0 {
            return Ok(0);
        }
        let hdr = ColdExpertQ4FfnHeader::canonical_layout(h_dim as u32, i_dim as u32, quant)
            .map_err(|_| CortexError::InvalidKernelLaunchConfig)?;
        let slot_stride = align_up_64(hdr.total_payload_bytes as usize)?;
        let slots_per_chunk = chunk_bytes / slot_stride;
        if slots_per_chunk == 0 {
            return Ok(0);
        }
        let num_layers = self.header.num_layers as usize;
        let experts_per_layer = self.header.experts_per_layer as usize;
        let total_keys = num_layers
            .checked_mul(experts_per_layer)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;

        self.vq_cache = Some(GpuVqExpertCache {
            chunk_bytes,
            slot_stride,
            slots_per_chunk,
            i8_slot_stride: 0,
            i8_slots_per_chunk: 0,
            q4_quant_kind: Some(quant),
            legacy_slots_per_layer: 0,
            num_layers,
            experts_per_layer,
            chunks: Vec::with_capacity(initial_chunks),
            chunk_slot_bases: Vec::with_capacity(initial_chunks),
            global_slots: Vec::with_capacity(initial_chunks.saturating_mul(slots_per_chunk)),
            lookup_slot: vec![u32::MAX; total_keys],
            route_hits: vec![0u32; total_keys],
        });
        if initial_chunks > 0 {
            self.resize_vq_expert_cache_chunks(cortex, initial_chunks)
        } else {
            Ok(0)
        }
    }

    /// Validate and upload a unified `4-bit` (`"Q4FF"`) cold expert slice into an empty, hinted,
    /// or min-frequency global slot (`0 B` heap alloc).
    pub fn evict_or_upload_q4_expert_global(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        layer_idx: usize,
        expert_id: u32,
        cold_q4ff_slice: &[u8],
        cand_freq: u16,
        victim_slot_hint: Option<usize>,
    ) -> Result<bool, CortexError> {
        self.ensure_live()?;
        let num_layers = self.header.num_layers as usize;
        if layer_idx >= num_layers {
            return Err(CortexError::LayerOutOfRange {
                layer_idx,
                num_layers,
            });
        }
        if (expert_id as usize) >= (self.header.experts_per_layer as usize) {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let Some(cache) = self.vq_cache.as_mut() else {
            return Ok(false);
        };
        if cache.global_slots.is_empty() || cache.slots_per_chunk == 0 {
            return Ok(false);
        }
        let hdr = validate_cold_expert_q4_ffn_slice(
            cold_q4ff_slice,
            self.header.hidden_dim,
            self.header.intermediate_dim,
        )
        .map_err(|_| hot_err("invalid cold Q4FF slice for GPU Q4 cache"))?;
        if let Some(expected_q) = cache.q4_quant_kind {
            if hdr.weight_quant_kind() != Some(expected_q) {
                return Err(hot_err("cold Q4FF WeightQuantKind mismatch GPU Q4 cache"));
            }
        }
        if hdr.hidden_dim != self.header.hidden_dim
            || hdr.intermediate_dim != self.header.intermediate_dim
        {
            return Err(hot_err("cold Q4FF dimensions mismatch HotWeightsHeader"));
        }
        let upload_len = hdr.total_payload_bytes as usize;
        if upload_len > cache.slot_stride {
            return Err(CortexError::OutputBufferTooSmall {
                got: cache.slot_stride,
                min: upload_len,
            });
        }
        let target_slot = if let Some(existing) = cache.find_slot_index(layer_idx, expert_id) {
            existing
        } else if let Some(hint) = victim_slot_hint {
            if hint < cache.global_slots.len() && !cache.global_slots[hint].slot_is_i8_pool {
                hint
            } else if let Some((v, _)) = cache.find_min_freq_victim_for_pool(false) {
                v
            } else {
                return Ok(false);
            }
        } else if let Some((v, _)) = cache.find_min_freq_victim_for_pool(false) {
            v
        } else {
            return Ok(false);
        };

        let (chunk_buf, slot_byte_off) = cache
            .slot_location(target_slot)
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        cache.clear_slot_metadata(target_slot);
        cortex.upload_device_buffer(chunk_buf, slot_byte_off, &cold_q4ff_slice[..upload_len])?;

        let slot = &mut cache.global_slots[target_slot];
        slot.layer_idx = Some(layer_idx as u16);
        slot.expert_id = Some(expert_id);
        slot.is_i8 = false;
        slot.q4_hdr = Some(hdr);
        slot.freq = cand_freq;
        slot.hits = u32::from(cand_freq);
        if let Some(key) = cache.lookup_key(layer_idx, expert_id) {
            cache.lookup_slot[key] = target_slot as u32;
        }
        Ok(true)
    }

    /// Return `Some(WeightQuantKind::Iq4Xs | WeightQuantKind::Q4K)` when the elastic GPU expert
    /// cache is configured for unified `4-bit` (`Q4FF`) experts, else `None`.
    #[must_use]
    pub fn vq_cache_q4_quant_kind(&self) -> Option<WeightQuantKind> {
        self.vq_cache.as_ref().and_then(|c| c.q4_quant_kind)
    }

    /// Number of currently occupied slots in the elastic global `VQFF` / `Q4FF` cache.
    #[must_use]
    pub fn vq_cache_occupied_slots(&self) -> usize {
        self.vq_cache.as_ref().map_or(0, |c| {
            c.global_slots.iter().filter(|s| s.expert_id.is_some()).count()
        })
    }

    /// Flush a 2D batch of unified `4-bit` (`IQ4_XS` / `Q4_K`) cached experts into the shared
    /// `Q24.40` (`i64`) accumulator buffer (`0` LSB drift vs CPU integer dequant, `0` CUDA Graphs).
    pub(super) fn flush_q4_2d_q24_40_batch(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        pairs: &[(usize, DeviceBufferId, usize, ColdExpertQ4FfnHeader, f32)],
        m_width: usize,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        if pairs.is_empty() {
            return Ok(());
        }
        let h_dim = self.header.hidden_dim as usize;
        let i_dim = self.header.intermediate_dim as usize;
        if h_dim % 256 != 0 || i_dim % 256 != 0 {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        if !self.post_norm_q8_1_ready {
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

        let mut start = 0usize;
        while start < pairs.len() {
            let qk = pairs[start].3.quant_kind;
            let quant = WeightQuantKind::from_u8(qk)
                .filter(|q| q.is_unified_4bit())
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let sb_bytes = quant
                .superblock_bytes()
                .ok_or(CortexError::InvalidKernelLaunchConfig)?;
            let mut end = start + 1;
            while end < pairs.len() && pairs[end].3.quant_kind == qk {
                end += 1;
            }
            let slice = &pairs[start..end];
            let np = slice.len();
            let gu_mat_bytes = i_dim * (h_dim / 256) * sb_bytes;
            let dn_mat_bytes = h_dim * (i_dim / 256) * sb_bytes;

            self.ptr_stage_scratch.clear();
            for &(_, cbuf, coff, hdr, _) in slice {
                self.ptr_stage_scratch
                    .push((cbuf, coff + hdr.gate_blocks_offset as usize, gu_mat_bytes));
            }
            cortex.stage_typed_ptr_table_async(
                self.scratch_buf,
                self.scratch.q4_gate_ptrs,
                &self.ptr_stage_scratch,
                0,
            )?;

            self.ptr_stage_scratch.clear();
            for &(_, cbuf, coff, hdr, _) in slice {
                self.ptr_stage_scratch
                    .push((cbuf, coff + hdr.up_blocks_offset as usize, gu_mat_bytes));
            }
            cortex.stage_typed_ptr_table_async(
                self.scratch_buf,
                self.scratch.q4_up_ptrs,
                &self.ptr_stage_scratch,
                0,
            )?;

            self.ptr_stage_scratch.clear();
            for &(_, cbuf, coff, hdr, _) in slice {
                self.ptr_stage_scratch
                    .push((cbuf, coff + hdr.down_blocks_offset as usize, dn_mat_bytes));
            }
            cortex.stage_typed_ptr_table_async(
                self.scratch_buf,
                self.scratch.q4_down_ptrs,
                &self.ptr_stage_scratch,
                0,
            )?;

            self.meta_stage_scratch.clear();
            for &(m, _, _, _, _) in slice {
                self.meta_stage_scratch
                    .extend_from_slice(&(m as u32).to_le_bytes());
            }
            cortex.upload_device_buffer_async(
                self.scratch_buf,
                self.scratch.q4_tok_m,
                &self.meta_stage_scratch,
                0,
            )?;

            self.meta_stage_scratch.clear();
            for &(_, _, _, _, rw) in slice {
                self.meta_stage_scratch.extend_from_slice(&rw.to_le_bytes());
            }
            cortex.upload_device_buffer_async(
                self.scratch_buf,
                self.scratch.q4_router_w,
                &self.meta_stage_scratch,
                0,
            )?;

            let gu_warps = if i_dim <= 512 { 2u32 } else { 4u32 };
            let gu_spec = KernelLaunchSpec::single_layer_2d(
                BUILTIN_Q4_2D_GATE_UP_SWIGLU_F32_MODULE_ID,
                (i_dim as u32).div_ceil(gu_warps),
                np as u32,
                gu_warps * 32,
                target_layer,
            );
            cortex.launch_kernel_with_args(
                &gu_spec,
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.q4_gate_ptrs,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.q4_up_ptrs,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.q8_1_post_norm,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.q4_tok_m,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.fused_act_f32,
                    },
                    KernelArg::U32(i_dim as u32),
                    KernelArg::U32(h_dim as u32),
                    KernelArg::U32(np as u32),
                    KernelArg::U32(self.scratch.q8_1_post_norm_stride as u32),
                    KernelArg::U32(u32::from(qk)),
                    KernelArg::U32(i_dim as u32),
                ],
            )?;

            launch_quantize_q8_1_f32(
                cortex,
                self.scratch_buf,
                self.scratch.fused_act_f32,
                self.scratch_buf,
                self.scratch.q8_1_fused_act,
                i_dim,
                np,
                i_dim,
                self.scratch.q8_1_fused_act_stride,
                target_layer,
            )?;

            let dn_warps = if h_dim <= 512 { 2u32 } else { 4u32 };
            let dn_spec = KernelLaunchSpec::single_layer_2d(
                BUILTIN_Q4_2D_DOWN_Q24_40_ADD_MODULE_ID,
                (h_dim as u32).div_ceil(dn_warps),
                np as u32,
                dn_warps * 32,
                target_layer,
            );
            cortex.launch_kernel_with_args(
                &dn_spec,
                &[
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.q4_down_ptrs,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.q8_1_fused_act,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.q4_tok_m,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.q4_router_w,
                    },
                    KernelArg::DeviceBuffer {
                        buffer_id: self.scratch_buf,
                        byte_offset: self.scratch.q24_40_accum,
                    },
                    KernelArg::U32(h_dim as u32),
                    KernelArg::U32(i_dim as u32),
                    KernelArg::U32(np as u32),
                    KernelArg::U32(self.scratch.q8_1_fused_act_stride as u32),
                    KernelArg::U32(u32::from(qk)),
                    KernelArg::U32(h_dim as u32),
                ],
            )?;

            start = end;
        }
        Ok(())
    }

    /// Upload a `B0` fused `lm_head` LoRA adapter (`A [rank, H]` `f32`, `B [V, rank]` compact
    /// `BF16` `<= 18 MB` or `F32`) directly to GPU VRAM, unlocking `HC4` `M=1..=4` speculation!
    pub fn upload_lm_head_lora(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        rank: usize,
        scale: f32,
        a_f32: &[f32],
        b_bytes: &[u8],
        b_is_bf16: bool,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        self.clear_lm_head_lora(cortex)?;
        let h_dim = self.header.hidden_dim as usize;
        let vocab_size = self.header.vocab_size as usize;
        if rank == 0 || !scale.is_finite() || a_f32.len() != rank * h_dim {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let b_expected = vocab_size
            .checked_mul(rank)
            .and_then(|n| n.checked_mul(if b_is_bf16 { 2 } else { 4 }))
            .ok_or(CortexError::InvalidKernelLaunchConfig)?;
        if b_bytes.len() != b_expected {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }

        let a_bytes_len = a_f32.len() * 4;
        let mut a_raw = vec![0u8; a_bytes_len];
        write_f32_slice_le(a_f32, &mut a_raw);
        let u_bytes_len = (MAX_BATCH_M * rank * 4).max(64);

        let a_buf = cortex.alloc_device_buffer(a_bytes_len)?;
        let b_buf = match cortex.alloc_device_buffer(b_bytes.len()) {
            Ok(id) => id,
            Err(e) => {
                let _ = cortex.free_device_buffer(a_buf);
                return Err(e);
            }
        };
        let u_buf = match cortex.alloc_device_buffer(u_bytes_len) {
            Ok(id) => id,
            Err(e) => {
                let _ = cortex.free_device_buffer(b_buf);
                let _ = cortex.free_device_buffer(a_buf);
                return Err(e);
            }
        };
        if let Err(e) = cortex
            .upload_device_buffer(a_buf, 0, &a_raw)
            .and_then(|_| cortex.upload_device_buffer(b_buf, 0, b_bytes))
        {
            let _ = cortex.free_device_buffer(u_buf);
            let _ = cortex.free_device_buffer(b_buf);
            let _ = cortex.free_device_buffer(a_buf);
            return Err(e);
        }
        self.gpu_lm_head_lora = Some(GpuLmHeadLoraState {
            rank,
            scale,
            b_is_bf16,
            a_buf,
            b_buf,
            u_buf,
        });
        Ok(())
    }

    /// Free any GPU-resident `lm_head` LoRA device buffers cleanly (`0 B` VRAM leak).
    pub fn clear_lm_head_lora(&mut self, cortex: &mut dyn HotCortexPort) -> Result<(), CortexError> {
        if let Some(lora) = self.gpu_lm_head_lora.take() {
            let r1 = cortex.free_device_buffer(lora.u_buf);
            let r2 = cortex.free_device_buffer(lora.b_buf);
            let r3 = cortex.free_device_buffer(lora.a_buf);
            return r1.and(r2).and(r3);
        }
        Ok(())
    }

    /// Whether a GPU-resident `B0` PTX `lm_head` LoRA adapter is currently attached.
    #[must_use]
    pub const fn has_gpu_lm_head_lora(&self) -> bool {
        self.gpu_lm_head_lora.is_some()
    }

    pub(super) fn enqueue_gpu_lm_head_lora_add_batch(
        &self,
        cortex: &mut dyn HotCortexPort,
        m_width: usize,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let Some(lora) = self.gpu_lm_head_lora else {
            return Ok(());
        };
        let h_dim = self.header.hidden_dim as usize;
        let vocab_size = self.header.vocab_size as usize;

        let spec_a = KernelLaunchSpec::single_layer_2d(
            BUILTIN_LM_HEAD_LORA_A_BATCH_F32_MODULE_ID,
            lora.rank as u32,
            m_width as u32,
            32,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &spec_a,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.norm,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: lora.a_buf,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: lora.u_buf,
                    byte_offset: 0,
                },
                KernelArg::U32(h_dim as u32),
                KernelArg::U32(lora.rank as u32),
                KernelArg::U32(m_width as u32),
                KernelArg::U32(h_dim as u32),
                KernelArg::F32(lora.scale),
            ],
        )?;

        let spec_b = KernelLaunchSpec::single_layer_2d(
            BUILTIN_LM_HEAD_LORA_B_ADD_BATCH_F32_MODULE_ID,
            (vocab_size as u32).div_ceil(256),
            m_width as u32,
            256,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &spec_b,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: lora.b_buf,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: lora.u_buf,
                    byte_offset: 0,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.logits,
                },
                KernelArg::U32(vocab_size as u32),
                KernelArg::U32(lora.rank as u32),
                KernelArg::U32(m_width as u32),
                KernelArg::U32(vocab_size as u32),
                KernelArg::U32(u32::from(lora.b_is_bf16)),
            ],
        )
    }

    /// Return `(device_buffer_id, byte_offset)` of the active device-resident `f32` logits vector
    /// populated by `run_final_lm_head_on_device` / `enqueue_final_lm_head_on_device_no_download`
    /// (used by [`GpuParallelSampler::sample_from_device_logits`]).
    #[inline]
    #[must_use]
    pub const fn device_logits_buffer(&self) -> (DeviceBufferId, usize) {
        (self.scratch_buf, self.scratch.logits)
    }

    pub(super) fn mask_invalid_device_logits_at(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        logits_base_offset: usize,
    ) -> Result<(), CortexError> {
        let neg_inf = f32::NEG_INFINITY.to_le_bytes();
        let max_chunk_elems = (self.host_byte_scratch.len() / 4).max(1);
        let mut i = 0usize;
        let n = self.host_valid_vocab_mask.len();
        while i < n {
            if self.host_valid_vocab_mask[i] != 0 {
                i += 1;
                continue;
            }
            let start = i;
            while i < n && self.host_valid_vocab_mask[i] == 0 {
                i += 1;
            }
            let mut cur = start;
            while cur < i {
                let take = (i - cur).min(max_chunk_elems);
                for k in 0..take {
                    self.host_byte_scratch[k * 4..(k + 1) * 4].copy_from_slice(&neg_inf);
                }
                cortex.upload_device_buffer(
                    self.scratch_buf,
                    logits_base_offset + cur * 4,
                    &self.host_byte_scratch[..take * 4],
                )?;
                cur += take;
            }
        }
        Ok(())
    }

    /// Mask any invalid/padded vocab positions (`host_valid_vocab_mask[i] == 0`) in device-resident
    /// `scratch.logits` to `-Inf` using pre-allocated `host_byte_scratch` (`0 B` heap allocation)
    /// so [`GpuParallelSampler::sample_from_device_logits`] never scores out-of-vocabulary padding slots.
    pub fn mask_invalid_device_logits(
        &mut self,
        cortex: &mut dyn HotCortexPort,
    ) -> Result<(), CortexError> {
        self.ensure_live()?;
        self.mask_invalid_device_logits_at(cortex, self.scratch.logits)
    }

    /// Enqueue final `RMSNorm` / `HC4` + `LmHead` + optional GPU `LmHead` LoRA + invalid-vocab
    /// masking directly on GPU VRAM WITHOUT downloading `600 KiB` logits (`0 B` heap allocation),
    /// returning `(logits_buf, logits_byte_offset)` ready for [`GpuParallelSampler`].
    pub fn enqueue_final_lm_head_on_device_no_download(
        &mut self,
        cortex: &mut dyn HotCortexPort,
    ) -> Result<(DeviceBufferId, usize), CortexError> {
        self.ensure_live()?;
        let _ = self.enqueue_final_lm_head_logits_on_device(cortex)?;
        self.mask_invalid_device_logits_at(cortex, self.scratch.logits)?;
        Ok(self.device_logits_buffer())
    }

    /// Execute final `RMSNorm` / `HC4` + `LmHead` + optional GPU `LmHead` LoRA + zero-allocation
    /// [`GpuParallelSampler`] directly on GPU VRAM, downloading ONLY a single `4 B` `u32` token ID
    /// (`post_init_alloc_bytes == 0`, `0 B` steady-state heap allocation).
    pub fn run_final_lm_head_and_sample_on_device(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        sampler: &mut GpuParallelSampler,
        params: &GpuSamplerParams,
    ) -> Result<u32, CortexError> {
        self.ensure_live()?;
        if sampler.vocab_size() != self.header.vocab_size as usize {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let target_layer = self.enqueue_final_lm_head_logits_on_device(cortex)?;
        self.mask_invalid_device_logits_at(cortex, self.scratch.logits)?;
        sampler.sample_from_device_logits(
            cortex,
            self.scratch_buf,
            self.scratch.logits,
            params,
            target_layer,
        )
    }

    /// Sample token row `row_m` (`0..MAX_BATCH_M`) from already-computed device-resident batched
    /// `scratch.logits` using [`GpuParallelSampler`], downloading ONLY `4 B` (`0 B` heap allocation).
    pub fn sample_batch_row_with_gpu_sampler(
        &mut self,
        cortex: &mut dyn HotCortexPort,
        row_m: usize,
        sampler: &mut GpuParallelSampler,
        params: &GpuSamplerParams,
    ) -> Result<u32, CortexError> {
        self.ensure_live()?;
        let vocab_size = self.header.vocab_size as usize;
        if row_m >= MAX_BATCH_M || sampler.vocab_size() != vocab_size {
            return Err(CortexError::InvalidKernelLaunchConfig);
        }
        let row_off = self.scratch.logits + row_m * vocab_size * 4;
        self.mask_invalid_device_logits_at(cortex, row_off)?;
        let target_layer = self.clamped_target_layer(cortex, 0);
        sampler.sample_from_device_logits(cortex, self.scratch_buf, row_off, params, target_layer)
    }

    /// Launch `C2` zero-centered `(1 + w)` `GemmaRMSNorm` directly on GPU scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rmsnorm_zero_centered_multihead(
        &self,
        cortex: &mut dyn HotCortexPort,
        in_buf: DeviceBufferId,
        in_off: usize,
        weight_off: usize,
        out_buf: DeviceBufferId,
        out_off: usize,
        num_heads: u32,
        head_dim: u32,
        rms_eps: f32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_RMSNORM_ZERO_CENTERED_F32_MODULE_ID,
            num_heads,
            32,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: in_buf,
                    byte_offset: in_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.weights_buf,
                    byte_offset: weight_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: out_buf,
                    byte_offset: out_off,
                },
                KernelArg::U32(num_heads),
                KernelArg::U32(head_dim),
                KernelArg::F32(rms_eps),
            ],
        )
    }

    /// Launch `C2` `F32 -> F16` KV cache packer directly on GPU scratch (`0` host round-trip).
    pub fn launch_f32_to_f16_kv_pack(
        &self,
        cortex: &mut dyn HotCortexPort,
        src_buf: DeviceBufferId,
        src_off: usize,
        dst_buf: DeviceBufferId,
        dst_off: usize,
        n_elems: u32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_F32_TO_F16_PACK_MODULE_ID,
            n_elems.max(1).div_ceil(256),
            256,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: src_buf,
                    byte_offset: src_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: dst_buf,
                    byte_offset: dst_off,
                },
                KernelArg::U32(n_elems),
            ],
        )
    }

    /// Launch `C2` `F16` KV cache gated GQA step kernel (`2x` KV cache bandwidth reduction).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_gqa_attn_step_f16_kv(
        &self,
        cortex: &mut dyn HotCortexPort,
        q_off: usize,
        q_gate_off: usize,
        k_cache_f16_buf: DeviceBufferId,
        k_cache_f16_off: usize,
        v_cache_f16_buf: DeviceBufferId,
        v_cache_f16_off: usize,
        out_off: usize,
        seq_len: u32,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        kv_dim: u32,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let spec = KernelLaunchSpec::single_layer_1d(
            BUILTIN_GQA_ATTN_STEP_F16_KV_F32_MODULE_ID,
            num_heads,
            32,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: q_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: q_gate_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: k_cache_f16_buf,
                    byte_offset: k_cache_f16_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: v_cache_f16_buf,
                    byte_offset: v_cache_f16_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: out_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: self.scratch.scores,
                },
                KernelArg::U32(seq_len),
                KernelArg::U32(num_heads),
                KernelArg::U32(num_kv_heads),
                KernelArg::U32(head_dim),
                KernelArg::U32(kv_dim),
            ],
        )
    }

    /// Launch `C2` 2D `grid=[num_v_heads, ceil(head_dim / 32), 1]` (`[32, 4, 1]` on Qwen3.6/4!)
    /// chunkwise `M = 1..=4` `Gated DeltaNet` `S`-state update + batched `RMSNormGated` finalize.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_deltanet_chunk_m4_2d(
        &self,
        cortex: &mut dyn HotCortexPort,
        qkv_off: usize,
        z_off: usize,
        b_raw_off: usize,
        a_raw_off: usize,
        a_log_off: usize,
        dt_bias_off: usize,
        gated_norm_off: usize,
        state_active_buf: DeviceBufferId,
        state_active_off: usize,
        state_staging_buf: DeviceBufferId,
        state_staging_off: usize,
        out_off: usize,
        num_k_heads: u32,
        num_v_heads: u32,
        head_dim: u32,
        m_width: u32,
        qkv_stride_elems: u32,
        out_stride_elems: u32,
        z_stride_elems: u32,
        rms_eps: f32,
        use_sigmoid_gate: bool,
        target_layer: usize,
    ) -> Result<(), CortexError> {
        let grid_y = head_dim.div_ceil(32).max(1);
        let chunk_spec = KernelLaunchSpec::single_layer_2d(
            BUILTIN_DELTANET_CHUNK_M4_F32_MODULE_ID,
            num_v_heads,
            grid_y,
            32,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &chunk_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: qkv_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: b_raw_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: a_raw_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.weights_buf,
                    byte_offset: a_log_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.weights_buf,
                    byte_offset: dt_bias_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: state_active_buf,
                    byte_offset: state_active_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: state_staging_buf,
                    byte_offset: state_staging_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: out_off,
                },
                KernelArg::U32(num_k_heads),
                KernelArg::U32(num_v_heads),
                KernelArg::U32(head_dim),
                KernelArg::U32(m_width),
                KernelArg::U32(qkv_stride_elems),
                KernelArg::U32(out_stride_elems),
            ],
        )?;

        let norm_spec = KernelLaunchSpec::single_layer_2d(
            BUILTIN_DELTANET_RMSNORM_GATED_BATCH_F32_MODULE_ID,
            num_v_heads,
            m_width,
            32,
            target_layer,
        );
        cortex.launch_kernel_with_args(
            &norm_spec,
            &[
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: out_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.scratch_buf,
                    byte_offset: z_off,
                },
                KernelArg::DeviceBuffer {
                    buffer_id: self.weights_buf,
                    byte_offset: gated_norm_off,
                },
                KernelArg::U32(num_v_heads),
                KernelArg::U32(head_dim),
                KernelArg::U32(m_width),
                KernelArg::U32(out_stride_elems),
                KernelArg::U32(z_stride_elems),
                KernelArg::F32(rms_eps),
                KernelArg::U32(u32::from(use_sigmoid_gate)),
            ],
        )
    }
}
