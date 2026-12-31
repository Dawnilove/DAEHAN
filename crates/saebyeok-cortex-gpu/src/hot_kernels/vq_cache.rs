// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Global elastic `64 MiB`-chunked GPU `VQ165` + `I8RowScale` + `Q4` cold-expert cache (`W-TinyLFU`
//! / dynamic `cuMemFree` sub-arena, `0` `unsafe`, `0 B` hot-loop heap allocation).

use saebyeok_contract::{
    ColdExpertQ4FfnHeader, ColdExpertVqFfnHeader, HotTensorDtypeV3, WeightQuantKind,
};
use saebyeok_core::general_90tps::{
    compute_free_vram_floor_mib_pct, plan_elastic_chunks_dynamic,
};

use crate::port::DeviceBufferId;

use super::runtime::{ExpertTensors, TensorRef};

#[inline]
pub(super) const fn align_up_64_usize(n: usize) -> usize {
    (n + 63) & !63
}

/// Exact 64-byte aligned `[gate_w, gate_s, up_w, up_s, down_w, down_s, total]` layout for a
/// dynamically cached `I8RowScale` expert inside a `64 MiB` elastic GPU arena slot (matching
/// `saebyeok_slab::ColdI8ExpertMmapStore::packed_slot_layout` byte-for-byte).
#[inline]
pub(super) const fn packed_i8_slot_layout(h_dim: usize, i_dim: usize) -> [usize; 7] {
    let gu_w = i_dim * h_dim;
    let gu_s = i_dim * 4;
    let dn_w = h_dim * i_dim;
    let dn_s = h_dim * 4;
    let gate_w = 0;
    let gate_s = align_up_64_usize(gate_w + gu_w);
    let up_w = align_up_64_usize(gate_s + gu_s);
    let up_s = align_up_64_usize(up_w + gu_w);
    let down_w = align_up_64_usize(up_s + gu_s);
    let down_s = align_up_64_usize(down_w + dn_w);
    let total = align_up_64_usize(down_s + dn_s);
    [gate_w, gate_s, up_w, up_s, down_w, down_s, total]
}

#[inline]
pub(super) fn packed_i8_slot_expert_tensors(
    slot_off: usize,
    h_dim: usize,
    i_dim: usize,
) -> ExpertTensors {
    let l = packed_i8_slot_layout(h_dim, i_dim);
    ExpertTensors {
        gate: TensorRef {
            dtype: HotTensorDtypeV3::I8RowScale,
            rows: i_dim as u32,
            cols: h_dim as u32,
            data_offset: slot_off + l[0],
            scale_offset: slot_off + l[1],
        },
        up: TensorRef {
            dtype: HotTensorDtypeV3::I8RowScale,
            rows: i_dim as u32,
            cols: h_dim as u32,
            data_offset: slot_off + l[2],
            scale_offset: slot_off + l[3],
        },
        down: TensorRef {
            dtype: HotTensorDtypeV3::I8RowScale,
            rows: h_dim as u32,
            cols: i_dim as u32,
            data_offset: slot_off + l[4],
            scale_offset: slot_off + l[5],
        },
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct GpuVqExpertSlot {
    pub(super) layer_idx: Option<u16>,
    pub(super) expert_id: Option<u32>,
    pub(super) is_i8: bool,
    pub(super) slot_is_i8_pool: bool,
    pub(super) chunk_idx: u16,
    pub(super) slot_byte_off: u32,
    pub(super) hdr: ColdExpertVqFfnHeader,
    pub(super) q4_hdr: Option<ColdExpertQ4FfnHeader>,
    pub(super) freq: u16,
    pub(super) hits: u32,
}

impl GpuVqExpertSlot {
    pub(super) fn empty_at(chunk_idx: u16, slot_byte_off: u32, slot_is_i8_pool: bool) -> Self {
        Self {
            layer_idx: None,
            expert_id: None,
            is_i8: false,
            slot_is_i8_pool,
            chunk_idx,
            slot_byte_off,
            hdr: ColdExpertVqFfnHeader::from_le_bytes(&[0u8; 64]),
            q4_hdr: None,
            freq: 0,
            hits: 0,
        }
    }
}

#[derive(Debug)]
pub(super) struct GpuVqExpertCache {
    pub(super) chunk_bytes: usize,
    pub(super) slot_stride: usize,
    pub(super) slots_per_chunk: usize,
    pub(super) i8_slot_stride: usize,
    pub(super) i8_slots_per_chunk: usize,
    /// When `Some(Iq4Xs | Q4K)`, this cache stores unified `4-bit` (`40` / `37` slots per `64 MiB`).
    pub(super) q4_quant_kind: Option<WeightQuantKind>,
    /// Non-zero only when initialized via legacy per-layer `init_vq_expert_cache`.
    pub(super) legacy_slots_per_layer: usize,
    pub(super) num_layers: usize,
    pub(super) experts_per_layer: usize,
    /// Sub-arena chunks (`64 MiB` each by default on `CudaDriver`; individually freed on shrink).
    pub(super) chunks: Vec<DeviceBufferId>,
    /// Starting `global_slots` index for each chunk (`len == chunks.len()`).
    pub(super) chunk_slot_bases: Vec<usize>,
    /// Global flattened slot metadata across all active chunks.
    pub(super) global_slots: Vec<GpuVqExpertSlot>,
    /// O(1) lookup table `[num_layers * experts_per_layer]` (`u32::MAX` when uncached).
    pub(super) lookup_slot: Vec<u32>,
    /// Flattened `[num_layers * experts_per_layer]` per-layer route hit counters (`0 B` hot-loop alloc).
    pub(super) route_hits: Vec<u32>,
}

impl GpuVqExpertCache {
    #[inline]
    pub(super) fn lookup_key(&self, layer_idx: usize, expert_id: u32) -> Option<usize> {
        let eid = expert_id as usize;
        if layer_idx < self.num_layers && eid < self.experts_per_layer {
            Some(layer_idx * self.experts_per_layer + eid)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn find_slot_index(&self, layer_idx: usize, expert_id: u32) -> Option<usize> {
        let key = self.lookup_key(layer_idx, expert_id)?;
        let raw = self.lookup_slot[key];
        if raw == u32::MAX {
            None
        } else {
            let idx = raw as usize;
            if idx < self.global_slots.len()
                && self.global_slots[idx].layer_idx == Some(layer_idx as u16)
                && self.global_slots[idx].expert_id == Some(expert_id)
            {
                Some(idx)
            } else {
                None
            }
        }
    }

    #[inline]
    pub(super) fn slot_location(&self, global_slot_idx: usize) -> Option<(DeviceBufferId, usize)> {
        let slot = self.global_slots.get(global_slot_idx)?;
        let buf = *self.chunks.get(slot.chunk_idx as usize)?;
        Some((buf, slot.slot_byte_off as usize))
    }

    #[inline]
    pub(super) fn clear_slot_metadata(&mut self, global_slot_idx: usize) {
        if let Some(slot) = self.global_slots.get_mut(global_slot_idx) {
            if let (Some(old_l), Some(old_e)) = (slot.layer_idx, slot.expert_id) {
                let key = (old_l as usize) * self.experts_per_layer + (old_e as usize);
                if let Some(entry) = self.lookup_slot.get_mut(key) {
                    if *entry == global_slot_idx as u32 {
                        *entry = u32::MAX;
                    }
                }
            }
            slot.layer_idx = None;
            slot.expert_id = None;
            slot.is_i8 = false;
            slot.q4_hdr = None;
            slot.freq = 0;
            slot.hits = 0;
        }
    }

    #[inline]
    pub(super) fn find_min_freq_victim(&self) -> Option<(usize, u16)> {
        self.find_min_freq_victim_for_pool(false)
    }

    #[inline]
    pub(super) fn find_min_freq_victim_for_pool(&self, is_i8_pool: bool) -> Option<(usize, u16)> {
        let want_pool = is_i8_pool && self.i8_slots_per_chunk > 0;
        let mut best: Option<(usize, u16)> = None;
        for (idx, slot) in self.global_slots.iter().enumerate() {
            if slot.slot_is_i8_pool != want_pool {
                continue;
            }
            if slot.expert_id.is_none() {
                return Some((idx, 0));
            }
            match best {
                None => best = Some((idx, slot.freq)),
                Some((_, min_f)) if slot.freq < min_f => best = Some((idx, slot.freq)),
                _ => {}
            }
        }
        best
    }

    #[inline]
    pub(super) fn legacy_layer_slots(&self, layer_idx: usize) -> &[GpuVqExpertSlot] {
        let base = layer_idx * self.legacy_slots_per_layer;
        &self.global_slots[base..base + self.legacy_slots_per_layer]
    }
}

/// Plan elastic `64 MiB` sub-arena chunks for unified `4-bit` (`40` `IQ4_XS` / `37` `Q4_K` slots
/// per `64 MiB` chunk) strictly enforcing proportional headroom `F_t >= max(0.12 * V_total, 768 MiB)`.
///
/// Returns `(next_chunks, delta_chunks, floor_mib, slots_per_chunk)`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn plan_q4_elastic_cache_chunks(
    quant: WeightQuantKind,
    vram_total_mib: f64,
    vram_free_mib: f64,
    headroom_pct: f64,
    current_chunks: usize,
    max_expand_per_turn: usize,
    num_layers: usize,
    experts_per_layer: usize,
    static_hot_per_layer: usize,
    hidden_dim: usize,
    inter_dim: usize,
) -> (usize, isize, f64, usize) {
    let floor_mib = compute_free_vram_floor_mib_pct(vram_total_mib, headroom_pct);
    let Some(bytes_u64) = quant.canonical_moe_expert_bytes(hidden_dim as u32, inter_dim as u32)
    else {
        return (0, -(current_chunks as isize), floor_mib, 0);
    };
    let bytes_per_expert = bytes_u64 as usize;
    let slots_per_chunk = quant.slots_per_64mib_chunk(hidden_dim as u32, inter_dim as u32);
    let (next_chunks, delta) = plan_elastic_chunks_dynamic(
        vram_total_mib,
        vram_free_mib,
        headroom_pct,
        current_chunks,
        max_expand_per_turn,
        num_layers,
        experts_per_layer,
        static_hot_per_layer,
        bytes_per_expert,
    );
    (next_chunks, delta, floor_mib, slots_per_chunk)
}
