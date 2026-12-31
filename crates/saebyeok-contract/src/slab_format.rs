// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Canonical `DHSLAB02` Layer SuperSlab wire format, `ExpertSubSlice` table, `PleLookupPort` slot,
//! `DeltaNetFooterSummary`, and contract-layer bounds/alignment/CRC32C audit (`0` unsafe, `0` OS I/O).

use core::fmt;

use crate::crypto::crc32c;

/// 8-byte file magic for canonical `.saebyeok-slab` v2 (`DHSLAB02`) Layer SuperSlab images.
pub const SAEBYEOK_SLAB_MAGIC: [u8; 8] = *b"DHSLAB02";
/// Canonical `.saebyeok-slab` ABI version (`2`).
pub const SAEBYEOK_SLAB_ABI_VERSION: u32 = 2;
/// Required `2 MiB` HugePage SuperSlab alignment in bytes (`MADV_HUGEPAGE` / `hugetlbfs`).
pub const SUPERSLAB_ALIGN_BYTES: u64 = 2_097_152;
/// Required `64 B` (`AVX-512` cacheline) alignment for `ExpertSubSlice`, `PleLookupPort`, and footer.
pub const SUBSLICE_ALIGN_BYTES: u64 = 64;
/// Fixed serialized size of [`SuperSlabHeader`] in bytes.
pub const SUPERSLAB_HEADER_SIZE: usize = 64;
/// Fixed serialized size of [`LayerSuperSlabDescriptor`] in bytes.
pub const LAYER_SUPERSLAB_DESCRIPTOR_SIZE: usize = 32;
/// Fixed serialized size of [`ExpertSubSlice`] in bytes.
pub const EXPERT_SUBSLICE_SIZE: usize = 32;
/// Fixed serialized size of [`DeltaNetFooterSummary`] in bytes.
pub const DELTANET_FOOTER_SIZE: usize = 64;
/// Magic sentinel stored in [`DeltaNetFooterSummary::footer_magic`] (`"DNFT"` LE).
pub const DELTANET_FOOTER_MAGIC: u32 = 0x5446_4E44;
/// Hard ceiling on layer count per `DHSLAB02` image (`Qwen3.6-35B-A3B` uses `40`).
pub const MAX_LAYERS: u32 = 128;
/// Hard ceiling on routed expert table entries per layer (`Qwen3.6-35B-A3B` uses `256`).
pub const MAX_EXPERTS_PER_LAYER: u32 = 512;
/// Default `640 KiB` per-layer `PleLookupPort` landmark slot (`Qwen4 PLE` forward-compatibility).
pub const DEFAULT_PLE_SLOT_BYTES: u32 = 640 * 1024;
/// Hard ceiling on per-layer `PleLookupPort` slot bytes (`16 MiB`).
pub const MAX_PLE_SLOT_BYTES: u32 = 16 * 1024 * 1024;
/// Hard ceiling on model hidden dimension (`d_model`).
pub const MAX_HIDDEN_DIM: u32 = 65_536;
/// Hard ceiling on MoE expert FFN intermediate dimension.
pub const MAX_INTERMEDIATE_DIM: u32 = 131_072;
/// Hard ceiling on per-layer hidden activation DMA transfer bytes (`256 KiB`).
pub const MAX_LAYER_ACTIVATION_BYTES: u32 = 262_144;
/// Default model hidden dimension when unspecified by caller (`4096`).
pub const DEFAULT_MODEL_HIDDEN_DIM: u32 = 4096;
/// Default MoE expert intermediate dimension when unspecified by caller (`1024`).
pub const DEFAULT_EXPERT_INTERMEDIATE_DIM: u32 = 1024;
/// Default bytes per activation element (`2` = `FP16`/`BF16`).
pub const DEFAULT_ACTIVATION_ELEM_BYTES: u16 = 2;
/// Default active routed experts per token (`top_k = 8`).
pub const DEFAULT_ACTIVE_TOP_K: u16 = 8;

/// Dynamic model tensor & routing topology embedded inside [`SuperSlabHeader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelTopologySpec {
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub activation_elem_bytes: u16,
    pub active_top_k_default: u16,
}

impl ModelTopologySpec {
    #[must_use]
    pub const fn new(
        hidden_dim: u32,
        intermediate_dim: u32,
        activation_elem_bytes: u16,
        active_top_k_default: u16,
    ) -> Self {
        Self {
            hidden_dim,
            intermediate_dim,
            activation_elem_bytes,
            active_top_k_default,
        }
    }

    /// Construct default topology scaled safely to `experts_per_layer` (`top_k <= experts_per_layer`).
    #[must_use]
    pub const fn default_for_experts(experts_per_layer: u32) -> Self {
        let clamped_k = if experts_per_layer == 0 {
            1
        } else if experts_per_layer < (DEFAULT_ACTIVE_TOP_K as u32) {
            experts_per_layer as u16
        } else {
            DEFAULT_ACTIVE_TOP_K
        };
        Self {
            hidden_dim: DEFAULT_MODEL_HIDDEN_DIM,
            intermediate_dim: DEFAULT_EXPERT_INTERMEDIATE_DIM,
            activation_elem_bytes: DEFAULT_ACTIVATION_ELEM_BYTES,
            active_top_k_default: clamped_k,
        }
    }

    /// Compute per-layer hidden activation DMA transfer size (`hidden_dim * activation_elem_bytes`).
    #[must_use]
    pub const fn layer_activation_bytes(&self) -> Option<u32> {
        self.hidden_dim
            .checked_mul(self.activation_elem_bytes as u32)
    }
}

/// `ExpertSubSlice::quant_format`: legacy `VQ-LUT` (`192 B` 256-weight blocks; superseded by `IQ4_XS`/`Q4_K`).
pub const QUANT_FORMAT_VQ_1_65B: u16 = 1;
/// `ExpertSubSlice::quant_format`: `1.58-bit` `32`-row-tiled ternary LUT (`L3` sentinel).
pub const QUANT_FORMAT_TERNARY_TILED_1_58B: u16 = 2;
/// `ExpertSubSlice::quant_format`: `1.58-bit` flat packed trits (`L3` sentinel).
pub const QUANT_FORMAT_TERNARY_PACKED_1_58B: u16 = 3;
/// `ExpertSubSlice::quant_format`: canonical unified `4.25 bpw` `IQ4_XS` (`136 B` 256-weight super-blocks, `40` slots/`64 MiB`).
pub const QUANT_FORMAT_IQ4_XS_4_25B: u16 = 4;
/// `ExpertSubSlice::quant_format`: canonical unified `4.50 bpw` `Q4_K` (`144 B` 256-weight super-blocks, `37` slots/`64 MiB`).
pub const QUANT_FORMAT_Q4_K_4_50B: u16 = 5;

/// Returns `true` iff `quant_format` is a recognized `DHSLAB02` expert encoding tag (`1..=5`).
#[must_use]
pub const fn is_valid_expert_quant_format(quant_format: u16) -> bool {
    matches!(
        quant_format,
        QUANT_FORMAT_VQ_1_65B
            | QUANT_FORMAT_TERNARY_TILED_1_58B
            | QUANT_FORMAT_TERNARY_PACKED_1_58B
            | QUANT_FORMAT_IQ4_XS_4_25B
            | QUANT_FORMAT_Q4_K_4_50B
    )
}

/// `ExpertSubSlice::flags` bit 0: persisted sleep-distilled nascent micro-expert.
/// Contract invariant: permitted ONLY in the final layer (`Post-Attn(40) MoE(40)` -> `0.0` KV drift).
pub const SUBSLICE_FLAG_PERSISTED_MICRO_EXPERT: u16 = 1 << 0;

/// Encode a cohesion value in `[0.0, 1.0]` as unsigned `Q0.16`.
#[must_use]
pub fn encode_q16(value: f64) -> u16 {
    if !value.is_finite() {
        return 0;
    }
    let clamped = value.clamp(0.0, 1.0);
    (clamped * 65_536.0).round().clamp(0.0, 65_535.0) as u16
}

/// Decode an unsigned `Q0.16` value into `[0.0, 1.0)`.
#[must_use]
pub fn decode_q16(raw: u16) -> f64 {
    f64::from(raw) / 65_536.0
}

/// 64-byte little-endian `DHSLAB02` file header (`#[repr(C)]`, zero implicit padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuperSlabHeader {
    pub magic: [u8; 8],
    pub abi_version: u32,
    pub flags: u32,
    pub slab_align_bytes: u64,
    pub layer_count: u32,
    pub experts_per_layer: u32,
    pub ple_slot_bytes: u32,
    pub expert_cohesion_rho_q16: u16,
    pub deltanet_layer_count: u16,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub activation_elem_bytes: u16,
    pub active_top_k_default: u16,
    pub reserved: [u32; 2],
    pub header_crc32c: u32,
}

impl SuperSlabHeader {
    /// Construct a valid `DHSLAB02` file header using default model topology for `experts_per_layer`.
    #[must_use]
    pub fn new(
        layer_count: u32,
        experts_per_layer: u32,
        ple_slot_bytes: u32,
        expert_cohesion_rho_q16: u16,
        deltanet_layer_count: u16,
        flags: u32,
    ) -> Self {
        Self::with_topology(
            layer_count,
            experts_per_layer,
            ple_slot_bytes,
            expert_cohesion_rho_q16,
            deltanet_layer_count,
            flags,
            ModelTopologySpec::default_for_experts(experts_per_layer),
        )
    }

    /// Construct a valid `DHSLAB02` file header with explicit dynamic [`ModelTopologySpec`] and `header_crc32c`.
    #[must_use]
    pub fn with_topology(
        layer_count: u32,
        experts_per_layer: u32,
        ple_slot_bytes: u32,
        expert_cohesion_rho_q16: u16,
        deltanet_layer_count: u16,
        flags: u32,
        topology: ModelTopologySpec,
    ) -> Self {
        let mut hdr = Self {
            magic: SAEBYEOK_SLAB_MAGIC,
            abi_version: SAEBYEOK_SLAB_ABI_VERSION,
            flags,
            slab_align_bytes: SUPERSLAB_ALIGN_BYTES,
            layer_count,
            experts_per_layer,
            ple_slot_bytes,
            expert_cohesion_rho_q16,
            deltanet_layer_count,
            hidden_dim: topology.hidden_dim,
            intermediate_dim: topology.intermediate_dim,
            activation_elem_bytes: topology.activation_elem_bytes,
            active_top_k_default: topology.active_top_k_default,
            reserved: [0u32; 2],
            header_crc32c: 0,
        };
        hdr.header_crc32c = hdr.compute_crc32c();
        hdr
    }

    #[must_use]
    pub const fn topology(&self) -> ModelTopologySpec {
        ModelTopologySpec {
            hidden_dim: self.hidden_dim,
            intermediate_dim: self.intermediate_dim,
            activation_elem_bytes: self.activation_elem_bytes,
            active_top_k_default: self.active_top_k_default,
        }
    }

    #[must_use]
    pub const fn layer_activation_bytes(&self) -> usize {
        (self.hidden_dim as usize).saturating_mul(self.activation_elem_bytes as usize)
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; SUPERSLAB_HEADER_SIZE] {
        let mut buf = [0u8; SUPERSLAB_HEADER_SIZE];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.abi_version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.slab_align_bytes.to_le_bytes());
        buf[24..28].copy_from_slice(&self.layer_count.to_le_bytes());
        buf[28..32].copy_from_slice(&self.experts_per_layer.to_le_bytes());
        buf[32..36].copy_from_slice(&self.ple_slot_bytes.to_le_bytes());
        buf[36..38].copy_from_slice(&self.expert_cohesion_rho_q16.to_le_bytes());
        buf[38..40].copy_from_slice(&self.deltanet_layer_count.to_le_bytes());
        buf[40..44].copy_from_slice(&self.hidden_dim.to_le_bytes());
        buf[44..48].copy_from_slice(&self.intermediate_dim.to_le_bytes());
        buf[48..50].copy_from_slice(&self.activation_elem_bytes.to_le_bytes());
        buf[50..52].copy_from_slice(&self.active_top_k_default.to_le_bytes());
        buf[52..56].copy_from_slice(&self.reserved[0].to_le_bytes());
        buf[56..60].copy_from_slice(&self.reserved[1].to_le_bytes());
        buf[60..64].copy_from_slice(&self.header_crc32c.to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; SUPERSLAB_HEADER_SIZE]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        let reserved = [
            u32::from_le_bytes([buf[52], buf[53], buf[54], buf[55]]),
            u32::from_le_bytes([buf[56], buf[57], buf[58], buf[59]]),
        ];
        Self {
            magic,
            abi_version: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            flags: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            slab_align_bytes: u64::from_le_bytes([
                buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
            ]),
            layer_count: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            experts_per_layer: u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
            ple_slot_bytes: u32::from_le_bytes([buf[32], buf[33], buf[34], buf[35]]),
            expert_cohesion_rho_q16: u16::from_le_bytes([buf[36], buf[37]]),
            deltanet_layer_count: u16::from_le_bytes([buf[38], buf[39]]),
            hidden_dim: u32::from_le_bytes([buf[40], buf[41], buf[42], buf[43]]),
            intermediate_dim: u32::from_le_bytes([buf[44], buf[45], buf[46], buf[47]]),
            activation_elem_bytes: u16::from_le_bytes([buf[48], buf[49]]),
            active_top_k_default: u16::from_le_bytes([buf[50], buf[51]]),
            reserved,
            header_crc32c: u32::from_le_bytes([buf[60], buf[61], buf[62], buf[63]]),
        }
    }

    #[must_use]
    pub fn compute_crc32c(&self) -> u32 {
        let bytes = self.to_le_bytes();
        crc32c(&bytes[0..60])
    }

    #[must_use]
    pub fn verify_crc32c(&self) -> bool {
        self.header_crc32c == self.compute_crc32c()
    }

    #[must_use]
    pub fn cohesion_f64(&self) -> f64 {
        decode_q16(self.expert_cohesion_rho_q16)
    }
}

/// 32-byte per-layer SuperSlab record descriptor following [`SuperSlabHeader`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerSuperSlabDescriptor {
    /// `2 MiB`-aligned start offset of this layer's SuperSlab within the image.
    pub layer_offset: u64,
    /// `64 B`-aligned active span of this layer's SuperSlab (`== footer_offset_rel + 64`).
    pub layer_span_bytes: u64,
    /// 0-based transformer/DeltaNet layer index (`0..layer_count`).
    pub layer_index: u32,
    /// Count of populated cold expert payloads (`sub_len_64b > 0`) inside this SuperSlab.
    pub cold_expert_count: u32,
    /// `64 B`-aligned relative offset (from `layer_offset`) of the `PleLookupPort` slot.
    pub ple_offset_rel: u32,
    /// `64 B`-aligned relative offset (from `layer_offset`) of [`DeltaNetFooterSummary`].
    pub footer_offset_rel: u32,
}

impl LayerSuperSlabDescriptor {
    #[must_use]
    pub const fn new(
        layer_offset: u64,
        layer_span_bytes: u64,
        layer_index: u32,
        cold_expert_count: u32,
        ple_offset_rel: u32,
        footer_offset_rel: u32,
    ) -> Self {
        Self {
            layer_offset,
            layer_span_bytes,
            layer_index,
            cold_expert_count,
            ple_offset_rel,
            footer_offset_rel,
        }
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; LAYER_SUPERSLAB_DESCRIPTOR_SIZE] {
        let mut buf = [0u8; LAYER_SUPERSLAB_DESCRIPTOR_SIZE];
        buf[0..8].copy_from_slice(&self.layer_offset.to_le_bytes());
        buf[8..16].copy_from_slice(&self.layer_span_bytes.to_le_bytes());
        buf[16..20].copy_from_slice(&self.layer_index.to_le_bytes());
        buf[20..24].copy_from_slice(&self.cold_expert_count.to_le_bytes());
        buf[24..28].copy_from_slice(&self.ple_offset_rel.to_le_bytes());
        buf[28..32].copy_from_slice(&self.footer_offset_rel.to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; LAYER_SUPERSLAB_DESCRIPTOR_SIZE]) -> Self {
        Self {
            layer_offset: u64::from_le_bytes([
                buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
            ]),
            layer_span_bytes: u64::from_le_bytes([
                buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
            ]),
            layer_index: u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
            cold_expert_count: u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]),
            ple_offset_rel: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            footer_offset_rel: u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
        }
    }
}

/// 32-byte `ExpertSubSlice` entry inside each Layer SuperSlab's `experts_per_layer * 32 B` table.
///
/// Offsets and lengths are encoded in `64 B` cacheline units (`AVX-512` mechanical sympathy).
/// When `sub_len_64b == 0`, the expert is resident on the GPU hot cortex rather than cold RAM.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertSubSlice {
    pub sub_offset_64b: u32,
    pub sub_len_64b: u32,
    pub expert_id: u32,
    pub rows: u32,
    pub cols: u32,
    pub sub_crc32c: u32,
    pub quant_format: u16,
    pub flags: u16,
    pub codebook_crc32c: u32,
}

impl ExpertSubSlice {
    /// Construct a cold-RAM expert sub-slice record (`byte_rel_offset` and `byte_len` must be `64 B`-aligned).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new_cold(
        sub_offset_64b: u32,
        sub_len_64b: u32,
        expert_id: u32,
        rows: u32,
        cols: u32,
        sub_crc32c: u32,
        quant_format: u16,
        flags: u16,
        codebook_crc32c: u32,
    ) -> Self {
        Self {
            sub_offset_64b,
            sub_len_64b,
            expert_id,
            rows,
            cols,
            sub_crc32c,
            quant_format,
            flags,
            codebook_crc32c,
        }
    }

    /// Construct an empty (`GPU-hot`) table entry for `expert_id`.
    #[must_use]
    pub const fn hot_vram_placeholder(expert_id: u32) -> Self {
        Self {
            sub_offset_64b: 0,
            sub_len_64b: 0,
            expert_id,
            rows: 0,
            cols: 0,
            sub_crc32c: 0,
            quant_format: 0,
            flags: 0,
            codebook_crc32c: 0,
        }
    }

    #[must_use]
    pub const fn is_cold_populated(&self) -> bool {
        self.sub_len_64b > 0
    }

    #[must_use]
    pub const fn rel_offset_bytes(&self) -> u64 {
        (self.sub_offset_64b as u64) * SUBSLICE_ALIGN_BYTES
    }

    #[must_use]
    pub const fn len_bytes(&self) -> u64 {
        (self.sub_len_64b as u64) * SUBSLICE_ALIGN_BYTES
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; EXPERT_SUBSLICE_SIZE] {
        let mut buf = [0u8; EXPERT_SUBSLICE_SIZE];
        buf[0..4].copy_from_slice(&self.sub_offset_64b.to_le_bytes());
        buf[4..8].copy_from_slice(&self.sub_len_64b.to_le_bytes());
        buf[8..12].copy_from_slice(&self.expert_id.to_le_bytes());
        buf[12..16].copy_from_slice(&self.rows.to_le_bytes());
        buf[16..20].copy_from_slice(&self.cols.to_le_bytes());
        buf[20..24].copy_from_slice(&self.sub_crc32c.to_le_bytes());
        buf[24..26].copy_from_slice(&self.quant_format.to_le_bytes());
        buf[26..28].copy_from_slice(&self.flags.to_le_bytes());
        buf[28..32].copy_from_slice(&self.codebook_crc32c.to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; EXPERT_SUBSLICE_SIZE]) -> Self {
        Self {
            sub_offset_64b: u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            sub_len_64b: u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            expert_id: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            rows: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            cols: u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
            sub_crc32c: u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]),
            quant_format: u16::from_le_bytes([buf[24], buf[25]]),
            flags: u16::from_le_bytes([buf[26], buf[27]]),
            codebook_crc32c: u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
        }
    }
}

/// 64-byte `30L Gated DeltaNet` recurrent-state checkpoint digest + layer CRC32C footer.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaNetFooterSummary {
    pub state_sequence_pos: u64,
    pub layer_index: u32,
    pub is_deltanet_layer: u32,
    pub recurrent_state_sha256: [u8; 32],
    pub l2_norm_q16: u32,
    pub boundary_deviation_q16: u32,
    pub layer_crc32c: u32,
    pub footer_magic: u32,
}

impl DeltaNetFooterSummary {
    #[must_use]
    pub const fn new(
        state_sequence_pos: u64,
        layer_index: u32,
        is_deltanet_layer: bool,
        recurrent_state_sha256: [u8; 32],
        l2_norm_q16: u32,
        boundary_deviation_q16: u32,
    ) -> Self {
        Self {
            state_sequence_pos,
            layer_index,
            is_deltanet_layer: if is_deltanet_layer { 1 } else { 0 },
            recurrent_state_sha256,
            l2_norm_q16,
            boundary_deviation_q16,
            layer_crc32c: 0,
            footer_magic: DELTANET_FOOTER_MAGIC,
        }
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; DELTANET_FOOTER_SIZE] {
        let mut buf = [0u8; DELTANET_FOOTER_SIZE];
        buf[0..8].copy_from_slice(&self.state_sequence_pos.to_le_bytes());
        buf[8..12].copy_from_slice(&self.layer_index.to_le_bytes());
        buf[12..16].copy_from_slice(&self.is_deltanet_layer.to_le_bytes());
        buf[16..48].copy_from_slice(&self.recurrent_state_sha256);
        buf[48..52].copy_from_slice(&self.l2_norm_q16.to_le_bytes());
        buf[52..56].copy_from_slice(&self.boundary_deviation_q16.to_le_bytes());
        buf[56..60].copy_from_slice(&self.layer_crc32c.to_le_bytes());
        buf[60..64].copy_from_slice(&self.footer_magic.to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; DELTANET_FOOTER_SIZE]) -> Self {
        let mut recurrent_state_sha256 = [0u8; 32];
        recurrent_state_sha256.copy_from_slice(&buf[16..48]);
        Self {
            state_sequence_pos: u64::from_le_bytes([
                buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
            ]),
            layer_index: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            is_deltanet_layer: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            recurrent_state_sha256,
            l2_norm_q16: u32::from_le_bytes([buf[48], buf[49], buf[50], buf[51]]),
            boundary_deviation_q16: u32::from_le_bytes([buf[52], buf[53], buf[54], buf[55]]),
            layer_crc32c: u32::from_le_bytes([buf[56], buf[57], buf[58], buf[59]]),
            footer_magic: u32::from_le_bytes([buf[60], buf[61], buf[62], buf[63]]),
        }
    }
}

/// Fail-closed validation errors returned by [`validate_superslab_descriptors`] and [`validate_superslab_image`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlabValidationError {
    InvalidMagic,
    UnsupportedAbiVersion { got: u32, expected: u32 },
    InvalidAlignment { got: u64, expected: u64 },
    HeaderCrcMismatch { expected: u32, actual: u32 },
    TooManyLayers { count: u32, max: u32 },
    InvalidExpertsPerLayer { count: u32, max: u32 },
    InvalidPleSlotBytes { bytes: u32, max: u32 },
    InvalidModelTopology { reason: &'static str },
    DescriptorCountMismatch { header_layers: u32, provided: usize },
    MetadataRegionExceedsFile { metadata_end: u64, file_len: u64 },
    LayerIndexMismatch { index: usize, got: u32 },
    LayerOffsetUnaligned { layer: usize, offset: u64, align: u64 },
    LayerOffsetOverlapsMetadata { layer: usize, offset: u64, metadata_end: u64 },
    LayerUnsortedOrOverlapping { prev_layer: usize, prev_end: u64, layer: usize, offset: u64 },
    LayerOutOfBounds { layer: usize, offset: u64, span: u64, file_len: u64 },
    LayerRegionLayoutInvalid { layer: usize, reason: &'static str },
    SubSliceOutOfRegion { layer: usize, slot: usize, start_rel: u64, end_rel: u64, ple_offset_rel: u64 },
    SubSliceOverlapping { layer: usize, slot: usize, prev_end_rel: u64, start_rel: u64 },
    ColdExpertCountMismatch { layer: usize, declared: u32, actual: u32 },
    PreAttn40PersistedMicroExpertForbidden { layer: usize, expert_id: u32, total_layers: u32 },
    SubSliceCrcMismatch { layer: usize, expert_id: u32, expected: u32, actual: u32 },
    FooterMagicInvalid { layer: usize, got: u32 },
    LayerCrcMismatch { layer: usize, expected: u32, actual: u32 },
}

impl fmt::Display for SlabValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid DHSLAB02 magic bytes"),
            Self::UnsupportedAbiVersion { got, expected } => {
                write!(f, "unsupported abi_version {got} (expected {expected})")
            }
            Self::InvalidAlignment { got, expected } => {
                write!(f, "invalid slab_align_bytes {got} (expected {expected})")
            }
            Self::HeaderCrcMismatch { expected, actual } => {
                write!(f, "header CRC32C mismatch (expected 0x{expected:08x}, got 0x{actual:08x})")
            }
            Self::TooManyLayers { count, max } => {
                write!(f, "layer_count {count} exceeds MAX_LAYERS ({max})")
            }
            Self::InvalidExpertsPerLayer { count, max } => {
                write!(f, "experts_per_layer {count} must be in 1..={max}")
            }
            Self::InvalidPleSlotBytes { bytes, max } => {
                write!(f, "ple_slot_bytes {bytes} must be 64B-aligned and <= {max}")
            }
            Self::InvalidModelTopology { reason } => {
                write!(f, "invalid DHSLAB02 model topology: {reason}")
            }
            Self::DescriptorCountMismatch { header_layers, provided } => {
                write!(f, "layer descriptor count mismatch (header={header_layers}, provided={provided})")
            }
            Self::MetadataRegionExceedsFile { metadata_end, file_len } => {
                write!(f, "metadata region end {metadata_end} exceeds file_len {file_len}")
            }
            Self::LayerIndexMismatch { index, got } => {
                write!(f, "layer descriptor[{index}] carries non-canonical layer_index {got}")
            }
            Self::LayerOffsetUnaligned { layer, offset, align } => {
                write!(f, "layer[{layer}] offset {offset} is not aligned to {align}")
            }
            Self::LayerOffsetOverlapsMetadata { layer, offset, metadata_end } => {
                write!(f, "layer[{layer}] offset {offset} overlaps metadata [0..{metadata_end})")
            }
            Self::LayerUnsortedOrOverlapping { prev_layer, prev_end, layer, offset } => {
                write!(f, "layer[{layer}] offset {offset} overlaps layer[{prev_layer}] end {prev_end}")
            }
            Self::LayerOutOfBounds { layer, offset, span, file_len } => {
                write!(f, "layer[{layer}] [{offset}..+{span}] exceeds file_len {file_len}")
            }
            Self::LayerRegionLayoutInvalid { layer, reason } => {
                write!(f, "layer[{layer}] internal layout invalid: {reason}")
            }
            Self::SubSliceOutOfRegion { layer, slot, start_rel, end_rel, ple_offset_rel } => {
                write!(
                    f,
                    "layer[{layer}] subslice[{slot}] [{start_rel}..{end_rel}) violates payload region [..{ple_offset_rel})"
                )
            }
            Self::SubSliceOverlapping { layer, slot, prev_end_rel, start_rel } => {
                write!(
                    f,
                    "layer[{layer}] subslice[{slot}] start {start_rel} overlaps previous end {prev_end_rel}"
                )
            }
            Self::ColdExpertCountMismatch { layer, declared, actual } => {
                write!(
                    f,
                    "layer[{layer}] cold_expert_count mismatch (declared={declared}, actual={actual})"
                )
            }
            Self::PreAttn40PersistedMicroExpertForbidden { layer, expert_id, total_layers } => {
                write!(
                    f,
                    "persisted micro-expert {expert_id} in layer {layer} forbidden before final MoE layer {}",
                    total_layers.saturating_sub(1)
                )
            }
            Self::SubSliceCrcMismatch { layer, expert_id, expected, actual } => {
                write!(
                    f,
                    "layer[{layer}] expert {expert_id} CRC32C mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
                )
            }
            Self::FooterMagicInvalid { layer, got } => {
                write!(f, "layer[{layer}] DeltaNet footer magic invalid (0x{got:08x})")
            }
            Self::LayerCrcMismatch { layer, expected, actual } => {
                write!(
                    f,
                    "layer[{layer}] SuperSlab CRC32C mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
                )
            }
        }
    }
}

impl std::error::Error for SlabValidationError {}

const fn align_up_u64(val: u64, align: u64) -> u64 {
    (val + (align - 1)) & !(align - 1)
}

/// Contract-layer bounds, `2 MiB` SuperSlab alignment, `64 B` sub-region alignment, and non-overlap audit.
pub fn validate_superslab_descriptors(
    file_len: u64,
    header: &SuperSlabHeader,
    layers: &[LayerSuperSlabDescriptor],
) -> Result<(), SlabValidationError> {
    if header.magic != SAEBYEOK_SLAB_MAGIC {
        return Err(SlabValidationError::InvalidMagic);
    }
    if header.abi_version != SAEBYEOK_SLAB_ABI_VERSION {
        return Err(SlabValidationError::UnsupportedAbiVersion {
            got: header.abi_version,
            expected: SAEBYEOK_SLAB_ABI_VERSION,
        });
    }
    if header.slab_align_bytes != SUPERSLAB_ALIGN_BYTES {
        return Err(SlabValidationError::InvalidAlignment {
            got: header.slab_align_bytes,
            expected: SUPERSLAB_ALIGN_BYTES,
        });
    }
    let computed_crc = header.compute_crc32c();
    if header.header_crc32c != computed_crc {
        return Err(SlabValidationError::HeaderCrcMismatch {
            expected: header.header_crc32c,
            actual: computed_crc,
        });
    }
    if header.layer_count > MAX_LAYERS {
        return Err(SlabValidationError::TooManyLayers {
            count: header.layer_count,
            max: MAX_LAYERS,
        });
    }
    if header.experts_per_layer == 0 || header.experts_per_layer > MAX_EXPERTS_PER_LAYER {
        return Err(SlabValidationError::InvalidExpertsPerLayer {
            count: header.experts_per_layer,
            max: MAX_EXPERTS_PER_LAYER,
        });
    }
    if header.ple_slot_bytes > MAX_PLE_SLOT_BYTES
        || u64::from(header.ple_slot_bytes) % SUBSLICE_ALIGN_BYTES != 0
    {
        return Err(SlabValidationError::InvalidPleSlotBytes {
            bytes: header.ple_slot_bytes,
            max: MAX_PLE_SLOT_BYTES,
        });
    }
    if u32::from(header.deltanet_layer_count) > header.layer_count {
        return Err(SlabValidationError::InvalidModelTopology {
            reason: "deltanet_layer_count exceeds layer_count",
        });
    }
    if header.hidden_dim == 0 || header.hidden_dim > MAX_HIDDEN_DIM {
        return Err(SlabValidationError::InvalidModelTopology {
            reason: "hidden_dim must be in 1..=MAX_HIDDEN_DIM",
        });
    }
    if header.intermediate_dim == 0 || header.intermediate_dim > MAX_INTERMEDIATE_DIM {
        return Err(SlabValidationError::InvalidModelTopology {
            reason: "intermediate_dim must be in 1..=MAX_INTERMEDIATE_DIM",
        });
    }
    if !matches!(header.activation_elem_bytes, 1 | 2 | 4) {
        return Err(SlabValidationError::InvalidModelTopology {
            reason: "activation_elem_bytes must be 1, 2, or 4",
        });
    }
    let act_bytes = header
        .topology()
        .layer_activation_bytes()
        .ok_or(SlabValidationError::InvalidModelTopology {
            reason: "hidden_dim * activation_elem_bytes overflow",
        })?;
    if act_bytes > MAX_LAYER_ACTIVATION_BYTES
        || u64::from(act_bytes) % SUBSLICE_ALIGN_BYTES != 0
    {
        return Err(SlabValidationError::InvalidModelTopology {
            reason: "layer_activation_bytes must be 64B-aligned and <= MAX_LAYER_ACTIVATION_BYTES",
        });
    }
    if header.active_top_k_default == 0
        || u32::from(header.active_top_k_default) > header.experts_per_layer
    {
        return Err(SlabValidationError::InvalidModelTopology {
            reason: "active_top_k_default must be in 1..=experts_per_layer",
        });
    }
    if header.reserved != [0, 0] {
        return Err(SlabValidationError::InvalidModelTopology {
            reason: "header reserved words must be zero",
        });
    }
    if layers.len() != header.layer_count as usize {
        return Err(SlabValidationError::DescriptorCountMismatch {
            header_layers: header.layer_count,
            provided: layers.len(),
        });
    }

    let desc_bytes = (layers.len() as u64)
        .checked_mul(LAYER_SUPERSLAB_DESCRIPTOR_SIZE as u64)
        .ok_or(SlabValidationError::MetadataRegionExceedsFile {
            metadata_end: u64::MAX,
            file_len,
        })?;
    let metadata_end = (SUPERSLAB_HEADER_SIZE as u64)
        .checked_add(desc_bytes)
        .ok_or(SlabValidationError::MetadataRegionExceedsFile {
            metadata_end: u64::MAX,
            file_len,
        })?;
    if metadata_end > file_len {
        return Err(SlabValidationError::MetadataRegionExceedsFile {
            metadata_end,
            file_len,
        });
    }

    let raw_table_bytes = u64::from(header.experts_per_layer) * (EXPERT_SUBSLICE_SIZE as u64);
    let aligned_table_bytes = align_up_u64(raw_table_bytes, SUBSLICE_ALIGN_BYTES);
    let ple_bytes = u64::from(header.ple_slot_bytes);

    let mut prev_end: u64 = 0;
    for (idx, l) in layers.iter().enumerate() {
        if l.layer_index != idx as u32 {
            return Err(SlabValidationError::LayerIndexMismatch {
                index: idx,
                got: l.layer_index,
            });
        }
        if l.cold_expert_count > header.experts_per_layer {
            return Err(SlabValidationError::LayerRegionLayoutInvalid {
                layer: idx,
                reason: "cold_expert_count exceeds experts_per_layer",
            });
        }
        if l.layer_offset % SUPERSLAB_ALIGN_BYTES != 0 {
            return Err(SlabValidationError::LayerOffsetUnaligned {
                layer: idx,
                offset: l.layer_offset,
                align: SUPERSLAB_ALIGN_BYTES,
            });
        }
        if l.layer_offset < metadata_end {
            return Err(SlabValidationError::LayerOffsetOverlapsMetadata {
                layer: idx,
                offset: l.layer_offset,
                metadata_end,
            });
        }
        if idx > 0 && l.layer_offset < prev_end {
            return Err(SlabValidationError::LayerUnsortedOrOverlapping {
                prev_layer: idx - 1,
                prev_end,
                layer: idx,
                offset: l.layer_offset,
            });
        }

        let ple_rel = u64::from(l.ple_offset_rel);
        let footer_rel = u64::from(l.footer_offset_rel);
        if ple_rel % SUBSLICE_ALIGN_BYTES != 0 || footer_rel % SUBSLICE_ALIGN_BYTES != 0 {
            return Err(SlabValidationError::LayerRegionLayoutInvalid {
                layer: idx,
                reason: "ple_offset_rel or footer_offset_rel not 64B-aligned",
            });
        }
        if ple_rel < aligned_table_bytes {
            return Err(SlabValidationError::LayerRegionLayoutInvalid {
                layer: idx,
                reason: "ple_offset_rel overlaps ExpertSubSlice table",
            });
        }
        let expected_footer_rel = ple_rel.checked_add(ple_bytes).ok_or(
            SlabValidationError::LayerRegionLayoutInvalid {
                layer: idx,
                reason: "ple_offset_rel + ple_slot_bytes overflow",
            },
        )?;
        if footer_rel < expected_footer_rel {
            return Err(SlabValidationError::LayerRegionLayoutInvalid {
                layer: idx,
                reason: "footer_offset_rel overlaps PleLookupPort slot",
            });
        }
        let expected_span = footer_rel
            .checked_add(DELTANET_FOOTER_SIZE as u64)
            .ok_or(SlabValidationError::LayerRegionLayoutInvalid {
                layer: idx,
                reason: "footer_offset_rel + 64 overflow",
            })?;
        if l.layer_span_bytes != expected_span {
            return Err(SlabValidationError::LayerRegionLayoutInvalid {
                layer: idx,
                reason: "layer_span_bytes != footer_offset_rel + 64",
            });
        }

        let end = l.layer_offset.checked_add(l.layer_span_bytes).ok_or(
            SlabValidationError::LayerOutOfBounds {
                layer: idx,
                offset: l.layer_offset,
                span: l.layer_span_bytes,
                file_len,
            },
        )?;
        if end > file_len {
            return Err(SlabValidationError::LayerOutOfBounds {
                layer: idx,
                offset: l.layer_offset,
                span: l.layer_span_bytes,
                file_len,
            });
        }
        prev_end = end;
    }

    Ok(())
}

/// Validate a single layer's `ExpertSubSlice` table and `DeltaNetFooterSummary` metadata
/// (`expert_id == slot`, valid `quant_format`, non-overlapping regions, and footer `layer_index` match).
pub fn validate_layer_superslab_metadata(
    layer_idx: usize,
    header: &SuperSlabHeader,
    l: &LayerSuperSlabDescriptor,
    layer_bytes: &[u8],
) -> Result<Vec<(u64, u64, usize)>, SlabValidationError> {
    let raw_table_bytes = u64::from(header.experts_per_layer) * (EXPERT_SUBSLICE_SIZE as u64);
    let aligned_table_bytes = align_up_u64(raw_table_bytes, SUBSLICE_ALIGN_BYTES);
    let ple_rel = u64::from(l.ple_offset_rel);

    let mut intervals: Vec<(u64, u64, usize)> = Vec::with_capacity(l.cold_expert_count as usize);
    let mut populated_count: u32 = 0;

    for slot in 0..(header.experts_per_layer as usize) {
        let entry_off = slot * EXPERT_SUBSLICE_SIZE;
        let sub_buf: &[u8; EXPERT_SUBSLICE_SIZE] = layer_bytes
            [entry_off..entry_off + EXPERT_SUBSLICE_SIZE]
            .try_into()
            .expect("exact ExpertSubSlice bytes");
        let sub = ExpertSubSlice::from_le_bytes(sub_buf);

        if sub.expert_id as usize != slot {
            return Err(SlabValidationError::LayerRegionLayoutInvalid {
                layer: layer_idx,
                reason: "ExpertSubSlice expert_id does not match descriptor slot index",
            });
        }

        if !sub.is_cold_populated() {
            continue;
        }
        populated_count += 1;

        if !is_valid_expert_quant_format(sub.quant_format) {
            return Err(SlabValidationError::LayerRegionLayoutInvalid {
                layer: layer_idx,
                reason: "ExpertSubSlice carries unknown quant_format discriminant",
            });
        }

        if (sub.flags & SUBSLICE_FLAG_PERSISTED_MICRO_EXPERT) != 0
            && (l.layer_index + 1 != header.layer_count)
        {
            return Err(
                SlabValidationError::PreAttn40PersistedMicroExpertForbidden {
                    layer: layer_idx,
                    expert_id: sub.expert_id,
                    total_layers: header.layer_count,
                },
            );
        }

        let start_rel = sub.rel_offset_bytes();
        let len_b = sub.len_bytes();
        let end_rel =
            start_rel
                .checked_add(len_b)
                .ok_or(SlabValidationError::SubSliceOutOfRegion {
                    layer: layer_idx,
                    slot,
                    start_rel,
                    end_rel: u64::MAX,
                    ple_offset_rel: ple_rel,
                })?;
        if start_rel < aligned_table_bytes || end_rel > ple_rel {
            return Err(SlabValidationError::SubSliceOutOfRegion {
                layer: layer_idx,
                slot,
                start_rel,
                end_rel,
                ple_offset_rel: ple_rel,
            });
        }
        intervals.push((start_rel, end_rel, slot));
    }

    if populated_count != l.cold_expert_count {
        return Err(SlabValidationError::ColdExpertCountMismatch {
            layer: layer_idx,
            declared: l.cold_expert_count,
            actual: populated_count,
        });
    }

    intervals.sort_unstable_by_key(|&(s, _, _)| s);
    for w in intervals.windows(2) {
        let (_, prev_end_rel, _) = w[0];
        let (cur_start_rel, _, cur_slot) = w[1];
        if cur_start_rel < prev_end_rel {
            return Err(SlabValidationError::SubSliceOverlapping {
                layer: layer_idx,
                slot: cur_slot,
                prev_end_rel,
                start_rel: cur_start_rel,
            });
        }
    }

    let f_off = l.footer_offset_rel as usize;
    let f_buf: &[u8; DELTANET_FOOTER_SIZE] = layer_bytes[f_off..f_off + DELTANET_FOOTER_SIZE]
        .try_into()
        .expect("exact DeltaNetFooterSummary slice");
    let footer = DeltaNetFooterSummary::from_le_bytes(f_buf);
    if footer.footer_magic != DELTANET_FOOTER_MAGIC {
        return Err(SlabValidationError::FooterMagicInvalid {
            layer: layer_idx,
            got: footer.footer_magic,
        });
    }
    if footer.layer_index != l.layer_index {
        return Err(SlabValidationError::LayerRegionLayoutInvalid {
            layer: layer_idx,
            reason: "DeltaNetFooterSummary layer_index mismatch with LayerSuperSlabDescriptor",
        });
    }

    Ok(intervals)
}

/// Full `DHSLAB02` contract-layer audit: SuperSlab bounds, `ExpertSubSlice` `64 B` non-overlap,
/// `Zero-Drift Post-Attn(40) MoE(40)` persisted micro-expert placement, sub-slice CRC32C, and
/// `DeltaNetFooterSummary` `layer_crc32c`.
pub fn validate_superslab_image(
    image: &[u8],
    header: &SuperSlabHeader,
    layers: &[LayerSuperSlabDescriptor],
) -> Result<(), SlabValidationError> {
    validate_superslab_descriptors(image.len() as u64, header, layers)?;

    for (layer_idx, l) in layers.iter().enumerate() {
        let base = l.layer_offset as usize;
        let span = l.layer_span_bytes as usize;
        let layer_bytes = &image[base..base + span];

        let intervals = validate_layer_superslab_metadata(layer_idx, header, l, layer_bytes)?;
        for &(start_rel, end_rel, slot) in &intervals {
            let entry_off = slot * EXPERT_SUBSLICE_SIZE;
            let sub_buf: &[u8; EXPERT_SUBSLICE_SIZE] = layer_bytes
                [entry_off..entry_off + EXPERT_SUBSLICE_SIZE]
                .try_into()
                .expect("exact ExpertSubSlice bytes");
            let sub = ExpertSubSlice::from_le_bytes(sub_buf);
            let actual_sub_crc = crc32c(&layer_bytes[start_rel as usize..end_rel as usize]);
            if actual_sub_crc != sub.sub_crc32c {
                return Err(SlabValidationError::SubSliceCrcMismatch {
                    layer: layer_idx,
                    expert_id: sub.expert_id,
                    expected: sub.sub_crc32c,
                    actual: actual_sub_crc,
                });
            }
        }

        let f_off = l.footer_offset_rel as usize;
        let f_buf: &[u8; DELTANET_FOOTER_SIZE] = layer_bytes[f_off..f_off + DELTANET_FOOTER_SIZE]
            .try_into()
            .expect("exact DeltaNetFooterSummary slice");
        let footer = DeltaNetFooterSummary::from_le_bytes(f_buf);
        let actual_layer_crc = crc32c(&layer_bytes[..f_off + 56]);
        if actual_layer_crc != footer.layer_crc32c {
            return Err(SlabValidationError::LayerCrcMismatch {
                layer: layer_idx,
                expected: footer.layer_crc32c,
                actual: actual_layer_crc,
            });
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn test_dhslab02_wire_struct_sizes() {
        assert_eq!(size_of::<SuperSlabHeader>(), SUPERSLAB_HEADER_SIZE);
        assert_eq!(
            size_of::<LayerSuperSlabDescriptor>(),
            LAYER_SUPERSLAB_DESCRIPTOR_SIZE
        );
        assert_eq!(size_of::<ExpertSubSlice>(), EXPERT_SUBSLICE_SIZE);
        assert_eq!(size_of::<DeltaNetFooterSummary>(), DELTANET_FOOTER_SIZE);
    }

    #[test]
    fn test_superslab_header_roundtrip_and_crc() {
        let hdr = SuperSlabHeader::new(
            40,
            256,
            DEFAULT_PLE_SLOT_BYTES,
            encode_q16(0.97),
            30,
            0x01,
        );
        assert_eq!(&hdr.magic, b"DHSLAB02");
        assert_eq!(hdr.abi_version, 2);
        assert!(hdr.verify_crc32c());
        assert!((hdr.cohesion_f64() - 0.97).abs() < 1e-4);

        let raw = hdr.to_le_bytes();
        let parsed = SuperSlabHeader::from_le_bytes(&raw);
        assert_eq!(hdr, parsed);
        assert!(parsed.verify_crc32c());
        assert_eq!(parsed.layer_activation_bytes(), 8192);

        // Verify custom non-Qwen3.6 dynamic topology (e.g., 24L, d_model=5120, FP16 -> 10240 B/layer)
        let custom_topo = ModelTopologySpec::new(5120, 1536, 2, 6);
        let hdr_custom = SuperSlabHeader::with_topology(
            24,
            128,
            1024 * 1024,
            encode_q16(0.95),
            18,
            0,
            custom_topo,
        );
        assert_eq!(hdr_custom.topology(), custom_topo);
        assert_eq!(hdr_custom.layer_activation_bytes(), 10_240);
        let parsed_custom = SuperSlabHeader::from_le_bytes(&hdr_custom.to_le_bytes());
        assert_eq!(parsed_custom, hdr_custom);
    }

    #[test]
    fn test_superslab_descriptor_and_post_attn40_guard() {
        // 2-layer compact SuperSlab image with 4 experts/layer and 64B PLE slot
        let hdr = SuperSlabHeader::new(2, 4, 64, encode_q16(0.97), 1, 0);
        // Table = 4 * 32 = 128 B (2 * 64B). Payload = 64B at rel 128..192. PLE = 64B at 192..256. Footer = 64B at 256..320.
        let l0 = LayerSuperSlabDescriptor::new(SUPERSLAB_ALIGN_BYTES, 320, 0, 1, 192, 256);
        let l1 = LayerSuperSlabDescriptor::new(SUPERSLAB_ALIGN_BYTES * 2, 320, 1, 1, 192, 256);
        let total_len = (SUPERSLAB_ALIGN_BYTES * 2 + 320) as usize;
        assert!(validate_superslab_descriptors(total_len as u64, &hdr, &[l0, l1]).is_ok());

        // Build full in-memory image & verify post-Attn(40) MoE(last) micro-expert enforcement
        let mut img = vec![0u8; total_len];
        img[0..64].copy_from_slice(&hdr.to_le_bytes());
        img[64..96].copy_from_slice(&l0.to_le_bytes());
        img[96..128].copy_from_slice(&l1.to_le_bytes());

        let payload = [0x5Au8; 64];
        let p_crc = crc32c(&payload);

        for (li, desc) in [l0, l1].iter().enumerate() {
            let base = desc.layer_offset as usize;
            for slot in 0..4u32 {
                let entry = if slot == 0 {
                    // Permitted on final layer (li == 1), forbidden on pre-final layer (li == 0)
                    let flags = if li == 1 {
                        SUBSLICE_FLAG_PERSISTED_MICRO_EXPERT
                    } else {
                        0
                    };
                    ExpertSubSlice::new_cold(2, 1, 0, 16, 64, p_crc, QUANT_FORMAT_VQ_1_65B, flags, 0)
                } else {
                    ExpertSubSlice::hot_vram_placeholder(slot)
                };
                let off = base + (slot as usize) * 32;
                img[off..off + 32].copy_from_slice(&entry.to_le_bytes());
            }
            img[base + 128..base + 192].copy_from_slice(&payload);
            let mut footer =
                DeltaNetFooterSummary::new(1024, li as u32, li == 0, [0xAB; 32], 100, 200);
            img[base + 256..base + 320].copy_from_slice(&footer.to_le_bytes());
            footer.layer_crc32c = crc32c(&img[base..base + 256 + 56]);
            img[base + 256..base + 320].copy_from_slice(&footer.to_le_bytes());
        }

        assert!(validate_superslab_image(&img, &hdr, &[l0, l1]).is_ok());

        // Attempting persisted micro-expert in layer 0 (pre-Attn(last)) MUST fail closed!
        let illegal_sub = ExpertSubSlice::new_cold(
            2,
            1,
            0,
            16,
            64,
            p_crc,
            QUANT_FORMAT_VQ_1_65B,
            SUBSLICE_FLAG_PERSISTED_MICRO_EXPERT,
            0,
        );
        let l0_base = l0.layer_offset as usize;
        img[l0_base..l0_base + 32].copy_from_slice(&illegal_sub.to_le_bytes());
        assert!(matches!(
            validate_superslab_image(&img, &hdr, &[l0, l1]),
            Err(SlabValidationError::PreAttn40PersistedMicroExpertForbidden { layer: 0, .. })
        ));
    }
}
