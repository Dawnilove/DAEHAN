// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Unified `4-bit` (`IQ4_XS` / `Q4_K`) weight quantization contracts, `RopeKind`, `NormKind`,
//! `ColdExpertQ4FfnHeader` (`40` `IQ4_XS` / `37` `Q4_K` uniform slots per `64 MiB` chunk), and
//! `HotWeightsHeader::upcast_v2_to_arch_spec()` (`#![forbid(unsafe_code)]`, `0` OS I/O).

use crate::crypto::crc32c;
use crate::hot_format::{
    AttentionKind, ChatTemplateKind, FfnKind, HotFormatError, HotWeightsHeader, ModelArchSpec,
    ResidualKind, HOT_PAYLOAD_ALIGN,
};

/// Canonical `4-bit` super-block weight width (`256` weights per super-block).
pub const Q4_SUPERBLOCK_WEIGHTS: usize = 256;
/// Byte stride of one `IQ4_XS` super-block (`2 B` `f16` super-scale + `6 B` packed 6-bit sub-scales + `128 B` nibbles = `136 B` = `4.25 bpw`).
pub const IQ4_XS_SUPERBLOCK_BYTES: usize = 136;
/// Byte stride of one `Q4_K` super-block (`4 B` `2xf16` scales/mins + `12 B` packed 6-bit sub-scales/mins + `128 B` nibbles = `144 B` = `4.50 bpw`).
pub const Q4_K_SUPERBLOCK_BYTES: usize = 144;
/// Size of one elastic GPU expert cache sub-arena chunk (`64 MiB = 67,108,864 B`).
pub const Q4_EXPERT_CACHE_CHUNK_BYTES: usize = 67_108_864;
/// Fixed serialized size of [`ColdExpertQ4FfnHeader`] (`64 B`).
pub const COLD_EXPERT_Q4_FFN_HEADER_SIZE: usize = 64;
/// 4-byte wire magic for [`ColdExpertQ4FfnHeader`] (`"Q4FF"`).
pub const COLD_EXPERT_Q4_FFN_MAGIC: [u8; 4] = *b"Q4FF";
/// Exact canonical `Qwen4`/`Qwen3.6` (`H=2048, I=512`) `IQ4_XS` cold-expert payload size (`1,677,376 B` = `1.600 MiB`).
pub const IQ4_XS_CANONICAL_2048_512_EXPERT_BYTES: usize = 1_677_376;
/// Exact canonical `Qwen4`/`Qwen3.6` (`H=2048, I=512`) `Q4_K` cold-expert payload size (`64 B` header + `1,769,472 B` blocks + `6,144 B` scales = `1,775,680 B`, `37` slots/chunk).
pub const Q4_K_CANONICAL_2048_512_EXPERT_BYTES: usize = 1_775_680;
/// Uniform `IQ4_XS` (`2048x512`) expert slots packed per `64 MiB` `GpuVqExpertCache` chunk (`67,108,864 / 1,677,376 = 40`).
pub const IQ4_XS_SLOTS_PER_64MIB_CHUNK: usize = 40;
/// Uniform `Q4_K` (`2048x512`) expert slots packed per `64 MiB` `GpuVqExpertCache` chunk (`67,108,864 / 1,775,680 = 37`).
pub const Q4_K_SLOTS_PER_64MIB_CHUNK: usize = 37;

/// Canonical 16-centroid integer lookup table for `IQ4_XS` / `IQ4_NL` (`0` floating-point GPU/CPU drift).
pub const IQ4_XS_LUT_CENTROIDS_I8: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Single-path unified `4-bit` weight quantization & compact structural tensor encoding.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WeightQuantKind {
    /// Unified `4.25 bpw` non-linear 16-centroid LUT super-block (`136 B / 256 weights`).
    Iq4Xs = 1,
    /// Unified `4.50 bpw` K-quant linear super-block (`144 B / 256 weights`).
    Q4K = 2,
    /// Compact structural symmetric `i8` + `f32` row scale (`MoeRouterGate`, `DHSLEEP1`).
    I8RowScale = 3,
    /// Compact IEEE-754 `f16` (`GQA` KV cache, per-row auxiliary scales).
    F16 = 4,
    /// IEEE-754 `f32` (norms, RoPE tables, `GatedDeltaNet` `A/B/conv` vectors).
    F32 = 5,
}

impl WeightQuantKind {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Iq4Xs),
            2 => Some(Self::Q4K),
            3 => Some(Self::I8RowScale),
            4 => Some(Self::F16),
            5 => Some(Self::F32),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Iq4Xs => "Iq4Xs",
            Self::Q4K => "Q4K",
            Self::I8RowScale => "I8RowScale",
            Self::F16 => "F16",
            Self::F32 => "F32",
        }
    }

    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "Iq4Xs" | "IQ4_XS" | "iq4_xs" => Some(Self::Iq4Xs),
            "Q4K" | "Q4_K" | "q4_k" => Some(Self::Q4K),
            "I8RowScale" | "i8_row_scale" => Some(Self::I8RowScale),
            "F16" | "f16" => Some(Self::F16),
            "F32" | "f32" => Some(Self::F32),
            _ => None,
        }
    }

    /// True if this format belongs to the unified `256`-weight `4-bit` super-block family.
    #[must_use]
    pub const fn is_unified_4bit(self) -> bool {
        matches!(self, Self::Iq4Xs | Self::Q4K)
    }

    /// Nominal bits-per-weight scaled by `100` (`425` = `4.25 bpw`, `450` = `4.50 bpw`).
    #[must_use]
    pub const fn bits_per_weight_x100(self) -> u32 {
        match self {
            Self::Iq4Xs => 425,
            Self::Q4K => 450,
            Self::I8RowScale => 800,
            Self::F16 => 1600,
            Self::F32 => 3200,
        }
    }

    /// Super-block byte stride for unified `4-bit` formats (`Some(136)` or `Some(144)`).
    #[must_use]
    pub const fn superblock_bytes(self) -> Option<usize> {
        match self {
            Self::Iq4Xs => Some(IQ4_XS_SUPERBLOCK_BYTES),
            Self::Q4K => Some(Q4_K_SUPERBLOCK_BYTES),
            Self::I8RowScale | Self::F16 | Self::F32 => None,
        }
    }

    /// Checked `(data_bytes, scale_bytes)` for a 2D `[rows, cols]` matrix encoded in `self`.
    #[must_use]
    pub const fn matrix_data_and_scale_bytes(self, rows: u32, cols: u32) -> Option<(u64, u64)> {
        if rows == 0 || cols == 0 {
            return None;
        }
        let r = rows as u64;
        let c = cols as u64;
        match self {
            Self::Iq4Xs | Self::Q4K => {
                if c % (Q4_SUPERBLOCK_WEIGHTS as u64) != 0 {
                    return None;
                }
                let blocks_per_row = c / (Q4_SUPERBLOCK_WEIGHTS as u64);
                let sb_bytes = match self {
                    Self::Iq4Xs => IQ4_XS_SUPERBLOCK_BYTES as u64,
                    Self::Q4K => Q4_K_SUPERBLOCK_BYTES as u64,
                    _ => unreachable!(),
                };
                let Some(row_bytes) = blocks_per_row.checked_mul(sb_bytes) else {
                    return None;
                };
                let Some(total) = r.checked_mul(row_bytes) else {
                    return None;
                };
                Some((total, 0))
            }
            Self::I8RowScale => {
                if c < 4 || c % 4 != 0 {
                    return None;
                }
                let Some(data) = r.checked_mul(c) else {
                    return None;
                };
                let Some(scales) = r.checked_mul(4) else {
                    return None;
                };
                Some((data, scales))
            }
            Self::F16 => {
                let Some(elems) = r.checked_mul(c) else {
                    return None;
                };
                let Some(data) = elems.checked_mul(2) else {
                    return None;
                };
                Some((data, 0))
            }
            Self::F32 => {
                let Some(elems) = r.checked_mul(c) else {
                    return None;
                };
                let Some(data) = elems.checked_mul(4) else {
                    return None;
                };
                Some((data, 0))
            }
        }
    }

    /// Canonical `64 B`-aligned SwiGLU expert byte footprint (`gate[I,H] + up[I,H] + down[H,I]` +
    /// `64 B` [`ColdExpertQ4FfnHeader`] + `FP16` per-row calibration scales `(2*I + H)*2 B`).
    #[must_use]
    pub fn canonical_moe_expert_bytes(self, hidden_dim: u32, intermediate_dim: u32) -> Option<u64> {
        let hdr = ColdExpertQ4FfnHeader::canonical_layout(hidden_dim, intermediate_dim, self).ok()?;
        Some(u64::from(hdr.total_payload_bytes))
    }

    /// Uniform routed-expert slots that fit inside one `64 MiB` `GpuVqExpertCache` chunk.
    #[must_use]
    pub fn slots_per_64mib_chunk(self, hidden_dim: u32, intermediate_dim: u32) -> usize {
        let Some(exp_bytes) = self.canonical_moe_expert_bytes(hidden_dim, intermediate_dim) else {
            return 0;
        };
        if exp_bytes == 0 {
            return 0;
        }
        ((Q4_EXPERT_CACHE_CHUNK_BYTES as u64) / exp_bytes) as usize
    }
}

/// Rotary position embedding topology across composable decoder families.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RopeKind {
    Standard1D = 1,
    MultimodalMRope = 2,
    PartialRotary = 3,
    YarnScaled = 4,
    None = 5,
}

impl RopeKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard1D => "Standard1D",
            Self::MultimodalMRope => "MultimodalMRope",
            Self::PartialRotary => "PartialRotary",
            Self::YarnScaled => "YarnScaled",
            Self::None => "None",
        }
    }

    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "Standard1D" => Some(Self::Standard1D),
            "MultimodalMRope" => Some(Self::MultimodalMRope),
            "PartialRotary" => Some(Self::PartialRotary),
            "YarnScaled" => Some(Self::YarnScaled),
            "None" => Some(Self::None),
            _ => None,
        }
    }
}

/// Layer normalization operator variant across composable decoder families.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NormKind {
    RmsNorm = 1,
    GemmaZeroCenteredRmsNorm = 2,
    LayerNorm = 3,
}

impl NormKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RmsNorm => "RmsNorm",
            Self::GemmaZeroCenteredRmsNorm => "GemmaZeroCenteredRmsNorm",
            Self::LayerNorm => "LayerNorm",
        }
    }

    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim() {
            "RmsNorm" => Some(Self::RmsNorm),
            "GemmaZeroCenteredRmsNorm" => Some(Self::GemmaZeroCenteredRmsNorm),
            "LayerNorm" => Some(Self::LayerNorm),
            _ => None,
        }
    }
}

#[inline]
const fn align_up_u32(val: u32, align: u32) -> Option<u32> {
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

/// 64-byte little-endian unified `4-bit` (`IQ4_XS` / `Q4_K`) cold-expert SwiGLU FFN header
/// embedded at byte `0` of a `DHSLAB02` `ExpertSubSlice` (`"Q4FF"`, `#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColdExpertQ4FfnHeader {
    pub magic: [u8; 4],
    pub quant_kind: u8,
    pub flags: u8,
    pub _pad0: u16,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub gate_blocks_offset: u32,
    pub up_blocks_offset: u32,
    pub down_blocks_offset: u32,
    pub gate_row_scales_f16_offset: u32,
    pub up_row_scales_f16_offset: u32,
    pub down_row_scales_f16_offset: u32,
    pub total_payload_bytes: u32,
    pub header_crc32c: u32,
    pub reserved: [u32; 2],
}

impl ColdExpertQ4FfnHeader {
    /// Compute canonical `64 B`-aligned offsets for a unified `4-bit` (`Iq4Xs` or `Q4K`) SwiGLU expert.
    pub fn canonical_layout(
        hidden_dim: u32,
        intermediate_dim: u32,
        quant: WeightQuantKind,
    ) -> Result<Self, HotFormatError> {
        if !quant.is_unified_4bit() {
            return Err(HotFormatError::InvalidTopology {
                reason: "ColdExpertQ4FfnHeader requires unified 4-bit Iq4Xs or Q4K quant",
            });
        }
        if hidden_dim == 0
            || intermediate_dim == 0
            || (hidden_dim as usize) % Q4_SUPERBLOCK_WEIGHTS != 0
            || (intermediate_dim as usize) % Q4_SUPERBLOCK_WEIGHTS != 0
        {
            return Err(HotFormatError::InvalidTopology {
                reason: "4-bit expert hidden_dim and intermediate_dim must be non-zero multiples of 256",
            });
        }
        let align = HOT_PAYLOAD_ALIGN as u32;
        let (gate_bytes_u64, _) = quant
            .matrix_data_and_scale_bytes(intermediate_dim, hidden_dim)
            .ok_or(HotFormatError::ArithmeticOverflow)?;
        let (down_bytes_u64, _) = quant
            .matrix_data_and_scale_bytes(hidden_dim, intermediate_dim)
            .ok_or(HotFormatError::ArithmeticOverflow)?;
        let gate_bytes =
            u32::try_from(gate_bytes_u64).map_err(|_| HotFormatError::ArithmeticOverflow)?;
        let down_bytes =
            u32::try_from(down_bytes_u64).map_err(|_| HotFormatError::ArithmeticOverflow)?;

        let gate_scales_f16_bytes = intermediate_dim
            .checked_mul(2)
            .ok_or(HotFormatError::ArithmeticOverflow)?;
        let down_scales_f16_bytes = hidden_dim
            .checked_mul(2)
            .ok_or(HotFormatError::ArithmeticOverflow)?;

        let mut cursor = COLD_EXPERT_Q4_FFN_HEADER_SIZE as u32;
        let gate_blocks_offset = cursor;
        cursor = align_up_u32(
            cursor
                .checked_add(gate_bytes)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
            align,
        )
        .ok_or(HotFormatError::ArithmeticOverflow)?;

        let up_blocks_offset = cursor;
        cursor = align_up_u32(
            cursor
                .checked_add(gate_bytes)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
            align,
        )
        .ok_or(HotFormatError::ArithmeticOverflow)?;

        let down_blocks_offset = cursor;
        cursor = align_up_u32(
            cursor
                .checked_add(down_bytes)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
            align,
        )
        .ok_or(HotFormatError::ArithmeticOverflow)?;

        let gate_row_scales_f16_offset = cursor;
        cursor = align_up_u32(
            cursor
                .checked_add(gate_scales_f16_bytes)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
            align,
        )
        .ok_or(HotFormatError::ArithmeticOverflow)?;

        let up_row_scales_f16_offset = cursor;
        cursor = align_up_u32(
            cursor
                .checked_add(gate_scales_f16_bytes)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
            align,
        )
        .ok_or(HotFormatError::ArithmeticOverflow)?;

        let down_row_scales_f16_offset = cursor;
        let total_payload_bytes = align_up_u32(
            cursor
                .checked_add(down_scales_f16_bytes)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
            align,
        )
        .ok_or(HotFormatError::ArithmeticOverflow)?;

        let mut hdr = Self {
            magic: COLD_EXPERT_Q4_FFN_MAGIC,
            quant_kind: quant.as_u8(),
            flags: 0,
            _pad0: 0,
            hidden_dim,
            intermediate_dim,
            gate_blocks_offset,
            up_blocks_offset,
            down_blocks_offset,
            gate_row_scales_f16_offset,
            up_row_scales_f16_offset,
            down_row_scales_f16_offset,
            total_payload_bytes,
            header_crc32c: 0,
            reserved: [0u32; 2],
        };
        hdr.header_crc32c = hdr.compute_crc32c();
        Ok(hdr)
    }

    #[must_use]
    pub const fn weight_quant_kind(&self) -> Option<WeightQuantKind> {
        match WeightQuantKind::from_u8(self.quant_kind) {
            Some(q) if q.is_unified_4bit() => Some(q),
            _ => None,
        }
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; COLD_EXPERT_Q4_FFN_HEADER_SIZE] {
        let mut buf = [0u8; COLD_EXPERT_Q4_FFN_HEADER_SIZE];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4] = self.quant_kind;
        buf[5] = self.flags;
        buf[6..8].copy_from_slice(&self._pad0.to_le_bytes());
        buf[8..12].copy_from_slice(&self.hidden_dim.to_le_bytes());
        buf[12..16].copy_from_slice(&self.intermediate_dim.to_le_bytes());
        buf[16..20].copy_from_slice(&self.gate_blocks_offset.to_le_bytes());
        buf[20..24].copy_from_slice(&self.up_blocks_offset.to_le_bytes());
        buf[24..28].copy_from_slice(&self.down_blocks_offset.to_le_bytes());
        buf[28..32].copy_from_slice(&self.gate_row_scales_f16_offset.to_le_bytes());
        buf[32..36].copy_from_slice(&self.up_row_scales_f16_offset.to_le_bytes());
        buf[36..40].copy_from_slice(&self.down_row_scales_f16_offset.to_le_bytes());
        buf[40..44].copy_from_slice(&self.total_payload_bytes.to_le_bytes());
        buf[44..48].copy_from_slice(&self.reserved[0].to_le_bytes());
        buf[48..52].copy_from_slice(&self.reserved[1].to_le_bytes());
        buf[52..56].copy_from_slice(&self.header_crc32c.to_le_bytes());
        buf[56..64].copy_from_slice(&0u64.to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; COLD_EXPERT_Q4_FFN_HEADER_SIZE]) -> Self {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&buf[0..4]);
        Self {
            magic,
            quant_kind: buf[4],
            flags: buf[5],
            _pad0: u16::from_le_bytes([buf[6], buf[7]]),
            hidden_dim: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            intermediate_dim: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            gate_blocks_offset: u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
            up_blocks_offset: u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]),
            down_blocks_offset: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            gate_row_scales_f16_offset: u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
            up_row_scales_f16_offset: u32::from_le_bytes([buf[32], buf[33], buf[34], buf[35]]),
            down_row_scales_f16_offset: u32::from_le_bytes([buf[36], buf[37], buf[38], buf[39]]),
            total_payload_bytes: u32::from_le_bytes([buf[40], buf[41], buf[42], buf[43]]),
            reserved: [
                u32::from_le_bytes([buf[44], buf[45], buf[46], buf[47]]),
                u32::from_le_bytes([buf[48], buf[49], buf[50], buf[51]]),
            ],
            header_crc32c: u32::from_le_bytes([buf[52], buf[53], buf[54], buf[55]]),
        }
    }

    #[must_use]
    pub fn compute_crc32c(&self) -> u32 {
        let bytes = self.to_le_bytes();
        crc32c(&bytes[0..52])
    }

    #[must_use]
    pub fn verify_crc32c(&self) -> bool {
        self.header_crc32c == self.compute_crc32c()
    }
}

/// Fail-closed validation of a `Q4FF` unified `4-bit` cold-expert payload slice.
pub fn validate_cold_expert_q4_ffn_slice(
    slice: &[u8],
    expected_hidden_dim: u32,
    expected_intermediate_dim: u32,
) -> Result<ColdExpertQ4FfnHeader, HotFormatError> {
    if slice.len() < COLD_EXPERT_Q4_FFN_HEADER_SIZE {
        return Err(HotFormatError::ImageTooSmall {
            expected: COLD_EXPERT_Q4_FFN_HEADER_SIZE,
            actual: slice.len(),
        });
    }
    let mut hdr_bytes = [0u8; COLD_EXPERT_Q4_FFN_HEADER_SIZE];
    hdr_bytes.copy_from_slice(&slice[0..COLD_EXPERT_Q4_FFN_HEADER_SIZE]);
    if hdr_bytes[56..64] != [0u8; 8] {
        return Err(HotFormatError::InvalidTopology {
            reason: "ColdExpertQ4FfnHeader tail padding must be zero",
        });
    }
    let hdr = ColdExpertQ4FfnHeader::from_le_bytes(&hdr_bytes);
    if hdr.magic != COLD_EXPERT_Q4_FFN_MAGIC {
        return Err(HotFormatError::InvalidMagic);
    }
    let computed_crc = hdr.compute_crc32c();
    if hdr.header_crc32c != computed_crc {
        return Err(HotFormatError::HeaderCrcMismatch {
            expected: hdr.header_crc32c,
            actual: computed_crc,
        });
    }
    let quant = hdr
        .weight_quant_kind()
        .ok_or(HotFormatError::InvalidTopology {
            reason: "ColdExpertQ4FfnHeader carries unknown 4-bit WeightQuantKind",
        })?;
    if hdr.hidden_dim != expected_hidden_dim || hdr.intermediate_dim != expected_intermediate_dim {
        return Err(HotFormatError::InvalidTopology {
            reason: "ColdExpertQ4FfnHeader dimensions mismatch SuperSlab topology",
        });
    }
    let canonical = ColdExpertQ4FfnHeader::canonical_layout(
        expected_hidden_dim,
        expected_intermediate_dim,
        quant,
    )?;
    if hdr != canonical {
        return Err(HotFormatError::InvalidTopology {
            reason: "ColdExpertQ4FfnHeader offsets deviate from canonical 64B-aligned layout",
        });
    }
    if slice.len() < hdr.total_payload_bytes as usize {
        return Err(HotFormatError::ImageTooSmall {
            expected: hdr.total_payload_bytes as usize,
            actual: slice.len(),
        });
    }
    Ok(hdr)
}

impl HotWeightsHeader {
    /// Upcast a legacy `DHHOT002` `abi_version = 2` (or sidecar-less `v3`) [`HotWeightsHeader`]
    /// into a canonical validated [`ModelArchSpec`].
    #[must_use]
    pub fn upcast_v2_to_arch_spec(&self) -> ModelArchSpec {
        let layer_attention: Vec<AttentionKind> = (0..self.num_layers)
            .map(|l| {
                if self.is_deltanet_layer(l) {
                    AttentionKind::GatedDeltaNet
                } else {
                    AttentionKind::Gqa
                }
            })
            .collect();
        let (ffn_kind, experts_per_layer, active_top_k) = if self.experts_per_layer > 0 {
            (FfnKind::SparseMoe, self.experts_per_layer, self.active_top_k)
        } else {
            (FfnKind::DenseSwiGlu, 0, 0)
        };
        let arch_name = if self.experts_per_layer == 256 && self.num_layers == 40 {
            "Qwen3.6-35B-A3B".to_owned()
        } else if self.experts_per_layer > 0 {
            format!(
                "UpcastV2-MoE-{}L-{}E",
                self.num_layers, self.experts_per_layer
            )
        } else {
            format!("UpcastV2-Dense-{}L", self.num_layers)
        };
        ModelArchSpec {
            arch_name,
            num_layers: self.num_layers,
            hidden_dim: self.hidden_dim,
            intermediate_dim: self.intermediate_dim,
            vocab_size: self.vocab_size,
            layer_attention,
            residual_kind: ResidualKind::Standard,
            hc_count: 1,
            hc_lowrank: 0,
            ffn_kind,
            experts_per_layer,
            active_top_k,
            has_ple: false,
            ple_layer_indices: Vec::new(),
            qsa_indexer_budget: 0,
            qsa_compress_ratio: 0,
            mtp_num_layers: 0,
            chat_template: ChatTemplateKind::Qwen,
            gemma_rms_norm_offset: false,
            deltanet_output_gate_sigmoid: false,
        }
    }
}

impl ModelArchSpec {
    /// Construct a composable `DeepSeek2` Multi-head Latent Attention (`AttentionKind::Mla`) MoE spec.
    #[must_use]
    pub fn deepseek2_mla_moe(
        arch_name: impl Into<String>,
        num_layers: u16,
        hidden_dim: u32,
        intermediate_dim: u32,
        vocab_size: u32,
        experts_per_layer: u16,
        active_top_k: u16,
    ) -> Self {
        Self {
            arch_name: arch_name.into(),
            num_layers,
            hidden_dim,
            intermediate_dim,
            vocab_size,
            layer_attention: vec![AttentionKind::Mla; usize::from(num_layers)],
            residual_kind: ResidualKind::Standard,
            hc_count: 1,
            hc_lowrank: 0,
            ffn_kind: FfnKind::SparseMoe,
            experts_per_layer,
            active_top_k,
            has_ple: false,
            ple_layer_indices: Vec::new(),
            qsa_indexer_budget: 0,
            qsa_compress_ratio: 0,
            mtp_num_layers: 0,
            chat_template: ChatTemplateKind::ChatMl,
            gemma_rms_norm_offset: false,
            deltanet_output_gate_sigmoid: false,
        }
    }

    #[must_use]
    pub const fn norm_kind(&self) -> NormKind {
        if self.gemma_rms_norm_offset {
            NormKind::GemmaZeroCenteredRmsNorm
        } else {
            NormKind::RmsNorm
        }
    }

    #[must_use]
    pub fn rope_kind(&self) -> RopeKind {
        if self
            .layer_attention
            .iter()
            .any(|&a| a == AttentionKind::Mla)
        {
            return RopeKind::PartialRotary;
        }
        if matches!(self.chat_template, ChatTemplateKind::Qwen)
            && self
                .layer_attention
                .iter()
                .any(|&a| a == AttentionKind::GatedDeltaNet)
        {
            return RopeKind::MultimodalMRope;
        }
        RopeKind::Standard1D
    }

    #[must_use]
    pub const fn default_w4_trunk_quant(&self) -> WeightQuantKind {
        WeightQuantKind::Iq4Xs
    }

    #[must_use]
    pub const fn default_expert_quant(&self) -> WeightQuantKind {
        WeightQuantKind::Iq4Xs
    }

    #[must_use]
    pub fn expert_slots_per_64mib_chunk(&self, quant: WeightQuantKind) -> usize {
        if self.ffn_kind != FfnKind::SparseMoe {
            return 0;
        }
        quant.slots_per_64mib_chunk(self.hidden_dim, self.intermediate_dim)
    }

    #[must_use]
    pub const fn total_routed_experts(&self) -> usize {
        if matches!(self.ffn_kind, FfnKind::SparseMoe) {
            (self.num_layers as usize) * (self.experts_per_layer as usize)
        } else {
            0
        }
    }

    /// Analytical `W4` GPU trunk + recurrent/KV state + GPU LoRA/scratch VRAM footprint estimate in MiB.
    #[must_use]
    pub fn estimate_w4_resident_trunk_vram_mib(&self, quant: WeightQuantKind) -> u64 {
        let bpw_bits = u64::from(quant.bits_per_weight_x100());
        let h = u64::from(self.hidden_dim);
        let inter = u64::from(self.intermediate_dim);
        let v = u64::from(self.vocab_size);
        let layers = u64::from(self.num_layers);

        let mut trunk_params: u64 = 0;
        for &attn in &self.layer_attention {
            let attn_params = match attn {
                AttentionKind::GatedDeltaNet => 8 * h * h,
                AttentionKind::Gqa | AttentionKind::Qsa => 7 * h * h,
                AttentionKind::Mla => 6 * h * h,
            };
            trunk_params = trunk_params.saturating_add(attn_params);
        }

        if matches!(self.residual_kind, ResidualKind::HyperConnection4) {
            let hc_flat = h.saturating_mul(u64::from(self.hc_count.max(1)));
            let lr = u64::from(self.hc_lowrank.max(256));
            trunk_params = trunk_params.saturating_add(layers.saturating_mul(4 * hc_flat * lr));
        }

        match self.ffn_kind {
            FfnKind::DenseSwiGlu | FfnKind::DenseGeGlu => {
                trunk_params = trunk_params.saturating_add(layers.saturating_mul(3 * h * inter));
            }
            FfnKind::SparseMoe => {
                let static_hot = u64::from((self.experts_per_layer / 8).min(16));
                let hot_moe_experts = (1 + static_hot).saturating_mul(3 * h * inter);
                let router_equiv = 2 * h * u64::from(self.experts_per_layer);
                trunk_params = trunk_params.saturating_add(
                    layers.saturating_mul(hot_moe_experts.saturating_add(router_equiv)),
                );
            }
        }

        trunk_params = trunk_params.saturating_add(v.saturating_mul(h));
        if self.mtp_num_layers > 0 {
            trunk_params =
                trunk_params.saturating_add(u64::from(self.mtp_num_layers) * 22 * h * h);
        }

        let weight_bytes = trunk_params.saturating_mul(bpw_bits) / 800;

        let deltanet_layers = self
            .layer_attention
            .iter()
            .filter(|&&a| a == AttentionKind::GatedDeltaNet)
            .count() as u64;
        let gqa_layers = layers.saturating_sub(deltanet_layers);
        let state_mib = deltanet_layers
            .saturating_mul(9)
            .saturating_add(gqa_layers.saturating_mul(4))
            .saturating_add(if self.has_ple { 24 } else { 0 })
            .saturating_add(65);

        let weight_mib = weight_bytes.div_ceil(1024 * 1024);
        weight_mib.saturating_add(state_mib)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unified_4bit_geometry_and_40_slots_per_64mib_chunk() {
        let iq4 = WeightQuantKind::Iq4Xs;
        assert!(iq4.is_unified_4bit());
        assert_eq!(iq4.bits_per_weight_x100(), 425);
        assert_eq!(
            iq4.canonical_moe_expert_bytes(2048, 512),
            Some(IQ4_XS_CANONICAL_2048_512_EXPERT_BYTES as u64)
        );
        assert_eq!(
            iq4.slots_per_64mib_chunk(2048, 512),
            IQ4_XS_SLOTS_PER_64MIB_CHUNK
        );
        assert_eq!(IQ4_XS_SLOTS_PER_64MIB_CHUNK, 40);

        let q4k = WeightQuantKind::Q4K;
        assert!(q4k.is_unified_4bit());
        assert_eq!(q4k.bits_per_weight_x100(), 450);
        assert_eq!(
            q4k.canonical_moe_expert_bytes(2048, 512),
            Some(Q4_K_CANONICAL_2048_512_EXPERT_BYTES as u64)
        );
        assert_eq!(
            q4k.slots_per_64mib_chunk(2048, 512),
            Q4_K_SLOTS_PER_64MIB_CHUNK
        );
        assert_eq!(Q4_K_SLOTS_PER_64MIB_CHUNK, 37);

        let hdr = ColdExpertQ4FfnHeader::canonical_layout(2048, 512, WeightQuantKind::Iq4Xs)
            .expect("canonical Q4FF layout");
        assert!(hdr.verify_crc32c());
        assert_eq!(
            hdr.total_payload_bytes as usize,
            IQ4_XS_CANONICAL_2048_512_EXPERT_BYTES
        );
        let mut fake_slice = vec![0u8; hdr.total_payload_bytes as usize];
        fake_slice[0..64].copy_from_slice(&hdr.to_le_bytes());
        let validated =
            validate_cold_expert_q4_ffn_slice(&fake_slice, 2048, 512).expect("valid Q4FF slice");
        assert_eq!(validated, hdr);
    }

    #[test]
    fn test_upcast_v2_to_arch_spec_and_mla_rope_norm() {
        let hdr = HotWeightsHeader::new(
            248_320, 40, 4, 2048, 512, 16, 2, 128, 64, 16, 32, 128, 4, 256, 8, 1_000_000.0, 1, 12,
        );
        let spec = hdr.upcast_v2_to_arch_spec();
        spec.validate().expect("upcast v2 spec valid");
        assert_eq!(spec.arch_name, "Qwen3.6-35B-A3B");
        assert_eq!(
            spec.attention_kind_for_layer(0),
            Some(AttentionKind::GatedDeltaNet)
        );
        assert_eq!(spec.attention_kind_for_layer(3), Some(AttentionKind::Gqa));
        assert_eq!(spec.norm_kind(), NormKind::RmsNorm);
        assert_eq!(spec.rope_kind(), RopeKind::MultimodalMRope);
        assert_eq!(
            spec.expert_slots_per_64mib_chunk(WeightQuantKind::Iq4Xs),
            40
        );

        let q4 = ModelArchSpec::qwen4_35b_a3b();
        assert_eq!(q4.norm_kind(), NormKind::GemmaZeroCenteredRmsNorm);
        assert_eq!(q4.rope_kind(), RopeKind::MultimodalMRope);

        let ds =
            ModelArchSpec::deepseek2_mla_moe("DeepSeek-V2-Lite", 27, 2048, 1408, 102_400, 64, 6);
        ds.validate().expect("deepseek2 mla valid");
        assert_eq!(ds.attention_kind_for_layer(0), Some(AttentionKind::Mla));
        assert_eq!(ds.rope_kind(), RopeKind::PartialRotary);
    }
}
