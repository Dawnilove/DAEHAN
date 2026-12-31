// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Canonical `.saebyeok-hot` (`DHHOT002`) GPU-resident + host-tail `TokenEmbed` weight wire schema
//! and `ColdExpertVqFfnHeader` (`VQFF`) layout inside `DHSLAB02` `ExpertSubSlice`
//! (`0` unsafe, `0` OS I/O, `0` external crates).

use core::fmt;
use std::collections::BTreeSet;

use crate::crypto::{crc32c, crc32c_update};
use crate::tensor_table_common::{
    intervals_are_disjoint, validate_tensor_payload_and_scale_spans, TensorSpanFailure,
};

mod arch_model;
pub use arch_model::{
    AttentionKind, ChatTemplateKind, FfnKind, ModelArchSpec, ResidualKind,
};

/// 8-byte file magic for `.saebyeok-hot` (`DHHOT002`) hot-cortex weight images.
pub const SAEBYEOK_HOT_MAGIC: [u8; 8] = *b"DHHOT002";
/// Canonical `.saebyeok-hot` ABI version (`2`, `Qwen3.6` baseline — 100% backward-compatible).
pub const SAEBYEOK_HOT_ABI_VERSION: u32 = 2;
/// Extended composable `.saebyeok-hot` ABI version (`3`, adds `HC4`, `QSA`, `DenseFfn`, `PLE`
/// small projections, and `1L MTP` roles via [`HotTensorRoleExt`] / [`HotTensorRoleV3`]).
pub const SAEBYEOK_HOT_ABI_VERSION_V3: u32 = 3;
/// Fixed serialized size of [`HotWeightsHeader`] in bytes.
pub const HOT_WEIGHTS_HEADER_SIZE: usize = 64;
/// Fixed serialized size of [`HotTensorDescriptor`] in bytes.
pub const HOT_TENSOR_DESCRIPTOR_SIZE: usize = 64;
/// Required `64 B` payload alignment for `.saebyeok-hot` tensor data and scales.
pub const HOT_PAYLOAD_ALIGN: usize = 64;
/// Fixed serialized size of [`ColdExpertVqFfnHeader`] in bytes.
pub const COLD_EXPERT_VQ_FFN_HEADER_SIZE: usize = 64;
/// 4-byte magic for [`ColdExpertVqFfnHeader`] inside a `DHSLAB02` `ExpertSubSlice`.
pub const COLD_EXPERT_VQ_FFN_MAGIC: [u8; 4] = *b"VQFF";
/// Sentinel `layer_idx` for global (non-layer-scoped) hot tensors.
pub const HOT_LAYER_GLOBAL: u16 = 0xFFFF;
/// Codebook byte length for `1.65-bit` 64-entry VQ-LUT (`64 x i8`).
pub const VQ165_CODEBOOK_BYTES: u64 = 64;
/// Hard ceiling on causal depthwise `Conv1D` kernel width inside `GatedDeltaNet` layers.
pub const MAX_CONV_KERNEL_DIM: u16 = 16;

const VQ165_BLOCK_WEIGHTS_U64: u64 = 256;
const VQ165_BLOCK_BYTES_U64: u64 = 192;

#[inline]
const fn vq165_packed_row_bytes_u64(cols: u32) -> Option<u64> {
    let blocks = (cols as u64).div_ceil(VQ165_BLOCK_WEIGHTS_U64);
    blocks.checked_mul(VQ165_BLOCK_BYTES_U64)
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

/// Compute the canonical `CRC32C` over a [`HotTensorDescriptor`]'s `data` bytes
/// chained with its optional `scale` bytes.
#[must_use]
pub fn compute_hot_tensor_payload_crc32c(data: &[u8], scales: &[u8]) -> u32 {
    crc32c_update(crc32c(data), scales)
}

/// Compute the exact end byte offset in a `.saebyeok-hot` (`DHHOT002`) image that must be uploaded
/// into GPU VRAM `weights_buf` (excluding host-only [`HotTensorRole::TokenEmbed`] placed at the tail).
#[must_use]
pub fn compute_hot_gpu_upload_end(meta_end: u64, descriptors: &[HotTensorDescriptor]) -> u64 {
    let mut end = meta_end;
    for desc in descriptors {
        if desc.role_enum() == Some(HotTensorRole::TokenEmbed) {
            continue;
        }
        let d_end = desc.data_offset.saturating_add(desc.data_len);
        if d_end > end {
            end = d_end;
        }
        if desc.scale_len > 0 {
            let s_end = desc.scale_offset.saturating_add(desc.scale_len);
            if s_end > end {
                end = s_end;
            }
        }
    }
    end
}

/// Semantic role of a tensor stored in a `.saebyeok-hot` (`DHHOT002`) image.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HotTensorRole {
    TokenEmbed = 1,
    FinalNorm = 2,
    LmHead = 3,
    LayerAttnNorm = 10,
    LayerPostAttnNorm = 11,
    GqaQProj = 20,
    GqaKProj = 21,
    GqaVProj = 22,
    GqaOProj = 23,
    GqaQGateProj = 24,
    GqaQNorm = 25,
    GqaKNorm = 26,
    DeltaInProjQkv = 30,
    DeltaConv1d = 31,
    DeltaInProjZ = 32,
    DeltaInProjB = 33,
    DeltaInProjA = 34,
    DeltaALog = 35,
    DeltaDtBias = 36,
    DeltaGatedNorm = 37,
    DeltaOutProj = 38,
    MoeRouterGate = 40,
    SharedExpertGate = 41,
    SharedExpertUp = 42,
    SharedExpertDown = 43,
    SharedExpertScalarGate = 44,
    HotExpertGate = 50,
    HotExpertUp = 51,
    HotExpertDown = 52,
}

impl HotTensorRole {
    /// Decode a wire `u16` tag into a [`HotTensorRole`].
    #[must_use]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::TokenEmbed),
            2 => Some(Self::FinalNorm),
            3 => Some(Self::LmHead),
            10 => Some(Self::LayerAttnNorm),
            11 => Some(Self::LayerPostAttnNorm),
            20 => Some(Self::GqaQProj),
            21 => Some(Self::GqaKProj),
            22 => Some(Self::GqaVProj),
            23 => Some(Self::GqaOProj),
            24 => Some(Self::GqaQGateProj),
            25 => Some(Self::GqaQNorm),
            26 => Some(Self::GqaKNorm),
            30 => Some(Self::DeltaInProjQkv),
            31 => Some(Self::DeltaConv1d),
            32 => Some(Self::DeltaInProjZ),
            33 => Some(Self::DeltaInProjB),
            34 => Some(Self::DeltaInProjA),
            35 => Some(Self::DeltaALog),
            36 => Some(Self::DeltaDtBias),
            37 => Some(Self::DeltaGatedNorm),
            38 => Some(Self::DeltaOutProj),
            40 => Some(Self::MoeRouterGate),
            41 => Some(Self::SharedExpertGate),
            42 => Some(Self::SharedExpertUp),
            43 => Some(Self::SharedExpertDown),
            44 => Some(Self::SharedExpertScalarGate),
            50 => Some(Self::HotExpertGate),
            51 => Some(Self::HotExpertUp),
            52 => Some(Self::HotExpertDown),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Extended `abi_version = 3` wire role tag constants (`HC4`, `QSA`, `DenseFfn`, `PLE`, `MTP`).
    pub const ROLE_HC_NORM: u16 = 60;
    pub const ROLE_HC_MIX_DOWN: u16 = 61;
    pub const ROLE_HC_MIX_UP: u16 = 62;
    pub const ROLE_HC_BLOCK_INJECT: u16 = 63;
    pub const ROLE_HC_FINAL_NORM: u16 = 64;
    pub const ROLE_HC_FINAL_MIX_DOWN: u16 = 65;
    pub const ROLE_HC_FINAL_MIX_UP: u16 = 66;
    pub const ROLE_QSA_INDEX_QK_PROJ: u16 = 70;
    pub const ROLE_QSA_Q_LAYER_NORM: u16 = 71;
    pub const ROLE_QSA_K_LAYER_NORM: u16 = 72;
    pub const ROLE_DENSE_GATE_PROJ: u16 = 80;
    pub const ROLE_DENSE_UP_PROJ: u16 = 81;
    pub const ROLE_DENSE_DOWN_PROJ: u16 = 82;
    pub const ROLE_PLE_CONV1D: u16 = 90;
    pub const ROLE_PLE_KEY_PROJ: u16 = 91;
    pub const ROLE_PLE_VALUE_PROJ: u16 = 92;
    pub const ROLE_PLE_NORM_CONV: u16 = 93;
    pub const ROLE_PLE_NORM_KEY: u16 = 94;
    pub const ROLE_PLE_NORM_QUERY: u16 = 95;
    pub const ROLE_PLE_LAYER_MULTIPLIERS: u16 = 96;
    pub const ROLE_MTP_FC_EMBED: u16 = 100;
    pub const ROLE_MTP_FC_HIDDEN: u16 = 101;
    pub const ROLE_MTP_PRE_NORM_EMBED: u16 = 102;
    pub const ROLE_MTP_PRE_NORM_HIDDEN: u16 = 103;
    pub const ROLE_MLA_Q_A_PROJ: u16 = 110;
    pub const ROLE_MLA_Q_A_NORM: u16 = 111;
    pub const ROLE_MLA_Q_B_PROJ: u16 = 112;
    pub const ROLE_MLA_KV_A_PROJ: u16 = 113;
    pub const ROLE_MLA_KV_A_NORM: u16 = 114;
    pub const ROLE_MLA_KV_B_PROJ: u16 = 115;
}

/// Composable `abi_version = 3` extended tensor roles (`HC4`, `QSA`, `DenseFfn`, `PLE` small
/// projections, and `1L MTP`). Kept orthogonal to [`HotTensorRole`] so `DHHOT002` `abi_version = 2`
/// consumers maintain 100% exhaustive-match backward compatibility.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HotTensorRoleExt {
    HcNorm = 60,
    HcMixDown = 61,
    HcMixUp = 62,
    HcBlockInject = 63,
    HcFinalNorm = 64,
    HcFinalMixDown = 65,
    HcFinalMixUp = 66,
    QsaIndexQkProj = 70,
    QsaQLayerNorm = 71,
    QsaKLayerNorm = 72,
    DenseGateProj = 80,
    DenseUpProj = 81,
    DenseDownProj = 82,
    PleConv1d = 90,
    PleKeyProj = 91,
    PleValueProj = 92,
    PleNormConv = 93,
    PleNormKey = 94,
    PleNormQuery = 95,
    PleLayerMultipliers = 96,
    MtpFcEmbed = 100,
    MtpFcHidden = 101,
    MtpPreNormEmbed = 102,
    MtpPreNormHidden = 103,
}

impl HotTensorRoleExt {
    /// Decode a wire `u16` tag into a [`HotTensorRoleExt`].
    #[must_use]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            60 => Some(Self::HcNorm),
            61 => Some(Self::HcMixDown),
            62 => Some(Self::HcMixUp),
            63 => Some(Self::HcBlockInject),
            64 => Some(Self::HcFinalNorm),
            65 => Some(Self::HcFinalMixDown),
            66 => Some(Self::HcFinalMixUp),
            70 => Some(Self::QsaIndexQkProj),
            71 => Some(Self::QsaQLayerNorm),
            72 => Some(Self::QsaKLayerNorm),
            80 => Some(Self::DenseGateProj),
            81 => Some(Self::DenseUpProj),
            82 => Some(Self::DenseDownProj),
            90 => Some(Self::PleConv1d),
            91 => Some(Self::PleKeyProj),
            92 => Some(Self::PleValueProj),
            93 => Some(Self::PleNormConv),
            94 => Some(Self::PleNormKey),
            95 => Some(Self::PleNormQuery),
            96 => Some(Self::PleLayerMultipliers),
            100 => Some(Self::MtpFcEmbed),
            101 => Some(Self::MtpFcHidden),
            102 => Some(Self::MtpPreNormEmbed),
            103 => Some(Self::MtpPreNormHidden),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }
}

/// Unified `DHHOT002` v2 + v3 tensor role tag covering both baseline [`HotTensorRole`] and
/// composable [`HotTensorRoleExt`] roles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HotTensorRoleV3 {
    Base(HotTensorRole),
    Ext(HotTensorRoleExt),
}

impl HotTensorRoleV3 {
    #[must_use]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        if let Some(base) = HotTensorRole::from_u16(raw) {
            Some(Self::Base(base))
        } else if let Some(ext) = HotTensorRoleExt::from_u16(raw) {
            Some(Self::Ext(ext))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn as_u16(self) -> u16 {
        match self {
            Self::Base(b) => b.as_u16(),
            Self::Ext(e) => e.as_u16(),
        }
    }
}

/// Element encoding for a `.saebyeok-hot` (`DHHOT002`) tensor payload.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HotTensorDtype {
    /// Raw little-endian `f32` (`rows * cols * 4` bytes, `scale_len == 0`).
    F32 = 1,
    /// Per-row symmetric `i8` (`rows * cols` bytes) plus `f32` row scales (`rows * 4` bytes).
    I8RowScale = 2,
    /// Raw little-endian IEEE-754 `bf16` (`rows * cols * 2` bytes, `scale_len == 0`).
    BF16 = 3,
}

impl HotTensorDtype {
    /// Extended `DHHOT002` `abi_version = 3` wire dtype tag for compact IEEE-754 `f16` (`2 B/elem`).
    pub const DTYPE_F16: u16 = 4;
    /// Extended `DHHOT002` `abi_version = 3` wire dtype tag for unified `4.25 bpw` `IQ4_XS` (`136 B / 256 w`).
    pub const DTYPE_IQ4_XS: u16 = 5;
    /// Extended `DHHOT002` `abi_version = 3` wire dtype tag for unified `4.50 bpw` `Q4_K` (`144 B / 256 w`).
    pub const DTYPE_Q4_K: u16 = 6;

    #[must_use]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::F32),
            2 => Some(Self::I8RowScale),
            3 => Some(Self::BF16),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }
}

/// Composable `DHHOT002` `abi_version = 3` (`W4` trunk) tensor dtype superset covering both
/// baseline `v2` dtypes and unified `4-bit` (`Iq4Xs` / `Q4K`) + `F16` structural tensors.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HotTensorDtypeV3 {
    F32 = 1,
    I8RowScale = 2,
    BF16 = 3,
    F16 = 4,
    Iq4Xs = 5,
    Q4K = 6,
}

impl HotTensorDtypeV3 {
    #[must_use]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::F32),
            2 => Some(Self::I8RowScale),
            3 => Some(Self::BF16),
            4 => Some(Self::F16),
            5 => Some(Self::Iq4Xs),
            6 => Some(Self::Q4K),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    #[must_use]
    pub const fn is_w4_superblock(self) -> bool {
        matches!(self, Self::Iq4Xs | Self::Q4K)
    }
}

/// 64-byte little-endian `.saebyeok-hot` (`DHHOT002`) file header (`#[repr(C)]`, zero implicit padding).
///
/// `header_crc32c` covers bytes `0..60` of the canonical LE wire representation.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotWeightsHeader {
    pub magic: [u8; 8],
    pub abi_version: u32,
    pub vocab_size: u32,
    pub num_layers: u16,
    pub deltanet_stride: u16,
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub num_heads: u16,
    pub num_kv_heads: u16,
    pub head_dim: u16,
    pub rotary_dim: u16,
    pub delta_num_k_heads: u16,
    pub delta_num_v_heads: u16,
    pub delta_head_dim: u16,
    pub conv_kernel_dim: u16,
    pub experts_per_layer: u16,
    pub active_top_k: u16,
    pub rope_theta_bits: u32,
    pub rms_eps_micro: u32,
    pub tensor_count: u32,
    pub header_crc32c: u32,
}

impl HotWeightsHeader {
    /// Construct a canonical `DHHOT002` header and populate `header_crc32c`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vocab_size: u32,
        num_layers: u16,
        deltanet_stride: u16,
        hidden_dim: u32,
        intermediate_dim: u32,
        num_heads: u16,
        num_kv_heads: u16,
        head_dim: u16,
        rotary_dim: u16,
        delta_num_k_heads: u16,
        delta_num_v_heads: u16,
        delta_head_dim: u16,
        conv_kernel_dim: u16,
        experts_per_layer: u16,
        active_top_k: u16,
        rope_theta: f32,
        rms_eps_micro: u32,
        tensor_count: u32,
    ) -> Self {
        let mut hdr = Self {
            magic: SAEBYEOK_HOT_MAGIC,
            abi_version: SAEBYEOK_HOT_ABI_VERSION,
            vocab_size,
            num_layers,
            deltanet_stride,
            hidden_dim,
            intermediate_dim,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            delta_num_k_heads,
            delta_num_v_heads,
            delta_head_dim,
            conv_kernel_dim,
            experts_per_layer,
            active_top_k,
            rope_theta_bits: rope_theta.to_bits(),
            rms_eps_micro,
            tensor_count,
            header_crc32c: 0,
        };
        hdr.header_crc32c = hdr.compute_crc32c();
        hdr
    }

    /// Upgrade a header copy to composable `abi_version = 3` and recompute `header_crc32c`.
    #[must_use]
    pub fn with_abi_version_v3(mut self) -> Self {
        self.abi_version = SAEBYEOK_HOT_ABI_VERSION_V3;
        self.header_crc32c = self.compute_crc32c();
        self
    }

    /// Returns `true` when `layer_idx` uses `GatedDeltaNet` (`l % stride != stride - 1`).
    #[must_use]
    pub const fn is_deltanet_layer(&self, layer_idx: u16) -> bool {
        if self.deltanet_stride <= 1 {
            return false;
        }
        (layer_idx % self.deltanet_stride) != (self.deltanet_stride - 1)
    }

    /// Decode `rms_eps_micro` (`1` -> `1e-6`) into `f32`.
    #[must_use]
    pub fn rms_eps_f32(&self) -> f32 {
        (self.rms_eps_micro as f32) * 1e-6
    }

    /// Decode `rope_theta_bits` into `f32`.
    #[must_use]
    pub fn rope_theta_f32(&self) -> f32 {
        f32::from_bits(self.rope_theta_bits)
    }

    /// Total GQA query projection width (`num_heads * head_dim`).
    #[must_use]
    pub const fn gqa_attn_dim(&self) -> usize {
        (self.num_heads as usize) * (self.head_dim as usize)
    }

    /// Total GQA K/V projection width (`num_kv_heads * head_dim`).
    #[must_use]
    pub const fn gqa_kv_dim(&self) -> usize {
        (self.num_kv_heads as usize) * (self.head_dim as usize)
    }

    /// Total `GatedDeltaNet` key/query projection width (`delta_num_k_heads * delta_head_dim`).
    #[must_use]
    pub const fn delta_key_dim(&self) -> usize {
        (self.delta_num_k_heads as usize) * (self.delta_head_dim as usize)
    }

    /// Total `GatedDeltaNet` value projection width (`delta_num_v_heads * delta_head_dim`).
    #[must_use]
    pub const fn delta_value_dim(&self) -> usize {
        (self.delta_num_v_heads as usize) * (self.delta_head_dim as usize)
    }

    /// Total `GatedDeltaNet` fused QKV + depthwise `Conv1D` width (`2 * key_dim + value_dim`).
    #[must_use]
    pub const fn delta_conv_dim(&self) -> usize {
        2 * self.delta_key_dim() + self.delta_value_dim()
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; HOT_WEIGHTS_HEADER_SIZE] {
        let mut buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.abi_version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.vocab_size.to_le_bytes());
        buf[16..18].copy_from_slice(&self.num_layers.to_le_bytes());
        buf[18..20].copy_from_slice(&self.deltanet_stride.to_le_bytes());
        buf[20..24].copy_from_slice(&self.hidden_dim.to_le_bytes());
        buf[24..28].copy_from_slice(&self.intermediate_dim.to_le_bytes());
        buf[28..30].copy_from_slice(&self.num_heads.to_le_bytes());
        buf[30..32].copy_from_slice(&self.num_kv_heads.to_le_bytes());
        buf[32..34].copy_from_slice(&self.head_dim.to_le_bytes());
        buf[34..36].copy_from_slice(&self.rotary_dim.to_le_bytes());
        buf[36..38].copy_from_slice(&self.delta_num_k_heads.to_le_bytes());
        buf[38..40].copy_from_slice(&self.delta_num_v_heads.to_le_bytes());
        buf[40..42].copy_from_slice(&self.delta_head_dim.to_le_bytes());
        buf[42..44].copy_from_slice(&self.conv_kernel_dim.to_le_bytes());
        buf[44..46].copy_from_slice(&self.experts_per_layer.to_le_bytes());
        buf[46..48].copy_from_slice(&self.active_top_k.to_le_bytes());
        buf[48..52].copy_from_slice(&self.rope_theta_bits.to_le_bytes());
        buf[52..56].copy_from_slice(&self.rms_eps_micro.to_le_bytes());
        buf[56..60].copy_from_slice(&self.tensor_count.to_le_bytes());
        buf[60..64].copy_from_slice(&self.header_crc32c.to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; HOT_WEIGHTS_HEADER_SIZE]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        Self {
            magic,
            abi_version: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            vocab_size: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            num_layers: u16::from_le_bytes([buf[16], buf[17]]),
            deltanet_stride: u16::from_le_bytes([buf[18], buf[19]]),
            hidden_dim: u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]),
            intermediate_dim: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            num_heads: u16::from_le_bytes([buf[28], buf[29]]),
            num_kv_heads: u16::from_le_bytes([buf[30], buf[31]]),
            head_dim: u16::from_le_bytes([buf[32], buf[33]]),
            rotary_dim: u16::from_le_bytes([buf[34], buf[35]]),
            delta_num_k_heads: u16::from_le_bytes([buf[36], buf[37]]),
            delta_num_v_heads: u16::from_le_bytes([buf[38], buf[39]]),
            delta_head_dim: u16::from_le_bytes([buf[40], buf[41]]),
            conv_kernel_dim: u16::from_le_bytes([buf[42], buf[43]]),
            experts_per_layer: u16::from_le_bytes([buf[44], buf[45]]),
            active_top_k: u16::from_le_bytes([buf[46], buf[47]]),
            rope_theta_bits: u32::from_le_bytes([buf[48], buf[49], buf[50], buf[51]]),
            rms_eps_micro: u32::from_le_bytes([buf[52], buf[53], buf[54], buf[55]]),
            tensor_count: u32::from_le_bytes([buf[56], buf[57], buf[58], buf[59]]),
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
}

/// 64-byte fixed little-endian tensor descriptor following [`HotWeightsHeader`].
///
/// `payload_crc32c` is computed via [`compute_hot_tensor_payload_crc32c`] over
/// `data` bytes chained with `scale` bytes (when `scale_len > 0`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotTensorDescriptor {
    pub layer_idx: u16,
    pub role: u16,
    pub dtype: u16,
    pub _pad: u16,
    pub expert_id: u32,
    pub rows: u32,
    pub cols: u32,
    pub data_offset: u64,
    pub data_len: u64,
    pub scale_offset: u64,
    pub scale_len: u64,
    pub payload_crc32c: u32,
    pub reserved: u32,
}

impl HotTensorDescriptor {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        layer_idx: u16,
        role: HotTensorRole,
        dtype: HotTensorDtype,
        expert_id: u32,
        rows: u32,
        cols: u32,
        data_offset: u64,
        data_len: u64,
        scale_offset: u64,
        scale_len: u64,
        payload_crc32c: u32,
    ) -> Self {
        Self {
            layer_idx,
            role: role.as_u16(),
            dtype: dtype.as_u16(),
            _pad: 0,
            expert_id,
            rows,
            cols,
            data_offset,
            data_len,
            scale_offset,
            scale_len,
            payload_crc32c,
            reserved: 0,
        }
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new_ext(
        layer_idx: u16,
        role: HotTensorRoleExt,
        dtype: HotTensorDtype,
        expert_id: u32,
        rows: u32,
        cols: u32,
        data_offset: u64,
        data_len: u64,
        scale_offset: u64,
        scale_len: u64,
        payload_crc32c: u32,
    ) -> Self {
        Self {
            layer_idx,
            role: role.as_u16(),
            dtype: dtype.as_u16(),
            _pad: 0,
            expert_id,
            rows,
            cols,
            data_offset,
            data_len,
            scale_offset,
            scale_len,
            payload_crc32c,
            reserved: 0,
        }
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new_v3(
        layer_idx: u16,
        role: HotTensorRoleV3,
        dtype: HotTensorDtype,
        expert_id: u32,
        rows: u32,
        cols: u32,
        data_offset: u64,
        data_len: u64,
        scale_offset: u64,
        scale_len: u64,
        payload_crc32c: u32,
    ) -> Self {
        Self {
            layer_idx,
            role: role.as_u16(),
            dtype: dtype.as_u16(),
            _pad: 0,
            expert_id,
            rows,
            cols,
            data_offset,
            data_len,
            scale_offset,
            scale_len,
            payload_crc32c,
            reserved: 0,
        }
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new_v3_w4(
        layer_idx: u16,
        role: u16,
        dtype: HotTensorDtypeV3,
        expert_id: u32,
        rows: u32,
        cols: u32,
        data_offset: u64,
        data_len: u64,
        scale_offset: u64,
        scale_len: u64,
        payload_crc32c: u32,
    ) -> Self {
        Self {
            layer_idx,
            role,
            dtype: dtype.as_u16(),
            _pad: 0,
            expert_id,
            rows,
            cols,
            data_offset,
            data_len,
            scale_offset,
            scale_len,
            payload_crc32c,
            reserved: 0,
        }
    }

    #[must_use]
    pub const fn role_enum(&self) -> Option<HotTensorRole> {
        HotTensorRole::from_u16(self.role)
    }

    #[must_use]
    pub const fn role_ext_enum(&self) -> Option<HotTensorRoleExt> {
        HotTensorRoleExt::from_u16(self.role)
    }

    #[must_use]
    pub const fn role_v3_enum(&self) -> Option<HotTensorRoleV3> {
        HotTensorRoleV3::from_u16(self.role)
    }

    #[must_use]
    pub const fn dtype_enum(&self) -> Option<HotTensorDtype> {
        HotTensorDtype::from_u16(self.dtype)
    }

    #[must_use]
    pub const fn dtype_v3_enum(&self) -> Option<HotTensorDtypeV3> {
        HotTensorDtypeV3::from_u16(self.dtype)
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; HOT_TENSOR_DESCRIPTOR_SIZE] {
        let mut buf = [0u8; HOT_TENSOR_DESCRIPTOR_SIZE];
        buf[0..2].copy_from_slice(&self.layer_idx.to_le_bytes());
        buf[2..4].copy_from_slice(&self.role.to_le_bytes());
        buf[4..6].copy_from_slice(&self.dtype.to_le_bytes());
        buf[6..8].copy_from_slice(&self._pad.to_le_bytes());
        buf[8..12].copy_from_slice(&self.expert_id.to_le_bytes());
        buf[12..16].copy_from_slice(&self.rows.to_le_bytes());
        buf[16..20].copy_from_slice(&self.cols.to_le_bytes());
        buf[20..28].copy_from_slice(&self.data_offset.to_le_bytes());
        buf[28..36].copy_from_slice(&self.data_len.to_le_bytes());
        buf[36..44].copy_from_slice(&self.scale_offset.to_le_bytes());
        buf[44..52].copy_from_slice(&self.scale_len.to_le_bytes());
        buf[52..56].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        buf[56..60].copy_from_slice(&self.reserved.to_le_bytes());
        // Bytes 60..64 remain zero-filled explicit wire tail padding.
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; HOT_TENSOR_DESCRIPTOR_SIZE]) -> Self {
        Self {
            layer_idx: u16::from_le_bytes([buf[0], buf[1]]),
            role: u16::from_le_bytes([buf[2], buf[3]]),
            dtype: u16::from_le_bytes([buf[4], buf[5]]),
            _pad: u16::from_le_bytes([buf[6], buf[7]]),
            expert_id: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            rows: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            cols: u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
            data_offset: u64::from_le_bytes([
                buf[20], buf[21], buf[22], buf[23], buf[24], buf[25], buf[26], buf[27],
            ]),
            data_len: u64::from_le_bytes([
                buf[28], buf[29], buf[30], buf[31], buf[32], buf[33], buf[34], buf[35],
            ]),
            scale_offset: u64::from_le_bytes([
                buf[36], buf[37], buf[38], buf[39], buf[40], buf[41], buf[42], buf[43],
            ]),
            scale_len: u64::from_le_bytes([
                buf[44], buf[45], buf[46], buf[47], buf[48], buf[49], buf[50], buf[51],
            ]),
            payload_crc32c: u32::from_le_bytes([buf[52], buf[53], buf[54], buf[55]]),
            reserved: u32::from_le_bytes([buf[56], buf[57], buf[58], buf[59]]),
        }
    }
}

/// 64-byte little-endian cold-expert VQ-1.65b FFN header embedded at byte `0` of a
/// `DHSLAB02` `ExpertSubSlice` (`#[repr(C)]`, zero implicit padding).
///
/// All three packed weight offsets (`gate_packed_offset`, `up_packed_offset`,
/// `down_packed_offset`) are `64 B`-aligned relative to the `ExpertSubSlice` start
/// to preserve `AVX-512` alignment. `header_crc32c` covers bytes `0..52`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColdExpertVqFfnHeader {
    pub magic: [u8; 4],
    pub hidden_dim: u32,
    pub intermediate_dim: u32,
    pub gate_packed_offset: u32,
    pub up_packed_offset: u32,
    pub down_packed_offset: u32,
    pub gate_codebook_offset: u32,
    pub up_codebook_offset: u32,
    pub down_codebook_offset: u32,
    pub gate_scales_offset: u32,
    pub up_scales_offset: u32,
    pub down_scales_offset: u32,
    pub total_payload_bytes: u32,
    pub header_crc32c: u32,
    pub reserved: [u32; 2],
}

impl ColdExpertVqFfnHeader {
    /// Compute canonical `64 B`-aligned layout offsets for a cold expert SwiGLU FFN
    /// (`gate: [I, H]`, `up: [I, H]`, `down: [H, I]`) and populate `header_crc32c`.
    pub fn canonical_layout(hidden_dim: u32, intermediate_dim: u32) -> Result<Self, HotFormatError> {
        if hidden_dim == 0 || intermediate_dim == 0 {
            return Err(HotFormatError::InvalidTopology {
                reason: "cold expert hidden_dim and intermediate_dim must be non-zero",
            });
        }
        let align = HOT_PAYLOAD_ALIGN as u32;
        let gate_row_b =
            vq165_packed_row_bytes_u64(hidden_dim).ok_or(HotFormatError::ArithmeticOverflow)?;
        let gate_packed_len = u32::try_from(
            u64::from(intermediate_dim)
                .checked_mul(gate_row_b)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
        )
        .map_err(|_| HotFormatError::ArithmeticOverflow)?;
        let down_row_b = vq165_packed_row_bytes_u64(intermediate_dim)
            .ok_or(HotFormatError::ArithmeticOverflow)?;
        let down_packed_len = u32::try_from(
            u64::from(hidden_dim)
                .checked_mul(down_row_b)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
        )
        .map_err(|_| HotFormatError::ArithmeticOverflow)?;
        let gate_scales_len = intermediate_dim
            .checked_mul(4)
            .ok_or(HotFormatError::ArithmeticOverflow)?;
        let down_scales_len = hidden_dim
            .checked_mul(4)
            .ok_or(HotFormatError::ArithmeticOverflow)?;

        let mut cursor: u32 = COLD_EXPERT_VQ_FFN_HEADER_SIZE as u32;
        let gate_packed_offset = cursor;
        cursor = align_up_u32(
            cursor
                .checked_add(gate_packed_len)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
            align,
        )
        .ok_or(HotFormatError::ArithmeticOverflow)?;

        let up_packed_offset = cursor;
        cursor = align_up_u32(
            cursor
                .checked_add(gate_packed_len)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
            align,
        )
        .ok_or(HotFormatError::ArithmeticOverflow)?;

        let down_packed_offset = cursor;
        cursor = align_up_u32(
            cursor
                .checked_add(down_packed_len)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
            align,
        )
        .ok_or(HotFormatError::ArithmeticOverflow)?;

        let gate_codebook_offset = cursor;
        cursor = cursor
            .checked_add(VQ165_CODEBOOK_BYTES as u32)
            .ok_or(HotFormatError::ArithmeticOverflow)?;
        let up_codebook_offset = cursor;
        cursor = cursor
            .checked_add(VQ165_CODEBOOK_BYTES as u32)
            .ok_or(HotFormatError::ArithmeticOverflow)?;
        let down_codebook_offset = cursor;
        cursor = cursor
            .checked_add(VQ165_CODEBOOK_BYTES as u32)
            .ok_or(HotFormatError::ArithmeticOverflow)?;

        let gate_scales_offset = cursor;
        cursor = align_up_u32(
            cursor
                .checked_add(gate_scales_len)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
            align,
        )
        .ok_or(HotFormatError::ArithmeticOverflow)?;
        let up_scales_offset = cursor;
        cursor = align_up_u32(
            cursor
                .checked_add(gate_scales_len)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
            align,
        )
        .ok_or(HotFormatError::ArithmeticOverflow)?;
        let down_scales_offset = cursor;
        let total_payload_bytes = align_up_u32(
            cursor
                .checked_add(down_scales_len)
                .ok_or(HotFormatError::ArithmeticOverflow)?,
            align,
        )
        .ok_or(HotFormatError::ArithmeticOverflow)?;

        let mut hdr = Self {
            magic: COLD_EXPERT_VQ_FFN_MAGIC,
            hidden_dim,
            intermediate_dim,
            gate_packed_offset,
            up_packed_offset,
            down_packed_offset,
            gate_codebook_offset,
            up_codebook_offset,
            down_codebook_offset,
            gate_scales_offset,
            up_scales_offset,
            down_scales_offset,
            total_payload_bytes,
            header_crc32c: 0,
            reserved: [0u32; 2],
        };
        hdr.header_crc32c = hdr.compute_crc32c();
        Ok(hdr)
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; COLD_EXPERT_VQ_FFN_HEADER_SIZE] {
        let mut buf = [0u8; COLD_EXPERT_VQ_FFN_HEADER_SIZE];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..8].copy_from_slice(&self.hidden_dim.to_le_bytes());
        buf[8..12].copy_from_slice(&self.intermediate_dim.to_le_bytes());
        buf[12..16].copy_from_slice(&self.gate_packed_offset.to_le_bytes());
        buf[16..20].copy_from_slice(&self.up_packed_offset.to_le_bytes());
        buf[20..24].copy_from_slice(&self.down_packed_offset.to_le_bytes());
        buf[24..28].copy_from_slice(&self.gate_codebook_offset.to_le_bytes());
        buf[28..32].copy_from_slice(&self.up_codebook_offset.to_le_bytes());
        buf[32..36].copy_from_slice(&self.down_codebook_offset.to_le_bytes());
        buf[36..40].copy_from_slice(&self.gate_scales_offset.to_le_bytes());
        buf[40..44].copy_from_slice(&self.up_scales_offset.to_le_bytes());
        buf[44..48].copy_from_slice(&self.down_scales_offset.to_le_bytes());
        buf[48..52].copy_from_slice(&self.total_payload_bytes.to_le_bytes());
        buf[52..56].copy_from_slice(&self.header_crc32c.to_le_bytes());
        buf[56..60].copy_from_slice(&self.reserved[0].to_le_bytes());
        buf[60..64].copy_from_slice(&self.reserved[1].to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; COLD_EXPERT_VQ_FFN_HEADER_SIZE]) -> Self {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&buf[0..4]);
        Self {
            magic,
            hidden_dim: u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            intermediate_dim: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            gate_packed_offset: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            up_packed_offset: u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
            down_packed_offset: u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]),
            gate_codebook_offset: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            up_codebook_offset: u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
            down_codebook_offset: u32::from_le_bytes([buf[32], buf[33], buf[34], buf[35]]),
            gate_scales_offset: u32::from_le_bytes([buf[36], buf[37], buf[38], buf[39]]),
            up_scales_offset: u32::from_le_bytes([buf[40], buf[41], buf[42], buf[43]]),
            down_scales_offset: u32::from_le_bytes([buf[44], buf[45], buf[46], buf[47]]),
            total_payload_bytes: u32::from_le_bytes([buf[48], buf[49], buf[50], buf[51]]),
            header_crc32c: u32::from_le_bytes([buf[52], buf[53], buf[54], buf[55]]),
            reserved: [
                u32::from_le_bytes([buf[56], buf[57], buf[58], buf[59]]),
                u32::from_le_bytes([buf[60], buf[61], buf[62], buf[63]]),
            ],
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

/// Fail-closed validation errors for `.saebyeok-hot` (`DHHOT002`) and cold `VQFF` slices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HotFormatError {
    ImageTooSmall { expected: usize, actual: usize },
    InvalidMagic,
    UnsupportedAbiVersion { got: u32, expected: u32 },
    HeaderCrcMismatch { expected: u32, actual: u32 },
    InvalidTopology { reason: &'static str },
    ArithmeticOverflow,
    DescriptorTableOutOfBounds { needed: u64, image_len: u64 },
    InvalidDescriptor { index: usize, reason: &'static str },
    UnalignedPayload { index: usize, offset: u64, align: usize },
    PayloadOutOfBounds { index: usize, offset: u64, len: u64, image_len: u64 },
    PayloadLengthMismatch { index: usize, expected: u64, actual: u64 },
    PayloadCrcMismatch { index: usize, expected: u32, actual: u32 },
    OverlappingRegion { reason: &'static str },
}

impl fmt::Display for HotFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ImageTooSmall { expected, actual } => {
                write!(f, "hot/vqff image too small ({actual} B < {expected} B)")
            }
            Self::InvalidMagic => write!(f, "invalid DHHOT002/VQFF magic bytes"),
            Self::UnsupportedAbiVersion { got, expected } => {
                write!(f, "unsupported hot ABI version {got} (expected {expected})")
            }
            Self::HeaderCrcMismatch { expected, actual } => {
                write!(
                    f,
                    "header CRC32C mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})"
                )
            }
            Self::InvalidTopology { reason } => write!(f, "invalid model topology: {reason}"),
            Self::ArithmeticOverflow => write!(f, "checked offset/size arithmetic overflow"),
            Self::DescriptorTableOutOfBounds { needed, image_len } => {
                write!(
                    f,
                    "descriptor table end {needed} exceeds image length {image_len}"
                )
            }
            Self::InvalidDescriptor { index, reason } => {
                write!(f, "descriptor[{index}] invalid: {reason}")
            }
            Self::UnalignedPayload {
                index,
                offset,
                align,
            } => {
                write!(
                    f,
                    "descriptor[{index}] offset {offset} is not {align} B-aligned"
                )
            }
            Self::PayloadOutOfBounds {
                index,
                offset,
                len,
                image_len,
            } => {
                write!(
                    f,
                    "descriptor[{index}] range [{offset}..+{len}] exceeds image_len {image_len}"
                )
            }
            Self::PayloadLengthMismatch {
                index,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "descriptor[{index}] byte length {actual} != expected {expected}"
                )
            }
            Self::PayloadCrcMismatch {
                index,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "descriptor[{index}] payload CRC32C mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})"
                )
            }
            Self::OverlappingRegion { reason } => write!(f, "overlapping payload region: {reason}"),
        }
    }
}

impl std::error::Error for HotFormatError {}

/// Fail-closed validation of `.saebyeok-hot` (`DHHOT002`) header and descriptor table against
/// `image_len`, including duplicate `(layer_idx, role, expert_id)` and global non-overlapping
/// payload/scale interval checks (usable for both in-memory and streaming file verification).
pub fn validate_hot_weights_metadata(
    image_len: u64,
    hdr_buf: &[u8; HOT_WEIGHTS_HEADER_SIZE],
    desc_table_bytes: &[u8],
) -> Result<(HotWeightsHeader, Vec<HotTensorDescriptor>), HotFormatError> {
    if image_len < HOT_WEIGHTS_HEADER_SIZE as u64 {
        return Err(HotFormatError::ImageTooSmall {
            expected: HOT_WEIGHTS_HEADER_SIZE,
            actual: image_len as usize,
        });
    }

    let header = HotWeightsHeader::from_le_bytes(hdr_buf);

    if header.magic != SAEBYEOK_HOT_MAGIC {
        return Err(HotFormatError::InvalidMagic);
    }
    if header.abi_version != SAEBYEOK_HOT_ABI_VERSION
        && header.abi_version != SAEBYEOK_HOT_ABI_VERSION_V3
    {
        return Err(HotFormatError::UnsupportedAbiVersion {
            got: header.abi_version,
            expected: SAEBYEOK_HOT_ABI_VERSION,
        });
    }
    let is_v3 = header.abi_version == SAEBYEOK_HOT_ABI_VERSION_V3;
    let computed_crc = header.compute_crc32c();
    if header.header_crc32c != computed_crc {
        return Err(HotFormatError::HeaderCrcMismatch {
            expected: header.header_crc32c,
            actual: computed_crc,
        });
    }
    if header.vocab_size == 0
        || header.num_layers == 0
        || header.deltanet_stride == 0
        || header.hidden_dim == 0
        || header.intermediate_dim == 0
        || header.num_heads == 0
        || header.num_kv_heads == 0
        || header.head_dim == 0
        || header.rotary_dim == 0
    {
        return Err(HotFormatError::InvalidTopology {
            reason: "topology dimensions must be non-zero",
        });
    }
    let has_deltanet = !is_v3 || header.deltanet_stride > 1;
    if has_deltanet
        && (header.delta_num_k_heads == 0
            || header.delta_num_v_heads == 0
            || header.delta_head_dim == 0
            || header.conv_kernel_dim == 0)
    {
        return Err(HotFormatError::InvalidTopology {
            reason: "DeltaNet topology dimensions must be non-zero",
        });
    }
    if !is_v3 && header.experts_per_layer == 0 {
        return Err(HotFormatError::InvalidTopology {
            reason: "topology dimensions must be non-zero",
        });
    }
    if header.hidden_dim < 4 || header.hidden_dim % 4 != 0 {
        return Err(HotFormatError::InvalidTopology {
            reason: "hidden_dim must be >= 4 and divisible by 4 for DP4A",
        });
    }
    if header.intermediate_dim < 4 || header.intermediate_dim % 4 != 0 {
        return Err(HotFormatError::InvalidTopology {
            reason: "intermediate_dim must be >= 4 and divisible by 4 for DP4A",
        });
    }
    if header.head_dim < 4 || header.head_dim % 4 != 0 {
        return Err(HotFormatError::InvalidTopology {
            reason: "head_dim must be >= 4 and divisible by 4",
        });
    }
    if header.rotary_dim < 2 || header.rotary_dim > header.head_dim || header.rotary_dim % 2 != 0 {
        return Err(HotFormatError::InvalidTopology {
            reason: "rotary_dim must be even and in 2..=head_dim",
        });
    }
    if header.num_heads % header.num_kv_heads != 0 {
        return Err(HotFormatError::InvalidTopology {
            reason: "num_heads must be divisible by num_kv_heads",
        });
    }
    if has_deltanet {
        if header.delta_num_v_heads % header.delta_num_k_heads != 0 {
            return Err(HotFormatError::InvalidTopology {
                reason: "delta_num_v_heads must be divisible by delta_num_k_heads",
            });
        }
        if header.delta_head_dim < 4 || header.delta_head_dim % 4 != 0 {
            return Err(HotFormatError::InvalidTopology {
                reason: "delta_head_dim must be >= 4 and divisible by 4",
            });
        }
        if header.conv_kernel_dim > MAX_CONV_KERNEL_DIM {
            return Err(HotFormatError::InvalidTopology {
                reason: "conv_kernel_dim exceeds MAX_CONV_KERNEL_DIM (16)",
            });
        }
    }
    let rope_theta = header.rope_theta_f32();
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(HotFormatError::InvalidTopology {
            reason: "rope_theta must be finite and positive",
        });
    }
    if header.rms_eps_micro == 0 {
        return Err(HotFormatError::InvalidTopology {
            reason: "rms_eps_micro must be non-zero",
        });
    }
    if header.experts_per_layer > 0 {
        if header.active_top_k == 0 || header.active_top_k > header.experts_per_layer {
            return Err(HotFormatError::InvalidTopology {
                reason: "active_top_k must be in 1..=experts_per_layer",
            });
        }
    } else if header.active_top_k != 0 {
        return Err(HotFormatError::InvalidTopology {
            reason: "dense model active_top_k must be 0 when experts_per_layer is 0",
        });
    }

    let desc_bytes = u64::from(header.tensor_count)
        .checked_mul(HOT_TENSOR_DESCRIPTOR_SIZE as u64)
        .ok_or(HotFormatError::ArithmeticOverflow)?;
    let meta_end = (HOT_WEIGHTS_HEADER_SIZE as u64)
        .checked_add(desc_bytes)
        .ok_or(HotFormatError::ArithmeticOverflow)?;
    if meta_end > image_len {
        return Err(HotFormatError::DescriptorTableOutOfBounds {
            needed: meta_end,
            image_len,
        });
    }
    if (desc_table_bytes.len() as u64) < desc_bytes {
        return Err(HotFormatError::DescriptorTableOutOfBounds {
            needed: desc_bytes,
            image_len: desc_table_bytes.len() as u64,
        });
    }

    let tensor_count = header.tensor_count as usize;
    let mut descriptors = Vec::with_capacity(tensor_count);
    let mut seen_keys: BTreeSet<(u16, u16, u32)> = BTreeSet::new();
    let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(tensor_count.saturating_mul(2));
    let mut min_token_embed_offset: Option<u64> = None;
    let mut max_gpu_tensor_end: Option<(usize, u64)> = None;

    for idx in 0..tensor_count {
        let d_off = idx * HOT_TENSOR_DESCRIPTOR_SIZE;
        let mut d_buf = [0u8; HOT_TENSOR_DESCRIPTOR_SIZE];
        d_buf.copy_from_slice(&desc_table_bytes[d_off..d_off + HOT_TENSOR_DESCRIPTOR_SIZE]);
        if d_buf[60..64] != [0u8; 4] {
            return Err(HotFormatError::InvalidDescriptor {
                index: idx,
                reason: "descriptor wire tail padding must be zero",
            });
        }
        let desc = HotTensorDescriptor::from_le_bytes(&d_buf);

        if desc._pad != 0 || desc.reserved != 0 {
            return Err(HotFormatError::InvalidDescriptor {
                index: idx,
                reason: "descriptor _pad and reserved must be zero",
            });
        }
        let role_valid = if is_v3 {
            desc.role_v3_enum().is_some()
                || (HotTensorRole::ROLE_MLA_Q_A_PROJ..=HotTensorRole::ROLE_MLA_KV_B_PROJ)
                    .contains(&desc.role)
        } else {
            desc.role_enum().is_some()
        };
        if !role_valid {
            return Err(HotFormatError::InvalidDescriptor {
                index: idx,
                reason: "unknown HotTensorRole",
            });
        }
        let dtype_v3 = if is_v3 {
            desc.dtype_v3_enum()
        } else {
            desc.dtype_enum()
                .and_then(|d| HotTensorDtypeV3::from_u16(d.as_u16()))
        }
        .ok_or(HotFormatError::InvalidDescriptor {
            index: idx,
            reason: "unknown HotTensorDtype",
        })?;
        if desc.layer_idx != HOT_LAYER_GLOBAL && desc.layer_idx >= header.num_layers {
            return Err(HotFormatError::InvalidDescriptor {
                index: idx,
                reason: "layer_idx exceeds num_layers",
            });
        }
        if !seen_keys.insert((desc.layer_idx, desc.role, desc.expert_id)) {
            return Err(HotFormatError::InvalidDescriptor {
                index: idx,
                reason: "duplicate (layer_idx, role, expert_id) tensor descriptor",
            });
        }
        if desc.rows == 0 || desc.cols == 0 {
            return Err(HotFormatError::InvalidDescriptor {
                index: idx,
                reason: "rows and cols must be non-zero",
            });
        }
        if dtype_v3 == HotTensorDtypeV3::I8RowScale && (desc.cols < 4 || desc.cols % 4 != 0) {
            return Err(HotFormatError::InvalidDescriptor {
                index: idx,
                reason: "I8RowScale cols must be >= 4 and a multiple of 4 for DP4A",
            });
        }
        if dtype_v3.is_w4_superblock() && desc.cols % 256 != 0 {
            return Err(HotFormatError::InvalidDescriptor {
                index: idx,
                reason: "4-bit Iq4Xs/Q4K super-block tensors require cols divisible by 256",
            });
        }

        let elems = u64::from(desc.rows)
            .checked_mul(u64::from(desc.cols))
            .ok_or(HotFormatError::ArithmeticOverflow)?;
        let (expected_data_len, expected_scale_len) = match dtype_v3 {
            HotTensorDtypeV3::F32 => (
                elems
                    .checked_mul(4)
                    .ok_or(HotFormatError::ArithmeticOverflow)?,
                0u64,
            ),
            HotTensorDtypeV3::I8RowScale => (
                elems,
                u64::from(desc.rows)
                    .checked_mul(4)
                    .ok_or(HotFormatError::ArithmeticOverflow)?,
            ),
            HotTensorDtypeV3::BF16 | HotTensorDtypeV3::F16 => (
                elems
                    .checked_mul(2)
                    .ok_or(HotFormatError::ArithmeticOverflow)?,
                0u64,
            ),
            HotTensorDtypeV3::Iq4Xs => {
                let blocks = elems / 256;
                (
                    blocks
                        .checked_mul(136)
                        .ok_or(HotFormatError::ArithmeticOverflow)?,
                    0u64,
                )
            }
            HotTensorDtypeV3::Q4K => {
                let blocks = elems / 256;
                (
                    blocks
                        .checked_mul(144)
                        .ok_or(HotFormatError::ArithmeticOverflow)?,
                    0u64,
                )
            }
        };
        if desc.data_len != expected_data_len {
            return Err(HotFormatError::PayloadLengthMismatch {
                index: idx,
                expected: expected_data_len,
                actual: desc.data_len,
            });
        }
        if desc.scale_len != expected_scale_len {
            return Err(HotFormatError::PayloadLengthMismatch {
                index: idx,
                expected: expected_scale_len,
                actual: desc.scale_len,
            });
        }

        let (data_end, scale_end_opt) = validate_tensor_payload_and_scale_spans(
            desc.data_offset,
            desc.data_len,
            desc.scale_offset,
            desc.scale_len,
            meta_end,
            image_len,
            HOT_PAYLOAD_ALIGN,
            &mut intervals,
        )
        .map_err(|err| match err {
            TensorSpanFailure::ArithmeticOverflow => HotFormatError::ArithmeticOverflow,
            TensorSpanFailure::Unaligned { offset, align } => HotFormatError::UnalignedPayload {
                index: idx,
                offset,
                align,
            },
            TensorSpanFailure::OverlapsHeaderTable { reason } => {
                HotFormatError::InvalidDescriptor { index: idx, reason }
            }
            TensorSpanFailure::OutOfBounds {
                offset,
                len,
                image_len,
            } => HotFormatError::PayloadOutOfBounds {
                index: idx,
                offset,
                len,
                image_len,
            },
            TensorSpanFailure::NonZeroScaleOffsetWithZeroLen => HotFormatError::InvalidDescriptor {
                index: idx,
                reason: "scale_offset must be 0 when scale_len == 0",
            },
            TensorSpanFailure::DataAndScaleOverlap => HotFormatError::OverlappingRegion {
                reason: "tensor data and row scales overlap",
            },
        })?;

        if desc.role_enum() == Some(HotTensorRole::TokenEmbed) {
            let te_start = if desc.scale_len > 0 {
                desc.data_offset.min(desc.scale_offset)
            } else {
                desc.data_offset
            };
            min_token_embed_offset =
                Some(min_token_embed_offset.map_or(te_start, |prev| prev.min(te_start)));
        } else {
            let end_max = scale_end_opt.map_or(data_end, |se| se.max(data_end));
            match max_gpu_tensor_end {
                Some((_, prev_end)) if prev_end >= end_max => {}
                _ => max_gpu_tensor_end = Some((idx, end_max)),
            }
        }

        descriptors.push(desc);
    }

    if let (Some(te_off), Some((gpu_idx, gpu_end))) = (min_token_embed_offset, max_gpu_tensor_end) {
        if gpu_end > te_off {
            return Err(HotFormatError::InvalidDescriptor {
                index: gpu_idx,
                reason: "host-tail TokenEmbed must be placed after all GPU-uploaded tensors",
            });
        }
    }

    // Enforce strictly non-overlapping payload/scale byte spans across all descriptors.
    if !intervals_are_disjoint(&mut intervals) {
        return Err(HotFormatError::OverlappingRegion {
            reason: "tensor payload/scale regions overlap across descriptors",
        });
    }

    Ok((header, descriptors))
}

/// Fail-closed validation of a complete `.saebyeok-hot` (`DHHOT002`) image.
pub fn validate_hot_weights_image(
    bytes: &[u8],
) -> Result<(HotWeightsHeader, Vec<HotTensorDescriptor>), HotFormatError> {
    if bytes.len() < HOT_WEIGHTS_HEADER_SIZE {
        return Err(HotFormatError::ImageTooSmall {
            expected: HOT_WEIGHTS_HEADER_SIZE,
            actual: bytes.len(),
        });
    }

    let mut hdr_buf = [0u8; HOT_WEIGHTS_HEADER_SIZE];
    hdr_buf.copy_from_slice(&bytes[0..HOT_WEIGHTS_HEADER_SIZE]);
    let header_preview = HotWeightsHeader::from_le_bytes(&hdr_buf);
    let desc_bytes_u64 = u64::from(header_preview.tensor_count)
        .checked_mul(HOT_TENSOR_DESCRIPTOR_SIZE as u64)
        .ok_or(HotFormatError::ArithmeticOverflow)?;
    let meta_end_u64 = (HOT_WEIGHTS_HEADER_SIZE as u64)
        .checked_add(desc_bytes_u64)
        .ok_or(HotFormatError::ArithmeticOverflow)?;
    let image_len = bytes.len() as u64;
    let desc_slice_end = (meta_end_u64.min(image_len)) as usize;

    let (header, descriptors) = validate_hot_weights_metadata(
        image_len,
        &hdr_buf,
        &bytes[HOT_WEIGHTS_HEADER_SIZE..desc_slice_end],
    )?;

    for (idx, desc) in descriptors.iter().enumerate() {
        let data_end = (desc.data_offset + desc.data_len) as usize;
        let data_slice = &bytes[desc.data_offset as usize..data_end];
        let scale_slice = if desc.scale_len > 0 {
            let scale_end = (desc.scale_offset + desc.scale_len) as usize;
            &bytes[desc.scale_offset as usize..scale_end]
        } else {
            &[]
        };
        let actual_crc = compute_hot_tensor_payload_crc32c(data_slice, scale_slice);
        if actual_crc != desc.payload_crc32c {
            return Err(HotFormatError::PayloadCrcMismatch {
                index: idx,
                expected: desc.payload_crc32c,
                actual: actual_crc,
            });
        }
    }

    Ok((header, descriptors))
}

/// Fail-closed validation of a `ColdExpertVqFfnHeader` (`VQFF`) slice inside a
/// `DHSLAB02` `ExpertSubSlice`.
pub fn validate_cold_expert_vq_ffn_slice(
    slice: &[u8],
) -> Result<ColdExpertVqFfnHeader, HotFormatError> {
    if slice.len() < COLD_EXPERT_VQ_FFN_HEADER_SIZE {
        return Err(HotFormatError::ImageTooSmall {
            expected: COLD_EXPERT_VQ_FFN_HEADER_SIZE,
            actual: slice.len(),
        });
    }

    let mut hdr_buf = [0u8; COLD_EXPERT_VQ_FFN_HEADER_SIZE];
    hdr_buf.copy_from_slice(&slice[0..COLD_EXPERT_VQ_FFN_HEADER_SIZE]);
    let hdr = ColdExpertVqFfnHeader::from_le_bytes(&hdr_buf);

    if hdr.magic != COLD_EXPERT_VQ_FFN_MAGIC {
        return Err(HotFormatError::InvalidMagic);
    }
    if hdr.reserved != [0, 0] {
        return Err(HotFormatError::InvalidTopology {
            reason: "VQFF header reserved words must be zero",
        });
    }
    let computed_crc = hdr.compute_crc32c();
    if hdr.header_crc32c != computed_crc {
        return Err(HotFormatError::HeaderCrcMismatch {
            expected: hdr.header_crc32c,
            actual: computed_crc,
        });
    }
    if hdr.hidden_dim == 0 || hdr.intermediate_dim == 0 {
        return Err(HotFormatError::InvalidTopology {
            reason: "VQFF hidden_dim and intermediate_dim must be non-zero",
        });
    }

    let total_payload = u64::from(hdr.total_payload_bytes);
    let slice_len = slice.len() as u64;
    if total_payload < COLD_EXPERT_VQ_FFN_HEADER_SIZE as u64 || total_payload > slice_len {
        return Err(HotFormatError::PayloadOutOfBounds {
            index: 0,
            offset: 0,
            len: total_payload,
            image_len: slice_len,
        });
    }

    let align_u64 = HOT_PAYLOAD_ALIGN as u64;
    for (idx, off) in [
        hdr.gate_packed_offset,
        hdr.up_packed_offset,
        hdr.down_packed_offset,
    ]
    .into_iter()
    .enumerate()
    {
        if u64::from(off) % align_u64 != 0 {
            return Err(HotFormatError::UnalignedPayload {
                index: idx,
                offset: u64::from(off),
                align: HOT_PAYLOAD_ALIGN,
            });
        }
    }
    for (idx, off) in [
        (6usize, hdr.gate_scales_offset),
        (7usize, hdr.up_scales_offset),
        (8usize, hdr.down_scales_offset),
    ] {
        if off % 4 != 0 {
            return Err(HotFormatError::UnalignedPayload {
                index: idx,
                offset: u64::from(off),
                align: 4,
            });
        }
    }

    let gate_row_b =
        vq165_packed_row_bytes_u64(hdr.hidden_dim).ok_or(HotFormatError::ArithmeticOverflow)?;
    let gate_packed_len = u64::from(hdr.intermediate_dim)
        .checked_mul(gate_row_b)
        .ok_or(HotFormatError::ArithmeticOverflow)?;
    let down_row_b = vq165_packed_row_bytes_u64(hdr.intermediate_dim)
        .ok_or(HotFormatError::ArithmeticOverflow)?;
    let down_packed_len = u64::from(hdr.hidden_dim)
        .checked_mul(down_row_b)
        .ok_or(HotFormatError::ArithmeticOverflow)?;
    let gate_scales_len = u64::from(hdr.intermediate_dim)
        .checked_mul(4)
        .ok_or(HotFormatError::ArithmeticOverflow)?;
    let down_scales_len = u64::from(hdr.hidden_dim)
        .checked_mul(4)
        .ok_or(HotFormatError::ArithmeticOverflow)?;

    let regions: [(usize, u64, u64); 9] = [
        (0, u64::from(hdr.gate_packed_offset), gate_packed_len),
        (1, u64::from(hdr.up_packed_offset), gate_packed_len),
        (2, u64::from(hdr.down_packed_offset), down_packed_len),
        (3, u64::from(hdr.gate_codebook_offset), VQ165_CODEBOOK_BYTES),
        (4, u64::from(hdr.up_codebook_offset), VQ165_CODEBOOK_BYTES),
        (5, u64::from(hdr.down_codebook_offset), VQ165_CODEBOOK_BYTES),
        (6, u64::from(hdr.gate_scales_offset), gate_scales_len),
        (7, u64::from(hdr.up_scales_offset), gate_scales_len),
        (8, u64::from(hdr.down_scales_offset), down_scales_len),
    ];

    let mut intervals: [(u64, u64); 9] = [(0, 0); 9];
    for (slot, (idx, start, len)) in regions.into_iter().enumerate() {
        if start < COLD_EXPERT_VQ_FFN_HEADER_SIZE as u64 {
            return Err(HotFormatError::InvalidDescriptor {
                index: idx,
                reason: "VQFF sub-region overlaps 64B header",
            });
        }
        let end = start
            .checked_add(len)
            .ok_or(HotFormatError::ArithmeticOverflow)?;
        if end > total_payload {
            return Err(HotFormatError::PayloadOutOfBounds {
                index: idx,
                offset: start,
                len,
                image_len: total_payload,
            });
        }
        intervals[slot] = (start, end);
    }

    intervals.sort_unstable_by_key(|&(s, _)| s);
    for w in intervals.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(HotFormatError::OverlappingRegion {
                reason: "VQFF sub-regions overlap",
            });
        }
    }

    Ok(hdr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn test_wire_struct_sizes_exact() {
        assert_eq!(size_of::<HotWeightsHeader>(), HOT_WEIGHTS_HEADER_SIZE);
        assert_eq!(size_of::<HotTensorDescriptor>(), HOT_TENSOR_DESCRIPTOR_SIZE);
        assert_eq!(
            size_of::<ColdExpertVqFfnHeader>(),
            COLD_EXPERT_VQ_FFN_HEADER_SIZE
        );
    }

    #[test]
    fn test_hot_weights_image_roundtrip_host_tail_bf16_and_guards() {
        let f32_data: Vec<u8> = [1.0f32, -2.5, 3.25, 0.5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let i8_data: Vec<u8> = vec![10u8, 20, 30, 40, 50, 60, 70, 80];
        let i8_scales: Vec<u8> = [0.25f32, 0.5f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bf16_embed: Vec<u8> = vec![0x00, 0x3F, 0x80, 0x3F, 0x00, 0x40, 0x40, 0x40]; // 1x4 BF16

        // 64B header + 3 * 64B descriptors = 256B (64B-aligned)
        let d0_off = 256u64;
        let d1_data_off = 320u64;
        let d1_scale_off = 384u64;
        let d2_embed_off = 448u64;
        let total_len = 512usize;

        // Decoupled Qwen3.6-like topology: hidden=2048 != num_heads(16) * head_dim(256)
        let hdr = HotWeightsHeader::new(
            248_320,
            40,
            4,
            2048,
            512,
            16,
            2,
            256,
            64,
            16,
            32,
            128,
            4,
            256,
            8,
            10_000_000.0,
            1,
            3,
        );
        assert!(hdr.is_deltanet_layer(0));
        assert!(hdr.is_deltanet_layer(1));
        assert!(hdr.is_deltanet_layer(2));
        assert!(!hdr.is_deltanet_layer(3));
        assert!((hdr.rms_eps_f32() - 1e-6).abs() < 1e-12);
        assert!((hdr.rope_theta_f32() - 10_000_000.0).abs() < 1.0);
        assert_eq!(hdr.gqa_attn_dim(), 4096);
        assert_eq!(hdr.delta_conv_dim(), 8192);

        let desc0 = HotTensorDescriptor::new(
            HOT_LAYER_GLOBAL,
            HotTensorRole::FinalNorm,
            HotTensorDtype::F32,
            0,
            1,
            4,
            d0_off,
            f32_data.len() as u64,
            0,
            0,
            compute_hot_tensor_payload_crc32c(&f32_data, &[]),
        );
        let desc1 = HotTensorDescriptor::new(
            0,
            HotTensorRole::DeltaInProjQkv,
            HotTensorDtype::I8RowScale,
            0,
            2,
            4,
            d1_data_off,
            i8_data.len() as u64,
            d1_scale_off,
            i8_scales.len() as u64,
            compute_hot_tensor_payload_crc32c(&i8_data, &i8_scales),
        );
        let desc2 = HotTensorDescriptor::new(
            HOT_LAYER_GLOBAL,
            HotTensorRole::TokenEmbed,
            HotTensorDtype::BF16,
            0,
            1,
            4,
            d2_embed_off,
            bf16_embed.len() as u64,
            0,
            0,
            compute_hot_tensor_payload_crc32c(&bf16_embed, &[]),
        );

        let mut img = vec![0u8; total_len];
        img[0..64].copy_from_slice(&hdr.to_le_bytes());
        img[64..128].copy_from_slice(&desc0.to_le_bytes());
        img[128..192].copy_from_slice(&desc1.to_le_bytes());
        img[192..256].copy_from_slice(&desc2.to_le_bytes());
        img[d0_off as usize..d0_off as usize + f32_data.len()].copy_from_slice(&f32_data);
        img[d1_data_off as usize..d1_data_off as usize + i8_data.len()].copy_from_slice(&i8_data);
        img[d1_scale_off as usize..d1_scale_off as usize + i8_scales.len()]
            .copy_from_slice(&i8_scales);
        img[d2_embed_off as usize..d2_embed_off as usize + bf16_embed.len()]
            .copy_from_slice(&bf16_embed);

        let (parsed_hdr, parsed_descs) =
            validate_hot_weights_image(&img).expect("valid DHHOT002 image");
        assert_eq!(parsed_hdr, hdr);
        assert_eq!(parsed_descs, vec![desc0, desc1, desc2]);

        // Host-tail TokenEmbed excluded from GPU upload end!
        let gpu_end = compute_hot_gpu_upload_end(256, &parsed_descs);
        assert_eq!(gpu_end, d1_scale_off + (i8_scales.len() as u64));
        assert!(gpu_end <= d2_embed_off);

        // Flip a byte in scales -> CRC mismatch must fail closed
        let mut bad_crc = img.clone();
        bad_crc[d1_scale_off as usize] ^= 0xFF;
        assert!(matches!(
            validate_hot_weights_image(&bad_crc),
            Err(HotFormatError::PayloadCrcMismatch { index: 1, .. })
        ));

        // Unaligned data_offset -> must fail closed
        let mut bad_align = img.clone();
        let mut unaligned = desc0;
        unaligned.data_offset = 260;
        bad_align[64..128].copy_from_slice(&unaligned.to_le_bytes());
        assert!(matches!(
            validate_hot_weights_image(&bad_align),
            Err(HotFormatError::UnalignedPayload { index: 0, .. })
        ));

        // Overlapping payload intervals across two distinct descriptors -> must fail closed
        let mut bad_overlap = img.clone();
        let mut desc1_overlap = desc1;
        desc1_overlap.data_offset = d0_off;
        desc1_overlap.payload_crc32c = compute_hot_tensor_payload_crc32c(
            &bad_overlap[d0_off as usize..d0_off as usize + 8],
            &i8_scales,
        );
        bad_overlap[128..192].copy_from_slice(&desc1_overlap.to_le_bytes());
        assert!(matches!(
            validate_hot_weights_image(&bad_overlap),
            Err(HotFormatError::OverlappingRegion { .. })
        ));

        // Duplicate (layer_idx, role, expert_id) across descriptors -> must fail closed
        let mut bad_dup = img.clone();
        let mut desc1_dup = desc0;
        desc1_dup.data_offset = d1_data_off;
        desc1_dup.payload_crc32c = compute_hot_tensor_payload_crc32c(
            &bad_dup[d1_data_off as usize..d1_data_off as usize + 16],
            &[],
        );
        bad_dup[128..192].copy_from_slice(&desc1_dup.to_le_bytes());
        assert!(matches!(
            validate_hot_weights_image(&bad_dup),
            Err(HotFormatError::InvalidDescriptor { index: 1, .. })
        ));

        // rms_eps_micro == 0 -> must fail closed with InvalidTopology
        let mut bad_eps = img.clone();
        let mut zero_eps_hdr = hdr;
        zero_eps_hdr.rms_eps_micro = 0;
        zero_eps_hdr.header_crc32c = zero_eps_hdr.compute_crc32c();
        bad_eps[0..64].copy_from_slice(&zero_eps_hdr.to_le_bytes());
        assert!(matches!(
            validate_hot_weights_image(&bad_eps),
            Err(HotFormatError::InvalidTopology { .. })
        ));

        // I8RowScale with cols not divisible by 4 -> must fail closed with InvalidDescriptor
        let mut bad_cols = img.clone();
        let mut desc1_bad_cols = desc1;
        desc1_bad_cols.cols = 3;
        desc1_bad_cols.data_len = 6;
        desc1_bad_cols.payload_crc32c =
            compute_hot_tensor_payload_crc32c(&i8_data[..6], &i8_scales);
        bad_cols[128..192].copy_from_slice(&desc1_bad_cols.to_le_bytes());
        assert!(matches!(
            validate_hot_weights_image(&bad_cols),
            Err(HotFormatError::InvalidDescriptor { index: 1, .. })
        ));
    }

    #[test]
    fn test_cold_expert_vq_ffn_validation() {
        let hdr = ColdExpertVqFfnHeader::canonical_layout(2048, 512).expect("canonical VQFF");
        assert!(hdr.verify_crc32c());
        assert_eq!(hdr.gate_packed_offset % 64, 0);
        assert_eq!(hdr.up_packed_offset % 64, 0);
        assert_eq!(hdr.down_packed_offset % 64, 0);

        let mut slice = vec![0u8; hdr.total_payload_bytes as usize];
        slice[0..64].copy_from_slice(&hdr.to_le_bytes());
        let parsed = validate_cold_expert_vq_ffn_slice(&slice).expect("valid VQFF slice");
        assert_eq!(parsed, hdr);

        // Break 64B packed alignment and recompute CRC -> must fail alignment check
        let mut bad_hdr = hdr;
        bad_hdr.up_packed_offset += 16;
        bad_hdr.header_crc32c = bad_hdr.compute_crc32c();
        slice[0..64].copy_from_slice(&bad_hdr.to_le_bytes());
        assert!(matches!(
            validate_cold_expert_vq_ffn_slice(&slice),
            Err(HotFormatError::UnalignedPayload { index: 1, .. })
        ));
    }

    #[test]
    fn test_model_arch_spec_presets_and_validation() {
        let q36 = ModelArchSpec::qwen36_35b_a3b();
        q36.validate().expect("valid Qwen3.6 spec");
        assert_eq!(q36.attention_kind_for_layer(0), Some(AttentionKind::GatedDeltaNet));
        assert_eq!(q36.attention_kind_for_layer(3), Some(AttentionKind::Gqa));
        assert_eq!(q36.residual_kind, ResidualKind::Standard);
        assert_eq!(q36.ffn_kind, FfnKind::SparseMoe);
        assert!(!q36.has_ple);

        let q4 = ModelArchSpec::qwen4_35b_a3b();
        q4.validate().expect("valid Qwen4 spec");
        assert_eq!(q4.attention_kind_for_layer(1), Some(AttentionKind::GatedDeltaNet));
        assert_eq!(q4.attention_kind_for_layer(3), Some(AttentionKind::Qsa));
        assert_eq!(q4.residual_kind, ResidualKind::HyperConnection4);
        assert_eq!(q4.hc_count, 4);
        assert_eq!(q4.hc_lowrank, 256);
        assert!(q4.has_ple);
        assert_eq!(q4.ple_layer_indices, vec![1]);
        assert_eq!(q4.qsa_indexer_budget, 2048);
        assert_eq!(q4.qsa_compress_ratio, 4);
        assert_eq!(q4.mtp_num_layers, 1);

        let llama = ModelArchSpec::dense_llama3_like("Llama3-8B", 32, 4096, 14336, 128_256);
        llama.validate().expect("valid Llama3 spec");
        assert_eq!(llama.ffn_kind, FfnKind::DenseSwiGlu);
        assert_eq!(llama.chat_template, ChatTemplateKind::Llama3);

        let gemma = ModelArchSpec::dense_gemma_like("Gemma-9B", 42, 3584, 14336, 256_000);
        gemma.validate().expect("valid Gemma spec");
        assert_eq!(gemma.ffn_kind, FfnKind::DenseGeGlu);
        assert_eq!(gemma.chat_template, ChatTemplateKind::Gemma);

        let mut bad = q4.clone();
        bad.hc_count = 2;
        assert!(matches!(
            bad.validate(),
            Err(HotFormatError::InvalidTopology { .. })
        ));
    }

    #[test]
    fn test_hot_weights_v3_extended_roles_and_v2_rejection() {
        let all_ext = [
            HotTensorRoleExt::HcNorm,
            HotTensorRoleExt::HcMixDown,
            HotTensorRoleExt::HcMixUp,
            HotTensorRoleExt::HcBlockInject,
            HotTensorRoleExt::HcFinalNorm,
            HotTensorRoleExt::HcFinalMixDown,
            HotTensorRoleExt::HcFinalMixUp,
            HotTensorRoleExt::QsaIndexQkProj,
            HotTensorRoleExt::QsaQLayerNorm,
            HotTensorRoleExt::QsaKLayerNorm,
            HotTensorRoleExt::DenseGateProj,
            HotTensorRoleExt::DenseUpProj,
            HotTensorRoleExt::DenseDownProj,
            HotTensorRoleExt::PleConv1d,
            HotTensorRoleExt::PleKeyProj,
            HotTensorRoleExt::PleValueProj,
            HotTensorRoleExt::PleNormConv,
            HotTensorRoleExt::PleNormKey,
            HotTensorRoleExt::PleNormQuery,
            HotTensorRoleExt::PleLayerMultipliers,
            HotTensorRoleExt::MtpFcEmbed,
            HotTensorRoleExt::MtpFcHidden,
            HotTensorRoleExt::MtpPreNormEmbed,
            HotTensorRoleExt::MtpPreNormHidden,
        ];
        for role in all_ext {
            assert_eq!(HotTensorRoleExt::from_u16(role.as_u16()), Some(role));
            assert_eq!(
                HotTensorRoleV3::from_u16(role.as_u16()),
                Some(HotTensorRoleV3::Ext(role))
            );
            // v2 decoder must NOT collide with v3 tags
            assert_eq!(HotTensorRole::from_u16(role.as_u16()), None);
        }

        let f32_data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let d_off = 128u64; // 64B hdr + 64B desc
        let desc_hc = HotTensorDescriptor::new_ext(
            0,
            HotTensorRoleExt::HcNorm,
            HotTensorDtype::F32,
            0,
            1,
            4,
            d_off,
            f32_data.len() as u64,
            0,
            0,
            compute_hot_tensor_payload_crc32c(&f32_data, &[]),
        );
        assert_eq!(desc_hc.role_ext_enum(), Some(HotTensorRoleExt::HcNorm));
        assert_eq!(
            desc_hc.role_v3_enum(),
            Some(HotTensorRoleV3::Ext(HotTensorRoleExt::HcNorm))
        );

        let hdr_v3 = HotWeightsHeader::new(
            248_320, 40, 4, 2048, 512, 16, 2, 256, 64, 16, 32, 128, 4, 256, 8, 10_000_000.0, 1, 1,
        )
        .with_abi_version_v3();
        let mut img = vec![0u8; 256];
        img[0..64].copy_from_slice(&hdr_v3.to_le_bytes());
        img[64..128].copy_from_slice(&desc_hc.to_le_bytes());
        img[128..144].copy_from_slice(&f32_data);

        let (parsed_hdr, parsed_descs) =
            validate_hot_weights_image(&img).expect("v3 image with HcNorm must validate");
        assert_eq!(parsed_hdr.abi_version, SAEBYEOK_HOT_ABI_VERSION_V3);
        assert_eq!(parsed_descs.len(), 1);

        // Downgrading header to v2 while keeping v3-only role MUST fail closed
        let hdr_v2 = HotWeightsHeader::new(
            248_320, 40, 4, 2048, 512, 16, 2, 256, 64, 16, 32, 128, 4, 256, 8, 10_000_000.0, 1, 1,
        );
        img[0..64].copy_from_slice(&hdr_v2.to_le_bytes());
        assert!(matches!(
            validate_hot_weights_image(&img),
            Err(HotFormatError::InvalidDescriptor { index: 0, .. })
        ));
    }
}
