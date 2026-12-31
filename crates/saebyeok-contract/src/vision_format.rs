// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Canonical `.saebyeok-vis` (`DHVIS001`) companion vision weight wire schema for native
//! `Qwen/Qwen3.6-35B-A3B` `Qwen3_5MoeVisionModel` (`27L ViT` + `2x2` `PatchMerger`)
//! (`0` unsafe, `0` OS I/O, `0` external crates).

use core::fmt;
use std::collections::BTreeSet;

use crate::crypto::{crc32c, crc32c_update};
use crate::hot_format::HotTensorDtype;
use crate::tensor_table_common::{
    intervals_are_disjoint, validate_tensor_payload_and_scale_spans, TensorSpanFailure,
};

/// 8-byte file magic for `.saebyeok-vis` (`DHVIS001`) companion vision weight images.
pub const SAEBYEOK_VIS_MAGIC: [u8; 8] = *b"DHVIS001";
/// Canonical `.saebyeok-vis` ABI version (`1`).
pub const SAEBYEOK_VIS_ABI_VERSION: u32 = 1;
/// Fixed serialized size of [`VisionWeightsHeader`] in bytes.
pub const VISION_WEIGHTS_HEADER_SIZE: usize = 64;
/// Fixed serialized size of [`VisionTensorDescriptor`] in bytes.
pub const VISION_TENSOR_DESCRIPTOR_SIZE: usize = 64;
/// Required `64 B` payload alignment for `.saebyeok-vis` tensor data and scales.
pub const VISION_PAYLOAD_ALIGN: usize = 64;
/// Sentinel `layer_idx` for global (non-block-scoped) vision tensors.
pub const VISION_LAYER_GLOBAL: u16 = 0xFFFF;
/// Header flag bit indicating `PatchMerger` applies `norm` after spatial shuffle (`0` for Qwen3.6).
pub const VISION_FLAG_USE_POSTSHUFFLE_NORM: u32 = 1 << 0;

/// Verified `Qwen/Qwen3.6-35B-A3B` `<|vision_start|>` token ID.
pub const QWEN36_VISION_START_TOKEN_ID: u32 = 248_053;
/// Verified `Qwen/Qwen3.6-35B-A3B` `<|vision_end|>` token ID.
pub const QWEN36_VISION_END_TOKEN_ID: u32 = 248_054;
/// Verified `Qwen/Qwen3.6-35B-A3B` `<|image_pad|>` token ID.
pub const QWEN36_IMAGE_TOKEN_ID: u32 = 248_056;

/// Compute the canonical `CRC32C` over a [`VisionTensorDescriptor`]'s `data` bytes
/// chained with its optional `scale` bytes.
#[must_use]
pub fn compute_vision_tensor_payload_crc32c(data: &[u8], scales: &[u8]) -> u32 {
    crc32c_update(crc32c(data), scales)
}

/// Semantic role of a tensor stored in a `.saebyeok-vis` (`DHVIS001`) image.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VisionTensorRole {
    PatchEmbedProjWeight = 1,
    PatchEmbedProjBias = 2,
    PosEmbedWeight = 3,
    MergerNormWeight = 4,
    MergerNormBias = 5,
    MergerLinearFc1Weight = 6,
    MergerLinearFc1Bias = 7,
    MergerLinearFc2Weight = 8,
    MergerLinearFc2Bias = 9,
    BlockNorm1Weight = 20,
    BlockNorm1Bias = 21,
    BlockAttnQkvWeight = 22,
    BlockAttnQkvBias = 23,
    BlockAttnProjWeight = 24,
    BlockAttnProjBias = 25,
    BlockNorm2Weight = 26,
    BlockNorm2Bias = 27,
    BlockMlpFc1Weight = 28,
    BlockMlpFc1Bias = 29,
    BlockMlpFc2Weight = 30,
    BlockMlpFc2Bias = 31,
}

impl VisionTensorRole {
    #[must_use]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::PatchEmbedProjWeight),
            2 => Some(Self::PatchEmbedProjBias),
            3 => Some(Self::PosEmbedWeight),
            4 => Some(Self::MergerNormWeight),
            5 => Some(Self::MergerNormBias),
            6 => Some(Self::MergerLinearFc1Weight),
            7 => Some(Self::MergerLinearFc1Bias),
            8 => Some(Self::MergerLinearFc2Weight),
            9 => Some(Self::MergerLinearFc2Bias),
            20 => Some(Self::BlockNorm1Weight),
            21 => Some(Self::BlockNorm1Bias),
            22 => Some(Self::BlockAttnQkvWeight),
            23 => Some(Self::BlockAttnQkvBias),
            24 => Some(Self::BlockAttnProjWeight),
            25 => Some(Self::BlockAttnProjBias),
            26 => Some(Self::BlockNorm2Weight),
            27 => Some(Self::BlockNorm2Bias),
            28 => Some(Self::BlockMlpFc1Weight),
            29 => Some(Self::BlockMlpFc1Bias),
            30 => Some(Self::BlockMlpFc2Weight),
            31 => Some(Self::BlockMlpFc2Bias),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    #[must_use]
    pub const fn is_global(self) -> bool {
        matches!(
            self,
            Self::PatchEmbedProjWeight
                | Self::PatchEmbedProjBias
                | Self::PosEmbedWeight
                | Self::MergerNormWeight
                | Self::MergerNormBias
                | Self::MergerLinearFc1Weight
                | Self::MergerLinearFc1Bias
                | Self::MergerLinearFc2Weight
                | Self::MergerLinearFc2Bias
        )
    }
}

/// 64-byte little-endian `.saebyeok-vis` (`DHVIS001`) file header (`#[repr(C)]`, zero implicit padding).
///
/// `header_crc32c` covers bytes `0..60` of the canonical LE wire representation.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionWeightsHeader {
    pub magic: [u8; 8],
    pub abi_version: u32,
    pub depth: u16,
    pub num_heads: u16,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub out_hidden_size: u32,
    pub num_position_embeddings: u32,
    pub in_channels: u16,
    pub patch_size: u16,
    pub temporal_patch_size: u16,
    pub spatial_merge_size: u16,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub image_token_id: u32,
    pub flags: u32,
    pub tensor_count: u32,
    pub header_crc32c: u32,
}

impl VisionWeightsHeader {
    /// Construct a canonical `DHVIS001` header and populate `header_crc32c`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        depth: u16,
        num_heads: u16,
        hidden_size: u32,
        intermediate_size: u32,
        out_hidden_size: u32,
        num_position_embeddings: u32,
        in_channels: u16,
        patch_size: u16,
        temporal_patch_size: u16,
        spatial_merge_size: u16,
        vision_start_token_id: u32,
        vision_end_token_id: u32,
        image_token_id: u32,
        flags: u32,
        tensor_count: u32,
    ) -> Self {
        let mut hdr = Self {
            magic: SAEBYEOK_VIS_MAGIC,
            abi_version: SAEBYEOK_VIS_ABI_VERSION,
            depth,
            num_heads,
            hidden_size,
            intermediate_size,
            out_hidden_size,
            num_position_embeddings,
            in_channels,
            patch_size,
            temporal_patch_size,
            spatial_merge_size,
            vision_start_token_id,
            vision_end_token_id,
            image_token_id,
            flags,
            tensor_count,
            header_crc32c: 0,
        };
        hdr.header_crc32c = hdr.compute_crc32c();
        hdr
    }

    /// Canonical `Qwen/Qwen3.6-35B-A3B` `27L ViT` header (`tensor_count = 9 + 27 * 12 = 333`).
    #[must_use]
    pub fn qwen36_default() -> Self {
        Self::new(
            27,
            16,
            1152,
            4304,
            2048,
            2304,
            3,
            16,
            2,
            2,
            QWEN36_VISION_START_TOKEN_ID,
            QWEN36_VISION_END_TOKEN_ID,
            QWEN36_IMAGE_TOKEN_ID,
            0,
            9 + 27 * 12,
        )
    }

    #[must_use]
    pub const fn head_dim(&self) -> usize {
        if self.num_heads == 0 {
            0
        } else {
            (self.hidden_size as usize) / (self.num_heads as usize)
        }
    }

    #[must_use]
    pub const fn patch_input_dim(&self) -> usize {
        (self.in_channels as usize)
            * (self.temporal_patch_size as usize)
            * (self.patch_size as usize)
            * (self.patch_size as usize)
    }

    #[must_use]
    pub const fn merger_hidden_dim(&self) -> usize {
        let m = self.spatial_merge_size as usize;
        (self.hidden_size as usize) * m * m
    }

    #[must_use]
    pub const fn use_postshuffle_norm(&self) -> bool {
        (self.flags & VISION_FLAG_USE_POSTSHUFFLE_NORM) != 0
    }

    #[must_use]
    pub fn pos_grid_side(&self) -> Option<usize> {
        let n = self.num_position_embeddings as usize;
        if n == 0 {
            return None;
        }
        let s = (n as f64).sqrt().round() as usize;
        if s > 0 && s.saturating_mul(s) == n {
            Some(s)
        } else {
            None
        }
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; VISION_WEIGHTS_HEADER_SIZE] {
        let mut buf = [0u8; VISION_WEIGHTS_HEADER_SIZE];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.abi_version.to_le_bytes());
        buf[12..14].copy_from_slice(&self.depth.to_le_bytes());
        buf[14..16].copy_from_slice(&self.num_heads.to_le_bytes());
        buf[16..20].copy_from_slice(&self.hidden_size.to_le_bytes());
        buf[20..24].copy_from_slice(&self.intermediate_size.to_le_bytes());
        buf[24..28].copy_from_slice(&self.out_hidden_size.to_le_bytes());
        buf[28..32].copy_from_slice(&self.num_position_embeddings.to_le_bytes());
        buf[32..34].copy_from_slice(&self.in_channels.to_le_bytes());
        buf[34..36].copy_from_slice(&self.patch_size.to_le_bytes());
        buf[36..38].copy_from_slice(&self.temporal_patch_size.to_le_bytes());
        buf[38..40].copy_from_slice(&self.spatial_merge_size.to_le_bytes());
        buf[40..44].copy_from_slice(&self.vision_start_token_id.to_le_bytes());
        buf[44..48].copy_from_slice(&self.vision_end_token_id.to_le_bytes());
        buf[48..52].copy_from_slice(&self.image_token_id.to_le_bytes());
        buf[52..56].copy_from_slice(&self.flags.to_le_bytes());
        buf[56..60].copy_from_slice(&self.tensor_count.to_le_bytes());
        buf[60..64].copy_from_slice(&self.header_crc32c.to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; VISION_WEIGHTS_HEADER_SIZE]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        Self {
            magic,
            abi_version: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            depth: u16::from_le_bytes([buf[12], buf[13]]),
            num_heads: u16::from_le_bytes([buf[14], buf[15]]),
            hidden_size: u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
            intermediate_size: u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]),
            out_hidden_size: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            num_position_embeddings: u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
            in_channels: u16::from_le_bytes([buf[32], buf[33]]),
            patch_size: u16::from_le_bytes([buf[34], buf[35]]),
            temporal_patch_size: u16::from_le_bytes([buf[36], buf[37]]),
            spatial_merge_size: u16::from_le_bytes([buf[38], buf[39]]),
            vision_start_token_id: u32::from_le_bytes([buf[40], buf[41], buf[42], buf[43]]),
            vision_end_token_id: u32::from_le_bytes([buf[44], buf[45], buf[46], buf[47]]),
            image_token_id: u32::from_le_bytes([buf[48], buf[49], buf[50], buf[51]]),
            flags: u32::from_le_bytes([buf[52], buf[53], buf[54], buf[55]]),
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

/// 64-byte fixed little-endian tensor descriptor following [`VisionWeightsHeader`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionTensorDescriptor {
    pub layer_idx: u16,
    pub role: u16,
    pub dtype: u16,
    pub _pad: u16,
    pub rows: u32,
    pub cols: u32,
    pub data_offset: u64,
    pub data_len: u64,
    pub scale_offset: u64,
    pub scale_len: u64,
    pub payload_crc32c: u32,
    pub reserved: u32,
}

impl VisionTensorDescriptor {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        layer_idx: u16,
        role: VisionTensorRole,
        dtype: HotTensorDtype,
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
    pub const fn role_enum(&self) -> Option<VisionTensorRole> {
        VisionTensorRole::from_u16(self.role)
    }

    #[must_use]
    pub const fn dtype_enum(&self) -> Option<HotTensorDtype> {
        HotTensorDtype::from_u16(self.dtype)
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; VISION_TENSOR_DESCRIPTOR_SIZE] {
        let mut buf = [0u8; VISION_TENSOR_DESCRIPTOR_SIZE];
        buf[0..2].copy_from_slice(&self.layer_idx.to_le_bytes());
        buf[2..4].copy_from_slice(&self.role.to_le_bytes());
        buf[4..6].copy_from_slice(&self.dtype.to_le_bytes());
        buf[6..8].copy_from_slice(&self._pad.to_le_bytes());
        buf[8..12].copy_from_slice(&self.rows.to_le_bytes());
        buf[12..16].copy_from_slice(&self.cols.to_le_bytes());
        buf[16..24].copy_from_slice(&self.data_offset.to_le_bytes());
        buf[24..32].copy_from_slice(&self.data_len.to_le_bytes());
        buf[32..40].copy_from_slice(&self.scale_offset.to_le_bytes());
        buf[40..48].copy_from_slice(&self.scale_len.to_le_bytes());
        buf[48..52].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        buf[52..56].copy_from_slice(&self.reserved.to_le_bytes());
        // Bytes 56..64 remain zero-filled explicit wire tail padding.
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; VISION_TENSOR_DESCRIPTOR_SIZE]) -> Self {
        Self {
            layer_idx: u16::from_le_bytes([buf[0], buf[1]]),
            role: u16::from_le_bytes([buf[2], buf[3]]),
            dtype: u16::from_le_bytes([buf[4], buf[5]]),
            _pad: u16::from_le_bytes([buf[6], buf[7]]),
            rows: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            cols: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            data_offset: u64::from_le_bytes([
                buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
            ]),
            data_len: u64::from_le_bytes([
                buf[24], buf[25], buf[26], buf[27], buf[28], buf[29], buf[30], buf[31],
            ]),
            scale_offset: u64::from_le_bytes([
                buf[32], buf[33], buf[34], buf[35], buf[36], buf[37], buf[38], buf[39],
            ]),
            scale_len: u64::from_le_bytes([
                buf[40], buf[41], buf[42], buf[43], buf[44], buf[45], buf[46], buf[47],
            ]),
            payload_crc32c: u32::from_le_bytes([buf[48], buf[49], buf[50], buf[51]]),
            reserved: u32::from_le_bytes([buf[52], buf[53], buf[54], buf[55]]),
        }
    }
}

/// Fail-closed validation errors for `.saebyeok-vis` (`DHVIS001`) companion vision images.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionFormatError {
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

impl fmt::Display for VisionFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ImageTooSmall { expected, actual } => {
                write!(f, "vision image too small ({actual} B < {expected} B)")
            }
            Self::InvalidMagic => write!(f, "invalid DHVIS001 magic bytes"),
            Self::UnsupportedAbiVersion { got, expected } => {
                write!(f, "unsupported vision ABI version {got} (expected {expected})")
            }
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "vision header CRC32C mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})"
            ),
            Self::InvalidTopology { reason } => write!(f, "invalid vision topology: {reason}"),
            Self::ArithmeticOverflow => write!(f, "checked vision offset/size overflow"),
            Self::DescriptorTableOutOfBounds { needed, image_len } => write!(
                f,
                "vision descriptor table end {needed} exceeds image length {image_len}"
            ),
            Self::InvalidDescriptor { index, reason } => {
                write!(f, "vision descriptor[{index}] invalid: {reason}")
            }
            Self::UnalignedPayload {
                index,
                offset,
                align,
            } => write!(
                f,
                "vision descriptor[{index}] offset {offset} is not {align} B-aligned"
            ),
            Self::PayloadOutOfBounds {
                index,
                offset,
                len,
                image_len,
            } => write!(
                f,
                "vision descriptor[{index}] range [{offset}..+{len}] exceeds image_len {image_len}"
            ),
            Self::PayloadLengthMismatch {
                index,
                expected,
                actual,
            } => write!(
                f,
                "vision descriptor[{index}] byte length {actual} != expected {expected}"
            ),
            Self::PayloadCrcMismatch {
                index,
                expected,
                actual,
            } => write!(
                f,
                "vision descriptor[{index}] payload CRC32C mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})"
            ),
            Self::OverlappingRegion { reason } => {
                write!(f, "overlapping vision payload region: {reason}")
            }
        }
    }
}

impl std::error::Error for VisionFormatError {}

/// Fail-closed validation of `.saebyeok-vis` (`DHVIS001`) header and descriptor table against
/// `image_len`, including duplicate `(layer_idx, role)` and global non-overlapping interval checks.
pub fn validate_vision_weights_metadata(
    image_len: u64,
    hdr_buf: &[u8; VISION_WEIGHTS_HEADER_SIZE],
    desc_table_bytes: &[u8],
) -> Result<(VisionWeightsHeader, Vec<VisionTensorDescriptor>), VisionFormatError> {
    if image_len < VISION_WEIGHTS_HEADER_SIZE as u64 {
        return Err(VisionFormatError::ImageTooSmall {
            expected: VISION_WEIGHTS_HEADER_SIZE,
            actual: image_len as usize,
        });
    }

    let header = VisionWeightsHeader::from_le_bytes(hdr_buf);
    if header.magic != SAEBYEOK_VIS_MAGIC {
        return Err(VisionFormatError::InvalidMagic);
    }
    if header.abi_version != SAEBYEOK_VIS_ABI_VERSION {
        return Err(VisionFormatError::UnsupportedAbiVersion {
            got: header.abi_version,
            expected: SAEBYEOK_VIS_ABI_VERSION,
        });
    }
    let computed_crc = header.compute_crc32c();
    if header.header_crc32c != computed_crc {
        return Err(VisionFormatError::HeaderCrcMismatch {
            expected: header.header_crc32c,
            actual: computed_crc,
        });
    }
    if header.depth == 0
        || header.num_heads == 0
        || header.hidden_size == 0
        || header.intermediate_size == 0
        || header.out_hidden_size == 0
        || header.num_position_embeddings == 0
        || header.in_channels == 0
        || header.patch_size == 0
        || header.temporal_patch_size == 0
        || header.spatial_merge_size == 0
    {
        return Err(VisionFormatError::InvalidTopology {
            reason: "vision topology dimensions must be non-zero",
        });
    }
    if header.hidden_size < 4 || header.hidden_size % 4 != 0 {
        return Err(VisionFormatError::InvalidTopology {
            reason: "vision hidden_size must be >= 4 and divisible by 4",
        });
    }
    if header.intermediate_size < 4 || header.intermediate_size % 4 != 0 {
        return Err(VisionFormatError::InvalidTopology {
            reason: "vision intermediate_size must be >= 4 and divisible by 4",
        });
    }
    if header.out_hidden_size < 4 || header.out_hidden_size % 4 != 0 {
        return Err(VisionFormatError::InvalidTopology {
            reason: "vision out_hidden_size must be >= 4 and divisible by 4",
        });
    }
    if header.hidden_size % u32::from(header.num_heads) != 0 {
        return Err(VisionFormatError::InvalidTopology {
            reason: "vision hidden_size must be divisible by num_heads",
        });
    }
    let head_dim = header.head_dim();
    if head_dim < 4 || head_dim % 4 != 0 {
        return Err(VisionFormatError::InvalidTopology {
            reason: "vision head_dim must be >= 4 and divisible by 4 for 2D axial RoPE",
        });
    }
    if header.pos_grid_side().is_none() {
        return Err(VisionFormatError::InvalidTopology {
            reason: "num_position_embeddings must be a non-zero perfect square",
        });
    }
    if (header.flags & !VISION_FLAG_USE_POSTSHUFFLE_NORM) != 0 {
        return Err(VisionFormatError::InvalidTopology {
            reason: "unknown vision header flags set",
        });
    }
    if header.vision_start_token_id == header.vision_end_token_id
        || header.vision_start_token_id == header.image_token_id
        || header.vision_end_token_id == header.image_token_id
    {
        return Err(VisionFormatError::InvalidTopology {
            reason: "vision special token IDs (start, end, image) must be mutually distinct",
        });
    }

    let desc_bytes = u64::from(header.tensor_count)
        .checked_mul(VISION_TENSOR_DESCRIPTOR_SIZE as u64)
        .ok_or(VisionFormatError::ArithmeticOverflow)?;
    let meta_end = (VISION_WEIGHTS_HEADER_SIZE as u64)
        .checked_add(desc_bytes)
        .ok_or(VisionFormatError::ArithmeticOverflow)?;
    if meta_end > image_len {
        return Err(VisionFormatError::DescriptorTableOutOfBounds {
            needed: meta_end,
            image_len,
        });
    }
    if (desc_table_bytes.len() as u64) < desc_bytes {
        return Err(VisionFormatError::DescriptorTableOutOfBounds {
            needed: desc_bytes,
            image_len: desc_table_bytes.len() as u64,
        });
    }

    let tensor_count = header.tensor_count as usize;
    let mut descriptors = Vec::with_capacity(tensor_count);
    let mut seen_keys: BTreeSet<(u16, u16)> = BTreeSet::new();
    let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(tensor_count.saturating_mul(2));

    for idx in 0..tensor_count {
        let d_off = idx * VISION_TENSOR_DESCRIPTOR_SIZE;
        let mut d_buf = [0u8; VISION_TENSOR_DESCRIPTOR_SIZE];
        d_buf.copy_from_slice(&desc_table_bytes[d_off..d_off + VISION_TENSOR_DESCRIPTOR_SIZE]);
        if d_buf[56..64] != [0u8; 8] {
            return Err(VisionFormatError::InvalidDescriptor {
                index: idx,
                reason: "vision descriptor wire tail padding must be zero",
            });
        }
        let desc = VisionTensorDescriptor::from_le_bytes(&d_buf);
        if desc._pad != 0 || desc.reserved != 0 {
            return Err(VisionFormatError::InvalidDescriptor {
                index: idx,
                reason: "vision descriptor _pad and reserved must be zero",
            });
        }
        let role = desc
            .role_enum()
            .ok_or(VisionFormatError::InvalidDescriptor {
                index: idx,
                reason: "unknown VisionTensorRole",
            })?;
        let dtype = desc
            .dtype_enum()
            .ok_or(VisionFormatError::InvalidDescriptor {
                index: idx,
                reason: "unknown VisionTensorDtype",
            })?;
        if role.is_global() {
            if desc.layer_idx != VISION_LAYER_GLOBAL {
                return Err(VisionFormatError::InvalidDescriptor {
                    index: idx,
                    reason: "global vision tensor must use VISION_LAYER_GLOBAL",
                });
            }
        } else if desc.layer_idx >= header.depth {
            return Err(VisionFormatError::InvalidDescriptor {
                index: idx,
                reason: "block vision tensor layer_idx exceeds depth",
            });
        }
        if !seen_keys.insert((desc.layer_idx, desc.role)) {
            return Err(VisionFormatError::InvalidDescriptor {
                index: idx,
                reason: "duplicate (layer_idx, role) vision tensor descriptor",
            });
        }
        if desc.rows == 0 || desc.cols == 0 {
            return Err(VisionFormatError::InvalidDescriptor {
                index: idx,
                reason: "rows and cols must be non-zero",
            });
        }
        if dtype == HotTensorDtype::I8RowScale && (desc.cols < 4 || desc.cols % 4 != 0) {
            return Err(VisionFormatError::InvalidDescriptor {
                index: idx,
                reason: "I8RowScale cols must be >= 4 and a multiple of 4 for DP4A",
            });
        }

        let elems = u64::from(desc.rows)
            .checked_mul(u64::from(desc.cols))
            .ok_or(VisionFormatError::ArithmeticOverflow)?;
        let (expected_data_len, expected_scale_len) = match dtype {
            HotTensorDtype::F32 => (
                elems
                    .checked_mul(4)
                    .ok_or(VisionFormatError::ArithmeticOverflow)?,
                0u64,
            ),
            HotTensorDtype::I8RowScale => (
                elems,
                u64::from(desc.rows)
                    .checked_mul(4)
                    .ok_or(VisionFormatError::ArithmeticOverflow)?,
            ),
            HotTensorDtype::BF16 => (
                elems
                    .checked_mul(2)
                    .ok_or(VisionFormatError::ArithmeticOverflow)?,
                0u64,
            ),
        };
        if desc.data_len != expected_data_len {
            return Err(VisionFormatError::PayloadLengthMismatch {
                index: idx,
                expected: expected_data_len,
                actual: desc.data_len,
            });
        }
        if desc.scale_len != expected_scale_len {
            return Err(VisionFormatError::PayloadLengthMismatch {
                index: idx,
                expected: expected_scale_len,
                actual: desc.scale_len,
            });
        }

        validate_tensor_payload_and_scale_spans(
            desc.data_offset,
            desc.data_len,
            desc.scale_offset,
            desc.scale_len,
            meta_end,
            image_len,
            VISION_PAYLOAD_ALIGN,
            &mut intervals,
        )
        .map_err(|err| match err {
            TensorSpanFailure::ArithmeticOverflow => VisionFormatError::ArithmeticOverflow,
            TensorSpanFailure::Unaligned { offset, align } => VisionFormatError::UnalignedPayload {
                index: idx,
                offset,
                align,
            },
            TensorSpanFailure::OverlapsHeaderTable { reason } => {
                VisionFormatError::InvalidDescriptor { index: idx, reason }
            }
            TensorSpanFailure::OutOfBounds {
                offset,
                len,
                image_len,
            } => VisionFormatError::PayloadOutOfBounds {
                index: idx,
                offset,
                len,
                image_len,
            },
            TensorSpanFailure::NonZeroScaleOffsetWithZeroLen => {
                VisionFormatError::InvalidDescriptor {
                    index: idx,
                    reason: "scale_offset must be zero when scale_len == 0",
                }
            }
            TensorSpanFailure::DataAndScaleOverlap => VisionFormatError::OverlappingRegion {
                reason: "vision tensor payload/scale byte ranges overlap",
            },
        })?;

        descriptors.push(desc);
    }

    if !intervals_are_disjoint(&mut intervals) {
        return Err(VisionFormatError::OverlappingRegion {
            reason: "vision tensor payload/scale byte ranges overlap",
        });
    }

    Ok((header, descriptors))
}

/// Fail-closed validation of an entire in-memory `.saebyeok-vis` (`DHVIS001`) image,
/// including per-tensor `CRC32C` verification.
pub fn validate_vision_weights_image(
    image: &[u8],
) -> Result<(VisionWeightsHeader, Vec<VisionTensorDescriptor>), VisionFormatError> {
    if image.len() < VISION_WEIGHTS_HEADER_SIZE {
        return Err(VisionFormatError::ImageTooSmall {
            expected: VISION_WEIGHTS_HEADER_SIZE,
            actual: image.len(),
        });
    }
    let mut hdr_buf = [0u8; VISION_WEIGHTS_HEADER_SIZE];
    hdr_buf.copy_from_slice(&image[..VISION_WEIGHTS_HEADER_SIZE]);
    let preview = VisionWeightsHeader::from_le_bytes(&hdr_buf);
    let desc_bytes = (preview.tensor_count as usize)
        .checked_mul(VISION_TENSOR_DESCRIPTOR_SIZE)
        .ok_or(VisionFormatError::ArithmeticOverflow)?;
    let meta_end = VISION_WEIGHTS_HEADER_SIZE
        .checked_add(desc_bytes)
        .ok_or(VisionFormatError::ArithmeticOverflow)?;
    if meta_end > image.len() {
        return Err(VisionFormatError::DescriptorTableOutOfBounds {
            needed: meta_end as u64,
            image_len: image.len() as u64,
        });
    }

    let (header, descriptors) = validate_vision_weights_metadata(
        image.len() as u64,
        &hdr_buf,
        &image[VISION_WEIGHTS_HEADER_SIZE..meta_end],
    )?;

    for (idx, desc) in descriptors.iter().enumerate() {
        let d_start = desc.data_offset as usize;
        let d_end = d_start + desc.data_len as usize;
        let data = &image[d_start..d_end];
        let scales = if desc.scale_len > 0 {
            let s_start = desc.scale_offset as usize;
            let s_end = s_start + desc.scale_len as usize;
            &image[s_start..s_end]
        } else {
            &[]
        };
        let actual_crc = compute_vision_tensor_payload_crc32c(data, scales);
        if actual_crc != desc.payload_crc32c {
            return Err(VisionFormatError::PayloadCrcMismatch {
                index: idx,
                expected: desc.payload_crc32c,
                actual: actual_crc,
            });
        }
    }

    Ok((header, descriptors))
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn test_vision_header_and_descriptor_wire_layout_roundtrip() {
        assert_eq!(size_of::<VisionWeightsHeader>(), VISION_WEIGHTS_HEADER_SIZE);

        let hdr = VisionWeightsHeader::qwen36_default();
        assert_eq!(hdr.magic, SAEBYEOK_VIS_MAGIC);
        assert_eq!(hdr.depth, 27);
        assert_eq!(hdr.num_heads, 16);
        assert_eq!(hdr.head_dim(), 72);
        assert_eq!(hdr.patch_input_dim(), 1536);
        assert_eq!(hdr.merger_hidden_dim(), 4608);
        assert_eq!(hdr.pos_grid_side(), Some(48));
        assert!(!hdr.use_postshuffle_norm());
        assert!(hdr.verify_crc32c());

        let bytes = hdr.to_le_bytes();
        assert_eq!(VisionWeightsHeader::from_le_bytes(&bytes), hdr);

        let desc = VisionTensorDescriptor::new(
            VISION_LAYER_GLOBAL,
            VisionTensorRole::PatchEmbedProjWeight,
            HotTensorDtype::I8RowScale,
            1152,
            1536,
            128,
            1152 * 1536,
            128 + 1152 * 1536,
            1152 * 4,
            0x1234_5678,
        );
        let d_bytes = desc.to_le_bytes();
        assert_eq!(d_bytes.len(), VISION_TENSOR_DESCRIPTOR_SIZE);
        assert_eq!(VisionTensorDescriptor::from_le_bytes(&d_bytes), desc);
    }

    #[test]
    fn test_validate_vision_weights_image_ok_and_fail_closed() {
        let mut hdr = VisionWeightsHeader::new(
            1, 4, 16, 32, 16, 16, 3, 4, 2, 2, 248053, 248054, 248056, 0, 1,
        );
        let data = vec![7u8; 16 * 16];
        let scales = vec![0u8; 16 * 4];
        let crc = compute_vision_tensor_payload_crc32c(&data, &scales);
        let meta_end = VISION_WEIGHTS_HEADER_SIZE + VISION_TENSOR_DESCRIPTOR_SIZE;
        let data_off = meta_end as u64;
        let scale_off = data_off + data.len() as u64;
        let desc = VisionTensorDescriptor::new(
            0,
            VisionTensorRole::BlockAttnProjWeight,
            HotTensorDtype::I8RowScale,
            16,
            16,
            data_off,
            data.len() as u64,
            scale_off,
            scales.len() as u64,
            crc,
        );
        hdr.header_crc32c = hdr.compute_crc32c();

        let mut img = Vec::new();
        img.extend_from_slice(&hdr.to_le_bytes());
        img.extend_from_slice(&desc.to_le_bytes());
        img.extend_from_slice(&data);
        img.extend_from_slice(&scales);

        let (v_hdr, v_descs) = validate_vision_weights_image(&img).expect("valid DHVIS001 image");
        assert_eq!(v_hdr, hdr);
        assert_eq!(v_descs.len(), 1);

        // Corrupt 1 payload byte -> CRC mismatch
        let mut bad = img.clone();
        bad[meta_end] ^= 0x01;
        assert!(matches!(
            validate_vision_weights_image(&bad),
            Err(VisionFormatError::PayloadCrcMismatch { .. })
        ));

        // Corrupt magic -> InvalidMagic
        let mut bad_magic = img;
        bad_magic[0] = b'X';
        assert_eq!(
            validate_vision_weights_image(&bad_magic),
            Err(VisionFormatError::InvalidMagic)
        );
    }
}
