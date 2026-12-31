// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Orthogonal read-only `DHPLE001` Per-Layer Embedding (`PLE`) wire format
//! (`docs/ETHOS.md` Clause 11: `4 KiB`-aligned header + `128` shard descriptors +
//! `NF4_G32` `68 B/row` or `I8RowScale` `132 B/row` sectors + CRC32C validation +
//! checked offset arithmetic; `0` unsafe, `0` OS I/O, `0` external crates).

use core::fmt;

use crate::crypto::crc32c;

/// 8-byte file magic for `.saebyeok-ple` (`DHPLE001`) orthogonal read-only PLE tables.
pub const SAEBYEOK_PLE_MAGIC: [u8; 8] = *b"DHPLE001";
/// Canonical `DHPLE001` ABI version (`1`).
pub const SAEBYEOK_PLE_ABI_VERSION: u32 = 1;
/// 4-byte sector trailer magic (`PLES`).
pub const PLE_SECTOR_TRAILER_MAGIC: [u8; 4] = *b"PLES";
/// `O_DIRECT` sector alignment and fixed header/table/sector size (`4 KiB`).
pub const PLE_SECTOR_BYTES: usize = 4096;
/// Fixed serialized byte length of the `4 KiB`-aligned [`PleFileHeader`] block.
pub const PLE_HEADER_BYTES: usize = PLE_SECTOR_BYTES;
/// Maximum number of checkpoint shards stored in the `4 KiB` shard descriptor table (`128`).
pub const PLE_NUM_SHARDS: usize = 128;
/// Fixed serialized size of one [`PleShardDescriptor`] (`32 B`; `128 * 32 = 4096 B`).
pub const PLE_SHARD_DESCRIPTOR_SIZE: usize = 32;
/// Fixed serialized byte length of the shard descriptor table (`128 * 32 = 4096 B`).
pub const PLE_SHARD_TABLE_BYTES: usize = PLE_NUM_SHARDS * PLE_SHARD_DESCRIPTOR_SIZE;
/// Canonical byte offset where `4 KiB`-aligned sector payloads begin (`8192 B`).
pub const PLE_PAYLOAD_OFFSET_BYTES: u64 = (PLE_HEADER_BYTES + PLE_SHARD_TABLE_BYTES) as u64;
/// Fixed byte length of the per-sector [`PleSectorTrailer`] placed at bytes `4080..4096`.
pub const PLE_SECTOR_TRAILER_BYTES: usize = 16;
/// Start byte offset of [`PleSectorTrailer`] within a `4096 B` sector (`4080`).
pub const PLE_SECTOR_TRAILER_OFFSET: usize = PLE_SECTOR_BYTES - PLE_SECTOR_TRAILER_BYTES;

/// Canonical `Qwen4-35B-A3B` PLE head count (`16 = 8 bigram + 8 trigram`).
pub const PLE_TOTAL_HEADS: usize = 16;
/// Canonical `Qwen4-35B-A3B` PLE head embedding dimension (`128`).
pub const PLE_HEAD_DIM: usize = 128;
/// Canonical `Qwen4-35B-A3B` PLE rows per shard (`1,250,028`).
pub const PLE_CANONICAL_ROWS_PER_SHARD: u32 = 1_250_028;
/// Canonical `Qwen4-35B-A3B` padded PLE vocabulary rows (`128 * 1,250,028 = 160,003,584`).
pub const PLE_CANONICAL_TOTAL_ROWS: u64 =
    (PLE_NUM_SHARDS as u64) * (PLE_CANONICAL_ROWS_PER_SHARD as u64);

/// Packed `NF4_G32` row size: `64 B` 4-bit indices + `2 B` FP16 super-scale + `2 B` 4x4b sub-scales.
pub const PLE_NF4_G32_ROW_BYTES: usize = 68;
/// Complete `NF4_G32` rows packed per `4 KiB` sector (`60 * 68 = 4080 B` + `16 B` trailer).
pub const PLE_NF4_G32_ROWS_PER_SECTOR: usize = 60;
/// Packed `I8RowScale` row size: `128 B` signed `i8` + `4 B` `f32` row scale.
pub const PLE_I8_ROW_BYTES: usize = 132;
/// Complete `I8RowScale` rows packed per `4 KiB` sector (`30 * 132 = 3960 B` + `120 B` pad + `16 B` trailer).
pub const PLE_I8_ROWS_PER_SECTOR: usize = 30;
/// Largest supported row payload size in bytes (`I8RowScale = 132 B`).
pub const PLE_MAX_ROW_BYTES: usize = PLE_I8_ROW_BYTES;

/// Canonical 16-entry NormalFloat4 (`NF4`, Dettmers et al.) quantile codebook stored in [`PleFileHeader`].
pub const PLE_NF4_CODEBOOK_F32: [f32; 16] = [
    -1.0,
    -0.6961928,
    -0.52507305,
    -0.3949175,
    -0.28444138,
    -0.18477343,
    -0.091050036,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.33791524,
    0.44070983,
    0.562617,
    0.72295684,
    1.0,
];

/// Verified `Qwen4-35B-A3B` `SplitMix64` layer multipliers (`layers.1.ple`).
pub const PLE_QWEN4_LAYER_MULTIPLIERS: [u64; 3] = [
    23_703_573_157_769,
    20_109_073_645_365,
    8_052_911_324_071,
];

/// Verified `Qwen4-35B-A3B` 16 head prime vocabulary sizes (`>= 10^7`).
pub const PLE_QWEN4_HEAD_VOCAB_SIZES: [u64; PLE_TOTAL_HEADS] = [
    10_000_019, 10_000_079, 10_000_103, 10_000_121,
    10_000_139, 10_000_141, 10_000_169, 10_000_189,
    10_000_223, 10_000_229, 10_000_247, 10_000_253,
    10_000_261, 10_000_271, 10_000_303, 10_000_339,
];

/// Verified `Qwen4-35B-A3B` cumulative 16 head row offsets.
pub const PLE_QWEN4_HEAD_OFFSETS: [u64; PLE_TOTAL_HEADS] = [
    0, 10_000_019, 20_000_098, 30_000_201,
    40_000_322, 50_000_461, 60_000_602, 70_000_771,
    80_000_960, 90_001_183, 100_001_412, 110_001_659,
    120_001_912, 130_002_173, 140_002_444, 150_002_747,
];

/// Payload row quantization format inside a `DHPLE001` file.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PleQuantKind {
    /// `68 B/row`: 64 B packed 4-bit NF4 indices + 2 B FP16 row super-scale + 2 B 4x4b sub-scales (`60` rows/sector).
    Nf4G32 = 1,
    /// `132 B/row`: 128 B signed `i8` + 4 B `f32` row scale (`30` rows/sector).
    I8RowScale = 2,
}

impl PleQuantKind {
    #[must_use]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            1 => Some(Self::Nf4G32),
            2 => Some(Self::I8RowScale),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }

    /// Exact packed byte length of one `128`-dim PLE row.
    #[must_use]
    pub const fn row_bytes(self) -> usize {
        match self {
            Self::Nf4G32 => PLE_NF4_G32_ROW_BYTES,
            Self::I8RowScale => PLE_I8_ROW_BYTES,
        }
    }

    /// Maximum complete rows stored in one `4 KiB` `O_DIRECT` sector.
    #[must_use]
    pub const fn rows_per_sector(self) -> usize {
        match self {
            Self::Nf4G32 => PLE_NF4_G32_ROWS_PER_SECTOR,
            Self::I8RowScale => PLE_I8_ROWS_PER_SECTOR,
        }
    }
}

/// Fail-closed validation errors for `DHPLE001` files and sectors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PleFormatError {
    ImageTooSmall { expected: u64, actual: u64 },
    InvalidMagic,
    UnsupportedAbiVersion { got: u32, expected: u32 },
    UnknownQuantKind { raw: u16 },
    HeaderCrcMismatch { expected: u32, actual: u32 },
    ShardTableCrcMismatch { expected: u32, actual: u32 },
    InvalidTopology { reason: &'static str },
    UnalignedOffset { offset: u64, align: usize },
    ArithmeticOverflow,
    RowOutOfBounds { row_id: u64, total_rows: u64 },
    InvalidShardDescriptor { shard_index: usize, reason: &'static str },
    SectorMagicMismatch { sector_index: u32 },
    SectorIndexMismatch { expected: u32, actual: u32 },
    SectorValidRowsInvalid { sector_index: u32, valid_rows: u16, max_rows: u16 },
    SectorCrcMismatch { sector_index: u32, expected: u32, actual: u32 },
}

impl fmt::Display for PleFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ImageTooSmall { expected, actual } => {
                write!(f, "DHPLE001 image too small ({actual} B < {expected} B)")
            }
            Self::InvalidMagic => write!(f, "invalid DHPLE001 magic bytes"),
            Self::UnsupportedAbiVersion { got, expected } => {
                write!(f, "unsupported DHPLE001 ABI version {got} (expected {expected})")
            }
            Self::UnknownQuantKind { raw } => write!(f, "unknown DHPLE001 quant_kind {raw}"),
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "DHPLE001 header CRC32C mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})"
            ),
            Self::ShardTableCrcMismatch { expected, actual } => write!(
                f,
                "DHPLE001 shard table CRC32C mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})"
            ),
            Self::InvalidTopology { reason } => write!(f, "invalid DHPLE001 topology: {reason}"),
            Self::UnalignedOffset { offset, align } => {
                write!(f, "DHPLE001 offset {offset} is not {align} B-aligned")
            }
            Self::ArithmeticOverflow => write!(f, "DHPLE001 checked offset/size arithmetic overflow"),
            Self::RowOutOfBounds { row_id, total_rows } => {
                write!(f, "PLE global_row {row_id} out of bounds (total_rows={total_rows})")
            }
            Self::InvalidShardDescriptor { shard_index, reason } => {
                write!(f, "DHPLE001 shard descriptor[{shard_index}] invalid: {reason}")
            }
            Self::SectorMagicMismatch { sector_index } => {
                write!(f, "DHPLE001 sector {sector_index} invalid trailer magic")
            }
            Self::SectorIndexMismatch { expected, actual } => {
                write!(f, "DHPLE001 sector index mismatch (expected {expected}, got {actual})")
            }
            Self::SectorValidRowsInvalid {
                sector_index,
                valid_rows,
                max_rows,
            } => write!(
                f,
                "DHPLE001 sector {sector_index} valid_rows={valid_rows} out of 1..={max_rows}"
            ),
            Self::SectorCrcMismatch {
                sector_index,
                expected,
                actual,
            } => write!(
                f,
                "DHPLE001 sector {sector_index} CRC32C mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})"
            ),
        }
    }
}

impl std::error::Error for PleFormatError {}

/// Canonical `4 KiB`-aligned `DHPLE001` file header (occupies bytes `0..4096`).
///
/// `header_crc32c` is stored in little-endian at bytes `4092..4096` and covers `0..4092`.
#[derive(Debug, Clone, PartialEq)]
pub struct PleFileHeader {
    pub magic: [u8; 8],
    pub abi_version: u32,
    pub quant_kind: u16,
    pub ple_layer_idx: u16,
    pub head_dim: u32,
    pub total_heads: u32,
    pub num_shards: u32,
    pub rows_per_shard: u32,
    pub total_rows: u64,
    pub payload_offset_bytes: u64,
    pub total_sectors: u64,
    pub eos_token_id: u32,
    pub vocab_size: u32,
    pub layer_multipliers: [u64; 3],
    pub head_vocab_sizes: [u64; PLE_TOTAL_HEADS],
    pub head_offsets: [u64; PLE_TOTAL_HEADS],
    pub nf4_codebook: [f32; 16],
    pub shard_table_crc32c: u32,
    pub header_crc32c: u32,
}

impl PleFileHeader {
    /// Construct a `DHPLE001` header and compute its `header_crc32c`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        quant_kind: PleQuantKind,
        ple_layer_idx: u16,
        num_shards: u32,
        rows_per_shard: u32,
        total_rows: u64,
        eos_token_id: u32,
        vocab_size: u32,
        layer_multipliers: [u64; 3],
        head_vocab_sizes: [u64; PLE_TOTAL_HEADS],
        head_offsets: [u64; PLE_TOTAL_HEADS],
        shard_table_crc32c: u32,
    ) -> Self {
        let rps = quant_kind.rows_per_sector() as u64;
        let total_sectors = total_rows.div_ceil(rps);
        let mut hdr = Self {
            magic: SAEBYEOK_PLE_MAGIC,
            abi_version: SAEBYEOK_PLE_ABI_VERSION,
            quant_kind: quant_kind.as_u16(),
            ple_layer_idx,
            head_dim: PLE_HEAD_DIM as u32,
            total_heads: PLE_TOTAL_HEADS as u32,
            num_shards,
            rows_per_shard,
            total_rows,
            payload_offset_bytes: PLE_PAYLOAD_OFFSET_BYTES,
            total_sectors,
            eos_token_id,
            vocab_size,
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            nf4_codebook: PLE_NF4_CODEBOOK_F32,
            shard_table_crc32c,
            header_crc32c: 0,
        };
        hdr.header_crc32c = hdr.compute_crc32c();
        hdr
    }

    #[must_use]
    pub const fn quant_kind_enum(&self) -> Option<PleQuantKind> {
        PleQuantKind::from_u16(self.quant_kind)
    }

    /// Serialize into a fixed `4096`-byte little-endian header block (zero-padded between fields and CRC).
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; PLE_HEADER_BYTES] {
        let mut buf = [0u8; PLE_HEADER_BYTES];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.abi_version.to_le_bytes());
        buf[12..14].copy_from_slice(&self.quant_kind.to_le_bytes());
        buf[14..16].copy_from_slice(&self.ple_layer_idx.to_le_bytes());
        buf[16..20].copy_from_slice(&self.head_dim.to_le_bytes());
        buf[20..24].copy_from_slice(&self.total_heads.to_le_bytes());
        buf[24..28].copy_from_slice(&self.num_shards.to_le_bytes());
        buf[28..32].copy_from_slice(&self.rows_per_shard.to_le_bytes());
        buf[32..40].copy_from_slice(&self.total_rows.to_le_bytes());
        buf[40..48].copy_from_slice(&self.payload_offset_bytes.to_le_bytes());
        buf[48..56].copy_from_slice(&self.total_sectors.to_le_bytes());
        buf[56..60].copy_from_slice(&self.eos_token_id.to_le_bytes());
        buf[60..64].copy_from_slice(&self.vocab_size.to_le_bytes());

        let mut cursor = 64usize;
        for &m in &self.layer_multipliers {
            buf[cursor..cursor + 8].copy_from_slice(&m.to_le_bytes());
            cursor += 8;
        }
        for &vs in &self.head_vocab_sizes {
            buf[cursor..cursor + 8].copy_from_slice(&vs.to_le_bytes());
            cursor += 8;
        }
        for &off in &self.head_offsets {
            buf[cursor..cursor + 8].copy_from_slice(&off.to_le_bytes());
            cursor += 8;
        }
        for &cb in &self.nf4_codebook {
            buf[cursor..cursor + 4].copy_from_slice(&cb.to_le_bytes());
            cursor += 4;
        }
        // cursor == 64 + 24 + 128 + 128 + 64 = 408
        buf[408..412].copy_from_slice(&self.shard_table_crc32c.to_le_bytes());
        buf[4092..4096].copy_from_slice(&self.header_crc32c.to_le_bytes());
        buf
    }

    /// Deserialize from a fixed `4096`-byte little-endian header block.
    #[must_use]
    pub fn from_le_bytes(buf: &[u8; PLE_HEADER_BYTES]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        let mut layer_multipliers = [0u64; 3];
        let mut cursor = 64usize;
        for slot in &mut layer_multipliers {
            *slot = u64::from_le_bytes([
                buf[cursor],
                buf[cursor + 1],
                buf[cursor + 2],
                buf[cursor + 3],
                buf[cursor + 4],
                buf[cursor + 5],
                buf[cursor + 6],
                buf[cursor + 7],
            ]);
            cursor += 8;
        }
        let mut head_vocab_sizes = [0u64; PLE_TOTAL_HEADS];
        for slot in &mut head_vocab_sizes {
            *slot = u64::from_le_bytes([
                buf[cursor],
                buf[cursor + 1],
                buf[cursor + 2],
                buf[cursor + 3],
                buf[cursor + 4],
                buf[cursor + 5],
                buf[cursor + 6],
                buf[cursor + 7],
            ]);
            cursor += 8;
        }
        let mut head_offsets = [0u64; PLE_TOTAL_HEADS];
        for slot in &mut head_offsets {
            *slot = u64::from_le_bytes([
                buf[cursor],
                buf[cursor + 1],
                buf[cursor + 2],
                buf[cursor + 3],
                buf[cursor + 4],
                buf[cursor + 5],
                buf[cursor + 6],
                buf[cursor + 7],
            ]);
            cursor += 8;
        }
        let mut nf4_codebook = [0.0f32; 16];
        for slot in &mut nf4_codebook {
            *slot = f32::from_le_bytes([
                buf[cursor],
                buf[cursor + 1],
                buf[cursor + 2],
                buf[cursor + 3],
            ]);
            cursor += 4;
        }
        Self {
            magic,
            abi_version: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            quant_kind: u16::from_le_bytes([buf[12], buf[13]]),
            ple_layer_idx: u16::from_le_bytes([buf[14], buf[15]]),
            head_dim: u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
            total_heads: u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]),
            num_shards: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            rows_per_shard: u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
            total_rows: u64::from_le_bytes([
                buf[32], buf[33], buf[34], buf[35], buf[36], buf[37], buf[38], buf[39],
            ]),
            payload_offset_bytes: u64::from_le_bytes([
                buf[40], buf[41], buf[42], buf[43], buf[44], buf[45], buf[46], buf[47],
            ]),
            total_sectors: u64::from_le_bytes([
                buf[48], buf[49], buf[50], buf[51], buf[52], buf[53], buf[54], buf[55],
            ]),
            eos_token_id: u32::from_le_bytes([buf[56], buf[57], buf[58], buf[59]]),
            vocab_size: u32::from_le_bytes([buf[60], buf[61], buf[62], buf[63]]),
            layer_multipliers,
            head_vocab_sizes,
            head_offsets,
            nf4_codebook,
            shard_table_crc32c: u32::from_le_bytes([buf[408], buf[409], buf[410], buf[411]]),
            header_crc32c: u32::from_le_bytes([buf[4092], buf[4093], buf[4094], buf[4095]]),
        }
    }

    #[must_use]
    pub fn compute_crc32c(&self) -> u32 {
        let bytes = self.to_le_bytes();
        crc32c(&bytes[0..4092])
    }

    #[must_use]
    pub fn verify_crc32c(&self) -> bool {
        self.header_crc32c == self.compute_crc32c()
    }
}

/// 32-byte little-endian descriptor for one checkpoint shard inside the `128`-entry (`4 KiB`) table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PleShardDescriptor {
    pub shard_id: u32,
    pub row_count: u32,
    pub row_start: u64,
    pub sector_start: u64,
    pub sector_count: u32,
    pub shard_crc32c: u32,
}

impl PleShardDescriptor {
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; PLE_SHARD_DESCRIPTOR_SIZE] {
        let mut buf = [0u8; PLE_SHARD_DESCRIPTOR_SIZE];
        buf[0..4].copy_from_slice(&self.shard_id.to_le_bytes());
        buf[4..8].copy_from_slice(&self.row_count.to_le_bytes());
        buf[8..16].copy_from_slice(&self.row_start.to_le_bytes());
        buf[16..24].copy_from_slice(&self.sector_start.to_le_bytes());
        buf[24..28].copy_from_slice(&self.sector_count.to_le_bytes());
        buf[28..32].copy_from_slice(&self.shard_crc32c.to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; PLE_SHARD_DESCRIPTOR_SIZE]) -> Self {
        Self {
            shard_id: u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            row_count: u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            row_start: u64::from_le_bytes([
                buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
            ]),
            sector_start: u64::from_le_bytes([
                buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
            ]),
            sector_count: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            shard_crc32c: u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
        }
    }
}

/// Serialize up to `128` shard descriptors into a fixed `4 KiB` table and return `(table_bytes, crc32c)`.
pub fn encode_ple_shard_table(
    shards: &[PleShardDescriptor],
) -> Result<([u8; PLE_SHARD_TABLE_BYTES], u32), PleFormatError> {
    if shards.is_empty() || shards.len() > PLE_NUM_SHARDS {
        return Err(PleFormatError::InvalidTopology {
            reason: "shard descriptor count must be in 1..=128",
        });
    }
    let mut table = [0u8; PLE_SHARD_TABLE_BYTES];
    for (idx, desc) in shards.iter().enumerate() {
        let off = idx
            .checked_mul(PLE_SHARD_DESCRIPTOR_SIZE)
            .ok_or(PleFormatError::ArithmeticOverflow)?;
        table[off..off + PLE_SHARD_DESCRIPTOR_SIZE].copy_from_slice(&desc.to_le_bytes());
    }
    let table_crc = crc32c(&table);
    Ok((table, table_crc))
}

/// 16-byte sector integrity trailer stored at bytes `4080..4096` of every `4 KiB` `DHPLE001` sector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleSectorTrailer {
    pub magic: [u8; 4],
    pub sector_index: u32,
    pub valid_rows: u16,
    pub flags: u16,
    pub sector_crc32c: u32,
}

impl PleSectorTrailer {
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; PLE_SECTOR_TRAILER_BYTES] {
        let mut buf = [0u8; PLE_SECTOR_TRAILER_BYTES];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..8].copy_from_slice(&self.sector_index.to_le_bytes());
        buf[8..10].copy_from_slice(&self.valid_rows.to_le_bytes());
        buf[10..12].copy_from_slice(&self.flags.to_le_bytes());
        buf[12..16].copy_from_slice(&self.sector_crc32c.to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; PLE_SECTOR_TRAILER_BYTES]) -> Self {
        Self {
            magic: [buf[0], buf[1], buf[2], buf[3]],
            sector_index: u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            valid_rows: u16::from_le_bytes([buf[8], buf[9]]),
            flags: u16::from_le_bytes([buf[10], buf[11]]),
            sector_crc32c: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
        }
    }
}

/// Stamp the `16 B` trailer and CRC32C (over bytes `0..4092`) into a `4 KiB` `DHPLE001` sector.
pub fn finalize_ple_sector(
    sector: &mut [u8; PLE_SECTOR_BYTES],
    sector_index: u32,
    valid_rows: u16,
    quant: PleQuantKind,
) -> Result<u32, PleFormatError> {
    let max_rows = quant.rows_per_sector() as u16;
    if valid_rows == 0 || valid_rows > max_rows {
        return Err(PleFormatError::SectorValidRowsInvalid {
            sector_index,
            valid_rows,
            max_rows,
        });
    }
    let mut trailer = PleSectorTrailer {
        magic: PLE_SECTOR_TRAILER_MAGIC,
        sector_index,
        valid_rows,
        flags: 0,
        sector_crc32c: 0,
    };
    sector[PLE_SECTOR_TRAILER_OFFSET..PLE_SECTOR_BYTES].copy_from_slice(&trailer.to_le_bytes());
    let crc = crc32c(&sector[0..4092]);
    trailer.sector_crc32c = crc;
    sector[PLE_SECTOR_TRAILER_OFFSET..PLE_SECTOR_BYTES].copy_from_slice(&trailer.to_le_bytes());
    Ok(crc)
}

/// Fail-closed validation of one `4 KiB` `DHPLE001` sector buffer (`magic`, `sector_index`, `valid_rows`, `CRC32C`).
pub fn validate_ple_sector_bytes(
    sector: &[u8; PLE_SECTOR_BYTES],
    expected_sector_index: u32,
    quant: PleQuantKind,
) -> Result<PleSectorTrailer, PleFormatError> {
    let mut t_buf = [0u8; PLE_SECTOR_TRAILER_BYTES];
    t_buf.copy_from_slice(&sector[PLE_SECTOR_TRAILER_OFFSET..PLE_SECTOR_BYTES]);
    let trailer = PleSectorTrailer::from_le_bytes(&t_buf);
    if trailer.magic != PLE_SECTOR_TRAILER_MAGIC {
        return Err(PleFormatError::SectorMagicMismatch {
            sector_index: expected_sector_index,
        });
    }
    if trailer.sector_index != expected_sector_index {
        return Err(PleFormatError::SectorIndexMismatch {
            expected: expected_sector_index,
            actual: trailer.sector_index,
        });
    }
    let max_rows = quant.rows_per_sector() as u16;
    if trailer.valid_rows == 0 || trailer.valid_rows > max_rows {
        return Err(PleFormatError::SectorValidRowsInvalid {
            sector_index: expected_sector_index,
            valid_rows: trailer.valid_rows,
            max_rows,
        });
    }
    let computed = crc32c(&sector[0..4092]);
    if trailer.sector_crc32c != computed {
        return Err(PleFormatError::SectorCrcMismatch {
            sector_index: expected_sector_index,
            expected: trailer.sector_crc32c,
            actual: computed,
        });
    }
    Ok(trailer)
}

/// Checked sector location for a `global_row` inside a `DHPLE001` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleRowDiskLocation {
    pub sector_index: u64,
    pub sector_file_offset: u64,
    pub row_slot_in_sector: usize,
    pub row_byte_offset_in_sector: usize,
    pub row_bytes: usize,
}

/// Compute the exact `4 KiB`-aligned sector offset and in-sector byte offset for `global_row`
/// using strictly checked arithmetic (`checked_mul` / `checked_add`).
pub fn ple_row_disk_location(
    header: &PleFileHeader,
    global_row: u64,
) -> Result<PleRowDiskLocation, PleFormatError> {
    if global_row >= header.total_rows {
        return Err(PleFormatError::RowOutOfBounds {
            row_id: global_row,
            total_rows: header.total_rows,
        });
    }
    let quant = header
        .quant_kind_enum()
        .ok_or(PleFormatError::UnknownQuantKind {
            raw: header.quant_kind,
        })?;
    let rps = quant.rows_per_sector() as u64;
    let sector_index = global_row / rps;
    if sector_index >= header.total_sectors {
        return Err(PleFormatError::RowOutOfBounds {
            row_id: global_row,
            total_rows: header.total_rows,
        });
    }
    let row_slot = usize::try_from(global_row % rps).map_err(|_| PleFormatError::ArithmeticOverflow)?;
    let row_bytes = quant.row_bytes();
    let row_byte_offset = row_slot
        .checked_mul(row_bytes)
        .ok_or(PleFormatError::ArithmeticOverflow)?;
    let row_end = row_byte_offset
        .checked_add(row_bytes)
        .ok_or(PleFormatError::ArithmeticOverflow)?;
    if row_end > PLE_SECTOR_TRAILER_OFFSET {
        return Err(PleFormatError::ArithmeticOverflow);
    }
    let sector_rel_bytes = sector_index
        .checked_mul(PLE_SECTOR_BYTES as u64)
        .ok_or(PleFormatError::ArithmeticOverflow)?;
    let sector_file_offset = header
        .payload_offset_bytes
        .checked_add(sector_rel_bytes)
        .ok_or(PleFormatError::ArithmeticOverflow)?;
    Ok(PleRowDiskLocation {
        sector_index,
        sector_file_offset,
        row_slot_in_sector: row_slot,
        row_byte_offset_in_sector: row_byte_offset,
        row_bytes,
    })
}

/// Fail-closed validation of a `DHPLE001` header and `128`-entry shard descriptor table against `file_len`.
pub fn validate_ple_metadata(
    file_len: u64,
    header_buf: &[u8; PLE_HEADER_BYTES],
    shard_table_buf: &[u8; PLE_SHARD_TABLE_BYTES],
) -> Result<(PleFileHeader, Vec<PleShardDescriptor>), PleFormatError> {
    if file_len < PLE_PAYLOAD_OFFSET_BYTES {
        return Err(PleFormatError::ImageTooSmall {
            expected: PLE_PAYLOAD_OFFSET_BYTES,
            actual: file_len,
        });
    }
    let header = PleFileHeader::from_le_bytes(header_buf);
    if header.magic != SAEBYEOK_PLE_MAGIC {
        return Err(PleFormatError::InvalidMagic);
    }
    if header.abi_version != SAEBYEOK_PLE_ABI_VERSION {
        return Err(PleFormatError::UnsupportedAbiVersion {
            got: header.abi_version,
            expected: SAEBYEOK_PLE_ABI_VERSION,
        });
    }
    let computed_hdr_crc = crc32c(&header_buf[0..4092]);
    if header.header_crc32c != computed_hdr_crc {
        return Err(PleFormatError::HeaderCrcMismatch {
            expected: header.header_crc32c,
            actual: computed_hdr_crc,
        });
    }
    let quant = header
        .quant_kind_enum()
        .ok_or(PleFormatError::UnknownQuantKind {
            raw: header.quant_kind,
        })?;
    if header.head_dim as usize != PLE_HEAD_DIM || header.total_heads as usize != PLE_TOTAL_HEADS {
        return Err(PleFormatError::InvalidTopology {
            reason: "DHPLE001 requires head_dim == 128 and total_heads == 16",
        });
    }
    if header.num_shards == 0 || (header.num_shards as usize) > PLE_NUM_SHARDS {
        return Err(PleFormatError::InvalidTopology {
            reason: "DHPLE001 num_shards must be in 1..=128",
        });
    }
    if header.rows_per_shard == 0 || header.total_rows == 0 || header.vocab_size == 0 {
        return Err(PleFormatError::InvalidTopology {
            reason: "DHPLE001 rows_per_shard, total_rows, and vocab_size must be non-zero",
        });
    }
    let max_capacity_rows = u64::from(header.num_shards)
        .checked_mul(u64::from(header.rows_per_shard))
        .ok_or(PleFormatError::ArithmeticOverflow)?;
    if header.total_rows > max_capacity_rows {
        return Err(PleFormatError::InvalidTopology {
            reason: "total_rows exceeds num_shards * rows_per_shard",
        });
    }
    if header.payload_offset_bytes < PLE_PAYLOAD_OFFSET_BYTES
        || header.payload_offset_bytes % (PLE_SECTOR_BYTES as u64) != 0
    {
        return Err(PleFormatError::UnalignedOffset {
            offset: header.payload_offset_bytes,
            align: PLE_SECTOR_BYTES,
        });
    }
    let expected_sectors = header.total_rows.div_ceil(quant.rows_per_sector() as u64);
    if header.total_sectors != expected_sectors {
        return Err(PleFormatError::InvalidTopology {
            reason: "total_sectors does not match ceil(total_rows / rows_per_sector)",
        });
    }
    let payload_bytes = header
        .total_sectors
        .checked_mul(PLE_SECTOR_BYTES as u64)
        .ok_or(PleFormatError::ArithmeticOverflow)?;
    let required_file_len = header
        .payload_offset_bytes
        .checked_add(payload_bytes)
        .ok_or(PleFormatError::ArithmeticOverflow)?;
    if file_len < required_file_len {
        return Err(PleFormatError::ImageTooSmall {
            expected: required_file_len,
            actual: file_len,
        });
    }
    if header.nf4_codebook.iter().any(|v| !v.is_finite()) {
        return Err(PleFormatError::InvalidTopology {
            reason: "nf4_codebook entries must be finite",
        });
    }
    let mut prev_head_end = 0u64;
    for h in 0..PLE_TOTAL_HEADS {
        let hv = header.head_vocab_sizes[h];
        let ho = header.head_offsets[h];
        if hv == 0 {
            return Err(PleFormatError::InvalidTopology {
                reason: "head_vocab_sizes entries must be non-zero",
            });
        }
        if h > 0 && ho < prev_head_end {
            return Err(PleFormatError::InvalidTopology {
                reason: "head_offsets must be monotonically non-overlapping",
            });
        }
        let h_end = ho.checked_add(hv).ok_or(PleFormatError::ArithmeticOverflow)?;
        prev_head_end = h_end;
    }
    if header.total_rows >= header.head_vocab_sizes[0] && prev_head_end > header.total_rows {
        return Err(PleFormatError::InvalidTopology {
            reason: "head_offsets + head_vocab_sizes exceeds total_rows",
        });
    }

    let computed_shard_crc = crc32c(shard_table_buf);
    if header.shard_table_crc32c != computed_shard_crc {
        return Err(PleFormatError::ShardTableCrcMismatch {
            expected: header.shard_table_crc32c,
            actual: computed_shard_crc,
        });
    }

    let rps = quant.rows_per_sector() as u64;
    let n_shards = header.num_shards as usize;
    let mut shards = Vec::with_capacity(n_shards);
    let mut expected_row_start = 0u64;
    for idx in 0..n_shards {
        let off = idx * PLE_SHARD_DESCRIPTOR_SIZE;
        let s_buf: &[u8; PLE_SHARD_DESCRIPTOR_SIZE] = shard_table_buf
            [off..off + PLE_SHARD_DESCRIPTOR_SIZE]
            .try_into()
            .expect("exact shard descriptor slice");
        let desc = PleShardDescriptor::from_le_bytes(s_buf);
        if desc.shard_id as usize != idx {
            return Err(PleFormatError::InvalidShardDescriptor {
                shard_index: idx,
                reason: "shard_id mismatch with descriptor index",
            });
        }
        if desc.row_start != expected_row_start {
            return Err(PleFormatError::InvalidShardDescriptor {
                shard_index: idx,
                reason: "non-contiguous shard row_start",
            });
        }
        if desc.row_count == 0 || desc.row_count > header.rows_per_shard {
            return Err(PleFormatError::InvalidShardDescriptor {
                shard_index: idx,
                reason: "shard row_count out of 1..=rows_per_shard",
            });
        }
        let next_row = desc
            .row_start
            .checked_add(u64::from(desc.row_count))
            .ok_or(PleFormatError::ArithmeticOverflow)?;
        if next_row > header.total_rows {
            return Err(PleFormatError::InvalidShardDescriptor {
                shard_index: idx,
                reason: "shard row range exceeds total_rows",
            });
        }
        let expected_sector_start = desc.row_start / rps;
        let expected_sector_end = next_row.div_ceil(rps);
        let sector_end = desc
            .sector_start
            .checked_add(u64::from(desc.sector_count))
            .ok_or(PleFormatError::ArithmeticOverflow)?;
        if desc.sector_count == 0
            || sector_end > header.total_sectors
            || desc.sector_start != expected_sector_start
            || sector_end != expected_sector_end
        {
            return Err(PleFormatError::InvalidShardDescriptor {
                shard_index: idx,
                reason: "shard sector_start/sector_count mismatch or exceeds total_sectors",
            });
        }
        expected_row_start = next_row;
        shards.push(desc);
    }
    if expected_row_start != header.total_rows {
        return Err(PleFormatError::InvalidTopology {
            reason: "shard descriptors do not cover total_rows",
        });
    }

    Ok((header, shards))
}

/// Fail-closed validation of a complete in-memory `DHPLE001` image (header, shard table, and every sector CRC32C).
pub fn validate_ple_image(
    image: &[u8],
) -> Result<(PleFileHeader, Vec<PleShardDescriptor>), PleFormatError> {
    if (image.len() as u64) < PLE_PAYLOAD_OFFSET_BYTES {
        return Err(PleFormatError::ImageTooSmall {
            expected: PLE_PAYLOAD_OFFSET_BYTES,
            actual: image.len() as u64,
        });
    }
    let hdr_buf: &[u8; PLE_HEADER_BYTES] = image[0..PLE_HEADER_BYTES]
        .try_into()
        .expect("exact PLE header slice");
    let table_buf: &[u8; PLE_SHARD_TABLE_BYTES] = image
        [PLE_HEADER_BYTES..PLE_HEADER_BYTES + PLE_SHARD_TABLE_BYTES]
        .try_into()
        .expect("exact PLE shard table slice");

    let (header, shards) = validate_ple_metadata(image.len() as u64, hdr_buf, table_buf)?;
    let quant = header
        .quant_kind_enum()
        .ok_or(PleFormatError::UnknownQuantKind {
            raw: header.quant_kind,
        })?;
    let rps = quant.rows_per_sector() as u64;

    for s_idx in 0..header.total_sectors {
        let sec_off_u64 = header
            .payload_offset_bytes
            .checked_add(
                s_idx
                    .checked_mul(PLE_SECTOR_BYTES as u64)
                    .ok_or(PleFormatError::ArithmeticOverflow)?,
            )
            .ok_or(PleFormatError::ArithmeticOverflow)?;
        let sec_off = usize::try_from(sec_off_u64).map_err(|_| PleFormatError::ArithmeticOverflow)?;
        let sec_end = sec_off
            .checked_add(PLE_SECTOR_BYTES)
            .ok_or(PleFormatError::ArithmeticOverflow)?;
        if sec_end > image.len() {
            return Err(PleFormatError::ImageTooSmall {
                expected: sec_end as u64,
                actual: image.len() as u64,
            });
        }
        let sec_ref: &[u8; PLE_SECTOR_BYTES] = image[sec_off..sec_end]
            .try_into()
            .expect("exact 4096 B PLE sector slice");
        let s_u32 = u32::try_from(s_idx).map_err(|_| PleFormatError::ArithmeticOverflow)?;
        let trailer = validate_ple_sector_bytes(sec_ref, s_u32, quant)?;
        let expected_rows = if s_idx + 1 < header.total_sectors {
            rps as u16
        } else {
            let rem = header.total_rows - s_idx * rps;
            rem as u16
        };
        if trailer.valid_rows != expected_rows {
            return Err(PleFormatError::SectorValidRowsInvalid {
                sector_index: s_u32,
                valid_rows: trailer.valid_rows,
                max_rows: expected_rows,
            });
        }
    }

    Ok((header, shards))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_valid_image(quant: PleQuantKind, num_shards: u32, rows_per_shard: u32) -> Vec<u8> {
        let total_rows = u64::from(num_shards) * u64::from(rows_per_shard);
        let rps = quant.rows_per_sector() as u64;
        let total_sectors = total_rows.div_ceil(rps);

        let mut shards = Vec::with_capacity(num_shards as usize);
        for s in 0..num_shards {
            let row_start = u64::from(s) * u64::from(rows_per_shard);
            let row_end = row_start + u64::from(rows_per_shard);
            let sector_start = row_start / rps;
            let sector_end = row_end.div_ceil(rps);
            shards.push(PleShardDescriptor {
                shard_id: s,
                row_count: rows_per_shard,
                row_start,
                sector_start,
                sector_count: (sector_end - sector_start) as u32,
                shard_crc32c: 0xA5A5_0000 ^ s,
            });
        }
        let (table_bytes, table_crc) = encode_ple_shard_table(&shards).expect("encode shard table");
        let hdr = PleFileHeader::new(
            quant,
            1,
            num_shards,
            rows_per_shard,
            total_rows,
            248_044,
            248_320,
            PLE_QWEN4_LAYER_MULTIPLIERS,
            PLE_QWEN4_HEAD_VOCAB_SIZES,
            PLE_QWEN4_HEAD_OFFSETS,
            table_crc,
        );
        let mut img = vec![0u8; PLE_PAYLOAD_OFFSET_BYTES as usize + (total_sectors as usize) * PLE_SECTOR_BYTES];
        img[0..PLE_HEADER_BYTES].copy_from_slice(&hdr.to_le_bytes());
        img[PLE_HEADER_BYTES..PLE_HEADER_BYTES + PLE_SHARD_TABLE_BYTES]
            .copy_from_slice(&table_bytes);

        let row_bytes = quant.row_bytes();
        for sec_idx in 0..total_sectors {
            let valid_rows = if sec_idx + 1 < total_sectors {
                rps as u16
            } else {
                (total_rows - sec_idx * rps) as u16
            };
            let mut sector = [0u8; PLE_SECTOR_BYTES];
            for r in 0..usize::from(valid_rows) {
                let off = r * row_bytes;
                sector[off] = ((sec_idx as usize + r) & 0xFF) as u8;
                sector[off + row_bytes - 1] = 0x5A;
            }
            finalize_ple_sector(&mut sector, sec_idx as u32, valid_rows, quant)
                .expect("finalize sector");
            let dst = PLE_PAYLOAD_OFFSET_BYTES as usize + (sec_idx as usize) * PLE_SECTOR_BYTES;
            img[dst..dst + PLE_SECTOR_BYTES].copy_from_slice(&sector);
        }
        img
    }

    #[test]
    fn test_dhple001_nf4_g32_and_i8_roundtrip_and_locations() {
        for quant in [PleQuantKind::Nf4G32, PleQuantKind::I8RowScale] {
            let img = build_valid_image(quant, 4, 35); // 140 rows
            let (hdr, shards) = validate_ple_image(&img).expect("valid DHPLE001 image");
            assert_eq!(hdr.quant_kind_enum(), Some(quant));
            assert_eq!(shards.len(), 4);
            assert_eq!(hdr.total_rows, 140);
            assert_eq!(hdr.payload_offset_bytes, PLE_PAYLOAD_OFFSET_BYTES);
            assert!(hdr.verify_crc32c());

            let loc0 = ple_row_disk_location(&hdr, 0).expect("row 0 loc");
            assert_eq!(loc0.sector_index, 0);
            assert_eq!(loc0.sector_file_offset, 8192);
            assert_eq!(loc0.row_byte_offset_in_sector, 0);
            assert_eq!(loc0.row_bytes, quant.row_bytes());

            let loc_last = ple_row_disk_location(&hdr, 139).expect("last row loc");
            assert_eq!(loc_last.sector_index, hdr.total_sectors - 1);
            assert_eq!(loc_last.sector_file_offset % (PLE_SECTOR_BYTES as u64), 0);

            assert!(matches!(
                ple_row_disk_location(&hdr, 140),
                Err(PleFormatError::RowOutOfBounds { row_id: 140, total_rows: 140 })
            ));
        }
    }

    #[test]
    fn test_dhple001_crc_and_corruption_fail_closed() {
        let img = build_valid_image(PleQuantKind::Nf4G32, 2, 65); // 130 rows -> 3 sectors

        // 1. Corrupt header byte -> HeaderCrcMismatch
        let mut bad_hdr = img.clone();
        bad_hdr[100] ^= 0x01;
        assert!(matches!(
            validate_ple_image(&bad_hdr),
            Err(PleFormatError::HeaderCrcMismatch { .. })
        ));

        // 2. Corrupt shard table byte -> ShardTableCrcMismatch
        let mut bad_table = img.clone();
        bad_table[PLE_HEADER_BYTES + 12] ^= 0x80;
        assert!(matches!(
            validate_ple_image(&bad_table),
            Err(PleFormatError::ShardTableCrcMismatch { .. })
        ));

        // 3. Corrupt payload byte in sector 1 -> SectorCrcMismatch
        let mut bad_sec = img.clone();
        bad_sec[PLE_PAYLOAD_OFFSET_BYTES as usize + PLE_SECTOR_BYTES + 7] ^= 0xFF;
        assert!(matches!(
            validate_ple_image(&bad_sec),
            Err(PleFormatError::SectorCrcMismatch { sector_index: 1, .. })
        ));

        // 4. Truncated image -> ImageTooSmall
        let trunc = &img[..img.len() - 10];
        assert!(matches!(
            validate_ple_image(trunc),
            Err(PleFormatError::ImageTooSmall { .. })
        ));
    }

    #[test]
    fn test_dhple001_checked_overflow_guards() {
        let mut hdr = PleFileHeader::new(
            PleQuantKind::Nf4G32,
            1,
            128,
            PLE_CANONICAL_ROWS_PER_SHARD,
            PLE_CANONICAL_TOTAL_ROWS,
            248_044,
            248_320,
            PLE_QWEN4_LAYER_MULTIPLIERS,
            PLE_QWEN4_HEAD_VOCAB_SIZES,
            PLE_QWEN4_HEAD_OFFSETS,
            0,
        );
        // Canonical Qwen4 total sectors = ceil(160,003,584 / 60) = 2,666,727
        assert_eq!(hdr.total_sectors, 2_666_727);
        let loc_max = ple_row_disk_location(&hdr, PLE_CANONICAL_TOTAL_ROWS - 1)
            .expect("canonical Qwen4 last row location");
        assert_eq!(loc_max.sector_index, 2_666_726);
        assert_eq!(loc_max.sector_file_offset % 4096, 0);

        // Overflow payload_offset_bytes + sector_rel_bytes must fail closed
        hdr.payload_offset_bytes = u64::MAX - 4095;
        assert!(matches!(
            ple_row_disk_location(&hdr, 60),
            Err(PleFormatError::ArithmeticOverflow)
        ));
    }
}
