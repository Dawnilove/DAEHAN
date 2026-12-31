// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Phase 4 wire schemas:
//! 1. `DHSLEEP1` (`abi_version = 1`) multi-extent `Gen A/B` double-buffered `Post-Attn(40) MoE(40)`
//!    (`target_layer_idx + 1 == model_num_layers`) zero-drift micro-expert bank format (`0` mutation
//!    of `DHHOT002`/`DHSLAB02`/`DHVIS001` or `PleLookupPort` `640 KiB` `Qwen4 PLE` slots).
//! 2. Linux Wayland seat-isolated motor request primitives (`VirtWayland` non-`seat0` vs
//!    `SharedPrimary` `seat0` `< 10 ms` `evdev` preemption) and CRC32C-guarded `FailureEpisodeRecord`
//!    emitted on `< 0.24 s` atomic rollback (`0` unsafe, `0` OS I/O).

use core::fmt;

use crate::crypto::crc32c;

/// 8-byte wire magic for `DHSLEEP1` multi-extent sleep micro-expert bank images.
pub const SAEBYEOK_SLEEP_MAGIC: [u8; 8] = *b"DHSLEEP1";
/// Canonical `DHSLEEP1` ABI version (`1`).
pub const SAEBYEOK_SLEEP_ABI_VERSION: u32 = 1;
/// Fixed serialized byte width of [`SleepBankHeader`].
pub const SLEEP_BANK_HEADER_SIZE: usize = 64;
/// Fixed serialized byte width of [`SleepSlotDescriptor`].
pub const SLEEP_SLOT_DESCRIPTOR_SIZE: usize = 64;
/// Required `64 B` cacheline alignment for `DHSLEEP1` descriptors and slot payloads.
pub const SLEEP_PAYLOAD_ALIGN_BYTES: u64 = 64;
/// Required `2 MiB` raw-hippocampus / companion extent alignment for `Gen A/B` commits.
pub const SLEEP_EXTENT_ALIGN_BYTES: u64 = 2_097_152;
/// Hard ceiling on modular nascent micro-expert slots in `DHSLEEP1` (`M_max = 16`).
pub const MAX_SLEEP_MICRO_EXPERTS: u16 = 16;
/// Default bottleneck SwiGLU rank for `DHSLEEP1` micro-experts (`r = 64`).
pub const DEFAULT_SLEEP_MICRO_RANK: u32 = 64;
/// Quantization tag `1`: symmetric `I8RowScale` (`w_gate`, `w_up`, `w_down` `i8` + `f32` row scales + `f32` unit key).
pub const SLEEP_QUANT_I8_ROW_SCALE: u8 = 1;

/// Dedicated virtual input vendor ID (`0xDAE4`) filtered out by `saebyeok-gated` `evdev` preemption
/// so AI virtual actuation on `SharedPrimary` never self-triggers human yield.
pub const SAEBYEOK_VIRTUAL_INPUT_VID: u16 = 0xDAE4;
/// Dedicated virtual input product ID (`0x0001`).
pub const SAEBYEOK_VIRTUAL_INPUT_PID: u16 = 0x0001;
/// Linux `<linux/input.h>` `BUS_VIRTUAL` constant (`0x0006`).
pub const LINUX_BUS_VIRTUAL: u16 = 0x0006;

/// Target Linux display/seat isolation mode for GUI motor execution (`openspec/specs/gate-and-rollback` §2).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MotorSurfaceMode {
    /// Background headless Wayland workspace (`WAYLAND_DISPLAY=saebyeok-virt-*`, non-`seat0` / `ID_SEAT=seat_saebyeok`).
    /// Guarantees `0%` physical human cursor/keyboard hijack.
    VirtWayland = 0,
    /// Explicit shared primary desktop (`seat0`), guarded by `< 10 ms` physical `evdev` preemption
    /// and `EV_KEY=0` + `SYN_REPORT` release latch.
    SharedPrimary = 1,
}

impl MotorSurfaceMode {
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::VirtWayland),
            1 => Some(Self::SharedPrimary),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Strictly closed GUI motor primitive (`0` shell, `0` raw command strings).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BoundedGuiOp {
    /// Move pointer within bounded canvas pixel coordinates (`0..=16384`).
    PointerMove { x_px: u16, y_px: u16 },
    /// Click mouse button (`1 = Left`, `2 = Right`, `3 = Middle`) at `(x_px, y_px)`.
    ButtonClick { button: u8, x_px: u16, y_px: u16 },
    /// Tap a bounded Linux `<linux/input-event-codes.h>` keycode (`1..=255`, excluding power/SAK).
    KeyTap { keycode: u16 },
    /// Immediately release all pressed buttons/keys (`EV_KEY=0` + `SYN_REPORT`).
    ReleaseAll,
}

impl BoundedGuiOp {
    /// Fail-closed coordinate/button/keycode bounds check.
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        match *self {
            Self::PointerMove { x_px, y_px } => x_px <= 16_384 && y_px <= 16_384,
            Self::ButtonClick {
                button,
                x_px,
                y_px,
            } => button >= 1 && button <= 3 && x_px <= 16_384 && y_px <= 16_384,
            // Exclude power/sleep/suspend/wakeup/screenlock/wlan/rfkill/sysrq system codes
            Self::KeyTap { keycode } => {
                keycode >= 1
                    && keycode <= 248
                    && keycode != 99
                    && keycode != 116
                    && keycode != 142
                    && keycode != 143
                    && keycode != 152
                    && keycode != 205
                    && keycode != 238
                    && keycode != 247
            }
            Self::ReleaseAll => true,
        }
    }
}

/// Computed `2 MiB`-aligned byte geometry for a `DHSLEEP1` micro-expert bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SleepBankGeometry {
    pub header_and_table_bytes: usize,
    pub per_slot_payload_bytes: usize,
    pub active_generation_bytes: usize,
    pub extents_per_generation: usize,
    pub generation_padded_bytes: usize,
    pub double_buffered_total_bytes: usize,
}

#[must_use]
const fn align_up_usize(val: usize, align: usize) -> Option<usize> {
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

/// Compute exact `64 B`-aligned payload bytes for one `I8RowScale` SwiGLU micro-expert slot:
/// `w_gate [rank, H] i8` + `w_up [rank, H] i8` + `w_down [H, rank] i8`
/// + `s_gate [rank] f32` + `s_up [rank] f32` + `s_down [H] f32` + `key_unit [H] f32`.
#[must_use]
pub const fn dhsleep1_slot_payload_bytes(hidden_dim: u32, rank: u32) -> Option<usize> {
    if hidden_dim == 0 || rank == 0 || hidden_dim > 65_536 || rank > 4096 {
        return None;
    }
    let h = hidden_dim as usize;
    let r = rank as usize;
    let Some(hr) = h.checked_mul(r) else {
        return None;
    };
    if hr % 4 != 0 {
        return None;
    }
    let Some(weights_i8) = hr.checked_mul(3) else {
        return None;
    };
    let scales_f32 = match (2 * r + h).checked_mul(4) {
        Some(v) => v,
        None => return None,
    };
    let key_f32 = match h.checked_mul(4) {
        Some(v) => v,
        None => return None,
    };
    let raw = match weights_i8.checked_add(scales_f32) {
        Some(a) => match a.checked_add(key_f32) {
            Some(b) => b,
            None => return None,
        },
        None => return None,
    };
    align_up_usize(raw, SLEEP_PAYLOAD_ALIGN_BYTES as usize)
}

/// Compute exact `2 MiB`-aligned `Gen A / Gen B` double-buffered geometry for `DHSLEEP1`.
#[must_use]
pub const fn dhsleep1_bank_byte_geometry(
    max_slots: u16,
    hidden_dim: u32,
    rank: u32,
) -> Option<SleepBankGeometry> {
    if max_slots == 0 || max_slots > MAX_SLEEP_MICRO_EXPERTS {
        return None;
    }
    let per_slot = match dhsleep1_slot_payload_bytes(hidden_dim, rank) {
        Some(v) => v,
        None => return None,
    };
    let table_raw = SLEEP_BANK_HEADER_SIZE + (max_slots as usize) * SLEEP_SLOT_DESCRIPTOR_SIZE;
    let header_and_table = match align_up_usize(table_raw, 4096) {
        Some(v) => v,
        None => return None,
    };
    let slots_total = match (max_slots as usize).checked_mul(per_slot) {
        Some(v) => v,
        None => return None,
    };
    let active_bytes = match header_and_table.checked_add(slots_total) {
        Some(v) => v,
        None => return None,
    };
    let extent = SLEEP_EXTENT_ALIGN_BYTES as usize;
    let gen_padded = match align_up_usize(active_bytes, extent) {
        Some(v) => v,
        None => return None,
    };
    let extents_per_gen = gen_padded / extent;
    let total_ab = match gen_padded.checked_mul(2) {
        Some(v) => v,
        None => return None,
    };
    Some(SleepBankGeometry {
        header_and_table_bytes: header_and_table,
        per_slot_payload_bytes: per_slot,
        active_generation_bytes: active_bytes,
        extents_per_generation: extents_per_gen,
        generation_padded_bytes: gen_padded,
        double_buffered_total_bytes: total_ab,
    })
}

/// Fail-closed validation error for `DHSLEEP1` images and `FailureEpisodeRecord` packets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SleepFormatError {
    ImageTooSmall { expected: usize, actual: usize },
    InvalidMagic,
    UnsupportedAbiVersion { got: u32, expected: u32 },
    NonZeroReserved,
    HeaderCrcMismatch { expected: u32, actual: u32 },
    DescriptorCrcMismatch { slot: usize, expected: u32, actual: u32 },
    PayloadCrcMismatch { slot: usize, expected: u32, actual: u32 },
    BankPayloadCrcMismatch { expected: u32, actual: u32 },
    PreAttnPersistedDriftForbidden { target_layer_idx: u32, model_num_layers: u32 },
    InvalidGeometry { reason: &'static str },
    UnalignedOffset { slot: usize, offset: u64 },
    OverlappingOrOutOfBounds { slot: usize },
}

impl fmt::Display for SleepFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ImageTooSmall { expected, actual } => {
                write!(f, "DHSLEEP1 buffer too small ({actual} < {expected} bytes)")
            }
            Self::InvalidMagic => write!(f, "invalid DHSLEEP1 magic"),
            Self::UnsupportedAbiVersion { got, expected } => {
                write!(f, "unsupported DHSLEEP1 ABI {got} (expected {expected})")
            }
            Self::NonZeroReserved => write!(f, "DHSLEEP1 reserved header/descriptor words must be 0"),
            Self::HeaderCrcMismatch { expected, actual } => {
                write!(f, "DHSLEEP1 header CRC32C mismatch (expected {expected:#010x}, got {actual:#010x})")
            }
            Self::DescriptorCrcMismatch { slot, expected, actual } => {
                write!(f, "DHSLEEP1 slot[{slot}] descriptor CRC32C mismatch (expected {expected:#010x}, got {actual:#010x})")
            }
            Self::PayloadCrcMismatch { slot, expected, actual } => {
                write!(f, "DHSLEEP1 slot[{slot}] payload CRC32C mismatch (expected {expected:#010x}, got {actual:#010x})")
            }
            Self::BankPayloadCrcMismatch { expected, actual } => {
                write!(f, "DHSLEEP1 bank payload CRC32C mismatch (expected {expected:#010x}, got {actual:#010x})")
            }
            Self::PreAttnPersistedDriftForbidden {
                target_layer_idx,
                model_num_layers,
            } => {
                write!(
                    f,
                    "DHSLEEP1 persisted micro-expert at layer {target_layer_idx} forbidden for {model_num_layers}L model (Zero-Drift Theorem requires final post-Attn layer)"
                )
            }
            Self::InvalidGeometry { reason } => write!(f, "invalid DHSLEEP1 geometry: {reason}"),
            Self::UnalignedOffset { slot, offset } => {
                write!(f, "DHSLEEP1 slot[{slot}] offset {offset} is not 64B-aligned")
            }
            Self::OverlappingOrOutOfBounds { slot } => {
                write!(f, "DHSLEEP1 slot[{slot}] payload overlaps or exceeds generation bounds")
            }
        }
    }
}

impl std::error::Error for SleepFormatError {}

/// 64-byte little-endian `DHSLEEP1` generation header (`#[repr(C)]`, zero implicit padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SleepBankHeader {
    pub magic: [u8; 8],
    pub abi_version: u32,
    pub flags: u32,
    pub generation_epoch: u64,
    pub target_layer_idx: u32,
    pub model_num_layers: u32,
    pub hidden_dim: u32,
    pub rank: u32,
    pub max_slots: u16,
    pub active_slots: u16,
    pub extents_per_gen: u16,
    pub reserved_u16: u16,
    pub bank_payload_crc32c: u32,
    pub reserved: [u32; 2],
    pub header_crc32c: u32,
}

impl SleepBankHeader {
    #[must_use]
    pub fn new(
        generation_epoch: u64,
        target_layer_idx: u32,
        model_num_layers: u32,
        hidden_dim: u32,
        rank: u32,
        max_slots: u16,
        active_slots: u16,
        extents_per_gen: u16,
        bank_payload_crc32c: u32,
    ) -> Self {
        let mut hdr = Self {
            magic: SAEBYEOK_SLEEP_MAGIC,
            abi_version: SAEBYEOK_SLEEP_ABI_VERSION,
            flags: 0,
            generation_epoch,
            target_layer_idx,
            model_num_layers,
            hidden_dim,
            rank,
            max_slots,
            active_slots,
            extents_per_gen,
            reserved_u16: 0,
            bank_payload_crc32c,
            reserved: [0, 0],
            header_crc32c: 0,
        };
        hdr.header_crc32c = hdr.compute_crc32c();
        hdr
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; SLEEP_BANK_HEADER_SIZE] {
        let mut buf = [0u8; SLEEP_BANK_HEADER_SIZE];
        buf[0..8].copy_from_slice(&self.magic);
        buf[8..12].copy_from_slice(&self.abi_version.to_le_bytes());
        buf[12..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..24].copy_from_slice(&self.generation_epoch.to_le_bytes());
        buf[24..28].copy_from_slice(&self.target_layer_idx.to_le_bytes());
        buf[28..32].copy_from_slice(&self.model_num_layers.to_le_bytes());
        buf[32..36].copy_from_slice(&self.hidden_dim.to_le_bytes());
        buf[36..40].copy_from_slice(&self.rank.to_le_bytes());
        buf[40..42].copy_from_slice(&self.max_slots.to_le_bytes());
        buf[42..44].copy_from_slice(&self.active_slots.to_le_bytes());
        buf[44..46].copy_from_slice(&self.extents_per_gen.to_le_bytes());
        buf[46..48].copy_from_slice(&self.reserved_u16.to_le_bytes());
        buf[48..52].copy_from_slice(&self.bank_payload_crc32c.to_le_bytes());
        buf[52..56].copy_from_slice(&self.reserved[0].to_le_bytes());
        buf[56..60].copy_from_slice(&self.reserved[1].to_le_bytes());
        buf[60..64].copy_from_slice(&self.header_crc32c.to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; SLEEP_BANK_HEADER_SIZE]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&buf[0..8]);
        Self {
            magic,
            abi_version: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            flags: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            generation_epoch: u64::from_le_bytes([
                buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
            ]),
            target_layer_idx: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            model_num_layers: u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
            hidden_dim: u32::from_le_bytes([buf[32], buf[33], buf[34], buf[35]]),
            rank: u32::from_le_bytes([buf[36], buf[37], buf[38], buf[39]]),
            max_slots: u16::from_le_bytes([buf[40], buf[41]]),
            active_slots: u16::from_le_bytes([buf[42], buf[43]]),
            extents_per_gen: u16::from_le_bytes([buf[44], buf[45]]),
            reserved_u16: u16::from_le_bytes([buf[46], buf[47]]),
            bank_payload_crc32c: u32::from_le_bytes([buf[48], buf[49], buf[50], buf[51]]),
            reserved: [
                u32::from_le_bytes([buf[52], buf[53], buf[54], buf[55]]),
                u32::from_le_bytes([buf[56], buf[57], buf[58], buf[59]]),
            ],
            header_crc32c: u32::from_le_bytes([buf[60], buf[61], buf[62], buf[63]]),
        }
    }

    #[must_use]
    pub fn compute_crc32c(&self) -> u32 {
        let raw = self.to_le_bytes();
        crc32c(&raw[0..60])
    }
}

/// 64-byte little-endian descriptor for one micro-expert slot in `DHSLEEP1`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SleepSlotDescriptor {
    pub slot_idx: u16,
    pub occupied: u8,
    pub quant_dtype: u8,
    pub cluster_tag: u32,
    pub tau_margin_bits: u32,
    pub gamma_bits: u32,
    pub data_offset: u64,
    pub data_len: u32,
    pub prevented_rollbacks: u32,
    pub hit_count: u32,
    pub created_epoch: u32,
    pub anchor_kl_micro: u32,
    pub payload_crc32c: u32,
    pub reserved: [u32; 3],
    pub desc_crc32c: u32,
}

impl SleepSlotDescriptor {
    #[must_use]
    pub fn empty(slot_idx: u16) -> Self {
        let mut d = Self {
            slot_idx,
            occupied: 0,
            quant_dtype: 0,
            cluster_tag: 0,
            tau_margin_bits: 0,
            gamma_bits: 0,
            data_offset: 0,
            data_len: 0,
            prevented_rollbacks: 0,
            hit_count: 0,
            created_epoch: 0,
            anchor_kl_micro: 0,
            payload_crc32c: 0,
            reserved: [0; 3],
            desc_crc32c: 0,
        };
        d.desc_crc32c = d.compute_crc32c();
        d
    }

    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; SLEEP_SLOT_DESCRIPTOR_SIZE] {
        let mut buf = [0u8; SLEEP_SLOT_DESCRIPTOR_SIZE];
        buf[0..2].copy_from_slice(&self.slot_idx.to_le_bytes());
        buf[2] = self.occupied;
        buf[3] = self.quant_dtype;
        buf[4..8].copy_from_slice(&self.cluster_tag.to_le_bytes());
        buf[8..12].copy_from_slice(&self.tau_margin_bits.to_le_bytes());
        buf[12..16].copy_from_slice(&self.gamma_bits.to_le_bytes());
        buf[16..24].copy_from_slice(&self.data_offset.to_le_bytes());
        buf[24..28].copy_from_slice(&self.data_len.to_le_bytes());
        buf[28..32].copy_from_slice(&self.prevented_rollbacks.to_le_bytes());
        buf[32..36].copy_from_slice(&self.hit_count.to_le_bytes());
        buf[36..40].copy_from_slice(&self.created_epoch.to_le_bytes());
        buf[40..44].copy_from_slice(&self.anchor_kl_micro.to_le_bytes());
        buf[44..48].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        buf[48..52].copy_from_slice(&self.reserved[0].to_le_bytes());
        buf[52..56].copy_from_slice(&self.reserved[1].to_le_bytes());
        buf[56..60].copy_from_slice(&self.reserved[2].to_le_bytes());
        buf[60..64].copy_from_slice(&self.desc_crc32c.to_le_bytes());
        buf
    }

    #[must_use]
    pub fn from_le_bytes(buf: &[u8; SLEEP_SLOT_DESCRIPTOR_SIZE]) -> Self {
        Self {
            slot_idx: u16::from_le_bytes([buf[0], buf[1]]),
            occupied: buf[2],
            quant_dtype: buf[3],
            cluster_tag: u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            tau_margin_bits: u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
            gamma_bits: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            data_offset: u64::from_le_bytes([
                buf[16], buf[17], buf[18], buf[19], buf[20], buf[21], buf[22], buf[23],
            ]),
            data_len: u32::from_le_bytes([buf[24], buf[25], buf[26], buf[27]]),
            prevented_rollbacks: u32::from_le_bytes([buf[28], buf[29], buf[30], buf[31]]),
            hit_count: u32::from_le_bytes([buf[32], buf[33], buf[34], buf[35]]),
            created_epoch: u32::from_le_bytes([buf[36], buf[37], buf[38], buf[39]]),
            anchor_kl_micro: u32::from_le_bytes([buf[40], buf[41], buf[42], buf[43]]),
            payload_crc32c: u32::from_le_bytes([buf[44], buf[45], buf[46], buf[47]]),
            reserved: [
                u32::from_le_bytes([buf[48], buf[49], buf[50], buf[51]]),
                u32::from_le_bytes([buf[52], buf[53], buf[54], buf[55]]),
                u32::from_le_bytes([buf[56], buf[57], buf[58], buf[59]]),
            ],
            desc_crc32c: u32::from_le_bytes([buf[60], buf[61], buf[62], buf[63]]),
        }
    }

    #[must_use]
    pub fn compute_crc32c(&self) -> u32 {
        let raw = self.to_le_bytes();
        crc32c(&raw[0..60])
    }
}

/// Fail-closed validation of a single `DHSLEEP1` generation image (`Gen A` or `Gen B`).
///
/// Enforces:
/// 1. Magic, ABI `1`, reserved zeroes, and header `CRC32C`.
/// 2. **Zero-Drift `Post-Attn(N) MoE(N)` Theorem**: `target_layer_idx + 1 == model_num_layers`.
/// 3. `64 B` alignment, exact `dhsleep1_slot_payload_bytes` size, pairwise non-overlap, and
///    descriptor + payload + bank `CRC32C`.
pub fn validate_sleep_bank_image(
    bytes: &[u8],
) -> Result<(SleepBankHeader, Vec<SleepSlotDescriptor>), SleepFormatError> {
    if bytes.len() < SLEEP_BANK_HEADER_SIZE {
        return Err(SleepFormatError::ImageTooSmall {
            expected: SLEEP_BANK_HEADER_SIZE,
            actual: bytes.len(),
        });
    }
    let mut hdr_buf = [0u8; SLEEP_BANK_HEADER_SIZE];
    hdr_buf.copy_from_slice(&bytes[0..SLEEP_BANK_HEADER_SIZE]);
    let hdr = SleepBankHeader::from_le_bytes(&hdr_buf);

    if hdr.magic != SAEBYEOK_SLEEP_MAGIC {
        return Err(SleepFormatError::InvalidMagic);
    }
    if hdr.abi_version != SAEBYEOK_SLEEP_ABI_VERSION {
        return Err(SleepFormatError::UnsupportedAbiVersion {
            got: hdr.abi_version,
            expected: SAEBYEOK_SLEEP_ABI_VERSION,
        });
    }
    if hdr.reserved_u16 != 0 || hdr.reserved != [0, 0] {
        return Err(SleepFormatError::NonZeroReserved);
    }
    let actual_hdr_crc = hdr.compute_crc32c();
    if hdr.header_crc32c != actual_hdr_crc {
        return Err(SleepFormatError::HeaderCrcMismatch {
            expected: hdr.header_crc32c,
            actual: actual_hdr_crc,
        });
    }
    if hdr.model_num_layers == 0 || hdr.target_layer_idx.checked_add(1) != Some(hdr.model_num_layers) {
        return Err(SleepFormatError::PreAttnPersistedDriftForbidden {
            target_layer_idx: hdr.target_layer_idx,
            model_num_layers: hdr.model_num_layers,
        });
    }

    let geom = dhsleep1_bank_byte_geometry(hdr.max_slots, hdr.hidden_dim, hdr.rank)
        .ok_or(SleepFormatError::InvalidGeometry {
            reason: "invalid (max_slots, hidden_dim, rank) in DHSLEEP1 header",
        })?;
    if hdr.active_slots > hdr.max_slots {
        return Err(SleepFormatError::InvalidGeometry {
            reason: "active_slots exceeds max_slots",
        });
    }
    if usize::from(hdr.extents_per_gen) != geom.extents_per_generation {
        return Err(SleepFormatError::InvalidGeometry {
            reason: "extents_per_gen mismatch with computed geometry",
        });
    }
    if bytes.len() < geom.active_generation_bytes {
        return Err(SleepFormatError::ImageTooSmall {
            expected: geom.active_generation_bytes,
            actual: bytes.len(),
        });
    }

    let payload_region = &bytes[geom.header_and_table_bytes..geom.active_generation_bytes];
    let actual_bank_crc = crc32c(payload_region);
    if hdr.bank_payload_crc32c != actual_bank_crc {
        return Err(SleepFormatError::BankPayloadCrcMismatch {
            expected: hdr.bank_payload_crc32c,
            actual: actual_bank_crc,
        });
    }

    let mut descriptors = Vec::with_capacity(hdr.max_slots as usize);
    let mut intervals: Vec<(u64, u64, usize)> = Vec::with_capacity(hdr.max_slots as usize);
    let mut occupied_seen: u16 = 0;

    for slot in 0..(hdr.max_slots as usize) {
        let off = SLEEP_BANK_HEADER_SIZE + slot * SLEEP_SLOT_DESCRIPTOR_SIZE;
        let mut d_buf = [0u8; SLEEP_SLOT_DESCRIPTOR_SIZE];
        d_buf.copy_from_slice(&bytes[off..off + SLEEP_SLOT_DESCRIPTOR_SIZE]);
        let desc = SleepSlotDescriptor::from_le_bytes(&d_buf);

        if desc.reserved != [0; 3] {
            return Err(SleepFormatError::NonZeroReserved);
        }
        let actual_dcrc = desc.compute_crc32c();
        if desc.desc_crc32c != actual_dcrc {
            return Err(SleepFormatError::DescriptorCrcMismatch {
                slot,
                expected: desc.desc_crc32c,
                actual: actual_dcrc,
            });
        }
        if usize::from(desc.slot_idx) != slot {
            return Err(SleepFormatError::InvalidGeometry {
                reason: "descriptor slot_idx does not match table position",
            });
        }

        if desc.occupied != 0 {
            occupied_seen += 1;
            if desc.occupied != 1 || desc.quant_dtype != SLEEP_QUANT_I8_ROW_SCALE {
                return Err(SleepFormatError::InvalidGeometry {
                    reason: "invalid occupied flag or quant_dtype",
                });
            }
            let tau = f32::from_bits(desc.tau_margin_bits);
            let gamma = f32::from_bits(desc.gamma_bits);
            if !tau.is_finite() || !gamma.is_finite() || !(0.20..=0.999).contains(&tau) || !(0.0..=4.0).contains(&gamma) {
                return Err(SleepFormatError::InvalidGeometry {
                    reason: "non-finite or out-of-range tau_margin/gamma",
                });
            }
            if desc.data_offset % SLEEP_PAYLOAD_ALIGN_BYTES != 0 {
                return Err(SleepFormatError::UnalignedOffset {
                    slot,
                    offset: desc.data_offset,
                });
            }
            if (desc.data_len as usize) != geom.per_slot_payload_bytes {
                return Err(SleepFormatError::InvalidGeometry {
                    reason: "occupied slot data_len does not match per_slot_payload_bytes",
                });
            }
            let start = desc.data_offset;
            let end = start
                .checked_add(u64::from(desc.data_len))
                .ok_or(SleepFormatError::OverlappingOrOutOfBounds { slot })?;
            let start_usize = usize::try_from(start)
                .map_err(|_| SleepFormatError::OverlappingOrOutOfBounds { slot })?;
            let end_usize = usize::try_from(end)
                .map_err(|_| SleepFormatError::OverlappingOrOutOfBounds { slot })?;
            if start_usize < geom.header_and_table_bytes
                || end_usize > geom.active_generation_bytes
                || end_usize > bytes.len()
            {
                return Err(SleepFormatError::OverlappingOrOutOfBounds { slot });
            }
            let slice = &bytes[start_usize..end_usize];
            let scrc = crc32c(slice);
            if scrc != desc.payload_crc32c {
                return Err(SleepFormatError::PayloadCrcMismatch {
                    slot,
                    expected: desc.payload_crc32c,
                    actual: scrc,
                });
            }
            // Validate finite f32 scales and key_unit inside the 4B-aligned slot payload
            let weights_i8_len = (hdr.hidden_dim as usize)
                .saturating_mul(hdr.rank as usize)
                .saturating_mul(3);
            let float_count = 2 * (hdr.rank as usize) + 2 * (hdr.hidden_dim as usize);
            let floats_end = weights_i8_len.saturating_add(float_count.saturating_mul(4));
            if floats_end <= slice.len() {
                for chunk in slice[weights_i8_len..floats_end].chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    if !v.is_finite() {
                        return Err(SleepFormatError::InvalidGeometry {
                            reason: "non-finite f32 scale or key_unit in occupied sleep slot",
                        });
                    }
                }
            }
            intervals.push((start, end, slot));
        }
        descriptors.push(desc);
    }

    if occupied_seen != hdr.active_slots {
        return Err(SleepFormatError::InvalidGeometry {
            reason: "occupied descriptor count mismatch with active_slots",
        });
    }

    intervals.sort_unstable_by_key(|&(s, e, _)| (s, e));
    for pair in intervals.windows(2) {
        if pair[1].0 < pair[0].1 {
            return Err(SleepFormatError::OverlappingOrOutOfBounds { slot: pair[1].2 });
        }
    }

    Ok((hdr, descriptors))
}

/// CRC32C-verified failure episode record emitted by `saebyeok-gated` upon `< 0.24 s` rollback
/// and consumed by `saebyeokd` strictly for `Layer 39` (`Post-Attn(40) MoE(40)`) sleep distillation.
#[derive(Debug, Clone, PartialEq)]
pub struct FailureEpisodeRecord {
    pub tx_id: String,
    pub session_id: String,
    pub target_layer_idx: u32,
    pub model_num_layers: u32,
    pub cluster_tag: u32,
    pub exit_code: i32,
    pub rollback_elapsed_ms: u32,
    pub sleep_priority_q16: u16,
    pub hidden_post_norm: Vec<f32>,
    pub correction_dir: Vec<f32>,
    pub record_crc32c: u32,
}

impl FailureEpisodeRecord {
    pub fn new(
        tx_id: impl Into<String>,
        session_id: impl Into<String>,
        target_layer_idx: u32,
        model_num_layers: u32,
        cluster_tag: u32,
        exit_code: i32,
        rollback_elapsed_ms: u32,
        sleep_priority_q16: u16,
        hidden_post_norm: Vec<f32>,
        correction_dir: Vec<f32>,
    ) -> Result<Self, SleepFormatError> {
        if model_num_layers == 0 || target_layer_idx.checked_add(1) != Some(model_num_layers) {
            return Err(SleepFormatError::PreAttnPersistedDriftForbidden {
                target_layer_idx,
                model_num_layers,
            });
        }
        if hidden_post_norm.is_empty() || hidden_post_norm.len() != correction_dir.len() {
            return Err(SleepFormatError::InvalidGeometry {
                reason: "FailureEpisodeRecord hidden_post_norm and correction_dir must be non-empty and equal length",
            });
        }
        if !hidden_post_norm.iter().all(|v| v.is_finite())
            || !correction_dir.iter().all(|v| v.is_finite())
        {
            return Err(SleepFormatError::InvalidGeometry {
                reason: "FailureEpisodeRecord contains non-finite float values",
            });
        }
        let mut rec = Self {
            tx_id: tx_id.into(),
            session_id: session_id.into(),
            target_layer_idx,
            model_num_layers,
            cluster_tag,
            exit_code,
            rollback_elapsed_ms,
            sleep_priority_q16,
            hidden_post_norm,
            correction_dir,
            record_crc32c: 0,
        };
        rec.record_crc32c = rec.compute_crc32c();
        Ok(rec)
    }

    #[must_use]
    pub fn compute_crc32c(&self) -> u32 {
        let mut buf = Vec::with_capacity(64 + self.hidden_post_norm.len() * 8);
        buf.extend_from_slice(b"DHFAIL01");
        buf.extend_from_slice(&(self.tx_id.len() as u32).to_le_bytes());
        buf.extend_from_slice(self.tx_id.as_bytes());
        buf.extend_from_slice(&(self.session_id.len() as u32).to_le_bytes());
        buf.extend_from_slice(self.session_id.as_bytes());
        buf.extend_from_slice(&self.target_layer_idx.to_le_bytes());
        buf.extend_from_slice(&self.model_num_layers.to_le_bytes());
        buf.extend_from_slice(&self.cluster_tag.to_le_bytes());
        buf.extend_from_slice(&self.exit_code.to_le_bytes());
        buf.extend_from_slice(&self.rollback_elapsed_ms.to_le_bytes());
        buf.extend_from_slice(&self.sleep_priority_q16.to_le_bytes());
        for &v in &self.hidden_post_norm {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        for &v in &self.correction_dir {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        crc32c(&buf)
    }

    #[must_use]
    pub fn verify_crc32c(&self) -> bool {
        self.model_num_layers > 0
            && self.target_layer_idx.checked_add(1) == Some(self.model_num_layers)
            && !self.hidden_post_norm.is_empty()
            && self.hidden_post_norm.len() == self.correction_dir.len()
            && self.hidden_post_norm.iter().all(|v| v.is_finite())
            && self.correction_dir.iter().all(|v| v.is_finite())
            && self.record_crc32c == self.compute_crc32c()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn test_dhsleep1_geometry_and_zero_drift_validation() {
        assert_eq!(size_of::<SleepBankHeader>(), SLEEP_BANK_HEADER_SIZE);
        assert_eq!(size_of::<SleepSlotDescriptor>(), SLEEP_SLOT_DESCRIPTOR_SIZE);

        let geom = dhsleep1_bank_byte_geometry(16, 2048, 64).expect("geometry 16x2048x64");
        // 3*2048*64 + (128+2048)*4 + 2048*4 = 393216 + 8704 + 8192 = 410112 (exact multiple of 64)
        assert_eq!(geom.per_slot_payload_bytes, 410_112);
        assert_eq!(geom.header_and_table_bytes, 4096);
        assert_eq!(geom.extents_per_generation, 4);
        assert_eq!(geom.double_buffered_total_bytes, 16 * 1024 * 1024);

        // Build minimal 2-slot H=32, r=8 valid image at final layer 39 of 40
        let g_small = dhsleep1_bank_byte_geometry(2, 32, 8).expect("small geom");
        let mut img = vec![0u8; g_small.active_generation_bytes];
        let slot0_off = g_small.header_and_table_bytes;
        let slot0_end = slot0_off + g_small.per_slot_payload_bytes;
        img[slot0_off..slot0_end].fill(0x2A);
        let slot0_crc = crc32c(&img[slot0_off..slot0_end]);

        let mut d0 = SleepSlotDescriptor::empty(0);
        d0.occupied = 1;
        d0.quant_dtype = SLEEP_QUANT_I8_ROW_SCALE;
        d0.cluster_tag = 7;
        d0.tau_margin_bits = 0.65_f32.to_bits();
        d0.gamma_bits = 1.0_f32.to_bits();
        d0.data_offset = slot0_off as u64;
        d0.data_len = g_small.per_slot_payload_bytes as u32;
        d0.payload_crc32c = slot0_crc;
        d0.desc_crc32c = d0.compute_crc32c();
        let d1 = SleepSlotDescriptor::empty(1);

        img[64..128].copy_from_slice(&d0.to_le_bytes());
        img[128..192].copy_from_slice(&d1.to_le_bytes());
        let bank_crc = crc32c(&img[g_small.header_and_table_bytes..]);

        let hdr_ok = SleepBankHeader::new(
            1,
            39,
            40,
            32,
            8,
            2,
            1,
            g_small.extents_per_generation as u16,
            bank_crc,
        );
        img[0..64].copy_from_slice(&hdr_ok.to_le_bytes());
        let (parsed_hdr, parsed_descs) = validate_sleep_bank_image(&img).expect("valid DHSLEEP1");
        assert_eq!(parsed_hdr.target_layer_idx, 39);
        assert_eq!(parsed_descs[0].cluster_tag, 7);

        // Pre-Attn(40) layer 38 MUST fail closed!
        let hdr_bad_layer = SleepBankHeader::new(
            1,
            38,
            40,
            32,
            8,
            2,
            1,
            g_small.extents_per_generation as u16,
            bank_crc,
        );
        img[0..64].copy_from_slice(&hdr_bad_layer.to_le_bytes());
        assert!(matches!(
            validate_sleep_bank_image(&img),
            Err(SleepFormatError::PreAttnPersistedDriftForbidden {
                target_layer_idx: 38,
                model_num_layers: 40
            })
        ));
    }

    #[test]
    fn test_gui_op_bounds_and_failure_episode_crc() {
        assert!(BoundedGuiOp::PointerMove { x_px: 800, y_px: 600 }.is_valid());
        assert!(!BoundedGuiOp::PointerMove { x_px: 20_000, y_px: 10 }.is_valid());
        assert!(!BoundedGuiOp::KeyTap { keycode: 116 }.is_valid()); // POWER blocked!
        assert!(BoundedGuiOp::ReleaseAll.is_valid());

        // Pre-Attn40 failure episode rejected
        assert!(FailureEpisodeRecord::new(
            "tx_01",
            "sess_a",
            20,
            40,
            1,
            1,
            18,
            42_000,
            vec![0.5, -0.5],
            vec![0.1, 0.9]
        )
        .is_err());

        let ok = FailureEpisodeRecord::new(
            "tx_02",
            "sess_a",
            39,
            40,
            1,
            1,
            18,
            42_000,
            vec![0.5, -0.5],
            vec![0.1, 0.9],
        )
        .expect("layer 39 ok");
        assert!(ok.verify_crc32c());
    }
}
