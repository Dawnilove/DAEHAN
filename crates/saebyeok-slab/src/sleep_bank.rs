// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! `DHSLEEP1` multi-extent `2 MiB` `Gen A / Gen B` double-buffered zero-drift sleep micro-expert
//! bank codec, ping-pong persistence (`model.saebyeok-sleep`), utility-weighted slot management,
//! and reader-safe `Arc` hot-swap store (`100%` safe Rust, `0` `unsafe`).

use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, RwLock};

use saebyeok_contract::{
    crc32c, dhsleep1_bank_byte_geometry, dhsleep1_slot_payload_bytes, validate_sleep_bank_image,
    SleepBankGeometry, SleepBankHeader, SleepFormatError, SleepSlotDescriptor,
    MAX_SLEEP_MICRO_EXPERTS, SLEEP_BANK_HEADER_SIZE, SLEEP_EXTENT_ALIGN_BYTES,
    SLEEP_QUANT_I8_ROW_SCALE, SLEEP_SLOT_DESCRIPTOR_SIZE,
};
use saebyeok_core::{score_sleep_slot_utility, DistilledSleepSlotI8};

use crate::aligned_arena::{
    AlignedArena, ArenaError, DirectArenaReader, DirectArenaWriter, DirectIoError, DirectReadReq,
    DirectWriteReq, HUGEPAGE_ALIGN,
};

pub use crate::artifact_paths::{DEFAULT_SLEEP_BANK_FILENAME, LEGACY_SLEEP_BANK_FILENAME};

/// Active generation slot inside a double-buffered `DHSLEEP1` `Gen A / Gen B` bank file.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SleepGenerationSlot {
    GenA = 0,
    GenB = 1,
}

impl SleepGenerationSlot {
    #[must_use]
    pub const fn other(self) -> Self {
        match self {
            Self::GenA => Self::GenB,
            Self::GenB => Self::GenA,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::GenA => "GenA",
            Self::GenB => "GenB",
        }
    }

    #[must_use]
    pub const fn byte_offset(self, geom: &SleepBankGeometry) -> u64 {
        match self {
            Self::GenA => 0,
            Self::GenB => geom.generation_padded_bytes as u64,
        }
    }
}

/// Fail-closed error returned by `DHSLEEP1` codec, persistence, and recovery operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SleepBankError {
    Format(SleepFormatError),
    Arena(ArenaError),
    DirectIo(DirectIoError),
    Io {
        path: String,
        reason: String,
    },
    InvalidSlotPayload {
        slot_idx: usize,
        reason: &'static str,
    },
    TooManySlots {
        count: usize,
        max_slots: u16,
    },
    NoValidGeneration {
        gen_a_err: String,
        gen_b_err: String,
    },
    TopologyMismatch {
        expected_layers: Option<u32>,
        got_layers: u32,
        expected_hidden_dim: Option<u32>,
        got_hidden_dim: u32,
    },
    EpochOverflow,
}

impl fmt::Display for SleepBankError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(e) => write!(f, "DHSLEEP1 format error: {e}"),
            Self::Arena(e) => write!(f, "DHSLEEP1 arena error: {e}"),
            Self::DirectIo(e) => write!(f, "DHSLEEP1 direct I/O error: {e}"),
            Self::Io { path, reason } => write!(f, "DHSLEEP1 I/O error on '{path}': {reason}"),
            Self::InvalidSlotPayload { slot_idx, reason } => {
                write!(f, "DHSLEEP1 slot[{slot_idx}] payload invalid: {reason}")
            }
            Self::TooManySlots { count, max_slots } => {
                write!(f, "DHSLEEP1 slot count {count} exceeds max_slots {max_slots}")
            }
            Self::NoValidGeneration {
                gen_a_err,
                gen_b_err,
            } => {
                write!(
                    f,
                    "DHSLEEP1 Gen A/B recovery failed (GenA: {gen_a_err}; GenB: {gen_b_err})"
                )
            }
            Self::TopologyMismatch {
                expected_layers,
                got_layers,
                expected_hidden_dim,
                got_hidden_dim,
            } => {
                write!(
                    f,
                    "DHSLEEP1 topology mismatch (expected layers={expected_layers:?} hidden={expected_hidden_dim:?}, got layers={got_layers} hidden={got_hidden_dim})"
                )
            }
            Self::EpochOverflow => write!(f, "DHSLEEP1 generation_epoch overflowed u64"),
        }
    }
}

impl std::error::Error for SleepBankError {}

impl From<SleepFormatError> for SleepBankError {
    fn from(value: SleepFormatError) -> Self {
        Self::Format(value)
    }
}

impl From<ArenaError> for SleepBankError {
    fn from(value: ArenaError) -> Self {
        Self::Arena(value)
    }
}

impl From<DirectIoError> for SleepBankError {
    fn from(value: DirectIoError) -> Self {
        Self::DirectIo(value)
    }
}

/// Outcome of upserting a distilled micro-expert slot into a bounded `DHSLEEP1` table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SleepSlotUpsertOutcome {
    UpdatedExisting {
        slot_idx: usize,
        cluster_tag: u32,
        prevented_rollbacks: u32,
    },
    InsertedFree {
        slot_idx: usize,
        cluster_tag: u32,
    },
    EvictedLowestUtility {
        slot_idx: usize,
        evicted_cluster_tag: u32,
        evicted_utility: f64,
        new_cluster_tag: u32,
    },
}

/// Upsert `new_slot` into `slots` (bounded by `max_slots <= MAX_SLEEP_MICRO_EXPERTS`):
/// - Updates the matching `cluster_tag` slot in place (incrementing `prevented_rollbacks`).
/// - Otherwise inserts into a free slot when `slots.len() < cap`.
/// - Otherwise evicts the lowest-utility slot scored by [`score_sleep_slot_utility`].
pub fn upsert_sleep_slot(
    slots: &mut Vec<DistilledSleepSlotI8>,
    mut new_slot: DistilledSleepSlotI8,
    max_slots: u16,
    current_epoch: u32,
) -> SleepSlotUpsertOutcome {
    let cap = usize::from(max_slots.min(MAX_SLEEP_MICRO_EXPERTS)).max(1);

    if let Some((idx, existing)) = slots
        .iter()
        .enumerate()
        .find(|(_, s)| s.cluster_tag == new_slot.cluster_tag)
    {
        let next_prevented = existing.prevented_rollbacks.saturating_add(1);
        new_slot.prevented_rollbacks = next_prevented;
        new_slot.hit_count = existing.hit_count;
        new_slot.created_epoch = current_epoch;
        slots[idx] = new_slot;
        return SleepSlotUpsertOutcome::UpdatedExisting {
            slot_idx: idx,
            cluster_tag: slots[idx].cluster_tag,
            prevented_rollbacks: next_prevented,
        };
    }

    if slots.len() < cap {
        let idx = slots.len();
        let cluster_tag = new_slot.cluster_tag;
        new_slot.created_epoch = current_epoch;
        slots.push(new_slot);
        return SleepSlotUpsertOutcome::InsertedFree {
            slot_idx: idx,
            cluster_tag,
        };
    }

    let mut victim_idx = 0usize;
    let mut victim_util = f64::INFINITY;
    for (idx, s) in slots.iter().enumerate() {
        let age = current_epoch.saturating_sub(s.created_epoch);
        let anchor_kl = f64::from(s.anchor_kl_micro) * 1.0e-6;
        let util = score_sleep_slot_utility(s.prevented_rollbacks, s.hit_count, age, anchor_kl);
        if util < victim_util {
            victim_util = util;
            victim_idx = idx;
        }
    }

    let evicted_cluster_tag = slots[victim_idx].cluster_tag;
    let new_cluster_tag = new_slot.cluster_tag;
    new_slot.created_epoch = current_epoch;
    slots[victim_idx] = new_slot;
    SleepSlotUpsertOutcome::EvictedLowestUtility {
        slot_idx: victim_idx,
        evicted_cluster_tag,
        evicted_utility: victim_util,
        new_cluster_tag,
    }
}

/// Encode one [`DistilledSleepSlotI8`] into the exact `64 B`-aligned `DHSLEEP1` payload layout:
/// `w_gate_i8 [rank * H]` + `w_up_i8 [rank * H]` + `w_down_i8 [H * rank]`
/// + `s_gate [rank] f32 LE` + `s_up [rank] f32 LE` + `s_down [H] f32 LE`
/// + `key_unit [H] f32 LE` + zero padding up to `dhsleep1_slot_payload_bytes(H, rank)`.
pub fn encode_sleep_slot_payload_into(
    slot_idx: usize,
    slot: &DistilledSleepSlotI8,
    hidden_dim: u32,
    rank: u32,
    dst: &mut [u8],
) -> Result<usize, SleepBankError> {
    let payload_len = dhsleep1_slot_payload_bytes(hidden_dim, rank).ok_or(
        SleepFormatError::InvalidGeometry {
            reason: "invalid (hidden_dim, rank) for slot payload",
        },
    )?;
    if dst.len() < payload_len {
        return Err(SleepBankError::InvalidSlotPayload {
            slot_idx,
            reason: "destination buffer smaller than per_slot_payload_bytes",
        });
    }
    let h = hidden_dim as usize;
    let r = rank as usize;
    let hr = h.checked_mul(r).ok_or(SleepBankError::InvalidSlotPayload {
        slot_idx,
        reason: "hidden_dim * rank overflow",
    })?;

    if slot.hidden_dim != h
        || slot.rank != r
        || slot.w_gate_i8.len() != hr
        || slot.w_up_i8.len() != hr
        || slot.w_down_i8.len() != hr
        || slot.s_gate.len() != r
        || slot.s_up.len() != r
        || slot.s_down.len() != h
        || slot.key_unit.len() != h
    {
        return Err(SleepBankError::InvalidSlotPayload {
            slot_idx,
            reason: "slot tensor dimensions do not match (hidden_dim, rank)",
        });
    }
    if !slot.tau_margin.is_finite()
        || !slot.gamma.is_finite()
        || !(0.20..=0.999).contains(&slot.tau_margin)
        || !(0.0..=4.0).contains(&slot.gamma)
    {
        return Err(SleepBankError::InvalidSlotPayload {
            slot_idx,
            reason: "non-finite or out-of-range tau_margin/gamma",
        });
    }
    if !slot.s_gate.iter().all(|v| v.is_finite())
        || !slot.s_up.iter().all(|v| v.is_finite())
        || !slot.s_down.iter().all(|v| v.is_finite())
        || !slot.key_unit.iter().all(|v| v.is_finite())
    {
        return Err(SleepBankError::InvalidSlotPayload {
            slot_idx,
            reason: "non-finite float scale or key_unit in slot payload",
        });
    }

    let mut cur = 0usize;
    for &v in &slot.w_gate_i8 {
        dst[cur] = v as u8;
        cur += 1;
    }
    for &v in &slot.w_up_i8 {
        dst[cur] = v as u8;
        cur += 1;
    }
    for &v in &slot.w_down_i8 {
        dst[cur] = v as u8;
        cur += 1;
    }
    for &v in &slot.s_gate {
        dst[cur..cur + 4].copy_from_slice(&v.to_le_bytes());
        cur += 4;
    }
    for &v in &slot.s_up {
        dst[cur..cur + 4].copy_from_slice(&v.to_le_bytes());
        cur += 4;
    }
    for &v in &slot.s_down {
        dst[cur..cur + 4].copy_from_slice(&v.to_le_bytes());
        cur += 4;
    }
    for &v in &slot.key_unit {
        dst[cur..cur + 4].copy_from_slice(&v.to_le_bytes());
        cur += 4;
    }
    if cur < payload_len {
        dst[cur..payload_len].fill(0);
    }
    Ok(payload_len)
}

/// Decode one occupied [`DistilledSleepSlotI8`] from a CRC32C-verified `DHSLEEP1` payload slice.
pub fn decode_sleep_slot_payload(
    desc: &SleepSlotDescriptor,
    hidden_dim: u32,
    rank: u32,
    src: &[u8],
) -> Result<DistilledSleepSlotI8, SleepBankError> {
    let slot_idx = usize::from(desc.slot_idx);
    let expected_len = dhsleep1_slot_payload_bytes(hidden_dim, rank).ok_or(
        SleepFormatError::InvalidGeometry {
            reason: "invalid (hidden_dim, rank) for slot decode",
        },
    )?;
    if src.len() < expected_len {
        return Err(SleepBankError::InvalidSlotPayload {
            slot_idx,
            reason: "source payload slice shorter than per_slot_payload_bytes",
        });
    }

    let h = hidden_dim as usize;
    let r = rank as usize;
    let hr = h.checked_mul(r).ok_or(SleepBankError::InvalidSlotPayload {
        slot_idx,
        reason: "hidden_dim * rank overflow",
    })?;

    let mut cur = 0usize;
    let mut w_gate_i8 = Vec::with_capacity(hr);
    for &b in &src[cur..cur + hr] {
        w_gate_i8.push(b as i8);
    }
    cur += hr;

    let mut w_up_i8 = Vec::with_capacity(hr);
    for &b in &src[cur..cur + hr] {
        w_up_i8.push(b as i8);
    }
    cur += hr;

    let mut w_down_i8 = Vec::with_capacity(hr);
    for &b in &src[cur..cur + hr] {
        w_down_i8.push(b as i8);
    }
    cur += hr;

    let read_f32_vec = |bytes: &[u8], count: usize, start: &mut usize| -> Result<Vec<f32>, SleepBankError> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let off = *start;
            let val = f32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]);
            if !val.is_finite() {
                return Err(SleepBankError::InvalidSlotPayload {
                    slot_idx,
                    reason: "decoded non-finite float in DHSLEEP1 slot payload",
                });
            }
            out.push(val);
            *start += 4;
        }
        Ok(out)
    };

    let s_gate = read_f32_vec(src, r, &mut cur)?;
    let s_up = read_f32_vec(src, r, &mut cur)?;
    let s_down = read_f32_vec(src, h, &mut cur)?;
    let key_unit = read_f32_vec(src, h, &mut cur)?;

    Ok(DistilledSleepSlotI8 {
        cluster_tag: desc.cluster_tag,
        hidden_dim: h,
        rank: r,
        tau_margin: f32::from_bits(desc.tau_margin_bits),
        gamma: f32::from_bits(desc.gamma_bits),
        key_unit,
        w_gate_i8,
        s_gate,
        w_up_i8,
        s_up,
        w_down_i8,
        s_down,
        prevented_rollbacks: desc.prevented_rollbacks,
        hit_count: desc.hit_count,
        created_epoch: desc.created_epoch,
        anchor_kl_micro: desc.anchor_kl_micro,
    })
}

/// Serialize a `DHSLEEP1` generation image into a `2 MiB`-aligned [`AlignedArena`],
/// strictly enforcing `target_layer_idx + 1 == model_num_layers` and verifying the resulting
/// bytes via [`validate_sleep_bank_image`] before returning.
pub fn serialize_dhsleep1_generation(
    generation_epoch: u64,
    target_layer_idx: u32,
    model_num_layers: u32,
    hidden_dim: u32,
    rank: u32,
    max_slots: u16,
    slots: &[DistilledSleepSlotI8],
) -> Result<AlignedArena, SleepBankError> {
    if model_num_layers == 0 || target_layer_idx.checked_add(1) != Some(model_num_layers) {
        return Err(SleepBankError::Format(
            SleepFormatError::PreAttnPersistedDriftForbidden {
                target_layer_idx,
                model_num_layers,
            },
        ));
    }
    let geom = dhsleep1_bank_byte_geometry(max_slots, hidden_dim, rank).ok_or(
        SleepFormatError::InvalidGeometry {
            reason: "invalid (max_slots, hidden_dim, rank) for DHSLEEP1 generation",
        },
    )?;
    if slots.len() > usize::from(max_slots) {
        return Err(SleepBankError::TooManySlots {
            count: slots.len(),
            max_slots,
        });
    }

    let mut arena = AlignedArena::new_zeroed(geom.generation_padded_bytes, HUGEPAGE_ALIGN)?;
    let buf = arena.as_mut_slice();

    for slot_idx in 0..usize::from(max_slots) {
        let desc_off = SLEEP_BANK_HEADER_SIZE + slot_idx * SLEEP_SLOT_DESCRIPTOR_SIZE;
        let desc = if let Some(slot) = slots.get(slot_idx) {
            let payload_off =
                geom.header_and_table_bytes + slot_idx * geom.per_slot_payload_bytes;
            let payload_end = payload_off + geom.per_slot_payload_bytes;
            let written = encode_sleep_slot_payload_into(
                slot_idx,
                slot,
                hidden_dim,
                rank,
                &mut buf[payload_off..payload_end],
            )?;
            let payload_crc = crc32c(&buf[payload_off..payload_off + written]);
            let mut d = SleepSlotDescriptor::empty(slot_idx as u16);
            d.occupied = 1;
            d.quant_dtype = SLEEP_QUANT_I8_ROW_SCALE;
            d.cluster_tag = slot.cluster_tag;
            d.tau_margin_bits = slot.tau_margin.to_bits();
            d.gamma_bits = slot.gamma.to_bits();
            d.data_offset = payload_off as u64;
            d.data_len = written as u32;
            d.prevented_rollbacks = slot.prevented_rollbacks;
            d.hit_count = slot.hit_count;
            d.created_epoch = slot.created_epoch;
            d.anchor_kl_micro = slot.anchor_kl_micro;
            d.payload_crc32c = payload_crc;
            d.desc_crc32c = d.compute_crc32c();
            d
        } else {
            SleepSlotDescriptor::empty(slot_idx as u16)
        };
        buf[desc_off..desc_off + SLEEP_SLOT_DESCRIPTOR_SIZE].copy_from_slice(&desc.to_le_bytes());
    }

    let bank_payload_crc =
        crc32c(&buf[geom.header_and_table_bytes..geom.active_generation_bytes]);
    let header = SleepBankHeader::new(
        generation_epoch,
        target_layer_idx,
        model_num_layers,
        hidden_dim,
        rank,
        max_slots,
        slots.len() as u16,
        geom.extents_per_generation as u16,
        bank_payload_crc,
    );
    buf[0..SLEEP_BANK_HEADER_SIZE].copy_from_slice(&header.to_le_bytes());

    let _ = validate_sleep_bank_image(arena.as_slice())?;
    Ok(arena)
}

/// Verified in-memory `DHSLEEP1` generation snapshot ready for `0 B` hot-loop evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedSleepGeneration {
    header: SleepBankHeader,
    geometry: SleepBankGeometry,
    active_gen: SleepGenerationSlot,
    descriptors: Vec<SleepSlotDescriptor>,
    slots: Vec<DistilledSleepSlotI8>,
}

impl LoadedSleepGeneration {
    #[must_use]
    pub const fn header(&self) -> &SleepBankHeader {
        &self.header
    }

    #[must_use]
    pub const fn geometry(&self) -> &SleepBankGeometry {
        &self.geometry
    }

    #[must_use]
    pub const fn active_gen(&self) -> SleepGenerationSlot {
        self.active_gen
    }

    #[must_use]
    pub const fn generation_epoch(&self) -> u64 {
        self.header.generation_epoch
    }

    #[must_use]
    pub const fn active_slots(&self) -> u16 {
        self.header.active_slots
    }

    #[must_use]
    pub fn descriptors(&self) -> &[SleepSlotDescriptor] {
        &self.descriptors
    }

    #[must_use]
    pub fn slots(&self) -> &[DistilledSleepSlotI8] {
        &self.slots
    }
}

/// Validate and deserialize a single `DHSLEEP1` generation image (`Gen A` or `Gen B`).
pub fn deserialize_dhsleep1_generation(
    bytes: &[u8],
    active_gen: SleepGenerationSlot,
) -> Result<LoadedSleepGeneration, SleepBankError> {
    let (header, descriptors) = validate_sleep_bank_image(bytes)?;
    let geometry = dhsleep1_bank_byte_geometry(header.max_slots, header.hidden_dim, header.rank)
        .ok_or(SleepFormatError::InvalidGeometry {
            reason: "invalid DHSLEEP1 geometry after header validation",
        })?;

    let mut slots = Vec::with_capacity(usize::from(header.active_slots));
    for desc in &descriptors {
        if desc.occupied == 1 {
            let start = desc.data_offset as usize;
            let end = start + (desc.data_len as usize);
            let slot =
                decode_sleep_slot_payload(desc, header.hidden_dim, header.rank, &bytes[start..end])?;
            slots.push(slot);
        }
    }

    Ok(LoadedSleepGeneration {
        header,
        geometry,
        active_gen,
        descriptors,
        slots,
    })
}

/// Telemetry emitted after a durable `2 MiB`-aligned `Gen A/B` commit to `model.saebyeok-sleep`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SleepCommitReport {
    pub generation_epoch: u64,
    pub active_gen: SleepGenerationSlot,
    pub active_slots: u16,
    pub target_layer_idx: u32,
    pub model_num_layers: u32,
    pub committed_bytes: usize,
    pub extents_written: usize,
    pub double_buffered_total_bytes: usize,
}

/// Durable `Gen A / Gen B` double-buffered ping-pong persistence for `model.saebyeok-sleep`.
///
/// Layout:
/// - `Gen A`: byte range `[0 .. generation_padded_bytes)`
/// - `Gen B`: byte range `[generation_padded_bytes .. 2 * generation_padded_bytes)`
/// where `generation_padded_bytes = extents_per_generation * 2 MiB`.
pub struct SleepBankAbFile;

impl SleepBankAbFile {
    /// Open and recover the highest-epoch valid generation from a `Gen A/B` `model.saebyeok-sleep`
    /// file, automatically surviving a torn/corrupted write in the inactive generation slot.
    pub fn open_or_recover(
        path: &Path,
        expected_num_layers: Option<u32>,
        expected_hidden_dim: Option<u32>,
    ) -> Result<LoadedSleepGeneration, SleepBankError> {
        let mut file = File::open(path).map_err(|e| SleepBankError::Io {
            path: path.display().to_string(),
            reason: e.to_string(),
        })?;
        let file_len_u64 = file
            .metadata()
            .map_err(|e| SleepBankError::Io {
                path: path.display().to_string(),
                reason: e.to_string(),
            })?
            .len();
        let file_len = usize::try_from(file_len_u64).map_err(|_| SleepBankError::Io {
            path: path.display().to_string(),
            reason: format!("file length {file_len_u64} overflows usize"),
        })?;
        if file_len < SLEEP_BANK_HEADER_SIZE {
            return Err(SleepBankError::Format(SleepFormatError::ImageTooSmall {
                expected: SLEEP_BANK_HEADER_SIZE,
                actual: file_len,
            }));
        }

        let mut raw = vec![0u8; file_len];
        file.read_exact(&mut raw).map_err(|e| SleepBankError::Io {
            path: path.display().to_string(),
            reason: e.to_string(),
        })?;

        let gen_a_res = deserialize_dhsleep1_generation(&raw, SleepGenerationSlot::GenA);

        // Locate Gen B offset: use validated Gen A geometry when present; otherwise fall back to
        // exact double-buffered midpoint (`file_len / 2`, 2 MiB-aligned) so a torn Gen A header
        // still recovers an intact Gen B generation!
        let extent_bytes = SLEEP_EXTENT_ALIGN_BYTES as usize;
        let gen_b_offset = if let Ok(ref ga) = gen_a_res {
            let off = ga.geometry().generation_padded_bytes;
            if off < raw.len() {
                Some(off)
            } else {
                None
            }
        } else if file_len >= 2 * extent_bytes && file_len % (2 * extent_bytes) == 0 {
            Some(file_len / 2)
        } else {
            None
        };

        let gen_b_res = match gen_b_offset {
            Some(off) => deserialize_dhsleep1_generation(&raw[off..], SleepGenerationSlot::GenB),
            None => Err(SleepBankError::Format(SleepFormatError::ImageTooSmall {
                expected: 2 * extent_bytes,
                actual: file_len,
            })),
        };

        let chosen = Self::select_and_verify_generation(
            gen_a_res,
            gen_b_res,
            expected_num_layers,
            expected_hidden_dim,
        )?;
        Ok(chosen)
    }

    fn select_and_verify_generation(
        gen_a_res: Result<LoadedSleepGeneration, SleepBankError>,
        gen_b_res: Result<LoadedSleepGeneration, SleepBankError>,
        expected_num_layers: Option<u32>,
        expected_hidden_dim: Option<u32>,
    ) -> Result<LoadedSleepGeneration, SleepBankError> {
        let chosen = match (gen_a_res, gen_b_res) {
            (Ok(ga), Ok(gb)) => {
                if gb.generation_epoch() > ga.generation_epoch() {
                    gb
                } else {
                    ga
                }
            }
            (Ok(ga), Err(_)) => ga,
            (Err(_), Ok(gb)) => gb,
            (Err(ea), Err(eb)) => {
                return Err(SleepBankError::NoValidGeneration {
                    gen_a_err: ea.to_string(),
                    gen_b_err: eb.to_string(),
                });
            }
        };

        let hdr = chosen.header();
        if let Some(exp_l) = expected_num_layers {
            if hdr.model_num_layers != exp_l || hdr.target_layer_idx.checked_add(1) != Some(exp_l) {
                return Err(SleepBankError::TopologyMismatch {
                    expected_layers: expected_num_layers,
                    got_layers: hdr.model_num_layers,
                    expected_hidden_dim,
                    got_hidden_dim: hdr.hidden_dim,
                });
            }
        }
        if let Some(exp_h) = expected_hidden_dim {
            if hdr.hidden_dim != exp_h {
                return Err(SleepBankError::TopologyMismatch {
                    expected_layers: expected_num_layers,
                    got_layers: hdr.model_num_layers,
                    expected_hidden_dim,
                    got_hidden_dim: hdr.hidden_dim,
                });
            }
        }

        Ok(chosen)
    }

    /// Open and recover the highest-epoch valid `Gen A / Gen B` generation from `path` using
    /// `2 MiB`-aligned [`AlignedArena`] buffers (`AlignedArena::new_zeroed(..., HUGEPAGE_ALIGN)`)
    /// and [`DirectArenaReader`] (`HUGEPAGE_ALIGN` extent reads; `0` `unsafe`), validating via
    /// [`validate_sleep_bank_image`] (`target_layer_idx + 1 == model_num_layers`) and surviving
    /// a torn/corrupted write in either generation slot.
    pub fn load_latest_generation_direct_aligned(
        path: &Path,
        expected_num_layers: Option<u32>,
        expected_hidden_dim: Option<u32>,
        require_o_direct: bool,
    ) -> Result<LoadedSleepGeneration, SleepBankError> {
        let file_len_u64 = fs::metadata(path)
            .map_err(|e| SleepBankError::Io {
                path: path.display().to_string(),
                reason: e.to_string(),
            })?
            .len();
        let file_len = usize::try_from(file_len_u64).map_err(|_| SleepBankError::Io {
            path: path.display().to_string(),
            reason: format!("file length {file_len_u64} overflows usize"),
        })?;
        let extent_bytes = SLEEP_EXTENT_ALIGN_BYTES as usize;
        if file_len < extent_bytes {
            return Err(SleepBankError::Format(SleepFormatError::ImageTooSmall {
                expected: extent_bytes,
                actual: file_len,
            }));
        }
        if file_len % extent_bytes != 0 {
            return Err(SleepBankError::Format(SleepFormatError::InvalidGeometry {
                reason: "DHSLEEP1 direct-aligned file length must be a 2 MiB multiple",
            }));
        }

        let mut reader =
            DirectArenaReader::open_read_only(path, 4, require_o_direct, HUGEPAGE_ALIGN)?;

        let (gen_a_bytes, gen_b_offset) =
            if file_len >= 2 * extent_bytes && file_len % (2 * extent_bytes) == 0 {
                let half = file_len / 2;
                (half, Some(half))
            } else {
                (file_len, None)
            };

        let mut gen_a_arena = AlignedArena::new_zeroed(gen_a_bytes, HUGEPAGE_ALIGN)?;
        let req_a = [DirectReadReq {
            file_offset: 0,
            arena_offset: 0,
            byte_len: gen_a_bytes,
        }];
        let _telem_a = reader.read_batch_into_arena(&req_a, &mut gen_a_arena)?;
        let gen_a_res = validate_sleep_bank_image(gen_a_arena.as_slice())
            .map_err(SleepBankError::from)
            .and_then(|_| {
                deserialize_dhsleep1_generation(gen_a_arena.as_slice(), SleepGenerationSlot::GenA)
            });

        let gen_b_res = match gen_b_offset {
            Some(off) => {
                let mut gen_b_arena = AlignedArena::new_zeroed(off, HUGEPAGE_ALIGN)?;
                let req_b = [DirectReadReq {
                    file_offset: off as u64,
                    arena_offset: 0,
                    byte_len: off,
                }];
                let _telem_b = reader.read_batch_into_arena(&req_b, &mut gen_b_arena)?;
                validate_sleep_bank_image(gen_b_arena.as_slice())
                    .map_err(SleepBankError::from)
                    .and_then(|_| {
                        deserialize_dhsleep1_generation(
                            gen_b_arena.as_slice(),
                            SleepGenerationSlot::GenB,
                        )
                    })
            }
            None => Err(SleepBankError::Format(SleepFormatError::ImageTooSmall {
                expected: 2 * extent_bytes,
                actual: file_len,
            })),
        };

        Self::select_and_verify_generation(
            gen_a_res,
            gen_b_res,
            expected_num_layers,
            expected_hidden_dim,
        )
    }

    /// Stage the next `DHSLEEP1` generation inside a `2 MiB`-aligned [`AlignedArena`]
    /// (`AlignedArena::new_zeroed(geom.generation_padded_bytes, HUGEPAGE_ALIGN)`), persist
    /// strictly into the inactive `Gen A / Gen B` half via [`DirectArenaWriter`] (`HUGEPAGE_ALIGN`
    /// extent boundary + `dsync`), and read back + re-verify the persisted `2 MiB`-aligned extent
    /// via [`DirectArenaReader`] + [`validate_sleep_bank_image`] (`0` `unsafe`).
    pub fn commit_next_generation_direct_aligned(
        path: &Path,
        current: Option<&LoadedSleepGeneration>,
        model_num_layers: u32,
        hidden_dim: u32,
        rank: u32,
        max_slots: u16,
        slots: &[DistilledSleepSlotI8],
        require_o_direct: bool,
    ) -> Result<(LoadedSleepGeneration, SleepCommitReport), SleepBankError> {
        let target_layer_idx = model_num_layers.checked_sub(1).ok_or(
            SleepFormatError::PreAttnPersistedDriftForbidden {
                target_layer_idx: 0,
                model_num_layers: 0,
            },
        )?;
        let geom = dhsleep1_bank_byte_geometry(max_slots, hidden_dim, rank).ok_or(
            SleepFormatError::InvalidGeometry {
                reason: "invalid (max_slots, hidden_dim, rank) for Gen A/B commit",
            },
        )?;

        let recovered_existing = if current.is_none() && path.is_file() {
            Self::load_latest_generation_direct_aligned(
                path,
                Some(model_num_layers),
                Some(hidden_dim),
                require_o_direct,
            )
            .ok()
        } else {
            None
        };
        let prev = current.or(recovered_existing.as_ref());

        let (next_epoch, target_gen) = match prev {
            Some(p) => (
                p.generation_epoch()
                    .checked_add(1)
                    .ok_or(SleepBankError::EpochOverflow)?,
                p.active_gen().other(),
            ),
            None => (1u64, SleepGenerationSlot::GenA),
        };

        // Serialize and stage into a 2 MiB-aligned AlignedArena (`HUGEPAGE_ALIGN`, zero extra copy).
        let arena = serialize_dhsleep1_generation(
            next_epoch,
            target_layer_idx,
            model_num_layers,
            hidden_dim,
            rank,
            max_slots,
            slots,
        )?;

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| SleepBankError::Io {
                    path: parent.display().to_string(),
                    reason: e.to_string(),
                })?;
            }
        }

        // Pre-size companion file to exact `double_buffered_total_bytes` without truncating an
        // existing valid half when geometry matches.
        {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .open(path)
                .map_err(|e| SleepBankError::Io {
                    path: path.display().to_string(),
                    reason: e.to_string(),
                })?;
            let target_total = geom.double_buffered_total_bytes as u64;
            let cur_len = f
                .metadata()
                .map_err(|e| SleepBankError::Io {
                    path: path.display().to_string(),
                    reason: e.to_string(),
                })?
                .len();
            if cur_len != target_total {
                f.set_len(target_total).map_err(|e| SleepBankError::Io {
                    path: path.display().to_string(),
                    reason: e.to_string(),
                })?;
                f.sync_all().map_err(|e| SleepBankError::Io {
                    path: path.display().to_string(),
                    reason: e.to_string(),
                })?;
            }
        }

        // Write strictly into the inactive generation slot in 2 MiB-aligned extents.
        let target_offset = target_gen.byte_offset(&geom);
        let mut writer =
            DirectArenaWriter::open_existing(path, 4, require_o_direct, true, HUGEPAGE_ALIGN)?;
        let write_req = [DirectWriteReq {
            file_offset: target_offset,
            arena_offset: 0,
            byte_len: geom.generation_padded_bytes,
        }];
        let _write_telem = writer.write_batch_from_arena(&write_req, &arena)?;
        drop(writer);

        // Full metadata + data durability sync before 2 MiB-aligned direct read-back verification.
        {
            let sync_file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(path)
                .map_err(|e| SleepBankError::Io {
                    path: path.display().to_string(),
                    reason: e.to_string(),
                })?;
            sync_file.sync_all().map_err(|e| SleepBankError::Io {
                path: path.display().to_string(),
                reason: e.to_string(),
            })?;
        }

        let mut readback_arena =
            AlignedArena::new_zeroed(geom.generation_padded_bytes, HUGEPAGE_ALIGN)?;
        let mut reader =
            DirectArenaReader::open_read_only(path, 4, require_o_direct, HUGEPAGE_ALIGN)?;
        let read_req = [DirectReadReq {
            file_offset: target_offset,
            arena_offset: 0,
            byte_len: geom.generation_padded_bytes,
        }];
        let _read_telem = reader.read_batch_into_arena(&read_req, &mut readback_arena)?;
        drop(reader);

        let _ = validate_sleep_bank_image(readback_arena.as_slice())?;
        let loaded = deserialize_dhsleep1_generation(readback_arena.as_slice(), target_gen)?;

        let report = SleepCommitReport {
            generation_epoch: next_epoch,
            active_gen: target_gen,
            active_slots: loaded.active_slots(),
            target_layer_idx,
            model_num_layers,
            committed_bytes: geom.generation_padded_bytes,
            extents_written: geom.extents_per_generation,
            double_buffered_total_bytes: geom.double_buffered_total_bytes,
        };
        Ok((loaded, report))
    }

    /// Stage the next `DHSLEEP1` generation into a `2 MiB`-aligned [`AlignedArena`], write
    /// strictly into the inactive `Gen A / Gen B` half using `2 MiB`-aligned [`DirectArenaWriter`]
    /// + `sync_all()`, and re-verify the persisted bytes via [`validate_sleep_bank_image`].
    pub fn commit_next_generation(
        path: &Path,
        current: Option<&LoadedSleepGeneration>,
        model_num_layers: u32,
        hidden_dim: u32,
        rank: u32,
        max_slots: u16,
        slots: &[DistilledSleepSlotI8],
    ) -> Result<(LoadedSleepGeneration, SleepCommitReport), SleepBankError> {
        Self::commit_next_generation_direct_aligned(
            path,
            current,
            model_num_layers,
            hidden_dim,
            rank,
            max_slots,
            slots,
            false,
        )
    }
}

/// Reader-safe, poison-free, zero-gap hot-swap store for [`LoadedSleepGeneration`].
///
/// In-flight token decode snapshots `Arc<LoadedSleepGeneration>` with `0 B` heap allocation
/// (`Arc::clone` refcount increment only), holding a stable generation across concurrent swaps.
/// Once a generation is published, concurrent `load_generation()` readers NEVER observe a
/// transient `None`.
pub struct EpochSleepBankStore {
    current: RwLock<Option<Arc<LoadedSleepGeneration>>>,
    epoch: AtomicU64,
}

impl Default for EpochSleepBankStore {
    fn default() -> Self {
        Self::empty()
    }
}

impl EpochSleepBankStore {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            current: RwLock::new(None),
            epoch: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub fn with_generation(initial: Arc<LoadedSleepGeneration>) -> Self {
        let initial_epoch = initial.generation_epoch();
        Self {
            current: RwLock::new(Some(initial)),
            epoch: AtomicU64::new(initial_epoch),
        }
    }

    /// Snapshot the active [`LoadedSleepGeneration`] (`0 B` heap allocation; poison-free;
    /// zero-gap once published).
    #[must_use]
    pub fn load_generation(&self) -> Option<Arc<LoadedSleepGeneration>> {
        let guard = self
            .current
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.as_ref().map(Arc::clone)
    }

    /// Atomically publish a newly verified `DHSLEEP1` generation and update `epoch`
    /// (`Ordering::Release`). Previous `Arc` is dropped outside the write lock while any
    /// in-flight reader holding a cloned `Arc` completes safely.
    pub fn hot_swap(&self, next: Arc<LoadedSleepGeneration>) -> u64 {
        let next_epoch = next.generation_epoch();
        let previous = {
            let mut guard = self
                .current
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let prev = guard.replace(next);
            self.epoch.store(next_epoch, Ordering::Release);
            prev
        };
        drop(previous);
        next_epoch
    }

    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn active_gen(&self) -> Option<SleepGenerationSlot> {
        self.load_generation().map(|g| g.active_gen())
    }

    #[must_use]
    pub fn active_slots(&self) -> u16 {
        self.load_generation().map_or(0, |g| g.active_slots())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Seek, SeekFrom, Write};
    use std::path::PathBuf;
    use std::sync::atomic::AtomicU64;
    use std::sync::Barrier;
    use std::thread;

    use saebyeok_core::{distill_sleep_micro_expert_slot_i8, eval_sleep_micro_expert_into_f32};

    static SLEEP_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            let id = SLEEP_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .and_then(|p| p.parent())
                .expect("workspace root")
                .join("target")
                .join("test_tmp")
                .join(format!("{prefix}_{}_{}", std::process::id(), id));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create tempdir");
            Self(dir)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_slot(cluster_tag: u32, epoch: u32, dim: usize, rank: usize) -> DistilledSleepSlotI8 {
        let mut f_vec = vec![0.0f32; dim];
        let mut c_vec = vec![0.0f32; dim];
        let mut anc = vec![0.0f32; dim];
        let idx = (cluster_tag as usize) % (dim / 2);
        f_vec[idx] = 0.92;
        f_vec[(idx + 1) % (dim / 2)] = 0.39;
        c_vec[dim / 2 + idx] = 1.0;
        anc[dim - 1] = 1.0;
        distill_sleep_micro_expert_slot_i8(
            cluster_tag,
            epoch,
            rank,
            &[&f_vec],
            &[&c_vec],
            &[&anc],
        )
        .expect("distill slot")
    }

    #[test]
    fn test_dhsleep1_codec_roundtrip_and_zero_drift_layer_enforcement() {
        let slot = make_slot(11, 1, 32, 8);

        // Pre-final layer (38 of 40) MUST fail closed!
        assert!(matches!(
            serialize_dhsleep1_generation(1, 38, 40, 32, 8, 4, &[slot.clone()]),
            Err(SleepBankError::Format(
                SleepFormatError::PreAttnPersistedDriftForbidden {
                    target_layer_idx: 38,
                    model_num_layers: 40
                }
            ))
        ));

        // Final layer (39 of 40) succeeds with 2 MiB alignment and bit-exact payload round-trip.
        let arena = serialize_dhsleep1_generation(7, 39, 40, 32, 8, 4, &[slot.clone()])
            .expect("serialize layer 39");
        assert!(arena.is_aligned_to(HUGEPAGE_ALIGN));
        assert_eq!(arena.len() % HUGEPAGE_ALIGN, 0);

        let loaded = deserialize_dhsleep1_generation(arena.as_slice(), SleepGenerationSlot::GenA)
            .expect("deserialize");
        assert_eq!(loaded.generation_epoch(), 7);
        assert_eq!(loaded.active_slots(), 1);
        assert_eq!(loaded.slots().len(), 1);
        assert_eq!(loaded.slots()[0], slot);
    }

    #[test]
    fn test_gen_ab_ping_pong_and_torn_write_recovery() {
        let tmp = TempDirGuard::new("dhsleep1_gen_ab");
        let bank_path = tmp.0.join(DEFAULT_SLEEP_BANK_FILENAME);

        let s1 = make_slot(1, 1, 32, 8);
        let (g1, rep1) =
            SleepBankAbFile::commit_next_generation(&bank_path, None, 40, 32, 8, 4, &[s1.clone()])
                .expect("commit epoch 1 -> GenA");
        assert_eq!(rep1.generation_epoch, 1);
        assert_eq!(rep1.active_gen, SleepGenerationSlot::GenA);
        assert_eq!(rep1.committed_bytes, HUGEPAGE_ALIGN);
        assert_eq!(rep1.double_buffered_total_bytes, 2 * HUGEPAGE_ALIGN);

        let s2 = make_slot(2, 2, 32, 8);
        let (g2, rep2) = SleepBankAbFile::commit_next_generation(
            &bank_path,
            Some(&g1),
            40,
            32,
            8,
            4,
            &[s1.clone(), s2.clone()],
        )
        .expect("commit epoch 2 -> GenB");
        assert_eq!(rep2.generation_epoch, 2);
        assert_eq!(rep2.active_gen, SleepGenerationSlot::GenB);
        assert_eq!(g2.active_slots(), 2);

        // Normal recovery picks higher epoch (GenB, epoch 2).
        let rec_latest =
            SleepBankAbFile::open_or_recover(&bank_path, Some(40), Some(32)).expect("recover latest");
        assert_eq!(rec_latest.generation_epoch(), 2);
        assert_eq!(rec_latest.active_gen(), SleepGenerationSlot::GenB);

        // Simulate torn write in GenB (corrupt payload bytes in GenB) -> MUST recover GenA epoch 1!
        {
            let mut f = OpenOptions::new().write(true).open(&bank_path).unwrap();
            f.seek(SeekFrom::Start(HUGEPAGE_ALIGN as u64 + 4096)).unwrap();
            f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
            f.sync_all().unwrap();
        }
        let rec_a =
            SleepBankAbFile::open_or_recover(&bank_path, Some(40), Some(32)).expect("survive torn GenB");
        assert_eq!(rec_a.generation_epoch(), 1);
        assert_eq!(rec_a.active_gen(), SleepGenerationSlot::GenA);

        // Commit epoch 2 cleanly back into GenB, then tear GenA HEADER byte 0 -> MUST recover GenB!
        let (g2_clean, _) = SleepBankAbFile::commit_next_generation(
            &bank_path,
            Some(&rec_a),
            40,
            32,
            8,
            4,
            &[s1, s2],
        )
        .expect("re-commit GenB");
        assert_eq!(g2_clean.active_gen(), SleepGenerationSlot::GenB);
        {
            let mut f = OpenOptions::new().write(true).open(&bank_path).unwrap();
            f.seek(SeekFrom::Start(0)).unwrap();
            f.write_all(&[0xFF; 64]).unwrap();
            f.sync_all().unwrap();
        }
        let rec_b = SleepBankAbFile::open_or_recover(&bank_path, Some(40), Some(32))
            .expect("survive torn GenA header");
        assert_eq!(rec_b.generation_epoch(), 2);
        assert_eq!(rec_b.active_gen(), SleepGenerationSlot::GenB);

        // Topology mismatch (expected 4 layers vs stored 40 layers) fails closed!
        assert!(matches!(
            SleepBankAbFile::open_or_recover(&bank_path, Some(4), Some(32)),
            Err(SleepBankError::TopologyMismatch { .. })
        ));
    }

    #[test]
    fn test_slot_upsert_eviction_and_epoch_store_hot_swap() {
        let mut slots = Vec::new();
        let mut s_low = make_slot(10, 1, 16, 4);
        s_low.prevented_rollbacks = 0;
        s_low.hit_count = 0;
        s_low.anchor_kl_micro = 500;
        assert!(matches!(
            upsert_sleep_slot(&mut slots, s_low, 2, 1),
            SleepSlotUpsertOutcome::InsertedFree { slot_idx: 0, .. }
        ));

        let mut s_high = make_slot(20, 1, 16, 4);
        s_high.prevented_rollbacks = 10;
        s_high.hit_count = 50;
        s_high.anchor_kl_micro = 0;
        assert!(matches!(
            upsert_sleep_slot(&mut slots, s_high.clone(), 2, 1),
            SleepSlotUpsertOutcome::InsertedFree { slot_idx: 1, .. }
        ));

        // Same cluster_tag updates in place and increments prevented_rollbacks.
        let upd = upsert_sleep_slot(&mut slots, s_high, 2, 2);
        assert!(matches!(
            upd,
            SleepSlotUpsertOutcome::UpdatedExisting {
                slot_idx: 1,
                cluster_tag: 20,
                prevented_rollbacks: 11
            }
        ));

        // Third distinct cluster evicts lowest-utility slot (slot 0, tag 10).
        let s_new = make_slot(30, 3, 16, 4);
        let evict = upsert_sleep_slot(&mut slots, s_new, 2, 3);
        assert!(matches!(
            evict,
            SleepSlotUpsertOutcome::EvictedLowestUtility {
                slot_idx: 0,
                evicted_cluster_tag: 10,
                new_cluster_tag: 30,
                ..
            }
        ));

        // Reader-safe hot-swap preserves in-flight Arc snapshot across epoch flip.
        let a1 = serialize_dhsleep1_generation(1, 3, 4, 16, 4, 2, &slots[..1]).unwrap();
        let g1 = Arc::new(
            deserialize_dhsleep1_generation(a1.as_slice(), SleepGenerationSlot::GenA).unwrap(),
        );
        let a2 = serialize_dhsleep1_generation(2, 3, 4, 16, 4, 2, &slots).unwrap();
        let g2 = Arc::new(
            deserialize_dhsleep1_generation(a2.as_slice(), SleepGenerationSlot::GenB).unwrap(),
        );

        let store = EpochSleepBankStore::with_generation(Arc::clone(&g1));
        let inflight = store.load_generation().expect("inflight epoch 1");
        assert_eq!(inflight.generation_epoch(), 1);
        assert_eq!(inflight.active_slots(), 1);

        let new_ep = store.hot_swap(g2);
        assert_eq!(new_ep, 2);
        assert_eq!(store.epoch(), 2);

        // In-flight snapshot still safely evaluates epoch 1 while new readers see epoch 2.
        let mut scratch = [0.0f32; 4];
        let mut delta = [0.0f32; 16];
        let _ = eval_sleep_micro_expert_into_f32(
            &inflight.slots()[0].key_unit,
            &inflight.slots()[0],
            &mut scratch,
            &mut delta,
            1.5,
        );
        let latest = store.load_generation().expect("latest epoch 2");
        assert_eq!(latest.generation_epoch(), 2);
        assert_eq!(latest.active_slots(), 2);
    }

    #[test]
    fn test_epoch_sleep_bank_store_multithreaded_zero_gap_hot_swap() {
        const READER_THREADS: usize = 8;
        const READS_PER_THREAD: usize = 10_000;
        const SWAP_COUNT: u64 = 256;

        let base_slot = make_slot(7, 1, 16, 4);
        let init_arena =
            serialize_dhsleep1_generation(1, 3, 4, 16, 4, 2, &[base_slot.clone()]).unwrap();
        let init_gen = Arc::new(
            deserialize_dhsleep1_generation(init_arena.as_slice(), SleepGenerationSlot::GenA)
                .unwrap(),
        );

        let mut swap_gens = Vec::with_capacity(SWAP_COUNT as usize);
        for step in 1..=SWAP_COUNT {
            let epoch = 1 + step;
            let gen_slot = if step % 2 == 1 {
                SleepGenerationSlot::GenB
            } else {
                SleepGenerationSlot::GenA
            };
            let arena =
                serialize_dhsleep1_generation(epoch, 3, 4, 16, 4, 2, &[base_slot.clone()]).unwrap();
            let loaded = Arc::new(
                deserialize_dhsleep1_generation(arena.as_slice(), gen_slot).unwrap(),
            );
            swap_gens.push(loaded);
        }

        let store = Arc::new(EpochSleepBankStore::with_generation(init_gen));
        let barrier = Arc::new(Barrier::new(READER_THREADS + 1));

        let mut handles = Vec::with_capacity(READER_THREADS);
        for _ in 0..READER_THREADS {
            let store_c = Arc::clone(&store);
            let barrier_c = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier_c.wait();
                let mut last_epoch = 0u64;
                for _ in 0..READS_PER_THREAD {
                    let g = store_c
                        .load_generation()
                        .expect("zero-gap EpochSleepBankStore must never return None");
                    let ep = g.generation_epoch();
                    assert!(
                        ep >= 1 && ep <= 1 + SWAP_COUNT,
                        "unexpected generation epoch {ep}"
                    );
                    assert!(
                        ep >= last_epoch,
                        "reader observed non-monotonic epoch regression: {ep} < {last_epoch}"
                    );
                    assert_eq!(g.active_slots(), 1);
                    last_epoch = ep;
                }
                last_epoch
            }));
        }

        barrier.wait();
        for (i, next_gen) in swap_gens.into_iter().enumerate() {
            let expected_epoch = 2 + (i as u64);
            let swapped = store.hot_swap(next_gen);
            assert_eq!(swapped, expected_epoch);
        }

        for h in handles {
            let final_seen = h.join().expect("reader thread panicked");
            assert!(final_seen >= 1 && final_seen <= 1 + SWAP_COUNT);
        }
        assert_eq!(store.epoch(), 1 + SWAP_COUNT);
        let final_gen = store.load_generation().expect("final generation present");
        assert_eq!(final_gen.generation_epoch(), 1 + SWAP_COUNT);
    }

    #[test]
    fn test_direct_aligned_gen_a_b_a_roundtrip_and_torn_recovery() {
        let tmp = TempDirGuard::new("dhsleep1_direct_aligned");
        let bank_path = tmp.0.join(DEFAULT_SLEEP_BANK_FILENAME);

        let s1 = make_slot(1, 1, 32, 8);
        let s2 = make_slot(2, 2, 32, 8);
        let s3 = make_slot(3, 3, 32, 8);

        // Epoch 1 -> Gen A
        let (g1, rep1) = SleepBankAbFile::commit_next_generation_direct_aligned(
            &bank_path,
            None,
            40,
            32,
            8,
            4,
            &[s1.clone()],
            false,
        )
        .expect("direct-aligned commit epoch 1 -> GenA");
        assert_eq!(rep1.generation_epoch, 1);
        assert_eq!(rep1.active_gen, SleepGenerationSlot::GenA);
        assert_eq!(rep1.committed_bytes, HUGEPAGE_ALIGN);
        assert_eq!(rep1.double_buffered_total_bytes, 2 * HUGEPAGE_ALIGN);

        let load1 = SleepBankAbFile::load_latest_generation_direct_aligned(
            &bank_path,
            Some(40),
            Some(32),
            false,
        )
        .expect("direct-aligned load epoch 1");
        assert_eq!(load1.generation_epoch(), 1);
        assert_eq!(load1.active_gen(), SleepGenerationSlot::GenA);
        assert_eq!(load1.slots(), &[s1.clone()]);

        // Epoch 2 -> Gen B
        let (g2, rep2) = SleepBankAbFile::commit_next_generation_direct_aligned(
            &bank_path,
            Some(&g1),
            40,
            32,
            8,
            4,
            &[s1.clone(), s2.clone()],
            false,
        )
        .expect("direct-aligned commit epoch 2 -> GenB");
        assert_eq!(rep2.generation_epoch, 2);
        assert_eq!(rep2.active_gen, SleepGenerationSlot::GenB);

        let load2 = SleepBankAbFile::load_latest_generation_direct_aligned(
            &bank_path,
            Some(40),
            Some(32),
            false,
        )
        .expect("direct-aligned load epoch 2");
        assert_eq!(load2.generation_epoch(), 2);
        assert_eq!(load2.active_gen(), SleepGenerationSlot::GenB);
        assert_eq!(load2.slots(), &[s1.clone(), s2.clone()]);

        // Epoch 3 -> Gen A (full Gen A -> Gen B -> Gen A ping-pong roundtrip)
        let (g3, rep3) = SleepBankAbFile::commit_next_generation_direct_aligned(
            &bank_path,
            Some(&g2),
            40,
            32,
            8,
            4,
            &[s1.clone(), s2.clone(), s3.clone()],
            false,
        )
        .expect("direct-aligned commit epoch 3 -> GenA");
        assert_eq!(rep3.generation_epoch, 3);
        assert_eq!(rep3.active_gen, SleepGenerationSlot::GenA);
        assert_eq!(g3.active_slots(), 3);

        let load3 = SleepBankAbFile::load_latest_generation_direct_aligned(
            &bank_path,
            Some(40),
            Some(32),
            false,
        )
        .expect("direct-aligned load epoch 3");
        assert_eq!(load3.generation_epoch(), 3);
        assert_eq!(load3.active_gen(), SleepGenerationSlot::GenA);
        assert_eq!(load3.slots(), &[s1.clone(), s2.clone(), s3.clone()]);

        // Tear Gen A header -> MUST fall back to intact Gen B (epoch 2)!
        {
            let mut f = OpenOptions::new().write(true).open(&bank_path).unwrap();
            f.seek(SeekFrom::Start(0)).unwrap();
            f.write_all(&[0xFF; 64]).unwrap();
            f.sync_all().unwrap();
        }
        let rec_b = SleepBankAbFile::load_latest_generation_direct_aligned(
            &bank_path,
            Some(40),
            Some(32),
            false,
        )
        .expect("direct-aligned recover GenB after torn GenA");
        assert_eq!(rec_b.generation_epoch(), 2);
        assert_eq!(rec_b.active_gen(), SleepGenerationSlot::GenB);

        // Re-commit epoch 3 into Gen A, then tear Gen B payload -> MUST recover Gen A (epoch 3)!
        let (g3_clean, _) = SleepBankAbFile::commit_next_generation_direct_aligned(
            &bank_path,
            Some(&rec_b),
            40,
            32,
            8,
            4,
            &[s1, s2, s3],
            false,
        )
        .expect("re-commit epoch 3 -> GenA");
        assert_eq!(g3_clean.active_gen(), SleepGenerationSlot::GenA);
        {
            let mut f = OpenOptions::new().write(true).open(&bank_path).unwrap();
            f.seek(SeekFrom::Start(HUGEPAGE_ALIGN as u64 + 4096)).unwrap();
            f.write_all(&[0xBA, 0xAD, 0xF0, 0x0D]).unwrap();
            f.sync_all().unwrap();
        }
        let rec_a = SleepBankAbFile::load_latest_generation_direct_aligned(
            &bank_path,
            Some(40),
            Some(32),
            false,
        )
        .expect("direct-aligned recover GenA after torn GenB");
        assert_eq!(rec_a.generation_epoch(), 3);
        assert_eq!(rec_a.active_gen(), SleepGenerationSlot::GenA);

        // Topology mismatch fails closed.
        assert!(matches!(
            SleepBankAbFile::load_latest_generation_direct_aligned(
                &bank_path,
                Some(4),
                Some(32),
                false,
            ),
            Err(SleepBankError::TopologyMismatch { .. })
        ));
    }
}
