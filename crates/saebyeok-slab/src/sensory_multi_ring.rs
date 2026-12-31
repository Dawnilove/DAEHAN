// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Lock-free `DHSENS02` multi-slot named `RGB24` sensory ring buffer built on [`SharedMemoryArena`]
//! (`0` raw-pointer blocks in this module, `0` external crates):
//! - Up to `16` named slots (canonical defaults: `ext`, `wrist`, `screen`, `ipc_0..ipc_7`)
//! - Per-slot SeqLock sequence counter, `width`, `height`, `byte_len`, `timestamp_ns`, `CRC32C`
//! - Both zero-allocation [`MultiSlotSensoryRing::read_rgb24_into`] and owned [`MultiSlotSensoryRing::read_rgb24`]
//! - Atomic `engage_kill_switch()` locking all slots and zeroizing every slot's metadata & pixels

use core::fmt;
use core::sync::atomic::Ordering;
use std::path::Path;

use saebyeok_contract::{crc32c, IPC_MAX_SENSORY_SLOTS, IPC_MAX_SENSORY_SLOT_NAME_BYTES};

use crate::aligned_arena::{SharedMemoryArena, SharedMemoryError, CACHELINE_ALIGN};

/// 8-byte shared-memory magic for [`MultiSlotSensoryRing`].
pub const SENSORY_MULTI_RING_MAGIC: [u8; 8] = *b"DHSENS02";
/// ABI version for `DHSENS02`.
pub const SENSORY_MULTI_RING_VERSION: u32 = 2;
/// Maximum named slots supported by `DHSENS02` (`16`).
pub const SENSORY_MULTI_MAX_SLOTS: usize = IPC_MAX_SENSORY_SLOTS;
/// Maximum ASCII byte length of a named sensory slot (`64`).
pub const SENSORY_SLOT_NAME_MAX_BYTES: usize = IPC_MAX_SENSORY_SLOT_NAME_BYTES;
/// Maximum per-slot RGB24 payload capacity (`16 MiB`).
pub const SENSORY_MAX_SLOT_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
/// Canonical default slot names (`ext`, `wrist`, `screen`, `ipc_0..ipc_7`).
pub const DEFAULT_SENSORY_SLOT_NAMES: [&str; 11] = [
    "ext", "wrist", "screen", "ipc_0", "ipc_1", "ipc_2", "ipc_3", "ipc_4", "ipc_5", "ipc_6",
    "ipc_7",
];

const GLOBAL_HEADER_BYTES: usize = 64;
const SLOT_DESC_BYTES: usize = 128;
const OFF_VERSION: usize = 8;
const OFF_SLOT_COUNT: usize = 12;
const OFF_SLOT_PAYLOAD_CAP: usize = 16;
const OFF_KILL_SWITCH: usize = 20;
const OFF_GLOBAL_EPOCH: usize = 24;

const SLOT_OFF_SEQ: usize = 0;
const SLOT_OFF_WIDTH: usize = 8;
const SLOT_OFF_HEIGHT: usize = 12;
const SLOT_OFF_BYTE_LEN: usize = 16;
const SLOT_OFF_CRC32C: usize = 20;
const SLOT_OFF_TIMESTAMP_NS: usize = 24;
const SLOT_OFF_NAME_LEN: usize = 32;
const SLOT_OFF_FLAGS: usize = 36;
const SLOT_OFF_NAME_BYTES: usize = 64;

const SEQLOCK_READ_RETRIES: usize = 16;

/// Fail-closed errors returned by [`MultiSlotSensoryRing`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SensoryRingError {
    Shm(SharedMemoryError),
    InvalidSlotCount(usize),
    InvalidSlotName(String),
    DuplicateSlotName(String),
    InvalidPayloadCapacity(usize),
    InvalidHeader(&'static str),
    UnknownSlot(String),
    KillSwitchEngaged,
    EmptySlot(String),
    FrameTooLarge {
        len: usize,
        cap: usize,
    },
    DimensionMismatch {
        width: u32,
        height: u32,
        byte_len: usize,
    },
    CrcMismatch {
        slot: String,
        expected: u32,
        actual: u32,
    },
    ConcurrentWriteContention(String),
}

impl fmt::Display for SensoryRingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shm(e) => write!(f, "sensory ring shared memory error: {e}"),
            Self::InvalidSlotCount(n) => {
                write!(
                    f,
                    "invalid sensory slot count {n} (expected 1..={SENSORY_MULTI_MAX_SLOTS})"
                )
            }
            Self::InvalidSlotName(s) => write!(f, "invalid sensory slot name '{s}'"),
            Self::DuplicateSlotName(s) => write!(f, "duplicate sensory slot name '{s}'"),
            Self::InvalidPayloadCapacity(cap) => {
                write!(f, "invalid sensory slot payload capacity {cap}")
            }
            Self::InvalidHeader(msg) => write!(f, "invalid DHSENS02 header: {msg}"),
            Self::UnknownSlot(s) => write!(f, "unknown sensory slot '{s}'"),
            Self::KillSwitchEngaged => write!(f, "sensory ring kill switch is engaged"),
            Self::EmptySlot(s) => write!(f, "sensory slot '{s}' has no published frame"),
            Self::FrameTooLarge { len, cap } => {
                write!(f, "RGB24 frame ({len} B) exceeds slot capacity ({cap} B)")
            }
            Self::DimensionMismatch {
                width,
                height,
                byte_len,
            } => write!(
                f,
                "RGB24 byte length {byte_len} does not match {width}x{height}x3"
            ),
            Self::CrcMismatch {
                slot,
                expected,
                actual,
            } => write!(
                f,
                "sensory slot '{slot}' CRC32C mismatch (expected 0x{expected:08x}, actual 0x{actual:08x})"
            ),
            Self::ConcurrentWriteContention(s) => {
                write!(f, "concurrent write contention reading sensory slot '{s}'")
            }
        }
    }
}

impl std::error::Error for SensoryRingError {}

impl From<SharedMemoryError> for SensoryRingError {
    fn from(value: SharedMemoryError) -> Self {
        Self::Shm(value)
    }
}

/// Validated `RGB24` frame snapshot read from one named slot of [`MultiSlotSensoryRing`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SensoryFrameSnapshot {
    pub slot_name: String,
    pub seq: u64,
    pub width: u32,
    pub height: u32,
    pub timestamp_ns: u64,
    pub rgb24: Vec<u8>,
}

/// Validate a sensory slot name (`1..=64` printable ASCII graphic bytes).
pub fn validate_sensory_slot_name(name: &str) -> Result<(), SensoryRingError> {
    if name.is_empty()
        || name.len() > SENSORY_SLOT_NAME_MAX_BYTES
        || !name.bytes().all(|b| b.is_ascii_graphic())
    {
        return Err(SensoryRingError::InvalidSlotName(name.to_owned()));
    }
    Ok(())
}

/// Parse a `sensory://<slot>` URI into a validated slot name.
#[must_use]
pub fn parse_sensory_uri(uri: &str) -> Option<&str> {
    let slot = uri.trim().strip_prefix("sensory://")?;
    if validate_sensory_slot_name(slot).is_ok() {
        Some(slot)
    } else {
        None
    }
}

fn align_up_64(n: usize) -> Result<usize, SensoryRingError> {
    if n == 0 || n > SENSORY_MAX_SLOT_PAYLOAD_BYTES {
        return Err(SensoryRingError::InvalidPayloadCapacity(n));
    }
    let aligned = (n + (CACHELINE_ALIGN - 1)) & !(CACHELINE_ALIGN - 1);
    if aligned > SENSORY_MAX_SLOT_PAYLOAD_BYTES {
        return Err(SensoryRingError::InvalidPayloadCapacity(n));
    }
    Ok(aligned)
}

fn total_arena_bytes(slot_count: usize, slot_payload_cap: usize) -> Result<usize, SensoryRingError> {
    let dir_bytes = slot_count
        .checked_mul(SLOT_DESC_BYTES)
        .ok_or(SensoryRingError::InvalidPayloadCapacity(slot_payload_cap))?;
    let payload_total = slot_count
        .checked_mul(slot_payload_cap)
        .ok_or(SensoryRingError::InvalidPayloadCapacity(slot_payload_cap))?;
    GLOBAL_HEADER_BYTES
        .checked_add(dir_bytes)
        .and_then(|n| n.checked_add(payload_total))
        .ok_or(SensoryRingError::InvalidPayloadCapacity(slot_payload_cap))
}

/// Lock-free `DHSENS02` multi-slot `RGB24` volatile sensory ring (`0` raw-pointer blocks).
#[derive(Debug)]
pub struct MultiSlotSensoryRing {
    arena: SharedMemoryArena,
    slot_names: Vec<String>,
    slot_payload_cap: usize,
    payload_base: usize,
}

impl MultiSlotSensoryRing {
    fn open_create_impl(
        path: &Path,
        slot_names: &[&str],
        max_frame_bytes: usize,
        volatile_ram: bool,
    ) -> Result<Self, SensoryRingError> {
        if slot_names.is_empty() || slot_names.len() > SENSORY_MULTI_MAX_SLOTS {
            return Err(SensoryRingError::InvalidSlotCount(slot_names.len()));
        }
        let mut owned_names = Vec::with_capacity(slot_names.len());
        for &name in slot_names {
            validate_sensory_slot_name(name)?;
            if owned_names.iter().any(|existing: &String| existing == name) {
                return Err(SensoryRingError::DuplicateSlotName(name.to_owned()));
            }
            owned_names.push(name.to_owned());
        }
        let slot_payload_cap = align_up_64(max_frame_bytes)?;
        let total_bytes = total_arena_bytes(owned_names.len(), slot_payload_cap)?;
        let arena = if volatile_ram {
            SharedMemoryArena::create_or_open_volatile(path, total_bytes)?
        } else {
            SharedMemoryArena::create_or_open(path, total_bytes)?
        };

        let mut magic = [0u8; 8];
        arena.read_bytes_atomic(0, &mut magic)?;
        if magic != SENSORY_MULTI_RING_MAGIC {
            arena.zeroize_atomic();
            arena.write_bytes_atomic(0, &SENSORY_MULTI_RING_MAGIC)?;
            arena
                .atomic_u32(OFF_VERSION)?
                .store(SENSORY_MULTI_RING_VERSION, Ordering::Release);
            arena
                .atomic_u32(OFF_SLOT_COUNT)?
                .store(owned_names.len() as u32, Ordering::Release);
            arena
                .atomic_u32(OFF_SLOT_PAYLOAD_CAP)?
                .store(slot_payload_cap as u32, Ordering::Release);
            arena.atomic_u32(OFF_KILL_SWITCH)?.store(0, Ordering::Release);
            arena.atomic_u64(OFF_GLOBAL_EPOCH)?.store(0, Ordering::Release);

            for (idx, name) in owned_names.iter().enumerate() {
                let desc_off = GLOBAL_HEADER_BYTES + idx * SLOT_DESC_BYTES;
                arena
                    .atomic_u32(desc_off + SLOT_OFF_NAME_LEN)?
                    .store(name.len() as u32, Ordering::Release);
                let mut padded = [0u8; SENSORY_SLOT_NAME_MAX_BYTES];
                padded[..name.len()].copy_from_slice(name.as_bytes());
                arena.write_bytes_atomic(desc_off + SLOT_OFF_NAME_BYTES, &padded)?;
            }
        } else {
            let ver = arena.atomic_u32(OFF_VERSION)?.load(Ordering::Acquire);
            let cnt = arena.atomic_u32(OFF_SLOT_COUNT)?.load(Ordering::Acquire) as usize;
            let cap = arena.atomic_u32(OFF_SLOT_PAYLOAD_CAP)?.load(Ordering::Acquire) as usize;
            if ver != SENSORY_MULTI_RING_VERSION
                || cnt != owned_names.len()
                || cap != slot_payload_cap
            {
                return Err(SensoryRingError::InvalidHeader(
                    "existing DHSENS02 header geometry mismatch",
                ));
            }
        }

        let payload_base = GLOBAL_HEADER_BYTES + owned_names.len() * SLOT_DESC_BYTES;
        Ok(Self {
            arena,
            slot_names: owned_names,
            slot_payload_cap,
            payload_base,
        })
    }

    /// Create or open a `DHSENS02` multi-slot sensory ring at `path`.
    pub fn create_or_open(
        path: &Path,
        slot_names: &[&str],
        max_frame_bytes: usize,
    ) -> Result<Self, SensoryRingError> {
        Self::open_create_impl(path, slot_names, max_frame_bytes, false)
    }

    /// Create or open a volatile RAM-backed (`tmpfs`/`ramfs` verified on Linux) `DHSENS02` ring.
    pub fn create_or_open_volatile(
        path: &Path,
        slot_names: &[&str],
        max_frame_bytes: usize,
    ) -> Result<Self, SensoryRingError> {
        Self::open_create_impl(path, slot_names, max_frame_bytes, true)
    }

    fn open_existing_impl(
        path: &Path,
        slot_count: usize,
        max_frame_bytes: usize,
        volatile_ram: bool,
    ) -> Result<Self, SensoryRingError> {
        if slot_count == 0 || slot_count > SENSORY_MULTI_MAX_SLOTS {
            return Err(SensoryRingError::InvalidSlotCount(slot_count));
        }
        let slot_payload_cap = align_up_64(max_frame_bytes)?;
        let total_bytes = total_arena_bytes(slot_count, slot_payload_cap)?;
        let arena = if volatile_ram {
            SharedMemoryArena::open_existing_volatile(path, total_bytes)?
        } else {
            SharedMemoryArena::open_existing(path, total_bytes)?
        };

        let mut magic = [0u8; 8];
        arena.read_bytes_atomic(0, &mut magic)?;
        if magic != SENSORY_MULTI_RING_MAGIC {
            return Err(SensoryRingError::InvalidHeader("magic mismatch"));
        }
        let ver = arena.atomic_u32(OFF_VERSION)?.load(Ordering::Acquire);
        let cnt = arena.atomic_u32(OFF_SLOT_COUNT)?.load(Ordering::Acquire) as usize;
        let cap = arena.atomic_u32(OFF_SLOT_PAYLOAD_CAP)?.load(Ordering::Acquire) as usize;
        if ver != SENSORY_MULTI_RING_VERSION || cnt != slot_count || cap != slot_payload_cap {
            return Err(SensoryRingError::InvalidHeader(
                "version/slot_count/cap mismatch",
            ));
        }

        let mut slot_names = Vec::with_capacity(slot_count);
        for idx in 0..slot_count {
            let desc_off = GLOBAL_HEADER_BYTES + idx * SLOT_DESC_BYTES;
            let name_len = arena
                .atomic_u32(desc_off + SLOT_OFF_NAME_LEN)?
                .load(Ordering::Acquire) as usize;
            if name_len == 0 || name_len > SENSORY_SLOT_NAME_MAX_BYTES {
                return Err(SensoryRingError::InvalidHeader("corrupt slot name length"));
            }
            let mut raw = [0u8; SENSORY_SLOT_NAME_MAX_BYTES];
            arena.read_bytes_atomic(desc_off + SLOT_OFF_NAME_BYTES, &mut raw)?;
            let name = core::str::from_utf8(&raw[..name_len])
                .map_err(|_| SensoryRingError::InvalidHeader("non-UTF8 slot name"))?;
            validate_sensory_slot_name(name)?;
            slot_names.push(name.to_owned());
        }

        let payload_base = GLOBAL_HEADER_BYTES + slot_count * SLOT_DESC_BYTES;
        Ok(Self {
            arena,
            slot_names,
            slot_payload_cap,
            payload_base,
        })
    }

    /// Open an existing `DHSENS02` ring file with verified geometry and slot names.
    pub fn open_existing(
        path: &Path,
        slot_count: usize,
        max_frame_bytes: usize,
    ) -> Result<Self, SensoryRingError> {
        Self::open_existing_impl(path, slot_count, max_frame_bytes, false)
    }

    /// Open an existing volatile RAM-backed `DHSENS02` ring file.
    pub fn open_existing_volatile(
        path: &Path,
        slot_count: usize,
        max_frame_bytes: usize,
    ) -> Result<Self, SensoryRingError> {
        Self::open_existing_impl(path, slot_count, max_frame_bytes, true)
    }

    #[must_use]
    pub fn slot_names(&self) -> &[String] {
        &self.slot_names
    }

    #[must_use]
    pub fn slot_index(&self, name: &str) -> Option<usize> {
        self.slot_names.iter().position(|s| s == name)
    }

    #[must_use]
    pub const fn slot_payload_cap(&self) -> usize {
        self.slot_payload_cap
    }

    #[must_use]
    pub fn is_kill_switch_engaged(&self) -> bool {
        self.arena
            .atomic_u32(OFF_KILL_SWITCH)
            .map(|a| a.load(Ordering::Acquire) != 0)
            .unwrap_or(true)
    }

    #[inline]
    fn slot_desc_offset(&self, idx: usize) -> usize {
        GLOBAL_HEADER_BYTES + idx * SLOT_DESC_BYTES
    }

    #[inline]
    fn slot_payload_offset(&self, idx: usize) -> usize {
        self.payload_base + idx * self.slot_payload_cap
    }

    fn zeroize_slot_payload(&self, idx: usize) {
        let base = self.slot_payload_offset(idx);
        let zeros = [0u8; 4096];
        let mut off = 0usize;
        while off < self.slot_payload_cap {
            let chunk = (self.slot_payload_cap - off).min(zeros.len());
            let _ = self.arena.write_bytes_atomic(base + off, &zeros[..chunk]);
            off += chunk;
        }
    }

    /// Publish an `RGB24` frame into named slot `slot_name` with SeqLock framing + `CRC32C`.
    pub fn publish_rgb24(
        &self,
        slot_name: &str,
        width: u32,
        height: u32,
        rgb24: &[u8],
        timestamp_ns: u64,
    ) -> Result<u64, SensoryRingError> {
        if self.is_kill_switch_engaged() {
            return Err(SensoryRingError::KillSwitchEngaged);
        }
        let idx = self
            .slot_index(slot_name)
            .ok_or_else(|| SensoryRingError::UnknownSlot(slot_name.to_owned()))?;
        let expected_len = usize::try_from(width)
            .ok()
            .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
            .and_then(|px| px.checked_mul(3))
            .ok_or(SensoryRingError::DimensionMismatch {
                width,
                height,
                byte_len: rgb24.len(),
            })?;
        if width == 0 || height == 0 || expected_len != rgb24.len() {
            return Err(SensoryRingError::DimensionMismatch {
                width,
                height,
                byte_len: rgb24.len(),
            });
        }
        if rgb24.len() > self.slot_payload_cap {
            return Err(SensoryRingError::FrameTooLarge {
                len: rgb24.len(),
                cap: self.slot_payload_cap,
            });
        }

        let desc_off = self.slot_desc_offset(idx);
        let payload_off = self.slot_payload_offset(idx);
        let seq_atom = self.arena.atomic_u64(desc_off + SLOT_OFF_SEQ)?;

        let odd_seq = loop {
            let cur = seq_atom.load(Ordering::Acquire);
            if (cur & 1) != 0 {
                return Err(SensoryRingError::ConcurrentWriteContention(
                    slot_name.to_owned(),
                ));
            }
            let next_odd = cur.wrapping_add(1);
            if seq_atom
                .compare_exchange(cur, next_odd, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break next_odd;
            }
        };

        let checksum = crc32c(rgb24);
        self.arena.write_bytes_atomic(payload_off, rgb24)?;
        self.arena
            .atomic_u32(desc_off + SLOT_OFF_WIDTH)?
            .store(width, Ordering::Release);
        self.arena
            .atomic_u32(desc_off + SLOT_OFF_HEIGHT)?
            .store(height, Ordering::Release);
        self.arena
            .atomic_u32(desc_off + SLOT_OFF_BYTE_LEN)?
            .store(rgb24.len() as u32, Ordering::Release);
        self.arena
            .atomic_u32(desc_off + SLOT_OFF_CRC32C)?
            .store(checksum, Ordering::Release);
        self.arena
            .atomic_u64(desc_off + SLOT_OFF_TIMESTAMP_NS)?
            .store(timestamp_ns, Ordering::Release);
        self.arena
            .atomic_u32(desc_off + SLOT_OFF_FLAGS)?
            .store(1, Ordering::Release);

        if self.is_kill_switch_engaged() {
            self.zeroize_slot_payload(idx);
            seq_atom.store(0, Ordering::Release);
            return Err(SensoryRingError::KillSwitchEngaged);
        }

        let published_seq = odd_seq.wrapping_add(1);
        seq_atom.store(published_seq, Ordering::Release);
        self.arena
            .atomic_u64(OFF_GLOBAL_EPOCH)?
            .fetch_add(1, Ordering::AcqRel);
        Ok(published_seq)
    }

    /// Zero-allocation SeqLock read of the latest `RGB24` frame from `slot_name` into `dst`
    /// (`0 B` heap alloc), returning `(seq, width, height, timestamp_ns, byte_len)`.
    pub fn read_rgb24_into(
        &self,
        slot_name: &str,
        dst: &mut [u8],
    ) -> Result<(u64, u32, u32, u64, usize), SensoryRingError> {
        if self.is_kill_switch_engaged() {
            return Err(SensoryRingError::KillSwitchEngaged);
        }
        let idx = self
            .slot_index(slot_name)
            .ok_or_else(|| SensoryRingError::UnknownSlot(slot_name.to_owned()))?;
        let desc_off = self.slot_desc_offset(idx);
        let payload_off = self.slot_payload_offset(idx);
        let seq_atom = self.arena.atomic_u64(desc_off + SLOT_OFF_SEQ)?;

        for _ in 0..SEQLOCK_READ_RETRIES {
            if self.is_kill_switch_engaged() {
                return Err(SensoryRingError::KillSwitchEngaged);
            }
            let s1 = seq_atom.load(Ordering::Acquire);
            if s1 == 0 {
                return Err(SensoryRingError::EmptySlot(slot_name.to_owned()));
            }
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let width = self
                .arena
                .atomic_u32(desc_off + SLOT_OFF_WIDTH)?
                .load(Ordering::Acquire);
            let height = self
                .arena
                .atomic_u32(desc_off + SLOT_OFF_HEIGHT)?
                .load(Ordering::Acquire);
            let byte_len = self
                .arena
                .atomic_u32(desc_off + SLOT_OFF_BYTE_LEN)?
                .load(Ordering::Acquire) as usize;
            let expected_crc = self
                .arena
                .atomic_u32(desc_off + SLOT_OFF_CRC32C)?
                .load(Ordering::Acquire);
            let timestamp_ns = self
                .arena
                .atomic_u64(desc_off + SLOT_OFF_TIMESTAMP_NS)?
                .load(Ordering::Acquire);

            let expected_dim_bytes = usize::try_from(width)
                .ok()
                .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
                .and_then(|px| px.checked_mul(3));
            if byte_len == 0
                || byte_len > self.slot_payload_cap
                || expected_dim_bytes != Some(byte_len)
            {
                let s2 = seq_atom.load(Ordering::Acquire);
                if s1 != s2 {
                    continue;
                }
                return Err(SensoryRingError::DimensionMismatch {
                    width,
                    height,
                    byte_len,
                });
            }
            if dst.len() < byte_len {
                return Err(SensoryRingError::FrameTooLarge {
                    len: byte_len,
                    cap: dst.len(),
                });
            }

            self.arena
                .read_bytes_atomic(payload_off, &mut dst[..byte_len])?;

            let s2 = seq_atom.load(Ordering::Acquire);
            if s1 != s2 {
                continue;
            }
            if self.is_kill_switch_engaged() {
                return Err(SensoryRingError::KillSwitchEngaged);
            }
            let actual_crc = crc32c(&dst[..byte_len]);
            if actual_crc != expected_crc {
                return Err(SensoryRingError::CrcMismatch {
                    slot: slot_name.to_owned(),
                    expected: expected_crc,
                    actual: actual_crc,
                });
            }
            return Ok((s1, width, height, timestamp_ns, byte_len));
        }
        Err(SensoryRingError::ConcurrentWriteContention(
            slot_name.to_owned(),
        ))
    }

    /// Read the latest consistent `RGB24` frame from `slot_name` with SeqLock + `CRC32C` verification.
    pub fn read_rgb24(&self, slot_name: &str) -> Result<SensoryFrameSnapshot, SensoryRingError> {
        if self.is_kill_switch_engaged() {
            return Err(SensoryRingError::KillSwitchEngaged);
        }
        let idx = self
            .slot_index(slot_name)
            .ok_or_else(|| SensoryRingError::UnknownSlot(slot_name.to_owned()))?;
        let desc_off = self.slot_desc_offset(idx);
        let payload_off = self.slot_payload_offset(idx);
        let seq_atom = self.arena.atomic_u64(desc_off + SLOT_OFF_SEQ)?;

        for _ in 0..SEQLOCK_READ_RETRIES {
            if self.is_kill_switch_engaged() {
                return Err(SensoryRingError::KillSwitchEngaged);
            }
            let s1 = seq_atom.load(Ordering::Acquire);
            if s1 == 0 {
                return Err(SensoryRingError::EmptySlot(slot_name.to_owned()));
            }
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let width = self
                .arena
                .atomic_u32(desc_off + SLOT_OFF_WIDTH)?
                .load(Ordering::Acquire);
            let height = self
                .arena
                .atomic_u32(desc_off + SLOT_OFF_HEIGHT)?
                .load(Ordering::Acquire);
            let byte_len = self
                .arena
                .atomic_u32(desc_off + SLOT_OFF_BYTE_LEN)?
                .load(Ordering::Acquire) as usize;
            let expected_crc = self
                .arena
                .atomic_u32(desc_off + SLOT_OFF_CRC32C)?
                .load(Ordering::Acquire);
            let timestamp_ns = self
                .arena
                .atomic_u64(desc_off + SLOT_OFF_TIMESTAMP_NS)?
                .load(Ordering::Acquire);

            let expected_dim_bytes = usize::try_from(width)
                .ok()
                .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
                .and_then(|px| px.checked_mul(3));
            if byte_len == 0
                || byte_len > self.slot_payload_cap
                || expected_dim_bytes != Some(byte_len)
            {
                let s2 = seq_atom.load(Ordering::Acquire);
                if s1 != s2 {
                    continue;
                }
                return Err(SensoryRingError::DimensionMismatch {
                    width,
                    height,
                    byte_len,
                });
            }

            let mut buf = vec![0u8; byte_len];
            self.arena.read_bytes_atomic(payload_off, &mut buf)?;

            let s2 = seq_atom.load(Ordering::Acquire);
            if s1 != s2 {
                continue;
            }
            if self.is_kill_switch_engaged() {
                return Err(SensoryRingError::KillSwitchEngaged);
            }
            let actual_crc = crc32c(&buf);
            if actual_crc != expected_crc {
                return Err(SensoryRingError::CrcMismatch {
                    slot: slot_name.to_owned(),
                    expected: expected_crc,
                    actual: actual_crc,
                });
            }
            return Ok(SensoryFrameSnapshot {
                slot_name: slot_name.to_owned(),
                seq: s1,
                width,
                height,
                timestamp_ns,
                rgb24: buf,
            });
        }
        Err(SensoryRingError::ConcurrentWriteContention(
            slot_name.to_owned(),
        ))
    }

    /// Atomically engage the kill switch (`sensory-off`), locking all future publishes/reads and
    /// zeroizing every slot's metadata and RGB24 pixel arena.
    pub fn engage_kill_switch(&self) {
        if let Ok(ks) = self.arena.atomic_u32(OFF_KILL_SWITCH) {
            ks.store(1, Ordering::SeqCst);
        }
        for idx in 0..self.slot_names.len() {
            let desc_off = self.slot_desc_offset(idx);
            if let Ok(a) = self.arena.atomic_u64(desc_off + SLOT_OFF_SEQ) {
                a.store(0, Ordering::SeqCst);
            }
            for off in [
                SLOT_OFF_WIDTH,
                SLOT_OFF_HEIGHT,
                SLOT_OFF_BYTE_LEN,
                SLOT_OFF_CRC32C,
                SLOT_OFF_FLAGS,
            ] {
                if let Ok(a) = self.arena.atomic_u32(desc_off + off) {
                    a.store(0, Ordering::SeqCst);
                }
            }
            if let Ok(a) = self.arena.atomic_u64(desc_off + SLOT_OFF_TIMESTAMP_NS) {
                a.store(0, Ordering::SeqCst);
            }
            self.zeroize_slot_payload(idx);
        }
        core::sync::atomic::fence(Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use super::*;

    fn workspace_tmp_ring_path(tag: &str) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.tmp");
        let _ = fs::create_dir_all(&dir);
        let p = dir.join(format!("{tag}_{}.ring", std::process::id()));
        let _ = fs::remove_file(&p);
        p
    }

    #[test]
    fn test_dhsens02_multi_slot_publish_read_zero_alloc_crc_and_kill_switch_zeroization() {
        let path = workspace_tmp_ring_path("dhsens02_multi_slot");
        let ring = MultiSlotSensoryRing::create_or_open(&path, &DEFAULT_SENSORY_SLOT_NAMES, 4096)
            .expect("create DHSENS02 ring");
        assert_eq!(ring.slot_names().len(), DEFAULT_SENSORY_SLOT_NAMES.len());
        assert_eq!(parse_sensory_uri("sensory://wrist"), Some("wrist"));
        assert_eq!(parse_sensory_uri("sensory://ipc_7"), Some("ipc_7"));
        assert_eq!(parse_sensory_uri("http://wrist"), None);

        assert!(matches!(
            ring.read_rgb24("ext"),
            Err(SensoryRingError::EmptySlot(_))
        ));

        let ext_px = vec![0x11u8; 4 * 3 * 3];
        let wrist_px = vec![0x22u8; 2 * 2 * 3];
        let ipc0_px = vec![0x33u8; 3 * 3 * 3];
        let seq_ext = ring
            .publish_rgb24("ext", 4, 3, &ext_px, 1001)
            .expect("publish ext");
        assert_eq!(seq_ext, 2);
        let seq_wrist = ring
            .publish_rgb24("wrist", 2, 2, &wrist_px, 1002)
            .expect("publish wrist");
        assert_eq!(seq_wrist, 2);
        ring.publish_rgb24("ipc_0", 3, 3, &ipc0_px, 1003)
            .expect("publish ipc_0");

        let reader = MultiSlotSensoryRing::open_existing(
            &path,
            DEFAULT_SENSORY_SLOT_NAMES.len(),
            4096,
        )
        .expect("open existing DHSENS02");
        let snap_ext = reader.read_rgb24("ext").expect("read ext");
        assert_eq!(snap_ext.rgb24, ext_px);
        assert_eq!(
            (snap_ext.width, snap_ext.height, snap_ext.timestamp_ns),
            (4, 3, 1001)
        );
        let mut scratch = [0u8; 64];
        let (seq_z, wz, hz, tz, len_z) = reader
            .read_rgb24_into("wrist", &mut scratch)
            .expect("zero-alloc read_rgb24_into");
        assert_eq!((seq_z, wz, hz, tz, len_z), (2, 2, 2, 1002, 12));
        assert_eq!(&scratch[..len_z], wrist_px.as_slice());
        assert_eq!(reader.read_rgb24("ipc_0").expect("read ipc_0").rgb24, ipc0_px);

        assert!(matches!(
            ring.publish_rgb24("unknown", 1, 1, &[1, 2, 3], 0),
            Err(SensoryRingError::UnknownSlot(_))
        ));
        assert!(matches!(
            ring.publish_rgb24("ext", 2, 2, &[1, 2, 3], 0),
            Err(SensoryRingError::DimensionMismatch { .. })
        ));

        let ext_idx = ring.slot_index("ext").unwrap();
        let corrupt_off = ring.slot_payload_offset(ext_idx);
        ring.arena.write_bytes_atomic(corrupt_off, &[0xFF]).unwrap();
        assert!(matches!(
            reader.read_rgb24("ext"),
            Err(SensoryRingError::CrcMismatch { .. })
        ));

        ring.engage_kill_switch();
        assert!(ring.is_kill_switch_engaged());
        assert!(reader.is_kill_switch_engaged());
        assert_eq!(
            ring.publish_rgb24("wrist", 2, 2, &wrist_px, 2000),
            Err(SensoryRingError::KillSwitchEngaged)
        );
        assert_eq!(
            reader.read_rgb24("wrist"),
            Err(SensoryRingError::KillSwitchEngaged)
        );
        for idx in 0..ring.slot_names().len() {
            let mut verify_zero = vec![0xAAu8; ring.slot_payload_cap()];
            ring.arena
                .read_bytes_atomic(ring.slot_payload_offset(idx), &mut verify_zero)
                .unwrap();
            assert!(
                verify_zero.iter().all(|&b| b == 0),
                "slot {idx} payload not fully zeroized after engage_kill_switch"
            );
        }

        drop(reader);
        drop(ring);
        let _ = fs::remove_file(&path);
    }
}
