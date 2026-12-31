// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Cacheline-aligned (`64 B`) lock-free IPC slot descriptor with explicit `cancel_epoch` at offset `32`.

use core::mem::{align_of, offset_of, size_of};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::{IPC_SLOT_HEADER_SIZE, MAX_SLOT_PAYLOAD, SLOT_OFF_CANCEL_EPOCH};

const EPOCH_U48_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;

/// Cacheline-aligned (`#[repr(C, align(64))]`) lock-free IPC slot descriptor.
///
/// Packs `(epoch_u48 << 16) | (state_u8 << 8) | flags_u8` into a single `AtomicU64`
/// to prevent ABA races across slot reclamation and client restarts, while exposing
/// `cancel_epoch: AtomicU64` at exact byte offset [`SLOT_OFF_CANCEL_EPOCH`] (`32`).
#[repr(C, align(64))]
#[derive(Debug)]
pub struct IpcSlotHeader {
    pub state_and_epoch: AtomicU64,
    pub pid_start_ticks: AtomicU64,
    pub client_pid: AtomicU32,
    pub payload_len: AtomicU32,
    pub payload_crc32c: AtomicU32,
    pub _pad0: [u8; 4],
    pub cancel_epoch: AtomicU64,
    pub _pad: [u8; 24],
}

const _: () = assert!(size_of::<IpcSlotHeader>() == IPC_SLOT_HEADER_SIZE);
const _: () = assert!(align_of::<IpcSlotHeader>() == 64);
const _: () = assert!(offset_of!(IpcSlotHeader, cancel_epoch) == SLOT_OFF_CANCEL_EPOCH);

impl Default for IpcSlotHeader {
    fn default() -> Self {
        Self::new()
    }
}

impl IpcSlotHeader {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state_and_epoch: AtomicU64::new(0),
            pid_start_ticks: AtomicU64::new(0),
            client_pid: AtomicU32::new(0),
            payload_len: AtomicU32::new(0),
            payload_crc32c: AtomicU32::new(0),
            _pad0: [0u8; 4],
            cancel_epoch: AtomicU64::new(0),
            _pad: [0u8; 24],
        }
    }

    /// Pack `(epoch_u48, state_u8, flags_u8)` into one `u64` word.
    #[must_use]
    pub const fn pack_state_epoch(epoch_u48: u64, state: u8, flags: u8) -> u64 {
        ((epoch_u48 & EPOCH_U48_MASK) << 16) | ((state as u64) << 8) | (flags as u64)
    }

    /// Unpack `(epoch_u48, state_u8, flags_u8)` from the packed `u64` word.
    #[must_use]
    pub const fn unpack_state_epoch(packed: u64) -> (u64, u8, u8) {
        let epoch = packed >> 16;
        let state = ((packed >> 8) & 0xFF) as u8;
        let flags = (packed & 0xFF) as u8;
        (epoch, state, flags)
    }

    /// Atomically load and unpack `(epoch_u48, state_u8, flags_u8)`.
    #[must_use]
    pub fn load_state_epoch(&self, order: Ordering) -> (u64, u8, u8) {
        Self::unpack_state_epoch(self.state_and_epoch.load(order))
    }

    /// Single-step CAS transition on `(epoch, state, flags)`.
    pub fn try_transition(
        &self,
        expected_epoch: u64,
        expected_state: u8,
        expected_flags: u8,
        new_epoch: u64,
        new_state: u8,
        new_flags: u8,
    ) -> Result<u64, u64> {
        let current = Self::pack_state_epoch(expected_epoch, expected_state, expected_flags);
        let next = Self::pack_state_epoch(new_epoch, new_state, new_flags);
        self.state_and_epoch
            .compare_exchange(current, next, Ordering::AcqRel, Ordering::Acquire)
    }

    /// Read `payload_len` once via atomic load and clamp to [`MAX_SLOT_PAYLOAD`].
    #[must_use]
    pub fn load_clamped_payload_len(&self) -> u32 {
        self.payload_len
            .load(Ordering::Acquire)
            .min(MAX_SLOT_PAYLOAD)
    }
}
