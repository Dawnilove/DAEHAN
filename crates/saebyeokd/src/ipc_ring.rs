// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)

use std::collections::HashMap;
use std::fmt;
use std::path::{Component, Path};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::time::{Duration, Instant};

use saebyeok_contract::SLOT_OFF_CANCEL_EPOCH;
use saebyeok_gate::crc32c;
use saebyeok_slab::{SharedMemoryArena, CACHELINE_ALIGN};

/// Canonical runtime IPC ring path inside `systemd` `RuntimeDirectory=saebyeok` (`0750`).
/// World-writable `/dev/shm` (`1777`) is strictly forbidden (`[SRE-M2]`).
pub const DEFAULT_IPC_RING_PATH: &str = "/run/saebyeok/ipc.ring";
/// Legacy IPC ring directory prefix accepted for backward compatibility.
pub const LEGACY_IPC_RING_DIR_PREFIX: &str = "/run/daehan/";

/// Maximum payload bytes per slot (clamped via single atomic read to defeat double-fetch).
pub const MAX_SLOT_PAYLOAD: usize = 4096;

/// Non-spoofable per-slot submission deadline tracked in daemon-private memory (`250 ms`).
pub const SUBMIT_DEADLINE_NS: u64 = 250_000_000;

/// Maximum time an unclaimed `Completed` response slot (or orphaned `Processing` request slot)
/// may sit in shared memory before daemon reaping recycles it (`5 s`).
pub const RESPONSE_TTL_NS: u64 = 5_000_000_000;

static LOGICAL_IPC_CLIENT_SEQ: AtomicU32 = AtomicU32::new(1);

/// Allocate a non-zero per-request logical `client_id` so concurrent requests originating from
/// the same multi-threaded gateway process (`saebyeok-gateway`) do not self-throttle on the
/// `max(1, num_slots / 4)` per-client slot quota while keeping the real OS `client_pid` intact
/// for crash/liveness detection.
#[must_use]
pub fn next_logical_ipc_client_id() -> u32 {
    let seq = LOGICAL_IPC_CLIENT_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut x = std::process::id().wrapping_mul(0x9E37_79B1) ^ seq.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    if x == 0 { 1 } else { x }
}

/// Strictly verify whether Linux process `pid` is still alive (non-zombie) with matching
/// `/proc/<pid>/stat` field-22 `starttime` clock ticks.
#[must_use]
pub fn is_ipc_client_pid_alive(pid: u32, expected_ticks: u64) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
            return false;
        };
        let Some(rparen) = stat.rfind(')') else {
            return false;
        };
        let Some(rest) = stat.get(rparen + 1..) else {
            return false;
        };
        let mut fields = rest.split_ascii_whitespace();
        let Some(state) = fields.next() else {
            return false;
        };
        if matches!(state, "Z" | "X" | "x") {
            return false;
        }
        let Some(live_ticks) = fields.nth(18).and_then(|t| t.parse::<u64>().ok()) else {
            return false;
        };
        live_ticks > 0 && (expected_ticks <= 1 || live_ticks == expected_ticks)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = expected_ticks;
        true
    }
}

/// Read the immutable process start-time clock ticks (field 22 of `/proc/<pid>/stat`) on Linux
/// to defeat PID-reuse races; returns `1` on non-Linux hosts or if unreadable.
#[must_use]
pub fn read_process_start_ticks(pid: u32) -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            if let Some(rparen) = stat.rfind(')') {
                if let Some(rest) = stat.get(rparen + 1..) {
                    // After `pid (comm)`, field 3 (`state`) is index 0, so field 22 (`starttime`) is index 19.
                    if let Some(tok) = rest.split_ascii_whitespace().nth(19) {
                        if let Ok(ticks) = tok.parse::<u64>() {
                            if ticks > 0 {
                                return ticks;
                            }
                        }
                    }
                }
            }
        }
        1
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        1
    }
}

/// Slot lifecycle states packed into bits `[15:8]` of `state_and_epoch`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    Free = 0,
    Claimed = 1,
    Submitted = 2,
    Processing = 3,
    Completed = 4,
    Quarantined = 5,
}

impl SlotState {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(SlotState::Free),
            1 => Some(SlotState::Claimed),
            2 => Some(SlotState::Submitted),
            3 => Some(SlotState::Processing),
            4 => Some(SlotState::Completed),
            5 => Some(SlotState::Quarantined),
            _ => None,
        }
    }
}

/// Packs `(epoch_u48, state_u8, flags_u8)` into a single `u64` for ABA-free CAS transitions.
#[inline]
pub const fn pack_state_epoch(epoch_u48: u64, state: SlotState, flags: u8) -> u64 {
    let e = epoch_u48 & 0x0000_FFFF_FFFF_FFFF;
    (e << 16) | ((state as u64) << 8) | (flags as u64)
}

/// Unpacks `(epoch_u48, state_u8, flags_u8)` from an atomic `state_and_epoch` word.
#[inline]
pub fn unpack_state_epoch(word: u64) -> (u64, Option<SlotState>, u8) {
    let epoch = word >> 16;
    let state_raw = ((word >> 8) & 0xFF) as u8;
    let flags = (word & 0xFF) as u8;
    (epoch, SlotState::from_u8(state_raw), flags)
}

/// Cacheline-aligned (`64 B`) epoch-guarded IPC slot header (`[B5]`, `[M2]`).
#[repr(C, align(64))]
pub struct IpcSlotHeader {
    pub state_and_epoch: AtomicU64,
    pub payload_len: AtomicU32,
    pub payload_crc32c: AtomicU32,
    pub client_pid: AtomicU32,
    pub client_id: AtomicU32,
    pub pid_start_ticks: AtomicU64,
    pub cancel_epoch: AtomicU64,
    _pad: [u8; 24],
}

impl IpcSlotHeader {
    pub fn new_free() -> Self {
        Self {
            state_and_epoch: AtomicU64::new(pack_state_epoch(1, SlotState::Free, 0)),
            payload_len: AtomicU32::new(0),
            payload_crc32c: AtomicU32::new(0),
            client_pid: AtomicU32::new(0),
            client_id: AtomicU32::new(0),
            pid_start_ticks: AtomicU64::new(0),
            cancel_epoch: AtomicU64::new(0),
            _pad: [0u8; 24],
        }
    }
}

/// Validates that a production IPC ring path is strictly normalized (absolute, zero `..` / `.`
/// traversal), NOT in world-writable `/dev/shm`, `/tmp`, or `/var/tmp`, and resides under an
/// approved runtime directory (`/run/saebyeok/`, `/run/user/<uid>/saebyeok/`,
/// `$XDG_RUNTIME_DIR/saebyeok/`, or legacy `/run/daehan/` / `/run/user/<uid>/daehan/`).
pub fn validate_production_ring_path(path: &Path) -> Result<(), IpcError> {
    let s = path.to_string_lossy();
    if s.is_empty() || !path.is_absolute() {
        return Err(IpcError::InsecurePath(format!(
            "relative or empty production ring path forbidden: '{s}' (use {DEFAULT_IPC_RING_PATH})"
        )));
    }
    if s.contains("/./")
        || s.ends_with("/.")
        || path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
    {
        return Err(IpcError::InsecurePath(format!(
            "non-normalized ring path with '.' or '..' traversal forbidden: '{s}'"
        )));
    }
    if path.file_name().is_none() {
        return Err(IpcError::InsecurePath(format!(
            "ring path missing filename: '{s}'"
        )));
    }
    if s == "/dev/shm"
        || s.starts_with("/dev/shm/")
        || s == "/tmp"
        || s.starts_with("/tmp/")
        || s == "/var/tmp"
        || s.starts_with("/var/tmp/")
    {
        return Err(IpcError::InsecurePath(format!(
            "world-writable ring path forbidden: '{s}' (use {DEFAULT_IPC_RING_PATH})"
        )));
    }
    if s.starts_with("/run/saebyeok/") || s.starts_with(LEGACY_IPC_RING_DIR_PREFIX) {
        return Ok(());
    }
    if let Some(rest) = s.strip_prefix("/run/user/") {
        if let Some((uid_seg, tail)) = rest.split_once('/') {
            if !uid_seg.is_empty()
                && uid_seg.bytes().all(|b| b.is_ascii_digit())
                && (tail.starts_with("saebyeok/") || tail.starts_with("daehan/"))
            {
                return Ok(());
            }
        }
    }
    if let Ok(xdg_raw) = std::env::var("XDG_RUNTIME_DIR") {
        let xdg = Path::new(xdg_raw.trim());
        let xs = xdg.to_string_lossy();
        let xdg_safe = xdg.is_absolute()
            && !xdg
                .components()
                .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
            && !xs.starts_with("/dev/shm")
            && !xs.starts_with("/tmp")
            && !xs.starts_with("/var/tmp");
        if xdg_safe && (path.starts_with(xdg.join("saebyeok")) || path.starts_with(xdg.join("daehan"))) {
            return Ok(());
        }
    }
    Err(IpcError::InsecurePath(format!(
        "unapproved production ring path '{s}' (expected /run/saebyeok/, /run/user/<uid>/saebyeok/, or $XDG_RUNTIME_DIR/saebyeok/)"
    )))
}

fn validate_ring_bind_path_hygiene(path: &Path) -> Result<(), IpcError> {
    let s = path.to_string_lossy();
    if s.is_empty()
        || path
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(IpcError::InsecurePath(format!(
            "invalid or parent-traversing IPC ring path '{s}'"
        )));
    }
    if s == "/dev/shm" || s.starts_with("/dev/shm/") {
        return Err(IpcError::InsecurePath(format!(
            "world-writable /dev/shm IPC ring path forbidden: '{s}'"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IpcError {
    /// Ring saturated or per-client slot quota `max(1, slots / 4)` exceeded (`HTTP 429` equivalent).
    Busy429(String),
    /// Payload exceeds `MAX_SLOT_PAYLOAD`.
    PayloadTooLarge(usize),
    /// Epoch/ABA mismatch or illegal slot state transition.
    EpochMismatch(String),
    /// Payload CRC32C check failed or TOCTOU double-fetch detected (slot quarantined).
    IntegrityFailure(String),
    /// Insecure IPC ring path (`/dev/shm`, `/tmp`).
    InsecurePath(String),
    /// Invalid slot index.
    InvalidSlot(usize),
}

impl fmt::Display for IpcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IpcError::Busy429(m) => write!(f, "BUSY_429: {m}"),
            IpcError::PayloadTooLarge(n) => {
                write!(f, "PAYLOAD_TOO_LARGE: {n} > {MAX_SLOT_PAYLOAD}")
            }
            IpcError::EpochMismatch(m) => write!(f, "EPOCH_MISMATCH: {m}"),
            IpcError::IntegrityFailure(m) => write!(f, "INTEGRITY_FAILURE: {m}"),
            IpcError::InsecurePath(m) => write!(f, "INSECURE_PATH: {m}"),
            IpcError::InvalidSlot(i) => write!(f, "INVALID_SLOT: {i}"),
        }
    }
}

impl std::error::Error for IpcError {}

/// Claimed slot ticket handed back to a client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotTicket {
    pub slot_idx: usize,
    pub epoch: u64,
    pub client_id: u32,
}

/// Verified message copied into daemon-private memory after single-fetch + CRC32C validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsumedMessage {
    pub slot_idx: usize,
    pub epoch: u64,
    pub client_id: u32,
    pub client_pid: u32,
    pub pid_start_ticks: u64,
    pub payload: Vec<u8>,
}

/// Non-spoofable daemon-private slot lease entry (never exposed in shared memory).
#[derive(Debug, Clone)]
pub struct DaemonSlotLease {
    pub slot_idx: usize,
    pub active: bool,
    pub quarantined: bool,
    pub client_id: u32,
    pub client_pid: u32,
    pub pid_start_ticks: u64,
    pub epoch: u64,
    pub submit_deadline_mono_ns: u64,
    pub quarantine_release_sweep: u64,
}

impl DaemonSlotLease {
    fn empty(slot_idx: usize) -> Self {
        Self {
            slot_idx,
            active: false,
            quarantined: false,
            client_id: 0,
            client_pid: 0,
            pid_start_ticks: 0,
            epoch: 1,
            submit_deadline_mono_ns: 0,
            quarantine_release_sweep: 0,
        }
    }
}

struct IpcSlot {
    header: IpcSlotHeader,
    payload: Vec<AtomicU8>,
}

impl IpcSlot {
    fn new() -> Self {
        let mut payload = Vec::with_capacity(MAX_SLOT_PAYLOAD);
        for _ in 0..MAX_SLOT_PAYLOAD {
            payload.push(AtomicU8::new(0));
        }
        Self {
            header: IpcSlotHeader::new_free(),
            payload,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReapReport {
    pub newly_quarantined: usize,
    pub released_from_quarantine: usize,
}

/// Lock-free epoch-guarded IPC ring with daemon-private leases, per-client cap `max(1, slots / 4)`,
/// `250 ms` non-spoofable submit deadline, `Quarantined` grace epoch, and `Busy429` backpressure.
pub struct IpcRing {
    slots: Vec<IpcSlot>,
    leases: Vec<DaemonSlotLease>,
    client_active_counts: HashMap<u32, usize>,
    max_slots_per_client: usize,
    submit_deadline_ns: u64,
    sweep_epoch: u64,
    next_alloc_cursor: usize,
}

impl IpcRing {
    pub fn new(num_slots: usize) -> Self {
        let count = num_slots.max(1);
        let mut slots = Vec::with_capacity(count);
        let mut leases = Vec::with_capacity(count);
        for i in 0..count {
            slots.push(IpcSlot::new());
            leases.push(DaemonSlotLease::empty(i));
        }
        Self {
            slots,
            leases,
            client_active_counts: HashMap::new(),
            max_slots_per_client: (count / 4).max(1),
            submit_deadline_ns: SUBMIT_DEADLINE_NS,
            sweep_epoch: 0,
            next_alloc_cursor: 0,
        }
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn max_slots_per_client(&self) -> usize {
        self.max_slots_per_client
    }

    pub fn leases(&self) -> &[DaemonSlotLease] {
        &self.leases
    }

    pub fn active_slot_count(&self) -> usize {
        self.leases.iter().filter(|l| l.active).count()
    }

    pub fn quarantined_slot_count(&self) -> usize {
        self.leases.iter().filter(|l| l.quarantined).count()
    }

    pub fn slot_state(&self, idx: usize) -> Option<(u64, Option<SlotState>, u8)> {
        self.slots
            .get(idx)
            .map(|s| unpack_state_epoch(s.header.state_and_epoch.load(Ordering::Acquire)))
    }

    /// Claims a `Free` slot for `(client_id, client_pid, pid_start_ticks)`.
    /// Enforces per-client cap `max(1, slots / 4)` and emits `Busy429` when saturated.
    pub fn claim_slot(
        &mut self,
        client_id: u32,
        client_pid: u32,
        pid_start_ticks: u64,
        now_mono_ns: u64,
    ) -> Result<SlotTicket, IpcError> {
        let active_for_client = *self.client_active_counts.get(&client_id).unwrap_or(&0);
        if active_for_client >= self.max_slots_per_client {
            return Err(IpcError::Busy429(format!(
                "client {client_id} reached per-client cap {}",
                self.max_slots_per_client
            )));
        }

        let n = self.slots.len();
        for offset in 0..n {
            let idx = (self.next_alloc_cursor + offset) % n;
            if self.leases[idx].active || self.leases[idx].quarantined {
                continue;
            }
            let hdr = &self.slots[idx].header;
            let raw = hdr.state_and_epoch.load(Ordering::Acquire);
            let (epoch, state, _) = unpack_state_epoch(raw);
            if state != Some(SlotState::Free) {
                continue;
            }

            let next_epoch = next_u48_epoch(epoch);
            let claimed_word = pack_state_epoch(next_epoch, SlotState::Claimed, 0);
            if hdr
                .state_and_epoch
                .compare_exchange(raw, claimed_word, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                hdr.client_id.store(client_id, Ordering::Release);
                hdr.client_pid.store(client_pid, Ordering::Release);
                hdr.pid_start_ticks.store(pid_start_ticks, Ordering::Release);
                hdr.payload_len.store(0, Ordering::Release);
                hdr.payload_crc32c.store(0, Ordering::Release);
                hdr.cancel_epoch.store(0, Ordering::Release);

                let lease = &mut self.leases[idx];
                lease.active = true;
                lease.quarantined = false;
                lease.client_id = client_id;
                lease.client_pid = client_pid;
                lease.pid_start_ticks = pid_start_ticks;
                lease.epoch = next_epoch;
                lease.submit_deadline_mono_ns =
                    now_mono_ns.saturating_add(self.submit_deadline_ns);
                lease.quarantine_release_sweep = 0;

                *self.client_active_counts.entry(client_id).or_insert(0) += 1;
                self.next_alloc_cursor = (idx + 1) % n;

                return Ok(SlotTicket {
                    slot_idx: idx,
                    epoch: next_epoch,
                    client_id,
                });
            }
        }

        Err(IpcError::Busy429("all IPC ring slots busy or quarantined".into()))
    }

    /// Client writes payload bytes + CRC32C and CAS-transitions `Claimed -> Submitted`.
    pub fn submit_payload(&self, ticket: SlotTicket, payload: &[u8]) -> Result<(), IpcError> {
        if payload.len() > MAX_SLOT_PAYLOAD {
            return Err(IpcError::PayloadTooLarge(payload.len()));
        }
        let slot = self
            .slots
            .get(ticket.slot_idx)
            .ok_or(IpcError::InvalidSlot(ticket.slot_idx))?;

        let expected = pack_state_epoch(ticket.epoch, SlotState::Claimed, 0);
        let cur = slot.header.state_and_epoch.load(Ordering::Acquire);
        if cur != expected {
            return Err(IpcError::EpochMismatch(format!(
                "slot {} no longer Claimed at epoch {}",
                ticket.slot_idx, ticket.epoch
            )));
        }

        for (i, &b) in payload.iter().enumerate() {
            slot.payload[i].store(b, Ordering::Relaxed);
        }
        let csum = crc32c(payload);
        slot.header
            .payload_len
            .store(payload.len() as u32, Ordering::Release);
        slot.header.payload_crc32c.store(csum, Ordering::Release);

        let submitted = pack_state_epoch(ticket.epoch, SlotState::Submitted, 0);
        slot.header
            .state_and_epoch
            .compare_exchange(expected, submitted, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| {
                IpcError::EpochMismatch(format!(
                    "slot {} preempted during submit (reclaimed/quarantined)",
                    ticket.slot_idx
                ))
            })?;
        Ok(())
    }

    /// Daemon consumes a `Submitted` slot using anti-double-fetch single-read length clamping,
    /// private buffer copy, CRC32C verification, and unchanged `(epoch, state)` CAS.
    pub fn consume_submitted(&mut self, slot_idx: usize) -> Result<ConsumedMessage, IpcError> {
        if slot_idx >= self.slots.len() {
            return Err(IpcError::InvalidSlot(slot_idx));
        }

        let before = self.slots[slot_idx]
            .header
            .state_and_epoch
            .load(Ordering::Acquire);
        let (epoch, state, flags) = unpack_state_epoch(before);
        if state != Some(SlotState::Submitted) {
            return Err(IpcError::EpochMismatch(format!(
                "slot {slot_idx} is {state:?}, expected Submitted"
            )));
        }

        // Single atomic read of payload_len, clamped strictly <= MAX_SLOT_PAYLOAD!
        let len = (self.slots[slot_idx]
            .header
            .payload_len
            .load(Ordering::Acquire) as usize)
            .min(MAX_SLOT_PAYLOAD);
        let expected_crc = self.slots[slot_idx]
            .header
            .payload_crc32c
            .load(Ordering::Acquire);
        let client_id = self.slots[slot_idx]
            .header
            .client_id
            .load(Ordering::Acquire);
        let client_pid = self.slots[slot_idx]
            .header
            .client_pid
            .load(Ordering::Acquire);
        let pid_start_ticks = self.slots[slot_idx]
            .header
            .pid_start_ticks
            .load(Ordering::Acquire);

        // Copy into daemon-private heap buffer before verifying CRC32C (no double-fetch!).
        let mut private_buf = vec![0u8; len];
        for (i, dst) in private_buf.iter_mut().enumerate() {
            *dst = self.slots[slot_idx].payload[i].load(Ordering::Relaxed);
        }

        let actual_crc = crc32c(&private_buf);
        if actual_crc != expected_crc {
            self.quarantine_slot(slot_idx);
            return Err(IpcError::IntegrityFailure(format!(
                "slot {slot_idx} CRC32C mismatch (expected {expected_crc:08x}, got {actual_crc:08x}); quarantined"
            )));
        }

        // Confirm state_and_epoch remained unchanged throughout private copy via CAS.
        let processing = pack_state_epoch(epoch, SlotState::Processing, flags);
        if self.slots[slot_idx]
            .header
            .state_and_epoch
            .compare_exchange(before, processing, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.quarantine_slot(slot_idx);
            return Err(IpcError::IntegrityFailure(format!(
                "slot {slot_idx} mutated concurrently during consume; quarantined"
            )));
        }

        // Complete and recycle slot to Free with incremented epoch.
        let free_epoch = next_u48_epoch(epoch);
        let free_word = pack_state_epoch(free_epoch, SlotState::Free, 0);
        self.slots[slot_idx]
            .header
            .state_and_epoch
            .store(free_word, Ordering::Release);

        self.release_lease_count(slot_idx);
        self.leases[slot_idx].active = false;
        self.leases[slot_idx].quarantined = false;
        self.leases[slot_idx].epoch = free_epoch;

        Ok(ConsumedMessage {
            slot_idx,
            epoch,
            client_id,
            client_pid,
            pid_start_ticks,
            payload: private_buf,
        })
    }

    /// Reaps timed-out (`> 250 ms` non-spoofable deadline) and dead-client slots into a mandatory
    /// `Quarantined` grace epoch, and releases previously quarantined slots after their grace epoch.
    pub fn reap_expired_and_dead(
        &mut self,
        now_mono_ns: u64,
        is_client_alive: impl Fn(u32, u64) -> bool,
    ) -> ReapReport {
        self.sweep_epoch = self.sweep_epoch.saturating_add(1);
        let mut report = ReapReport::default();

        for idx in 0..self.slots.len() {
            if self.leases[idx].quarantined {
                if self.sweep_epoch >= self.leases[idx].quarantine_release_sweep {
                    let cur = self.slots[idx]
                        .header
                        .state_and_epoch
                        .load(Ordering::Acquire);
                    let (ep, _, _) = unpack_state_epoch(cur);
                    let next_ep = next_u48_epoch(ep);
                    self.slots[idx]
                        .header
                        .state_and_epoch
                        .store(pack_state_epoch(next_ep, SlotState::Free, 0), Ordering::Release);
                    self.leases[idx].quarantined = false;
                    self.leases[idx].active = false;
                    self.leases[idx].epoch = next_ep;
                    report.released_from_quarantine += 1;
                }
                continue;
            }

            if self.leases[idx].active {
                let expired = now_mono_ns > self.leases[idx].submit_deadline_mono_ns;
                let dead = !is_client_alive(
                    self.leases[idx].client_pid,
                    self.leases[idx].pid_start_ticks,
                );
                if expired || dead {
                    self.quarantine_slot(idx);
                    report.newly_quarantined += 1;
                }
            }
        }

        report
    }

    /// Corrupts a single byte in a submitted slot (for CRC32C integrity & quarantine tests).
    pub fn inject_payload_corruption_for_test(&self, slot_idx: usize, byte_idx: usize) {
        if let Some(slot) = self.slots.get(slot_idx) {
            if let Some(cell) = slot.payload.get(byte_idx) {
                let v = cell.load(Ordering::Relaxed);
                cell.store(v ^ 0xFF, Ordering::Release);
            }
        }
    }

    /// Atomically read `SLOT_OFF_CANCEL_EPOCH` (`cancel_epoch`) for `slot_idx`.
    pub fn read_slot_cancel_epoch(&self, slot_idx: usize) -> Result<u64, IpcError> {
        let slot = self
            .slots
            .get(slot_idx)
            .ok_or(IpcError::InvalidSlot(slot_idx))?;
        Ok(slot.header.cancel_epoch.load(Ordering::Acquire))
    }

    /// Atomically write `cancel_epoch` into `SLOT_OFF_CANCEL_EPOCH` for `slot_idx`.
    pub fn write_slot_cancel_epoch(
        &self,
        slot_idx: usize,
        cancel_epoch: u64,
    ) -> Result<(), IpcError> {
        let slot = self
            .slots
            .get(slot_idx)
            .ok_or(IpcError::InvalidSlot(slot_idx))?;
        slot.header.cancel_epoch.store(cancel_epoch, Ordering::Release);
        Ok(())
    }

    /// Atomically clear `SLOT_OFF_CANCEL_EPOCH` (`0`) on `slot_idx`.
    pub fn clear_slot_cancel_epoch(&self, slot_idx: usize) -> Result<(), IpcError> {
        self.write_slot_cancel_epoch(slot_idx, 0)
    }

    /// Check whether `slot_idx` has an active cancellation request matching `req_epoch` (`!= 0`).
    pub fn is_slot_cancelled(&self, slot_idx: usize, req_epoch: u64) -> Result<bool, IpcError> {
        if req_epoch == 0 {
            return Ok(false);
        }
        Ok(self.read_slot_cancel_epoch(slot_idx)? == req_epoch)
    }

    fn quarantine_slot(&mut self, slot_idx: usize) {
        let cur = self.slots[slot_idx]
            .header
            .state_and_epoch
            .load(Ordering::Acquire);
        let (ep, _, _) = unpack_state_epoch(cur);
        let q_epoch = next_u48_epoch(ep);
        self.slots[slot_idx].header.state_and_epoch.store(
            pack_state_epoch(q_epoch, SlotState::Quarantined, 0),
            Ordering::Release,
        );
        self.release_lease_count(slot_idx);
        let lease = &mut self.leases[slot_idx];
        lease.active = false;
        lease.quarantined = true;
        lease.epoch = q_epoch;
        // Mandatory 1-sweep grace epoch before transitioning Quarantined -> Free!
        lease.quarantine_release_sweep = self.sweep_epoch.saturating_add(1);
    }

    fn release_lease_count(&mut self, slot_idx: usize) {
        if self.leases[slot_idx].active {
            let cid = self.leases[slot_idx].client_id;
            if let Some(cnt) = self.client_active_counts.get_mut(&cid) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.client_active_counts.remove(&cid);
                }
            }
        }
    }
}

#[inline]
fn next_u48_epoch(cur: u64) -> u64 {
    let next = (cur.wrapping_add(1)) & 0x0000_FFFF_FFFF_FFFF;
    if next == 0 { 1 } else { next }
}

/// 8-byte magic header inside a `MAP_SHARED` [`SharedIpcRing`] file (`DHRING01`).
pub const SHARED_IPC_RING_MAGIC: [u8; 8] = *b"DHRING01";
/// Default slot count for cross-process [`SharedIpcRing`].
pub const DEFAULT_SHARED_RING_SLOTS: usize = 8;

const SHARED_RING_HEADER_BYTES: usize = 64;
const SHARED_SLOT_HEADER_BYTES: usize = 64;
const SHARED_SLOT_STRIDE_BYTES: usize = SHARED_SLOT_HEADER_BYTES + MAX_SLOT_PAYLOAD; // 4160 B (64B-aligned)

const HDR_OFF_VERSION: usize = 8;
const HDR_OFF_NUM_SLOTS: usize = 12;
const HDR_OFF_DAEMON_PID: usize = 16;
const HDR_OFF_SENSORY_KILLED: usize = 20;
const HDR_OFF_HEARTBEAT_MS: usize = 24;
const HDR_OFF_SHUTDOWN: usize = 32;

const SLOT_OFF_STATE_EPOCH: usize = 0;
const SLOT_OFF_PAYLOAD_LEN: usize = 8;
const SLOT_OFF_PAYLOAD_CRC: usize = 12;
const SLOT_OFF_CLIENT_PID: usize = 16;
const SLOT_OFF_CLIENT_ID: usize = 20;
const SLOT_OFF_PID_TICKS: usize = 24;
const SLOT_OFF_PAYLOAD: usize = 64;

/// Compute exact `64 B`-aligned backing file byte length for a [`SharedIpcRing`] with `num_slots`.
#[must_use]
pub const fn shared_ipc_ring_byte_len(num_slots: usize) -> usize {
    let n = if num_slots == 0 { 1 } else { num_slots };
    SHARED_RING_HEADER_BYTES + n * 2 * SHARED_SLOT_STRIDE_BYTES
}

/// Client control action returned from [`SharedIpcRing::client_stream_round_trip`] per chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamClientAction {
    /// Acknowledge chunk and continue receiving subsequent streaming deltas.
    Continue,
    /// Acknowledge final chunk and conclude streaming cleanly.
    Done,
    /// Signal instant cancellation (`flags = 1`) to the daemon and stop immediately.
    Cancel,
}

#[derive(Debug, Clone, Copy, Default)]
struct SharedRespLease {
    pending: bool,
    epoch: u64,
    deadline_mono_ns: u64,
}

/// Cross-process lock-free `MAP_SHARED` IPC ring built strictly over quarantined
/// `saebyeok_slab::SharedMemoryArena` (`0` `unsafe` in `saebyeokd`/`saebyeokctl`!).
pub struct SharedIpcRing {
    arena: SharedMemoryArena,
    num_slots: usize,
    leases: Vec<DaemonSlotLease>,
    resp_leases: Vec<SharedRespLease>,
    sweep_epoch: u64,
}

impl SharedIpcRing {
    /// Daemon-side creator/initializer: maps `path` (`MAP_SHARED` / `MapViewOfFile`, `0660`,
    /// `O_NOFOLLOW`), initializes canonical `DHRING01` header and `Free` epoch slots.
    pub fn create_daemon(path: &Path, num_slots: usize) -> Result<Self, IpcError> {
        validate_ring_bind_path_hygiene(path)?;
        let count = num_slots.max(1);
        let total_bytes = shared_ipc_ring_byte_len(count);
        let arena = SharedMemoryArena::create_or_open(path, total_bytes).map_err(|e| {
            IpcError::InsecurePath(format!("SharedIpcRing::create_daemon failed: {e}"))
        })?;
        arena.zeroize_atomic();
        arena
            .write_bytes_atomic(0, &SHARED_IPC_RING_MAGIC)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        arena
            .atomic_u32(HDR_OFF_VERSION)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(1, Ordering::Release);
        arena
            .atomic_u32(HDR_OFF_NUM_SLOTS)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(count as u32, Ordering::Release);
        arena
            .atomic_u32(HDR_OFF_DAEMON_PID)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(std::process::id(), Ordering::Release);
        arena
            .atomic_u32(HDR_OFF_SENSORY_KILLED)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(0, Ordering::Release);
        arena
            .atomic_u32(HDR_OFF_SHUTDOWN)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(0, Ordering::Release);

        let init_free = pack_state_epoch(1, SlotState::Free, 0);
        let mut leases = Vec::with_capacity(count);
        for idx in 0..count {
            let req_off = Self::req_slot_offset(idx);
            let resp_off = Self::resp_slot_offset(count, idx);
            arena
                .atomic_u64(req_off + SLOT_OFF_STATE_EPOCH)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                .store(init_free, Ordering::Release);
            arena
                .atomic_u64(resp_off + SLOT_OFF_STATE_EPOCH)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                .store(init_free, Ordering::Release);
            leases.push(DaemonSlotLease::empty(idx));
        }

        let _ = CACHELINE_ALIGN;
        Ok(Self {
            arena,
            num_slots: count,
            leases,
            resp_leases: vec![SharedRespLease::default(); count],
            sweep_epoch: 0,
        })
    }

    /// Client-side attacher: opens an existing `MAP_SHARED` `DHRING01` ring file and validates header.
    pub fn open_client(path: &Path, num_slots: usize) -> Result<Self, IpcError> {
        let count = num_slots.max(1);
        let expected_bytes = shared_ipc_ring_byte_len(count);
        let arena = SharedMemoryArena::open_existing(path, expected_bytes).map_err(|e| {
            IpcError::InsecurePath(format!("SharedIpcRing::open_client failed: {e}"))
        })?;
        let mut magic = [0u8; 8];
        arena
            .read_bytes_atomic(0, &mut magic)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        if magic != SHARED_IPC_RING_MAGIC {
            return Err(IpcError::IntegrityFailure(
                "invalid DHRING01 magic in shared IPC ring".to_owned(),
            ));
        }
        let ver = arena
            .atomic_u32(HDR_OFF_VERSION)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .load(Ordering::Acquire);
        let slots = arena
            .atomic_u32(HDR_OFF_NUM_SLOTS)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .load(Ordering::Acquire) as usize;
        if ver != 1 || slots != count {
            return Err(IpcError::IntegrityFailure(format!(
                "shared IPC ring header mismatch (ver={ver}, slots={slots}, expected={count})"
            )));
        }
        let leases = (0..count).map(DaemonSlotLease::empty).collect();
        Ok(Self {
            arena,
            num_slots: count,
            leases,
            resp_leases: vec![SharedRespLease::default(); count],
            sweep_epoch: 0,
        })
    }

    #[inline]
    const fn req_slot_offset(slot_idx: usize) -> usize {
        SHARED_RING_HEADER_BYTES + slot_idx * SHARED_SLOT_STRIDE_BYTES
    }

    #[inline]
    const fn resp_slot_offset(num_slots: usize, slot_idx: usize) -> usize {
        SHARED_RING_HEADER_BYTES + (num_slots + slot_idx) * SHARED_SLOT_STRIDE_BYTES
    }

    #[must_use]
    pub const fn slot_count(&self) -> usize {
        self.num_slots
    }

    #[must_use]
    pub const fn max_slots_per_client(&self) -> usize {
        let cap = self.num_slots / 4;
        if cap == 0 { 1 } else { cap }
    }

    fn count_active_slots_for_client(&self, client_id: u32) -> Result<usize, IpcError> {
        let mut count = 0usize;
        for idx in 0..self.num_slots {
            let req_base = Self::req_slot_offset(idx);
            let req_word = self
                .arena
                .atomic_u64(req_base + SLOT_OFF_STATE_EPOCH)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                .load(Ordering::Acquire);
            let (_, req_state, _) = unpack_state_epoch(req_word);
            let req_active = matches!(
                req_state,
                Some(SlotState::Claimed | SlotState::Submitted | SlotState::Processing)
            );
            if req_active {
                let cid = self
                    .arena
                    .atomic_u32(req_base + SLOT_OFF_CLIENT_ID)
                    .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                    .load(Ordering::Acquire);
                if cid == client_id {
                    count += 1;
                    continue;
                }
            }
            let resp_base = Self::resp_slot_offset(self.num_slots, idx);
            let resp_word = self
                .arena
                .atomic_u64(resp_base + SLOT_OFF_STATE_EPOCH)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                .load(Ordering::Acquire);
            let (_, resp_state, _) = unpack_state_epoch(resp_word);
            if resp_state == Some(SlotState::Completed) {
                let cid = self
                    .arena
                    .atomic_u32(resp_base + SLOT_OFF_CLIENT_ID)
                    .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                    .load(Ordering::Acquire);
                if cid == client_id {
                    count += 1;
                }
            }
        }
        Ok(count)
    }

    #[must_use]
    pub fn is_mmap_shared(&self) -> bool {
        self.arena.is_mmap_shared()
    }

    pub fn update_daemon_heartbeat(&self, uptime_ms: u64) {
        if let Ok(a) = self.arena.atomic_u64(HDR_OFF_HEARTBEAT_MS) {
            a.store(uptime_ms, Ordering::Release);
        }
    }

    #[must_use]
    pub fn daemon_pid(&self) -> u32 {
        self.arena
            .atomic_u32(HDR_OFF_DAEMON_PID)
            .map(|a| a.load(Ordering::Acquire))
            .unwrap_or(0)
    }

    pub fn set_sensory_killed(&self, killed: bool) {
        if let Ok(a) = self.arena.atomic_u32(HDR_OFF_SENSORY_KILLED) {
            a.store(u32::from(killed), Ordering::Release);
        }
    }

    #[must_use]
    pub fn is_sensory_killed(&self) -> bool {
        self.arena
            .atomic_u32(HDR_OFF_SENSORY_KILLED)
            .map(|a| a.load(Ordering::Acquire) != 0)
            .unwrap_or(false)
    }

    pub fn request_shutdown(&self) {
        if let Ok(a) = self.arena.atomic_u32(HDR_OFF_SHUTDOWN) {
            a.store(1, Ordering::Release);
        }
    }

    #[must_use]
    pub fn shutdown_requested(&self) -> bool {
        self.arena
            .atomic_u32(HDR_OFF_SHUTDOWN)
            .map(|a| a.load(Ordering::Acquire) != 0)
            .unwrap_or(false)
    }

    /// Atomically load the `u64` cancellation epoch at `SLOT_OFF_CANCEL_EPOCH` (`32`)
    /// from request slot `slot_idx`.
    pub fn read_slot_cancel_epoch(&self, slot_idx: usize) -> Result<u64, IpcError> {
        if slot_idx >= self.num_slots {
            return Err(IpcError::InvalidSlot(slot_idx));
        }
        let req_base = Self::req_slot_offset(slot_idx);
        let atom = self
            .arena
            .atomic_u64(req_base + SLOT_OFF_CANCEL_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        Ok(atom.load(Ordering::Acquire))
    }

    /// Atomically store `cancel_epoch` at `SLOT_OFF_CANCEL_EPOCH` (`32`) on request slot
    /// `slot_idx` to signal immediate prefill/decode abort for the matching `req_epoch`.
    pub fn write_slot_cancel_epoch(
        &self,
        slot_idx: usize,
        cancel_epoch: u64,
    ) -> Result<(), IpcError> {
        if slot_idx >= self.num_slots {
            return Err(IpcError::InvalidSlot(slot_idx));
        }
        let req_base = Self::req_slot_offset(slot_idx);
        let atom = self
            .arena
            .atomic_u64(req_base + SLOT_OFF_CANCEL_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        atom.store(cancel_epoch, Ordering::Release);
        Ok(())
    }

    /// Atomically reset `SLOT_OFF_CANCEL_EPOCH` (`32`) to `0` on request slot `slot_idx`.
    pub fn clear_slot_cancel_epoch(&self, slot_idx: usize) -> Result<(), IpcError> {
        self.write_slot_cancel_epoch(slot_idx, 0)
    }

    /// Check whether request slot `slot_idx` has been signalled to cancel `req_epoch` (`!= 0`).
    pub fn is_slot_cancelled(&self, slot_idx: usize, req_epoch: u64) -> Result<bool, IpcError> {
        if req_epoch == 0 {
            return Ok(false);
        }
        Ok(self.read_slot_cancel_epoch(slot_idx)? == req_epoch)
    }

    /// Signal immediate `SLOT_OFF_CANCEL_EPOCH` cancellation on every currently active
    /// (`Submitted` or `Processing`) request slot (used by `IpcControlOp::StreamCancel`).
    pub fn cancel_active_request_slots(&self) -> usize {
        let mut cancelled = 0usize;
        for idx in 0..self.num_slots {
            let req_base = Self::req_slot_offset(idx);
            let Ok(state_atom) = self.arena.atomic_u64(req_base + SLOT_OFF_STATE_EPOCH) else {
                continue;
            };
            let (ep, state, _) = unpack_state_epoch(state_atom.load(Ordering::Acquire));
            if matches!(state, Some(SlotState::Submitted | SlotState::Processing)) && ep != 0 {
                if self.write_slot_cancel_epoch(idx, ep).is_ok() {
                    cancelled += 1;
                }
            }
        }
        cancelled
    }

    /// Client-side lock-free round-trip: claims a `Free` request slot via CAS, writes CRC32C-guarded
    /// payload, waits for daemon response matching the exact epoch, verifies response CRC32C, and
    /// recycles the response slot.
    pub fn client_round_trip(
        &self,
        payload: &[u8],
        client_id: u32,
        timeout: Duration,
    ) -> Result<Vec<u8>, IpcError> {
        if payload.len() > MAX_SLOT_PAYLOAD {
            return Err(IpcError::PayloadTooLarge(payload.len()));
        }
        let pid = std::process::id();
        let pid_ticks = read_process_start_ticks(pid);
        let max_per_client = self.max_slots_per_client();
        let deadline = Instant::now() + timeout;

        // 1. Claim a Free request slot whose paired response slot is also Free,
        //    enforcing per-client quota `max(1, slots / 4)` and early-failing on shutdown.
        let (slot_idx, epoch) = 'claim_loop: loop {
            if self.shutdown_requested() {
                return Err(IpcError::Busy429(
                    "resident saebyeokd is shutting down".to_owned(),
                ));
            }
            if self.count_active_slots_for_client(client_id)? < max_per_client {
                for idx in 0..self.num_slots {
                    let req_base = Self::req_slot_offset(idx);
                    let resp_base = Self::resp_slot_offset(self.num_slots, idx);
                    let resp_word = self
                        .arena
                        .atomic_u64(resp_base + SLOT_OFF_STATE_EPOCH)
                        .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                        .load(Ordering::Acquire);
                    let (_, resp_state, _) = unpack_state_epoch(resp_word);
                    if resp_state != Some(SlotState::Free) {
                        continue;
                    }
                    let req_state_atom = self
                        .arena
                        .atomic_u64(req_base + SLOT_OFF_STATE_EPOCH)
                        .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
                    let raw = req_state_atom.load(Ordering::Acquire);
                    let (epoch, state, _) = unpack_state_epoch(raw);
                    if state != Some(SlotState::Free) {
                        continue;
                    }
                    let next_ep = next_u48_epoch(epoch);
                    let claimed_word = pack_state_epoch(next_ep, SlotState::Claimed, 0);
                    if req_state_atom
                        .compare_exchange(raw, claimed_word, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        self.arena
                            .atomic_u32(req_base + SLOT_OFF_CLIENT_ID)
                            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                            .store(client_id, Ordering::Release);
                        self.arena
                            .atomic_u64(req_base + SLOT_OFF_CANCEL_EPOCH)
                            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                            .store(0, Ordering::Release);
                        break 'claim_loop (idx, next_ep);
                    }
                }
            }
            if Instant::now() >= deadline {
                return Err(IpcError::Busy429(
                    "timed out waiting for free MAP_SHARED IPC ring slot (or per-client quota exceeded)".to_owned(),
                ));
            }
            std::thread::sleep(Duration::from_micros(50));
        };
        let req_base = Self::req_slot_offset(slot_idx);
        let resp_base = Self::resp_slot_offset(self.num_slots, slot_idx);

        // 2. Write payload + metadata + CRC32C and CAS Claimed -> Submitted.
        self.arena
            .write_bytes_atomic(req_base + SLOT_OFF_PAYLOAD, payload)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        let csum = crc32c(payload);
        self.arena
            .atomic_u32(req_base + SLOT_OFF_CLIENT_PID)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(pid, Ordering::Release);
        self.arena
            .atomic_u32(req_base + SLOT_OFF_CLIENT_ID)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(client_id, Ordering::Release);
        self.arena
            .atomic_u64(req_base + SLOT_OFF_PID_TICKS)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(pid_ticks, Ordering::Release);
        self.arena
            .atomic_u32(req_base + SLOT_OFF_PAYLOAD_LEN)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(payload.len() as u32, Ordering::Release);
        self.arena
            .atomic_u32(req_base + SLOT_OFF_PAYLOAD_CRC)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(csum, Ordering::Release);

        let expected = pack_state_epoch(epoch, SlotState::Claimed, 0);
        let submitted = pack_state_epoch(epoch, SlotState::Submitted, 0);
        self.arena
            .atomic_u64(req_base + SLOT_OFF_STATE_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .compare_exchange(expected, submitted, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| {
                IpcError::EpochMismatch(format!("shared slot {slot_idx} preempted during submit"))
            })?;

        // 3. Wait for paired response slot matching `Completed(epoch)` (early-fail on daemon shutdown).
        let resp_state_atom = self
            .arena
            .atomic_u64(resp_base + SLOT_OFF_STATE_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        let target_resp_word = pack_state_epoch(epoch, SlotState::Completed, 0);
        loop {
            let cur = resp_state_atom.load(Ordering::Acquire);
            if cur == target_resp_word {
                break;
            }
            if self.shutdown_requested() {
                return Err(IpcError::Busy429(
                    "resident saebyeokd shut down before completing IPC response".to_owned(),
                ));
            }
            if Instant::now() >= deadline {
                return Err(IpcError::Busy429(
                    "timed out waiting for resident saebyeokd IPC response".to_owned(),
                ));
            }
            std::thread::sleep(Duration::from_micros(50));
        }

        let resp_len = (self
            .arena
            .atomic_u32(resp_base + SLOT_OFF_PAYLOAD_LEN)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .load(Ordering::Acquire) as usize)
            .min(MAX_SLOT_PAYLOAD);
        let expected_crc = self
            .arena
            .atomic_u32(resp_base + SLOT_OFF_PAYLOAD_CRC)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .load(Ordering::Acquire);
        let mut resp_buf = vec![0u8; resp_len];
        self.arena
            .read_bytes_atomic(resp_base + SLOT_OFF_PAYLOAD, &mut resp_buf)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        let actual_crc = crc32c(&resp_buf);
        let free_word = pack_state_epoch(next_u48_epoch(epoch), SlotState::Free, 0);
        let _ = resp_state_atom.compare_exchange(
            target_resp_word,
            free_word,
            Ordering::AcqRel,
            Ordering::Acquire,
        );

        if actual_crc != expected_crc {
            return Err(IpcError::IntegrityFailure(format!(
                "shared IPC response CRC32C mismatch (expected 0x{expected_crc:08x}, actual 0x{actual_crc:08x})"
            )));
        }
        Ok(resp_buf)
    }

    /// Daemon-side non-blocking poll: consumes the next `Submitted` request slot using single-read
    /// length clamping, private copy, CRC32C verification, and unchanged `(epoch, state)` CAS.
    pub fn daemon_try_consume_next(&mut self) -> Result<Option<ConsumedMessage>, IpcError> {
        for idx in 0..self.num_slots {
            let req_base = Self::req_slot_offset(idx);
            let state_atom = self
                .arena
                .atomic_u64(req_base + SLOT_OFF_STATE_EPOCH)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
            let before = state_atom.load(Ordering::Acquire);
            let (epoch, state, flags) = unpack_state_epoch(before);
            if state != Some(SlotState::Submitted) {
                continue;
            }

            let len = (self
                .arena
                .atomic_u32(req_base + SLOT_OFF_PAYLOAD_LEN)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                .load(Ordering::Acquire) as usize)
                .min(MAX_SLOT_PAYLOAD);
            let expected_crc = self
                .arena
                .atomic_u32(req_base + SLOT_OFF_PAYLOAD_CRC)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                .load(Ordering::Acquire);
            let client_pid = self
                .arena
                .atomic_u32(req_base + SLOT_OFF_CLIENT_PID)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                .load(Ordering::Acquire);
            let client_id = self
                .arena
                .atomic_u32(req_base + SLOT_OFF_CLIENT_ID)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                .load(Ordering::Acquire);
            let pid_start_ticks = self
                .arena
                .atomic_u64(req_base + SLOT_OFF_PID_TICKS)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                .load(Ordering::Acquire);

            let mut private_buf = vec![0u8; len];
            self.arena
                .read_bytes_atomic(req_base + SLOT_OFF_PAYLOAD, &mut private_buf)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;

            let actual_crc = crc32c(&private_buf);
            if actual_crc != expected_crc {
                self.quarantine_shared_slot(idx);
                return Err(IpcError::IntegrityFailure(format!(
                    "shared slot {idx} CRC32C mismatch (expected 0x{expected_crc:08x}, got 0x{actual_crc:08x})"
                )));
            }

            let processing = pack_state_epoch(epoch, SlotState::Processing, flags);
            if state_atom
                .compare_exchange(before, processing, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                self.quarantine_shared_slot(idx);
                return Err(IpcError::IntegrityFailure(format!(
                    "shared slot {idx} mutated concurrently during consume"
                )));
            }

            return Ok(Some(ConsumedMessage {
                slot_idx: idx,
                epoch,
                client_id,
                client_pid,
                pid_start_ticks,
                payload: private_buf,
            }));
        }
        Ok(None)
    }

    /// Daemon-side response publisher: writes CRC32C-guarded response into paired response slot
    /// at `epoch`, marks response `Completed(epoch)`, and recycles request slot to `Free`.
    pub fn daemon_publish_response(
        &mut self,
        slot_idx: usize,
        epoch: u64,
        resp_payload: &[u8],
    ) -> Result<(), IpcError> {
        if slot_idx >= self.num_slots {
            return Err(IpcError::InvalidSlot(slot_idx));
        }
        if resp_payload.len() > MAX_SLOT_PAYLOAD {
            return Err(IpcError::PayloadTooLarge(resp_payload.len()));
        }
        let req_base = Self::req_slot_offset(slot_idx);
        let resp_base = Self::resp_slot_offset(self.num_slots, slot_idx);

        let client_id = self
            .arena
            .atomic_u32(req_base + SLOT_OFF_CLIENT_ID)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .load(Ordering::Acquire);
        self.arena
            .write_bytes_atomic(resp_base + SLOT_OFF_PAYLOAD, resp_payload)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        let csum = crc32c(resp_payload);
        self.arena
            .atomic_u32(resp_base + SLOT_OFF_CLIENT_ID)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(client_id, Ordering::Release);
        self.arena
            .atomic_u32(resp_base + SLOT_OFF_PAYLOAD_LEN)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(resp_payload.len() as u32, Ordering::Release);
        self.arena
            .atomic_u32(resp_base + SLOT_OFF_PAYLOAD_CRC)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(csum, Ordering::Release);
        self.arena
            .atomic_u64(resp_base + SLOT_OFF_STATE_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(
                pack_state_epoch(epoch, SlotState::Completed, 0),
                Ordering::Release,
            );
        self.resp_leases[slot_idx] = SharedRespLease {
            pending: true,
            epoch,
            deadline_mono_ns: 0,
        };

        // Recycle request slot to Free with bumped epoch and cleared cancel_epoch.
        let free_ep = next_u48_epoch(epoch);
        self.arena
            .atomic_u64(req_base + SLOT_OFF_CANCEL_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(0, Ordering::Release);
        self.arena
            .atomic_u64(req_base + SLOT_OFF_STATE_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(pack_state_epoch(free_ep, SlotState::Free, 0), Ordering::Release);
        self.leases[slot_idx].active = false;
        self.leases[slot_idx].quarantined = false;
        self.leases[slot_idx].epoch = free_ep;
        Ok(())
    }

    /// Daemon-side intermediate streaming chunk publisher (`DHST`): writes `chunk_payload` into
    /// paired `resp[slot_idx]` at `*stream_epoch`, marks `Completed(*stream_epoch)`, and waits for
    /// client acknowledgement (`Free(next_ep, flags)`). Returns `Ok(true)` to continue streaming or
    /// `Ok(false)` if the client requested instant cancellation (`flags & 1 != 0`), timed out, or
    /// shutdown was requested.
    pub fn daemon_publish_stream_chunk(
        &self,
        slot_idx: usize,
        stream_epoch: &mut u64,
        chunk_payload: &[u8],
        ack_timeout: Duration,
    ) -> Result<bool, IpcError> {
        if slot_idx >= self.num_slots {
            return Err(IpcError::InvalidSlot(slot_idx));
        }
        if chunk_payload.len() > MAX_SLOT_PAYLOAD {
            return Err(IpcError::PayloadTooLarge(chunk_payload.len()));
        }
        let req_base = Self::req_slot_offset(slot_idx);
        let resp_base = Self::resp_slot_offset(self.num_slots, slot_idx);
        let client_id = self
            .arena
            .atomic_u32(req_base + SLOT_OFF_CLIENT_ID)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .load(Ordering::Acquire);
        self.arena
            .write_bytes_atomic(resp_base + SLOT_OFF_PAYLOAD, chunk_payload)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        let csum = crc32c(chunk_payload);
        self.arena
            .atomic_u32(resp_base + SLOT_OFF_CLIENT_ID)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(client_id, Ordering::Release);
        self.arena
            .atomic_u32(resp_base + SLOT_OFF_PAYLOAD_LEN)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(chunk_payload.len() as u32, Ordering::Release);
        self.arena
            .atomic_u32(resp_base + SLOT_OFF_PAYLOAD_CRC)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(csum, Ordering::Release);

        let client_pid = self
            .arena
            .atomic_u32(req_base + SLOT_OFF_CLIENT_PID)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .load(Ordering::Acquire);
        let pid_ticks = self
            .arena
            .atomic_u64(req_base + SLOT_OFF_PID_TICKS)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .load(Ordering::Acquire);
        let req_state_atom = self
            .arena
            .atomic_u64(req_base + SLOT_OFF_STATE_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        let (req_ep, _, _) = unpack_state_epoch(req_state_atom.load(Ordering::Acquire));
        let cancel_atom = self
            .arena
            .atomic_u64(req_base + SLOT_OFF_CANCEL_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;

        let cur_ep = *stream_epoch;
        let resp_atom = self
            .arena
            .atomic_u64(resp_base + SLOT_OFF_STATE_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        resp_atom.store(
            pack_state_epoch(cur_ep, SlotState::Completed, 0),
            Ordering::Release,
        );

        let deadline = Instant::now() + ack_timeout;
        let mut last_pid_check = Instant::now();
        loop {
            let word = resp_atom.load(Ordering::Acquire);
            let (ep, state, flags) = unpack_state_epoch(word);
            if state == Some(SlotState::Free) && ep != cur_ep {
                *stream_epoch = ep;
                return Ok((flags & 1) == 0);
            }
            let cancel_ep = cancel_atom.load(Ordering::Acquire);
            let slot_cancelled = cancel_ep != 0 && (req_ep == 0 || cancel_ep == req_ep);
            let client_dead = if client_pid != 0
                && last_pid_check.elapsed() >= Duration::from_millis(10)
            {
                last_pid_check = Instant::now();
                !is_ipc_client_pid_alive(client_pid, pid_ticks)
            } else {
                false
            };
            if slot_cancelled
                || client_dead
                || self.shutdown_requested()
                || Instant::now() >= deadline
            {
                // Reclaim response slot immediately (< 15 ms on client crash / < 1 ms on cancel_epoch).
                let next_ep = next_u48_epoch(cur_ep);
                resp_atom.store(
                    pack_state_epoch(next_ep, SlotState::Free, 0),
                    Ordering::Release,
                );
                *stream_epoch = next_ep;
                return Ok(false);
            }
            std::thread::sleep(Duration::from_micros(50));
        }
    }

    /// Daemon-side final streaming chunk publisher: publishes the terminal `DHST` (`is_final=true`)
    /// packet at `stream_epoch` and recycles `req[slot_idx]` from `req_epoch` to `Free`.
    pub fn daemon_publish_final_stream_chunk(
        &mut self,
        slot_idx: usize,
        req_epoch: u64,
        stream_epoch: u64,
        final_payload: &[u8],
    ) -> Result<(), IpcError> {
        if slot_idx >= self.num_slots {
            return Err(IpcError::InvalidSlot(slot_idx));
        }
        if final_payload.len() > MAX_SLOT_PAYLOAD {
            return Err(IpcError::PayloadTooLarge(final_payload.len()));
        }
        let req_base = Self::req_slot_offset(slot_idx);
        let resp_base = Self::resp_slot_offset(self.num_slots, slot_idx);
        let client_id = self
            .arena
            .atomic_u32(req_base + SLOT_OFF_CLIENT_ID)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .load(Ordering::Acquire);
        self.arena
            .write_bytes_atomic(resp_base + SLOT_OFF_PAYLOAD, final_payload)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        let csum = crc32c(final_payload);
        self.arena
            .atomic_u32(resp_base + SLOT_OFF_CLIENT_ID)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(client_id, Ordering::Release);
        self.arena
            .atomic_u32(resp_base + SLOT_OFF_PAYLOAD_LEN)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(final_payload.len() as u32, Ordering::Release);
        self.arena
            .atomic_u32(resp_base + SLOT_OFF_PAYLOAD_CRC)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(csum, Ordering::Release);
        self.arena
            .atomic_u64(resp_base + SLOT_OFF_STATE_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(
                pack_state_epoch(stream_epoch, SlotState::Completed, 0),
                Ordering::Release,
            );
        self.resp_leases[slot_idx] = SharedRespLease {
            pending: true,
            epoch: stream_epoch,
            deadline_mono_ns: 0,
        };
        self.daemon_recycle_req_slot(slot_idx, req_epoch)
    }

    /// Recycle `req[slot_idx]` to `Free` with bumped epoch (used after cancelled/finished streams).
    pub fn daemon_recycle_req_slot(&mut self, slot_idx: usize, req_epoch: u64) -> Result<(), IpcError> {
        if slot_idx >= self.num_slots {
            return Err(IpcError::InvalidSlot(slot_idx));
        }
        let req_base = Self::req_slot_offset(slot_idx);
        let free_ep = next_u48_epoch(req_epoch);
        self.arena
            .atomic_u64(req_base + SLOT_OFF_CANCEL_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(0, Ordering::Release);
        self.arena
            .atomic_u64(req_base + SLOT_OFF_STATE_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(pack_state_epoch(free_ep, SlotState::Free, 0), Ordering::Release);
        self.leases[slot_idx].active = false;
        self.leases[slot_idx].quarantined = false;
        self.leases[slot_idx].epoch = free_ep;
        Ok(())
    }

    /// Client-side streaming round-trip: submits `payload` into a claimed request slot and invokes
    /// `on_packet(&packet_bytes)` for each verified response packet in lockstep until `on_packet`
    /// returns `Ok(false)` (terminal packet or client cancel). When `cancel_on_false` is signaled
    /// via `on_packet` returning `Ok(None)` vs `Ok(Some(keep_going))`, `flags = 1` notifies the
    /// daemon to abort generation immediately.
    ///
    /// `on_packet` returns:
    /// - `Ok(StreamStep::Continue)` -> acknowledge chunk and wait for next chunk
    /// - `Ok(StreamStep::Done)` -> acknowledge final chunk and finish cleanly
    /// - `Ok(StreamStep::Cancel)` -> acknowledge with `cancel` flag (`flags = 1`) and stop immediately
    pub fn client_stream_round_trip<F>(
        &self,
        payload: &[u8],
        client_id: u32,
        timeout: Duration,
        on_packet: F,
    ) -> Result<(), IpcError>
    where
        F: FnMut(&[u8]) -> Result<StreamClientAction, IpcError>,
    {
        self.client_stream_round_trip_cancellable(payload, client_id, timeout, None, on_packet)
    }

    /// Cancellable client-side streaming round-trip (`SLOT_OFF_CANCEL_EPOCH`, `< 50 ms` abort):
    /// monitors `cancel_flag` (`Option<&AtomicBool>`) while claiming and while awaiting stream
    /// chunks (including multi-second prefills before chunk 0). The instant `cancel_flag` becomes
    /// `true` (or if the caller unwinds/drops early), writes `req_epoch` into `SLOT_OFF_CANCEL_EPOCH`
    /// on the claimed slot and returns cleanly without waiting for generation to finish.
    pub fn client_stream_round_trip_cancellable<F>(
        &self,
        payload: &[u8],
        client_id: u32,
        timeout: Duration,
        cancel_flag: Option<&AtomicBool>,
        mut on_packet: F,
    ) -> Result<(), IpcError>
    where
        F: FnMut(&[u8]) -> Result<StreamClientAction, IpcError>,
    {
        if payload.len() > MAX_SLOT_PAYLOAD {
            return Err(IpcError::PayloadTooLarge(payload.len()));
        }
        if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
            return Ok(());
        }
        let pid = std::process::id();
        let pid_ticks = read_process_start_ticks(pid);
        let max_per_client = self.max_slots_per_client();
        let deadline = Instant::now() + timeout;

        let (slot_idx, epoch) = 'claim_loop: loop {
            if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                return Ok(());
            }
            if self.shutdown_requested() {
                return Err(IpcError::Busy429(
                    "resident saebyeokd is shutting down".to_owned(),
                ));
            }
            if self.count_active_slots_for_client(client_id)? < max_per_client {
                for idx in 0..self.num_slots {
                    let req_base = Self::req_slot_offset(idx);
                    let resp_base = Self::resp_slot_offset(self.num_slots, idx);
                    let resp_word = self
                        .arena
                        .atomic_u64(resp_base + SLOT_OFF_STATE_EPOCH)
                        .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                        .load(Ordering::Acquire);
                    let (_, resp_state, _) = unpack_state_epoch(resp_word);
                    if resp_state != Some(SlotState::Free) {
                        continue;
                    }
                    let req_state_atom = self
                        .arena
                        .atomic_u64(req_base + SLOT_OFF_STATE_EPOCH)
                        .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
                    let raw = req_state_atom.load(Ordering::Acquire);
                    let (ep, state, _) = unpack_state_epoch(raw);
                    if state != Some(SlotState::Free) {
                        continue;
                    }
                    let next_ep = next_u48_epoch(ep);
                    let claimed_word = pack_state_epoch(next_ep, SlotState::Claimed, 0);
                    if req_state_atom
                        .compare_exchange(raw, claimed_word, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        self.arena
                            .atomic_u32(req_base + SLOT_OFF_CLIENT_ID)
                            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                            .store(client_id, Ordering::Release);
                        self.arena
                            .atomic_u64(req_base + SLOT_OFF_CANCEL_EPOCH)
                            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                            .store(0, Ordering::Release);
                        break 'claim_loop (idx, next_ep);
                    }
                }
            }
            if Instant::now() >= deadline {
                return Err(IpcError::Busy429(
                    "timed out waiting for free MAP_SHARED IPC ring slot (stream)".to_owned(),
                ));
            }
            std::thread::sleep(Duration::from_micros(50));
        };

        let req_base = Self::req_slot_offset(slot_idx);
        let resp_base = Self::resp_slot_offset(self.num_slots, slot_idx);

        self.arena
            .write_bytes_atomic(req_base + SLOT_OFF_PAYLOAD, payload)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        let csum = crc32c(payload);
        self.arena
            .atomic_u32(req_base + SLOT_OFF_CLIENT_PID)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(pid, Ordering::Release);
        self.arena
            .atomic_u32(req_base + SLOT_OFF_CLIENT_ID)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(client_id, Ordering::Release);
        self.arena
            .atomic_u64(req_base + SLOT_OFF_PID_TICKS)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(pid_ticks, Ordering::Release);
        self.arena
            .atomic_u32(req_base + SLOT_OFF_PAYLOAD_LEN)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(payload.len() as u32, Ordering::Release);
        self.arena
            .atomic_u32(req_base + SLOT_OFF_PAYLOAD_CRC)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .store(csum, Ordering::Release);

        let expected = pack_state_epoch(epoch, SlotState::Claimed, 0);
        let submitted = pack_state_epoch(epoch, SlotState::Submitted, 0);
        self.arena
            .atomic_u64(req_base + SLOT_OFF_STATE_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
            .compare_exchange(expected, submitted, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| {
                IpcError::EpochMismatch(format!("shared slot {slot_idx} preempted during stream submit"))
            })?;

        let resp_state_atom = self
            .arena
            .atomic_u64(resp_base + SLOT_OFF_STATE_EPOCH)
            .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
        let mut cur_ep = epoch;

        struct StreamCancelOnDrop<'a> {
            ring: &'a SharedIpcRing,
            slot_idx: usize,
            req_epoch: u64,
            armed: bool,
        }
        impl Drop for StreamCancelOnDrop<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let _ = self
                        .ring
                        .write_slot_cancel_epoch(self.slot_idx, self.req_epoch);
                }
            }
        }
        let mut cancel_guard = StreamCancelOnDrop {
            ring: self,
            slot_idx,
            req_epoch: epoch,
            armed: true,
        };

        loop {
            let target_resp_word = pack_state_epoch(cur_ep, SlotState::Completed, 0);
            loop {
                if cancel_flag.is_some_and(|f| f.load(Ordering::Acquire)) {
                    let _ = self.write_slot_cancel_epoch(slot_idx, epoch);
                    // If a chunk raced into `Completed(cur_ep)` at the same microsecond, free it cleanly.
                    let next_ep = next_u48_epoch(cur_ep);
                    let _ = resp_state_atom.compare_exchange(
                        target_resp_word,
                        pack_state_epoch(next_ep, SlotState::Free, 1),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    cancel_guard.armed = false;
                    return Ok(());
                }
                let cur = resp_state_atom.load(Ordering::Acquire);
                if cur == target_resp_word {
                    break;
                }
                if self.shutdown_requested() {
                    return Err(IpcError::Busy429(
                        "resident saebyeokd shut down during streaming IPC".to_owned(),
                    ));
                }
                if Instant::now() >= deadline {
                    return Err(IpcError::Busy429(
                        "timed out waiting for resident saebyeokd stream chunk".to_owned(),
                    ));
                }
                std::thread::sleep(Duration::from_micros(50));
            }

            let resp_len = (self
                .arena
                .atomic_u32(resp_base + SLOT_OFF_PAYLOAD_LEN)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                .load(Ordering::Acquire) as usize)
                .min(MAX_SLOT_PAYLOAD);
            let expected_crc = self
                .arena
                .atomic_u32(resp_base + SLOT_OFF_PAYLOAD_CRC)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?
                .load(Ordering::Acquire);
            let mut resp_buf = vec![0u8; resp_len];
            self.arena
                .read_bytes_atomic(resp_base + SLOT_OFF_PAYLOAD, &mut resp_buf)
                .map_err(|e| IpcError::IntegrityFailure(e.to_string()))?;
            let actual_crc = crc32c(&resp_buf);
            let next_ep = next_u48_epoch(cur_ep);
            if actual_crc != expected_crc {
                let _ = resp_state_atom.compare_exchange(
                    target_resp_word,
                    pack_state_epoch(next_ep, SlotState::Free, 1),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                return Err(IpcError::IntegrityFailure(format!(
                    "shared IPC stream chunk CRC32C mismatch (expected 0x{expected_crc:08x}, actual 0x{actual_crc:08x})"
                )));
            }

            let step = on_packet(&resp_buf)?;
            let is_cancel = matches!(step, StreamClientAction::Cancel)
                || cancel_flag.is_some_and(|f| f.load(Ordering::Acquire));
            if is_cancel {
                let _ = self.write_slot_cancel_epoch(slot_idx, epoch);
            }
            let cancel_bit = u8::from(is_cancel);
            let _ = resp_state_atom.compare_exchange(
                target_resp_word,
                pack_state_epoch(next_ep, SlotState::Free, cancel_bit),
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            cur_ep = next_ep;
            if is_cancel || !matches!(step, StreamClientAction::Continue) {
                cancel_guard.armed = false;
                return Ok(());
            }
        }
    }

    /// Reap stuck `Claimed` request slots past `SUBMIT_DEADLINE_NS`, release quarantined slots
    /// after grace sweep, and reclaim orphaned `Completed` response slots past `RESPONSE_TTL_NS`
    /// so crashed/timed-out clients cannot permanently deadlock the ring in `Busy429`.
    pub fn reap_stuck_slots(&mut self, now_mono_ns: u64) -> ReapReport {
        self.sweep_epoch = self.sweep_epoch.saturating_add(1);
        let mut rep = ReapReport::default();
        for idx in 0..self.num_slots {
            // 1. Reclaim orphaned `Completed` response slots past `RESPONSE_TTL_NS` via CAS.
            let resp_base = Self::resp_slot_offset(self.num_slots, idx);
            if let Ok(resp_atom) = self.arena.atomic_u64(resp_base + SLOT_OFF_STATE_EPOCH) {
                let rcur = resp_atom.load(Ordering::Acquire);
                let (rep_ep, rstate, _) = unpack_state_epoch(rcur);
                if rstate == Some(SlotState::Completed) {
                    let rl = &mut self.resp_leases[idx];
                    if !rl.pending || rl.epoch != rep_ep || rl.deadline_mono_ns == 0 {
                        rl.pending = true;
                        rl.epoch = rep_ep;
                        rl.deadline_mono_ns = now_mono_ns.saturating_add(RESPONSE_TTL_NS);
                    } else if now_mono_ns > rl.deadline_mono_ns {
                        let next_ep = next_u48_epoch(rep_ep);
                        let free_word = pack_state_epoch(next_ep, SlotState::Free, 0);
                        if resp_atom
                            .compare_exchange(rcur, free_word, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                        {
                            rl.pending = false;
                            rl.deadline_mono_ns = 0;
                            rep.released_from_quarantine += 1;
                        }
                    }
                } else {
                    self.resp_leases[idx].pending = false;
                    self.resp_leases[idx].deadline_mono_ns = 0;
                }
            }

            // 2. Reap stuck `Claimed` request slots and release quarantined request slots.
            let req_base = Self::req_slot_offset(idx);
            let Ok(atom) = self.arena.atomic_u64(req_base + SLOT_OFF_STATE_EPOCH) else {
                continue;
            };
            let cur = atom.load(Ordering::Acquire);
            let (ep, state, _) = unpack_state_epoch(cur);
            if self.leases[idx].quarantined {
                if self.sweep_epoch >= self.leases[idx].quarantine_release_sweep {
                    let next_ep = next_u48_epoch(ep);
                    atom.store(pack_state_epoch(next_ep, SlotState::Free, 0), Ordering::Release);
                    self.leases[idx].quarantined = false;
                    self.leases[idx].active = false;
                    self.leases[idx].epoch = next_ep;
                    rep.released_from_quarantine += 1;
                }
                continue;
            }
            if state == Some(SlotState::Claimed) {
                if !self.leases[idx].active || self.leases[idx].epoch != ep {
                    self.leases[idx].active = true;
                    self.leases[idx].epoch = ep;
                    self.leases[idx].submit_deadline_mono_ns =
                        now_mono_ns.saturating_add(SUBMIT_DEADLINE_NS);
                } else if now_mono_ns > self.leases[idx].submit_deadline_mono_ns {
                    self.quarantine_shared_slot(idx);
                    rep.newly_quarantined += 1;
                }
            } else if matches!(state, Some(SlotState::Processing | SlotState::Submitted)) {
                let cpid = self
                    .arena
                    .atomic_u32(req_base + SLOT_OFF_CLIENT_PID)
                    .map(|a| a.load(Ordering::Acquire))
                    .unwrap_or(0);
                let cticks = self
                    .arena
                    .atomic_u64(req_base + SLOT_OFF_PID_TICKS)
                    .map(|a| a.load(Ordering::Acquire))
                    .unwrap_or(0);
                let cancel_ep = self
                    .arena
                    .atomic_u64(req_base + SLOT_OFF_CANCEL_EPOCH)
                    .map(|a| a.load(Ordering::Acquire))
                    .unwrap_or(0);
                let client_dead = cpid != 0 && !is_ipc_client_pid_alive(cpid, cticks);
                let cancelled = cancel_ep != 0 && cancel_ep == ep;
                if client_dead || (state == Some(SlotState::Processing) && cancelled) {
                    self.quarantine_shared_slot(idx);
                    rep.newly_quarantined += 1;
                } else if state == Some(SlotState::Processing) {
                    if !self.leases[idx].active || self.leases[idx].epoch != ep {
                        self.leases[idx].active = true;
                        self.leases[idx].epoch = ep;
                        self.leases[idx].submit_deadline_mono_ns =
                            now_mono_ns.saturating_add(RESPONSE_TTL_NS);
                    } else if now_mono_ns > self.leases[idx].submit_deadline_mono_ns {
                        self.quarantine_shared_slot(idx);
                        rep.newly_quarantined += 1;
                    }
                }
            } else {
                self.leases[idx].active = false;
            }
        }
        rep
    }

    fn quarantine_shared_slot(&mut self, slot_idx: usize) {
        let req_base = Self::req_slot_offset(slot_idx);
        if let Ok(ca) = self.arena.atomic_u64(req_base + SLOT_OFF_CANCEL_EPOCH) {
            ca.store(0, Ordering::Release);
        }
        if let Ok(atom) = self.arena.atomic_u64(req_base + SLOT_OFF_STATE_EPOCH) {
            let (ep, _, _) = unpack_state_epoch(atom.load(Ordering::Acquire));
            let mut q_ep = next_u48_epoch(ep);
            if q_ep == 0 {
                q_ep = 1;
            }
            atom.store(
                pack_state_epoch(q_ep, SlotState::Quarantined, 0),
                Ordering::Release,
            );
            self.leases[slot_idx].active = false;
            self.leases[slot_idx].quarantined = true;
            self.leases[slot_idx].epoch = q_ep;
            self.leases[slot_idx].quarantine_release_sweep = self.sweep_epoch.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_header_is_64_byte_cacheline_aligned() {
        assert_eq!(std::mem::size_of::<IpcSlotHeader>(), 64);
        assert_eq!(std::mem::align_of::<IpcSlotHeader>(), 64);
        assert_eq!(
            std::mem::offset_of!(IpcSlotHeader, cancel_epoch),
            SLOT_OFF_CANCEL_EPOCH
        );
    }

    #[test]
    fn rejects_dev_shm_and_enforces_per_client_cap_and_dead_reclamation() {
        assert!(validate_production_ring_path(Path::new("/dev/shm/saebyeok-ipc")).is_err());
        assert!(validate_production_ring_path(Path::new("/tmp/saebyeok-ipc.ring")).is_err());
        assert!(validate_production_ring_path(Path::new("tmp/saebyeok-ipc.ring")).is_err());
        assert!(validate_production_ring_path(Path::new("/run/saebyeok/../tmp/ipc.ring")).is_err());
        assert!(validate_production_ring_path(Path::new("/opt/unapproved/ipc.ring")).is_err());
        assert!(validate_production_ring_path(Path::new(DEFAULT_IPC_RING_PATH)).is_ok());
        assert!(
            validate_production_ring_path(Path::new("/run/user/1000/saebyeok/ipc.ring")).is_ok()
        );
        assert!(validate_production_ring_path(Path::new(&format!(
            "{LEGACY_IPC_RING_DIR_PREFIX}ipc.ring"
        )))
        .is_ok());

        let mut ring = IpcRing::new(8);
        assert_eq!(ring.max_slots_per_client(), 2);

        // Client 1 claims its 2-slot cap; 3rd claim returns Busy429.
        let t0 = ring.claim_slot(1, 1001, 55, 1_000).unwrap();
        let _t1 = ring.claim_slot(1, 1001, 55, 1_000).unwrap();
        assert!(matches!(
            ring.claim_slot(1, 1001, 55, 1_000),
            Err(IpcError::Busy429(_))
        ));

        // Fill remaining 6 slots across clients 2, 3, 4 so the entire ring is full!
        for cid in 2..=4u32 {
            ring.claim_slot(cid, 1000 + cid, 77, 1_000).unwrap();
            ring.claim_slot(cid, 1000 + cid, 77, 1_000).unwrap();
        }
        // Client 5 gets Busy429 while ring is full.
        assert!(matches!(
            ring.claim_slot(5, 2005, 88, 1_000),
            Err(IpcError::Busy429(_))
        ));

        // Clients 1..4 all crash! First reap moves them to Quarantined (grace epoch).
        let r1 = ring.reap_expired_and_dead(1_000 + 10_000, |pid, _| pid >= 2000);
        assert_eq!(r1.newly_quarantined, 8);
        assert_eq!(ring.quarantined_slot_count(), 8);
        // Late submit by dead client 1 MUST fail due to epoch bump!
        assert!(matches!(
            ring.submit_payload(t0, b"stale"),
            Err(IpcError::EpochMismatch(_))
        ));

        // Second reap releases grace-epoch Quarantined slots -> Free; client 5 succeeds with 0 deadlock!
        let r2 = ring.reap_expired_and_dead(1_000 + 20_000, |pid, _| pid >= 2000);
        assert_eq!(r2.released_from_quarantine, 8);
        let t5 = ring.claim_slot(5, 2005, 88, 30_000).unwrap();
        ring.submit_payload(t5, b"recovered_ok").unwrap();
        let msg = ring.consume_submitted(t5.slot_idx).unwrap();
        assert_eq!(msg.payload, b"recovered_ok");
    }

    #[test]
    fn corrupt_payload_crc32c_quarantines_slot() {
        let mut ring = IpcRing::new(4);
        let t = ring.claim_slot(1, 42, 9, 100).unwrap();
        ring.submit_payload(t, b"valid-message").unwrap();
        ring.inject_payload_corruption_for_test(t.slot_idx, 0);
        assert!(matches!(
            ring.consume_submitted(t.slot_idx),
            Err(IpcError::IntegrityFailure(_))
        ));
        assert_eq!(ring.quarantined_slot_count(), 1);
    }

    #[test]
    fn shared_ipc_reclaims_orphaned_completed_slots_enforces_quota_and_fails_fast_on_shutdown() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("shared_ipc_major1_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");
        let ring_path = dir.join("ipc.ring");

        let mut daemon = SharedIpcRing::create_daemon(&ring_path, 4).expect("create shared ring");
        assert_eq!(daemon.max_slots_per_client(), 1);
        let client = SharedIpcRing::open_client(&ring_path, 4).expect("open client");

        // Publish orphaned Completed response on slot 0 for client 77 (simulating crashed client).
        daemon
            .arena
            .atomic_u32(SharedIpcRing::req_slot_offset(0) + SLOT_OFF_CLIENT_ID)
            .unwrap()
            .store(77, Ordering::Release);
        daemon
            .daemon_publish_response(0, 2, b"orphaned-resp")
            .expect("publish orphan");

        // Per-client quota = max(1, 4/4) = 1: client 77 already holds slot 0 -> Busy429!
        assert!(matches!(
            client.client_round_trip(b"blocked", 77, Duration::from_millis(5)),
            Err(IpcError::Busy429(_))
        ));

        // First reap arms TTL; reap after RESPONSE_TTL_NS reclaims orphaned Completed slot 0!
        let r1 = daemon.reap_stuck_slots(1_000);
        assert_eq!(r1.released_from_quarantine, 0);
        let r2 = daemon.reap_stuck_slots(1_000 + RESPONSE_TTL_NS + 1);
        assert_eq!(r2.released_from_quarantine, 1);

        // Shutdown early-fails client immediately without waiting for timeout.
        daemon.request_shutdown();
        let t0 = Instant::now();
        assert!(matches!(
            client.client_round_trip(b"after-stop", 88, Duration::from_secs(5)),
            Err(IpcError::Busy429(_))
        ));
        assert!(t0.elapsed() < Duration::from_millis(500));

        drop(client);
        drop(daemon);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn slot_cancel_epoch_atomic_helpers_work_on_in_memory_and_shared_rings() {
        // 1. In-memory IpcRing cancel_epoch read/write/clear
        let mut mem_ring = IpcRing::new(4);
        let ticket = mem_ring.claim_slot(7, 1234, 99, 500).expect("claim");
        assert_eq!(mem_ring.read_slot_cancel_epoch(ticket.slot_idx), Ok(0));
        assert_eq!(mem_ring.is_slot_cancelled(ticket.slot_idx, ticket.epoch), Ok(false));
        mem_ring
            .write_slot_cancel_epoch(ticket.slot_idx, ticket.epoch)
            .expect("write cancel epoch");
        assert_eq!(
            mem_ring.read_slot_cancel_epoch(ticket.slot_idx),
            Ok(ticket.epoch)
        );
        assert_eq!(
            mem_ring.is_slot_cancelled(ticket.slot_idx, ticket.epoch),
            Ok(true)
        );
        assert_eq!(
            mem_ring.is_slot_cancelled(ticket.slot_idx, ticket.epoch + 1),
            Ok(false)
        );
        mem_ring
            .clear_slot_cancel_epoch(ticket.slot_idx)
            .expect("clear cancel epoch");
        assert_eq!(mem_ring.read_slot_cancel_epoch(ticket.slot_idx), Ok(0));
        assert_eq!(
            mem_ring.read_slot_cancel_epoch(99),
            Err(IpcError::InvalidSlot(99))
        );

        // 2. Cross-handle SharedIpcRing SLOT_OFF_CANCEL_EPOCH atomic visibility & recycle clear
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .join("target")
            .join("test_tmp")
            .join(format!("shared_ipc_cancel_epoch_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");
        let ring_path = dir.join("ipc.ring");

        let mut daemon = SharedIpcRing::create_daemon(&ring_path, 4).expect("create daemon ring");
        let client = SharedIpcRing::open_client(&ring_path, 4).expect("open client ring");

        assert_eq!(daemon.read_slot_cancel_epoch(0), Ok(0));
        client
            .write_slot_cancel_epoch(0, 42)
            .expect("client signals cancel epoch 42");
        assert_eq!(daemon.read_slot_cancel_epoch(0), Ok(42));
        assert_eq!(daemon.is_slot_cancelled(0, 42), Ok(true));
        assert_eq!(daemon.is_slot_cancelled(0, 43), Ok(false));
        assert_eq!(daemon.is_slot_cancelled(0, 0), Ok(false));

        // Recycling slot 0 resets SLOT_OFF_CANCEL_EPOCH back to 0
        daemon.daemon_recycle_req_slot(0, 42).expect("recycle slot 0");
        assert_eq!(client.read_slot_cancel_epoch(0), Ok(0));
        assert_eq!(daemon.is_slot_cancelled(0, 42), Ok(false));

        assert_eq!(
            client.write_slot_cancel_epoch(4, 1),
            Err(IpcError::InvalidSlot(4))
        );

        drop(client);
        drop(daemon);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
