// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Three-tier fail-closed Linux Hippocampus arena discovery (`RawNvmePartition` ->
//! `NocowFileArena` -> `VolatileRamOnly`), verified `FS_NOCOW_FL` + `O_DIRECT` Tier-2 backing,
//! zero buffered Btrfs `pwrite` fallback, and shared `<= 16.0 GB/day` [`DailyTbwBudgetGuard`].
//!
//! Pure safe Rust (`0` raw FFI blocks in this module; Linux `ioctl`/`fstatfs`/`O_DIRECT` probes
//! are strictly quarantined inside `aligned_arena.rs`).

use core::fmt;
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use saebyeok_contract::{
    crc32c, HippocampusTier, HIPPOCAMPUS_ARENA_ALIGN_BYTES, LINUX_BTRFS_SUPER_MAGIC,
};
use saebyeok_core::{json_escape_str, parse_json, JsonValue};

use crate::aligned_arena::{
    probe_and_prepare_nocow_arena_os, AlignedArena, DirectArenaWriter, DirectBatchWriteTelemetry,
    DirectIoError, DirectWriteReq, NocowArenaOsProbeReport, HUGEPAGE_ALIGN,
};

/// Default GPT partition label scanned for Tier-1 raw NVMe Hippocampus discovery.
pub const DEFAULT_HIPPOCAMPUS_PARTLABEL: &str = "saebyeok-hippocampus";
/// Default filename for Tier-2 `$XDG_STATE_HOME/saebyeok/hippocampus/hippocampus.arena`.
pub const DEFAULT_NOCOW_ARENA_FILENAME: &str = "hippocampus.arena";
/// Filename of the optional atomic CRC32C-verified persistent daily TBW ledger sidecar.
pub const TBW_LEDGER_FILENAME: &str = "tbw_ledger.json";
/// Default Tier-2 `NocowFileArena` preallocated capacity (`256 MiB`, `2 MiB`-aligned).
pub const DEFAULT_NOCOW_ARENA_CAPACITY_BYTES: u64 = 256 * 1024 * 1024;
/// Hard daily NVMe TBW write cap (`16.0 GB/day` decimal = `16,000,000,000` bytes).
pub const MAX_DAILY_NVME_WRITE_BYTES: u64 = 16_000_000_000;
/// Default bounded in-RAM episode ring slots for Tier-3 `VolatileRamOnly` fail-closed mode.
pub const DEFAULT_VOLATILE_RAM_SLOTS: usize = 32;
/// Seconds in one UTC calendar day used by [`DailyTbwBudgetGuard`] day-boundary rollover.
const SECONDS_PER_DAY: u64 = 86_400;

/// Fail-closed errors returned by [`TieredHippocampusArena`] and [`DailyTbwBudgetGuard`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NocowArenaError {
    UnalignedCapacity {
        capacity_bytes: u64,
        align: u64,
    },
    UnalignedExtent {
        offset: u64,
        byte_len: usize,
        align: u64,
    },
    ExtentExceedsCapacity {
        offset: u64,
        byte_len: usize,
        capacity_bytes: u64,
    },
    TbwBudgetExceeded {
        requested_bytes: u64,
        written_today: u64,
        daily_limit_bytes: u64,
    },
    DirectIo(DirectIoError),
    LedgerIo(String),
    LockPoisoned,
}

impl fmt::Display for NocowArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnalignedCapacity {
                capacity_bytes,
                align,
            } => write!(
                f,
                "hippocampus arena capacity {capacity_bytes} must be non-zero and {align}-byte aligned"
            ),
            Self::UnalignedExtent {
                offset,
                byte_len,
                align,
            } => write!(
                f,
                "hippocampus write extent (offset={offset}, len={byte_len}) must be non-zero and {align}-byte aligned"
            ),
            Self::ExtentExceedsCapacity {
                offset,
                byte_len,
                capacity_bytes,
            } => write!(
                f,
                "hippocampus write extent [{offset}..+{byte_len}) exceeds arena capacity {capacity_bytes}"
            ),
            Self::TbwBudgetExceeded {
                requested_bytes,
                written_today,
                daily_limit_bytes,
            } => write!(
                f,
                "daily NVMe TBW budget exceeded: requested={requested_bytes} B, written_today={written_today} B, limit={daily_limit_bytes} B"
            ),
            Self::DirectIo(e) => write!(f, "hippocampus direct I/O error: {e}"),
            Self::LedgerIo(msg) => write!(f, "hippocampus TBW ledger error: {msg}"),
            Self::LockPoisoned => write!(f, "hippocampus TBW budget lock poisoned"),
        }
    }
}

impl std::error::Error for NocowArenaError {}

impl From<DirectIoError> for NocowArenaError {
    fn from(value: DirectIoError) -> Self {
        Self::DirectIo(value)
    }
}

/// Shared `<= 16.0 GB/day` NVMe TBW budget guard enforced across all persistent Hippocampus
/// and Sleep-bank writes, optionally backed by an atomic CRC32C-verified `tbw_ledger.json` sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DailyTbwBudgetGuard {
    ledger_path: Option<PathBuf>,
    daily_limit_bytes: u64,
    current_day_index: u64,
    bytes_written_today: u64,
    total_lifetime_bytes: u64,
    rejected_writes: u64,
}

impl Default for DailyTbwBudgetGuard {
    fn default() -> Self {
        Self::new(MAX_DAILY_NVME_WRITE_BYTES, current_unix_seconds())
    }
}

impl DailyTbwBudgetGuard {
    /// Create an in-memory budget guard capped at `daily_limit_bytes` (clamped to `MAX_DAILY_NVME_WRITE_BYTES`).
    #[must_use]
    pub const fn new(daily_limit_bytes: u64, now_unix_secs: u64) -> Self {
        let clamped_limit =
            if daily_limit_bytes == 0 || daily_limit_bytes > MAX_DAILY_NVME_WRITE_BYTES {
                MAX_DAILY_NVME_WRITE_BYTES
            } else {
                daily_limit_bytes
            };
        Self {
            ledger_path: None,
            daily_limit_bytes: clamped_limit,
            current_day_index: now_unix_secs / SECONDS_PER_DAY,
            bytes_written_today: 0,
            total_lifetime_bytes: 0,
            rejected_writes: 0,
        }
    }

    /// Open a persistent CRC32C-verified `tbw_ledger.json` sidecar so daemon restarts within the
    /// same UTC calendar day retain today's accumulated NVMe TBW count.
    ///
    /// Fail-closed on corruption: if `ledger_path` exists on disk but fails JSON parsing or CRC32C
    /// verification, saturates `bytes_written_today = daily_limit_bytes` for the remainder of the
    /// current UTC day.
    pub fn open_persistent(
        ledger_path: PathBuf,
        daily_limit_bytes: u64,
        now_unix_secs: u64,
    ) -> Result<Self, NocowArenaError> {
        let mut guard = Self::new(daily_limit_bytes, now_unix_secs);
        guard.ledger_path = Some(ledger_path.clone());
        let now_day = guard.current_day_index;
        if ledger_path.exists() {
            match Self::read_and_verify_ledger(&ledger_path) {
                Ok((saved_day, saved_today, saved_lifetime, saved_rejected)) => {
                    guard.total_lifetime_bytes = saved_lifetime;
                    if saved_day == now_day {
                        guard.bytes_written_today = saved_today;
                        guard.rejected_writes = saved_rejected;
                    } else if saved_day > now_day {
                        guard.current_day_index = saved_day;
                        guard.bytes_written_today = saved_today;
                        guard.rejected_writes = saved_rejected;
                    }
                }
                Err(_) => {
                    guard.bytes_written_today = guard.daily_limit_bytes;
                    guard.rejected_writes = 1;
                }
            }
        } else {
            guard.persist_if_configured()?;
        }
        Ok(guard)
    }

    fn compute_ledger_crc(
        day: u64,
        written_today: u64,
        limit: u64,
        lifetime: u64,
        rejected: u64,
    ) -> u32 {
        let payload =
            format!("saebyeok-tbw-v1:{day}:{written_today}:{limit}:{lifetime}:{rejected}");
        crc32c(payload.as_bytes())
    }

    fn read_and_verify_ledger(path: &Path) -> Result<(u64, u64, u64, u64), String> {
        let raw = fs::read_to_string(path).map_err(|e| format!("read ledger: {e}"))?;
        let root = parse_json(&raw).map_err(|e| format!("parse ledger: {e}"))?;
        let day = root
            .get("current_day_index")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| "missing current_day_index".to_owned())?;
        let today = root
            .get("bytes_written_today")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| "missing bytes_written_today".to_owned())?;
        let limit = root
            .get("daily_limit_bytes")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| "missing daily_limit_bytes".to_owned())?;
        let lifetime = root
            .get("total_lifetime_bytes")
            .and_then(JsonValue::as_u64)
            .unwrap_or(today);
        let rejected = root
            .get("rejected_writes")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let crc_hex = root
            .get("crc32c_hex")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "missing crc32c_hex".to_owned())?;
        let expected_crc = Self::compute_ledger_crc(day, today, limit, lifetime, rejected);
        let actual_crc =
            u32::from_str_radix(crc_hex, 16).map_err(|_| "invalid crc32c_hex".to_owned())?;
        if actual_crc != expected_crc {
            return Err("ledger CRC32C mismatch".to_owned());
        }
        Ok((day, today, lifetime, rejected))
    }

    fn persist_if_configured(&self) -> Result<(), NocowArenaError> {
        let Some(ref path) = self.ledger_path else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let crc = Self::compute_ledger_crc(
            self.current_day_index,
            self.bytes_written_today,
            self.daily_limit_bytes,
            self.total_lifetime_bytes,
            self.rejected_writes,
        );
        let crc_hex = format!("{crc:08x}");
        let json = format!(
            "{{\n  \"current_day_index\": {},\n  \"bytes_written_today\": {},\n  \"daily_limit_bytes\": {},\n  \"total_lifetime_bytes\": {},\n  \"rejected_writes\": {},\n  \"crc32c_hex\": {}\n}}\n",
            self.current_day_index,
            self.bytes_written_today,
            self.daily_limit_bytes,
            self.total_lifetime_bytes,
            self.rejected_writes,
            json_escape_str(&crc_hex),
        );
        let tmp_path = path.with_extension("json.tmp");
        fs::write(&tmp_path, json.as_bytes())
            .map_err(|e| NocowArenaError::LedgerIo(format!("write tmp ledger: {e}")))?;
        fs::rename(&tmp_path, path)
            .map_err(|e| NocowArenaError::LedgerIo(format!("rename ledger: {e}")))?;
        Ok(())
    }

    /// Roll over the daily counter if `now_unix_secs` has advanced to a newer UTC calendar day.
    pub fn rollover_if_needed(&mut self, now_unix_secs: u64) {
        let day = now_unix_secs / SECONDS_PER_DAY;
        if day > self.current_day_index {
            self.current_day_index = day;
            self.bytes_written_today = 0;
        }
    }

    #[must_use]
    pub const fn daily_limit_bytes(&self) -> u64 {
        self.daily_limit_bytes
    }

    #[must_use]
    pub const fn bytes_written_today(&self) -> u64 {
        self.bytes_written_today
    }

    #[must_use]
    pub const fn remaining_bytes_today(&self) -> u64 {
        self.daily_limit_bytes
            .saturating_sub(self.bytes_written_today)
    }

    #[must_use]
    pub const fn total_lifetime_bytes(&self) -> u64 {
        self.total_lifetime_bytes
    }

    #[must_use]
    pub const fn rejected_writes(&self) -> u64 {
        self.rejected_writes
    }

    #[must_use]
    pub fn can_consume(&self, requested_bytes: u64, now_unix_secs: u64) -> bool {
        let day = now_unix_secs / SECONDS_PER_DAY;
        let written = if day > self.current_day_index {
            0
        } else {
            self.bytes_written_today
        };
        written
            .checked_add(requested_bytes)
            .is_some_and(|next| next <= self.daily_limit_bytes)
    }

    /// Atomically reserve `requested_bytes` from today's TBW quota (persisting `tbw_ledger.json`
    /// first if configured) or fail closed with [`NocowArenaError::TbwBudgetExceeded`].
    pub fn try_consume(
        &mut self,
        requested_bytes: u64,
        now_unix_secs: u64,
    ) -> Result<u64, NocowArenaError> {
        self.rollover_if_needed(now_unix_secs);
        let next = self
            .bytes_written_today
            .checked_add(requested_bytes)
            .ok_or(NocowArenaError::TbwBudgetExceeded {
                requested_bytes,
                written_today: self.bytes_written_today,
                daily_limit_bytes: self.daily_limit_bytes,
            })?;
        if next > self.daily_limit_bytes {
            self.rejected_writes = self.rejected_writes.saturating_add(1);
            let _ = self.persist_if_configured();
            return Err(NocowArenaError::TbwBudgetExceeded {
                requested_bytes,
                written_today: self.bytes_written_today,
                daily_limit_bytes: self.daily_limit_bytes,
            });
        }
        self.bytes_written_today = next;
        self.total_lifetime_bytes = self.total_lifetime_bytes.saturating_add(requested_bytes);
        self.persist_if_configured()?;
        Ok(self.remaining_bytes_today())
    }
}

/// Thread-safe shared wrapper around [`DailyTbwBudgetGuard`] for sharing the `<= 16.0 GB/day`
/// TBW budget across Hippocampus and Sleep persistence paths.
#[derive(Debug, Clone)]
pub struct SharedDailyTbwBudgetGuard {
    inner: Arc<Mutex<DailyTbwBudgetGuard>>,
}

impl Default for SharedDailyTbwBudgetGuard {
    fn default() -> Self {
        Self::new(DailyTbwBudgetGuard::default())
    }
}

impl SharedDailyTbwBudgetGuard {
    #[must_use]
    pub fn new(guard: DailyTbwBudgetGuard) -> Self {
        Self {
            inner: Arc::new(Mutex::new(guard)),
        }
    }

    pub fn try_consume(
        &self,
        requested_bytes: u64,
        now_unix_secs: u64,
    ) -> Result<u64, NocowArenaError> {
        let mut g = self
            .inner
            .lock()
            .map_err(|_| NocowArenaError::LockPoisoned)?;
        g.try_consume(requested_bytes, now_unix_secs)
    }

    pub fn snapshot(&self) -> Result<DailyTbwBudgetGuard, NocowArenaError> {
        let g = self
            .inner
            .lock()
            .map_err(|_| NocowArenaError::LockPoisoned)?;
        Ok(g.clone())
    }
}

#[inline]
fn current_unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Configuration for three-tier Linux Hippocampus discovery (`RawNvmePartition` ->
/// `NocowFileArena` -> `VolatileRamOnly`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HippocampusDiscoveryConfig {
    /// GPT `PARTLABEL` to search for Tier-1 dedicated raw NVMe partition.
    pub partlabel: String,
    /// Optional explicit Tier-2 directory override (defaults to `$XDG_STATE_HOME/saebyeok/hippocampus`).
    pub nocow_dir_override: Option<PathBuf>,
    /// Preallocated Tier-2 arena capacity in bytes (must be a non-zero multiple of `2 MiB`).
    pub nocow_capacity_bytes: u64,
    /// Maximum in-RAM episode slots retained in Tier-3 `VolatileRamOnly` mode.
    pub volatile_ram_max_slots: usize,
    /// Queue depth passed to `DirectArenaWriter` for Tier-1/Tier-2 persistent writes.
    pub io_queue_depth: u32,
}

impl Default for HippocampusDiscoveryConfig {
    fn default() -> Self {
        Self {
            partlabel: DEFAULT_HIPPOCAMPUS_PARTLABEL.to_owned(),
            nocow_dir_override: None,
            nocow_capacity_bytes: DEFAULT_NOCOW_ARENA_CAPACITY_BYTES,
            volatile_ram_max_slots: DEFAULT_VOLATILE_RAM_SLOTS,
            io_queue_depth: 8,
        }
    }
}

impl HippocampusDiscoveryConfig {
    /// Resolve the Tier-2 `$XDG_STATE_HOME/saebyeok/hippocampus` directory path without hardcoding
    /// any user home or block device path.
    #[must_use]
    pub fn resolve_nocow_dir(&self) -> Option<PathBuf> {
        if let Some(ref custom) = self.nocow_dir_override {
            return Some(custom.clone());
        }
        resolve_xdg_hippocampus_dir()
    }
}

/// Resolve Linux `$XDG_STATE_HOME/saebyeok/hippocampus`, falling back to
/// `$HOME/.local/state/saebyeok/hippocampus`.
#[must_use]
pub fn resolve_xdg_hippocampus_dir() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("saebyeok").join("hippocampus"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return Some(
                PathBuf::from(trimmed)
                    .join(".local")
                    .join("state")
                    .join("saebyeok")
                    .join("hippocampus"),
            );
        }
    }
    None
}

/// Discovered Tier-1 raw NVMe partition metadata returned by [`HippocampusProbeBackend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredRawPartition {
    pub partlabel: String,
    pub partuuid: String,
    pub dev_path: PathBuf,
    pub capacity_bytes: u64,
    pub is_mounted_or_swap: bool,
    pub o_direct_writable: bool,
}

/// Safe OS discovery/probe interface allowing deterministic unit tests without hardcoding block
/// device paths or mutating system filesystems.
pub trait HippocampusProbeBackend {
    /// Probe Tier-1 GPT `PARTLABEL=<partlabel>` raw partition (never hardcodes any `/dev/nvme*` path).
    fn probe_partlabel(&self, partlabel: &str) -> Option<DiscoveredRawPartition>;

    /// Probe and prepare Tier-2 `NocowFileArena` at `arena_path` inside `dir`.
    fn probe_nocow_file(
        &self,
        dir: &Path,
        arena_path: &Path,
        capacity_bytes: u64,
    ) -> Result<NocowArenaOsProbeReport, DirectIoError>;

    /// Open a strict `O_DIRECT | O_DSYNC` writer for a verified Tier-1 or Tier-2 target.
    /// Returns `None` if direct I/O open fails (triggering fail-closed fallback to `VolatileRamOnly`).
    fn open_direct_writer(&self, path: &Path, queue_depth: u32) -> Option<DirectArenaWriter>;
}

/// Production Linux OS probe backend backed by `/dev/disk/by-partlabel`, `/proc/mounts`,
/// `/proc/swaps`, and quarantined `aligned_arena::probe_and_prepare_nocow_arena_os`.
#[derive(Debug, Default, Clone, Copy)]
pub struct OsHippocampusProbeBackend;

impl OsHippocampusProbeBackend {
    #[cfg(target_os = "linux")]
    fn is_device_mounted_or_swap(canonical_dev: &Path) -> bool {
        let dev_str = canonical_dev.to_string_lossy();
        for proc_path in ["/proc/mounts", "/proc/swaps"] {
            if let Ok(text) = std::fs::read_to_string(proc_path) {
                for line in text.lines() {
                    if let Some(first) = line.split_whitespace().next() {
                        if first == dev_str.as_ref() {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    #[cfg(target_os = "linux")]
    fn lookup_partuuid_for_dev(canonical_dev: &Path) -> String {
        let dir = Path::new("/dev/disk/by-partuuid");
        let Ok(entries) = std::fs::read_dir(dir) else {
            return String::new();
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if let Ok(resolved) = std::fs::canonicalize(&p) {
                if resolved == canonical_dev {
                    return entry.file_name().to_string_lossy().into_owned();
                }
            }
        }
        String::new()
    }

    #[cfg(target_os = "linux")]
    fn block_device_capacity_bytes(canonical_dev: &Path) -> u64 {
        let Some(name) = canonical_dev.file_name().and_then(|n| n.to_str()) else {
            return 0;
        };
        let sys_size_path = PathBuf::from("/sys/class/block").join(name).join("size");
        if let Ok(text) = std::fs::read_to_string(&sys_size_path) {
            if let Ok(sectors_512) = text.trim().parse::<u64>() {
                return sectors_512.saturating_mul(512);
            }
        }
        std::fs::metadata(canonical_dev)
            .map(|m| m.len())
            .unwrap_or(0)
    }
}

impl HippocampusProbeBackend for OsHippocampusProbeBackend {
    fn probe_partlabel(&self, partlabel: &str) -> Option<DiscoveredRawPartition> {
        #[cfg(target_os = "linux")]
        {
            if partlabel.is_empty()
                || partlabel.contains('/')
                || partlabel.contains('\0')
                || partlabel == "."
                || partlabel == ".."
            {
                return None;
            }
            let by_label = Path::new("/dev/disk/by-partlabel").join(partlabel);
            let canonical = std::fs::canonicalize(&by_label).ok()?;
            let is_mounted_or_swap = Self::is_device_mounted_or_swap(&canonical);
            let capacity_bytes = Self::block_device_capacity_bytes(&canonical)
                & !(HIPPOCAMPUS_ARENA_ALIGN_BYTES - 1);
            let partuuid = Self::lookup_partuuid_for_dev(&canonical);
            let o_direct_writable = !is_mounted_or_swap
                && capacity_bytes >= HIPPOCAMPUS_ARENA_ALIGN_BYTES
                && DirectArenaWriter::open_existing(&canonical, 4, true, true, HUGEPAGE_ALIGN)
                    .is_ok();
            Some(DiscoveredRawPartition {
                partlabel: partlabel.to_owned(),
                partuuid,
                dev_path: canonical,
                capacity_bytes,
                is_mounted_or_swap,
                o_direct_writable,
            })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = partlabel;
            None
        }
    }

    fn probe_nocow_file(
        &self,
        dir: &Path,
        arena_path: &Path,
        capacity_bytes: u64,
    ) -> Result<NocowArenaOsProbeReport, DirectIoError> {
        probe_and_prepare_nocow_arena_os(dir, arena_path, capacity_bytes)
    }

    fn open_direct_writer(&self, path: &Path, queue_depth: u32) -> Option<DirectArenaWriter> {
        DirectArenaWriter::open_existing(path, queue_depth, true, true, HUGEPAGE_ALIGN).ok()
    }
}

/// Decision report returned alongside [`TieredHippocampusArena`] during fail-closed discovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HippocampusDiscoveryReport {
    pub selected_tier: HippocampusTier,
    pub tier1_checked: bool,
    pub tier2_checked: bool,
    pub tier2_nocow_verified: bool,
    pub tier2_o_direct_verified: bool,
    pub fallback_reason: Option<String>,
}

/// Outcome of writing one `2 MiB`-aligned extent to [`TieredHippocampusArena`].
#[derive(Debug, Clone, PartialEq)]
pub enum HippocampusWriteOutcome {
    /// Persisted via strict `O_DIRECT | O_DSYNC` (`0` buffered Btrfs `pwrite`).
    PersistedDirect {
        tier: HippocampusTier,
        telemetry: DirectBatchWriteTelemetry,
        remaining_tbw_bytes_today: u64,
    },
    /// Stored strictly in bounded volatile RAM (`0` NVMe / Btrfs disk bytes written).
    StoredVolatileRam {
        slot_index: usize,
        stored_bytes: usize,
        buffered_disk_writes: u64,
    },
}

/// Bounded in-RAM episode ring used strictly by Tier-3 [`HippocampusTier::VolatileRamOnly`].
#[derive(Debug)]
struct VolatileEpisodeRing {
    max_slots: usize,
    entries: VecDeque<(u64, Vec<u8>)>,
    total_writes: u64,
}

impl VolatileEpisodeRing {
    fn new(max_slots: usize) -> Self {
        let cap = max_slots.max(1);
        Self {
            max_slots: cap,
            entries: VecDeque::with_capacity(cap),
            total_writes: 0,
        }
    }

    fn push_extent(&mut self, offset: u64, data: &[u8]) -> usize {
        if self.entries.len() >= self.max_slots {
            self.entries.pop_front();
        }
        self.entries.push_back((offset, data.to_vec()));
        self.total_writes = self.total_writes.saturating_add(1);
        self.entries.len() - 1
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn get(&self, idx: usize) -> Option<(u64, &[u8])> {
        self.entries.get(idx).map(|(off, v)| (*off, v.as_slice()))
    }
}

enum ArenaBacking {
    Direct {
        writer: DirectArenaWriter,
        capacity_bytes: u64,
    },
    VolatileRam(VolatileEpisodeRing),
}

/// Three-tier fail-closed Linux Hippocampus persistence arena with shared `<= 16.0 GB/day` TBW guard.
///
/// Guarantees:
/// 1. Tier 1 (`RawNvmePartition`) requires verified `PARTLABEL`, unmounted/not-swap, `2 MiB` capacity,
///    and real `O_DIRECT | O_DSYNC`.
/// 2. Tier 2 (`NocowFileArena`) requires `FS_NOCOW_FL == true` readback on Btrfs AND `O_DIRECT == true`.
/// 3. Tier 3 (`VolatileRamOnly`) is entered automatically whenever Tier 1 is absent and Tier 2 fails
///    either `FS_NOCOW_FL` or `O_DIRECT` verification — **NEVER** issuing buffered Btrfs `pwrite`.
pub struct TieredHippocampusArena {
    tier: HippocampusTier,
    tbw_guard: SharedDailyTbwBudgetGuard,
    backing: ArenaBacking,
    direct_disk_writes: u64,
    buffered_disk_writes: u64,
}

impl fmt::Debug for TieredHippocampusArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TieredHippocampusArena")
            .field("tier", &self.tier)
            .field("direct_disk_writes", &self.direct_disk_writes)
            .field("buffered_disk_writes", &self.buffered_disk_writes)
            .finish()
    }
}

impl TieredHippocampusArena {
    /// Discover and open the highest verified Hippocampus tier on Linux.
    pub fn discover_and_open(
        config: &HippocampusDiscoveryConfig,
        tbw_guard: SharedDailyTbwBudgetGuard,
    ) -> Result<(Self, HippocampusDiscoveryReport), NocowArenaError> {
        Self::discover_and_open_with_backend(config, tbw_guard, &OsHippocampusProbeBackend)
    }

    /// Discover and open the highest verified Hippocampus tier using an explicit
    /// [`HippocampusProbeBackend`] (enabling deterministic fail-closed testing).
    pub fn discover_and_open_with_backend<B: HippocampusProbeBackend>(
        config: &HippocampusDiscoveryConfig,
        tbw_guard: SharedDailyTbwBudgetGuard,
        backend: &B,
    ) -> Result<(Self, HippocampusDiscoveryReport), NocowArenaError> {
        if config.nocow_capacity_bytes == 0
            || config.nocow_capacity_bytes % HIPPOCAMPUS_ARENA_ALIGN_BYTES != 0
        {
            return Err(NocowArenaError::UnalignedCapacity {
                capacity_bytes: config.nocow_capacity_bytes,
                align: HIPPOCAMPUS_ARENA_ALIGN_BYTES,
            });
        }

        // --- Tier 1: Dedicated raw NVMe partition via GPT PARTLABEL ---
        let tier1_checked = true;
        if let Some(part) = backend.probe_partlabel(&config.partlabel) {
            if !part.is_mounted_or_swap
                && part.o_direct_writable
                && part.capacity_bytes >= HIPPOCAMPUS_ARENA_ALIGN_BYTES
            {
                if let Some(writer) =
                    backend.open_direct_writer(&part.dev_path, config.io_queue_depth)
                {
                    let cap = part.capacity_bytes & !(HIPPOCAMPUS_ARENA_ALIGN_BYTES - 1);
                    let tier = HippocampusTier::RawNvmePartition {
                        partlabel: part.partlabel,
                        partuuid: part.partuuid,
                        dev_path: part.dev_path.to_string_lossy().into_owned(),
                        capacity_bytes: cap,
                    };
                    let report = HippocampusDiscoveryReport {
                        selected_tier: tier.clone(),
                        tier1_checked,
                        tier2_checked: false,
                        tier2_nocow_verified: false,
                        tier2_o_direct_verified: false,
                        fallback_reason: None,
                    };
                    return Ok((
                        Self {
                            tier,
                            tbw_guard,
                            backing: ArenaBacking::Direct {
                                writer,
                                capacity_bytes: cap,
                            },
                            direct_disk_writes: 0,
                            buffered_disk_writes: 0,
                        },
                        report,
                    ));
                }
            }
        }

        // --- Tier 2: Verified FS_NOCOW_FL + O_DIRECT preallocated arena file ---
        let mut tier2_checked = false;
        let mut tier2_nocow_verified = false;
        let mut tier2_o_direct_verified = false;
        let fallback_reason: Option<String>;

        if let Some(dir) = config.resolve_nocow_dir() {
            tier2_checked = true;
            let arena_path = dir.join(DEFAULT_NOCOW_ARENA_FILENAME);
            match backend.probe_nocow_file(&dir, &arena_path, config.nocow_capacity_bytes) {
                Ok(probe) => {
                    tier2_nocow_verified = probe.nocow_verified;
                    tier2_o_direct_verified = probe.o_direct_verified;

                    let aligned_cap = probe.capacity_bytes & !(HIPPOCAMPUS_ARENA_ALIGN_BYTES - 1);
                    if probe_report_permits_persistent_nocow(&probe)
                        && aligned_cap >= HIPPOCAMPUS_ARENA_ALIGN_BYTES
                    {
                        if let Some(writer) =
                            backend.open_direct_writer(&arena_path, config.io_queue_depth)
                        {
                            let tier = HippocampusTier::NocowFileArena {
                                arena_path: arena_path.to_string_lossy().into_owned(),
                                fs_type: probe.fs_type,
                                nocow_verified: true,
                                capacity_bytes: aligned_cap,
                            };
                            let report = HippocampusDiscoveryReport {
                                selected_tier: tier.clone(),
                                tier1_checked,
                                tier2_checked,
                                tier2_nocow_verified: true,
                                tier2_o_direct_verified: true,
                                fallback_reason: None,
                            };
                            return Ok((
                                Self {
                                    tier,
                                    tbw_guard,
                                    backing: ArenaBacking::Direct {
                                        writer,
                                        capacity_bytes: aligned_cap,
                                    },
                                    direct_disk_writes: 0,
                                    buffered_disk_writes: 0,
                                },
                                report,
                            ));
                        }
                        fallback_reason = Some(
                            "O_DIRECT|O_DSYNC DirectArenaWriter open failed; failing closed to VolatileRamOnly"
                                .to_owned(),
                        );
                    } else if probe.is_btrfs && !probe.nocow_verified {
                        fallback_reason = Some(probe.failure_reason.unwrap_or_else(|| {
                            "FS_NOCOW_FL == false on Btrfs; failing closed to VolatileRamOnly (0 buffered Btrfs pwrite)"
                                .to_owned()
                        }));
                    } else {
                        fallback_reason = Some(probe.failure_reason.unwrap_or_else(|| {
                            format!(
                                "Tier-2 arena failed verification (fs={}, nocow={}, o_direct={}); failing closed to VolatileRamOnly",
                                probe.fs_type, probe.nocow_verified, probe.o_direct_verified
                            )
                        }));
                    }
                }
                Err(e) => {
                    fallback_reason = Some(format!(
                        "Tier-2 nocow probe error ({e}); failing closed to VolatileRamOnly"
                    ));
                }
            }
        } else {
            fallback_reason = Some(
                "XDG_STATE_HOME/HOME unavailable for Tier-2 arena; failing closed to VolatileRamOnly"
                    .to_owned(),
            );
        }

        // --- Tier 3: VolatileRamOnly fail-closed fallback (NEVER buffered Btrfs pwrite) ---
        let tier = HippocampusTier::VolatileRamOnly;
        let report = HippocampusDiscoveryReport {
            selected_tier: tier.clone(),
            tier1_checked,
            tier2_checked,
            tier2_nocow_verified,
            tier2_o_direct_verified,
            fallback_reason,
        };
        Ok((
            Self {
                tier,
                tbw_guard,
                backing: ArenaBacking::VolatileRam(VolatileEpisodeRing::new(
                    config.volatile_ram_max_slots,
                )),
                direct_disk_writes: 0,
                buffered_disk_writes: 0,
            },
            report,
        ))
    }

    #[must_use]
    pub fn tier(&self) -> &HippocampusTier {
        &self.tier
    }

    #[must_use]
    pub const fn is_volatile_ram_only(&self) -> bool {
        matches!(self.tier, HippocampusTier::VolatileRamOnly)
    }

    #[must_use]
    pub const fn direct_disk_writes(&self) -> u64 {
        self.direct_disk_writes
    }

    /// Always `0`: buffered Btrfs `pwrite` fallback is architecturally forbidden.
    #[must_use]
    pub const fn buffered_disk_writes(&self) -> u64 {
        self.buffered_disk_writes
    }

    #[must_use]
    pub fn tbw_guard(&self) -> &SharedDailyTbwBudgetGuard {
        &self.tbw_guard
    }

    /// Inspect stored slot count when operating in Tier-3 `VolatileRamOnly` mode (`0` otherwise).
    #[must_use]
    pub fn volatile_ram_slot_count(&self) -> usize {
        match &self.backing {
            ArenaBacking::VolatileRam(ring) => ring.len(),
            ArenaBacking::Direct { .. } => 0,
        }
    }

    /// Read a volatile RAM episode slot by ring index when operating in Tier-3 `VolatileRamOnly`.
    #[must_use]
    pub fn volatile_ram_slot(&self, idx: usize) -> Option<(u64, &[u8])> {
        match &self.backing {
            ArenaBacking::VolatileRam(ring) => ring.get(idx),
            ArenaBacking::Direct { .. } => None,
        }
    }

    /// Persist a `2 MiB`-aligned extent from `src_arena[arena_offset..arena_offset + byte_len]` at
    /// `file_offset`.
    ///
    /// - In Tier 1 (`RawNvmePartition`) and Tier 2 (`NocowFileArena`): checks `2 MiB` alignment,
    ///   enforces the shared `<= 16.0 GB/day` [`DailyTbwBudgetGuard`], and executes strict
    ///   `O_DIRECT | O_DSYNC` via `DirectArenaWriter`.
    /// - In Tier 3 (`VolatileRamOnly`): stores in the bounded RAM ring with `0` disk writes and
    ///   `0` TBW budget consumption (`buffered_disk_writes == 0` permanently).
    pub fn write_extent_2mib(
        &mut self,
        file_offset: u64,
        src_arena: &AlignedArena,
        arena_offset: usize,
        byte_len: usize,
        now_unix_secs: u64,
    ) -> Result<HippocampusWriteOutcome, NocowArenaError> {
        let align = HIPPOCAMPUS_ARENA_ALIGN_BYTES;
        if byte_len == 0
            || file_offset % align != 0
            || (byte_len as u64) % align != 0
            || (arena_offset as u64) % align != 0
        {
            return Err(NocowArenaError::UnalignedExtent {
                offset: file_offset,
                byte_len,
                align,
            });
        }
        let arena_end = arena_offset
            .checked_add(byte_len)
            .ok_or(NocowArenaError::UnalignedExtent {
                offset: file_offset,
                byte_len,
                align,
            })?;
        if arena_end > src_arena.len() {
            return Err(NocowArenaError::DirectIo(DirectIoError::ArenaOutOfBounds {
                arena_offset,
                byte_len,
                capacity: src_arena.len(),
            }));
        }

        match &mut self.backing {
            ArenaBacking::Direct {
                writer,
                capacity_bytes,
            } => {
                let end_off = file_offset.checked_add(byte_len as u64).ok_or(
                    NocowArenaError::ExtentExceedsCapacity {
                        offset: file_offset,
                        byte_len,
                        capacity_bytes: *capacity_bytes,
                    },
                )?;
                if end_off > *capacity_bytes {
                    return Err(NocowArenaError::ExtentExceedsCapacity {
                        offset: file_offset,
                        byte_len,
                        capacity_bytes: *capacity_bytes,
                    });
                }
                let remaining = self
                    .tbw_guard
                    .try_consume(byte_len as u64, now_unix_secs)?;
                let req = [DirectWriteReq {
                    file_offset,
                    arena_offset,
                    byte_len,
                }];
                let telemetry = writer.write_batch_from_arena(&req, src_arena)?;
                self.direct_disk_writes = self.direct_disk_writes.saturating_add(1);
                Ok(HippocampusWriteOutcome::PersistedDirect {
                    tier: self.tier.clone(),
                    telemetry,
                    remaining_tbw_bytes_today: remaining,
                })
            }
            ArenaBacking::VolatileRam(ring) => {
                let slot_index =
                    ring.push_extent(file_offset, &src_arena.as_slice()[arena_offset..arena_end]);
                Ok(HippocampusWriteOutcome::StoredVolatileRam {
                    slot_index,
                    stored_bytes: byte_len,
                    buffered_disk_writes: self.buffered_disk_writes,
                })
            }
        }
    }
}

/// Evaluate whether a Tier-2 OS probe report satisfies the strict fail-closed Btrfs/O_DIRECT rule.
#[must_use]
pub const fn probe_report_permits_persistent_nocow(report: &NocowArenaOsProbeReport) -> bool {
    let btrfs_ok = !report.is_btrfs || report.nocow_verified;
    btrfs_ok
        && report.nocow_verified
        && report.o_direct_verified
        && report.capacity_bytes >= HIPPOCAMPUS_ARENA_ALIGN_BYTES
        && (report.fs_magic != LINUX_BTRFS_SUPER_MAGIC || report.nocow_verified)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU64, Ordering};

    struct MockProbeBackend {
        partlabel_result: Option<DiscoveredRawPartition>,
        nocow_report: NocowArenaOsProbeReport,
        allow_direct_open: bool,
        direct_open_attempts: AtomicU64,
    }

    impl HippocampusProbeBackend for MockProbeBackend {
        fn probe_partlabel(&self, partlabel: &str) -> Option<DiscoveredRawPartition> {
            self.partlabel_result
                .clone()
                .filter(|p| p.partlabel == partlabel)
        }

        fn probe_nocow_file(
            &self,
            _dir: &Path,
            arena_path: &Path,
            capacity_bytes: u64,
        ) -> Result<NocowArenaOsProbeReport, DirectIoError> {
            if self.allow_direct_open {
                if let Some(parent) = arena_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(arena_path, vec![0u8; capacity_bytes as usize]);
            }
            Ok(self.nocow_report.clone())
        }

        fn open_direct_writer(&self, path: &Path, queue_depth: u32) -> Option<DirectArenaWriter> {
            self.direct_open_attempts.fetch_add(1, Ordering::AcqRel);
            if !self.allow_direct_open {
                return None;
            }
            DirectArenaWriter::open_existing(path, queue_depth, false, true, HUGEPAGE_ALIGN).ok()
        }
    }

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::current_dir()
            .unwrap()
            .join(".tmp")
            .join(format!("nocow_test_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_btrfs_nocow_false_fails_closed_to_volatile_ram_with_zero_buffered_writes() {
        let dir = temp_test_dir("btrfs_fail_closed");
        let cfg = HippocampusDiscoveryConfig {
            nocow_dir_override: Some(dir.clone()),
            nocow_capacity_bytes: 4 * 1024 * 1024,
            ..Default::default()
        };
        let backend = MockProbeBackend {
            partlabel_result: None,
            nocow_report: NocowArenaOsProbeReport {
                fs_magic: LINUX_BTRFS_SUPER_MAGIC,
                fs_type: "btrfs".to_owned(),
                is_btrfs: true,
                nocow_verified: false,
                o_direct_verified: true,
                capacity_bytes: 4 * 1024 * 1024,
                failure_reason: Some("FS_NOCOW_FL readback was false on Btrfs".to_owned()),
            },
            allow_direct_open: true,
            direct_open_attempts: AtomicU64::new(0),
        };
        assert!(!probe_report_permits_persistent_nocow(&backend.nocow_report));

        let tbw = SharedDailyTbwBudgetGuard::new(DailyTbwBudgetGuard::new(
            MAX_DAILY_NVME_WRITE_BYTES,
            1_700_000_000,
        ));
        let (mut arena, report) =
            TieredHippocampusArena::discover_and_open_with_backend(&cfg, tbw.clone(), &backend)
                .expect("discovery succeeds fail-closed");

        assert_eq!(report.selected_tier, HippocampusTier::VolatileRamOnly);
        assert!(arena.is_volatile_ram_only());
        assert!(!report.tier2_nocow_verified);
        assert_eq!(
            backend.direct_open_attempts.load(Ordering::Acquire),
            0,
            "FS_NOCOW_FL == false MUST NOT open a writer or issue buffered Btrfs pwrite"
        );

        let mut src = AlignedArena::new_hugepage_aligned(2 * 1024 * 1024).unwrap();
        src.as_mut_slice()[..8].copy_from_slice(b"EPISODE1");
        let outcome = arena
            .write_extent_2mib(0, &src, 0, 2 * 1024 * 1024, 1_700_000_010)
            .expect("volatile RAM write succeeds");
        assert!(matches!(
            outcome,
            HippocampusWriteOutcome::StoredVolatileRam {
                slot_index: 0,
                stored_bytes: 2_097_152,
                buffered_disk_writes: 0
            }
        ));
        assert_eq!(arena.direct_disk_writes(), 0);
        assert_eq!(arena.buffered_disk_writes(), 0);
        assert_eq!(arena.volatile_ram_slot_count(), 1);
        assert_eq!(&arena.volatile_ram_slot(0).unwrap().1[..8], b"EPISODE1");
        assert_eq!(
            tbw.snapshot().unwrap().bytes_written_today(),
            0,
            "VolatileRamOnly writes consume 0 NVMe TBW bytes"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_o_direct_unavailable_fails_closed_to_volatile_ram() {
        let dir = temp_test_dir("tmpfs_fail_closed");
        let cfg = HippocampusDiscoveryConfig {
            nocow_dir_override: Some(dir.clone()),
            nocow_capacity_bytes: 4 * 1024 * 1024,
            ..Default::default()
        };
        let backend = MockProbeBackend {
            partlabel_result: None,
            nocow_report: NocowArenaOsProbeReport {
                fs_magic: 0x0102_1994,
                fs_type: "tmpfs".to_owned(),
                is_btrfs: false,
                nocow_verified: true,
                o_direct_verified: false,
                capacity_bytes: 0,
                failure_reason: Some("tmpfs rejects O_DIRECT".to_owned()),
            },
            allow_direct_open: false,
            direct_open_attempts: AtomicU64::new(0),
        };
        assert!(!probe_report_permits_persistent_nocow(&backend.nocow_report));

        let tbw = SharedDailyTbwBudgetGuard::default();
        let (arena, report) =
            TieredHippocampusArena::discover_and_open_with_backend(&cfg, tbw, &backend)
                .expect("discovery succeeds fail-closed");
        assert_eq!(report.selected_tier, HippocampusTier::VolatileRamOnly);
        assert!(arena.is_volatile_ram_only());
        assert!(!report.tier2_o_direct_verified);
        assert_eq!(backend.direct_open_attempts.load(Ordering::Acquire), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tier1_partlabel_and_tier2_verified_btrfs_nocow_and_tbw_guard() {
        let dir = temp_test_dir("tier1_tier2_tbw");
        let raw_sim = dir.join("sim_partlabel_nvme.img");
        std::fs::write(&raw_sim, vec![0u8; 4 * 1024 * 1024]).unwrap();

        let cfg = HippocampusDiscoveryConfig {
            partlabel: DEFAULT_HIPPOCAMPUS_PARTLABEL.to_owned(),
            nocow_dir_override: Some(dir.clone()),
            nocow_capacity_bytes: 4 * 1024 * 1024,
            ..Default::default()
        };

        // 1. Tier 1: PARTLABEL discovery wins over Tier 2.
        let tier1_backend = MockProbeBackend {
            partlabel_result: Some(DiscoveredRawPartition {
                partlabel: DEFAULT_HIPPOCAMPUS_PARTLABEL.to_owned(),
                partuuid: "11112222-3333-4444-5555-666677778888".to_owned(),
                dev_path: raw_sim.clone(),
                capacity_bytes: 4 * 1024 * 1024,
                is_mounted_or_swap: false,
                o_direct_writable: true,
            }),
            nocow_report: NocowArenaOsProbeReport {
                fs_magic: LINUX_BTRFS_SUPER_MAGIC,
                fs_type: "btrfs".to_owned(),
                is_btrfs: true,
                nocow_verified: true,
                o_direct_verified: true,
                capacity_bytes: 4 * 1024 * 1024,
                failure_reason: None,
            },
            allow_direct_open: true,
            direct_open_attempts: AtomicU64::new(0),
        };
        let tbw1 = SharedDailyTbwBudgetGuard::new(DailyTbwBudgetGuard::new(
            4 * 1024 * 1024,
            1_700_000_000,
        ));
        let (mut t1_arena, t1_rep) = TieredHippocampusArena::discover_and_open_with_backend(
            &cfg,
            tbw1.clone(),
            &tier1_backend,
        )
        .expect("tier1 open");
        assert!(matches!(
            t1_rep.selected_tier,
            HippocampusTier::RawNvmePartition { ref partlabel, .. } if partlabel == DEFAULT_HIPPOCAMPUS_PARTLABEL
        ));
        assert!(!t1_rep.tier2_checked);

        let src = AlignedArena::new_hugepage_aligned(2 * 1024 * 1024).unwrap();
        t1_arena
            .write_extent_2mib(0, &src, 0, 2 * 1024 * 1024, 1_700_000_000)
            .expect("first 2 MiB write");
        t1_arena
            .write_extent_2mib(2 * 1024 * 1024, &src, 0, 2 * 1024 * 1024, 1_700_000_001)
            .expect("second 2 MiB write");
        assert!(matches!(
            t1_arena.write_extent_2mib(0, &src, 0, 2 * 1024 * 1024, 1_700_000_002),
            Err(NocowArenaError::TbwBudgetExceeded { .. })
        ));
        assert_eq!(t1_arena.direct_disk_writes(), 2);
        assert_eq!(t1_arena.buffered_disk_writes(), 0);
        t1_arena
            .write_extent_2mib(0, &src, 0, 2 * 1024 * 1024, 1_700_000_000 + SECONDS_PER_DAY)
            .expect("next-day write succeeds after rollover");
        drop(t1_arena);

        // 2. Tier 2: Verified Btrfs FS_NOCOW_FL == true + O_DIRECT == true -> NocowFileArena.
        let tier2_backend = MockProbeBackend {
            partlabel_result: None,
            nocow_report: NocowArenaOsProbeReport {
                fs_magic: LINUX_BTRFS_SUPER_MAGIC,
                fs_type: "btrfs".to_owned(),
                is_btrfs: true,
                nocow_verified: true,
                o_direct_verified: true,
                capacity_bytes: 4 * 1024 * 1024,
                failure_reason: None,
            },
            allow_direct_open: true,
            direct_open_attempts: AtomicU64::new(0),
        };
        assert!(probe_report_permits_persistent_nocow(&tier2_backend.nocow_report));
        let tbw2 = SharedDailyTbwBudgetGuard::default();
        let (mut t2_arena, t2_rep) = TieredHippocampusArena::discover_and_open_with_backend(
            &cfg,
            tbw2.clone(),
            &tier2_backend,
        )
        .expect("tier2 open");
        assert!(matches!(
            t2_rep.selected_tier,
            HippocampusTier::NocowFileArena {
                nocow_verified: true,
                ..
            }
        ));
        assert!(t2_rep.tier2_nocow_verified);
        assert!(t2_rep.tier2_o_direct_verified);
        let res = t2_arena
            .write_extent_2mib(0, &src, 0, 2 * 1024 * 1024, 1_700_000_000)
            .expect("tier2 direct write ok");
        assert!(matches!(res, HippocampusWriteOutcome::PersistedDirect { .. }));
        assert_eq!(t2_arena.direct_disk_writes(), 1);
        assert_eq!(t2_arena.buffered_disk_writes(), 0);
        drop(t2_arena);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_daily_tbw_budget_guard_16gb_cap_persistent_sidecar_and_rollover() {
        let dir = temp_test_dir("tbw_sidecar");
        let ledger = dir.join(TBW_LEDGER_FILENAME);
        let day10 = 86_400 * 10;

        {
            let mut guard =
                DailyTbwBudgetGuard::open_persistent(ledger.clone(), 64_000_000_000, day10)
                    .expect("open persistent ledger");
            assert_eq!(guard.daily_limit_bytes(), MAX_DAILY_NVME_WRITE_BYTES);
            assert_eq!(guard.try_consume(8_000_000_000, day10).unwrap(), 8_000_000_000);
        }

        // Daemon restart on same UTC day restores 8.0 GB count from CRC32C-verified sidecar!
        {
            let mut reopened =
                DailyTbwBudgetGuard::open_persistent(ledger.clone(), MAX_DAILY_NVME_WRITE_BYTES, day10 + 50)
                    .expect("reopen persistent ledger");
            assert_eq!(reopened.bytes_written_today(), 8_000_000_000);
            assert_eq!(reopened.try_consume(8_000_000_000, day10 + 100).unwrap(), 0);
            assert!(matches!(
                reopened.try_consume(2_097_152, day10 + 200),
                Err(NocowArenaError::TbwBudgetExceeded { .. })
            ));
            assert_eq!(reopened.rejected_writes(), 1);
            reopened
                .try_consume(2_097_152, 86_400 * 11)
                .expect("rollover resets daily counter");
            assert_eq!(reopened.bytes_written_today(), 2_097_152);
            assert_eq!(reopened.total_lifetime_bytes(), 16_002_097_152);
        }

        // Tampered ledger fails closed by saturating today's budget (`0` remaining bytes).
        std::fs::write(&ledger, b"{\"tampered\":true}").unwrap();
        let corrupt =
            DailyTbwBudgetGuard::open_persistent(ledger, MAX_DAILY_NVME_WRITE_BYTES, 86_400 * 11)
                .expect("corrupt ledger handled fail-closed");
        assert_eq!(corrupt.remaining_bytes_today(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
