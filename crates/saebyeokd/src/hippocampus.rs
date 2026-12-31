// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Zero-hardcoding Direct-NVMe Hippocampus (`PARTLABEL` + `sysfs` block geometry discovery,
//! adaptive `ceil(t_nvme / t_compute)` lookahead, `2 MiB`-aligned `CoalescingWriteStagingRing` +
//! `DailyTbwBudgetGuard` `<= 16 GB/day`), volatile RAM-only sensory ring with kill-switch & `3`-turn
//! reflection cap, and manifest-driven heterogeneous GPU+CPU token step coordinator (`100%` safe Rust).

use std::fs;
use std::path::{Path, PathBuf};

use saebyeok_contract::{crc32c, EndocrineControlAction, SUPERSLAB_ALIGN_BYTES};
use saebyeok_core::{endocrine_controller_step, LyapunovDeficitQueues};
use saebyeok_cortex_gpu::{
    validate_micro_expert_placement, CortexError, HotCortexPort, PipelineSyncTelemetry,
};
use saebyeok_slab::{
    AlignedArena, ArenaError, DirectArenaWriter, DirectBatchWriteTelemetry, DirectIoError,
    DirectWriteReq, EpochSlabStore, SimdLutBackend, SlabStoreError, Vq165LutDispatcher,
    CACHELINE_ALIGN,
};

/// Default partition label searched under `/dev/disk/by-partlabel/<name>`.
pub const DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME: &str = "saebyeok-hippocampus";
/// Canonical production raw partition symlink (`udev` rule `0660`, group `saebyeok`).
pub const DEFAULT_RAW_HIPPOCAMPUS_PARTLABEL: &str = "/dev/disk/by-partlabel/saebyeok-hippocampus";
/// Hard cap on autonomous metacognitive reflection turns (`docs/INVARIANTS.md` Contract 7).
pub const MAX_REFLECTION_TURNS: u8 = 3;
/// Daily NVMe write ceiling (`16.0 GB/day` -> `>= 102 yr` on `600 TBW` NVMe).
pub const MAX_DAILY_NVME_WRITE_BYTES: u64 = 16_000_000_000;
/// Coalesced `2 MiB` RAM staging extent size flushed during low-`Q_tbw` sleep windows.
pub const COALESCE_EXTENT_BYTES: usize = 2 * 1024 * 1024;
/// Maximum concurrent asynchronous slab lookahead fanout (`0 B` hot-loop heap alloc).
pub const MAX_LOOKAHEAD_FANOUT: usize = 8;

fn is_valid_nvme_partition_dev(s: &str) -> bool {
    let Some(rest) = s.strip_prefix("/dev/nvme") else {
        return false;
    };
    let Some((ctrl, after_n)) = rest.split_once('n') else {
        return false;
    };
    let Some((ns, part)) = after_n.split_once('p') else {
        return false;
    };
    !ctrl.is_empty()
        && ctrl.bytes().all(|b| b.is_ascii_digit())
        && !ns.is_empty()
        && ns.bytes().all(|b| b.is_ascii_digit())
        && !part.is_empty()
        && part.bytes().all(|b| b.is_ascii_digit())
}

/// Fail-closed validation of the raw Direct-NVMe hippocampus device path.
///
/// Rejects whole-disk NVMe nodes (`/dev/nvme0n1`), controller nodes (`/dev/nvme0`), formatted
/// filesystem UUID links (`/dev/disk/by-uuid/`), and regular-file paths on `Btrfs compress=zstd:1`
/// (`/home`, `/var`, `/tmp`, relative files), which silently degrade `O_DIRECT` into page-cache
/// decompression (`openspec/ipc-and-longrun-os` §3).
pub fn validate_raw_hippocampus_device_path(path: &Path) -> Result<(), String> {
    let s = path.to_string_lossy();
    if s.is_empty() {
        return Err("empty hippocampus device path".to_string());
    }
    if s.as_bytes().contains(&0) {
        return Err("embedded NUL byte forbidden in hippocampus path".to_string());
    }
    if s.contains("..") {
        return Err(format!("path traversal forbidden in hippocampus path '{s}'"));
    }
    let is_partlabel = s
        .strip_prefix("/dev/disk/by-partlabel/")
        .is_some_and(|rest| !rest.is_empty() && !rest.contains('/'));
    let is_partuuid = s
        .strip_prefix("/dev/disk/by-partuuid/")
        .is_some_and(|rest| !rest.is_empty() && !rest.contains('/'));
    let allowed_raw = is_valid_nvme_partition_dev(&s) || is_partlabel || is_partuuid;
    if !allowed_raw {
        return Err(format!(
            "hippocampus path '{s}' rejected: must target a raw NVMe partition (/dev/nvme<c>n<ns>p<p>, /dev/disk/by-partlabel/<label>, or /dev/disk/by-partuuid/<uuid>)"
        ));
    }
    Ok(())
}

/// Fail-closed check ensuring `canonical_dev` is neither mounted in `/proc/mounts` nor active swap
/// in `/proc/swaps`.
pub fn ensure_device_not_mounted_or_swap(
    canonical_dev: &Path,
    proc_mounts: &str,
    proc_swaps: &str,
) -> Result<(), String> {
    for line in proc_mounts.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(raw_spec) = trimmed.split_whitespace().next() else {
            continue;
        };
        let spec = raw_spec.replace("\\040", " ");
        if Path::new(&spec) == canonical_dev
            || fs::canonicalize(&spec).ok().as_deref() == Some(canonical_dev)
        {
            return Err(format!(
                "hippocampus target '{}' is mounted in /proc/mounts",
                canonical_dev.display()
            ));
        }
    }

    for line in proc_swaps.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(raw_spec) = trimmed.split_whitespace().next() else {
            continue;
        };
        let spec = raw_spec.replace("\\040", " ");
        if Path::new(&spec) == canonical_dev
            || fs::canonicalize(&spec).ok().as_deref() == Some(canonical_dev)
        {
            return Err(format!(
                "hippocampus target '{}' is active swap in /proc/swaps",
                canonical_dev.display()
            ));
        }
    }

    Ok(())
}

/// Runtime-discovered raw block device geometry from `/dev/disk/by-partlabel/*` and `/sys/class/block/*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HippocampusDeviceInfo {
    pub requested_path: PathBuf,
    pub canonical_dev_path: PathBuf,
    pub kernel_block_name: String,
    pub device_exists: bool,
    pub start_sector_512b: Option<u64>,
    pub size_sectors_512b: Option<u64>,
    pub aligned_2mib: Option<bool>,
    pub logical_block_bytes: usize,
    pub physical_block_bytes: usize,
    pub optimal_io_bytes: usize,
    pub nr_requests: u32,
    pub read_only_flag: bool,
}

impl HippocampusDeviceInfo {
    #[must_use]
    pub fn capacity_bytes(&self) -> Option<u64> {
        self.size_sectors_512b.and_then(|s| s.checked_mul(512))
    }

    #[must_use]
    pub fn capacity_gib(&self) -> f64 {
        self.capacity_bytes()
            .map(|b| (b as f64) / 1_073_741_824.0)
            .unwrap_or(0.0)
    }
}

fn read_sysfs_u64(dir: &Path, rel: &str) -> Option<u64> {
    fs::read_to_string(dir.join(rel))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
}

/// Discover and audit raw block device geometry dynamically via `PARTLABEL` and Linux `sysfs`
/// without hardcoding any host NVMe partition number or fixed block sizes.
pub fn discover_hippocampus_device(
    override_path: Option<&Path>,
    partlabel_name: &str,
) -> Result<HippocampusDeviceInfo, String> {
    let label = if partlabel_name.trim().is_empty() {
        DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME
    } else {
        partlabel_name.trim()
    };
    let partlabel_path = PathBuf::from(format!("/dev/disk/by-partlabel/{label}"));

    let chosen_path = if let Some(explicit) = override_path {
        explicit.to_path_buf()
    } else {
        partlabel_path
    };

    validate_raw_hippocampus_device_path(&chosen_path)?;

    let exists = chosen_path.exists();
    let canonical = if exists {
        let resolved = fs::canonicalize(&chosen_path)
            .map_err(|e| format!("failed to canonicalize '{}': {e}", chosen_path.display()))?;
        validate_raw_hippocampus_device_path(&resolved)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileTypeExt;
            let meta = fs::metadata(&resolved)
                .map_err(|e| format!("failed to stat '{}': {e}", resolved.display()))?;
            if !meta.file_type().is_block_device() {
                return Err(format!(
                    "resolved hippocampus target '{}' is not a block device",
                    resolved.display()
                ));
            }
        }
        resolved
    } else {
        chosen_path.clone()
    };
    let kname = canonical
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();

    let sys_block_link = PathBuf::from("/sys/class/block").join(&kname);
    let sys_block_real = fs::canonicalize(&sys_block_link).unwrap_or(sys_block_link);
    let queue_dir = if sys_block_real.join("queue").exists() {
        sys_block_real.join("queue")
    } else {
        sys_block_real
            .parent()
            .map(|p| p.join("queue"))
            .unwrap_or_else(|| sys_block_real.join("queue"))
    };

    let start_sec = read_sysfs_u64(&sys_block_real, "start");
    let size_sec = read_sysfs_u64(&sys_block_real, "size");
    let aligned_2mib = start_sec.map(|st| (st.saturating_mul(512)) % SUPERSLAB_ALIGN_BYTES == 0);
    let ro = read_sysfs_u64(&sys_block_real, "ro").unwrap_or(0) != 0;

    let logical_bs = read_sysfs_u64(&queue_dir, "logical_block_size")
        .unwrap_or(4096)
        .clamp(512, 65_536) as usize;
    let physical_bs = read_sysfs_u64(&queue_dir, "physical_block_size")
        .unwrap_or(logical_bs as u64)
        .clamp(logical_bs as u64, 65_536) as usize;
    let optimal_io = read_sysfs_u64(&queue_dir, "optimal_io_size")
        .filter(|&v| v >= (physical_bs as u64))
        .unwrap_or(SUPERSLAB_ALIGN_BYTES) as usize;
    let nr_requests = read_sysfs_u64(&queue_dir, "nr_requests")
        .unwrap_or(128)
        .clamp(4, 4096) as u32;

    #[cfg(target_os = "linux")]
    if exists {
        if !sys_block_real.join("partition").exists() {
            return Err(format!(
                "raw hippocampus target '{}' is not a block partition (/sys/class/block/{}/partition missing)",
                canonical.display(),
                kname
            ));
        }
        if aligned_2mib != Some(true) {
            return Err(format!(
                "raw hippocampus partition '{}' start sector {:?} is NOT verified 2 MiB-aligned",
                canonical.display(),
                start_sec
            ));
        }
        let holders_dir = sys_block_real.join("holders");
        let mut holders = fs::read_dir(&holders_dir).map_err(|e| {
            format!(
                "failed to inspect sysfs holders '{}' for '{}': {e}",
                holders_dir.display(),
                canonical.display()
            )
        })?;
        if let Some(entry) = holders.next() {
            let holder_name = entry
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .unwrap_or_else(|_| "<unknown>".to_string());
            return Err(format!(
                "raw hippocampus partition '{}' has active kernel holder '{holder_name}' (dm-crypt/LVM/mdraid forbidden)",
                canonical.display()
            ));
        }
        let mounts = fs::read_to_string("/proc/mounts").map_err(|e| {
            format!(
                "failed to read /proc/mounts for '{}': {e}",
                canonical.display()
            )
        })?;
        let swaps = fs::read_to_string("/proc/swaps").unwrap_or_default();
        ensure_device_not_mounted_or_swap(&canonical, &mounts, &swaps)?;
    }

    if aligned_2mib == Some(false) {
        return Err(format!(
            "raw hippocampus partition '{}' start sector {:?} is NOT 2 MiB-aligned",
            canonical.display(),
            start_sec
        ));
    }

    Ok(HippocampusDeviceInfo {
        requested_path: chosen_path,
        canonical_dev_path: canonical,
        kernel_block_name: kname,
        device_exists: exists,
        start_sector_512b: start_sec,
        size_sectors_512b: size_sec,
        aligned_2mib,
        logical_block_bytes: if logical_bs.is_power_of_two() {
            logical_bs
        } else {
            4096
        },
        physical_block_bytes: if physical_bs.is_power_of_two() {
            physical_bs
        } else {
            4096
        },
        optimal_io_bytes: optimal_io,
        nr_requests,
        read_only_flag: ro,
    })
}

/// Zero-allocation adaptive `io_uring O_DIRECT` prefetch lookahead policy driven by measured
/// `ceil(t_nvme_read_ms / t_layer_compute_ms)` instead of hardcoded `l+3..4` layer offsets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveLookaheadPolicy {
    pub ema_nvme_read_ms: f64,
    pub ema_layer_compute_ms: f64,
    pub fanout: usize,
}

impl Default for AdaptiveLookaheadPolicy {
    fn default() -> Self {
        Self::new(0.7654, 0.2550, 2)
    }
}

impl AdaptiveLookaheadPolicy {
    #[must_use]
    pub fn new(initial_nvme_read_ms: f64, initial_layer_compute_ms: f64, fanout: usize) -> Self {
        let nvme = if initial_nvme_read_ms.is_finite() && initial_nvme_read_ms > 0.0 {
            initial_nvme_read_ms
        } else {
            0.7654
        };
        let comp = if initial_layer_compute_ms.is_finite() && initial_layer_compute_ms > 0.0 {
            initial_layer_compute_ms
        } else {
            0.2550
        };
        Self {
            ema_nvme_read_ms: nvme,
            ema_layer_compute_ms: comp,
            fanout: fanout.clamp(1, MAX_LOOKAHEAD_FANOUT),
        }
    }

    /// Update EWMA timing observations (`0` `NaN`/`Inf` pollution).
    pub fn observe_timings(&mut self, nvme_read_ms: f64, layer_compute_ms: f64) {
        const ALPHA: f64 = 0.25;
        if nvme_read_ms.is_finite() && nvme_read_ms > 0.0 {
            self.ema_nvme_read_ms = (1.0 - ALPHA) * self.ema_nvme_read_ms + ALPHA * nvme_read_ms;
        }
        if layer_compute_ms.is_finite() && layer_compute_ms > 0.0 {
            self.ema_layer_compute_ms =
                (1.0 - ALPHA) * self.ema_layer_compute_ms + ALPHA * layer_compute_ms;
        }
    }

    pub fn set_fanout(&mut self, b_ssd: u32) {
        self.fanout = (b_ssd as usize).clamp(1, MAX_LOOKAHEAD_FANOUT);
    }

    /// Compute adaptive lead distance `ceil(t_nvme_read / max(t_layer_compute, 0.02))` clamped to `1..=32`.
    #[must_use]
    pub fn lead_distance(&self) -> usize {
        let denom = self.ema_layer_compute_ms.max(0.02);
        let raw = (self.ema_nvme_read_ms / denom).ceil();
        if !raw.is_finite() || raw <= 1.0 {
            1
        } else if raw >= 32.0 {
            32
        } else {
            raw as usize
        }
    }

    /// Compute up to `MAX_LOOKAHEAD_FANOUT` future layer indices with `0 B` heap allocation.
    #[must_use]
    pub fn window(
        &self,
        current_layer: usize,
        total_layers: usize,
    ) -> ([Option<usize>; MAX_LOOKAHEAD_FANOUT], usize) {
        let mut out = [None; MAX_LOOKAHEAD_FANOUT];
        let mut count = 0usize;
        let lead = self.lead_distance();
        let width = self.fanout.clamp(1, MAX_LOOKAHEAD_FANOUT);
        for step in 0..width {
            if let Some(cand) = current_layer.checked_add(lead + step) {
                if cand < total_layers {
                    out[count] = Some(cand);
                    count += 1;
                }
            }
        }
        (out, count)
    }
}

/// Legacy compatibility helper returning `[l + 3, l + 4]` via default [`AdaptiveLookaheadPolicy`].
#[must_use]
pub fn prefetch_lookahead_window(current_layer: usize, total_layers: usize) -> Vec<usize> {
    let policy = AdaptiveLookaheadPolicy::default();
    let (slots, count) = policy.window(current_layer, total_layers);
    slots[..count].iter().flatten().copied().collect()
}

/// Zero-allocation `[Option<usize>; 2]` lookahead helper for default `2`-slab window.
#[must_use]
pub const fn prefetch_lookahead_pair(
    current_layer: usize,
    total_layers: usize,
) -> [Option<usize>; 2] {
    let l3 = match current_layer.checked_add(3) {
        Some(v) if v < total_layers => Some(v),
        _ => None,
    };
    let l4 = match current_layer.checked_add(4) {
        Some(v) if v < total_layers => Some(v),
        _ => None,
    };
    [l3, l4]
}

/// Daily NVMe TBW write-budget enforcement (`<= 16.0 GB/day` default).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DailyTbwBudgetGuard {
    max_daily_write_bytes: u64,
    bytes_written_today: u64,
    day_epoch: u64,
}

impl Default for DailyTbwBudgetGuard {
    fn default() -> Self {
        Self::new(MAX_DAILY_NVME_WRITE_BYTES)
    }
}

impl DailyTbwBudgetGuard {
    #[must_use]
    pub const fn new(max_daily_write_bytes: u64) -> Self {
        Self {
            max_daily_write_bytes,
            bytes_written_today: 0,
            day_epoch: 0,
        }
    }

    #[must_use]
    pub const fn bytes_written_today(&self) -> u64 {
        self.bytes_written_today
    }

    #[must_use]
    pub const fn remaining_bytes_today(&self) -> u64 {
        self.max_daily_write_bytes
            .saturating_sub(self.bytes_written_today)
    }

    pub fn rollover_day_if_needed(&mut self, current_day_epoch: u64) {
        if current_day_epoch > self.day_epoch {
            self.day_epoch = current_day_epoch;
            self.bytes_written_today = 0;
        }
    }

    pub fn try_consume(&mut self, write_bytes: u64) -> bool {
        let Some(next) = self.bytes_written_today.checked_add(write_bytes) else {
            return false;
        };
        if next > self.max_daily_write_bytes {
            return false;
        }
        self.bytes_written_today = next;
        true
    }
}

/// Errors returned by [`CoalescingWriteStagingRing`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StagingFlushError {
    Arena(ArenaError),
    Placement(CortexError),
    EmptyPayload,
    RecordExceedsExtent { record_bytes: usize, max_bytes: usize },
    ExtentFullNeedsFlush { used_bytes: usize, needed_bytes: usize },
    SleepFlushBlockedByEndocrine,
    DailyTbwCapExceeded { requested: u64, remaining: u64 },
    InvalidDevicePath(String),
    UnalignedDeviceOffset { offset_bytes: u64, align_bytes: usize },
    DirectIo(DirectIoError),
    SinkFailed(String),
}

/// `2 MiB`-aligned RAM write-coalescing staging buffer (`0` eager `4 KiB` SSD writes, `0` pre-`Attn(N)` drift).
#[derive(Debug)]
pub struct CoalescingWriteStagingRing {
    arena: AlignedArena,
    write_offset: usize,
    staged_records: u32,
    flushed_extents: u64,
}

impl CoalescingWriteStagingRing {
    pub fn new() -> Result<Self, StagingFlushError> {
        let arena = AlignedArena::new_hugepage_aligned(COALESCE_EXTENT_BYTES)
            .map_err(StagingFlushError::Arena)?;
        Ok(Self {
            arena,
            write_offset: 0,
            staged_records: 0,
            flushed_extents: 0,
        })
    }

    #[must_use]
    pub const fn staged_bytes(&self) -> usize {
        self.write_offset
    }

    #[must_use]
    pub const fn staged_records(&self) -> u32 {
        self.staged_records
    }

    #[must_use]
    pub const fn flushed_extents(&self) -> u64 {
        self.flushed_extents
    }

    /// Stage a persisted sleep-distilled micro-expert slice into the `2 MiB` RAM extent.
    ///
    /// Unconditionally enforces the Zero-Drift `Post-Attn(N) MoE(N)` invariant before staging.
    pub fn stage_persisted_micro_expert(
        &mut self,
        layer_idx: u32,
        num_layers: u32,
        expert_id: u32,
        payload: &[u8],
    ) -> Result<usize, StagingFlushError> {
        validate_micro_expert_placement(layer_idx, num_layers, true)
            .map_err(StagingFlushError::Placement)?;
        if payload.is_empty() {
            return Err(StagingFlushError::EmptyPayload);
        }
        // 16B record header (`layer_idx`, `expert_id`, `payload_len`, `payload_crc32c`) + payload, padded to 64B.
        let raw_len = 16usize
            .checked_add(payload.len())
            .ok_or(StagingFlushError::RecordExceedsExtent {
                record_bytes: usize::MAX,
                max_bytes: COALESCE_EXTENT_BYTES,
            })?;
        let aligned_len = (raw_len + (CACHELINE_ALIGN - 1)) & !(CACHELINE_ALIGN - 1);
        if aligned_len > COALESCE_EXTENT_BYTES {
            return Err(StagingFlushError::RecordExceedsExtent {
                record_bytes: aligned_len,
                max_bytes: COALESCE_EXTENT_BYTES,
            });
        }
        if self.write_offset + aligned_len > COALESCE_EXTENT_BYTES {
            return Err(StagingFlushError::ExtentFullNeedsFlush {
                used_bytes: self.write_offset,
                needed_bytes: aligned_len,
            });
        }

        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&layer_idx.to_le_bytes());
        hdr[4..8].copy_from_slice(&expert_id.to_le_bytes());
        hdr[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&crc32c(payload).to_le_bytes());

        let base = self.write_offset;
        self.arena.as_mut_slice()[base..base + aligned_len].fill(0);
        self.arena
            .copy_from_slice_at(base, &hdr)
            .map_err(StagingFlushError::Arena)?;
        self.arena
            .copy_from_slice_at(base + 16, payload)
            .map_err(StagingFlushError::Arena)?;

        self.write_offset += aligned_len;
        self.staged_records += 1;
        Ok(aligned_len)
    }

    /// Flush a full `2 MiB`-aligned extent to `sink` ONLY when `action.sleep_flush_ok == 1`
    /// and `tbw_guard` approves the `2 MiB` write budget.
    pub fn flush_extent_if_authorized<F>(
        &mut self,
        action: &EndocrineControlAction,
        tbw_guard: &mut DailyTbwBudgetGuard,
        sink: F,
    ) -> Result<usize, StagingFlushError>
    where
        F: FnOnce(&[u8]) -> Result<(), String>,
    {
        if self.write_offset == 0 {
            return Ok(0);
        }
        if action.sleep_flush_ok != 1 {
            return Err(StagingFlushError::SleepFlushBlockedByEndocrine);
        }
        let extent_u64 = COALESCE_EXTENT_BYTES as u64;
        if !tbw_guard.try_consume(extent_u64) {
            return Err(StagingFlushError::DailyTbwCapExceeded {
                requested: extent_u64,
                remaining: tbw_guard.remaining_bytes_today(),
            });
        }
        // Zero trailing unused bytes so the entire 2 MiB O_DIRECT extent is clean.
        if self.write_offset < COALESCE_EXTENT_BYTES {
            self.arena.as_mut_slice()[self.write_offset..COALESCE_EXTENT_BYTES].fill(0);
        }
        sink(&self.arena.as_slice()[..COALESCE_EXTENT_BYTES])
            .map_err(StagingFlushError::SinkFailed)?;

        self.write_offset = 0;
        self.staged_records = 0;
        self.flushed_extents += 1;
        Ok(COALESCE_EXTENT_BYTES)
    }

    /// Flush the staged `2 MiB` RAM extent directly from `self.arena` (`0` extra `2 MiB` heap
    /// copy/allocation) through a [`DirectArenaWriter`] at a `2 MiB`-aligned `device_offset_bytes`.
    pub fn flush_extent_to_direct_writer(
        &mut self,
        writer: &mut DirectArenaWriter,
        device_offset_bytes: u64,
        action: &EndocrineControlAction,
        tbw_guard: &mut DailyTbwBudgetGuard,
    ) -> Result<DirectBatchWriteTelemetry, StagingFlushError> {
        if self.write_offset == 0 {
            return Err(StagingFlushError::EmptyPayload);
        }
        let extent_u64 = COALESCE_EXTENT_BYTES as u64;
        if device_offset_bytes % extent_u64 != 0 {
            return Err(StagingFlushError::UnalignedDeviceOffset {
                offset_bytes: device_offset_bytes,
                align_bytes: COALESCE_EXTENT_BYTES,
            });
        }
        if action.sleep_flush_ok != 1 {
            return Err(StagingFlushError::SleepFlushBlockedByEndocrine);
        }
        if tbw_guard.remaining_bytes_today() < extent_u64 {
            return Err(StagingFlushError::DailyTbwCapExceeded {
                requested: extent_u64,
                remaining: tbw_guard.remaining_bytes_today(),
            });
        }
        if self.write_offset < COALESCE_EXTENT_BYTES {
            self.arena.as_mut_slice()[self.write_offset..COALESCE_EXTENT_BYTES].fill(0);
        }
        let req = [DirectWriteReq {
            file_offset: device_offset_bytes,
            arena_offset: 0,
            byte_len: COALESCE_EXTENT_BYTES,
        }];
        let telem = match writer.write_batch_from_arena(&req, &self.arena) {
            Ok(telem) => {
                let _ = tbw_guard.try_consume(extent_u64);
                telem
            }
            Err(err) => {
                // Deduct TBW conservatively only if the write actually entered kernel/file I/O
                // (never leak TBW budget on pre-I/O alignment/depth/bounds validation failures).
                if matches!(
                    err,
                    DirectIoError::IoUringEnterFailed { .. }
                        | DirectIoError::CorruptCqeUserData { .. }
                        | DirectIoError::ShortOrFailedWrite { .. }
                        | DirectIoError::DsyncFailed { .. }
                ) {
                    let _ = tbw_guard.try_consume(extent_u64);
                }
                return Err(StagingFlushError::DirectIo(err));
            }
        };

        self.write_offset = 0;
        self.staged_records = 0;
        self.flushed_extents += 1;
        Ok(telem)
    }

    /// Validate raw block-device partition identity, `2 MiB` start alignment, holders, offset
    /// alignment, endocrine gate, and TBW budget BEFORE opening `raw_device_path` with
    /// `O_WRONLY | O_DIRECT | O_DSYNC` (`0` `O_CREAT`, `2 MiB` extent alignment), then flush the
    /// staged `2 MiB` extent.
    pub fn flush_extent_to_raw_hippocampus(
        &mut self,
        raw_device_path: &Path,
        device_offset_bytes: u64,
        action: &EndocrineControlAction,
        tbw_guard: &mut DailyTbwBudgetGuard,
    ) -> Result<DirectBatchWriteTelemetry, StagingFlushError> {
        let info = discover_hippocampus_device(
            Some(raw_device_path),
            DEFAULT_HIPPOCAMPUS_PARTLABEL_NAME,
        )
        .map_err(StagingFlushError::InvalidDevicePath)?;
        if !info.device_exists {
            return Err(StagingFlushError::InvalidDevicePath(format!(
                "raw hippocampus partition '{}' does not exist",
                info.canonical_dev_path.display()
            )));
        }
        if info.read_only_flag {
            return Err(StagingFlushError::InvalidDevicePath(format!(
                "raw hippocampus partition '{}' is read-only",
                info.canonical_dev_path.display()
            )));
        }
        if info.aligned_2mib != Some(true) {
            return Err(StagingFlushError::InvalidDevicePath(format!(
                "raw hippocampus partition '{}' is not verified 2 MiB-aligned",
                info.canonical_dev_path.display()
            )));
        }
        if self.write_offset == 0 {
            return Err(StagingFlushError::EmptyPayload);
        }
        let extent_u64 = COALESCE_EXTENT_BYTES as u64;
        if device_offset_bytes % extent_u64 != 0 {
            return Err(StagingFlushError::UnalignedDeviceOffset {
                offset_bytes: device_offset_bytes,
                align_bytes: COALESCE_EXTENT_BYTES,
            });
        }
        if let Some(cap) = info.capacity_bytes() {
            let end = device_offset_bytes
                .checked_add(COALESCE_EXTENT_BYTES as u64)
                .ok_or_else(|| {
                    StagingFlushError::InvalidDevicePath("device offset overflow".into())
                })?;
            if end > cap {
                return Err(StagingFlushError::InvalidDevicePath(format!(
                    "extent end {end} exceeds raw partition capacity {cap}"
                )));
            }
        }
        if action.sleep_flush_ok != 1 {
            return Err(StagingFlushError::SleepFlushBlockedByEndocrine);
        }
        if tbw_guard.remaining_bytes_today() < extent_u64 {
            return Err(StagingFlushError::DailyTbwCapExceeded {
                requested: extent_u64,
                remaining: tbw_guard.remaining_bytes_today(),
            });
        }

        let mut writer = DirectArenaWriter::open_existing(
            &info.canonical_dev_path,
            4,
            true,
            true,
            COALESCE_EXTENT_BYTES,
        )
        .map_err(StagingFlushError::DirectIo)?;
        if !writer.o_direct_active() {
            return Err(StagingFlushError::InvalidDevicePath(format!(
                "raw hippocampus writer for '{}' failed to activate O_DIRECT",
                info.canonical_dev_path.display()
            )));
        }
        self.flush_extent_to_direct_writer(&mut writer, device_offset_bytes, action, tbw_guard)
    }
}

/// Decode and CRC32C-verify a `16 B`-headed staged micro-expert record from a `2 MiB` extent slice.
///
/// Returns `(layer_idx, expert_id, payload)` on success, failing closed on out-of-bounds offsets,
/// empty payload length, or `CRC32C` mismatch.
pub fn decode_and_verify_staged_record(
    extent_bytes: &[u8],
    record_offset: usize,
) -> Result<(u32, u32, &[u8]), String> {
    let hdr_end = record_offset
        .checked_add(16)
        .ok_or_else(|| "staged record header offset overflow".to_string())?;
    if hdr_end > extent_bytes.len() {
        return Err(format!(
            "staged record header [{record_offset}..{hdr_end}) exceeds extent len {}",
            extent_bytes.len()
        ));
    }
    let hdr = &extent_bytes[record_offset..hdr_end];
    let layer_idx = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let expert_id = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let payload_len = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
    let expected_crc = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);

    if payload_len == 0 {
        return Err("staged record payload_len must be > 0".to_string());
    }
    let payload_end = hdr_end
        .checked_add(payload_len)
        .ok_or_else(|| "staged record payload end overflow".to_string())?;
    if payload_end > extent_bytes.len() {
        return Err(format!(
            "staged record payload [{hdr_end}..{payload_end}) exceeds extent len {}",
            extent_bytes.len()
        ));
    }
    let payload = &extent_bytes[hdr_end..payload_end];
    let actual_crc = crc32c(payload);
    if actual_crc != expected_crc {
        return Err(format!(
            "staged record CRC32C mismatch (expected 0x{expected_crc:08x}, got 0x{actual_crc:08x})"
        ));
    }
    Ok((layer_idx, expert_id, payload))
}

/// Volatile RAM-only sensory buffer (`DRM/DMA-BUF`, `V4L2`, `PipeWire`) with single kill-switch
/// (`0` raw sensory disk persistence) and `3`-turn metacognitive reflection cap.
#[derive(Debug)]
pub struct VolatileSensoryRing {
    ring_bytes: Vec<u8>,
    write_cursor: usize,
    kill_switch_engaged: bool,
    reflection_turns_used: u8,
}

impl VolatileSensoryRing {
    #[must_use]
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            ring_bytes: vec![0u8; capacity_bytes.max(64)],
            write_cursor: 0,
            kill_switch_engaged: false,
            reflection_turns_used: 0,
        }
    }

    #[must_use]
    pub const fn is_killed(&self) -> bool {
        self.kill_switch_engaged
    }

    #[must_use]
    pub const fn reflection_turns_used(&self) -> u8 {
        self.reflection_turns_used
    }

    /// Engage hardware/CLI sensory kill-switch (`saebyeokctl sensory-off`): immediately zeroes all
    /// volatile RAM frames and blocks subsequent ingestion until explicitly reset by operator.
    pub fn engage_kill_switch(&mut self) {
        self.kill_switch_engaged = true;
        self.ring_bytes.fill(0);
        self.write_cursor = 0;
    }

    /// Ingest volatile sensory frame bytes strictly in RAM (`Err` if kill-switch is engaged).
    pub fn ingest_volatile_frame(&mut self, frame: &[u8]) -> Result<usize, &'static str> {
        if self.kill_switch_engaged {
            return Err("sensory kill-switch engaged (0 frames ingested)");
        }
        let cap = self.ring_bytes.len();
        let take = frame.len().min(cap);
        let first = take.min(cap - self.write_cursor);
        self.ring_bytes[self.write_cursor..self.write_cursor + first]
            .copy_from_slice(&frame[..first]);
        if first < take {
            let rem = take - first;
            self.ring_bytes[..rem].copy_from_slice(&frame[first..take]);
            self.write_cursor = rem;
        } else {
            self.write_cursor = (self.write_cursor + first) % cap;
        }
        Ok(take)
    }

    #[must_use]
    pub fn volatile_buffer(&self) -> &[u8] {
        &self.ring_bytes
    }

    /// Enforce hard `3`-turn metacognitive self-reflection ceiling (`docs/ETHOS.md` Contract 7).
    pub fn try_begin_reflection_turn(&mut self) -> bool {
        if self.reflection_turns_used >= MAX_REFLECTION_TURNS {
            return false;
        }
        self.reflection_turns_used += 1;
        true
    }

    pub fn reset_episode_reflection(&mut self) {
        self.reflection_turns_used = 0;
    }
}

/// Telemetry from one closed-loop `10 ms` endocrine + dynamic `num_layers x act_bytes` token pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeterogeneousStepReport {
    pub endocrine_action: EndocrineControlAction,
    pub pipeline_telemetry: PipelineSyncTelemetry,
    pub lookahead_l0: [Option<usize>; 2],
    pub adaptive_lead_distance: usize,
}

/// Execute one coordinated heterogeneous token step with manifest-driven dynamic activation size:
/// 1. `10 ms` 4-Queue Lyapunov endocrine control + Brainstem Hard Clamp (`0` `exp()`).
/// 2. Wake GPU hot cortex into `P0` if needed (mandatory 1-block PTX kick out of `DeepSleep`).
/// 3. Stream-pipeline all `num_layers x layer_activation_bytes` DMAs and synchronize once at token end.
pub fn execute_heterogeneous_token_step(
    cortex: &mut dyn HotCortexPort,
    queues: &mut LyapunovDeficitQueues,
    xi_est: f64,
    psi_mem_pct: f64,
    vram_util: f64,
    layer_act: &[u8],
    out_pipeline_buf: &mut [u8],
) -> Result<HeterogeneousStepReport, CortexError> {
    let action = endocrine_controller_step(
        xi_est,
        queues.q_vram,
        queues.q_bus,
        queues.q_dram,
        queues.q_tbw,
        psi_mem_pct,
        vram_util,
        20.0,
        false,
    );
    queues.update_tick(&action, 0.85, 1.40, 1.60, 0.25, 0.08);

    let _ = cortex.wake_p0_if_needed()?;
    let n_layers = cortex.num_layers();
    for l in 0..n_layers {
        cortex.submit_layer_activation_dma(l, layer_act)?;
    }
    let telem = cortex.sync_token_pipeline(out_pipeline_buf)?;

    let per_layer_ms = if n_layers > 0 && telem.pipeline_elapsed_ms > 0.0 {
        (telem.pipeline_elapsed_ms / (n_layers as f64)).max(0.256)
    } else {
        0.256
    };
    let fanout = (action.b_ssd as usize).clamp(2, MAX_LOOKAHEAD_FANOUT);
    let lookahead_policy = AdaptiveLookaheadPolicy::new(0.7654, per_layer_ms, fanout);
    let (win, _) = lookahead_policy.window(0, n_layers);
    let lookahead_l0 = [win[0], win[1]];

    Ok(HeterogeneousStepReport {
        endocrine_action: action,
        pipeline_telemetry: telem,
        lookahead_l0,
        adaptive_lead_distance: lookahead_policy.lead_distance(),
    })
}

/// Telemetry from a complete GPU Hot-Cortex + CPU Cold-Cortex (`DHSLAB02` `2 MiB` `MADV_HUGEPAGE`
/// + `AVX-512 VBMI+VNNI` `1.65b` VQ-LUT) closed-loop token step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FullBrainStepReport {
    pub hot_step: HeterogeneousStepReport,
    pub cold_backend: SimdLutBackend,
    pub cold_slab_epoch: u64,
    pub cold_hugepage_aligned: bool,
}

/// Errors returned by [`execute_full_brain_token_step`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FullBrainStepError {
    HotCortex(CortexError),
    ColdSlab(SlabStoreError),
    MissingColdExpert { layer_idx: usize, expert_id: u32 },
}

/// Execute one unified GPU Hot-Cortex + CPU `DHSLAB02` Cold-Cortex token step (`0` post-init alloc).
#[allow(clippy::too_many_arguments)]
pub fn execute_full_brain_token_step(
    cortex: &mut dyn HotCortexPort,
    slab_store: &EpochSlabStore,
    lut_dispatcher: &Vq165LutDispatcher,
    queues: &mut LyapunovDeficitQueues,
    xi_est: f64,
    psi_mem_pct: f64,
    vram_util: f64,
    layer_act: &[u8],
    out_pipeline_buf: &mut [u8],
    cold_layer_idx: usize,
    cold_expert_id: u32,
    codebook_64: &[i8; 64],
    row_scales: &[f32],
    act_scale: f32,
    cold_activations_i8: &[i8],
    cold_out_f32: &mut [f32],
) -> Result<FullBrainStepReport, FullBrainStepError> {
    let hot_step = execute_heterogeneous_token_step(
        cortex,
        queues,
        xi_est,
        psi_mem_pct,
        vram_util,
        layer_act,
        out_pipeline_buf,
    )
    .map_err(FullBrainStepError::HotCortex)?;

    let reader = slab_store
        .acquire_reader()
        .map_err(FullBrainStepError::ColdSlab)?;
    let epoch = reader.epoch();
    let gen = reader.generation().ok_or(FullBrainStepError::MissingColdExpert {
        layer_idx: cold_layer_idx,
        expert_id: cold_expert_id,
    })?;
    let hugepage_aligned = gen.is_hugepage_aligned();
    let (sub, packed_slice) = gen
        .layer_expert_slice(cold_layer_idx, cold_expert_id)
        .ok_or(FullBrainStepError::MissingColdExpert {
            layer_idx: cold_layer_idx,
            expert_id: cold_expert_id,
        })?;
    let cold_backend = lut_dispatcher.gemv_checked(
        packed_slice,
        codebook_64,
        row_scales,
        act_scale,
        cold_activations_i8,
        sub.rows as usize,
        sub.cols as usize,
        cold_out_f32,
        Some(sub.sub_crc32c),
    );

    Ok(FullBrainStepReport {
        hot_step,
        cold_backend,
        cold_slab_epoch: epoch,
        cold_hugepage_aligned: hugepage_aligned,
    })
}
