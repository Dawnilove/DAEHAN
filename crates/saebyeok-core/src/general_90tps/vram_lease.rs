// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Clause 8 proportional free-VRAM floor, `64 MiB` elastic sub-arena chunk policy (`VQFF`,
//! `IQ4_XS=40`, `Q4_K=37`), spine/L3-guarded [`VramLeaseTable`], and [`BackgroundReclaimPolicy`].

use crate::math::{QWEN36_NUM_EXPERTS, QWEN36_NUM_LAYERS};
use crate::speculation::DELTANET_SEQUENTIAL_S_STATE_COST_MS;

/// Canonical `Qwen/Qwen3.6-35B-A3B` layer count (`40`).
pub const GENERAL_90TPS_NUM_LAYERS: usize = QWEN36_NUM_LAYERS as usize;
/// Canonical `Qwen/Qwen3.6-35B-A3B` routed experts per layer (`256`).
pub const GENERAL_90TPS_EXPERTS_PER_LAYER: usize = QWEN36_NUM_EXPERTS as usize;
/// Total routed experts across all layers (`40 * 256 = 10,240`).
pub const GENERAL_90TPS_TOTAL_ROUTED_EXPERTS: usize =
    GENERAL_90TPS_NUM_LAYERS * GENERAL_90TPS_EXPERTS_PER_LAYER;

/// Size of one elastic GPU sub-arena chunk in MiB (`64 MiB`).
pub const CHUNK_MIB: usize = 64;
/// Size of one elastic GPU sub-arena chunk in bytes (`67,108,864 B`).
pub const CHUNK_BYTES: usize = 67_108_864;
/// Exact `ColdExpertVqFfnHeader::canonical_layout(2048, 512)` payload size (`2,371,840 B`).
pub const VQFF_CANONICAL_2048_512_BYTES: usize = 2_371_840;
/// Global `(layer, expert)` `VQFF` slots packed per `64 MiB` chunk (`67,108,864 / 2,371,840 = 28`).
pub const SLOTS_PER_CHUNK_GLOBAL: usize = 28;
/// Unified `4.25 bpw IQ4_XS` expert slots packed per `64 MiB` chunk (`40`).
pub const IQ4_XS_SLOTS_PER_CHUNK_GLOBAL: usize = saebyeok_contract::IQ4_XS_SLOTS_PER_64MIB_CHUNK;
/// Unified `4.50 bpw Q4_K` expert slots packed per `64 MiB` chunk (`37`).
pub const Q4_K_SLOTS_PER_CHUNK_GLOBAL: usize = saebyeok_contract::Q4_K_SLOTS_PER_64MIB_CHUNK;
/// Sequential `Gated DeltaNet` `S`-state update cost per extra speculative token (`0.32 ms`).
pub const DELTANET_S_STATE_STEP_COST_MS: f64 = DELTANET_SEQUENTIAL_S_STATE_COST_MS;
/// Maximum `64 MiB` chunks covering `100%` of the `10,240`-expert `24.29 GB` cold table (`362`).
pub const MAX_SLAB_CHUNKS: usize = 362;

/// Static `.saebyeok-hot` (`DHHOT002`) pre-resident hot experts per layer across `0..48 GiB` hosts.
#[must_use]
pub fn static_hot_experts_per_layer(vram_total_mib: f64) -> usize {
    if !vram_total_mib.is_finite() || vram_total_mib <= 0.0 {
        return 0;
    }
    if vram_total_mib < 12_000.0 {
        return 8;
    }
    16
}

/// Clause 8 proportional free-VRAM safety floor: `max(0.12 * V_total, 768.0)` MiB for dGPU hosts.
#[must_use]
pub fn compute_free_vram_floor_mib(vram_total_mib: f64) -> f64 {
    if !vram_total_mib.is_finite() || vram_total_mib <= 0.0 {
        return 0.0;
    }
    (0.12 * vram_total_mib).max(768.0)
}

/// Map active `64 MiB` sub-arena chunks (`28` slots/chunk) to global dynamic `VQFF` slot capacity.
#[must_use]
pub fn chunks_to_global_vq_slots(active_chunks: usize, static_hot_per_layer: usize) -> usize {
    if active_chunks == 0 {
        return 0;
    }
    let s_hot = static_hot_per_layer.min(GENERAL_90TPS_EXPERTS_PER_LAYER);
    let max_cold = GENERAL_90TPS_NUM_LAYERS * (GENERAL_90TPS_EXPERTS_PER_LAYER - s_hot);
    active_chunks
        .saturating_mul(SLOTS_PER_CHUNK_GLOBAL)
        .min(max_cold)
}

/// Pure `64 MiB` elastic sub-arena chunk policy with an explicit runtime chunk ceiling.
#[must_use]
pub fn plan_elastic_chunks_capped(
    vram_total_mib: f64,
    vram_free_mib: f64,
    current_chunks: usize,
    max_expand_per_turn: usize,
    max_chunks_cap: usize,
) -> (usize, isize) {
    let cap = max_chunks_cap.min(MAX_SLAB_CHUNKS);
    let cur_safe = current_chunks.min(cap);

    if !vram_total_mib.is_finite() || !vram_free_mib.is_finite() || vram_total_mib <= 0.0 {
        return (0, -(cur_safe as isize));
    }

    let floor_mib = compute_free_vram_floor_mib(vram_total_mib);
    if vram_free_mib < floor_mib {
        let deficit_mib = floor_mib - vram_free_mib;
        let release_f = (deficit_mib / (CHUNK_MIB as f64)).ceil();
        let release = if !release_f.is_finite() || release_f >= (cur_safe as f64) {
            cur_safe
        } else {
            (release_f as usize).min(cur_safe)
        };
        let nxt = cur_safe - release;
        return (nxt, (nxt as isize) - (cur_safe as isize));
    }

    let slack_mib = vram_free_mib - floor_mib;
    let two_chunks = 2.0 * (CHUNK_MIB as f64);
    if slack_mib >= two_chunks && cur_safe < cap {
        let grow_avail_f = ((slack_mib - (CHUNK_MIB as f64)) / (CHUNK_MIB as f64)).floor();
        let headroom = cap - cur_safe;
        let grow_avail = if !grow_avail_f.is_finite() || grow_avail_f >= (headroom as f64) {
            headroom
        } else if grow_avail_f <= 0.0 {
            0
        } else {
            grow_avail_f as usize
        };
        let grow = max_expand_per_turn.min(grow_avail).min(headroom);
        let nxt = cur_safe + grow;
        return (nxt, grow as isize);
    }

    (cur_safe, 0)
}

/// Pure `64 MiB` elastic sub-arena chunk policy over `0..=MAX_SLAB_CHUNKS` (`362`).
#[must_use]
pub fn plan_elastic_chunks(
    vram_total_mib: f64,
    vram_free_mib: f64,
    current_chunks: usize,
    max_expand_per_turn: usize,
) -> (usize, isize) {
    plan_elastic_chunks_capped(
        vram_total_mib,
        vram_free_mib,
        current_chunks,
        max_expand_per_turn,
        MAX_SLAB_CHUNKS,
    )
}

/// Minimum free-VRAM headroom floor percentage (`12.0%`, `docs/ETHOS.md` Clause 8/13).
pub const MIN_VRAM_HEADROOM_PCT: f64 = 12.0;
/// Maximum free-VRAM headroom floor percentage (`90.0%`).
pub const MAX_VRAM_HEADROOM_PCT: f64 = 90.0;
/// Absolute minimum free-VRAM safety floor on dGPU hosts (`768.0 MiB`).
pub const MIN_VRAM_FLOOR_MIB: f64 = 768.0;

/// Proportional free-VRAM floor with runtime `--vram-headroom-pct` override (`clamped >= 12.0%`).
#[must_use]
pub fn compute_free_vram_floor_mib_pct(vram_total_mib: f64, headroom_pct: f64) -> f64 {
    if !vram_total_mib.is_finite() || vram_total_mib <= 0.0 {
        return 0.0;
    }
    let effective_pct = if !headroom_pct.is_finite() || headroom_pct < MIN_VRAM_HEADROOM_PCT {
        MIN_VRAM_HEADROOM_PCT
    } else if headroom_pct > MAX_VRAM_HEADROOM_PCT {
        MAX_VRAM_HEADROOM_PCT
    } else {
        headroom_pct
    };
    ((effective_pct / 100.0) * vram_total_mib).max(MIN_VRAM_FLOOR_MIB)
}

/// Dynamic global VQ/expert slot capacity across `active_chunks` (`64 MiB` each) derived directly
/// from `ModelArchSpec` topology (`num_layers`, `experts_per_layer`, `bytes_per_expert`).
#[must_use]
pub fn chunks_to_global_vq_slots_dynamic(
    active_chunks: usize,
    num_layers: usize,
    experts_per_layer: usize,
    static_hot_per_layer: usize,
    bytes_per_expert: usize,
) -> usize {
    if active_chunks == 0 || num_layers == 0 || experts_per_layer == 0 || bytes_per_expert == 0 {
        return 0;
    }
    let Some(aligned_bytes) = bytes_per_expert.checked_add(63).map(|n| n & !63) else {
        return 0;
    };
    let slots_per_chunk = CHUNK_BYTES / aligned_bytes;
    if slots_per_chunk == 0 {
        return 0;
    }
    let s_hot = static_hot_per_layer.min(experts_per_layer);
    let max_cold = num_layers.saturating_mul(experts_per_layer - s_hot);
    active_chunks.saturating_mul(slots_per_chunk).min(max_cold)
}

/// Dynamic static-hot expert count per layer derived from live post-headroom free VRAM.
#[must_use]
pub fn static_hot_experts_dynamic(
    vram_total_mib: f64,
    vram_free_mib: f64,
    headroom_pct: f64,
    bytes_per_expert: usize,
    num_layers: usize,
    experts_per_layer: usize,
) -> usize {
    if !vram_total_mib.is_finite()
        || !vram_free_mib.is_finite()
        || vram_total_mib <= 0.0
        || vram_free_mib <= 0.0
        || bytes_per_expert == 0
        || num_layers == 0
        || experts_per_layer == 0
    {
        return 0;
    }
    let floor_mib = compute_free_vram_floor_mib_pct(vram_total_mib, headroom_pct);
    let slack_mib = vram_free_mib - floor_mib;
    if !slack_mib.is_finite() || slack_mib <= 0.0 {
        return 0;
    }
    let Some(per_slot_all_layers) = num_layers.checked_mul(bytes_per_expert) else {
        return 0;
    };
    let static_budget_bytes = (0.5 * slack_mib) * (1024.0 * 1024.0);
    let raw_f = (static_budget_bytes / (per_slot_all_layers as f64)).floor();
    if !raw_f.is_finite() || raw_f <= 0.0 {
        return 0;
    }
    if raw_f >= (experts_per_layer as f64) {
        experts_per_layer
    } else {
        raw_f as usize
    }
}

/// Dynamic `64 MiB` sub-arena chunk planner parameterized by `headroom_pct` and cold-table ceiling.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn plan_elastic_chunks_dynamic(
    vram_total_mib: f64,
    vram_free_mib: f64,
    headroom_pct: f64,
    current_chunks: usize,
    max_expand_per_turn: usize,
    num_layers: usize,
    experts_per_layer: usize,
    static_hot_per_layer: usize,
    bytes_per_expert: usize,
) -> (usize, isize) {
    if !vram_total_mib.is_finite()
        || !vram_free_mib.is_finite()
        || vram_total_mib <= 0.0
        || num_layers == 0
        || experts_per_layer == 0
        || bytes_per_expert == 0
    {
        return (0, -(current_chunks as isize));
    }
    let Some(aligned_bytes) = bytes_per_expert.checked_add(63).map(|n| n & !63) else {
        return (0, -(current_chunks as isize));
    };
    let slots_per_chunk = CHUNK_BYTES / aligned_bytes;
    if slots_per_chunk == 0 {
        return (0, -(current_chunks as isize));
    }
    let s_hot = static_hot_per_layer.min(experts_per_layer);
    let max_cold = num_layers.saturating_mul(experts_per_layer - s_hot);
    let cap = max_cold.div_ceil(slots_per_chunk);
    let cur_safe = current_chunks.min(cap);

    let floor_mib = compute_free_vram_floor_mib_pct(vram_total_mib, headroom_pct);
    if vram_free_mib < floor_mib {
        let deficit_mib = floor_mib - vram_free_mib;
        let release_f = (deficit_mib / (CHUNK_MIB as f64)).ceil();
        let release = if !release_f.is_finite() || release_f >= (cur_safe as f64) {
            cur_safe
        } else {
            (release_f as usize).min(cur_safe)
        };
        let nxt = cur_safe - release;
        return (nxt, (nxt as isize) - (current_chunks as isize));
    }

    let slack_mib = vram_free_mib - floor_mib;
    let two_chunks = 2.0 * (CHUNK_MIB as f64);
    if slack_mib >= two_chunks && cur_safe < cap {
        let grow_avail_f = ((slack_mib - (CHUNK_MIB as f64)) / (CHUNK_MIB as f64)).floor();
        let headroom = cap - cur_safe;
        let grow_avail = if !grow_avail_f.is_finite() || grow_avail_f >= (headroom as f64) {
            headroom
        } else if grow_avail_f <= 0.0 {
            0
        } else {
            grow_avail_f as usize
        };
        let grow = max_expand_per_turn.min(grow_avail).min(headroom);
        let nxt = cur_safe + grow;
        return (nxt, (nxt as isize) - (current_chunks as isize));
    }

    (cur_safe, (cur_safe as isize) - (current_chunks as isize))
}

/// Maximum concurrent active external VRAM leases tracked by [`VramLeaseTable`] (`SPEC-10`).
pub const MAX_ACTIVE_VRAM_LEASES: usize = 16;
/// Minimum allowed VRAM lease TTL (`500 ms`, aligned with daemon 500 ms background reaper tick).
pub const MIN_VRAM_LEASE_TTL_MS: u64 = 500;
/// Maximum allowed VRAM lease TTL (`4 hours = 14,400,000 ms`, `SPEC-01`).
pub const MAX_VRAM_LEASE_TTL_MS: u64 = 14_400_000;
/// Maximum external VRAM lease size (`2,048 MiB`) permitted while `L3_ACTIVE` vision is online.
pub const L3_ACTIVE_MAX_LEASE_MIB: u32 = 2048;

/// Active `64 MiB`-aligned external VRAM lease record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramLeaseEntry {
    pub lease_id: u64,
    pub holder: String,
    pub holder_pid: u32,
    pub holder_start_ticks: u64,
    pub requested_mib: u32,
    pub granted_chunks: usize,
    pub granted_mib: usize,
    pub granted_at_mono_ms: u64,
    pub expires_at_mono_ms: u64,
}

/// Fail-closed validation & capacity errors returned by [`VramLeaseTable`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VramLeaseError {
    InvalidHolder,
    InvalidRequestedMib(u32),
    InvalidTtlMs(u64),
    TableFull {
        max_leases: usize,
    },
    LeaseConflictL3Active {
        requested_mib: u32,
        l3_cap_mib: u32,
    },
    InsufficientLeasableVram {
        requested_mib: usize,
        max_leasable_mib: usize,
    },
    LeaseNotFound(u64),
}

impl core::fmt::Display for VramLeaseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidHolder => write!(
                f,
                "invalid VRAM lease holder (expected 1..=64 printable ASCII identifier chars)"
            ),
            Self::InvalidRequestedMib(mib) => {
                write!(f, "invalid requested VRAM lease size {mib} MiB (must be >= 1)")
            }
            Self::InvalidTtlMs(ttl) => write!(
                f,
                "invalid VRAM lease TTL {ttl} ms (expected {MIN_VRAM_LEASE_TTL_MS}..={MAX_VRAM_LEASE_TTL_MS})"
            ),
            Self::TableFull { max_leases } => {
                write!(f, "VRAM lease table full (max {max_leases} active leases)")
            }
            Self::LeaseConflictL3Active {
                requested_mib,
                l3_cap_mib,
            } => write!(
                f,
                "VRAM lease conflict while L3 vision is active: requested {requested_mib} MiB exceeds L3 cap {l3_cap_mib} MiB"
            ),
            Self::InsufficientLeasableVram {
                requested_mib,
                max_leasable_mib,
            } => write!(
                f,
                "insufficient leasable VRAM: requested {requested_mib} MiB (64 MiB aligned), max leasable {max_leasable_mib} MiB"
            ),
            Self::LeaseNotFound(id) => write!(f, "VRAM lease {id} not found or already expired"),
        }
    }
}

impl std::error::Error for VramLeaseError {}

fn is_valid_lease_holder(holder: &str) -> bool {
    let bytes = holder.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    if !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
}

/// Deterministic `0`-OS-I/O table tracking up to [`MAX_ACTIVE_VRAM_LEASES`] (`16`) concurrent
/// `64 MiB`-aligned external GPU VRAM leases (`SPEC-01` & `SPEC-10`), guarding both
/// `non_evictable_spine_mib` and the `L3_ACTIVE` `2,048 MiB` lease ceiling.
#[derive(Debug, Clone)]
pub struct VramLeaseTable {
    slots: [Option<VramLeaseEntry>; MAX_ACTIVE_VRAM_LEASES],
    next_lease_id: u64,
    non_evictable_spine_mib: u32,
    l3_vision_active: bool,
}

impl Default for VramLeaseTable {
    fn default() -> Self {
        Self::new()
    }
}

impl VramLeaseTable {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [const { None }; MAX_ACTIVE_VRAM_LEASES],
            next_lease_id: 1,
            non_evictable_spine_mib: 0,
            l3_vision_active: false,
        }
    }

    /// Construct a [`VramLeaseTable`] pre-configured with non-evictable spine footprint and L3 state.
    #[must_use]
    pub const fn with_spine_and_l3_state(
        non_evictable_spine_mib: u32,
        l3_vision_active: bool,
    ) -> Self {
        Self {
            slots: [const { None }; MAX_ACTIVE_VRAM_LEASES],
            next_lease_id: 1,
            non_evictable_spine_mib,
            l3_vision_active,
        }
    }

    /// Update the non-evictable inference spine VRAM reservation (`MiB`) protected from leases.
    pub fn set_non_evictable_spine_mib(&mut self, spine_mib: u32) {
        self.non_evictable_spine_mib = spine_mib;
    }

    #[must_use]
    pub const fn non_evictable_spine_mib(&self) -> u32 {
        self.non_evictable_spine_mib
    }

    /// Update whether `L3_ACTIVE` multimodal vision residency is currently active.
    pub fn set_l3_vision_active(&mut self, active: bool) {
        self.l3_vision_active = active;
    }

    #[must_use]
    pub const fn l3_vision_active(&self) -> bool {
        self.l3_vision_active
    }

    #[must_use]
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    #[must_use]
    pub fn active_leased_chunks(&self) -> usize {
        self.slots
            .iter()
            .filter_map(Option::as_ref)
            .fold(0usize, |acc, e| acc.saturating_add(e.granted_chunks))
    }

    #[must_use]
    pub fn active_leased_mib(&self) -> f64 {
        (self.active_leased_chunks().saturating_mul(CHUNK_MIB)) as f64
    }

    pub fn active_leases(&self) -> impl Iterator<Item = &VramLeaseEntry> {
        self.slots.iter().filter_map(Option::as_ref)
    }

    #[must_use]
    pub fn get(&self, lease_id: u64) -> Option<&VramLeaseEntry> {
        self.slots
            .iter()
            .filter_map(Option::as_ref)
            .find(|e| e.lease_id == lease_id)
    }

    pub fn expire_stale(&mut self, now_mono_ms: u64) -> usize {
        let mut reclaimed_chunks = 0usize;
        for slot in &mut self.slots {
            let expired = slot
                .as_ref()
                .is_some_and(|e| now_mono_ms >= e.expires_at_mono_ms);
            if expired {
                if let Some(prev) = slot.take() {
                    reclaimed_chunks = reclaimed_chunks.saturating_add(prev.granted_chunks);
                }
            }
        }
        reclaimed_chunks
    }

    pub fn reap_expired_and_dead<F>(&mut self, now_mono_ms: u64, is_pid_alive: F) -> usize
    where
        F: Fn(u32, u64) -> bool,
    {
        let mut reclaimed_chunks = 0usize;
        for slot in &mut self.slots {
            let should_reap = slot.as_ref().is_some_and(|e| {
                now_mono_ms >= e.expires_at_mono_ms
                    || (e.holder_pid > 0 && !is_pid_alive(e.holder_pid, e.holder_start_ticks))
            });
            if should_reap {
                if let Some(prev) = slot.take() {
                    reclaimed_chunks = reclaimed_chunks.saturating_add(prev.granted_chunks);
                }
            }
        }
        reclaimed_chunks
    }

    /// Acquire a new `64 MiB`-aligned VRAM lease after expiring stale entries at `now_mono_ms`.
    ///
    /// Protects Tier 0 (`compute_free_vram_floor_mib_pct`), non-evictable spine VRAM
    /// (`self.non_evictable_spine_mib`), Tier 1 (`pinned_vision_mib` + `L3_ACTIVE <= 2048 MiB` cap),
    /// and existing active Tier 2 leases fail-closed.
    #[allow(clippy::too_many_arguments)]
    pub fn acquire_lease(
        &mut self,
        holder: &str,
        holder_pid: u32,
        holder_start_ticks: u64,
        requested_mib: u32,
        ttl_ms: u64,
        vram_total_mib: f64,
        headroom_pct: f64,
        pinned_vision_mib: f64,
        now_mono_ms: u64,
    ) -> Result<VramLeaseEntry, VramLeaseError> {
        let _ = self.expire_stale(now_mono_ms);

        if !is_valid_lease_holder(holder) {
            return Err(VramLeaseError::InvalidHolder);
        }
        if requested_mib == 0 {
            return Err(VramLeaseError::InvalidRequestedMib(0));
        }
        if !(MIN_VRAM_LEASE_TTL_MS..=MAX_VRAM_LEASE_TTL_MS).contains(&ttl_ms) {
            return Err(VramLeaseError::InvalidTtlMs(ttl_ms));
        }
        if self.l3_vision_active && requested_mib > L3_ACTIVE_MAX_LEASE_MIB {
            return Err(VramLeaseError::LeaseConflictL3Active {
                requested_mib,
                l3_cap_mib: L3_ACTIVE_MAX_LEASE_MIB,
            });
        }
        let granted_chunks = (requested_mib as usize).div_ceil(CHUNK_MIB);
        let granted_mib = granted_chunks.saturating_mul(CHUNK_MIB);

        if !vram_total_mib.is_finite()
            || vram_total_mib <= 0.0
            || !pinned_vision_mib.is_finite()
            || pinned_vision_mib < 0.0
        {
            return Err(VramLeaseError::InsufficientLeasableVram {
                requested_mib: granted_mib,
                max_leasable_mib: 0,
            });
        }

        let base_floor_mib = compute_free_vram_floor_mib_pct(vram_total_mib, headroom_pct);
        let protected_mib = base_floor_mib
            + f64::from(self.non_evictable_spine_mib)
            + pinned_vision_mib
            + self.active_leased_mib();
        let avail_mib_f = (vram_total_mib - protected_mib).max(0.0);
        let max_leasable_chunks = (avail_mib_f / (CHUNK_MIB as f64)).floor() as usize;
        let max_leasable_mib = max_leasable_chunks.saturating_mul(CHUNK_MIB);
        if granted_chunks > max_leasable_chunks {
            return Err(VramLeaseError::InsufficientLeasableVram {
                requested_mib: granted_mib,
                max_leasable_mib,
            });
        }

        let Some(free_slot) = self.slots.iter_mut().find(|s| s.is_none()) else {
            return Err(VramLeaseError::TableFull {
                max_leases: MAX_ACTIVE_VRAM_LEASES,
            });
        };

        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1).max(1);
        let entry = VramLeaseEntry {
            lease_id,
            holder: holder.to_owned(),
            holder_pid,
            holder_start_ticks,
            requested_mib,
            granted_chunks,
            granted_mib,
            granted_at_mono_ms: now_mono_ms,
            expires_at_mono_ms: now_mono_ms.saturating_add(ttl_ms),
        };
        *free_slot = Some(entry.clone());
        Ok(entry)
    }

    pub fn renew_lease(
        &mut self,
        lease_id: u64,
        ttl_ms: u64,
        now_mono_ms: u64,
    ) -> Result<VramLeaseEntry, VramLeaseError> {
        let _ = self.expire_stale(now_mono_ms);
        if !(MIN_VRAM_LEASE_TTL_MS..=MAX_VRAM_LEASE_TTL_MS).contains(&ttl_ms) {
            return Err(VramLeaseError::InvalidTtlMs(ttl_ms));
        }
        for slot in &mut self.slots {
            if let Some(ref mut entry) = slot {
                if entry.lease_id == lease_id {
                    entry.expires_at_mono_ms = now_mono_ms.saturating_add(ttl_ms);
                    return Ok(entry.clone());
                }
            }
        }
        Err(VramLeaseError::LeaseNotFound(lease_id))
    }

    pub fn release_lease(&mut self, lease_id: u64) -> Option<VramLeaseEntry> {
        for slot in &mut self.slots {
            if slot.as_ref().is_some_and(|e| e.lease_id == lease_id) {
                return slot.take();
            }
        }
        None
    }

    pub fn clear_all(&mut self) -> usize {
        let mut reclaimed = 0usize;
        for slot in &mut self.slots {
            if let Some(prev) = slot.take() {
                reclaimed = reclaimed.saturating_add(prev.granted_chunks);
            }
        }
        reclaimed
    }
}

/// Effective free-VRAM floor (`base_floor_mib + leases.active_leased_mib()`).
#[must_use]
pub fn compute_effective_vram_floor_mib_with_leases(
    vram_total_mib: f64,
    headroom_pct: f64,
    leases: &VramLeaseTable,
) -> f64 {
    if !vram_total_mib.is_finite() || vram_total_mib <= 0.0 {
        return 0.0;
    }
    compute_free_vram_floor_mib_pct(vram_total_mib, headroom_pct) + leases.active_leased_mib()
}

/// Lease-aware `64 MiB` elastic sub-arena chunk planner (`SPEC-01` & `SPEC-10`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn plan_elastic_chunks_with_leases(
    vram_total_mib: f64,
    vram_free_mib: f64,
    headroom_pct: f64,
    leases: &VramLeaseTable,
    current_chunks: usize,
    max_expand_per_turn: usize,
    num_layers: usize,
    experts_per_layer: usize,
    static_hot_per_layer: usize,
    bytes_per_expert: usize,
) -> (usize, isize) {
    if !vram_total_mib.is_finite()
        || !vram_free_mib.is_finite()
        || vram_total_mib <= 0.0
        || num_layers == 0
        || experts_per_layer == 0
        || bytes_per_expert == 0
    {
        return (0, -(current_chunks as isize));
    }
    let Some(aligned_bytes) = bytes_per_expert.checked_add(63).map(|n| n & !63) else {
        return (0, -(current_chunks as isize));
    };
    let slots_per_chunk = CHUNK_BYTES / aligned_bytes;
    if slots_per_chunk == 0 {
        return (0, -(current_chunks as isize));
    }
    let s_hot = static_hot_per_layer.min(experts_per_layer);
    let max_cold = num_layers.saturating_mul(experts_per_layer - s_hot);
    let cap = max_cold.div_ceil(slots_per_chunk);
    let cur_safe = current_chunks.min(cap);

    let floor_eff_mib =
        compute_effective_vram_floor_mib_with_leases(vram_total_mib, headroom_pct, leases);
    if vram_free_mib < floor_eff_mib {
        let deficit_mib = floor_eff_mib - vram_free_mib;
        let release_f = (deficit_mib / (CHUNK_MIB as f64)).ceil();
        let release = if !release_f.is_finite() || release_f >= (cur_safe as f64) {
            cur_safe
        } else {
            (release_f as usize).min(cur_safe)
        };
        let nxt = cur_safe - release;
        return (nxt, (nxt as isize) - (current_chunks as isize));
    }

    let slack_mib = vram_free_mib - floor_eff_mib;
    let two_chunks = 2.0 * (CHUNK_MIB as f64);
    if slack_mib >= two_chunks && cur_safe < cap {
        let grow_avail_f = ((slack_mib - (CHUNK_MIB as f64)) / (CHUNK_MIB as f64)).floor();
        let headroom = cap - cur_safe;
        let grow_avail = if !grow_avail_f.is_finite() || grow_avail_f >= (headroom as f64) {
            headroom
        } else if grow_avail_f <= 0.0 {
            0
        } else {
            grow_avail_f as usize
        };
        let grow = max_expand_per_turn.min(grow_avail).min(headroom);
        let nxt = cur_safe + grow;
        return (nxt, (nxt as isize) - (current_chunks as isize));
    }

    (cur_safe, (cur_safe as isize) - (current_chunks as isize))
}

/// Fail-closed policy parameters governing background VRAM/slab/PLE reclamation (`0 B` alloc).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackgroundReclaimPolicy {
    pub idle_reclaim_after_secs: f64,
    pub psi_mem_some_warn_pct: f64,
    pub min_mem_available_ratio: f64,
    pub min_mem_available_floor_mib: f64,
    pub idle_ple_target_mib: f64,
}

impl Default for BackgroundReclaimPolicy {
    fn default() -> Self {
        Self {
            idle_reclaim_after_secs: 30.0,
            psi_mem_some_warn_pct: 5.0,
            min_mem_available_ratio: 0.25,
            min_mem_available_floor_mib: 4096.0,
            idle_ple_target_mib: 64.0,
        }
    }
}

/// Live host RAM/PSI, GPU VRAM, idle duration, and headroom inputs for [`BackgroundReclaimPolicy::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReclaimSignals {
    pub psi_mem_some_avg10: f64,
    pub mem_available_mib: f64,
    pub mem_total_mib: f64,
    pub vram_free_mib: f64,
    pub vram_total_mib: f64,
    pub idle_secs: f64,
    pub headroom_pct: f64,
}

/// Pure deterministic reclamation actions emitted by [`BackgroundReclaimPolicy::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReclaimDecision {
    pub release_vram_chunks: bool,
    pub madvise_slab_dontneed: bool,
    pub ple_target_mib: Option<f64>,
    pub reason: &'static str,
}

impl BackgroundReclaimPolicy {
    #[must_use]
    pub fn evaluate(&self, sig: &ReclaimSignals, active_vq_chunks: usize) -> ReclaimDecision {
        if !sig.psi_mem_some_avg10.is_finite()
            || !sig.mem_available_mib.is_finite()
            || !sig.mem_total_mib.is_finite()
            || !sig.vram_free_mib.is_finite()
            || !sig.vram_total_mib.is_finite()
            || !sig.idle_secs.is_finite()
            || !sig.headroom_pct.is_finite()
            || !self.idle_reclaim_after_secs.is_finite()
            || !self.psi_mem_some_warn_pct.is_finite()
            || !self.min_mem_available_ratio.is_finite()
            || !self.min_mem_available_floor_mib.is_finite()
            || !self.idle_ple_target_mib.is_finite()
            || sig.mem_total_mib <= 0.0
            || sig.vram_total_mib < 0.0
            || self.idle_reclaim_after_secs < 0.0
            || self.psi_mem_some_warn_pct < 0.0
            || self.min_mem_available_ratio < 0.0
            || self.min_mem_available_floor_mib < 0.0
            || self.idle_ple_target_mib < 0.0
        {
            return ReclaimDecision {
                release_vram_chunks: true,
                madvise_slab_dontneed: true,
                ple_target_mib: Some(0.0),
                reason: "non_finite_telemetry_fail_closed",
            };
        }

        if sig.psi_mem_some_avg10 >= 25.0 {
            return ReclaimDecision {
                release_vram_chunks: true,
                madvise_slab_dontneed: true,
                ple_target_mib: Some(0.0),
                reason: "psi_critical_clamp",
            };
        }

        let vram_deficit = sig.vram_total_mib > 0.0
            && sig.vram_free_mib
                < compute_free_vram_floor_mib_pct(sig.vram_total_mib, sig.headroom_pct)
            && active_vq_chunks > 0;
        let mem_floor =
            (self.min_mem_available_ratio * sig.mem_total_mib).max(self.min_mem_available_floor_mib);
        let ram_pressure =
            sig.psi_mem_some_avg10 >= self.psi_mem_some_warn_pct || sig.mem_available_mib < mem_floor;
        let is_idle = sig.idle_secs >= self.idle_reclaim_after_secs;

        let release_vram_chunks = vram_deficit || (is_idle && active_vq_chunks > 0);
        let madvise_slab_dontneed = ram_pressure || is_idle;
        let ple_target_mib = if ram_pressure {
            Some((0.125 * sig.mem_available_mib.max(0.0)).min(self.idle_ple_target_mib))
        } else if is_idle {
            Some(self.idle_ple_target_mib)
        } else {
            None
        };
        let reason = if ram_pressure && vram_deficit {
            "host_ram_and_vram_pressure"
        } else if ram_pressure {
            "host_ram_pressure"
        } else if vram_deficit {
            "vram_headroom_deficit"
        } else if is_idle {
            "idle_background_reclaim"
        } else {
            "healthy_steady_state"
        };

        ReclaimDecision {
            release_vram_chunks,
            madvise_slab_dontneed,
            ple_target_mib,
            reason,
        }
    }
}
